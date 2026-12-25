import contextlib
import io
import json
import tempfile
from pathlib import Path

from rollout.audit import AuditStore
from rollout.cli import main
from rollout.replay import replay_transition
from rollout.runspec import RunSpec


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def save(store, spec):
    return store.save_run(spec, spec.execute().controller)


def test_every_transition_of_a_run_can_be_replayed():
    store = AuditStore()
    run_id = save(store, RunSpec(seed=1, n=3000, copilot=True))
    transitions = store.transitions(run_id)
    assert len(transitions) == 3
    for t in transitions:
        result = replay_transition(store, run_id, t.seq)
        assert result.reproduced, result.detail


def test_a_degradation_demotion_replays_too():
    store = AuditStore()
    run_id = save(store, RunSpec(seed=1, n=2000, agent="degrading", degrade_at=1000, copilot=True))
    demotion = next(t for t in store.transitions(run_id) if t.to_stage == "shadow")
    assert replay_transition(store, run_id, demotion.seq).reproduced


def test_replay_fails_if_the_saved_run_no_longer_matches_its_record():
    store = AuditStore()
    run_id = save(store, RunSpec(seed=1, n=3000, copilot=True))
    spec = json.loads(store.conn.execute("SELECT spec FROM runs").fetchone()[0])
    spec["seed"] = 2
    with store.conn:
        store.conn.execute("UPDATE runs SET spec = ?", (json.dumps(spec),))
    result = replay_transition(store, run_id, 1)
    assert not result.reproduced and "did not occur" in result.detail


def test_replay_fails_if_the_recorded_evidence_was_altered():
    store = AuditStore()
    run_id = save(store, RunSpec(seed=1, n=3000, copilot=True))
    with store.conn:
        store.conn.execute("UPDATE stage_transitions SET snapshot = ? WHERE seq = 1", (json.dumps({"n": 1}),))
    result = replay_transition(store, run_id, 1)
    assert not result.reproduced and "evidence differs" in result.detail


def test_cli_saves_lists_replays_and_explains_a_run():
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "audit.db")
        code, out, _ = run_cli("run", "--seed", "1", "--n", "3000", "--copilot", "--db", db)
        assert code == 0 and "saved as run 1" in out
        assert "saved as run 2" in run_cli("run", "--seed", "1", "--n", "500", "--db", db)[1]

        code, out, _ = run_cli("transitions", "--db", db, "--run", "1")
        assert code == 0 and "#1 " in out and "#3 " in out and "co-pilot" in out

        code, out, _ = run_cli("replay", "--db", db, "--run", "1", "2")
        assert code == 0 and "same evidence: YES" in out and "co-pilot -> canary" in out

        code, out, _ = run_cli("explain", "--db", db, "--run", "1", "--tier", "0")
        assert code == 0 and "tier0  co-pilot  (blocked)" in out and "more seeded drafts" in out

        code, out, _ = run_cli("explain", "--db", db)                    # latest run, all tiers
        assert code == 0 and out.count("[run 2]") == 3


def test_cli_reports_clear_errors():
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "empty.db")
        code, _, err = run_cli("transitions", "--db", db)
        assert code == 2 and "no runs saved" in err
        run_cli("run", "--n", "400", "--db", db)
        code, _, err = run_cli("replay", "--db", db, "5")
        assert code == 2 and "no transition #5" in err
        code, _, err = run_cli("explain", "--db", db, "--run", "9")
        assert code == 2 and "no run 9" in err


def test_cli_replay_exits_nonzero_when_the_record_does_not_reproduce():
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "audit.db")
        run_cli("run", "--seed", "1", "--n", "3000", "--copilot", "--db", db)
        with AuditStore(db) as store, store.conn:
            store.conn.execute("UPDATE stage_transitions SET reason = 'edited' WHERE seq = 1")
        code, out, _ = run_cli("replay", "--db", db, "1")
        assert code == 1 and "same evidence: NO" in out