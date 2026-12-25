import json
import tempfile
from pathlib import Path

import pytest

from rollout.audit import AuditStore
from rollout.models import RiskTier
from rollout.runspec import RunSpec


def saved(spec=None, store=None):
    spec = spec or RunSpec(seed=1, n=3000, copilot=True)
    store = store or AuditStore()
    outcome = spec.execute()
    return store, spec, outcome, store.save_run(spec, outcome.controller)


def test_a_saved_run_round_trips_spec_transitions_and_final_status():
    store, spec, outcome, run_id = saved()
    assert store.run_spec(run_id) == spec
    stored = store.transitions(run_id)
    live = outcome.controller.transitions
    assert [t.seq for t in stored] == list(range(1, len(live) + 1))
    assert [(t.index, t.tier, t.from_stage, t.to_stage, t.reason) for t in stored] == \
        [(t.index, int(t.tier), t.from_stage.value, t.to_stage.value, t.reason) for t in live]
    status = store.final_status(run_id, 0)
    assert status["stage"] == "co-pilot" and status["reviewed"] == 344 and status["blockers"]
    gates = store.gates(run_id)
    assert gates["min_n"] == 200 and gates["capped_tiers"] == [2]


def test_run_ids_increase_and_the_latest_is_found():
    store = AuditStore()
    assert store.latest_run_id() is None
    first = saved(RunSpec(n=500), store)[3]
    second = saved(RunSpec(n=600), store)[3]
    assert (first, second, store.latest_run_id()) == (1, 2, 2)
    assert store.run_spec(1).n == 500 and store.run_spec(2).n == 600


def test_unknown_runs_and_transitions_raise_key_error():
    store, _, _, run_id = saved()
    with pytest.raises(KeyError):
        store.run_spec(99)
    with pytest.raises(KeyError):
        store.get_transition(run_id, 99)
    with pytest.raises(KeyError):
        store.transitions(99)


def test_the_kill_switch_state_is_saved():
    store, _, _, run_id = saved(RunSpec(seed=1, n=1500, copilot=True, kill_at=1000))
    assert store.killed(run_id) is True
    assert store.killed(saved(RunSpec(n=500), store)[3]) is False


def test_data_survives_closing_the_database_file():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "audit.db")
        with AuditStore(path) as store:
            _, _, outcome, run_id = saved(store=store)
        with AuditStore(path) as reopened:
            assert len(reopened.transitions(run_id)) == len(outcome.controller.transitions)


# ---- RunSpec -------------------------------------------------------------------------------
def test_a_shorter_run_is_an_exact_prefix_of_a_longer_one():
    """This property is what makes replay possible."""
    spec = RunSpec(seed=1, n=3000, copilot=True)
    full = spec.execute().controller.transitions
    short = spec.execute(n=1000).controller.transitions
    assert short == [t for t in full if t.index <= 1000] and short


def test_invalid_specs_are_rejected():
    bad = [RunSpec(scenario="nope"), RunSpec(agent="nope"), RunSpec(degrade_at=-1), RunSpec(kill_at=0),
           RunSpec(copilot=True, reviewer_vigilance=2.0), RunSpec(canary=True, canary_share=0.0)]
    for spec in bad:
        with pytest.raises(ValueError):
            spec.execute(n=10)


def test_spec_survives_json():
    from dataclasses import asdict
    spec = RunSpec(seed=7, n=123, agent="degrading", canary=True, kill_at=50)
    assert RunSpec(**json.loads(json.dumps(asdict(spec)))) == spec