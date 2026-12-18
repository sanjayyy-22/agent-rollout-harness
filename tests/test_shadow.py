import contextlib
import io
import tempfile
from pathlib import Path

from rollout.agent import AgentConfig, RuleBasedAgent
from rollout.cli import main
from rollout.generator import CaseGenerator
from rollout.humans import HumanConfig, SimulatedHuman
from rollout.models import Case
from rollout.shadow import run_shadow
from rollout.storage import Store


def shadow_store(seed=1, n=300, agent=None):
    store = Store()
    agent = agent or RuleBasedAgent()
    run_shadow(store, agent, SimulatedHuman("human-1", seed, HumanConfig(noise=0.05)),
               CaseGenerator(seed), n)
    return store


def test_run_shadow_logs_one_of_each_per_case():
    store = shadow_store(n=250)
    assert store.counts() == {"cases": 250, "proposals": 250, "human_decisions": 250, "sim_truth": 250}


def test_same_seed_gives_identical_logs():
    a, b = shadow_store(seed=4).paired("rules-v1"), shadow_store(seed=4).paired("rules-v1")
    assert a == b and len(a) == 300


def test_logged_agreement_matches_direct_computation():
    store = shadow_store(seed=2, n=400)
    from_db = sum(p.agent is p.human for p in store.paired("rules-v1"))
    agent = RuleBasedAgent()
    human = SimulatedHuman("human-1", 2, HumanConfig(noise=0.05))
    direct = sum(agent.propose(lc.case).decision is human.decide(lc).decision
                 for lc in CaseGenerator(2).cases(400))
    assert from_db == direct


def test_agent_only_ever_receives_a_case():
    seen = []

    class SpyAgent(RuleBasedAgent):
        def propose(self, case):
            seen.append(case)
            return super().propose(case)

    shadow_store(n=100, agent=SpyAgent())
    assert len(seen) == 100 and all(type(c) is Case for c in seen)


def test_failed_run_leaves_database_untouched():
    store = shadow_store(n=50)
    try:
        run_shadow(store, RuleBasedAgent(), SimulatedHuman("human-1", 1), CaseGenerator(1), 80)
    except Exception:
        pass
    assert store.counts()["cases"] == 50  # duplicate ids -> whole second run rolled back


def test_paired_order_is_arrival_order():
    ids = [p.case_id for p in shadow_store(n=120).paired("rules-v1")]
    assert ids == sorted(ids)


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_cli_shadow_logs_to_a_file_and_rerun_is_refused():
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "r.db")
        code, out, _ = run_cli("shadow", "--db", db, "--seed", "1", "--n", "120")
        assert code == 0 and "cases 120" in out and "proposals 120" in out
        code, _, err = run_cli("shadow", "--db", db, "--seed", "1", "--n", "120")
        assert code == 2 and "already contains" in err
        with Store(db) as store:
            assert store.counts()["cases"] == 120
