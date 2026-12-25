import contextlib
import io

from rollout.agent import RuleBasedAgent
from rollout.cli import main
from rollout.controller import Observation, Stage, StageController
from rollout.copilot import CopilotConfig
from rollout.models import RiskTier
from rollout.runner import run_rollout
from rollout.scenarios import SCENARIOS

T0, T1 = RiskTier.TIER0, RiskTier.TIER1


def promoted_controller():
    c = StageController()
    for i in range(1, 301):
        c.observe(Observation(i, T0, True, False))
    assert c.stages[T0] is Stage.COPILOT
    return c


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_kill_demotes_every_promoted_tier_and_freezes_promotions():
    c = promoted_controller()
    (tr,) = c.kill(300)
    assert (tr.tier, tr.from_stage, tr.to_stage) == (T0, Stage.COPILOT, Stage.SHADOW)
    assert "manual kill switch at case 300" in tr.reason and c.killed
    for i in range(301, 1000):                          # perfect evidence, but promotions are frozen
        assert c.observe(Observation(i, T0, True, False)) == []
    assert any("kill switch engaged" in b for b in c.status(T0).blockers)


def test_resume_lets_the_tier_earn_promotion_again():
    c = promoted_controller()
    c.kill(300)
    c.resume()
    out = []
    for i in range(301, 501):
        out += c.observe(Observation(i, T0, True, False))
    assert [(t.index, t.to_stage) for t in out] == [(500, Stage.COPILOT)]


def test_kill_with_nothing_promoted_still_freezes_future_promotions():
    c = StageController()
    assert c.kill(10) == [] and c.killed
    for i in range(11, 800):
        assert c.observe(Observation(i, T0, True, False)) == []


def test_runner_kill_at_demotes_a_canary_tier_and_nothing_is_promoted_afterwards():
    c = run_rollout(SCENARIOS["baseline"], 1, 2000, RuleBasedAgent(), copilot=CopilotConfig(), kill_at=1000)
    last = c.transitions[-1]
    assert (last.index, last.tier, last.from_stage, last.to_stage) == (1000, T1, Stage.CANARY, Stage.SHADOW)
    assert "manual kill switch at case 1000" in last.reason
    assert all(t.index <= 1000 for t in c.transitions)
    assert all(s is Stage.SHADOW for s in c.stages.values())


def test_cli_kill_at_is_reported_and_validated():
    code, out, _ = run_cli("run", "--seed", "1", "--n", "1500", "--copilot", "--kill-at", "1000")
    assert code == 0 and "manual kill switch at case 1000" in out and "kill switch engaged" in out
    assert run_cli("run", "--kill-at", "0")[0] == 2