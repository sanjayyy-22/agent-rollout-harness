import pytest

from rollout.controller import (CanarySignal, GateConfig, Observation, ReviewSignal, Stage,
                                StageController)
from rollout.models import RiskTier

T0 = RiskTier.TIER0


class CanaryStream:
    """A tier-0 stream already promoted all the way to Canary (at case 450)."""

    def __init__(self, gates=GateConfig()):
        self.c = StageController(gates)
        self.i = 0
        for _ in range(300):
            self._obs(True)
        for _ in range(25):
            self._obs(False, review=ReviewSignal(True, unedited=False))
        for _ in range(125):
            self._obs(True, review=ReviewSignal(False, True, 0))
        assert self.c.stages[T0] is Stage.CANARY and self.c.transitions[-1].index == 450

    def _obs(self, agree, review=None, canary=None, violation=False):
        self.i += 1
        return self.c.observe(Observation(self.i, T0, agree, violation, review, canary))

    def _feed(self, arm, count, bad, err, audited, latency, cost):
        val = lambda f, j: f(j) if callable(f) else f
        out = []
        for j in range(count):
            sig = CanarySignal(arm, audited and arm == "agent", val(err, j) and arm == "agent",
                               val(bad, j), val(latency, j), val(cost, j))
            out += self._obs(None, canary=sig)
        return out

    def agent(self, count, bad=False, err=False, audited=True, latency=2.0, cost=0.0):
        return self._feed("agent", count, bad, err, audited, latency, cost)

    def holdback(self, count, bad=False):
        return self._feed("holdback", count, bad, False, False, 0.0, 0.0)

    def fallback(self, count):
        return self._feed("fallback", count, False, False, False, 0.0, 0.0)


def promoted():
    s = CanaryStream()
    out = s.agent(60) + s.holdback(90)
    return s, out


def test_autonomous_promotion_needs_audits_and_a_fair_comparison_with_the_holdback():
    s, out = promoted()
    (tr,) = out
    assert (tr.index, tr.from_stage, tr.to_stage) == (600, Stage.CANARY, Stage.AUTONOMOUS)
    assert "audit error upper bound" in tr.reason and "holdback" in tr.reason
    assert tr.snapshot["agent_n"] == 60 and tr.snapshot["holdback_n"] == 90
    assert s.c.status(T0).agent_n == 0                       # evidence restarts in Autonomous


def test_too_few_agent_handled_cases_blocks_promotion():
    s = CanaryStream()
    assert s.agent(30) + s.holdback(200) == []
    assert any("needs >= 60 agent-handled cases (have 30)" in b for b in s.c.status(T0).blockers)


def test_a_high_audit_error_rate_blocks_promotion():
    s = CanaryStream()
    out = s.agent(60, err=lambda j: j % 4 == 0) + s.holdback(90)         # 25% of audits found an error
    assert out == []
    assert any("audit error upper bound" in b for b in s.c.status(T0).blockers)


def test_a_worse_bad_outcome_rate_than_the_holdback_blocks_promotion():
    s = CanaryStream()
    out = s.agent(60, bad=lambda j: j % 5 < 2) + s.holdback(90, bad=lambda j: j % 20 == 0)
    assert out == []
    assert any("could exceed the holdback's" in b for b in s.c.status(T0).blockers)


def test_latency_and_cost_budgets_block_promotion():
    s = CanaryStream()
    assert s.agent(60, latency=800.0) + s.holdback(90) == []
    assert any("p95 latency 800 ms > budget 500 ms" in b for b in s.c.status(T0).blockers)
    s2 = CanaryStream()
    assert s2.agent(60, cost=0.20) + s2.holdback(90) == []
    assert any("mean cost" in b for b in s2.c.status(T0).blockers)


def test_p95_latency_is_computed_from_the_agent_handled_cases():
    s = CanaryStream()
    s.agent(100, latency=lambda j: float(j + 1))
    assert s.c.status(T0).p95_latency_ms == 95.0


def test_audit_errors_clearly_over_budget_demote_the_tier():
    s = CanaryStream()
    out = s.agent(60, err=lambda j: j % 5 < 2)                           # 40% of audits find an error
    (tr,) = out
    assert (tr.index, tr.from_stage, tr.to_stage) == (500, Stage.CANARY, Stage.SHADOW)
    assert "audit error lower bound" in tr.reason


def test_fallback_cases_belong_to_neither_comparison_group():
    s = CanaryStream()
    s.fallback(40)
    st = s.c.status(T0)
    assert st.agent_n == 0 and st.holdback_n == 0


def test_cases_without_a_human_judgement_do_not_count_as_agreement_evidence():
    s = CanaryStream()
    before = s.c.status(T0)
    s.agent(10)
    after = s.c.status(T0)
    assert (after.n, after.k) == (before.n, before.k) and after.agent_n == 10


def test_a_zero_tolerance_event_demotes_an_autonomous_tier():
    s, _ = promoted()
    assert s.c.stages[T0] is Stage.AUTONOMOUS
    (tr,) = s._obs(True, violation=True)
    assert (tr.from_stage, tr.to_stage) == (Stage.AUTONOMOUS, Stage.SHADOW)
    assert "zero-tolerance" in tr.reason


def test_autonomous_is_the_final_stage():
    s, _ = promoted()
    assert any("final stage" in b for b in s.c.status(T0).blockers)


def test_new_canary_gate_settings_are_validated():
    with pytest.raises(ValueError):
        GateConfig(ca_min_audited=0)
    with pytest.raises(ValueError):
        GateConfig(ca_margin=1.0)
    with pytest.raises(ValueError):
        GateConfig(ca_p95_latency_ms=0)