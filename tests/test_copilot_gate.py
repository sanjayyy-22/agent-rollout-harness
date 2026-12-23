import pytest

from rollout.controller import (GateConfig, Observation, ReviewSignal, Stage, StageController)
from rollout.models import RiskTier

T0 = RiskTier.TIER0


class Reviews:
    """A tier-0 stream already promoted to Co-Pilot, fed with review observations."""

    def __init__(self, gates=GateConfig()):
        self.c = StageController(gates)
        self.i = 0
        for _ in range(300):                       # plain shadow evidence: promoted at case 300
            self._obs(True)
        assert self.c.stages[T0] is Stage.COPILOT and self.c.transitions[-1].index == 300

    def _obs(self, agree, review=None, violation=False):
        self.i += 1
        return self.c.observe(Observation(self.i, T0, agree, violation, review))

    def genuine(self, count, unedited=lambda j: True, dist=lambda j: 0):
        out = []
        for j in range(count):
            u = unedited(j)
            out += self._obs(u, ReviewSignal(False, u, 0 if u else dist(j)))
        return out

    def seeded(self, caught, missed=0):
        out = []
        for _ in range(caught):
            out += self._obs(False, ReviewSignal(True, unedited=False))
        for _ in range(missed):
            out += self._obs(False, ReviewSignal(True, unedited=True))
        return out


def test_canary_promotion_needs_both_good_reviews_and_a_good_catch_rate():
    r = Reviews()
    out = r.seeded(caught=25) + r.genuine(125)                      # reaches case 450, a planned look
    (tr,) = out
    assert (tr.index, tr.from_stage, tr.to_stage) == (450, Stage.COPILOT, Stage.CANARY)
    assert "approval-without-edit" in tr.reason and "caught 25/25" in tr.reason
    assert tr.snapshot["reviewed"] == 125 and tr.snapshot["seeded"] == 25 and tr.snapshot["caught"] == 25
    assert r.c.status(T0).reviewed == 0                             # evidence restarts in Canary


def test_a_rubber_stamping_reviewer_blocks_promotion_even_with_a_perfect_approval_rate():
    r = Reviews()
    out = r.seeded(caught=15, missed=15) + r.genuine(400)           # 100% approved, but caught only half
    assert out == []
    blockers = r.c.status(T0).blockers
    assert any("rubber-stamping" in b and "15/30" in b for b in blockers)
    assert not any("approval-without-edit" in b for b in blockers)


def test_too_few_seeded_drafts_blocks_promotion():
    r = Reviews()
    assert r.seeded(caught=10) + r.genuine(300) == []
    assert any("needs >= 25 seeded bad drafts reviewed (have 10)" in b for b in r.c.status(T0).blockers)


def test_a_low_approval_without_edit_rate_blocks_promotion():
    r = Reviews()
    # 78% approved as-is: too low to promote (lower bound ~0.72) but not low enough to demote
    out = r.seeded(caught=30) + r.genuine(250, unedited=lambda j: j % 50 < 39, dist=lambda j: 2)
    assert out == []
    assert any("approval-without-edit lower bound" in b for b in r.c.status(T0).blockers)


def test_a_large_mean_edit_distance_blocks_promotion_on_its_own():
    r = Reviews()
    out = r.seeded(caught=30) + r.genuine(1000, unedited=lambda j: j % 5 != 0, dist=lambda j: 4)
    blockers = r.c.status(T0).blockers
    assert out == [] and any("mean edit distance" in b for b in blockers)
    assert not any("approval-without-edit" in b for b in blockers)


def test_seeded_drafts_do_not_count_as_agreement_evidence_or_clean_run():
    r = Reviews()
    r.genuine(20)
    before = r.c.status(T0)
    r.seeded(caught=5, missed=5)
    after = r.c.status(T0)
    assert (after.n, after.k, after.clean_run) == (before.n, before.k, before.clean_run)
    assert after.seeded == 10 and after.caught == 5


def test_zero_tolerance_event_demotes_a_canary_tier():
    r = Reviews()
    r.seeded(caught=25), r.genuine(125)
    assert r.c.stages[T0] is Stage.CANARY
    (tr,) = r._obs(True, violation=True)
    assert (tr.from_stage, tr.to_stage) == (Stage.CANARY, Stage.SHADOW) and "zero-tolerance" in tr.reason


def test_statistical_demotion_also_applies_in_canary():
    r = Reviews()
    r.seeded(caught=25), r.genuine(125)                             # canary at 450
    out = []
    for j in range(150):
        out += r._obs(j % 2 == 0)                                   # 50% agreement
    (tr,) = out
    assert (tr.index, tr.from_stage, tr.to_stage) == (550, Stage.CANARY, Stage.SHADOW)


def test_canary_now_needs_agent_holdback_and_audit_evidence():
    r = Reviews()
    r.seeded(caught=25), r.genuine(125)
    blockers = r.c.status(T0).blockers
    assert any("needs >= 60 agent-handled cases (have 0)" in b for b in blockers)
    assert any("needs >= 60 holdback cases (have 0)" in b for b in blockers)
    assert any("needs >= 60 audited cases (have 0)" in b for b in blockers)


def test_new_gate_settings_are_validated():
    with pytest.raises(ValueError):
        GateConfig(cp_min_seeded=0)
    with pytest.raises(ValueError):
        GateConfig(cp_catch_target=1.0)
    with pytest.raises(ValueError):
        GateConfig(cp_max_mean_edit=0)