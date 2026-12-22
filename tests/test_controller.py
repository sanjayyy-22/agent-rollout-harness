import pytest

from rollout.controller import (GateConfig, Observation, Stage, StageController)
from rollout.models import RiskTier

T0, T1, T2 = RiskTier.TIER0, RiskTier.TIER1, RiskTier.TIER2


class Stream:
    """Feeds synthetic observations with a running 1-based index."""

    def __init__(self, gates=GateConfig()):
        self.c = StageController(gates)
        self.i = 0

    def feed(self, count, tier=T0, agree=True, violation=False):
        out = []
        for _ in range(count):
            self.i += 1
            a = agree(self.i) if callable(agree) else agree
            v = violation(self.i) if callable(violation) else violation
            t = tier(self.i) if callable(tier) else tier
            out += self.c.observe(Observation(self.i, t, a, v))
        return out


def alternating(i):
    return T0 if i % 2 else T1


def test_no_promotion_before_min_n_even_with_perfect_agreement():
    s = Stream(GateConfig(min_n=200, clean_window=50))
    assert s.feed(150) == []
    blockers = s.c.status(T0).blockers
    assert any("needs n >= 200 (have 150)" in b for b in blockers)


def test_perfect_agent_promotes_at_the_first_look_where_every_condition_holds():
    s = Stream()
    assert s.feed(299) == []
    (tr,) = s.feed(1)
    assert (tr.index, tr.tier, tr.from_stage, tr.to_stage) == (300, T0, Stage.SHADOW, Stage.COPILOT)
    assert "lower bound" in tr.reason and tr.snapshot["n"] == 300 and tr.snapshot["k"] == 300


def test_promotion_only_happens_at_planned_looks():
    s = Stream(GateConfig(min_n=10, clean_window=10, look_every=50))
    out = s.feed(60)
    assert [t.index for t in out] == [50]


def test_weak_agreement_never_promotes():
    s = Stream()
    assert s.feed(3000, agree=lambda i: i % 10 >= 3) == []          # 70% agreement
    assert any("lower bound" in b for b in s.c.status(T0).blockers)


def test_tier2_is_capped_at_shadow():
    s = Stream()
    assert s.feed(2000, tier=T2) == []
    assert any("capped" in b for b in s.c.status(T2).blockers)


def test_zero_tolerance_event_demotes_every_promoted_tier_immediately():
    s = Stream()
    promoted = s.feed(400, tier=alternating)
    assert {t.tier for t in promoted} == {T0, T1} and all(t.index == 400 for t in promoted)
    demoted = s.feed(1, tier=T0, violation=True)                    # index 401, not a look
    assert {t.tier for t in demoted} == {T0, T1}
    assert all(t.index == 401 and t.to_stage is Stage.SHADOW and "zero-tolerance" in t.reason
               for t in demoted)
    assert s.c.stages[T0] is s.c.stages[T1] is Stage.SHADOW
    assert s.c.status(T0).n == 0                                    # evidence restarted


def test_repromotion_waits_for_the_clean_window():
    s = Stream(GateConfig(min_n=20, clean_window=300, look_every=50))
    assert [t.index for t in s.feed(300)] == [300]                  # promoted
    s.feed(150)
    assert [t.to_stage for t in s.feed(1, violation=True)] == [Stage.SHADOW]   # case 451
    out = s.feed(400)
    assert [t.index for t in out] == [800]                          # first look with 300 clean cases


def test_violation_in_shadow_blocks_promotion_until_it_ages_out():
    s = Stream()
    out = s.feed(600, violation=lambda i: i == 100)
    assert [t.index for t in out] == [400]                          # 100 + 300 clean cases


def test_statistical_demotion_from_copilot_when_agreement_clearly_drops():
    s = Stream()
    s.feed(300)                                                     # promoted at 300
    out = s.feed(150, agree=lambda i: i % 2 == 0)                   # 50% agreement
    (tr,) = out
    assert (tr.index, tr.from_stage, tr.to_stage) == (400, Stage.COPILOT, Stage.SHADOW)
    assert "upper bound" in tr.reason and tr.snapshot["k"] == 50
    assert s.c.status(T0).n == 50          # evidence restarted at 400; 50 more cases fed since


def test_healthy_copilot_is_not_demoted_by_ordinary_noise():
    s = Stream()
    s.feed(300)
    assert s.feed(1000, agree=lambda i: i % 20 < 17) == []          # 85% agreement
    assert s.c.stages[T0] is Stage.COPILOT


def test_status_explains_what_is_blocking_promotion():
    s = Stream()
    s.feed(100)
    blockers = s.c.status(T0).blockers
    assert any("needs n >= 200 (have 100)" in b for b in blockers)
    assert any("needs 300 clean cases in a row (have 100)" in b for b in blockers)


def test_promoted_tier_reports_that_nothing_lies_beyond_copilot_yet():
    s = Stream()
    s.feed(300)
    blockers = s.c.status(T0).blockers
    assert any("needs >= 100 reviewed drafts (have 0)" in b for b in blockers)
    assert any("needs >= 25 seeded bad drafts reviewed (have 0)" in b for b in blockers)


def test_config_validation():
    with pytest.raises(ValueError):
        GateConfig(min_n=0)
    with pytest.raises(ValueError):
        GateConfig(target_lower=1.2)