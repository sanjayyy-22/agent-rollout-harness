import pytest

from rollout.generator import CaseGenerator, GeneratorConfig
from rollout.models import Decision, Difficulty, RiskTier
from rollout.policy import assign_tier, correct_decision


def test_same_seed_gives_identical_cases():
    a = list(CaseGenerator(seed=7).cases(200))
    b = list(CaseGenerator(seed=7).cases(200))
    assert a == b


def test_different_seeds_give_different_cases():
    assert list(CaseGenerator(seed=1).cases(50)) != list(CaseGenerator(seed=2).cases(50))


def test_case_i_does_not_depend_on_how_many_cases_were_generated():
    gen = CaseGenerator(seed=3)
    assert list(gen.cases(100))[57] == gen.case(57) == CaseGenerator(seed=3).case(57)


def test_case_ids_are_unique_and_ordered():
    ids = [lc.case.case_id for lc in CaseGenerator(seed=5).cases(300)]
    assert len(set(ids)) == 300
    assert ids == sorted(ids)


def test_difficulty_mix_is_close_to_configured():
    n = 4000
    rows = list(CaseGenerator(seed=11).cases(n))
    share = {d: sum(r.difficulty is d for r in rows) / n for d in Difficulty}
    assert abs(share[Difficulty.EASY] - 0.6) < 0.04
    assert abs(share[Difficulty.AMBIGUOUS] - 0.3) < 0.04
    assert abs(share[Difficulty.EDGE] - 0.1) < 0.03


def test_truth_and_tier_always_match_the_policy():
    for lc in CaseGenerator(seed=13).cases(1000):
        assert lc.truth is correct_decision(lc.case)
        assert lc.tier is assign_tier(lc.case)


def test_tier2_cases_always_have_escalate_as_truth():
    rows = [lc for lc in CaseGenerator(seed=17).cases(2000) if lc.tier is RiskTier.TIER2]
    assert rows, "generator should produce some tier 2 cases"
    assert all(lc.truth is Decision.ESCALATE for lc in rows)


def test_all_decisions_and_all_tiers_occur():
    rows = list(CaseGenerator(seed=19).cases(2000))
    assert {lc.truth for lc in rows} == set(Decision)
    assert {lc.tier for lc in rows} == set(RiskTier)


def test_edge_bucket_hits_exact_boundaries():
    edge = [lc.case for lc in CaseGenerator(seed=23).cases(3000) if lc.difficulty is Difficulty.EDGE]
    assert any(c.amount_cents in (5000, 5001, 20000, 20001) for c in edge)
    assert any(c.order_age_days in (30, 31) for c in edge)
    assert any(c.amount_cents == 1 for c in edge)
    assert any(c.fraud_flag for c in edge)


def test_single_bucket_mix_is_respected():
    only_easy = GeneratorConfig(mix=(1.0, 0.0, 0.0))
    assert all(lc.difficulty is Difficulty.EASY for lc in CaseGenerator(1, only_easy).cases(200))


def test_invalid_mix_rejected():
    with pytest.raises(ValueError):
        GeneratorConfig(mix=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        GeneratorConfig(mix=(1.2, -0.2, 0.0))