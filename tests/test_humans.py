import pytest

from rollout.generator import CaseGenerator, GeneratorConfig
from rollout.humans import HumanConfig, SimulatedHuman
from rollout.models import Decision, Difficulty
from rollout.policy import tool_call_for


def disagreement(human, labeled_cases):
    return sum(human.decide(lc).decision is not lc.truth for lc in labeled_cases) / len(labeled_cases)


def cases_of(difficulty, n=4000, seed=1):
    mix = {Difficulty.EASY: (1.0, 0.0, 0.0), Difficulty.AMBIGUOUS: (0.0, 1.0, 0.0),
           Difficulty.EDGE: (0.0, 0.0, 1.0)}[difficulty]
    return list(CaseGenerator(seed, GeneratorConfig(mix=mix)).cases(n))


def test_zero_noise_human_always_matches_truth():
    human = SimulatedHuman("h1", seed=1, config=HumanConfig(noise=0.0))
    assert disagreement(human, cases_of(Difficulty.EDGE, 500)) == 0.0


def test_decisions_are_deterministic_and_order_independent():
    rows = cases_of(Difficulty.AMBIGUOUS, 200)
    h = SimulatedHuman("h1", seed=4, config=HumanConfig(noise=0.2))
    forward = [h.decide(r) for r in rows]
    backward = [h.decide(r) for r in reversed(rows)][::-1]
    assert forward == backward
    assert forward == [SimulatedHuman("h1", 4, HumanConfig(noise=0.2)).decide(r) for r in rows]


def test_observed_noise_matches_configured_noise_on_easy_cases():
    human = SimulatedHuman("h1", seed=2, config=HumanConfig(noise=0.10))
    rate = disagreement(human, cases_of(Difficulty.EASY))
    assert abs(rate - 0.10) < 0.025


def test_harder_cases_are_noisier():
    human = SimulatedHuman("h1", seed=3, config=HumanConfig(noise=0.05))
    easy = disagreement(human, cases_of(Difficulty.EASY))
    ambiguous = disagreement(human, cases_of(Difficulty.AMBIGUOUS))
    edge = disagreement(human, cases_of(Difficulty.EDGE))
    assert easy < ambiguous < edge


def test_noise_probability_is_capped_at_one():
    human = SimulatedHuman("h1", seed=1, config=HumanConfig(noise=1.0))
    assert disagreement(human, cases_of(Difficulty.EDGE, 300)) == 1.0  # 5.0 capped to 1.0


def test_different_humans_disagree_with_each_other_sometimes():
    rows = cases_of(Difficulty.AMBIGUOUS, 2000)
    a = SimulatedHuman("a", seed=5, config=HumanConfig(noise=0.1))
    b = SimulatedHuman("b", seed=5, config=HumanConfig(noise=0.1))
    differ = sum(a.decide(r).decision is not b.decide(r).decision for r in rows) / len(rows)
    assert 0.05 < differ < 0.6


def test_lenient_bias_over_approves():
    rows = cases_of(Difficulty.EASY, 4000, seed=9)
    neutral = SimulatedHuman("n", seed=9, config=HumanConfig(noise=0.0))
    lenient = SimulatedHuman("l", seed=9, config=HumanConfig(
        noise=0.0, bias_toward=Decision.APPROVE, bias_strength=0.2))
    approvals = lambda h: sum(h.decide(r).decision is Decision.APPROVE for r in rows)
    assert approvals(lenient) > approvals(neutral)
    # bias only pushes toward the target: truth=APPROVE cases are never changed
    assert all(lenient.decide(r).decision is Decision.APPROVE for r in rows if r.truth is Decision.APPROVE)


def test_tool_call_matches_the_human_decision():
    h = SimulatedHuman("h1", seed=6, config=HumanConfig(noise=0.3))
    for r in cases_of(Difficulty.AMBIGUOUS, 300):
        d = h.decide(r)
        assert d.tool_call == tool_call_for(r.case, d.decision)
        assert d.case_id == r.case.case_id and d.human_id == "h1"


def test_config_validation():
    with pytest.raises(ValueError):
        HumanConfig(noise=1.5)
    with pytest.raises(ValueError):
        HumanConfig(bias_strength=0.3)  # bias needs a direction