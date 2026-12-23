import numpy as np
import pytest

from rollout.montecarlo import first_sprt_promotion, sprt_crossings
from rollout.sprt import SequentialTest, SprtConfig, Verdict
from rollout.stats import zero_event_upper_bound

SPEC = SprtConfig(p0=0.85, p1=0.92, alpha=0.05, beta=0.10)    # the worked example in the design doc


def run(test, outcomes):
    for ok in outcomes:
        test.update(ok)
    return test


def test_steps_and_boundaries_match_the_worked_example():
    assert abs(SPEC.success_step - 0.079) < 1e-3
    assert abs(SPEC.failure_step - (-0.629)) < 1e-3
    assert abs(SPEC.accept_bound - 2.89) < 1e-2
    assert abs(SPEC.reject_bound - (-2.25)) < 1e-2


def test_a_clean_run_needs_37_consecutive_successes_so_a_lucky_streak_of_10_cannot_promote():
    t = run(SequentialTest(SPEC), [True] * 10)
    assert t.verdict is Verdict.CONTINUE
    assert run(SequentialTest(SPEC), [True] * 36).verdict is Verdict.CONTINUE
    t37 = run(SequentialTest(SPEC), [True] * 37)
    assert t37.verdict is Verdict.ACCEPT and t37.n == 37


def test_a_run_of_failures_rejects():
    assert run(SequentialTest(SPEC), [False] * 3).verdict is Verdict.CONTINUE
    t = run(SequentialTest(SPEC), [False] * 4)
    assert t.verdict is Verdict.REJECT and t.n == 4


def test_a_decision_is_final():
    t = run(SequentialTest(SPEC), [True] * 37)
    llr, n = t.llr, t.n
    for ok in (False, False, False, False, False):
        assert t.update(ok) is Verdict.ACCEPT
    assert (t.llr, t.n) == (llr, n)


def test_log_likelihood_ratio_moves_the_right_way():
    t = SequentialTest(SPEC)
    t.update(True)
    assert t.llr > 0
    t.update(False)
    assert t.llr < SPEC.success_step


def test_vectorised_sprt_matches_the_one_case_at_a_time_test():
    cfg = SprtConfig()
    outcomes = np.random.default_rng(3).random((300, 600)) < 0.78
    accept, reject = sprt_crossings(outcomes, cfg)
    promoted = first_sprt_promotion(outcomes, cfg)
    for row, a, r, pr in zip(outcomes, accept, reject, promoted):
        t = SequentialTest(cfg)
        for ok in row:
            if t.update(bool(ok)) is not Verdict.CONTINUE:
                break
        if t.verdict is Verdict.ACCEPT:
            assert pr == t.n == a
        elif t.verdict is Verdict.REJECT:
            assert pr == 0 and r == t.n
        else:
            assert pr == 0 and a == 0 and r == 0
    assert 0 < (promoted > 0).sum() < 300                       # not a trivial comparison


def test_error_rates_stay_within_the_design_targets():
    cfg = SprtConfig(p0=0.70, p1=0.80, alpha=0.05, beta=0.10)
    rng = np.random.default_rng(11)
    at_p0 = first_sprt_promotion(rng.random((4000, 1500)) < 0.70, cfg) > 0
    at_p1 = first_sprt_promotion(rng.random((4000, 1500)) < 0.80, cfg) > 0
    assert at_p0.mean() < cfg.alpha + 0.015                     # false promotion at the unacceptable rate
    assert at_p1.mean() > 1 - cfg.beta - 0.02                   # power at the acceptable rate


def test_sprt_decides_much_sooner_than_a_fixed_look_gate_for_a_clearly_good_agent():
    cfg = SprtConfig()
    first = first_sprt_promotion(np.random.default_rng(5).random((1000, 600)) < 0.90, cfg)
    assert (first > 0).mean() > 0.99 and np.median(first[first > 0]) < 100


def test_config_validation():
    with pytest.raises(ValueError):
        SprtConfig(p0=0.8, p1=0.7)
    with pytest.raises(ValueError):
        SprtConfig(alpha=0.6)


# ---- rule of three (zero events never proves safety, it only bounds it) -------------------
def test_zero_event_bound_matches_the_design_docs_table():
    assert zero_event_upper_bound(300) < 0.01
    assert zero_event_upper_bound(600) < 0.005
    assert zero_event_upper_bound(3000) < 0.001


def test_rule_of_three_is_a_good_approximation_and_edge_cases_are_handled():
    for n in (100, 300, 1000):
        assert abs(zero_event_upper_bound(n) - 3 / n) / (3 / n) < 0.05
    assert zero_event_upper_bound(0) == 1.0
    assert zero_event_upper_bound(10) > zero_event_upper_bound(100)
    with pytest.raises(ValueError):
        zero_event_upper_bound(10, confidence=1.0)