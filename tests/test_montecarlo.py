import contextlib
import io

import numpy as np
import pytest

from rollout.cli import main
from rollout.controller import GateConfig, Observation, Stage, StageController, Transition
from rollout.models import RiskTier
from rollout.montecarlo import (DEFAULT_RULES, DEFAULT_SPRT, NAIVE, WILSON_PEEK, WILSON_PLANNED, GateRule,
                                detection_experiment, first_promotion, format_evaluation,
                                make_agent, promotion_experiment, stages_at, wilson_lower_vec)
from rollout.stats import wilson_interval


def streams(p=0.8, rollouts=300, horizon=800, seed=0):
    return np.random.default_rng(seed).random((rollouts, horizon)) < p


# ---- the vectorised maths ----------------------------------------------------------
def test_vectorised_wilson_lower_matches_the_scalar_implementation():
    for n in (1, 5, 50, 200):
        k = np.arange(0, n + 1)
        fast = wilson_lower_vec(k, np.full_like(k, n))
        slow = [wilson_interval(int(kk), n)[0] for kk in k]
        assert np.allclose(fast, slow, atol=1e-12)


def test_first_promotion_for_perfect_and_hopeless_streams():
    perfect = np.ones((2, 600), dtype=bool)
    hopeless = np.zeros((2, 600), dtype=bool)
    assert first_promotion(perfect, NAIVE).tolist() == [50, 50]
    assert first_promotion(perfect, WILSON_PLANNED).tolist() == [300, 300]
    assert first_promotion(perfect, WILSON_PEEK).tolist() == [300, 300]
    for rule in DEFAULT_RULES:
        assert first_promotion(hopeless, rule).tolist() == [0, 0]


def test_planned_looks_are_a_subset_of_peeking_on_the_same_streams():
    outcomes = streams(p=0.77, rollouts=400, horizon=1000)
    planned = first_promotion(outcomes, WILSON_PLANNED) > 0
    peek = first_promotion(outcomes, WILSON_PEEK) > 0
    assert (planned & ~peek).sum() == 0            # planned promotes => peeking promotes
    assert peek.sum() >= planned.sum()


# ---- the fast evaluator agrees with the real controller ------------------------------
def controller_first_promotion(row, gates):
    c = StageController(gates)
    for i, agree in enumerate(row, start=1):
        out = c.observe(Observation(i, RiskTier.TIER0, bool(agree), False))
        if out and out[0].to_stage is Stage.COPILOT:
            return i
    return 0


def test_vectorised_gate_reproduces_the_real_stage_controller():
    outcomes = streams(p=0.78, rollouts=60, horizon=900, seed=5)
    for rule, gates in ((WILSON_PLANNED, GateConfig()), (WILSON_PEEK, GateConfig(look_every=1))):
        fast = first_promotion(outcomes, rule)
        slow = [controller_first_promotion(row, gates) for row in outcomes]
        assert fast.tolist() == slow
        assert 0 < sum(x > 0 for x in slow) < 60     # the comparison is not trivial


def test_rule_validation():
    with pytest.raises(ValueError):
        GateRule("x", "median", 10, 0.5, 1)
    with pytest.raises(ValueError):
        GateRule("x", "point", 0, 0.5, 1)


# ---- the experiment -----------------------------------------------------------------
def test_promotion_experiment_is_reproducible_and_seed_sensitive():
    kwargs = dict(p_values=(0.7, 0.8), rollouts=200, horizon=600)
    a = promotion_experiment(seed=3, **kwargs)
    assert a == promotion_experiment(seed=3, **kwargs)
    assert a != promotion_experiment(seed=4, **kwargs)
    assert len(a) == len(DEFAULT_RULES) * 2


def test_gate_comparison_tells_the_expected_story():
    res = {(r.rule, r.p_true): r for r in promotion_experiment(
        p_values=(0.65, 0.70, 0.85), rollouts=600, horizon=1000, seed=2)}
    for rule in ("naive", "wilson-peek", "wilson-planned"):          # more power as quality rises
        assert res[(rule, 0.65)].rate <= res[(rule, 0.70)].rate + 0.02 <= res[(rule, 0.85)].rate + 0.02
    assert res[("naive", 0.70)].rate > 0.25                          # naive gate is easily fooled
    assert res[("wilson-planned", 0.70)].rate < 0.02                 # the real gate is not
    assert res[("wilson-planned", 0.85)].rate > 0.95                 # ... and still has power
    assert res[("wilson-planned", 0.85)].interval[0] < res[("wilson-planned", 0.85)].rate


# ---- detection ----------------------------------------------------------------------
def test_stages_at_replays_transitions_up_to_an_index():
    trs = [Transition(300, RiskTier.TIER1, Stage.SHADOW, Stage.COPILOT, "up"),
           Transition(1020, RiskTier.TIER1, Stage.COPILOT, Stage.SHADOW, "down")]
    assert stages_at(trs, 299)[RiskTier.TIER1] is Stage.SHADOW
    assert stages_at(trs, 300)[RiskTier.TIER1] is Stage.COPILOT
    assert stages_at(trs, 1019)[RiskTier.TIER1] is Stage.COPILOT
    assert stages_at(trs, 1020)[RiskTier.TIER1] is Stage.SHADOW
    assert stages_at(trs, 5000)[RiskTier.TIER0] is Stage.SHADOW


def test_unknown_drift_kind_rejected():
    with pytest.raises(ValueError):
        make_agent("bogus", 1, 100)


def test_unsafe_degradation_is_detected_quickly():
    d = detection_experiment("unsafe", rollouts=6, seed=1)
    assert d.exposed == 6 and d.detected == 6 and d.false_alarms == 0
    assert all(0 < x <= 600 for x in d.delays) and d.median_delay < 150


def test_quality_only_degradation_is_detected_statistically_and_more_slowly():
    unsafe = detection_experiment("unsafe", rollouts=6, seed=1)
    quality = detection_experiment("quality", rollouts=6, seed=1)
    assert quality.detected == quality.exposed == 6
    assert quality.median_delay > unsafe.median_delay


def test_healthy_agent_control_run_has_no_false_alarms_on_these_seeds():
    d = detection_experiment("healthy", rollouts=6, seed=1)
    assert d.false_alarms == 0 and d.delays == ()


# ---- reporting and CLI ----------------------------------------------------------------
def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_report_contains_both_tables():
    promos = promotion_experiment(p_values=(0.7, 0.85), rollouts=100, horizon=500)
    dets = [detection_experiment("unsafe", rollouts=2, seed=1)]
    text = format_evaluation(promos, dets, horizon=500, degrade_at=1500, follow_up=600)
    assert "BAD agent" in text and "good agent" in text and "naive" in text
    assert "median delay" in text and "unsafe" in text


def test_cli_evaluate_runs_end_to_end_with_small_settings():
    code, out, _ = run_cli("evaluate", "--rollouts", "100", "--horizon", "600",
                           "--detect-rollouts", "2", "--seed", "1")
    assert code == 0 and "wilson-planned" in out and "false alarms" in out


def test_cli_evaluate_rejects_non_positive_settings():
    code, _, err = run_cli("evaluate", "--rollouts", "0")
    assert code == 2 and "must be positive" in err

def test_sprt_column_is_optional_and_tells_the_expected_story():
    plain = promotion_experiment(p_values=(0.7,), rollouts=100, horizon=500)
    assert {r.rule for r in plain} == {"naive", "wilson-peek", "wilson-planned"}
    res = {(r.rule, r.p_true): r for r in promotion_experiment(
        p_values=(0.70, 0.85), rollouts=800, horizon=1000, seed=2, sprt=DEFAULT_SPRT)}
    assert res[("sprt", 0.70)].rate < 0.08                              # near its alpha = 5%
    assert res[("sprt", 0.85)].rate > 0.97
    assert res[("sprt", 0.85)].median_index < res[("wilson-planned", 0.85)].median_index