import contextlib
import io

from rollout.agent import RuleBasedAgent
from rollout.cli import main
from rollout.controller import Stage
from rollout.copilot import CopilotConfig, ReviewerConfig
from rollout.models import RiskTier
from rollout.runner import run_rollout
from rollout.scenarios import SCENARIOS

BASELINE = SCENARIOS["baseline"]
T0, T1 = RiskTier.TIER0, RiskTier.TIER1


def run(vigilance=0.95, seed_rate=0.10, n=3000, seed=1):
    cfg = CopilotConfig(seed_rate=seed_rate, reviewer=ReviewerConfig(vigilance=vigilance))
    return run_rollout(BASELINE, seed, n, RuleBasedAgent(), copilot=cfg)


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_careful_reviewer_earns_a_tier_its_canary_promotion_deterministically():
    a, b = run(), run()
    assert a.transitions == b.transitions
    story = [(t.index, t.tier, t.to_stage) for t in a.transitions]
    # Pinned for reproducibility: same seed, same story.
    assert story[:3] == [(300, T1, Stage.COPILOT), (750, T1, Stage.CANARY), (1250, T0, Stage.COPILOT)]
    assert "seeded bad drafts" in a.transitions[1].reason


def test_rubber_stamping_reviewer_is_never_enough_for_canary():
    lazy = run(vigilance=0.5)
    assert all(t.to_stage is not Stage.CANARY for t in lazy.transitions)
    s = lazy.status(T1)
    assert s.stage is Stage.COPILOT and any("rubber-stamping" in b for b in s.blockers)


def test_lazy_review_inflates_the_approval_rate_on_the_same_cases():
    careful, lazy = run().status(T0), run(vigilance=0.5).status(T0)
    assert careful.stage is lazy.stage is Stage.COPILOT and careful.reviewed == lazy.reviewed
    assert lazy.unedited / lazy.reviewed > careful.unedited / careful.reviewed
    assert lazy.caught / lazy.seeded < careful.caught / careful.seeded


def test_no_seeded_drafts_means_no_path_to_canary():
    c = run(seed_rate=0.0)
    s = c.status(T1)
    assert s.stage is Stage.COPILOT and s.seeded == 0
    assert any("needs >= 25 seeded bad drafts reviewed (have 0)" in b for b in s.blockers)


def test_without_copilot_config_no_review_evidence_is_collected():
    c = run_rollout(BASELINE, 1, 2000, RuleBasedAgent())
    assert all(c.status(t).reviewed == 0 and c.status(t).seeded == 0 for t in RiskTier)
    assert all(t.to_stage is not Stage.CANARY for t in c.transitions)


def test_cli_copilot_run_shows_review_metrics_and_canary_promotion():
    code, out, _ = run_cli("run", "--seed", "1", "--n", "3000", "--copilot")
    assert code == 0
    assert "co-pilot  -> canary" in out and "co-pilot review:" in out and "seeded bad drafts" in out


def test_cli_lazy_reviewer_is_flagged_as_possible_rubber_stamping():
    code, out, _ = run_cli("run", "--seed", "1", "--n", "3000", "--copilot", "--reviewer-vigilance", "0.5")
    assert code == 0 and "rubber-stamping" in out and "-> canary" not in out


def test_cli_rejects_out_of_range_reviewer_settings():
    assert run_cli("run", "--copilot", "--reviewer-vigilance", "1.5")[0] == 2
    assert run_cli("run", "--copilot", "--seed-rate", "1.0")[0] == 2