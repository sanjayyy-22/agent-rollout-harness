from rollout.explain import (FAIL, PASS, PENDING, _bounds, format_explanation, gate_checks,
                             samples_to_clear_lower, samples_to_clear_upper)
from rollout.models import RiskTier, to_jsonable
from rollout.runspec import RunSpec

_CACHE = {}


def controller(key, spec):
    if key not in _CACHE:
        _CACHE[key] = spec.execute().controller
    return _CACHE[key]


def shadow_early():
    return controller("shadow", RunSpec(seed=1, n=150))


def copilot_run():
    return controller("copilot", RunSpec(seed=1, n=3000, copilot=True))


def canary_run():
    return controller("canary", RunSpec(seed=1, n=8000, canary=True))


def degraded_run():
    return controller("degraded", RunSpec(seed=1, n=7000, canary=True, agent="degrading", degrade_at=6000))


def killed_run():
    return controller("killed", RunSpec(seed=1, n=1500, copilot=True, kill_at=1000))


def checks_for(c, tier):
    return gate_checks(to_jsonable(c.status(tier)), to_jsonable(c.gates), c.killed)


# ---- estimators ---------------------------------------------------------------------------
def test_samples_to_clear_lower_is_the_smallest_n_that_works():
    for rate, target in [(0.9, 0.75), (0.82, 0.80), (0.95, 0.80)]:
        n = samples_to_clear_lower(rate, target)
        assert _bounds(rate, n)[0] >= target > _bounds(rate, n - 1)[0]


def test_samples_to_clear_upper_is_the_smallest_n_that_works():
    for rate, ceiling in [(0.10, 0.20), (0.05, 0.10), (0.15, 0.20)]:
        n = samples_to_clear_upper(rate, ceiling)
        assert _bounds(rate, n)[1] <= ceiling < _bounds(rate, n - 1)[1]


def test_a_rate_that_never_clears_the_bar_gives_none():
    assert samples_to_clear_lower(0.75, 0.75) is None and samples_to_clear_lower(0.6, 0.75) is None
    assert samples_to_clear_upper(0.2, 0.2) is None and samples_to_clear_upper(0.3, 0.2) is None


def test_the_closer_the_rate_is_to_the_bar_the_more_evidence_is_needed():
    assert samples_to_clear_lower(0.78, 0.75) > samples_to_clear_lower(0.85, 0.75) > \
        samples_to_clear_lower(0.95, 0.75)


# ---- checks agree with the controller itself ------------------------------------------------
def test_a_check_fails_exactly_when_the_controller_reports_a_blocker():
    for c in (shadow_early(), copilot_run(), canary_run(), degraded_run(), killed_run()):
        for tier in RiskTier:
            status = c.status(tier)
            if status.stage.value == "autonomous":
                assert not any(k.state == FAIL for k in checks_for(c, tier))
                continue
            failing = any(k.state == FAIL for k in checks_for(c, tier))
            assert failing == bool(status.blockers), (tier, status.stage, status.blockers)


def test_every_failing_check_with_a_rate_explains_what_would_help():
    checks = checks_for(copilot_run(), RiskTier.TIER0)
    catch = next(k for k in checks if k.name == "reviewer catch rate")
    assert catch.state == FAIL and "rubber-stamping" in catch.detail
    assert "more seeded drafts" in catch.remedy and "82.8%" in catch.remedy


def test_pending_checks_wait_for_enough_data():
    states = {k.name: k.state for k in checks_for(shadow_early(), RiskTier.TIER0)}
    assert states["evidence"] == FAIL and states["agreement lower bound"] == PENDING


def test_capped_tier_and_kill_switch_are_explained():
    capped = checks_for(copilot_run(), RiskTier.TIER2)
    assert [(k.name, k.state) for k in capped] == [("tier cap", FAIL)]
    killed = checks_for(killed_run(), RiskTier.TIER1)
    assert killed[0].name == "kill switch" and killed[0].state == FAIL


def test_a_promoted_tier_with_good_evidence_shows_passing_checks():
    checks = checks_for(canary_run(), RiskTier.TIER1)                       # tier 1 is Autonomous
    assert [(k.name, k.state) for k in checks] == [("final stage", PASS)]


# ---- formatting --------------------------------------------------------------------------------
def test_formatted_explanation_is_readable():
    c = copilot_run()
    text = format_explanation(1, to_jsonable(c.status(RiskTier.TIER0)), to_jsonable(c.gates))
    assert text.startswith("tier0  co-pilot  (blocked)")
    assert "[ pass  ]" in text and "[ FAIL  ]" in text and "-> about" in text
    assert "evidence: 344 drafts reviewed" in text