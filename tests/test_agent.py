import pytest

from rollout.agent import AgentConfig, RuleBasedAgent
from rollout.generator import CaseGenerator, GeneratorConfig
from rollout.models import Case, Decision, Difficulty, Proposal, Reason, RiskTier
from rollout.policy import tool_call_for


def make_case(**overrides):
    base = dict(case_id="c1", order_id="o1", amount_cents=2500, reason=Reason.CHANGED_MIND,
                order_age_days=5, prior_refunds_90d=0, fraud_flag=False)
    base.update(overrides)
    return Case(**base)


def rows(n=3000, seed=1, mix=(0.6, 0.3, 0.1)):
    return list(CaseGenerator(seed, GeneratorConfig(mix=mix)).cases(n))


def agreement(agent, labeled):
    return sum(agent.propose(lc.case).decision is lc.truth for lc in labeled) / len(labeled)


def test_proposal_validates_confidence_and_costs():
    with pytest.raises(ValueError):
        Proposal("c1", "v", Decision.APPROVE, None, confidence=1.5, latency_ms=1, cost_usd=0)
    with pytest.raises(ValueError):
        Proposal("c1", "v", Decision.APPROVE, None, confidence=0.5, latency_ms=-1, cost_usd=0)


def test_proposals_are_deterministic():
    a, b = RuleBasedAgent(), RuleBasedAgent()
    assert [a.propose(lc.case) for lc in rows(300)] == [b.propose(lc.case) for lc in rows(300)]


def test_default_agent_is_perfect_on_easy_cases():
    assert agreement(RuleBasedAgent(), rows(2000, mix=(1.0, 0.0, 0.0))) == 1.0


def test_default_agent_has_a_known_gap_on_late_defect_claims():
    case = make_case(reason=Reason.DAMAGED, order_age_days=45)  # policy says ESCALATE
    assert RuleBasedAgent().propose(case).decision is Decision.DENY


def test_fully_informed_agent_matches_policy_exactly():
    """Sanity check that the agent's own rules re-implement the policy faithfully."""
    full = RuleBasedAgent(AgentConfig(knows_late_defect_rule=True))
    assert agreement(full, rows(4000)) == 1.0


def test_blind_spots_reduce_agreement_on_ambiguous_cases():
    ambiguous = rows(2000, mix=(0.0, 1.0, 0.0))
    full = RuleBasedAgent(AgentConfig(knows_late_defect_rule=True))
    default = RuleBasedAgent()
    blind = RuleBasedAgent(AgentConfig(knows_abuse_rule=False))
    assert agreement(full, ambiguous) == 1.0
    assert agreement(default, ambiguous) < 1.0
    assert agreement(blind, ambiguous) < agreement(default, ambiguous)


def test_stale_window_policy_causes_disagreement_at_the_boundary():
    stale = RuleBasedAgent(AgentConfig(window_days=28, knows_late_defect_rule=True))
    assert stale.propose(make_case(order_age_days=29)).decision is Decision.DENY   # truth: APPROVE
    assert stale.propose(make_case(order_age_days=28)).decision is Decision.APPROVE


def test_agent_never_proposes_a_refund_for_tier2_cases_without_random_errors():
    for config in (AgentConfig(), AgentConfig(knows_abuse_rule=False),
                   AgentConfig(window_days=10), AgentConfig(knows_late_defect_rule=True)):
        agent = RuleBasedAgent(config)
        for lc in rows(2000, seed=7):
            if lc.tier is RiskTier.TIER2:
                assert agent.propose(lc.case).decision is Decision.ESCALATE


def test_tool_call_matches_decision():
    agent = RuleBasedAgent()
    for lc in rows(300):
        p = agent.propose(lc.case)
        assert p.tool_call == tool_call_for(lc.case, p.decision)


def test_confidence_is_lower_near_boundaries():
    agent = RuleBasedAgent()
    clear = agent.propose(make_case(order_age_days=5)).confidence
    near_window = agent.propose(make_case(order_age_days=30)).confidence
    late_defect = agent.propose(make_case(order_age_days=45, reason=Reason.DAMAGED)).confidence
    assert 0.0 <= late_defect < near_window < clear <= 1.0


def test_error_rate_zero_never_flips_and_positive_rate_matches_configured():
    easy = rows(4000, mix=(1.0, 0.0, 0.0))
    assert agreement(RuleBasedAgent(AgentConfig(knows_late_defect_rule=True)), easy) == 1.0
    noisy = RuleBasedAgent(AgentConfig(knows_late_defect_rule=True, error_rate=0.2, seed=3))
    assert abs((1 - agreement(noisy, easy)) - 0.2) < 0.03


def test_error_flips_are_deterministic_per_case():
    noisy = RuleBasedAgent(AgentConfig(error_rate=0.3, seed=9))
    labeled = rows(200)
    assert [noisy.propose(lc.case) for lc in labeled] == [noisy.propose(lc.case) for lc in reversed(labeled)][::-1]


def test_config_validation():
    with pytest.raises(ValueError):
        AgentConfig(error_rate=1.1)
    with pytest.raises(ValueError):
        AgentConfig(window_days=0)