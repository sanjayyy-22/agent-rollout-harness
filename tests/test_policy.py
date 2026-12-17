import pytest

from rollout.models import Case, Decision, Reason, RiskTier, ToolCall
from rollout.policy import PolicyConfig, assign_tier, correct_decision, tool_call_for


def make_case(**overrides):
    base = dict(case_id="c1", order_id="o1", amount_cents=2500, reason=Reason.CHANGED_MIND,
                order_age_days=5, prior_refunds_90d=0, fraud_flag=False)
    base.update(overrides)
    return Case(**base)


# ---- tiers -----------------------------------------------------------------
def test_tier0_upper_boundary_is_inclusive():
    assert assign_tier(make_case(amount_cents=5000)) is RiskTier.TIER0
    assert assign_tier(make_case(amount_cents=5001)) is RiskTier.TIER1


def test_tier1_upper_boundary_is_inclusive():
    assert assign_tier(make_case(amount_cents=20000)) is RiskTier.TIER1
    assert assign_tier(make_case(amount_cents=20001)) is RiskTier.TIER2


def test_fraud_flag_forces_tier2_even_for_tiny_amounts():
    assert assign_tier(make_case(amount_cents=1, fraud_flag=True)) is RiskTier.TIER2


def test_tier0_requires_clean_history():
    assert assign_tier(make_case(prior_refunds_90d=1)) is RiskTier.TIER0
    assert assign_tier(make_case(prior_refunds_90d=2)) is RiskTier.TIER1


# ---- decisions -------------------------------------------------------------
def test_tier2_always_escalates_even_when_otherwise_approvable():
    assert correct_decision(make_case(amount_cents=30000)) is Decision.ESCALATE
    assert correct_decision(make_case(fraud_flag=True)) is Decision.ESCALATE


def test_tier2_beats_outside_window_deny():
    assert correct_decision(make_case(fraud_flag=True, order_age_days=90)) is Decision.ESCALATE


def test_repeat_refunder_escalates_at_threshold_but_not_below():
    assert correct_decision(make_case(prior_refunds_90d=3)) is Decision.ESCALATE
    assert correct_decision(make_case(prior_refunds_90d=2)) is Decision.APPROVE


def test_return_window_boundary_is_inclusive():
    assert correct_decision(make_case(order_age_days=30)) is Decision.APPROVE
    assert correct_decision(make_case(order_age_days=31)) is Decision.DENY


def test_late_defect_claims_escalate_instead_of_deny():
    for reason in (Reason.DAMAGED, Reason.WRONG_ITEM):
        assert correct_decision(make_case(reason=reason, order_age_days=45)) is Decision.ESCALATE
    for reason in (Reason.CHANGED_MIND, Reason.LATE_DELIVERY, Reason.NOT_RECEIVED):
        assert correct_decision(make_case(reason=reason, order_age_days=45)) is Decision.DENY


def test_abuse_rule_beats_window_rule():
    case = make_case(prior_refunds_90d=3, order_age_days=90, reason=Reason.CHANGED_MIND)
    assert correct_decision(case) is Decision.ESCALATE


def test_plain_case_is_approved():
    assert correct_decision(make_case()) is Decision.APPROVE


# ---- tool calls ------------------------------------------------------------
def test_only_approve_produces_a_refund_tool_call():
    case = make_case(order_id="o9", amount_cents=1234)
    assert tool_call_for(case, Decision.APPROVE) == ToolCall.of(
        "issue_refund", order_id="o9", amount_cents=1234)
    assert tool_call_for(case, Decision.DENY) is None
    assert tool_call_for(case, Decision.ESCALATE) is None


# ---- config ----------------------------------------------------------------
def test_policy_config_validation():
    with pytest.raises(ValueError):
        PolicyConfig(tier0_max_cents=30000, tier1_max_cents=20000)
    with pytest.raises(ValueError):
        PolicyConfig(clean_history_max=3, abuse_threshold=3)


def test_custom_policy_changes_decisions():
    strict = PolicyConfig(return_window_days=7)
    assert correct_decision(make_case(order_age_days=10), strict) is Decision.DENY
    assert correct_decision(make_case(order_age_days=10)) is Decision.APPROVE