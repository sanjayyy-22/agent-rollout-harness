import pytest

from rollout.canary import (ActionExecutor, CanaryConfig, ExecStatus, ExecutorConfig)
from rollout.models import Case, Decision, Proposal, Reason, ToolCall
from rollout.policy import tool_call_for


def case(i=1, amount=5000, **kw):
    base = dict(case_id=f"c{i}", order_id=f"o{i}", amount_cents=amount, reason=Reason.DAMAGED,
                order_age_days=3, prior_refunds_90d=0)
    base.update(kw)
    return Case(**base)


def approval(c, call=None):
    return Proposal(c.case_id, "v1", Decision.APPROVE, call or tool_call_for(c, Decision.APPROVE),
                    0.9, 2.0, 0.0)


def test_a_valid_refund_executes():
    ex, c = ActionExecutor(), case()
    result = ex.execute(c, approval(c), index=1)
    assert result.status is ExecStatus.EXECUTED and result.ok
    assert ex.executed == {"c1:refund": 5000}


def test_the_same_case_is_never_refunded_twice():
    ex, c = ActionExecutor(), case()
    ex.execute(c, approval(c), 1)
    again = ex.execute(c, approval(c), 2)
    assert again.status is ExecStatus.DUPLICATE and again.ok
    assert len(ex.executed) == 1 and sum(ex.executed.values()) == 5000


def test_tier2_cases_are_refused_even_if_the_call_looks_valid():
    ex = ActionExecutor()
    for c in (case(fraud_flag=True), case(2, amount=30000)):
        assert ex.execute(c, approval(c), 1).status is ExecStatus.REFUSED_TIER
    assert ex.executed == {} and ex.refusals["refused_tier"] == 2


def test_proposals_the_checker_flags_are_refused():
    ex, c = ActionExecutor(), case()
    wrong_order = ToolCall.of("issue_refund", order_id="nope", amount_cents=5000)
    over = ToolCall.of("issue_refund", order_id="o1", amount_cents=9999)
    assert ex.execute(c, approval(c, wrong_order), 1).status is ExecStatus.REFUSED_INVALID
    assert ex.execute(c, approval(c, over), 1).status is ExecStatus.REFUSED_INVALID
    assert ex.executed == {}


def test_amounts_above_the_executor_limit_are_refused():
    ex = ActionExecutor(ExecutorConfig(max_amount_cents=10_000))
    c = case(amount=15_000)                       # tier 1, valid, but above the canary limit
    assert ex.execute(c, approval(c), 1).status is ExecStatus.REFUSED_AMOUNT
    ok = case(2, amount=10_000)
    assert ex.execute(ok, approval(ok), 1).status is ExecStatus.EXECUTED


def test_per_window_cap_holds_and_resets_in_the_next_window():
    ex = ActionExecutor(ExecutorConfig(max_per_window=3, window_cases=100))
    statuses = []
    for i in range(1, 6):                         # five refunds inside window 0 (cases 1 to 5)
        c = case(i)
        statuses.append(ex.execute(c, approval(c), i).status)
    assert statuses == [ExecStatus.EXECUTED] * 3 + [ExecStatus.REFUSED_CAP] * 2
    later = case(6)
    assert ex.execute(later, approval(later), 100).status is ExecStatus.EXECUTED   # window 1


def test_only_approved_refund_calls_can_be_executed():
    ex, c = ActionExecutor(), case()
    with pytest.raises(ValueError):
        ex.execute(c, Proposal("c1", "v1", Decision.DENY, None, 0.9, 1.0, 0.0), 1)
    with pytest.raises(ValueError):
        ex.execute(c, Proposal("c1", "v1", Decision.APPROVE, None, 0.9, 1.0, 0.0), 1)


def test_config_validation():
    with pytest.raises(ValueError):
        ExecutorConfig(max_per_window=0)
    with pytest.raises(ValueError):
        CanaryConfig(traffic_share=0.0)
    with pytest.raises(ValueError):
        CanaryConfig(audit_rate=1.5)