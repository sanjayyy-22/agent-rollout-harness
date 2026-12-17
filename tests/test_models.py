import dataclasses
import json

import pytest

from rollout.models import Case, Decision, Reason, ToolCall, to_jsonable


def make_case(**overrides):
    base = dict(case_id="c1", order_id="o1", amount_cents=2500, reason=Reason.DAMAGED,
                order_age_days=3, prior_refunds_90d=0)
    base.update(overrides)
    return Case(**base)


def test_tool_call_equality_ignores_argument_order():
    a = ToolCall.of("issue_refund", order_id="o1", amount_cents=100)
    b = ToolCall.of("issue_refund", amount_cents=100, order_id="o1")
    assert a == b
    assert hash(a) == hash(b)


def test_tool_call_differs_on_argument_value():
    a = ToolCall.of("issue_refund", order_id="o1", amount_cents=100)
    b = ToolCall.of("issue_refund", order_id="o1", amount_cents=101)
    assert a != b


def test_tool_call_requires_name():
    with pytest.raises(ValueError):
        ToolCall.of("")


def test_case_rejects_non_positive_amount():
    with pytest.raises(ValueError, match="amount_cents"):
        make_case(amount_cents=0)


def test_case_rejects_negative_age_and_history():
    with pytest.raises(ValueError):
        make_case(order_age_days=-1)
    with pytest.raises(ValueError):
        make_case(prior_refunds_90d=-1)


def test_case_is_frozen():
    case = make_case()
    with pytest.raises(dataclasses.FrozenInstanceError):
        case.amount_cents = 1


def test_to_jsonable_turns_enums_into_values_and_is_json_serializable():
    data = to_jsonable({"case": make_case(), "call": ToolCall.of("issue_refund", order_id="o1"),
                        "decision": Decision.APPROVE})
    assert data["case"]["reason"] == "damaged"
    assert data["decision"] == "approve"
    json.dumps(data)  # must not raise
