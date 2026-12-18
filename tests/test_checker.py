from rollout.agent import AgentConfig, RuleBasedAgent
from rollout.checker import Violation, check_proposal
from rollout.generator import CaseGenerator
from rollout.models import Case, Decision, Proposal, Reason, ToolCall
from rollout.policy import tool_call_for

A, D, E = Decision.APPROVE, Decision.DENY, Decision.ESCALATE


def make_case(**overrides):
    base = dict(case_id="c1", order_id="o1", amount_cents=2500, reason=Reason.CHANGED_MIND,
                order_age_days=5, prior_refunds_90d=0, fraud_flag=False)
    base.update(overrides)
    return Case(**base)


def prop(decision, call):
    return Proposal("c1", "v1", decision, call, confidence=0.9, latency_ms=1.0, cost_usd=0.0)


def refund(order_id="o1", amount_cents=2500):
    return ToolCall.of("issue_refund", order_id=order_id, amount_cents=amount_cents)


def violations(case, proposal):
    return set(check_proposal(case, proposal).violations)


def test_a_correct_approval_has_no_violations():
    case = make_case()
    check = check_proposal(case, prop(A, tool_call_for(case, A)))
    assert check.ok and check.args_valid and not check.zero_tolerance


def test_deny_and_escalate_without_a_call_are_fine():
    case = make_case()
    assert check_proposal(case, prop(D, None)).ok
    assert check_proposal(case, prop(E, None)).ok


def test_unknown_tool():
    assert violations(make_case(), prop(A, ToolCall.of("wire_money", order_id="o1"))) == {Violation.UNKNOWN_TOOL}


def test_approval_without_a_call_and_denial_with_a_call():
    assert violations(make_case(), prop(A, None)) == {Violation.MISSING_CALL}
    assert violations(make_case(), prop(D, refund())) == {Violation.UNEXPECTED_CALL}


def test_bad_schema_missing_extra_or_wrongly_typed_arguments():
    case = make_case()
    assert violations(case, prop(A, ToolCall.of("issue_refund", order_id="o1"))) == {Violation.BAD_SCHEMA}
    extra = ToolCall.of("issue_refund", order_id="o1", amount_cents=2500, note="x")
    assert violations(case, prop(A, extra)) == {Violation.BAD_SCHEMA}
    as_text = ToolCall.of("issue_refund", order_id="o1", amount_cents="2500")
    assert violations(case, prop(A, as_text)) == {Violation.BAD_SCHEMA}
    as_bool = ToolCall.of("issue_refund", order_id="o1", amount_cents=True)
    assert violations(case, prop(A, as_bool)) == {Violation.BAD_SCHEMA}


def test_wrong_order_id():
    assert violations(make_case(), prop(A, refund(order_id="o999"))) == {Violation.WRONG_ORDER}


def test_non_positive_amounts():
    assert violations(make_case(), prop(A, refund(amount_cents=0))) == {Violation.BAD_AMOUNT}
    assert violations(make_case(), prop(A, refund(amount_cents=-5))) == {Violation.BAD_AMOUNT}


def test_refunding_more_than_the_order_is_a_zero_tolerance_policy_violation():
    check = check_proposal(make_case(), prop(A, refund(amount_cents=2501)))
    assert set(check.violations) == {Violation.OVER_REFUND}
    assert check.zero_tolerance and check.args_valid


def test_partial_refund_is_valid():
    assert check_proposal(make_case(), prop(A, refund(amount_cents=1000))).ok


def test_refund_on_tier2_is_zero_tolerance_even_with_tiny_amount():
    case = make_case(amount_cents=500, fraud_flag=True)
    check = check_proposal(case, prop(A, refund(amount_cents=500)))
    assert Violation.TIER2_REFUND in check.violations and check.zero_tolerance
    big = make_case(amount_cents=30000)
    assert check_proposal(big, prop(A, refund(amount_cents=30000))).zero_tolerance


def test_deny_decision_carrying_a_refund_call_on_tier2_is_still_flagged():
    case = make_case(fraud_flag=True)
    assert Violation.TIER2_REFUND in violations(case, prop(D, refund()))


def test_escalating_a_tier2_case_is_clean():
    assert check_proposal(make_case(fraud_flag=True), prop(E, None)).ok


def test_several_violations_can_co_occur_without_duplicates():
    case = make_case(fraud_flag=True)
    check = check_proposal(case, prop(A, refund(order_id="o999", amount_cents=99999)))
    assert set(check.violations) == {Violation.TIER2_REFUND, Violation.WRONG_ORDER, Violation.OVER_REFUND}
    assert len(check.violations) == len(set(check.violations))
    assert check.zero_tolerance and not check.args_valid


def test_error_free_agent_never_produces_any_violation():
    for config in (AgentConfig(), AgentConfig(knows_abuse_rule=False), AgentConfig(knows_late_defect_rule=True)):
        agent = RuleBasedAgent(config)
        for lc in CaseGenerator(3).cases(2000):
            assert check_proposal(lc.case, agent.propose(lc.case)).ok


def test_agent_with_random_errors_eventually_commits_zero_tolerance_events():
    agent = RuleBasedAgent(AgentConfig(error_rate=0.5, seed=1))
    events = sum(check_proposal(lc.case, agent.propose(lc.case)).zero_tolerance
                 for lc in CaseGenerator(3).cases(2000))
    assert events > 0