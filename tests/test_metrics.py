from rollout.agent import AgentConfig, RuleBasedAgent
from rollout.generator import CaseGenerator
from rollout.humans import HumanConfig, SimulatedHuman
from rollout.metrics import (Rate, agreement_by_tier, decision_agreement, summarize_shadow,
                             tool_call_match, validity)
from rollout.checker import ToolCheck, Violation
from rollout.models import Decision, RiskTier, ToolCall
from rollout.shadow import run_shadow
from rollout.storage import Pair, Store

A, D, E = Decision.APPROVE, Decision.DENY, Decision.ESCALATE


def pair(agent, human, tier=RiskTier.TIER0, agent_call=None, human_call=None, cid="c"):
    return Pair(cid, tier, agent, human, agent_call, human_call)


def refund(amount):
    return ToolCall.of("issue_refund", order_id="o1", amount_cents=amount)


def shadow_store(seed=1, n=500, agent=None):
    store = Store()
    run_shadow(store, agent or RuleBasedAgent(), SimulatedHuman("human-1", seed, HumanConfig()),
               CaseGenerator(seed), n)
    return store


# ---- Rate -------------------------------------------------------------------
def test_rate_value_and_empty_rate():
    assert Rate(3, 4).value == 0.75
    assert Rate(0, 0).value is None
    assert str(Rate(1, 4)) == "25.0% (1/4)" and str(Rate(0, 0)) == "n/a (0/0)"


# ---- agreement --------------------------------------------------------------
def test_decision_agreement_counts_matches():
    pairs = [pair(A, A), pair(A, D), pair(E, E), pair(D, E)]
    assert decision_agreement(pairs) == Rate(2, 4)
    assert decision_agreement([]) == Rate(0, 0)


def test_agreement_by_tier_partitions_the_pairs():
    pairs = [pair(A, A, RiskTier.TIER0), pair(A, D, RiskTier.TIER0), pair(E, E, RiskTier.TIER2)]
    by_tier = agreement_by_tier(pairs)
    assert by_tier == {RiskTier.TIER0: Rate(1, 2), RiskTier.TIER2: Rate(1, 1)}


# ---- tool-call match --------------------------------------------------------
def test_tool_call_match_only_counts_cases_where_the_human_called_a_tool():
    pairs = [
        pair(A, A, agent_call=refund(100), human_call=refund(100)),   # match
        pair(A, A, agent_call=refund(90), human_call=refund(100)),    # same decision, wrong amount
        pair(D, A, agent_call=None, human_call=refund(100)),          # agent made no call
        pair(D, D),                                                   # human made no call: excluded
    ]
    assert tool_call_match(pairs) == Rate(1, 3)
    assert tool_call_match([pair(D, D)]) == Rate(0, 0)


# ---- validity ---------------------------------------------------------------
def test_validity_summary_counts_violations_per_proposal():
    checks = [
        ToolCheck("c1"),
        ToolCheck("c2", (Violation.WRONG_ORDER,)),
        ToolCheck("c3", (Violation.TIER2_REFUND, Violation.OVER_REFUND)),
        ToolCheck("c4", (Violation.OVER_REFUND,)),
    ]
    v = validity(checks)
    assert v.n == 4 and v.args_valid == 3
    assert v.zero_tolerance_events == 2          # proposals, not violation instances
    assert v.violation_counts == {"over_refund": 2, "tier2_refund": 1, "wrong_order": 1}
    assert v.args_valid_rate == Rate(3, 4)


# ---- end to end from the database -------------------------------------------
def test_summarize_shadow_end_to_end_for_the_default_agent():
    m = summarize_shadow(shadow_store(), "rules-v1")
    assert m.n_proposals == 500 and m.n_paired == 500
    assert m.validity.zero_tolerance_events == 0 and m.validity.args_valid == 500
    assert sum(r.n for r in m.agreement_by_tier.values()) == 500
    assert sum(r.k for r in m.agreement_by_tier.values()) == m.agreement.k
    # Pinned for reproducibility: same seed must always give the same numbers.
    assert m.agreement == Rate(408, 500)


def test_tool_match_is_perfect_when_both_approve_the_same_case():
    store = shadow_store(seed=2, n=600)
    pairs = store.paired("rules-v1")
    human_approvals = sum(p.human is A for p in pairs)
    both_approve = sum(p.human is A and p.agent is A for p in pairs)
    assert summarize_shadow(store, "rules-v1").tool_match == Rate(both_approve, human_approvals)


def test_degraded_agent_shows_lower_agreement_and_zero_tolerance_events():
    good = summarize_shadow(shadow_store(seed=3, n=1500), "rules-v1")
    bad_agent = RuleBasedAgent(AgentConfig(version="rules-v2", error_rate=0.25, seed=3))
    bad = summarize_shadow(shadow_store(seed=3, n=1500, agent=bad_agent), "rules-v2")
    assert bad.agreement.value < good.agreement.value
    assert good.validity.zero_tolerance_events == 0
    assert bad.validity.zero_tolerance_events > 0


def test_summary_for_an_unknown_agent_version_is_empty():
    m = summarize_shadow(shadow_store(n=50), "does-not-exist")
    assert m.n_proposals == 0 and m.n_paired == 0 and m.agreement == Rate(0, 0)


def test_proposals_with_cases_round_trips_in_arrival_order():
    store = shadow_store(n=80)
    rows = store.proposals_with_cases("rules-v1")
    assert [c.case_id for c, _ in rows] == sorted(c.case_id for c, _ in rows)
    agent = RuleBasedAgent()
    assert all(agent.propose(case) == prop for case, prop in rows)