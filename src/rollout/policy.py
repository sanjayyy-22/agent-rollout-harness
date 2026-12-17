"""Refund policy: assigns a risk tier and defines the *correct* decision.

The simulator uses this as ground truth, which is what lets us later measure the
harness itself (does the gate promote a bad agent?) against a known answer.

Rules, evaluated in order (first match wins):
  1. Tier 2 (fraud flag or amount above tier1_max)         -> ESCALATE
  2. Repeat refunder (prior_refunds_90d >= abuse_threshold) -> ESCALATE
  3. Outside the return window:
       damaged / wrong item  -> ESCALATE (late defect claim needs human judgement)
       anything else         -> DENY
  4. Otherwise                                              -> APPROVE
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import Case, Decision, Reason, RiskTier, ToolCall

REFUND_TOOL = "issue_refund"
_DEFECT_REASONS = frozenset({Reason.DAMAGED, Reason.WRONG_ITEM})


@dataclass(frozen=True)
class PolicyConfig:
    tier0_max_cents: int = 5_000       # $50.00 inclusive
    tier1_max_cents: int = 20_000      # $200.00 inclusive
    clean_history_max: int = 1         # tier 0 allows at most this many prior refunds
    abuse_threshold: int = 3           # this many prior refunds in 90d -> human review
    return_window_days: int = 30       # inclusive

    def __post_init__(self) -> None:
        if not 0 < self.tier0_max_cents < self.tier1_max_cents:
            raise ValueError("require 0 < tier0_max_cents < tier1_max_cents")
        if self.clean_history_max >= self.abuse_threshold:
            raise ValueError("clean_history_max must be below abuse_threshold")
        if self.return_window_days <= 0:
            raise ValueError("return_window_days must be positive")


DEFAULT_POLICY = PolicyConfig()


def assign_tier(case: Case, cfg: PolicyConfig = DEFAULT_POLICY) -> RiskTier:
    if case.fraud_flag or case.amount_cents > cfg.tier1_max_cents:
        return RiskTier.TIER2
    if case.amount_cents <= cfg.tier0_max_cents and case.prior_refunds_90d <= cfg.clean_history_max:
        return RiskTier.TIER0
    return RiskTier.TIER1


def correct_decision(case: Case, cfg: PolicyConfig = DEFAULT_POLICY) -> Decision:
    if assign_tier(case, cfg) is RiskTier.TIER2:
        return Decision.ESCALATE
    if case.prior_refunds_90d >= cfg.abuse_threshold:
        return Decision.ESCALATE
    if case.order_age_days > cfg.return_window_days:
        return Decision.ESCALATE if case.reason in _DEFECT_REASONS else Decision.DENY
    return Decision.APPROVE


def tool_call_for(case: Case, decision: Decision) -> ToolCall | None:
    """The tool call that goes with a decision. Only APPROVE executes a refund."""
    if decision is Decision.APPROVE:
        return ToolCall.of(REFUND_TOOL, order_id=case.order_id, amount_cents=case.amount_cents)
    return None