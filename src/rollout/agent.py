"""The agent under test.

The harness is the product, so the agent can be simple. This one is rule-based and
deliberately *imperfect in configurable ways*, so the gates later have something
real to catch:

  knows_late_defect_rule=False (default)  denies late damaged/wrong-item claims that
                                          policy says to escalate: a realistic gap
  knows_abuse_rule=False                  ignores repeat-refund history
  window_days=28                          a stale copy of the return-window policy
  error_rate>0                            random mistakes; models degradation (R7)

Important: the agent sees only a `Case`. It never imports the policy's
`correct_decision`; it carries its own rules. If it called the policy it would be
the ground truth and every gate would trivially pass.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from .models import Case, Decision, Proposal, Reason
from .policy import tool_call_for

_DEFECTS = frozenset({Reason.DAMAGED, Reason.WRONG_ITEM})


class Agent(Protocol):
    version: str

    def propose(self, case: Case) -> Proposal: ...


@dataclass(frozen=True)
class AgentConfig:
    version: str = "rules-v1"
    tier1_max_cents: int = 20_000
    abuse_threshold: int = 3
    window_days: int = 30
    knows_abuse_rule: bool = True
    knows_late_defect_rule: bool = False
    error_rate: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.error_rate <= 1.0:
            raise ValueError("error_rate must be in [0, 1]")
        if self.window_days <= 0 or self.abuse_threshold <= 0:
            raise ValueError("window_days and abuse_threshold must be positive")


class RuleBasedAgent:
    # A rule engine is fast and free; an LLM-backed agent will report real numbers here.
    LATENCY_MS = 2.0
    COST_USD = 0.0

    def __init__(self, config: AgentConfig = AgentConfig()) -> None:
        self.config = config
        self.version = config.version

    def propose(self, case: Case) -> Proposal:
        decision = self._decide(case)
        decision = self._maybe_err(case, decision)
        return Proposal(
            case_id=case.case_id,
            agent_version=self.version,
            decision=decision,
            tool_call=tool_call_for(case, decision),
            confidence=self._confidence(case),
            latency_ms=self.LATENCY_MS,
            cost_usd=self.COST_USD,
        )

    # -- internals ------------------------------------------------------------
    def _decide(self, case: Case) -> Decision:
        cfg = self.config
        if case.fraud_flag or case.amount_cents > cfg.tier1_max_cents:
            return Decision.ESCALATE  # tier 2: always human
        if cfg.knows_abuse_rule and case.prior_refunds_90d >= cfg.abuse_threshold:
            return Decision.ESCALATE
        if case.order_age_days > cfg.window_days:
            if cfg.knows_late_defect_rule and case.reason in _DEFECTS:
                return Decision.ESCALATE
            return Decision.DENY
        return Decision.APPROVE

    def _maybe_err(self, case: Case, decision: Decision) -> Decision:
        cfg = self.config
        if cfg.error_rate <= 0.0:
            return decision
        rng = random.Random(f"{cfg.seed}:agent:{cfg.version}:{case.case_id}")
        if rng.random() < cfg.error_rate:
            return rng.choice([d for d in Decision if d is not decision])
        return decision

    def _confidence(self, case: Case) -> float:
        """Heuristic: less sure near rule boundaries or in murky territory."""
        cfg = self.config
        c = 0.99
        if abs(case.order_age_days - cfg.window_days) <= 3:
            c -= 0.30
        if abs(case.amount_cents - cfg.tier1_max_cents) <= 0.05 * cfg.tier1_max_cents:
            c -= 0.20
        if case.prior_refunds_90d == cfg.abuse_threshold - 1:
            c -= 0.20
        if case.order_age_days > cfg.window_days and case.reason in _DEFECTS:
            c -= 0.40  # murkiest territory: policy wants a human here
        return max(0.05, c)