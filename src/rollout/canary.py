"""Canary stage: the agent executes real actions on a small, randomized slice of traffic.

Three safeguards make that acceptable:

* An action executor with hard limits that hold even if every gate upstream is wrong:
  idempotency keys (no double refunds), a maximum amount, a per-window action cap, and a
  flat refusal to touch tier 2 or any proposal the deterministic checker flags.
* A randomized holdback: cases are assigned to the agent or to humans by coin flip, so the
  two groups are comparable. Without randomization the comparison is biased.
* Audit sampling: a share of agent-handled cases is re-checked by a careful reviewer.

There is no human answer to compare against once the agent acts, so quality is measured
three ways: audit error rate, a downstream bad-outcome rate (reopened, reversed or
complained about) compared against the holdback, and latency and cost.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum

from .checker import Violation, check_proposal
from .models import Case, Decision, Proposal
from .policy import REFUND_TOOL


class ExecStatus(str, Enum):
    EXECUTED = "executed"
    DUPLICATE = "duplicate"            # same idempotency key: nothing done twice
    REFUSED_TIER = "refused_tier"      # tier 2 is never auto-handled
    REFUSED_INVALID = "refused_invalid"
    REFUSED_AMOUNT = "refused_amount"
    REFUSED_CAP = "refused_cap"


@dataclass(frozen=True)
class ExecutorConfig:
    max_amount_cents: int = 10_000     # $100: the Canary is for low-risk cases
    max_per_window: int = 20           # refunds per window
    window_cases: int = 100            # a window of this many cases stands in for "an hour"

    def __post_init__(self) -> None:
        if min(self.max_amount_cents, self.max_per_window, self.window_cases) <= 0:
            raise ValueError("executor limits must be positive")


@dataclass(frozen=True)
class ExecResult:
    status: ExecStatus
    idempotency_key: str

    @property
    def ok(self) -> bool:
        return self.status in (ExecStatus.EXECUTED, ExecStatus.DUPLICATE)


class ActionExecutor:
    def __init__(self, config: ExecutorConfig = ExecutorConfig()) -> None:
        self.config = config
        self.executed: dict[str, int] = {}          # idempotency key -> amount refunded
        self.refusals: Counter[str] = Counter()
        self._per_window: Counter[int] = Counter()

    def execute(self, case: Case, proposal: Proposal, index: int) -> ExecResult:
        """Execute an approved refund, subject to every limit. `index` is the case's position,
        used to place it in a window."""
        key = f"{case.case_id}:refund"
        if proposal.decision is not Decision.APPROVE or proposal.tool_call is None \
                or proposal.tool_call.name != REFUND_TOOL:
            raise ValueError("only an approved refund call can be executed")
        if key in self.executed:
            return ExecResult(ExecStatus.DUPLICATE, key)

        check = check_proposal(case, proposal)
        if Violation.TIER2_REFUND in check.violations:
            return self._refuse(ExecStatus.REFUSED_TIER, key)
        if not check.ok:
            return self._refuse(ExecStatus.REFUSED_INVALID, key)
        amount = proposal.tool_call.args_dict()["amount_cents"]
        if amount > self.config.max_amount_cents:
            return self._refuse(ExecStatus.REFUSED_AMOUNT, key)
        window = index // self.config.window_cases
        if self._per_window[window] >= self.config.max_per_window:
            return self._refuse(ExecStatus.REFUSED_CAP, key)

        self._per_window[window] += 1
        self.executed[key] = amount
        return ExecResult(ExecStatus.EXECUTED, key)

    def _refuse(self, status: ExecStatus, key: str) -> ExecResult:
        self.refusals[status.value] += 1
        return ExecResult(status, key)


@dataclass(frozen=True)
class CanaryConfig:
    traffic_share: float = 0.10          # share of eligible cases the agent handles in Canary
    autonomous_holdback: float = 0.05    # humans keep deciding this share even in Autonomous
    audit_rate: float = 0.50             # share of agent-handled cases re-checked by an auditor
    auditor_noise: float = 0.01          # auditors are more careful than frontline reviewers
    bad_outcome_if_wrong: float = 0.50   # downstream complaint/reversal chance after a wrong decision
    bad_outcome_if_right: float = 0.05   # ... and after a right one
    executor: ExecutorConfig = ExecutorConfig()

    def __post_init__(self) -> None:
        for name in ("traffic_share", "autonomous_holdback", "audit_rate", "auditor_noise",
                     "bad_outcome_if_wrong", "bad_outcome_if_right"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.traffic_share <= 0.0:
            raise ValueError("traffic_share must be positive")