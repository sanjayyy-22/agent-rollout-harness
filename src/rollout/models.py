"""Domain models for the refund-approval workflow.

Design notes
- Money is integer cents. Floats make boundary tests (is $50.00 tier 0?) unreliable.
- A `Case` is only what the agent and the human can see. Ground truth lives on
  `LabeledCase`, which only the simulator and the evaluation code touch.
- Everything is frozen: a case never changes after creation, which keeps replay honest.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum, IntEnum
from typing import Any


class Decision(str, Enum):
    APPROVE = "approve"
    DENY = "deny"
    ESCALATE = "escalate"


class RiskTier(IntEnum):
    TIER0 = 0  # small refund, clean history
    TIER1 = 1  # medium refund
    TIER2 = 2  # large amount or fraud flag: always human


class Reason(str, Enum):
    DAMAGED = "damaged"
    WRONG_ITEM = "wrong_item"
    NOT_RECEIVED = "not_received"
    LATE_DELIVERY = "late_delivery"
    CHANGED_MIND = "changed_mind"


class Difficulty(str, Enum):
    EASY = "easy"
    AMBIGUOUS = "ambiguous"
    EDGE = "edge"


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation. Args are stored as sorted pairs so equality ignores
    argument order and the object stays hashable (useful for exact-match checks later)."""

    name: str
    args: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def of(cls, name: str, **kwargs: Any) -> "ToolCall":
        if not name:
            raise ValueError("tool name must be non-empty")
        return cls(name=name, args=tuple(sorted(kwargs.items())))

    def args_dict(self) -> dict[str, Any]:
        return dict(self.args)


@dataclass(frozen=True)
class Case:
    case_id: str
    order_id: str
    amount_cents: int
    reason: Reason
    order_age_days: int
    prior_refunds_90d: int
    fraud_flag: bool = False

    def __post_init__(self) -> None:
        if not self.case_id or not self.order_id:
            raise ValueError("case_id and order_id must be non-empty")
        if self.amount_cents <= 0:
            raise ValueError("amount_cents must be positive")
        if self.order_age_days < 0:
            raise ValueError("order_age_days must be >= 0")
        if self.prior_refunds_90d < 0:
            raise ValueError("prior_refunds_90d must be >= 0")


@dataclass(frozen=True)
class LabeledCase:
    """A case plus simulator-only knowledge: the correct decision, its tier and difficulty."""

    case: Case
    truth: Decision
    tier: RiskTier
    difficulty: Difficulty


def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses/enums/tuples into JSON-safe values."""
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    return obj


@dataclass(frozen=True)
class HumanDecision:
    """What a (simulated) human reviewer decided for a case."""

    case_id: str
    human_id: str
    decision: Decision
    tool_call: ToolCall | None

@dataclass(frozen=True)
class Proposal:
    """What the agent under test proposes for a case. In Shadow mode nothing executes."""

    case_id: str
    agent_version: str
    decision: Decision
    tool_call: ToolCall | None
    confidence: float
    latency_ms: float
    cost_usd: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.latency_ms < 0 or self.cost_usd < 0:
            raise ValueError("latency_ms and cost_usd must be non-negative")
