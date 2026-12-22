"""Co-Pilot stage: the agent drafts, a human reviewer approves or edits.

Two things make Co-Pilot more than a label:

1. Measuring the review. Approval-without-edit rate and edit distance say how often the
   draft needed fixing.
2. Checking the reviewer. A reviewer who approves everything makes the approval rate look
   wonderful while catching nothing. So the harness occasionally slips in a *seeded bad
   draft*: a draft known to be wrong because the deterministic checker flags it. The harness
   intercepts these, so they never execute, but it records whether the reviewer caught them.
   The catch rate gates promotion alongside the approval rate.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .models import Case, Decision, HumanDecision, LabeledCase, Proposal, ToolCall
from .policy import REFUND_TOOL, tool_call_for

SEEDED_KINDS = ("over_refund", "wrong_order", "zero_amount")


@dataclass(frozen=True)
class Draft:
    case_id: str
    decision: Decision
    tool_call: ToolCall | None
    seeded: bool = False
    kind: str | None = None


def draft_from_proposal(p: Proposal) -> Draft:
    return Draft(p.case_id, p.decision, p.tool_call)


def make_seeded_draft(case: Case, rng: random.Random) -> Draft:
    """An approval with a refund call that the deterministic checker will flag."""
    kind = rng.choice(SEEDED_KINDS)
    order_id, amount = case.order_id, case.amount_cents
    if kind == "over_refund":
        amount = case.amount_cents * 2
    elif kind == "wrong_order":
        order_id = case.order_id + "-X"
    else:
        amount = 0
    call = ToolCall.of(REFUND_TOOL, order_id=order_id, amount_cents=amount)
    return Draft(case.case_id, Decision.APPROVE, call, seeded=True, kind=kind)


def edit_distance(d1: Decision, c1: ToolCall | None, d2: Decision, c2: ToolCall | None) -> int:
    """Number of differing parts, 0 to 4: decision, tool name, order id, amount."""
    a = c1.args_dict() if c1 else {}
    b = c2.args_dict() if c2 else {}
    return (int(d1 is not d2)
            + int((c1.name if c1 else None) != (c2.name if c2 else None))
            + int(a.get("order_id") != b.get("order_id"))
            + int(a.get("amount_cents") != b.get("amount_cents")))


@dataclass(frozen=True)
class ReviewOutcome:
    case_id: str
    seeded: bool
    unedited: bool            # approved exactly as drafted
    edit_distance: int
    final_decision: Decision
    final_call: ToolCall | None

    @property
    def caught(self) -> bool:
        """For a seeded bad draft: the reviewer did not approve it as-is."""
        return self.seeded and not self.unedited


@dataclass(frozen=True)
class ReviewerConfig:
    vigilance: float = 0.95   # chance the reviewer actually checks a draft instead of rubber-stamping

    def __post_init__(self) -> None:
        if not 0.0 <= self.vigilance <= 1.0:
            raise ValueError("vigilance must be in [0, 1]")


@dataclass(frozen=True)
class CopilotConfig:
    seed_rate: float = 0.10   # share of Co-Pilot cases replaced by a seeded bad draft
    reviewer: ReviewerConfig = ReviewerConfig()

    def __post_init__(self) -> None:
        if not 0.0 <= self.seed_rate < 1.0:
            raise ValueError("seed_rate must be in [0, 1)")


class SimulatedReviewer:
    """Deterministic per (seed, reviewer, case), so a review never depends on order."""

    def __init__(self, reviewer_id: str, seed: int, config: ReviewerConfig = ReviewerConfig()) -> None:
        self.reviewer_id, self.seed, self.config = reviewer_id, seed, config

    def review(self, labeled: LabeledCase, draft: Draft, own: HumanDecision) -> ReviewOutcome:
        """`own` is what the human would have decided on their own for this case."""
        case = labeled.case
        rng = random.Random(f"{self.seed}:review:{self.reviewer_id}:{case.case_id}")
        checks = rng.random() < self.config.vigilance

        if not checks:  # rubber stamp: approve as drafted, whatever it says
            return ReviewOutcome(case.case_id, draft.seeded, True, 0, draft.decision, draft.tool_call)

        if not draft.seeded and draft.decision is own.decision and draft.tool_call == own.tool_call:
            return ReviewOutcome(case.case_id, False, True, 0, draft.decision, draft.tool_call)

        final_decision, final_call = own.decision, tool_call_for(case, own.decision)
        dist = edit_distance(draft.decision, draft.tool_call, final_decision, final_call)
        return ReviewOutcome(case.case_id, draft.seeded, False, dist, final_decision, final_call)