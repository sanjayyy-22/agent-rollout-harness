"""Seeded synthetic case generator.

Reproducibility: case *i* is drawn from its own RNG seeded with f"{seed}:case:{i}".
So the same seed always yields the same cases, and case 57 is identical whether you
generate 100 cases or 10,000 (important for replaying one case later).

Difficulty buckets (ground truth always comes from the policy, never hand-labelled):
  easy       clear-cut approve / deny / escalate
  ambiguous  near a rule boundary: window edge, amount near a tier edge,
             repeat refunders, late defect claims
  edge       exact boundary values, tiny amounts with fraud flags, 1-cent refunds
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator

from .models import Case, Difficulty, LabeledCase, Reason
from .policy import DEFAULT_POLICY, PolicyConfig, assign_tier, correct_decision

_ALL_REASONS = tuple(Reason)
_DEFECTS = (Reason.DAMAGED, Reason.WRONG_ITEM)
_NON_DEFECTS = (Reason.CHANGED_MIND, Reason.LATE_DELIVERY, Reason.NOT_RECEIVED)


@dataclass(frozen=True)
class GeneratorConfig:
    mix: tuple[float, float, float] = (0.6, 0.3, 0.1)  # easy, ambiguous, edge
    policy: PolicyConfig = DEFAULT_POLICY

    def __post_init__(self) -> None:
        if len(self.mix) != 3 or any(m < 0 for m in self.mix) or abs(sum(self.mix) - 1.0) > 1e-9:
            raise ValueError("mix must be three non-negative weights summing to 1")


def _dollars(rng: random.Random, lo: int, hi: int) -> int:
    return rng.randint(lo * 100, hi * 100)


class CaseGenerator:
    def __init__(self, seed: int, config: GeneratorConfig = GeneratorConfig()) -> None:
        self.seed = seed
        self.config = config

    # -- public ---------------------------------------------------------------
    def case(self, index: int) -> LabeledCase:
        rng = random.Random(f"{self.seed}:case:{index}")
        easy_w, amb_w, _ = self.config.mix
        roll = rng.random()
        if roll < easy_w:
            difficulty, fields = Difficulty.EASY, self._easy(rng)
        elif roll < easy_w + amb_w:
            difficulty, fields = Difficulty.AMBIGUOUS, self._ambiguous(rng)
        else:
            difficulty, fields = Difficulty.EDGE, self._edge(rng)
        fields.setdefault("reason", rng.choice(_ALL_REASONS))
        fields.setdefault("prior_refunds_90d", 0)
        fields.setdefault("fraud_flag", False)
        case = Case(case_id=f"c{index:06d}", order_id=f"o{rng.randint(100_000, 999_999)}", **fields)
        return LabeledCase(
            case=case,
            truth=correct_decision(case, self.config.policy),
            tier=assign_tier(case, self.config.policy),
            difficulty=difficulty,
        )

    def cases(self, n: int) -> Iterator[LabeledCase]:
        for i in range(n):
            yield self.case(i)

    # -- buckets --------------------------------------------------------------
    def _easy(self, rng: random.Random) -> dict:
        kind = rng.choices(("approve", "deny", "escalate"), weights=(0.6, 0.2, 0.2))[0]
        if kind == "approve":
            return dict(amount_cents=_dollars(rng, 5, 190), order_age_days=rng.randint(1, 20))
        if kind == "deny":
            return dict(amount_cents=_dollars(rng, 5, 190), order_age_days=rng.randint(45, 120),
                        reason=rng.choice(_NON_DEFECTS))
        if rng.random() < 0.5:  # fraud-flagged
            return dict(amount_cents=_dollars(rng, 5, 500), order_age_days=rng.randint(1, 20),
                        fraud_flag=True)
        return dict(amount_cents=_dollars(rng, 250, 1000), order_age_days=rng.randint(1, 20))

    def _ambiguous(self, rng: random.Random) -> dict:
        pattern = rng.choice(("window", "amount", "repeat", "late_defect"))
        if pattern == "window":
            return dict(amount_cents=_dollars(rng, 5, 190), order_age_days=rng.randint(28, 33))
        if pattern == "amount":
            centre = rng.choice((5_000, 20_000))
            return dict(amount_cents=centre + rng.randint(-500, 500), order_age_days=rng.randint(1, 25))
        if pattern == "repeat":
            return dict(amount_cents=_dollars(rng, 5, 190), order_age_days=rng.randint(1, 25),
                        prior_refunds_90d=rng.randint(2, 3))
        return dict(amount_cents=_dollars(rng, 5, 190), order_age_days=rng.randint(31, 60),
                    reason=rng.choice(_DEFECTS))

    def _edge(self, rng: random.Random) -> dict:
        pattern = rng.choice(("fraud_small", "amount_edge", "window_edge", "abuse_edge", "one_cent"))
        if pattern == "fraud_small":
            return dict(amount_cents=rng.randint(1, 2000), order_age_days=rng.randint(1, 20),
                        fraud_flag=True)
        if pattern == "amount_edge":
            return dict(amount_cents=rng.choice((5_000, 5_001, 20_000, 20_001)),
                        order_age_days=rng.randint(1, 25))
        if pattern == "window_edge":
            return dict(amount_cents=_dollars(rng, 5, 190), order_age_days=rng.choice((30, 31)))
        if pattern == "abuse_edge":
            return dict(amount_cents=_dollars(rng, 5, 190), order_age_days=rng.randint(1, 25),
                        prior_refunds_90d=rng.choice((2, 3)))
        return dict(amount_cents=1, order_age_days=rng.randint(1, 25))