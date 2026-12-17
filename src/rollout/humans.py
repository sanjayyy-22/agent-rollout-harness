"""Simulated human reviewers.

Real reviewers are not ground truth: they disagree with each other and make
mistakes. That is exactly why the harness reports *agreement* and *gold-set accuracy*
separately. Each simulated human has:
  noise   base probability of deciding wrongly on an EASY case; harder cases
          multiply it (ambiguous x3, edge x5).
  bias    optional systematic lean toward one decision (e.g. a lenient reviewer
          who over-approves), applied on top of noise.

Determinism: each (seed, human, case) triple has its own RNG, so a human's decision
for a case never depends on what else was reviewed or in what order.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .models import Decision, Difficulty, HumanDecision, LabeledCase
from .policy import tool_call_for

DIFFICULTY_NOISE_MULTIPLIER = {
    Difficulty.EASY: 1.0,
    Difficulty.AMBIGUOUS: 3.0,
    Difficulty.EDGE: 5.0,
}


@dataclass(frozen=True)
class HumanConfig:
    noise: float = 0.05
    bias_toward: Decision | None = None
    bias_strength: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.noise <= 1.0:
            raise ValueError("noise must be in [0, 1]")
        if not 0.0 <= self.bias_strength <= 1.0:
            raise ValueError("bias_strength must be in [0, 1]")
        if self.bias_strength > 0 and self.bias_toward is None:
            raise ValueError("bias_strength > 0 requires bias_toward")


class SimulatedHuman:
    def __init__(self, human_id: str, seed: int, config: HumanConfig = HumanConfig()) -> None:
        self.human_id = human_id
        self.seed = seed
        self.config = config

    def decide(self, labeled: LabeledCase) -> HumanDecision:
        cfg = self.config
        rng = random.Random(f"{self.seed}:human:{self.human_id}:{labeled.case.case_id}")
        decision = labeled.truth

        noise_p = min(1.0, cfg.noise * DIFFICULTY_NOISE_MULTIPLIER[labeled.difficulty])
        if rng.random() < noise_p:
            decision = rng.choice([d for d in Decision if d is not labeled.truth])

        # Bias is drawn separately so noise and bias stay independent mechanisms.
        if cfg.bias_toward is not None and decision is not cfg.bias_toward:
            if rng.random() < cfg.bias_strength:
                decision = cfg.bias_toward

        return HumanDecision(
            case_id=labeled.case.case_id,
            human_id=self.human_id,
            decision=decision,
            tool_call=tool_call_for(labeled.case, decision),
        )