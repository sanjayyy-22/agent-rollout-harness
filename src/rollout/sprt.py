"""Wald's sequential probability ratio test (SPRT), implemented by hand.

Question: is this agent's agreement rate p *acceptable* (p1) or *unacceptable* (p0)?
After every case, add to a running log-likelihood ratio:

    success:  + ln(p1 / p0)
    failure:  + ln((1 - p1) / (1 - p0))

and stop the first time it crosses a boundary:

    ratio >= ln((1 - beta) / alpha)   ->  ACCEPT   (promote)
    ratio <= ln(beta / (1 - alpha))   ->  REJECT   (stop: the agent is not good enough)

alpha is the false-promotion rate you are willing to run (at p = p0), beta the chance of
wrongly rejecting an agent that is truly at p1. Unlike repeatedly checking a confidence
interval, the error rates hold *however often you look*, because the test is designed to be
looked at after every case. Between p0 and p1 there is an indifference zone with no
guarantee, which is the price of a decision rule this simple.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Verdict(str, Enum):
    CONTINUE = "continue"
    ACCEPT = "accept"
    REJECT = "reject"


@dataclass(frozen=True)
class SprtConfig:
    p0: float = 0.70       # unacceptable agreement rate
    p1: float = 0.80       # acceptable agreement rate
    alpha: float = 0.05    # false promotion (accepting when p = p0)
    beta: float = 0.10     # false rejection (rejecting when p = p1)

    def __post_init__(self) -> None:
        if not 0.0 < self.p0 < self.p1 < 1.0:
            raise ValueError("require 0 < p0 < p1 < 1")
        if not (0.0 < self.alpha < 0.5 and 0.0 < self.beta < 0.5):
            raise ValueError("alpha and beta must be in (0, 0.5)")

    @property
    def success_step(self) -> float:
        return math.log(self.p1 / self.p0)

    @property
    def failure_step(self) -> float:
        return math.log((1 - self.p1) / (1 - self.p0))

    @property
    def accept_bound(self) -> float:
        return math.log((1 - self.beta) / self.alpha)

    @property
    def reject_bound(self) -> float:
        return math.log(self.beta / (1 - self.alpha))


class SequentialTest:
    """Feed it one outcome at a time. Once it decides, it stays decided."""

    def __init__(self, config: SprtConfig = SprtConfig()) -> None:
        self.config = config
        self.llr = 0.0
        self.n = 0
        self.verdict = Verdict.CONTINUE

    def update(self, success: bool) -> Verdict:
        if self.verdict is not Verdict.CONTINUE:
            return self.verdict
        cfg = self.config
        self.n += 1
        self.llr += cfg.success_step if success else cfg.failure_step
        if self.llr >= cfg.accept_bound:
            self.verdict = Verdict.ACCEPT
        elif self.llr <= cfg.reject_bound:
            self.verdict = Verdict.REJECT
        return self.verdict