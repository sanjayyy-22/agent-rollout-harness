"""Statistics, implemented by hand on purpose: they are short and worth understanding."""
from __future__ import annotations

import math

Z_95 = 1.96


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion: k successes in n trials.

    Unlike the textbook p +/- z*sqrt(p(1-p)/n), it stays inside [0, 1] and behaves at
    small n and at p near 0 or 1, which is exactly where gates operate.
    With n == 0 nothing is known, so the interval is the whole range (0, 1).
    """
    if n < 0 or k < 0 or k > n:
        raise ValueError("require 0 <= k <= n")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = p + z2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)



def newcombe_difference(k1: int, n1: int, k2: int, n2: int, z: float = Z_95) -> tuple[float, float]:
    """Newcombe's hybrid-score interval for p1 - p2, built from the two Wilson intervals.

    Used to compare the agent's group against the randomized human holdback: the question is
    whether the agent's bad-outcome rate could be worse than the humans' by more than a margin.
    """
    if n1 <= 0 or n2 <= 0:
        raise ValueError("both groups need at least one observation")
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_interval(k1, n1, z)
    l2, u2 = wilson_interval(k2, n2, z)
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
            d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))




def zero_event_upper_bound(n: int, confidence: float = 0.95) -> float:
    """Upper confidence bound on an event rate after n cases with NO events.

    Exactly 1 - (1 - confidence)^(1/n); the familiar "rule of three" is the approximation
    3 / n at 95%. Zero violations never proves safety, it only bounds the violation rate.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if n <= 0:
        return 1.0
    return 1.0 - (1.0 - confidence) ** (1.0 / n)