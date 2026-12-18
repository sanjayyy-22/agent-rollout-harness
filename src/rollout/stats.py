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