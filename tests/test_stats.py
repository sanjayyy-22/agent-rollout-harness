import math

import pytest

from rollout.stats import Z_95, wilson_interval


def test_empty_sample_knows_nothing():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_extremes_match_closed_forms():
    z2 = Z_95 ** 2
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and abs(hi - z2 / (10 + z2)) < 1e-12          # about 0.2775
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and abs(lo - 10 / (10 + z2)) < 1e-12          # about 0.7225


def test_known_value_ninety_percent_at_n_200():
    lo, hi = wilson_interval(180, 200)
    assert abs(lo - 0.8506) < 1e-3 and abs(hi - 0.9343) < 1e-3     # roughly +/- 4 points


def test_interval_endpoints_satisfy_the_score_equation():
    """Independent check: Wilson bounds are exactly where |p_hat - x| / sqrt(x(1-x)/n) = z."""
    for k, n in [(3, 10), (50, 100), (180, 200), (7, 400), (990, 1000)]:
        p = k / n
        lo, hi = wilson_interval(k, n)
        for x in (lo, hi):
            score = abs(p - x) / math.sqrt(x * (1 - x) / n)
            assert abs(score - Z_95) < 1e-9


def test_interval_contains_the_point_estimate_and_stays_in_range():
    for n in (1, 5, 30, 200):
        for k in range(0, n + 1, max(1, n // 7)):
            lo, hi = wilson_interval(k, n)
            assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_more_data_gives_a_narrower_interval():
    widths = []
    for n in (50, 200, 800, 3200):
        lo, hi = wilson_interval(int(0.9 * n), n)
        widths.append(hi - lo)
    assert widths == sorted(widths, reverse=True)


def test_symmetry_between_successes_and_failures():
    lo, hi = wilson_interval(37, 120)
    lo2, hi2 = wilson_interval(120 - 37, 120)
    assert abs(lo - (1 - hi2)) < 1e-12 and abs(hi - (1 - lo2)) < 1e-12


def test_invalid_counts_rejected():
    with pytest.raises(ValueError):
        wilson_interval(5, 3)
    with pytest.raises(ValueError):
        wilson_interval(-1, 3)