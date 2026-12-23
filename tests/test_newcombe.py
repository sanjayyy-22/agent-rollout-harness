import pytest

from rollout.stats import newcombe_difference


def test_matches_newcombes_published_example():
    lo, hi = newcombe_difference(56, 70, 48, 80)          # 80% vs 60%
    assert abs(lo - 0.0524) < 1e-3 and abs(hi - 0.3339) < 1e-3


def test_identical_groups_give_an_interval_centred_on_zero():
    lo, hi = newcombe_difference(10, 100, 10, 100)
    assert lo < 0 < hi and abs(lo + hi) < 1e-12


def test_swapping_the_groups_flips_the_interval():
    lo, hi = newcombe_difference(30, 120, 12, 90)
    lo2, hi2 = newcombe_difference(12, 90, 30, 120)
    assert abs(lo - (-hi2)) < 1e-12 and abs(hi - (-lo2)) < 1e-12


def test_interval_contains_the_observed_difference_and_stays_within_minus_one_and_one():
    for k1, n1, k2, n2 in [(0, 10, 10, 10), (3, 50, 9, 40), (50, 50, 0, 50)]:
        lo, hi = newcombe_difference(k1, n1, k2, n2)
        assert -1.0 <= lo <= k1 / n1 - k2 / n2 <= hi <= 1.0


def test_more_data_narrows_the_interval():
    small = newcombe_difference(5, 50, 5, 50)
    large = newcombe_difference(50, 500, 50, 500)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_empty_group_rejected():
    with pytest.raises(ValueError):
        newcombe_difference(0, 0, 1, 5)