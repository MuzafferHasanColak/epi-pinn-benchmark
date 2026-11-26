import numpy as np
import pytest

from epibench import stats


def test_holm_matches_the_definition():
    # sorted p 0.01, 0.02, 0.04 -> 3 x 0.01, max(0.03, 2 x 0.02), max(0.04, 1 x 0.04)
    np.testing.assert_allclose(stats.holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
    assert stats.holm([0.5, 0.6]).tolist() == [1.0, 1.0]


def test_gap_is_reciprocal_for_an_even_number_of_pairs():
    r = np.array([0.5, 0.8, 0.9, 1.0, 1.2, 3.0])
    assert stats.gap(r) == pytest.approx(1 / stats.gap(1 / r))
    assert stats.gap(r) == pytest.approx(np.sqrt(0.9 * 1.0))


def test_median_interval_uses_the_2nd_and_9th_of_ten_values():
    low, high, coverage = stats.median_interval(np.arange(10.0))
    assert (low, high) == (1.0, 8.0)
    assert coverage == pytest.approx(1 - 2 * 11 / 1024)


def test_paired_sign_test_and_interval():
    b = np.random.default_rng(1).uniform(1, 2, 10)
    result = stats.paired(0.5 * b, b)
    assert result.ratio == pytest.approx(0.5) and result.low == pytest.approx(0.5)
    assert result.wins == 10 and result.p == pytest.approx(2 / 1024) and result.n == 10
    ratios = np.array([0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 1.02, 1.05, 1.3])
    mixed = stats.paired(ratios * b, b)
    assert (mixed.low, mixed.high) == pytest.approx((0.8, 1.05))       # 2nd and 9th smallest
    assert mixed.wins == 7 and mixed.p == pytest.approx(2 * 176 / 1024)


def test_equivalence_needs_the_interval_within_ten_percent():
    assert stats.Paired(10, 1.0, 0.95, 1.08, 5, 1.0).equivalent
    assert not stats.Paired(10, 1.0, 0.89, 1.05, 5, 1.0).equivalent


def test_clustered_flips_whole_clusters():
    rng = np.random.default_rng(2)
    clusters = np.tile(np.arange(10), 6)
    b = rng.uniform(1, 2, 60)
    result = stats.clustered(0.5 * b * rng.uniform(0.9, 1.1, 60), b, clusters)
    assert result.p == pytest.approx(2 / 1024) and result.wins == 60
    assert result.low <= result.ratio <= result.high < 1
    # one shared effect per cluster, half the clusters each way: no evidence
    effect = np.where(np.arange(10) < 5, 0.5, 2.0)[clusters]
    assert stats.clustered(effect * b, b, clusters).p == pytest.approx(1.0)


def test_trend_summarises_rows_per_cluster():
    levels = np.array([1, 2, 4, 7, 14, 28])
    falling = -np.log(levels)[None, :] + np.random.default_rng(3).normal(0, 0.1, (60, 6))
    result = stats.trend(levels, falling, np.tile(np.arange(10), 6))
    assert result.median < -0.8 and result.p == pytest.approx(2 / 1024) and result.n == 10


def test_slopes_per_row():
    levels = np.arange(3, 9)
    rows = np.array([0.1 * levels, -0.2 * levels + 1])
    np.testing.assert_allclose(stats.slopes(levels, rows), [0.1, -0.2])
