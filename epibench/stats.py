"""Paired comparisons of two arms matched on seed.

Effect: the gap, exp(median log error ratio) (< 1: first arm better).
- Independent pairs: sign test and order-statistic interval for the median.
- Pairs grouped by seed: cluster bootstrap interval and sign-flip test over seeds.
Holm correction within a family; equivalence if the interval lies in [1/MARGIN, MARGIN].
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom, binomtest, spearmanr

BOOTSTRAP = 10000
LEVEL = 0.95
MARGIN = 1.1          # equivalence: within 10 %


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, same order as given."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def gap(ratios) -> float:
    """Median of ratios on the log scale: exp(median(log ratio))."""
    return float(np.exp(np.median(np.log(np.asarray(ratios, float)))))


def median_interval(values, level=LEVEL):
    """Order-statistic interval for the median: (low, high, coverage)."""
    x, n = np.sort(np.asarray(values, float)), len(values)
    k = int(binom.ppf((1 - level) / 2, n, 0.5))
    if k < 1:
        return -np.inf, np.inf, 1.0
    return float(x[k - 1]), float(x[n - k]), float(1 - 2 * binom.cdf(k - 1, n, 0.5))


def sign_test(values) -> float:
    """Exact two-sided sign test of median zero (zeros dropped)."""
    values = np.asarray(values, float)
    positive, nonzero = int((values > 0).sum()), int((values != 0).sum())
    return float(binomtest(positive, nonzero, 0.5).pvalue) if nonzero else 1.0


@dataclass(frozen=True)
class Paired:
    n: int                # pairs
    ratio: float          # gap: median of a / b on the log scale
    low: float            # 95 % interval of the gap (order statistics or cluster bootstrap)
    high: float
    wins: int             # pairs where a < b
    p: float              # sign test (independent pairs) or sign-flip test (clustered), two-sided

    @property
    def equivalent(self) -> bool:
        return 1 / MARGIN <= self.low and self.high <= MARGIN


def paired(a, b) -> Paired:
    """Compare arm a with arm b on independent matched pairs (errors, lower is better)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    log_ratio = np.log(a / b)
    low, high, _ = median_interval(log_ratio)
    return Paired(len(a), gap(a / b), float(np.exp(low)), float(np.exp(high)),
                  int((a < b).sum()), sign_test(-log_ratio))


def clustered(a, b, clusters, seed=0) -> Paired:
    """Compare arm a with arm b on pairs grouped into equal-size clusters (seeds):
    cluster bootstrap interval, exact sign-flip test with whole clusters flipped."""
    a, b, clusters = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    log_ratio = np.log(a / b)
    groups = np.array([log_ratio[clusters == c] for c in np.unique(clusters)])   # (G, m)
    G = len(groups)
    draws = np.random.default_rng(seed).integers(0, G, (BOOTSTRAP, G))
    medians = np.median(groups[draws].reshape(BOOTSTRAP, -1), axis=1)
    low, high = np.percentile(medians, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2])
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=G)))
    flipped = np.abs(np.median((signs[:, :, None] * groups[None]).reshape(len(signs), -1), axis=1))
    observed = abs(np.median(log_ratio))
    p = float(np.mean(flipped >= observed - 1e-12))
    return Paired(len(a), gap(a / b), float(np.exp(low)), float(np.exp(high)), int((a < b).sum()), p)


@dataclass(frozen=True)
class Location:
    n: int                # independent units (seeds)
    median: float
    low: float            # interval for the median (order statistics)
    high: float
    p: float              # sign test of median zero


def location(values) -> Location:
    values = np.asarray(values, float)
    low, high, _ = median_interval(values)
    return Location(len(values), float(np.median(values)), low, high, sign_test(values))


def by_cluster(values, clusters):
    """Median of the values of each cluster (one value per independent unit)."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    return np.array([np.median(values[clusters == c]) for c in np.unique(clusters)])


def trend(levels, log_ratios, clusters=None) -> Location:
    """Monotone trend of log_ratios (rows, L) along levels (L,): Spearman per row,
    median per cluster, sign test over clusters."""
    rho = np.array([spearmanr(levels, row).statistic for row in np.asarray(log_ratios)])
    return location(rho if clusters is None else by_cluster(rho, clusters))


def slopes(levels, log_ratios):
    """Least-squares slope of each row of log_ratios (rows, L) against levels (L,)."""
    return np.polyfit(np.asarray(levels, float), np.asarray(log_ratios, float).T, 1)[0]
