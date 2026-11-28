"""Small-sample statistics for benchmark comparisons (stdlib only, deterministic).

With ~20 questions a metric difference can be luck. We report a percentile-bootstrap confidence interval for
the mean paired difference and an exact two-sided sign test on per-question wins/losses. Neither makes a
tiny dataset large; they make the uncertainty visible.
"""

from __future__ import annotations

import random
from math import comb
from typing import Sequence

DEFAULT_RESAMPLES = 5000
DEFAULT_SEED = 20240601


def bootstrap_ci(values: Sequence[float], *, alpha: float = 0.05, resamples: int = DEFAULT_RESAMPLES,
                 seed: int = DEFAULT_SEED) -> tuple[float, float, float]:
    """Return (mean, low, high): percentile bootstrap CI of the mean. Empty input -> (nan, nan, nan)."""
    n = len(values)
    if n == 0:
        return (float("nan"),) * 3
    mean = sum(values) / n
    if n == 1 or all(v == values[0] for v in values):
        return mean, mean, mean
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = means[int((alpha / 2) * resamples)]
    hi = means[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return mean, lo, hi


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test p-value; ties are excluded. No informative questions -> 1.0."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)
