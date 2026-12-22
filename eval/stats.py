"""Statistics for the paired evaluation (docs/PROTOCOL.md §8).

Pure functions on counts and arrays; no simulator or policy imports.

* ``wilson_ci``           95% Wilson score interval for a success rate.
* ``paired_bootstrap_ci`` percentile bootstrap over evaluation seeds for the
                          touch-minus-notouch difference in success rate.
* ``mcnemar_exact``       exact (binomial) two-sided McNemar test on paired
                          episode outcomes.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Z95: float = 1.959963984540054  # standard normal 97.5th percentile


def wilson_ci(successes: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion.

    Returns ``(low, high)``, or ``None`` when ``n == 0`` (no interval exists).
    The interval is exact at the edges: ``low == 0`` when ``successes == 0`` and
    ``high == 1`` when ``successes == n``.
    """
    k, n = int(successes), int(n)
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= successes <= n, got successes={k}, n={n}")
    if n == 0:
        return None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return (low, high)


def bootstrap_indices(n: int, n_resamples: int, seed: int) -> np.ndarray:
    """Resampling index matrix of shape ``(n_resamples, n)``, drawn with replacement.

    Kept as its own function so the draw is defined in exactly one place:
    ``numpy.random.default_rng(seed).integers(0, n, size=(n_resamples, n))``.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_resamples, n))


def paired_bootstrap_ci(
    per_seed_diff: Sequence[float] | np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Percentile bootstrap CI for the mean of paired differences.

    ``per_seed_diff[j]`` is the touch-minus-notouch difference in success on
    evaluation seed ``j`` (averaged over the training seeds evaluated on it).
    Evaluation seeds are resampled with replacement, so every episode that
    shares a hole position and estimate noise stays together in a resample.
    Training seeds are *not* resampled: the interval describes uncertainty from
    the evaluation episodes for these particular trained networks, not
    variation between training runs.

    Returns ``(low, high)`` at the ``alpha/2`` and ``1 - alpha/2`` percentiles
    (numpy's default linear interpolation), or ``None`` for an empty input.
    """
    d = np.asarray(per_seed_diff, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError("per_seed_diff must be one-dimensional")
    n = d.shape[0]
    if n == 0:
        return None
    idx = bootstrap_indices(n, n_resamples, seed)
    means = d[idx].mean(axis=1)
    low, high = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return (float(low), float(high))


def mcnemar_counts(a: Sequence[bool], b: Sequence[bool]) -> tuple[int, int]:
    """Discordant-pair counts for paired binary outcomes.

    Returns ``(n_a_only, n_b_only)``: pairs where only ``a`` succeeded and
    pairs where only ``b`` succeeded.
    """
    if len(a) != len(b):
        raise ValueError("paired outcome lists must have the same length")
    a_only = sum(1 for x, y in zip(a, b) if bool(x) and not bool(y))
    b_only = sum(1 for x, y in zip(a, b) if bool(y) and not bool(x))
    return (a_only, b_only)


def mcnemar_exact(n_a_only: int, n_b_only: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant-pair counts.

    Under the null hypothesis the smaller count is Binomial(n, 0.5) with
    ``n = n_a_only + n_b_only``; the p-value is ``2 * P(X <= min)``, capped at 1.
    With no discordant pairs there is no evidence either way and the p-value
    is 1.0.
    """
    b, c = int(n_a_only), int(n_b_only)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))
