"""docs/PROTOCOL.md §10.19 statistics, recomputed from per-episode records.

The evaluation code writes these fields into results/summary.json. The report reads them
from there. This module is a second implementation used for two things only:

1. cross-checking the summary values that decide a README verdict (per-seed rates, whether
   the per-seed ranges overlap, the capped median time), and
2. filling a field that an older summary.json does not have yet; every such field is
   listed in docs/REPORT.md as "computed by analysis/extra_stats.py from the episode records".

Pure functions on the lines of results/eval/*.jsonl; numpy only.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

Z95: float = 1.959963984540054

CONDITION_EXTRA_FIELDS = ("success_ci95_clustered", "design_effect", "n_effective", "median_time_s_capped")
COMPARISON_EXTRA_FIELDS = ("signflip_p", "signflip_p_holm", "per_seed_touch", "per_seed_notouch", "seed_ranges_overlap")


def wilson_ci_float(successes: float, n: float, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval; `successes` and `n` may be effective (non-integer) counts."""
    p = successes / n
    z2 = z * z
    den = 1.0 + z2 / n
    cen = (p + z2 / (2.0 * n)) / den
    half = z * math.sqrt(max(p * (1.0 - p), 0.0) / n + z2 / (4.0 * n * n)) / den
    low = 0.0 if successes <= 0 else max(0.0, cen - half)
    high = 1.0 if successes >= n else min(1.0, cen + half)
    return (low, high)


def table(recs: list[dict[str, Any]], field: str = "success") -> tuple[list[int], list[int], np.ndarray]:
    """(training seeds, evaluation seeds, array[training seed, evaluation seed]) for one condition."""
    seeds = sorted({int(r["seed"]) for r in recs})
    evals = sorted({int(r["eval_seed"]) for r in recs})
    tab = np.full((len(seeds), len(evals)), np.nan)
    for r in recs:
        tab[seeds.index(int(r["seed"])), evals.index(int(r["eval_seed"]))] = float(r[field])
    if np.isnan(tab).any():
        raise ValueError("missing (training seed, evaluation seed) episodes in a condition")
    return seeds, evals, tab


def clustered_wilson(per_eval_seed_mean: Sequence[float], n_episodes: int) -> dict[str, Any]:
    """Wilson interval at the effective sample size n_episodes / design effect, where the design
    effect is the between-evaluation-seed variance of the pooled rate over the binomial variance."""
    m = np.asarray(per_eval_seed_mean, dtype=np.float64)
    n_seeds = int(m.shape[0])
    p = float(m.mean())
    var_binomial = p * (1.0 - p) / n_episodes
    if n_seeds < 2 or var_binomial <= 0.0:
        deff = None
        n_eff = float(min(n_seeds, n_episodes))
    else:
        deff = float(m.var(ddof=1) / n_seeds / var_binomial)
        n_eff = float(min(max(n_episodes / deff if deff > 0 else n_episodes, n_seeds), n_episodes))
    lo, hi = wilson_ci_float(p * n_eff, n_eff)
    return {"success_ci95_clustered": [lo, hi], "design_effect": deff, "n_effective": n_eff}


def signflip_exact_p(int_diffs: Sequence[int]) -> float:
    """Exact two-sided sign-flip test on integer paired differences (one per evaluation seed)."""
    obs = abs(sum(int(x) for x in int_diffs))
    counts: dict[int, int] = {0: 1}
    for x in int_diffs:
        a = abs(int(x))
        nxt: dict[int, int] = {}
        for s, w in counts.items():
            nxt[s + a] = nxt.get(s + a, 0) + w
            nxt[s - a] = nxt.get(s - a, 0) + w
        counts = nxt
    total = sum(counts.values())
    return sum(w for s, w in counts.items() if abs(s) >= obs) / total


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(pvalues[i])))
        adj[i] = running
    return adj


def condition_extras(recs: list[dict[str, Any]], time_limit_s: float) -> dict[str, Any]:
    """§10.19 fields of one (policy, obs, sigma) condition."""
    _s, _e, tab = table(recs)
    out = clustered_wilson(tab.mean(axis=0), int(tab.size))
    capped = [float(r["time_s"]) if r["success"] else float(time_limit_s) for r in recs]
    out["median_time_s_capped"] = float(np.median(capped))
    return out


def comparison_extras(touch: list[dict[str, Any]], notouch: list[dict[str, Any]]) -> dict[str, Any]:
    """§10.19 fields of one touch-minus-notouch comparison, except the Holm adjustment."""
    ts, te, tt = table(touch)
    ns, ne, nn = table(notouch)
    if te != ne:
        raise ValueError("touch and notouch were evaluated on different evaluation seeds")
    v = (len(ns) * tt.sum(axis=0) - len(ts) * nn.sum(axis=0)).astype(np.int64)
    pt, pn = tt.mean(axis=1), nn.mean(axis=1)
    return {"signflip_p": signflip_exact_p(v.tolist()),
            "per_seed_touch": [float(x) for x in pt], "per_seed_notouch": [float(x) for x in pn],
            "seed_ranges_overlap": bool(not (pt.min() > pn.max() or pn.min() > pt.max()))}
