"""Extra summary statistics of docs/PROTOCOL.md §10.19 (evaluation seed as the unit).

Ported unchanged from a tested development prototype (kept outside the
repository; ``eval/dev_v2_checks.py`` re-runs its checks against this module
when the prototype folder is present). ``eval.metrics`` uses ``clustered_wilson_ci``,
``signflip_exact_p``, ``holm_adjust`` and ``_table``; the other functions are
kept for analysis. Pure functions on per-episode records; numpy only.

Design: per (policy, obs, sigma) there are a few trained networks (training
seeds), each rolled out on the same evaluation seeds. The evaluation seed is the
independent sampling unit; the networks are few and fixed.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

Z95: float = 1.959963984540054


# ---------------------------------------------------------------------------
# success rate: interval with the evaluation seed as the unit
# ---------------------------------------------------------------------------
def wilson_ci_float(successes: float, n: float, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval; ``successes`` and ``n`` may be non-integers (effective counts)."""
    p = successes / n
    z2 = z * z
    den = 1.0 + z2 / n
    cen = (p + z2 / (2.0 * n)) / den
    half = z * math.sqrt(max(p * (1.0 - p), 0.0) / n + z2 / (4.0 * n * n)) / den
    low = 0.0 if successes <= 0 else max(0.0, cen - half)    # exact at the edges, like eval.stats.wilson_ci
    high = 1.0 if successes >= n else min(1.0, cen + half)
    return (low, high)


def clustered_wilson_ci(per_eval_seed_mean: Sequence[float], n_episodes: int) -> dict[str, Any]:
    """Wilson interval for a pooled success rate when episodes share evaluation seeds.

    ``per_eval_seed_mean[e]`` is the share of the condition's networks that succeeded on
    evaluation seed e. The variance of the pooled rate is estimated between evaluation
    seeds, ``var(m_e, ddof=1) / n_seeds``; its ratio to the binomial variance
    ``p (1 - p) / n_episodes`` is the design effect. The interval is the Wilson interval
    at the effective sample size ``n_episodes / design_effect``, kept between the number
    of evaluation seeds (every network agrees on every seed) and ``n_episodes``
    (independent episodes). At 0% or 100% success the between-seed variance is zero and
    uninformative, so the number of evaluation seeds is used.
    """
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


# ---------------------------------------------------------------------------
# touch minus notouch: exact test with the evaluation seed as the unit
# ---------------------------------------------------------------------------
def signflip_exact_p(int_diffs: Sequence[int]) -> float:
    """Exact two-sided sign-flip (paired randomisation) test.

    ``int_diffs[e]`` is an integer-valued paired difference on evaluation seed e, here
    (touch networks that succeeded) minus (notouch networks that succeeded). Under the
    null hypothesis that the arm labels are exchangeable on every evaluation seed, each
    difference keeps its size and is equally likely to have either sign, independently
    across seeds. The p-value is the exact probability that the absolute sum is at least
    the observed one (integer dynamic programme over all 2^n sign patterns). With every
    difference zero the p-value is 1.0. For one network per arm this is exactly the
    exact McNemar test.
    """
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
    """Holm step-down adjusted p-values (valid under any dependence between the tests)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(pvalues[i])))
        adj[i] = running
    return adj


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n))


# ---------------------------------------------------------------------------
# record-level helpers
# ---------------------------------------------------------------------------
def _table(recs: list[dict[str, Any]], field: str = "success") -> tuple[list[int], list[int], np.ndarray]:
    """(training seeds, eval seeds, array[seed, eval_seed]) for one condition."""
    seeds = sorted({int(r["seed"]) for r in recs})
    evals = sorted({int(r["eval_seed"]) for r in recs})
    tab = np.full((len(seeds), len(evals)), np.nan)
    for r in recs:
        tab[seeds.index(int(r["seed"])), evals.index(int(r["eval_seed"]))] = float(r[field])
    if np.isnan(tab).any():
        raise ValueError("missing (training seed, eval seed) episodes in a condition")
    return seeds, evals, tab


def condition_extras(recs: list[dict[str, Any]], time_limit_s: float = 15.0) -> dict[str, Any]:
    """Extra fields for one (policy, obs, sigma) condition."""
    _seeds, _evals, tab = _table(recs)
    n = int(tab.size)
    out = clustered_wilson_ci(tab.mean(axis=0), n)
    per_seed = tab.mean(axis=1)
    out["per_seed_success_min"] = float(per_seed.min())
    out["per_seed_success_max"] = float(per_seed.max())
    # time: failures counted at the time limit, so every episode is in the sample
    capped = [float(r["time_s"]) if r["success"] else time_limit_s for r in recs]
    out["median_time_s_capped"] = float(np.median(capped))   # equals the limit when fewer than half the episodes succeed
    out["mean_time_s_capped"] = float(np.mean(capped))
    out["n_success"] = int(sum(1 for r in recs if r["success"]))
    # peak force: all episodes, and split by outcome (a failed episode runs to the step limit)
    f_all = [float(r["peak_wrist_force_n"]) for r in recs]
    f_ok = [float(r["peak_wrist_force_n"]) for r in recs if r["success"]]
    f_bad = [float(r["peak_wrist_force_n"]) for r in recs if not r["success"]]
    out["median_peak_force_n"] = float(np.median(f_all))
    out["max_peak_force_n"] = float(np.max(f_all))
    out["mean_peak_force_n_success"] = float(np.mean(f_ok)) if f_ok else None
    out["mean_peak_force_n_failure"] = float(np.mean(f_bad)) if f_bad else None
    k_viol = int(sum(1 for r in recs if r["force_violation"]))
    out["n_force_violation"] = k_viol
    out["force_violation_ci95"] = list(wilson_ci_float(k_viol, n))  # pooled; treat as a rough bound
    return out


def comparison_extras(touch: list[dict[str, Any]], notouch: list[dict[str, Any]],
                      n_resamples: int = 10_000, seed: int = 0, n_comparisons: int = 4) -> dict[str, Any]:
    """Extra fields for one touch-minus-notouch comparison (same policy and sigma)."""
    t_seeds, t_evals, tt = _table(touch)
    n_seeds, n_evals, nn = _table(notouch)
    if t_evals != n_evals:
        raise ValueError("touch and notouch were evaluated on different eval seeds")
    # integer per-eval-seed difference; scaled so it stays an integer with unequal numbers of networks
    v = (len(n_seeds) * tt.sum(axis=0) - len(t_seeds) * nn.sum(axis=0)).astype(np.int64)
    d = tt.mean(axis=0) - nn.mean(axis=0)
    out: dict[str, Any] = {"signflip_p": signflip_exact_p(v.tolist())}
    out["n_eval_seeds_touch_better"] = int((v > 0).sum())
    out["n_eval_seeds_notouch_better"] = int((v < 0).sum())
    out["n_eval_seeds_tied"] = int((v == 0).sum())
    # Bonferroni-widened bootstrap interval from the same resamples as paired_bootstrap_ci95
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_resamples, len(d)))
    means = d[idx].mean(axis=1)
    a = 0.05 / n_comparisons
    lo, hi = np.percentile(means, [100 * a / 2, 100 * (1 - a / 2)])
    out["paired_bootstrap_ci_bonferroni"] = [float(lo), float(hi)]
    out["bootstrap_se"] = float(means.std(ddof=1))
    # training-seed level: all per-network rates, and whether the two arms' ranges overlap
    pt, pn = tt.mean(axis=1), nn.mean(axis=1)
    out["per_seed_touch"] = [float(x) for x in pt]
    out["per_seed_notouch"] = [float(x) for x in pn]
    out["seed_ranges_overlap"] = not (pt.min() > pn.max() or pn.min() > pt.max())
    # McNemar under every pairing of the training seeds (same b - c, different b + c)
    if len(t_seeds) == len(n_seeds):
        import itertools

        ps = []
        for perm in itertools.permutations(range(len(n_seeds))):
            nperm = nn[list(perm), :]
            ps.append(mcnemar_exact(int(((tt == 1) & (nperm == 0)).sum()), int(((tt == 0) & (nperm == 1)).sum())))
        out["mcnemar_p_range_over_seed_pairings"] = [float(min(ps)), float(max(ps))]
    # time: paired difference where both arms succeeded (same training-seed index and eval seed)
    tmap = {(int(r["seed"]), int(r["eval_seed"])): r for r in touch}
    nmap = {(int(r["seed"]), int(r["eval_seed"])): r for r in notouch}
    both = [k for k in sorted(set(tmap) & set(nmap)) if tmap[k]["success"] and nmap[k]["success"]]
    out["n_pairs_both_success"] = len(both)
    out["median_time_diff_s_both_success"] = (
        float(np.median([float(tmap[k]["time_s"]) - float(nmap[k]["time_s"]) for k in both])) if both else None
    )
    return out


def add_holm(comparisons: list[dict[str, Any]], key: str = "signflip_p") -> None:
    """Add ``<key>_holm`` to each comparison entry, adjusting across all entries present."""
    adj = holm_adjust([c[key] for c in comparisons])
    for c, a in zip(comparisons, adj):
        c[f"{key}_holm"] = a
