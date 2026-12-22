"""The five result figures. Each function reads loaded pipeline outputs and writes one PNG."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

from analysis.load import FAILURE_MODES, OBS_MODES, POLICIES, Inputs, fmt_sigma
from analysis.style import (AXIS, FAILURE_COLOR, FAILURE_LABEL, INK, INK_SECONDARY, LIMIT_RED, OBS_COLOR,
                            OBS_HATCH, OBS_LABEL, POLICY_LABEL, apply_style, finish, plt)


POLICY_SHORT = {"act": "ACT", "diffusion": "Diffusion\nPolicy", "expert": "Scripted\nexpert"}
OBS_SHORT = {"touch": "touch", "notouch": "no touch"}


def _sigma_title(s: float) -> str:
    return f"hole estimate noise σ = {fmt_sigma(s)} mm"


def _obs_legend(fig, extra=()) -> None:
    handles = [Patch(facecolor=OBS_COLOR[o], hatch=OBS_HATCH[o], edgecolor="white", label=OBS_LABEL[o]) for o in OBS_MODES]
    fig.legend(handles=handles + list(extra), loc="upper center", ncol=len(handles) + len(extra),
               bbox_to_anchor=(0.5, 1.04))


def success_by_condition(inp: Inputs, path: Path) -> Path:
    apply_style()
    sigmas = inp.sigmas
    fig, axes = plt.subplots(1, len(sigmas), figsize=(4.4 * len(sigmas), 3.7), sharey=True, squeeze=False)
    has_expert = False
    for ax, s in zip(axes[0], sigmas):
        for j, pol in enumerate(POLICIES):
            for k, obs in enumerate(OBS_MODES):
                c = inp.cond(pol, obs, s)
                if c is None:
                    continue
                x = j + (k - 0.5) * 0.36
                r = c["success_rate"]
                lo, hi = c["success_ci95"]
                ax.bar(x, r, width=0.32, color=OBS_COLOR[obs], hatch=OBS_HATCH[obs], edgecolor="white", linewidth=1.0)
                ax.errorbar(x, r, yerr=[[max(r - lo, 0.0)], [max(hi - r, 0.0)]], color=INK, capsize=3, lw=1.0)
                ax.text(x, hi + 0.02, f"{100 * r:.1f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
        e = inp.expert(s)
        if e is not None:
            has_expert = True
            ax.axhline(e["success_rate"], ls="--", lw=1.0, color=INK_SECONDARY)
            ax.text(1.5, e["success_rate"] + 0.012, f"expert {100 * e['success_rate']:.1f}%", ha="right", va="bottom",
                    fontsize=8, color=INK_SECONDARY)
        ax.set_xticks(range(len(POLICIES)), [POLICY_LABEL[p] for p in POLICIES])
        ax.set_xlim(-0.5, len(POLICIES) - 0.5)
        ax.set_ylim(0, 1.12)
        ax.set_title(_sigma_title(s))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    n = sorted({c["n_episodes"] for c in inp.summary["conditions"]})
    axes[0][0].set_ylabel(f"insertion success (Wilson 95% CI, n = {'/'.join(map(str, n))} per bar)")
    extra = [Line2D([], [], ls="--", lw=1.0, color=INK_SECONDARY, label="scripted expert")] if has_expert else []
    _obs_legend(fig, extra)
    finish(fig, path, inp.synthetic)
    return path


def time_to_insert_cdf(inp: Inputs, path: Path) -> Path:
    apply_style()
    fig, axes = plt.subplots(1, len(POLICIES), figsize=(4.4 * len(POLICIES), 3.7), sharey=True, squeeze=False)
    styles = ["-", "--", ":", "-."]
    tmax = max([e["time_s"] for e in inp.episodes] or [15.0])
    for ax, pol in zip(axes[0], POLICIES):
        for obs in OBS_MODES:
            for i, s in enumerate(inp.sigmas):
                t = np.sort([e["time_s"] for e in inp.eps(pol, obs, s) if e["success"]])
                label = f"{OBS_LABEL[obs]}, σ = {fmt_sigma(s)} mm (n = {len(t)})"
                if len(t) == 0:
                    ax.plot([], [], color=OBS_COLOR[obs], ls=styles[i % 4], label=label + " no successes")
                    continue
                ax.step(np.r_[0.0, t, tmax], np.r_[0.0, np.arange(1, len(t) + 1) / len(t), 1.0], where="post",
                        color=OBS_COLOR[obs], ls=styles[i % 4], label=label)
        ax.set_title(POLICY_LABEL[pol])
        ax.set_xlabel("time to insert (s), successful episodes only")
        ax.set_xlim(0, tmax)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8)
    axes[0][0].set_ylabel("fraction of successful episodes finished")
    finish(fig, path, inp.synthetic)
    return path


def peak_force(inp: Inputs, path: Path, force_limit_n: float) -> Path:
    apply_style()
    sigmas = inp.sigmas
    fig, axes = plt.subplots(1, len(sigmas), figsize=(4.6 * len(sigmas), 3.8), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)  # jitter only
    for ax, s in zip(axes[0], sigmas):
        ticks, labels = [], []
        groups = [(pol, obs) for pol in POLICIES for obs in OBS_MODES]
        if inp.eps("expert", None, s):
            groups.append(("expert", None))
        for x, (pol, obs) in enumerate(groups):
            vals = np.array([e["peak_wrist_force_n"] for e in inp.eps(pol, obs, s)], dtype=float)
            if len(vals) == 0:
                continue
            color = OBS_COLOR[obs] if obs else INK_SECONDARY
            ax.scatter(x + rng.uniform(-0.16, 0.16, len(vals)), vals, s=6, color=color, alpha=0.35, linewidths=0, zorder=2)
            ax.boxplot([vals], positions=[x], widths=0.5, showfliers=False, patch_artist=True, zorder=3,
                       boxprops=dict(facecolor="none", edgecolor=INK, linewidth=1.0),
                       medianprops=dict(color=INK, linewidth=1.6), whiskerprops=dict(color=INK, linewidth=1.0),
                       capprops=dict(color=INK, linewidth=1.0))
            ticks.append(x)
            labels.append(f"{POLICY_SHORT[pol]}\n{OBS_SHORT[obs]}" if obs else "Scripted\nexpert")
        ax.axhline(force_limit_n, color=LIMIT_RED, ls="--", lw=1.2)
        ax.text(len(groups) - 0.5, force_limit_n, f"{force_limit_n:g} N limit ", ha="right", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(ticks, labels, fontsize=7.5)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(_sigma_title(s))
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("peak wrist force per episode (N)")
    axes[0][0].set_ylim(bottom=0)
    fig.text(0.5, -0.09, "Box: quartiles and median; whiskers: 1.5 × IQR; dots: every episode.", ha="center",
             va="top", fontsize=8, color=INK_SECONDARY)
    finish(fig, path, inp.synthetic)
    return path


def failure_modes(inp: Inputs, path: Path) -> Path:
    apply_style()
    sigmas = inp.sigmas
    fig, axes = plt.subplots(1, len(sigmas), figsize=(4.6 * len(sigmas), 3.8), sharey=True, squeeze=False)
    unknown = sorted({m for c in inp.summary["conditions"] for m in c["failure_modes"]} - set(FAILURE_MODES) - {"none"})
    for ax, s in zip(axes[0], sigmas):
        groups = [(pol, obs) for pol in POLICIES for obs in OBS_MODES]
        for x, (pol, obs) in enumerate(groups):
            c = inp.cond(pol, obs, s)
            if c is None:
                continue
            bottom = 0.0
            for mode in list(FAILURE_MODES) + unknown:
                share = c["failure_modes"].get(mode, 0) / c["n_episodes"]
                if share <= 0:
                    continue
                ax.bar(x, share, bottom=bottom, width=0.6, color=FAILURE_COLOR.get(mode, AXIS), edgecolor="white", linewidth=1.5)
                if share >= 0.06:
                    ax.text(x, bottom + share / 2, f"{c['failure_modes'][mode]}", ha="center", va="center", fontsize=7.5,
                            color="#0b0b0b" if mode == "stuck_on_surface" else "white")
                bottom += share
        ax.set_xticks(range(len(groups)), [f"{POLICY_SHORT[p]}\n{OBS_SHORT[o]}" for p, o in groups], fontsize=8)
        ax.set_title(_sigma_title(s))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("failed episodes, share of all episodes\n(number in bar = episode count)")
    handles = [Patch(facecolor=FAILURE_COLOR.get(m, AXIS), label=FAILURE_LABEL.get(m, m)) for m in list(FAILURE_MODES) + unknown]
    fig.legend(handles=handles, loc="upper center", ncol=min(5, len(handles)), bbox_to_anchor=(0.5, 1.05))
    finish(fig, path, inp.synthetic)
    return path


def search_paths(inp: Inputs, traces: list[dict], path: Path, clearance_m: float, n_seeds: int = 6) -> Path | None:
    """xy end-effector paths for the first `n_seeds` eval seeds (a fixed rule, not a selection),
    training seed 0, lowest sigma. Touch and notouch share each panel: same eval seed, same hole.
    The small square is the set of peg-centre positions that fit the hole (true centre ± clearance)."""
    apply_style()
    pol_traces = [t for t in traces if t.get("kind", "policy") == "policy"]
    if not pol_traces:
        return None
    sigma = min(t["sigma_mm"] for t in pol_traces)
    pol_traces = [t for t in pol_traces if t["sigma_mm"] == sigma]
    seeds = sorted({t["eval_seed"] for t in pol_traces})[:n_seeds]
    fig, axes = plt.subplots(len(POLICIES), len(seeds), figsize=(2.3 * len(seeds), 2.9 * len(POLICIES)),
                             squeeze=False, sharex=True, sharey=True)
    half = 1000 * clearance_m
    lim = 4.0   # one scale for every panel, so panels can be compared
    for i, pol in enumerate(POLICIES):
        for j, es in enumerate(seeds):
            ax = axes[i][j]
            outcome = []
            for obs in OBS_MODES:
                tr = next((t for t in pol_traces if t["policy"] == pol and t["obs"] == obs and t["eval_seed"] == es), None)
                if tr is None:
                    continue
                xy = 1000 * (tr["ee_xyz"][:, :2] - tr["true_hole_xy"][None, :])
                est = 1000 * (tr["hole_estimate"] - tr["true_hole_xy"])
                # the approach from far away is not informative: show the path once it is near the hole
                near = np.flatnonzero(np.abs(xy).max(axis=1) < 25.0)
                xy = xy[near[0]:] if len(near) else xy
                ax.plot(xy[:, 0], xy[:, 1], color=OBS_COLOR[obs], ls="-" if obs == "touch" else "--", lw=1.2, alpha=0.9)
                ax.plot(xy[-1, 0], xy[-1, 1], marker="o", ms=5, color=OBS_COLOR[obs], markeredgecolor="white", markeredgewidth=1.0)
                ax.plot(est[0], est[1], marker="x", ms=6, color=INK, mew=1.4)
                lim = max(lim, float(np.abs(xy).max()) + 1.0, float(np.abs(est).max()) + 1.0)
                outcome.append(f"{OBS_LABEL[obs]}: {'inserted' if tr['success'] else 'failed'}"
                               + ("" if tr.get("matches_eval_record", True) else " (*)"))
            ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, facecolor=INK, edgecolor=INK, lw=0.8, alpha=0.75, zorder=5))
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ax.set_title(f"{POLICY_LABEL[pol]}, eval seed {es}\n" + "\n".join(outcome), fontsize=7)
            if i == len(POLICIES) - 1:
                ax.set_xlabel("x − true hole x (mm)", fontsize=7.5)
            if j == 0:
                ax.set_ylabel("y − true hole y (mm)", fontsize=7.5)
    handles = [Line2D([], [], color=OBS_COLOR["touch"], ls="-", lw=1.4, label=OBS_LABEL["touch"]),
               Line2D([], [], color=OBS_COLOR["notouch"], ls="--", lw=1.4, label=OBS_LABEL["notouch"]),
               Line2D([], [], color=INK, marker="o", ls="", ms=5, markeredgecolor="white", label="final position"),
               Line2D([], [], color=INK, marker="x", ls="", ms=6, label="hole estimate given to the policy"),
               Patch(facecolor=INK, edgecolor=INK, alpha=0.75, label="where the peg fits (true hole centre ± clearance)")]
    lim = min(lim, 25.0)
    axes[0][0].set_xlim(-lim, lim)
    axes[0][0].set_ylim(-lim, lim)
    fig.suptitle(f"End-effector xy paths, σ = {fmt_sigma(sigma)} mm, training seed 0, first {len(seeds)} eval seeds",
                 y=1.0, fontsize=10)
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.965), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=3.0)
    finish(fig, path, inp.synthetic)
    return path
