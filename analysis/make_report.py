"""Regenerate every figure, the demo video, README.md and docs/REPORT.md.

    python -m analysis.make_report                 # real results/ -> README.md, docs/, media/
    python -m analysis.make_report --fixture       # synthetic dry-run -> under runs/_scratch/

Integrity guard (docs/PROTOCOL.md §10.7): when any input is synthetic (a fixture, a scratch path,
or a file carrying a `synthetic` marker), output is allowed only under runs/_scratch/. The
real README.md, docs/ and media/ are never written from synthetic inputs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analysis import plots, report, video
from analysis.claims import Claims, audit_numbers
from analysis.load import REPO_ROOT, Inputs, fill_extras, fmt_sigma, load_inputs, load_traces

SCRATCH_ROOT = REPO_ROOT / "runs" / "_scratch"
FIXTURES = REPO_ROOT / "analysis" / "fixtures"
PROTECTED = (REPO_ROOT / "README.md", REPO_ROOT / "docs", REPO_ROOT / "media", REPO_ROOT / "results")


class GuardError(SystemExit):
    pass


def _inside(path: Path, parent: Path) -> bool:
    path, parent = path.resolve(), parent.resolve()
    return path == parent or parent in path.parents


class OutputGuard:
    """Resolves output paths and refuses any write that would mix synthetic data into real outputs."""

    def __init__(self, out_dir: Path, synthetic: bool, reasons: list[str]):
        self.out_dir, self.synthetic, self.reasons = Path(out_dir).resolve(), synthetic, reasons
        self.check(self.out_dir)

    def check(self, path: Path) -> Path:
        path = Path(path).resolve()
        if self.synthetic:
            if any(_inside(path, p) for p in PROTECTED) or not _inside(path, SCRATCH_ROOT):
                raise GuardError("REFUSED: the inputs are synthetic (" + "; ".join(self.reasons) + f"), so nothing may be "
                                 f"written to {path}. Synthetic output is allowed only under {SCRATCH_ROOT}.")
        elif not _inside(path, self.out_dir):
            raise GuardError(f"REFUSED: {path} is outside the output directory {self.out_dir}.")
        return path

    def path(self, *parts: str) -> Path:
        p = self.check(self.out_dir.joinpath(*parts))
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_text(self, text: str, *parts: str) -> Path:
        p = self.path(*parts)
        p.write_text(text, encoding="utf-8", newline="\n")
        return p


def real_video(guard: OutputGuard, mode: str) -> dict | None:
    """Real inputs: the side-by-side MuJoCo render of analysis/demo_video.py (same evaluation episode for every panel)."""
    import json
    meta_path = guard.path("media", "demo_meta.json")
    if mode in ("auto", "render"):
        from analysis import demo_video
        demo_video.main(["--out_dir", str(meta_path.parent)])
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta if meta.get("generated_by") == "python -m analysis.demo_video" else None


def make_video(inp: Inputs, guard: OutputGuard, traces: list[dict], k: dict, mode: str, traces_dir: Path) -> dict | None:
    if mode == "none":
        return None
    if not inp.synthetic and mode != "trace":
        return real_video(guard, mode)
    choice = video.choose_demo_episodes(inp)
    hz = float(k["CONTROL_HZ"])
    side, depth = float(k["CLEARANCE_M"]), float(k["SUCCESS_DEPTH_M"])
    meta: dict = {"choice": choice, "segments": [], "synthetic": inp.synthetic}
    plan = [("expert", "expert", "touch", 0, choice["expert"])]
    for kind in ("success", "failure"):
        if choice[kind] is not None:
            plan.append((kind, choice["policy"], choice["obs"], choice["seed"], choice[kind]))
        else:
            meta.setdefault("missing", []).append(kind)

    def find_trace(policy, obs, seed, ep, want_success):
        if inp.synthetic:   # fixtures hold only a few traces: take the first one with the wanted outcome
            cands = [t for t in traces if t["policy"] == policy and (policy == "expert" or t["obs"] == obs)]
            if want_success is not None:
                cands = [t for t in cands if t["success"] == want_success] or cands
            return cands[0] if cands else None
        return next((t for t in traces if t["policy"] == policy and t["eval_seed"] == ep["eval_seed"]
                     and t["sigma_mm"] == float(ep["sigma_mm"]) and (policy == "expert" or (t["obs"] == obs and t["seed"] == seed))), None)

    def segments(use_render: bool):
        for kind, policy, obs, seed, ep in plan:
            want = None if kind == "expert" else kind == "success"
            frames: list = []
            tr = None
            if use_render and not inp.synthetic:
                from analysis import rollouts
                tr = rollouts.record_trace(inp, policy, obs, seed, ep["sigma_mm"], ep["eval_seed"], traces_dir, render=True,
                                           on_frame=lambda f, *_: frames.append(f))
            if tr is None:
                tr = find_trace(policy, obs, seed, ep, want)
                if tr is None and not inp.synthetic:
                    from analysis import rollouts
                    tr = rollouts.record_trace(inp, policy, obs, seed, ep["sigma_mm"], ep["eval_seed"], traces_dir)
            if tr is None:
                continue
            if not frames:
                frames = video.trace_frames(tr, side, depth, hz, stride=2)
                meta["mode"] = "trace_animation"
            shown = dict(ep, eval_seed=tr["eval_seed"], sigma_mm=tr["sigma_mm"])
            actual_kind = kind if kind == "expert" else ("success" if tr["success"] else "failure")
            caption, sub = video.segment_caption(actual_kind, choice, shown)
            if kind == "expert":
                caption += ": success" if tr["success"] else ": failure"
            meta["segments"].append({"kind": kind, "shown_outcome": actual_kind, "policy": policy, "obs": obs, "seed": seed,
                                     "eval_seed": tr["eval_seed"], "sigma_mm": tr["sigma_mm"], "steps": tr["steps"],
                                     "matches_eval_record": bool(tr.get("matches_eval_record", True))})
            yield caption, sub, frames

    use_render = mode in ("auto", "render") and not inp.synthetic
    meta["mode"] = "render" if use_render else "trace_animation"
    stats = video.write_video(segments(use_render), guard.path("media", "demo.mp4"), guard.path("media", "demo.gif"),
                              fps=max(1, int(hz) // 2), synthetic=inp.synthetic)   # every 2nd control step: real time
    meta.update(stats)
    video.write_meta(guard.path("media", "demo_meta.json"), meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default=None, help="default: results/")
    ap.add_argument("--data_dir", default=None, help="default: data/")
    ap.add_argument("--traces_dir", default=None, help="default: runs/analysis_traces/")
    ap.add_argument("--out_dir", default=None, help="default: the repo root (real inputs) or a folder under runs/_scratch/ (fixtures)")
    ap.add_argument("--fixture", action="store_true", help="dry-run on the synthetic inputs in analysis/fixtures/")
    ap.add_argument("--video", choices=("auto", "render", "trace", "keep", "none"), default="auto",
                    help="auto/render: real inputs re-render media/demo.* with analysis.demo_video (needs MUJOCO_GL=egl); "
                         "keep: reuse the existing media/demo_meta.json; trace: matplotlib animation")
    ap.add_argument("--skip_rollouts", action="store_true", help="reuse traces already in --traces_dir")
    ap.add_argument("--strict", action="store_true", help="exit non-zero on any consistency problem or untraced README number")
    args = ap.parse_args(argv)

    results_dir = Path(args.results_dir or (FIXTURES / "results" if args.fixture else REPO_ROOT / "results"))
    data_dir = Path(args.data_dir or (FIXTURES / "data" if args.fixture else REPO_ROOT / "data"))
    inp = load_inputs(results_dir, data_dir, Path("."))
    traces_dir = Path(args.traces_dir or (FIXTURES / "traces" if inp.synthetic else REPO_ROOT / "runs" / "analysis_traces"))
    out_dir = Path(args.out_dir or (SCRATCH_ROOT / "report_dryrun" if inp.synthetic else REPO_ROOT))
    guard = OutputGuard(out_dir, inp.synthetic, inp.synthetic_reasons)   # raises before anything is written
    print(f"inputs: {results_dir}  synthetic={inp.synthetic}  ->  {guard.out_dir}")
    for p in inp.problems:
        print(f"PROBLEM: {p}")

    k, k_src = report.task_constants(require_module=not inp.synthetic)
    fill_extras(inp, float(k["MAX_STEPS"]) / float(k["CONTROL_HZ"]))   # docs/PROTOCOL.md §10.19 fields
    for d in inp.derived:
        print(f"NOTE: summary.json lacks a docs/PROTOCOL.md §10.19 field; computed from the episode records: {d}")
    # the README says the expert's decisions use the wrist force/torque and its one taxel rule never fired
    report.expert_checks(inp)
    claims = Claims()

    # ---- traces for the path figure (real inputs: replay episodes; fixtures: bundled synthetic traces)
    if not inp.synthetic and not args.skip_rollouts:
        from analysis import rollouts
        rollouts.record_search_path_traces(inp, traces_dir)
    traces = load_traces(traces_dir) if traces_dir.exists() else []
    if not inp.synthetic and any(t.get("synthetic") for t in traces):
        raise GuardError(f"REFUSED: {traces_dir} contains synthetic traces but the inputs are real.")

    # ---- figures
    figures = [
        ("media/success_by_condition.png", inp.summary_src, "success_rate, success_ci95 and expert.success_rate"),
        ("media/time_to_insert_cdf.png", inp.eval_src, "empirical CDF of time_s over episodes with success = true"),
        ("media/peak_force.png", inp.eval_src, "peak_wrist_force_n of every episode; limit from the task constants"),
        ("media/failure_modes.png", inp.summary_src, "failure_modes counts divided by n_episodes"),
    ]
    plots.success_by_condition(inp, guard.path("media", "success_by_condition.png"))
    plots.time_to_insert_cdf(inp, guard.path("media", "time_to_insert_cdf.png"))
    plots.peak_force(inp, guard.path("media", "peak_force.png"), float(k["FORCE_LIMIT_N"]))
    plots.failure_modes(inp, guard.path("media", "failure_modes.png"))
    have_paths = plots.search_paths(inp, traces, guard.path("media", "search_paths.png"), float(k["CLEARANCE_M"])) is not None
    if have_paths:
        try:
            traces_txt = traces_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            traces_txt = traces_dir.name
        unpublished = "" if inp.synthetic else "; not published, replaying needs the trained checkpoints"
        figures.append(("media/search_paths.png", f"{traces_txt}/*.npz (replays of evaluation episodes{unpublished})",
                        "end-effector xy relative to the true hole; first evaluation seeds, training seed 0"))
    else:
        print("WARNING: no traces found, search_paths.png was not written")

    # ---- video
    demo_meta = None
    try:
        demo_meta = make_video(inp, guard, traces, k, "trace" if args.video == "trace" else args.video, traces_dir)
    except GuardError:
        raise
    except Exception as exc:  # the video must never block the report; the failure is disclosed in the README
        print(f"WARNING: demo video failed: {type(exc).__name__}: {exc}")
    if demo_meta:
        rule_src = ("episode rule in analysis/demo_video.py, set after the evaluation" if demo_meta.get("mode") == "render"
                    else "episode rule in analysis/video.py")
        figures.append(("media/demo.mp4, media/demo.gif", "media/demo_meta.json", f"mode: {demo_meta.get('mode')}; {rule_src}"))

    # ---- deviations: detected from outputs, plus the hand-written public list
    # the public list is a template: every number in it is read from a file now (fixtures in a dry-run)
    public_dev = report.fill_template(report.read_optional(report.ANALYSIS_DIR / "deviations_public.md"), inp, claims)
    interpretation = report.read_optional(report.ANALYSIS_DIR / "interpretation.md") if not inp.synthetic else ""
    if not inp.synthetic and not public_dev.strip():
        print("WARNING: analysis/deviations_public.md is empty.")
        if args.strict:
            return 3

    compute_lines = report.compute_section(inp, claims)   # before auto_deviations, so its problems are listed
    auto_dev = report.auto_deviations(inp, claims, demo_meta)
    readme = report.build_readme(inp, claims, k, k_src, demo_meta, auto_dev, public_dev, interpretation, have_paths,
                                 compute_lines=compute_lines)
    unexplained = audit_numbers(readme, claims, report.RULE_PHRASES)
    guard.write_text(readme, "README.md")
    guard.write_text(report.build_report_md(inp, claims, unexplained, figures), "docs", "REPORT.md")

    for u in unexplained:
        print(f"UNTRACED NUMBER: {u}")
    print(f"claims: {len(claims.rows)}  problems: {len(inp.problems)}  untraced numbers: {len(unexplained)}  "
          f"video: {demo_meta.get('mode') if demo_meta else 'none'}  sigmas: {[fmt_sigma(s) for s in inp.sigmas]}")
    print(f"wrote report under {guard.out_dir}")
    if args.strict and (inp.problems or unexplained):
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
