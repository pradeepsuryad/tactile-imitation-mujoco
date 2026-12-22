"""Load pipeline outputs for the report, and decide whether they are real or synthetic.

Everything the report prints is read here from files (docs/PROTOCOL.md §8 for the evaluation
schema, §6 for training metrics, §5 for the dataset manifest). Nothing is typed by hand.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("act", "diffusion")
OBS_MODES = ("touch", "notouch")
FAILURE_MODES = ("no_contact", "stuck_on_surface", "jammed", "timeout_searching", "diverged")
EPISODE_FIELDS = ("run", "policy", "obs", "seed", "sigma_mm", "eval_seed", "success", "steps",
                  "time_s", "insertion_depth_m", "peak_wrist_force_n", "force_violation",
                  "contact_made", "failure_mode")
CONDITION_FIELDS = ("policy", "obs", "sigma_mm", "success_rate", "success_ci95", "n_episodes",
                    "per_seed_success", "median_time_s_success", "mean_peak_force_n",
                    "force_violation_rate", "failure_modes")
COMPARISON_FIELDS = ("policy", "sigma_mm", "touch_minus_notouch", "paired_bootstrap_ci95", "mcnemar_p")
COLAB_IMPORT_NAME = "colab_import.json"          # results/train/, written by scripts/colab/import_results.py
DIAGNOSTICS_NAME = "offline_diagnostics.json"   # results/diagnostics/, written by eval/offline_diagnostics.py
GRIPPER_DECISION_NAME = "gripper_decision.json"  # results/sim/, docs/PROTOCOL.md §10.23
TIMING_NAME = "timing.json"                      # results/eval/, written by eval/run_all.py (one entry per invocation)
SUSTAINED_FIELDS = ("mean_sustained_peak_force_n", "force_violation_sustained_rate")   # docs/PROTOCOL.md §10.24


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def same_sigma(a: Any, b: Any) -> bool:
    return abs(float(a) - float(b)) < 1e-9


def fmt_sigma(s: Any) -> str:
    s = float(s)
    return str(int(s)) if s == int(s) else f"{s:g}"


def rel(path: Path) -> str:
    """Path relative to the repo root, with forward slashes, for 'source file' columns."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


@dataclass
class Inputs:
    results_dir: Path
    data_dir: Path
    traces_dir: Path
    summary: dict
    episodes: list[dict]            # policy episodes, one dict per episode
    expert_episodes: list[dict]
    episode_files: dict[str, str]   # run -> file path (relative), for sources
    train: list[dict]
    manifest: dict | None
    raw_summary: dict | None
    synthetic: bool
    synthetic_reasons: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    derived: list[str] = field(default_factory=list)   # §10.19 fields absent from summary.json, filled from the records
    colab_import: dict | None = None     # results/train/colab_import.json (docs/PROTOCOL.md §10.22), not a training run
    gripper_decision: dict | None = None  # results/sim/gripper_decision.json (docs/PROTOCOL.md §10.23)
    diagnostics: dict | None = None       # results/diagnostics/offline_diagnostics.json (docs/PROTOCOL.md §10.28)
    timing: dict | None = None            # the results/eval/timing.json entry that wrote every record file

    @property
    def timing_src(self) -> str:
        return rel(self.results_dir / "eval" / TIMING_NAME)

    @property
    def diagnostics_src(self) -> str:
        return rel(self.results_dir / "diagnostics" / DIAGNOSTICS_NAME)

    def diag(self, run: str) -> dict | None:
        for r in (self.diagnostics or {}).get("runs", []):
            if r.get("run") == run:
                return r
        return None

    @property
    def colab_import_src(self) -> str:
        return rel(self.results_dir / "train" / COLAB_IMPORT_NAME)

    @property
    def gripper_decision_src(self) -> str:
        return rel(self.results_dir / "sim" / GRIPPER_DECISION_NAME)

    # ---- sources -------------------------------------------------------------------------
    @property
    def summary_src(self) -> str:
        return rel(self.results_dir / "summary.json")

    @property
    def eval_src(self) -> str:
        return rel(self.results_dir / "eval") + "/*.jsonl"

    @property
    def train_src(self) -> str:
        return rel(self.results_dir / "train") + "/*.json"

    @property
    def manifest_src(self) -> str:
        return rel(self.data_dir / "manifest.json")

    @property
    def raw_summary_src(self) -> str:
        return rel(self.data_dir / "raw" / "summary.json")

    # ---- lookups -------------------------------------------------------------------------
    @property
    def sigmas(self) -> list[float]:
        vals = sorted({float(c["sigma_mm"]) for c in self.summary.get("conditions", [])})
        return vals

    def cond(self, policy: str, obs: str, sigma: float) -> dict | None:
        for c in self.summary.get("conditions", []):
            if c["policy"] == policy and c["obs"] == obs and same_sigma(c["sigma_mm"], sigma):
                return c
        return None

    def comparison(self, policy: str, sigma: float) -> dict | None:
        for c in self.summary.get("comparisons", []):
            if c["policy"] == policy and same_sigma(c["sigma_mm"], sigma):
                return c
        return None

    def expert(self, sigma: float) -> dict | None:
        for e in self.summary.get("expert", []) or []:
            if same_sigma(e["sigma_mm"], sigma):
                return e
        return None

    def eps(self, policy: str, obs: str | None, sigma: float) -> list[dict]:
        src = self.expert_episodes if policy == "expert" else self.episodes
        return [e for e in src if e.get("policy", policy) == policy
                and (obs is None or policy == "expert" or e["obs"] == obs)
                and same_sigma(e["sigma_mm"], sigma)]

    def train_run(self, run: str) -> dict | None:
        for t in self.train:
            if t.get("run") == run:
                return t
        return None


def _is_expert_record(row: dict, stem: str) -> bool:
    return str(row.get("policy", "")).lower() == "expert" or str(row.get("run", stem)).lower().startswith("expert")


def load_inputs(results_dir: Path, data_dir: Path, traces_dir: Path = Path(".")) -> Inputs:
    results_dir, data_dir = Path(results_dir), Path(data_dir)
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found: run the evaluation first (python -m eval.run_all)")
    summary = read_json(summary_path)
    problems: list[str] = []
    reasons: list[str] = []

    # ---- schema checks (docs/PROTOCOL.md §8) ---------------------------------------------------
    for key in ("conditions", "comparisons", "expert"):
        if key not in summary:
            problems.append(f"summary.json has no '{key}' list")
    for c in summary.get("conditions", []):
        missing = [k for k in CONDITION_FIELDS if k not in c]
        if missing:
            problems.append(f"condition {c.get('policy')}/{c.get('obs')}/sigma {c.get('sigma_mm')} lacks {missing}")
    for c in summary.get("comparisons", []):
        missing = [k for k in COMPARISON_FIELDS if k not in c]
        if missing:
            problems.append(f"comparison {c.get('policy')}/sigma {c.get('sigma_mm')} lacks {missing}")

    episodes: list[dict] = []
    expert_episodes: list[dict] = []
    episode_files: dict[str, str] = {}
    for path in sorted((results_dir / "eval").glob("*.jsonl")):
        rows = read_jsonl(path)
        for row in rows:
            row["_file"] = rel(path)
            if _is_expert_record(row, path.stem):
                row.setdefault("policy", "expert")
                expert_episodes.append(row)
            else:
                missing = [k for k in EPISODE_FIELDS if k not in row]
                if missing:
                    problems.append(f"{rel(path)}: record lacks {missing}")
                    break
                episodes.append(row)
                episode_files.setdefault(row["run"], rel(path))
            if row.get("synthetic"):
                reasons.append(f"{rel(path)} is marked synthetic")

    # colab_import.json sits next to the run metrics but is the import record, not a run (docs/PROTOCOL.md §10.22)
    train = [read_json(p) | {"_file": rel(p)} for p in sorted((results_dir / "train").glob("*.json"))
             if p.name != COLAB_IMPORT_NAME]
    colab_path = results_dir / "train" / COLAB_IMPORT_NAME
    colab_import = read_json(colab_path) if colab_path.exists() else None
    grip_path = results_dir / "sim" / GRIPPER_DECISION_NAME
    gripper_decision = read_json(grip_path) if grip_path.exists() else None
    diag_path = results_dir / "diagnostics" / DIAGNOSTICS_NAME
    diagnostics = read_json(diag_path) if diag_path.exists() else None
    for name, doc in ((rel(colab_path), colab_import), (rel(grip_path), gripper_decision)):
        if isinstance(doc, dict) and doc.get("synthetic"):
            reasons.append(f"{name} is marked synthetic")
    manifest = read_json(data_dir / "manifest.json") if (data_dir / "manifest.json").exists() else None
    raw_summary = read_json(data_dir / "raw" / "summary.json") if (data_dir / "raw" / "summary.json").exists() else None

    # ---- real or synthetic? ---------------------------------------------------------------
    if results_dir.resolve() != (REPO_ROOT / "results").resolve():
        reasons.append(f"results_dir is {rel(results_dir)}, not results/")
    if data_dir.resolve() != (REPO_ROOT / "data").resolve():
        reasons.append(f"data_dir is {rel(data_dir)}, not data/")
    parts = {p.lower() for p in results_dir.resolve().parts} | {p.lower() for p in data_dir.resolve().parts}
    if parts & {"fixtures", "_scratch"}:
        reasons.append("an input path is inside fixtures/ or _scratch/")
    if summary.get("synthetic") or re.search(r"synth|fixture|placeholder", str(summary.get("protocol", "")), re.I):
        reasons.append("summary.json is marked synthetic")
    for t in train:
        if t.get("synthetic") or re.search(r"synth|fixture", str(t.get("framework", "")), re.I):
            reasons.append(f"{t['_file']} is marked synthetic")
    for name, doc in (("manifest.json", manifest), ("raw/summary.json", raw_summary)):
        if isinstance(doc, dict) and doc.get("synthetic"):
            reasons.append(f"data {name} is marked synthetic")
    marked = sorted({r for r in reasons if r.endswith("is marked synthetic")})
    reasons = sorted(set(reasons) - set(marked))
    if marked:
        reasons.append(f"{len(marked)} input file(s) carry a synthetic marker (first: {marked[0].split(' is marked')[0]})")

    inp = Inputs(results_dir=results_dir, data_dir=data_dir, traces_dir=Path(traces_dir),
                 summary=summary, episodes=episodes, expert_episodes=expert_episodes, episode_files=episode_files,
                 train=train, manifest=manifest, raw_summary=raw_summary,
                 colab_import=colab_import, gripper_decision=gripper_decision, diagnostics=diagnostics,
                 timing=load_timing(results_dir, len(episodes) + len(expert_episodes)),
                 synthetic=bool(reasons), synthetic_reasons=reasons, problems=problems)
    inp.problems.extend(cross_check(inp))
    return inp


def load_timing(results_dir: Path, n_records: int) -> dict | None:
    """The `results/eval/timing.json` entry of the one `eval.run_all` invocation that wrote every record file now
    in `results/eval` and exactly `n_records` episodes. None when no entry covers them all (for example records
    written over several invocations), so no wall time is reported for a part of the evaluation."""
    path = Path(results_dir) / "eval" / TIMING_NAME
    files = {p.name for p in (Path(results_dir) / "eval").glob("*.jsonl")}
    if not path.exists() or not files:
        return None
    try:
        doc = read_json(path)
    except (OSError, ValueError):
        return None
    for entry in doc if isinstance(doc, list) else [doc]:
        if (isinstance(entry, dict) and files <= {Path(str(f)).name for f in entry.get("files_written") or []}
                and entry.get("episodes") == n_records):
            return entry
    return None


def cross_check(inp: Inputs) -> list[str]:
    """Compare summary.json with the per-episode files it was built from. Any disagreement is reported."""
    out: list[str] = []
    for c in inp.summary.get("conditions", []):
        eps = inp.eps(c["policy"], c["obs"], c["sigma_mm"])
        tag = f"{c['policy']}/{c['obs']}/sigma {fmt_sigma(c['sigma_mm'])}"
        if not eps:
            out.append(f"{tag}: summary.json has this condition but no episode records were found")
            continue
        if len(eps) != c["n_episodes"]:
            out.append(f"{tag}: summary n_episodes={c['n_episodes']} but {len(eps)} episode records")
        rate = float(np.mean([bool(e["success"]) for e in eps]))
        if abs(rate - c["success_rate"]) > 1e-6:
            out.append(f"{tag}: summary success_rate={c['success_rate']} but episode records give {rate}")
        pairs = {(e["seed"], e["eval_seed"]) for e in eps}
        if len(pairs) != len(eps):
            out.append(f"{tag}: duplicate (seed, eval_seed) episode records")
    # paired protocol: touch and notouch must use the same eval seeds
    for pol in POLICIES:
        for s in inp.sigmas:
            a = {(e["seed"], e["eval_seed"]) for e in inp.eps(pol, "touch", s)}
            b = {(e["seed"], e["eval_seed"]) for e in inp.eps(pol, "notouch", s)}
            if a != b:
                out.append(f"{pol}/sigma {fmt_sigma(s)}: touch and notouch episode sets differ "
                           f"({len(a - b)} only in touch, {len(b - a)} only in notouch)")
    return out


def fill_extras(inp: Inputs, time_limit_s: float) -> None:
    """docs/PROTOCOL.md §10.19 fields. Values in summary.json are used as written; the ones that decide
    a README verdict are recomputed from the episode records and any disagreement is a problem.
    A field missing from summary.json is filled from the records and listed in `inp.derived`."""
    from analysis import extra_stats as xs

    def close(a: Any, b: Any) -> bool:
        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            return a is not None and b is not None and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, bool) or isinstance(b, bool):
            return bool(a) == bool(b)
        return abs(float(a) - float(b)) < 1e-6

    for c in inp.summary.get("conditions", []):
        eps = inp.eps(c["policy"], c["obs"], c["sigma_mm"])
        tag = f"{c['policy']}/{c['obs']}/sigma {fmt_sigma(c['sigma_mm'])}"
        try:
            mine = xs.condition_extras(eps, time_limit_s) if eps else None
        except ValueError as exc:
            inp.problems.append(f"{tag}: {exc}")
            mine = None
        for key in xs.CONDITION_EXTRA_FIELDS:
            if key not in c and mine is not None:
                c[key] = mine[key]
                inp.derived.append(f"{tag}: {key}")
        # docs/PROTOCOL.md §10.24: sustained force, recomputed from the records and compared with the summary
        if eps and all("sustained_peak_wrist_force_n" in e for e in eps):
            mine_s = {"mean_sustained_peak_force_n": float(np.mean([float(e["sustained_peak_wrist_force_n"]) for e in eps])),
                      "force_violation_sustained_rate": float(np.mean([bool(e["force_violation_sustained"]) for e in eps]))}
            for key in SUSTAINED_FIELDS:
                if c.get(key) is None:
                    c[key] = mine_s[key]
                    inp.derived.append(f"{tag}: {key}")
                elif not close(c[key], mine_s[key]):
                    inp.problems.append(f"{tag}: summary {key}={c[key]} but the records give {mine_s[key]}")
        elif any(c.get(key) is None for key in SUSTAINED_FIELDS):
            inp.problems.append(f"{tag}: no sustained force metric (docs/PROTOCOL.md §10.24) in summary.json or the records")
        if mine is not None and "median_time_s_capped" in c and not close(c["median_time_s_capped"], mine["median_time_s_capped"]):
            inp.problems.append(f"{tag}: summary median_time_s_capped={c['median_time_s_capped']} but the records give "
                                f"{mine['median_time_s_capped']}")
    cmps = inp.summary.get("comparisons", [])
    for x in cmps:
        tag = f"{x['policy']}/sigma {fmt_sigma(x['sigma_mm'])}"
        t, n = inp.eps(x["policy"], "touch", x["sigma_mm"]), inp.eps(x["policy"], "notouch", x["sigma_mm"])
        try:
            mine = xs.comparison_extras(t, n) if t and n else None
        except ValueError as exc:
            inp.problems.append(f"{tag}: {exc}")
            mine = None
        for key in ("signflip_p", "per_seed_touch", "per_seed_notouch", "seed_ranges_overlap"):
            if key not in x and mine is not None:
                x[key] = mine[key]
                inp.derived.append(f"{tag}: {key}")
        for key in ("per_seed_touch", "per_seed_notouch", "seed_ranges_overlap"):
            if mine is not None and key in x and not close(x[key], mine[key]):
                inp.problems.append(f"{tag}: summary {key}={x[key]} but the records give {mine[key]}")
    if cmps and any("signflip_p_holm" not in x for x in cmps) and all("signflip_p" in x for x in cmps):
        for x, adj in zip(cmps, xs.holm_adjust([x["signflip_p"] for x in cmps])):
            if "signflip_p_holm" not in x:
                x["signflip_p_holm"] = adj
                inp.derived.append(f"{x['policy']}/sigma {fmt_sigma(x['sigma_mm'])}: signflip_p_holm")


def pick(doc: dict | None, *paths: str, default: Any = None) -> Any:
    """First value found among dotted key paths. The manifest key names are not fixed by the spec."""
    if not isinstance(doc, dict):
        return default
    for path in paths:
        cur: Any = doc
        ok = True
        for key in path.split("."):
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok:
            return cur
    return default


def load_traces(traces_dir: Path) -> list[dict]:
    """End-effector traces written by analysis.rollouts (or the fixture generator)."""
    out = []
    for path in sorted(Path(traces_dir).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        for k in ("policy", "obs", "run", "kind"):
            if k in d:
                d[k] = str(d[k])
        for k in ("seed", "eval_seed", "steps"):
            if k in d:
                d[k] = int(d[k])
        for k in ("success", "synthetic", "matches_eval_record"):
            if k in d:
                d[k] = bool(d[k])
        d["sigma_mm"] = float(d["sigma_mm"])
        d["_file"] = rel(path)
        out.append(d)
    return out
