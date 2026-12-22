"""Text builders for README.md and docs/REPORT.md.

Every number goes through `Claims.add`, which records its source file, so the README cannot
contain a figure that is missing from the claims table.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from analysis.claims import Claims, newtons, pct, pct_ci, pp, pp_ci, pval, sci, secs
from analysis.load import FAILURE_MODES, OBS_MODES, POLICIES, REPO_ROOT, Inputs, fmt_sigma, pick, rel, same_sigma
from analysis.style import FAILURE_LABEL, POLICY_LABEL, SYNTHETIC_MARK

OBS_WORD = {"touch": "touch", "notouch": "no touch"}
ALPHA = 0.05


# ---- task constants ---------------------------------------------------------------------------

def task_constants(require_module: bool) -> tuple[dict, str]:
    """Fixed task geometry. Read from sim/constants.py (docs/PROTOCOL.md §10.2). The spec values are
    used only when that module is absent, which is allowed for fixture dry-runs."""
    names = ("CONTROL_HZ", "MAX_STEPS", "PEG_RADIUS_M", "PEG_LENGTH_M", "CLEARANCE_M", "HOLE_DEPTH_M",
             "HOLE_XY_RANGE_M", "SUCCESS_DEPTH_M", "FORCE_LIMIT_N", "CONTROLLER_FORCE_LIMIT_N", "ACTION_LIMIT_M",
             "PHYSICS_SUBSTEPS")
    try:
        import sim.constants as k
        return {n: getattr(k, n) for n in names}, "sim/constants.py"
    except Exception:
        if require_module:
            raise
        spec = {"CONTROL_HZ": 20, "MAX_STEPS": 300, "PEG_RADIUS_M": 0.010, "PEG_LENGTH_M": 0.060, "CLEARANCE_M": 0.0005,
                "HOLE_DEPTH_M": 0.030, "HOLE_XY_RANGE_M": 0.010, "SUCCESS_DEPTH_M": 0.015, "FORCE_LIMIT_N": 60.0,
                "CONTROLLER_FORCE_LIMIT_N": 40.0, "ACTION_LIMIT_M": 0.005, "PHYSICS_SUBSTEPS": 25}
        return spec, "docs/PROTOCOL.md §1"


def hole_side_m(k: dict) -> float:
    return 2.0 * (float(k["PEG_RADIUS_M"]) + float(k["CLEARANCE_M"]))


def _mm(x) -> str:
    return f"{1000 * float(np.max(np.abs(x))):g} mm"


# ---- verdicts (docs/PROTOCOL.md §10.19; always from raw values) -----------------------------------

PRIMARY_SIGMA_MM = 2.0   # docs/PROTOCOL.md §10.19: sigma = 2 mm is the primary comparison
UNINFORMATIVE_RULE = "both arms are at 0% or both at 100%"   # docs/PROTOCOL.md §10.19 wording, not a result
RULE_PHRASES = (UNINFORMATIVE_RULE,)   # the only text the README number audit exempts (publication years are claims)


def verdict(cmp: dict, touch: dict | None, notouch: dict | None) -> str:
    """'uninformative' when both arms are at 0% or both at 100%; 'supported' when the paired-bootstrap
    CI lies above 0 and the per-seed ranges do not overlap; 'lower' for the mirror case (CI below 0,
    no overlap); otherwise 'none' (no detectable difference)."""
    if touch is not None and notouch is not None:
        ra, rb = float(touch["success_rate"]), float(notouch["success_rate"])
        if (ra == 0.0 and rb == 0.0) or (ra == 1.0 and rb == 1.0):
            return "uninformative"
    lo, hi = cmp["paired_bootstrap_ci95"]
    separated = cmp.get("seed_ranges_overlap") is False
    if lo > 0 and separated:
        return "supported"
    if hi < 0 and separated:
        return "lower"
    return "none"


VERDICT_TEXT = {
    "supported": "supported: touch raised success",
    "lower": "touch lowered success",
    "none": "no detectable difference",
    "uninformative": "uninformative",
}


def cmp_verdict(inp: Inputs, x: dict) -> str:
    return verdict(x, inp.cond(x["policy"], "touch", x["sigma_mm"]), inp.cond(x["policy"], "notouch", x["sigma_mm"]))


# ---- deviations template: every number is read from a file when the report is built ----------

_PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+):([^|}]+?)\s*(?:\|\s*([a-z_]+)\s*)?\}\}")


def _dig(doc, path: str):
    cur = [doc]
    for key in path.split("."):
        nxt = []
        for d in cur:
            if key == "*" and isinstance(d, list):
                nxt.extend(d)
            elif isinstance(d, dict) and key in d:
                nxt.append(d[key])
            elif isinstance(d, list) and key.lstrip("-").isdigit() and -len(d) <= int(key) < len(d):
                nxt.append(d[int(key)])
            else:
                return None
        cur = nxt
    return cur if "*" in path.split(".") else cur[0]


def _fmt(value, how: str | None) -> str:
    if how in (None, ""):
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, int):
            return f"{value:,}"
        if isinstance(value, float):
            return f"{value:g}"
        return str(value)
    if how == "mm":
        return f"{1000.0 * float(value):g} mm"
    if how == "n":
        return f"{float(value):g} N"
    if how == "nm":
        return f"{float(value):g} N·m"
    if how == "pm_n" or how == "pm_nm":
        v = float(np.max(np.abs(np.asarray(value, dtype=float))))
        return f"±{v:g} " + ("N" if how == "pm_n" else "N·m")
    if how == "count":
        return f"{len(value)}"
    if how == "min_g":
        return f"{float(min(value)):g}"
    if how == "max_g":
        return f"{float(max(value)):g}"
    if how == "min_n":
        return f"{float(min(value)):.0f} N"
    if how == "max_n":
        return f"{float(max(value)):.0f} N"
    if how == "scope":
        return {"train": "the training-split episodes", "all": "all episodes"}.get(str(value), f"`{value}`")
    if how == "names":
        if isinstance(value, dict):   # {feature: [channel names]} -> the channel names
            value = [n for k, v in value.items() for n in (v if isinstance(v, list) else [k])]
        return ", ".join(f"`{v}`" for v in value) if value else "none"
    raise ValueError(f"unknown format '{how}'")


def template_sources(inp: Inputs) -> dict[str, tuple[object, str, str]]:
    """name -> (document or module attributes, source path, claim kind)."""
    fx = REPO_ROOT / "analysis" / "fixtures" / "data"

    def module_attrs(name: str) -> dict:
        try:
            mod = __import__(name, fromlist=["_"])
            return {k: getattr(mod, k) for k in dir(mod) if k.isupper()}
        except Exception:
            return {}

    def json_or_none(p: Path):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    consts = module_attrs("sim.constants")
    if inp.synthetic:   # fixture dry-run: constants not yet in sim/constants.py come from a synthetic file
        consts = {**(json_or_none(fx / "constants.json") or {}), **consts}
    acc_path = (fx / "acceptance_results.json") if inp.synthetic else (REPO_ROOT / "sim" / "acceptance_results.json")
    return {
        "manifest": (inp.manifest, inp.manifest_src, "measured"),
        "raw": (inp.raw_summary, inp.raw_summary_src, "measured"),
        "summary": (inp.summary, inp.summary_src, "measured"),
        "constants": (consts, "sim/constants.py", "spec"),
        "diffusion": (module_attrs("policies.diffusion.config"), "policies/diffusion/config.py", "spec"),
        "acceptance": (json_or_none(acc_path), rel(acc_path), "measured"),
        "train": (train_settings(inp), inp.train_src, "measured"),
        "contract": (contract_sizes(), "docs/PROTOCOL.md §6", "spec"),
    }


def train_settings(inp: Inputs) -> dict:
    """Per policy: the `--policy.*` values and the step count recorded in results/train/*.json. A value
    that is not the same for every run of a policy is a consistency problem (budgets must be identical)."""
    out: dict = {}
    for pol in POLICIES:
        runs = [t for t in inp.train if t.get("policy") == pol]
        vals: dict[str, set] = {}
        for t in runs:
            for arg in t.get("policy_cli_args") or []:
                if arg.startswith("--policy.") and "=" in arg:
                    key, v = arg[len("--policy."):].split("=", 1)
                    vals.setdefault(key, set()).add(v)
            vals.setdefault("steps", set()).add(t.get("steps"))
        d = {}
        for key, vs in vals.items():
            if len(vs) == 1:
                v = next(iter(vs))
                d[key] = v.replace(",", ", ") if isinstance(v, str) and v.startswith("[") else v
            else:
                _problem(inp, f"{pol}: `{key}` differs between training runs: {sorted(map(str, vs))}")
        out[pol] = d
    return out


def contract_sizes() -> dict:
    """The planned model sizes, read from docs/PROTOCOL.md §6 when the report is built."""
    try:
        text = (REPO_ROOT / "docs/PROTOCOL.md").read_text(encoding="utf-8")
    except OSError:
        return {}
    out: dict = {"act": {}, "diffusion": {}}
    act = re.search(r"\*\*ACT:\*\*([^\n]*)", text)
    dp = re.search(r"\*\*Diffusion Policy:\*\*([^\n]*)", text)
    if act:
        for key in ("dim_model", "n_heads", "dim_feedforward"):
            m = re.search(rf"\b{key}\s+(\d+)", act.group(1))
            if m:
                out["act"][key] = m.group(1)
    if dp:
        m = re.search(r"\bdown_dims\s+(\[[^\]]*\])", dp.group(1))
        if m:
            out["diffusion"]["down_dims"] = m.group(1)
        m = re.search(r"(\d+)\s+inference steps", dp.group(1))
        if m:
            out["diffusion"]["num_inference_steps"] = m.group(1)
    return out


def fill_template(text: str, inp: Inputs, c: Claims) -> str:
    """Replace {{source:dotted.path|format}} with the value read from that source now. Every value
    becomes a claims-table row; a placeholder that cannot be resolved is a consistency problem."""
    srcs = template_sources(inp)

    def sub(m: re.Match) -> str:
        name, path, how = m.group(1), m.group(2).strip(), m.group(3)
        doc, src, kind = srcs.get(name, (None, name, "measured"))
        value = _dig(doc, path) if doc is not None else None
        if value is None or (isinstance(value, list) and any(v is None for v in value)):
            inp.problems.append(f"deviations template: {name}:{path} not found in {src}")
            return "(not recorded)"
        try:
            shown = _fmt(value, how)
        except (TypeError, ValueError) as exc:
            inp.problems.append(f"deviations template: {name}:{path} could not be formatted ({exc})")
            return "(not recorded)"
        return c.add(f"deviation note: {name} `{path}`" + (f" ({how})" if how else ""),
                     value if not isinstance(value, (list, dict)) else str(value), shown, src, "read when the report is built", kind=kind)

    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("<!--") and line.rstrip().endswith("-->"):
            continue   # template comments are not copied into the README
        out.append(_PLACEHOLDER.sub(sub, line))
    # the size deviation (docs/PROTOCOL.md §10.21) must be visible in the training metrics
    tr, ct = srcs["train"][0] or {}, srcs["contract"][0] or {}
    for pol, key in (("act", "dim_model"), ("act", "n_heads"), ("act", "dim_feedforward"), ("diffusion", "down_dims")):
        a, b = (tr.get(pol) or {}).get(key), (ct.get(pol) or {}).get(key)
        if a is not None and b is not None and str(a).replace(" ", "") == str(b).replace(" ", ""):
            inp.problems.append(f"deviations template: {pol} {key} is {a} in {srcs['train'][1]}, the planned size; "
                                "the smaller-model deviation (`docs/PROTOCOL.md §10.21`) does not apply to these runs")
    return "\n".join(out)


def split_words(inp: Inputs, c: Claims) -> str:
    """Train/held-out episode counts, read from the training metrics (the same for every run), and the frame counts of
    the split from data/manifest.json. The manifest's episode counts must equal the training metrics'."""
    tr = {t.get("n_train_episodes") for t in inp.train} - {None}
    ho = {t.get("n_held_out_episodes") for t in inp.train} - {None}
    if len(tr) != 1 or len(ho) != 1:
        return ""
    T, M = inp.train_src, inp.manifest_src
    a, b = next(iter(tr)), next(iter(ho))
    mt, mv = pick(inp.manifest, "split.n_train", default=None), pick(inp.manifest, "split.n_val", default=None)
    if (mt is not None and mt != a) or (mv is not None and mv != b):
        _problem(inp, f"{M}: split.n_train/n_val ({mt}/{mv}) differ from the training metrics ({a}/{b})")
    tf, vf = pick(inp.manifest, "split.train_frames", default=None), pick(inp.manifest, "split.val_frames", default=None)
    tr_frames, ho_frames = "", ""
    if tf is not None and vf is not None:
        tr_frames = " (" + c.add("training frames", tf, f"{tf:,}", M, "split.train_frames") + " frames)"
        ho_frames = " (" + c.add("held-out frames", vf, f"{vf:,}", M, "split.val_frames") + " frames;"
    held_use = "used for the validation loss and the offline diagnostics)" if ho_frames else " (used for the validation loss and the offline diagnostics)"
    return (" Split by episode: " + c.add("training episodes", a, f"{a}", T, "n_train_episodes") + " training episodes" + tr_frames
            + " and " + c.add("held-out episodes", b, f"{b}", T, "n_held_out_episodes") + " held-out episodes"
            + (ho_frames + " " + held_use if ho_frames else held_use) + ".")


def _policy_config_block(policy: str) -> str:
    try:
        mod = __import__(f"policies.{policy}.config", fromlist=["policy_cli_args"])
        return "```\n" + "\n".join(mod.policy_cli_args()) + "\n```"
    except Exception:
        return f"See `policies/{policy}/config.py`."


def _dominant_failure(c: dict) -> tuple[str, int] | None:
    modes = {m: n for m, n in c["failure_modes"].items() if m != "none" and n > 0}
    if not modes:
        return None
    m = sorted(modes, key=lambda x: (-modes[x], x))[0]
    return m, modes[m]


# ---- README ------------------------------------------------------------------------------------
# Every number goes through `Claims`; every sentence that states a direction (higher, faster, separated,
# overlapping) is printed only when its condition holds on the raw values, otherwise a neutral variant
# is printed or a consistency problem is added.

POLICY_ORDER = ("diffusion", "act")   # row order of the README tables
RUN_RE = re.compile(r"^(act|diffusion)_(touch|notouch)_s(\d+)$")
_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}

# Cited works, as printed under "References". The year is the only number in each line; it is
# registered as a claim of kind "reference" (a citation, not a result), so the number audit covers it.
REFERENCES = (
    ("ACT",
     "Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost "
     "Hardware* (ACT). Robotics: Science and Systems (RSS), {year}.", 2023, "arXiv:2304.13705"),
    ("Diffusion Policy",
     "Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, Shuran Song. *Diffusion Policy: "
     "Visuomotor Policy Learning via Action Diffusion*. Robotics: Science and Systems (RSS), {year}.", 2023, "arXiv:2303.04137"),
    ("DART",
     "Michael Laskey, Jonathan Lee, Roy Fox, Anca Dragan, Ken Goldberg. *DART: Noise Injection for Robust Imitation "
     "Learning*. Conference on Robot Learning (CoRL), {year}.", 2017, "arXiv:1703.09327"),
    ("LeRobot",
     "Remi Cadene et al. *LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch*, {year}. "
     "[github.com/huggingface/lerobot](https://github.com/huggingface/lerobot)", 2024,
     "citation given in github.com/huggingface/lerobot"),
    ("MuJoCo",
     "Emanuel Todorov, Tom Erez, Yuval Tassa. *MuJoCo: A physics engine for model-based control*. IEEE/RSJ International "
     "Conference on Intelligent Robots and Systems (IROS), {year}.", 2012, "doi:10.1109/IROS.2012.6386109"),
    ("MuJoCo Menagerie",
     "Kevin Zakka, Yuval Tassa, MuJoCo Menagerie contributors. *MuJoCo Menagerie: A collection of high-quality simulation "
     "models for MuJoCo*, {year}. [github.com/google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)",
     2022, "citation given in github.com/google-deepmind/mujoco_menagerie"),
)


def _problem(inp: Inputs, msg: str) -> None:
    if msg not in inp.problems:
        inp.problems.append(msg)


def _f3(v: float) -> str:
    return f"{v:.3f}"


def _mm3(v: float) -> str:
    return f"{v:+.3f} mm"


def _and(items) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    if len(items) < 2:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def _overlap(a: list[float], b: list[float]) -> bool:
    return max(min(a), min(b)) <= min(max(a), max(b))


def _block(title: str, items: list[str]) -> list[str]:
    """A bold title, the list items, and a blank line after them."""
    return [f"**{title}**\n"] + items[:-1] + [items[-1] + "\n"] if items else []


def _items(items: list[str]) -> list[str]:
    """List items followed by a blank line."""
    return items[:-1] + [items[-1] + "\n"] if items else []


def gh_anchor(heading: str) -> str:
    """The anchor GitHub gives a Markdown heading: lower case, every character other than a letter, digit, space,
    hyphen or underscore removed, spaces replaced by hyphens."""
    return "#" + re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _arm_words(pol: str, obs: str) -> str:
    return f"{POLICY_LABEL[pol]} {'without' if obs == 'notouch' else 'with'} touch"


def key_finding_heading(pol: str, obs: str) -> str:
    return f"Key finding: {_arm_words(pol, obs)} failed to train"


def key_finding_link(inp: Inputs, pol: str | None = None) -> str:
    arms = [(p, o) for p, o in collapsed_arms(inp) if pol is None or p == pol]
    return f"[Key finding]({gh_anchor(key_finding_heading(*arms[0]))})" if arms else "Key finding"


def _collapsed_policies(inp: Inputs) -> list[str]:
    arms = collapsed_arms(inp)
    return [p for p in POLICY_ORDER if any(a == p for a, _ in arms)]


def _clean_policies(inp: Inputs) -> list[str]:
    bad = _collapsed_policies(inp)
    return [p for p in POLICY_ORDER if p not in bad]


def _sig(x: dict, s) -> str:
    for key, shown in x["sig"].items():
        if same_sigma(key, s):
            return shown
    return f"{fmt_sigma(s)} mm"


def _sig_cell(x: dict, s) -> str:
    return _sig(x, s) + (" (primary)" if same_sigma(s, PRIMARY_SIGMA_MM) else "")


def _primary_first(sigmas) -> list[float]:
    return sorted(sigmas, key=lambda s: (not same_sigma(s, PRIMARY_SIGMA_MM), s))


def _where_all(inp: Inputs, x: dict) -> str:
    sig = inp.sigmas
    if len(sig) == 1:
        return f"at σ = {_sig(x, sig[0])}"
    return "at both noise levels" if len(sig) == 2 else "at every noise level tested"


def _tag(pol: str, obs: str | None, s) -> str:
    return f"{POLICY_LABEL[pol]}, " + (f"{OBS_WORD[obs]}, " if obs else "") + f"σ = {fmt_sigma(s)} mm"


def _rate(c: Claims, inp: Inputs, pol: str, obs: str, s) -> str:
    cd = inp.cond(pol, obs, s)
    return c.add(f"success rate: {_tag(pol, obs, s)}", cd["success_rate"], pct(cd["success_rate"]), inp.summary_src, "success_rate")


def _expert_rate(c: Claims, inp: Inputs, s) -> str:
    e = inp.expert(s)
    return c.add(f"expert success rate, σ = {fmt_sigma(s)} mm", e["success_rate"], pct(e["success_rate"]), inp.summary_src,
                 "expert.success_rate")


def _n_eps(c: Claims, inp: Inputs, pol: str, obs: str, s) -> str:
    cd = inp.cond(pol, obs, s)
    return c.add(f"episodes: {_tag(pol, obs, s)}", cd["n_episodes"], f"{cd['n_episodes']}", inp.summary_src, "n_episodes")


def _fail_count(c: Claims, inp: Inputs, pol: str, obs: str | None, s, mode: str) -> str:
    cd = inp.expert(s) if pol == "expert" else inp.cond(pol, obs, s)
    n = int((cd.get("failure_modes") or {}).get(mode, 0))
    who = "Scripted expert" if pol == "expert" else f"{POLICY_LABEL[pol]}, {OBS_WORD[obs]}"
    return c.add(f"failures labelled {FAILURE_LABEL[mode]}: {who}, σ = {fmt_sigma(s)} mm", n, f"{n}", inp.summary_src,
                 f"failure_modes.{mode}" + (" of the expert entry" if pol == "expert" else ""))


def _eval_seed_lists(inp: Inputs) -> dict[float, list[int]]:
    by = inp.summary.get("eval_seeds_by_sigma") or {}
    out: dict[float, list[int]] = {}
    for s in inp.sigmas:
        v = by.get(fmt_sigma(s)) or by.get(str(float(s)))
        if v is None:
            v = {e["eval_seed"] for e in inp.episodes if same_sigma(e["sigma_mm"], s)}
        out[s] = sorted(int(t) for t in v)
    return out


def n_eval_seeds_txt(inp: Inputs, c: Claims) -> str | None:
    """Evaluation seeds per noise level, when every noise level has the same number."""
    counts = {len(v) for v in _eval_seed_lists(inp).values()}
    if len(counts) != 1:
        if counts:
            _problem(inp, f"the number of evaluation seeds differs between noise levels ({sorted(counts)}); the README states one count")
        return None
    n = counts.pop()
    return c.add("evaluation seeds per noise level", n, f"{n}", inp.summary_src, "length of eval_seeds_by_sigma at every σ")


def _grip_adopted(inp: Inputs) -> bool | None:
    gd = inp.gripper_decision or {}
    adopted = gd.get("adopted")
    if adopted is None and isinstance(gd.get("decision"), str):
        adopted = {"adopted": True, "rejected": False, "frozen": False}.get(gd["decision"].lower())
    return adopted


def expert_facts(inp: Inputs) -> dict:
    """What the scripted expert read during the demonstrations, from data/raw/summary.json: whether the pad-imbalance
    contact cue was switched off, and whether the lost-peg stop (its only taxel-driven action, phase DONE in
    expert/scripted.py) ever fired. None means not recorded."""
    raw = inp.raw_summary or {}
    cue = (raw.get("expert_params") or {}).get("contact_taxel_cue")
    eps = raw.get("episodes")
    fired = None
    if isinstance(eps, list) and eps and all(isinstance((e or {}).get("phase_steps"), dict) for e in eps):
        fired = any(int(e["phase_steps"].get("DONE", 0)) > 0 or e.get("final_phase") == "DONE" for e in eps)
    return {"cue_off": None if cue is None else cue is False, "lost_peg_fired": fired}


def expert_checks(inp: Inputs) -> None:
    """The README says the expert's contact, search and insertion decisions use the wrist force/torque and that it reads
    the taxels only for a lost-peg stop that never fired in the demonstrations. An input that contradicts this is a
    problem; so is one that does not record it, unless the inputs are synthetic."""
    f = expert_facts(inp)
    R = inp.raw_summary_src
    if f["cue_off"] is False:
        _problem(inp, f"{R}: expert_params.contact_taxel_cue is not false, but the README says the expert detects contact from "
                      "the wrist force alone")
    elif f["cue_off"] is None and not inp.synthetic:
        _problem(inp, f"{R} does not record expert_params.contact_taxel_cue")
    if f["lost_peg_fired"]:
        _problem(inp, f"{R}: the expert's lost-peg stop (phase DONE) fired in a demonstration, but the README says it never did")
    elif f["lost_peg_fired"] is None and not inp.synthetic:
        _problem(inp, f"{R} has no per-episode phase_steps, so it cannot show that the lost-peg stop never fired")


def estimate_error_medians(inp: Inputs, c: Claims) -> dict:
    """Median distance between the hole estimate and the true hole per σ (`estimate_error_mm`, one value per evaluation
    seed; every file must hold the same value for the same σ and seed). `scaled`: every larger σ reuses the scenes of the
    smallest σ with the error scaled by the ratio of the two σ values, to within 0.001 mm (the estimate passes through
    float32 observations, which leaves differences of about 0.00005 mm)."""
    out: dict = {"medians": {}, "scaled": None}
    recs = inp.episodes + inp.expert_episodes
    if not recs:
        return out
    if any(e.get("estimate_error_mm") is None for e in recs):
        if not inp.synthetic:
            _problem(inp, f"some records in {inp.eval_src} lack estimate_error_mm")
        return out
    per: dict[float, dict[int, float]] = {}
    for e in recs:
        s = next((t for t in inp.sigmas if same_sigma(t, e["sigma_mm"])), float(e["sigma_mm"]))
        v = float(e["estimate_error_mm"])
        first = per.setdefault(s, {}).setdefault(int(e["eval_seed"]), v)
        if abs(first - v) > 1e-6:
            _problem(inp, f"estimate_error_mm differs between files at σ = {fmt_sigma(s)} mm, evaluation seed {e['eval_seed']}")
    E = rel(inp.results_dir / "eval")
    out["per"] = per
    for s in sorted(per):
        m = float(np.median(list(per[s].values())))
        out["medians"][s] = (m, c.add(f"median distance between the hole estimate and the true hole, σ = {fmt_sigma(s)} mm", m,
                                      f"{m:.2f} mm", f"{E}/*_sigma{fmt_sigma(s)}.jsonl",
                                      "estimate_error_mm, median over the evaluation seeds (one value per seed, the same in every file)"))
    if len(per) > 1:
        lo = min(per)
        out["scaled"] = all(set(per[s]) == set(per[lo]) and all(abs(per[s][q] - per[lo][q] * s / lo) <= 1e-3 for q in per[lo])
                            for s in per if s != lo)
        if out["scaled"] is False and not inp.synthetic:
            _problem(inp, "the larger noise level does not reuse the scenes of the smallest one with the estimate error scaled "
                          "up (estimate_error_mm), as the README and the deviations template state")
    return out


def demo_seed_range(inp: Inputs, c: Claims) -> str:
    """First and last demonstration seed (data/manifest.json). Demonstration and evaluation seeds must not overlap."""
    eps = pick(inp.manifest, "episodes", default=None)
    if not isinstance(eps, list) or not eps or any("seed" not in e for e in eps):
        return ""
    seeds = sorted(int(e["seed"]) for e in eps)
    evals = {t for v in _eval_seed_lists(inp).values() for t in v}
    if set(seeds) & evals:
        _problem(inp, f"{inp.manifest_src}: demonstration seeds overlap the evaluation seeds")
    M = inp.manifest_src
    return (c.add("first demonstration seed", seeds[0], f"{seeds[0]}", M, "episodes[*].seed, minimum") + " to "
            + c.add("last demonstration seed", seeds[-1], f"{seeds[-1]}", M, "episodes[*].seed, maximum"))


def _demo_panels(demo_meta: dict | None) -> list[tuple[dict, str, str, int]]:
    out = []
    for p in (demo_meta or {}).get("panels") or []:
        m = RUN_RE.match(str(p.get("run", "")))
        if m is None:
            return []
        out.append((p, m.group(1), m.group(2), int(m.group(3))))
    return out


def demo_rule_check(inp: Inputs, demo_meta: dict | None) -> None:
    """The demo episode rule (analysis/demo_video.py): the first evaluation seed at the primary σ, training seed 0, the
    same episode in every panel."""
    panels = _demo_panels(demo_meta)
    if not panels:
        if demo_meta and demo_meta.get("panels"):
            _problem(inp, "media/demo_meta.json: a panel's run name is not <policy>_<obs>_s<seed>")
        return
    prim = next((v for s, v in _eval_seed_lists(inp).items() if same_sigma(s, PRIMARY_SIGMA_MM)), None)
    es, sg = demo_meta.get("eval_seed"), demo_meta.get("sigma_mm")
    if sg is None or not same_sigma(sg, PRIMARY_SIGMA_MM) or not prim or es != prim[0]:
        _problem(inp, f"media/demo_meta.json shows evaluation seed {es} at σ = {sg} mm, not the first evaluation seed at the "
                      "primary σ (the fixed rule stated in the README)")
    for p, _pol, _obs, seed in panels:
        if seed != 0 or p.get("eval_seed") != es or p.get("sigma_mm") is None or sg is None or not same_sigma(p["sigma_mm"], sg):
            _problem(inp, f"media/demo_meta.json: panel {p.get('run')} breaks the fixed rule (training seed 0, one shared episode)")


def _demo_outcome(inp: Inputs, c: Claims, p: dict, hz: float, short: bool) -> str:
    rec = p.get("eval_record") or {}
    if p.get("success"):
        src = rec.get("file", inp.eval_src)
        return "success after " + c.add(f"demo episode time: {p['run']}", p["steps"] / hz, f"{p['steps'] / hz:.2f} s", src,
                                        f"steps / {hz:g} of this eval seed")
    label = FAILURE_LABEL.get(rec.get("failure_mode"), rec.get("failure_mode"))
    if short:
        return label or "failure"
    return "failure" + (f" ({label})" if label else "")


def demo_caption(inp: Inputs, c: Claims, demo_meta: dict | None, hz: float) -> str:
    panels = _demo_panels(demo_meta)
    if not panels:
        return ""
    collapsed = set(collapsed_arms(inp))
    parts = []
    for p, pol, obs, _seed in panels:
        note = f"; it failed to train on every training seed, see {key_finding_link(inp, pol)}" if (pol, obs) in collapsed else ""
        parts.append(f"{_arm_words(pol, obs)} ({_demo_outcome(inp, c, p, hz, short=True)}{note})")
    n_runs = _NUM_WORDS.get(len(panels), str(len(panels)))
    return (f"*{n_runs[0].upper() + n_runs[1:]} runs on one test scene; the runs and the scene were both chosen after the "
            "evaluation (the first evaluation seed at the primary noise level, training seed 0; see [Video](#video)). "
            "Left to right: " + ", ".join(parts) + ".*")


def _readme_context(inp: Inputs, c: Claims, k: dict, k_src: str) -> dict:
    """Task constants and counts used in several sections, each registered once as a claim."""
    S = inp.summary_src
    x: dict = {"clearance_m": float(k["CLEARANCE_M"]), "hz_value": float(k["CONTROL_HZ"]), "k_src": k_src}
    x["clearance"] = c.spec("radial clearance between peg and hole", k["CLEARANCE_M"], _mm(k["CLEARANCE_M"]), k_src)
    x["peg_r"] = c.spec("peg radius", k["PEG_RADIUS_M"], _mm(k["PEG_RADIUS_M"]), k_src)
    x["peg_len"] = c.spec("peg length", k["PEG_LENGTH_M"], _mm(k["PEG_LENGTH_M"]), k_src)
    x["hole_rng"] = c.spec("hole position range per axis", k["HOLE_XY_RANGE_M"], f"±{_mm(k['HOLE_XY_RANGE_M'])}", k_src)
    x["succ_depth"] = c.spec("success depth", k["SUCCESS_DEPTH_M"], _mm(k["SUCCESS_DEPTH_M"]), k_src)
    x["hole_depth"] = c.spec("hole depth", k["HOLE_DEPTH_M"], _mm(k["HOLE_DEPTH_M"]), k_src)
    x["max_steps"] = c.spec("episode step limit", k["MAX_STEPS"], f"{int(k['MAX_STEPS'])}", k_src)
    x["hz"] = c.spec("control rate", k["CONTROL_HZ"], f"{int(k['CONTROL_HZ'])} Hz", k_src)
    x["limit_s"] = c.add("episode time limit", k["MAX_STEPS"] / k["CONTROL_HZ"], f"{k['MAX_STEPS'] / k['CONTROL_HZ']:g} s", k_src,
                         "MAX_STEPS / CONTROL_HZ", kind="spec")
    x["f_lim"] = c.spec("force violation threshold", k["FORCE_LIMIT_N"], f"{float(k['FORCE_LIMIT_N']):g} N", k_src)
    x["win_steps"], x["win_s"] = sustained_window(c)   # docs/PROTOCOL.md §10.24
    x["f_ctl"] = c.spec("controller force limit", k["CONTROLLER_FORCE_LIMIT_N"], f"{float(k['CONTROLLER_FORCE_LIMIT_N']):g} N", k_src)
    x["a_lim"] = c.spec("action limit per step", k["ACTION_LIMIT_M"], _mm(k["ACTION_LIMIT_M"]), k_src)
    x["substeps"] = (c.spec("physics substeps per control step", k["PHYSICS_SUBSTEPS"], f"{int(k['PHYSICS_SUBSTEPS'])}", k_src)
                     if k.get("PHYSICS_SUBSTEPS") is not None else None)
    x["taxels"] = c.spec("touch taxels", 18, "18", "docs/PROTOCOL.md §2")
    x["pads"] = c.spec("taxel layout", "2 pads of 3 x 3", "2 pads of 3 × 3", "docs/PROTOCOL.md §2")
    x["ft_axes"] = c.spec("wrist force/torque axes", 6, "6-axis", "docs/PROTOCOL.md §2")
    x["conf"] = c.spec("confidence level of all intervals", 0.95, "95%", "docs/PROTOCOL.md §8")
    c.spec("training seed shown in the path figure", 0, "0", "analysis/rollouts.py")
    x["sig"] = {s: c.add(f"evaluation noise level σ ({fmt_sigma(s)} mm)", s, f"{fmt_sigma(s)} mm", S,
                         "distinct sigma_mm values in conditions") for s in inp.sigmas}
    ts = pick(inp.raw_summary, "sigma_mm", default=None)
    x["train_sigma"] = ts
    x["train_sigma_txt"] = (c.add("demonstration noise level σ", ts, f"{fmt_sigma(ts)} mm", inp.raw_summary_src, "sigma_mm")
                            if ts is not None else None)
    conds, cmps = inp.summary["conditions"], inp.summary["comparisons"]
    x["n_cond_txt"] = "/".join(c.add("episodes per condition", n, f"{n}", S, "n_episodes")
                               for n in sorted({cd["n_episodes"] for cd in conds}))
    total = sum(cd["n_episodes"] for cd in conds)
    x["total_eps"] = c.add("policy evaluation episodes in total", total, f"{total:,}", S, "sum of n_episodes over conditions")
    x["n_cmp"] = c.add("number of touch-vs-no-touch comparisons", len(cmps), f"{len(cmps)}", S, "length of comparisons")
    x["primary"] = c.spec("primary noise level", PRIMARY_SIGMA_MM, f"{fmt_sigma(PRIMARY_SIGMA_MM)} mm", "docs/PROTOCOL.md §10.19")
    x["n_seeds_txt"] = "/".join(c.add("training seeds per arm", n, f"{n}", S, "length of per_seed_success")
                                for n in sorted({len(cd["per_seed_success"]) for cd in conds}))
    if not any(same_sigma(s, PRIMARY_SIGMA_MM) for s in inp.sigmas):
        _problem(inp, f"the primary noise level σ = {fmt_sigma(PRIMARY_SIGMA_MM)} mm was not evaluated")
    x["n_eval"] = n_eval_seeds_txt(inp, c)
    x["expert"] = expert_facts(inp)
    x["est"] = estimate_error_medians(inp, c)
    return x


# ---- top of the README: question, answer, headline table, scope --------------------------------

def answer_sentence(inp: Inputs, x: dict) -> str:
    bad, clean = _collapsed_policies(inp), _clean_policies(inp)
    parts = []
    for pol in clean:
        vs = [(s, cmp_verdict(inp, inp.comparison(pol, s))) for s in inp.sigmas if inp.comparison(pol, s) is not None]
        if not vs:
            continue
        if len(vs) == len(inp.sigmas) and all(v == "supported" for _, v in vs):
            sep = all(_separated(inp.comparison(pol, s)) for s, _ in vs)
            parts.append(f"For {POLICY_LABEL[pol]}, yes, {_where_all(inp, x)}"
                         + (", and every touch seed beat every no-touch seed." if sep else "."))
        else:
            parts.append(f"For {POLICY_LABEL[pol]}: " + "; ".join(f"at σ = {_sig(x, s)}, {VERDICT_TEXT[v]}" for s, v in vs) + ".")
    for pol in bad:
        which = " and ".join("without" if o == "notouch" else "with" for p, o in collapsed_arms(inp) if p == pol)
        tail = ""
        if clean:
            tail = (f", so {_and([POLICY_LABEL[p] for p in clean])} "
                    + ("is the comparison" if len(clean) == 1 else "are the comparisons") + " that speaks to the value of touch")
        parts.append(f"{POLICY_LABEL[pol]} cannot answer it: its runs {which} touch failed to train{tail} ({key_finding_link(inp, pol)}).")
    return "**Answer.** " + " ".join(parts) if parts else ""


def _reading_with_collapse(inp: Inputs, cmp_: dict, pol: str) -> str:
    v = cmp_verdict(inp, cmp_)
    arms = [o for p, o in collapsed_arms(inp) if p == pol]
    if not arms:
        return VERDICT_TEXT[v]
    lead = "supported by the rule" if v == "supported" else VERDICT_TEXT[v]
    return f"{lead}, but not evidence about touch: " + " and ".join(_arm_words(pol, o) for o in arms) + " failed to train"


def headline_table(inp: Inputs, c: Claims, x: dict) -> list[str]:
    S = inp.summary_src
    rows = []
    for pol in POLICY_ORDER:
        for s in inp.sigmas:
            cmp_ = inp.comparison(pol, s)
            if cmp_ is None or inp.cond(pol, "touch", s) is None or inp.cond(pol, "notouch", s) is None:
                continue
            tag = _tag(pol, None, s)
            rows.append("| " + " | ".join([
                POLICY_LABEL[pol], _sig_cell(x, s), _rate(c, inp, pol, "touch", s), _rate(c, inp, pol, "notouch", s),
                c.add(f"touch minus no touch, success: {tag}", cmp_["touch_minus_notouch"], pp(cmp_["touch_minus_notouch"]), S,
                      "touch_minus_notouch"),
                c.add(f"paired bootstrap 95% CI: {tag}", cmp_["paired_bootstrap_ci95"], pp_ci(cmp_["paired_bootstrap_ci95"]), S,
                      "paired_bootstrap_ci95"),
                _reading_with_collapse(inp, cmp_, pol),
            ]) + " |")
    if not rows:
        return []
    return (["| Policy | σ | With touch | Without touch | Difference | Paired bootstrap 95% CI | Reading by the fixed rule |",
             "|---|---|---|---|---|---|---|"] + rows + [""])


def headline_note(inp: Inputs, c: Claims, x: dict) -> str:
    parts = ["pp = percentage points.",
             "An arm is one policy trained with or without touch. Each success rate in the table is over "
             f"{x['n_cond_txt']} episodes: {x['n_seeds_txt']} training seeds per arm, each on the same "
             + (f"{x['n_eval']} test scenes" if x["n_eval"] else "test scenes at each noise level")
             + ", so touch and no-touch episodes are paired."]
    ts = x["train_sigma"]
    if ts is not None:
        out = [s for s in inp.sigmas if float(s) > float(ts) + 1e-9]
        if out:
            parts.append("σ = " + _and([_sig(x, s) for s in out]) + (" is" if len(out) == 1 else " are")
                         + " outside the training distribution.")
    ex = [s for s in inp.sigmas if inp.expert(s) is not None]
    if ex:
        parts.append("Scripted expert: " + ", ".join(f"{_expert_rate(c, inp, s)} at σ = {_sig(x, s)}" for s in ex) + ".")
    return " ".join(parts)


def trust_bullets(inp: Inputs, c: Claims, x: dict) -> list[str]:
    T = inp.train_src
    n_runs = c.add("training runs", len(inp.train), f"{len(inp.train)}", T, "number of files")
    trained = {str(t.get("run")) for t in inp.train}
    evaluated = {str(e["run"]) for e in inp.episodes}
    if trained and trained == evaluated:
        runs_txt = f"all {n_runs} runs are reported"
    else:
        _problem(inp, f"the trained runs and the evaluated runs differ: only trained {sorted(trained - evaluated)}, "
                      f"only evaluated {sorted(evaluated - trained)}")
        runs_txt = "every evaluated run is reported"
    return _block("How far to trust it", [
        f"- Touch and no-touch runs share demonstrations, training budget, model size and test scenes; {runs_txt}; nothing was "
        "tuned on evaluation results.",
        f"- *Supported* needs the paired-bootstrap {x['conf']} interval to lie above zero **and** the per-seed success ranges not "
        "to overlap, a rule fixed before any training run. Intervals cover evaluation episodes, not training-run variation "
        f"({x['n_seeds_txt']} seeds per arm).",
        "- Every number in the text and tables, outside code formatting, is generated from the files in this repository and "
        "listed with its source in [docs/REPORT.md](docs/REPORT.md).",
    ])


def _separated(cmp_: dict) -> bool:
    t, n = cmp_.get("per_seed_touch"), cmp_.get("per_seed_notouch")
    return bool(t) and bool(n) and min(t) > max(n)


def shows_bullets(inp: Inputs, c: Claims, x: dict) -> list[str]:
    D = inp.diagnostics_src
    items = []
    clean = _clean_policies(inp)
    for pol in clean:
        a, b = inp.cond(pol, "touch", PRIMARY_SIGMA_MM), inp.cond(pol, "notouch", PRIMARY_SIGMA_MM)
        if a is None or b is None:
            continue
        nc = [inp.cond(pol, "notouch", s) for s in inp.sigmas]
        reached = all(cd is not None and int(cd["failure_modes"].get("no_contact", 0)) == 0 for cd in nc)
        if reached and int(b["failure_modes"].get("stuck_on_surface", 0)) > int(a["failure_modes"].get("stuck_on_surface", 0)):
            items.append(f"- Without touch, {POLICY_LABEL[pol]} still reached the surface but more often failed to find the opening "
                         f"(stuck on surface: {_fail_count(c, inp, pol, 'notouch', PRIMARY_SIGMA_MM, 'stuck_on_surface')} of "
                         f"{_n_eps(c, inp, pol, 'notouch', PRIMARY_SIGMA_MM)} episodes at σ = {x['primary']}, against "
                         f"{_fail_count(c, inp, pol, 'touch', PRIMARY_SIGMA_MM, 'stuck_on_surface')} with touch).")
    runs = (inp.diagnostics or {}).get("runs", [])
    for pol, obs in collapsed_arms(inp):
        oobs = "touch" if obs == "notouch" else "notouch"
        vl = [d["val_loss"] for d in runs if d["policy"] == pol and d["obs"] == obs and d.get("val_loss") is not None]
        ovl = [d["val_loss"] for d in runs if d["policy"] == pol and d["obs"] == oobs and d.get("val_loss") is not None]
        if not vl or not ovl or inp.cond(pol, obs, PRIMARY_SIGMA_MM) is None or not _overlap(vl, ovl):
            continue
        items.append(f"- Validation loss can hide a collapsed policy: {_arm_words(pol, obs)} scored "
                     f"{_rate(c, inp, pol, obs, PRIMARY_SIGMA_MM)} at σ = {x['primary']} with a validation loss close to {_arm_words(pol, oobs)} "
                     f"({_rng(c, vl, f'validation loss: {POLICY_LABEL[pol]}, {OBS_WORD[obs]}', D, 'val_loss', _f3)} against "
                     f"{_rng(c, ovl, f'validation loss: {POLICY_LABEL[pol]}, {OBS_WORD[oobs]}', D, 'val_loss', _f3)}); per-axis R² "
                     "and a hole-shift test, added after the evaluation, exposed it.")
    return _block("What this study shows", items)


def does_not_show_bullets(inp: Inputs, x: dict) -> list[str]:
    bad = _collapsed_policies(inp)
    return _block("What it does not show", [
        "- Real-robot or real-sensor results: the sensors are simulated and noise-free.",
        "- That the fingertip taxels help: they always came with the wrist force/torque, which is what the expert's decisions use.",
        "- That touch is necessary: the no-touch policies imitate an expert that acts on forces they cannot see.",
        ("- Anything about " + " or ".join(POLICY_LABEL[p] for p in bad) + " and touch, or an effect on time or force (reported, "
         "not tested)." if bad else "- An effect on time or force (reported, not tested)."),
        f"- Generality: one task, one peg, one scripted expert, {x['n_seeds_txt']} training seeds per arm.",
    ])


def top_section(inp: Inputs, c: Claims, x: dict, demo_meta: dict | None) -> list[str]:
    L = []
    if inp.synthetic:
        L.append(f"> **{SYNTHETIC_MARK}.** This file was generated from synthetic development inputs to test the report code. "
                 "No number below is a result.\n")
    L.append("# Does touch help imitation-learned peg insertion? A paired study in MuJoCo\n")
    ts = x["train_sigma"]
    levels = [_sig(x, s) + (", as in the demonstrations" if ts is not None and same_sigma(s, ts) else "")
              for s in sorted(inp.sigmas)]
    if len(levels) > 1:
        levels_txt = (" or ".join(levels) if len(levels) == 2 and "," not in levels[0]
                      else ", ".join(levels[:-1]) + ", or " + levels[-1])
    else:
        levels_txt = "".join(levels)
    noise_txt = (": the true position plus Gaussian noise with standard deviation σ per axis (" + levels_txt + ")"
                 if levels_txt else "")
    L.append(f"A simulated Franka Panda must insert a peg (radius {x['peg_r']}) into a square hole with {x['clearance']} radial "
             f"clearance, knowing the hole position only from a noisy estimate{noise_txt}. **Does adding touch ({x['taxels']} simulated "
             f"normal-force taxels plus a {x['ft_axes']} wrist force/torque sensor) raise the success of ACT and Diffusion Policy "
             "trained by imitation?** Simulation only, scripted-expert demonstrations, no tactile images.\n")
    panels = _demo_panels(demo_meta)
    if panels:
        L.append(f"![Demo: same evaluation episode, {_NUM_WORDS.get(len(panels), str(len(panels)))} trained policies](media/demo.gif)\n")
        L.append(demo_caption(inp, c, demo_meta, x["hz_value"]) + "\n")
    elif demo_meta:
        L.append("![Demo: animation of recorded end-effector traces](media/demo.gif)\n")
    ans = answer_sentence(inp, x)
    if ans:
        L.append(ans + "\n")
    L.extend(headline_table(inp, c, x))
    L.append(headline_note(inp, c, x) + "\n")
    L.extend(trust_bullets(inp, c, x))
    L.extend(shows_bullets(inp, c, x))
    L.extend(does_not_show_bullets(inp, x))
    return L


def contents_list(body: list[str]) -> list[str]:
    """Links to every `##` section of `body`, with the `###` subsections of Results after a colon."""
    heads, in_code = [], False
    for line in "\n".join(body).splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        m = None if in_code else re.match(r"^(##|###) (.+?)\s*$", line)
        if m:
            heads.append((len(m.group(1)), m.group(2)))
    entries: list[list] = []
    for level, title in heads:
        if level == 2:
            entries.append([title, []])
        elif entries and entries[-1][0] == "Results":
            entries[-1][1].append(title)
    lines = []
    for title, subs in entries:
        line = f"- [{title}]({gh_anchor(title)})"
        if subs:
            short = [t.split(":")[0].strip() for t in subs]
            line += ": " + ", ".join(f"[{s[0].lower() + s[1:]}]({gh_anchor(t)})" for s, t in zip(short, subs))
        lines.append(line)
    return ["## Contents\n"] + _items(lines) if lines else []


# ---- body sections ---------------------------------------------------------------------------------

def question_section(inp: Inputs, x: dict) -> list[str]:
    others = [s for s in inp.sigmas if not same_sigma(s, PRIMARY_SIGMA_MM)]
    ts = x["train_sigma"]
    demo_level = ", the noise level of the demonstrations" if ts is not None and same_sigma(ts, PRIMARY_SIGMA_MM) else ""
    primary = (f"- **Primary comparison.** Success with touch minus success without touch, for each policy, at σ = {x['primary']}"
               f"{demo_level}.")
    if others:
        primary += f" σ = {_and([_sig(x, s) for s in others])} {'is' if len(others) == 1 else 'are'} secondary."
    bad = _collapsed_policies(inp)
    return ["## Question and decision rule\n",
            "Does adding touch (fingertip taxels and wrist force/torque) to the inputs of ACT and Diffusion Policy improve insertion "
            "success, insertion time or contact force on a tight peg-in-hole task where the hole position is uncertain?\n",
            primary,
            f"- **Reading rule (`docs/PROTOCOL.md §10.19`).** *Supported* only if the paired-bootstrap {x['conf']} interval lies above "
            f"zero and the per-seed success ranges of the two arms do not overlap; *{VERDICT_TEXT['lower']}* in the mirror case; "
            f"*{VERDICT_TEXT['uninformative']}* if {UNINFORMATIVE_RULE}; otherwise *{VERDICT_TEXT['none']}*, with the interval "
            "bounds. The p-values are reported but do not decide the reading.",
            "- **Time and force** are reported descriptively. No test was run on them.",
            "- **Fixed in advance.** Every decision in `docs/PROTOCOL.md` except `§10.28` was made before any study training run or "
            "evaluation: the task and sensors, model sizes, training budget, evaluation scenes, statistics and this rule. No "
            "condition was tuned on evaluation results. The repository was published as a single commit, so its history cannot "
            "show this order; the record of it is the dated headings in `docs/PROTOCOL.md` and the dated reviews in "
            "`review/AUDIT.md`. Both files were edited for publication after the study, as each says at the top.",
            "- **Added after the results.** The offline diagnostics (`docs/PROTOCOL.md §10.28`)"
            + (f" were made to examine the {_and([POLICY_LABEL[p] for p in bad])} failure and then applied to all runs; the "
               "hole-shift and R² measurements of Diffusion Policy under "
               "[What the result says about touch](#what-the-result-says-about-touch) come from them" if bad else " were added")
            + ". They describe the runs and changed none of the fixed rule's readings. Apart from these, only descriptive "
            "summaries of the evaluation, training and dataset records were made after the results"
            + ("; the demo video's runs and episode rule (`analysis/demo_video.py`) were also chosen after them"
               if x.get("demo_rendered") else "") + ".\n"]


_MERMAID = """```mermaid
flowchart LR
    sim["Simulator and controller<br/>sim/, control/"] --> demos["Scripted expert demonstrations<br/>expert.generate"]
    demos --> data["Touch and no-touch datasets<br/>data.build_datasets"]
    data --> train["ACT and Diffusion Policy training<br/>policies.train"]
    train --> evalrun["Paired evaluation<br/>eval.run_all"]
    train --> diag["Offline diagnostics<br/>eval.offline_diagnostics"]
    evalrun --> check["Independent recomputation<br/>eval.recompute_check"]
    evalrun --> report["README, claims table, figures<br/>analysis.make_report"]
    diag --> report
```
"""


def input_sizes(inp: Inputs, c: Claims) -> str:
    """Feature sizes of the two datasets (data/manifest.json `feature_shapes`). The touch inputs must be the no-touch
    inputs plus the 18 taxels and the 6 wrist force/torque channels, and state and action must not differ."""
    fs = pick(inp.manifest, "feature_shapes", default=None)
    try:
        st, sn = fs["touch"]["observation.state"], fs["notouch"]["observation.state"]
        et, en = fs["touch"]["observation.environment_state"], fs["notouch"]["observation.environment_state"]
        at, an = fs["touch"]["action"], fs["notouch"]["action"]
    except (TypeError, KeyError):
        return ""
    M = inp.manifest_src
    if st != sn or at != an or len(et) != 1 or len(en) != 1 or et[0] != en[0] + 18 + 6:
        _problem(inp, f"{M}: feature_shapes do not differ only by the 18 taxels and 6 wrist channels ({fs})")
        return ""
    s_txt = c.add("observation.state size", st[0], f"{st[0]}", M, "feature_shapes.touch and .notouch: observation.state")
    et_txt = c.add("observation.environment_state size with touch", et[0], f"{et[0]}", M,
                   "feature_shapes.touch: observation.environment_state")
    en_txt = c.add("observation.environment_state size without touch", en[0], f"{en[0]}", M,
                   "feature_shapes.notouch: observation.environment_state")
    a_txt = c.add("action size", at[0], f"{at[0]}", M, "feature_shapes.touch and .notouch: action")
    return (f"`observation.state` has {s_txt} numbers for every policy. `observation.environment_state` holds the hole estimate, "
            f"taxels and wrist force/torque with touch ({et_txt} numbers) and the hole estimate alone without touch ({en_txt}). The "
            f"action is a Cartesian end-effector displacement ({a_txt} numbers). `tests/test_no_leakage.py` checks that the true hole "
            "position reaches no observation, dataset column or policy input.\n")


def how_it_works_section(inp: Inputs, c: Claims) -> list[str]:
    L = ["## How the study works\n", _MERMAID,
         "| Stage | Command | Writes |\n|---|---|---|\n"
         "| Demonstrations | `make demos` | `data/raw/` (episodes are not committed; `data/raw/summary.json` is) |\n"
         "| Datasets | `make datasets` | `data/lerobot/tactile_touch`, `data/lerobot/tactile_notouch`, `data/manifest.json` |\n"
         "| Training | `make train` (CPU), or the Colab tools in `scripts/colab/` (used for the reported runs) | `runs/<run>/` "
         "(checkpoints, not committed), `results/train/<run>.json` |\n"
         "| Evaluation | `make eval` | `results/eval/<run>_sigma<σ>.jsonl`, `results/summary.json` |\n"
         "| Offline diagnostics | `python -m eval.offline_diagnostics` | `results/diagnostics/offline_diagnostics.json` |\n"
         "| Demo video | `MUJOCO_GL=egl python -m analysis.demo_video` | `media/demo.gif`, `media/demo.mp4`, `media/demo_meta.json` |\n"
         "| Report | `make report` | `README.md`, `docs/REPORT.md`, `media/*.png` |\n",
         "What each policy receives:\n",
         "| Input | Touch policies | No-touch policies |\n|---|---|---|\n"
         "| End-effector position and gripper width (`observation.state`) | yes | yes |\n"
         "| Hole estimate: the true hole position plus Gaussian noise | yes | yes |\n"
         "| Taxel readings, tared at reset | yes | no |\n"
         "| Wrist force/torque, tared at reset | yes | no |\n"
         "| True hole position | never | never |\n"]
    sizes = input_sizes(inp, c)
    if sizes:
        L.append(sizes)
    return L


def setup_section(inp: Inputs, c: Claims, x: dict) -> list[str]:
    touch = (f"- **Touch.** {x['taxels']} normal-force taxels ({x['pads']}, one pad per finger; MuJoCo touch sensors) and a "
             f"{x['ft_axes']} wrist force/torque sensor (MuJoCo force and torque sensors). Neither gives camera-based tactile images.")
    if x["substeps"]:
        touch += (f" Both are tared at reset, averaged over the {x['substeps']} physics substeps of each control step and "
                  "clipped to fixed ranges (see Deviations).")
    touch += " The taxels measure normal force only, without shear, and no sensor noise is added."
    levels = [_sig(x, s) for s in sorted(inp.sigmas)]
    noise = ("- **Noise.** σ, the standard deviation of the hole-estimate noise per axis, is "
             + (" or ".join(levels) if len(levels) == 2 else _and(levels)) + ".")
    if x["train_sigma_txt"]:
        noise += (f" Demonstrations were generated at σ = {x['train_sigma_txt']}, so any larger evaluation σ is out of the "
                  "training distribution.")
    med = x["est"]["medians"]
    if med:
        noise += ((f" Over the {x['n_eval']} evaluation scenes, the" if x["n_eval"] else " The")
                  + " median distance between the estimate and the true hole is "
                  + _and([f"{shown} at σ = {_sig(x, s)}" for s, (_, shown) in sorted(med.items())]))
        if x["est"]["scaled"]:
            lo = min(med)
            noise += (f"; the {_and([_sig(x, s) for s in sorted(med) if s != lo])} scenes are the {_sig(x, lo)} scenes with the "
                      "error scaled up")
        noise += "."
        prim = next((s for s in med if same_sigma(s, PRIMARY_SIGMA_MM)), None)
        if prim is not None:
            ray = float(prim) * float(np.sqrt(2.0 * np.log(2.0)))
            ray_txt = c.add(f"median estimate error under the noise model, σ = {fmt_sigma(prim)} mm", ray, f"{ray:.2f} mm",
                            "docs/PROTOCOL.md §1", "σ·sqrt(2 ln 2): median distance of a 2-D Gaussian error with standard "
                            "deviation σ per axis", kind="spec")
            if med[prim][0] > ray:
                noise += (f" Under the noise model the median distance at σ = {_sig(x, prim)} is {ray_txt} (σ·√(2 ln 2)), so these "
                          "fixed scenes have larger errors than typical.")
    return ["## Setup\n",
            f"- **Scene.** Franka Panda from MuJoCo Menagerie. A cylindrical peg (radius {x['peg_r']}, length {x['peg_len']}) is held "
            f"in the gripper by friction. The hole is a square opening with {x['clearance']} radial clearance and depth "
            f"{x['hole_depth']}. It is built from four box walls and a floor, so its edges are sharp, with no chamfer (`sim/scene.py`).",
            f"- **Task.** Each episode the hole is moved by up to {x['hole_rng']} in x and y. The policy receives the true position "
            f"plus Gaussian noise, so it must make contact and search. Success means the peg bottom is at least {x['succ_depth']} below "
            f"the hole's top surface within {x['max_steps']} control steps ({x['limit_s']} at {x['hz']}).",
            f"- **Actions.** Cartesian end-effector displacements, clipped to {x['a_lim']} per step. Orientation is fixed and the "
            f"gripper stays closed. While the wrist force is above {x['f_ctl']}, the controller stops further descent but does not "
            "lift the end-effector, so the peg can keep pressing on a surface; this applies equally to the expert and to every "
            "policy.",
            touch, noise,
            f"- **Force.** A wrist force above {x['f_lim']} is logged as a force violation. It does not end the episode.\n"]


def norm_words(inp: Inputs) -> str:
    """Normalisation statistics from the training frames only (data/manifest.json)."""
    if pick(inp.manifest, "normalisation.stats_scope") != "train":
        return ""
    sf, tf = pick(inp.manifest, "normalisation.stats_frames"), pick(inp.manifest, "split.train_frames")
    if sf is not None and tf is not None and sf != tf:
        _problem(inp, f"{inp.manifest_src}: normalisation.stats_frames ({sf}) differs from split.train_frames ({tf})")
        return ""
    return " Normalisation statistics come from the training frames only."


def method_section(inp: Inputs, c: Claims, x: dict) -> list[str]:
    M, T, S = inp.manifest_src, inp.train_src, inp.summary_src
    L = ["## Method\n"]
    gen = pick(inp.manifest, "counts.generated", "generated", "n_generated", "episodes_generated")
    suc = pick(inp.manifest, "counts.successful", "successful", "n_successful", "episodes_successful")
    used = pick(inp.manifest, "counts.used", "used", "n_used", "episodes_used")
    if gen is not None and suc is not None and used is not None:
        expert = (f"- **Expert and data.** A scripted expert (approach, descend to contact, spiral search, insert) that reads only "
                  f"what the touch policies can read produced {c.add('demonstration episodes generated', gen, f'{gen}', M, 'manifest count')} "
                  f"episodes; {c.add('demonstration episodes that succeeded', suc, f'{suc}', M, 'manifest count')} succeeded and "
                  f"{c.add('demonstration episodes used for training data', used, f'{used}', M, 'manifest count')} were used. "
                  + ("The failed expert episode is" if gen - suc == 1 else "Failed expert episodes are")
                  + " listed in `data/raw/summary.json` and excluded from the datasets.")
    else:
        expert = ("- **Expert and data.** A scripted expert (approach, descend to contact, spiral search, insert) that reads only what "
                  "the touch policies can read produced the demonstrations. Episode counts were not found in `data/manifest.json`.")
    ef = x["expert"]
    if ef["cue_off"]:
        expert += (" The expert's contact, search and insertion decisions use the wrist force/torque; it reads the taxels only to "
                   "stop if the peg is lost" + (", which never happened in the demonstrations" if ef["lost_peg_fired"] is False else "")
                   + " (see Deviations).")
    seeds = demo_seed_range(inp, c)
    if seeds:
        expert += f" The demonstrations use seeds {seeds}, and `expert.generate` refuses seeds that overlap the evaluation seeds."
    L.append(expert)
    fmt = pick(inp.manifest, "format", default=None)
    label = {"clean": " The training label is the expert's clean, intended action, not the noisy executed one (DART-style labels; "
                      "see Deviations and [References](#references)).",
             "executed": " The training label is the expert's executed (noisy) action (see Deviations)."}.get(_label_source(inp), "")
    L.append("- **Datasets.** Two datasets are built from the same successful episodes with the same train/held-out split: one with "
             "the hole estimate, taxels and wrist force/torque, one with the hole estimate only. The true hole position is in "
             "neither." + (f" Dataset format: `{fmt}`." if fmt else "") + split_words(inp, c) + norm_words(inp) + label)
    for pol in POLICIES:
        runs = [t for t in inp.train if t.get("policy") == pol]
        P = POLICY_LABEL[pol]
        if not runs:
            L.append(f"- **{P}.** No training metrics were found in `{T}`.")
            continue
        steps = sorted({t["steps"] for t in runs})
        fw = sorted({str(t.get("framework")) for t in runs})
        seeds_ = sorted({t["seed"] for t in runs})
        steps_txt = ", ".join(c.add(f"{P} training steps per run", s, f"{s:,}", T, "steps") for s in steps)
        bss = {t.get("batch_size") for t in runs}
        bs_txt = ""
        if len(bss) > 1:
            _problem(inp, f"{pol}: batch_size differs between training runs: {sorted(map(str, bss))}")
        elif None not in bss:
            b = next(iter(bss))
            bs_txt = " at batch size " + c.add(f"{P} batch size", b, f"{b}", T, "batch_size, the same in every run of the policy")
        walls = [_train_wall_s(t) for t in runs]
        wall = float(np.mean([w for w, _ in walls if w is not None])) if any(w is not None for w, _ in walls) else None
        wall_how = "mean of " + "/".join(sorted({h for _, h in walls})) + " (all sessions of a resumed run)"
        wall_txt = c.add(f"{P} mean training wall time", wall, f"{wall:.0f} s" if wall is not None else "n/a", T, wall_how)
        L.append(f"- **{P}.** {c.add(f'{P} training runs', len(runs), f'{len(runs)}', T, 'number of files')} runs (touch and no "
                 f"touch, training seeds {c.add(f'{P} training seeds', seeds_, ', '.join(map(str, seeds_)), T, 'seed')}), "
                 f"{steps_txt} steps each{bs_txt}, mean wall time {wall_txt} per run {device_words(runs)}. "
                 f"Implementation: `{'`, `'.join(fw)}`.")
    L.append("- **Identical budgets.** For each policy, the touch and no-touch runs use the same steps, batch size, learning-rate "
             "schedule and model size. Only the input dimension differs.")
    lists = list(_eval_seed_lists(inp).values())
    paren = f" ({x['n_eval']} seeds)" if x["n_eval"] else ""
    if x["n_eval"] and lists and all(v == lists[0] for v in lists) and lists[0] and lists[0][-1] - lists[0][0] + 1 == len(lists[0]):
        paren = (f" ({x['n_eval']} seeds, " + c.add("first evaluation seed", lists[0][0], f"{lists[0][0]}", S,
                                                    "eval_seeds_by_sigma, minimum (the same list at every σ)")
                 + " to " + c.add("last evaluation seed", lists[0][-1], f"{lists[0][-1]}", S,
                                  "eval_seeds_by_sigma, maximum (the same list at every σ)") + ")")
    nres = pick(inp.summary, "bootstrap.n_resamples")
    res = f" ({c.add('paired bootstrap resamples', nres, f'{nres:,}', S, 'bootstrap.n_resamples')} resamples)" if nres else ""
    L.append(f"- **Evaluation.** Every run is evaluated on the same list of evaluation seeds at each σ{paren}; σ = {x['primary']} is "
             "the primary comparison. A seed fixes the scene and, for Diffusion Policy, the sampling noise, so the touch and no-touch "
             f"runs face the same scenes with the same noise (`docs/PROTOCOL.md §10.11`): {x['n_cond_txt']} episodes per condition, "
             f"{x['total_eps']} policy episodes in total.")
    L.append(f"- **Statistics.** Success rates are pooled over training seeds with two Wilson {x['conf']} "
             "intervals: one that treats every episode as independent, and one widened by the design effect of episodes that share "
             f"an evaluation seed (effective sample size shown). Touch minus no touch is reported with a paired bootstrap {x['conf']} "
             f"interval over evaluation seeds{res}, a McNemar test on episodes paired by training seed and evaluation seed, and an "
             "exact sign-flip test on the per-evaluation-seed differences with a Holm adjustment over the "
             f"{x['n_cmp']} comparisons. Each comparison is read with the [fixed rule](#question-and-decision-rule). All intervals and "
             "tests describe evaluation-episode uncertainty for the trained networks, not training-seed variance.\n")
    L.append("<details>\n<summary>Hyperparameters: LeRobot flags, identical for touch and no touch</summary>\n")
    for pol in POLICIES:
        L.append(f"{POLICY_LABEL[pol]}:\n")
        L.append(_policy_config_block(pol) + "\n")
    L.append("</details>\n")
    return L


# ---- results ------------------------------------------------------------------------------------

def _cond_rows(inp: Inputs):
    """(σ, policy, obs, condition) in the README row order: σ ascending, Diffusion Policy first, touch first."""
    for s in inp.sigmas:
        for pol in POLICY_ORDER:
            for obs in OBS_MODES:
                cd = inp.cond(pol, obs, s)
                if cd is not None:
                    yield s, pol, obs, cd


def success_subsection(inp: Inputs, c: Claims, x: dict) -> list[str]:
    S, E = inp.summary_src, inp.eval_src
    L = ["### Success rates\n",
         "| Policy | Inputs | σ | Success (k of n) | Wilson 95% CI, episodes independent | Wilson 95% CI, clustered by evaluation seed "
         "(design effect, effective n) | Per-seed success |",
         "|---|---|---|---|---|---|---|"]
    for s, pol, obs, cd in _cond_rows(inp):
        tag = _tag(pol, obs, s)
        k_ok = sum(1 for e in inp.eps(pol, obs, s) if e["success"])
        n_txt = _n_eps(c, inp, pol, obs, s)
        k_txt = c.add(f"successful episodes: {tag}", k_ok, f"{k_ok}", E, "count of success = true")
        deff = cd.get("design_effect")
        clus = (c.add(f"success Wilson 95% CI, clustered: {tag}", cd.get("success_ci95_clustered"),
                      pct_ci(cd.get("success_ci95_clustered")), S, "success_ci95_clustered")
                + " (" + ("design effect " + c.add(f"design effect: {tag}", deff, f"{deff:.2f}", S, "design_effect")
                          if deff is not None else "design effect undefined: every episode has the same outcome")
                + ", n = " + c.add(f"effective sample size: {tag}", cd.get("n_effective"), f"{cd.get('n_effective', 0):.0f}", S,
                                   "n_effective") + ")")
        L.append("| " + " | ".join([
            POLICY_LABEL[pol], OBS_WORD[obs], f"{fmt_sigma(s)} mm",
            _rate(c, inp, pol, obs, s) + f" ({k_txt} of {n_txt})",
            c.add(f"success Wilson 95% CI: {tag}", cd["success_ci95"], pct_ci(cd["success_ci95"]), S, "success_ci95"),
            clus,
            c.add(f"per-seed success: {tag}", cd["per_seed_success"], " / ".join(pct(v) for v in cd["per_seed_success"]), S,
                  "per_seed_success"),
        ]) + " |")
    L.append("")
    notes = []
    seed_lists = {tuple(cd["seeds"]) for cd in inp.summary["conditions"] if cd.get("seeds") is not None}
    if len(seed_lists) == 1 and all(cd.get("seeds") is not None for cd in inp.summary["conditions"]):
        seeds = list(seed_lists.pop())
        notes.append("Per-seed success lists training seeds "
                     + c.add("training seeds, in the order of the per-seed success values", seeds, _and([str(v) for v in seeds]), S,
                             "seeds") + " in that order.")
    elif len(seed_lists) > 1:
        _problem(inp, f"{S}: the conditions list different training seeds ({sorted(seed_lists)})")
    for pol in POLICY_ORDER:
        note = collapse_note(inp, pol, link=True)
        if note:
            notes.append(note[0].upper() + note[1:] + ".")
    if notes:
        L.append(" ".join(notes) + "\n")
    ex = [s for s in inp.sigmas if inp.expert(s) is not None]
    if ex:
        parts = []
        for s in ex:
            e = inp.expert(s)
            k_of = ""
            if e.get("n_success") is not None and e.get("n_episodes") is not None:
                k_of = (" (" + c.add(f"expert successful episodes, σ = {fmt_sigma(s)} mm", e["n_success"], f"{e['n_success']}", S,
                                     "expert.n_success") + " of "
                        + c.add(f"expert episodes, σ = {fmt_sigma(s)} mm", e["n_episodes"], f"{e['n_episodes']}", S, "expert.n_episodes")
                        + ")")
            parts.append(f"σ = {_sig(x, s)}: {_expert_rate(c, inp, s)}{k_of}")
        L.append("Scripted expert on the same evaluation seeds (reference, not a learned policy): " + "; ".join(parts) + ".\n")
    else:
        L.append("No scripted-expert reference was evaluated.\n")
    return L


def _disc(c: Claims, inp: Inputs, cmp_: dict, which: str) -> str:
    key = "touch_only_success" if which == "touch" else "notouch_only_success"
    v = int(cmp_[key])
    return c.add(f"pairs where only the {'touch' if which == 'touch' else 'no-touch'} policy succeeded: "
                 f"{_tag(cmp_['policy'], None, cmp_['sigma_mm'])}", v, f"{v}", inp.summary_src, key)


def _n_pairs(c: Claims, inp: Inputs, cmp_: dict) -> str:
    return c.add("episode pairs per comparison", cmp_["n_pairs"], f"{cmp_['n_pairs']}", inp.summary_src, "n_pairs")


def discordant_sentence(inp: Inputs, c: Claims, x: dict) -> str:
    """Pairs where only one arm succeeded (what the McNemar test uses). For every comparison, touch-only minus no-touch-only
    pairs must equal the difference in successes, and the number of pairs the number of episodes per arm."""
    cmps = [(pol, s, inp.comparison(pol, s)) for pol in POLICY_ORDER for s in inp.sigmas if inp.comparison(pol, s) is not None]
    if not cmps or any(cm.get("touch_only_success") is None or cm.get("notouch_only_success") is None or cm.get("n_pairs") is None
                       for _, _, cm in cmps):
        return ""
    for pol, s, cm in cmps:
        a, b = inp.cond(pol, "touch", s), inp.cond(pol, "notouch", s)
        ka = sum(1 for e in inp.eps(pol, "touch", s) if e["success"])
        kb = sum(1 for e in inp.eps(pol, "notouch", s) if e["success"])
        if cm["touch_only_success"] - cm["notouch_only_success"] != ka - kb:
            _problem(inp, f"{pol}/sigma {fmt_sigma(s)}: touch_only_success - notouch_only_success differs from the difference in successes")
        if a is not None and b is not None and not (cm["n_pairs"] == a["n_episodes"] == b["n_episodes"]):
            _problem(inp, f"{pol}/sigma {fmt_sigma(s)}: n_pairs differs from the episodes per arm")
    if len({cm["n_pairs"] for _, _, cm in cmps}) != 1:
        return ""
    parts = []
    for pol in POLICY_ORDER:
        mine = [(s, cm) for p, s, cm in cmps if p == pol]
        if mine:
            parts.append(f"{POLICY_LABEL[pol]} " + " and ".join(
                f"{_disc(c, inp, cm, 'touch')} / {_disc(c, inp, cm, 'notouch')} at σ = {_sig(x, s)}" for s, cm in mine))
    return (f" Pairs in which only one arm succeeded (touch only / no touch only, of {_n_pairs(c, inp, cmps[0][2])}): "
            + "; ".join(parts) + ". These discordant pairs are what the McNemar test uses.")


def paired_subsection(inp: Inputs, c: Claims, x: dict) -> list[str]:
    S = inp.summary_src
    L = ["### Paired comparisons: touch minus no touch\n",
         "| Policy | σ | Difference in success | Paired bootstrap 95% CI | McNemar p; sign-flip p (Holm) | Per-seed ranges overlap "
         "| Reading |",
         "|---|---|---|---|---|---|---|"]
    for pol in POLICY_ORDER:
        for s in inp.sigmas:
            cmp_ = inp.comparison(pol, s)
            if cmp_ is None:
                continue
            tag = _tag(pol, None, s)
            sf, sfh = cmp_.get("signflip_p"), cmp_.get("signflip_p_holm")
            L.append("| " + " | ".join([
                POLICY_LABEL[pol], _sig_cell(x, s),
                c.add(f"touch minus no touch, success: {tag}", cmp_["touch_minus_notouch"], pp(cmp_["touch_minus_notouch"]), S,
                      "touch_minus_notouch"),
                c.add(f"paired bootstrap 95% CI: {tag}", cmp_["paired_bootstrap_ci95"], pp_ci(cmp_["paired_bootstrap_ci95"]), S,
                      "paired_bootstrap_ci95"),
                c.add(f"McNemar p: {tag}", cmp_["mcnemar_p"], pval(cmp_["mcnemar_p"]), S, "mcnemar_p") + "; "
                + c.add(f"sign-flip p: {tag}", sf, pval(sf), S, "signflip_p") + " ("
                + c.add(f"sign-flip p, Holm-adjusted: {tag}", sfh, pval(sfh), S, "signflip_p_holm") + ")",
                {True: "yes", False: "no"}.get(cmp_.get("seed_ranges_overlap"), "n/a"),
                _reading_with_collapse(inp, cmp_, pol),
            ]) + " |")
    L.append("")
    L.append("(pp = percentage points.) The per-seed success rates behind the overlap column are in the table above."
             + discordant_sentence(inp, c, x) + "\n")
    return L


def approach_speed_sentence(inp: Inputs, c: Claims) -> str:
    """Peak force against descent speed in the simulator acceptance test (`contact_speed` in sim/acceptance_results.json),
    for the README statement that force results depend on approach speed (docs/PROTOCOL.md §10.20). "Highest at the
    fastest descent" is printed only when the fastest descent has the largest peak."""
    doc, src, _kind = template_sources(inp)["acceptance"]
    cs = doc.get("contact_speed") if isinstance(doc, dict) else None
    rows = [r for r in (cs or []) if isinstance(r, dict) and r.get("descent_mm_per_step") is not None
            and r.get("peak_wrist_force_n") is not None]
    if not cs or len(rows) != len(cs):
        if not inp.synthetic:   # the synthetic fixture holds only the standing forces
            _problem(inp, f"{src}: contact_speed lacks descent_mm_per_step or peak_wrist_force_n (approach-speed sentence, "
                          "docs/PROTOCOL.md §10.20)")
        return ""
    sp = [float(r["descent_mm_per_step"]) for r in rows]
    pk = [float(r["peak_wrist_force_n"]) for r in rows]
    how = "contact_speed[*]."
    lo_s = c.add("slowest descent in the simulator contact-speed test", min(sp), f"{min(sp):g}", src,
                 how + "descent_mm_per_step, minimum")
    hi_s = c.add("fastest descent in the simulator contact-speed test", max(sp), f"{max(sp):g} mm", src,
                 how + "descent_mm_per_step, maximum")
    lo_p = c.add("lowest peak wrist force in the simulator contact-speed test", min(pk), f"{min(pk):.0f} N", src,
                 how + "peak_wrist_force_n, minimum")
    hi_p = c.add("highest peak wrist force in the simulator contact-speed test", max(pk), f"{max(pk):.0f} N", src,
                 how + "peak_wrist_force_n, maximum")
    top = pk[sp.index(max(sp))] >= max(pk)
    return (f" Peak forces also vary with approach speed: in the simulator acceptance test (`{src}`), descents onto the fixture "
            f"rim at {lo_s} to {hi_s} per step reached peaks of {lo_p} to {hi_p}" + (", the highest at the fastest descent" if top else "")
            + ".")


def time_force_subsection(inp: Inputs, c: Claims, x: dict) -> list[str]:
    S, E = inp.summary_src, inp.eval_src
    L = ["### Time and force\n",
         "Time and force are descriptive: no test was run on them. Peak force and force violations are partly bounded by the "
         f"controller, which stops further descent above {x['f_ctl']} but does not lift the end-effector "
         "(`docs/PROTOCOL.md §10.20`)." + approach_speed_sentence(inp, c)
         + " The mean peak force is taken over all "
         "episodes, and a failed episode runs to the step limit, so it has more time to register a high peak than a quick success.\n",
         "| Policy | Inputs | σ | Median time among successful episodes (k of n) | Median time, failures counted as "
         f"{x['limit_s']} |",
         "|---|---|---|---|---|"]
    for s, pol, obs, cd in _cond_rows(inp):
        tag = _tag(pol, obs, s)
        k_ok = sum(1 for e in inp.eps(pol, obs, s) if e["success"])
        k_txt = c.add(f"successful episodes: {tag}", k_ok, f"{k_ok}", E, "count of success = true")
        L.append("| " + " | ".join([
            POLICY_LABEL[pol], OBS_WORD[obs], f"{fmt_sigma(s)} mm",
            c.add(f"median time of successful episodes: {tag}", cd["median_time_s_success"], secs(cd["median_time_s_success"]), S,
                  "median_time_s_success") + f" ({k_txt} of {_n_eps(c, inp, pol, obs, s)})",
            c.add(f"median time, failures counted at the limit: {tag}", cd.get("median_time_s_capped"),
                  secs(cd.get("median_time_s_capped")), S, "median_time_s_capped"),
        ]) + " |")
    L.append("")
    L.append("The medians among successful episodes are taken over different sets of episodes.\n")
    L.append("| Policy | Inputs | σ | Mean peak wrist force, single step | Force violations, single step (count of n) | Mean peak wrist "
             "force, sustained | Force violations, sustained (count of n) |")
    L.append("|---|---|---|---|---|---|---|")
    for s, pol, obs, cd in _cond_rows(inp):
        tag = _tag(pol, obs, s)
        eps = inp.eps(pol, obs, s)
        n_txt = _n_eps(c, inp, pol, obs, s)
        k_viol = sum(1 for e in eps if e["force_violation"])
        k_sv = (sum(1 for e in eps if e["force_violation_sustained"])
                if eps and all("force_violation_sustained" in e for e in eps) else None)   # docs/PROTOCOL.md §10.24
        L.append("| " + " | ".join([
            POLICY_LABEL[pol], OBS_WORD[obs], f"{fmt_sigma(s)} mm",
            c.add(f"mean peak wrist force: {tag}", cd["mean_peak_force_n"], newtons(cd["mean_peak_force_n"]), S, "mean_peak_force_n"),
            c.add(f"force violations: {tag}", k_viol, f"{k_viol}", E, "count of force_violation = true") + f" of {n_txt}",
            c.add(f"mean sustained peak wrist force: {tag}", cd.get("mean_sustained_peak_force_n"),
                  newtons(cd.get("mean_sustained_peak_force_n")), S, "mean_sustained_peak_force_n"),
            (c.add(f"sustained force violations: {tag}", k_sv, f"{k_sv}", E, "count of force_violation_sustained = true")
             + f" of {n_txt}") if k_sv is not None else "n/a",
        ]) + " |")
    L.append("")
    parts, sig_first = [], None
    for pol in POLICY_ORDER:
        ds = []
        for s in inp.sigmas:
            a, b = inp.cond(pol, "touch", s), inp.cond(pol, "notouch", s)
            if a is None or b is None:
                continue
            fa, fb = a["mean_peak_force_n"], b["mean_peak_force_n"]
            ds.append((s, c.add(f"mean peak force difference, touch minus no touch: {_tag(pol, None, s)}", fa - fb, f"{fa - fb:+.1f} N",
                                S, "difference of two mean_peak_force_n values")))
        if not ds:
            continue
        sigs = [s for s, _ in ds]
        if sig_first is None or sigs != sig_first:
            txt = f"{POLICY_LABEL[pol]} " + " and ".join(f"{d} at σ = {_sig(x, s)}" for s, d in ds)
            sig_first = sig_first or sigs
        else:
            txt = f"{POLICY_LABEL[pol]} " + " and ".join(d for _, d in ds)
        parts.append(txt)
    if parts:
        L.append("Touch minus no touch in mean single-step peak force: " + "; ".join(parts) + ".\n")
    L.append("<details>\n<summary>How time and force are measured, with figures</summary>\n")
    L.append("Each force is shown twice (`docs/PROTOCOL.md §10.24`): the single-step peak, which includes simulator contact spikes "
             f"lasting one control step, and the sustained peak, the largest {x['win_steps']} rolling median ({x['win_s']}), which a "
             "one-step spike cannot raise once the window is full. " + sustained_warmup_note(c) + " Both use the unclipped wrist "
             f"force, averaged over each control step (the {x['hz']} signal described under [Setup](#setup)), and the same threshold.\n")
    L.append("![Time to insert](media/time_to_insert_cdf.png)\n")
    L.append("![Peak wrist force](media/peak_force.png)\n")
    L.append("</details>\n")
    return L


def failure_label_definitions(c: Claims, x: dict) -> list[str]:
    """The failure labels of eval/metrics.py, with their thresholds read from eval/protocol.py."""
    try:
        import eval.protocol as ep
    except Exception:   # fixture dry-run without the simulator package
        return []
    src = "eval/protocol.py"
    div = c.spec("diverged: radius around the hole estimate", ep.DIVERGE_RADIUS_M, _mm(ep.DIVERGE_RADIUS_M), src)
    jam = c.spec("jammed: minimum depth", ep.JAM_MIN_DEPTH_M, _mm(ep.JAM_MIN_DEPTH_M), src)
    fth = c.spec("contact force threshold", ep.CONTACT_FORCE_THRESHOLD_N, f"{ep.CONTACT_FORCE_THRESHOLD_N:g} N", src)
    frac = c.spec("stuck on surface: minimum share of control steps in contact", ep.STUCK_CONTACT_FRACTION,
                  f"{100 * ep.STUCK_CONTACT_FRACTION:g}%", src)
    smax = c.spec("stuck on surface: maximum depth", ep.STUCK_MAX_DEPTH_M, _mm(ep.STUCK_MAX_DEPTH_M), src)
    over = c.add("radius over the opening within which depth counts", ep.OVER_OPENING_RADIUS_M, _mm(ep.OVER_OPENING_RADIUS_M),
                 src, "OVER_OPENING_RADIUS_M = HOLE_SIDE_M / 2 + CLEARANCE_M; task constant, not a measurement", kind="spec")
    return ["<details>\n<summary>Failure labels</summary>\n",
            "Labels are checked in the order listed, and the first that matches is used (`eval/metrics.py`; thresholds in "
            "`eval/protocol.py`):\n",
            f"- *Diverged*: the end-effector moved more than {div} horizontally from the hole estimate, or a value became non-finite.",
            "- *No contact*: the peg, hand and fingers never touched the fixture or the table.",
            f"- *Jammed*: the peg ended over the opening, between {jam} and {x['succ_depth']} deep.",
            f"- *Stuck on surface*: the wrist force was above {fth} in at least {frac} of the control steps (steps before the first "
            f"contact count as not in contact), and the peg ended less than {smax} deep.",
            "- *Timeout while searching*: any other failure that ran out of steps, for example intermittent contact while searching "
            "around the hole.\n",
            f"Depth counts only if the end-effector ended within {over} of the hole centre, over the opening; otherwise it is taken as "
            "zero, so a peg that ends beside the opening is never *jammed*. A dropped peg has no label of its own; `peg_dropped` is "
            "recorded beside the label.\n",
            "</details>\n"]


def failure_subsection(inp: Inputs, c: Claims, x: dict, have_search_paths: bool) -> list[str]:
    S = inp.summary_src
    rows, expert_n = [], set()

    def row(label: str, s, cd: dict, pol: str, obs: str | None, n_success: int) -> str:
        fm = cd.get("failure_modes") or {}
        extra = sorted(set(fm) - set(FAILURE_MODES) - {"none"})
        if extra:
            _problem(inp, f"{S}: unknown failure modes {extra} for {label}, σ = {fmt_sigma(s)} mm")
        if sum(int(fm.get(m, 0)) for m in FAILURE_MODES) + n_success != cd["n_episodes"]:
            _problem(inp, f"{S}: failure counts plus successes differ from n_episodes for {label}, σ = {fmt_sigma(s)} mm")
        return "| " + " | ".join([label, f"{fmt_sigma(s)} mm"] + [_fail_count(c, inp, pol, obs, s, m) for m in FAILURE_MODES]) + " |"

    for s in inp.sigmas:
        for pol in POLICY_ORDER:
            for obs in OBS_MODES:
                cd = inp.cond(pol, obs, s)
                if cd is not None:
                    k_ok = sum(1 for e in inp.eps(pol, obs, s) if e["success"])
                    rows.append(row(f"{POLICY_LABEL[pol]}, {OBS_WORD[obs]}", s, cd, pol, obs, k_ok))
        e = inp.expert(s)
        if e is not None and e.get("failure_modes") is not None and e.get("n_episodes") is not None:
            k_ok = e.get("n_success", sum(1 for r in inp.eps("expert", None, s) if r["success"]))
            rows.append(row(POLICY_LABEL["expert"], s, e, "expert", None, k_ok))
            expert_n.add(e["n_episodes"])
    L = ["### Failure modes and search paths\n"]
    if rows:
        out_of = f"out of {x['n_cond_txt']} for each policy condition"
        if len(expert_n) == 1:
            n = expert_n.pop()
            out_of += " and " + c.add("expert episodes per noise level", n, f"{n}", S, "expert.n_episodes") + " for the scripted expert"
        L.append(f"Every failed episode gets exactly one label (definitions below). Counts are episodes, {out_of}.\n")
        L.append("| Condition | σ | " + " | ".join(FAILURE_LABEL[m][0].upper() + FAILURE_LABEL[m][1:] for m in FAILURE_MODES) + " |")
        L.append("|---|---|" + "---|" * len(FAILURE_MODES))
        L.extend(rows)
        L.append("")
    for pol, obs in collapsed_arms(inp):
        L.append(f"The {POLICY_LABEL[pol]} rows {'without' if obs == 'notouch' else 'with'} touch describe networks that failed to "
                 f"train (see {key_finding_link(inp, pol)}), not the effect of {'removing' if obs == 'notouch' else 'adding'} touch.\n")
    L.extend(failure_label_definitions(c, x))
    L.append("![Failure modes](media/failure_modes.png)\n")
    if have_search_paths:
        L.append("![Search paths](media/search_paths.png)\n")
        L.append("The path figure shows the first evaluation seeds in order for training seed 0. They were not selected by outcome.\n")
    else:
        L.append("The search-path figure needs replays of the trained runs, whose checkpoints are not published, so it is left out "
                 "of this build.\n")
    return L


def video_subsection(inp: Inputs, c: Claims, x: dict, demo_meta: dict | None) -> list[str]:
    if not demo_meta:
        return []
    if not demo_meta.get("panels"):
        return ["### Video\n",
                "[media/demo.mp4](media/demo.mp4) and [media/demo.gif](media/demo.gif) are a matplotlib animation of recorded traces, "
                "not rendered simulator frames.\n"]
    panels = demo_meta["panels"]
    es, sg = demo_meta["eval_seed"], demo_meta["sigma_mm"]
    desc = [f"`{p['run']}`: {_demo_outcome(inp, c, p, x['hz_value'], short=False)}" for p in panels]
    all_match = all(p.get("matches_eval_record") for p in panels)
    return ["### Video\n",
            "[media/demo.gif](media/demo.gif) ([mp4](media/demo.mp4)) shows MuJoCo renders of "
            + c.add("demo video panels", len(panels), f"{len(panels)}", "media/demo_meta.json", "number of panels")
            + " trained policies on the same evaluation episode (evaluation seed "
            + c.add("demo video evaluation seed", es, f"{es}", "media/demo_meta.json", "eval_seed")
            + f", σ = {fmt_sigma(sg)} mm), side by side: " + "; ".join(desc) + ". The runs and the episode rule (the first "
            "evaluation seed at the primary noise level, training seed 0) were chosen after the evaluation; they replace the rule "
            "written before the results in `analysis/video.py` (an expert episode, then the best run's first success and first "
            "failure). "
            + ("Each replay gives the same outcome and step count as the run's evaluation record." if all_match
               else "At least one replay differs from its evaluation record (see `media/demo_meta.json`).") + "\n"]


def results_section(inp: Inputs, c: Claims, x: dict, demo_meta: dict | None, have_search_paths: bool) -> list[str]:
    return (["## Results\n", "![Success by condition](media/success_by_condition.png)\n"]
            + success_subsection(inp, c, x) + paired_subsection(inp, c, x) + time_force_subsection(inp, c, x)
            + failure_subsection(inp, c, x, have_search_paths) + video_subsection(inp, c, x, demo_meta))


# ---- what the result says about touch (Diffusion Policy; printed only when its comparison reads) ----

def noise_gap_bullet(inp: Inputs, c: Claims, x: dict, pol: str) -> str:
    sig = sorted(inp.sigmas)
    if len(sig) != 2:
        return ""
    lo, hi = sig
    a, b = inp.comparison(pol, lo), inp.comparison(pol, hi)
    if a is None or b is None:
        return ""
    S = inp.summary_src
    da = c.add(f"touch minus no touch, success: {_tag(pol, None, lo)}", a["touch_minus_notouch"], pp(a["touch_minus_notouch"]), S,
               "touch_minus_notouch")
    db = c.add(f"touch minus no touch, success: {_tag(pol, None, hi)}", b["touch_minus_notouch"], pp(b["touch_minus_notouch"]), S,
               "touch_minus_notouch")
    head = "- *Whether the benefit grows with noise.* "
    if abs(b["touch_minus_notouch"] - a["touch_minus_notouch"]) < 1e-12:
        return head + f"The gap is the same at both noise levels ({db})."
    word = "larger" if b["touch_minus_notouch"] > a["touch_minus_notouch"] else "smaller"
    (la, ha), (lb, hb) = a["paired_bootstrap_ci95"], b["paired_bootstrap_ci95"]
    shared = bool(x["est"]["scaled"])
    txt = head + f"The gap is {word} at σ = {_sig(x, hi)} ({db} against {da})"
    if la <= hb and lb <= ha:
        return txt + (", but the two intervals overlap, the scenes are shared, and no interaction test was run." if shared
                      else ", but the two intervals overlap and no interaction test was run.")
    return txt + (" and the two intervals do not overlap, but the scenes are shared and no interaction test was run." if shared
                  else " and the two intervals do not overlap, but no interaction test was run.")


def touch_evidence_section(inp: Inputs, c: Claims, x: dict, interpretation: str = "") -> list[str]:
    pol = "diffusion"
    P, S, D = POLICY_LABEL[pol], inp.summary_src, inp.diagnostics_src
    prim = PRIMARY_SIGMA_MM
    xp, a, b = inp.comparison(pol, prim), inp.cond(pol, "touch", prim), inp.cond(pol, "notouch", prim)
    if pol in _collapsed_policies(inp) or xp is None or a is None or b is None or cmp_verdict(inp, xp) != "supported":
        if not inp.synthetic and val_loss_check_item(inp, Claims())[0]:
            # The validation-loss check fixed before any training run (review/AUDIT.md, condition (c)) is written only in
            # this section, so a build of real results that leaves the section out must not drop the check silently.
            # (A scratch Claims keeps the unwritten item's numbers out of the claims table.)
            _problem(inp, "the validation-loss check (review/AUDIT.md, condition (c)) is written only in 'What the result says "
                          "about touch', which this result leaves out; the README needs it in another section")
        return [interpretation.strip() + "\n"] if interpretation.strip() else []
    others = [p for p in _collapsed_policies(inp) if p != pol]
    L = ["## What the result says about touch\n"]   # the opening paragraph is inserted at the end, once the check is known
    med = x["est"]["medians"]
    errs = next((v for s, v in (x["est"].get("per") or {}).items() if same_sigma(s, prim)), None)
    thr = 1000.0 * x["clearance_m"] * float(np.sqrt(2.0))   # beyond this distance one axis is off by more than the clearance
    n_far = sum(1 for v in (errs or {}).values() if v > thr)
    if med and errs and x["n_eval"] and len(errs) == int(str(x["n_eval"]).replace(",", "")) and 2 * n_far >= len(errs):
        E = rel(inp.results_dir / "eval")
        thr_txt = c.add("estimate error above which the peg cannot fit at the estimate (clearance × √2)", thr, f"{thr:.2f} mm",
                        x["k_src"], "1000 × CLEARANCE_M × sqrt(2)", kind="spec")
        far_txt = c.add(f"evaluation scenes with an estimate error above {thr:.2f} mm, σ = {fmt_sigma(prim)} mm", n_far, f"{n_far}",
                        f"{E}/*_sigma{fmt_sigma(prim)}.jsonl",
                        "count of evaluation seeds with estimate_error_mm above 1000 × CLEARANCE_M × sqrt(2)")
        L.append("**The task forces a search in contact.** The hole estimate is off by a median of "
                 + _and([f"{shown} at σ = {_sig(x, s)}" for s, (_, shown) in sorted(med.items())])
                 + f", while the peg fits only if it is within {x['clearance']} of the hole centre on each axis. So in at least "
                 f"{far_txt} of the {x['n_eval']} scenes at σ = {x['primary']} (estimate error above {thr_txt}), a policy that goes "
                 "straight down at the estimate lands on the fixture top beside the opening and must find the opening by moving in "
                 "contact.\n")
    runs = (inp.diagnostics or {}).get("runs", [])
    items = []
    dt = [d["dx_change_sum_mm"] for d in runs if d["policy"] == pol and d["obs"] == "touch"]
    dn = [d["dx_change_sum_mm"] for d in runs if d["policy"] == pol and d["obs"] == "notouch"]
    use_both = bool(dt and dn) and min(dt + dn) > 0
    if use_both:
        shift = runs[0]["hole_x_shift_mm"]
        items.append(f"- *Both arms use the estimate.* In the offline test, a "
                     f"{c.add('hole-estimate shift in the offline diagnostic', shift, f'+{shift:g} mm', D, 'hole_x_shift_mm')} shift of "
                     "the hole estimate changes the commanded x motion by "
                     f"{_rng(c, dt, f'dx response to the hole shift: {P}, touch', D, 'dx_change_sum_mm', _mm3)} with touch and by "
                     f"{_rng(c, dn, f'dx response to the hole shift: {P}, no touch', D, 'dx_change_sum_mm', _mm3)} without.")
    conds = [inp.cond(pol, o, s) for o in OBS_MODES for s in inp.sigmas]
    if all(cd is not None for cd in conds) and all(int(cd["failure_modes"].get("no_contact", 0)) == 0 for cd in conds):
        zero = c.add(f"episodes labelled no contact: {P}, every condition", 0, "0", S,
                     "failure_modes.no_contact summed over the touch and no-touch conditions at every σ")
        where = ("at either noise level" if len(inp.sigmas) == 2 else
                 "at any noise level" if len(inp.sigmas) > 2 else f"at σ = {_sig(x, inp.sigmas[0])}")
        items.append(f"- *Both arms reach the surface.* No {P} episode, with or without touch, {where}, failed for lack of contact "
                     f"({zero} *no contact* labels).")

    def stuck(o: str, s) -> int:
        return int(((inp.cond(pol, o, s) or {}).get("failure_modes") or {}).get("stuck_on_surface", 0))

    search_fails = (all(cd is not None and (_dominant_failure(cd) or ("",))[0] == "stuck_on_surface" for cd in conds)
                    and all(stuck("notouch", s) > stuck("touch", s) for s in inp.sigmas))
    if search_fails:
        parts = []
        for i, s in enumerate(_primary_first(inp.sigmas)):
            kb = _fail_count(c, inp, pol, "notouch", s, "stuck_on_surface")
            ka = _fail_count(c, inp, pol, "touch", s, "stuck_on_surface")
            parts.append(f"{kb} of {_n_eps(c, inp, pol, 'notouch', s)} episodes without touch against {ka} with touch" if i == 0
                         else f"{kb} against {ka} at σ = {_sig(x, s)}")
        items.append("- *Without touch, the search fails more often.* The most common failure is *stuck on surface* (in contact for "
                     "most of the episode and not inserted): " + ", and ".join(parts) + ".")

    def r2(o: str, i: int) -> list[float]:
        return [d["r2_per_axis"][i] for d in runs if d["policy"] == pol and d["obs"] == o]

    tx, ty, nx, ny = r2("touch", 0), r2("touch", 1), r2("notouch", 0), r2("notouch", 1)
    if tx and ty and nx and ny and min(tx) > max(nx) and min(ty) > max(ny):
        items.append(f"- *With touch, the policy predicts the expert's lateral actions better.* On the held-out demonstrations, {P} "
                     "with touch predicts the expert's x and y actions with R² "
                     f"{_rng(c, tx, f'offline R² of x actions: {P}, touch', D, 'r2_per_axis[0]')} and "
                     f"{_rng(c, ty, f'offline R² of y actions: {P}, touch', D, 'r2_per_axis[1]')}, against "
                     f"{_rng(c, nx, f'offline R² of x actions: {P}, no touch', D, 'r2_per_axis[0]')} and "
                     f"{_rng(c, ny, f'offline R² of y actions: {P}, no touch', D, 'r2_per_axis[1]')} without touch.")
    fa, fb = a.get("mean_peak_force_n"), b.get("mean_peak_force_n")
    sa, sb = a.get("mean_sustained_peak_force_n"), b.get("mean_sustained_peak_force_n")
    presses = None not in (fa, fb, sa, sb) and fb > fa and sb > sa
    if presses:
        ta, tb = _tag(pol, "touch", prim), _tag(pol, "notouch", prim)
        txt = (f"- *Without touch, forces are higher.* Mean peak wrist force is "
               f"{c.add(f'mean peak wrist force: {tb}', fb, newtons(fb), S, 'mean_peak_force_n')} against "
               f"{c.add(f'mean peak wrist force: {ta}', fa, newtons(fa), S, 'mean_peak_force_n')} with touch (sustained: "
               f"{c.add(f'mean sustained peak wrist force: {tb}', sb, newtons(sb), S, 'mean_sustained_peak_force_n')} against "
               f"{c.add(f'mean sustained peak wrist force: {ta}', sa, newtons(sa), S, 'mean_sustained_peak_force_n')})")
        ra, rb = a.get("taxel_saturation_episode_rate"), b.get("taxel_saturation_episode_rate")
        if ra is not None and rb is not None and rb > ra:
            txt += (", and a taxel reached its clipping limit in "
                    f"{c.add(f'episodes with a taxel at its clipping limit: {tb}', rb, pct(rb), S, 'taxel_saturation_episode_rate')} of "
                    "episodes against "
                    f"{c.add(f'episodes with a taxel at its clipping limit: {ta}', ra, pct(ra), S, 'taxel_saturation_episode_rate')} with "
                    "touch (the taxels are simulated in every episode, even when the policy does not see them)")
        items.append(txt + ". Failed episodes run longer, which by itself raises peaks.")
    if xp.get("touch_only_success") is not None and xp.get("notouch_only_success") is not None and xp.get("n_pairs") is not None \
            and int(xp["notouch_only_success"]) > 0:
        items.append(f"- *Touch did not help in every episode.* Of the {_n_pairs(c, inp, xp)} episode pairs, only the touch policy "
                     f"succeeded in {_disc(c, inp, xp, 'touch')} and only the no-touch policy in {_disc(c, inp, xp, 'notouch')}.")
    t_a, t_b = a.get("median_time_s_success"), b.get("median_time_s_success")
    if t_a is not None and t_b is not None and t_a < t_b:
        ta_tag, tb_tag = _tag(pol, "touch", prim), _tag(pol, "notouch", prim)
        fa_t = c.add(f"median time of successful episodes: {ta_tag}", t_a, secs(t_a), S, "median_time_s_success")
        fb_t = c.add(f"median time of successful episodes: {tb_tag}", t_b, secs(t_b), S, "median_time_s_success")
        items.append(f"- *Successes were faster with touch* (median {fa_t} against {fb_t}), but these medians are over different "
                     "sets of episodes.")
    e = inp.expert(prim)
    if e is not None and a["success_rate"] < e["success_rate"]:
        more = [f"{_rate(c, inp, pol, 'touch', s)} against {_expert_rate(c, inp, s)} at σ = {_sig(x, s)}"
                for s in inp.sigmas if not same_sigma(s, prim) and inp.cond(pol, "touch", s) is not None
                and inp.expert(s) is not None and inp.cond(pol, "touch", s)["success_rate"] < inp.expert(s)["success_rate"]]
        items.append(f"- *Touch did not reach the expert:* {_rate(c, inp, pol, 'touch', prim)} against the expert's "
                     f"{_expert_rate(c, inp, prim)} on the same scenes" + (" (" + "; ".join(more) + ")" if more else "") + ".")
    L.extend(_block("What the measurements show", items))
    params = (inp.raw_summary or {}).get("expert_params") or {}
    acts = ["it detects contact from the wrist force"] if x["expert"]["cue_off"] else []
    if params.get("search_force_target_n") is not None:
        ft = params["search_force_target_n"]
        acts.append("regulates its downward push to about " + c.add("expert search force target", ft, f"{float(ft):g} N",
                                                                    inp.raw_summary_src, "expert_params.search_force_target_n"))
    if params.get("touch_bias_enabled"):
        acts.append("steers its spiral away from the centre of pressure computed from the wrist force/torque")
    reading = "**Reading.** "
    if acts:
        if not acts[0].startswith("it "):
            acts[0] = "it " + acts[0]
        listed = acts[0] if len(acts) == 1 else ", ".join(acts[:-1]) + (", and " if len(acts) > 2 else " and ") + acts[-1]
        reading += "The expert searches with force feedback: " + listed + ". "
    reading += ("A policy with touch inputs receives the signals these decisions depend on; a policy without them sees the same "
                "motions in the demonstrations but not the signals that triggered them.")
    if use_both and _overlap(dt, dn) and presses and search_fails:
        reading += (" The measurements above fit this: both arms move toward the estimate alike, and the no-touch arm then shows "
                    "higher peak forces and finds the opening less often.")
    given = (f"giving {P} the wrist force/torque its expert acted on, together with the fingertip taxels,"
             if x["expert"]["cue_off"] else
             f"giving {P} the contact signals its expert acted on (fingertip taxels and wrist force/torque)")
    reading += (f" The result therefore supports a narrow statement: in this task, {given} raised its success under the same "
                "imprecise position estimates. That it does so by reproducing the expert's force-guided search is the most direct "
                "reading, but no experiment here isolates it.\n")
    L.append(reading)
    cannot = []
    if x["expert"]["cue_off"]:
        cannot.append("- *Whether the fingertip taxels matter.* The touch arm receives taxels and wrist force/torque together, and the "
                      "expert acts only on the wrist force/torque (it reads the taxels only for a lost-peg stop"
                      + (" that never fired in the demonstrations" if x["expert"]["lost_peg_fired"] is False else "")
                      + "). The gain may come from the wrist sensor alone. Taxel-only and wrist-only arms would answer this; neither "
                      "was run.")
    cannot.append("- *Whether touch is needed for the task.* The no-touch policies imitate an expert whose actions depend on signals "
                  "they cannot observe, so the gap may partly measure the cost of imitating that expert without its inputs. An expert "
                  "that searches without force feedback, more demonstrations or larger models might narrow the gap; none was tried.")
    gap = noise_gap_bullet(inp, c, x, pol)
    if gap:
        cannot.append(gap)
    check, checked = val_loss_check_item(inp, c)
    if check:
        cannot.append(check)
    cannot.append("- *Anything about real sensors.* The simulated taxels report noise-free normal force only. Real tactile sensors are "
                  "noisy, and many also measure shear or produce images; real contact also differs from MuJoCo contact.")
    L.extend(_block("What it cannot say", cannot))
    if interpretation.strip():
        L.append(interpretation.strip() + "\n")
    also = [POLICY_LABEL[p] for p in others if p in checked] if check else []
    L.insert(1, f"This section reads only the {P} comparison"
             + (f", because the {_and([POLICY_LABEL[p] for p in others])} comparison is confounded by its training failure"
                if others else "")
             + (". The one exception is the validation-loss check under *What it cannot say*, which was fixed for every run "
                f"and so also reports {_and(also)}" if also else "")
             + f". Values are at σ = {x['primary']} unless stated. Apart from success, nothing here was tested statistically.\n")
    return L


# ---- limitations, deviations, compute, reproduction --------------------------------------------

def dropped_peg_words(inp: Inputs, c: Claims) -> str:
    recs = inp.episodes + inp.expert_episodes
    if not recs:
        return ""
    if any("peg_dropped" not in e for e in recs):
        if not inp.synthetic:
            _problem(inp, f"some records in {inp.eval_src} lack peg_dropped")
        return ""
    E = inp.eval_src
    n = len(recs)
    if inp.summary.get("n_records") is not None and inp.summary["n_records"] != n:
        _problem(inp, f"{inp.summary_src}: n_records = {inp.summary['n_records']} but {E} holds {n} records")
    n_txt = c.add("evaluation records, policies and expert", n, f"{n:,}", E, "number of records")
    k = sum(1 for e in recs if e["peg_dropped"])
    k_txt = c.add("evaluation episodes with a dropped peg", k, f"{k}", E, "count of peg_dropped = true")
    if k == 0:
        return f"No evaluation episode recorded a dropped peg ({k_txt} of {n_txt})."
    return f"{k_txt} of {n_txt} evaluation episodes recorded a dropped peg (`peg_dropped`)."


def limitations_section(inp: Inputs, c: Claims, x: dict) -> list[str]:
    S, T = inp.summary_src, inp.train_src
    ef = x["expert"]
    items = ["- **Simulation only.** Nothing here was run on a real robot."]
    scripted = "- **Scripted expert.** The demonstrations come from a hand-written controller, not from human teleoperation."
    if ef["cue_off"]:
        scripted += (" The result is about imitating this controller, whose contact and search decisions use the wrist force/torque "
                     "that the no-touch policies cannot see.")
    items.append(scripted)
    items.append(f"- **Touch is simulated.** \"Touch\" means {x['taxels']} simulated normal-force taxels plus a {x['ft_axes']} wrist "
                 "force/torque sensor. It is not a vision-based tactile sensor and gives no tactile images.")
    items.append("- **Noise-free sensors.** The simulated taxels and the wrist force/torque sensor have no sensor noise. The only "
                 "injected observation noise is in the hole-position estimate.")
    sep = ("- **Taxels and wrist force/torque are not separated.** No arm has only one of them, so the gain cannot be attributed to "
           "either.")
    if ef["cue_off"] and ef["lost_peg_fired"] is False:
        sep += (" The expert never acted on the taxels in the demonstrations (see the scripted-expert item under "
                "[Deviations from plan](#deviations-from-plan)).")
    items.append(sep)
    for pol, obs in collapsed_arms(inp):
        items.append(f"- **{_arm_words(pol, obs)} did not train.** Its runs were reported as they are, with no retraining or tuning "
                     f"after the evaluation, so the {POLICY_LABEL[pol]} comparison does not measure the value of touch.")
    items.append(f"- **Few training seeds.** Each arm has {x['n_seeds_txt']} training seeds, so the intervals above do not cover "
                 "variation between training runs. The per-seed condition of the reading rule is the only guard against a lucky or "
                 "unlucky seed.")
    med = sorted(x["est"]["medians"])
    if x["est"]["scaled"] and len(med) > 1:
        hi = [_sig(x, s) for s in med[1:]]
        items.append(f"- **The {'two noise levels' if len(med) == 2 else 'noise levels'} share their test scenes.** σ = {_and(hi)} "
                     f"{'reuses' if len(hi) == 1 else 'reuse'} the σ = {_sig(x, med[0])} scenes with the estimate error scaled up, so "
                     f"the {'two levels' if len(med) == 2 else 'levels'} are not independent samples of scenes.")
    ts, ct = train_settings(inp), contract_sizes()
    smaller = (ts.get("act", {}).get("dim_model") not in (None, ct.get("act", {}).get("dim_model"))
               and str(ts.get("diffusion", {}).get("down_dims", "")).replace(" ", "")
               != str(ct.get("diffusion", {}).get("down_dims", "")).replace(" ", ""))
    nis, cnis = ts.get("diffusion", {}).get("num_inference_steps"), ct.get("diffusion", {}).get("num_inference_steps")
    if smaller and nis is not None and cnis is not None and str(nis) != str(cnis):
        items.append("- **Smaller models, no weight averaging, fewer diffusion steps.** Both policies are smaller than planned, "
                     "Diffusion Policy keeps no exponential moving average of its weights, and it samples with "
                     + c.add("Diffusion Policy inference steps", int(nis), f"{nis}", T, "policy_cli_args --policy.num_inference_steps")
                     + " DDIM steps instead of the planned "
                     + c.add("planned Diffusion Policy inference steps", int(cnis), f"{cnis}", "docs/PROTOCOL.md §6", "protocol text",
                             kind="spec")
                     + ". Each choice is the same for touch and no touch; whether it changes the gap was not tested.")
    nas = {p: ts.get(p, {}).get("n_action_steps") for p in POLICIES}
    if all(v is not None for v in nas.values()):
        steps = {p: c.add(f"{POLICY_LABEL[p]} actions executed per predicted chunk", int(v), f"{v}", T,
                          "policy_cli_args --policy.n_action_steps") for p, v in nas.items()}
        items.append(f"- **Action chunks run open loop.** ACT executes {steps['act']} predicted actions and Diffusion Policy "
                     f"{steps['diffusion']} before predicting again, so touch can change the plan only once per chunk. A policy that "
                     "replans at every step may use touch differently.")
    if _grip_adopted(inp) is False:
        spikes = ("- **Grasp contact spikes.** Simulator contact spikes that last one control step remain (a time-boxed fix missed "
                  "its bar; see Deviations).")
        sat = []
        for pol in POLICIES:
            r = (inp.cond(pol, "touch", PRIMARY_SIGMA_MM) or {}).get("taxel_saturation_episode_rate")
            if r is not None:
                sat.append(c.add(f"episodes with a taxel at its clipping limit: {_tag(pol, 'touch', PRIMARY_SIGMA_MM)}", r, pct(r), S,
                                 "taxel_saturation_episode_rate") + f" ({POLICY_LABEL[pol]})")
        if len(sat) == len(POLICIES):
            spikes += f" At σ = {x['primary']} a taxel reached its clipping limit in {_and(sat)} of the touch policies' episodes"
            fr = pick(inp.manifest, "sensor_saturation.groups.taxels.frames_at_limit")
            if fr is not None:
                spikes += (", while the demonstrations contain "
                           + c.add("demonstration frames with a taxel at its clipping limit", fr, f"{fr}", inp.manifest_src,
                                   "sensor_saturation.groups.taxels.frames_at_limit")
                           + (" frame" if fr == 1 else " frames") + " at that limit")
            spikes += "."
        drop = dropped_peg_words(inp, c)
        items.append(spikes + (" " + drop if drop else ""))
    items.append(f"- **Force limiter.** For the expert and every policy, the controller stops further descent while the wrist force "
                 f"is above {x['f_ctl']} but does not lift the end-effector, so peak forces and force violations are partly set by "
                 "the controller.")
    items.append("- **One task, one peg, one expert.** The finger pads were shaped to fit this peg, and the hole has sharp edges with "
                 "no chamfer. Other shapes, clearances, sensors or experts were not tested.")
    return ["## Limitations and scope\n"] + _items(items)


def deviations_section(auto_deviations: list[str], public_deviations: str, demo_rendered: bool = False) -> list[str]:
    L = ["## Deviations from plan\n",
         "Every change to the plan in `docs/PROTOCOL.md`, and every choice a reader should know about, is listed below. Each applies "
         "in the same way to the touch and no-touch runs of a policy, and none of the changes to training or evaluation was chosen "
         "from evaluation results. Apart from descriptive summaries of the evaluation, training and dataset records, the offline "
         "diagnostics (with their "
         "collapse thresholds) are the only analysis added after the results"
         + ("; the demo video's runs and episode were also chosen after them (see [Video](#video))" if demo_rendered else "")
         + ". The items that matter most for reading the results are the "
         "clean action labels, the smaller models, the missing weight averaging in Diffusion Policy, the grasp contact spikes and "
         "the shared test scenes of the two noise levels.\n"]
    items = [f"- {d}" for d in auto_deviations] + ([public_deviations.strip()] if public_deviations.strip() else [])
    if not items:
        return L + ["None recorded.\n"]
    return L + ["<details>\n<summary>Every deviation, with its source</summary>\n"] + items + ["", "</details>\n"]


def compute_summary(inp: Inputs, c: Claims, compute_lines: list[str] | None) -> list[str]:
    """The visible summary of "Compute"; the tables of `compute_section` follow in a collapsed block."""
    if not compute_lines:
        return []
    T = inp.train_src
    gpu = _gpu_runs(inp)
    parts = []
    if inp.train:
        n = c.add("training runs", len(inp.train), f"{len(inp.train)}", T, "number of files")
        if len(gpu) == len(inp.train):
            gpus = ", ".join(f"`{g}`" for g in sorted({str(t.get("gpu_name")) for t in gpu}))
            single = all(t.get("n_resumes") == 0 and len(t.get("sessions") or []) == 1 for t in inp.train)
            hashes = pick(inp.colab_import, "all_hashes_ok", "hashes_ok", default=None) is True
            parts.append(f"All {n} training runs used Colab GPUs ({gpus})" + (", each in one uninterrupted session" if single else "")
                         + (", and were imported with hash checks." if hashes else "."))
        else:
            parts.append(f"The {n} training runs ran {device_words(inp.train)}.")
    clauses = []
    raw = inp.raw_summary or {}
    if raw.get("n") is not None and raw.get("wall_time_s") is not None and raw.get("workers") is not None:
        R = inp.raw_summary_src
        n_demo, wall, workers = raw["n"], float(raw["wall_time_s"]), raw["workers"]
        clauses.append(f"the {c.add('demonstration episodes generated in the timed run', n_demo, f'{n_demo}', R, 'n')} demonstrations "
                       f"took {c.add('demonstration generation wall time', wall, f'{wall:.0f} s', R, 'wall_time_s')} with "
                       f"{c.add('demonstration generation worker processes', workers, f'{workers}', R, 'workers')} worker processes")
    tm = inp.timing
    if tm and tm.get("wall_s") is not None and tm.get("workers") is not None:
        TS = inp.timing_src
        eps, wall, workers = tm["episodes"], float(tm["wall_s"]), tm["workers"]
        clauses.append(f"the evaluation of all "
                       f"{c.add('evaluation episodes in the timed run, policies and expert', eps, f'{eps:,}', TS, 'episodes of the entry that wrote every record file')}"
                       f" episodes, policies and expert, took {c.add('evaluation wall time', wall, f'{wall:.0f} s', TS, 'wall_s')} with "
                       f"{c.add('evaluation worker processes', workers, f'{workers}', TS, 'workers')} worker processes")
    parts.append("Everything else ran on a laptop CPU, in Linux under WSL2" + (": " + ", and ".join(clauses) if clauses else "") + ".")
    rest = list(compute_lines[1:])
    if rest and not rest[-1].endswith("\n"):
        rest.append("")
    return ([compute_lines[0], " ".join(parts) + "\n", "<details>\n<summary>Hardware, software versions and every training run</summary>\n"]
            + rest + ["</details>\n"])


def published_hashes(inp: Inputs, c: Claims) -> tuple[str, str, str] | None:
    """The simulator hash and the scripted-expert hash every record was made with (code spans in the README)."""
    fps = inp.summary.get("env_fingerprints") or []
    if len(fps) != 1:
        if len(fps) > 1:
            _problem(inp, f"{inp.summary_src}: more than one env_fingerprint ({fps})")
        return None
    recs = inp.episodes + inp.expert_episodes
    if any(e.get("env_fingerprint") not in (None, fps[0]) for e in recs):
        _problem(inp, f"{inp.eval_src}: a record's env_fingerprint differs from {inp.summary_src} env_fingerprints")
    ex = [e for e in inp.expert_episodes if same_sigma(e["sigma_mm"], PRIMARY_SIGMA_MM)]
    pf = {e.get("policy_fingerprint") for e in ex}
    if len(pf) != 1 or None in pf:
        return None
    f = ex[0].get("_file", inp.eval_src)
    return (c.add("simulator and controller hash (env_fingerprint)", fps[0], fps[0], inp.summary_src, "env_fingerprints"),
            c.add("scripted expert hash (policy_fingerprint)", next(iter(pf)), next(iter(pf)), f, "policy_fingerprint of every record"),
            f)


def reproduce_section(inp: Inputs, c: Claims, x: dict) -> list[str]:
    gen = pick(inp.manifest, "counts.generated", "generated", "n_generated", "episodes_generated")
    steps_cmd = {pol: sorted({t["steps"] for t in inp.train if t.get("policy") == pol}) for pol in POLICIES}
    s_act = steps_cmd["act"][0] if len(steps_cmd["act"]) == 1 else "<steps>"
    s_dp = steps_cmd["diffusion"][0] if len(steps_cmd["diffusion"]) == 1 else "<steps>"
    demos = f"make demos N_DEMOS={gen}" if gen is not None else "make demos"
    L = ["## How to reproduce\n", "### Install\n",
         "Linux; the Python version is noted in `requirements.txt`. The Franka model comes from MuJoCo Menagerie at the commit used "
         "here; it is not stored in this repository:\n",
         "```\n"
         "python3.12 -m venv .venv && source .venv/bin/activate\n"
         "pip install -r requirements.txt      # exact environment: pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt\n"
         "git clone https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie\n"
         "git -C third_party/mujoco_menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26\n"
         "make test\n"
         "```\n",
         "`make test` runs the fast tests. Tests that need files this repository does not contain (raw episodes, datasets, "
         "checkpoints) are skipped, and one test in `tests/test_grasp_spike.py` is an expected failure that documents the disclosed "
         "grasp spikes.\n",
         "### Check the published numbers\n",
         "This needs no checkpoint:\n"]
    hashes = published_hashes(inp, c)
    cmds = ["python -m eval.recompute_check --require_full --no_checkpoints"]
    if hashes:
        cmds.append("python -c \"from eval.run_all import env_fingerprint, policy_fingerprint; "
                    "print(env_fingerprint(False), policy_fingerprint({'impl': 'scripted_expert'}))\"")
    cmds += ["mkdir -p runs/_scratch/rebuild/media && cp media/demo_meta.json runs/_scratch/rebuild/media/",
             "python -m analysis.make_report --strict --skip_rollouts --video keep --out_dir runs/_scratch/rebuild",
             "diff README.md runs/_scratch/rebuild/README.md"]
    L.append("```\n" + "\n".join(cmds) + "\n```\n")
    notes = ["- The first command recomputes `results/summary.json` from the per-episode records with its own implementation, checks "
             "every record and the pairing of episodes across runs, and asserts the complete protocol. With checkpoints present, "
             "leave out `--no_checkpoints` to also check that each record came from the checkpoint on disk."]
    if hashes:
        notes.append("- The second prints the hashes of the current simulator and controller sources and of the scripted expert. "
                     f"They should equal `env_fingerprint` and `policy_fingerprint` in `{hashes[2]}`: `{hashes[0]}` and `{hashes[1]}`.")
    notes.append("- The last three rebuild this README, `docs/REPORT.md` and the figures from `results/` and `data/` into a scratch "
                 "folder. `--strict` stops with an error if a number in the README is missing from the claims table or if "
                 "`results/summary.json` disagrees with the per-episode records. On a fresh clone the rebuilt README differs from this "
                 "one only where the search-path figure would be, because its replays need the checkpoints, and, on another machine, "
                 "in the platform named under Compute.")
    L.extend(_items(notes))
    L.append("### Run the study again\n")
    L.append("The trained checkpoints are not published, so evaluation, diagnostics, video and report need the training step first. "
             "Training skips a run whose metrics file exists, and evaluation refuses records made with other checkpoints, so move the "
             "published results away before starting:\n")
    L.append("```\n"
             "mkdir published && mv results/train results/eval results/summary.json published/\n"
             "make test\n"
             f"{demos}\n"
             "make datasets\n"
             f"make train S_ACT={s_act} S_DP={s_dp}\n"
             "make eval      # python -m eval.run_all, then python -m eval.recompute_check\n"
             "python -m eval.offline_diagnostics     # results/diagnostics/offline_diagnostics.json (CPU)\n"
             "MUJOCO_GL=egl python -m analysis.demo_video   # media/demo.gif and media/demo.mp4 (offscreen render, CPU)\n"
             "make report    # python -m analysis.make_report --strict --video keep: figures, this README and docs/REPORT.md\n"
             "```\n")
    gpu = _gpu_runs(inp)
    after = ("The reported training runs were made on Colab GPUs instead (see Compute and the steps below), because CPU training at "
             "this budget was too slow on the study's laptop. `make train` is the CPU fallback with the same step counts, batch size, "
             "model sizes and seeds. It reads the data through LeRobot's own loader rather than the in-memory copy (this changes "
             "speed only; see Deviations). " if gpu else "")
    L.append(after + "A rerun trains new networks, on other hardware and possibly another PyTorch build, so its numbers will not "
             "match the published ones exactly. `make demos` and `make datasets` rewrite `data/raw/summary.json` and "
             "`data/manifest.json`; the dataset folder hashes change with every build, because `meta/split.json` records the build "
             "time and LeRobot writes the keys of `meta/stats.json` in a varying order.\n")
    if gpu:
        gpus = ", ".join(f"`{g}`" for g in sorted({str(t.get("gpu_name")) for t in gpu}))
        out = "/content/drive/MyDrive/tactile-il/out"
        L += ["<details>\n<summary>Train on Colab GPUs, as the reported runs did</summary>\n",
              "Build the data and the training bundle locally (step-by-step notes: [colab/README.md](colab/README.md)):\n",
              "```\n"
              "mkdir published && mv results/train results/eval results/summary.json published/\n"
              f"{demos}\n"
              "make datasets\n"
              "make colab-bundle      # dist/colab_bundle.tar.gz and dist/colab_bundle.sha256\n"
              "```\n",
              "Upload both files to a Google Drive folder `MyDrive/tactile-il/`, open a Colab notebook on a GPU runtime (the reported "
              f"runs used {gpus}), mount Drive in a Python cell (`from google.colab import drive; drive.mount('/content/drive')`), "
              "then set up the runtime in a `%%bash` cell:\n",
              "```\n"
              "(cd /content/drive/MyDrive/tactile-il && sha256sum -c colab_bundle.sha256)\n"
              "mkdir -p /content/til && cd /content/til\n"
              "tar xzf /content/drive/MyDrive/tactile-il/colab_bundle.tar.gz\n"
              "python scripts/colab/verify_bundle.py --root .\n"
              f"python scripts/colab/colab_setup.py --out {out} --smoke\n"
              "```\n",
              "Measure the throughput, then start the training queue with the number of runs to train at once that the benchmark "
              "prints (`recommended_concurrency`) as `K`:\n",
              "```\n"
              f"cd /content/til && python scripts/colab/bench.py --out {out}/bench.json\n"
              f"cd /content/til && python scripts/colab/run_queue.py --out {out} --concurrency K --detach\n"
              "```\n",
              "Progress is in `out/queue_status.json`. If the runtime disconnects, mount Drive again, run the set-up cell again and "
              "start the queue again: finished runs are skipped and the others continue from their last checkpoint on Drive, with "
              "the same optimiser, step and random state (each run's `n_resumes` is recorded). When every run has finished, pack "
              "the outputs:\n",
              "```\n"
              f"cd /content/til && python scripts/colab/pack_outputs.py --out {out}\n"
              "```\n",
              "Then download `colab_out.tar.gz` and `colab_out.sha256` from `MyDrive/tactile-il/out/` into a `colab_returns/` folder "
              "at the repository root and continue locally:\n",
              "```\n"
              "make colab-import\n"
              "make eval\n"
              "python -m eval.offline_diagnostics\n"
              "MUJOCO_GL=egl python -m analysis.demo_video\n"
              "make report\n"
              "```\n",
              "`make colab-import` checks the archive hash, every file against the hashes written on Colab, that each touch and "
              "no-touch pair trained with the same steps, batch size, configuration, GPU type and software, and that the dataset "
              "hashes match `data/manifest.json`. It refuses to import if anything differs, and records the checks in "
              "`results/train/colab_import.json`.\n",
              "</details>\n"]
    L += ["<details>\n<summary>Known pitfalls</summary>\n"] + _items([
        "- **Menagerie version.** The Panda model is read from `third_party/mujoco_menagerie/franka_emika_panda/panda.xml`. The "
        "simulator hash in the records (`env_fingerprint`) covers `sim/*.py` and `control/*.py` only, so a different Menagerie commit "
        "would not be detected. Check out the commit given above.",
        "- **Checkpoints are not published.** `make eval`, `python -m eval.offline_diagnostics`, `analysis.demo_video` and "
        "`make report` need trained runs in `runs/`. Without them, use the checks above (the `--skip_rollouts` build there leaves "
        "out the search-path figure). `make report` without them stops with an error, and `make eval` still rewrites "
        "`results/summary.json` and appends to `results/eval/timing.json` before its check fails (`git checkout -- results` "
        "restores both).",
        "- **The published results block a rerun.** `scripts/train_all.sh` skips every run whose `results/train/<run>.json` exists; "
        "`eval.run_all` refuses existing records made with other checkpoints (use `--out_dir` for a separate folder, or "
        "`--replace_mismatched`); `make colab-import` does not overwrite existing files unless `scripts/colab/import_results.py` is "
        "given `--overwrite`.",
        "- **`make train` needs the step counts.** `S_ACT` and `S_DP` default to `0`, which stops with an error.",
        "- **Rendering needs an offscreen OpenGL backend.** Run `analysis.demo_video` with `MUJOCO_GL=egl`; "
        "`python -m analysis.check_render` tests rendering on your machine. `make report` uses `--video keep`: it reuses "
        "`media/demo_meta.json` and does not render.",
        "- **CPU build of PyTorch.** `requirements.txt` pins the CPU build. Training on a local GPU needs a CUDA build of PyTorch "
        "and `python -m policies.train ... --device cuda`; `make train` always uses the CPU; on Colab, "
        "`scripts/colab/colab_setup.py` keeps Colab's own CUDA build and installs `colab/requirements-colab.txt` around it.",
        "- **Rebuilding into another folder.** `--video keep` reads `media/demo_meta.json` inside `--out_dir`, so copy it there first, "
        "as above.",
    ]) + ["</details>\n"]
    return L


def layout_section() -> list[str]:
    return ["## Repository layout\n",
            "| Path | Contents |\n|---|---|\n"
            "| `sim/` | MuJoCo scene built in code on the unmodified Menagerie Panda, the environment (observations, taring, clipping, "
            "success and force metrics), task constants, simulator acceptance tests |\n"
            "| `control/` | Cartesian controller with the downward force limiter, and its acceptance tests |\n"
            "| `expert/` | Scripted expert, rollouts that record the clean and executed actions, demonstration generation |\n"
            "| `data/` | Dataset builder (split, normalisation, leak and replay audits), feature layout, and the committed "
            "`manifest.json` and `raw/summary.json` |\n"
            "| `policies/` | Training launcher around LeRobot, the inference wrapper used in evaluation, ACT and Diffusion Policy "
            "settings, the in-memory data path (`fastdata/`) |\n"
            "| `eval/` | Paired evaluation runner, rollout and scoring, the fixed protocol, failure labels, statistics, the independent "
            "recomputation, the offline diagnostics |\n"
            "| `analysis/` | Report generator, claims table and number audit, figures, demo video, deviations template |\n"
            "| `scripts/` | Parallel CPU training (`train_all.sh`) and the Colab bundle, queue and import tools (`colab/`) |\n"
            "| `colab/` | Colab steps and package list |\n"
            "| `results/` | Every reported number: per-episode records, summary, training metrics, diagnostics, the grasp-fix "
            "decision, proofs |\n"
            "| `media/` | Figures and the demo video |\n"
            "| `docs/` | Study protocol (`PROTOCOL.md`) and the generated claims table (`REPORT.md`) |\n"
            "| `review/` | Design reviews and the final audit of an earlier version of this README (`AUDIT.md`) |\n"
            "| `tests/` | Test suite; `make test` runs the fast tests |\n",
            "Not in the repository: `third_party/` (Menagerie, cloned at setup), the raw episodes `data/raw/*.npz` and the datasets "
            "`data/lerobot/` (rebuilt by `make demos` and `make datasets`), and `runs/` (checkpoints and scratch output).\n"]


def numbers_section() -> list[str]:
    return ["## Where the numbers come from\n",
            "`README.md` and `docs/REPORT.md` are generated by `python -m analysis.make_report` (text in `analysis/report.py`, "
            "deviations template in `analysis/deviations_public.md`) from the files in `results/` and `data/`, the demo metadata in "
            "`media/demo_meta.json`, the task constants in `sim/constants.py` and `eval/protocol.py`, the policy settings in "
            "`policies/` and the protocol in `docs/PROTOCOL.md`. Every number in this README's text and tables, outside code formatting, "
            "is listed with its source file in [docs/REPORT.md](docs/REPORT.md), together with consistency checks between `results/summary.json` and the per-episode records; with `--strict` the build stops if "
            "the README contains a number that is not in that table. `python -m eval.recompute_check` recomputes "
            "`results/summary.json` from `results/eval/*.jsonl` with a separate implementation. The design reviews and the final audit are in "
            "[review/AUDIT.md](review/AUDIT.md).\n"]


def references_section(c: Claims) -> list[str]:
    lines = []
    for key, text, year, source in REFERENCES:
        y = c.add(f"publication year: {key}", year, f"{year}", source, "year of the cited publication; a reference, not a result",
                  kind="reference")
        lines.append("- " + text.format(year=y))
    return ["## References\n"] + _items(lines)


def build_readme(inp: Inputs, c: Claims, k: dict, k_src: str, demo_meta: dict | None,
                 auto_deviations: list[str], public_deviations: str, interpretation: str,
                 have_search_paths: bool, compute_lines: list[str] | None = None) -> str:
    x = _readme_context(inp, c, k, k_src)
    x["demo_rendered"] = bool(_demo_panels(demo_meta))   # runs and episode chosen in analysis/demo_video.py, after the results
    demo_rule_check(inp, demo_meta)
    top = top_section(inp, c, x, demo_meta)
    body = (question_section(inp, x) + how_it_works_section(inp, c) + setup_section(inp, c, x) + method_section(inp, c, x)
            + results_section(inp, c, x, demo_meta, have_search_paths) + key_finding_section(inp, c, demo_meta)
            + touch_evidence_section(inp, c, x, interpretation) + limitations_section(inp, c, x)
            + deviations_section(auto_deviations, public_deviations, x["demo_rendered"]) + compute_summary(inp, c, compute_lines)
            + reproduce_section(inp, c, x) + layout_section() + numbers_section() + references_section(c))
    return "\n".join(top + contents_list(body) + body)


def build_report_md(inp: Inputs, c: Claims, unexplained: list[str], figures: list[tuple[str, str, str]]) -> str:
    L = []
    if inp.synthetic:
        L.append(f"> **{SYNTHETIC_MARK}.** Generated from synthetic development inputs. No number below is a result.\n")
    L.append("# Claims table\n")
    L.append("Each row is a number that appears in `README.md`, with the file it was read from. The table is written by "
             "`python -m analysis.make_report`; no value is typed by hand.\n")
    L.append(f"- Summary file: `{inp.summary_src}` (generated_at: `{inp.summary.get('generated_at')}`, protocol: `{inp.summary.get('protocol')}`)")
    L.append(f"- Per-episode records: `{inp.eval_src}` ({len(inp.episodes)} policy episodes, {len(inp.expert_episodes)} expert episodes)")
    L.append(f"- Training metrics: `{inp.train_src}` ({len(inp.train)} runs)\n")
    L.append("## Measured values\n")
    L.append(c.table("measured") + "\n")
    L.append("## Task constants\n")
    L.append(c.table("spec") + "\n")
    if any(r.kind == "reference" for r in c.rows):
        L.append("## Cited works\n")
        L.append("Publication years printed under References in the README. They are citations, not results; the source "
                 "column names the publication.\n")
        L.append(c.table("reference") + "\n")
    L.append("## Figures\n")
    L.append("| figure | source files | how computed |\n|---|---|---|")
    L.extend(f"| `{f}` | `{src}` | {how} |" for f, src, how in figures)
    L.append("\n## Consistency checks\n")
    L.append("`summary.json` is compared with the per-episode records (episode counts, pooled success rate, and that touch and "
             "no-touch runs cover the same evaluation seeds).\n")
    L.extend([f"- PROBLEM: {p}" for p in inp.problems] or ["- No disagreement found."])
    L.append("\nThe `docs/PROTOCOL.md §10.19` values that decide a reading (per-seed success rates, whether the per-seed ranges "
             "overlap, the capped median time) are recomputed from the per-episode records by `analysis/extra_stats.py` and "
             "compared with `summary.json`.\n")
    L.extend([f"- Not in `summary.json`, computed by `analysis/extra_stats.py` from `{inp.eval_src}`: {d}" for d in inp.derived]
             or ["- Every `docs/PROTOCOL.md §10.19` field was read from `summary.json`."])
    L.append("\n## README number audit\n")
    L.append("Every numeric token in the README prose is matched against the values above.\n")
    L.extend([f"- NOT TRACED: {u}" for u in unexplained] or ["- Every number in the README is traced to a row above."])
    return "\n".join(L) + "\n"


def auto_deviations(inp: Inputs, c: Claims, demo_meta: dict | None) -> list[str]:
    """Deviations that can be detected from the pipeline outputs themselves."""
    out: list[str] = []
    S, T = inp.summary_src, inp.train_src
    fmt = pick(inp.manifest, "format")
    if fmt and "fallback" in str(fmt):
        out.append(f"Datasets use the fallback format `{fmt}` instead of the LeRobot dataset format (`{inp.manifest_src}`).")
    if inp.manifest is None:
        out.append("`data/manifest.json` was not found, so dataset counts are not reported.")
    fb = sorted({str(t.get("framework")) for t in inp.train if str(t.get("framework", "")).startswith("fallback")})
    if fb:
        out.append(f"Training used a fallback implementation instead of LeRobot: `{'`, `'.join(fb)}` (`{T}`).")
    for pol in POLICIES:
        for obs_steps in [sorted({t["steps"] for t in inp.train if t.get("policy") == pol})]:
            if len(obs_steps) > 1:
                out.append(f"{POLICY_LABEL[pol]} runs did not all train for the same number of steps (`{T}`): "
                           + ", ".join(c.add(f"{POLICY_LABEL[pol]} training steps per run", s, f"{s:,}", T, "steps") for s in obs_steps) + ".")
        have = {(t.get("obs"), t.get("seed")) for t in inp.train if t.get("policy") == pol}
        missing = [f"{pol}_{o}_s{s}" for o in OBS_MODES for s in (0, 1, 2) if (o, s) not in have]
        if missing:
            out.append(f"Training metrics are missing for: `{'`, `'.join(missing)}`.")
    # schedule cuts (docs/PROTOCOL.md §10.18): read from the summary, never from intentions
    planned_evals, planned_seeds = 50, 3   # docs/PROTOCOL.md §8 and §6
    by_sigma = inp.summary.get("eval_seeds_by_sigma") or {}
    for s in inp.sigmas:
        evals = by_sigma.get(fmt_sigma(s)) or by_sigma.get(str(float(s))) or sorted({e["eval_seed"] for e in inp.episodes if same_sigma(e["sigma_mm"], s)})
        seeds = sorted({len(cd["per_seed_success"]) for cd in inp.summary["conditions"] if same_sigma(cd["sigma_mm"], s)})
        if len(evals) != planned_evals or any(n != planned_seeds for n in seeds):
            pe = c.spec("planned evaluation seeds per run and σ", planned_evals, f"{planned_evals}", "docs/PROTOCOL.md §8")
            ps = c.spec("planned training seeds per arm", planned_seeds, f"{planned_seeds}", "docs/PROTOCOL.md §6")
            ne = c.add(f"evaluation seeds used at σ = {fmt_sigma(s)} mm", len(evals), f"{len(evals)}", S, "eval_seeds_by_sigma (or the episode records)")
            ns = "/".join(c.add(f"training seeds evaluated at σ = {fmt_sigma(s)} mm", n, f"{n}", S, "length of per_seed_success") for n in seeds)
            first, last = (min(evals), max(evals)) if evals else (None, None)
            rng = (f" (seeds {c.add(f'first evaluation seed at σ = {fmt_sigma(s)} mm', first, f'{first}', S, 'eval_seeds_by_sigma')} to "
                   f"{c.add(f'last evaluation seed at σ = {fmt_sigma(s)} mm', last, f'{last}', S, 'eval_seeds_by_sigma')})") if evals else ""
            out.append(f"**Schedule cut at σ = {fmt_sigma(s)} mm (`docs/PROTOCOL.md §10.18`).** Each run was evaluated on {ne} evaluation "
                       f"seeds{rng} instead of {pe}, over {ns} training seeds per arm (planned: {ps}). The cut is the same for "
                       "every condition and was not chosen from results.")
    for pol in POLICIES:
        for obs in OBS_MODES:
            for s in inp.sigmas:
                if inp.cond(pol, obs, s) is None:
                    out.append(f"No evaluation for {POLICY_LABEL[pol]}, {OBS_WORD[obs]}, σ = {fmt_sigma(s)} mm.")
    if len(inp.sigmas) < 2:
        out.append("Only one noise level was evaluated.")
    if not inp.summary.get("expert"):
        out.append("The scripted-expert reference evaluation was not run.")
    if any(t.get("val_loss") is None for t in inp.train):
        out.append("Held-out validation loss was not computed for some training runs.")
    if demo_meta and demo_meta.get("mode") != "render":
        out.append("The demo video is a matplotlib animation of recorded traces, not rendered simulator frames.")
    if demo_meta is None:
        out.append("No demo video was produced.")
    out.extend(contract_deviations(inp, c))   # docs/PROTOCOL.md §10.22 to §10.27
    for p in inp.problems:
        out.append(f"Consistency check: {p}")
    return out


# ---- compute, Colab and the 2026-12-13 contract items (docs/PROTOCOL.md §10.22 to §10.27) --------------

def _base_version(v) -> str:
    """`2.14.1+cu126` -> `2.14.1` (the build tag names the device, not the version)."""
    return str(v).split("+", 1)[0]


def _sustained_window_values() -> tuple[int, float, str]:
    try:
        from eval.protocol import CONTROL_HZ as hz, SUSTAINED_FORCE_WINDOW_STEPS as w
        src = "eval/protocol.py"
    except Exception:   # fixture dry-run without the simulator package: the contract values
        hz, w, src = 20, 5, "docs/PROTOCOL.md §10.24"
    return int(w), float(hz), src


def sustained_window(c: Claims) -> tuple[str, str]:
    """The §10.24 window as (steps, seconds) text, read from eval/protocol.py and registered as claims."""
    w, hz, src = _sustained_window_values()
    return (c.spec("sustained-force window (control steps)", w, f"{w}-step", src),
            c.spec("sustained-force window (seconds)", w / hz, f"{w / hz:g} s", src + " (window / CONTROL_HZ)"))


def sustained_warmup_note(c: Claims) -> str:
    """How the rolling median starts (eval/metrics.py rolling_median_prefix): before the window is full it is the
    median of the steps so far, so a spike in the first step is not damped and one in the second step is averaged with
    the first step's force. The metric is unchanged; this states it."""
    w, _, src = _sustained_window_values()
    n = c.spec("sustained-force warm-up steps (window - 1)", w - 1, f"{w - 1}", src + " (SUSTAINED_FORCE_WINDOW_STEPS - 1)")
    return (f"For the first {n} control steps of an episode the window is not yet full, so the rolling median is taken "
            "over the steps so far. At the first step it is that step's force, so a spike there counts in full in the sustained "
            "peak. At the second step it is the mean of the two forces, so a spike there is averaged with the first step's force.")


def _gpu_runs(inp: Inputs) -> list[dict]:
    return [t for t in inp.train if str(t.get("device")) == "cuda"]


def _train_wall_s(t: dict) -> tuple[float | None, str]:
    """Training wall time over every session of a run (a resumed run's `wall_s` covers its last session only)."""
    for key in ("train_wall_s_all_sessions", "wall_s_all_sessions"):
        if t.get(key):
            return float(t[key]), key
    return (float(t["wall_s"]), "wall_s") if t.get("wall_s") is not None else (None, "wall_s")


def device_words(runs: list[dict]) -> str:
    """How a set of runs was trained, e.g. "on Colab GPUs (`NVIDIA L4`)" or "on CPU"."""
    gpus = sorted({str(t.get("gpu_name")) for t in runs if str(t.get("device")) == "cuda"})
    cpu = any(str(t.get("device")) != "cuda" for t in runs)
    parts = []
    if gpus:
        parts.append("on Colab GPUs (" + ", ".join(f"`{g}`" for g in gpus) + ")")
    if cpu:
        parts.append("on CPU")
    return " and ".join(parts) or "on an unrecorded device"


def _fast_path_used(t: dict) -> bool | None:
    """docs/PROTOCOL.md §10.27 flag in a run's metrics: `fast_data` (bool, written by policies/train.py)."""
    v = t.get("fast_data")
    return None if v is None else bool(v)


def _fast_path_proof(t: dict) -> str | None:
    """Path of the §10.27 proof file named in a run's metrics (`fast_data_proof`, or inside `fast_data_info`)."""
    p = t.get("fast_data_proof")
    if p is None and isinstance(t.get("fast_data_info"), dict):
        p = t["fast_data_info"].get("proof")
    return str(p) if p else None


def _label_source(inp: Inputs) -> str | None:
    """docs/PROTOCOL.md §10.25: which expert action the datasets store as the training label, from the manifest."""
    v = pick(inp.manifest, "action_label", default=None)   # data/build_datasets.py writes "clean" (data.schema.ACTION_LABEL)
    if v is None:
        return None
    v = str(v).lower()
    return "clean" if "clean" in v else ("executed" if "exec" in v or "noisy" in v else None)


def compute_section(inp: Inputs, c: Claims) -> list[str]:
    """README "Compute": where each stage ran, software versions, and per-run step counts and resumes.
    Everything is read from results/train/*.json, results/train/colab_import.json and summary.json."""
    import platform

    T, S = inp.train_src, inp.summary_src
    ev = inp.summary.get("eval_environment") or {}
    gpu = _gpu_runs(inp)
    L = ["## Compute\n"]
    # where each stage ran
    local = "local laptop CPU, Linux under WSL2"
    ev_where = (f"local laptop CPU, `{ev['platform']}`" if ev.get("platform") else local + " (platform not recorded in summary.json)")
    if gpu:
        gpus = sorted({str(t.get("gpu_name")) for t in gpu})
        n_gpu = c.add("training runs on a Colab GPU", len(gpu), f"{len(gpu)}", T, "count of runs with device = cuda")
        train_where = "Google Colab GPU: " + ", ".join(f"`{g}`" for g in gpus) + f" ({n_gpu} of " + c.add(
            "training runs", len(inp.train), f"{len(inp.train)}", T, "number of files") + " runs)"
        n_cpu = len(inp.train) - len(gpu)
        if n_cpu:
            train_where += "; " + c.add("training runs on CPU", n_cpu, f"{n_cpu}", T, "count of runs with device != cuda") + " runs on CPU"
    elif inp.train:
        train_where = "CPU (device recorded in the training metrics: " + ", ".join(
            f"`{d}`" for d in sorted({str(t.get('device')) for t in inp.train})) + ")"
    else:
        train_where = "no training metrics found"
    L.append("| Stage | Where it ran | Source |\n|---|---|---|")
    L.append(f"| Demonstrations and datasets | {local} | `docs/PROTOCOL.md §10.22` |")
    L.append(f"| Training | {train_where} | `{T}` |")
    L.append(f"| Evaluation | {ev_where} | `{S}` (`eval_environment`) |")
    L.append(f"| Figures and this README | local laptop CPU, `{platform.platform()}` | read when the report is built |\n")

    # software versions: training (per distinct value over runs) and the local evaluation
    def vals(key: str) -> str:
        vs = sorted({str(t.get(key)) for t in inp.train if t.get(key) is not None})
        return ", ".join(f"`{v}`" for v in vs) if vs else "not recorded"

    def ev_val(key: str) -> str:
        return f"`{ev[key]}`" if ev.get(key) is not None else "not recorded"

    L.append("| Software | Training | Evaluation (local) |\n|---|---|---|")
    L.append(f"| PyTorch | {vals('torch_version')} | {ev_val('torch_version')} |")
    ev_dev = f"none (device `{ev['device']}`)" if ev.get("device") else "not recorded"
    L.append(f"| CUDA | {vals('cuda_version')} | {ev_dev} |")
    L.append(f"| cuDNN | {vals('cudnn_version')} | {ev_dev} |")
    L.append(f"| LeRobot | {vals('lerobot_version')} | {ev_val('lerobot_version')} |")
    L.append(f"| Python | not recorded | {ev_val('python_version')} |")
    L.append(f"| MuJoCo | not used | {ev_val('mujoco_version')} |\n")

    # per run
    if inp.train:
        L.append("| Run | Device | GPU | Steps | Resumes (`n_resumes`) | Steps per second | Wall time, all sessions |")
        L.append("|---|---|---|---|---|---|---|")
        for t in sorted(inp.train, key=lambda t: str(t.get("run"))):
            run, src = str(t.get("run")), t.get("_file", T)
            wall, how = _train_wall_s(t)
            sps = t.get("steps_per_s")
            nr = t.get("n_resumes")
            L.append("| " + " | ".join([
                f"`{run}`", f"`{t.get('device', 'not recorded')}`", f"`{t['gpu_name']}`" if t.get("gpu_name") else "none",
                c.add(f"training steps: {run}", t.get("steps"), f"{t.get('steps'):,}" if t.get("steps") is not None else "n/a", src, "steps"),
                c.add(f"resumes: {run}", nr, f"{nr}" if nr is not None else "not recorded", src, "n_resumes"),
                c.add(f"training steps per second: {run}", sps, f"{sps:.2f}" if sps is not None else "n/a", src, "steps_per_s"),
                c.add(f"training wall time: {run}", wall, f"{wall:.0f} s" if wall is not None else "n/a", src, how),
            ]) + " |")
        L.append("")
        single = [t for t in inp.train if t.get("n_resumes") == 0 and len(t.get("sessions") or []) == 1]
        if single and len(single) == len(inp.train):
            L.append("Every run trained in one uninterrupted session (`n_resumes` = "
                     + c.add("resumes per run (all runs)", 0, "0", T, "n_resumes") + ", one entry in `sessions`), all on the same "
                     "GPU type, with deterministic GPU settings recorded in each run's metrics.\n")
        if any(t.get("n_resumes") is None for t in inp.train):
            inp.problems.append(f"some training runs do not record n_resumes (`docs/PROTOCOL.md §10.22`, {T})")

    # the Colab import record
    if gpu:
        ci = inp.colab_import
        if ci is None:
            inp.problems.append(f"{len(gpu)} runs trained on a GPU but {inp.colab_import_src} is missing (docs/PROTOCOL.md §10.22)")
        else:
            listed = {str(r.get("run") if isinstance(r, dict) else r) for r in (ci.get("runs") or [])}
            missing = sorted(str(t.get("run")) for t in gpu if str(t.get("run")) not in listed)
            if missing:
                inp.problems.append(f"{inp.colab_import_src} does not list the GPU runs {missing}")
            ok = pick(ci, "all_hashes_ok", "hashes_ok", default=None)
            if ok is False:
                inp.problems.append(f"{inp.colab_import_src}: the file hashes written on Colab did not all match")
            n_imp = c.add("training runs imported from Colab", len(listed), f"{len(listed)}", inp.colab_import_src, "length of runs")
            when = ci.get("imported_at")
            L.append(f"The {n_imp} Colab runs were brought back with `scripts/colab/import_results.py`"
                     + (f" (`{when}`)" if when else "")
                     + (", which checked every file against the hashes written on Colab." if ok else
                        "; the import record does not state a hash check.")
                     + f" Source: `{inp.colab_import_src}`.\n")
    return L


def contract_deviations(inp: Inputs, c: Claims) -> list[str]:
    """Deviation lines for docs/PROTOCOL.md §10.22 to §10.27, each built from a file."""
    out: list[str] = []
    T, S = inp.train_src, inp.summary_src
    gpu = _gpu_runs(inp)
    ev = inp.summary.get("eval_environment") or {}

    # §10.22: training on Colab GPUs
    if gpu:
        gpus = sorted({str(t.get("gpu_name")) for t in gpu})
        n = c.add("training runs on a Colab GPU", len(gpu), f"{len(gpu)}", T, "count of runs with device = cuda")
        out.append(f"**Training on Google Colab GPUs (`docs/PROTOCOL.md §10.22`).** The {n} training runs "
                   "ran on Colab GPUs (" + ", ".join(f"`{g}`" for g in gpus) + ") instead of the study's laptop CPU, because CPU "
                   "training was too slow for the planned budget. Demonstrations, datasets, evaluation and this report ran on "
                   "the laptop (see Compute). A short CPU learnability pilot (ACT without touch) was used as development evidence "
                   "only; none of its numbers are reported here. It informed the training budget and, through an analysis of the "
                   "demonstrations it was trained on, the clean action labels (`docs/PROTOCOL.md §10.22`, `§10.25`).")
        if len(gpus) > 1:
            out.append("**More than one GPU type (`docs/PROTOCOL.md §10.22`).** Runs by GPU: " + "; ".join(
                f"`{g}`: " + ", ".join(f"`{t['run']}`" for t in gpu if str(t.get('gpu_name')) == g) for g in gpus) + ".")
        # fairness: touch and notouch of the same policy and seed on the same GPU type and software
        keys = ("gpu_name", "torch_version", "cuda_version", "cudnn_version", "lerobot_version")
        for pol in POLICIES:
            for seed in sorted({t.get("seed") for t in inp.train if t.get("policy") == pol}):
                a = next((t for t in inp.train if t.get("policy") == pol and t.get("seed") == seed and t.get("obs") == "touch"), None)
                b = next((t for t in inp.train if t.get("policy") == pol and t.get("seed") == seed and t.get("obs") == "notouch"), None)
                if a and b:
                    diff = [k for k in keys if a.get(k) != b.get(k)]
                    if diff:
                        out.append(f"**Touch and no-touch runs of {POLICY_LABEL[pol]}, training seed `{seed}`, differ in "
                                   + ", ".join(f"`{k}` (`{a.get(k)}` vs `{b.get(k)}`)" for k in diff)
                                   + "** (`docs/PROTOCOL.md §10.22` asks for the same GPU type and software).")
    # library versions: training versus local evaluation
    for key, name in (("torch_version", "PyTorch"), ("lerobot_version", "LeRobot")):
        tv = sorted({_base_version(t.get(key)) for t in inp.train if t.get(key) is not None})
        lv = _base_version(ev.get(key)) if ev.get(key) is not None else None
        if tv and lv is not None and tv != [lv]:
            out.append(f"**{name} version differs between training and evaluation.** Training used "
                       + ", ".join(f"`{v}`" for v in tv) + f" (`{T}`); evaluation used `{lv}` (`{S}`, `eval_environment`). "
                       "Every run is evaluated with the same local version, so the difference is the same for touch and no touch.")
    # §10.25: clean action labels
    lab = _label_source(inp)
    if lab == "clean":
        out.append("**Clean action labels (`docs/PROTOCOL.md §10.25`).** The demonstrations execute the expert's action plus small "
                   "injected noise, so they visit off-nominal states a policy must recover from, but the dataset label is the "
                   "expert's intended (clean) action, clipped to the per-step limit. Noisy labels would teach the policies to copy "
                   f"the noise. Touch and no touch use the same labels (`{inp.manifest_src}`).")
    elif lab == "executed":
        out.append("**Executed action labels.** The datasets store the executed (noisy) expert actions as labels, not the clean "
                   f"actions planned in `docs/PROTOCOL.md §10.25` (`{inp.manifest_src}`).")
    else:
        inp.problems.append(f"{inp.manifest_src} does not record which expert action is the training label "
                            "(`action_label`, docs/PROTOCOL.md §10.25)")
    # §10.23: gripper decision
    gd = inp.gripper_decision
    if gd is None:
        inp.problems.append(f"{inp.gripper_decision_src} is missing: the grasp-spike decision (docs/PROTOCOL.md §10.23) "
                            "cannot be reported")
    else:
        adopted = gd.get("adopted")
        if adopted is None and isinstance(gd.get("decision"), str):
            adopted = {"adopted": True, "rejected": False, "frozen": False}.get(gd["decision"].lower())
        G = inp.gripper_decision_src
        if adopted is True:
            out.append("**Gripper model changed (`docs/PROTOCOL.md §10.23`).** The constant-force grip was replaced by a stiff, damped "
                       "hold at the grasp width after it met every simulator criterion fixed before the attempt; the "
                       f"demonstrations and datasets were rebuilt with it (`{G}`).")
        elif adopted is False:
            out.append("**Grasp spikes disclosed (`docs/PROTOCOL.md §10.23`).** One time-boxed attempt to replace the grip did not "
                       "meet the simulator criteria fixed before it, so the physics stayed as it was. Simulator contact spikes "
                       "that last a single control step remain; they raise single-step peak forces and can saturate touch "
                       f"readings, in the same way for every condition (`{G}`)." + gripper_numbers(gd, G, c))
        else:
            inp.problems.append(f"{G} has no `adopted` (true/false) or `decision` field")
    # §10.24: both force versions
    win, win_s = sustained_window(c)
    out.append(f"**Two force metrics (`docs/PROTOCOL.md §10.24`).** Peak wrist force is reported twice: the single-step peak, and "
               f"the sustained peak (the largest {win} rolling median, {win_s}). Single-step peaks include simulator contact "
               "spikes that last one control step, which are not a load the peg actually held, so the sustained version shows "
               "the force a policy kept up. How the window starts is described under [Time and force](#time-and-force).")
    # §10.27: fast data path
    flags = {str(t.get("run")): _fast_path_used(t) for t in inp.train}
    used = sorted(r for r, f in flags.items() if f)
    if used:
        if len(used) != len(flags):
            inp.problems.append(f"fast data path used by {len(used)} of {len(flags)} runs; docs/PROTOCOL.md §10.27 allows all or none")
        proofs = sorted({p for p in (_fast_path_proof(t) for t in inp.train) if p})
        n = c.add("training runs using the fast data path", len(used), f"{len(used)}", T, "count of fast_data_path = used")
        out.append(f"**In-memory training data (`docs/PROTOCOL.md §10.27`).** The {n} training runs read samples from an in-memory "
                   "copy of the LeRobot dataset instead of LeRobot's loader. Before use it was shown to return the same items as "
                   "LeRobot for every index and to give bit-identical training losses on CPU"
                   + (" (proof: " + ", ".join(f"`{p}`" for p in proofs) + ")" if proofs else "")
                   + ". It changes speed only, not which samples are seen.")
        if not proofs:
            inp.problems.append("fast data path used but no proof file is named in the training metrics (docs/PROTOCOL.md §10.27)")
        hidden = [p for p in proofs if not p.startswith("results/")]
        if hidden:
            inp.problems.append(f"fast data proof {', '.join(hidden)} is not under results/ (a reader of the repository "
                                "cannot open it; the committed proof is results/proofs/fastdata_proof.json)")
    return out


def gripper_numbers(gd: dict, G: str, c: Claims) -> str:
    """Spike counts before and after the best rejected candidate, from results/sim/gripper_decision.json."""
    bef, aft = gd.get("spike_rates_before") or {}, gd.get("spike_rates_after_best_candidate") or {}
    if bef.get("n_spike_episodes") is None or aft.get("n_spike_episodes") is None:
        return ""
    n = 50   # the rim-press protocol's seed count, stated in the same file ("seeds": "3000..3049 (50)")
    nt = c.add("rim-press protocol episodes", n, f"{n}", G, "protocol.seeds")
    return (" On the rim-press test (pressing on the fixture rim with ±" + c.add("rim-press jitter", 2, "2 mm", G, "protocol.description")
            + " random motion), " + c.add("spike episodes before the grasp fix attempt", bef["n_spike_episodes"], f"{bef['n_spike_episodes']}", G,
                                          "spike_rates_before.n_spike_episodes")
            + f" of {nt} episodes had a spike with the frozen physics; the best candidate still had "
            + c.add("spike episodes with the best rejected candidate", aft["n_spike_episodes"], f"{aft['n_spike_episodes']}", G,
                    "spike_rates_after_best_candidate.n_spike_episodes")
            + f" of {nt} (the bar was at most " + c.add("adoption bar, spike episodes", 5, "5", "docs/PROTOCOL.md §10.23", "protocol rule", kind="spec")
            + "), so it was not adopted. The policies never see a spike above the saturation limits, but spikes up to those limits are in "
            "their touch inputs.")


def read_optional(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


ANALYSIS_DIR = REPO_ROOT / "analysis"


# ---- offline diagnostics and training collapse (docs/PROTOCOL.md §10.28; added after the results) -----

COLLAPSE_R2 = 0.05        # descriptive threshold, set after seeing the results (stated in the README)
COLLAPSE_DX_FRAC = 0.1    # response to the hole-estimate shift below 10% of the shift


def _r3(x) -> str:
    v = float(x)
    return f"{0.0 if abs(v) < 5e-4 else v:.3f}"


def run_collapsed(d: dict | None) -> bool | None:
    """xy output collapsed: both xy R² below COLLAPSE_R2 and almost no response to the hole estimate."""
    if d is None:
        return None
    r2 = d["r2_per_axis"]
    return bool(r2[0] < COLLAPSE_R2 and r2[1] < COLLAPSE_R2
                and abs(d["dx_change_sum_mm"]) < COLLAPSE_DX_FRAC * float(d["hole_x_shift_mm"]))


def collapsed_arms(inp: Inputs) -> list[tuple[str, str]]:
    """(policy, obs) arms whose every training run is flagged by `run_collapsed`."""
    out = []
    for pol in POLICIES:
        for obs in OBS_MODES:
            ds = [d for d in (inp.diagnostics or {}).get("runs", []) if d["policy"] == pol and d["obs"] == obs]
            if ds and all(run_collapsed(d) for d in ds):
                out.append((pol, obs))
    return out


def collapse_note(inp: Inputs, pol: str, link: bool = False) -> str:
    """Why a policy's touch-versus-no-touch gap is not evidence about touch, when one of its arms collapsed. `link`
    makes "Key finding" a link to the section."""
    arms = [o for p, o in collapsed_arms(inp) if p == pol]
    if not arms:
        return ""
    see = f"see {key_finding_link(inp, pol)}" if link else "see Key finding"
    return (f"the {POLICY_LABEL[pol]} runs {' and '.join('without' if o == 'notouch' else 'with' for o in arms)} touch collapsed in "
            f"training ({see}), so {POLICY_LABEL[pol]}'s touch-versus-no-touch gap is not evidence about the value of touch")


def _rng(c: Claims, vals: list[float], label: str, src: str, how: str, fmt=_r3) -> str:
    lo, hi = min(vals), max(vals)
    a = c.add(label + " (lowest run)", lo, fmt(lo), src, how + ", minimum over runs")
    if fmt(lo) == fmt(hi):
        return a
    return a + " to " + c.add(label + " (highest run)", hi, fmt(hi), src, how + ", maximum over runs")


def closed_loop_distance(inp: Inputs, c: Claims, pol: str, obs: str) -> str:
    """Median final distance between the end-effector and the true hole (`final_xy_error_mm`) per run at the primary
    σ, for a collapsed arm and the other arm of the same policy. The Key finding says the collapsed arm never moves
    toward the hole, so a collapsed run that ends closer than a run of the other arm is a problem."""
    prim = PRIMARY_SIGMA_MM
    E = rel(inp.results_dir / "eval")

    def per_run(o: str) -> list[float] | None:
        eps = inp.eps(pol, o, prim)
        if not eps:
            return None
        if any(e.get("final_xy_error_mm") is None for e in eps):
            if not inp.synthetic:
                _problem(inp, f"records of {pol}/{o} at σ = {fmt_sigma(prim)} mm lack final_xy_error_mm")
            return None
        by: dict[int, list[float]] = {}
        for e in eps:
            by.setdefault(int(e["seed"]), []).append(float(e["final_xy_error_mm"]))
        return [float(np.median(v)) for _, v in sorted(by.items())]

    oobs = "touch" if obs == "notouch" else "notouch"
    a, b = per_run(obs), per_run(oobs)
    if not a or not b:
        return ""
    if min(a) <= max(b):
        _problem(inp, f"{pol}/{obs}: a run ends as close to the hole as a {pol}/{oobs} run (median final_xy_error_mm), but the "
                      "Key finding says the arm never moves toward the hole")
    prim_t = c.spec("primary noise level", prim, f"{fmt_sigma(prim)} mm", "docs/PROTOCOL.md §10.19")
    how = "final_xy_error_mm, median over the evaluation seeds of each run"
    fmt2 = lambda v: f"{v:.2f} mm"   # noqa: E731
    ra = _rng(c, a, f"median final distance to the hole per run: {_tag(pol, obs, prim)}",
              f"{E}/{pol}_{obs}_s*_sigma{fmt_sigma(prim)}.jsonl", how, fmt2)
    rb = _rng(c, b, f"median final distance to the hole per run: {_tag(pol, oobs, prim)}",
              f"{E}/{pol}_{oobs}_s*_sigma{fmt_sigma(prim)}.jsonl", how, fmt2)
    return (f" At σ = {prim_t} the median final distance between the end-effector and the hole centre is {ra} per run, against "
            f"{rb} for {_arm_words(pol, oobs)}.")


def kl_note(inp: Inputs, c: Claims) -> str:
    """The KL term of ACT's final training loss (`final_train_loss_terms.kld_loss` in results/train/act_*.json: LeRobot's
    mean KL divergence, before `kl_weight` is applied). Printed only when it is negligible next to the L1 term in every
    run; "does not separate" only when the touch and no-touch ranges overlap."""
    runs = [t for t in inp.train if t.get("policy") == "act"]
    terms = [(t.get("obs"), t.get("final_train_loss_terms") or {}) for t in runs]
    if not terms or any(v.get("kld_loss") is None or v.get("l1_loss") is None for _, v in terms):
        return ""
    kl = [float(v["kld_loss"]) for _, v in terms]
    l1 = [float(v["l1_loss"]) for _, v in terms]
    if max(kl) >= 1e-3 * min(l1):
        return ""
    T = inp.train_src
    n = c.add("ACT training runs", len(runs), f"{len(runs)}", T, "number of files")
    lo = c.add("KL term of the final ACT training loss (lowest run)", min(kl), sci(min(kl)), T,
               "final_train_loss_terms.kld_loss, minimum over the ACT runs")
    hi = c.add("KL term of the final ACT training loss (highest run)", max(kl), sci(max(kl)), T,
               "final_train_loss_terms.kld_loss, maximum over the ACT runs")
    kt = [k for (o, _), k in zip(terms, kl) if o == "touch"]
    kn = [k for (o, _), k in zip(terms, kl) if o == "notouch"]
    txt = (f" In all {n} ACT runs, with and without touch, the KL term of the final training loss (`kld_loss`, before the KL "
           f"weight is applied) is between {lo} and {hi}, so the ACT training loss is almost entirely the L1 term")
    if any(p == "act" for p, _ in collapsed_arms(inp)) and kt and kn and _overlap(kt, kn):
        txt += ", and the KL term does not separate the collapsed runs from the others"
    return txt + "."


def _f4(v: float) -> str:
    return f"{v:.4f}"


def val_loss_check_item(inp: Inputs, c: Claims) -> tuple[str, list[str]]:
    """The validation-loss check fixed before any training run (review/AUDIT.md, condition (c) of the §10.21 analysis):
    if the held-out validation loss with touch is not lower than without touch, the README says the networks may not have
    extracted the touch signal within this budget, and does not call touch uninformative. The check does not say how runs
    are compared, so the README gives three readings (seed by seed, by range, by mean) and applies the statement to every
    policy that fails any of them. Returns the README item ("" if every policy passes every reading) and the policies it
    reports."""
    runs = (inp.diagnostics or {}).get("runs", [])
    T = inp.train_src
    seed_txt, ranges, means, failing, reported = [], [], [], [], []

    def vl(d: dict) -> str:
        return c.add(f"held-out validation loss: {d['run']}", d["val_loss"], _f4(d["val_loss"]),
                     d.get("train_metrics_file", T), "val_loss")

    def grouped(pairs: list[tuple[bool, str]], yes: str, no: str) -> str:
        bad, good = [p for ok, p in pairs if not ok], [p for ok, p in pairs if ok]
        return _and(([f"{no} for {_and(bad)}"] if bad else []) + ([f"{yes} for {_and(good)}"] if good else []))

    for pol in POLICIES:
        P = POLICY_LABEL[pol]
        t = {d["seed"]: d for d in runs if d["policy"] == pol and d["obs"] == "touch" and d.get("val_loss") is not None}
        n = {d["seed"]: d for d in runs if d["policy"] == pol and d["obs"] == "notouch" and d.get("val_loss") is not None}
        seeds = sorted(set(t) & set(n))
        if not seeds:
            continue
        reported.append(pol)
        bad = [s for s in seeds if t[s]["val_loss"] >= n[s]["val_loss"]]
        if bad:
            sd = _and([c.add(f"training seed with a touch validation loss not lower than without touch: {P}", s, f"{s}", T,
                             "val_loss of the touch run against the no-touch run of the same seed") for s in bad])
            word = "higher" if all(t[s]["val_loss"] > n[s]["val_loss"] for s in bad) else "not lower"
            seed_txt.append(f"{word} for {P} training seed{'s' if len(bad) > 1 else ''} {sd} ("
                            + "; ".join(f"{vl(t[s])} against {vl(n[s])}" for s in bad) + ")")
        else:
            seed_txt.append(f"lower for every {P} training seed")
        tv, nv = [t[s]["val_loss"] for s in seeds], [n[s]["val_loss"] for s in seeds]
        below = max(tv) < min(nv)
        ranges.append((below, f"{P} ({_rng(c, tv, f'held-out validation loss: {P}, with touch', T, 'val_loss', _f4)} against "
                              f"{_rng(c, nv, f'held-out validation loss: {P}, without touch', T, 'val_loss', _f4)})"))
        tm, nm = float(np.mean(tv)), float(np.mean(nv))
        means.append((tm < nm, f"{P} ({c.add(f'mean held-out validation loss over training seeds: {P}, with touch', tm, _f4(tm), T, 'mean of val_loss')} "
                               f"against {c.add(f'mean held-out validation loss over training seeds: {P}, without touch', nm, _f4(nm), T, 'mean of val_loss')})"))
        if bad or not below or not tm < nm:
            failing.append(pol)
    if not failing:
        return "", []
    collapsed = [POLICY_LABEL[p] for p, _o in collapsed_arms(inp)]
    weak = (f" Validation loss did not separate the failed {_and(collapsed)} runs from the working ones, so the check is weak "
            "evidence either way." if collapsed else "")
    # A policy whose success rose with touch (by the fixed rule, with neither arm collapsed) did use the touch signal,
    # so for it the statement can only be about how much of the signal its networks extracted.
    used = []
    for pol in failing:
        xp = inp.comparison(pol, PRIMARY_SIGMA_MM)
        if pol not in _collapsed_policies(inp) and xp is not None and cmp_verdict(inp, xp) == "supported":
            used.append(POLICY_LABEL[pol])
    partly = (f" For {_and(used)}, whose success rose with touch, this means that {'its' if len(used) == 1 else 'their'} "
              "networks may not have extracted all of it." if used else "")
    return ("- *Whether the touch signal was fully used.* A check fixed before any training run (`review/AUDIT.md`, condition (c) "
            "under the `§10.21` analysis) requires the README to say the networks may not have extracted the touch signal within "
            "this budget if the held-out validation loss with touch is not lower than without; it does not say how runs are "
            "compared. Seed by seed, the loss with touch is " + _and(seed_txt) + ". By range, the losses with and without touch "
            + grouped(ranges, "are lower with touch", "overlap") + ". By mean, they " + grouped(means, "are lower with touch",
                                                                                              "are not lower with touch")
            + ". By at least one of these readings, then, the " + _and([POLICY_LABEL[p] for p in failing]) + " networks may not "
            "have extracted the touch signal within this budget." + partly + weak), reported


def key_finding_section(inp: Inputs, c: Claims, demo_meta: dict | None = None) -> list[str]:
    D = inp.diagnostics_src
    diag = inp.diagnostics
    if not diag:
        if not inp.synthetic:   # fixture dry-runs have no trained checkpoints, so no diagnostics
            _problem(inp, f"{D} is missing: run python -m eval.offline_diagnostics")
        return []
    runs = diag.get("runs", [])
    for pol in POLICIES:
        for obs in OBS_MODES:
            for seed in sorted({t.get("seed") for t in inp.train if t.get("policy") == pol and t.get("obs") == obs}):
                if inp.diag(f"{pol}_{obs}_s{seed}") is None:
                    _problem(inp, f"{D} has no entry for {pol}_{obs}_s{seed}")
    if not runs:
        _problem(inp, f"{D} lists no runs")
        return []
    shift, nsteps = runs[0]["hole_x_shift_mm"], runs[0]["sens_steps"]
    shift_t = c.add("hole-estimate shift in the offline diagnostic", shift, f"+{shift:g} mm", D, "hole_x_shift_mm")
    steps_t = c.add("approach frames summed in the offline diagnostic", nsteps, f"{nsteps}", D, "sens_steps")
    held = sorted({d["held_out_episodes"] for d in runs})
    held_t = "/".join(c.add("held-out episodes used by the offline diagnostic", h, f"{h}", D, "held_out_episodes") for h in held)
    S = inp.summary_src
    prim = fmt_sigma(PRIMARY_SIGMA_MM)
    panels = _demo_panels(demo_meta)
    L: list[str] = []
    arms = collapsed_arms(inp)
    for pol, obs in arms:
        ds = [d for d in runs if d["policy"] == pol and d["obs"] == obs]
        tag = f"{POLICY_LABEL[pol]}, {OBS_WORD[obs]}"
        cd = inp.cond(pol, obs, PRIMARY_SIGMA_MM)
        other = [(p, o) for p in POLICIES for o in OBS_MODES if (p, o) not in arms
                 and (p == pol or o == obs) and any(d["policy"] == p and d["obs"] == o for d in runs)]
        L.append(f"## {key_finding_heading(pol, obs)}\n")
        prim_t = c.spec("primary noise level", PRIMARY_SIGMA_MM, f"{prim} mm", "docs/PROTOCOL.md §10.19")
        n_runs = c.add(f"training runs: {tag}", len(ds), f"{len(ds)}", D, "number of runs")
        if cd:
            rate = c.add(f"success rate: {tag}, σ = {prim} mm", cd["success_rate"], pct(cd["success_rate"]), S, "success_rate")
            same = all(pct(v) == pct(cd["success_rate"]) for v in cd["per_seed_success"])
            lead = (f"{rate} success at σ = {prim_t} on all {n_runs} training seeds" if same else
                    f"{rate} success at σ = {prim_t} (per seed "
                    + c.add(f"per-seed success: {tag}, σ = {prim} mm", cd["per_seed_success"],
                            " / ".join(pct(v) for v in cd["per_seed_success"]), S, "per_seed_success")
                    + f"), with the collapse on all {n_runs} training seeds")
        else:
            lead = f"collapsed on all {n_runs} training seeds"
        rx = _rng(c, [d["r2_per_axis"][0] for d in ds], f"offline R² of x actions: {tag}", D, "r2_per_axis[0]")
        ry = _rng(c, [d["r2_per_axis"][1] for d in ds], f"offline R² of y actions: {tag}", D, "r2_per_axis[1]")
        rz = _rng(c, [d["r2_per_axis"][2] for d in ds], f"offline R² of z actions: {tag}", D, "r2_per_axis[2]")
        dx = _rng(c, [d["dx_change_sum_mm"] for d in ds], f"dx response to the hole shift: {tag}", D, "dx_change_sum_mm", _mm3)
        cmp_txt = []
        for p, o in other:
            od = [d for d in runs if d["policy"] == p and d["obs"] == o]
            t2 = f"{POLICY_LABEL[p]}, {OBS_WORD[o]}"
            cmp_txt.append(_rng(c, [d["dx_change_sum_mm"] for d in od], f"dx response to the hole shift: {t2}", D,
                                "dx_change_sum_mm", _mm3) + f" for {_arm_words(p, o)}")
        L.append(f"**{tag}: {lead}. This is a training failure of these networks, not evidence about the value of touch.**\n")
        items = [f"- **What the networks learned.** The {n_runs} runs learned to output almost no x or y motion: on the {held_t} "
                 "held-out demonstration episodes, their predicted x and y actions explain almost none of the label variance "
                 f"(R² {rx} for x and {ry} for y), while z is predicted about as well as by the other policies (R² {rz})."]
        if cmp_txt:
            items.append(f"- **They ignore the hole estimate.** Moving the hole estimate by {shift_t} in x changes their commanded x "
                         f"motion over the first {steps_t} frames by {dx}, against " + _and(cmp_txt) + ".")
        else:
            items.append(f"- **They ignore the hole estimate.** Moving the hole estimate by {shift_t} in x changes their commanded x "
                         f"motion over the first {steps_t} frames by {dx}.")
        items.append("- **In closed loop** the robot therefore descends from its start position and never moves toward the hole."
                     + closed_loop_distance(inp, c, pol, obs))
        tl = [d["final_train_l1"] for d in ds if d.get("final_train_l1") is not None]
        vl = [d["val_loss"] for d in ds if d.get("val_loss") is not None]
        o_ds = [d for d in runs if d["policy"] == pol and d["obs"] != obs]
        otl = [d["final_train_l1"] for d in o_ds if d.get("final_train_l1") is not None]
        ovl = [d["val_loss"] for d in o_ds if d.get("val_loss") is not None]
        if tl and vl and otl and ovl:
            otag = f"{POLICY_LABEL[pol]}, {OBS_WORD[o_ds[0]['obs']]}"
            ow = "with" if obs == "notouch" else "without"
            tl_t = _rng(c, tl, f"final train L1: {tag}", D, "final_train_l1", _f3)
            otl_t = _rng(c, otl, "final train L1: " + otag, D, "final_train_l1", _f3)
            vl_t = _rng(c, vl, f"validation loss: {tag}", D, "val_loss", _f3)
            ovl_t = _rng(c, ovl, "validation loss: " + otag, D, "val_loss", _f3)
            hid = min(tl) > max(otl) and _overlap(vl, ovl)
            if hid:
                items.append(f"- **Validation loss hid it.** Their final training L1 loss is higher ({tl_t}, against {otl_t} {ow} "
                             f"touch), but the held-out validation loss barely separates the arms ({vl_t} against {ovl_t}). "
                             "Validation loss alone would have hidden this failure.")
            else:
                items.append(f"- **Losses.** Final training L1 loss {tl_t}, against {otl_t} {ow} touch; held-out validation loss "
                             f"{vl_t}, against {ovl_t}.")
        items.append("- **Cause not established.** The offline diagnostic above was added after the evaluation (`docs/PROTOCOL.md "
                     "§10.28`); it shows what the networks learned, not why.")
        L.extend(_items(items))
        if pol != "diffusion":
            dpn = [d for d in runs if d["policy"] == "diffusion" and d["obs"] == obs]
            if dpn and ("diffusion", obs) not in arms:
                L.append(f"Diffusion Policy {'without' if obs == 'notouch' else 'with'} touch did learn to follow the hole estimate, so "
                         "**Diffusion Policy is the comparison that speaks to the value of touch in this study.** The runs were reported as they "
                         "are: nothing was retrained or tuned after the evaluation. A fix (for example a different loss for ACT) would have "
                         "to be decided in advance and applied to every ACT run.\n")
    if not arms:
        L.append("## Offline diagnostics\n")
    n_diag = c.add("runs in the offline diagnostics", len(runs), f"{len(runs)}", D, "length of runs")
    L.append(f"<details>\n<summary>Offline diagnostics for all {n_diag} runs</summary>\n")
    L.append(f"Source: `{D}`, from `python -m eval.offline_diagnostics`; added after the results, see `docs/PROTOCOL.md §10.28`. "
             "R² compares the predicted action with the clean label on the held-out demonstration episodes, with the policy fed the "
             "recorded observations (teacher forcing) rather than those of its own rollouts. The response is the change of the "
             f"commanded x motion, summed over the first {steps_t} frames, when the hole estimate is moved by {shift_t} in x. A run is marked *collapsed* when its x and y R² are both below "
             + c.spec("collapse threshold on xy R² (set after the results, descriptive only)", COLLAPSE_R2, f"{COLLAPSE_R2:g}", "analysis/report.py")
             + " and its response is below "
             + c.spec("collapse threshold on the response, share of the shift (set after the results)", COLLAPSE_DX_FRAC,
                      f"{100 * COLLAPSE_DX_FRAC:g}%", "analysis/report.py")
             + " of the shift; these thresholds were set after seeing the results and only describe the table.\n")
    L.append(f"| Run | Success, σ = {prim} mm | R² x / y / z | Response to the hole shift | "
             "Final training loss / held-out validation loss | Collapsed |")
    L.append("|---|---|---|---|---|---|")
    for d in sorted(runs, key=lambda d: (POLICY_ORDER.index(d["policy"]), OBS_MODES.index(d["obs"]), d["seed"])):
        run = d["run"]
        cd = inp.cond(d["policy"], d["obs"], PRIMARY_SIGMA_MM)
        seeds = (cd or {}).get("seeds") or [0, 1, 2]
        succ = "n/a"
        if cd and d["seed"] in seeds:
            v = cd["per_seed_success"][seeds.index(d["seed"])]
            succ = c.add(f"success rate of {run}, σ = {prim} mm", v, pct(v), S, "per_seed_success")
        r2 = d["r2_per_axis"]
        src = d.get("train_metrics_file", inp.train_src)
        ftl, vls = d.get("final_train_loss"), d.get("val_loss")
        L.append("| " + " | ".join([
            f"`{run}`", succ,
            c.add(f"offline R² x: {run}", r2[0], _r3(r2[0]), D, "r2_per_axis[0]") + " / "
            + c.add(f"offline R² y: {run}", r2[1], _r3(r2[1]), D, "r2_per_axis[1]") + " / "
            + c.add(f"offline R² z: {run}", r2[2], _r3(r2[2]), D, "r2_per_axis[2]"),
            c.add(f"response to the hole shift: {run}", d["dx_change_sum_mm"], f"{d['dx_change_sum_mm']:+.3f} mm", D, "dx_change_sum_mm"),
            c.add(f"final training loss: {run}", ftl, f"{ftl:.4f}" if ftl is not None else "n/a", src, "final_train_loss") + " / "
            + c.add(f"held-out validation loss: {run}", vls, f"{vls:.4f}" if vls is not None else "n/a", src, "val_loss"),
            "yes" if run_collapsed(d) else "no",
        ]) + " |")
    L.append("")
    L.append("Training losses are on each policy's own scale (ACT: L1 plus a KL term; Diffusion Policy: noise-prediction MSE), so "
             "compare them only within a policy." + kl_note(inp, c) + "\n")
    L.append("</details>\n")
    return L
