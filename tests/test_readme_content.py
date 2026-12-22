"""README content and rendering (analysis/report.py), on the committed README and on the synthetic fixtures.

The committed README must render on GitHub as written: every collapsed block closes, every link and
image target exists, every in-page link matches a heading, and the diagram is a plain flowchart. The
Colab steps must name only commands and flags the scripts and the Makefile define. A fixture build
checks the sections the generator always writes. The unit tests cover the number
formatting, the timing lookup and the checks behind sentences that state facts (the expert's use of
the taxels, the discordant pairs).
"""
from __future__ import annotations

import importlib
import json
import re
import shutil
import uuid
from pathlib import Path

import pytest

from tests.helpers import require

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "analysis" / "fixtures"
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
MERMAID_EDGE = re.compile(r'^\s+\w+(\["[^"\]]*"\])? --> \w+(\["[^"\]]*"\])?$')


# ---- rendering checks ---------------------------------------------------------------------------

def _slug(heading: str) -> str:
    """GitHub's heading anchor: lower case, characters other than letters, digits, spaces, hyphens and
    underscores removed, spaces replaced by hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _without_code(md: str) -> str:
    text = re.sub(r"```.*?```", "", md, flags=re.S)
    return re.sub(r"`[^`\n]*`", "", text)


def _anchors(md: str) -> set[str]:
    seen: dict[str, int] = {}
    out = set()
    for line in re.sub(r"```.*?```", "", md, flags=re.S).splitlines():
        m = re.match(r"^#{1,6} (.+?)\s*$", line)
        if m:
            slug = _slug(m.group(1))
            n = seen.get(slug, 0)
            out.add(slug if n == 0 else f"{slug}-{n}")
            seen[slug] = n + 1
    return out


def rendering_problems(md: str, roots: list[Path], ordered_lists: bool = False) -> list[str]:
    """What would render wrongly on GitHub: unbalanced or malformed <details>, missing link or image
    targets, in-page links without a heading, and a diagram that is not a plain flowchart. Ordered lists
    are refused unless allowed: the README number audit reads list numbers as numbers."""
    bad: list[str] = []
    lines = md.splitlines()
    depth = 0
    for i, line in enumerate(lines):
        if line.strip() == "<details>":
            depth += 1
            if i and lines[i - 1].strip():
                bad.append(f"line {i + 1}: <details> does not start a block")
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if not (nxt.startswith("<summary>") and nxt.rstrip().endswith("</summary>")):
                bad.append(f"line {i + 1}: <details> without a one-line <summary>")
            elif i + 2 < len(lines) and lines[i + 2].strip():
                bad.append(f"line {i + 3}: no blank line after </summary>")
        elif line.strip() == "</details>":
            depth -= 1
            if depth < 0:
                bad.append(f"line {i + 1}: </details> without <details>")
            if i and lines[i - 1].strip():
                bad.append(f"line {i + 1}: no blank line before </details>")
    if depth > 0:
        bad.append(f"{depth} <details> block(s) not closed")
    anchors = _anchors(md)
    prose = _without_code(md)
    for target in LINK.findall(prose):
        if target.startswith(("http://", "https://")):
            continue
        if target.startswith("#"):
            if target[1:] not in anchors:
                bad.append(f"in-page link {target} matches no heading")
            continue
        path = target.split("#", 1)[0]
        if not any((root / path).exists() for root in roots):
            bad.append(f"link or image target {target} does not exist")
    for line in prose.splitlines() if not ordered_lists else []:
        if re.match(r"^\s*\d+\. ", line):
            bad.append(f"ordered list item: {line.strip()[:60]}")
    for block in re.findall(r"```mermaid\n(.*?)```", md, flags=re.S):
        rows = block.strip("\n").splitlines()
        if not rows or rows[0].strip() != "flowchart LR":
            bad.append("mermaid block does not start with 'flowchart LR'")
        bad.extend(f"mermaid line is not a plain edge: {r.strip()}" for r in rows[1:] if not MERMAID_EDGE.match(r))
    if "[[NEW" in md:
        bad.append("a draft placeholder ([[NEW) is left in the text")
    return bad


def test_committed_readme_renders():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert rendering_problems(readme, [REPO]) == []
    assert "```mermaid" in readme


def test_colab_readme_renders():
    text = (REPO / "colab" / "README.md").read_text(encoding="utf-8")
    assert rendering_problems(text, [REPO / "colab"], ordered_lists=True) == []


def _script_flags(script: Path) -> set[str]:
    return set(re.findall(r'add_argument\(\s*"(--\w+)"', script.read_text(encoding="utf-8")))


def test_colab_steps_match_the_scripts_and_the_makefile(monkeypatch):
    """The Colab steps name only make targets the Makefile has and flags the scripts accept, and the
    queue settings they describe are the parser's defaults."""
    text = (REPO / "colab" / "README.md").read_text(encoding="utf-8")
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([\w-]+):", makefile, flags=re.M))
    used = set(re.findall(r"(?:^|`)make ([\w-]+)", text, flags=re.M))
    assert used and used <= targets, used - targets
    scripts = {p.name: _script_flags(p) for p in (REPO / "scripts" / "colab").glob("*.py")}
    every_flag = set().union(*scripts.values())
    for line in text.splitlines():
        m = re.search(r"scripts/colab/(\w+\.py)", line)
        if m:
            assert m.group(1) in scripts, line
        allowed, rest = (scripts[m.group(1)], line[m.end():]) if m else (every_flag, line)
        for flag in re.findall(r"(?<![\w-])--\w+", rest):
            assert flag in allowed, (flag, line)
    tar = re.search(r"^COLAB_TAR \?= (\S+)$", makefile, flags=re.M)
    assert tar and f"import_results.py --tar {tar.group(1)}`" in text
    monkeypatch.syspath_prepend(str(REPO / "scripts" / "colab"))
    args = importlib.import_module("run_queue").parse_args(["--out", "unused"])
    assert (args.status_every, args.num_workers, args.fast_data) == (10.0, 0, True)


def test_committed_readme_leads_with_the_answer():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    marks = ["# Does touch help imitation-learned peg insertion?", "**Answer.**", "| Policy | σ | With touch |",
             "**How far to trust it**", "**What this study shows**", "**What it does not show**", "## Contents"]
    pos = [readme.find(m) for m in marks]
    assert -1 not in pos and pos == sorted(pos), dict(zip(marks, pos))
    top = readme[:pos[-1]]
    assert not re.search(r"^## ", top, flags=re.M)   # nothing but the summary before the contents


# ---- a fixture build ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fixture_base(tmp_path_factory):
    if not (FIX / "results" / "train" / "colab_import.json").exists():
        pytest.skip("fixtures predate the Colab fields; run python -m analysis.make_fixtures")
    base = tmp_path_factory.mktemp("readme_fixture_base")
    shutil.copytree(FIX / "results", base / "results")
    shutil.copytree(FIX / "data", base / "data")
    return base


@pytest.fixture()
def fixture_copy(fixture_base, tmp_path):
    shutil.copytree(fixture_base / "results", tmp_path / "results")
    shutil.copytree(fixture_base / "data", tmp_path / "data")
    return tmp_path


@pytest.fixture(scope="module")
def fixture_build(fixture_base):
    mr = require("analysis.make_report")
    out = REPO / "runs" / "_scratch" / "report_tests" / f"readme_{uuid.uuid4().hex[:8]}"   # the guard allows only here
    args = ["--results_dir", str(fixture_base / "results"), "--data_dir", str(fixture_base / "data"),
            "--traces_dir", str(FIX / "traces"), "--video", "none", "--strict", "--out_dir", str(out)]
    try:
        assert mr.main(args) == 0
        yield (out / "README.md").read_text(encoding="utf-8"), (out / "docs" / "REPORT.md").read_text(encoding="utf-8"), out
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_fixture_readme_sections_and_rendering(fixture_build):
    readme, _report_md, out = fixture_build
    for heading in ("## Contents", "## Question and decision rule", "## How the study works", "## Setup", "## Method",
                    "## Results", "### Success rates", "### Paired comparisons: touch minus no touch", "### Time and force",
                    "### Failure modes and search paths", "## Limitations and scope", "## Deviations from plan", "## Compute",
                    "## How to reproduce", "## Repository layout", "## Where the numbers come from", "## References"):
        assert f"\n{heading}\n" in readme, heading
    assert "**Answer.**" in readme and "Mean peak wrist force, sustained" in readme
    assert rendering_problems(readme, [out, REPO]) == []
    after = readme.split("## Contents\n", 1)[1]
    listed = re.findall(r"^- \[([^\]]+)\]", after.split("\n## ", 1)[0], flags=re.M)
    headings = re.findall(r"^## (.+)$", re.sub(r"```.*?```", "", after, flags=re.S), flags=re.M)
    assert listed == headings   # the contents list every section, in order


def test_fixture_deviation_states_the_expert_facts(fixture_build):
    readme, _report_md, _out = fixture_build
    item = next(line for line in readme.splitlines() if line.startswith("- **Scripted expert details.**"))
    assert "reads only what the touch policies can read" in item
    assert "that stop never fired in the 240 demonstrations" in item
    assert "pad imbalance, exists in the code but is switched off" in item


def test_reference_years_are_listed_as_cited_works(fixture_build):
    readme, report_md, _out = fixture_build
    report = require("analysis.report")
    refs = readme.split("\n## References\n", 1)[1]
    assert len(re.findall(r"^- ", refs, flags=re.M)) == len(report.REFERENCES)
    cited = report_md.split("## Cited works", 1)[1].split("\n## ", 1)[0]
    for key, _text, year, _source in report.REFERENCES:
        assert f"| publication year: {key} | {year}" in cited


# ---- unit checks ----------------------------------------------------------------------------------

def test_sci_format_and_audit():
    claims = require("analysis.claims")
    assert claims.sci(8.838e-07) == "8.8 × 10⁻⁷"
    assert claims.sci(2.562e-06) == "2.6 × 10⁻⁶"
    assert claims.sci(31.4) == "3.1 × 10¹" and claims.sci(None) == "n/a"
    c = claims.Claims()
    text = "between " + c.add("kl", 8.838e-07, claims.sci(8.838e-07), "src", "how") + "."
    assert claims.audit_numbers(text, c) == []
    assert len(claims.audit_numbers(text, claims.Claims())) == 2   # mantissa and base, without the claim


def test_reference_years_are_claims_not_exemptions():
    report, claims = require("analysis.report"), require("analysis.claims")
    c = claims.Claims()
    text = "\n".join(report.references_section(c))
    assert claims.audit_numbers(text, c) == []
    assert len(claims.audit_numbers(text, claims.Claims(), report.RULE_PHRASES)) == len(report.REFERENCES)
    assert sum(r.kind == "reference" for r in c.rows) == len(report.REFERENCES)


def test_github_anchors():
    report = require("analysis.report")
    assert report.gh_anchor("Key finding: ACT without touch failed to train") == "#key-finding-act-without-touch-failed-to-train"
    assert report.gh_anchor("Paired comparisons: touch minus no touch") == "#paired-comparisons-touch-minus-no-touch"
    assert report.gh_anchor("What the result says about touch") == "#what-the-result-says-about-touch"


def test_timing_entry_must_cover_every_record_file(tmp_path):
    load = require("analysis.load")
    ev = tmp_path / "eval"
    ev.mkdir()
    for name in ("a_sigma2.jsonl", "b_sigma2.jsonl"):
        (ev / name).write_text("{}\n")
    partial = {"files_written": ["a_sigma2.jsonl"], "episodes": 2, "wall_s": 1.0, "workers": 1}
    full = {"files_written": ["results/eval/a_sigma2.jsonl", "results/eval/b_sigma2.jsonl"], "episodes": 2, "wall_s": 5.0,
            "workers": 2}
    (ev / "timing.json").write_text(json.dumps([partial, full]))
    assert load.load_timing(tmp_path, 2)["wall_s"] == 5.0
    assert load.load_timing(tmp_path, 3) is None            # another number of records
    (ev / "timing.json").write_text(json.dumps([partial]))
    assert load.load_timing(tmp_path, 2) is None            # no entry wrote every file


def _inputs(root: Path):
    return require("analysis.load").load_inputs(root / "results", root / "data", root / "traces")


def test_expert_facts_are_checked(fixture_copy):
    report = require("analysis.report")
    raw_path = fixture_copy / "data" / "raw" / "summary.json"
    raw = json.loads(raw_path.read_text())
    raw["episodes"] = [{"phase_steps": {"SEARCH": 40, "INSERT": 20, "DONE": 0}, "final_phase": "INSERT"}]
    raw_path.write_text(json.dumps(raw))
    inp = _inputs(fixture_copy)
    report.expert_checks(inp)
    assert inp.problems == []
    assert report.expert_facts(inp) == {"cue_off": True, "lost_peg_fired": False}

    raw["expert_params"]["contact_taxel_cue"] = True
    raw["episodes"][0]["phase_steps"]["DONE"] = 3
    raw_path.write_text(json.dumps(raw))
    inp = _inputs(fixture_copy)
    report.expert_checks(inp)
    assert any("contact_taxel_cue" in p for p in inp.problems)
    assert any("lost-peg stop" in p for p in inp.problems)


def test_discordant_pairs_must_match_the_successes(fixture_copy):
    report = require("analysis.report")
    claims = require("analysis.claims")
    summary_path = fixture_copy / "results" / "summary.json"
    summary = json.loads(summary_path.read_text())
    inp = _inputs(fixture_copy)
    for cmp in summary["comparisons"]:
        t = {(e["seed"], e["eval_seed"]): e["success"] for e in inp.eps(cmp["policy"], "touch", cmp["sigma_mm"])}
        n = {(e["seed"], e["eval_seed"]): e["success"] for e in inp.eps(cmp["policy"], "notouch", cmp["sigma_mm"])}
        cmp["touch_only_success"] = sum(1 for key in t if t[key] and not n[key])
        cmp["notouch_only_success"] = sum(1 for key in t if n[key] and not t[key])
        cmp["n_pairs"] = len(t)
    summary_path.write_text(json.dumps(summary))

    def sentence():
        inp = _inputs(fixture_copy)
        c = claims.Claims()
        k, k_src = report.task_constants(require_module=False)
        x = report._readme_context(inp, c, k, k_src)
        return report.discordant_sentence(inp, c, x), inp

    text, inp = sentence()
    assert "These discordant pairs are what the McNemar test uses." in text
    assert not any("touch_only_success" in p for p in inp.problems)

    summary["comparisons"][0]["touch_only_success"] += 1
    summary_path.write_text(json.dumps(summary))
    _text, inp = sentence()
    assert any("touch_only_success - notouch_only_success" in p for p in inp.problems)
