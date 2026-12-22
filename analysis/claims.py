"""Claims registry: every number the README prints is registered here with its source file.

`Claims.add` returns the display string, so the text can only contain a number that has a
row in docs/REPORT.md. `audit_numbers` then scans the finished README for numeric tokens
that no registered claim accounts for.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Claim:
    claim: str
    shown: str
    raw: object
    source: str
    how: str
    kind: str = "measured"   # "measured" (results/ or data/), "spec" (task constant) or "reference" (a cited work)


class Claims:
    def __init__(self) -> None:
        self.rows: list[Claim] = []
        self._seen: set[tuple[str, str]] = set()

    def add(self, claim: str, raw: object, shown: str, source: str, how: str, kind: str = "measured") -> str:
        key = (claim, shown)
        if key not in self._seen:
            self._seen.add(key)
            self.rows.append(Claim(claim=claim, shown=shown, raw=raw, source=source, how=how, kind=kind))
        return shown

    def spec(self, claim: str, raw: object, shown: str, source: str) -> str:
        return self.add(claim, raw, shown, source, "task constant, not a measurement", kind="spec")

    def table(self, kind: str) -> str:
        rows = [r for r in self.rows if r.kind == kind]
        lines = ["| claim | value | source file | how computed |", "|---|---|---|---|"]
        for r in rows:
            raw = "" if isinstance(r.raw, str) or r.raw is None else f" (raw: `{r.raw}`)"
            lines.append(f"| {r.claim} | {r.shown}{raw} | `{r.source}` | {r.how} |")
        return "\n".join(lines)


# ---- number formatting (display only; verdicts are always taken from the raw values) --------

def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


def pct_ci(ci) -> str:
    return "n/a" if ci is None else f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def _pp(x: float) -> str:
    """Percentage points with a sign. Uses more decimals when one decimal would hide the sign."""
    v = 100.0 * x
    if abs(v) < 1e-9:   # floating-point residue of an exact zero difference
        v = 0.0
    s = f"{v:+.1f}"
    if v != 0 and float(s) == 0:
        s = f"{v:+.3f}"
    return s


def pp(x: float | None) -> str:
    return "n/a" if x is None else f"{_pp(x)} pp"


def pp_ci(ci) -> str:
    return "n/a" if ci is None else f"[{_pp(ci[0])}, {_pp(ci[1])}] pp"


def pval(p: float | None) -> str:
    if p is None:
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def secs(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f} s"


def newtons(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1f} N"


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x: float | None) -> str:
    """Two significant digits with a superscript exponent, e.g. `8.8 × 10⁻⁷`. The audit reads the
    mantissa and the base 10 as numbers; superscript digits are not decimal digits, so the exponent is
    part of the shown text only."""
    if x is None:
        return "n/a"
    mantissa, exponent = f"{float(x):.1e}".split("e")
    return f"{mantissa} × 10{str(int(exponent)).translate(_SUPERSCRIPT)}"


# ---- README number audit ----------------------------------------------------------------------

_NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


def _tokens(text: str) -> list[str]:
    return [t.lstrip("+-").replace(",", "") for t in _NUM.findall(text)]


def audit_numbers(markdown: str, claims: Claims, rule_phrases: tuple[str, ...] = ()) -> list[str]:
    """Numeric tokens in the prose that no claim accounts for. Code spans, code blocks, link
    targets and HTML comments are skipped (commands are built from claims in code); headings,
    list text and image alt text are checked. `rule_phrases` are exact fixed-rule wordings (for
    example "both arms are at 0% or both at 100%"); only those exact strings are exempt, so the
    same number elsewhere still needs a claim. Publication years are not exempt: they are claims
    of kind "reference"."""
    allowed: set[str] = set()
    for r in claims.rows:
        allowed.update(_tokens(r.shown))
    for phrase in rule_phrases:
        markdown = markdown.replace(phrase, " ")
    text = re.sub(r"```.*?```", " ", markdown, flags=re.S)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    bad: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        for tok in _tokens(line):
            if tok not in allowed:
                bad.append(f"line {n}: '{tok}' in: {line.strip()[:110]}")
    return bad
