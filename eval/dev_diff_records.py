"""Development helper: show how the per-episode records of two evaluation folders differ.

    python -m eval.dev_diff_records DIR_A DIR_B

Exit code 0 when every record is identical, 1 otherwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    a_dir, b_dir = Path(argv[0]) / "eval", Path(argv[1]) / "eval"
    n_diff = n_total = 0
    for a_path in sorted(a_dir.glob("*.jsonl")):
        b_path = b_dir / a_path.name
        if not b_path.exists():
            print(f"{a_path.name}: missing in {b_dir}")
            n_diff += 1
            continue
        a = [json.loads(x) for x in a_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        b = [json.loads(x) for x in b_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for ra, rb in zip(a, b):
            n_total += 1
            keys = [k for k in ra if ra.get(k) != rb.get(k)]
            if keys:
                n_diff += 1
                print(f"{a_path.name} seed {ra['eval_seed']}: " + "; ".join(f"{k}: {ra[k]!r} vs {rb.get(k)!r}" for k in keys))
    print(f"{n_diff} of {n_total} records differ")
    return 1 if n_diff else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
