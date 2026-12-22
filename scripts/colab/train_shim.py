"""Run ``policies.train`` unchanged, plus a progress file for the Colab queue.

Usage::

    python scripts/colab/train_shim.py --progress_file PATH -- <policies.train arguments>

The shim wraps LeRobot's ``update_policy`` with an observer that records the step number
and the latest loss and writes them to ``PATH`` (JSON, atomically) at most every few
seconds. It changes nothing in the computation: the wrapped function is called with the
same arguments and its return value is passed through untouched. ``policies.train`` wraps
``update_policy`` again for its own timing, and calls this observer inside.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

WRITE_EVERY_S = 5.0
RATE_WINDOW_S = 60.0


def _write(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


def install_progress_observer(progress_file: Path) -> None:
    import lerobot.scripts.lerobot_train as lerobot_train

    original = lerobot_train.update_policy
    state = {"last_write": 0.0, "history": [], "first_step": None}
    progress_file.parent.mkdir(parents=True, exist_ok=True)

    def observed_update(train_metrics, *args, **kwargs):  # same signature, passed through
        out = original(train_metrics, *args, **kwargs)
        try:
            step = int(getattr(train_metrics, "steps", 0)) + 1  # the tracker counts after this call
            now = time.time()
            if state["first_step"] is None:
                state["first_step"] = step
            hist = state["history"]
            hist.append((now, step))
            while len(hist) > 2 and now - hist[0][0] > RATE_WINDOW_S:
                hist.pop(0)
            if now - state["last_write"] >= WRITE_EVERY_S or step == state["first_step"]:
                rate = (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0]) if len(hist) > 1 and \
                    hist[-1][0] > hist[0][0] else None
                loss = getattr(getattr(out[0], "loss", None), "val", None)
                _write(progress_file, {"step": step, "loss": float(loss) if loss is not None else None,
                                       "steps_per_s": rate, "time": now, "pid": os.getpid(),
                                       "first_step_this_session": state["first_step"]})
                state["last_write"] = now
        except Exception:  # noqa: BLE001 - progress reporting must never affect training
            pass
        return out

    lerobot_train.update_policy = observed_update


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv or argv[0] != "--progress_file":
        print("usage: train_shim.py --progress_file PATH -- <policies.train args>", file=sys.stderr)
        return 2
    sep = argv.index("--")
    progress_file = Path(argv[1])
    train_args = argv[sep + 1:]
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from policies import train  # noqa: E402  (sets its thread budget before importing torch)

    # policies.train sets OMP/MKL threads and CUBLAS_WORKSPACE_CONFIG before it imports torch.
    # Importing LeRobot here would import torch first, so the observer is installed lazily:
    # train.run_lerobot_training imports lerobot_train at call time, and we hook that import.
    original_run = train.run_lerobot_training

    def run_with_observer(*args, **kwargs):
        install_progress_observer(progress_file)
        return original_run(*args, **kwargs)

    train.run_lerobot_training = run_with_observer
    return int(train.main(train_args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
