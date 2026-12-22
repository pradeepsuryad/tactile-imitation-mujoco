"""Equality proof and speed measurement for the fast data path (docs/PROTOCOL.md §10.27).

Subcommands (run from the repo root, one process at a time)::

    python -m policies.fastdata.proof items  --dataset_root data/lerobot/_synth_touch [--out PROOF.json]
    python -m policies.fastdata.proof speed  --dataset_root data/lerobot/_synth_touch [--out PROOF.json]
    python -m policies.fastdata.proof loss-one --policy act --dataset_root ... --run_name _fd_x [--fast]
    python -m policies.fastdata.proof loss-compare --policy act --dataset_root ... \
        --run_ref _fd_ref --run_fast _fd_fast [--out PROOF.json]

``--out`` defaults to ``results/proofs/fastdata_proof.json`` (the committed proof; each call
replaces one entry of it).

Every dataset and DataLoader here is built by LeRobot's training script itself: the
LeRobot argument list comes from ``policies.train.build_lerobot_args`` (the same call
``policies.train`` makes), ``lerobot_train.main()`` is started with it, and the train
dataset is captured when ``make_train_eval_datasets`` returns. DataLoaders come from
``lerobot_train.make_dataloaders`` (LeRobot's sampler, collate and generator).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
# Scratch work (dataset captures); the proof itself is a committed results file.
SCRATCH = REPO_ROOT / "runs" / "_scratch" / "proofs"
PROOF_OUT = REPO_ROOT / "results" / "proofs" / "fastdata_proof.json"
POLICIES = ("act", "diffusion")


class _Captured(Exception):
    pass


def lerobot_args_for(policy: str, dataset_root: Path, out_dir: Path, steps: int = 20, seed: int = 0,
                     num_workers: int = 0) -> list[str]:
    from policies import train as T

    module = T.load_policy_config_module(policy)
    split = T.load_episode_split(dataset_root)
    batch = int(getattr(module, "BATCH_SIZE", T.DEFAULT_BATCH_SIZE))
    return T.build_lerobot_args(list(module.policy_cli_args()), dataset_root, split.train, out_dir,
                                out_dir.name, steps, batch, seed, device="cpu", num_workers=num_workers)


def capture(policy: str, dataset_root: Path) -> tuple[Any, Any]:
    """(cfg, train dataset) exactly as ``lerobot_train.main()`` creates them for this run."""
    import lerobot.scripts.lerobot_train as LT

    out_dir = SCRATCH / f"capture_{policy}_{dataset_root.name}_{os.getpid()}_{time.time_ns()}"
    args = lerobot_args_for(policy, dataset_root, out_dir)
    original = LT.make_train_eval_datasets
    box: dict[str, Any] = {}

    def grab(cfg: Any) -> Any:
        box["cfg"] = cfg
        box["ds"], box["eval"] = original(cfg)
        raise _Captured

    saved = sys.argv
    LT.make_train_eval_datasets = grab
    sys.argv = ["lerobot-train", *args]
    try:
        LT.main()
    except _Captured:
        pass
    finally:
        sys.argv = saved
        LT.make_train_eval_datasets = original
    if "ds" not in box:
        raise RuntimeError("training script did not reach dataset creation")
    if box["eval"] is not None:
        raise RuntimeError("unexpected eval split")
    return box["cfg"], box["ds"]


def make_loader(cfg: Any, dataset: Any, num_workers: int) -> Any:
    import lerobot.scripts.lerobot_train as LT

    cfg = copy.copy(cfg)
    cfg.num_workers = num_workers
    dims = LT.ParallelDims.from_config(cfg.parallelism, 1, "cpu")
    loader, _ = LT.make_dataloaders(cfg, dataset, None, 0, dims)
    return loader


def compare_items(ref: dict, fast: dict) -> str | None:
    """None if identical (key order, types, dtypes, shapes, values), else the first difference."""
    import torch

    if list(ref.keys()) != list(fast.keys()):
        return f"keys differ: {list(ref.keys())} vs {list(fast.keys())}"
    for key, a in ref.items():
        b = fast[key]
        if type(a) is not type(b):
            return f"{key}: type {type(a).__name__} vs {type(b).__name__}"
        if isinstance(a, torch.Tensor):
            if a.dtype != b.dtype:
                return f"{key}: dtype {a.dtype} vs {b.dtype}"
            if a.shape != b.shape:
                return f"{key}: shape {tuple(a.shape)} vs {tuple(b.shape)}"
            if a.device != b.device:
                return f"{key}: device {a.device} vs {b.device}"
            if not torch.equal(a, b):
                return f"{key}: values differ"
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                return f"{key}: length differs"
            for j, (x, y) in enumerate(zip(a, b)):
                if isinstance(x, torch.Tensor):
                    if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
                        return f"{key}[{j}] differs"
                elif x != y:
                    return f"{key}[{j}] differs"
        elif a != b:
            return f"{key}: {a!r} vs {b!r}"
    return None


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def _save(path: Path, section: str, key: str, value: Any) -> None:
    data = _load(path)
    data.setdefault(section, {})[key] = value
    data["lerobot_version"] = __import__("lerobot").__version__
    data["torch_version"] = __import__("torch").__version__
    data["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    data["host"] = platform.node()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def dataset_sha(dataset_root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(dataset_root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(dataset_root).as_posix().encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def cmd_items(args: argparse.Namespace) -> int:
    import torch

    from policies.fastdata import FastLeRobotDataset

    root = Path(args.dataset_root)
    ok_all = True
    for policy in POLICIES:
        cfg, ds = capture(policy, root)
        fast = FastLeRobotDataset(ds)
        n = len(ds)
        first: str | None = None
        n_checked = 0
        dtypes: dict[str, str] = {}
        pad_counts: dict[str, int] = {}
        for i in range(n):
            ref, got = ds[i], fast[i]
            diff = compare_items(ref, got)
            n_checked += 1
            if diff is not None:
                first = f"index {i}: {diff}"
                break
            if i == 0:
                dtypes = {k: (str(v.dtype) + str(list(v.shape))) if isinstance(v, torch.Tensor) else type(v).__name__
                          for k, v in ref.items()}
            for k, v in ref.items():
                if k.endswith("_is_pad"):
                    pad_counts[k] = pad_counts.get(k, 0) + int(v.any())
        # Batched path (__getitems__, what the DataLoader calls), consecutive chunks of 64.
        batch_diff = None
        if first is None:
            for lo in range(0, n, 64):
                idx = list(range(lo, min(n, lo + 64)))
                for j, (a, b) in enumerate(zip(ds.__getitems__(idx), fast.__getitems__(idx), strict=True)):
                    d = compare_items(a, b)
                    if d is not None:
                        batch_diff = f"index {idx[j]}: {d}"
                        break
                if batch_diff:
                    break
        # Whole epoch through LeRobot's own DataLoader (sampler, collate, generator), 0 and 2 workers.
        loader_results: dict[str, Any] = {}
        if first is None and batch_diff is None:
            for nw in (0, 2):
                la, lb = make_loader(cfg, ds, nw), make_loader(cfg, fast, nw)
                nb, ld = 0, None
                for ba, bb in zip(la, lb, strict=True):
                    ld = compare_items(ba, bb)
                    if ld is not None:
                        ld = f"batch {nb}: {ld}"
                        break
                    nb += 1
                loader_results[f"num_workers_{nw}"] = {"batches_compared": nb, "identical": ld is None,
                                                       "first_difference": ld}
                del la, lb
        identical = first is None and batch_diff is None and all(v["identical"] for v in loader_results.values())
        ok_all &= identical
        result = {
            "dataset_root": root.as_posix(), "dataset_sha256": dataset_sha(root), "rows": n,
            "train_episodes": len(ds.episodes) if ds.episodes is not None else ds.num_episodes,
            "delta_indices": {k: list(map(int, v)) for k, v in ds._ensure_reader().delta_indices.items()},
            "items_checked": n_checked, "items_identical": first is None, "first_difference": first,
            "getitems_identical": batch_diff is None if first is None else None, "getitems_first_difference": batch_diff,
            "dataloader_epoch": loader_results, "item_dtypes_shapes": dtypes,
            "items_with_padding": pad_counts, "identical": identical,
        }
        print(f"[proof] items {policy} {root.name}: identical={identical} ({n_checked} items) {first or batch_diff or ''}")
        _save(Path(args.out), "a_items", f"{policy}:{root.name}", result)
    return 0 if ok_all else 1


def _time_loader(loader: Any, n_batches: int) -> dict[str, Any]:
    """Steady-state batch rate, and separately the cost of starting each epoch's iterator.

    LeRobot's loop re-iterates the DataLoader at every epoch (``cycle``), so with workers each
    epoch pays a worker start-up; it is reported as ``epoch_start_s`` and excluded from the rate.
    """
    steady, starts = 0.0, []
    done = 0
    while done < n_batches:
        t = time.perf_counter()
        it = iter(loader)
        try:
            next(it)
        except StopIteration:
            break
        starts.append(time.perf_counter() - t)
        while done < n_batches:
            t = time.perf_counter()
            try:
                next(it)
            except StopIteration:
                break
            steady += time.perf_counter() - t
            done += 1
        del it
    bs = loader.batch_size
    return {"batches_timed": done, "seconds": round(steady, 4), "batches_per_s": round(done / steady, 2),
            "ms_per_batch": round(1000 * steady / done, 3), "us_per_item": round(1e6 * steady / (done * bs), 2),
            "epoch_start_s": [round(x, 3) for x in starts]}


def cmd_speed(args: argparse.Namespace) -> int:
    import torch

    from policies.fastdata import FastLeRobotDataset

    torch.set_num_threads(args.threads)
    root = Path(args.dataset_root)
    for policy in POLICIES:
        cfg, ds = capture(policy, root)
        t0 = time.perf_counter()
        fast = FastLeRobotDataset(ds)
        preload = time.perf_counter() - t0
        res: dict[str, Any] = {"dataset_root": root.as_posix(), "rows": len(ds), "batch_size": cfg.batch_size,
                               "torch_threads": args.threads, "preload_s": round(preload, 3),
                               "fast_bytes": fast.nbytes, "cpu": platform.processor() or platform.machine(),
                               "note": "no model; steady-state rate excludes the first batch of each epoch (iterator/worker start, listed in epoch_start_s); WSL2 on the dev laptop"}
        for nw in (0, 2):
            for name, d in (("lerobot", ds), ("fast", fast)):
                n = args.batches
                res[f"{name}_nw{nw}"] = _time_loader(make_loader(cfg, d, nw), n)
            res[f"speedup_nw{nw}"] = round(res[f"fast_nw{nw}"]["batches_per_s"] / res[f"lerobot_nw{nw}"]["batches_per_s"], 1)
        print(f"[proof] speed {policy} {root.name}: " + json.dumps(res))
        _save(Path(args.out), "c_speed", f"{policy}:{root.name}", res)
    return 0


def cmd_loss_one(args: argparse.Namespace) -> int:
    """One short CPU run through ``policies.train.main``, with or without the fast dataset."""
    import lerobot.scripts.lerobot_train as LT

    from policies import fastdata
    from policies import train as T

    argv = ["--policy", args.policy, "--obs", "touch", "--seed", str(args.seed), "--steps", str(args.steps),
            "--threads", str(args.threads), "--dataset_root", args.dataset_root, "--run_name", args.run_name]
    with fastdata.patched(LT, enabled=args.fast):
        rc = T.main(argv)
    if args.fast and not fastdata.LAST_INFO:
        print("[proof] fast path was not used", file=sys.stderr)
        return 2
    return rc


def _weights_sha(run_dir: Path) -> str | None:
    files = sorted((run_dir / "checkpoints" / "last" / "pretrained_model").glob("*.safetensors"))
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def cmd_loss_compare(args: argparse.Namespace) -> int:
    from policies import train as T

    ref_dir, fast_dir = T.resolve_run_dir(args.run_ref), T.resolve_run_dir(args.run_fast)
    ref, fast = T.load_checkpoint_trace(ref_dir), T.load_checkpoint_trace(fast_dir)
    la, lb = ref["loss"], fast["loss"]
    per_step = [{"step": i + 1, "ref": a.hex(), "fast": b.hex(), "equal": a == b} for i, (a, b) in enumerate(zip(la, lb))]
    terms_equal = ref.get("terms") == fast.get("terms")
    w_ref, w_fast = _weights_sha(ref_dir), _weights_sha(fast_dir)
    identical = len(la) == len(lb) == args.steps and all(p["equal"] for p in per_step) and terms_equal
    res = {"dataset_root": args.dataset_root, "steps": len(la), "losses_bit_identical": identical,
           "loss_terms_identical": terms_equal, "losses_ref": la, "per_step_hex": per_step,
           "final_weights_sha256_ref": w_ref, "final_weights_sha256_fast": w_fast,
           "final_weights_identical": w_ref is not None and w_ref == w_fast,
           "path": "policies.train.main (in-process lerobot_train.main), CPU, num_workers 0; fast run with "
                   "policies.fastdata.patched(lerobot_train)"}
    print(f"[proof] loss {args.policy}: bit-identical={identical} weights-identical={res['final_weights_identical']}")
    _save(Path(args.out), "b_loss", f"{args.policy}:{Path(args.dataset_root).name}", res)
    return 0 if identical else 1


def main(argv: list[str] | None = None) -> int:
    os.chdir(REPO_ROOT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("items", "speed"):
        s = sub.add_parser(name)
        s.add_argument("--dataset_root", required=True)
        s.add_argument("--out", default=str(PROOF_OUT))
        s.add_argument("--threads", type=int, default=2)
        s.add_argument("--batches", type=int, default=200)
    s = sub.add_parser("loss-one")
    s.add_argument("--policy", choices=POLICIES, required=True)
    s.add_argument("--dataset_root", required=True)
    s.add_argument("--run_name", required=True)
    s.add_argument("--fast", action="store_true")
    s.add_argument("--steps", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--threads", type=int, default=2)
    s = sub.add_parser("loss-compare")
    s.add_argument("--policy", choices=POLICIES, required=True)
    s.add_argument("--dataset_root", required=True)
    s.add_argument("--run_ref", required=True)
    s.add_argument("--run_fast", required=True)
    s.add_argument("--steps", type=int, default=20)
    s.add_argument("--out", default=str(PROOF_OUT))
    a = p.parse_args(argv)
    return {"items": cmd_items, "speed": cmd_speed, "loss-one": cmd_loss_one,
            "loss-compare": cmd_loss_compare}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
