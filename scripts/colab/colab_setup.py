"""Install the training stack on a Colab runtime without replacing Colab's CUDA torch.

Usage (on Colab, inside the extracted bundle)::

    python scripts/colab/colab_setup.py --out /content/drive/MyDrive/tactile-il/out [--smoke]

1. Writes a pip constraints file pinning the installed ``torch``, ``torchvision`` and
   ``torchaudio`` to their current versions.
2. ``pip install -r colab/requirements-colab.txt -c <constraints>``.
3. Records the resulting versions, ``pip check`` output, CUDA availability and GPU name in
   ``<out>/colab_env.json``.
4. With ``--smoke``: a 20-step scratch run (``_colab_smoke``, ACT touch, CUDA) to prove the
   training path imports and runs. It writes nothing to ``results/``.

Run it with ``!python ...`` (a subprocess), so the notebook's own Python never holds an old
numpy in memory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import KEY_PACKAGES, REPO_ROOT, atomic_write_json, package_versions, utc_now  # noqa: E402

KEEP = ("torch", "torchvision", "torchaudio")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--repo", default=str(REPO_ROOT))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip_install", action="store_true")
    args = p.parse_args(argv)
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    before = package_versions(KEEP)
    record: dict = {"created_utc": utc_now(), "before": before}
    if not args.skip_install:
        constraints = out / "colab_constraints.txt"
        constraints.write_text("".join(f"{k}=={v}\n" for k, v in before.items() if v and k != "python"))
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(repo / "colab" / "requirements-colab.txt"),
               "-c", str(constraints)]
        print(" ".join(cmd), flush=True)
        res = subprocess.run(cmd)
        record["pip_install_exit"] = res.returncode
        if res.returncode != 0:
            atomic_write_json(out / "colab_env.json", record)
            print("[colab_setup] pip install failed", file=sys.stderr)
            return 1
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    probe = subprocess.run([sys.executable, "-c", (
        "import json,torch,lerobot;"
        "print(json.dumps({'cuda':torch.cuda.is_available(),"
        "'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
        "'torch_cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version()}))")],
        capture_output=True, text=True)
    after = subprocess.run([sys.executable, "-c", (
        "import sys,json;sys.path.insert(0,'scripts/colab');from common import package_versions,KEY_PACKAGES;"
        "print(json.dumps(package_versions(KEY_PACKAGES)))")], capture_output=True, text=True, cwd=repo)
    record.update(
        pip_check=check.stdout.strip().splitlines(),
        torch_probe=json.loads(probe.stdout) if probe.returncode == 0 else {"error": probe.stderr[-2000:]},
        versions=json.loads(after.stdout) if after.returncode == 0 else {"error": after.stderr[-2000:]},
        torch_unchanged=None,
    )
    if isinstance(record["versions"], dict) and "torch" in record["versions"]:
        record["torch_unchanged"] = record["versions"]["torch"] == before["torch"]
    if args.smoke:
        cmd = [sys.executable, "-m", "policies.train", "--policy", "act", "--obs", "touch", "--seed", "0",
               "--steps", "20", "--threads", "2", "--device", "auto", "--run_name", "_colab_smoke"]
        res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": str(repo), "HF_HUB_OFFLINE": "1"})
        record["smoke"] = {"exit": res.returncode, "tail": res.stdout[-1500:] + res.stderr[-1500:]}
    atomic_write_json(out / "colab_env.json", record)
    print(json.dumps({k: record.get(k) for k in ("torch_probe", "torch_unchanged", "pip_check")}, indent=2))
    if args.smoke:
        print(f"smoke exit {record['smoke']['exit']}")
    ok = record.get("torch_probe", {}).get("cuda") and record.get("torch_unchanged") is not False
    ok = ok and (not args.smoke or record["smoke"]["exit"] == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
