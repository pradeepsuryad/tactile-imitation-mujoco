"""Side-by-side demo video: several trained runs on the same evaluation episode, rendered in MuJoCo.

    MUJOCO_GL=egl python -m analysis.demo_video                     # defaults below -> media/demo.mp4, media/demo.gif
    MUJOCO_GL=egl python -m analysis.demo_video --eval_seed 10000 --sigma_mm 2 --runs diffusion_touch_s0 diffusion_notouch_s0

The episode is fixed by a rule set after the evaluation: the first evaluation seed (10000) at the primary
noise level (2 mm), training seed 0. Each panel is labelled with the run name and the outcome of
this replay, and the replay is compared with the run's evaluation record (success and step count);
the comparison is written to media/demo_meta.json. A panel whose episode has ended holds its last frame.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from analysis.load import REPO_ROOT, read_jsonl
from analysis.video import _font

DEFAULT_RUNS = ("diffusion_touch_s0", "diffusion_notouch_s0", "act_notouch_s0")
PW, PH, LABEL = 400, 300, 58
RENDER_EVERY = 2


def eval_record(run: str, sigma_mm: float, eval_seed: int) -> dict | None:
    path = REPO_ROOT / "results" / "eval" / f"{run}_sigma{sigma_mm:g}.jsonl"
    if not path.exists():
        return None
    return next((r for r in read_jsonl(path) if int(r["eval_seed"]) == eval_seed), None)


def replay(run: str, sigma_mm: float, eval_seed: int) -> tuple[list[np.ndarray], dict]:
    from analysis.rollouts import rollout
    from policies.infer import PolicyRunner

    obs_mode = "touch" if "_touch_" in run else "notouch"
    actor = PolicyRunner(str(REPO_ROOT / "runs" / run), obs_mode=obs_mode, device="cpu")
    frames: list[np.ndarray] = []
    tr = rollout(actor, eval_seed, sigma_mm, render=True, on_frame=lambda f, *_: frames.append(np.asarray(f)[..., :3].copy()),
                 render_every=RENDER_EVERY)
    if not frames:
        raise RuntimeError("no frames rendered (set MUJOCO_GL=egl)")
    rec = eval_record(run, sigma_mm, eval_seed)
    meta = {"run": run, "obs": obs_mode, "eval_seed": eval_seed, "sigma_mm": sigma_mm, "success": tr["success"],
            "steps": tr["steps"], "final_depth_mm": round(1000 * float(tr["depth_m"][-1]), 2),
            "eval_record": None if rec is None else {"success": rec["success"], "steps": rec["steps"],
                                                     "failure_mode": rec.get("failure_mode"), "file": f"results/eval/{run}_sigma{sigma_mm:g}.jsonl"},
            "matches_eval_record": bool(rec is not None and bool(rec["success"]) == tr["success"] and int(rec["steps"]) == tr["steps"]),
            "frames": len(frames)}
    return frames, meta


def panel(frame: np.ndarray, meta: dict, done: bool, t_s: float) -> Image.Image:
    img = Image.fromarray(frame).resize((PW, PH), Image.BILINEAR)
    canvas = Image.new("RGB", (PW, PH + LABEL), (25, 25, 25))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((8, PH + 6), meta["run"], fill=(255, 255, 255), font=_font(17))
    if done:
        ok = meta["success"]
        mode = (meta.get("eval_record") or {}).get("failure_mode")
        txt = f"SUCCESS after {meta['steps'] / 20:.2f} s" if ok else "FAILED" + (f" ({mode.replace('_', ' ')})" if mode and mode != "none" else "")
        d.text((8, PH + 32), txt, fill=(90, 220, 120) if ok else (240, 90, 90), font=_font(15))
    else:
        d.text((8, PH + 32), f"t = {t_s:.1f} s", fill=(190, 190, 190), font=_font(15))
    return canvas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    ap.add_argument("--eval_seed", type=int, default=10000)
    ap.add_argument("--sigma_mm", type=float, default=2.0)
    ap.add_argument("--out_dir", default=str(REPO_ROOT / "media"))
    args = ap.parse_args(argv)
    import torch
    torch.set_num_threads(2)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips, metas = [], []
    for run in args.runs:
        frames, meta = replay(run, args.sigma_mm, args.eval_seed)
        clips.append(frames)
        metas.append(meta)
        print(json.dumps(meta), flush=True)
    n = max(len(c) for c in clips)
    hold = 20
    title_h = 34
    W = PW * len(clips)
    composed = []
    for i in range(n + hold):
        canvas = Image.new("RGB", (W, PH + LABEL + title_h), (15, 15, 15))
        d = ImageDraw.Draw(canvas)
        d.text((8, 8), f"Same evaluation episode for every panel: eval seed {args.eval_seed}, hole-estimate noise "
                       f"sigma {args.sigma_mm:g} mm (simulation)", fill=(230, 230, 230), font=_font(15))
        for j, (c, m) in enumerate(zip(clips, metas)):
            k = min(i, len(c) - 1)
            canvas.paste(panel(c[k], m, done=i >= len(c) - 1, t_s=(k + 1) * RENDER_EVERY / 20), (j * PW, title_h))
        composed.append(canvas)

    import imageio.v2 as imageio
    fps = 20 // RENDER_EVERY   # real time
    mp4 = out / "demo.mp4"
    with imageio.get_writer(str(mp4), fps=fps, codec="libx264", quality=7, macro_block_size=2) as w:
        for im in composed:
            w.append_data(np.asarray(im))
    gif = out / "demo.gif"
    width = 840
    for stride in (1, 2, 3, 4):
        small = [im.resize((width, int(width * im.height / im.width)), Image.BILINEAR).quantize(colors=96, dither=Image.Dither.NONE)
                 for im in composed[::stride]]
        small[0].save(gif, save_all=True, append_images=small[1:], duration=int(1000 * stride / fps), loop=0, optimize=True)
        if gif.stat().st_size <= 8 * 1024 * 1024:
            break
        width = int(width * 0.85)
    meta = {"mode": "render", "generated_by": "python -m analysis.demo_video", "rule": "first evaluation seed at the primary sigma, training seed 0",
            "eval_seed": args.eval_seed, "sigma_mm": args.sigma_mm, "panels": metas, "fps": fps, "frames": len(composed),
            "mp4_bytes": mp4.stat().st_size, "gif_bytes": gif.stat().st_size}
    (out / "demo_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {mp4} ({meta['mp4_bytes']} B), {gif} ({meta['gif_bytes']} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
