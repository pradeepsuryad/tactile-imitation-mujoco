"""Demo video: one expert episode, then one success and one failure of the best policy.

Two frame sources share one writer:
  * rendered frames from `env.render_frame()` (needs an offscreen GL backend), or
  * a matplotlib animation of the recorded xy path and insertion depth (fallback).
MP4 is written with the ffmpeg binary bundled in imageio-ffmpeg; the GIF with Pillow, shrunk
until it is under the size limit.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.load import Inputs, fmt_sigma
from analysis.style import INK, INK_SECONDARY, OBS_COLOR, POLICY_LABEL, SYNTHETIC_MARK, apply_style, plt

W, H, BAR = 640, 480, 64          # frame 640 x 544: both divisible by 16 for libx264
GIF_LIMIT_BYTES = 8 * 1024 * 1024


def _font(size: int):
    try:
        import matplotlib
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default()


def compose(frame: np.ndarray, caption: str, sub: str, synthetic: bool = False) -> np.ndarray:
    """Resize a frame to W x H and add a caption bar underneath."""
    img = Image.fromarray(np.ascontiguousarray(frame[..., :3]).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    canvas = Image.new("RGB", (W, H + BAR), (25, 25, 25))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, H + 8), caption, fill=(255, 255, 255), font=_font(18))
    draw.text((10, H + 36), sub, fill=(190, 190, 190), font=_font(14))
    if synthetic:
        draw.text((10, 10), SYNTHETIC_MARK, fill=(200, 0, 30), font=_font(22))
    return np.asarray(canvas)


def trace_frames(tr: dict, clearance_m: float, success_depth_m: float, control_hz: float, stride: int = 1) -> Iterator[np.ndarray]:
    """Fallback frames: xy path relative to the true hole (left) and insertion depth over time (right).
    The dark square is where the peg fits (true hole centre ± clearance)."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W / 100, H / 100), dpi=100)
    xy = 1000 * (tr["ee_xyz"][:, :2] - tr["true_hole_xy"][None, :])
    est = 1000 * (tr["hole_estimate"] - tr["true_hole_xy"])
    depth = 1000 * np.asarray(tr["depth_m"])
    t = np.arange(len(depth)) / control_hz
    half = 1000 * clearance_m
    lim = float(min(25.0, max(6.0, np.abs(xy[np.abs(xy).max(axis=1) < 25.0]).max(initial=6.0) + 1.0)))
    color = OBS_COLOR.get(tr.get("obs", "touch"), INK) if tr.get("kind") != "expert" else INK_SECONDARY
    ax1.fill([-half, half, half, -half], [-half, -half, half, half], color=INK, alpha=0.75, zorder=5)
    ax1.plot(est[0], est[1], marker="x", ms=7, color=INK, mew=1.4)
    (path_line,) = ax1.plot([], [], color=color, lw=1.4)
    (dot,) = ax1.plot([], [], marker="o", ms=6, color=color, markeredgecolor="white")
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x − true hole x (mm)")
    ax1.set_ylabel("y − true hole y (mm)")
    ax1.set_title("end-effector xy (× = hole estimate, ■ = peg fits)", fontsize=9)
    ax2.axhline(1000 * success_depth_m, color=INK_SECONDARY, ls="--", lw=1.0)
    ax2.text(t[-1], 1000 * success_depth_m, "success depth ", ha="right", va="bottom", fontsize=8, color=INK_SECONDARY)
    (depth_line,) = ax2.plot([], [], color=color, lw=1.6)
    ax2.set_xlim(0, max(float(t[-1]), 1.0))
    ax2.set_ylim(min(-1.0, float(depth.min()) - 1.0), max(1000 * success_depth_m * 1.4, float(depth.max()) + 1.0))
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("insertion depth (mm)")
    ax2.set_title("peg depth below the hole's top surface", fontsize=9)
    fig.tight_layout()
    for i in list(range(0, len(depth), stride)) + [len(depth) - 1]:
        path_line.set_data(xy[: i + 1, 0], xy[: i + 1, 1])
        dot.set_data([xy[i, 0]], [xy[i, 1]])
        depth_line.set_data(t[: i + 1], depth[: i + 1])
        fig.canvas.draw()
        yield np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)


def write_video(segments: Iterable[tuple[str, str, Iterable[np.ndarray]]], out_mp4: Path, out_gif: Path,
                fps: int = 20, synthetic: bool = False, hold_s: float = 1.0) -> dict:
    """segments: (caption, sub-caption, frames). Returns sizes and frame counts."""
    import imageio.v2 as imageio
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    small: list[Image.Image] = []
    n = 0
    with imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=7, macro_block_size=16) as writer:
        for caption, sub, frames in segments:
            last = None
            for frame in frames:
                last = compose(frame, caption, sub, synthetic)
                writer.append_data(last)
                if n % 2 == 0:
                    small.append(Image.fromarray(last))
                n += 1
            if last is not None:
                for _ in range(int(hold_s * fps)):
                    writer.append_data(last)
                    n += 1
                small.extend([Image.fromarray(last)] * max(1, int(hold_s * fps) // 2))
    if n == 0:
        raise RuntimeError("no frames were produced for the demo video")
    # GIF: start at half frame rate and 480 px wide; shrink until under the limit.
    stride, width = 1, 480
    for _ in range(6):
        frames = [im.resize((width, int(width * (H + BAR) / W)), Image.BILINEAR).quantize(colors=64, dither=Image.Dither.NONE)
                  for im in small[::stride]]
        frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=int(1000 * 2 * stride / fps), loop=0, optimize=True)
        if out_gif.stat().st_size <= GIF_LIMIT_BYTES:
            break
        stride, width = stride + 1, max(240, int(width * 0.8))
    return {"frames": n, "fps": fps, "mp4_bytes": out_mp4.stat().st_size, "gif_bytes": out_gif.stat().st_size,
            "gif_under_limit": out_gif.stat().st_size <= GIF_LIMIT_BYTES}


# ---- which episodes to show (rule written before the results; used for synthetic and trace inputs;
# the published video uses analysis/demo_video.py) ----------------------------------------------

def choose_demo_episodes(inp: Inputs) -> dict:
    """Best policy = highest pooled success at the lowest sigma (ties: higher success at the next sigma,
    then name). Its best training seed (ties: lowest seed). Then the lowest eval seed that succeeded
    and the lowest eval seed that failed, at the lowest sigma (failure: next sigma if there is none)."""
    sigmas = inp.sigmas
    conds = [c for c in inp.summary["conditions"] if c["sigma_mm"] == sigmas[0] or float(c["sigma_mm"]) == sigmas[0]]

    def key(c):
        nxt = inp.cond(c["policy"], c["obs"], sigmas[1]) if len(sigmas) > 1 else None
        return (-c["success_rate"], -(nxt["success_rate"] if nxt else 0.0), c["policy"], c["obs"])

    best = sorted(conds, key=key)[0]
    policy, obs = best["policy"], best["obs"]
    eps = inp.eps(policy, obs, sigmas[0])
    seeds = sorted({e["seed"] for e in eps})
    rate = {s: float(np.mean([e["success"] for e in eps if e["seed"] == s])) for s in seeds}
    seed = sorted(seeds, key=lambda s: (-rate[s], s))[0]
    out = {"policy": policy, "obs": obs, "seed": seed, "sigma_mm": sigmas[0], "success": None, "failure": None,
           "expert": {"sigma_mm": sigmas[0], "eval_seed": min(e["eval_seed"] for e in inp.episodes)}}
    for s in sigmas:
        mine = sorted([e for e in inp.eps(policy, obs, s) if e["seed"] == seed], key=lambda e: e["eval_seed"])
        if out["success"] is None:
            ok = [e for e in mine if e["success"]]
            if ok:
                out["success"] = {"sigma_mm": s, "eval_seed": ok[0]["eval_seed"]}
        if out["failure"] is None:
            bad = [e for e in mine if not e["success"]]
            if bad:
                out["failure"] = {"sigma_mm": s, "eval_seed": bad[0]["eval_seed"], "failure_mode": bad[0]["failure_mode"]}
    return out


def segment_caption(kind: str, choice: dict, ep: dict | None) -> tuple[str, str]:
    name = f"{POLICY_LABEL[choice['policy']]} {'with' if choice['obs'] == 'touch' else 'without'} touch (training seed {choice['seed']})"
    if kind == "expert":
        return "Scripted expert", f"eval seed {ep['eval_seed']}, noise sigma {fmt_sigma(ep['sigma_mm'])} mm"
    if kind == "success":
        return f"{name}: success", f"eval seed {ep['eval_seed']}, noise sigma {fmt_sigma(ep['sigma_mm'])} mm"
    return f"{name}: failure ({ep.get('failure_mode', 'failed').replace('_', ' ')})", \
        f"eval seed {ep['eval_seed']}, noise sigma {fmt_sigma(ep['sigma_mm'])} mm"


def write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
