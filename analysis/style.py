"""Shared plot style: colours, matplotlib defaults and the synthetic-data watermark.

Colours are fixed per entity (touch is always blue, notouch always orange) and come from a
categorical order that keeps adjacent pairs separable under colour-vision deficiency. The
notouch bars are also hatched and the notouch lines dashed, so identity never depends on
colour alone.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
LIMIT_RED = "#dc3c3d"

OBS_COLOR = {"touch": "#257de0", "notouch": "#f47230"}
OBS_HATCH = {"touch": None, "notouch": "///"}
OBS_LABEL = {"touch": "with touch", "notouch": "without touch"}
POLICY_LABEL = {"act": "ACT", "diffusion": "Diffusion Policy", "expert": "Scripted expert"}

# Failure modes use hues that are not used for touch / notouch anywhere else.
FAILURE_COLOR = {
    "no_contact": "#00b894",
    "stuck_on_surface": "#f2a600",
    "jammed": "#ee7fac",
    "timeout_searching": "#008a17",
    "diverged": "#6a4ce2",
}
FAILURE_LABEL = {
    "no_contact": "no contact",
    "stuck_on_surface": "stuck on surface",
    "jammed": "jammed",
    "timeout_searching": "timeout while searching",
    "diverged": "diverged",
}

DPI = 150
SYNTHETIC_MARK = "SYNTHETIC FIXTURE - NOT RESULTS"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "text.color": INK,
        "font.size": 9,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.0,
        "hatch.color": "white",
        "hatch.linewidth": 1.0,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
    })


def finish(fig, path, synthetic: bool) -> None:
    """Save a figure. Synthetic inputs are stamped on the figure itself."""
    if synthetic:
        fig.text(0.5, 0.5, SYNTHETIC_MARK, ha="center", va="center", rotation=20,
                 fontsize=22, color="#b00020", alpha=0.28, weight="bold", zorder=100)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
