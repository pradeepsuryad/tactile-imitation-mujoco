"""Offscreen rendering that degrades to `None` when no GL backend is available."""
from __future__ import annotations

import logging
import os

import mujoco
import numpy as np

_LOG = logging.getLogger(__name__)


class FrameRenderer:
    """Wraps `mujoco.Renderer`. `render()` returns an RGB uint8 array, or None if GL is unavailable.

    The GL backend is chosen by the `MUJOCO_GL` environment variable before
    `mujoco` is first imported (EGL is tried first, then OSMesa); a process
    cannot switch backend afterwards, so failure here is reported once and
    every later call returns None.
    """

    def __init__(self, model: mujoco.MjModel, width: int = 640, height: int = 480, camera: str = "closeup"):
        self._model = model
        self._camera = camera
        self._width, self._height = width, height
        self._renderer: mujoco.Renderer | None = None
        self._failed = False

    def _ensure(self) -> bool:
        if self._renderer is not None:
            return True
        if self._failed:
            return False
        try:
            self._renderer = mujoco.Renderer(self._model, height=self._height, width=self._width)
            return True
        except Exception as exc:  # no GL context: never crash the caller
            self._failed = True
            _LOG.warning("rendering disabled (MUJOCO_GL=%s): %s", os.environ.get("MUJOCO_GL"), exc)
            return False

    def render(self, data: mujoco.MjData) -> np.ndarray | None:
        if not self._ensure():
            return None
        try:
            self._renderer.update_scene(data, camera=self._camera)
            return self._renderer.render().copy()
        except Exception as exc:
            self._failed = True
            self._renderer = None
            _LOG.warning("rendering failed and is now disabled: %s", exc)
            return None

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            finally:
                self._renderer = None


def default_gl_backends() -> list[str]:
    """Backends to try, in order, when launching a rendering subprocess."""
    return ["egl", "osmesa"]
