"""Policy inference wrapper (docs/PROTOCOL.md §7).

``PolicyRunner`` loads a trained run from ``runs/<run>/`` and turns environment
observations into actions. It serves ACT and Diffusion Policy through the same code path:
the policy type, its weights and its normalisation statistics are all read from the
checkpoint, and the policy object keeps its own queues (the action chunk for both, and the
2-step observation history for Diffusion Policy), which ``reset()`` clears.

Only the four observation keys of docs/PROTOCOL.md §2 are read. ``info`` is never an input,
so the true hole position cannot reach the policy through this wrapper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from policies.train import PRETRAINED_SUBDIR, load_policy_and_processors

try:  # task constant (docs/PROTOCOL.md §10.2)
    from sim.constants import ACTION_LIMIT_M
except Exception:  # pragma: no cover - the constant is fixed by docs/PROTOCOL.md §2
    ACTION_LIMIT_M = 0.005

OBS_STATE_KEY = "observation.state"
OBS_ENV_STATE_KEY = "observation.environment_state"
STATE_DIM = 4
HOLE_ESTIMATE_DIM = 2
TAXEL_DIM = 18
WRIST_FT_DIM = 6
ENV_STATE_DIM = {"touch": HOLE_ESTIMATE_DIM + TAXEL_DIM + WRIST_FT_DIM, "notouch": HOLE_ESTIMATE_DIM}
ACTION_DIM = 3


def build_observation(obs: dict, obs_mode: str) -> dict[str, np.ndarray]:
    """Map an environment observation to the dataset layout of docs/PROTOCOL.md §5.

    touch:   environment_state = hole_estimate(2) + touch_taxels(18) + wrist_ft(6)
    notouch: environment_state = hole_estimate(2)
    """
    if obs_mode not in ENV_STATE_DIM:
        raise ValueError(f"obs_mode must be one of {sorted(ENV_STATE_DIM)}, got {obs_mode!r}")
    state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    hole = np.asarray(obs["hole_estimate"], dtype=np.float32).reshape(-1)
    if state.shape != (STATE_DIM,) or hole.shape != (HOLE_ESTIMATE_DIM,):
        raise ValueError(f"unexpected shapes: state {state.shape}, hole_estimate {hole.shape}")
    if obs_mode == "touch":
        taxels = np.asarray(obs["touch_taxels"], dtype=np.float32).reshape(-1)
        wrist = np.asarray(obs["wrist_ft"], dtype=np.float32).reshape(-1)
        if taxels.shape != (TAXEL_DIM,) or wrist.shape != (WRIST_FT_DIM,):
            raise ValueError(f"unexpected shapes: touch_taxels {taxels.shape}, wrist_ft {wrist.shape}")
        env_state = np.concatenate([hole, taxels, wrist]).astype(np.float32)
    else:
        env_state = hole.copy()
    return {OBS_STATE_KEY: state, OBS_ENV_STATE_KEY: env_state}


def find_pretrained_dir(run_dir: str | Path) -> Path:
    """Locate the saved model inside a run directory (or accept the model directory itself)."""
    run_dir = Path(run_dir)
    for candidate in (run_dir / PRETRAINED_SUBDIR, run_dir / "pretrained_model", run_dir):
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate
    raise FileNotFoundError(f"no trained policy found under {run_dir} (expected {PRETRAINED_SUBDIR.as_posix()}/)")


class PolicyRunner:
    """Runs a trained policy one control step at a time.

    Args:
        run_dir: ``runs/<run_name>`` (the directory written by ``python -m policies.train``).
        obs_mode: ``"touch"`` or ``"notouch"``; must match the dataset the run was trained on.
        device: torch device, ``"cpu"`` by default.
        num_threads: torch intra-op threads for inference (process-wide). One thread is
            enough for these small models and keeps parallel evaluation workers from
            oversubscribing the machine. ``None`` leaves the setting unchanged.
    """

    def __init__(self, run_dir: str, obs_mode: str, device: str = "cpu", num_threads: int | None = 1):
        import torch

        if obs_mode not in ENV_STATE_DIM:
            raise ValueError(f"obs_mode must be one of {sorted(ENV_STATE_DIM)}, got {obs_mode!r}")
        if num_threads is not None:
            torch.set_num_threads(int(num_threads))
        self._torch = torch
        self.run_dir = Path(run_dir)
        self.obs_mode = obs_mode
        self.device = device
        self.pretrained_dir = find_pretrained_dir(self.run_dir)
        self.policy, self._preprocessor, self._postprocessor = load_policy_and_processors(
            self.pretrained_dir, device=device
        )
        self.policy_type: str = self.policy.config.type
        self._check_checkpoint_matches_obs_mode()
        self.reset()

    def _check_checkpoint_matches_obs_mode(self) -> None:
        features = self.policy.config.input_features or {}
        expected = {OBS_STATE_KEY: (STATE_DIM,), OBS_ENV_STATE_KEY: (ENV_STATE_DIM[self.obs_mode],)}
        actual = {key: tuple(ft.shape) for key, ft in features.items()}
        if actual != expected:
            raise ValueError(
                f"{self.run_dir}: checkpoint inputs {actual} do not match obs_mode={self.obs_mode!r} ({expected})"
            )
        action = self.policy.config.action_feature
        if action is None or tuple(action.shape) != (ACTION_DIM,):
            raise ValueError(f"{self.run_dir}: checkpoint action feature is not ({ACTION_DIM},)")

    def reset(self, seed: int | None = None) -> None:
        """Clear the policy's action queue and observation history at episode start.

        ``seed`` (optional) seeds torch's global generator, which makes Diffusion Policy's
        sampling reproducible per episode. ACT inference is deterministic without it.
        """
        self.policy.reset()
        for processor in (self._preprocessor, self._postprocessor):
            reset = getattr(processor, "reset", None)
            if callable(reset):
                reset()
        if seed is not None:
            self._torch.manual_seed(int(seed))

    def act(self, obs: dict) -> np.ndarray:
        """Return the next action: shape (3,), float32, metres, inside ±ACTION_LIMIT_M."""
        torch = self._torch
        batch: dict[str, Any] = {
            key: torch.from_numpy(value) for key, value in build_observation(obs, self.obs_mode).items()
        }
        with torch.inference_mode():
            action = self._postprocessor(self.policy.select_action(self._preprocessor(batch)))
        out = action.detach().to("cpu").numpy().astype(np.float32).reshape(-1)
        if out.shape != (ACTION_DIM,):
            raise RuntimeError(f"policy returned an action of shape {out.shape}")
        if not np.all(np.isfinite(out)):
            raise RuntimeError("policy returned a non-finite action")
        return np.clip(out, -ACTION_LIMIT_M, ACTION_LIMIT_M)
