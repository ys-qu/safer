from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .rl_birdview.ppo_policy import PpoPolicy


_ENTRY_POINT_REWRITES = {
    "agents.rl_birdview.models.ppo_policy:PpoPolicy":
        "mixed_quality_roach.agents.rl_birdview.ppo_policy:PpoPolicy",
    "agents.rl_birdview.models.torch_layers:":
        "mixed_quality_roach.agents.rl_birdview.torch_layers:",
    "agents.rl_birdview.models.distributions:":
        "mixed_quality_roach.agents.rl_birdview.distributions:",
}


def _rewrite_entry_points(value: Any) -> Any:
    if isinstance(value, str):
        for old, new in _ENTRY_POINT_REWRITES.items():
            if value.startswith(old):
                return new + value[len(old):]
        return value
    if isinstance(value, dict):
        return {k: _rewrite_entry_points(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite_entry_points(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_rewrite_entry_points(v) for v in value)
    return value


def download_roach_checkpoint(run_path: str, cache_dir: Path, step: int | None = None) -> Path:
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb is required to download the official ROACH PPO checkpoint; "
            "install wandb or pass --ppo_ckpt"
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    api = wandb.Api()
    run = api.run(run_path)
    candidates = [f for f in run.files() if "ckpt" in Path(f.name).name]
    if not candidates:
        raise FileNotFoundError(f"no checkpoint files found in W&B run {run_path}")

    def checkpoint_step(remote_file) -> int:
        stem = Path(remote_file.name).stem
        numbers = [int(part) for part in stem.replace("-", "_").split("_") if part.isdigit()]
        return numbers[-1] if numbers else -1

    if step is None:
        selected = max(candidates, key=checkpoint_step)
    else:
        selected = min(candidates, key=lambda f: abs(checkpoint_step(f) - int(step)))
    local = cache_dir / Path(selected.name).name
    if not local.exists():
        selected.download(root=str(cache_dir), replace=True)
    if not local.exists():
        matches = list(cache_dir.rglob(Path(selected.name).name))
        if not matches:
            raise FileNotFoundError(f"W&B downloaded {selected.name}, but it was not found in {cache_dir}")
        local = matches[0]
    return local


class RoachPpoExpert:
    """Exact frozen ROACH PPO teacher with batched deterministic inference."""

    def __init__(self, checkpoint: Path, device: str | torch.device = "cuda"):
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        if "policy_init_kwargs" not in payload or "policy_state_dict" not in payload:
            raise KeyError(f"{self.checkpoint} is not a ROACH PPO checkpoint")
        init_kwargs = _rewrite_entry_points(copy.deepcopy(payload["policy_init_kwargs"]))
        self.policy = PpoPolicy(**init_kwargs)
        self.policy.load_state_dict(payload["policy_state_dict"], strict=True)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.policy.to(self.device).eval()
        self.policy.device = str(self.device)
        for parameter in self.policy.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def actions_and_values(
        self,
        birdview: np.ndarray,
        state: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        obs = {
            "birdview": np.asarray(birdview),
            "state": np.asarray(state, dtype=np.float32),
        }
        actions, values, _, _, _, _ = self.policy.forward(
            obs,
            deterministic=True,
            clip_action=True,
        )
        actions = np.asarray(actions, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if actions.ndim != 2 or actions.shape[1] != 2:
            raise RuntimeError(f"ROACH PPO returned invalid action shape {actions.shape}")
        if values.shape != (actions.shape[0],):
            raise RuntimeError(f"ROACH PPO returned invalid value shape {values.shape}")
        if not np.isfinite(values).all():
            raise RuntimeError("ROACH PPO returned a non-finite value")
        return np.clip(actions, -1.0, 1.0), values

    def actions(self, birdview: np.ndarray, state: np.ndarray) -> np.ndarray:
        actions, _ = self.actions_and_values(birdview, state)
        return actions
