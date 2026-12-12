from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .ppo_expert import RoachPpoExpert


def _checkpoint_step(path: Path) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "num_timesteps" in payload:
        return int(payload["num_timesteps"])
    numbers = [int(value) for value in re.findall(r"\d+", path.stem)]
    if not numbers:
        raise ValueError(f"cannot infer PPO training step from {path}")
    return numbers[-1]


class RoachPpoBank:
    """Frozen ROACH PPO snapshots with per-row deterministic inference."""

    def __init__(
        self,
        checkpoints: Iterable[str | Path],
        device: str | torch.device = "cuda",
    ):
        paths = [Path(path).expanduser().resolve() for path in checkpoints]
        if not paths:
            raise ValueError("the ROACH PPO behavior bank is empty")
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(missing[0])
        # Preserve collection-block order. Repeating a checkpoint later is a
        # valid way to append more trajectories from that behavior policy.
        records = [(_checkpoint_step(path), path) for path in paths]
        steps = [step for step, _ in records]
        self.steps = tuple(steps)
        self.paths = tuple(path for _, path in records)
        experts_by_path = {}
        experts = []
        for path in self.paths:
            if path not in experts_by_path:
                experts_by_path[path] = RoachPpoExpert(path, device=device)
            experts.append(experts_by_path[path])
        self.experts = tuple(experts)

    def __len__(self) -> int:
        return len(self.experts)

    def actions(
        self,
        birdview: np.ndarray,
        state: np.ndarray,
        policy_ids: np.ndarray,
    ) -> np.ndarray:
        birdview, state, policy_ids = self._validate_inputs(
            birdview, state, policy_ids
        )
        actions = np.empty((policy_ids.shape[0], 2), dtype=np.float32)
        for policy_id in np.unique(policy_ids):
            rows = np.flatnonzero(policy_ids == policy_id)
            actions[rows] = self.experts[int(policy_id)].actions(
                birdview[rows], state[rows]
            )
        return actions

    def _validate_inputs(
        self,
        birdview: np.ndarray,
        state: np.ndarray,
        policy_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        birdview = np.asarray(birdview)
        state = np.asarray(state, dtype=np.float32)
        policy_ids = np.asarray(policy_ids, dtype=np.int64).reshape(-1)
        if birdview.shape[0] != state.shape[0] or state.shape[0] != policy_ids.shape[0]:
            raise ValueError(
                "PPO-bank batch mismatch: "
                f"birdview={birdview.shape}, state={state.shape}, ids={policy_ids.shape}"
            )
        if policy_ids.size and (
            int(policy_ids.min()) < 0 or int(policy_ids.max()) >= len(self)
        ):
            raise IndexError(f"PPO behavior-policy ID outside [0,{len(self) - 1}]")
        return birdview, state, policy_ids

    def actions_and_values(
        self,
        birdview: np.ndarray,
        state: np.ndarray,
        policy_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        birdview, state, policy_ids = self._validate_inputs(
            birdview, state, policy_ids
        )
        actions = np.empty((policy_ids.shape[0], 2), dtype=np.float32)
        values = np.empty((policy_ids.shape[0],), dtype=np.float32)
        for policy_id in np.unique(policy_ids):
            rows = np.flatnonzero(policy_ids == policy_id)
            policy_actions, policy_values = self.experts[int(policy_id)].actions_and_values(
                birdview[rows],
                state[rows],
            )
            actions[rows] = policy_actions
            values[rows] = policy_values
        return actions, values

    def step_for_id(self, policy_id: int) -> int:
        return int(self.steps[int(policy_id)])
