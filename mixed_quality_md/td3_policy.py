"""TD3 checkpoints written by mixed_quality_md/train_td3.py (CAT's TD3.save format), evaluated on the CPU.

The networks are CAT's own classes (cat/saferl_algo/TD3.py). MetaDrive's action order is [steering,
throttle/brake]; SAFER stores and models actions as (throttle/brake, steering), so the order is swapped at the
environment boundary with md_to_safer / safer_to_md.

The value of a state under a checkpoint's deterministic policy is V(s) = Q(s, pi(s)); TD3 learns no separate V
network, and min(Q1, Q2) is the estimate TD3 itself bootstraps with.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

CAT = Path(__file__).resolve().parents[1] / "cat"
if str(CAT) not in sys.path:
    sys.path.insert(0, str(CAT))

from saferl_algo.TD3 import Actor, Critic  # noqa: E402

OBS_DIM = 101   # ScenarioObservation with CAT's vehicle_config
ACT_DIM = 2


def md_to_safer(action) -> np.ndarray:
    """[steering, throttle/brake] -> (throttle/brake, steering)."""
    return np.asarray(action, dtype=np.float32).reshape(2)[::-1].copy()


def safer_to_md(action) -> np.ndarray:
    """(throttle/brake, steering) -> [steering, throttle/brake]."""
    return np.asarray(action, dtype=np.float32).reshape(2)[::-1].copy()


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TD3Checkpoint:
    """Actor and critic of one checkpoint (files <prefix>_actor and <prefix>_critic)."""

    def __init__(self, prefix: str | Path, name: str, step: int):
        self.prefix, self.name, self.step = Path(prefix), str(name), int(step)
        self.actor = Actor(OBS_DIM, ACT_DIM, 1.0)
        self.critic = Critic(OBS_DIM, ACT_DIM)
        self.actor.load_state_dict(torch.load(f"{self.prefix}_actor", map_location="cpu"))
        self.critic.load_state_dict(torch.load(f"{self.prefix}_critic", map_location="cpu"))
        self.actor.eval()
        self.critic.eval()

    def files(self) -> dict:
        return {part: str(Path(f"{self.prefix}_{part}")) for part in ("actor", "critic")}

    @torch.no_grad()
    def act_value(self, obs) -> tuple[np.ndarray, float]:
        """Deterministic action in MetaDrive's order and V(s) = min(Q1, Q2)(s, pi(s)) for one observation."""
        s = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, OBS_DIM))
        a = self.actor(s)
        q1, q2 = self.critic(s, a)
        return a[0].numpy().astype(np.float32), float(torch.min(q1, q2)[0, 0])

    @torch.no_grad()
    def act_value_batch(self, obs) -> tuple[np.ndarray, np.ndarray]:
        s = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(-1, OBS_DIM))
        a = self.actor(s)
        q1, q2 = self.critic(s, a)
        return a.numpy().astype(np.float32), torch.min(q1, q2)[:, 0].numpy().astype(np.float32)


def load_run(td3_dir: str | Path) -> tuple[TD3Checkpoint, list[TD3Checkpoint]]:
    """The expert and the intermediate policies (sorted by milestone) of a train_td3.py run, from its index.json."""
    td3_dir = Path(td3_dir)
    index = json.loads((td3_dir / "index.json").read_text())
    if not index.get("expert"):
        raise FileNotFoundError(f"{td3_dir}/index.json has no expert (training not finished?)")
    expert = TD3Checkpoint(td3_dir / index["expert"]["expert"], "expert", index["expert"]["step"])
    bank = [TD3Checkpoint(td3_dir / entry["bank"], f"bank_{int(milestone):07d}", entry["step"])
            for milestone, entry in sorted(index["policy_bank"].items(), key=lambda kv: int(kv[0]))]
    return expert, bank
