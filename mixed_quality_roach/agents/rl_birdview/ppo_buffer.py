from __future__ import annotations

from typing import Dict, Generator, NamedTuple

import numpy as np
import torch


class PpoBufferSamples(NamedTuple):
    observations: Dict[str, torch.Tensor]
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_prob: torch.Tensor
    old_mu: torch.Tensor
    old_sigma: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    exploration_suggests: np.ndarray


class PpoBuffer:
    """ROACH's on-policy rollout buffer, updated for current NumPy/PyTorch."""

    def __init__(
        self,
        buffer_size,
        observation_space,
        action_space,
        *,
        gae_lambda=1.0,
        gamma=0.99,
        n_envs=1,
        device="cpu",
    ):
        self.buffer_size = int(buffer_size)
        self.observation_space = observation_space
        self.action_space = action_space
        self.gae_lambda = float(gae_lambda)
        self.gamma = float(gamma)
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.reset()

    def reset(self) -> None:
        self.observations = {
            key: np.zeros(
                (self.buffer_size, self.n_envs, *space.shape), dtype=space.dtype
            )
            for key, space in self.observation_space.spaces.items()
        }
        action_shape = tuple(self.action_space.shape)
        shape = (self.buffer_size, self.n_envs)
        self.actions = np.zeros((*shape, *action_shape), np.float32)
        self.rewards = np.zeros(shape, np.float32)
        self.returns = np.zeros(shape, np.float32)
        self.advantages = np.zeros(shape, np.float32)
        self.dones = np.zeros(shape, np.float32)
        self.values = np.zeros(shape, np.float32)
        self.log_probs = np.zeros(shape, np.float32)
        self.mus = np.zeros((*shape, *action_shape), np.float32)
        self.sigmas = np.zeros((*shape, *action_shape), np.float32)
        self.exploration_suggests = np.zeros(
            shape, dtype=[("acc", "U10"), ("steer", "U10")]
        )
        self.pos = 0
        self.full = False

    def add(
        self,
        obs_dict,
        action,
        reward,
        done,
        value,
        log_prob,
        mu,
        sigma,
        infos,
    ) -> None:
        for key, value_obs in obs_dict.items():
            self.observations[key][self.pos] = value_obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.mus[self.pos] = mu
        self.sigmas[self.pos] = sigma

        # ROACH uses terminal diagnoses as hindsight Beta-distribution guidance.
        for env_index, info in enumerate(infos):
            terminal_debug = info.get("terminal_debug", {})
            suggestion = terminal_debug.get("exploration_suggest", {})
            n_steps = int(suggestion.get("n_steps", 0))
            pair = suggestion.get("suggest", ("", ""))
            if n_steps > 0 and len(pair) == 2:
                start = max(0, self.pos - n_steps)
                self.exploration_suggests[start : self.pos, env_index] = pair

        self.pos += 1
        self.full = self.pos == self.buffer_size

    def compute_returns_and_advantage(self, last_value, dones) -> None:
        last_gae = np.zeros(self.n_envs, dtype=np.float32)
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - np.asarray(dones, np.float32)
                next_value = np.asarray(last_value, np.float32)
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_value = self.values[step + 1]
            delta = (
                self.rewards[step]
                + self.gamma * next_value * next_non_terminal
                - self.values[step]
            )
            last_gae = (
                delta
                + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            )
            self.advantages[step] = last_gae
        self.returns = self.advantages + self.values

    @staticmethod
    def _flatten(array):
        return array.reshape(array.shape[0] * array.shape[1], *array.shape[2:])

    def get(self, batch_size: int) -> Generator[PpoBufferSamples, None, None]:
        if not self.full:
            raise RuntimeError("cannot sample an incomplete PPO rollout")
        total = self.buffer_size * self.n_envs
        indices = np.random.permutation(total)
        advantage_mean = float(self.advantages.mean())
        advantage_std = float(self.advantages.std())
        normalized_advantages = (
            self.advantages - advantage_mean
        ) / (advantage_std + np.finfo(np.float32).eps)
        flat_obs = {key: self._flatten(value) for key, value in self.observations.items()}
        flat = {
            "actions": self._flatten(self.actions),
            "values": self._flatten(self.values),
            "log_probs": self._flatten(self.log_probs),
            "mus": self._flatten(self.mus),
            "sigmas": self._flatten(self.sigmas),
            "advantages": self._flatten(normalized_advantages),
            "returns": self._flatten(self.returns),
            "suggestions": self._flatten(self.exploration_suggests),
        }

        def tensor(value):
            return torch.as_tensor(value, device=self.device)

        for start in range(0, total, int(batch_size)):
            batch = indices[start : start + int(batch_size)]
            yield PpoBufferSamples(
                observations={key: tensor(value[batch]) for key, value in flat_obs.items()},
                actions=tensor(flat["actions"][batch]),
                old_values=tensor(flat["values"][batch]),
                old_log_prob=tensor(flat["log_probs"][batch]),
                old_mu=tensor(flat["mus"][batch]),
                old_sigma=tensor(flat["sigmas"][batch]),
                advantages=tensor(flat["advantages"][batch]),
                returns=tensor(flat["returns"][batch]),
                exploration_suggests=flat["suggestions"][batch],
            )
