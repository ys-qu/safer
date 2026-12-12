from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .ppo_buffer import PpoBuffer


class PPO:
    """Faithful ROACH PPO update with explicit local checkpoint support."""

    def __init__(
        self,
        policy,
        env,
        *,
        learning_rate=1e-5,
        n_steps_total=12288,
        batch_size=256,
        n_epochs=20,
        gamma=0.99,
        gae_lambda=0.9,
        clip_range=0.2,
        clip_range_vf=None,
        ent_coef=0.01,
        explore_coef=0.05,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.01,
        update_adv=False,
        lr_schedule_step=8,
        start_num_timesteps=0,
    ):
        if int(n_steps_total) % int(env.num_envs):
            raise ValueError("n_steps_total must be divisible by env.num_envs")
        self.policy = policy
        self.env = env
        self.learning_rate = float(learning_rate)
        self.n_steps_total = int(n_steps_total)
        self.n_steps = self.n_steps_total // int(env.num_envs)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_range = float(clip_range)
        self.clip_range_vf = clip_range_vf
        self.ent_coef = float(ent_coef)
        self.explore_coef = float(explore_coef)
        self.vf_coef = float(vf_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.target_kl = target_kl
        self.update_adv = bool(update_adv)
        self.lr_schedule_step = lr_schedule_step
        self.start_num_timesteps = int(start_num_timesteps)
        self.num_timesteps = int(start_num_timesteps)
        self.update_index = 0
        self.kl_early_stop = 0
        self._last_obs = None
        self._last_dones = None
        self.ep_stat_buffer = deque(maxlen=100)
        self.device = torch.device(policy.device)
        self.policy.to(self.device)
        self.buffer = PpoBuffer(
            self.n_steps,
            env.observation_space,
            env.action_space,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=env.num_envs,
            device=self.device,
        )

    def initialize(self, seed: int) -> None:
        self.env.action_space.seed(int(seed))
        self.env.observation_space.seed(int(seed))
        try:
            self.env.seed(int(seed))
        except (AttributeError, TypeError):
            pass
        self._last_obs = self.env.reset()
        self._last_dones = np.zeros(self.env.num_envs, dtype=np.bool_)

    def collect_rollout(self) -> dict:
        if self._last_obs is None:
            raise RuntimeError("PPO.initialize must be called before collection")
        self.buffer.reset()
        actions_all = []
        mus_all = []
        sigmas_all = []
        self.policy.train()
        for _ in range(self.n_steps):
            actions, values, log_probs, mu, sigma, _ = self.policy.forward(
                self._last_obs, deterministic=False, clip_action=False
            )
            next_obs, rewards, dones, infos = self.env.step(actions)
            for env_index in np.flatnonzero(dones):
                stats = infos[env_index].get("episode_stat")
                if isinstance(stats, dict):
                    self.ep_stat_buffer.append(stats)
            self.buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_dones,
                values,
                log_probs,
                mu,
                sigma,
                infos,
            )
            self._last_obs = next_obs
            self._last_dones = dones
            self.num_timesteps += int(self.env.num_envs)
            actions_all.append(actions)
            mus_all.append(mu)
            sigmas_all.append(sigma)
        last_values = self.policy.forward_value(self._last_obs)
        self.buffer.compute_returns_and_advantage(last_values, self._last_dones)
        metrics = {
            "rollout/action_mean": float(np.mean(actions_all)),
            "rollout/alpha_mean": float(np.mean(mus_all)),
            "rollout/beta_mean": float(np.mean(sigmas_all)),
        }
        if self.ep_stat_buffer:
            totals: dict[str, float] = {}
            for episode in self.ep_stat_buffer:
                for key, value in episode.items():
                    try:
                        totals[key] = totals.get(key, 0.0) + float(value)
                    except (TypeError, ValueError):
                        continue
            episode_count = float(len(self.ep_stat_buffer))
            metrics.update(
                {f"rollout/{key}": value / episode_count for key, value in totals.items()}
            )
            metrics["rollout/n_episodes"] = episode_count
        return metrics

    def train(self) -> dict:
        for group in self.policy.optimizer.param_groups:
            group["lr"] = self.learning_rate
        losses = []
        policy_losses = []
        value_losses = []
        entropy_losses = []
        exploration_losses = []
        clip_fractions = []
        last_kls = []
        epochs_run = 0

        for epoch in range(self.n_epochs):
            epoch_kls = []
            for data in self.buffer.get(self.batch_size):
                values, log_prob, entropy_loss, exploration_loss, distribution = (
                    self.policy.evaluate_actions(
                        data.observations,
                        data.actions,
                        data.exploration_suggests,
                        detach_values=False,
                    )
                )
                ratio = torch.exp(log_prob - data.old_log_prob)
                objective1 = data.advantages * ratio
                objective2 = data.advantages * torch.clamp(
                    ratio, 1.0 - self.clip_range, 1.0 + self.clip_range
                )
                policy_loss = -torch.min(objective1, objective2).mean()
                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = data.old_values + torch.clamp(
                        values - data.old_values,
                        -float(self.clip_range_vf),
                        float(self.clip_range_vf),
                    )
                value_loss = F.mse_loss(data.returns, values_pred)
                loss = (
                    policy_loss
                    + self.vf_coef * value_loss
                    + self.ent_coef * entropy_loss
                    + self.explore_coef * exploration_loss
                )
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"non-finite ROACH PPO loss at step {self.num_timesteps}")
                self.policy.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.policy.optimizer.step()

                with torch.no_grad():
                    old = self.policy.action_dist.proba_distribution(
                        data.old_mu, data.old_sigma
                    )
                    kl = torch.distributions.kl_divergence(
                        old.distribution, distribution
                    ).mean()
                epoch_kls.append(float(kl))
                losses.append(float(loss.detach()))
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
                entropy_losses.append(float(entropy_loss.detach()))
                exploration_losses.append(float(exploration_loss.detach()))
                clip_fractions.append(
                    float((torch.abs(ratio - 1.0) > self.clip_range).float().mean())
                )
            epochs_run = epoch + 1
            last_kls = epoch_kls
            if (
                self.target_kl is not None
                and epoch_kls
                and np.mean(epoch_kls) > 1.5 * float(self.target_kl)
            ):
                if self.lr_schedule_step is not None:
                    self.kl_early_stop += 1
                    if self.kl_early_stop >= int(self.lr_schedule_step):
                        self.learning_rate *= 0.5
                        self.kl_early_stop = 0
                break

        self.update_index += 1
        variance = float(np.var(self.buffer.returns))
        explained = (
            float(1.0 - np.var(self.buffer.returns - self.buffer.values) / variance)
            if variance > 1e-12 else float("nan")
        )
        mean = lambda values: float(np.mean(values)) if values else float("nan")
        return {
            "train/loss": mean(losses),
            "train/policy_gradient_loss": mean(policy_losses),
            "train/value_loss": mean(value_losses),
            "train/entropy_loss": mean(entropy_losses),
            "train/exploration_loss": mean(exploration_losses),
            "train/last_epoch_kl": mean(last_kls),
            "train/clip_fraction": mean(clip_fractions),
            "train/explained_variance": explained,
            "train/epochs": epochs_run,
            "train/learning_rate": self.learning_rate,
        }

    def init_kwargs(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "n_steps_total": self.n_steps_total,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "clip_range_vf": self.clip_range_vf,
            "ent_coef": self.ent_coef,
            "explore_coef": self.explore_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "target_kl": self.target_kl,
            "update_adv": self.update_adv,
            "lr_schedule_step": self.lr_schedule_step,
            "start_num_timesteps": self.num_timesteps,
        }

    def checkpoint_payload(self, *, full: bool) -> dict:
        payload = {
            "policy_state_dict": self.policy.state_dict(),
            "policy_init_kwargs": self.policy.get_init_kwargs(),
            "train_init_kwargs": self.init_kwargs(),
            "num_timesteps": self.num_timesteps,
            "update_index": self.update_index,
        }
        if full:
            payload.update(
                optimizer_state_dict=self.policy.optimizer.state_dict(),
                learning_rate=self.learning_rate,
                kl_early_stop=self.kl_early_stop,
                numpy_rng_state=np.random.get_state(),
                torch_rng_state=torch.get_rng_state(),
            )
            if torch.cuda.is_available():
                payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
        return payload

    def load_training_state(self, payload: dict) -> None:
        self.num_timesteps = int(payload.get("num_timesteps", 0))
        self.start_num_timesteps = self.num_timesteps
        self.update_index = int(payload.get("update_index", 0))
        self.learning_rate = float(payload.get("learning_rate", self.learning_rate))
        self.kl_early_stop = int(payload.get("kl_early_stop", 0))
        if "optimizer_state_dict" in payload:
            self.policy.optimizer.load_state_dict(payload["optimizer_state_dict"])
        if "numpy_rng_state" in payload:
            np.random.set_state(payload["numpy_rng_state"])
        if "torch_rng_state" in payload:
            torch.set_rng_state(payload["torch_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state_all" in payload:
            torch.cuda.set_rng_state_all(payload["cuda_rng_state_all"])

    def save(self, path: str | Path, *, full: bool) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        torch.save(self.checkpoint_payload(full=full), temporary)
        temporary.replace(path)
