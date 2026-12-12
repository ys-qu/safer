#!/usr/bin/env python
"""SAFER's offline training: the chunk world model with its heads, on the mixed-quality corpus.

Trains together the chunk dynamics and latent prediction, the reward, continuation and value heads, and the BC
prior (a continuous policy that imitates the expert's action at every visited state, expert-driven or perturbed);
the dynamics follows the executed actions. Options add the scene-factor head (--scene_factor, stage 1 of the
paper) and the risk head (--risk_head, stage 2). scripts/train_offline.sh holds the paper's two stages for
CARLA, mixed_quality_md/scripts/train_wm_md.sh the single MetaDrive run.
"""

from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

try:
    import wandb
except Exception:  # pragma: no cover
    wandb = None

from bev_viz import bev_masks_to_rgb
from chunk_world_model import (
    ChunkWorldModel,
    DYNAMICS_ARCH_SIMDIST,
    LATENT_CODEC_MLP,
    OBSERVATION_REPRESENTATION_MD_VECTOR,
    OBSERVATION_REPRESENTATION_ROACH_PPO,
    REWARD_FACTOR_KIND_CAT,
    REWARD_FACTOR_KIND_VALEO,
    VECTOR_REPRESENTATIONS,
    load_md_td3_encoder_weights,
    load_roach_ppo_encoder_weights,
    value_ensemble_stats,
)
import md_reward
from model import (
    denormalize_reward_factors,
    denormalize_state_vec,
    normalize_reward_factors,
    normalize_state_vec,
)
from resume_utils import (
    RESUME_ARG_HELP,
    RESUME_LATEST_SENTINEL,
    atomic_torch_save,
    describe_resume_target,
    resolve_resume_path,
)
from task_set import TASK_SET
from wm_dataset import WMDataset, collate_batch
from coc_dataset import (
    SCENE_BINARY_NAMES,
    SCENE_FACTOR_DIM,
    SCENE_LIGHT_CLASSES,
    CocLabelledDataset,
)
from risk_head import MD_EVENTS, RiskHead
from md_dataset import MdWindowDataset
from block_shuffle_sampler import BlockShuffleBatchSampler
from ppo_birdview import is_packed_ppo_birdview, unpack_ppo_birdview


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _is_rank0() -> bool:
    return _rank() == 0


def _init_distributed() -> tuple[bool, int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    if ddp:
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)
    return ddp, rank, world_size, local_rank


def _seed_everything(seed: int) -> None:
    s = int(seed) % (2**32)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _worker_init_fn(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None:
        _seed_everything(info.seed)


def _symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def _symexp(y: torch.Tensor) -> torch.Tensor:
    return torch.sign(y) * (torch.exp(y.abs()) - 1.0)


def _update_rms_sq_ema(state: dict, key: str, value: torch.Tensor, decay: float) -> float:
    """Track running RMS^2 for one scalar loss term."""
    v = float(value.detach().float().cpu().item())
    if not math.isfinite(v):
        old = state.get(key)
        if old is None or not math.isfinite(float(old)) or float(old) <= 0:
            state[key] = 1.0
        return float(state[key])
    sq = v * v
    old = state.get(key)
    if old is None or not math.isfinite(float(old)) or float(old) <= 0:
        state[key] = sq
    else:
        state[key] = float(decay) * float(old) + (1.0 - float(decay)) * sq
    return float(state[key])


def _normalize_with_running_rms(
    value: torch.Tensor,
    *,
    key: str,
    state: dict,
    decay: float,
    eps: float,
) -> tuple[torch.Tensor, float]:
    rms_sq = _update_rms_sq_ema(state, key, value, decay)
    rms = math.sqrt(max(rms_sq, float(eps)))
    return value / rms, rms


def _learning_rate(args: argparse.Namespace, step: int) -> float:
    """SimDist-style linear warmup followed by cosine decay."""
    peak = float(args.lr)
    end = float(args.lr_end)
    warmup = max(0, int(args.lr_warmup_steps))
    decay = max(warmup + 1, int(args.lr_decay_steps))
    s = max(0, int(step))
    if warmup > 0 and s < warmup:
        return peak * float(s + 1) / float(warmup)
    progress = min(1.0, max(0.0, float(s - warmup) / float(decay - warmup)))
    return end + 0.5 * (peak - end) * (1.0 + math.cos(math.pi * progress))


def _nonfinite_metric_summary(metrics: dict[str, torch.Tensor]) -> str:
    bad = []
    for k, v in metrics.items():
        if torch.is_tensor(v) and not torch.isfinite(v.detach()).all():
            bad.append(k)
    return ", ".join(bad) if bad else "loss"


def _grad_total_norm(parameters, norm_type: float = 2.0) -> torch.Tensor:
    grads = [p.grad.detach().float() for p in parameters if p.grad is not None]
    if not grads:
        return torch.zeros((), dtype=torch.float32)
    device = grads[0].device
    norms = torch.stack([g.norm(norm_type).to(device) for g in grads])
    return norms.norm(norm_type)


@torch.no_grad()
def _log_roach_ppo_viz(
    *,
    bb: dict[str, torch.Tensor],
    args: argparse.Namespace,
    step: int,
) -> None:
    """Log the exact 192x192 ROACH masks used as context and future targets."""
    if wandb is None or getattr(wandb, "run", None) is None:
        return
    observations = bb.get("ppo_observations")
    if observations is None or observations.ndim != 5:
        return
    Bv = min(int(args.eval_max_items), int(observations.shape[0]))
    ctx = int(args.context_length)
    fps = max(1, int(round(float(args.eval_video_fps))))
    payload = {}
    for item in range(Bv):
        rgb = bev_masks_to_rgb(
            observations[item : item + 1].detach().cpu(), 15
        )[0]
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, 192, 192):
            raise RuntimeError(
                "ROACH visualization expected (T,3,192,192), got "
                f"{tuple(rgb.shape)}"
            )
        # Cyan marks observed context; yellow marks held-out future targets.
        rgb = rgb.clone()
        for t in range(int(rgb.shape[0])):
            color = torch.tensor(
                [0, 255, 255] if t < ctx else [255, 255, 0],
                dtype=torch.uint8,
            )[:, None]
            rgb[t, :, 0, :] = color
            rgb[t, :, -1, :] = color
            rgb[t, :, :, 0] = color
            rgb[t, :, :, -1] = color
        payload[f"eval/roach_bev_video_{item}"] = wandb.Video(
            rgb.numpy(),
            fps=fps,
            format="mp4",
            caption=(
                f"192x192 PPO masks | cyan=context[0:{ctx}] | "
                f"yellow=future targets[{ctx}:] | step={step}"
            ),
        )
    if payload:
        wandb.log(payload, step=step)


def _twohot_symlog_targets(values: torch.Tensor, centers_log: torch.Tensor) -> torch.Tensor:
    y = _symlog(values)
    K = int(centers_log.numel())
    device = values.device
    centers = centers_log.to(device=device, dtype=y.dtype)
    idx_r = torch.searchsorted(centers, y, right=True)
    idx_l = torch.clamp(idx_r - 1, min=0)
    idx_r = torch.clamp(idx_r, max=K - 1)
    idx_l = torch.clamp(idx_l, max=K - 1)
    c_l = centers[idx_l]
    c_r = centers[idx_r]
    denom = (c_r - c_l).clamp(min=1e-8)
    frac = torch.where(idx_r == idx_l, torch.zeros_like(denom), (y - c_l) / denom)
    oh_l = F.one_hot(idx_l, K).float()
    oh_r = F.one_hot(idx_r, K).float()
    return oh_l * (1.0 - frac).unsqueeze(-1) + oh_r * frac.unsqueeze(-1)


def _expectation_from_logits(logits: torch.Tensor, centers_log: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=-1)
    centers = centers_log.to(device=logits.device, dtype=probs.dtype).view(*([1] * (probs.ndim - 1)), -1)
    return _symexp((probs * centers).sum(dim=-1))


def _atanh_clamped(action: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a = action.clamp(-1.0 + eps, 1.0 - eps)
    return 0.5 * (torch.log1p(a) - torch.log1p(-a))


def _tanh_normal_log_prob_per_dim(
    action: torch.Tensor,
    mean_pre_tanh: torch.Tensor,
    log_std: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    pre_tanh = _atanh_clamped(action, eps=eps)
    inv_std = torch.exp(-log_std)
    normal_logp = -0.5 * (
        ((pre_tanh - mean_pre_tanh) * inv_std).pow(2)
        + 2.0 * log_std
        + math.log(2.0 * math.pi)
    )
    squash_correction = torch.log((1.0 - action.pow(2)).clamp_min(eps))
    return normal_logp - squash_correction


def _valid_future_mask(done_future: torch.Tensor, act_mask_future: Optional[torch.Tensor]) -> torch.Tensor:
    """Keep terminal transitions, mask steps after a previous terminal."""
    B, H = done_future.shape
    prev_done = torch.cat(
        [torch.zeros(B, 1, device=done_future.device, dtype=done_future.dtype), done_future[:, :-1].float()],
        dim=1,
    )
    alive = torch.cumprod(1.0 - prev_done.float(), dim=1) > 0.5
    if act_mask_future is not None:
        alive = alive & (act_mask_future > 0)
    return alive


def _future_state_returns(
    rewards_tail: torch.Tensor,
    dones_tail: torch.Tensor,
    horizon: int,
    gamma: float,
) -> torch.Tensor:
    """Reward-to-go targets for predicted future states.

    ``rewards_tail[:, j]`` is the reward for the transition that produced
    predicted state ``j``. Therefore V(state_j) starts from reward ``j+1``.
    Extra rewards after the prediction horizon are used when ``seq_len`` is
    larger than ``context_length + horizon``. Terminal predicted states get
    zero value.
    """
    B, R = rewards_tail.shape
    H = int(horizon)
    if R < H:
        raise ValueError(f"need at least horizon={H} rewards, got {R}")
    out_tail = torch.zeros_like(rewards_tail)
    for j in range(R - 2, -1, -1):
        cont_after_j = 1.0 - dones_tail[:, j].float()
        out_tail[:, j] = cont_after_j * (
            rewards_tail[:, j + 1] + float(gamma) * out_tail[:, j + 1]
        )
    return out_tail[:, :H]


def _build_batch(batch: dict[str, torch.Tensor], args: argparse.Namespace, device: torch.device) -> dict[str, torch.Tensor]:
    obs = batch["obs"].to(device, non_blocking=True)
    if args.observation_representation == OBSERVATION_REPRESENTATION_ROACH_PPO:
        if is_packed_ppo_birdview(obs):
            obs = unpack_ppo_birdview(obs)
        elif tuple(obs.shape[-3:]) != (15, 192, 192):
            raise ValueError(
                "ROACH PPO observations must be packed (3,192,192) or dense "
                f"(15,192,192), got {tuple(obs.shape)}"
            )
    else:
        obs = obs.float()
    act = batch["act"].to(device, non_blocking=True).float()
    teacher_act = batch.get("teacher_act")
    if teacher_act is None:
        teacher_act = act
    else:
        teacher_act = teacher_act.to(device, non_blocking=True).float()
    teacher_action_valid = batch.get("teacher_action_valid")
    act_mask = batch["act_mask"].to(device, non_blocking=True)
    rew = batch["rew"].to(device, non_blocking=True).float()
    reward_factors = batch.get("reward_factors")
    terminal_reward = batch.get("terminal_reward")
    terminal_reward_valid = batch.get("terminal_reward_valid")
    safety_events = batch.get("safety_events")
    reward_factor_valid = batch.get("reward_factor_valid")
    if reward_factors is not None:
        reward_factors = reward_factors.to(device, non_blocking=True).float()
    if terminal_reward is not None:
        terminal_reward = terminal_reward.to(device, non_blocking=True).float()
    if terminal_reward_valid is not None:
        terminal_reward_valid = terminal_reward_valid.to(
            device, non_blocking=True
        ).bool()
    if safety_events is not None:
        safety_events = safety_events.to(device, non_blocking=True).float()
    if reward_factor_valid is not None:
        reward_factor_valid = reward_factor_valid.to(device, non_blocking=True).bool()
    # CAT's MetaDrive reward components (md_reward.COMPONENTS), present for md_vector collections only
    reward_components = batch.get("reward_components")
    if reward_components is not None:
        reward_components = reward_components.to(device, non_blocking=True).float()
    done = batch["done"].to(device, non_blocking=True).float()
    transition_valid = batch.get("transition_valid")
    if transition_valid is not None:
        transition_valid = transition_valid.to(device, non_blocking=True).bool()
    if teacher_action_valid is None:
        teacher_action_valid = (
            torch.ones_like(done, dtype=torch.bool)
            if transition_valid is None else transition_valid
        )
    else:
        teacher_action_valid = teacher_action_valid.to(device, non_blocking=True).bool()
    next_obs_valid = batch.get("next_obs_valid")
    if next_obs_valid is not None:
        next_obs_valid = next_obs_valid.to(device, non_blocking=True).bool()
    behavior_value = batch.get("value")
    if behavior_value is not None:
        behavior_value = behavior_value.to(device, non_blocking=True).float()
    behavior_value_valid = batch.get("value_valid")
    if behavior_value_valid is not None:
        behavior_value_valid = behavior_value_valid.to(
            device, non_blocking=True
        ).bool()
    expert_policy_flag = batch.get("expert_policy_flag")
    if expert_policy_flag is None:
        expert_policy_flag = torch.ones_like(done, dtype=torch.bool)
    else:
        expert_policy_flag = expert_policy_flag.to(device, non_blocking=True).bool()
    state_vec = batch["state_vec"].to(device, non_blocking=True).float()
    observation_state = batch.get("observation_state")
    if observation_state is not None:
        observation_state = observation_state.to(
            device, non_blocking=True
        ).float()
    task_ids = batch["emb_id"].to(device, non_blocking=True).long()
    scene_targets = batch.get("scene_targets")
    scene_valid = batch.get("scene_valid")
    if scene_targets is not None:
        scene_targets = scene_targets.to(device, non_blocking=True).long()
        scene_valid = scene_valid.to(device, non_blocking=True).bool()

    ctx = int(args.context_length)
    H = int(args.horizon)
    if obs.shape[1] < ctx + H:
        raise ValueError(f"obs length {obs.shape[1]} too short for context={ctx}, horizon={H}")
    if act.shape[1] < ctx - 1 + H:
        raise ValueError(f"act length {act.shape[1]} too short for context={ctx}, horizon={H}")

    z_context = obs[:, :ctx].contiguous()
    z_target = obs[:, ctx:ctx + H].contiguous()
    state_context = state_vec[:, :ctx, : int(args.state_dim)].contiguous()
    state_target = state_vec[:, ctx:ctx + H, : int(args.state_dim)].contiguous()

    actions_context = torch.zeros(act.shape[0], ctx, act.shape[-1], device=device, dtype=act.dtype)
    actions_context[:, 1:] = act[:, :ctx - 1]
    future_start = ctx - 1
    actions_future = act[:, future_start:future_start + H].contiguous()
    policy_actions_future = teacher_act[:, future_start:future_start + H].contiguous()
    rewards_future = rew[:, future_start:future_start + H].contiguous()
    reward_factors_future = (
        reward_factors[:, future_start:future_start + H].contiguous()
        if reward_factors is not None else None
    )
    dones_future = done[:, future_start:future_start + H].contiguous()
    terminal_reward_future = (
        terminal_reward[:, future_start:future_start + H].contiguous()
        if terminal_reward is not None else None
    )
    terminal_reward_valid_future = (
        terminal_reward_valid[:, future_start:future_start + H].contiguous()
        if terminal_reward_valid is not None
        else torch.zeros_like(dones_future, dtype=torch.bool)
    )
    safety_events_future = (
        safety_events[:, future_start:future_start + H].contiguous()
        if safety_events is not None else None
    )
    reward_factor_valid_future = (
        reward_factor_valid[:, future_start:future_start + H].contiguous()
        if reward_factor_valid is not None else torch.zeros_like(dones_future, dtype=torch.bool)
    )
    value_rewards = rew[:, future_start:].contiguous()
    value_dones = done[:, future_start:].contiguous()
    mask_future = act_mask[:, future_start:future_start + H, 0].contiguous()
    if transition_valid is not None:
        mask_future = transition_valid[:, future_start:future_start + H].contiguous()
    transition_valid_future = _valid_future_mask(dones_future, mask_future)
    if next_obs_valid is None:
        state_valid = transition_valid_future & ~dones_future.bool()
    else:
        state_valid = (
            transition_valid_future
            & next_obs_valid[:, future_start:future_start + H].contiguous()
        )
    expert_future = expert_policy_flag[:, future_start:future_start + H].contiguous()
    teacher_valid_future = teacher_action_valid[
        :, future_start:future_start + H
    ].contiguous()
    # Dynamics follows the executed action, while policy NLL imitates the
    # teacher queried at the resulting on- or off-nominal state.
    action_valid = transition_valid_future & teacher_valid_future
    scene_targets_window = None
    scene_valid_window = None
    if scene_targets is not None:
        # Scene-factor rows: index 0 is the planning keyframe (observation ctx-1), indices 1..H are the
        # observations ctx..ctx+H-1 that the imagined latents predict.
        scene_targets_window = scene_targets[:, future_start:future_start + H + 1].contiguous()
        scene_valid_window = scene_valid[:, future_start:future_start + H + 1].clone()
        scene_valid_window[:, 1:] &= state_valid
    value_targets = None
    value_valid = None
    if behavior_value is not None:
        # z_target[j] is observation ctx+j, so its behavior-value label is
        # value[:, ctx+j]. Unlike the former window-local reconstruction, this
        # target includes the rest of the episode.
        value_targets = behavior_value[:, ctx:ctx + H].contiguous()
        if behavior_value_valid is None:
            value_valid = state_valid
        else:
            value_valid = (
                behavior_value_valid[:, ctx:ctx + H].contiguous()
                & state_valid
            )

    return {
        "z_context": z_context,
        "actions_context": actions_context,
        "actions_future": actions_future,
        "policy_actions_future": policy_actions_future,
        "z_target": z_target,
        "state_context": state_context,
        "state_target": state_target,
        "rewards": rewards_future,
        "reward_factors": reward_factors_future,
        "terminal_reward": terminal_reward_future,
        "terminal_reward_valid": terminal_reward_valid_future,
        "safety_events": safety_events_future,
        "reward_factor_valid": reward_factor_valid_future,
        "dones": dones_future,
        "value_rewards": value_rewards,
        "value_dones": value_dones,
        "transition_valid": transition_valid_future,
        "state_valid": state_valid,
        "action_valid": action_valid,
        "expert_future": expert_future,
        "task_ids": task_ids,
        "value_targets": value_targets,
        "value_valid": value_valid,
        "scene_targets": scene_targets_window,
        "scene_valid": scene_valid_window,
        "ppo_observations": (
            obs[:, :ctx + H].contiguous()
            if args.observation_representation
            == OBSERVATION_REPRESENTATION_ROACH_PPO
            else None
        ),
        "ppo_states": (
            observation_state[:, :ctx + H].contiguous()
            if args.observation_representation
            == OBSERVATION_REPRESENTATION_ROACH_PPO
            else None
        ),
        "md_observations": (
            obs[:, :ctx + H].contiguous()
            if args.observation_representation in VECTOR_REPRESENTATIONS
            else None
        ),
        "reward_components": (
            reward_components[:, future_start:future_start + H].contiguous()
            if reward_components is not None else None
        ),
    }


def _masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    while valid.ndim < x.ndim:
        valid = valid.unsqueeze(-1)
    valid_f = valid.to(dtype=x.dtype)
    return (x * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def _compute_losses(
    model: nn.Module,
    bb: dict[str, torch.Tensor],
    args: argparse.Namespace,
    loss_rms_state: Optional[dict] = None,
    scene_weights: Optional[dict[str, torch.Tensor]] = None,
    risk_head: Optional[nn.Module] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    md_observations = None
    if args.observation_representation == OBSERVATION_REPRESENTATION_ROACH_PPO:
        z_context = None
        ppo_observations = bb["ppo_observations"]
        ppo_states = bb["ppo_states"]
    elif args.observation_representation in VECTOR_REPRESENTATIONS:
        z_context = None
        ppo_observations = None
        ppo_states = None
        md_observations = bb["md_observations"]
    else:
        z_context = bb["z_context"]
        z_target = bb["z_target"]
        ppo_observations = None
        ppo_states = None
    out = model(
        z_context,
        bb["actions_context"],
        bb["actions_future"],
        bb["task_ids"],
        compute_policy=True,
        state_context=bb["state_context"] if bool(args.use_states) else None,
        ppo_observations=ppo_observations,
        ppo_states=ppo_states,
        md_observations=md_observations,
    )
    if args.observation_representation in (OBSERVATION_REPRESENTATION_ROACH_PPO, *VECTOR_REPRESENTATIONS):
        z_target = out["encoder_latent_targets"]
    transition_valid = bb["transition_valid"]
    transition_valid_f = transition_valid.float()
    state_valid = bb["state_valid"]
    state_valid_f = state_valid.float()

    latent_per = F.smooth_l1_loss(
        out["latents"].float(), z_target.float(), reduction="none"
    ).mean(dim=(2, 3))
    latent_loss = (latent_per * state_valid_f).sum() / state_valid_f.sum().clamp(min=1.0)

    rew_twohot = _twohot_symlog_targets(bb["rewards"], out["reward_centers"])
    rew_logq = F.log_softmax(out["reward_logits"].float(), dim=-1)
    rew_ce = -(rew_twohot * rew_logq).sum(dim=-1)
    reward_loss = (
        rew_ce * transition_valid_f
    ).sum() / transition_valid_f.sum().clamp(min=1.0)

    factor_valid = (
        bb["reward_factor_valid"]
        & bb["terminal_reward_valid"]
        & transition_valid
    )
    factor_valid_f = factor_valid.float()
    factor_denom = factor_valid_f.sum().clamp(min=1.0)
    if (
        getattr(args, "reward_factor_kind", REWARD_FACTOR_KIND_VALEO) == REWARD_FACTOR_KIND_CAT
        and bb.get("reward_components") is not None
    ):
        # CAT's MetaDrive reward (md_reward.py): normalised progress + event logits, and the expected reward
        # under CAT's replacement rule as the decomposed reward of the consistency term.
        factor_valid = transition_valid
        factor_valid_f = factor_valid.float()
        md_factor = md_reward.factor_loss(out["reward_factors"], bb["reward_components"], factor_valid)
        reward_factor_loss = md_factor["loss"]
        reconstructed_reward = md_reward.expected_reward(out["reward_factors"])
        consistency_valid_f = factor_valid_f
        reward_consistency_loss = (
            F.smooth_l1_loss(reconstructed_reward, bb["rewards"].float(), reduction="none") * consistency_valid_f
        ).sum() / consistency_valid_f.sum().clamp(min=1.0)
        reward_factor_mae = md_factor["progress_mae"]
        with torch.no_grad():
            # expected-reward error on the steps where an event replaced the progress reward
            event_rows = factor_valid & (bb["reward_components"][..., 1:5] > 0.5).any(dim=-1)
            terminal_reward_mae = _masked_mean((reconstructed_reward - bb["rewards"].float()).abs(), event_rows)
        stopped_go = torch.zeros_like(transition_valid)
        desired_bias_stopped_go = torch.zeros_like(reward_loss)
    elif bb["reward_factors"] is None or bb["terminal_reward"] is None:
        reward_factor_loss = torch.zeros_like(reward_loss)
        reward_consistency_loss = torch.zeros_like(reward_loss)
        reward_factor_mae = torch.zeros_like(reward_loss)
        terminal_reward_mae = torch.zeros_like(reward_loss)
        reconstructed_reward = torch.zeros_like(bb["rewards"])
        consistency_valid_f = torch.zeros_like(transition_valid_f)
        stopped_go = torch.zeros_like(transition_valid)
        desired_bias_stopped_go = torch.zeros_like(reward_loss)
    else:
        factor_targets = torch.cat(
            [bb["reward_factors"].float(), bb["terminal_reward"].abs().unsqueeze(-1)],
            dim=-1,
        )
        factor_per = F.smooth_l1_loss(
            out["reward_factors"].float(),
            normalize_reward_factors(factor_targets),
            reduction="none",
        ).mean(dim=-1)
        reward_factor_loss = (factor_per * factor_valid_f).sum() / factor_denom

        pred_all_factors = denormalize_reward_factors(out["reward_factors"].float())
        pred_factor = pred_all_factors[..., :4]
        terminal_reward_pred = -pred_all_factors[..., 4]
        reward_factor_mae = (
            (pred_factor - bb["reward_factors"].float()).abs().mean(dim=-1)
            * factor_valid_f
        ).sum() / factor_denom
        terminal_reward_mae = (
            (terminal_reward_pred - bb["terminal_reward"].float()).abs()
            * factor_valid_f
        ).sum() / factor_denom
        with torch.no_grad():
            # "Stopped although the simulator says go" rows (the targeted hold coverage): how far the
            # desired-speed factor is over- or under-predicted there. Bias -> 0 is the success signal.
            true_speed = bb["reward_factors"][..., 0].float()
            true_desired = bb["reward_factors"][..., 1].float()
            stopped_go = factor_valid & (true_speed < 0.3) & (true_desired >= 5.9)
            stopped_go_f = stopped_go.float()
            desired_bias_stopped_go = (
                (pred_factor[..., 1].detach() - true_desired) * stopped_go_f
            ).sum() / stopped_go_f.sum().clamp(min=1.0)
        ego_speed, desired_speed, lateral_distance, angle_difference = pred_factor.unbind(-1)
        r_speed = 1.0 - (ego_speed - desired_speed).abs() / 6.0
        r_position = -lateral_distance / 2.0
        r_rotation = -angle_difference
        steer = bb["actions_future"][:, :, 1].float()
        previous_steer = torch.cat(
            [bb["actions_context"][:, -1:, 1].float(), steer[:, :-1]], dim=1
        )
        r_action = torch.where(
            (steer - previous_steer).abs() > 0.01,
            torch.full_like(steer, -0.1),
            torch.zeros_like(steer),
        )
        reconstructed_reward = (
            r_speed + r_position + r_rotation + r_action + terminal_reward_pred
        )
        consistency_per = F.smooth_l1_loss(
            reconstructed_reward, bb["rewards"].float(), reduction="none"
        )
        consistency_valid_f = factor_valid_f
        consistency_denom = consistency_valid_f.sum().clamp(min=1.0)
        reward_consistency_loss = (
            consistency_per * consistency_valid_f
        ).sum() / consistency_denom

    cont_targets = 1.0 - bb["dones"].float()
    cont_bce = F.binary_cross_entropy_with_logits(
        out["cont_logits"].float(), cont_targets.float(), reduction="none"
    )
    cont_loss = (
        cont_bce * transition_valid_f
    ).sum() / transition_valid_f.sum().clamp(min=1.0)

    value_num_heads = int(out["value_logits_all"].shape[2])
    if bb["value_targets"] is not None and bb["value_valid"] is not None:
        value_valid = bb["value_valid"] & transition_valid
        value_valid_f = value_valid.float()
        value_twohot = _twohot_symlog_targets(
            bb["value_targets"], out["value_centers"]
        )
        # Every ensemble head fits the same Monte-Carlo return; the loss is the mean over heads.
        value_logq_all = F.log_softmax(out["value_logits_all"].float(), dim=-1)      # (B,H,K,bins)
        value_ce_heads = -(value_twohot[:, :, None] * value_logq_all).sum(dim=-1)   # (B,H,K)
        value_ce_per_head = (
            value_ce_heads * value_valid_f[..., None]
        ).sum(dim=(0, 1)) / value_valid_f.sum().clamp(min=1.0)
        value_loss = value_ce_per_head.mean()
    else:
        value_valid = torch.zeros_like(transition_valid)
        value_valid_f = value_valid.float()
        value_loss = torch.zeros_like(cont_loss)
        value_ce_per_head = torch.zeros(value_num_heads, device=cont_loss.device)

    # Scene-factor auxiliary head: rule-derived light state and object presence at the keyframe and at
    # every imagined future observation. The latent is not detached, so the imagined states are pushed
    # to carry the causal scene state that the reward/value heads need.
    scene_logits = out.get("scene_logits")
    scene_stats: dict[str, torch.Tensor] = {}
    if scene_logits is not None and bb.get("scene_targets") is not None:
        n_light = len(SCENE_LIGHT_CLASSES)
        scene_t = bb["scene_targets"]                       # (B,H+1,1+n_binary) long
        scene_v = bb["scene_valid"]                         # (B,H+1) bool
        scene_v_f = scene_v.float()
        scene_denom = scene_v_f.sum().clamp(min=1.0)
        light_logits = scene_logits[..., :n_light].float()
        bin_logits = scene_logits[..., n_light:].float()
        light_ce = F.cross_entropy(
            light_logits.reshape(-1, n_light),
            scene_t[..., 0].reshape(-1),
            weight=(scene_weights["light"] if scene_weights is not None else None),
            reduction="none",
        ).view_as(scene_v_f)
        bin_targets = scene_t[..., 1:].float()
        bin_bce = F.binary_cross_entropy_with_logits(
            bin_logits,
            bin_targets,
            pos_weight=(scene_weights["binary"] if scene_weights is not None else None),
            reduction="none",
        ).mean(dim=-1)
        scene_loss = ((light_ce + bin_bce) * scene_v_f).sum() / scene_denom
        with torch.no_grad():
            light_correct = (light_logits.argmax(dim=-1) == scene_t[..., 0]).float()
            scene_stats["scene_light_acc"] = (light_correct * scene_v_f).sum() / scene_denom
            scene_stats["scene_light_acc_keyframe"] = _masked_mean(light_correct[:, 0], scene_v[:, 0])
            scene_stats["scene_light_acc_imagined"] = _masked_mean(light_correct[:, 1:], scene_v[:, 1:])
            if bb["reward_factors"] is not None:
                stopped_rows = (
                    scene_v[:, 1:]
                    & bb["reward_factor_valid"]
                    & (bb["reward_factors"][..., 0].float() < 0.3)
                )
                scene_stats["scene_light_acc_stopped"] = _masked_mean(light_correct[:, 1:], stopped_rows)
                scene_stats["scene_stopped_frac"] = stopped_rows.float().mean()
            bin_pred = bin_logits > 0.0
            bin_true = bin_targets > 0.5
            for i, name in enumerate(SCENE_BINARY_NAMES):
                pos = bin_true[..., i] & scene_v
                scene_stats[f"scene_{name}_acc"] = _masked_mean((bin_pred[..., i] == bin_true[..., i]).float(), scene_v)
                scene_stats[f"scene_{name}_recall"] = _masked_mean(bin_pred[..., i].float(), pos)
                scene_stats[f"scene_{name}_pos_frac"] = pos.float().sum() / scene_denom
            scene_stats["scene_valid_frac"] = scene_v_f.mean()
    else:
        scene_loss = torch.zeros_like(cont_loss)

    if bool(args.use_states):
        state_target_norm = normalize_state_vec(bb["state_target"].float())
        state_per = F.smooth_l1_loss(out["state_pred"].float(), state_target_norm, reduction="none").mean(dim=-1)
        state_loss = (
            state_per * state_valid_f
        ).sum() / state_valid_f.sum().clamp(min=1.0)
    else:
        state_loss = torch.zeros((), device=state_valid.device, dtype=torch.float32)

    action_targets = bb["policy_actions_future"][:, :, : int(args.action_dim)].float()
    mean_pre = out["policy_mean_pre"].float()[:, :, : int(args.action_dim)]
    raw_log_std = out["policy_logstd"].float()[:, :, : int(args.action_dim)]
    log_std = raw_log_std.clamp(
        min=float(args.policy_log_std_min),
        max=float(args.policy_log_std_max),
    )
    nll_dim = -_tanh_normal_log_prob_per_dim(
        action_targets,
        mean_pre,
        log_std,
        eps=float(args.action_tanh_eps),
    )
    action_valid = bb["action_valid"]
    action_valid_f = action_valid.float()
    recovery_valid = action_valid & ~bb["expert_future"]
    clean_valid = action_valid & bb["expert_future"]
    action_nll = (
        nll_dim.sum(dim=-1) * action_valid_f
    ).sum() / action_valid_f.sum().clamp(min=1.0)
    pred_action = torch.tanh(mean_pre.detach())
    action_mae_per = (pred_action - action_targets).abs().mean(dim=-1)
    action_mae = _masked_mean(action_mae_per, action_valid)
    action_mae_recovery = _masked_mean(action_mae_per, recovery_valid)
    action_mae_clean = _masked_mean(action_mae_per, clean_valid)

    use_loss_rms = bool(getattr(args, "use_loss_rms", True))
    if use_loss_rms:
        if loss_rms_state is None:
            raise ValueError("loss_rms_state is required when use_loss_rms=True")
        latent_term, latent_rms = _normalize_with_running_rms(
            latent_loss, key="latent_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        reward_term, reward_rms = _normalize_with_running_rms(
            reward_loss, key="reward_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        reward_factor_term, reward_factor_rms = _normalize_with_running_rms(
            reward_factor_loss, key="reward_factor_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        reward_consistency_term, reward_consistency_rms = _normalize_with_running_rms(
            reward_consistency_loss, key="reward_consistency_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        cont_term, cont_rms = _normalize_with_running_rms(
            cont_loss, key="cont_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        value_term, value_rms = _normalize_with_running_rms(
            value_loss, key="value_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        state_term, state_rms = _normalize_with_running_rms(
            state_loss, key="state_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        action_term, action_rms = _normalize_with_running_rms(
            action_nll, key="action_nll", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        if scene_logits is not None and bb.get("scene_targets") is not None:
            scene_term, scene_rms = _normalize_with_running_rms(
                scene_loss, key="scene_loss", state=loss_rms_state,
                decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
            )
        else:
            scene_term, scene_rms = scene_loss, 1.0
    else:
        (
            latent_term,
            reward_term,
            reward_factor_term,
            reward_consistency_term,
            cont_term,
            value_term,
            state_term,
            action_term,
            scene_term,
        ) = (
            latent_loss,
            reward_loss,
            reward_factor_loss,
            reward_consistency_loss,
            cont_loss,
            value_loss,
            state_loss,
            action_nll,
            scene_loss,
        )
        latent_rms = reward_rms = reward_factor_rms = 1.0
        reward_consistency_rms = cont_rms = value_rms = state_rms = action_rms = scene_rms = 1.0

    total = (
        float(args.latent_loss_weight) * latent_term
        + float(args.reward_loss_weight) * reward_term
        + float(args.reward_factor_loss_weight) * reward_factor_term
        + float(args.reward_consistency_loss_weight) * reward_consistency_term
        + float(args.cont_loss_weight) * cont_term
        + float(args.value_loss_weight) * value_term
        + float(args.state_loss_weight) * state_term
        + float(args.action_loss_weight) * action_term
        + float(getattr(args, "scene_factor_loss_weight", 0.0)) * scene_term
    )

    # Learned collision-risk head (risk_head.py). Supervision is the simulator's recorded outcome
    # only; no rule-derived quantity enters it. The braking-monotonicity term needs a second rollout
    # under a more-braking action sequence, which reuses the encoded context so the observation
    # encoder runs once.
    risk_loss = torch.zeros((), device=total.device)
    risk_mono = torch.zeros((), device=total.device)
    risk_stats: dict[str, torch.Tensor] = {}
    risk_rms = 1.0
    if risk_head is not None and bb.get("safety_events") is not None:
        risk_module = risk_head.module if isinstance(risk_head, DDP) else risk_head
        risk_targets, risk_valid = RiskHead.targets(bb["safety_events"], transition_valid)
        risk_logits = risk_head(out["planning_context"], out["h"])
        risk_out = risk_module.loss(
            risk_logits, risk_targets, risk_valid, pos_weight=float(args.risk_pos_weight)
        )
        risk_loss = risk_out["loss"].float()
        risk_stats = {k: v for k, v in risk_out.items() if k != "loss"}
        if float(args.risk_mono_weight) > 0.0:
            delta = torch.empty(
                out["h"].shape[0], 1, device=out["h"].device
            ).uniform_(float(args.risk_mono_delta_min), float(args.risk_mono_delta_max))
            braked = bb["actions_future"].clone()
            braked[:, :, 0] = (braked[:, :, 0] - delta).clamp(-1.0, 1.0)
            with torch.no_grad():
                braked_out = model(
                    out["z_context"], bb["actions_context"], braked, bb["task_ids"],
                    compute_policy=False, compute_agent_heads=False, decode_latents=False,
                    context_memory=out["context_memory"], planning_context=out["planning_context"],
                )
            risk_mono = risk_module.monotonicity_loss(
                out["planning_context"], out["h"], braked_out["h"]
            )
        risk_total = risk_loss + float(args.risk_mono_weight) * risk_mono
        if use_loss_rms:
            risk_term, risk_rms = _normalize_with_running_rms(
                risk_total, key="risk_head_loss", state=loss_rms_state,
                decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
            )
        else:
            risk_term = risk_total
        total = total + float(args.risk_loss_weight) * risk_term

    with torch.no_grad():
        rew_pred = _expectation_from_logits(out["reward_logits"], out["reward_centers"])
        rew_mae = (
            (rew_pred - bb["rewards"]).abs() * transition_valid_f
        ).sum() / transition_valid_f.sum().clamp(min=1.0)
        cont_pred = (torch.sigmoid(out["cont_logits"]) > 0.5).float()
        cont_acc = (
            (cont_pred == cont_targets).float() * transition_valid_f
        ).sum() / transition_valid_f.sum().clamp(min=1.0)
        if bool(args.use_states):
            state_pred_raw = denormalize_state_vec(out["state_pred"].float())
            state_mae = (
                (state_pred_raw - bb["state_target"].float()).abs().mean(dim=-1)
                * state_valid_f
            ).sum() / state_valid_f.sum().clamp(min=1.0)
        else:
            state_mae = torch.zeros((), device=total.device, dtype=torch.float32)
        z_rel = (
            (out["latents"].float() - z_target.float()).pow(2).mean(dim=(2, 3)).sqrt()
            / z_target.float().pow(2).mean(dim=(2, 3)).sqrt().clamp(min=1e-6)
        )
        z_rel = (
            z_rel * state_valid_f
        ).sum() / state_valid_f.sum().clamp(min=1.0)
        value_ens_mean, value_ens_std = value_ensemble_stats(
            out["value_logits_all"], out["value_centers"]
        )
        if bool(value_valid.any()):
            value_pred = _expectation_from_logits(
                out["value_logits"], out["value_centers"]
            )
            value_mae = (
                (value_pred - bb["value_targets"]).abs() * value_valid_f
            ).sum() / value_valid_f.sum().clamp(min=1.0)
            value_ens_mae = (
                (value_ens_mean - bb["value_targets"]).abs() * value_valid_f
            ).sum() / value_valid_f.sum().clamp(min=1.0)
        else:
            value_mae = torch.zeros((), device=total.device)
            value_ens_mae = torch.zeros((), device=total.device)
        # Ensemble disagreement on expert rows versus perturbed/recovery rows (the latter are further
        # from the expert distribution, so a useful ensemble should disagree more there).
        value_ens_std_expert = _masked_mean(value_ens_std, transition_valid & bb["expert_future"])
        value_ens_std_recovery = _masked_mean(value_ens_std, transition_valid & ~bb["expert_future"])
        reward_bias_stopped_go = _masked_mean(rew_pred - bb["rewards"], stopped_go)
        nll_sum = nll_dim.sum(dim=-1)
        nll_valid = nll_sum.detach()[action_valid]
        action_valid_dim = action_valid.unsqueeze(-1).expand_as(log_std)
        logstd_valid = log_std.detach()[action_valid_dim]
        raw_logstd_valid = raw_log_std.detach()[action_valid_dim]
        target_valid = action_targets.detach()[action_valid_dim]
        pred_valid = pred_action.detach()[action_valid_dim].view(-1, int(args.action_dim))
        target_valid_2d = action_targets.detach()[action_valid].view(-1, int(args.action_dim))
        action_nll_p95 = (
            torch.quantile(nll_valid.float(), 0.95)
            if nll_valid.numel() > 0 else nll_sum.detach().mean()
        )
        logstd_min = logstd_valid.min() if logstd_valid.numel() > 0 else log_std.detach().min()
        logstd_max = logstd_valid.max() if logstd_valid.numel() > 0 else log_std.detach().max()
        raw_logstd_mean = raw_logstd_valid.mean() if raw_logstd_valid.numel() > 0 else raw_log_std.detach().mean()
        raw_logstd_min = raw_logstd_valid.min() if raw_logstd_valid.numel() > 0 else raw_log_std.detach().min()
        raw_logstd_max = raw_logstd_valid.max() if raw_logstd_valid.numel() > 0 else raw_log_std.detach().max()
        action_sat_frac = (
            (target_valid.abs() > 0.95).float().mean()
            if target_valid.numel() > 0 else torch.zeros((), device=total.device)
        )
        if pred_valid.numel() > 0:
            pred_mean = pred_valid.mean(dim=0)
            pred_std = pred_valid.std(dim=0, unbiased=False)
            target_mean = target_valid_2d.mean(dim=0)
            target_std = target_valid_2d.std(dim=0, unbiased=False)
            action_mae_dim = (pred_valid - target_valid_2d).abs().mean(dim=0)

            def _corr_dim(a: torch.Tensor, b: torch.Tensor, dim: int) -> torch.Tensor:
                aa = a[:, dim] - a[:, dim].mean()
                bb_ = b[:, dim] - b[:, dim].mean()
                return (aa * bb_).mean() / (aa.std(unbiased=False) * bb_.std(unbiased=False)).clamp_min(1e-8)

            action_corr_acc = _corr_dim(pred_valid, target_valid_2d, 0)
            action_corr_steer = _corr_dim(pred_valid, target_valid_2d, 1) if int(args.action_dim) > 1 else torch.zeros((), device=total.device)
        else:
            pred_mean = pred_std = target_mean = target_std = action_mae_dim = torch.zeros(
                int(args.action_dim), device=total.device
            )
            action_corr_acc = torch.zeros((), device=total.device)
            action_corr_steer = torch.zeros((), device=total.device)

    metrics = {
        "loss/total": total.detach(),
        "loss/latent": latent_loss.detach(),
        "loss/reward": reward_loss.detach(),
        "loss/reward_factors": reward_factor_loss.detach(),
        "loss/reward_consistency": reward_consistency_loss.detach(),
        "loss/cont": cont_loss.detach(),
        "loss/value": value_loss.detach(),
        "loss/state": state_loss.detach(),
        "loss/action_nll": action_nll.detach(),
        "loss_norm/latent": latent_term.detach(),
        "loss_norm/reward": reward_term.detach(),
        "loss_norm/reward_factors": reward_factor_term.detach(),
        "loss_norm/reward_consistency": reward_consistency_term.detach(),
        "loss_norm/cont": cont_term.detach(),
        "loss_norm/value": value_term.detach(),
        "loss_norm/state": state_term.detach(),
        "loss_norm/action_nll": action_term.detach(),
        "train/reward_mae": rew_mae.detach(),
        "train/reconstructed_reward_mae": (
            ((reconstructed_reward - bb["rewards"]).abs() * consistency_valid_f).sum()
            / consistency_valid_f.sum().clamp(min=1.0)
        ).detach(),
        "train/reward_factor_valid_frac": factor_valid_f.mean().detach(),
        "train/reward_factor_mae": reward_factor_mae.detach(),
        "train/terminal_reward_mae": terminal_reward_mae.detach(),
        "train/terminal_reward_valid_frac": factor_valid_f.mean().detach(),
        "train/state_mae": state_mae.detach(),
        "train/cont_acc": cont_acc.detach(),
        "train/value_mae": value_mae.detach(),
        "train/value_ens_mae": value_ens_mae.detach(),
        "train/value_ens_std": _masked_mean(value_ens_std, transition_valid).detach(),
        "train/value_ens_std_expert": value_ens_std_expert.detach(),
        "train/value_ens_std_recovery": value_ens_std_recovery.detach(),
        "train/value_valid_frac": value_valid_f.mean().detach(),
        "train/desired_bias_stopped_go": desired_bias_stopped_go.detach(),
        "train/reward_bias_stopped_go": reward_bias_stopped_go.detach(),
        "train/stopped_go_frac": stopped_go.float().mean().detach(),
        "loss/scene": scene_loss.detach(),
        "loss_norm/scene": scene_term.detach(),
        "stats/rms_scene": torch.tensor(scene_rms, device=total.device),
        "train/action_mae": action_mae.detach(),
        "train/action_mae_recovery": action_mae_recovery.detach(),
        "train/action_mae_clean": action_mae_clean.detach(),
        "train/action_mae_acc": action_mae_dim[0].detach(),
        "train/action_mae_steer": action_mae_dim[min(1, int(args.action_dim) - 1)].detach(),
        "train/action_pred_acc_mean": pred_mean[0].detach(),
        "train/action_pred_acc_std": pred_std[0].detach(),
        "train/action_pred_steer_mean": pred_mean[min(1, int(args.action_dim) - 1)].detach(),
        "train/action_pred_steer_std": pred_std[min(1, int(args.action_dim) - 1)].detach(),
        "train/action_target_acc_mean": target_mean[0].detach(),
        "train/action_target_acc_std": target_std[0].detach(),
        "train/action_target_steer_mean": target_mean[min(1, int(args.action_dim) - 1)].detach(),
        "train/action_target_steer_std": target_std[min(1, int(args.action_dim) - 1)].detach(),
        "train/action_corr_acc": action_corr_acc.detach(),
        "train/action_corr_steer": action_corr_steer.detach(),
        "train/action_nll_p95": action_nll_p95.detach(),
        "train/action_sat_frac": action_sat_frac.detach(),
        "train/z_rel": z_rel.detach(),
        "train/logstd_mean": log_std.detach()[action_valid].mean() if action_valid.any() else log_std.detach().mean(),
        "train/logstd_min": logstd_min.detach(),
        "train/logstd_max": logstd_max.detach(),
        "train/logstd_raw_mean": raw_logstd_mean.detach(),
        "train/logstd_raw_min": raw_logstd_min.detach(),
        "train/logstd_raw_max": raw_logstd_max.detach(),
        "train/transition_valid_frac": transition_valid_f.mean().detach(),
        "train/state_valid_frac": state_valid_f.mean().detach(),
        "train/expert_action_frac": bb["expert_future"].float().mean().detach(),
        "train/recovery_action_frac": recovery_valid.float().mean().detach(),
        "train/action_supervision_frac": action_valid_f.mean().detach(),
        "stats/rms_latent": torch.tensor(latent_rms, device=total.device),
        "stats/rms_reward": torch.tensor(reward_rms, device=total.device),
        "stats/rms_reward_factors": torch.tensor(reward_factor_rms, device=total.device),
        "stats/rms_reward_consistency": torch.tensor(
            reward_consistency_rms, device=total.device
        ),
        "stats/rms_cont": torch.tensor(cont_rms, device=total.device),
        "stats/rms_value": torch.tensor(value_rms, device=total.device),
        "stats/rms_state": torch.tensor(state_rms, device=total.device),
        "stats/rms_action_nll": torch.tensor(action_rms, device=total.device),
    }
    metrics["loss/risk_head"] = risk_loss.detach()
    metrics["loss/risk_mono"] = risk_mono.detach()
    metrics["stats/rms_risk_head"] = torch.tensor(risk_rms, device=total.device)
    for name, value in risk_stats.items():
        metrics[f"train/risk_{name}"] = value.detach()
    for head_index in range(value_num_heads):
        metrics[f"train/value_head{head_index}_ce"] = value_ce_per_head[head_index].detach()
    for name, value in scene_stats.items():
        metrics[f"train/{name}"] = value.detach()
    return total, metrics


def _save(
    path: Path,
    *,
    step: int,
    model: nn.Module,
    opt,
    scaler,
    args,
    wandb_run_id: Optional[str],
    loss_rms_state: Optional[dict] = None,
    risk_head: Optional[nn.Module] = None,
    risk_opt=None,
) -> None:
    m = model.module if isinstance(model, DDP) else model
    payload = {
        "checkpoint_format": "chunk_world_model",
        "step": int(step),
        "chunk_world_model": m.state_dict(),
        # probe mode freezes the world model, so there is no world-model optimizer to save
        "opt": opt.state_dict() if opt is not None else None,
        "scaler": scaler.state_dict(),
        "args": dict(vars(args)),
        "loss_rms_state": loss_rms_state,
        "model_config": {
            "d_model": int(args.d_model),
            "d_spatial": int(args.d_spatial),
            "n_spatial": int(args.n_spatial),
            "horizon": int(args.horizon),
            "context_length": int(args.context_length),
            "action_dim": int(args.action_dim),
            "model_action_dim": int(args.model_action_dim),
            "n_register": int(args.n_register),
            "n_agent": int(args.n_agent),
            "n_tasks": int(args.n_tasks),
            "n_heads": int(args.n_heads),
            "depth": int(args.depth),
            "policy_depth": int(args.policy_depth),
            "dropout": float(args.dropout),
            "mlp_ratio": float(args.mlp_ratio),
            "time_every": int(args.time_every),
            "space_mode": str(args.space_mode),
            "num_reward_bins": int(args.num_reward_bins),
            "reward_log_low": float(args.reward_log_low),
            "reward_log_high": float(args.reward_log_high),
            "num_value_bins": int(args.num_value_bins),
            "value_log_low": float(args.value_log_low),
            "value_log_high": float(args.value_log_high),
            "policy_log_std_init": float(args.policy_log_std_init),
            "policy_log_std_min": float(args.policy_log_std_min),
            "policy_log_std_max": float(args.policy_log_std_max),
            "action_tanh_eps": float(args.action_tanh_eps),
            "ppo_encoder_ckpt": (
                str(Path(args.ppo_encoder_ckpt).resolve())
                if args.ppo_encoder_ckpt else ""
            ),
            "ppo_encoder_trainable": bool(
                args.observation_representation
                == OBSERVATION_REPRESENTATION_ROACH_PPO
            ),
            "observation_representation": str(
                args.observation_representation
            ),
            "use_states": bool(args.use_states),
            "state_dim": int(args.state_dim),
            "use_agent_heads": True,
            "scorer_arch": str(args.scorer_arch),
            "dynamics_arch": str(args.dynamics_arch),
            "latent_codec_arch": str(args.latent_codec_arch),
            "value_num_heads": int(args.value_num_heads),
            "scene_factor_dim": int(SCENE_FACTOR_DIM if bool(args.scene_factor) else 0),
            "reward_factor_kind": str(getattr(args, "reward_factor_kind", REWARD_FACTOR_KIND_VALEO)),
            "md_value_labels": str(getattr(args, "md_value_labels", "")),
            "md_td3_actor": (
                str(Path(args.md_td3_actor).resolve()) if getattr(args, "md_td3_actor", None) else ""
            ),
            "md_obs_dim": int(getattr(args, "md_obs_dim", 101)),
            "gamma": float(args.gamma),
        },
        "policy_action_type": "continuous",
        "policy_squash": "tanh_normal",
        "wandb_run_id": wandb_run_id,
    }
    if risk_head is not None:
        head = risk_head.module if isinstance(risk_head, DDP) else risk_head
        payload["risk_head"] = head.state_dict()
        payload["risk_head_config"] = head.config_dict()
        if risk_opt is not None:
            payload["risk_head_opt"] = risk_opt.state_dict()
    atomic_torch_save(payload, path)


def train(args: argparse.Namespace) -> None:
    ddp, rank, world_size, local_rank = _init_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    _seed_everything(args.seed + rank)

    if args.observation_representation in VECTOR_REPRESENTATIONS:
        if bool(args.use_states):
            raise ValueError("vector observations already include the ego state; use --no-use_states")
        args.n_spatial = 1
        args.d_spatial = 256
        args.d_model = 256
        # value labels are the expert's values stored by the collector (MetaDrive: the TD3 critic's
        # min(Q1, Q2)(s, pi(s)) or the FQE values)
        value_source = "teacher"
        value_gamma = None
    else:
        if bool(args.use_states):
            raise ValueError(
                "ROACH PPO features already include PPO state; use --no-use_states"
            )
        if not args.ppo_encoder_ckpt:
            raise ValueError(
                "--ppo_encoder_ckpt is required for observation_representation=roach_ppo"
            )
        args.n_spatial = 1
        args.d_spatial = 256
        args.d_model = 256
        dataset_h, dataset_w = 192, 192
        observation_key = "ppo_birdview"
        state_key = "ppo_state"
        load_latents = False
        value_source = "teacher"
        value_gamma = None

    if args.observation_representation not in VECTOR_REPRESENTATIONS:
        dataset = WMDataset(
            data_dir=args.data_dirs,
            frames_dir=args.frame_dirs,
            seq_len=args.seq_len,
            img_h=dataset_h,
            img_w=dataset_w,
            shard_size=args.shard_size,
            cache_mb=args.cache_mb,
            action_dim=args.model_action_dim,
            state_dim=args.state_dim,
            tasks_json=args.tasks_json,
            tasks=TASK_SET,
            strict_tasks=False,
            verbose=_is_rank0(),
            frame_stride=int(args.frame_stride),
            load_latents=load_latents,
            terminal_padding=bool(args.terminal_padding),
            min_valid_transitions=int(args.context_length),
            terminal_window_stride=int(args.terminal_window_stride),
            value_gamma=value_gamma,
            observation_key=observation_key,
            state_key=state_key,
            value_source=value_source,
            frame_mmap_index=args.frame_mmap_index,
            keep_packed_observations=bool(args.frame_mmap_index),
            mmap_cache_files=int(args.mmap_cache_files),
            build_source_sample_indices=False,
        )
        if bool(args.scene_factor):
            # Wrapped before the samplers: they call locality_blocks()/len() on this object.
            dataset = CocLabelledDataset(
                dataset,
                version=str(args.coc_version),
                verbose=_is_rank0(),
            )
        if args.block_shuffle:
            sampler = BlockShuffleBatchSampler(
                dataset.locality_blocks(args.shuffle_block_size),
                args.batch_size,
                rank=rank,
                world_size=world_size,
                seed=args.seed,
                active_blocks=args.shuffle_buffer_blocks,
                drop_last=True,
            )
            loader_kw = dict(
                dataset=dataset,
                batch_sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=True,
                persistent_workers=(args.num_workers > 0),
                worker_init_fn=_worker_init_fn,
                collate_fn=collate_batch,
            )
        else:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if ddp else None
            loader_kw = dict(
                dataset=dataset, batch_size=args.batch_size, sampler=sampler,
                shuffle=(sampler is None), num_workers=args.num_workers,
                pin_memory=True, drop_last=True,
                persistent_workers=(args.num_workers > 0),
                worker_init_fn=_worker_init_fn, collate_fn=collate_batch,
            )
        if args.num_workers > 0:
            loader_kw["prefetch_factor"] = args.prefetch_factor
        loader = DataLoader(**loader_kw)
    else:
        # CAT's MetaDrive collection (md_dataset.py): every transition is a
        # keyframe, kept in memory; plain uniform sampling over keyframes
        dataset = MdWindowDataset(
            args.md_collection_dir,
            context_length=int(args.context_length),
            horizon=int(args.horizon),
            value_labels=str(args.md_value_labels),
            verbose=_is_rank0(),
        )
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if ddp else None
        loader_kw = dict(
            dataset=dataset, batch_size=args.batch_size, sampler=sampler,
            shuffle=(sampler is None), num_workers=args.num_workers,
            pin_memory=True, drop_last=True,
            persistent_workers=(args.num_workers > 0),
            worker_init_fn=_worker_init_fn,
        )
        if args.num_workers > 0:
            loader_kw["prefetch_factor"] = args.prefetch_factor
        loader = DataLoader(**loader_kw)

    model = ChunkWorldModel(
        d_model=args.d_model,
        d_spatial=args.d_spatial,
        n_spatial=args.n_spatial,
        horizon=args.horizon,
        action_dim=args.action_dim,
        model_action_dim=args.model_action_dim,
        n_register=args.n_register,
        n_agent=args.n_agent,
        n_heads=args.n_heads,
        depth=args.depth,
        policy_depth=args.policy_depth,
        dropout=args.dropout,
        mlp_ratio=args.mlp_ratio,
        time_every=args.time_every,
        space_mode=args.space_mode,
        n_tasks=args.n_tasks,
        reward_num_bins=args.num_reward_bins,
        reward_log_low=args.reward_log_low,
        reward_log_high=args.reward_log_high,
        value_num_bins=args.num_value_bins,
        value_log_low=args.value_log_low,
        value_log_high=args.value_log_high,
        policy_log_std_init=args.policy_log_std_init,
        use_states=args.use_states,
        state_dim=args.state_dim,
        scorer_arch=args.scorer_arch,
        dynamics_arch=args.dynamics_arch,
        latent_codec_arch=args.latent_codec_arch,
        observation_representation=args.observation_representation,
        value_num_heads=int(args.value_num_heads),
        value_head_dropout=float(args.value_head_dropout),
        scene_factor_dim=(SCENE_FACTOR_DIM if bool(args.scene_factor) else 0),
        reward_factor_kind=str(getattr(args, "reward_factor_kind", REWARD_FACTOR_KIND_VALEO)),
        md_obs_dim=int(getattr(args, "md_obs_dim", 101)),
    ).to(device)
    if args.observation_representation == OBSERVATION_REPRESENTATION_ROACH_PPO:
        load_roach_ppo_encoder_weights(
            model.observation_encoder, args.ppo_encoder_ckpt
        )
    elif args.observation_representation == OBSERVATION_REPRESENTATION_MD_VECTOR:
        load_md_td3_encoder_weights(model.observation_encoder, args.md_td3_actor)
    scene_weights = None
    if bool(args.scene_factor):
        # Class weights from label prevalence: rare light states (yellow, green) and rare objects
        # (pedestrians, direct-path vehicles) would otherwise be drowned by the empty-road majority.
        scene_stats = dataset.scene_class_stats()
        light_p = scene_stats["light"].clamp(min=1e-4)
        light_w = (light_p.mean() / light_p).clamp(max=float(args.scene_factor_weight_cap))
        bin_p = scene_stats["binary"].clamp(min=1e-4, max=1.0 - 1e-4)
        pos_w = ((1.0 - bin_p) / bin_p).clamp(max=float(args.scene_factor_weight_cap))
        scene_weights = {"light": light_w.to(device), "binary": pos_w.to(device)}
        if _is_rank0():
            print(
                f"[chunk] scene-factor head: rows={int(scene_stats['rows'])} "
                f"light prevalence={[round(float(x), 4) for x in scene_stats['light']]} weights={[round(float(x), 2) for x in light_w]} "
                f"binary prevalence={dict(zip(SCENE_BINARY_NAMES, [round(float(x), 4) for x in scene_stats['binary']]))} "
                f"pos_weight={[round(float(x), 2) for x in pos_w]}"
            )
    # Safety events remain stored for diagnostics but are not planning targets.
    dormant_heads = [model.safety_event_head]
    if float(args.value_loss_weight) <= 0.0:
        dormant_heads.extend(model.value_heads)
    for dormant_head in dormant_heads:
        dormant_head.eval()
        for param in dormant_head.parameters():
            param.requires_grad = False
    probe_mode = bool(args.risk_head) and bool(args.risk_head_probe)
    if probe_mode:
        # Probe: the world model is frozen and only the risk head learns, which measures what the latents
        # already encode. A fully frozen module must stay outside DDP (no gradient to reduce).
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        if _is_rank0():
            print("[chunk] probe mode: world model frozen, training the risk head only")
    if ddp and not probe_mode:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)

    trainable = [param for param in model.parameters() if param.requires_grad]
    opt = (
        torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
        if trainable else None
    )

    risk_head = None
    risk_opt = None
    if bool(args.risk_head):
        risk_head = RiskHead(
            d_latent=int(args.d_model),
            hidden=int(args.risk_head_hidden),
            dropout=float(args.risk_head_dropout),
            detach_inputs=bool(args.risk_head_detach_inputs),
            event_weights=[float(x) for x in args.risk_event_weights],
            n_events=len(args.risk_event_weights),
            event_names=(
                MD_EVENTS if args.observation_representation == OBSERVATION_REPRESENTATION_MD_VECTOR
                else None
            ),
        ).to(device)
        if _is_rank0():
            print(f"[chunk] risk head: {risk_head.config_dict()} "
                  f"pos_weight={args.risk_pos_weight} mono_weight={args.risk_mono_weight}")
        if ddp:
            risk_head = DDP(risk_head, device_ids=[local_rank], broadcast_buffers=False)
        risk_opt = torch.optim.AdamW(
            [p for p in risk_head.parameters() if p.requires_grad],
            lr=float(args.risk_head_lr), weight_decay=1e-4,
        )
    scaler = GradScaler(
        enabled=(device.type == "cuda" and args.amp),
        init_scale=float(args.amp_init_scale),
    )

    step = 0
    wandb_run_id = None
    ckpt_dir = Path(args.ckpt_dir)
    loss_rms_state = {
        "latent_loss": None,
        "reward_loss": None,
        "reward_factor_loss": None,
        "reward_consistency_loss": None,
        "cont_loss": None,
        "value_loss": None,
        "state_loss": None,
        "action_nll": None,
        "scene_loss": None,
        "risk_head_loss": None,
    }
    resume_path = resolve_resume_path(args.resume, ckpt_dir)
    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        (model.module if isinstance(model, DDP) else model).load_state_dict(ck["chunk_world_model"], strict=True)
        try:
            if opt is not None and ck.get("opt") is not None:
                opt.load_state_dict(ck["opt"])
        except ValueError:
            old_encoder_trainable = bool(
                ck.get("model_config", {}).get("ppo_encoder_trainable", False)
            )
            if (
                args.observation_representation
                != OBSERVATION_REPRESENTATION_ROACH_PPO
                or old_encoder_trainable
            ):
                raise
            if _is_rank0():
                print(
                    "[chunk] checkpoint predates trainable PPO encoder; "
                    "keeping model/step and starting a fresh optimizer"
                )
        scaler.load_state_dict(ck["scaler"])
        if risk_head is not None:
            # the risk head and its optimizer resume with the model
            head = risk_head.module if isinstance(risk_head, DDP) else risk_head
            if "risk_head" in ck:
                head.load_state_dict(ck["risk_head"], strict=True)
                if risk_opt is not None and ck.get("risk_head_opt") is not None:
                    risk_opt.load_state_dict(ck["risk_head_opt"])
                if _is_rank0():
                    print("[chunk] resumed the risk head from checkpoint")
            elif _is_rank0():
                print("[chunk] checkpoint has no risk head; starting it fresh")
        step = int(ck.get("step", 0))
        wandb_run_id = ck.get("wandb_run_id")
        lr_state = ck.get("loss_rms_state")
        if isinstance(lr_state, dict):
            for k in loss_rms_state:
                if k in lr_state:
                    try:
                        v = float(lr_state[k])
                    except Exception:
                        v = float("nan")
                    loss_rms_state[k] = v if math.isfinite(v) and v > 0 else None
        if _is_rank0():
            print(f"[chunk] resumed {resume_path} at step {step}")
    elif args.resume is not None and _is_rank0():
        target = describe_resume_target(args.resume, ckpt_dir)
        print(f"[chunk] resume requested but checkpoint not found: {target}; starting fresh")
    elif args.init_chunk_dynamics_ckpt:
        init_path = Path(args.init_chunk_dynamics_ckpt)
        if not init_path.is_file():
            raise FileNotFoundError(f"--init_chunk_dynamics_ckpt not found: {init_path}")
        ck = torch.load(init_path, map_location="cpu", weights_only=False)
        sd = ck.get("chunk_world_model", ck.get("model", ck))
        model_module_for_init = model.module if isinstance(model, DDP) else model
        missing, unexpected = model_module_for_init.load_state_dict(sd, strict=False)
        allowed_missing_prefixes = (
            "reward_scorer.",
            "value_scorer.",
            "state_scorer.",
        )
        # Heads the current configuration does not build at all (their weights are simply not
        # used by this run) are allowed to be present in the initializer.
        allowed_unexpected_prefixes = tuple(
            prefix for prefix, built in (
                ("scene_factor_head.", getattr(model_module_for_init, "scene_factor_head", None) is not None),
            ) if not built
        )
        bad_missing = [
            key for key in missing
            if not key.startswith(allowed_missing_prefixes)
        ]
        unexpected = [
            key for key in unexpected
            if not (allowed_unexpected_prefixes and key.startswith(allowed_unexpected_prefixes))
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"incompatible chunk initializer {init_path}: "
                f"missing={bad_missing[:20]} unexpected={unexpected[:20]}"
            )
        if _is_rank0():
            if not missing and not unexpected:
                print(f"[chunk-bc] initialized complete model from {init_path}")
            else:
                print(
                    f"[chunk-bc] initialized legacy model from {init_path}; "
                    f"new_scorer_tensors={len(missing)} start fresh"
                )

    if wandb is not None and _is_rank0() and not args.no_wandb:
        kwargs = dict(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
        if wandb_run_id and bool(args.wandb_new_run):
            # W&B only accepts increasing steps: resuming below the old run's last logged step (after
            # rolling back to an earlier checkpoint) would silently drop every metric, so start fresh.
            print(f"[chunk] --wandb_new_run: not resuming W&B run {wandb_run_id}", flush=True)
            wandb_run_id = None
        if wandb_run_id:
            kwargs.update(id=wandb_run_id, resume="must")
        wandb.init(**kwargs)
        wandb_run_id = wandb.run.id

    if _is_rank0():
        print(
            f"[chunk] train: samples={len(dataset)} batch={args.batch_size} world={world_size} "
            f"ctx={args.context_length} horizon={args.horizon} seq_len={args.seq_len} "
            f"raw_latent=({args.n_spatial},{args.d_spatial}) "
            f"planning_latent=({args.n_spatial},{args.d_model}) "
            f"representation={args.observation_representation} "
            f"use_states={args.use_states} value_source={value_source} "
            f"ppo_encoder_trainable={args.observation_representation == OBSERVATION_REPRESENTATION_ROACH_PPO}"
        )

    epoch = 0
    if step > 0 and isinstance(sampler, BlockShuffleBatchSampler):
        # Resume inside the epoch instead of replaying it from batch 0: the block-shuffle order is a
        # function of (seed, epoch), so skipping the batches already consumed continues the same stream.
        batches_per_epoch = max(1, len(sampler))
        epoch = step // batches_per_epoch
        sampler.set_skip_batches(step % batches_per_epoch)
        if _is_rank0():
            print(
                f"[chunk] resume: continuing epoch {epoch} at batch {step % batches_per_epoch} "
                f"of {batches_per_epoch}",
                flush=True,
            )
    pbar = tqdm(total=args.max_steps, initial=step, disable=not _is_rank0(), desc="chunk")
    grad_accum = max(1, int(args.grad_accum))

    def _zero_grads() -> None:
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        if risk_opt is not None:
            risk_opt.zero_grad(set_to_none=True)

    _zero_grads()

    def _save_checkpoints(current_step: int, *, tag: Optional[str] = None) -> None:
        """Periodic snapshot + latest.pt (rank 0). ``tag`` forces an extra named snapshot."""
        if not _is_rank0():
            return
        due = current_step > 0 and args.save_every > 0 and current_step % args.save_every == 0
        if tag is None and not due:
            return
        snapshot_path = ckpt_dir / (
            f"{tag}_step_{current_step:07d}.pt" if tag else f"step_{current_step:07d}.pt"
        )
        for path in (snapshot_path, ckpt_dir / "latest.pt"):
            _save(
                path,
                step=current_step,
                model=model,
                opt=opt,
                scaler=scaler,
                args=args,
                wandb_run_id=wandb_run_id,
                loss_rms_state=loss_rms_state,
                risk_head=risk_head,
                risk_opt=risk_opt,
            )
        print(f"[chunk] saved {snapshot_path} and {ckpt_dir / 'latest.pt'}", flush=True)

    # A skipped update leaves the parameters untouched, so a run that keeps skipping trains nothing.
    # Run 2ulpkjq8 skipped 243k consecutive steps (the AMP scale halved to 0 on the way) while its
    # progress bar kept moving; now the run aborts loudly instead, keeping a resumable snapshot.
    consecutive_skips = 0

    def _record_skip(current_step: int, kind: str) -> None:
        nonlocal consecutive_skips
        consecutive_skips += 1
        if _is_rank0() and wandb is not None and getattr(wandb, "run", None) is not None:
            wandb.log(
                {
                    "debug/consecutive_skips": float(consecutive_skips),
                    "debug/amp_scale": float(scaler.get_scale()),
                },
                step=current_step,
            )
        if consecutive_skips >= int(args.max_consecutive_skips):
            _save_checkpoints(current_step, tag="abort")
            raise RuntimeError(
                f"[chunk] {consecutive_skips} consecutive optimizer updates skipped (last: non-finite "
                f"{kind} at step {current_step}, AMP scale {scaler.get_scale():.3g}); the run would "
                f"otherwise continue without learning. State saved under {ckpt_dir} "
                "(abort_step_*.pt and latest.pt)."
            )

    while step < args.max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch_idx, batch in enumerate(loader):
            if step >= args.max_steps:
                break
            current_lr = _learning_rate(args, step)
            for group in (opt.param_groups if opt is not None else []):
                group["lr"] = current_lr
            bb = _build_batch(batch, args, device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda" and args.amp)):
                loss, metrics = _compute_losses(
                    model, bb, args, loss_rms_state, scene_weights=scene_weights,
                    risk_head=risk_head,
                )
            metrics["train/lr"] = torch.tensor(current_lr, device=device)
            bad_loss = torch.tensor(
                0 if torch.isfinite(loss.detach()).all() else 1,
                device=device,
                dtype=torch.int32,
            )
            if ddp:
                dist.all_reduce(bad_loss, op=dist.ReduceOp.MAX)
            if int(bad_loss.item()) != 0:
                if _is_rank0():
                    bad_metrics = _nonfinite_metric_summary(metrics)
                    print(
                        f"[chunk] WARNING: non-finite loss at step {step}; "
                        f"skipping optimizer update; bad={bad_metrics}",
                        flush=True,
                    )
                    if wandb is not None and getattr(wandb, "run", None) is not None:
                        wandb.log(
                            {
                                "debug/nonfinite_loss_skip": 1.0,
                                "debug/nonfinite_loss_step": float(step),
                            },
                            step=step,
                        )
                _zero_grads()
                _record_skip(step, "loss")
                _save_checkpoints(step)
                step += 1
                pbar.update(1)
                continue
            scaler.scale(loss / grad_accum).backward()

            do_step = ((step + 1) % grad_accum == 0)
            if do_step:
                step_params = [p for p in model.parameters() if p.requires_grad]
                if risk_head is not None:
                    step_params += [p for p in risk_head.parameters() if p.requires_grad]
                if args.grad_clip > 0:
                    if opt is not None:
                        scaler.unscale_(opt)
                    if risk_opt is not None:
                        scaler.unscale_(risk_opt)
                    grad_norm = _grad_total_norm(step_params)
                    bad_grad = torch.tensor(
                        0 if torch.isfinite(grad_norm.detach()).all() else 1,
                        device=device,
                        dtype=torch.int32,
                    )
                    if ddp:
                        dist.all_reduce(bad_grad, op=dist.ReduceOp.MAX)
                    if int(bad_grad.item()) != 0:
                        if _is_rank0():
                            print(
                                f"[chunk] WARNING: non-finite grad at step {step}; "
                                "skipping optimizer update",
                                flush=True,
                            )
                            if wandb is not None and getattr(wandb, "run", None) is not None:
                                wandb.log(
                                    {
                                        "debug/nonfinite_grad_skip": 1.0,
                                        "debug/grad_norm": float("nan"),
                                    },
                                    step=step,
                                )
                        _zero_grads()
                        # Back off the AMP scale as GradScaler would, but never below the floor: repeated
                        # skips otherwise drive the scale to exactly 0 and every later unscale is NaN.
                        scaler.update(
                            new_scale=max(float(scaler.get_scale()) * 0.5, float(args.amp_min_scale))
                        )
                        _record_skip(step, "grad")
                        _save_checkpoints(step)
                        step += 1
                        pbar.update(1)
                        continue
                    nn.utils.clip_grad_norm_(step_params, float(args.grad_clip))
                if opt is not None:
                    scaler.step(opt)
                if risk_opt is not None:
                    scaler.step(risk_opt)
                scaler.update()
                _zero_grads()
                consecutive_skips = 0

            if _is_rank0() and (step % args.log_every == 0):
                msg = (
                    f"step {step:07d} | loss={metrics['loss/total'].item():.4f} "
                    f"| z={metrics['loss/latent'].item():.4f} "
                    f"| rew={metrics['loss/reward'].item():.4f} "
                    f"| cont={metrics['loss/cont'].item():.4f} "
                    f"| value={metrics['loss/value'].item():.4f} "
                    f"| state={metrics['loss/state'].item():.4f} "
                    f"| act={metrics['loss/action_nll'].item():.4f} "
                    f"| rew_mae={metrics['train/reward_mae'].item():.3f} "
                    f"| value_mae={metrics['train/value_mae'].item():.3f} "
                    f"| state_mae={metrics['train/state_mae'].item():.3f} "
                    f"| act_mae={metrics['train/action_mae'].item():.3f}"
                )
                print(msg, flush=True)
                if wandb is not None and getattr(wandb, "run", None) is not None:
                    wandb.log({k: float(v.detach().cpu()) for k, v in metrics.items()}, step=step)
                pbar.set_postfix(loss=f"{metrics['loss/total'].item():.4f}")

            do_eval_step = (
                _is_rank0()
                and args.eval_every > 0
                and step % args.eval_every == 0
            )
            do_viz = do_eval_step and not bool(args.disable_recon_eval)
            if do_viz:
                if args.observation_representation == OBSERVATION_REPRESENTATION_ROACH_PPO:
                    _log_roach_ppo_viz(bb=bb, args=args, step=step)

            _save_checkpoints(step)

            step += 1
            pbar.update(1)
        epoch += 1

    if _is_rank0():
        final_snapshot_path = ckpt_dir / f"step_{step:07d}.pt"
        _save(
            final_snapshot_path,
            step=step,
            model=model,
            opt=opt,
            scaler=scaler,
            args=args,
            wandb_run_id=wandb_run_id,
            loss_rms_state=loss_rms_state,
            risk_head=risk_head,
            risk_opt=risk_opt,
        )
        _save(
            ckpt_dir / "latest.pt",
            step=step,
            model=model,
            opt=opt,
            scaler=scaler,
            args=args,
            wandb_run_id=wandb_run_id,
            loss_rms_state=loss_rms_state,
            risk_head=risk_head,
            risk_opt=risk_opt,
        )
        print(
            f"[chunk] saved final {final_snapshot_path} and "
            f"{ckpt_dir / 'latest.pt'}"
        )
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dirs", nargs="+", default=None, help="CARLA (roach_ppo) data directories")
    p.add_argument("--frame_dirs", nargs="+", default=None)
    p.add_argument("--tasks_json", type=str, default=None)
    p.add_argument("--md_collection_dir", type=str, default=None,
                   help="md_vector: output directory of mixed_quality_md/collect.py (CAT's MetaDrive benchmark)")
    p.add_argument("--md_td3_actor", type=str, default=None,
                   help="md_vector: TD3 actor file (<prefix>_actor) whose first two layers initialise the encoder")
    p.add_argument("--md_value_labels", choices=("fqe", "teacher"), default="fqe",
                   help="md_vector value labels: fqe = the deterministic expert's value fitted by "
                        "mixed_quality_md/fqe_values.py; teacher = the collector's TD3 critic min(Q1, Q2), which "
                        "sits far below the realised return")
    p.add_argument("--ckpt_dir", type=str, default="./runs/safer/stage1")
    p.add_argument("--resume", nargs="?", const=RESUME_LATEST_SENTINEL, default=None, help=RESUME_ARG_HELP)
    p.add_argument("--init_chunk_dynamics_ckpt", type=str, default=None,
                   help="Checkpoint whose weights initialise the model (stage 2 starts from stage 1's).")

    p.add_argument("--shard_size", type=int, default=0)
    p.add_argument("--frame_stride", type=int, default=1)
    p.add_argument("--seq_len", type=int, default=48)
    p.add_argument("--terminal_padding", action=argparse.BooleanOptionalAction, default=True,
                   help="Add one masked, terminal-padded window for each usable short episode.")
    p.add_argument("--terminal_window_stride", type=int, default=0,
                   help="With --terminal_padding, also add padded windows starting every N ticks before each "
                        "terminal so the terminal transition (e.g. a collision) lands at every horizon offset; "
                        "full windows never cross a terminal. 0 disables (default, unchanged behaviour).")
    p.add_argument(
        "--frame_mmap_index",
        type=str,
        default="",
        help="PPO packed-frame byte-offset index produced by build_ppo_frame_mmap_index.py.",
    )
    p.add_argument(
        "--block_shuffle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Shuffle logical contiguous window blocks for external-disk locality.",
    )
    p.add_argument("--shuffle_block_size", type=int, default=512)
    p.add_argument("--shuffle_buffer_blocks", type=int, default=128)
    p.add_argument("--mmap_cache_files", type=int, default=128)
    p.add_argument("--context_length", type=int, default=16)
    p.add_argument("--horizon", type=int, default=16)

    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--policy_depth", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_register", type=int, default=2)
    p.add_argument("--n_agent", type=int, default=1)
    p.add_argument("--n_tasks", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--mlp_ratio", type=float, default=4.0)
    p.add_argument("--time_every", type=int, default=1)
    p.add_argument("--space_mode", type=str, default="wm_agent_cautious")
    p.add_argument(
        "--scorer_arch",
        type=str,
        default="simdist_latent",
        choices=["simdist_latent", "legacy_hidden"],
        help="Scorer heads consume explicit latent/action/task inputs by default, matching SimDist.",
    )
    p.add_argument(
        "--dynamics_arch",
        type=str,
        default=DYNAMICS_ARCH_SIMDIST,
        choices=[DYNAMICS_ARCH_SIMDIST],
        help="Planning-oriented action-query decoder architecture.",
    )
    p.add_argument(
        "--latent_codec_arch",
        type=str,
        default=LATENT_CODEC_MLP,
        choices=[LATENT_CODEC_MLP],
        help="Learned tokenizer-latent compressor/decompressor used around the compact planner.",
    )
    p.add_argument(
        "--observation_representation",
        choices=[
            OBSERVATION_REPRESENTATION_ROACH_PPO,
            OBSERVATION_REPRESENTATION_MD_VECTOR,
                ],
        default=OBSERVATION_REPRESENTATION_ROACH_PPO,
        help="The exact ROACH PPO feature encoder (initialized from --ppo_encoder_ckpt), "
             "or CAT's MetaDrive vector with an MLP initialized from --md_td3_actor; the encoders train jointly.",
    )
    p.add_argument(
        "--ppo_encoder_ckpt",
        type=str,
        default="",
        help="ROACH PPO checkpoint used to initialize the trainable BEV/state encoder.",
    )

    p.add_argument("--action_dim", type=int, default=2)
    p.add_argument("--model_action_dim", type=int, default=16)
    p.add_argument("--use_states", action=argparse.BooleanOptionalAction, default=False,
                   help="Condition chunk dynamics on context state_vec as PROPRIO tokens and predict future state_vec.")
    p.add_argument("--state_dim", type=int, default=6)
    p.add_argument("--policy_log_std_init", type=float, default=-2.0)
    p.add_argument("--policy_log_std_min", type=float, default=-2.0)
    p.add_argument("--policy_log_std_max", type=float, default=1.0)
    p.add_argument("--action_tanh_eps", type=float, default=1e-3,
                   help="Clamp epsilon for tanh-Gaussian action targets. Larger values avoid infinite NLL on exact +/-1 actions.")

    p.add_argument("--num_reward_bins", type=int, default=101)
    p.add_argument("--reward_log_low", type=float, default=-3.0)
    p.add_argument("--reward_log_high", type=float, default=3.0)
    p.add_argument("--num_value_bins", type=int, default=101)
    p.add_argument("--value_log_low", type=float, default=-10.0)
    p.add_argument("--value_log_high", type=float, default=10.0)
    p.add_argument("--gamma", type=float, default=0.985)

    p.add_argument("--latent_loss_weight", type=float, default=1.0)
    p.add_argument("--reward_loss_weight", type=float, default=1.0)
    p.add_argument("--reward_factor_loss_weight", type=float, default=1.0)
    p.add_argument("--reward_consistency_loss_weight", type=float, default=0.1)
    p.add_argument("--cont_loss_weight", type=float, default=0.1)
    p.add_argument(
        "--value_loss_weight",
        type=float,
        default=0.0,
        help="Teacher-value two-hot loss weight. ROACH PPO mode uses stored expert critic values.",
    )
    p.add_argument("--state_loss_weight", type=float, default=1.0)
    # Value ensemble: K heads on the shared value trunk, each fitting the same return target from an
    # independent initialisation (TD-MPC2 style). The planner scores with the mean of the heads.
    p.add_argument("--value_num_heads", type=int, default=1,
                   help="Number of value heads (1 = the original single head).")
    p.add_argument("--value_head_dropout", type=float, default=0.0,
                   help="Dropout inside each value head MLP (TD-MPC2 uses 0.01 for its Q ensemble).")
    # Scene-factor auxiliary head: predicts the rule-derived scene state (light class, lead / direct
    # vehicle / pedestrian presence, light-on-route, on-route) from the keyframe and imagined latents.
    # Targets come from <dataset>/coc_labels/<--coc_version>/labels.pt; the latent is not detached.
    p.add_argument("--scene_factor", action=argparse.BooleanOptionalAction, default=False,
                   help="Train the scene-factor auxiliary head (requires the rule label tables for every dataset).")
    p.add_argument("--coc_version", type=str, default="rule_coc_v11",
                   help="Label version under <data_root>/<dataset>/coc_labels/ (the paper's labels: rule_coc_v11).")
    p.add_argument("--scene_factor_loss_weight", type=float, default=0.5,
                   help="Weight of the RMS-normalised scene-factor loss (latent loss is 1.0).")
    p.add_argument("--scene_factor_weight_cap", type=float, default=25.0,
                   help="Cap on the prevalence-derived light class weights and binary pos_weights.")
    p.add_argument(
        "--action_loss_weight",
        type=float,
        default=4.0,
        help="Policy NLL weight. SimDist uses 4x action supervision relative to world-model terms.",
    )
    p.add_argument("--use_loss_rms", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--loss_rms_decay", type=float, default=0.99)
    p.add_argument("--loss_rms_eps", type=float, default=1e-8)

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--cache_mb", type=int, default=2048)
    p.add_argument("--prefetch_factor", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=200000)
    p.add_argument("--save_every", type=int, default=20000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=10000)
    p.add_argument("--eval_max_items", type=int, default=1)
    p.add_argument("--eval_video_fps", type=float, default=5.0)
    p.add_argument("--disable_recon_eval", action="store_true")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_warmup_steps", type=int, default=10000)
    p.add_argument("--lr_decay_steps", type=int, default=800000)
    p.add_argument("--lr_end", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp_init_scale", type=float, default=128.0)
    p.add_argument("--amp_min_scale", type=float, default=2.0 ** -14,
                   help="Floor for the AMP loss scale when updates are skipped for non-finite gradients.")
    p.add_argument("--max_consecutive_skips", type=int, default=20,
                   help="Abort (after saving an abort_step_*.pt snapshot) once this many optimizer updates in a row "
                        "were skipped for non-finite losses or gradients.")
    p.add_argument("--no_amp", dest="amp", action="store_false")

    # Learned collision-risk head (risk_head.py): supervised only by the simulator's recorded
    # safety events, used by MPPI as score -= risk_weight * mean_k sum_j w_j P_j(by step k).
    p.add_argument("--risk_head", action=argparse.BooleanOptionalAction, default=False,
                   help="Train the learned risk head on recorded safety events (no rule labels needed).")
    p.add_argument("--risk_head_probe", action=argparse.BooleanOptionalAction, default=False,
                   help="Freeze the world model and train only the risk head.")
    p.add_argument("--risk_head_detach_inputs", action=argparse.BooleanOptionalAction, default=True,
                   help="True: the head is a probe and never shapes the world model. False (joint training): "
                        "the BCE term also trains the latents to carry collision cues, as RaWMPC does.")
    p.add_argument("--risk_head_hidden", type=int, default=256)
    p.add_argument("--risk_head_dropout", type=float, default=0.1)
    p.add_argument("--risk_head_lr", type=float, default=1e-3)
    p.add_argument("--risk_loss_weight", type=float, default=1.0)
    p.add_argument("--risk_pos_weight", type=float, default=20.0,
                   help="pos_weight for the cumulative event targets (positives are rare).")
    p.add_argument("--risk_mono_weight", type=float, default=1.0,
                   help="Weight of the braking-monotonicity hinge: braking harder may not raise the "
                        "predicted risk. 0 disables it.")
    p.add_argument("--risk_mono_delta_min", type=float, default=0.1)
    p.add_argument("--risk_mono_delta_max", type=float, default=0.5)
    p.add_argument("--risk_event_weights", type=float, nargs="+", default=[1.0, 0.0, 0.0],
                   help="Per-event weights inside the planner penalty (collision, red light, stop sign).")

    p.add_argument("--wandb_project", type=str, default="safer")
    p.add_argument("--wandb_run_name", type=str, default="default")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--wandb_new_run", action=argparse.BooleanOptionalAction, default=False,
                   help="On --resume, start a new W&B run instead of re-attaching to the checkpoint's run id "
                        "(needed when resuming from a checkpoint older than the run's last logged step).")

    args = p.parse_args()
    if args.observation_representation == OBSERVATION_REPRESENTATION_MD_VECTOR:
        if not args.md_collection_dir or not args.md_td3_actor:
            p.error("md_vector requires --md_collection_dir and --md_td3_actor")
        if float(args.value_loss_weight) <= 0.0:
            p.error("md_vector mode requires --value_loss_weight > 0 (expert TD3 value labels)")
        if bool(args.scene_factor):
            p.error("md_vector collections carry no scene-factor labels")
        # the reward-factor head predicts CAT's reward components (md_reward.py); the risk head's events are
        # (vehicle contact, object contact, out of road); actions are (throttle/brake, steering)
        args.reward_factor_kind = REWARD_FACTOR_KIND_CAT
        args.md_obs_dim = 101
        args.action_dim = 2
        args.model_action_dim = 2
        args.block_shuffle = False
    else:
        if not args.data_dirs or not args.frame_dirs or not args.tasks_json:
            p.error("--data_dirs, --frame_dirs and --tasks_json are required for roach_ppo")
        args.reward_factor_kind = REWARD_FACTOR_KIND_VALEO
    if (
        args.observation_representation == OBSERVATION_REPRESENTATION_ROACH_PPO
        and float(args.value_loss_weight) <= 0.0
    ):
        p.error("ROACH PPO mode requires --value_loss_weight > 0")
    if args.seq_len < args.context_length + args.horizon:
        raise ValueError(
            f"--seq_len must be >= context_length+horizon "
            f"({args.context_length + args.horizon}), got {args.seq_len}"
        )
    train(args)


if __name__ == "__main__":
    main()
