#!/usr/bin/env python3
"""Hydra-based closed-loop evaluation on CARLA gym suites: every selected suite runs in parallel, one CARLA
server each.

``eval.step_record`` (on by default) writes one file per episode with every step's
predictions (reward, continuation, value, risk-head probabilities, score) for the executed plan and the BC
prior, the executed action, the environment reward and its terms, the simulator's events and the BEV
masks; the format is described in ``step_record.py``.
"""

from __future__ import annotations

import copy
import logging
import os
import sys
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
for path in (ROOT, PKG_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

_CARLA_PATH_DEFAULT = str(Path.home() / "CARLA_0.9.15")


def _add_carla_path(carla_path: str | None):
    if not carla_path:
        return
    api_path = os.path.join(os.path.abspath(carla_path), "PythonAPI")
    if os.path.isdir(api_path) and api_path not in sys.path:
        sys.path.insert(0, api_path)


_add_carla_path(os.environ.get("CARLA_PATH", _CARLA_PATH_DEFAULT))

import gym
import hydra
import numpy as np
np.bool = np.bool_
import torch
from omegaconf import DictConfig, OmegaConf

import carla
import carla_gym  # noqa: F401  # registers gym environments
from carla_gym.utils import config_utils

from model import denormalize_reward_factors
from chunk_world_model import (
    OBSERVATION_REPRESENTATION_ROACH_PPO,
    ChunkWorldModel,
    remap_legacy_value_target_keys,
    value_ensemble_logits,
    value_ensemble_stats,
)
from train_online_loop import (
    CarlaProcessManager,
    _blended_predicted_rewards,
    _chunk_policy_mean_logstd,
    _copy_frozen_chunk_policy,
    _mppi_plan_actions,
)
from risk_head import RiskHead
from step_record import StepRecorder, decode_frame, read_step_record

try:
    import wandb
except ImportError:  # optional dependency
    wandb = None

log = logging.getLogger(__name__)
ACTION_DIM = 2
CONTROLLERS = ("mppi", "bc_prior", "expert")
# The ROACH PPO expert that labelled the CARLA corpus (sha256 1fecec0c..., as in the corpus manifest); the "expert"
# controller drives with it directly, as the privileged reference under the same evaluation protocol.
# the Roach PPO expert (eval.controller=expert): $ROACH_PPO_CKPT as in scripts/env.sh
ROACH_EXPERT_CKPT_DEFAULT = Path(os.environ.get(
    "ROACH_PPO_CKPT", ROOT / "pretrained" / "roach" / "ckpt" / "ckpt_11833344.pth"))
# Set once in main(); keeps the two per-controller runs from sharing one
# resume file under outputs/.
_RUN_TAG = "mppi"


def _predicted_chunk_reward_scalar(
    chunk_out: dict[str, torch.Tensor],
    *,
    action: torch.Tensor,
    previous_steer: torch.Tensor,
    horizon_index: int = 0,
) -> float:
    """Reconstruct the dense planner reward from predicted physical factors."""
    factors = denormalize_reward_factors(chunk_out["reward_factors"].float())
    index = min(max(0, int(horizon_index)), int(factors.shape[1]) - 1)
    factor_row = factors[0, index]
    if factor_row.numel() < 4:
        raise ValueError(
            "reward-factor prediction must contain at least four dense channels, "
            f"got shape={tuple(factors.shape)}"
        )
    # Leaderboard evaluation has zero terminal reward. The optional fifth
    # offline-stage channel is |terminal_reward| from PPO training and is not part
    # of the environment reward being compared here.
    ego_speed, desired_speed, lateral_distance, angle_difference = factor_row[:4]
    r_action = torch.where(
        (action[1] - previous_steer).abs() > 0.01,
        action.new_tensor(-0.1),
        action.new_tensor(0.0),
    )
    reward = (
        1.0
        - (ego_speed - desired_speed).abs() / 6.0
        - lateral_distance / 2.0
        - angle_difference
        + r_action
    )
    return float(reward.item())


def _resolve_path(path_like):
    if path_like is None:
        return None
    path = Path(path_like)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path


def action_to_carla_control(action_np):
    acc, steer = float(action_np[0]), float(action_np[1])
    ctrl = carla.VehicleControl()
    if acc >= 0:
        ctrl.throttle = min(1.0, acc)
        ctrl.brake = 0.0
    else:
        ctrl.throttle = 0.0
        ctrl.brake = min(1.0, -acc)
    ctrl.steer = np.clip(steer, -1.0, 1.0)
    return ctrl


def _load_policy_bundle(
    cfg: DictConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Load the self-contained offline-stage chunk policy."""
    chunk_world_ckpt_raw = getattr(cfg.safer, "chunk_world_ckpt", None)
    if chunk_world_ckpt_raw in (None, "", "null", "None"):
        raise ValueError(
            "safer.chunk_world_ckpt is required."
        )
    chunk_world_ckpt_path = _resolve_path(chunk_world_ckpt_raw)
    chunk_ckpt = torch.load(
        str(chunk_world_ckpt_path), map_location="cpu", weights_only=False
    )
    chunk_cfg = dict(chunk_ckpt.get("model_config", {}))
    chunk_args = (
        chunk_ckpt.get("args", {})
        if isinstance(chunk_ckpt.get("args", {}), dict)
        else {}
    )
    if not bool(chunk_cfg.get("use_agent_heads", True)):
        raise RuntimeError(
            f"Chunk checkpoint {chunk_world_ckpt_path} has no agent heads; "
            "closed-loop evaluation requires the policy/scorer heads."
        )

    observation_representation = str(
        chunk_cfg.get(
            "observation_representation",
            chunk_args.get("observation_representation", ""),
        )
    )
    if observation_representation != OBSERVATION_REPRESENTATION_ROACH_PPO:
        raise RuntimeError(
            "unsupported chunk observation representation "
            f"{observation_representation!r}"
        )
    H, W, C, patch = 192, 192, 15, 1
    n_latents, d_bottleneck = 1, 256
    n_spatial = int(chunk_cfg["n_spatial"])
    d_spatial = int(chunk_cfg["d_spatial"])
    if n_latents % n_spatial != 0:
        raise RuntimeError(
            f"n_latents={n_latents} is not divisible by chunk "
            f"n_spatial={n_spatial}"
        )
    packing_factor = n_latents // n_spatial
    if d_bottleneck * packing_factor != d_spatial:
        raise RuntimeError(
            "chunk latent mismatch: "
            f"d_bottleneck={d_bottleneck}, packing_factor={packing_factor}, "
            f"but chunk d_spatial={d_spatial}"
        )

    action_dim = int(chunk_cfg.get("action_dim", ACTION_DIM))
    model_action_dim = int(chunk_cfg.get("model_action_dim", 16))
    if action_dim != 2:
        raise ValueError("CARLA evaluation expects action_dim=2 (acc, steer)")
    state_dim = int(chunk_cfg.get("state_dim", 6))
    chunk_world_policy = ChunkWorldModel(
        d_model=int(chunk_cfg.get("d_model", 384)),
        d_spatial=d_spatial,
        n_spatial=n_spatial,
        horizon=int(chunk_cfg.get("horizon", 16)),
        action_dim=action_dim,
        model_action_dim=model_action_dim,
        n_register=int(chunk_cfg.get("n_register", 4)),
        n_agent=int(chunk_cfg.get("n_agent", 1)),
        n_heads=int(chunk_cfg.get("n_heads", 4)),
        depth=int(chunk_cfg.get("depth", 6)),
        policy_depth=int(chunk_cfg.get("policy_depth", 3)),
        dropout=0.0,
        mlp_ratio=float(chunk_cfg.get("mlp_ratio", chunk_args.get("mlp_ratio", 4.0))),
        time_every=int(chunk_cfg.get("time_every", chunk_args.get("time_every", 1))),
        space_mode=str(
            chunk_cfg.get(
                "space_mode", chunk_args.get("space_mode", "wm_agent_cautious")
            )
        ),
        n_tasks=int(chunk_cfg.get("n_tasks", chunk_args.get("n_tasks", 128))),
        reward_num_bins=int(chunk_cfg.get("num_reward_bins", 101)),
        reward_log_low=float(chunk_cfg.get("reward_log_low", -3.0)),
        reward_log_high=float(chunk_cfg.get("reward_log_high", 3.0)),
        value_num_bins=int(chunk_cfg.get("num_value_bins", 101)),
        value_log_low=float(chunk_cfg.get("value_log_low", -10.0)),
        value_log_high=float(chunk_cfg.get("value_log_high", 10.0)),
        policy_log_std_init=float(chunk_cfg.get("policy_log_std_init", -2.0)),
        use_states=bool(chunk_cfg.get("use_states", False)),
        state_dim=state_dim,
        use_agent_heads=True,
        scorer_arch=str(chunk_cfg.get("scorer_arch", "simdist_latent")),
        dynamics_arch=str(
            chunk_cfg.get("dynamics_arch", "simdist_action_decoder")
        ),
        latent_codec_arch=str(chunk_cfg.get("latent_codec_arch", "mlp")),
        observation_representation=observation_representation,
        value_num_heads=int(chunk_cfg.get("value_num_heads", 1)),
        scene_factor_dim=int(chunk_cfg.get("scene_factor_dim", 0)),
    ).to(device)
    chunk_world_policy.load_state_dict(
        chunk_ckpt["chunk_world_model"], strict=True
    )
    # Capture the offline-stage policy before adapted world-model weights are
    # overlaid. It is the immutable BC prior for both controllers.
    bc_policy_prior = _copy_frozen_chunk_policy(chunk_world_policy, device)
    # Learned collision-risk head (risk_head.py); active in MPPI scoring when eval.mppi.risk_weight > 0.
    risk_head = None
    risk_weight = float(getattr(cfg.eval.mppi, "risk_weight", 0.0) or 0.0)
    if "risk_head" in chunk_ckpt:
        head_cfg = dict(chunk_ckpt.get("risk_head_config", {}))
        risk_head = RiskHead(
            d_latent=int(head_cfg.get("d_latent", 256)),
            n_events=int(head_cfg.get("n_events", 3)),
            detach_inputs=bool(head_cfg.get("detach_inputs", True)),
            event_weights=head_cfg.get("event_weights"),
        ).to(device)
        risk_head.load_state_dict(chunk_ckpt["risk_head"], strict=True)
        risk_head.eval()
        for param in risk_head.parameters():
            param.requires_grad = False
    elif risk_weight > 0.0:
        raise RuntimeError(
            f"eval.mppi.risk_weight={risk_weight} but {chunk_world_ckpt_path} has no risk_head "
            "(train stage 2 with --risk_head)"
        )

    online_loop_ckpt_raw = getattr(cfg.safer, "online_loop_ckpt", None)
    online_loop_ckpt_path = None
    online_loop_cycle = None
    target_scorers = None
    target_value_head = None
    value_score_weight = 0.0
    value_source = "disabled"
    if online_loop_ckpt_raw not in (None, "", "null", "None"):
        online_loop_ckpt_path = _resolve_path(online_loop_ckpt_raw)
        online_ckpt = torch.load(
            str(online_loop_ckpt_path), map_location="cpu", weights_only=False
        )
        if "chunk_world_model" not in online_ckpt:
            raise RuntimeError(
                f"Online-loop checkpoint {online_loop_ckpt_path} has no "
                "chunk_world_model weights"
            )
        chunk_world_policy.load_state_dict(
            online_ckpt["chunk_world_model"], strict=True
        )
        if risk_head is not None and "risk_head" in online_ckpt:
            # --risk_online: the EMA copy that followed the adapted dynamics replaces the offline-stage head.
            risk_head.load_state_dict(online_ckpt["risk_head"], strict=True)
            log.info("Loaded the online-adapted risk head from %s", online_loop_ckpt_path)
        if str(online_ckpt.get("online_update_scope", "")) == "ema_scorers":
            if "target_scorers" not in online_ckpt:
                raise RuntimeError(
                    f"EMA online-loop checkpoint {online_loop_ckpt_path} has no "
                    "target_scorers state"
                )
            if not hasattr(chunk_world_policy, "reward_scorer"):
                raise RuntimeError(
                    "EMA scorer evaluation requires scorer_arch=simdist_latent"
                )
            # Must mirror _load_chunk_online_models in train_online_loop.py,
            # which also EMAs reward_head. Omitting it made strict loading of
            # any online-loop checkpoint fail.
            target_scorers = torch.nn.ModuleDict({
                "reward_head": copy.deepcopy(chunk_world_policy.reward_head),
                "reward_scorer": copy.deepcopy(chunk_world_policy.reward_scorer),
                "reward_factor_head": copy.deepcopy(
                    chunk_world_policy.reward_factor_head
                ),
                "continuation_head": copy.deepcopy(
                    chunk_world_policy.continuation_head
                ),
            }).to(device)
            target_scorers.load_state_dict(
                online_ckpt["target_scorers"], strict=True
            )
            target_scorers.eval()
            for param in target_scorers.parameters():
                param.requires_grad = False
        if "target_value_head" in online_ckpt:
            target_value_head = copy.deepcopy(
                chunk_world_policy.value_heads
            ).to(device)
            target_value_head.load_state_dict(
                remap_legacy_value_target_keys(online_ckpt["target_value_head"]), strict=True
            )
            target_value_head.eval()
            for param in target_value_head.parameters():
                param.requires_grad = False
            value_score_weight = float(online_ckpt.get("value_score_weight", 0.0))
            value_source = "online_checkpoint_target"
        online_loop_cycle = int(online_ckpt.get("cycle", 0))
    else:
        value_score_weight = float(
            getattr(cfg.eval.mppi, "offline_value_score_weight", 1.0)
        )
        if value_score_weight < 0.0:
            raise ValueError(
                "eval.mppi.offline_value_score_weight must be non-negative, "
                f"got {value_score_weight}"
            )
        if value_score_weight > 0.0:
            target_value_head = copy.deepcopy(
                chunk_world_policy.value_heads
            ).to(device)
            value_source = "offline_checkpoint"

    bc_policy_prior.eval()

    chunk_world_policy.eval()
    for module in (
        chunk_world_policy,
        target_scorers,
        target_value_head,
        bc_policy_prior,
    ):
        if module is None:
            continue
        module.eval()
        for param in module.parameters():
            param.requires_grad = False

    frame_stride = max(1, int(getattr(cfg.safer, "frame_stride", 1)))
    controller = str(getattr(cfg.eval, "controller", "mppi")).lower()
    if controller not in CONTROLLERS:
        raise ValueError(
            f"eval.controller must be one of {CONTROLLERS}, got {controller!r}"
        )
    if controller == "mppi" and online_loop_ckpt_path is None:
        log.warning(
            "eval.controller=mppi without safer.online_loop_ckpt; "
            "planning with the unadapted offline-stage world model"
        )
    roach_expert = None
    if controller == "expert":
        from mixed_quality_roach.agents.ppo_expert import RoachPpoExpert

        expert_ckpt = Path(str(getattr(cfg.eval, "expert_ckpt", None) or ROACH_EXPERT_CKPT_DEFAULT))
        roach_expert = RoachPpoExpert(expert_ckpt, device=device)
        log.info("Expert controller: ROACH PPO from %s (deterministic)", expert_ckpt)
    compile_mppi = bool(getattr(cfg.eval.mppi, "compile", True))
    mppi_args = SimpleNamespace(
        horizon=int(chunk_world_policy.horizon),
        action_dim=action_dim,
        gamma=float(getattr(cfg.eval.mppi, "gamma", 0.985)),
        compile_mppi=compile_mppi,
        compile_mppi_configured=compile_mppi,
        # false: every step starts from the BC prior instead of the shifted previous solution.
        mppi_warm_start=bool(getattr(cfg.eval.mppi, "warm_start", True)),
        mppi_compile_mode=str(
            getattr(cfg.eval.mppi, "compile_mode", "reduce-overhead")
        ),
    )
    mppi_cfg = {
        "k": int(cfg.eval.mppi.k),
        "iterations": int(cfg.eval.mppi.iterations),
        "num_elites": int(cfg.eval.mppi.num_elites),
        "total_candidates": int(cfg.eval.mppi.k)
        + max(0, int(round(float(cfg.eval.mppi.k) * float(cfg.eval.mppi.mixture_coef)))),
        "elite_frac": float(cfg.eval.mppi.num_elites)
        / max(
            1.0,
            float(cfg.eval.mppi.k)
            + round(float(cfg.eval.mppi.k) * float(cfg.eval.mppi.mixture_coef)),
        ),
        "mixture_coef": float(cfg.eval.mppi.mixture_coef),
        "temperature": float(cfg.eval.mppi.temperature),
        "momentum": float(cfg.eval.mppi.momentum),
        "init_acc_std": float(cfg.eval.mppi.init_acc_std),
        "init_steer_std": float(cfg.eval.mppi.init_steer_std),
        "min_acc_std": float(cfg.eval.mppi.min_acc_std),
        "min_steer_std": float(cfg.eval.mppi.min_steer_std),
        "base_acc_std": float(cfg.eval.mppi.base_acc_std),
        "base_steer_std": float(cfg.eval.mppi.base_steer_std),
        "smooth_penalty": float(cfg.eval.mppi.smooth_penalty),
    }
    log.info(
        "Loaded chunk controller from offline=%s online_loop=%s "
        "(controller=%s, online_cycle=%s, representation=%s, frame_stride=%d, "
        "horizon=%d, use_states=%s, scorer_source=%s, value_source=%s, "
        "value_score_weight=%.3f)",
        chunk_world_ckpt_path,
        online_loop_ckpt_path,
        controller,
        online_loop_cycle,
        observation_representation,
        frame_stride,
        int(getattr(chunk_world_policy, "horizon", -1)),
        bool(getattr(chunk_world_policy, "use_states", False)),
        "ema_target" if target_scorers is not None else "live",
        value_source,
        value_score_weight,
    )
    bundle = {
        "observation_representation": observation_representation,
        "H": H,
        "W": W,
        "C": C,
        "patch": patch,
        "n_spatial": n_spatial,
        "packing_factor": packing_factor,
        "action_dim": action_dim,
        "use_states": bool(getattr(chunk_world_policy, "use_states", False)),
        "state_dim": state_dim,
        "chunk_world_policy": chunk_world_policy,
        "chunk_world_model": chunk_world_policy,
        "target_scorers": target_scorers,
        "target_value_head": target_value_head,
        "value_score_weight": value_score_weight,
        "value_source": value_source,
        "online_loop_cycle": online_loop_cycle,
        "chunk_policy_log_std_min": float(
            chunk_cfg.get(
                "policy_log_std_min",
                chunk_args.get("policy_log_std_min", -5.0),
            )
        ),
        "chunk_policy_log_std_max": float(
            chunk_cfg.get(
                "policy_log_std_max",
                chunk_args.get("policy_log_std_max", 1.0),
            )
        ),
        "task_id": torch.tensor(
            [int(cfg.safer.task_id)], dtype=torch.long, device=device
        ),
        "ctx_len": int(
            chunk_cfg.get("context_length", chunk_args.get("context_length", cfg.safer.ctx_len))
        ),
        "policy_source": (
            "online_mppi"
            if controller == "mppi" and online_loop_ckpt_path is not None
            else controller
        ),
        "controller": controller,
        "roach_expert": roach_expert,
        "bc_policy_prior": bc_policy_prior,
        "mppi_args": mppi_args,
        "mppi_cfg": mppi_cfg,
        "planner_state": {},
        "policy_action_type": "continuous",
        "frame_stride": frame_stride,
        "risk_head": risk_head,
        "risk_weight": risk_weight,
    }
    return bundle


def _extract_ppo_state(
    obs_ev: dict[str, Any], device: torch.device
) -> torch.Tensor:
    control = obs_ev["control"]
    velocity = obs_ev["velocity"]
    state = np.concatenate(
        [
            np.asarray(control["throttle"], dtype=np.float32).reshape(-1),
            np.asarray(control["steer"], dtype=np.float32).reshape(-1),
            np.asarray(control["brake"], dtype=np.float32).reshape(-1),
            np.asarray(control["gear"], dtype=np.float32).reshape(-1) / 5.0,
            np.asarray(velocity["vel_xy"], dtype=np.float32).reshape(-1),
        ]
    )
    if state.shape != (6,):
        raise RuntimeError(f"invalid eval ROACH PPO state shape {state.shape}")
    return torch.from_numpy(
        np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
    ).to(device=device, dtype=torch.float32)


def _lateral_offset_to_lane_center_roach(
    actor_location: np.ndarray,
    waypoint_location: np.ndarray,
    waypoint_yaw_deg: float,
) -> float:
    """
    Match carla-roach-main/utils/saving_utils._compute_lateral_offset:
    lateral = dot(actor_xy - waypoint_xy, right_vec) with right_vec from waypoint yaw (deg).
    Sign: + = right of lane center (as the ego lateral offset in Roach's H5 files).
    """
    actor_xy = np.asarray(actor_location, dtype=np.float32).reshape(-1)[:2]
    waypoint_xy = np.asarray(waypoint_location, dtype=np.float32).reshape(-1)[:2]
    delta = actor_xy.astype(np.float64) - waypoint_xy.astype(np.float64)
    yaw = np.deg2rad(float(waypoint_yaw_deg))
    right_vec = np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float64)
    return float(np.dot(delta, right_vec))


def _extract_state_vec(obs_ev: dict[str, Any], bundle: dict[str, Any], device: torch.device):
    """
    Build the 7-dim privileged state vector from structured CARLA obs, matching
    the layout used during training (Roach's H5 ego state):
      [0:2] acc_xy (m/s^2, ego frame)
      [2]   lateral_offset_to_lane_center (m, + = right; same geometry as Roach saving_utils)
      [3:5] vel_xy (m/s, ego frame)
      [5]   yaw_rate (deg/s)
      [6]   traffic_light/time_to_next_change (s, -1 if none)
    """
    if not bundle["use_states"]:
        return None
    state_dim = int(bundle["state_dim"])

    parts: list[np.ndarray] = []

    # --- [0:2] acc_xy from actor_state.velocity obs manager (alias "velocity" in birdview.yaml) ---
    vel_obs = obs_ev.get("velocity") or {}
    acc_xy = np.asarray(vel_obs.get("acc_xy", [0.0, 0.0]), dtype=np.float32).flatten()[:2]
    if acc_xy.shape[0] < 2:
        acc_xy = np.pad(acc_xy, (0, 2 - acc_xy.shape[0]))
    parts.append(acc_xy)  # [0:2]

    # --- [2] lateral_offset_to_lane_center: same as Roach DataWriter ego_state (saving_utils) ---
    ego_obs = obs_ev.get("ego_vehicle") or {}
    actor_loc = ego_obs.get("actor_location")
    wp_loc = ego_obs.get("waypoint_location")
    wp_rot = ego_obs.get("waypoint_rotation")
    if actor_loc is not None and wp_loc is not None and wp_rot is not None:
        wp_yaw_deg = float(np.asarray(wp_rot, dtype=np.float32).reshape(-1)[2])
        lateral = _lateral_offset_to_lane_center_roach(actor_loc, wp_loc, wp_yaw_deg)
    else:
        lateral = 0.0
    parts.append(np.array([lateral], dtype=np.float32))  # [2]

    # --- [3:5] vel_xy from actor_state.velocity obs manager ---
    vel_xy = np.asarray(vel_obs.get("vel_xy", [0.0, 0.0]), dtype=np.float32).flatten()[:2]
    if vel_xy.shape[0] < 2:
        vel_xy = np.pad(vel_xy, (0, 2 - vel_xy.shape[0]))
    parts.append(vel_xy)  # [3:5]

    # --- [5] yaw_rate: vel_ang_z (rad/s) → deg/s (matches Roach: rad2deg(vel_ang_z)) ---
    vel_ang = np.asarray(vel_obs.get("vel_ang_z", [0.0]), dtype=np.float32).flatten()
    yaw_rate_deg = float(np.rad2deg(vel_ang[0])) if vel_ang.shape[0] > 0 else 0.0
    parts.append(np.array([yaw_rate_deg], dtype=np.float32))  # [5]

    # --- [6] traffic_light time_to_next_change (alias "traffic_light" in birdview.yaml) ---
    tl_obs = obs_ev.get("traffic_light") or obs_ev.get("traffic_light_new") or {}
    ttc_raw = tl_obs.get("time_to_next_change")
    if ttc_raw is not None:
        ttc = float(np.asarray(ttc_raw, dtype=np.float32).flatten()[0])
    else:
        ttc = -1.0
    parts.append(np.array([ttc], dtype=np.float32))  # [6]

    arr = np.concatenate(parts)[:state_dim]
    if arr.size < state_dim:
        arr = np.pad(arr, (0, state_dim - arr.size))
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# eval.step_record: what the planner predicts at every closed-loop decision (format in step_record.py)
# ─────────────────────────────────────────────────────────────────────────────

def _repeat_rows(x, rows: int):
    """``x`` with its batch dimension repeated to ``rows`` (contiguous); None and rows == 1 pass through."""
    if x is None or int(rows) == 1:
        return x
    return x.repeat(int(rows), *([1] * (x.ndim - 1)))


def _record_score_actions(
    planner_state: dict[str, Any] | None,
    policy_chunk: torch.Tensor,
    future_actions: torch.Tensor,
    action_dim: int,
) -> torch.Tensor:
    """(R, H, model_action_dim) chunks of the scoring pass: row 0 the executed plan, row 1 the BC prior's chunk.

    The prior's chunk (``bc_action_seq``) is the frozen BC policy's at this step, which MPPI scores as its last, exact
    candidate; the bc_prior controller's plan is the prior itself and the expert has none, so they score the plan
    alone.
    """
    plan = torch.zeros_like(future_actions)
    plan[0, : policy_chunk.shape[0], :action_dim] = policy_chunk
    prior = planner_state.get("bc_action_seq") if planner_state is not None else None
    if not torch.is_tensor(prior):
        return plan
    prior = prior.to(device=future_actions.device, dtype=future_actions.dtype)
    prior = prior.reshape(-1, prior.shape[-1])
    row = torch.zeros_like(future_actions)
    steps = min(int(prior.shape[0]), int(row.shape[1]))
    dims = min(int(prior.shape[1]), int(action_dim))
    row[0, :steps, :dims] = prior[:steps, :dims]
    return torch.cat([plan, row], dim=0)


def _decision_record(
    bundle: dict[str, Any],
    out: dict[str, torch.Tensor],
    actions: torch.Tensor,
    action_context: torch.Tensor,
    planner_state: dict[str, Any] | None,
    *,
    plan_len: int,
) -> dict[str, np.ndarray]:
    """What the planner predicts for each scored row, as numpy arrays with a leading axis of 2 (plan, prior).

    The terms of the planner's candidate score (train_online_loop._mppi_score_candidates): the 0.5/0.5 blended
    reward, the continuation-discounted return with the target value heads' terminal value, and the risk head's
    probabilities and penalty.
    """
    chunk_model = bundle["chunk_world_policy"]
    action_dim = int(bundle["action_dim"])
    rows, horizon = int(actions.shape[0]), int(actions.shape[1])
    flat_actions = actions[:, :, :action_dim].float()
    previous_steer = action_context[:, -1:, 1].float().expand(rows, 1)
    reward, reward_scalar, reward_dense = _blended_predicted_rewards(
        out, flat_actions, previous_steer,
        reward_factor_kind=str(getattr(chunk_model, "reward_factor_kind", "valeo")),
    )
    cont = torch.sigmoid(out["cont_logits"].float()).clamp(0.0, 1.0)
    gamma = float(bundle["mppi_args"].gamma)
    discounts = torch.pow(
        torch.full((horizon,), gamma, device=cont.device, dtype=torch.float32),
        torch.arange(horizon, device=cont.device, dtype=torch.float32),
    )
    survival_before = torch.cat([torch.ones_like(cont[:, :1]), torch.cumprod(cont[:, :-1], dim=1)], dim=1)
    returns = (reward.float() * discounts * survival_before).sum(dim=1)
    value_mean = torch.zeros(rows, device=cont.device, dtype=torch.float32)
    value_std = torch.zeros_like(value_mean)
    value_head = bundle.get("target_value_head")
    if value_head is not None:
        logits_all, centers = value_ensemble_logits(value_head, out["value_features"][:, -1:])
        mean, std = value_ensemble_stats(logits_all, centers)
        value_mean, value_std = mean[:, 0].float(), std[:, 0].float()
        returns = returns + (
            float(bundle.get("value_score_weight", 0.0) or 0.0) * (gamma ** horizon)
            * torch.prod(cont, dim=1) * value_mean
        )
    risk_head = bundle.get("risk_head")
    if risk_head is not None:
        risk_p = torch.sigmoid(risk_head(out["planning_context"], out["h"]).float())
        risk_penalty = (risk_p * risk_head.event_weights.to(risk_p.dtype)).sum(dim=-1).mean(dim=1)
    else:
        risk_p = torch.zeros(rows, horizon, 0, device=cont.device)
        risk_penalty = torch.zeros(rows, device=cont.device)
    score = returns - float(bundle.get("risk_weight", 0.0) or 0.0) * risk_penalty

    def two_rows(t: torch.Tensor) -> np.ndarray:
        x = t.detach().float().cpu().numpy().astype(np.float32)
        if x.shape[0] < 2:
            x = np.concatenate([x, np.full((2 - x.shape[0], *x.shape[1:]), np.nan, np.float32)], axis=0)
        return x

    record: dict[str, np.ndarray] = {
        "plan_actions": two_rows(flat_actions),
        "pred_reward": two_rows(reward),
        "pred_reward_scalar": two_rows(reward_scalar),
        "pred_reward_dense": two_rows(reward_dense),
        "pred_factors": two_rows(denormalize_reward_factors(out["reward_factors"].float())),
        "pred_cont": two_rows(cont),
        "pred_value": two_rows(value_mean),
        "pred_value_std": two_rows(value_std),
        "pred_return": two_rows(returns),
        "risk_p": two_rows(risk_p),
        "risk_penalty": two_rows(risk_penalty),
        "pred_score": two_rows(score),
        "plan_len": np.float32(plan_len),
    }
    if planner_state is not None:
        # the planner's own bookkeeping of this step (bfloat16 candidate scores of the best and elite-weighted chunks)
        for key, name in (("mppi_best_candidate_seq", "mppi_best_seq"), ("mppi_std", "mppi_std")):
            value = planner_state.get(key)
            if torch.is_tensor(value):
                record[name] = value.detach().float().cpu().numpy().reshape(horizon, -1)[:, :action_dim]
        for key in ("mppi_best_vs_bc_score", "mppi_elite_weighted_vs_bc_score"):
            value = planner_state.get(key)
            if value is not None:
                record[key] = np.float32(value)
    return record


def _step_record_off(bundle: dict[str, Any], what: str) -> None:
    log.exception("[step_record] %s failed; predictions are no longer recorded (actions are unaffected)", what)
    bundle["step_record"] = False


def _policy_step(
    frame,
    obs_ev,
    bundle: dict[str, Any],
    device: torch.device,
    z_history,
    a_history,
    s_history,
    *,
    step_in_episode: int = -1,
    planner_state: dict[str, Any] | None = None,
    ppo_state_override: torch.Tensor | None = None,
):
    _sync_inference_device(device)
    action_inference_started = time.perf_counter()
    chunk_model = bundle["chunk_world_policy"]
    action_dim = int(bundle["action_dim"])
    model_action_dim = int(chunk_model.model_action_dim)
    ctx_len_max = int(bundle["ctx_len"])

    with torch.no_grad():
        if (
            bundle.get("observation_representation")
            == OBSERVATION_REPRESENTATION_ROACH_PPO
        ):
            ppo_state = (
                ppo_state_override.to(device).view(1, 1, 6)
                if ppo_state_override is not None
                else _extract_ppo_state(obs_ev, device).view(1, 1, 6)
            )
            z_t = chunk_model.encode_ppo_observations(frame, ppo_state)[0, 0]
        else:
            raise RuntimeError("evaluation reads ROACH PPO observations")

    z_history.append(z_t)
    if len(z_history) > ctx_len_max:
        z_history.pop(0)

    if bundle["use_states"]:
        s_history.append(_extract_state_vec(obs_ev, bundle, device))
        if len(s_history) > ctx_len_max:
            s_history.pop(0)

    ctx_len = len(z_history)
    z_context = torch.stack(z_history, dim=0).unsqueeze(0)

    # The first context latent is a boundary with zero previous action.
    # Subsequent slots receive the actions that produced those latents.
    action_context = torch.zeros(
        1,
        ctx_len,
        model_action_dim,
        device=device,
        dtype=torch.float32,
    )
    if ctx_len > 1 and a_history:
        recent_actions = a_history[-(ctx_len - 1):]
        action_context[0, -len(recent_actions):] = torch.stack(recent_actions)

    state_context = None
    if bundle["use_states"]:
        state_dim = int(bundle["state_dim"])
        if len(s_history) < ctx_len:
            padding = [
                torch.zeros(state_dim, device=device, dtype=torch.float32)
                for _ in range(ctx_len - len(s_history))
            ]
            states = padding + list(s_history)
        else:
            states = s_history[-ctx_len:]
        state_context = torch.stack(states, dim=0).unsqueeze(0)

    task_id = bundle["task_id"]
    controller = str(bundle.get("controller", "mppi"))
    future_actions = torch.zeros(
        1,
        int(chunk_model.horizon),
        model_action_dim,
        device=device,
        dtype=action_context.dtype,
    )
    with torch.no_grad():
        if controller == "mppi":
            planner_state = planner_state if planner_state is not None else {}
            # fullgraph+dynamic=False must only see the stable, full context
            # shape. Short startup contexts use eager MPPI; the compiled graph
            # is created once at ctx_len_max and then reused.
            bundle["mppi_args"].compile_mppi = bool(
                bundle["mppi_args"].compile_mppi_configured
                and ctx_len == ctx_len_max
            )
            action_batch, mppi_metrics = _mppi_plan_actions(
                mdl=bundle,
                z_ctx=z_context,
                ctx_act=action_context,
                task_ids_ctx=task_id,
                state_ctx=state_context,
                args=bundle["mppi_args"],
                mppi_cfg=bundle["mppi_cfg"],
                device=device,
                states=[planner_state],
            )
            action_t = action_batch[0]
            policy_chunk = planner_state["mppi_action_seq"].to(
                device=device, dtype=torch.float32
            )
            mean_pre = None
            log_std = None
        elif controller == "expert":
            # The ROACH PPO expert on its own inputs (the 15-channel mask stack and the 6-d state), deterministic.
            # The world model above still encodes the frame, so the reward diagnostic below stays comparable.
            if bundle.get("observation_representation") != OBSERVATION_REPRESENTATION_ROACH_PPO:
                raise RuntimeError(f"eval.controller={controller} needs the ROACH PPO observation representation")
            mppi_metrics = None
            masks = frame.detach().reshape(1, 15, 192, 192).to("cpu").numpy().astype(np.uint8)
            state = ppo_state.detach().reshape(1, 6).to("cpu").numpy().astype(np.float32)
            actor = bundle["roach_expert"]
            expert_action = actor.actions(masks, state)[0]
            action_t = torch.as_tensor(expert_action[:action_dim], device=device, dtype=torch.float32)
            policy_chunk = action_t.view(1, -1)
            mean_pre = None
            log_std = None
        else:
            mppi_metrics = None
            if controller != "bc_prior":
                raise RuntimeError(f"unsupported evaluation controller {controller!r}")
            # Frozen offline-stage BC policy is evaluated deterministically.
            bc_mean_pre, bc_log_std = _chunk_policy_mean_logstd(
                chunk_model,
                z_context,
                action_context,
                task_id,
                action_dim=action_dim,
                horizon=int(chunk_model.horizon),
                log_std_min=float(bundle["chunk_policy_log_std_min"]),
                log_std_max=float(bundle["chunk_policy_log_std_max"]),
                state_ctx=state_context,
                policy_modules=bundle["bc_policy_prior"],
            )
            mean_pre = bc_mean_pre.float()[0, :, :action_dim]
            log_std = bc_log_std.float()[0, :, :action_dim]
            policy_chunk = torch.tanh(mean_pre).clamp(-1.0, 1.0)
            action_t = policy_chunk[0]

        # End-to-end action latency includes observation encoding and the
        # controller, but excludes the extra reward-prediction diagnostic below.
        _sync_inference_device(device)
        if planner_state is not None:
            planner_state["_last_action_inference_ms"] = (
                time.perf_counter() - action_inference_started
            ) * 1000.0

        # eval.step_record: the scoring pass also scores the BC prior's plan (row 1) and keeps what the planner
        # predicts for both. The action is already chosen; a failure falls back to the plan-only pass below.
        record = bool(bundle.get("step_record")) and planner_state is not None
        score_out = None
        if record:
            try:
                score_actions = _record_score_actions(planner_state, policy_chunk, future_actions, action_dim)
                rows = int(score_actions.shape[0])
                score_out = chunk_model(
                    _repeat_rows(z_context, rows),
                    _repeat_rows(action_context, rows),
                    score_actions,
                    _repeat_rows(task_id, rows),
                    compute_policy=False,
                    scorer_modules=bundle.get("target_scorers"),
                    state_context=_repeat_rows(state_context, rows),
                    decode_latents=False,
                )
            except Exception:
                _step_record_off(bundle, "the scoring pass")
                record, score_out = False, None
        if score_out is None:
            score_actions = torch.zeros_like(future_actions)
            score_actions[0, : policy_chunk.shape[0], :action_dim] = policy_chunk
            score_out = chunk_model(
                z_context,
                action_context,
                score_actions,
                task_id,
                compute_policy=False,
                scorer_modules=bundle.get("target_scorers"),
                state_context=state_context,
                decode_latents=False,
            )
        pred_reward = _predicted_chunk_reward_scalar(
            score_out,
            action=policy_chunk[0],
            previous_steer=action_context[0, -1, 1],
            horizon_index=0,
        )
        if record:
            try:
                decision = _decision_record(
                    bundle, score_out, score_actions, action_context, planner_state,
                    plan_len=int(policy_chunk.shape[0]),
                )
                if mppi_metrics is not None:
                    # the planner's own (bfloat16) scores at this step: the exact BC candidate, which is row 1 of the
                    # scoring pass, so pred_score[:, 1] checks the recorded score against the planner on every decision
                    decision["planner_prior_score"] = np.float32(mppi_metrics.get("mppi/bc_policy_score_mean", np.nan))
                    decision["planner_best_score"] = np.float32(mppi_metrics.get("mppi/score_best_mean", np.nan))
                planner_state["_step_record"] = decision
            except Exception:
                _step_record_off(bundle, "the decision record")

    if 0 <= step_in_episode < 10 and controller == "mppi":
        log.info(
            "[diag] step=%d ctx=%d online_mppi acc=%.3f steer=%.3f "
            "best_score=%.3f best_return=%.3f",
            step_in_episode,
            ctx_len,
            float(action_t[0]),
            float(action_t[1]),
            float(mppi_metrics["mppi/score_best_mean"]),
            float(mppi_metrics["mppi/return_best_mean"]),
        )
    elif 0 <= step_in_episode < 10 and controller == "expert":
        log.info(
            "[diag] step=%d ctx=%d " + controller + " acc=%.3f steer=%.3f",
            step_in_episode,
            ctx_len,
            float(action_t[0]),
            float(action_t[1]),
        )
    elif 0 <= step_in_episode < 10:
        log.info(
            "[diag] step=%d ctx=%d bc_prior acc=%.3f steer=%.3f | "
            "mean_pre=[%.3f, %.3f] std=[%.4f, %.4f]",
            step_in_episode,
            ctx_len,
            float(action_t[0]),
            float(action_t[1]),
            float(mean_pre[0, 0]),
            float(mean_pre[0, 1]),
            float(log_std.exp()[0, 0]),
            float(log_std.exp()[0, 1]),
        )

    action = action_t.cpu().numpy()
    action_record = torch.zeros(
        model_action_dim, device=device, dtype=torch.float32
    )
    action_record[:action_dim] = action_t
    a_history.append(action_record)
    if len(a_history) > ctx_len_max:
        a_history.pop(0)
    return action, pred_reward


def _checkpoint_dir() -> Path:
    out = ROOT / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Weights & Biases episode reporting
# ─────────────────────────────────────────────────────────────────────────────

# Leaderboard fields worth a scalar curve. score_composed is the headline CARLA
# driving score; the rest are per-km infraction rates already normalized by
# route length, so they stay comparable across episodes of different lengths.
_WANDB_EPISODE_KEYS = (
    "score_composed",
    "score_route",
    "score_penalty",
    "is_route_completed",
    "is_route_completed_nocrash",
    "route_completed_in_km",
    "route_length_in_km",
    "percentage_outside_lane",
    "percentage_wrong_lane",
    "collisions_layout",
    "collisions_vehicle",
    "collisions_pedestrian",
    "collisions_others",
    "red_light",
    "stop_infraction",
    "route_dev",
    "vehicle_blocked",
    "timeout",
    "length",
    # Action smoothness: mean |a_t - a_{t-1}| of the executed (acc, steer) over the episode's env steps.
    "action_delta_acc",
    "action_delta_steer",
)


def _action_delta_update(st: dict[str, Any], action: np.ndarray) -> None:
    """Accumulate the step-to-step change of the executed action into ``st``."""
    a = np.asarray(action, dtype=np.float32).reshape(-1)[:2]
    prev = st.get("prev_action")
    if prev is not None:
        st["d_acc"] = float(st.get("d_acc", 0.0)) + abs(float(a[0] - prev[0]))
        st["d_steer"] = float(st.get("d_steer", 0.0)) + abs(float(a[1] - prev[1]))
        st["n_delta"] = int(st.get("n_delta", 0)) + 1
    st["prev_action"] = a.copy()


def _action_delta_stats(st: dict[str, Any]) -> dict[str, float]:
    n = max(1, int(st.get("n_delta", 0)))
    return {
        "action_delta_acc": float(st.get("d_acc", 0.0)) / n,
        "action_delta_steer": float(st.get("d_steer", 0.0)) / n,
    }


def _wandb_active() -> bool:
    return wandb is not None and getattr(wandb, "run", None) is not None


def _wandb_setup(
    cfg: DictConfig, bundle: dict[str, Any], resume_id: str | None = None
) -> dict[str, Any]:
    """Start the run and return the accumulator used for the final summary.

    ``resume_id`` continues an existing W&B run (crash-resume of a parallel evaluation).
    """
    accum: dict[str, Any] = {"rows": [], "table": None, "table_rows": []}
    wandb_cfg = getattr(cfg, "wandb", None)
    if wandb_cfg is None or not bool(getattr(wandb_cfg, "enabled", False)):
        return accum
    if wandb is None:
        log.warning("wandb.enabled=true but wandb is not installed; skipping")
        return accum
    controller = str(bundle["controller"])
    eval_seed = int(cfg.seed)
    run_name = str(getattr(wandb_cfg, "run_name", "") or "eval-lb-test")
    wandb.init(
        project=str(getattr(wandb_cfg, "project", "safer")),
        # Three evaluation seeds become three runs in one controller group.
        # W&B can then aggregate each run-level metric as mean +/- std.
        name=f"{run_name}-{controller}-seed{eval_seed}",
        group=f"{run_name}-{controller}",
        job_type=controller,
        mode=str(getattr(wandb_cfg, "mode", "online")),
        id=resume_id,
        resume=("allow" if resume_id else None),
        config={
            "controller": controller,
            "eval_seed": eval_seed,
            "policy_source": bundle.get("policy_source"),
            "chunk_world_ckpt": str(getattr(cfg.safer, "chunk_world_ckpt", "")),
            "online_loop_ckpt": str(getattr(cfg.safer, "online_loop_ckpt", "")),
            "online_loop_cycle": bundle.get("online_loop_cycle"),
            "value_source": bundle.get("value_source"),
            "value_score_weight": float(bundle.get("value_score_weight", 0.0)),
            "test_suites": str(getattr(cfg, "test_suites", "")),
            "suite_start_idx": int(cfg.eval.suite_start_idx),
            "num_suites": int(cfg.eval.num_suites),
            "max_tasks_per_suite": int(cfg.eval.max_tasks_per_suite),
            "frame_stride": int(bundle["frame_stride"]),
            "mppi_compile": bool(
                getattr(getattr(cfg.eval, "mppi", {}), "compile", True)
            ),
            "mppi_compile_mode": str(
                getattr(
                    getattr(cfg.eval, "mppi", {}),
                    "compile_mode",
                    "reduce-overhead",
                )
            ),
        },
    )
    accum["table"] = wandb.Table(
        columns=[
            "suite_idx", "episode_idx", "town", "weather", "route_id",
            "controller", "total_reward", "reward_per_step",
            *_WANDB_EPISODE_KEYS,
        ]
    )
    accum["wandb_run_id"] = str(wandb.run.id)
    return accum


# ─────────────────────────────────────────────────────────────────────────────
# Crash-resume of the parallel evaluation
#
# A libcarla segfault in one suite worker aborts the whole run (Section _shutdown_vec_env), and the
# shell wrapper restarts it. Everything logged so far is kept in a progress file next to the summary
# json, so the restart skips the finished tasks of every suite, continues the same W&B run at the
# same global step, and the final summary covers all episodes.
# ─────────────────────────────────────────────────────────────────────────────

def _progress_path(cfg: DictConfig) -> Path:
    summary_output = getattr(cfg.eval, "summary_output", None)
    if summary_output not in (None, "", "null", "None"):
        p = _resolve_path(summary_output)
        return p.with_name(p.stem + ".progress.json")
    return _checkpoint_dir() / f"eval_progress_{_RUN_TAG}.json"


def _load_progress(cfg: DictConfig) -> dict[str, Any] | None:
    if not bool(cfg.resume):
        return None
    p = _progress_path(cfg)
    if not p.exists():
        return None
    data = json.loads(p.read_text())
    log.info(
        "Resuming parallel evaluation from %s: %d episodes already done, global step %d, wandb run %s",
        p, len(data.get("rows", [])), int(data.get("step", 0)), data.get("wandb_run_id"),
    )
    return data


def _save_progress(cfg: DictConfig, global_step_ref: dict[str, Any]) -> None:
    accum = global_step_ref.get("wandb", {})
    data = {
        "wandb_run_id": accum.get("wandb_run_id"),
        "step": int(global_step_ref["step"]),
        "completed": {
            str(k): sorted(int(t) for t in v)
            for k, v in global_step_ref.get("completed", {}).items()
        },
        "rows": accum.get("rows", []),
        "table_rows": accum.get("table_rows", []),
        "inference_ms": accum.get("inference_ms", []),
    }
    p = _progress_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, p)


def _clear_progress(cfg: DictConfig) -> None:
    p = _progress_path(cfg)
    if p.exists():
        p.unlink()


def _wandb_log_episode(
    accum: dict[str, Any],
    *,
    controller: str,
    suite_idx: int,
    episode_idx: int,
    town: str,
    weather: str,
    route_id: str,
    total_reward: float,
    episode_stat: dict[str, Any],
    step: int,
) -> None:
    length = float(episode_stat.get("length", 0.0) or 0.0)
    reward_per_step = float(total_reward) / length if length > 0 else 0.0
    # Flat keys on purpose: the controller is identified by the run itself
    # (name / job_type / config), so the three runs overlay on one chart and
    # line up as columns in the project run table.
    payload = {
        "eval/total_reward": float(total_reward),
        "eval/reward_per_step": reward_per_step,
    }
    row_stats = []
    for key in _WANDB_EPISODE_KEYS:
        value = episode_stat.get(key)
        value = float(value) if value is not None and np.isfinite(value) else None
        row_stats.append(value)
        if value is not None:
            payload[f"eval/{key}"] = value
    if _wandb_active():
        wandb.log(payload, step=int(step))

    accum["rows"].append(
        {"total_reward": float(total_reward), "reward_per_step": reward_per_step,
         **{k: v for k, v in zip(_WANDB_EPISODE_KEYS, row_stats)}}
    )
    table_row = [
        int(suite_idx), int(episode_idx), town, weather, route_id,
        controller, float(total_reward), reward_per_step, *row_stats,
    ]
    accum.setdefault("table_rows", []).append(table_row)
    table = accum.get("table")
    if table is not None:
        table.add_data(*table_row)


def _wandb_finish(
    accum: dict[str, Any], controller: str, cfg: DictConfig
) -> None:
    """Write one aggregate value per metric for this evaluation seed."""
    rows = accum.get("rows") or []
    metrics: dict[str, float] = {}
    if rows:
        for key in ("total_reward", "reward_per_step", *_WANDB_EPISODE_KEYS):
            values = [r[key] for r in rows if r.get(key) is not None]
            if not values:
                continue
            arr = np.asarray(values, dtype=np.float64)
            metrics[key] = float(arr.mean())
    inference_ms = np.asarray(accum.get("inference_ms") or [], dtype=np.float64)
    if inference_ms.size:
        metrics["inference_ms"] = float(inference_ms.mean())

    summary_output = getattr(cfg.eval, "summary_output", None)
    if summary_output not in (None, "", "null", "None"):
        summary_path = _resolve_path(summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                {
                    "controller": str(controller),
                    "seed": int(cfg.seed),
                    "n_episodes": len(rows),
                    "metrics": metrics,
                },
                indent=2,
                sort_keys=True,
            )
        )
        log.info("Wrote evaluation summary to %s", summary_path)

    if not _wandb_active():
        return
    for key, value in metrics.items():
        wandb.run.summary[f"summary/{key}_mean"] = value
    if rows:
        wandb.run.summary["summary/n_episodes"] = len(rows)
    table = accum.get("table")
    if table is not None:
        wandb.log({"eval/episodes": table})
    wandb.finish()


def _sync_inference_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _record_inference_time(
    global_step_ref: dict[str, Any], elapsed_ms: float
) -> None:
    global_step_ref.setdefault("wandb", {}).setdefault(
        "inference_ms", []
    ).append(float(elapsed_ms))
    if _wandb_active():
        wandb.log(
            {"eval/inference_ms": float(elapsed_ms)},
            step=int(global_step_ref["step"]),
        )


class EvalTaskQueueEnv(gym.Env):
    """One suite as a SubprocVecEnv worker that walks a fixed task queue.

    SB3 auto-resets a worker the moment an episode ends, so the next task has
    to be chosen inside ``reset``. Observations are reduced to exactly what the
    policy consumes before crossing the process boundary.
    """

    def __init__(self, env, ev_id: str, task_indices, ppo_observation: bool):
        super().__init__()
        self.env = env
        self.ev_id = str(ev_id)
        self.task_indices = [int(t) for t in task_indices]
        self.ppo_observation = bool(ppo_observation)
        self.cursor = 0
        self.current_task = -1
        if self.ppo_observation:
            self.observation_space = gym.spaces.Dict({
                "frame": gym.spaces.Box(0, 255, (15, 192, 192), np.uint8),
                "state_vec": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
            })
        else:
            raise NotImplementedError(
                "parallel evaluation currently supports the roach_ppo "
                "observation representation only"
            )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def _pack(self, obs_ev: dict) -> dict:
        control = obs_ev["control"]
        velocity = obs_ev["velocity"]
        state = np.concatenate([
            np.asarray(control["throttle"], np.float32).reshape(-1),
            np.asarray(control["steer"], np.float32).reshape(-1),
            np.asarray(control["brake"], np.float32).reshape(-1),
            np.asarray(control["gear"], np.float32).reshape(-1) / 5.0,
            np.asarray(velocity["vel_xy"], np.float32).reshape(-1),
        ]).astype(np.float32)
        return {
            "frame": np.asarray(obs_ev["ppo_birdview"]["masks"], np.uint8),
            "state_vec": np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0),
        }

    def reset(self, **kwargs):
        # Past the end of the queue the worker keeps replaying the last task;
        # the driver stops counting its episodes, so those rollouts are ignored.
        index = min(self.cursor, len(self.task_indices) - 1)
        self.current_task = self.task_indices[index]
        self.cursor += 1
        self.env.set_task_idx(self.current_task)
        return self._pack(self.env.reset()[self.ev_id])

    def _collision_px(self):
        """BEV-overlap collision flag of the current observation (chauffeurnet sets it on the ego vehicle in
        get_observation); None if it cannot be read."""
        try:
            return bool(getattr(self.env.unwrapped._ev_handler.ego_vehicles[self.ev_id], "collision_px", False))
        except Exception:
            return None

    def step(self, action):
        # Read before the step: the flag of the observation this action was chosen from, which is what the offline-stage
        # collision label at this row uses (sensor event OR collision_px; mixed_quality_roach/collect.py). Only the
        # per-step record reads it.
        collision_px = self._collision_px()
        obs, reward_ma, done_ma, info_ma = self.env.step(
            {self.ev_id: action_to_carla_control(np.asarray(action, np.float32))}
        )
        info = dict(info_ma.get(self.ev_id, {}))
        info["task_idx"] = int(self.current_task)
        if collision_px is not None:
            info["collision_px"] = collision_px
        info.pop("terminal_observation", None)
        return (
            self._pack(obs[self.ev_id]),
            float(reward_ma[self.ev_id]),
            bool(done_ma[self.ev_id]),
            info,
        )

    def close(self):
        return self.env.close()


def _suite_num_tasks(env_setup: dict) -> int:
    """Task count of a LeaderBoard suite (routes x weathers), computed without a CARLA server."""
    if str(env_setup.get("env_id", "")) != "LeaderBoard-v0":
        raise ValueError(
            f"cannot size the task queue of env_id={env_setup.get('env_id')!r} statically; "
            "set eval.max_tasks_per_suite > 0"
        )
    from carla_gym.envs.suites.leaderboard_env import LeaderboardEnv

    ec = dict(env_setup.get("env_configs", {}))
    return len(LeaderboardEnv.build_all_tasks(
        ec["carla_map"], ec["weather_group"], ec.get("routes_group"),
        ec.get("num_zombie_vehicles"), ec.get("num_zombie_walkers"),
    ))


def _suite_task_queue(env_setup: dict, max_tasks: int) -> list[int]:
    """Per-suite task queue: the first ``max_tasks`` tasks, or every task when max_tasks <= 0.

    Suites differ in size (Town03 has 20 routes, Town01 10), so each queue is capped by its own
    suite; the driver stops counting a suite's episodes when its queue is exhausted. A suite entry
    may carry ``task_slice: [start, end]`` to walk only that range of its task list, which splits a
    big town over two CARLA servers (two entries, two halves; see lb_ablation.yaml).
    """
    task_slice = env_setup.get("task_slice")
    try:
        n_all = _suite_num_tasks(env_setup)
    except ValueError:
        if max_tasks <= 0 or task_slice is not None:
            raise
        n_all = None  # not a LeaderBoard suite: trust the caller's count
    if task_slice is not None:
        start, end = int(task_slice[0]), int(task_slice[1])
        if not 0 <= start < end <= n_all:
            raise ValueError(f"task_slice {task_slice} outside the suite's {n_all} tasks")
        tasks = list(range(start, end))
    else:
        tasks = list(range(n_all if n_all is not None else int(max_tasks)))
    if max_tasks > 0:
        tasks = tasks[: int(max_tasks)]
    if not tasks:
        raise ValueError("parallel evaluation needs at least one task per suite")
    return tasks


def _make_eval_env_fn(
    cfg: DictConfig,
    suite_cfg: DictConfig,
    port: int,
    obs_configs,
    reward_configs,
    terminal_configs,
    task_indices,
    ppo_observation: bool,
):
    env_setup = OmegaConf.to_container(suite_cfg, resolve=True)
    ev_id = str(cfg.ev_id)
    host, seed, no_rendering = cfg.host, int(cfg.seed), bool(cfg.no_rendering)
    tasks = [int(t) for t in task_indices]

    def _init():
        import gym as _gym
        import carla_gym  # noqa: F401

        base = _gym.make(
            env_setup["env_id"],
            obs_configs=obs_configs,
            reward_configs=reward_configs,
            terminal_configs=terminal_configs,
            host=host,
            port=int(port),
            seed=seed,
            no_rendering=no_rendering,
            **env_setup["env_configs"],
        )
        return EvalTaskQueueEnv(base, ev_id, tasks, ppo_observation)

    return _init


_COLLISION_TYPES = {0: "static", 1: "vehicle", 2: "pedestrian"}


class _CollisionRecorder:
    """One suite's ring buffer of control steps for eval.collision_record.

    ``push`` stores the inputs and outputs of a control step, ``events`` attaches what the simulator reported for that
    step. A collision opens a window that is written ``steps_after`` steps later, or at the episode end, together with
    the ``steps_before`` steps that led to it; the BEV masks are stored compressed.
    """

    _PLAN_KEYS = ("bc_action_seq", "mppi_action_seq", "mppi_mean", "mppi_std", "mppi_best_candidate_seq")

    def __init__(self, out_dir: Path, steps_before: int, steps_after: int, suite_idx: int):
        import collections

        self.out_dir = Path(out_dir)
        self.after = int(steps_after)
        self.suite_idx = int(suite_idx)
        self.buf = collections.deque(maxlen=int(steps_before) + int(steps_after) + 1)
        self.pending: dict | None = None

    def reset(self) -> None:
        self.buf.clear()
        self.pending = None

    def push(self, step: int, frame: np.ndarray, state_vec: np.ndarray, action: np.ndarray, planner: dict) -> None:
        rec = {"step": int(step), "frame": np.asarray(frame, np.uint8).copy(),
               "state": np.asarray(state_vec, np.float32).copy(), "action": np.asarray(action, np.float32)[:2].copy(),
               "events": {}}
        for key in self._PLAN_KEYS:
            value = planner.get(key)
            rec[key] = (value.detach().float().cpu().numpy() if torch.is_tensor(value)
                        else (np.asarray(value, np.float32) if value is not None else None))
        self.buf.append(rec)

    def events(self, info: dict, task_idx, episode: int) -> None:
        """Attach this step's simulator events; a collision opens a window (later ones join the open window)."""
        if not self.buf:
            return
        rec = self.buf[-1]
        for key in ("collision", "run_red_light", "run_stop_sign", "blocked"):
            if info.get(key) is not None:
                rec["events"][key] = info[key]
        collision = info.get("collision")
        if collision is not None and self.pending is None:
            self.pending = {"left": self.after, "task_idx": task_idx, "episode": int(episode), "step": rec["step"],
                            "type": _COLLISION_TYPES.get(int(collision.get("collision_type", -1)), "other")}
        elif self.pending is not None:
            self.pending["left"] -= 1
            if self.pending["left"] <= 0:
                self.write()

    def write(self, reason: str = "collision", task_idx=None, episode: int | None = None) -> Path | None:
        if not self.buf:
            return None
        head = self.pending or {"task_idx": task_idx, "episode": episode, "step": self.buf[-1]["step"],
                                "type": reason}
        recs = list(self.buf)
        self.pending = None
        H = next((r["mppi_action_seq"].shape for r in recs if r["mppi_action_seq"] is not None), (16, 2))

        def as_plan(value):
            if value is None or value.size != int(np.prod(H)):
                return np.full(H, np.nan, np.float32)
            return value.reshape(H).astype(np.float32)

        path = self.out_dir / (f"suite{self.suite_idx}_task{head['task_idx']}_step{head['step']}_{head['type']}_"
                               f"{time.strftime('%Y%m%d%H%M%S')}.npz")
        try:                                    # a diagnostic: a failed write must never stop the evaluation
            self.out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                frames=np.stack([r["frame"] for r in recs]), states=np.stack([r["state"] for r in recs]),
                actions=np.stack([r["action"] for r in recs]), steps=np.asarray([r["step"] for r in recs], np.int64),
                **{key: np.stack([as_plan(r[key]) for r in recs]) for key in self._PLAN_KEYS},
                events=np.asarray(json.dumps([r["events"] for r in recs], default=str)),
                header=np.asarray(json.dumps({**head, "suite_idx": self.suite_idx, "reason": reason}, default=str)),
            )
        except Exception:
            log.exception("[collision_record] could not write %s", path)
            return None
        log.info("[collision_record] wrote %s (%d steps)", path, len(recs))
        return path


def _step_record_dir(cfg: DictConfig) -> Path | None:
    """eval.step_record's folder: ``dir`` if set, else next to the summary json (``<summary stem>_steps``)."""
    rec_cfg = getattr(cfg.eval, "step_record", None)
    if rec_cfg is None or not bool(getattr(rec_cfg, "enabled", False)):
        return None
    out_dir = getattr(rec_cfg, "dir", None)
    if out_dir not in (None, "", "null", "None"):
        return _resolve_path(out_dir)
    summary_output = getattr(cfg.eval, "summary_output", None)
    if summary_output not in (None, "", "null", "None"):
        p = _resolve_path(summary_output)
        return p.with_name(p.stem + "_steps")
    run_name = str(getattr(getattr(cfg, "wandb", None), "run_name", "") or "eval")
    return _checkpoint_dir() / "step_record" / f"{run_name}_{_RUN_TAG}"


def _step_record_meta(cfg: DictConfig, bundle: dict[str, Any]) -> dict[str, Any]:
    risk_head = bundle.get("risk_head")
    frame_stride = int(bundle["frame_stride"])
    return {
        "controller": str(bundle["controller"]),
        "seed": int(cfg.seed),
        "run_name": str(getattr(getattr(cfg, "wandb", None), "run_name", "") or ""),
        "chunk_world_ckpt": str(_resolve_path(cfg.safer.chunk_world_ckpt)),
        "online_loop_ckpt": str(getattr(cfg.safer, "online_loop_ckpt", None)),
        "online_loop_cycle": bundle.get("online_loop_cycle"),
        "horizon": int(bundle["chunk_world_policy"].horizon),
        "ctx_len": int(bundle["ctx_len"]),
        "frame_stride": frame_stride,
        "step_seconds": frame_stride / float(getattr(cfg, "carla_fps", 10) or 10),
        "gamma": float(bundle["mppi_args"].gamma),
        "risk_weight": float(bundle.get("risk_weight", 0.0) or 0.0),
        "risk_events": list(risk_head.event_names) if risk_head is not None else [],
        "risk_event_weights": [float(x) for x in risk_head.event_weights.tolist()] if risk_head is not None else [],
        "value_score_weight": float(bundle.get("value_score_weight", 0.0) or 0.0),
        "mppi": dict(bundle["mppi_cfg"]),
        "decision_axis": (
            ["executed plan (MPPI mean)", "behaviour-cloned prior's chunk (MPPI's last, exact candidate)"]
            if str(bundle["controller"]) == "mppi" else [f"executed {bundle['controller']} chunk", "none (NaN)"]
        ),
        "format": "safer/step_record.py",
    }


def _step_record_self_check(bundle: dict[str, Any], device: torch.device, out_dir: Path) -> tuple[bool, bool]:
    """Run the recording path once before CARLA starts; returns (predictions ok, episode files ok).

    The scoring pass and the decision record run on a blank observation with a plan and a prior; a three-row episode
    then goes through StepRecorder and is read back. Neither touches the random state or the planner.
    """
    predictions_ok = rows_ok = False
    record = None
    try:
        chunk_model = bundle["chunk_world_policy"]
        horizon = int(chunk_model.horizon)
        action_dim = int(bundle["action_dim"])
        ctx = int(bundle["ctx_len"])
        model_action_dim = int(chunk_model.model_action_dim)
        with torch.no_grad():
            z_t = chunk_model.encode_ppo_observations(
                torch.zeros(1, 1, 15, 192, 192, device=device), torch.zeros(1, 1, 6, device=device)
            )[0, 0]
            z_context = torch.stack([z_t] * ctx, dim=0).unsqueeze(0)
            action_context = torch.zeros(1, ctx, model_action_dim, device=device)
            future_actions = torch.zeros(1, horizon, model_action_dim, device=device)
            plan = torch.zeros(horizon, action_dim, device=device)
            plan[:, 0] = 0.3
            planner_state = {"bc_action_seq": torch.full((horizon, action_dim), -0.5)}
            score_actions = _record_score_actions(planner_state, plan, future_actions, action_dim)
            out = chunk_model(
                _repeat_rows(z_context, 2), _repeat_rows(action_context, 2), score_actions,
                _repeat_rows(bundle["task_id"], 2), compute_policy=False,
                scorer_modules=bundle.get("target_scorers"), state_context=None, decode_latents=False,
            )
            record = _decision_record(bundle, out, score_actions, action_context, planner_state, plan_len=horizon)
        if record["pred_reward"].shape != (2, horizon) or record["plan_actions"].shape != (2, horizon, action_dim):
            raise ValueError(f"unexpected shapes {record['pred_reward'].shape} {record['plan_actions'].shape}")
        for key in ("pred_reward", "pred_cont", "pred_value", "pred_return", "risk_penalty", "pred_score"):
            if not np.isfinite(record[key]).all():
                raise ValueError(f"{key} is not finite: {record[key]}")
        risk_p = record["risk_p"]
        if bundle.get("risk_head") is not None and (
            risk_p.shape[:2] != (2, horizon) or risk_p.shape[2] < 1 or not ((risk_p >= 0) & (risk_p <= 1)).all()
        ):
            raise ValueError(f"risk probabilities out of range or shape {risk_p.shape}")
        predictions_ok = True
    except Exception:
        log.exception("[step_record] self-check of the predictions failed; they are not recorded")
    try:
        recorder = StepRecorder(out_dir, -1, town="self_check", meta={"self_check": True}, frames=True)
        info = {
            "collision": {"collision_type": 2, "other_actor_type_id": "walker.pedestrian.0001", "ev_loc": [1.0, 2.0, 0.0]},
            "collision_px": True,
            "reward_debug": {"ego_speed": 3.0, "min_ttc": 1.5, "cost_terms": {"c_ttc": 0.2}},
            "route_completion": {"route_completed_in_m": 12.0},
        }
        blank = np.zeros((15, 192, 192), np.uint8)
        blank[3, 10, 20] = 255
        for t in range(3):
            recorder.begin(step=t, frame=blank, state_vec=np.zeros(6, np.float32), action=np.zeros(2, np.float32),
                           decision=(record if t != 1 else None), inference_ms=1.0)
            recorder.end(reward=0.5, info=(info if t == 2 else {}))
        path = recorder.write(task_idx="self_check", episode=0, episode_stat={"score_composed": np.float64(1.0)})
        if path is None:
            raise RuntimeError("StepRecorder.write returned no file")
        back = read_step_record(path, frames=True)
        path.unlink()
        if back["has_decision"].tolist() != [int(record is not None), 0, int(record is not None)]:
            raise ValueError(f"has_decision {back['has_decision'].tolist()}")
        if (back["collision_type"].tolist() != [-9, -9, 2] or back["collision_px"].tolist() != [-1, -1, 1]
                or back["events"][0]["row"] != 2):
            raise ValueError(f"events {back['collision_type'].tolist()} {back['collision_px'].tolist()} {back['events']}")
        if not np.array_equal(decode_frame(back, 1), blank) or float(back["env_min_ttc"][2]) != 1.5:
            raise ValueError("frames or reward terms did not round-trip")
        if record is not None and not np.isnan(back["pred_reward"][1]).all():
            raise ValueError("a row without a decision has predictions")
        rows_ok = True
    except Exception:
        log.exception("[step_record] self-check of the episode files failed; no per-step records are written")
    if predictions_ok and rows_ok:
        try:
            has_risk = record["risk_p"].shape[2] > 0
            weight = float(bundle.get("risk_weight", 0.0) or 0.0)
            log.info(
                "[step_record] self-check passed; per-step records go to %s (blank frame: P(collision by step %d) "
                "plan %.3g, prior %.3g; risk term plan %.3g, prior %.3g; score plan %.3g, prior %.3g)",
                out_dir, record["risk_p"].shape[1],
                float(record["risk_p"][0, -1, 0]) if has_risk else float("nan"),
                float(record["risk_p"][1, -1, 0]) if has_risk else float("nan"),
                weight * float(record["risk_penalty"][0]), weight * float(record["risk_penalty"][1]),
                float(record["pred_score"][0]), float(record["pred_score"][1]),
            )
        except Exception:
            log.info("[step_record] self-check passed; per-step records go to %s", out_dir)
    return predictions_ok, rows_ok


def _eval_parallel(
    cfg: DictConfig,
    bundle: dict[str, Any],
    suite_cfgs,
    suite_indices: list[int],
    obs_configs,
    reward_configs,
    terminal_configs,
    global_step_ref: dict[str, Any],
) -> None:
    """Step every selected suite together, one CARLA server per suite."""
    from stable_baselines3.common.vec_env import SubprocVecEnv

    device = torch.device(cfg.safer.device if torch.cuda.is_available() else "cpu")
    frame_stride = int(bundle["frame_stride"])
    controller = str(bundle["controller"])
    max_tasks = int(cfg.eval.max_tasks_per_suite)
    base_port = int(cfg.port)
    port_stride = int(getattr(cfg, "port_stride", 5))

    env_fns, queues, towns = [], [], []
    pre_finished: list[bool] = []
    episode_offsets: list[int] = []
    for slot, suite_idx in enumerate(suite_indices):
        suite_cfg = suite_cfgs[suite_idx]
        setup = OmegaConf.to_container(suite_cfg, resolve=True)
        towns.append(str(setup.get("env_configs", {}).get("carla_map", "unknown")))
        queue = _suite_task_queue(setup, max_tasks)
        done_tasks = global_step_ref.get("completed", {}).get(int(suite_idx), set())
        remaining = [t for t in queue if t not in done_tasks]
        # A suite whose tasks are all done keeps one dummy task so the worker can build its
        # environment; it is marked finished before the first step and never counted.
        queues.append(remaining if remaining else queue[:1])
        pre_finished.append(not remaining)
        episode_offsets.append(len(done_tasks))
        env_fns.append(
            _make_eval_env_fn(
                cfg, suite_cfg, base_port + slot * port_stride,
                obs_configs, reward_configs, terminal_configs,
                queues[-1], True,
            )
        )

    log.info(
        "Parallel evaluation: controller=%s suites=%s towns=%s "
        "episodes_per_suite=%s ports=%s",
        controller, suite_indices, towns, [len(q) for q in queues],
        [base_port + i * port_stride for i in range(len(env_fns))],
    )

    start_method = getattr(cfg, "vec_start_method", None)
    start_method = str(start_method) if start_method else None
    vec = SubprocVecEnv(env_fns, start_method=start_method)
    n = len(env_fns)
    rec_cfg = getattr(cfg.eval, "collision_record", None)
    recorders = None
    if rec_cfg is not None and bool(getattr(rec_cfg, "enabled", False)):
        rec_dir = _resolve_path(str(rec_cfg.dir))
        recorders = [
            _CollisionRecorder(rec_dir, int(rec_cfg.steps_before), int(rec_cfg.steps_after), suite_indices[i])
            for i in range(n)
        ]
        log.info("[collision_record] recording collisions to %s", rec_dir)
    rec_episode_end = recorders is not None and bool(getattr(rec_cfg, "dump_on_episode_end", False))
    # eval.step_record: every step of every episode (main() checked the path and set step_record_dir)
    step_recorders = None
    step_dir = bundle.get("step_record_dir")
    if step_dir is not None:
        try:
            step_meta = _step_record_meta(cfg, bundle)
            step_frames = bool(getattr(cfg.eval.step_record, "frames", True))
            step_recorders = [
                StepRecorder(step_dir, suite_indices[i], town=towns[i], meta=step_meta, frames=step_frames)
                for i in range(n)
            ]
            log.info("[step_record] recording every step to %s (predictions %s, BEV frames %s)",
                     step_dir, "on" if bundle.get("step_record") else "off", "on" if step_frames else "off")
        except Exception:
            log.exception("[step_record] could not set up the recorders; no per-step records are written")
            step_recorders = None
    try:
        obs = vec.reset()
        state = [
            {"z": [], "a": [], "s": [], "planner": {}, "step": 0,
             "reward": 0.0, "episode": 0, "action": None}
            for _ in range(n)
        ]
        finished = list(pre_finished)
        while not all(finished):
            actions = np.zeros((n, 2), dtype=np.float32)
            inference_ms_this_step = []
            for i in range(n):
                if finished[i]:
                    continue
                st = state[i]
                decision, decision_ms = None, float("nan")
                if st["step"] % frame_stride == 0 or st["action"] is None:
                    frame = torch.from_numpy(
                        np.asarray(obs["frame"][i], np.uint8)
                    ).view(1, 1, 15, 192, 192).to(device)
                    ppo_state = torch.from_numpy(
                        np.asarray(obs["state_vec"][i], np.float32)
                    ).view(1, 1, 6).to(device)
                    action, _ = _policy_step(
                        frame, None, bundle, device,
                        st["z"], st["a"], st["s"],
                        step_in_episode=st["step"],
                        planner_state=st["planner"],
                        ppo_state_override=ppo_state,
                    )
                    decision_ms = float(st["planner"].pop("_last_action_inference_ms"))
                    inference_ms_this_step.append(decision_ms)
                    decision = st["planner"].pop("_step_record", None)
                    st["action"] = np.asarray(action, np.float32).copy()
                actions[i] = st["action"][:2]
                _action_delta_update(st, actions[i])
                if recorders is not None:
                    recorders[i].push(st["step"], obs["frame"][i], obs["state_vec"][i], actions[i], st["planner"])
                if step_recorders is not None:
                    step_recorders[i].begin(step=st["step"], frame=obs["frame"][i], state_vec=obs["state_vec"][i],
                                            action=actions[i], decision=decision, inference_ms=decision_ms)

            if inference_ms_this_step:
                _record_inference_time(
                    global_step_ref, float(np.mean(inference_ms_this_step))
                )
            obs, rewards, dones, infos = vec.step(actions)
            global_step_ref["step"] += 1
            for i in range(n):
                if finished[i]:
                    continue
                st = state[i]
                st["reward"] += float(rewards[i])
                st["step"] += 1
                if step_recorders is not None:
                    step_recorders[i].end(reward=float(rewards[i]), info=infos[i])
                if recorders is not None:
                    recorders[i].events(infos[i], infos[i].get("task_idx"), st["episode"])
                    if bool(dones[i]):
                        if recorders[i].pending is not None:
                            recorders[i].write()
                        elif rec_episode_end:
                            recorders[i].write("episode_end", infos[i].get("task_idx"), st["episode"])
                        recorders[i].reset()
                if not bool(dones[i]):
                    continue
                stat = dict(infos[i].get("episode_stat", {}) or {})
                stat.update(_action_delta_stats(st))
                suite_idx = suite_indices[i]
                log.info(
                    "suite=%d episode=%d task=%s done total_reward=%.3f "
                    "score_composed=%s steps=%d",
                    suite_idx, st["episode"], infos[i].get("task_idx", "?"), st["reward"],
                    stat.get("score_composed"), st["step"],
                )
                if step_recorders is not None:
                    # before the progress file marks the task done, so a resumed run never skips an unrecorded task
                    step_recorders[i].write(task_idx=infos[i].get("task_idx", "unknown"),
                                            episode=st["episode"] + episode_offsets[i], episode_stat=stat,
                                            extra_header={"predictions": bool(bundle.get("step_record"))})
                _wandb_log_episode(
                    global_step_ref.get("wandb", {"rows": [], "table": None}),
                    controller=controller,
                    suite_idx=suite_idx,
                    episode_idx=st["episode"] + episode_offsets[i],
                    town=towns[i],
                    weather=str(stat.get("weather", "unknown")),
                    route_id=str(infos[i].get("task_idx", "unknown")),
                    total_reward=float(st["reward"]),
                    episode_stat=stat,
                    step=int(global_step_ref["step"]),
                )
                task_idx = infos[i].get("task_idx")
                if task_idx is not None:
                    global_step_ref.setdefault("completed", {}).setdefault(int(suite_idx), set()).add(int(task_idx))
                    _save_progress(cfg, global_step_ref)
                st["episode"] += 1
                if st["episode"] >= len(queues[i]):
                    finished[i] = True
                    log.info("suite=%d finished all %d episodes", suite_idx, st["episode"])
                st.update({"z": [], "a": [], "s": [], "planner": {},
                           "step": 0, "reward": 0.0, "action": None,
                           "prev_action": None, "d_acc": 0.0, "d_steer": 0.0, "n_delta": 0})
    except Exception:
        log.exception(
            "parallel evaluation aborted; a suite worker probably died "
            "(check dmesg for a libcarla segfault)"
        )
        raise
    finally:
        _shutdown_vec_env(vec)


def _shutdown_vec_env(vec) -> None:
    """Close a SubprocVecEnv even after a worker has died mid-step.

    SB3's ``close()`` first drains one reply per worker when a step is
    pending. With a dead worker that reply never comes and the driver hangs
    forever (seen after a libcarla segfault in one suite). Drain only what is
    already there, tell every surviving worker to close, and terminate
    whatever does not exit.
    """
    if getattr(vec, "closed", False):
        return
    vec.waiting = False
    for remote in vec.remotes:
        try:
            while remote.poll(0.5):
                remote.recv()
        except Exception:
            pass
    for remote in vec.remotes:
        try:
            remote.send(("close", None))
        except Exception:
            pass
    for proc in vec.processes:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.terminate()
    vec.closed = True


def _build_eval_obs_configs(cfg: DictConfig, bundle: dict[str, Any]) -> dict:
    raw = OmegaConf.to_container(cfg.safer.obs_configs, resolve=True)
    if (
        bundle.get("observation_representation")
        != OBSERVATION_REPRESENTATION_ROACH_PPO
    ):
        return {cfg.ev_id: raw}
    if "velocity" not in raw:
        raise ValueError("ROACH PPO evaluation requires the velocity obs manager")
    return {
        cfg.ev_id: {
            "ppo_birdview": {
                "module": "birdview.chauffeurnet",
                "width_in_pixels": 192,
                "pixels_ev_to_bottom": 40,
                "pixels_per_meter": 5.0,
                "history_idx": [-16, -11, -6, -1],
                "scale_bbox": True,
                "scale_mask_col": 1.0,
                "bev_dilate_classes": [],
                "bev_dilate_radius": 0,
            },
            "control": {"module": "actor_state.control"},
            "velocity": copy.deepcopy(raw["velocity"]),
        }
    }


@hydra.main(version_base=None, config_path="../config", config_name="eval_carla")
def main(cfg: DictConfig):
    log.setLevel(getattr(logging, str(cfg.log_level).upper()))
    logging.getLogger("step_record").setLevel(log.level)   # its "[step_record] wrote ..." lines go to the same log
    os.environ["CARLA_ZOMBIE_WALKER_MAX_TRIAL"] = "10"
    global _RUN_TAG
    _RUN_TAG = (
        f"{str(getattr(cfg.eval, 'controller', 'mppi')).lower()}_seed{int(cfg.seed)}"
    )
    device = torch.device(cfg.safer.device if torch.cuda.is_available() else "cpu")
    bundle = _load_policy_bundle(cfg, device)

    # eval.step_record: checked once here, before any CARLA server starts
    bundle["step_record"] = False
    bundle["step_record_dir"] = None
    step_dir = _step_record_dir(cfg)
    if step_dir is not None:
        predictions_ok, rows_ok = _step_record_self_check(bundle, device, step_dir)
        bundle["step_record"] = bool(predictions_ok and rows_ok)
        bundle["step_record_dir"] = step_dir if rows_ok else None
    progress = _load_progress(cfg)
    total_suites = len(cfg._group_)
    start = int(cfg.eval.suite_start_idx)
    count = int(cfg.eval.num_suites)
    end = total_suites if count <= 0 else min(total_suites, start + count)
    # A resumed run starts servers and workers only for the suites that still have routes to drive.
    done = {int(k): set(int(t) for t in v) for k, v in (progress or {}).get("completed", {}).items()}
    max_tasks = int(cfg.eval.max_tasks_per_suite)
    active_suites: list[int] = [
        i for i in range(start, end)
        if any(
            t not in done.get(i, set())
            for t in _suite_task_queue(OmegaConf.to_container(cfg._group_[i], resolve=True), max_tasks)
        )
    ]
    n_servers = len(active_suites)

    carla_manager = None
    if cfg.carla_sh_path and n_servers > 0:
        # Reuse the online loop's headless launcher: -RenderOffScreen -nullrhi
        # keeps several servers off the GPU, which is what makes one server per suite affordable.
        port_stride = int(getattr(cfg, "port_stride", 5))
        ports = [int(cfg.port) + i * port_stride for i in range(n_servers)]
        carla_manager = CarlaProcessManager(SimpleNamespace(
            carla_sh_path=str(cfg.carla_sh_path),
            carla_fps=int(getattr(cfg, "carla_fps", 10)),
            carla_quality=str(getattr(cfg, "carla_quality", "Epic")),
            carla_nullrhi=bool(getattr(cfg, "carla_nullrhi", True)),
            carla_extra_args=str(getattr(cfg, "carla_extra_args", "") or ""),
            carla_cuda_device=int(getattr(cfg, "carla_cuda_device", 0)),
            carla_start_sleep=float(getattr(cfg, "carla_start_sleep", 20)),
            # global when true: it stops every CARLA server of this user, other runs' included
            carla_kill_running=bool(getattr(cfg, "carla_kill_running", False)),
            manage_carla=True,
            ckpt_dir=str(_checkpoint_dir()),
        ))
        carla_manager.kill_running()
        carla_manager.wait_until_ports_free(ports)
        # One server at a time, each moved to its suite's town before the next starts. A server boots into
        # Town10HD at about 6 GB and drops to about 3 GB once its town is loaded, so eight servers booting
        # together peak near 50 GB (systemd-oomd killed that run); staged, the peak is one boot plus the
        # towns already loaded. The environment's own load_world later reloads the same town.
        import carla
        towns = [str(cfg._group_[i].env_configs.carla_map) for i in active_suites]
        for port, town in zip(ports, towns):
            carla_manager.start(port, wait=False)
            carla_manager.wait_until_ready([port], timeout=240.0)
            client = carla.Client("localhost", port)
            client.set_timeout(120.0)
            client.load_world(town)
            log.info("CARLA port %d ready in %s", port, town)

    obs_configs = _build_eval_obs_configs(cfg, bundle)
    reward_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].reward, resolve=True)}
    terminal_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].terminal, resolve=True)}

    suite_cfgs = cfg._group_

    try:
        config_utils.check_h5_maps(suite_cfgs, obs_configs, cfg.carla_sh_path)
    except AssertionError as exc:
        raise AssertionError(f"Birdview map check failed for eval_carla: {exc}") from exc

    log.info("Evaluating policy source=%s", bundle["policy_source"])
    global_step_ref: dict[str, Any] = {
        "step": int(progress["step"]) if progress else 0, "rew_err_sum": 0.0, "rew_err_n": 0,
    }
    global_step_ref["wandb"] = _wandb_setup(
        cfg, bundle, resume_id=(progress or {}).get("wandb_run_id")
    )
    global_step_ref["completed"] = {
        int(k): set(int(t) for t in v)
        for k, v in (progress or {}).get("completed", {}).items()
    }
    if progress:
        # W&B drops logs whose step is below the resumed run's last step; the progress file holds the step of
        # the last finished episode, the run may have logged per-step metrics a little beyond it.
        if _wandb_active():
            global_step_ref["step"] = max(global_step_ref["step"], int(getattr(wandb.run, "step", 0) or 0))
        acc = global_step_ref["wandb"]
        acc["rows"] = list(progress.get("rows", []))
        acc["inference_ms"] = list(progress.get("inference_ms", []))
        acc["table_rows"] = list(progress.get("table_rows", []))
        if acc.get("table") is not None:
            for row in acc["table_rows"]:
                acc["table"].add_data(*row)

    try:
        # One process, one CARLA server per suite, all suites stepped
        # together. Keeps this controller to a single W&B run.
        if active_suites:
            _eval_parallel(
                cfg, bundle, suite_cfgs, active_suites,
                obs_configs, reward_configs, terminal_configs, global_step_ref,
            )
        else:
            log.info("Every selected suite is already finished; writing the summary only")
    finally:
        _wandb_finish(
            global_step_ref.get("wandb", {}), str(bundle["controller"]), cfg
        )
        if carla_manager is not None:
            carla_manager.stop_all()
    _clear_progress(cfg)


if __name__ == "__main__":
    main()
