"""SAFER's controllers on CAT's MetaDrive benchmark: MPPI over the offline-stage chunk world model, and its BC prior.

The world model is a safer/train_chunk_bc.py checkpoint with observation_representation "md_vector".
Loading mirrors the CARLA code (train_online_loop._load_chunk_online_models for the online loop,
eval_carla.load_chunk_controller for evaluation), and planning calls the CARLA functions unchanged
(train_online_loop._mppi_plan_actions, _effective_mppi_cfg, _chunk_policy_mean_logstd).

Planner and online-adaptation settings are those of the CARLA online stage, which config/eval_carla.yaml
also uses, except gamma: the world model's (0.99, the discount
of the expert critic that labels the values). The risk weight is always passed explicitly.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
PKG_DIR = REPO / "safer"
for _p in (str(REPO), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_online_loop as tol                                                    # noqa: E402
from chunk_world_model import (                                                    # noqa: E402
    ChunkWorldModel,
    OBSERVATION_REPRESENTATION_MD_VECTOR,
    REWARD_FACTOR_KIND_CAT,
    remap_legacy_value_target_keys,
)
from md_dataset import left_padded_context                                          # noqa: E402
from risk_head import MD_EVENTS, RiskHead                                           # noqa: E402

# the CARLA online run's settings
CARLA_ONLINE_SETTINGS = dict(
    horizon=16, context_length=16, seq_len=32, action_dim=2, batch_size=16,
    # MPPI
    mppi_k=128, mppi_iterations=2,
    mppi_num_elites=16,
    mppi_mixture_coef=0.05,
    mppi_temperature=0.25, mppi_momentum=0.0,
    mppi_init_acc_std=0.25,
    mppi_init_steer_std=0.08,
    mppi_min_acc_std=0.05, mppi_min_steer_std=0.02,
    mppi_base_acc_std=0.10,
    mppi_base_steer_std=0.04,
    mppi_smooth_penalty=0.05,
    compile_mppi=True, mppi_compile_mode="reduce-overhead",
    # online adaptation (scope ema_scorers: dynamics on the fast timescale, EMA reward/continuation scorers)
    online_update_scope="ema_scorers", online_utd=0.125, collect_burst_steps=256, min_collect_steps=1000,
    online_model_frac=0.5, recent_online_frac=0.5,
    world_lr=3e-5, world_weight_decay=1e-5, world_grad_clip=1.0,
    online_scorer_lr=1e-5, online_scorer_grad_clip=1.0, online_scorer_ema_tau=0.1,
    pretrained_value_scoring=True,
    latent_loss_weight=1.0, reward_loss_weight=1.0, cont_loss_weight=0.1, reward_factor_loss_weight=1.0,
    reward_consistency_loss_weight=1.0, state_loss_weight=1.0,
    use_loss_rms=True, loss_rms_decay=0.99, loss_rms_eps=1e-8,
    risk_online=True, risk_online_lr=1e-4, risk_online_pos_weight=20.0, risk_online_weight=1.0,
    risk_online_mono_weight=1.0, risk_online_ema_tau=0.1, risk_online_grad_clip=1.0,
    risk_mono_delta_min=0.1, risk_mono_delta_max=0.5,
    save_every_cycles=100, log_every=200, seed=2021,
)
# Where MetaDrive departs from CARLA_ONLINE_SETTINGS because a CARLA choice does not transfer. Every MPPI step
# starts from the BC prior's current chunk: the prior, distilled from CAT's TD3 expert,
# drives at the action bounds (throttle above 0.9 in 85% of the steps, |steering| above 0.8 in 18%), and carrying the
# shifted previous plan while averaging clipped samples pulled the executed actions towards the middle (half the
# steering in sharp turns, 0.54 throttle). The online loop's --risk_online_mono_weight 0 is the other departure.
MD_SETTINGS = dict(mppi_warm_start=False)


def planner_args(**overrides) -> "tol.argparse.Namespace":
    """train_online_loop's argument namespace with CARLA_ONLINE_SETTINGS and ``overrides`` applied.

    The shared CARLA functions read their settings from this namespace; an unknown name is an error, so a typo
    cannot silently leave a default in place.
    """
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        args = tol.parse_args()
    finally:
        sys.argv = argv
    for key, value in {**CARLA_ONLINE_SETTINGS, **MD_SETTINGS, **overrides}.items():
        if not hasattr(args, key):
            raise KeyError(f"train_online_loop has no argument {key!r}")
        setattr(args, key, value)
    return args


def load_world_model(ckpt_path: str | Path, device: torch.device) -> tuple[ChunkWorldModel, dict]:
    """The offline-stage chunk world model of a train_chunk_bc.py checkpoint (md_vector), frozen, in eval mode."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["model_config"])
    if cfg.get("observation_representation") != OBSERVATION_REPRESENTATION_MD_VECTOR:
        raise RuntimeError(f"{ckpt_path} is not a MetaDrive (md_vector) world model: "
                           f"{cfg.get('observation_representation')!r}")
    if cfg.get("reward_factor_kind") != REWARD_FACTOR_KIND_CAT or not bool(cfg.get("use_agent_heads", True)):
        raise RuntimeError(f"{ckpt_path}: expected CAT reward factors and agent heads")
    model = ChunkWorldModel(
        d_model=int(cfg["d_model"]), d_spatial=int(cfg["d_spatial"]), n_spatial=int(cfg["n_spatial"]),
        horizon=int(cfg["horizon"]), action_dim=int(cfg["action_dim"]), model_action_dim=int(cfg["model_action_dim"]),
        n_register=int(cfg["n_register"]), n_agent=int(cfg["n_agent"]), n_heads=int(cfg["n_heads"]),
        depth=int(cfg["depth"]), policy_depth=int(cfg["policy_depth"]), dropout=0.0,
        mlp_ratio=float(cfg["mlp_ratio"]), time_every=int(cfg["time_every"]), space_mode=str(cfg["space_mode"]),
        n_tasks=int(cfg["n_tasks"]), reward_num_bins=int(cfg["num_reward_bins"]),
        reward_log_low=float(cfg["reward_log_low"]), reward_log_high=float(cfg["reward_log_high"]),
        value_num_bins=int(cfg["num_value_bins"]), value_log_low=float(cfg["value_log_low"]),
        value_log_high=float(cfg["value_log_high"]), policy_log_std_init=float(cfg["policy_log_std_init"]),
        use_states=bool(cfg["use_states"]), state_dim=int(cfg["state_dim"]), use_agent_heads=True,
        scorer_arch=str(cfg["scorer_arch"]), dynamics_arch=str(cfg["dynamics_arch"]),
        latent_codec_arch=str(cfg["latent_codec_arch"]), observation_representation=OBSERVATION_REPRESENTATION_MD_VECTOR,
        value_num_heads=int(cfg["value_num_heads"]), scene_factor_dim=int(cfg.get("scene_factor_dim", 0)),
        reward_factor_kind=REWARD_FACTOR_KIND_CAT, md_obs_dim=int(cfg.get("md_obs_dim", 101)),
    ).to(device)
    model.load_state_dict(ckpt["chunk_world_model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, ckpt


def build_planner(
    wm_ckpt: str | Path,
    device: torch.device,
    *,
    risk_weight: float,
    online_ckpt: Optional[str | Path] = None,
    risk_online: bool = False,
    risk_event_weights: Optional[Sequence[float]] = None,
) -> dict:
    """The planner dict (``mdl``) that train_online_loop's MPPI functions take.

    Scoring uses EMA copies of the reward / continuation scorers and of the value ensemble (frozen), as the CARLA
    online loop with --online_update_scope ema_scorers --pretrained_value_scoring; at the start they equal the
    offline-stage heads, which is what eval_carla scores with when no online checkpoint is given. The risk head is
    the planner's copy; with ``risk_online`` a live copy is added for online fine-tuning. ``online_ckpt``
    (an online_loop.py checkpoint) overlays the adapted world model, scorer targets, value target and risk head,
    as eval_carla does. ``risk_event_weights`` replaces the penalty's weights per risk event (MD_EVENTS order:
    vehicle contact, object contact, out of road; the checkpoints carry 1, 0, 0).
    """
    model, ckpt = load_world_model(wm_ckpt, device)
    cfg = dict(ckpt["model_config"])
    if int(cfg["action_dim"]) != 2 or int(cfg["model_action_dim"]) != 2:
        raise RuntimeError(f"{wm_ckpt}: MetaDrive models take 2-dim actions, got action_dim={cfg['action_dim']} "
                           f"model_action_dim={cfg['model_action_dim']}")
    # the immutable BC prior is captured before adapted weights are overlaid (eval_carla)
    bc_policy_prior = tol._copy_frozen_chunk_policy(model, device)
    target_scorers = nn.ModuleDict({
        "reward_head": copy.deepcopy(model.reward_head),
        "reward_scorer": copy.deepcopy(model.reward_scorer),
        "reward_factor_head": copy.deepcopy(model.reward_factor_head),
        "continuation_head": copy.deepcopy(model.continuation_head),
    }).to(device)
    target_value_head = copy.deepcopy(model.value_heads).to(device)
    value_score_weight = 1.0
    if "risk_head" not in ckpt:
        raise RuntimeError(f"{wm_ckpt} has no risk head (train with --risk_head)")
    head_cfg = dict(ckpt["risk_head_config"])
    if tuple(head_cfg.get("events", ())) != MD_EVENTS:
        raise RuntimeError(f"{wm_ckpt}: risk-head events {head_cfg.get('events')} are not {MD_EVENTS}")
    risk_head = RiskHead.from_config(head_cfg).to(device)
    risk_head.load_state_dict(ckpt["risk_head"], strict=True)
    online_cycle = None
    if online_ckpt is not None:
        ock = torch.load(str(online_ckpt), map_location="cpu", weights_only=False)
        if str(ock.get("online_update_scope")) != "ema_scorers" or not bool(ock.get("pretrained_value_scoring")):
            raise RuntimeError(f"{online_ckpt}: expected an ema_scorers / pretrained_value_scoring online checkpoint")
        model.load_state_dict(ock["chunk_world_model"], strict=True)
        target_scorers.load_state_dict(ock["target_scorers"], strict=True)
        target_value_head.load_state_dict(remap_legacy_value_target_keys(ock["target_value_head"]), strict=True)
        value_score_weight = float(ock.get("value_score_weight", 1.0))
        risk_head.load_state_dict(ock["risk_head"], strict=True)
        online_cycle = int(ock.get("cycle", 0))
    for module in (model, target_scorers, target_value_head, risk_head, bc_policy_prior):
        module.eval()
        for p in module.parameters():
            p.requires_grad = False
    if risk_event_weights is not None:
        # the penalty's weight per risk event, in MD_EVENTS order; the checkpoints carry (1, 0, 0), vehicle contact
        w = torch.tensor([float(x) for x in risk_event_weights], dtype=torch.float32)
        if w.numel() != risk_head.n_events:
            raise ValueError(f"risk_event_weights needs {risk_head.n_events} values {MD_EVENTS}, got {w.tolist()}")
        risk_head.event_weights.copy_(w.to(risk_head.event_weights.device))
    risk_head_live = None
    if risk_online:
        risk_head_live = copy.deepcopy(risk_head).train()
        for p in risk_head_live.parameters():
            p.requires_grad = True
    return dict(
        chunk_world_model=model,
        observation_representation=OBSERVATION_REPRESENTATION_MD_VECTOR,
        policy_action_type="continuous", policy_backend="chunk",
        policy_log_std_min=float(cfg["policy_log_std_min"]), policy_log_std_max=float(cfg["policy_log_std_max"]),
        target_scorers=target_scorers, target_value_head=target_value_head, value_score_weight=value_score_weight,
        bc_policy_prior=bc_policy_prior,
        action_dim=int(cfg["action_dim"]), model_action_dim=int(cfg["model_action_dim"]),
        n_spatial=int(cfg["n_spatial"]), d_spatial=int(cfg["d_spatial"]),
        use_states=False, state_dim=int(cfg["state_dim"]),
        risk_head=risk_head, risk_head_live=risk_head_live, risk_weight=float(risk_weight),
        model_config=cfg, wm_ckpt=str(wm_ckpt), online_ckpt=None if online_ckpt is None else str(online_ckpt),
        risk_event_weights=[float(x) for x in risk_head.event_weights.tolist()],
        online_cycle=online_cycle, gamma=float(cfg["gamma"]), context_length=int(cfg["context_length"]),
        horizon=int(cfg["horizon"]),
    )


def new_slot() -> dict:
    """Per-episode planner state: observation latents, executed actions, MPPI warm start (train_online_loop keys)."""
    return {"z_hist": [], "a_hist": []}


@torch.inference_mode()
def act(
    mdl: dict,
    args,
    mppi_cfg: dict,
    obs: np.ndarray,
    slots: list[dict],
    device: torch.device,
    controller: str = "mppi",
) -> tuple[np.ndarray, dict]:
    """One control step for a batch of episodes.

    obs    (B, 101) current observations, one per slot
    slots  per-episode states from new_slot(), updated in place
    returns actions (B, 2) in SAFER's order (throttle/brake, steering) and the planner's metrics

    The context is the episode so far, padded at its start as in training (md_dataset.left_padded_context, the
    rule of train_online_loop._policy_step_from_frame_uint8).
    """
    model = mdl["chunk_world_model"]
    ctx, H, A = int(args.context_length), int(args.horizon), int(args.action_dim)
    B = len(slots)
    z = model.encode_md_observations(torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)[:, None])
    z_ctx, a_ctx = [], []
    for i, st in enumerate(slots):
        st["z_hist"].append(z[i:i + 1])
        del st["z_hist"][:-ctx]
        zc, ac = left_padded_context(st["z_hist"], st["a_hist"], ctx, int(mdl["model_action_dim"]))
        z_ctx.append(zc)
        a_ctx.append(ac)
    z_ctx = torch.cat(z_ctx).float()
    a_ctx = torch.cat(a_ctx).float()
    task_ids = torch.zeros(B, dtype=torch.long, device=device)
    if controller == "mppi":
        actions, metrics = tol._mppi_plan_actions(
            mdl=mdl, z_ctx=z_ctx, ctx_act=a_ctx, task_ids_ctx=task_ids, state_ctx=None, args=args,
            mppi_cfg=mppi_cfg, device=device, states=slots,
        )
    elif controller == "bc_prior":
        mean_pre, _ = tol._chunk_policy_mean_logstd(
            model, z_ctx, a_ctx, task_ids, action_dim=A, horizon=H,
            log_std_min=float(mdl["policy_log_std_min"]), log_std_max=float(mdl["policy_log_std_max"]),
            policy_modules=mdl["bc_policy_prior"],
        )
        actions, metrics = torch.tanh(mean_pre[:, 0, :A]), {}
    else:
        raise ValueError(f"controller must be 'mppi' or 'bc_prior', got {controller!r}")
    actions = actions.float().clamp(-1.0, 1.0)
    for i, st in enumerate(slots):
        st["a_hist"].append(actions[i].detach().clone())
        del st["a_hist"][:-ctx]
    return actions.cpu().numpy().astype(np.float32), metrics
