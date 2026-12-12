#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import functools
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .agents.rl_birdview.ppo import PPO
from .agents.rl_birdview.ppo_policy import PpoPolicy
from .agents.rl_birdview.wrapper import RlBirdviewWrapper
from .carla_runtime import CarlaProcessManager, force_close_subproc_vec_env
from .env_factory import load_suite_yaml


ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _training_observations() -> dict:
    return {
        "hero": {
            "birdview": {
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
            "speed": {"module": "actor_state.speed"},
            "control": {"module": "actor_state.control"},
            "velocity": {"module": "actor_state.velocity"},
        }
    }


def _training_env_kwargs(env_config: dict) -> dict:
    kwargs = copy.deepcopy(env_config.get("env_configs", {}))
    # The original ROACH LB run supplies this through Hydra even though
    # config/train_envs/endless_lb.yaml omits it. Our standalone launcher must
    # pass the required EndlessEnv argument explicitly.
    kwargs.setdefault("weather_group", "train")
    return kwargs


def _make_training_env(env_config, port, seed):
    import gym
    import carla_gym  # noqa: F401

    base = gym.make(
        env_config["env_id"],
        obs_configs=_training_observations(),
        reward_configs={
            "hero": {"entry_point": "reward.valeo_action:ValeoAction", "kwargs": {}}
        },
        terminal_configs={
            "hero": {
                "entry_point": "terminal.valeo_no_det_px:ValeoNoDetPx",
                "kwargs": {},
            }
        },
        host="localhost",
        port=int(port),
        seed=int(seed),
        no_rendering=True,
        **_training_env_kwargs(env_config),
    )
    return RlBirdviewWrapper(base, input_states=("control", "vel_xy"), acc_as_action=True)


def _atomic_save(model: PPO, path: Path, *, full: bool) -> None:
    model.save(path, full=full)


def _load_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"training config must be a mapping: {path}")
    return config


def train(args: argparse.Namespace) -> None:
    config_path = _resolve(args.config)
    config = _load_config(config_path)
    train_suites = load_suite_yaml(_resolve(config["train_envs_yaml"]))
    if len(train_suites) != 4:
        raise ValueError(f"LB PPO expects four training towns, got {len(train_suites)}")
    output_dir = _resolve(args.output_dir or config["output_dir"])
    checkpoint_dir = output_dir / "checkpoints"
    snapshot_dir = output_dir / "policy_bank"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    seed = int(args.seed if args.seed is not None else config.get("seed", 2021))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ports = [int(args.base_port) + i * int(args.port_stride) for i in range(4)]
    manager = CarlaProcessManager(
        carla_sh_path=args.carla_sh_path,
        log_dir=output_dir / ".carla_logs",
        fps=int(args.carla_fps),
        quality=args.carla_quality,
        nullrhi=bool(args.carla_nullrhi),
        cuda_device=int(args.carla_cuda_device),
        extra_args=args.carla_extra_args,
    )
    if args.kill_running:
        manager.kill_stale_servers()

    vec_env = None
    run = None
    try:
        manager.wait_ports_free(ports, timeout=float(args.port_release_timeout))
        for port in ports:
            manager.start(port)
        manager.wait_ready(ports, timeout=float(args.ready_timeout))
        from stable_baselines3.common.vec_env import SubprocVecEnv

        makers = [
            functools.partial(
                _make_training_env,
                copy.deepcopy(train_suites[index]),
                ports[index],
                seed,
            )
            for index in range(4)
        ]
        vec_env = SubprocVecEnv(makers, start_method=args.vec_start_method)
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        resume_path = Path(args.resume).expanduser().resolve() if args.resume else checkpoint_dir / "latest.pt"
        resume_payload = None
        if resume_path.is_file():
            print(f"[roach_ppo] Resuming {resume_path}", flush=True)
            resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
            policy = PpoPolicy(**resume_payload["policy_init_kwargs"])
            policy.load_state_dict(resume_payload["policy_state_dict"], strict=True)
        else:
            existing_snapshots = sorted(snapshot_dir.glob("policy_*.pt"))
            if existing_snapshots:
                raise RuntimeError(
                    f"found {len(existing_snapshots)} policy-bank snapshots in "
                    f"{snapshot_dir}, but no resumable checkpoint at {resume_path}; "
                    "restore checkpoints/latest.pt or choose a fresh --output_dir"
                )
            print("[roach_ppo] Starting a fresh ROACH Beta PPO policy", flush=True)
            policy = PpoPolicy(
                vec_env.observation_space,
                vec_env.action_space,
                policy_head_arch=[256, 256],
                value_head_arch=[256, 256],
                features_extractor_entry_point=(
                    "mixed_quality_roach.agents.rl_birdview.torch_layers:XtMaCNN"
                ),
                features_extractor_kwargs={"states_neurons": [256, 256]},
                distribution_entry_point=(
                    "mixed_quality_roach.agents.rl_birdview.distributions:BetaDistribution"
                ),
                distribution_kwargs={"dist_init": None},
            )
        policy.device = str(device)
        policy.to(device)
        ppo_cfg = dict(config.get("ppo", {}))
        model = PPO(policy, vec_env, **ppo_cfg)
        if resume_payload is not None:
            model.load_training_state(resume_payload)
        model.initialize(seed)

        if args.wandb:
            import wandb

            run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                config={**config, "config_path": str(config_path)},
                id=args.wandb_resume_id or None,
                resume="must" if args.wandb_resume_id else None,
            )

        total_steps = int(args.total_steps or config.get("total_steps", 40_000_000))
        save_every = int(config.get("save_every_steps", 500_000))
        milestones = sorted({int(value) for value in config.get("policy_milestones", [])})
        if any(step <= 0 or step > total_steps for step in milestones):
            raise ValueError(
                f"policy milestones must be within (0,{total_steps}], got {milestones}"
            )
        saved = {
            int(path.stem.split("_")[-1])
            for path in snapshot_dir.glob("policy_*.pt")
            if path.stem.split("_")[-1].isdigit()
        }
        missed = [
            step
            for step in milestones
            if step < model.num_timesteps and step not in saved
        ]
        if missed:
            raise RuntimeError(
                "cannot reconstruct missed intermediate policies after resume: "
                f"{missed}; restore those snapshots or restart in a fresh output directory"
            )
        last_full_bucket = model.num_timesteps // save_every
        print(
            f"[roach_ppo] steps={model.num_timesteps:,}/{total_steps:,} "
            f"rollout={model.n_steps_total:,} device={device}",
            flush=True,
        )
        while model.num_timesteps < total_steps:
            previous_steps = model.num_timesteps
            started = time.perf_counter()
            rollout_metrics = model.collect_rollout()
            train_metrics = model.train()
            elapsed = time.perf_counter() - started
            metrics = {
                **rollout_metrics,
                **train_metrics,
                "time/update_seconds": elapsed,
                "time/env_steps_per_second": model.n_steps_total / max(elapsed, 1e-6),
            }
            for milestone in milestones:
                if (
                    milestone not in saved
                    and previous_steps < milestone <= model.num_timesteps
                ):
                    _atomic_save(
                        model,
                        snapshot_dir / f"policy_{milestone:09d}.pt",
                        full=False,
                    )
                    saved.add(milestone)
            bucket = model.num_timesteps // save_every
            if bucket > last_full_bucket or model.num_timesteps >= total_steps:
                step_path = checkpoint_dir / f"resume_{model.num_timesteps:09d}.pt"
                _atomic_save(model, step_path, full=True)
                _atomic_save(model, checkpoint_dir / "latest.pt", full=True)
                last_full_bucket = bucket
            if run is not None:
                run.log(metrics, step=model.num_timesteps)
            print(
                f"[roach_ppo] step={model.num_timesteps:,} update={model.update_index} "
                f"loss={train_metrics['train/loss']:.4f} "
                f"kl={train_metrics['train/last_epoch_kl']:.5f} "
                f"fps={metrics['time/env_steps_per_second']:.1f}",
                flush=True,
            )
    finally:
        if run is not None:
            run.finish()
        force_close_subproc_vec_env(vec_env)
        manager.stop_all()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="mixed_quality_roach/configs/train_ppo_lb.yaml")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument("--total_steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--carla_sh_path",
                        default=os.environ.get("CARLA_SH", str(Path.home() / "CARLA_0.9.15" / "CarlaUE4.sh")))
    parser.add_argument("--base_port", type=int, default=2050)
    parser.add_argument("--port_stride", type=int, default=5)
    parser.add_argument("--carla_fps", type=int, default=10)
    parser.add_argument("--carla_quality", default="Epic")
    parser.add_argument("--carla_nullrhi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--carla_cuda_device", type=int, default=0)
    parser.add_argument("--carla_extra_args", default="")
    parser.add_argument("--kill_running", action=argparse.BooleanOptionalAction, default=False,
                        help="stop every CARLA server of this user first (global: other runs' servers too)")
    parser.add_argument("--ready_timeout", type=float, default=240.0)
    parser.add_argument("--port_release_timeout", type=float, default=90.0)
    parser.add_argument("--vec_start_method", default=None)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb_project", default="safer")
    parser.add_argument("--wandb_run_name", default="ppo-bank")
    parser.add_argument("--wandb_resume_id", default="")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
