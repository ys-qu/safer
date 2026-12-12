#!/usr/bin/env python3
"""TD3 on CAT's MetaDrive benchmark: the expert and the intermediate policies used for SAFER's data.

The training loop, environment configs, hyper-parameters, adversary schedule and evaluation are those of CAT's
cat/cat_RLtrain.py (Zhang et al., CoRL 2023; repository commit dcd9152), unchanged. Added, without changing what
is trained or how it is evaluated:

  1. Checkpoints. Actor and critic (with optimizer states, TD3.save) are saved at every evaluation as
     ckpt/step_<total steps>_*. The first evaluated checkpoint at or after each milestone is copied to
     policy_bank/policy_<milestone>_*, and the last evaluated checkpoint to expert/expert_* when training ends.
     index.json lists every evaluation with its checkpoint and metrics. CAT's --save_model / --load_model
     (one file overwritten at every evaluation) are replaced by this.
  2. Logging. W&B receives CAT's four evaluation metrics, success / out-of-road / episode reward read from the
     same evaluation episodes, and per-episode training statistics. CAT's CSV logger is kept (same columns as
     cat/testlogs/*/logger.csv).
  3. Paths. CAT's modules are imported from cat/ and the working directory is cat/ (advgen loads
     ./advgen/pretrained/densetnt.bin); outputs go to the repository's runs/md/. CAT's eval_policy reaches the
     engine through the global training env (env.engine); here eval_env.engine is used, the same object
     (BaseEnv.engine returns MetaDrive's single global engine).

CAT's command `python cat_RLtrain.py --mode cat --seed 0` corresponds to

    conda activate safer_md
    python -u -m mixed_quality_md.train_td3 --mode cat --seed 0

Note that --seed comes from advgen's argument parser, whose default is 42; CAT's README and reference logs use 0.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
CAT = REPO / "cat"
sys.path.insert(0, str(CAT))
os.chdir(CAT)

from metadrive.envs.real_data_envs.waymo_env import WaymoEnv  # noqa: E402
from advgen.adv_generator import AdvGenerator  # noqa: E402
from saferl_algo import TD3, utils  # noqa: E402
from saferl_plotter.logger import SafeLogger  # noqa: E402

DEFAULT_MILESTONES = "25000,50000,100000,150000,200000,300000,500000,750000"
CKPT_PARTS = ("actor", "critic", "actor_optimizer", "critic_optimizer")   # files written by TD3.save
CAT_FIELDS = ["route_completion_normal", "crash_rate_normal", "route_completion_adv", "crash_rate_adv"]


# Runs policy for X episodes and returns average reward
# A fixed seed is used for the eval environment
def eval_policy(policy, eval_env, adv_generator, eval_episodes=100):
    """CAT's eval_policy (cat_RLtrain.py:15-57): every test scenario in logged traffic, then again with CAT's
    opponent generated against that drive. Route completion and crash rate are computed exactly as in CAT;
    success, out-of-road and episode reward are read from the same episodes (addition)."""
    metrics = {}

    _rewards = [0.] * eval_episodes
    _costs = [0.] * eval_episodes
    _extra = {"success_rate": [0.] * eval_episodes, "out_of_road_rate": [0.] * eval_episodes,
              "episode_reward": [0.] * eval_episodes}

    for ep_num in range(eval_episodes):
        state, done = eval_env.reset(), False
        adv_generator.before_episode(eval_env)
        while not done:
            adv_generator.log_AV_history()
            action = policy.select_action(np.array(state))
            state, reward, done, info = eval_env.step(action)

        _rewards[ep_num] = info['route_completion']
        _costs[ep_num] = float(eval_env.vehicle.crash_vehicle)
        _extra["success_rate"][ep_num] = float(info['arrive_dest'])
        _extra["out_of_road_rate"][ep_num] = float(info['out_of_road'])
        _extra["episode_reward"][ep_num] = float(info['episode_reward'])
        adv_generator.after_episode(update_AV_traj=True, mode='eval')

    avg_reward_normal = sum(_rewards) / eval_episodes
    avg_cost_normal = sum(_costs) / eval_episodes
    metrics.update({f"{k}_normal": sum(v) / eval_episodes for k, v in _extra.items()})

    _rewards = [0.] * eval_episodes
    _costs = [0.] * eval_episodes
    _extra = {"success_rate": [0.] * eval_episodes, "out_of_road_rate": [0.] * eval_episodes,
              "episode_reward": [0.] * eval_episodes}

    for ep_num in range(eval_episodes):
        state, done = eval_env.reset(), False
        adv_generator.before_episode(eval_env)
        adv_generator.generate(mode='eval')
        eval_env.engine.traffic_manager.set_adv_info(adv_generator.adv_agent, adv_generator.adv_traj)
        while not done:
            action = policy.select_action(np.array(state))
            state, reward, done, info = eval_env.step(action)

        _rewards[ep_num] = info['route_completion']
        _costs[ep_num] = float(eval_env.vehicle.crash_vehicle)
        _extra["success_rate"][ep_num] = float(info['arrive_dest'])
        _extra["out_of_road_rate"][ep_num] = float(info['out_of_road'])
        _extra["episode_reward"][ep_num] = float(info['episode_reward'])

    avg_reward_adv = sum(_rewards) / eval_episodes
    avg_cost_adv = sum(_costs) / eval_episodes
    metrics.update({f"{k}_adv": sum(v) / eval_episodes for k, v in _extra.items()})

    print("---------------------------------------")
    print(f"Evaluation over {eval_episodes} episodes: Reward_normal {avg_reward_normal:.3f} Cost_normal {avg_cost_normal: .3f} Reward_adv {avg_reward_adv:.3f} Cost_adv {avg_cost_adv: .3f}")
    print("---------------------------------------")
    metrics.update(route_completion_normal=avg_reward_normal, crash_rate_normal=avg_cost_normal,
                   route_completion_adv=avg_reward_adv, crash_rate_adv=avg_cost_adv)
    return {k: float(v) for k, v in metrics.items()}   # info values are numpy scalars (float32 under numpy 2)


def copy_checkpoint(src_prefix: Path, dst_prefix: Path) -> None:
    dst_prefix.parent.mkdir(parents=True, exist_ok=True)
    for part in CKPT_PARTS:
        shutil.copy2(f"{src_prefix}_{part}", f"{dst_prefix}_{part}")


def main() -> None:
    parser = argparse.ArgumentParser()

    # CAT's arguments, names and defaults as in cat_RLtrain.py
    parser.add_argument("--env", default="MDWaymo")
    parser.add_argument("--start_timesteps", default=10000, type=int)  # Time steps initial random policy is used
    parser.add_argument("--eval_freq", default=25000, type=int)        # How often (time steps) we evaluate
    parser.add_argument("--max_timesteps", default=1e6, type=int)      # Max time steps to run environment
    parser.add_argument("--expl_noise", default=0.1, type=float)       # Std of Gaussian exploration noise
    parser.add_argument("--batch_size", default=256, type=int)         # Batch size for both actor and critic
    parser.add_argument("--discount", default=0.99, type=float)        # Discount factor
    parser.add_argument("--tau", default=0.005, type=float)            # Target network update rate
    parser.add_argument("--policy_noise", default=0.2, type=float)     # Noise added to target policy during critic update
    parser.add_argument("--noise_clip", default=0.5, type=float)       # Range to clip target policy noise
    parser.add_argument("--policy_freq", default=2, type=int)          # Frequency of delayed policy updates
    parser.add_argument('--OV_traj_num', type=int, default=32)         # number of opponent vehicle candidates
    parser.add_argument('--AV_traj_num', type=int, default=5)          # lens of ego traj deque
    parser.add_argument('--min_prob', type=float, default=0.1)         # The min probability of using raw data in ADV mode
    parser.add_argument('--mode', choices=['replay', 'cat'], help='Choose a mode (replay, cat)', default='cat')

    # additions
    parser.add_argument("--out_dir", default=None,
                        help="run directory (default: <repo>/runs/md/td3_seed<seed>, td3_replay_seed<seed> for --mode replay)")
    parser.add_argument("--milestones", default=DEFAULT_MILESTONES,
                        help="comma-separated step counts; the first evaluated checkpoint at or after each is "
                             "copied to policy_bank/")
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb_project", default="safer-metadrive")
    parser.add_argument("--wandb_run_name", default=None, help="default: td3_<mode>_seed<seed>")

    adv_generator = AdvGenerator(parser)   # adds advgen's arguments (including --seed) and loads DenseTNT
    args = parser.parse_args()

    run_name = args.wandb_run_name or f"td3_{args.mode}_seed{args.seed}"
    default_name = f"td3_seed{args.seed}" if args.mode == "cat" else f"td3_{args.mode}_seed{args.seed}"
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else REPO / "runs" / "md" / default_name
    out_dir = (REPO / out_dir).resolve() if not out_dir.is_absolute() else out_dir
    ckpt_dir, bank_dir, expert_dir = out_dir / "ckpt", out_dir / "policy_bank", out_dir / "expert"
    if ckpt_dir.exists() and any(ckpt_dir.iterdir()):
        raise FileExistsError(f"{ckpt_dir} already holds checkpoints; choose another --out_dir")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    milestones = sorted({int(m) for m in args.milestones.split(",") if m.strip()})
    hparams = {k: getattr(args, k) for k in (
        "env", "start_timesteps", "eval_freq", "max_timesteps", "expl_noise", "batch_size", "discount", "tau",
        "policy_noise", "noise_clip", "policy_freq", "OV_traj_num", "AV_traj_num", "min_prob", "mode", "seed")}
    hparams["max_timesteps"] = int(hparams["max_timesteps"])
    hparams["milestones"] = milestones
    (out_dir / "args.json").write_text(json.dumps(dict(hparams, run_name=run_name), indent=2))

    logger = SafeLogger(log_dir=os.path.relpath(out_dir, CAT), exp_name=args.mode, env_name=args.env,
                        seed=args.seed, fieldnames=CAT_FIELDS)
    wandb_run = None
    if args.wandb:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, name=run_name, config=hparams, dir=str(out_dir))

    config_train = dict(
        data_directory=os.path.join(CAT, "raw_scenes_500"),
        start_scenario_index=0,
        num_scenarios=400,
        sequential_seed=False,
        force_reuse_object_name=True,
        horizon=50,
        no_light=True,
        no_static_vehicles=True,
        reactive_traffic=False,
        vehicle_config=dict(
            lidar=dict(num_lasers=30, distance=50, num_others=3),
            side_detector=dict(num_lasers=30),
            lane_line_detector=dict(num_lasers=12)),
    )

    config_test = dict(
        data_directory=os.path.join(CAT, "raw_scenes_500"),
        start_scenario_index=400,
        num_scenarios=100,
        crash_vehicle_done=True,
        sequential_seed=True,
        force_reuse_object_name=True,
        horizon=50,
        no_light=True,
        no_static_vehicles=True,
        reactive_traffic=False,
        vehicle_config=dict(
            lidar=dict(num_lasers=30, distance=50, num_others=3),
            side_detector=dict(num_lasers=30),
            lane_line_detector=dict(num_lasers=12)),
    )

    # Set seeds
    env = WaymoEnv(config=config_train)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    kwargs = {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "max_action": max_action,
        "discount": args.discount,
        "tau": args.tau,
    }

    kwargs["policy_noise"] = args.policy_noise * max_action
    kwargs["noise_clip"] = args.noise_clip * max_action
    kwargs["policy_freq"] = args.policy_freq
    policy = TD3.TD3(**kwargs)

    replay_buffer = utils.ReplayBuffer(state_dim, action_dim)

    state, done = env.reset(), False
    adv_generator.before_episode(env)
    episode_reward = 0
    episode_cost = 0
    episode_timesteps = 0
    episode_num = 0

    last_eval_step = 0

    episode_contact, episode_adv = False, False      # addition: logging only
    index = {"run_name": run_name, "args": hparams, "evaluations": [], "policy_bank": {}, "expert": None}

    for t in range(int(args.max_timesteps)):

        episode_timesteps += 1

        adv_generator.log_AV_history()

        # Select action randomly or according to policy
        if t < args.start_timesteps:
            action = env.action_space.sample()
        else:
            action = (
                policy.select_action(np.array(state))
                + np.random.normal(0, max_action * args.expl_noise, size=action_dim)
            ).clip(-max_action, max_action)

        # Perform action
        next_state, reward, done, info = env.step(action)
        done_bool = float(done)
        episode_contact = episode_contact or bool(env.vehicle.crash_vehicle)

        # Store data in replay buffer
        replay_buffer.add(state, action, next_state, reward, done_bool)

        state = next_state
        episode_reward += reward
        episode_cost += info['cost']

        # Train agent after collecting sufficient data
        if t >= args.start_timesteps:
            policy.train(replay_buffer, args.batch_size)

        if done:
            adv_generator.after_episode(update_AV_traj=args.mode == 'cat')

            print('#' * 20)
            print(f"Total T: {t + 1} Episode Num: {episode_num + 1} Episode T: {episode_timesteps} Reward: {episode_reward:.3f} Cost: {episode_cost:.3f}")
            print(f"arrive destination: {info['arrive_dest']} , route_completion: {info['route_completion']}, out of road:{info['out_of_road']}  ")
            if wandb_run is not None:
                wandb_run.log({
                    "train/episode_reward": episode_reward, "train/episode_cost": episode_cost,
                    "train/episode_length": episode_timesteps, "train/route_completion": info['route_completion'],
                    "train/arrive_dest": float(info['arrive_dest']), "train/out_of_road": float(info['out_of_road']),
                    "train/vehicle_contact": float(episode_contact), "train/adversarial": float(episode_adv),
                    "train/episode": episode_num + 1,
                }, step=t + 1)

            # Evaluate episode
            if t - last_eval_step > args.eval_freq:
                last_eval_step = t
                env.close()
                eval_env = WaymoEnv(config=config_test)
                metrics = eval_policy(policy, eval_env, adv_generator)
                eval_env.close()
                logger.update([metrics[k] for k in CAT_FIELDS], total_steps=t + 1)

                env = WaymoEnv(config=config_train)

                # addition: checkpoint, milestone copies, index, W&B
                prefix = ckpt_dir / f"step_{t + 1:07d}"
                policy.save(str(prefix))
                record = dict(step=t + 1, ckpt=str(prefix.relative_to(out_dir)), **metrics)
                index["evaluations"].append(record)
                for m in milestones:
                    if str(m) not in index["policy_bank"] and m <= t + 1:
                        copy_checkpoint(prefix, bank_dir / f"policy_{m:09d}")
                        index["policy_bank"][str(m)] = dict(record, bank=f"policy_bank/policy_{m:09d}")
                (out_dir / "index.json").write_text(json.dumps(index, indent=2))
                if wandb_run is not None:
                    wandb_run.log({f"eval/{k}": v for k, v in metrics.items()}, step=t + 1)

            # Reset environment
            state, done = env.reset(), False
            adv_generator.before_episode(env)

            episode_adv = False
            if args.mode == 'cat' and np.random.random() > max(1 - (2 * t / args.max_timesteps) * (1 - args.min_prob), args.min_prob):
                print('ADVGEN')
                adv_generator.generate()
                episode_adv = True
            else:
                print('NORMAL')

            env.engine.traffic_manager.set_adv_info(adv_generator.adv_agent, adv_generator.adv_traj)
            episode_reward = 0
            episode_cost = 0
            episode_timesteps = 0
            episode_num += 1
            episode_contact = False

    env.close()

    # addition: the expert is the last evaluated checkpoint
    if index["evaluations"]:
        last = index["evaluations"][-1]
        copy_checkpoint(out_dir / last["ckpt"], expert_dir / "expert")
        index["expert"] = dict(last, expert="expert/expert")
        (out_dir / "index.json").write_text(json.dumps(index, indent=2))
        print(f"expert: checkpoint of the evaluation at {last['step']} steps -> {expert_dir}")
    missing = [m for m in milestones if str(m) not in index["policy_bank"]]
    if missing:
        print(f"no evaluation at or after milestones {missing}; they are not in {bank_dir}")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
