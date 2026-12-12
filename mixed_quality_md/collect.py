#!/usr/bin/env python3
"""Mixed-quality data on CAT's MetaDrive benchmark for SAFER.

Drivers are the intermediate TD3 policies (the bank) and the expert of a mixed_quality_md/train_td3.py run. For every
selected training scenario and every pass, the collector runs

  bank      each bank policy with SAFER's noise process, in a triplet: an episode in logged traffic; an episode in
            which CAT's generator (evaluation mode, as in CAT's eval_policy) puts the scenario's opponent on the
            DenseTNT future most likely to hit the trajectory just driven; and the expert without noise facing that
            same opponent trajectory (role "expert_vs_attack");
  expert    the expert without noise, in a pair: logged traffic, then the opponent generated against its own drive;
  targeted  the expert with SAFER's noise process and hazard-brake events, in a pair as above.

Why: CAT's logged traffic is replayed and the expert is deterministic, so repeated noise-free expert drives of a
scenario differ only in detail (measured on 20 scenarios x 4 repeats: the same outcome in 53 of 60 repeats) and
face the same generated attack; the expert's diversity comes from the attacks generated against the bank's drives,
which also gives pairs of responses to one attack. The noise follows the CARLA data: none on the expert (roach_lb),
CARLA's settings on the bank (roach_lb_intermediate) and on the targeted expert data with events
(roach_lb_targeted_a/b). Hold events do not apply: CAT's benchmark has no traffic lights (no_light=True).

Targeted events: hazard brakes (mixed_quality_roach/perturbation.EventConfig), the mirror of CARLA's late brakes.
CARLA's late brake holds the throttle while the expert brakes for a hazard; CAT's TD3 expert does not brake for
hazards (with a participant on its route within 20 m and time to collision <= 2 s its throttle median is 1.0 at
every checkpoint tested from 100k to 551k steps, braking in 1-4% of those steps), so that event never fires here and
the data would lack braking near hazards. Instead: while a traffic participant on the ego's route within 20 m closes
in with time to collision <= 3 s, the ego drives at 2-10 m/s and the expert does not brake (> -0.3), with
probability 0.7 the ego brakes at a level drawn from [-1, -0.3] for 5-10 steps (the expert's steering kept), then
the expert drives without noise for 30-60 steps; at most one event per 200 steps (CARLA's probability, durations and
spacing). The hazard is the nearest vehicle, pedestrian or cyclist ahead on the ego's reference route (bumper to
bumper along the route, within the two half widths plus 0.5 m of the ego's lateral position); its closing speed is
the change of that gap over the last step.

Every state is labelled by the expert, with its action pi_E(s) and value min(Q1, Q2)(s, pi_E(s)); the driver's own
action and value are kept as behaviour labels. Rules are those of CAT's training config: the reward is CAT's, and a
vehicle contact gives -1 without ending the episode, which are the rules the expert's critic was trained under.
--crash_vehicle_done applies CAT's test rule instead. At every step the stored reward is checked against CAT's
reward function rebuilt from the stored components.

Layout, following mixed_quality_roach's row convention: an episode of T steps has T + 1 rows. Row i holds the
observation at step i, the action executed there and its consequences (reward, done, events and route
completion after the step); the last row holds the terminal observation, with transition_valid False and zeroed
labels. Actions are in SAFER's order (throttle/brake, steering); MetaDrive's env takes [steering, throttle/brake].
event_kind is perturbation's code (0 none, 4 hazard brake, 3 recovery). <out_dir>/data/w<worker>_s<shard>.pt holds the
concatenated rows of its episodes and their metadata; the .json sidecar next to it holds the metadata alone (used
for resuming and for the summary). Rerunning the same command resumes: completed jobs are skipped.

    conda activate safer_md
    python -u -m mixed_quality_md.collect --td3_dir runs/md/td3_seed0 \\
        --out_dir data/metadrive/cat_mixed --workers 16 --gpus 0,1
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CAT = REPO / "cat"

ACTION_ORDER = ("throttle_brake", "steering")
REWARD_COMPONENTS = ("progress", "success", "out_of_road", "crash_vehicle", "crash_object")
EVENTS = ("arrive_dest", "out_of_road", "crash_vehicle", "crash_object", "crash_building", "timeout")
EGO_STATE = ("x", "y", "heading", "speed_mps")
POLICY_SOURCE = {"expert": 0, "bank": 2}       # mixed_quality_roach: ppo (expert) 0, rule 1, ppo_bank 2
ROLES = ("bank", "expert_vs_attack", "expert", "targeted")
ROW_FIELDS = (
    "obs", "ego_state", "action", "behavior_action", "teacher_action", "teacher_value", "behavior_value",
    "proposed_action_noise", "action_residual", "action_saturated", "expert_policy_flag",
    "perturbed_action_flag", "noise_sigma", "corruption_block_id", "event_kind", "reward", "done",
    "reward_components", "events", "cost", "route_completion", "transition_valid",
)
HAZARD_LATERAL_MARGIN_M = 0.5    # route corridor beyond the two half widths, for the hazard of the events
STEP_SECONDS = 0.1               # MetaDrive's decision step with CAT's config
DESIGN = "bank triplets (logged, adversarial, expert_vs_attack) + expert pairs (no noise) + targeted pairs (hazard brake)"


def scenario_list(text: str) -> list[int]:
    out: set[int] = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    if not out or min(out) < 0 or max(out) > 399:
        raise ValueError(f"--scenarios must select training scenarios within 0-399, got {text!r}")
    return sorted(out)


def env_config(crash_vehicle_done: bool) -> dict:
    """CAT's training config (cat_RLtrain.py config_train); scenarios are chosen with reset(force_seed=...)."""
    return dict(
        data_directory=str(CAT / "raw_scenes_500"),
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
        crash_vehicle_done=bool(crash_vehicle_done),
    )


def noise_profiles() -> dict:
    """SAFER's noise process per role, as in the CARLA data."""
    from mixed_quality_roach.perturbation import NoiseConfig
    clean = NoiseConfig(clean_episode_prob=1.0)              # roach_lb: the expert without noise
    return {"bank": NoiseConfig(),                           # roach_lb_intermediate
            "expert_vs_attack": clean, "expert": clean,
            "targeted": NoiseConfig()}                       # roach_lb_targeted_a/b (with events)


def targeted_event_config():
    """Hazard brakes with CARLA's lb_targeted_*.yaml probability, durations, recovery and spacing; no holds (no
    traffic lights) and no late brakes (the expert does not brake for hazards; see the module doc)."""
    from mixed_quality_roach.perturbation import EventConfig
    return EventConfig(
        enabled=True, hold_prob=0.0, late_brake_prob=0.0,
        # MetaDrive's acceleration at full throttle (measured 3.0 m/s^2), recorded in case late brakes are enabled
        late_brake_full_throttle_accel=3.0,
        hazard_brake_prob=0.7, hazard_brake_steps_min=5, hazard_brake_steps_max=10, hazard_brake_hazard_m=20.0,
        hazard_brake_ttc_s=3.0, hazard_brake_min_speed=2.0, hazard_brake_max_speed=10.0,
        hazard_brake_teacher_acc_max=-0.3, hazard_brake_acc_min=-1.0, hazard_brake_acc_max=-0.3,
        recovery_steps_min=30, recovery_steps_max=60, min_gap_steps=200,
    )


def episodes_per_slot(n_bank: int) -> int:
    """Episodes per (pass pair, scenario): a triplet per bank policy, the expert pair and the targeted pair."""
    return 3 * n_bank + 4


def episode_ids(kind: str, pass_index: int, scenario: int, n_bank: int, driver: int | None = None) -> list[int]:
    base = (pass_index * 400 + scenario) * episodes_per_slot(n_bank)
    if kind == "bank":
        return [base + 3 * int(driver) + i for i in range(3)]
    if kind == "expert":
        return [base + 3 * n_bank + i for i in range(2)]
    if kind == "targeted":
        return [base + 3 * n_bank + 2 + i for i in range(2)]
    raise ValueError(f"unknown job kind {kind!r}")


def worker_jobs(scenarios: list[int], passes: int, n_bank: int) -> list[tuple]:
    """Pass-major, so that an interrupted run still covers every scenario evenly."""
    return [job for k in range(passes // 2) for s in scenarios
            for job in [("bank", k, s, d) for d in range(n_bank)] + [("expert", k, s), ("targeted", k, s)]]


def path_hazard(env, max_m: float) -> tuple[float | None, bool, str | None]:
    """(gap, True, object name) of the nearest traffic participant ahead on the ego's reference route within max_m,
    else (None, False, None)."""
    ego = env.vehicle
    route = ego.navigation.reference_trajectory
    long_e, lat_e = route.local_coordinates(ego.position)
    best, best_name = None, None
    for name, obj in env.engine.get_objects().items():
        if obj is ego:
            continue
        long_o, lat_o = route.local_coordinates(obj.position)
        if long_o <= long_e:
            continue
        gap = (long_o - long_e) - 0.5 * (ego.top_down_length + obj.top_down_length)
        if gap > max_m:
            continue
        if abs(lat_o - lat_e) > 0.5 * (ego.top_down_width + obj.top_down_width) + HAZARD_LATERAL_MARGIN_M:
            continue
        gap = max(0.0, float(gap))
        if best is None or gap < best:
            best, best_name = gap, str(name)
    return (best, True, best_name) if best is not None else (None, False, None)


def atomic_save(obj, path: Path, as_json: bool = False) -> None:
    import torch
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    if as_json:
        tmp.write_text(json.dumps(obj, indent=1))
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- worker
def worker(rank: int, n_workers: int, cfg: dict) -> None:
    gpus = [g for g in str(cfg["gpus"]).split(",") if g.strip()]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank % len(gpus)] if gpus else ""
    for path in (str(REPO), str(CAT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(CAT)                                      # advgen loads ./advgen/pretrained/densetnt.bin

    import logging
    import torch
    torch.set_num_threads(1)
    from metadrive.envs.real_data_envs.waymo_env import WaymoEnv
    from advgen.adv_generator import AdvGenerator
    from mixed_quality_roach.perturbation import EVENT_HAZARD_BRAKE, EventConfig, EpisodePerturbation, NoiseConfig
    from mixed_quality_md.td3_policy import load_run, md_to_safer, safer_to_md

    parser = argparse.ArgumentParser()
    parser.add_argument("--OV_traj_num", type=int, default=32)
    parser.add_argument("--AV_traj_num", type=int, default=5)
    argv, sys.argv = sys.argv, sys.argv[:1]            # AdvGenerator parses the command line itself
    adv = AdvGenerator(parser)
    sys.argv = argv
    logging.disable(logging.INFO)                      # MetaDrive logs every episode end at INFO

    expert, bank = load_run(cfg["td3_dir"])
    drivers = bank + [expert]
    n_bank, expert_id = len(bank), len(bank)
    noise = {role: NoiseConfig(**values) for role, values in cfg["noise"].items()}
    targeted_events = EventConfig(**cfg["events"])
    hazard_range_m = max(float(targeted_events.hazard_brake_hazard_m), float(targeted_events.late_brake_hazard_m))
    rcfg = None                                        # reward constants, read from the env's config
    out_dir = Path(cfg["out_dir"]) / "data"
    my_scenarios = [s for i, s in enumerate(cfg["scenarios"]) if i % n_workers == rank]
    jobs = worker_jobs(my_scenarios, cfg["passes"], n_bank)

    # resume: jobs listed in this worker's sidecars are done
    done_jobs, next_shard = set(), 0
    for sidecar in sorted(out_dir.glob(f"w{rank:02d}_s*.json")):
        meta = json.loads(sidecar.read_text())
        done_jobs.update(tuple(j) for j in meta["jobs"])
        next_shard = max(next_shard, int(sidecar.stem.split("_s")[1]) + 1)
    todo = [j for j in jobs if j not in done_jobs]
    print(f"[w{rank:02d}] GPU {os.environ['CUDA_VISIBLE_DEVICES'] or 'none'}: {len(my_scenarios)} scenarios, "
          f"{n_bank} bank policies + expert, {len(jobs)} jobs ({len(jobs) - len(todo)} already done)", flush=True)

    env = WaymoEnv(config=env_config(cfg["crash_vehicle_done"]))

    def run_episode(scenario: int, driver_id: int, adversarial: bool, episode_id: int, role: str,
                    attack: tuple | None = None, attack_source: tuple | None = None) -> dict:
        nonlocal rcfg
        driver = drivers[driver_id]
        is_expert = driver is expert
        obs = env.reset(force_seed=scenario)
        if rcfg is None:
            rcfg = {k: float(env.config[k]) for k in (
                "success_reward", "out_of_road_penalty", "crash_vehicle_penalty", "crash_object_penalty")}
        adv.before_episode(env)
        store = adv.storage[scenario]
        if "logged_route" not in store:                # first visit: the deque still holds the logged route
            store["logged_route"] = store["AV_trajs_eval"][0]
        generated = None
        if attack is not None:                         # the opponent of a bank policy's adversarial episode
            if str(adv.adv_agent) != attack[0]:
                raise RuntimeError(f"attack opponent {attack[0]} is not scenario {scenario}'s ({adv.adv_agent})")
            opponent = list(attack[1])
        elif adversarial:
            adv.generate(mode="eval")                  # against the trajectory recorded in the logged episode
            generated = (str(adv.adv_agent), list(adv.adv_traj))
            opponent = adv.adv_traj
        else:
            store["AV_trajs_eval"] = deque([store["logged_route"]], maxlen=1)
            opponent = adv.adv_traj                    # empty after before_episode
        adv_traj_len = len(opponent)                   # frames the opponent is placed on (0 in logged traffic)
        # always set (an empty trajectory clears the opponent left over from the previous episode); the traffic
        # manager consumes the list, so every episode gets its own
        env.engine.traffic_manager.set_adv_info(adv.adv_agent, opponent)
        adv_agent = str(adv.adv_agent) if adversarial else ""
        events_cfg = targeted_events if role == "targeted" else None
        perturbation = EpisodePerturbation(noise[role], seed=cfg["seed"] * 1_000_003 + episode_id,
                                           event_config=events_cfg)
        sigma0, clean_only = perturbation.sigma.copy(), bool(perturbation.clean_only)

        rows = {k: [] for k in ROW_FIELDS}
        done, ep_return, any_contact = False, 0.0, False
        tracked = None                                 # (name, gap) of the hazard at the previous step
        while not done:
            v = env.vehicle
            ego = np.array([v.position[0], v.position[1], v.heading_theta, v.speed], dtype=np.float32)
            a_t, v_t = expert.act_value(obs)
            a_b, v_b = (a_t, v_t) if is_expert else driver.act_value(obs)
            teacher, behavior = md_to_safer(a_t), md_to_safer(a_b)
            context = None
            if events_cfg is not None:
                speed, teacher_acc = float(v.speed), float(teacher[0])
                context = {"speed": speed, "teacher_acc": teacher_acc}
                if perturbation.wants_hazard(speed, teacher_acc) or perturbation.wants_hazard_brake(speed, teacher_acc):
                    hazard_m, in_path, name = path_hazard(env, hazard_range_m)
                    closing = None
                    if name is not None and tracked is not None and tracked[0] == name:
                        closing = (tracked[1] - hazard_m) / STEP_SECONDS
                    tracked = (name, hazard_m) if name is not None else None
                    context.update(hazard_m=hazard_m, hazard_in_path=in_path, hazard_closing_mps=closing)
                else:
                    tracked = None                     # the closing speed needs two consecutive lookups
            executed, pinfo = perturbation.apply(behavior, teacher_action=teacher, context=context)
            if not adversarial:
                adv.log_AV_history()                   # ego trajectory for the pair's adversarial episode
            next_obs, reward, done, info = env.step(safer_to_md(executed))

            v = env.vehicle
            progress = float(info["step_reward"])
            success_r, oor_r = bool(env._is_arrive_destination(v)), bool(env._is_out_of_road(v))
            crash_v, crash_o = bool(v.crash_vehicle), bool(v.crash_object)
            expected = (rcfg["success_reward"] if success_r else -rcfg["out_of_road_penalty"] if oor_r
                        else -rcfg["crash_vehicle_penalty"] if crash_v else -rcfg["crash_object_penalty"] if crash_o
                        else progress)
            if abs(expected - float(reward)) > 1e-4 * max(1.0, abs(float(reward))):
                raise RuntimeError(f"reward {float(reward):.6f} != rebuilt {expected:.6f} (scenario {scenario}, "
                                   f"episode {episode_id}, step {len(rows['reward'])})")
            ended_by = (info["arrive_dest"] or info["out_of_road"] or info["crash_vehicle"]
                        or info["crash_object"] or info["crash_building"])
            events = [bool(info["arrive_dest"]), bool(info["out_of_road"]), crash_v, crash_o,
                      bool(v.crash_building), bool(done and not ended_by)]

            rows["obs"].append(np.asarray(obs, dtype=np.float32))
            rows["ego_state"].append(ego)
            rows["action"].append(executed)
            rows["behavior_action"].append(behavior)
            rows["teacher_action"].append(teacher)
            rows["teacher_value"].append(v_t)
            rows["behavior_value"].append(v_b)
            rows["proposed_action_noise"].append(pinfo["proposed_action_noise"])
            rows["action_residual"].append((executed - teacher).astype(np.float32))
            rows["action_saturated"].append(pinfo["action_saturated"])
            rows["expert_policy_flag"].append(bool(is_expert and not pinfo["perturbed_action_flag"]))
            rows["perturbed_action_flag"].append(bool(pinfo["perturbed_action_flag"]))
            rows["noise_sigma"].append(pinfo["noise_sigma"])
            rows["corruption_block_id"].append(int(pinfo["corruption_block_id"]))
            rows["event_kind"].append(int(pinfo.get("event_kind", 0)))
            rows["reward"].append(float(reward))
            rows["done"].append(bool(done))
            rows["reward_components"].append([progress, float(success_r), float(oor_r), float(crash_v), float(crash_o)])
            rows["events"].append(events)
            rows["cost"].append(float(info["cost"]))
            rows["route_completion"].append(float(info["route_completion"]))
            rows["transition_valid"].append(True)
            ep_return += float(reward)
            any_contact |= crash_v
            obs = next_obs

        v = env.vehicle                                # terminal row: final observation, no action
        rows["obs"].append(np.asarray(obs, dtype=np.float32))
        rows["ego_state"].append(np.array([v.position[0], v.position[1], v.heading_theta, v.speed], dtype=np.float32))
        for k in ("action", "behavior_action", "teacher_action", "proposed_action_noise", "action_residual",
                  "noise_sigma"):
            rows[k].append(np.zeros(2, dtype=np.float32))
        rows["action_saturated"].append(np.zeros(2, dtype=bool))
        for k in ("teacher_value", "behavior_value", "reward", "cost", "route_completion"):
            rows[k].append(0.0)
        for k in ("expert_policy_flag", "perturbed_action_flag", "done", "transition_valid"):
            rows[k].append(False)
        rows["corruption_block_id"].append(-1)
        rows["event_kind"].append(0)
        rows["reward_components"].append([0.0] * len(REWARD_COMPONENTS))
        rows["events"].append([False] * len(EVENTS))
        if not adversarial:
            adv.after_episode(update_AV_traj=True, mode="eval")

        last_events = rows["events"][-2]
        meta = dict(
            episode_id=int(episode_id), scenario=int(scenario), role=role, driver=driver.name,
            driver_step=int(driver.step), behavior_policy_id=-1 if is_expert else int(driver_id),
            policy_source_id=POLICY_SOURCE["expert" if is_expert else "bank"], adversarial=bool(adversarial),
            adv_agent=adv_agent, adv_traj_len=int(adv_traj_len),
            attack_source_driver=attack_source[0] if attack_source else "",
            attack_source_episode_id=int(attack_source[1]) if attack_source else -1,
            steps=len(rows["obs"]) - 1, episode_return=ep_return,
            route_completion=float(rows["route_completion"][-2]), vehicle_contact=bool(any_contact),
            **{f"end_{name}": bool(flag) for name, flag in zip(EVENTS, last_events)},
            clean_only=clean_only, noise_sigma_start=[float(x) for x in sigma0],
            hazard_brake_events=int(perturbation.event_counts.get(EVENT_HAZARD_BRAKE, 0)),
        )
        return {"rows": rows, "meta": meta, "attack": generated}

    def flush(buffer: list, jobs_in_buffer: list, failed: list) -> None:
        nonlocal next_shard
        if not buffer and not failed:
            return
        episodes = [e["meta"] for e in buffer]
        payload = {"episodes": episodes, "jobs": [list(j) for j in jobs_in_buffer]}
        if buffer:
            def cat(key, dtype):
                return torch.as_tensor(np.concatenate([np.asarray(e["rows"][key], dtype=dtype) for e in buffer]))
            payload.update(
                obs=cat("obs", np.float32), ego_state=cat("ego_state", np.float32), action=cat("action", np.float32),
                behavior_action=cat("behavior_action", np.float32), teacher_action=cat("teacher_action", np.float32),
                teacher_value=cat("teacher_value", np.float32), behavior_value=cat("behavior_value", np.float32),
                proposed_action_noise=cat("proposed_action_noise", np.float32),
                action_residual=cat("action_residual", np.float32), action_saturated=cat("action_saturated", bool),
                expert_policy_flag=cat("expert_policy_flag", bool),
                perturbed_action_flag=cat("perturbed_action_flag", bool), noise_sigma=cat("noise_sigma", np.float32),
                corruption_block_id=cat("corruption_block_id", np.int32), event_kind=cat("event_kind", np.int8),
                reward=cat("reward", np.float32), done=cat("done", bool),
                reward_components=cat("reward_components", np.float32), events=cat("events", bool),
                cost=cat("cost", np.float32), route_completion=cat("route_completion", np.float32),
                transition_valid=cat("transition_valid", bool),
                episode_id=torch.as_tensor(np.concatenate(
                    [np.full(len(e["rows"]["obs"]), e["meta"]["episode_id"], dtype=np.int64) for e in buffer])),
                step=torch.as_tensor(np.concatenate(
                    [np.arange(len(e["rows"]["obs"]), dtype=np.int32) for e in buffer])),
            )
        name = f"w{rank:02d}_s{next_shard:05d}"
        atomic_save(payload, out_dir / f"{name}.pt")
        atomic_save({"episodes": episodes, "jobs": payload["jobs"], "failed": failed}, out_dir / f"{name}.json",
                    as_json=True)
        next_shard += 1

    buffer, jobs_in_buffer, failed = [], [], []
    t0, steps = time.time(), 0
    for n, job in enumerate(todo):
        kind, k, s = job[0], int(job[1]), int(job[2])
        try:
            if kind == "bank":
                d = int(job[3])
                ids = episode_ids("bank", k, s, n_bank, d)
                logged = run_episode(s, d, False, ids[0], "bank")
                attacked = run_episode(s, d, True, ids[1], "bank")
                answer = run_episode(s, expert_id, True, ids[2], "expert_vs_attack", attack=attacked["attack"],
                                     attack_source=(drivers[d].name, ids[1]))
                episodes = [logged, attacked, answer]
            else:
                ids = episode_ids(kind, k, s, n_bank)
                episodes = [run_episode(s, expert_id, False, ids[0], kind),
                            run_episode(s, expert_id, True, ids[1], kind)]
        except Exception:
            print(f"[w{rank:02d}] job {job} failed:\n{traceback.format_exc()}", flush=True)
            failed.append(list(job))
            try:
                env.close()
            except Exception:
                pass
            env = WaymoEnv(config=env_config(cfg["crash_vehicle_done"]))
            continue
        for e in episodes:
            e.pop("attack", None)
        buffer.extend(episodes)
        jobs_in_buffer.append(job)
        steps += sum(e["meta"]["steps"] for e in episodes)
        if len(jobs_in_buffer) >= cfg["jobs_per_shard"]:
            flush(buffer, jobs_in_buffer, failed)
            buffer, jobs_in_buffer, failed = [], [], []
        if (n + 1) % 50 == 0 or n + 1 == len(todo):
            rate = steps / max(time.time() - t0, 1e-6)
            eta = (len(todo) - n - 1) * (time.time() - t0) / (n + 1)
            print(f"[w{rank:02d}] {n + 1}/{len(todo)} jobs, {steps} steps, {rate:.0f} steps/s, "
                  f"ETA {eta / 3600:.2f} h", flush=True)
    flush(buffer, jobs_in_buffer, failed)
    env.close()


# ----------------------------------------------------------------------------------------------- main
def summarize(out_dir: Path) -> dict:
    episodes, failed, completed = [], [], set()
    for sidecar in sorted((out_dir / "data").glob("w*_s*.json")):
        meta = json.loads(sidecar.read_text())
        episodes.extend(meta["episodes"])
        failed.extend(meta.get("failed", []))
        completed.update(tuple(j) for j in meta["jobs"])
    failed = sorted({tuple(j) for j in failed} - completed)        # failures retried successfully on resume
    table = {}
    for e in episodes:
        key = f"{e['role']}/{e['driver']}/{'adversarial' if e['adversarial'] else 'logged'}"
        table.setdefault(key, []).append(e)
    summary = {"episodes": len(episodes), "transitions": int(sum(e["steps"] for e in episodes)),
               "failed_jobs": [list(j) for j in failed], "by_role": {}, "by_role_driver_traffic": {}}
    for role in ROLES:
        rows = [e for e in episodes if e["role"] == role]
        if rows:
            summary["by_role"][role] = dict(episodes=len(rows), transitions=int(sum(e["steps"] for e in rows)),
                                            hazard_brake_events=int(sum(e["hazard_brake_events"] for e in rows)))
    for key, rows in sorted(table.items()):
        summary["by_role_driver_traffic"][key] = dict(
            episodes=len(rows), transitions=int(sum(e["steps"] for e in rows)),
            route_completion=float(np.mean([e["route_completion"] for e in rows])),
            arrive_dest=float(np.mean([e["end_arrive_dest"] for e in rows])),
            out_of_road=float(np.mean([e["end_out_of_road"] for e in rows])),
            vehicle_contact=float(np.mean([e["vehicle_contact"] for e in rows])),
            timeout=float(np.mean([e["end_timeout"] for e in rows])),
            episode_return=float(np.mean([e["episode_return"] for e in rows])),
            hazard_brake_events=int(sum(e["hazard_brake_events"] for e in rows)),
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--td3_dir", default=str(REPO / "runs/md/td3_seed0"), help="output directory of train_td3.py")
    parser.add_argument("--out_dir", default=str(REPO / "data/metadrive/cat_mixed"))
    parser.add_argument("--scenarios", default="0-399", help="training scenarios, e.g. 0-399 or 0-9,20")
    parser.add_argument("--passes", type=int, default=8,
                        help="episodes per (driver, scenario) in logged / adversarial pairs; even")
    parser.add_argument("--workers", type=int, default=4,
                        help="processes, one MetaDrive engine each (~2 GB + ~14.5 MB per scenario held)")
    parser.add_argument("--gpus", default="0", help="GPUs for DenseTNT, assigned to workers round-robin")
    parser.add_argument("--jobs_per_shard", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0, help="seed of the noise process")
    parser.add_argument("--crash_vehicle_done", action="store_true",
                        help="end episodes at the first vehicle contact (CAT's test rule)")
    args = parser.parse_args()
    if args.passes < 2 or args.passes % 2:
        raise ValueError("--passes must be a positive even number (logged / adversarial pairs)")

    sys.path.insert(0, str(REPO))
    from mixed_quality_md.td3_policy import load_run, sha256_file

    td3_dir = Path(args.td3_dir) if Path(args.td3_dir).is_absolute() else REPO / args.td3_dir
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO / args.out_dir
    expert, bank = load_run(td3_dir)
    drivers = bank + [expert]
    cfg = dict(
        td3_dir=str(td3_dir.resolve()), out_dir=str(out_dir.resolve()), scenarios=scenario_list(args.scenarios),
        passes=int(args.passes), gpus=args.gpus, jobs_per_shard=int(args.jobs_per_shard), seed=int(args.seed),
        crash_vehicle_done=bool(args.crash_vehicle_done),
        noise={role: asdict(c) for role, c in noise_profiles().items()}, events=asdict(targeted_event_config()),
    )
    n_episodes = len(cfg["scenarios"]) * (cfg["passes"] // 2) * episodes_per_slot(len(bank))
    description = dict(
        cfg, design=DESIGN, roles=ROLES, episodes=n_episodes,
        drivers=[dict(name=p.name, step=p.step, behavior_policy_id=-1 if p is expert else i,
                      files={k: dict(path=v, sha256=sha256_file(v)) for k, v in p.files().items()})
                 for i, p in enumerate(drivers)],
        env_config=env_config(args.crash_vehicle_done), action_order=ACTION_ORDER,
        reward_components=REWARD_COMPONENTS, events=EVENTS, ego_state=EGO_STATE, row_fields=ROW_FIELDS,
        value_label="teacher_value = min(Q1, Q2)(s, pi_E(s)) of the expert checkpoint, gamma 0.99",
        hazard="nearest vehicle / pedestrian / cyclist ahead on the ego's reference route, bumper to bumper, within "
               f"the two half widths + {HAZARD_LATERAL_MARGIN_M} m of the ego's lateral position; closing speed = the "
               f"change of that gap over the last {STEP_SECONDS} s step",
    )
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        keys = ("scenarios", "passes", "seed", "crash_vehicle_done", "noise", "events", "design", "drivers")
        changed = [k for k in keys if previous.get(k) != json.loads(json.dumps(description[k]))]
        if changed:
            raise ValueError(f"{out_dir} was collected with different settings ({', '.join(changed)}); "
                             "use another --out_dir")
    atomic_save(description, config_path, as_json=True)
    print(f"{len(bank)} bank policies + expert ({', '.join(p.name for p in drivers)}), {len(cfg['scenarios'])} "
          f"scenarios, {cfg['passes']} passes -> {n_episodes} episodes; {args.workers} workers; output {out_dir}",
          flush=True)

    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(r, args.workers, cfg), name=f"collect-w{r:02d}")
             for r in range(args.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]

    summary = summarize(out_dir)
    atomic_save(summary, out_dir / "collection_summary.json", as_json=True)
    print(f"\n{summary['episodes']} episodes, {summary['transitions']} transitions, "
          f"{len(summary['failed_jobs'])} failed jobs; worker exit codes {codes}")
    for role, r in summary["by_role"].items():
        print(f"  {role:17s} {r['episodes']:6d} episodes {r['transitions']:9d} transitions "
              f"{r['hazard_brake_events']:5d} hazard-brake events")
    print(f"{'role/driver/traffic':44s} {'eps':>5s} {'steps':>7s}  RC    arrive  off-road contact timeout return")
    for key, r in summary["by_role_driver_traffic"].items():
        print(f"{key:44s} {r['episodes']:5d} {r['transitions']:7d}  {r['route_completion']:.3f} {r['arrive_dest']:.3f}  "
              f"{r['out_of_road']:.3f}    {r['vehicle_contact']:.3f}   {r['timeout']:.3f}  {r['episode_return']:6.1f}")
    if any(c != 0 for c in codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
