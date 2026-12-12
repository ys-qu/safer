#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from safer.ppo_birdview import (
    PPO_BIRDVIEW_BITPACK_ENCODING,
    pack_ppo_birdview,
)

from .agents.ppo_bank import RoachPpoBank
from .agents.ppo_expert import RoachPpoExpert, download_roach_checkpoint
from .carla_runtime import CarlaProcessManager, force_close_subproc_vec_env
from .dataset_writer import DatasetWriter, trajectory_fingerprint
from .env_factory import (
    MAX_OBJECT_TARGETS,
    build_observation_config,
    load_suite_yaml,
    make_collection_env,
)
from .crossing import CrossingConfig
from .perturbation import EVENT_NONE, EpisodePerturbation, EventConfig, NoiseConfig

# The main process only packs observations, runs the (GPU) expert and the per-frame BEV rules; default
# thread pools (torch: all cores, cv2: all cores) spin on every step and starve the CARLA servers.
torch.set_num_threads(4)
try:
    import cv2 as _cv2

    _cv2.setNumThreads(4)
except Exception:
    pass


ROOT = Path(__file__).resolve().parents[1]
RECOVERABLE_VEC_ERRORS = (
    EOFError,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
)
RECOVERABLE_START_ERRORS = RECOVERABLE_VEC_ERRORS + (OSError, RuntimeError)


def _load_config(path: str | Path) -> dict:
    import yaml

    path = Path(path)
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"collector config must be a dictionary: {path}")
    config["_config_path"] = str(path.resolve())
    return config


def _resolve(path: str | Path) -> str:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return str(path.resolve())


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _next_missing(
    completed: set[tuple[int, int]],
    suite_index: int,
    episode_stop: int | None,
    episode_start: int = 0,
) -> int:
    if episode_stop is None:
        existing = [
            episode_id
            for suite, episode_id in completed
            if int(suite) == int(suite_index)
        ]
        return max([int(episode_start) - 1, *existing]) + 1
    for episode_index in range(int(episode_start), int(episode_stop)):
        if (int(suite_index), episode_index) not in completed:
            return episode_index
    return -1


def _suite_has_work(
    completed: set[tuple[int, int]],
    completed_steps: dict[int, int],
    suite_index: int,
    episode_stop: int | None,
    target_transitions_per_suite: int,
    episode_start: int = 0,
) -> bool:
    if target_transitions_per_suite > 0:
        return (
            int(completed_steps.get(int(suite_index), 0))
            < int(target_transitions_per_suite)
        )
    if episode_stop is None:
        raise ValueError("episode-limited collection requires a finite episode range")
    return _next_missing(completed, suite_index, episode_stop, episode_start) >= 0


def _split_transition_quota_weighted(total: int, weights: list[float]) -> list[int]:
    """Largest-remainder split of ``total`` transitions proportional to ``weights`` (all > 0)."""
    if not weights or any(float(w) <= 0 for w in weights):
        raise ValueError("behavior policy weights must be positive")
    total = int(total)
    norm = float(sum(weights))
    raw = [total * float(w) / norm for w in weights]
    parts = [int(np.floor(x)) for x in raw]
    for index in sorted(range(len(raw)), key=lambda i: raw[i] - parts[i], reverse=True)[: total - sum(parts)]:
        parts[index] += 1
    return parts


def _split_transition_quota(total: int, parts: int) -> list[int]:
    """Split an exact transition budget deterministically across workers."""
    total = int(total)
    parts = int(parts)
    if total <= 0:
        raise ValueError("transition quota must be positive")
    if parts <= 0:
        raise ValueError("transition quota needs at least one part")
    base, remainder = divmod(total, parts)
    if base <= 0:
        raise ValueError(
            f"transition quota {total} is too small for {parts} parts"
        )
    return [base + int(index < remainder) for index in range(parts)]


def _policy_episode_range(
    policy_id: int,
    episodes_per_policy_per_suite: int,
    episode_index_offset: int = 0,
    episode_counts: list[int] | tuple[int, ...] | None = None,
) -> tuple[int, int]:
    if episode_counts is None:
        count = int(episodes_per_policy_per_suite)
        start = int(episode_index_offset) + int(policy_id) * count
    else:
        counts = [int(value) for value in episode_counts]
        if not 0 <= int(policy_id) < len(counts):
            raise IndexError(f"policy_id={policy_id} outside episode-count list")
        if any(value <= 0 for value in counts):
            raise ValueError("behavior-policy episode counts must be positive")
        count = counts[int(policy_id)]
        start = int(episode_index_offset) + sum(counts[: int(policy_id)])
    return start, start + count


def _append_behavior_policy_step(
    config: dict,
    requested_step: int,
    requested_episodes: int,
) -> tuple[list[int], list[int]]:
    """Append one collection block, or resume it when its last block is partial."""
    manifest_path = Path(config["output_root"]) / "collection_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            "--append_behavior_policy_step requires an existing collection "
            f"manifest: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text())
    previous = manifest.get("config", {})
    if previous.get("policy_source") != "ppo_bank":
        raise RuntimeError("can only append to an existing PPO-bank collection")
    old_steps = [int(value) for value in previous.get("behavior_policy_steps", ())]
    if not old_steps:
        raise RuntimeError("existing PPO-bank manifest has no behavior policies")

    quota = int(previous.get("episodes_per_policy_per_suite", 0))
    num_suites = int(previous.get("num_suites", 0))
    offset = int(previous.get("episode_index_offset", 0))
    if quota <= 0 or num_suites <= 0:
        raise RuntimeError("existing PPO-bank manifest has invalid episode quotas")
    old_counts = [
        int(value)
        for value in previous.get(
            "behavior_policy_episode_counts",
            [quota] * len(old_steps),
        )
    ]
    if len(old_counts) != len(old_steps) or any(value <= 0 for value in old_counts):
        raise RuntimeError("existing PPO-bank manifest has invalid block quotas")
    completed_by_suite = {
        int(suite): {int(value) for value in episode_ids}
        for suite, episode_ids in manifest.get(
            "completed_episode_ids_by_suite", {}
        ).items()
    }
    incomplete = []
    for policy_id in range(len(old_steps)):
        start, stop = _policy_episode_range(
            policy_id,
            quota,
            offset,
            old_counts,
        )
        if any(
            any(
                episode_id not in completed_by_suite.get(suite_index, set())
                for episode_id in range(start, stop)
            )
            for suite_index in range(num_suites)
        ):
            incomplete.append(policy_id)

    requested_step = int(requested_step)
    if incomplete:
        last_policy_id = len(old_steps) - 1
        if incomplete == [last_policy_id] and old_steps[-1] == requested_step:
            if old_counts[-1] != int(requested_episodes):
                raise RuntimeError(
                    "cannot resume partial appended block with a different quota: "
                    f"old={old_counts[-1]}, requested={requested_episodes}"
                )
            print(
                "[mixed_roach] Resuming partial appended behavior-policy block: "
                f"step={requested_step}",
                flush=True,
            )
            return old_steps, old_counts
        detail = ", ".join(
            f"id={policy_id}:step={old_steps[policy_id]}"
            for policy_id in incomplete
        )
        raise RuntimeError(
            "existing collection has incomplete policy blocks; finish them "
            f"before appending another checkpoint ({detail})"
        )
    requested_episodes = int(requested_episodes)
    if requested_episodes <= 0:
        raise ValueError("append_episodes_per_suite must be positive")
    return [*old_steps, requested_step], [*old_counts, requested_episodes]


def _new_state(
    suite_index: int,
    episode_index: int,
    map_name: str,
    policy_source_id: int,
    noise_config: NoiseConfig,
    seed: int,
    behavior_policy_id: int = -1,
    behavior_policy_step: int = -1,
    event_config: EventConfig | None = None,
) -> dict:
    perturbation = EpisodePerturbation(
        noise_config,
        seed=int(seed) + 1000003 * int(suite_index) + 9176 * max(0, int(episode_index)),
        event_config=event_config,
    )
    return {
        "suite_index": int(suite_index),
        "episode_index": int(episode_index),
        "task_index": -1,
        "map": str(map_name),
        "policy_source_id": int(policy_source_id),
        "perturbation": perturbation,
        # event overrides (perturbation.EventConfig): per-row kind and the trigger memory
        "event_kinds": [],
        "last_desired_speed": None,
        "spawn_counts": {},
        "crossings": [],
        "frames": [],
        "ppo_birdviews": [],
        "ppo_states": [],
        "actions": [],
        "teacher_actions": [],
        "behavior_actions": [],
        "teacher_action_valid": [],
        "teacher_values": [],
        "teacher_value_valid": [],
        "behavior_policy_ids": [],
        "behavior_policy_steps": [],
        "behavior_values": [],
        "behavior_value_valid": [],
        "behavior_policy_id": int(behavior_policy_id),
        "behavior_policy_step": int(behavior_policy_step),
        "proposed_action_noise": [],
        "residuals": [],
        "action_saturated": [],
        "rewards": [],
        "reward_factors": [],
        "reward_components": [],
        "safety_events": [],
        "reward_factor_valid": [],
        "dones": [],
        "expert_flags": [],
        "perturbed_flags": [],
        "noise_sigma": [],
        "block_ids": [],
        "states": [],
        "obj_cls": [],
        "obj_xy": [],
    }


def _append_observation(state: dict, obs_batch: dict, env_index: int) -> None:
    state["frames"].append(torch.from_numpy(np.asarray(obs_batch["frame"][env_index])).byte().clone())
    state["states"].append(
        torch.from_numpy(np.asarray(obs_batch["state_vec"][env_index], dtype=np.float32)).float().clone()
    )
    classes = np.asarray(obs_batch["obj_cls"][env_index])
    valid = classes >= 0
    state["obj_cls"].append(torch.from_numpy(classes[valid].astype(np.int64)).long().clone())
    state["obj_xy"].append(
        torch.from_numpy(
            np.asarray(obs_batch["obj_xy"][env_index][valid], dtype=np.float32)
        ).float().clone()
    )
    if "ppo_birdview" in obs_batch and "ppo_state" in obs_batch:
        ppo_birdview = torch.from_numpy(
            np.asarray(obs_batch["ppo_birdview"][env_index], dtype=np.uint8)
        ).byte()
        state["ppo_birdviews"].append(
            pack_ppo_birdview(ppo_birdview).clone()
        )
        state["ppo_states"].append(
            torch.from_numpy(
                np.asarray(obs_batch["ppo_state"][env_index], dtype=np.float32)
            ).float().clone()
        )
    elif state["policy_source_id"] in (0, 2):
        raise RuntimeError(
            "PPO collection observation is missing ppo_birdview/ppo_state"
        )


def _append_action(
    state: dict,
    executed: np.ndarray,
    perturbation_info: dict,
    *,
    behavior_action: np.ndarray,
    teacher_action: np.ndarray,
    behavior_is_expert: bool,
    teacher_value: float = 0.0,
    teacher_value_valid: bool = False,
    behavior_value: float = 0.0,
    behavior_value_valid: bool = False,
) -> None:
    state["actions"].append(torch.from_numpy(np.asarray(executed, dtype=np.float32)).float())
    state["teacher_actions"].append(
        torch.from_numpy(np.asarray(teacher_action, dtype=np.float32).copy()).float()
    )
    state["behavior_actions"].append(
        torch.from_numpy(np.asarray(behavior_action, dtype=np.float32).copy()).float()
    )
    state["teacher_action_valid"].append(True)
    state["teacher_values"].append(float(teacher_value))
    state["teacher_value_valid"].append(bool(teacher_value_valid))
    state["behavior_policy_ids"].append(int(state["behavior_policy_id"]))
    state["behavior_policy_steps"].append(int(state["behavior_policy_step"]))
    state["behavior_values"].append(float(behavior_value))
    state["behavior_value_valid"].append(bool(behavior_value_valid))
    state["proposed_action_noise"].append(
        torch.from_numpy(perturbation_info["proposed_action_noise"].copy()).float()
    )
    state["residuals"].append(
        torch.from_numpy(
            np.asarray(executed, dtype=np.float32)
            - np.asarray(teacher_action, dtype=np.float32)
        ).float()
    )
    state["action_saturated"].append(
        torch.from_numpy(perturbation_info["action_saturated"].copy()).bool()
    )
    state["expert_flags"].append(
        bool(behavior_is_expert and not perturbation_info["perturbed_action_flag"])
    )
    state["perturbed_flags"].append(bool(perturbation_info["perturbed_action_flag"]))
    state["noise_sigma"].append(
        torch.from_numpy(perturbation_info["noise_sigma"].copy()).float()
    )
    state["block_ids"].append(int(perturbation_info["corruption_block_id"]))
    if "event_kinds" in state:
        state["event_kinds"].append(int(perturbation_info.get("event_kind", EVENT_NONE)))


def _hero_step_info(info: dict) -> tuple[dict, dict]:
    """Return reward/terminal diagnostics from either CARLA info layout."""
    hero = info.get("hero", info) if isinstance(info, dict) else {}
    reward_debug = hero.get("reward_debug", {}) if isinstance(hero, dict) else {}
    terminal_debug = hero.get("terminal_debug", {}) if isinstance(hero, dict) else {}
    return reward_debug or {}, terminal_debug or {}


def _append_reward_labels(
    state: dict,
    reward: float,
    done: bool,
    info: dict,
    *,
    require_labels: bool = True,
) -> None:
    reward_debug, terminal_debug = _hero_step_info(info)
    factor_keys = (
        "ego_speed",
        "desired_speed",
        "lateral_distance",
        "angle_difference",
    )
    component_keys = (
        "r_speed",
        "r_position",
        "r_rotation",
        "terminal_reward",
        "r_action",
    )
    required = factor_keys + component_keys
    valid = all(key in reward_debug for key in required)
    if require_labels and not valid:
        missing = [key for key in required if key not in reward_debug]
        raise RuntimeError(
            "environment step is missing required reward labels: "
            + ", ".join(missing)
        )
    if valid:
        factors = [float(reward_debug[key]) for key in factor_keys]
        components = [float(reward_debug[key]) for key in component_keys]
        reconstructed = float(sum(components))
        if abs(reconstructed - float(reward)) > 1e-5:
            raise RuntimeError(
                "stored reward decomposition disagrees with environment reward: "
                f"components={reconstructed:.8f}, reward={float(reward):.8f}"
            )
    else:
        factors = [0.0] * 4
        components = [0.0] * 5
    collision = bool(
        terminal_debug.get("collision", False)
        or terminal_debug.get("collision_px", False)
    )
    events = [
        collision,
        bool(terminal_debug.get("run_red_light", False)),
        bool(terminal_debug.get("run_stop_sign", False)),
    ]
    if "last_desired_speed" in state:
        # trigger memory for the hold event: the simulator's desired speed after this step
        state["last_desired_speed"] = float(reward_debug["desired_speed"]) if valid else None
    state["rewards"].append(float(reward))
    state["dones"].append(bool(done))
    state["reward_factors"].append(torch.tensor(factors, dtype=torch.float32))
    state["reward_components"].append(torch.tensor(components, dtype=torch.float32))
    state["safety_events"].append(torch.tensor(events, dtype=torch.bool))
    state["reward_factor_valid"].append(bool(valid))


def _append_terminal_padding(state: dict, terminal_obs: dict) -> None:
    _append_observation(state, terminal_obs, 0)
    state["actions"].append(torch.zeros(2, dtype=torch.float32))
    state["teacher_actions"].append(torch.zeros(2, dtype=torch.float32))
    state["behavior_actions"].append(torch.zeros(2, dtype=torch.float32))
    state["teacher_action_valid"].append(False)
    state["teacher_values"].append(0.0)
    state["teacher_value_valid"].append(False)
    state["behavior_policy_ids"].append(-1)
    state["behavior_policy_steps"].append(-1)
    state["behavior_values"].append(0.0)
    state["behavior_value_valid"].append(False)
    state["proposed_action_noise"].append(torch.zeros(2, dtype=torch.float32))
    state["residuals"].append(torch.zeros(2, dtype=torch.float32))
    state["action_saturated"].append(torch.zeros(2, dtype=torch.bool))
    _append_reward_labels(state, 0.0, False, {}, require_labels=False)
    state["expert_flags"].append(False)
    state["perturbed_flags"].append(False)
    state["noise_sigma"].append(torch.zeros(2, dtype=torch.float32))
    state["block_ids"].append(-1)
    if "event_kinds" in state:
        state["event_kinds"].append(EVENT_NONE)


def _hazard_context(masks: np.ndarray, speed: float) -> tuple[float | None, bool, bool]:
    """(distance_m, in_path, is_pedestrian) of the nearest BEV-rule hazard ahead, for the late-brake triggers.

    Uses the same rules as the CoC labels and the planner (safer/hazard_risk.py: the nearest of its candidates,
    as hazard_from_masks); is_pedestrian when that nearest hazard is a pedestrian (on / crossing the route or in the
    ego corridor). Any failure (missing modules, malformed frame) reports "no hazard" so collection never stops for it.
    """
    try:
        from safer.hazard_risk import hazard_details  # lazy: cv2 + label rules
    except Exception:
        return None, False, False
    try:
        cands = hazard_details(np.asarray(masks, dtype=np.uint8).reshape(15, 192, 192))["candidates"]
    except Exception:
        return None, False, False
    if not cands:
        return None, False, False
    distance, _speed, _decel, source, in_path = cands[0]
    return max(0.0, float(distance)), bool(in_path), source in ("rule_pedestrian", "corridor_pedestrian")


def _spawn_counts(vec_env, n: int) -> list[dict]:
    """Each worker's background population at the start of its current CARLA episode; {} when unavailable."""
    try:
        values = vec_env.get_attr("spawn_counts")
    except Exception:
        return [{} for _ in range(int(n))]
    return [dict(v or {}) for v in values]


def _light_context(masks: np.ndarray) -> float | None:
    """Distance (m) to the nearest traffic-light stop line ahead on the route core, or None.

    Evaluated lazily by the perturbation only at a hold trigger, so its cost is paid once per hold.
    """
    try:
        from coc_labels.features import raw_frame_features  # lazy: cv2 + label rules
        f = raw_frame_features(np.asarray(masks, dtype=np.uint8).reshape(15, 192, 192))
    except Exception:
        return None
    rows = [int(f.get(key, -1)) for key in ("red_row", "yellow_row", "green_row")]
    dists = [(151 - r) / 5.0 for r in rows if 0 <= r < 192]
    ahead = [d for d in dists if d >= -1.0]
    return min(ahead) if ahead else None


def _red_light_context(masks: np.ndarray) -> float | None:
    """Distance (m) to the nearest red or yellow traffic-light stop line ahead on the route core, or None."""
    try:
        from coc_labels.features import raw_frame_features  # lazy: cv2 + label rules
        f = raw_frame_features(np.asarray(masks, dtype=np.uint8).reshape(15, 192, 192))
    except Exception:
        return None
    rows = [int(f.get(key, -1)) for key in ("red_row", "yellow_row")]
    ahead = [d for d in ((151 - r) / 5.0 for r in rows if 0 <= r < 192) if d >= -1.0]
    return min(ahead) if ahead else None


def _event_context(state: dict, obs_batch: dict, env_index: int, teacher_action: np.ndarray) -> dict | None:
    """Trigger inputs for EpisodePerturbation.apply; None when events are disabled or PPO observations are absent."""
    perturbation = state["perturbation"]
    if not perturbation.events.enabled or "ppo_state" not in obs_batch:
        return None
    ppo_state = np.asarray(obs_batch["ppo_state"][env_index], dtype=np.float32).reshape(-1)
    speed = float(np.hypot(ppo_state[4], ppo_state[5])) if ppo_state.shape[0] >= 6 else 0.0
    teacher_acc = float(np.asarray(teacher_action, dtype=np.float32).reshape(-1)[0])
    context = {
        "speed": speed,
        "desired_speed": state.get("last_desired_speed"),
        "teacher_acc": teacher_acc,
        "hazard_m": None,
        "hazard_in_path": False,
        "hazard_is_pedestrian": False,
        # lazy: only evaluated at a hold trigger, to tell a traffic-light hold from a section hold
        "light_fn": (
            functools.partial(_light_context, obs_batch["ppo_birdview"][env_index])
            if "ppo_birdview" in obs_batch else None
        ),
        # lazy: only evaluated when a pedestrian event would otherwise fire
        "red_light_fn": (
            functools.partial(_red_light_context, obs_batch["ppo_birdview"][env_index])
            if "ppo_birdview" in obs_batch else None
        ),
    }
    # The BEV rules cost a few ms per frame: only run them when a late-brake trigger is otherwise possible.
    if perturbation.wants_hazard(speed, teacher_acc) and "ppo_birdview" in obs_batch:
        context["hazard_m"], context["hazard_in_path"], context["hazard_is_pedestrian"] = _hazard_context(
            obs_batch["ppo_birdview"][env_index], speed
        )
    return context


def _episode_tensors(state: dict) -> dict:
    payload = {
        "frames": torch.stack(state["frames"]),
        "actions": torch.stack(state["actions"]),
        "teacher_actions": torch.stack(state["teacher_actions"]),
        "behavior_actions": torch.stack(state["behavior_actions"]),
        "teacher_action_valid": torch.tensor(
            state["teacher_action_valid"], dtype=torch.bool
        ),
        "teacher_values": torch.tensor(state["teacher_values"], dtype=torch.float32),
        "teacher_value_valid": torch.tensor(
            state["teacher_value_valid"], dtype=torch.bool
        ),
        "behavior_policy_ids": torch.tensor(
            state["behavior_policy_ids"], dtype=torch.int64
        ),
        "behavior_policy_steps": torch.tensor(
            state["behavior_policy_steps"], dtype=torch.int64
        ),
        "behavior_values": torch.tensor(state["behavior_values"], dtype=torch.float32),
        "behavior_value_valid": torch.tensor(
            state["behavior_value_valid"], dtype=torch.bool
        ),
        "proposed_action_noise": torch.stack(state["proposed_action_noise"]),
        "residuals": torch.stack(state["residuals"]),
        "action_saturated": torch.stack(state["action_saturated"]),
        "rewards": torch.tensor(state["rewards"], dtype=torch.float32),
        "reward_factors": torch.stack(state["reward_factors"]),
        "reward_components": torch.stack(state["reward_components"]),
        "safety_events": torch.stack(state["safety_events"]),
        "reward_factor_valid": torch.tensor(state["reward_factor_valid"], dtype=torch.bool),
        "dones": torch.tensor(state["dones"], dtype=torch.bool),
        "expert_flags": torch.tensor(state["expert_flags"], dtype=torch.bool),
        "perturbed_flags": torch.tensor(state["perturbed_flags"], dtype=torch.bool),
        "noise_sigma": torch.stack(state["noise_sigma"]),
        "block_ids": torch.tensor(state["block_ids"], dtype=torch.int64),
        "states": torch.stack(state["states"]),
        "obj_cls": state["obj_cls"],
        "obj_xy": state["obj_xy"],
        "event_kind": torch.tensor(
            state.get("event_kinds") or [EVENT_NONE] * len(state["actions"]), dtype=torch.int8
        ),
    }
    if state["ppo_birdviews"] or state["ppo_states"]:
        if len(state["ppo_birdviews"]) != len(state["frames"]):
            raise RuntimeError("PPO birdview rows do not align with episode frames")
        if len(state["ppo_states"]) != len(state["frames"]):
            raise RuntimeError("PPO state rows do not align with episode frames")
        payload["ppo_birdview"] = torch.stack(state["ppo_birdviews"])
        payload["ppo_state"] = torch.stack(state["ppo_states"])
    return payload


def _build_vec_env(
    *,
    suite_configs: list[dict],
    suite_indices: list[int],
    ports: list[int],
    observation_config: dict,
    reward_config: dict,
    terminal_config: dict,
    completed: set[tuple[int, int]],
    episode_stop: int | None,
    episode_start: int,
    policy_source: str,
    seed: int,
    start_method: str | None,
    episode_slot_offsets: dict[int, int] | None = None,
    worker_log_dir: str | Path | None = None,
    crossing_config: dict | None = None,
):
    from stable_baselines3.common.vec_env import SubprocVecEnv

    env_functions = []
    episode_slot_offsets = episode_slot_offsets or {}
    for local_index, suite_index in enumerate(suite_indices):
        first_episode = _next_missing(
            completed,
            suite_index,
            episode_stop,
            episode_start,
        )
        first_episode += int(episode_slot_offsets.get(int(suite_index), 0))
        env_functions.append(
            functools.partial(
                make_collection_env,
                copy.deepcopy(suite_configs[suite_index]),
                ports[local_index],
                copy.deepcopy(observation_config),
                copy.deepcopy(reward_config),
                copy.deepcopy(terminal_config),
                int(seed + 10007 * suite_index),
                int(suite_index),
                int(max(0, first_episode)),
                policy_source,
                MAX_OBJECT_TARGETS,
                worker_log_dir,
                copy.deepcopy(crossing_config),
            )
        )
    vec_env = None
    try:
        vec_env = SubprocVecEnv(env_functions, start_method=start_method)
        worker_map = " | ".join(
            f"suite={suite_index} port={port} pid={process.pid}"
            for suite_index, port, process in zip(
                suite_indices,
                ports,
                vec_env.processes,
            )
        )
        print(f"[mixed_roach] Vector workers started: {worker_map}", flush=True)
        observations = vec_env.reset()
        tasks = [int(value) for value in vec_env.get_attr("current_task_index")]
        return vec_env, observations, tasks
    except BaseException:
        # SubprocVecEnv does not clean up workers when construction/reset fails.
        # In particular, a libcarla segfault is observed by the parent as EOF.
        force_close_subproc_vec_env(vec_env)
        raise


def _collect_wave(
    *,
    args: argparse.Namespace,
    config: dict,
    suite_configs: list[dict],
    suite_indices: list[int],
    writer: DatasetWriter,
    ppo_expert: RoachPpoExpert | None,
    ppo_bank: RoachPpoBank | None,
    manager: CarlaProcessManager,
    progress: tqdm,
    episode_start: int = 0,
    episode_stop: int | None = None,
    behavior_policy_id: int = -1,
) -> None:
    policy_source = str(config["policy_source"])
    policy_source_id = {"ppo": 0, "ppo_bank": 2}[policy_source]
    transition_limited = int(config.get("target_transitions_total", 0)) > 0
    max_segment_steps = int(config.get("max_episode_steps", 0))
    storage_chunk_steps = int(config.get("storage_chunk_steps", 0))
    if max_segment_steps < 0:
        raise ValueError("max_episode_steps must be non-negative")
    if storage_chunk_steps < 0:
        raise ValueError("storage_chunk_steps must be non-negative")
    episodes_per_suite = int(config.get("episodes_per_suite", 0))
    episode_index_offset = int(config.get("episode_index_offset", 0))
    episode_start = int(episode_start)
    if transition_limited:
        # unbounded episode numbers from the offset (0 unless one part of a split collection)
        episode_start = episode_index_offset
        episode_stop = None
    else:
        episode_index_stop = episode_index_offset + episodes_per_suite
        episode_stop = (
            episode_index_stop if episode_stop is None else int(episode_stop)
        )
        if not (
            episode_index_offset
            <= episode_start
            <= episode_stop
            <= episode_index_stop
        ):
            raise ValueError(
                "invalid collection episode range: "
                f"start={episode_start}, stop={episode_stop}, "
                f"valid_range=[{episode_index_offset},{episode_index_stop})"
            )
    if policy_source == "ppo_bank" and behavior_policy_id < 0:
        raise ValueError("PPO-bank collection requires a fixed behavior policy ID")
    noise_config = NoiseConfig(**config.get("noise", {}))
    event_config = EventConfig(**config.get("events", {}))
    completed = writer.completed()
    behavior_step_counts = writer.behavior_steps_by_suite_policy()
    if policy_source == "ppo_bank":
        target_rows = config.get("behavior_policy_transition_targets_by_suite", ())
        if not 0 <= int(behavior_policy_id) < len(target_rows):
            raise RuntimeError(
                f"missing transition target for behavior policy {behavior_policy_id}"
            )
        target_transitions_by_suite = {
            suite: int(target_rows[int(behavior_policy_id)][suite])
            for suite in range(len(suite_configs))
        }
        completed_steps = {
            suite: int(
                behavior_step_counts.get(suite, {}).get(int(behavior_policy_id), 0)
            )
            for suite in range(len(suite_configs))
        }
    else:
        configured_targets = config.get("target_transitions_by_suite")
        if configured_targets is None:
            per_suite = int(config.get("target_transitions_per_suite", 0))
            configured_targets = [per_suite] * len(suite_configs)
        if len(configured_targets) != len(suite_configs):
            raise RuntimeError("transition targets do not align with suite count")
        target_transitions_by_suite = {
            suite: int(configured_targets[suite])
            for suite in range(len(suite_configs))
        }
        completed_steps = writer.completed_steps_by_suite()
    fingerprints = writer.fingerprints()

    def target_for_suite(suite_index: int) -> int:
        return int(target_transitions_by_suite.get(int(suite_index), 0))

    def suite_has_work(suite_index: int) -> bool:
        return _suite_has_work(
            completed,
            completed_steps,
            suite_index,
            episode_stop,
            target_for_suite(suite_index),
            episode_start,
        )

    if not any(
        suite_has_work(suite)
        for suite in suite_indices
    ):
        return
    active_suites: list[int] = []
    ports: list[int] = []
    observation_config = build_observation_config(
        _resolve(config["dreamer_obs_yaml"]),
        include_ppo=(policy_source in {"ppo", "ppo_bank"}),
    )
    reward_config = {
        "hero": {"entry_point": "reward.valeo_action:ValeoAction", "kwargs": {}}
    }
    terminal_config = {
        "hero": {
            "entry_point": "terminal.valeo_no_det_px:ValeoNoDetPx",
            "kwargs": {"eval_mode": False},
        }
    }

    vec_env = None
    states = []
    restart_streak = 0
    total_restarts = 0
    stable_vec_steps = 0
    episode_slot_offsets = {int(suite): 0 for suite in suite_indices}

    def start_group():
        nonlocal vec_env, states, active_suites, ports
        active_suites = [
            suite for suite in suite_indices
            if suite_has_work(suite)
        ]
        ports = [
            int(args.base_port) + i * int(args.port_stride)
            for i in range(len(active_suites))
        ]
        if not active_suites:
            vec_env = None
            states = []
            return None
        assignments = []
        for local_index, suite_index in enumerate(active_suites):
            town = suite_configs[suite_index].get("env_configs", {}).get(
                "carla_map",
                f"suite_{suite_index}",
            )
            episode_index = _next_missing(
                completed,
                suite_index,
                episode_stop,
                episode_start,
            )
            task_slot = episode_index + int(
                episode_slot_offsets.get(int(suite_index), 0)
            )
            assignments.append(
                f"suite={suite_index} town={town} port={ports[local_index]} "
                f"episode={episode_index} task_slot={task_slot}"
            )
        progress.write(
            "[mixed_roach] Starting CARLA wave: " + " | ".join(assignments)
        )
        manager.wait_ports_free(ports, timeout=float(args.port_release_timeout))
        for port in ports:
            manager.start(port)
        manager.wait_ready(ports, timeout=float(args.ready_timeout))
        vec_env, observations, tasks = _build_vec_env(
            suite_configs=suite_configs,
            suite_indices=active_suites,
            ports=ports,
            observation_config=observation_config,
            reward_config=reward_config,
            terminal_config=terminal_config,
            completed=completed,
            episode_stop=episode_stop,
            episode_start=episode_start,
            policy_source=policy_source,
            seed=(
                int(config["seed"])
                + 1000003 * max(0, int(behavior_policy_id))
                # A wave restarted after a failure must not replay the same random draws: with the same seed it
                # spawns the same walkers and repeats a deterministic crash (a segfault in the walkers' navigation
                # then recurs at every restart), and the replayed episodes are thrown away as duplicates.
                + 7919 * int(total_restarts)
            ),
            start_method=args.vec_start_method,
            episode_slot_offsets=episode_slot_offsets,
            worker_log_dir=Path(config["output_root"]) / ".worker_logs",
            crossing_config=config.get("crossing"),
        )
        ready = []
        for local_index, suite_index in enumerate(active_suites):
            town = suite_configs[suite_index].get("env_configs", {}).get(
                "carla_map",
                f"suite_{suite_index}",
            )
            ready.append(
                f"suite={suite_index} town={town} port={ports[local_index]} "
                f"task={tasks[local_index]}"
            )
        progress.write(
            "[mixed_roach] CARLA wave environments ready: " + " | ".join(ready)
        )
        states = []
        for local_index, suite_index in enumerate(active_suites):
            episode_index = _next_missing(
                completed,
                suite_index,
                episode_stop,
                episode_start,
            )
            state = _new_state(
                suite_index,
                episode_index,
                suite_configs[suite_index]["env_configs"].get("carla_map", f"suite_{suite_index}"),
                policy_source_id,
                noise_config,
                int(config["seed"]),
                behavior_policy_id=(
                    behavior_policy_id if policy_source == "ppo_bank" else -1
                ),
                event_config=event_config,
            )
            if state["behavior_policy_id"] >= 0:
                state["behavior_policy_step"] = ppo_bank.step_for_id(
                    state["behavior_policy_id"]
                )
            state["task_index"] = tasks[local_index]
            states.append(state)
        for state, counts in zip(states, _spawn_counts(vec_env, len(states))):
            state["spawn_counts"] = counts
        return observations

    def failure_status() -> tuple[list[int], str]:
        failed_suites = []
        worker_status = []
        processes = list(getattr(vec_env, "processes", ()))
        for local_index, suite_index in enumerate(active_suites):
            exitcode = (
                processes[local_index].exitcode
                if local_index < len(processes)
                else None
            )
            worker_status.append(f"suite={suite_index}:exit={exitcode}")
            if exitcode is not None:
                failed_suites.append(int(suite_index))
        carla_status = []
        for port in ports:
            process = manager.procs.get(int(port))
            carla_status.append(
                f"port={port}:exit={None if process is None else process.poll()}"
            )
        if not failed_suites:
            failed_suites = [
                int(suite) for suite in active_suites
                if suite_has_work(suite)
            ]
        return failed_suites, (
            f"workers=[{', '.join(worker_status)}] "
            f"carla=[{', '.join(carla_status)}]"
        )

    def register_restart(reason: BaseException, phase: str) -> None:
        nonlocal vec_env, restart_streak, total_restarts, stable_vec_steps
        failed_suites, status = failure_status()
        restart_streak += 1
        total_restarts += 1
        if restart_streak > int(args.max_restarts):
            raise RuntimeError(
                f"wave {active_suites} exceeded {args.max_restarts} consecutive "
                f"restarts (total_restarts={total_restarts}); {status}"
            ) from reason
        for suite_index in failed_suites:
            episode_slot_offsets[suite_index] += 1
        progress.write(
            f"[mixed_roach] {phase} failure ({type(reason).__name__}: {reason}); "
            f"restarting wave={active_suites} "
            f"attempt={restart_streak}/{args.max_restarts} total={total_restarts}; "
            f"advance_task_for={failed_suites}; {status}. "
            "Completed episodes are preserved; live partial episodes are discarded."
        )

    def stop_group() -> None:
        nonlocal vec_env, stable_vec_steps
        old_ports = list(ports)
        force_close_subproc_vec_env(vec_env)
        vec_env = None
        manager.stop_all()
        if old_ports:
            manager.wait_ports_free(
                old_ports,
                timeout=float(args.port_release_timeout),
            )
        stable_vec_steps = 0

    def start_group_resilient():
        """Start/reset a wave, retrying transient CARLA and worker failures."""
        while True:
            try:
                return start_group()
            except RECOVERABLE_START_ERRORS as exc:
                register_restart(exc, "startup")
                stop_group()
                time.sleep(float(args.restart_backoff))

    def restart_group(reason: BaseException):
        register_restart(reason, "worker")
        stop_group()
        time.sleep(float(args.restart_backoff))
        return start_group_resilient()

    def reconfigure_group():
        """Drop suites that reached quota instead of stepping idle workers."""
        nonlocal vec_env, stable_vec_steps
        old_suites = list(active_suites)
        stop_group()
        observations = start_group_resilient()
        progress.write(
            f"[mixed_roach] wave shrunk after completed suite quota: "
            f"{old_suites} -> {active_suites}"
        )
        return observations

    try:
        obs_batch = start_group_resilient()
        if obs_batch is None:
            return
        start_time = time.perf_counter()
        live_steps = 0
        print(
            f"[mixed_roach] wave active suites={active_suites} ports={ports} "
            f"policy={policy_source} behavior_policy_id={behavior_policy_id} "
            f"episode_range={'unbounded' if episode_stop is None else f'[{episode_start},{episode_stop})'} "
            "terminal=valeo_no_det_px(eval_mode=False) "
            f"segment_cap={max_segment_steps or 'off'} "
            f"storage_chunk={storage_chunk_steps or 'off'} "
            "(no timeout/route reset; failures=-1; safety also subtracts speed)",
            flush=True,
        )
        while any(
            suite_has_work(suite)
            for suite in active_suites
        ):
            if policy_source in {"ppo", "ppo_bank"}:
                if ppo_expert is None:
                    raise RuntimeError("PPO policy source selected without a loaded PPO expert")
                teacher_actions, teacher_values = ppo_expert.actions_and_values(
                    obs_batch["ppo_birdview"],
                    obs_batch["ppo_state"],
                )
                if policy_source == "ppo_bank":
                    if ppo_bank is None:
                        raise RuntimeError(
                            "PPO-bank source selected without behavior policies"
                        )
                    behavior_actions, behavior_values = ppo_bank.actions_and_values(
                        obs_batch["ppo_birdview"],
                        obs_batch["ppo_state"],
                        np.asarray(
                            [state["behavior_policy_id"] for state in states],
                            dtype=np.int64,
                        ),
                    )
                else:
                    behavior_actions = teacher_actions
                    behavior_values = teacher_values
                behavior_is_expert = policy_source == "ppo"
                teacher_value_valid = True
                behavior_value_valid = True

            executed_actions = np.zeros_like(teacher_actions, dtype=np.float32)
            for local_index, state in enumerate(states):
                suite_index = state["suite_index"]
                if not suite_has_work(suite_index):
                    executed_actions[local_index] = np.array([-1.0, 0.0], np.float32)
                    continue
                executed, perturbation_info = state["perturbation"].apply(
                    behavior_actions[local_index],
                    teacher_action=teacher_actions[local_index],
                    context=_event_context(
                        state, obs_batch, local_index, teacher_actions[local_index]
                    ),
                )
                executed_actions[local_index] = executed
                _append_observation(state, obs_batch, local_index)
                _append_action(
                    state,
                    executed,
                    perturbation_info,
                    behavior_action=behavior_actions[local_index],
                    teacher_action=teacher_actions[local_index],
                    behavior_is_expert=behavior_is_expert,
                    teacher_value=float(teacher_values[local_index]),
                    teacher_value_valid=teacher_value_valid,
                    behavior_value=float(behavior_values[local_index]),
                    behavior_value_valid=behavior_value_valid,
                )

            try:
                next_obs, rewards, dones, infos = vec_env.step(executed_actions)
            except RECOVERABLE_VEC_ERRORS as exc:
                obs_batch = restart_group(exc)
                continue
            stable_vec_steps += 1
            if stable_vec_steps >= int(args.restart_stability_steps):
                restart_streak = 0
            live_steps += sum(
                suite_has_work(state["suite_index"])
                for state in states
            )
            any_finished = False
            finished_indices: set[int] = set()
            segment_truncated_indices: set[int] = set()
            storage_flushed_indices: set[int] = set()
            for local_index, state in enumerate(states):
                suite_index = state["suite_index"]
                if not suite_has_work(suite_index):
                    continue
                _append_reward_labels(
                    state,
                    float(rewards[local_index]),
                    bool(dones[local_index]),
                    infos[local_index],
                )
                crossing = infos[local_index].get("crossing")
                if crossing:                    # a scripted pedestrian starts to cross after this transition
                    state["crossings"].append({**crossing, "row": len(state["rewards"]) - 1})
                quota = target_for_suite(suite_index)
                quota_truncated = bool(
                    not bool(dones[local_index])
                    and quota > 0
                    and completed_steps.get(suite_index, 0)
                    + len(state["rewards"])
                    >= quota
                )
                segment_truncated = bool(
                    not bool(dones[local_index])
                    and not quota_truncated
                    and max_segment_steps > 0
                    and len(state["rewards"]) >= max_segment_steps
                )
                storage_flushed = bool(
                    not bool(dones[local_index])
                    and not quota_truncated
                    and not segment_truncated
                    and storage_chunk_steps > 0
                    and len(state["rewards"]) >= storage_chunk_steps
                )
                nonterminal_truncated = (
                    quota_truncated or segment_truncated or storage_flushed
                )
                if not bool(dones[local_index]) and not nonterminal_truncated:
                    continue
                any_finished = True
                finished_indices.add(local_index)
                if segment_truncated:
                    segment_truncated_indices.add(local_index)
                if storage_flushed:
                    storage_flushed_indices.add(local_index)
                if nonterminal_truncated:
                    terminal_obs = {
                        key: np.asarray(value)[local_index]
                        for key, value in next_obs.items()
                    }
                else:
                    terminal_obs = infos[local_index].get("terminal_observation")
                    if terminal_obs is None:
                        raise RuntimeError(
                            f"suite {suite_index} ended without terminal_observation"
                        )
                # Dict VecEnv returns terminal observations without a batch axis.
                terminal_batched = {
                    key: np.asarray(value)[None]
                    for key, value in terminal_obs.items()
                }
                _append_terminal_padding(state, terminal_batched)
                tensors = _episode_tensors(state)
                if not nonterminal_truncated and bool(infos[local_index].get("timeout", False)):
                    episode_stat = infos[local_index].get("episode_stat")
                    if not isinstance(episode_stat, dict):
                        raise RuntimeError(
                            f"suite {suite_index} episode {state['episode_index']} "
                            "timed out without native ROACH episode_stat"
                        )
                fingerprint = trajectory_fingerprint(
                    state["map"],
                    tensors["frames"],
                    tensors["states"],
                    tensors["actions"],
                )
                if fingerprint in fingerprints:
                    if nonterminal_truncated:
                        raise RuntimeError(
                            f"truncated segment for suite={suite_index} duplicated an "
                            "existing trajectory"
                        )
                    progress.write(
                        f"[mixed_roach] rejected duplicate initial trajectory "
                        f"suite={suite_index} episode={state['episode_index']} "
                        f"task={state['task_index']}"
                    )
                else:
                    writer.save_episode(
                        suite_index=suite_index,
                        episode_index=state["episode_index"],
                        task_index=int(infos[local_index].get("task_index", state["task_index"])),
                        map_name=state["map"],
                        policy_source_id=policy_source_id,
                        fingerprint=fingerprint,
                        episode_stat=(
                            {
                                "collector_truncated": True,
                                "collector_quota_truncated": bool(quota_truncated),
                                "collector_segment_truncated": bool(segment_truncated),
                                "collector_storage_flush": bool(storage_flushed),
                            }
                            if nonterminal_truncated
                            else infos[local_index].get("episode_stat", {})
                        ),
                        quota_truncated=nonterminal_truncated,
                        spawn_counts=state.get("spawn_counts"),
                        crossings=state.get("crossings"),
                        **tensors,
                    )
                    completed.add((suite_index, state["episode_index"]))
                    transition_count = len(state["rewards"]) - 1
                    previous_completed_steps = completed_steps.get(suite_index, 0)
                    completed_steps[suite_index] = (
                        previous_completed_steps + transition_count
                    )
                    saved_policy_id = int(state["behavior_policy_id"])
                    if saved_policy_id >= 0:
                        suite_counts = behavior_step_counts.setdefault(suite_index, {})
                        suite_counts[saved_policy_id] = (
                            suite_counts.get(saved_policy_id, 0)
                            + transition_count
                        )
                    fingerprints.add(fingerprint)
                    episode_slot_offsets[suite_index] = 0
                    restart_streak = 0
                    if quota > 0:
                        progress.update(
                            min(
                                completed_steps[suite_index],
                                quota,
                            )
                            - min(
                                previous_completed_steps,
                                quota,
                            )
                        )
                    else:
                        progress.update(1)
                    progress.set_postfix(
                        benchmark=config["benchmark"],
                        suite=suite_index,
                        steps=len(state["rewards"]) - 1,
                    )

            if any_finished:
                remaining_suites = [
                    suite for suite in active_suites
                    if suite_has_work(suite)
                ]
                if remaining_suites != active_suites:
                    obs_batch = reconfigure_group()
                    if obs_batch is None:
                        break
                    continue
                if segment_truncated_indices:
                    try:
                        reset_indices = sorted(segment_truncated_indices)
                        reset_results = vec_env.env_method(
                            "reset", indices=reset_indices
                        )
                    except RECOVERABLE_VEC_ERRORS as exc:
                        obs_batch = restart_group(exc)
                        continue
                    for local_index, reset_result in zip(
                        reset_indices, reset_results
                    ):
                        reset_obs = (
                            reset_result[0]
                            if isinstance(reset_result, tuple)
                            and len(reset_result) == 2
                            and isinstance(reset_result[0], dict)
                            else reset_result
                        )
                        if not isinstance(reset_obs, dict):
                            raise RuntimeError(
                                "collector truncation reset did not return a "
                                f"dict observation: {type(reset_obs).__name__}"
                            )
                        for key, value in reset_obs.items():
                            next_obs[key][local_index] = np.asarray(value)
                try:
                    current_tasks = [
                        int(value) for value in vec_env.get_attr("current_task_index")
                    ]
                except RECOVERABLE_VEC_ERRORS as exc:
                    obs_batch = restart_group(exc)
                    continue
                current_spawns = _spawn_counts(vec_env, len(states))
                for local_index, old_state in enumerate(states):
                    suite_index = old_state["suite_index"]
                    if local_index not in finished_indices:
                        continue
                    next_episode = _next_missing(
                        completed,
                        suite_index,
                        episode_stop,
                        episode_start,
                    )
                    states[local_index] = _new_state(
                        suite_index,
                        next_episode,
                        old_state["map"],
                        policy_source_id,
                        noise_config,
                        int(config["seed"]),
                        behavior_policy_id=(
                            behavior_policy_id if policy_source == "ppo_bank" else -1
                        ),
                        event_config=event_config,
                    )
                    if states[local_index]["behavior_policy_id"] >= 0:
                        states[local_index]["behavior_policy_step"] = (
                            ppo_bank.step_for_id(
                                states[local_index]["behavior_policy_id"]
                            )
                        )
                    if local_index in storage_flushed_indices:
                        states[local_index]["perturbation"] = old_state["perturbation"]
                        # the same CARLA episode continues in a new storage segment
                        states[local_index]["spawn_counts"] = old_state.get("spawn_counts", {})
                    else:
                        states[local_index]["spawn_counts"] = current_spawns[local_index]
                    states[local_index]["task_index"] = current_tasks[local_index]

            obs_batch = next_obs
            if int(args.log_every_steps) > 0 and live_steps % int(args.log_every_steps) < len(states):
                elapsed = max(1e-6, time.perf_counter() - start_time)
                progress.write(
                    f"[mixed_roach] wave={active_suites} live_steps={live_steps} "
                    f"steps/s={live_steps / elapsed:.2f} completed={len(completed)}"
                )
    finally:
        force_close_subproc_vec_env(vec_env)
        manager.stop_all()
        try:
            manager.wait_ports_free(ports, timeout=float(args.port_release_timeout))
        except RuntimeError as exc:
            print(f"[mixed_roach] warning: {exc}", flush=True)


def collect(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    # one collector YAML split over several collector processes (a collector steps its CARLA servers in
    # turn and makes ~11-14 transitions/s whether it has 2 or 4 of them): each process takes a part with its own
    # folder, seed, transition target and episode numbers, so that the parts never share an episode key
    for key in ("output_root", "seed", "target_transitions_total", "episode_index_offset", "wave_size"):
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    config["suite_yaml"] = _resolve(config["suite_yaml"])
    config["dreamer_obs_yaml"] = _resolve(config["dreamer_obs_yaml"])
    config["output_root"] = _resolve(config["output_root"])
    config.setdefault("seed", 2027)
    config.setdefault("wave_size", 4)
    config.setdefault("episode_index_offset", 0)
    config.setdefault("noise", {})
    suite_configs = load_suite_yaml(config["suite_yaml"])
    config["num_suites"] = len(suite_configs)
    config["frame_stride"] = 1
    config["image_shape"] = [1, 96, 96]
    config["state_dim"] = 6
    config["collector_config"] = config.pop("_config_path")
    config["suite_sha256"] = _sha256_file(config["suite_yaml"])
    config["dreamer_obs_sha256"] = _sha256_file(config["dreamer_obs_yaml"])

    policy_source = str(config["policy_source"])
    if policy_source not in {"ppo", "ppo_bank"}:
        raise ValueError("policy_source must be ppo or ppo_bank")
    config["store_ppo_observations"] = policy_source in {"ppo", "ppo_bank"}
    config["ppo_birdview_shape"] = [15, 192, 192]
    config["ppo_birdview_storage"] = PPO_BIRDVIEW_BITPACK_ENCODING
    config["ppo_state_dim"] = 6
    target_total = int(config.get("target_transitions_total", 0))
    if policy_source == "ppo_bank":
        episodes_per_policy = int(config.get("episodes_per_policy_per_suite", 0))
        if target_total <= 0 and episodes_per_policy <= 0:
            raise ValueError(
                "episode-limited PPO-bank collection requires "
                "episodes_per_policy_per_suite"
            )
        episode_index_offset = int(config.get("episode_index_offset", 0))
        if episode_index_offset < 0:
            raise ValueError("episode_index_offset must be non-negative")
    elif target_total <= 0 and int(config.get("episodes_per_suite", 0)) <= 0:
        raise ValueError("episode-limited collection requires episodes_per_suite")
    if args.behavior_policy_steps and args.append_behavior_policy_step is not None:
        raise ValueError(
            "use either --behavior_policy_steps or "
            "--append_behavior_policy_step, not both"
        )
    if args.behavior_policy_steps:
        if policy_source != "ppo_bank":
            raise ValueError(
                "--behavior_policy_steps is only valid for policy_source=ppo_bank"
            )
        config["behavior_policy_steps"] = [
            int(value) for value in args.behavior_policy_steps
        ]
    elif args.append_behavior_policy_step is not None:
        if policy_source != "ppo_bank":
            raise ValueError(
                "--append_behavior_policy_step is only valid for "
                "policy_source=ppo_bank"
            )
        if target_total > 0:
            raise ValueError(
                "transition-limited PPO-bank collection does not use episode-block "
                "append; add the checkpoint to behavior_policy_steps instead"
            )
        behavior_steps, behavior_counts = _append_behavior_policy_step(
            config,
            int(args.append_behavior_policy_step),
            int(args.append_episodes_per_suite),
        )
        config["behavior_policy_steps"] = behavior_steps
        config["behavior_policy_episode_counts"] = behavior_counts
    noise_config = NoiseConfig(**config["noise"])
    noise_config.validate()
    config["noise"] = noise_config.to_dict()
    event_config = EventConfig(**config.get("events", {}))
    event_config.validate()
    config["events"] = event_config.to_dict()
    if config.get("crossing") is not None:          # only then, so older configurations keep their manifests
        crossing_config = CrossingConfig(**config["crossing"])
        crossing_config.validate()
        config["crossing"] = crossing_config.to_dict()

    ppo_checkpoint = None
    if policy_source in {"ppo", "ppo_bank"}:
        if args.ppo_ckpt:
            ppo_checkpoint = Path(args.ppo_ckpt).expanduser().resolve()
        else:
            ppo_checkpoint = download_roach_checkpoint(
                args.ppo_wandb_run,
                Path(args.ppo_cache_dir).expanduser().resolve(),
                args.ppo_wandb_step,
            )
        if not ppo_checkpoint.is_file():
            raise FileNotFoundError(ppo_checkpoint)
        config["policy_implementation"] = (
            "roach_ppo_intermediate_behavior_final_teacher_v1"
            if policy_source == "ppo_bank"
            else "roach_ppo_deterministic_v1"
        )
        config["policy_checkpoint_sha256"] = _sha256_file(ppo_checkpoint)
    else:
        config["policy_implementation"] = "roach_lbc_roaming_rule_v1"
        config["policy_checkpoint_sha256"] = ""

    ppo_bank = None
    if policy_source == "ppo_bank":
        behavior_steps = [int(value) for value in config["behavior_policy_steps"]]
        behavior_dir = Path(
            args.behavior_policy_dir or config["behavior_policy_dir"]
        ).expanduser()
        if not behavior_dir.is_absolute():
            behavior_dir = (ROOT / behavior_dir).resolve()
        behavior_checkpoints = [
            behavior_dir / f"policy_{step:09d}.pt"
            for step in behavior_steps
        ]
        missing = [path for path in behavior_checkpoints if not path.is_file()]
        if missing:
            detail = "\n  ".join(str(path) for path in missing)
            raise FileNotFoundError(
                "missing intermediate ROACH PPO checkpoints:\n  " + detail
            )
        config["behavior_policy_steps"] = behavior_steps
        behavior_counts = None
        if target_total <= 0:
            behavior_counts = [
                int(value)
                for value in config.get(
                    "behavior_policy_episode_counts",
                    [episodes_per_policy] * len(behavior_steps),
                )
            ]
            if len(behavior_counts) != len(behavior_steps):
                raise ValueError(
                    "behavior_policy_episode_counts must align with "
                    "behavior_policy_steps"
                )
            if any(value <= 0 for value in behavior_counts):
                raise ValueError("behavior-policy episode counts must be positive")
            config["behavior_policy_episode_counts"] = behavior_counts
        config["behavior_policy_checkpoints"] = [
            str(path.resolve()) for path in behavior_checkpoints
        ]
        config["behavior_policy_checkpoint_sha256"] = [
            _sha256_file(path) for path in behavior_checkpoints
        ]
        print(
            "[mixed_roach] Loading intermediate ROACH PPO behavior bank: "
            + ", ".join(f"{step / 1e6:g}M" for step in behavior_steps),
            flush=True,
        )
        ppo_bank = RoachPpoBank(behavior_checkpoints, device=args.device)
        actual_steps = list(map(int, ppo_bank.steps))
        if actual_steps != behavior_steps:
            print(
                "[mixed_roach] Note: checkpoint payload steps differ from milestone "
                f"filenames: requested={behavior_steps}, actual={actual_steps}",
                flush=True,
            )
        if target_total > 0:
            policy_weights = config.get("behavior_policy_weights")
            if policy_weights:
                # Unequal shares per behaviour policy (e.g. the expert as one bank entry with a larger share).
                if len(policy_weights) != len(behavior_steps):
                    raise ValueError("behavior_policy_weights must align with behavior_policy_steps")
                policy_targets = _split_transition_quota_weighted(
                    target_total, [float(w) for w in policy_weights]
                )
                config["behavior_policy_weights"] = [float(w) for w in policy_weights]
            else:
                policy_targets = _split_transition_quota(
                    target_total,
                    len(behavior_steps),
                )
            policy_suite_targets = [
                _split_transition_quota(target, len(suite_configs))
                for target in policy_targets
            ]
            config["behavior_policy_transition_targets"] = policy_targets
            config["behavior_policy_transition_targets_by_suite"] = (
                policy_suite_targets
            )
            config["collector_semantics"] = (
                "ppo_policy_blocks_transition_quota_v1"
            )
        else:
            config["episodes_per_suite"] = sum(behavior_counts)
            config["collector_semantics"] = "ppo_policy_blocks_episode_quota_v1"
        config.pop("target_transitions_per_suite", None)

    if policy_source != "ppo_bank" and target_total > 0:
        config["target_transitions_by_suite"] = _split_transition_quota(
            target_total,
            len(suite_configs),
        )

    writer = DatasetWriter(
        Path(config["output_root"]),
        config,
        metadata_every=int(args.metadata_every),
    )
    if target_total > 0:
        planned = target_total
        if policy_source == "ppo_bank":
            completed_by_suite_policy = writer.behavior_steps_by_suite_policy()
            completed_count = sum(
                min(
                    int(
                        completed_by_suite_policy.get(suite, {}).get(policy_id, 0)
                    ),
                    int(
                        config["behavior_policy_transition_targets_by_suite"]
                        [policy_id][suite]
                    ),
                )
                for policy_id in range(len(config["behavior_policy_steps"]))
                for suite in range(len(suite_configs))
            )
        else:
            completed_by_suite = writer.completed_steps_by_suite()
            completed_count = sum(
                min(
                    int(completed_by_suite.get(suite, 0)),
                    int(config["target_transitions_by_suite"][suite]),
                )
                for suite in range(len(suite_configs))
            )
        progress_unit = "step"
    else:
        planned = len(suite_configs) * int(config["episodes_per_suite"])
        completed_count = len(writer.completed())
        progress_unit = "ep"
    progress = tqdm(
        total=planned,
        initial=completed_count,
        desc=f"{config['benchmark']} mixed-quality",
        unit=progress_unit,
        dynamic_ncols=True,
    )

    ppo_expert = None
    if policy_source in {"ppo", "ppo_bank"}:
        print(f"[mixed_roach] Loading ROACH PPO expert from {ppo_checkpoint}", flush=True)
        ppo_expert = RoachPpoExpert(ppo_checkpoint, device=args.device)

    manager = CarlaProcessManager(
        carla_sh_path=args.carla_sh_path,
        log_dir=Path(config["output_root"]) / ".carla_logs",
        fps=args.carla_fps,
        quality=args.carla_quality,
        nullrhi=args.carla_nullrhi,
        cuda_device=args.carla_cuda_device,
        extra_args=args.carla_extra_args,
    )
    if args.kill_running:
        manager.kill_stale_servers()
    try:
        wave_size = int(config["wave_size"])
        if target_total > 0 and ppo_bank is None:
            collection_blocks = [(-1, 0, None)]
        elif target_total > 0:
            collection_blocks = [
                (policy_id, 0, None)
                for policy_id in range(len(ppo_bank))
            ]
        elif ppo_bank is None:
            collection_blocks = [(-1, 0, int(config["episodes_per_suite"]))]
        else:
            collection_blocks = [
                (
                    policy_id,
                    *_policy_episode_range(
                        policy_id,
                        episodes_per_policy,
                        episode_index_offset,
                        behavior_counts,
                    ),
                )
                for policy_id in range(len(ppo_bank))
            ]
        for behavior_policy_id, episode_start, episode_stop in collection_blocks:
            if behavior_policy_id >= 0:
                block_episodes = (
                    None if episode_stop is None else episode_stop - episode_start
                )
                quota_text = (
                    f"max_transitions={config['behavior_policy_transition_targets'][behavior_policy_id]}"
                    if target_total > 0
                    else f"episodes/suite={block_episodes}"
                )
                print(
                    "[mixed_roach] Collecting behavior-policy block "
                    f"{behavior_policy_id + 1}/{len(ppo_bank)}: "
                    f"step={ppo_bank.step_for_id(behavior_policy_id)} "
                    f"{quota_text} "
                    f"global_episode_range="
                    f"{'unbounded' if episode_stop is None else f'[{episode_start},{episode_stop})'}",
                    flush=True,
                )
            for wave_start in range(0, len(suite_configs), wave_size):
                wave = list(
                    range(
                        wave_start,
                        min(len(suite_configs), wave_start + wave_size),
                    )
                )
                _collect_wave(
                    args=args,
                    config=config,
                    suite_configs=suite_configs,
                    suite_indices=wave,
                    writer=writer,
                    ppo_expert=ppo_expert,
                    ppo_bank=ppo_bank,
                    manager=manager,
                    progress=progress,
                    episode_start=episode_start,
                    episode_stop=episode_stop,
                    behavior_policy_id=behavior_policy_id,
                )
            if behavior_policy_id >= 0:
                transition_counts = writer.behavior_steps_by_suite_policy()
                completed_transitions = sum(
                    transition_counts.get(suite_index, {}).get(
                        behavior_policy_id,
                        0,
                    )
                    for suite_index in range(len(suite_configs))
                )
                transition_targets = config.get(
                    "behavior_policy_transition_targets",
                )
                if transition_targets is not None:
                    summary = (
                        f"transitions={completed_transitions}/"
                        f"{int(transition_targets[behavior_policy_id])}"
                    )
                else:
                    completed = writer.completed()
                    completed_episodes = sum(
                        (suite_index, episode_index) in completed
                        for suite_index in range(len(suite_configs))
                        for episode_index in range(episode_start, episode_stop)
                    )
                    summary = (
                        f"episodes={completed_episodes}/"
                        f"{block_episodes * len(suite_configs)} "
                        f"transitions={completed_transitions}"
                    )
                print(
                    "[mixed_roach] Behavior-policy block complete: "
                    f"step={ppo_bank.step_for_id(behavior_policy_id)} "
                    + summary,
                    flush=True,
                )
    finally:
        manager.stop_all()
        writer.close()
        progress.close()
    completed_progress = progress.n
    print(
        f"[mixed_roach] complete: episodes={len(writer.completed())}, "
        f"progress={completed_progress}/{planned} {progress_unit} in "
        f"{config['output_root']}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--carla_sh_path",
        default=os.environ.get("CARLA_SH", str(Path.home() / "CARLA_0.9.15" / "CarlaUE4.sh")),
    )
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
    parser.add_argument("--max_restarts", type=int, default=30)
    parser.add_argument("--restart_backoff", type=float, default=3.0)
    parser.add_argument(
        "--restart_stability_steps",
        type=int,
        default=100,
        help="Successful vector steps after a restart before the consecutive "
             "restart counter is cleared. Completing any episode also clears it.",
    )
    parser.add_argument("--vec_start_method", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ppo_ckpt", default="")
    parser.add_argument(
        "--ppo_wandb_run",
        default="iccv21-roach/trained-models/1929isj0",
    )
    parser.add_argument("--ppo_wandb_step", type=int, default=None)
    parser.add_argument("--ppo_cache_dir", default=str(ROOT / "pretrained" / "roach"))
    parser.add_argument(
        "--behavior_policy_dir",
        default="",
        help="Override the PPO policy-bank directory from the collector YAML.",
    )
    parser.add_argument(
        "--behavior_policy_steps",
        type=int,
        nargs="+",
        default=None,
        help="Override the PPO checkpoint steps listed in the collector YAML.",
    )
    parser.add_argument(
        "--append_behavior_policy_step",
        type=int,
        default=None,
        help="Append one 30-episode-per-suite block to an existing PPO-bank "
             "dataset. Repeating an older checkpoint is allowed.",
    )
    parser.add_argument(
        "--append_episodes_per_suite",
        type=int,
        default=30,
        help="Number of fresh episodes per suite for an appended policy block.",
    )
    parser.add_argument("--output_root", default=None, help="override the YAML's output_root (one part of a split collection)")
    parser.add_argument("--seed", type=int, default=None, help="override the YAML's seed")
    parser.add_argument("--target_transitions_total", type=int, default=None, help="override the YAML's transition target")
    parser.add_argument("--episode_index_offset", type=int, default=None,
                        help="first episode index (parts of one dataset use disjoint ranges)")
    parser.add_argument("--wave_size", type=int, default=None, help="CARLA servers (suites) at a time")
    parser.add_argument("--metadata_every", type=int, default=25)
    parser.add_argument("--log_every_steps", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    collect(parse_args())
