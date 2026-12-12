from __future__ import annotations

import copy
import faulthandler
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


MAX_OBJECT_TARGETS = 528  # 200 vehicles + 200 pedestrians + 64 lights + 64 signs.


def load_suite_yaml(path: str | Path) -> list[dict]:
    import yaml

    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise ValueError(f"suite YAML must contain a list of dictionaries: {path}")
    suites = copy.deepcopy(raw)
    if "nocrash" in path.stem.lower():
        for suite in suites:
            suite.setdefault("env_configs", {}).setdefault("background_traffic", "dense")
    return suites


def build_observation_config(
    dreamer_obs_yaml: str | Path,
    *,
    include_ppo: bool,
) -> dict:
    """Build separate observation paths for Dreamer storage and ROACH PPO."""
    import yaml

    raw = yaml.safe_load(Path(dreamer_obs_yaml).read_text())
    required = (
        "birdview",
        "speed",
        "velocity",
        "route_plan",
        "surrounding_vehicles",
        "surrounding_pedestrians",
        "stop_sign",
        "traffic_light",
        "ego_vehicle",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Dreamer observation config misses {missing}")

    config = {key: copy.deepcopy(raw[key]) for key in required}
    dreamer_birdview = config["birdview"]
    dreamer_birdview["scale_bbox"] = False
    dreamer_birdview["bev_dilate_classes"] = []
    dreamer_birdview["bev_dilate_radius"] = 0
    dreamer_birdview["label_mask_only"] = True

    # Match ROACH data_collect.py's privileged-metadata coverage. PPO lacks
    # these observations and receives the expanded metadata limits.
    width = float(dreamer_birdview["width_in_pixels"])
    pixels_to_bottom = float(dreamer_birdview["pixels_ev_to_bottom"])
    pixels_per_meter = float(dreamer_birdview["pixels_per_meter"])
    bev_side_m = width / (2.0 * pixels_per_meter)
    bev_front_m = (width - pixels_to_bottom) / pixels_per_meter
    bev_radius_m = float(np.hypot(bev_front_m, bev_side_m) * 1.05)
    object_limits = (
        {
            "surrounding_vehicles": 200,
            "surrounding_pedestrians": 200,
            "traffic_light": 64,
            "stop_sign": 64,
        }
        if include_ppo
        else {
            "surrounding_vehicles": 20,
            "surrounding_pedestrians": 20,
            "traffic_light": 20,
            "stop_sign": 20,
        }
    )
    for key, max_objects in object_limits.items():
        object_config = config[key]
        object_config["max_detection_number"] = max_objects
        object_config["distance_threshold"] = bev_radius_m
        object_config["bev_width_in_pixels"] = int(width)
        object_config["bev_pixels_per_meter"] = pixels_per_meter
        object_config["bev_pixels_ev_to_bottom"] = int(pixels_to_bottom)

    if include_ppo:
        config["ppo_birdview"] = {
            "module": "birdview.chauffeurnet",
            "width_in_pixels": 192,
            "pixels_ev_to_bottom": 40,
            "pixels_per_meter": 5.0,
            "history_idx": [-16, -11, -6, -1],
            "scale_bbox": True,
            "scale_mask_col": 1.0,
            "bev_dilate_classes": [],
            "bev_dilate_radius": 0,
        }
        config["control"] = {"module": "actor_state.control"}
    return {"hero": config}


def action_to_control(action: np.ndarray):
    import carla

    acceleration, steer = map(float, np.asarray(action).reshape(2))
    return carla.VehicleControl(
        throttle=max(0.0, min(1.0, acceleration)),
        brake=max(0.0, min(1.0, -acceleration)),
        steer=max(-1.0, min(1.0, steer)),
    )


def _lateral_offset(actor_location, waypoint_location, waypoint_rotation) -> float:
    actor = np.asarray(actor_location, dtype=np.float32).reshape(-1)[:2]
    waypoint = np.asarray(waypoint_location, dtype=np.float32).reshape(-1)[:2]
    yaw = np.deg2rad(float(np.asarray(waypoint_rotation).reshape(-1)[2]))
    right = np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float64)
    return float(np.dot(actor.astype(np.float64) - waypoint.astype(np.float64), right))


def dreamer_state(observation: dict) -> np.ndarray:
    velocity = observation.get("velocity") or {}
    acceleration = np.asarray(velocity.get("acc_xy", [0.0, 0.0]), dtype=np.float32).reshape(-1)[:2]
    acceleration = np.pad(acceleration, (0, max(0, 2 - acceleration.size)))[:2]
    ego = observation.get("ego_vehicle") or {}
    if all(ego.get(key) is not None for key in ("actor_location", "waypoint_location", "waypoint_rotation")):
        lateral = _lateral_offset(
            ego["actor_location"],
            ego["waypoint_location"],
            ego["waypoint_rotation"],
        )
    else:
        lateral = 0.0
    velocity_xy = np.asarray(velocity.get("vel_xy", [0.0, 0.0]), dtype=np.float32).reshape(-1)[:2]
    velocity_xy = np.pad(velocity_xy, (0, max(0, 2 - velocity_xy.size)))[:2]
    angular = np.asarray(velocity.get("vel_ang_z", [0.0]), dtype=np.float32).reshape(-1)
    yaw_rate_degrees = float(np.rad2deg(angular[0])) if angular.size else 0.0
    state = np.concatenate(
        [acceleration, np.array([lateral], np.float32), velocity_xy, np.array([yaw_rate_degrees], np.float32)]
    )
    return np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def ppo_state(observation: dict) -> np.ndarray:
    """Exact ROACH `[control, vel_xy]` ordering and normalization."""
    control = observation["control"]
    velocity = observation["velocity"]
    return np.concatenate(
        [
            np.asarray(control["throttle"], dtype=np.float32).reshape(-1),
            np.asarray(control["steer"], dtype=np.float32).reshape(-1),
            np.asarray(control["brake"], dtype=np.float32).reshape(-1),
            np.asarray(control["gear"], dtype=np.float32).reshape(-1) / 5.0,
            np.asarray(velocity["vel_xy"], dtype=np.float32).reshape(-1),
        ]
    ).astype(np.float32)


def dreamer_frame(observation: dict) -> np.ndarray:
    labels = np.asarray(observation["birdview"]["label_mask"], dtype=np.uint8)
    if labels.ndim == 3:
        labels = labels[..., 0]
    tensor = torch.from_numpy(labels)
    if tuple(tensor.shape) != (96, 96):
        tensor = F.interpolate(
            tensor.float().view(1, 1, *tensor.shape),
            size=(96, 96),
            mode="nearest",
        ).view(96, 96).byte()
    return tensor.unsqueeze(0).numpy()


def _valid_xy(source: dict, key: str) -> np.ndarray:
    mask = np.asarray(source.get("binary_mask", []), dtype=np.int8).reshape(-1)
    locations = np.asarray(source.get(key, np.zeros((0, 3))), dtype=np.float32)
    if locations.ndim == 1:
        locations = locations.reshape(-1, 3)
    count = min(mask.size, locations.shape[0])
    return locations[:count, :2][mask[:count] > 0].astype(np.float32, copy=False)


def object_targets(observation: dict) -> tuple[np.ndarray, np.ndarray]:
    classes: list[np.ndarray] = []
    points: list[np.ndarray] = []

    def append(class_id: int, xy: np.ndarray) -> None:
        if xy.shape[0]:
            classes.append(np.full((xy.shape[0],), class_id, dtype=np.int64))
            points.append(xy)

    append(0, _valid_xy(observation["surrounding_vehicles"], "location"))
    append(1, _valid_xy(observation["surrounding_pedestrians"], "location"))
    traffic = observation["traffic_light"]
    mask = np.asarray(traffic.get("binary_mask", []), dtype=np.int8).reshape(-1)
    xy = np.asarray(traffic.get("all_stopline_locations", np.zeros((0, 3))), dtype=np.float32)
    states = np.asarray(traffic.get("all_light_states", []), dtype=np.int64).reshape(-1)
    if xy.ndim == 1:
        xy = xy.reshape(-1, 3)
    count = min(mask.size, xy.shape[0], states.size)
    valid = (mask[:count] > 0) & (states[:count] >= 1) & (states[:count] <= 3)
    if np.any(valid):
        classes.append((states[:count][valid] + 1).astype(np.int64))
        points.append(xy[:count, :2][valid])
    append(5, _valid_xy(observation["stop_sign"], "all_relative_locations"))
    if not classes:
        return np.zeros((0,), np.int64), np.zeros((0, 2), np.float32)
    return np.concatenate(classes), np.concatenate(points)


def _balanced_task(seed: int, episode_slot: int, num_tasks: int) -> int:
    round_index, position = divmod(int(episode_slot), int(num_tasks))
    permutation = np.random.default_rng(int(seed) + 104729 * round_index).permutation(num_tasks)
    return int(permutation[position])


def make_collection_env(
    env_config: dict,
    port: int,
    observation_config: dict,
    reward_config: dict,
    terminal_config: dict,
    seed: int,
    suite_index: int,
    episode_start: int,
    policy_source: str,
    max_object_targets: int = MAX_OBJECT_TARGETS,
    worker_log_dir: str | Path | None = None,
    crossing_config: dict | None = None,
):
    import gym
    import carla_gym  # noqa: F401
    from .crossing import CrossingConfig, PedestrianCrossing

    fault_log_handle = None
    if worker_log_dir is not None:
        log_dir = Path(worker_log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        fault_log_handle = open(
            log_dir / f"worker_suite_{suite_index}_port_{port}.log",
            "a",
            encoding="utf-8",
            buffering=1,
        )
        town = env_config.get("env_configs", {}).get(
            "carla_map",
            f"suite_{suite_index}",
        )
        fault_log_handle.write(
            f"\n[mixed_roach] worker_start time={time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"pid={os.getpid()} suite={suite_index} town={town} port={port}\n"
        )
        faulthandler.enable(file=fault_log_handle, all_threads=True)

    base = gym.make(
        env_config["env_id"],
        obs_configs=observation_config,
        reward_configs=reward_config,
        terminal_configs=terminal_config,
        host="localhost",
        port=int(port),
        seed=int(seed),
        no_rendering=True,
        **env_config.get("env_configs", {}),
    )

    class MixedQualityWrapper(gym.Env):
        metadata = getattr(base, "metadata", {})

        def __init__(self, env):
            super().__init__()
            self.env = env
            self.ev_id = "hero"
            self.policy_source = policy_source
            self.num_tasks = max(1, int(getattr(env, "num_tasks", 1)))
            self.episode_slot = int(episode_start)
            self.current_task_index = -1
            self.last_raw_observation = None
            # scripted pedestrians crossing ahead (crossing.py): the pedestrian supplement only
            crossing = CrossingConfig(**(crossing_config or {}))
            self.crossing = (
                PedestrianCrossing(crossing, seed=int(seed) + 99991) if crossing.enabled else None
            )
            # Keep the native-crash log alive for this worker's full lifetime.
            self._fault_log_handle = fault_log_handle
            spaces = {
                "frame": gym.spaces.Box(0, 255, shape=(1, 96, 96), dtype=np.uint8),
                "state_vec": gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
                "obj_cls": gym.spaces.Box(-1, 5, shape=(max_object_targets,), dtype=np.int64),
                "obj_xy": gym.spaces.Box(
                    -np.inf, np.inf, shape=(max_object_targets, 2), dtype=np.float32
                ),
            }
            if policy_source in {"ppo", "ppo_bank"}:
                spaces["ppo_birdview"] = env.observation_space[self.ev_id]["ppo_birdview"]["masks"]
                spaces["ppo_state"] = gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
            self.observation_space = gym.spaces.Dict(spaces)
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        def _report_exception(self, phase: str, exc: BaseException) -> None:
            message = (
                f"[mixed_roach][worker suite={suite_index} port={port}] "
                f"{phase} failed: {exc}\n{traceback.format_exc()}"
            )
            print(message, file=sys.stderr, flush=True)
            if worker_log_dir is None:
                return
            log_dir = Path(worker_log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(
                log_dir / f"worker_suite_{suite_index}_port_{port}.log",
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write(message)
                handle.write("\n")

        def _pack(self, raw: dict) -> dict:
            classes, xy = object_targets(raw)
            classes = classes[:max_object_targets]
            xy = xy[:max_object_targets]
            padded_classes = np.full((max_object_targets,), -1, dtype=np.int64)
            padded_xy = np.zeros((max_object_targets, 2), dtype=np.float32)
            padded_classes[:classes.shape[0]] = classes
            padded_xy[:xy.shape[0]] = xy
            packed = {
                "frame": dreamer_frame(raw),
                "state_vec": dreamer_state(raw),
                "obj_cls": padded_classes,
                "obj_xy": padded_xy,
            }
            if self.policy_source in {"ppo", "ppo_bank"}:
                packed["ppo_birdview"] = np.asarray(raw["ppo_birdview"]["masks"], dtype=np.uint8)
                packed["ppo_state"] = ppo_state(raw)
            return packed

        def reset(self, **kwargs):
            try:
                task = _balanced_task(seed, self.episode_slot, self.num_tasks)
                self.current_task_index = task
                self.env.set_task_idx(task)
                self.episode_slot += 1
                if self.crossing is not None:
                    self.crossing.reset()                # its walker is not one of the env's zombie walkers
                multi_obs = self.env.reset()
                self.last_raw_observation = multi_obs[self.ev_id]
                return self._pack(self.last_raw_observation)
            except Exception as exc:
                self._report_exception("reset", exc)
                raise

        @property
        def spawn_counts(self) -> dict:
            """The current episode's background population at its start (CarlaMultiAgentEnv.spawn_counts)."""
            return dict(getattr(self.env, "spawn_counts", None) or {})

        def step(self, action):
            try:
                obs, rewards, dones, infos = self.env.step(
                    {self.ev_id: action_to_control(np.asarray(action, dtype=np.float32))}
                )
                self.last_raw_observation = obs[self.ev_id]
                info = dict(infos.get(self.ev_id, {}))
                info["task_index"] = int(self.current_task_index)
                if self.crossing is not None:
                    base = self.env.unwrapped              # gym's wrappers refuse access to private attributes
                    ego = base._ev_handler.ego_vehicles[self.ev_id]
                    started = self.crossing.step(base._world, ego.vehicle, ego.route_plan)
                    if started is not None:
                        info["crossing"] = started
                return (
                    self._pack(self.last_raw_observation),
                    float(rewards[self.ev_id]),
                    bool(dones[self.ev_id]),
                    info,
                )
            except Exception as exc:
                self._report_exception("step", exc)
                raise

        def close(self):
            if self.crossing is not None:
                self.crossing.clean()
            return self.env.close()

    return MixedQualityWrapper(base)
