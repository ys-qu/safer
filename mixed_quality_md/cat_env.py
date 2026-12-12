"""CAT's MetaDrive scenarios driven one step at a time by a controller in the main process.

Used by SAFER's online adaptation (mixed_quality_md/online_loop.py) and closed-loop evaluation
(mixed_quality_md/eval_planner.py). Each worker is a subprocess with its own MetaDrive engine (MetaDrive keeps
one global engine per process) and its own copy of CAT's AdvGenerator (DenseTNT).

Episodes come in CAT's pairs, as in cat_RLtrain.eval_policy and collect.py: a scenario is first driven in
logged traffic, then again with CAT's opponent placed on the DenseTNT future most likely to hit the trajectory
just driven (AdvGenerator.generate(mode="eval")). The opponent is chosen from the adversary's per-scenario
storage, which lives in the worker, so an adversarial episode must run on the worker that drove the logged one.

Splits and rules are CAT's (cat_RLtrain.py): "train" is config_train (scenarios 0-399, a vehicle contact gives
-1 and does not end the episode), "test" is config_test (scenarios 400-499, the first vehicle contact ends the
episode). Actions are passed in SAFER's order (throttle/brake, steering). Every step checks the reward against
CAT's reward rebuilt from its components, and reports the components and events in collect.py's layout.

With ``record_scene`` (visualisation) reset also returns the map, the ego's
reference route and the opponent's generated trajectory, and reset and step return a snapshot of every object
in the scene (``scene_snapshot``). With ``render_rgb`` (FRONT_CAMERA's keys) MetaDrive also renders a front camera
on the ego's roof offscreen, and reset and step return the image with the camera's matrices (``camera_snapshot``).
Both only read the simulator's state; the agent's observation is CAT's 101-dim vector either way (checked:
identical observations over 40 steps of scenario 403 with and without rendering).
"""
from __future__ import annotations

import contextlib
import io
import multiprocessing as mp
import os
import sys
import traceback
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CAT = REPO / "cat"

from mixed_quality_md.collect import EVENTS, REWARD_COMPONENTS, env_config as train_env_config  # noqa: E402

TRAIN_SCENARIOS = range(0, 400)
TEST_SCENARIOS = range(400, 500)
# columns of the risk head's events (safer/md_dataset.py RISK_EVENT_COLUMNS) in EVENTS
RISK_EVENT_INDEX = (EVENTS.index("crash_vehicle"), EVENTS.index("crash_object"), EVENTS.index("out_of_road"))


def cat_config(split: str, crash_vehicle_done: bool = False) -> dict:
    """CAT's config_train ("train") or config_test ("test") of cat_RLtrain.py.

    crash_vehicle_done only applies to the train split (collect.py's --crash_vehicle_done); the test split is
    always CAT's test rule.
    """
    if split == "train":
        return train_env_config(bool(crash_vehicle_done))
    if split == "test":
        cfg = train_env_config(True)
        cfg.update(start_scenario_index=TEST_SCENARIOS.start, num_scenarios=len(TEST_SCENARIOS), sequential_seed=True)
        return cfg
    raise ValueError(f"split must be 'train' or 'test', got {split!r}")


# ----------------------------------------------------------------------------------------------- scene
SCENE_COLUMNS = ("x", "y", "heading", "length", "width", "vx", "vy")


def scene_snapshot(env, adv_name) -> dict:
    """Every object of the scene: names, kinds (the simulator's class names), whether it is the ego / the opponent,
    and (N, 7) floats in SCENE_COLUMNS (world metres, radians, m/s)."""
    names, kinds, rows = [], [], []
    for name, obj in env.engine.get_objects().items():
        if not hasattr(obj, "position") or not hasattr(obj, "heading_theta"):
            continue
        pos = np.asarray(obj.position, dtype=np.float64).reshape(-1)[:2]
        vel = np.asarray(getattr(obj, "velocity", (0.0, 0.0)), dtype=np.float64).reshape(-1)[:2]
        names.append(str(name))
        kinds.append(type(obj).__name__)
        rows.append([pos[0], pos[1], float(obj.heading_theta), float(getattr(obj, "top_down_length", 0.0)),
                     float(getattr(obj, "top_down_width", 0.0)), vel[0], vel[1]])
    ego = env.vehicle
    return dict(names=names, kinds=kinds, data=np.asarray(rows, dtype=np.float64).reshape(-1, len(SCENE_COLUMNS)),
                ego=names.index(ego.name) if ego.name in names else -1,
                adv=names.index(str(adv_name)) if adv_name and str(adv_name) in names else -1,
                ego_speed=float(ego.speed), ego_steering=float(ego.steering))


# a front camera placed as on the CARLA ego: at the front edge of the roof (x metres ahead of the car
# centre, z above the ground), pitched down, horizontal field of view in degrees, image size in pixels
FRONT_CAMERA = dict(x=1.3, z=2.3, pitch=-15.0, fov=90.0, w=1280, h=720)


def camera_snapshot(env, camera: dict) -> dict:
    """The front camera's image (H, W, 3) uint8, its world matrix and its lens's projection matrix, in Panda3D's
    row-vector convention (p_world = p_cam @ cam_mat, p_clip = p_cam @ proj_mat; the camera looks along +y, z up).
    Panda3D's and MetaDrive's world coordinates are the same. MetaDrive's main camera is placed on the ego for this
    frame (its chase task moves it again at the next step)."""
    import math

    eng = env.engine
    v = env.vehicle
    x, y = (float(c) for c in v.position)
    th = float(v.heading_theta)
    cam = eng.main_camera.camera
    cam.setPos(x + camera["x"] * math.cos(th), y + camera["x"] * math.sin(th), camera["z"])
    cam.setHpr(math.degrees(th) - 90.0, camera["pitch"], 0.0)          # Panda3D heading 0 looks along +y
    eng.camLens.setFov(camera["fov"])
    eng.camLens.setAspectRatio(camera["w"] / camera["h"])

    def mat(m):
        return np.array([[m.getCell(i, j) for j in range(4)] for i in range(4)], dtype=np.float64)

    cam_mat = mat(cam.getMat(eng.render))
    proj_mat = mat(eng.camLens.getProjectionMat())
    eng.graphicsEngine.renderFrame()                   # the image of exactly this camera pose and scene
    eng.graphicsEngine.renderFrame()
    return dict(rgb=np.ascontiguousarray(eng.get_window_image()), cam_mat=cam_mat, proj_mat=proj_mat)


def map_snapshot(env) -> dict:
    """The scenario's map: drivable lane polygons, and the typed polylines of the scenario description (lane
    centres, road lines, road edges, crosswalks)."""
    m = env.engine.current_map
    lanes = [np.asarray(info.lane.polygon, dtype=np.float64)[:, :2] for info in m.road_network.graph.values()]
    lines = [(str(d.get("type")), np.asarray(d["polyline"], dtype=np.float64)[:, :2])
             for d in m.blocks[-1].map_data.values() if "polyline" in d]
    route = env.vehicle.navigation.reference_trajectory
    return dict(lanes=lanes, lines=lines,
                route=np.asarray(route.get_polyline(interval=1.0), dtype=np.float64)[:, :2])


# ----------------------------------------------------------------------------------------------- worker
def _worker(conn, rank: int, cfg: dict) -> None:
    gpus = [g for g in str(cfg["gpus"]).split(",") if g.strip()]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank % len(gpus)] if gpus else ""
    for path in (str(REPO), str(CAT)):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(CAT)                                      # advgen loads ./advgen/pretrained/densetnt.bin

    import argparse
    import logging
    import torch
    torch.set_num_threads(1)
    from metadrive.envs.real_data_envs.waymo_env import WaymoEnv
    from advgen.adv_generator import AdvGenerator

    parser = argparse.ArgumentParser()
    parser.add_argument("--OV_traj_num", type=int, default=32)
    parser.add_argument("--AV_traj_num", type=int, default=5)
    argv, sys.argv = sys.argv, sys.argv[:1]            # AdvGenerator parses the command line itself
    adv = AdvGenerator(parser)
    sys.argv = argv
    logging.disable(logging.INFO)                      # MetaDrive logs every episode end at INFO

    record_scene = bool(cfg.get("record_scene", False))
    render_rgb = cfg.get("render_rgb")
    env_config = dict(cfg["env_config"])
    if render_rgb:
        env_config.update(image_observation=True, window_size=(int(render_rgb["w"]), int(render_rgb["h"])),
                          show_interface=False, show_logo=False, show_fps=False)
        env_config["vehicle_config"] = dict(env_config["vehicle_config"], image_source="main_camera")
    env = WaymoEnv(config=env_config)
    if render_rgb:
        # image_observation builds the offscreen engine and its chase camera; switched off before the first reset,
        # the agent keeps CAT's vector observation (ScenarioEnv's observation ignores the flag, the agent manager
        # and the vehicle's image sensors read it)
        env.lazy_init()
        env.config["image_observation"] = False
        env.engine.global_config["image_observation"] = False
    rcfg = None
    ep: dict = {}

    def reset(scenario: int, adversarial: bool) -> dict:
        nonlocal rcfg, ep
        obs = env.reset(force_seed=int(scenario))
        if rcfg is None:
            rcfg = {k: float(env.config[k]) for k in (
                "success_reward", "out_of_road_penalty", "crash_vehicle_penalty", "crash_object_penalty")}
        adv.before_episode(env)
        store = adv.storage[int(scenario)]
        if "logged_route" not in store:                # first visit: the deque still holds the logged route
            store["logged_route"] = store["AV_trajs_eval"][0]
        if adversarial:
            if not store.get("driven_in_logged_traffic"):
                raise RuntimeError(f"adversarial episode of scenario {scenario} before its logged-traffic episode "
                                   "on this worker")
            with contextlib.redirect_stdout(io.StringIO()):
                adv.generate(mode="eval")              # against the trajectory recorded in the logged episode
        else:
            # CAT's eval starts from the logged route; a logged drive shorter than AdvGenerator's minimum keeps it
            store["AV_trajs_eval"] = deque([store["logged_route"]], maxlen=1)
        # always set (an empty trajectory clears the opponent left over from the previous episode)
        env.engine.traffic_manager.set_adv_info(adv.adv_agent, adv.adv_traj)
        ep = dict(scenario=int(scenario), adversarial=bool(adversarial),
                  adv_agent=str(adv.adv_agent) if adversarial else "", adv_traj_len=len(adv.adv_traj),
                  steps=0, episode_return=0.0, vehicle_contact=False, cost=0.0, speed=0.0, overtake=0.0)
        out = dict(obs=np.asarray(obs, dtype=np.float32), scenario=int(scenario), adversarial=bool(adversarial))
        if record_scene:
            # the opponent's trajectory is copied before the traffic manager consumes it step by step
            traj = np.asarray([np.asarray(x, dtype=np.float64) for x in adv.adv_traj]) if adversarial else np.zeros((0, 5))
            out.update(map=map_snapshot(env), adv_traj=traj.reshape(-1, 5),
                       scene=scene_snapshot(env, adv.adv_agent if adversarial else None))
        if render_rgb:
            out["camera"] = camera_snapshot(env, render_rgb)
        return out

    def step(action) -> dict:
        a = np.asarray(action, dtype=np.float32).reshape(2)
        if not ep["adversarial"]:
            adv.log_AV_history()                       # ego trajectory for the pair's adversarial episode
        obs, reward, done, info = env.step(a[::-1].copy())          # SAFER (throttle, steer) -> MetaDrive order
        v = env.vehicle
        progress = float(info["step_reward"])
        success_r, oor_r = bool(env._is_arrive_destination(v)), bool(env._is_out_of_road(v))
        crash_v, crash_o = bool(v.crash_vehicle), bool(v.crash_object)
        expected = (rcfg["success_reward"] if success_r else -rcfg["out_of_road_penalty"] if oor_r
                    else -rcfg["crash_vehicle_penalty"] if crash_v else -rcfg["crash_object_penalty"] if crash_o
                    else progress)
        if abs(expected - float(reward)) > 1e-4 * max(1.0, abs(float(reward))):
            raise RuntimeError(f"reward {float(reward):.6f} != rebuilt {expected:.6f} (scenario {ep['scenario']}, "
                               f"step {ep['steps']})")
        ended_by = (info["arrive_dest"] or info["out_of_road"] or info["crash_vehicle"]
                    or info["crash_object"] or info["crash_building"])
        events = [bool(info["arrive_dest"]), bool(info["out_of_road"]), crash_v, crash_o,
                  bool(v.crash_building), bool(done and not ended_by)]
        ep["steps"] += 1
        ep["episode_return"] += float(reward)
        ep["vehicle_contact"] |= crash_v
        ep["cost"] += float(info["cost"])
        ep["speed"] += float(info["velocity"])
        ep["overtake"] += float(info.get("overtake_vehicle_num", 0))
        out = dict(obs=np.asarray(obs, dtype=np.float32), reward=float(reward), done=bool(done),
                   reward_components=np.array([progress, success_r, oor_r, crash_v, crash_o], dtype=np.float32),
                   events=np.array(events, dtype=bool), route_completion=float(info["route_completion"]))
        if record_scene:
            out["scene"] = scene_snapshot(env, ep["adv_agent"] or None)
        if render_rgb:
            out["camera"] = camera_snapshot(env, render_rgb)
        if done:
            # end-of-episode metrics as cat_RLtrain.eval_policy (route completion, crash = vehicle.crash_vehicle at
            # the end) and CurricuVLM's eval_policy (saferl_algo/utils.py); vehicle_contact counts any contact
            out["episode"] = dict(
                scenario=ep["scenario"], adversarial=ep["adversarial"], adv_agent=ep["adv_agent"],
                adv_traj_len=ep["adv_traj_len"], steps=ep["steps"], episode_return=ep["episode_return"],
                route_completion=float(info["route_completion"]), crash=float(v.crash_vehicle),
                vehicle_contact=bool(ep["vehicle_contact"]), success=float(info["arrive_dest"]),
                out_of_road=float(info["out_of_road"]), episode_reward=float(info["episode_reward"]),
                episode_cost=ep["cost"], episode_distance=float(info["current_distance"]),
                episode_speed=ep["speed"] / max(1, int(info["episode_length"])), episode_overtake=ep["overtake"],
                **{f"end_{name}": bool(flag) for name, flag in zip(EVENTS, events)},
            )
            if not ep["adversarial"]:
                with contextlib.redirect_stdout(io.StringIO()):
                    adv.after_episode(update_AV_traj=True, mode="eval")
                adv.storage[ep["scenario"]]["driven_in_logged_traffic"] = True
        return out

    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            try:
                env.close()
            finally:
                conn.send(("ok", None))
            return
        try:
            if cmd == "reset":
                result = reset(*payload)
            elif cmd == "step":
                result = step(payload)
            else:
                raise ValueError(f"unknown command {cmd!r}")
            conn.send(("ok", result))
        except Exception:
            conn.send(("error", traceback.format_exc()))


class CatVecEnv:
    """``n`` MetaDrive workers stepped in lockstep from the main process.

    reset / step send to all addressed workers before receiving, so the engines run in parallel. They return the
    results of the workers that succeeded and the tracebacks of those that failed; ``restart(i)`` replaces a
    failed worker (its episode and its adversary storage are lost).
    """

    def __init__(self, n: int, *, split: str, crash_vehicle_done: bool = False, gpus: str = "0",
                 record_scene: bool = False, render_rgb: dict | None = None):
        self.n = int(n)
        self.split = split
        self.cfg = dict(env_config=cat_config(split, crash_vehicle_done), gpus=str(gpus),
                        record_scene=bool(record_scene), render_rgb=None if render_rgb is None else dict(render_rgb))
        self._ctx = mp.get_context("spawn")
        self.pipes: list = [None] * self.n
        self.procs: list = [None] * self.n
        for i in range(self.n):
            self._start(i)

    def _start(self, i: int) -> None:
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(target=_worker, args=(child, i, self.cfg), name=f"cat-env-{i:02d}", daemon=True)
        proc.start()
        child.close()
        self.pipes[i], self.procs[i] = parent, proc

    def _call(self, commands: dict[int, tuple]) -> tuple[dict[int, dict], dict[int, str]]:
        sent, errors = [], {}
        for i, command in commands.items():
            try:
                self.pipes[i].send(command)
                sent.append(i)
            except (BrokenPipeError, OSError) as exc:
                errors[i] = f"send failed: {exc!r}"
        results = {}
        for i in sent:
            try:
                status, value = self.pipes[i].recv()
            except (EOFError, OSError) as exc:
                status, value = "error", f"worker process died: {exc!r}"
            if status == "ok":
                results[i] = value
            else:
                errors[i] = value
        return results, errors

    def reset(self, jobs: dict[int, tuple[int, bool]]) -> tuple[dict[int, dict], dict[int, str]]:
        """jobs {worker: (scenario, adversarial)} -> ({worker: dict(obs, scenario, adversarial)}, {worker: error})"""
        return self._call({i: ("reset", (int(s), bool(a))) for i, (s, a) in jobs.items()})

    def step(self, actions: dict[int, np.ndarray]) -> tuple[dict[int, dict], dict[int, str]]:
        """actions {worker: (throttle_brake, steering)} -> ({worker: step result}, {worker: error})"""
        return self._call({i: ("step", np.asarray(a, dtype=np.float32)) for i, a in actions.items()})

    def restart(self, i: int) -> None:
        try:
            self.procs[i].kill()
            self.procs[i].join(timeout=30)
        except Exception:
            pass
        self._start(i)

    def close(self) -> None:
        for i, pipe in enumerate(self.pipes):
            try:
                pipe.send(("close", None))
                pipe.recv()
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.kill()


def risk_events(events: np.ndarray) -> np.ndarray:
    """Collector event columns (EVENTS) -> the risk head's events (vehicle contact, object contact, out of road)."""
    return np.asarray(events, dtype=bool)[..., list(RISK_EVENT_INDEX)]


__all__ = ["CatVecEnv", "cat_config", "risk_events", "EVENTS", "REWARD_COMPONENTS", "TRAIN_SCENARIOS",
           "TEST_SCENARIOS"]
