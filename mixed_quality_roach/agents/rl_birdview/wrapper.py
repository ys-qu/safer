from __future__ import annotations

import gym
import numpy as np
import carla
from stable_baselines3.common.utils import set_random_seed


class RlBirdviewWrapper(gym.Wrapper):
    """ROACH training wrapper with its exact observation/action conventions."""

    def __init__(self, env, input_states=("control", "vel_xy"), acc_as_action=True):
        # Gym >=0.26 wraps gym.make() results with OrderEnforcing and blocks
        # access to ROACH's private CARLA handles. The original ROACH code ran
        # against the base environment directly.
        env = env.unwrapped
        if len(env._obs_configs) != 1:
            raise ValueError("ROACH PPO expects exactly one ego vehicle")
        self._ev_id = next(iter(env._obs_configs))
        self._input_states = tuple(input_states)
        self._acc_as_action = bool(acc_as_action)
        state_spaces = []
        if "speed" in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]["speed"]["speed_xy"])
        if "speed_limit" in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]["control"]["speed_limit"])
        if "control" in self._input_states:
            control = env.observation_space[self._ev_id]["control"]
            state_spaces.extend(
                [control["throttle"], control["steer"], control["brake"], control["gear"]]
            )
        if "acc_xy" in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]["velocity"]["acc_xy"])
        if "vel_xy" in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]["velocity"]["vel_xy"])
        if "vel_ang_z" in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]["velocity"]["vel_ang_z"])
        env.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(
                    np.concatenate([space.low for space in state_spaces]),
                    np.concatenate([space.high for space in state_spaces]),
                    dtype=np.float32,
                ),
                "birdview": env.observation_space[self._ev_id]["birdview"]["masks"],
            }
        )
        env.action_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0], np.float32),
            high=np.array([1.0, 1.0], np.float32),
            dtype=np.float32,
        )
        super().__init__(env)
        self.eval_mode = False

    def seed(self, seed=None):
        """Provide the legacy Gym seed API expected by Shimmy/SB3."""
        if seed is None:
            return [None]
        seed = int(seed)
        self.env._seed = seed
        set_random_seed(seed, using_cuda=False)
        traffic_manager = getattr(self.env, "_tm", None)
        if traffic_manager is not None:
            traffic_manager.set_random_device_seed(seed)
        return [seed]

    @staticmethod
    def process_obs(obs, input_states):
        state = []
        if "speed" in input_states:
            state.append(obs["speed"]["speed_xy"])
        if "speed_limit" in input_states:
            state.append(obs["control"]["speed_limit"])
        if "control" in input_states:
            state.extend(
                [
                    obs["control"]["throttle"],
                    obs["control"]["steer"],
                    obs["control"]["brake"],
                    obs["control"]["gear"] / 5.0,
                ]
            )
        if "acc_xy" in input_states:
            state.append(obs["velocity"]["acc_xy"])
        if "vel_xy" in input_states:
            state.append(obs["velocity"]["vel_xy"])
        if "vel_ang_z" in input_states:
            state.append(obs["velocity"]["vel_ang_z"])
        return {
            "state": np.concatenate(state).astype(np.float32),
            "birdview": np.asarray(obs["birdview"]["masks"], dtype=np.uint8),
        }

    @staticmethod
    def process_act(action):
        acceleration, steer = np.asarray(action, np.float64).reshape(2)
        return carla.VehicleControl(
            throttle=float(np.clip(acceleration, 0.0, 1.0)),
            brake=float(np.clip(-acceleration, 0.0, 1.0)),
            steer=float(np.clip(steer, -1.0, 1.0)),
        )

    def reset(self, **kwargs):
        self.env.set_task_idx(np.random.choice(self.env.num_tasks))
        for ev_id in self.env._ev_handler._terminal_configs:
            self.env._ev_handler._terminal_configs[ev_id]["kwargs"]["eval_mode"] = False
        obs_ma = self.env.reset()
        # These two setup ticks are part of the published ROACH training wrapper.
        obs_ma, _, _, _ = self.env.step(
            {self._ev_id: carla.VehicleControl(manual_gear_shift=True, gear=1)}
        )
        obs_ma, _, _, _ = self.env.step(
            {self._ev_id: carla.VehicleControl(manual_gear_shift=False)}
        )
        snapshot = self.env._world.get_snapshot()
        self.env._timestamp = {
            "step": 0,
            "frame": 0,
            "relative_wall_time": 0.0,
            "wall_time": snapshot.timestamp.platform_timestamp,
            "relative_simulation_time": 0.0,
            "simulation_time": snapshot.timestamp.elapsed_seconds,
            "start_frame": snapshot.timestamp.frame,
            "start_wall_time": snapshot.timestamp.platform_timestamp,
            "start_simulation_time": snapshot.timestamp.elapsed_seconds,
        }
        return self.process_obs(obs_ma[self._ev_id], self._input_states)

    def step(self, action):
        obs, rewards, dones, infos = self.env.step(
            {self._ev_id: self.process_act(action)}
        )
        return (
            self.process_obs(obs[self._ev_id], self._input_states),
            float(rewards[self._ev_id]),
            bool(dones[self._ev_id]),
            infos[self._ev_id],
        )
