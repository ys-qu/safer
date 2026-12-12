import logging
import gym
import numpy as np
import carla
import time

from .core.zombie_walker.zombie_walker_handler import ZombieWalkerHandler
from .core.zombie_vehicle.zombie_vehicle_handler import ZombieVehicleHandler
from .core.obs_manager.obs_manager_handler import ObsManagerHandler
from .core.task_actor.ego_vehicle.ego_vehicle_handler import EgoVehicleHandler
from .core.task_actor.scenario_actor.scenario_actor_handler import ScenarioActorHandler
from .utils.traffic_light import TrafficLightHandler
from .utils.dynamic_weather import WeatherHandler
from stable_baselines3.common.utils import set_random_seed

logger = logging.getLogger(__name__)

if not hasattr(np, "bool8"):
    np.bool8 = np.bool_


class CarlaMultiAgentEnv(gym.Env):
    def __init__(self, carla_map, host, port, seed, no_rendering,
                 obs_configs, reward_configs, terminal_configs, all_tasks):
        self._all_tasks = all_tasks
        self._obs_configs = obs_configs
        self._carla_map = carla_map
        self._seed = seed
        self._no_rendering = bool(no_rendering)

        self.name = self.__class__.__name__

        self._init_client(carla_map, host, port, seed=seed, no_rendering=no_rendering)

        # define observation spaces exposed to agent
        self._om_handler = ObsManagerHandler(obs_configs)
        self._ev_handler = EgoVehicleHandler(self._client, reward_configs, terminal_configs)
        self._zw_handler = ZombieWalkerHandler(self._client)
        self._zv_handler = ZombieVehicleHandler(self._client, tm_port=self._tm.get_port())
        self._sa_handler = ScenarioActorHandler(self._client)
        self.spawn_counts = {}
        self._wt_handler = WeatherHandler(self._world)

        # observation spaces
        self.observation_space = self._om_handler.observation_space
        # define action spaces exposed to agent
        # throttle, steer, brake
        self.action_space = gym.spaces.Dict({ego_vehicle_id: gym.spaces.Box(
            low=np.array([0.0, -1.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0]),
            dtype=np.float32)
            for ego_vehicle_id in obs_configs.keys()})

        self._task_idx = 0
        self._shuffle_task = True
        self._task = self._all_tasks[self._task_idx].copy()

    def set_task_idx(self, task_idx):
        self._task_idx = task_idx
        self._shuffle_task = False
        self._task = self._all_tasks[self._task_idx].copy()

    @property
    def num_tasks(self):
        return len(self._all_tasks)

    @property
    def task(self):
        return self._task

    def reset(self):
        if self._shuffle_task:
            self._task_idx = np.random.choice(self.num_tasks)
            self._task = self._all_tasks[self._task_idx].copy()
        self.clean()

        self._wt_handler.reset(self._task['weather'])
        logger.debug("_wt_handler reset done!!")

        ev_spawn_locations = self._ev_handler.reset(self._task['ego_vehicles'])
        logger.debug("_ev_handler reset done!!")

        self._sa_handler.reset(self._task['scenario_actors'], self._ev_handler.ego_vehicles)
        logger.debug("_sa_handler reset done!!")

        self._zw_handler.reset(self._task['num_zombie_walkers'], ev_spawn_locations)
        logger.debug("_zw_handler reset done!!")

        self._zv_handler.reset(self._task['num_zombie_vehicles'], ev_spawn_locations)
        logger.debug("_zv_handler reset done!!")

        # this episode's background population at its start (walkers may die later, run over by traffic)
        self.spawn_counts = {
            'walkers_requested': int(self._zw_handler.last_requested),
            'walkers_spawned': int(len(self._zw_handler.zombie_walkers)),
            'vehicles_requested': int(self._zv_handler.last_requested),
            'vehicles_attempted': int(self._zv_handler.last_attempted),
            'vehicles_spawned': int(len(self._zv_handler.zombie_vehicles)),
        }

        self._om_handler.reset(self._ev_handler.ego_vehicles)
        logger.debug("_om_handler reset done!!")

        self._world.tick()

        snap_shot = self._world.get_snapshot()
        self._timestamp = {
            'step': 0,
            'frame': snap_shot.timestamp.frame,
            'relative_wall_time': 0.0,
            'wall_time': snap_shot.timestamp.platform_timestamp,
            'relative_simulation_time': 0.0,
            'simulation_time': snap_shot.timestamp.elapsed_seconds,
            'start_frame': snap_shot.timestamp.frame,
            'start_wall_time': snap_shot.timestamp.platform_timestamp,
            'start_simulation_time': snap_shot.timestamp.elapsed_seconds
        }

        _, _, _ = self._ev_handler.tick(self.timestamp)
        # get obeservations
        obs_dict = self._om_handler.get_observation(self.timestamp)
        if not self._no_rendering:
            self._follow_ego_spectator()
        return obs_dict

    def step(self, control_dict):
        step_t0 = time.perf_counter()
        self._ev_handler.apply_control(control_dict)
        self._sa_handler.tick()
        # tick world
        tick_t0 = time.perf_counter()
        self._world.tick()
        world_tick_time = time.perf_counter() - tick_t0

        # update timestamp
        snap_shot = self._world.get_snapshot()
        self._timestamp['step'] = snap_shot.timestamp.frame-self._timestamp['start_frame']
        self._timestamp['frame'] = snap_shot.timestamp.frame
        self._timestamp['wall_time'] = snap_shot.timestamp.platform_timestamp
        self._timestamp['relative_wall_time'] = self._timestamp['wall_time'] - self._timestamp['start_wall_time']
        self._timestamp['simulation_time'] = snap_shot.timestamp.elapsed_seconds
        self._timestamp['relative_simulation_time'] = self._timestamp['simulation_time'] \
            - self._timestamp['start_simulation_time']

        reward_t0 = time.perf_counter()
        reward_dict, done_dict, info_dict = self._ev_handler.tick(self.timestamp)
        reward_tick_time = time.perf_counter() - reward_t0

        # get observations
        obs_t0 = time.perf_counter()
        obs_dict = self._om_handler.get_observation(self.timestamp)
        obs_time = time.perf_counter() - obs_t0

        # update weather
        self._wt_handler.tick(snap_shot.timestamp.delta_seconds)

        # num_walkers = len(self._world.get_actors().filter("*walker.pedestrian*"))
        # num_vehicles = len(self._world.get_actors().filter("vehicle*"))
        # logger.debug(f"num_walkers: {num_walkers}, num_vehicles: {num_vehicles}, ")

        if not self._no_rendering:
            ego_vehicle = next(iter(self._ev_handler.ego_vehicles.values())).vehicle
            spectator = self._world.get_spectator()
            self._follow_ego_spectator(ego_vehicle=ego_vehicle, spectator=spectator)

        step_total_time = time.perf_counter() - step_t0
        for ev_id, ev_info in info_dict.items():
            if isinstance(ev_info, dict):
                try:
                    ego_vehicle = self._ev_handler.ego_vehicles[ev_id].vehicle
                    vel = ego_vehicle.get_velocity()
                    fwd = ego_vehicle.get_transform().get_forward_vector()
                    ev_info["ego_speed"] = float(np.linalg.norm([vel.x, vel.y, vel.z]))
                    ev_info["ego_speed_xy"] = float(np.linalg.norm([vel.x, vel.y]))
                    ev_info["ego_forward_speed"] = float(vel.x * fwd.x + vel.y * fwd.y + vel.z * fwd.z)
                except Exception:
                    pass
                ev_info["world_tick_time"] = world_tick_time
                ev_info["reward_tick_time"] = reward_tick_time
                ev_info["obs_time"] = obs_time
                ev_info["step_total_time"] = step_total_time

        return obs_dict, reward_dict, done_dict, info_dict

    def _follow_ego_spectator(self, ego_vehicle=None, spectator=None):
        if ego_vehicle is None:
            ego_vehicle = next(iter(self._ev_handler.ego_vehicles.values())).vehicle
        if spectator is None:
            spectator = self._world.get_spectator()
        if ego_vehicle is None or not ego_vehicle.is_alive:
            return
        try:
            ego_transform = ego_vehicle.get_transform()
        except RuntimeError:
            return

        offset_location = carla.Location(x=-6.0, z=2.5)
        world_location = ego_transform.transform(offset_location)
        world_rotation = carla.Rotation(
            pitch=ego_transform.rotation.pitch,
            yaw=ego_transform.rotation.yaw,
            roll=ego_transform.rotation.roll,
        )
        spectator.set_transform(carla.Transform(world_location, world_rotation))

    def _init_client(self, carla_map, host, port, seed=2021, no_rendering=False):
        client = None
        while client is None:
            try:
                client = carla.Client(host, port)
                client.set_timeout(60.0)
            except RuntimeError as re:
                if "timeout" not in str(re) and "time-out" not in str(re):
                    print("Could not connect to Carla server because:", re)
                client = None

        self._client = client
        self._world = client.load_world(carla_map)
        self._tm = client.get_trafficmanager(port+6000)

        self.set_sync_mode(True)
        self.set_no_rendering_mode(self._world, no_rendering)

        # self._tm.set_hybrid_physics_mode(True)

        # self._tm.set_global_distance_to_leading_vehicle(5.0)
        # logger.debug("trafficmanager set_global_distance_to_leading_vehicle")

        set_random_seed(self._seed, using_cuda=True)
        self._tm.set_random_device_seed(self._seed)

        self._world.tick()

        # register traffic lights
        TrafficLightHandler.reset(self._world)

    def set_sync_mode(self, sync):
        settings = self._world.get_settings()
        settings.synchronous_mode = sync
        settings.fixed_delta_seconds = 0.1
        settings.deterministic_ragdolls = True
        self._world.apply_settings(settings)
        self._tm.set_synchronous_mode(sync)

    @staticmethod
    def set_no_rendering_mode(world, no_rendering):
        settings = world.get_settings()
        settings.no_rendering_mode = no_rendering
        world.apply_settings(settings)

    @property
    def timestamp(self):
        return self._timestamp.copy()

    def __exit__(self, exception_type, exception_value, traceback):
        self.close()
        logger.debug("env __exit__!")

    def close(self):
        self.clean()
        self.set_sync_mode(False)
        self._client = None
        self._world = None
        self._tm = None

    def clean(self):
        self._sa_handler.clean()
        self._zw_handler.clean()
        self._zv_handler.clean()
        self._om_handler.clean()
        self._ev_handler.clean()
        self._wt_handler.clean()
        self._world.tick()
