import numpy as np
import carla
from gym import spaces
import carla_gym.utils.transforms as trans_utils
from carla_gym.core.obs_manager.obs_manager import ObsManagerBase
from carla_gym.utils.traffic_light import TrafficLightHandler


class ObsManager(ObsManagerBase):
    # Template config
    # obs_configs = {
    #     "module": "object_finder.traffic_light_new",
    # }
    def __init__(self, obs_configs):
        self._parent_actor = None
        self._max_detection_number = obs_configs.get('max_detection_number', 20)
        self._distance_threshold = obs_configs.get('distance_threshold', 20.0)
        self._bev_width_in_pixels = obs_configs.get('bev_width_in_pixels')
        self._bev_pixels_per_meter = obs_configs.get('bev_pixels_per_meter')
        self._bev_pixels_ev_to_bottom = obs_configs.get('bev_pixels_ev_to_bottom')
        if self._bev_width_in_pixels is not None and self._bev_pixels_per_meter is not None and self._bev_pixels_ev_to_bottom is not None:
            self._crop_half_width_m = self._bev_width_in_pixels / (2.0 * self._bev_pixels_per_meter)
            self._crop_front_m = (self._bev_width_in_pixels - self._bev_pixels_ev_to_bottom) / self._bev_pixels_per_meter
            self._crop_rear_m = self._bev_pixels_ev_to_bottom / self._bev_pixels_per_meter
            self._range_limit = max(self._crop_half_width_m, self._crop_front_m, self._crop_rear_m)
        else:
            self._crop_half_width_m = None
            self._crop_front_m = None
            self._crop_rear_m = None
            self._range_limit = self._distance_threshold
        super(ObsManager, self).__init__()

    def _define_obs_space(self):
        self.obs_space = spaces.Dict({
            'at_red_light': spaces.Discrete(2),
            'exist': spaces.Discrete(2),
            'light_id': spaces.Box(low=-1, high=1000000, shape=(1,), dtype=np.int32),
            'light_state': spaces.Box(low=0.0, high=3.0, shape=(1,), dtype=np.float32),
            'distance_to_stopline': spaces.Box(low=-1.0, high=1000.0, shape=(1,), dtype=np.float32),
            'stopline_location': spaces.Box(low=-1000.0, high=1000.0, shape=(3,), dtype=np.float32),
            'time_to_next_change': spaces.Box(low=-1.0, high=1000.0, shape=(1,), dtype=np.float32),
            'next_state': spaces.Box(low=0.0, high=3.0, shape=(1,), dtype=np.float32),
            'distance_rl_ratio': spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
            'ttc_phase_end_ratio': spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32),
            'is_lane_relevant': spaces.Discrete(2),
            'binary_mask': spaces.MultiBinary(self._max_detection_number),
            'all_light_ids': spaces.Box(low=-1, high=1000000, shape=(self._max_detection_number, 1), dtype=np.int32),
            'all_light_states': spaces.Box(low=0.0, high=3.0, shape=(self._max_detection_number, 1), dtype=np.float32),
            'all_distances': spaces.Box(low=0.0, high=1e3, shape=(self._max_detection_number, 1), dtype=np.float32),
            'all_stopline_locations': spaces.Box(
                low=-self._range_limit, high=self._range_limit, shape=(self._max_detection_number, 3), dtype=np.float32),
            'all_time_to_next_change': spaces.Box(low=-1.0, high=1e3, shape=(self._max_detection_number, 1), dtype=np.float32),
            'all_next_states': spaces.Box(low=0.0, high=3.0, shape=(self._max_detection_number, 1), dtype=np.float32),
            'all_is_lane_relevant': spaces.MultiBinary(self._max_detection_number),
            'total_count': spaces.Box(low=0, high=255, shape=(1,), dtype=np.int32),
            'overflow_count': spaces.Box(low=0, high=255, shape=(1,), dtype=np.int32),
            'trigger_location': spaces.Box(low=-5000, high=5000, shape=(3,), dtype=np.float32),
            'trigger_square': spaces.Box(low=-5000, high=5000, shape=(5, 3), dtype=np.float32)
        })

    def attach_ego_vehicle(self, parent_actor):
        self._parent_actor = parent_actor

    def _in_bev_crop(self, location_in_ev):
        if self._crop_half_width_m is None:
            return True
        x, y = location_in_ev[0], location_in_ev[1]
        return (-self._crop_rear_m <= x <= self._crop_front_m) and (abs(y) <= self._crop_half_width_m)

    @staticmethod
    def _state_to_id(light_state):
        if light_state == carla.TrafficLightState.Red:
            return 1
        if light_state == carla.TrafficLightState.Yellow:
            return 2
        if light_state == carla.TrafficLightState.Green:
            return 3
        return 0

    def _collect_all_lights(self):
        ev_transform = self._parent_actor.vehicle.get_transform()
        ev_loc = self._parent_actor.vehicle.get_location()
        hit_wp = TrafficLightHandler.carla_map.get_waypoint(
            ev_transform.transform(carla.Location(x=-0.8 * self._parent_actor.vehicle.bounding_box.extent.x)))
        veh_dir = ev_transform.get_forward_vector()
        all_lights = []

        for i in range(TrafficLightHandler.num_tl):
            traffic_light = TrafficLightHandler.list_tl_actor[i]
            stopline_wps = TrafficLightHandler.list_stopline_wps[i]
            if len(stopline_wps) == 0:
                continue
            stopline_center = 0.5 * stopline_wps[0].transform.location + 0.5 * stopline_wps[-1].transform.location
            stopline_loc_ev_ref = trans_utils.loc_global_to_ref(stopline_center, ev_transform)
            stopline_loc_ev = np.array([stopline_loc_ev_ref.x, stopline_loc_ev_ref.y, stopline_loc_ev_ref.z], dtype=np.float32)
            if not self._in_bev_crop(stopline_loc_ev):
                continue

            is_lane_relevant = 0
            if hit_wp is not None:
                for wp in stopline_wps:
                    wp_dir = wp.transform.get_forward_vector()
                    dot_ve_wp = veh_dir.x * wp_dir.x + veh_dir.y * wp_dir.y + veh_dir.z * wp_dir.z
                    wp_1 = wp.previous(4.0)[0]
                    same_road = (hit_wp.road_id == wp.road_id) and (hit_wp.lane_id == wp.lane_id)
                    same_road_1 = (hit_wp.road_id == wp_1.road_id) and (hit_wp.lane_id == wp_1.lane_id)
                    if (same_road or same_road_1) and dot_ve_wp > 0:
                        is_lane_relevant = 1
                        break

            light_state = traffic_light.state
            next_state = TrafficLightHandler._get_next_light_state(light_state)
            time_to_next_change = -1.0
            if hasattr(traffic_light, 'get_elapsed_time'):
                elapsed_time = traffic_light.get_elapsed_time()
                if light_state == carla.TrafficLightState.Red and hasattr(traffic_light, 'get_red_time'):
                    total_phase_time = traffic_light.get_red_time()
                elif light_state == carla.TrafficLightState.Green and hasattr(traffic_light, 'get_green_time'):
                    total_phase_time = traffic_light.get_green_time()
                elif light_state == carla.TrafficLightState.Yellow and hasattr(traffic_light, 'get_yellow_time'):
                    total_phase_time = traffic_light.get_yellow_time()
                else:
                    total_phase_time = None
                if total_phase_time is not None and total_phase_time > 0:
                    time_to_next_change = max(0.0, total_phase_time - elapsed_time)

            all_lights.append({
                'id': traffic_light.id,
                'state_id': self._state_to_id(light_state),
                'distance': ev_loc.distance(stopline_center),
                'stopline_location': stopline_loc_ev,
                'time_to_next_change': time_to_next_change,
                'next_state_id': self._state_to_id(next_state),
                'is_lane_relevant': is_lane_relevant,
            })

        all_lights = sorted(all_lights, key=lambda x: x['distance'])
        return all_lights

    def get_observation(self):
        _tl_offset = -0.8 * self._parent_actor.vehicle.bounding_box.extent.x
        light_state, light_loc, light_id, distance, time_to_next_change, next_state, ttc_phase_end_ratio = \
            TrafficLightHandler.get_light_state_with_timing(
                self._parent_actor.vehicle, offset=_tl_offset, dist_threshold=18.0)

        if light_state == carla.TrafficLightState.Red:
            light_state_id = 1
            dist_rl = max(0.0, np.linalg.norm(light_loc[0:2]) - 5.0)
            dist_rl_ratio = np.clip(dist_rl, 0.0, 5.0) / 5.0
        elif light_state == carla.TrafficLightState.Yellow:
            light_state_id = 2
            dist_rl = max(0.0, np.linalg.norm(light_loc[0:2]) - 5.0)
            dist_rl_ratio = np.clip(dist_rl, 0.0, 5.0) / 5.0
        elif light_state == carla.TrafficLightState.Green:
            light_state_id = 3
            dist_rl_ratio = -1.0
        else:
            light_state_id = 0
            dist_rl_ratio = -1.0
            distance = -1.0
            time_to_next_change = -1.0
            ttc_phase_end_ratio = -1.0
            light_id = -1
            light_loc = np.zeros((3,), dtype=np.float32)

        if next_state == carla.TrafficLightState.Red:
            next_state_id = 1
        elif next_state == carla.TrafficLightState.Yellow:
            next_state_id = 2
        elif next_state == carla.TrafficLightState.Green:
            next_state_id = 3
        else:
            next_state_id = 0

        all_lights = self._collect_all_lights()
        binary_mask, all_light_ids, all_light_states = [], [], []
        all_distances, all_stopline_locations, all_time_to_next_change = [], [], []
        all_next_states, all_is_lane_relevant = [], []
        for light in all_lights[:self._max_detection_number]:
            binary_mask.append(1)
            all_light_ids.append([light['id']])
            all_light_states.append([light['state_id']])
            all_distances.append([light['distance']])
            all_stopline_locations.append(light['stopline_location'])
            all_time_to_next_change.append([light['time_to_next_change']])
            all_next_states.append([light['next_state_id']])
            all_is_lane_relevant.append(light['is_lane_relevant'])
        for _ in range(self._max_detection_number - len(binary_mask)):
            binary_mask.append(0)
            all_light_ids.append([-1])
            all_light_states.append([0.0])
            all_distances.append([0.0])
            all_stopline_locations.append([0.0, 0.0, 0.0])
            all_time_to_next_change.append([-1.0])
            all_next_states.append([0.0])
            all_is_lane_relevant.append(0)

        obs = {
            'at_red_light': int(
                self._parent_actor.vehicle.is_at_traffic_light()
                and light_state == carla.TrafficLightState.Red
            ),
            'exist': int(light_state is not None),
            'light_id': np.array([light_id], dtype=np.int32),
            'light_state': np.array([light_state_id], dtype=np.float32),
            'distance_to_stopline': np.array([distance], dtype=np.float32),
            'stopline_location': np.array(light_loc, dtype=np.float32),
            'time_to_next_change': np.array([time_to_next_change], dtype=np.float32),
            'next_state': np.array([next_state_id], dtype=np.float32),
            'distance_rl_ratio': np.array([dist_rl_ratio], dtype=np.float32),
            'ttc_phase_end_ratio': np.array([ttc_phase_end_ratio], dtype=np.float32),
            'is_lane_relevant': int(light_state is not None),
            'binary_mask': np.array(binary_mask, dtype=np.int8),
            'all_light_ids': np.array(all_light_ids, dtype=np.int32),
            'all_light_states': np.array(all_light_states, dtype=np.float32),
            'all_distances': np.array(all_distances, dtype=np.float32),
            'all_stopline_locations': np.array(all_stopline_locations, dtype=np.float32),
            'all_time_to_next_change': np.array(all_time_to_next_change, dtype=np.float32),
            'all_next_states': np.array(all_next_states, dtype=np.float32),
            'all_is_lane_relevant': np.array(all_is_lane_relevant, dtype=np.int8),
            'total_count': np.array([len(all_lights)], dtype=np.int32),
            'overflow_count': np.array([max(0, len(all_lights) - self._max_detection_number)], dtype=np.int32),
            'trigger_location': np.array(light_loc, dtype=np.float32),
            'trigger_square': np.zeros((5, 3), dtype=np.float32)
        }
        return obs

    def clean(self):
        self._parent_actor = None
