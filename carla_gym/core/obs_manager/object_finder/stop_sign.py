import numpy as np
from gym import spaces
import carla
import carla_gym.utils.transforms as trans_utils
from carla_gym.core.obs_manager.obs_manager import ObsManagerBase


class ObsManager(ObsManagerBase):

    def __init__(self, obs_configs):
        self._parent_actor = None
        self._distance_threshold = obs_configs['distance_threshold']
        self._max_detection_number = obs_configs.get('max_detection_number', 20)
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
            'at_stop_sign': spaces.Discrete(2),
            'exist': spaces.Discrete(2),
            'stop_sign_id': spaces.Box(low=-1, high=1000000, shape=(1,), dtype=np.int32),
            'distance': spaces.Box(low=-1.0, high=1000.0, shape=(1,), dtype=np.float32),
            'relative_location': spaces.Box(low=-1000.0, high=1000.0, shape=(3,), dtype=np.float32),
            'in_effect_zone': spaces.Discrete(2),
            'stop_completed': spaces.Discrete(2),
            'affected_by_stop': spaces.Discrete(2),
            'binary_mask': spaces.MultiBinary(self._max_detection_number),
            'all_stop_sign_ids': spaces.Box(low=-1, high=1000000, shape=(self._max_detection_number, 1), dtype=np.int32),
            'all_distances': spaces.Box(low=0.0, high=1e3, shape=(self._max_detection_number, 1), dtype=np.float32),
            'all_relative_locations': spaces.Box(
                low=-self._range_limit, high=self._range_limit, shape=(self._max_detection_number, 3), dtype=np.float32),
            'all_in_effect_zone': spaces.MultiBinary(self._max_detection_number),
            'all_stop_completed': spaces.Box(low=-1, high=1, shape=(self._max_detection_number, 1), dtype=np.int8),
            'all_is_target': spaces.MultiBinary(self._max_detection_number),
            'total_count': spaces.Box(low=0, high=255, shape=(1,), dtype=np.int32),
            'overflow_count': spaces.Box(low=0, high=255, shape=(1,), dtype=np.int32),
        })

    def attach_ego_vehicle(self, parent_actor):
        self._parent_actor = parent_actor

    def _in_bev_crop(self, location_in_ev):
        if self._crop_half_width_m is None:
            return True
        x, y = location_in_ev[0], location_in_ev[1]
        return (-self._crop_rear_m <= x <= self._crop_front_m) and (abs(y) <= self._crop_half_width_m)

    def _collect_all_stop_signs(self, ev_loc, ev_transform, criteria_stop):
        all_stop_signs = []
        target_stop_sign = criteria_stop._target_stop_sign
        for stop_sign in criteria_stop._list_stop_signs:
            stop_t = stop_sign.get_transform()
            stop_loc = stop_t.transform(stop_sign.trigger_volume.location)
            loc_in_ev_ref = trans_utils.loc_global_to_ref(stop_loc, ev_transform)
            relative_location = np.array([loc_in_ev_ref.x, loc_in_ev_ref.y, loc_in_ev_ref.z], dtype=np.float32)
            if not self._in_bev_crop(relative_location):
                continue

            is_target = int(target_stop_sign is not None and stop_sign.id == target_stop_sign.id)
            stop_completed = int(criteria_stop._stop_completed) if is_target else -1
            all_stop_signs.append({
                'id': stop_sign.id,
                'distance': ev_loc.distance(stop_loc),
                'relative_location': relative_location,
                'in_effect_zone': int(criteria_stop.is_affected_by_stop(ev_loc, stop_sign)),
                'stop_completed': stop_completed,
                'is_target': is_target,
            })
        all_stop_signs = sorted(all_stop_signs, key=lambda x: x['distance'])
        return all_stop_signs

    def get_observation(self):
        ev_loc = self._parent_actor.vehicle.get_location()
        ev_transform = self._parent_actor.vehicle.get_transform()
        stop_sign = self._parent_actor.criteria_stop._target_stop_sign
        criteria_stop = self._parent_actor.criteria_stop
        all_stop_signs = self._collect_all_stop_signs(ev_loc, ev_transform, criteria_stop)

        at_stop_sign = 0
        exist = 0
        stop_sign_id = -1
        distance = -1.0
        relative_location = np.zeros((3,), dtype=np.float32)
        in_effect_zone = 0
        stop_completed = int(criteria_stop._stop_completed)
        affected_by_stop = int(criteria_stop._affected_by_stop)
        if (stop_sign is not None) and (not self._parent_actor.criteria_stop._stop_completed):
            exist = 1
            stop_sign_id = stop_sign.id
            stop_t = stop_sign.get_transform()
            stop_loc = stop_t.transform(stop_sign.trigger_volume.location)
            loc_in_ev = trans_utils.loc_global_to_ref(stop_loc, ev_transform)
            relative_location = np.array([loc_in_ev.x, loc_in_ev.y, loc_in_ev.z], dtype=np.float32)
            distance = carla.Location(stop_loc).distance(ev_loc)
            in_effect_zone = int(criteria_stop.is_affected_by_stop(ev_loc, stop_sign))

            if carla.Location(stop_loc).distance(ev_loc) < self._distance_threshold:
                at_stop_sign = 1

        binary_mask, all_stop_sign_ids, all_distances = [], [], []
        all_relative_locations, all_in_effect_zone = [], []
        all_stop_completed, all_is_target = [], []
        for sign in all_stop_signs[:self._max_detection_number]:
            binary_mask.append(1)
            all_stop_sign_ids.append([sign['id']])
            all_distances.append([sign['distance']])
            all_relative_locations.append(sign['relative_location'])
            all_in_effect_zone.append(sign['in_effect_zone'])
            all_stop_completed.append([sign['stop_completed']])
            all_is_target.append(sign['is_target'])
        for _ in range(self._max_detection_number - len(binary_mask)):
            binary_mask.append(0)
            all_stop_sign_ids.append([-1])
            all_distances.append([0.0])
            all_relative_locations.append([0.0, 0.0, 0.0])
            all_in_effect_zone.append(0)
            all_stop_completed.append([-1])
            all_is_target.append(0)

        obs = {
            'at_stop_sign': at_stop_sign,
            'exist': exist,
            'stop_sign_id': np.array([stop_sign_id], dtype=np.int32),
            'distance': np.array([distance], dtype=np.float32),
            'relative_location': relative_location,
            'in_effect_zone': in_effect_zone,
            'stop_completed': stop_completed,
            'affected_by_stop': affected_by_stop,
            'binary_mask': np.array(binary_mask, dtype=np.int8),
            'all_stop_sign_ids': np.array(all_stop_sign_ids, dtype=np.int32),
            'all_distances': np.array(all_distances, dtype=np.float32),
            'all_relative_locations': np.array(all_relative_locations, dtype=np.float32),
            'all_in_effect_zone': np.array(all_in_effect_zone, dtype=np.int8),
            'all_stop_completed': np.array(all_stop_completed, dtype=np.int8),
            'all_is_target': np.array(all_is_target, dtype=np.int8),
            'total_count': np.array([len(all_stop_signs)], dtype=np.int32),
            'overflow_count': np.array([max(0, len(all_stop_signs) - self._max_detection_number)], dtype=np.int32),
        }
        return obs

    def clean(self):
        self._parent_actor = None
