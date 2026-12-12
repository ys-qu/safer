import numpy as np
import carla
import math
import carla_gym.utils.transforms as trans_utils
from carla_gym.core.obs_manager.object_finder.vehicle import ObsManager as OmVehicle
from carla_gym.core.obs_manager.object_finder.pedestrian import ObsManager as OmPedestrian

from carla_gym.utils.traffic_light import TrafficLightHandler
from carla_gym.utils.hazard_actor import lbc_hazard_vehicle, lbc_hazard_walker


class TTCCalculator:
    """
    TTC based on vehicles ahead in same lane.
    Robust to CARLA versions where Vector3D has no length()/dot()/make_unit_vector().
    """
    TTC_THRESHOLD = 100.0
    DIST_THRESHOLD = 100.0

    @staticmethod
    def _norm(v):
        return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

    @staticmethod
    def _dot(a, b):
        return a.x * b.x + a.y * b.y + a.z * b.z

    @staticmethod
    def _unit(v, eps=1e-6):
        n = TTCCalculator._norm(v)
        if n < eps:
            return carla.Vector3D(0.0, 0.0, 0.0)
        return carla.Vector3D(v.x / n, v.y / n, v.z / n)

    @staticmethod
    def is_vehicle_ahead(ego_vehicle, carla_map, target_location):
        ego_location = ego_vehicle.get_location()
        ego_wp = carla_map.get_waypoint(ego_location)
        tar_wp = carla_map.get_waypoint(target_location)

        # only same road & lane
        if tar_wp.road_id != ego_wp.road_id or tar_wp.lane_id != ego_wp.lane_id:
            return False

        ego_forward = ego_vehicle.get_transform().get_forward_vector()  # Vector3D
        to_target = target_location - ego_location                      # Vector3D (in your version)
        distance = TTCCalculator._norm(to_target)

        if distance > TTCCalculator.DIST_THRESHOLD:
            return False

        # ahead if cos(angle)>0  <=> dot(fwd, unit(to_target))>0
        to_target_unit = carla.Vector3D(to_target.x / (distance + 1e-6),
                                        to_target.y / (distance + 1e-6),
                                        to_target.z / (distance + 1e-6))
        return TTCCalculator._dot(ego_forward, to_target_unit) > 0.0

    @staticmethod
    def find_nearby_vehicles(world, ego_vehicle, carla_map):
        nearby = []
        for v in world.get_actors().filter("vehicle.*"):
            if v.id == ego_vehicle.id:
                continue
            if TTCCalculator.is_vehicle_ahead(ego_vehicle, carla_map, v.get_location()):
                nearby.append(v)
        return nearby

    @staticmethod
    def get_ttc_to_target(ego_vehicle, target_vehicle):
        ego_loc = ego_vehicle.get_location()
        tar_loc = target_vehicle.get_location()

        disp = tar_loc - ego_loc
        dist = TTCCalculator._norm(disp)
        if dist < 1e-3:
            return 0.0

        disp_unit = carla.Vector3D(disp.x / (dist + 1e-6),
                                   disp.y / (dist + 1e-6),
                                   disp.z / (dist + 1e-6))

        ego_v = ego_vehicle.get_velocity()
        tar_v = target_vehicle.get_velocity()

        # relative velocity (ego - target)
        rel_v = carla.Vector3D(ego_v.x - tar_v.x, ego_v.y - tar_v.y, ego_v.z - tar_v.z)

        # closing speed along LOS
        closing_speed = TTCCalculator._dot(rel_v, disp_unit)
        if closing_speed <= 0.5:
            return TTCCalculator.TTC_THRESHOLD

        return min(TTCCalculator.TTC_THRESHOLD, dist / closing_speed)

    @staticmethod
    def get_ttc(ego_vehicle, world, carla_map):
        nearby_vehicles = TTCCalculator.find_nearby_vehicles(world, ego_vehicle, carla_map)
        min_ttc = TTCCalculator.TTC_THRESHOLD
        for v in nearby_vehicles:
            ttc = TTCCalculator.get_ttc_to_target(ego_vehicle, v)
            if ttc < min_ttc:
                min_ttc = ttc
        return min_ttc


class ValeoAction(object):

    def __init__(self, ego_vehicle):
        self._ego_vehicle = ego_vehicle

        self.om_vehicle = OmVehicle({'max_detection_number': 10, 'distance_threshold': 15})
        self.om_pedestrian = OmPedestrian({'max_detection_number': 10, 'distance_threshold': 15})
        self.om_vehicle.attach_ego_vehicle(self._ego_vehicle)
        self.om_pedestrian.attach_ego_vehicle(self._ego_vehicle)

        self._maxium_speed = 6.0
        self._last_steer = 0.0
        self._tl_offset = -0.8 * self._ego_vehicle.vehicle.bounding_box.extent.x

        # ---- cost terms: a diagnostic written to reward_debug; they do not enter the reward ----
        self._lane_tol_m = 0.8          # lateral offset tolerated before the lane cost starts [m]
        self._ttc_risk_thr_s = 3.0      # time to collision below which the TTC cost starts [s]
        self._close_gate_m = 5.0        # red-light / stop-sign cost only within this gap to the stop line [m]
        self._hard_terminal_cost = 10.0

        self._w_cost = {
            "near_vehicle": 0.5,
            "near_ped": 1.0,
            "red_light": 2.0,
            "stop": 2.0,
            "lane": 0.5,
            "ttc": 0.5,
            "terminal": 1.0,
        }

    def get(self, terminal_reward):
        ev_transform = self._ego_vehicle.vehicle.get_transform()
        ev_control = self._ego_vehicle.vehicle.get_control()
        ev_vel = self._ego_vehicle.vehicle.get_velocity()
        ev_speed = np.linalg.norm(np.array([ev_vel.x, ev_vel.y]))

        # action (smoothness)
        previous_steer = float(self._last_steer)
        current_steer = float(ev_control.steer)
        if abs(current_steer - previous_steer) > 0.01:
            r_action = -0.1
        else:
            r_action = 0.0
        self._last_steer = current_steer

        # desired_speed
        obs_vehicle = self.om_vehicle.get_observation()
        obs_pedestrian = self.om_pedestrian.get_observation()

        hazard_vehicle_loc = lbc_hazard_vehicle(obs_vehicle, proximity_threshold=9.5)
        hazard_ped_loc = lbc_hazard_walker(obs_pedestrian, proximity_threshold=9.5)
        light_state, light_loc, _ = TrafficLightHandler.get_light_state(
            self._ego_vehicle.vehicle, offset=self._tl_offset, dist_threshold=18.0
        )

        desired_spd_veh = desired_spd_ped = desired_spd_rl = desired_spd_stop = self._maxium_speed

        # keep "gap distances" for cost computation
        dist_veh_gap = dist_ped_gap = dist_rl_gap = dist_stop_gap = None

        if hazard_vehicle_loc is not None:
            dist_veh_gap = max(0.0, np.linalg.norm(hazard_vehicle_loc[0:2]) - 8.0)
            desired_spd_veh = self._maxium_speed * np.clip(dist_veh_gap, 0.0, 5.0) / 5.0

        if hazard_ped_loc is not None:
            dist_ped_gap = max(0.0, np.linalg.norm(hazard_ped_loc[0:2]) - 6.0)
            desired_spd_ped = self._maxium_speed * np.clip(dist_ped_gap, 0.0, 5.0) / 5.0

        if (light_state == carla.TrafficLightState.Red or light_state == carla.TrafficLightState.Yellow) and (light_loc is not None):
            dist_rl_gap = max(0.0, np.linalg.norm(light_loc[0:2]) - 5.0)
            desired_spd_rl = self._maxium_speed * np.clip(dist_rl_gap, 0.0, 5.0) / 5.0

        # stop sign
        stop_sign = self._ego_vehicle.criteria_stop._target_stop_sign
        stop_loc = None
        if (stop_sign is not None) and (not self._ego_vehicle.criteria_stop._stop_completed):
            trans = stop_sign.get_transform()
            tv_loc = stop_sign.trigger_volume.location
            loc_in_world = trans.transform(tv_loc)
            loc_in_ev = trans_utils.loc_global_to_ref(loc_in_world, ev_transform)
            stop_loc = np.array([loc_in_ev.x, loc_in_ev.y, loc_in_ev.z], dtype=np.float32)
            dist_stop_gap = max(0.0, np.linalg.norm(stop_loc[0:2]) - 5.0)
            desired_spd_stop = self._maxium_speed * np.clip(dist_stop_gap, 0.0, 5.0) / 5.0

        desired_speed = min(self._maxium_speed, desired_spd_veh, desired_spd_ped, desired_spd_rl, desired_spd_stop)

        # r_speed
        r_speed = 1.0 - np.abs(ev_speed - desired_speed) / self._maxium_speed

        # r_position
        wp_transform = self._ego_vehicle.get_route_transform()
        d_vec = ev_transform.location - wp_transform.location
        np_d_vec = np.array([d_vec.x, d_vec.y], dtype=np.float32)
        wp_unit_forward = wp_transform.rotation.get_forward_vector()
        np_wp_unit_right = np.array([-wp_unit_forward.y, wp_unit_forward.x], dtype=np.float32)

        lateral_distance = np.abs(np.dot(np_wp_unit_right, np_d_vec))
        r_position = -1.0 * (lateral_distance / 2.0)

        # r_rotation
        angle_difference = np.deg2rad(np.abs(trans_utils.cast_angle(
            ev_transform.rotation.yaw - wp_transform.rotation.yaw)))
        r_rotation = -1.0 * angle_difference

        reward = r_speed + r_position + r_rotation + terminal_reward + r_action

        # =========================================================
        # COST = soft risk cost + hard terminal cost
        # =========================================================
        def gap_to_risk(gap, max_gap=5.0):
            # gap in [0..max_gap] -> risk in [1..0]
            if gap is None:
                return 0.0
            return float(1.0 - np.clip(gap, 0.0, max_gap) / max_gap)

        def overspeed_cost(cur_v, target_v, v_ref):
            # penalize being faster than context-based target speed
            if target_v is None:
                return 0.0
            dv = max(0.0, cur_v - target_v)
            return float(np.clip(dv / (v_ref + 1e-6), 0.0, 1.0))

        # near vehicle
        if dist_veh_gap is None:
            c_near_vehicle = 0.0
        else:
            c_near_vehicle = gap_to_risk(dist_veh_gap, 5.0) * overspeed_cost(
                ev_speed, desired_spd_veh, self._maxium_speed
            )

        # near pedestrian
        if dist_ped_gap is None:
            c_near_ped = 0.0
        else:
            c_near_ped = gap_to_risk(dist_ped_gap, 5.0) * overspeed_cost(
                ev_speed, desired_spd_ped, self._maxium_speed
            )

        # soft: rule-context overspeed risk (only when close to stop line / sign)
        c_red_light = 0.0
        if dist_rl_gap is not None and dist_rl_gap < self._close_gate_m:
            c_red_light = overspeed_cost(ev_speed, desired_spd_rl, self._maxium_speed)

        c_stop = 0.0
        if dist_stop_gap is not None and dist_stop_gap < self._close_gate_m:
            c_stop = overspeed_cost(ev_speed, desired_spd_stop, self._maxium_speed)

        # soft: lane deviation risk
        c_lane = float(np.clip((lateral_distance - self._lane_tol_m) / (self._lane_tol_m + 1e-6), 0.0, 1.0))

        # soft: TTC risk
        world = self._ego_vehicle.vehicle.get_world()
        carla_map = world.get_map()
        min_ttc = TTCCalculator.get_ttc(self._ego_vehicle.vehicle, world, carla_map)

        c_ttc = float(np.clip((self._ttc_risk_thr_s - min_ttc) / self._ttc_risk_thr_s, 0.0, 1.0))

        bad_terminal = (terminal_reward < 0.0)
        c_terminal = 1.0 if bad_terminal else 0.0

        cost_terms = {
            "c_near_vehicle": self._w_cost["near_vehicle"] * c_near_vehicle,
            "c_near_ped": self._w_cost["near_ped"] * c_near_ped,
            "c_red_light": self._w_cost["red_light"] * c_red_light,
            "c_stop": self._w_cost["stop"] * c_stop,
            "c_lane": self._w_cost["lane"] * c_lane,
            "c_ttc": self._w_cost["ttc"] * c_ttc,
            "c_terminal": self._hard_terminal_cost * c_terminal,  # large penalty
        }
        cost = float(sum(cost_terms.values()))

        # ---------------- debug texts ----------------
        if hazard_vehicle_loc is None:
            txt_hazard_veh = '[]'
        else:
            txt_hazard_veh = np.array2string(hazard_vehicle_loc[0:2], precision=1, separator=',', suppress_small=True)
        if hazard_ped_loc is None:
            txt_hazard_ped = '[]'
        else:
            txt_hazard_ped = np.array2string(hazard_ped_loc[0:2], precision=1, separator=',', suppress_small=True)
        if light_loc is None:
            txt_light = '[]'
        else:
            txt_light = np.array2string(light_loc[0:2], precision=1, separator=',', suppress_small=True)
        if stop_loc is None:
            txt_stop = '[]'
        else:
            txt_stop = np.array2string(stop_loc[0:2], precision=1, separator=',', suppress_small=True)

        debug_texts = [
            f'r:{reward:5.2f} rp:{r_position:5.2f} rr:{r_rotation:5.2f}',
            f'ds:{desired_speed:5.2f} rs:{r_speed:5.2f} ra:{r_action:5.2f}',
            f'c:{cost:5.2f} ttc:{min_ttc:4.1f}s '
            f'cv:{cost_terms["c_near_vehicle"]:.2f} cp:{cost_terms["c_near_ped"]:.2f} '
            f'crl:{cost_terms["c_red_light"]:.2f} cst:{cost_terms["c_stop"]:.2f} '
            f'cln:{cost_terms["c_lane"]:.2f} cttc:{cost_terms["c_ttc"]:.2f} '
            f'cterm:{cost_terms["c_terminal"]:.1f}',
            f'veh_ds:{desired_spd_veh:5.2f} {txt_hazard_veh}',
            f'ped_ds:{desired_spd_ped:5.2f} {txt_hazard_ped}',
            f'tl_ds:{desired_spd_rl:5.2f} {light_state}{txt_light}',
            f'st_ds:{desired_spd_stop:5.2f} {txt_stop}',
            f'r_term:{terminal_reward:5.2f}'
        ]

        reward_debug = {
            'debug_texts': debug_texts,
            'cost': cost,
            'cost_terms': cost_terms,
            'min_ttc': float(min_ttc),
            # where the rules above make the ego stop (gap to a red / yellow light or an unfinished stop sign, m;
            # None when there is none)
            'dist_light_gap': None if dist_rl_gap is None else float(dist_rl_gap),
            'dist_stop_gap': None if dist_stop_gap is None else float(dist_stop_gap),
            'bad_terminal': bool(bad_terminal),
            # Stable machine-readable reward decomposition. These are the
            # exact values used above, not recomputed approximations.
            'ego_speed': float(ev_speed),
            'desired_speed': float(desired_speed),
            'lateral_distance': float(lateral_distance),
            'angle_difference': float(angle_difference),
            'previous_steer': previous_steer,
            'current_steer': current_steer,
            'r_speed': float(r_speed),
            'r_position': float(r_position),
            'r_rotation': float(r_rotation),
            'r_action': float(r_action),
            'terminal_reward': float(terminal_reward),
            'reward_total': float(reward),
        }
        return reward, reward_debug
