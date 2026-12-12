"""Scripted pedestrians crossing in front of the ego, for the pedestrian sets of the collection.

CARLA's walkers rarely step in front of a moving car, so the crossings of the pedestrian sets are made here. When
the ego drives at >= min_speed on an ordinary road (no junction between it and the
crossing point, nor just after it), one walker is placed at the roadside ahead, next to the ego's route, about t_arrive
seconds away at the current speed. It stands still, then walks straight across the ego's lane, timed to step into the
lane lead_s seconds before the ego would arrive, and with probability pause_prob it stands still in the middle of the
lane for pause_s, as a hesitating pedestrian does. (Timed to reach the lane centre together with the ego, the walker
would step in during the last second: the expert would never see a pedestrian in its path and never brake.) The
expert sees it (the BEV draws every walker of the world) and brakes; the
collection's pedestrian late brake (perturbation.EventConfig.ped_late_*) makes half of these encounters near misses and
half collisions. The walker is removed once it has crossed, after max_life_s, when it is dead (run over), or when the
episode ends. A crossing that cannot be placed (blocked spawn point, junction ahead) is simply skipped.

mode "junction_exit": the crossing is placed on the road the ego turns into, just past the junction, where CARLA's
crosswalks lie, a scenario that is rare in the base corpus (the "road" mode keeps
junction_clear_m away from junctions). When the next junction on the route starts junction_min_m..junction_max_m ahead,
the route turns there (turns: left / right / straight) and the light at the junction's line on the route is green
long enough for the ego to pass it (else the ego stops there and the walker crosses unseen), the crossing
point is exit_offset_min..exit_offset_max metres past the end of the junction on the ego's exit lane; the walker is
placed and timed as above, with the ego's arrival estimated at min(current speed, turn_speed) along the route.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CrossingConfig:
    enabled: bool = False
    min_gap_steps: int = 300         # steps from the end of one crossing to the next one's start
    start_prob: float = 0.05         # per eligible step, so that crossings do not always start at the same places
    min_speed: float = 3.0           # ego speed [m/s]
    t_arrive_min: float = 2.5        # the ego reaches the crossing point after this many seconds (current speed)
    t_arrive_max: float = 4.5
    min_distance_m: float = 8.0      # crossing point along the route [m]
    max_distance_m: float = 40.0
    side_offset_min: float = 1.0     # the walker starts this far beyond the edge of the ego's lane [m]
    side_offset_max: float = 3.0
    speed_min: float = 1.2           # walking speed [m/s]
    speed_max: float = 2.5
    lead_min_s: float = 1.0          # the walker steps into the ego's lane this long before the ego would arrive
    lead_max_s: float = 2.5
    pause_prob: float = 0.5          # ... and stands still in the middle of the lane for a while
    pause_min_s: float = 1.0
    pause_max_s: float = 3.0
    max_life_s: float = 15.0
    junction_clear_m: float = 10.0   # no junction on the route up to this far beyond the crossing point
    dt: float = 0.1                  # simulator step [s]
    mode: str = "road"               # "road" (an ordinary road ahead) | "junction_exit" (the road the ego turns into)
    junction_min_m: float = 5.0      # junction_exit: the next junction starts this far ahead on the route [m]
    junction_max_m: float = 25.0
    exit_offset_min: float = 1.0     # junction_exit: crossing point this far past the end of the junction [m]
    exit_offset_max: float = 3.0
    turns: tuple = ("left", "right")  # junction_exit: the route's options through the junction that get a crossing
    turn_speed: float = 5.0          # junction_exit: the ego's speed through the junction assumed for the timing [m/s]

    def validate(self) -> None:
        if self.mode not in ("road", "junction_exit"):
            raise ValueError("crossing mode must be 'road' or 'junction_exit'")
        if not set(self.turns) <= {"left", "right", "straight"} or not self.turns:
            raise ValueError("crossing turns must be a non-empty subset of left, right, straight")
        if not (0.0 <= float(self.junction_min_m) <= float(self.junction_max_m)
                and 0.0 <= float(self.exit_offset_min) <= float(self.exit_offset_max) and float(self.turn_speed) > 0.0):
            raise ValueError("crossing junction_min_m <= junction_max_m, exit offsets or turn_speed are invalid")
        if not 0.0 <= float(self.start_prob) <= 1.0 or not 0.0 <= float(self.pause_prob) <= 1.0:
            raise ValueError("crossing start_prob and pause_prob must be in [0, 1]")
        for lo, hi in (("t_arrive_min", "t_arrive_max"), ("min_distance_m", "max_distance_m"),
                       ("side_offset_min", "side_offset_max"), ("speed_min", "speed_max"), ("lead_min_s", "lead_max_s"),
                       ("pause_min_s", "pause_max_s")):
            if not 0.0 < float(getattr(self, lo)) <= float(getattr(self, hi)):
                raise ValueError(f"crossing {lo} <= {hi} must be positive")
        if int(self.min_gap_steps) < 0 or float(self.max_life_s) <= 0.0 or float(self.dt) <= 0.0:
            raise ValueError("crossing min_gap_steps, max_life_s or dt is invalid")

    def to_dict(self) -> dict:
        return asdict(self)


def route_point_ahead(route_plan, ego_location, distance_m: float, clear_m: float):
    """The waypoint of the route `distance_m` ahead of the ego, or None when the route is too short or a junction lies
    on it before that point or within `clear_m` after it. route_plan: [(carla.Waypoint, RoadOption), ...] from the
    ego's local target on (TaskVehicle.route_plan)."""
    if not route_plan:
        return None
    travelled = 0.0
    prev = ego_location
    target = None
    for wp, _ in route_plan:
        loc = wp.transform.location
        travelled += math.hypot(loc.x - prev.x, loc.y - prev.y)
        prev = loc
        if wp.is_junction:
            return None
        if target is None and travelled >= distance_m:
            target = wp
        if target is not None and travelled >= distance_m + clear_m:
            return target
    return None


TURN_NAMES = {"LEFT": "left", "RIGHT": "right", "STRAIGHT": "straight"}


def junction_exit_ahead(route_plan, ego_location, min_m: float, max_m: float, turns):
    """The next junction on the route: (the first waypoint after it, that waypoint's distance along the route [m], turn,
    distance to the junction's first waypoint [m]), or None when the junction starts outside min_m..max_m ahead, its
    option is not in `turns`, or the ego is already in a junction. GlobalRoutePlanner.trace_route lists the junction's
    own waypoints (1 m apart) with the turn's RoadOption (LEFT / RIGHT / STRAIGHT, from _turn_decision), and the roads
    before and after it with LANEFOLLOW (or a lane change)."""
    if not route_plan:
        return None
    travelled = 0.0
    prev = ego_location
    start = turn = None
    for i, (wp, option) in enumerate(route_plan):
        loc = wp.transform.location
        travelled += math.hypot(loc.x - prev.x, loc.y - prev.y)
        prev = loc
        name = getattr(option, "name", str(option))
        if start is None:
            if name in TURN_NAMES:
                if i == 0:
                    return None                       # the ego is in the junction
                start, turn = travelled, TURN_NAMES[name]
                if not min_m <= start <= max_m or turn not in turns:
                    return None
            elif travelled > max_m:
                return None
            continue
        if name not in TURN_NAMES:                    # the first waypoint past the junction
            return wp, travelled, turn, start
    return None


def light_on_route(stops, route_plan, ego_location, until_m: float):
    """The traffic light whose stop line lies on the route within until_m ahead, or None. stops: [(location, yaw [deg],
    light)]: the stop lines the BEV draws (carla_gym TrafficLightHandler: each lane of a light's trigger volume advanced
    to the junction) and CARLA's TrafficLight.get_stop_waypoints(); a route waypoint (1 m apart) within 2 m of a stop
    line and heading within 45 deg of it passes it. Road and lane ids are not compared: a stop waypoint can lie on
    another lane section than the route's waypoints (2 of 26 crossings of the first half hour of the run were placed
    at a red line found this way only). (Vehicle.get_traffic_light_state reports a light only once the car is in its
    trigger volume near the line; the waypoint's landmarks missed the lights at the junctions.)"""
    travelled = 0.0
    prev = ego_location
    for wp, _ in route_plan:
        loc = wp.transform.location
        travelled += math.hypot(loc.x - prev.x, loc.y - prev.y)
        prev = loc
        if travelled > until_m:
            return None
        yaw = float(wp.transform.rotation.yaw)
        for stop, stop_yaw, light in stops:
            if (math.hypot(loc.x - stop.x, loc.y - stop.y) <= 2.0
                    and abs((yaw - stop_yaw + 180.0) % 360.0 - 180.0) <= 45.0):
                return light
    return None


def stop_lines(world) -> list:
    """[(location, yaw, light)] of every traffic light's stop lines: the BEV's (TrafficLightHandler, set up by the
    environment's reset for this world) and CARLA's own stop waypoints."""
    out = []
    try:
        from carla_gym.utils.traffic_light import TrafficLightHandler
        for light, wps in zip(TrafficLightHandler.list_tl_actor, TrafficLightHandler.list_stopline_wps):
            out += [(wp.transform.location, float(wp.transform.rotation.yaw), light) for wp in wps]
    except (ImportError, AttributeError):
        pass
    for light in world.get_actors().filter("traffic.traffic_light"):
        out += [(wp.transform.location, float(wp.transform.rotation.yaw), light) for wp in light.get_stop_waypoints()]
    return out


class PedestrianCrossing:
    """One scripted crossing at a time; step() is called after every simulator step of the episode."""

    def __init__(self, config: CrossingConfig, seed: int):
        config.validate()
        self.cfg = config
        self.rng = np.random.default_rng(int(seed))
        self.walker = None
        self.state = "idle"
        self.steps_since = 0
        self.delay_left = 0
        self.life = 0
        self.direction = None
        self.speed = 0.0
        self.start_location = None
        self.cross_distance = 0.0
        self.to_centre = 0.0
        self.pause_steps = 0
        self.pause_left = 0
        self.count = 0
        self._stops = None                                # stop lines of the world's traffic lights (junction_exit mode)
        self.skips = {"red_yellow": 0, "green_short": 0}   # junction_exit starts refused for the light

    # ------------------------------------------------------------------ lifecycle
    def clean(self) -> None:
        """Destroy the scripted walker, if any (the episode ends, or it has crossed)."""
        if self.walker is not None:
            try:
                if self.walker.is_alive:
                    self.walker.destroy()
            except RuntimeError:
                pass
        self.walker = None
        self.state = "idle"
        self.steps_since = 0

    def reset(self) -> None:
        self.clean()
        self.count = 0
        self._stops = None
        self.skips = {"red_yellow": 0, "green_short": 0}

    # ------------------------------------------------------------------ per step
    def step(self, world, ego_vehicle, route_plan) -> dict | None:
        """Advance the crossing by one simulator step; returns its description when a new crossing starts."""
        import carla

        cfg = self.cfg
        if self.state == "idle":
            self.steps_since += 1
            if self.steps_since < int(cfg.min_gap_steps) or self.rng.random() >= float(cfg.start_prob):
                return None
            return self._start(world, ego_vehicle, route_plan, carla)
        if self.walker is None or not self.walker.is_alive:
            self.clean()                                     # run over, or removed by the simulator
            return None
        self.life += 1
        if self.state == "wait":
            self.delay_left -= 1
            if self.delay_left <= 0:
                self._walk(carla)
        elif self.state == "pause":
            self.pause_left -= 1
            if self.pause_left <= 0:
                self._walk(carla)
        elif self.state == "walk":
            loc = self.walker.get_location()
            walked = math.hypot(loc.x - self.start_location.x, loc.y - self.start_location.y)
            if walked >= self.cross_distance:
                self.clean()
                return None
            if self.pause_steps > 0 and walked >= self.to_centre:      # stand in the middle of the lane
                self.pause_left, self.pause_steps = self.pause_steps, 0
                self._stand(carla)
                self.state = "pause"
        if self.life * float(cfg.dt) >= float(cfg.max_life_s):
            self.clean()
        return None

    def _walk(self, carla) -> None:
        d = self.direction
        self.walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(d[0], d[1], 0.0), speed=float(self.speed),
                                                      jump=False))
        self.state = "walk"

    def _stand(self, carla) -> None:
        d = self.direction
        self.walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(d[0], d[1], 0.0), speed=0.0, jump=False))

    def _start(self, world, ego_vehicle, route_plan, carla) -> dict | None:
        cfg = self.cfg
        vel = ego_vehicle.get_velocity()
        v = math.hypot(vel.x, vel.y)
        if v < float(cfg.min_speed):
            return None
        extra = {}
        if cfg.mode == "junction_exit":
            found = junction_exit_ahead(route_plan, ego_vehicle.get_location(), float(cfg.junction_min_m),
                                        float(cfg.junction_max_m), tuple(cfg.turns))
            if found is None:
                return None
            exit_wp, exit_m, turn, junction_m = found
            if self._stops is None:
                self._stops = stop_lines(world)
            light = light_on_route(self._stops, route_plan, ego_vehicle.get_location(), junction_m + 1.0)
            if light is None:                         # close to the line its route waypoints are already consumed:
                light = ego_vehicle.get_traffic_light()   # the light whose trigger volume the ego is in, if any
            green_left = None
            if light is not None:                     # the ego would stop at the line; the walker would cross unseen
                if light.state in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow):
                    self.skips["red_yellow"] += 1
                    return None
                try:                                  # ... also when the green ends before the ego reaches the line
                    green_left = float(light.get_green_time()) - float(light.get_elapsed_time())
                except (RuntimeError, AttributeError):
                    green_left = math.inf
                if green_left < junction_m / max(min(v, float(cfg.turn_speed)), 1.0) + 1.0:
                    self.skips["green_short"] += 1
                    return None
            offset_m = float(self.rng.uniform(cfg.exit_offset_min, cfg.exit_offset_max))
            nxt = exit_wp.next(offset_m) if offset_m > 0.0 else []
            wp = nxt[0] if nxt else exit_wp
            distance = exit_m + (offset_m if nxt else 0.0)
            t_arrive = distance / max(min(v, float(cfg.turn_speed)), 1.0)
            if t_arrive < float(cfg.lead_min_s):
                return None
            extra = {"mode": "junction_exit", "turn": turn, "junction_m": round(junction_m, 1),
                     "exit_m": round(exit_m, 1),
                     "green_left_s": None if green_left is None or math.isinf(green_left) else round(green_left, 1),
                     "skips_red_yellow": self.skips["red_yellow"], "skips_green_short": self.skips["green_short"]}
        else:
            t_arrive = float(self.rng.uniform(cfg.t_arrive_min, cfg.t_arrive_max))
            distance = float(np.clip(v * t_arrive, cfg.min_distance_m, cfg.max_distance_m))
            wp = route_point_ahead(route_plan, ego_vehicle.get_location(), distance, float(cfg.junction_clear_m))
            if wp is None:
                return None
        right = wp.transform.get_right_vector()
        rn = math.hypot(right.x, right.y)
        if rn < 1e-6:
            return None
        right = (right.x / rn, right.y / rn)
        offset = float(self.rng.uniform(cfg.side_offset_min, cfg.side_offset_max))
        to_centre = 0.5 * float(wp.lane_width) + offset
        speed = float(self.rng.uniform(cfg.speed_min, cfg.speed_max))
        first = 1.0 if self.rng.random() < 0.5 else -1.0
        blueprints = world.get_blueprint_library().filter("walker.pedestrian.*")
        bp = blueprints[int(self.rng.integers(len(blueprints)))]
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        centre = wp.transform.location
        walker = None
        side = first
        for side in (first, -first):                         # the other roadside when the first is blocked
            loc = carla.Location(centre.x + side * right[0] * to_centre, centre.y + side * right[1] * to_centre,
                                 centre.z + 1.0)
            direction = (-side * right[0], -side * right[1])
            yaw = math.degrees(math.atan2(direction[1], direction[0]))
            walker = world.try_spawn_actor(bp, carla.Transform(loc, carla.Rotation(yaw=yaw)))
            if walker is not None:
                break
        if walker is None:
            self.steps_since = max(0, int(cfg.min_gap_steps) - 50)      # try again in 5 s
            return None
        lead = float(self.rng.uniform(cfg.lead_min_s, min(cfg.lead_max_s, t_arrive)))
        # stand, then walk, so as to step into the lane (offset metres away) `lead` seconds before the ego arrives
        t_start = max(0.0, t_arrive - lead - offset / speed)
        pause = float(self.rng.uniform(cfg.pause_min_s, cfg.pause_max_s)) if self.rng.random() < cfg.pause_prob else 0.0
        self.walker = walker
        self.direction = direction
        self.speed = speed
        self.start_location = carla.Location(loc.x, loc.y, loc.z)
        self.cross_distance = 2.0 * to_centre
        self.to_centre = to_centre
        self.pause_steps = int(round(pause / float(cfg.dt)))
        self.delay_left = int(round(t_start / float(cfg.dt)))
        self.life = 0
        self.count += 1
        self.state = "wait"
        self._stand(carla)
        if self.delay_left <= 0:
            self._walk(carla)
        self.skips = {"red_yellow": 0, "green_short": 0}
        if extra:                                         # where the walker stands, in the ego's frame [m]
            tf = ego_vehicle.get_transform()
            fwd, rgt = tf.get_forward_vector(), tf.get_right_vector()
            dx, dy = loc.x - tf.location.x, loc.y - tf.location.y
            extra["walker_fwd_m"] = round(dx * fwd.x + dy * fwd.y, 1)
            extra["walker_right_m"] = round(dx * rgt.x + dy * rgt.y, 1)
        return {"index": int(self.count), "ego_speed": round(v, 2), "distance_m": round(distance, 1),
                "t_arrive_s": round(t_arrive, 2), "side": "right" if side > 0 else "left",
                "offset_m": round(offset, 2), "lane_width_m": round(float(wp.lane_width), 2),
                "walk_speed": round(speed, 2), "start_delay_s": round(t_start, 2), "lead_s": round(lead, 2),
                "pause_s": round(pause, 2), **extra}
