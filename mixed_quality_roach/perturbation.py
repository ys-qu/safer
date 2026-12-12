from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class NoiseConfig:
    sigma_acc_min: float = 0.03
    sigma_acc_max: float = 1.00
    sigma_steer_min: float = 0.005
    sigma_steer_max: float = 0.30
    corrupt_steps_min: int = 5
    corrupt_steps_max: int = 30
    clean_steps_min: int = 25
    clean_steps_max: int = 100
    severity_steps_min: int = 500
    severity_steps_max: int = 1000
    clean_episode_prob: float = 0.025

    def validate(self) -> None:
        for name in ("sigma_acc", "sigma_steer"):
            lo = float(getattr(self, f"{name}_min"))
            hi = float(getattr(self, f"{name}_max"))
            if lo < 0 or hi < lo:
                raise ValueError(f"invalid {name} interval [{lo}, {hi}]")
        if not 0.0 <= self.clean_episode_prob <= 1.0:
            raise ValueError("clean_episode_prob must be in [0, 1]")
        for phase in ("corrupt", "clean"):
            lo = int(getattr(self, f"{phase}_steps_min"))
            hi = int(getattr(self, f"{phase}_steps_max"))
            if lo <= 0 or hi < lo:
                raise ValueError(f"invalid {phase} interval [{lo}, {hi}]")
        if (
            self.severity_steps_min <= 0
            or self.severity_steps_max < self.severity_steps_min
        ):
            raise ValueError(
                "invalid severity interval "
                f"[{self.severity_steps_min}, {self.severity_steps_max}]"
            )

    def to_dict(self) -> dict:
        return asdict(self)


# event_kind column values (int8 per row)
EVENT_NONE, EVENT_HOLD, EVENT_LATE_BRAKE, EVENT_RECOVERY = 0, 1, 2, 3
EVENT_HAZARD_BRAKE = 4
# 5 and 6 are not used
EVENT_PED_LATE = 7          # pedestrian late brake planned to stop short of the pedestrian (a near miss)
EVENT_PED_COLLIDE = 8       # pedestrian late brake planned so that the expert's brake comes too late


@dataclass(frozen=True)
class EventConfig:
    """Event-triggered overrides for targeted collection (independent of the noise phases).

    hold          the simulator's desired speed jumps from ~0 to the cruising value while the ego has been
                  stopped (green light / lead moved off / stop sign done): brake for hold_steps, so the data
                  contains "should go but stays stopped" states with the expert's start as the teacher label.
    late_brake    the teacher is braking for a hazard the BEV rules see in the ego's path within
                  late_brake_hazard_m: hold throttle for late_brake_steps, so the gap / terminal factors
                  see "wrong action -> consequence" counterfactuals.
    hazard_brake  the mirror of late_brake for an expert that does not brake for hazards (CAT's TD3 expert on
                  MetaDrive): a traffic participant on the route ahead closes in with time to collision
                  <= hazard_brake_ttc_s while the teacher does not brake: brake at a level drawn from
                  [hazard_brake_acc_min, hazard_brake_acc_max] for hazard_brake_steps, keeping the teacher's
                  steering. Off unless hazard_brake_prob > 0; the context then needs hazard_closing_mps.
    ped_late     late_brake for pedestrians only, with both outcomes (keeping the throttle where the expert
                  starts to brake for a pedestrian): the nearest BEV-rule hazard is a pedestrian within ped_late_hazard_m (on, crossing
                  or beside the route: the expert reacts before the pedestrian is in the path, and by then it is
                  usually below 2 m/s), the expert starts to slow (teacher acc <= ped_late_teacher_acc), ego speed in
                  [min, max]: hold a throttle drawn
                  from [ped_late_acc_min, ped_late_acc_max] for a planned number of steps, keeping the teacher's
                  steering, then the expert recovers. With probability ped_late_collide_prob the hold is planned to
                  last until the expert's brake can no longer stop before the pedestrian's position (stopping distance
                  >= gap + ped_late_overshoot_m; event_kind EVENT_PED_COLLIDE), otherwise to end just in time (stopping
                  distance + ped_late_margin_m <= gap; EVENT_PED_LATE); stopping distance = travel during the hold +
                  v_end^2 / (2 late_brake_recoverable_decel). The pedestrian keeps walking, so a planned collision may
                  still be a near miss. Off unless ped_late_prob > 0; the context then needs hazard_is_pedestrian.
    All are followed by a recovery segment in which the expert's action is executed without noise, then
    the paused noise schedule resumes. Events fire in noisy and clean phases alike.
    """
    enabled: bool = False
    hold_prob: float = 1.0
    hold_steps_min: int = 30
    hold_steps_max: int = 80
    hold_stopped_steps: int = 5
    hold_stop_speed: float = 1.0
    # "go" edge: within the last hold_prev_steps steps the simulator's desired speed was <= hold_prev_desired_speed
    # (blocked: red light, stopped lead, stop sign) and now it has risen by >= hold_go_rise above that minimum,
    # OR the expert itself starts (teacher acceleration >= hold_teacher_acc). A light turning green jumps 0 -> 6
    # at once; a lead moving off raises the desired speed slowly with the gap and the expert creeps after it
    # within a few tenths of a second, so the rise threshold is small and "stopped" allows a slow creep.
    hold_go_rise: float = 0.5
    hold_teacher_acc: float = 0.3
    hold_prev_desired_speed: float = 0.5
    hold_prev_steps: int = 10
    # a hold at a traffic light (stop line within hold_light_m ahead on the route) is the priority case: it only
    # has to respect the shorter hold_light_min_gap_steps, so a section event shortly before an intersection never
    # blocks it, while a creeping queue at one light cannot chain holds every few seconds
    hold_light_m: float = 15.0
    hold_light_min_gap_steps: int = 100
    late_brake_prob: float = 0.7
    late_brake_steps_min: int = 5
    late_brake_steps_max: int = 15
    late_brake_teacher_acc: float = -0.3
    late_brake_hazard_m: float = 15.0
    late_brake_min_speed: float = 2.0
    late_brake_max_speed: float = 10.0
    # only when the expert's brake would still avoid the hazard: gap >= v^2 / (2 decel) + margin
    late_brake_recoverable_decel: float = 8.0
    late_brake_margin_m: float = 4.0
    # acceleration the held throttle produces during the override (CARLA: ~5 m/s^2 at full throttle)
    late_brake_full_throttle_accel: float = 5.0
    # None: keep the last executed throttle (max(0, previous acc)); a float forces that acceleration
    late_brake_acc: float | None = None
    recovery_steps_min: int = 30
    recovery_steps_max: int = 60
    min_gap_steps: int = 200
    # hazard brake (off by default): participant ahead on the route within hazard_brake_hazard_m, closing with
    # time to collision <= hazard_brake_ttc_s, ego speed in [min, max], teacher acceleration > teacher_acc_max
    hazard_brake_prob: float = 0.0
    hazard_brake_steps_min: int = 5
    hazard_brake_steps_max: int = 10
    hazard_brake_hazard_m: float = 20.0
    hazard_brake_ttc_s: float = 3.0
    hazard_brake_min_speed: float = 2.0
    hazard_brake_max_speed: float = 10.0
    hazard_brake_teacher_acc_max: float = -0.3
    hazard_brake_acc_min: float = -1.0
    hazard_brake_acc_max: float = -0.3
    # pedestrian late brake (off by default): see the class docstring
    ped_late_prob: float = 0.0
    ped_late_collide_prob: float = 0.5
    ped_late_hazard_m: float = 25.0
    ped_late_teacher_acc: float = -0.1
    ped_late_min_speed: float = 2.0
    ped_late_max_speed: float = 10.0
    ped_late_acc_min: float = 0.2
    ped_late_acc_max: float = 0.8
    ped_late_steps_min: int = 5
    ped_late_steps_max: int = 30
    ped_late_margin_m: float = 1.0
    ped_late_overshoot_m: float = 1.0
    # no pedestrian event with a red / yellow stop line within this distance ahead: there the expert brakes for the
    # light, and the held throttle would run it (an episode ended by a red light, not a pedestrian)
    ped_late_light_clear_m: float = 40.0

    def validate(self) -> None:
        for name in ("hold_prob", "late_brake_prob", "hazard_brake_prob", "ped_late_prob",
                     "ped_late_collide_prob"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not -1.0 <= float(self.hazard_brake_acc_min) <= float(self.hazard_brake_acc_max) <= 0.0:
            raise ValueError("hazard_brake_acc_min <= hazard_brake_acc_max must lie in [-1, 0]")
        if float(self.hazard_brake_ttc_s) <= 0.0 or float(self.hazard_brake_max_speed) < float(self.hazard_brake_min_speed):
            raise ValueError("hazard_brake time to collision or speed window is invalid")
        for prefix in ("hold_steps", "late_brake_steps", "hazard_brake_steps", "ped_late_steps",
                       "recovery_steps"):
            lo = int(getattr(self, f"{prefix}_min"))
            hi = int(getattr(self, f"{prefix}_max"))
            if lo <= 0 or hi < lo:
                raise ValueError(f"invalid {prefix} interval [{lo}, {hi}]")
        if int(self.min_gap_steps) < 0 or int(self.hold_stopped_steps) < 1 or int(self.hold_prev_steps) < 1:
            raise ValueError("min_gap_steps must be >= 0, hold_stopped_steps and hold_prev_steps >= 1")
        if not 0 <= int(self.hold_light_min_gap_steps) <= int(self.min_gap_steps):
            raise ValueError("hold_light_min_gap_steps must lie in [0, min_gap_steps]")
        if float(self.hold_go_rise) <= 0.0:
            raise ValueError("hold_go_rise must be positive")
        if self.late_brake_acc is not None and not -1.0 <= float(self.late_brake_acc) <= 1.0:
            raise ValueError("late_brake_acc must be a valid acceleration command or null")
        if float(self.late_brake_max_speed) < float(self.late_brake_min_speed) or float(self.late_brake_recoverable_decel) <= 0:
            raise ValueError("late_brake speed window or recoverable deceleration is invalid")
        if not 0.0 <= float(self.ped_late_acc_min) <= float(self.ped_late_acc_max) <= 1.0:
            raise ValueError("ped_late_acc_min <= ped_late_acc_max must lie in [0, 1]")
        if (float(self.ped_late_max_speed) < float(self.ped_late_min_speed) or float(self.ped_late_hazard_m) <= 0.0
                or min(float(self.ped_late_margin_m), float(self.ped_late_overshoot_m),
                       float(self.ped_late_light_clear_m)) < 0.0):
            raise ValueError("ped_late speed window, distance or margins are invalid")

    def to_dict(self) -> dict:
        return asdict(self)


class EpisodePerturbation:
    """Continuous clean/corrupt schedule with slowly varying noise severity, plus optional event overrides."""

    def __init__(self, config: NoiseConfig, seed: int, event_config: EventConfig | None = None):
        config.validate()
        self.config = config
        self.events = event_config if event_config is not None else EventConfig()
        self.events.validate()
        self.rng = np.random.default_rng(int(seed))
        self.sigma = np.zeros(2, dtype=np.float32)
        self.clean_only = False
        self.corrupt = False
        self.steps_left = 0
        self.severity_steps_left = 0
        self.block_id = -1
        self.event_kind = EVENT_NONE
        self.event_steps_left = 0
        self.steps_since_event = 10 ** 9
        self.stopped_steps = 0
        self.desired_history: list[float] = []
        self.hold_at_light = False
        self.last_executed = np.zeros(2, dtype=np.float32)
        self.late_brake_hold_acc = 0.0
        self.hazard_brake_acc = 0.0
        self.ped_late_acc = 0.0
        self.event_counts = {EVENT_HOLD: 0, EVENT_LATE_BRAKE: 0}
        self.reset()

    def reset(self) -> None:
        cfg = self.config
        self.sigma = self._sample_sigma()
        self.severity_steps_left = self._sample_severity_duration()
        self.clean_only = bool(self.rng.random() < cfg.clean_episode_prob)
        # SimDist initializes half of non-clean trajectories inside a noisy
        # interval instead of forcing every trajectory to begin clean.
        self.corrupt = bool(not self.clean_only and self.rng.random() < 0.5)
        self.steps_left = self._sample_duration(self.corrupt)
        self.block_id = 0 if self.corrupt else -1
        self.event_kind = EVENT_NONE
        self.event_steps_left = 0
        self.steps_since_event = 10 ** 9
        self.stopped_steps = 0
        self.desired_history = []
        self.last_executed = np.zeros(2, dtype=np.float32)
        self.late_brake_hold_acc = 0.0
        self.hazard_brake_acc = 0.0
        self.ped_late_acc = 0.0

    # ------------------------------------------------------------------ events
    def wants_hazard(self, speed: float, teacher_acc: float) -> bool:
        """True when only the (costly) BEV hazard lookup stands between the ego and a late-brake trigger."""
        ev = self.events
        if not (ev.enabled and self.event_kind == EVENT_NONE and self.steps_since_event >= int(ev.min_gap_steps)):
            return False
        late = (
            float(teacher_acc) <= float(ev.late_brake_teacher_acc)
            and float(ev.late_brake_min_speed) <= float(speed) <= float(ev.late_brake_max_speed)
        )
        ped = (
            float(ev.ped_late_prob) > 0.0
            and float(teacher_acc) <= float(ev.ped_late_teacher_acc)
            and float(ev.ped_late_min_speed) <= float(speed) <= float(ev.ped_late_max_speed)
        )
        return bool(late or ped)

    def _ped_late_trigger(self, context: dict) -> bool:
        """The nearest hazard is a pedestrian within ped_late_hazard_m, and the expert starts to slow, at speed."""
        ev = self.events
        speed, teacher_acc, hazard_m = context.get("speed"), context.get("teacher_acc"), context.get("hazard_m")
        if speed is None or teacher_acc is None or hazard_m is None:
            return False
        if not (
            context.get("hazard_is_pedestrian", False)
            and float(hazard_m) <= float(ev.ped_late_hazard_m)
            and float(teacher_acc) <= float(ev.ped_late_teacher_acc)
            and float(ev.ped_late_min_speed) <= float(speed) <= float(ev.ped_late_max_speed)
        ):
            return False
        # the stop-line lookup is costly (BEV rules): only once everything else holds
        red_fn = context.get("red_light_fn")
        red_m = red_fn() if callable(red_fn) else context.get("red_light_m")
        return bool(red_m is None or float(red_m) > float(ev.ped_late_light_clear_m))

    def _ped_late_plan(self, speed: float, hazard_m: float) -> tuple[int, int, float] | None:
        """(event kind, hold steps, held acceleration command) of a pedestrian late brake, or None if neither fits."""
        ev = self.events
        acc_cmd = float(self.rng.uniform(float(ev.ped_late_acc_min), float(ev.ped_late_acc_max)))
        accel = acc_cmd * float(ev.late_brake_full_throttle_accel)
        v0, gap = float(speed), float(hazard_m)

        def stopping_distance(steps: int) -> float:     # hold `steps` steps, then the expert's (recoverable) brake
            t = 0.1 * steps
            v_end = v0 + accel * t
            return v0 * t + 0.5 * accel * t * t + v_end * v_end / (2.0 * float(ev.late_brake_recoverable_decel))

        steps = range(int(ev.ped_late_steps_min), int(ev.ped_late_steps_max) + 1)
        near = [n for n in steps if stopping_distance(n) + float(ev.ped_late_margin_m) <= gap]
        hit = [n for n in steps if stopping_distance(n) >= gap + float(ev.ped_late_overshoot_m)]
        collide = bool(self.rng.random() < float(ev.ped_late_collide_prob))
        if collide and not hit:
            collide = False
        if not collide and not near:
            if not hit:
                return None
            collide = True
        if collide:      # the first hold too long for the expert's brake, up to 0.4 s more
            n = min(int(ev.ped_late_steps_max), hit[0] + int(self.rng.integers(0, 5)))
            return EVENT_PED_COLLIDE, n, acc_cmd
        # a close call: one of the five longest holds after which the expert still stops in time
        n = near[-1] - int(self.rng.integers(0, min(len(near), 5)))
        return EVENT_PED_LATE, n, acc_cmd

    def wants_hazard_brake(self, speed: float, teacher_acc: float) -> bool:
        """True when only the hazard lookup (gap and closing speed) stands between the ego and a hazard brake."""
        ev = self.events
        return bool(
            ev.enabled
            and float(ev.hazard_brake_prob) > 0.0
            and self.event_kind == EVENT_NONE
            and self.steps_since_event >= int(ev.min_gap_steps)
            and float(teacher_acc) > float(ev.hazard_brake_teacher_acc_max)
            and float(ev.hazard_brake_min_speed) <= float(speed) <= float(ev.hazard_brake_max_speed)
        )

    def _hazard_brake_trigger(self, context: dict) -> bool:
        """Participant on the route within hazard_brake_hazard_m, closing in with time to collision <= ttc."""
        ev = self.events
        speed, teacher_acc = context.get("speed"), context.get("teacher_acc")
        hazard_m, closing = context.get("hazard_m"), context.get("hazard_closing_mps")
        if speed is None or teacher_acc is None or hazard_m is None or closing is None:
            return False
        return bool(
            context.get("hazard_in_path", False)
            and float(ev.hazard_brake_min_speed) <= float(speed) <= float(ev.hazard_brake_max_speed)
            and float(teacher_acc) > float(ev.hazard_brake_teacher_acc_max)
            and float(hazard_m) <= float(ev.hazard_brake_hazard_m)
            and float(closing) > 0.0
            and float(hazard_m) <= float(closing) * float(ev.hazard_brake_ttc_s)
        )

    def _update_triggers(self, context: dict) -> tuple[bool, bool]:
        """(hold, late_brake) trigger conditions for this step; keeps the stopped / desired-speed bookkeeping."""
        ev = self.events
        speed = context.get("speed")
        desired = context.get("desired_speed")
        if speed is not None:
            self.stopped_steps = self.stopped_steps + 1 if float(speed) < float(ev.hold_stop_speed) else 0
        n_prev = int(ev.hold_prev_steps)
        teacher_acc = context.get("teacher_acc")
        go_edge = False
        if desired is not None and len(self.desired_history) >= n_prev:
            recent_min = min(self.desired_history[-n_prev:])
            if recent_min <= float(ev.hold_prev_desired_speed):
                go_edge = bool(
                    float(desired) - recent_min >= float(ev.hold_go_rise)
                    or (teacher_acc is not None and float(teacher_acc) >= float(ev.hold_teacher_acc))
                )
        hold = bool(go_edge and self.stopped_steps >= int(ev.hold_stopped_steps))
        self.hold_at_light = False
        if hold:
            # the light distance is computed lazily (BEV rules), only at the go edge
            light_fn = context.get("light_fn")
            light_m = light_fn() if callable(light_fn) else context.get("light_m")
            self.hold_at_light = bool(light_m is not None and 0.0 <= float(light_m) <= float(ev.hold_light_m))
        if desired is not None:
            self.desired_history.append(float(desired))
            del self.desired_history[:-n_prev]
        hazard_m = context.get("hazard_m")
        late = False
        if (
            teacher_acc is not None
            and float(teacher_acc) <= float(ev.late_brake_teacher_acc)
            and speed is not None
            and float(ev.late_brake_min_speed) <= float(speed) <= float(ev.late_brake_max_speed)
            and hazard_m is not None
            and bool(context.get("hazard_in_path", False))
            and float(hazard_m) <= float(ev.late_brake_hazard_m)
        ):
            # recoverable: through the longest possible override with the throttle that would be held
            # (accelerating), the expert's brake afterwards still stops short of the hazard
            v0 = float(speed)
            duration = float(ev.late_brake_steps_max) * 0.1
            hold_acc = float(ev.late_brake_acc) if ev.late_brake_acc is not None else max(0.0, float(self.last_executed[0]))
            accel = max(0.0, hold_acc) * float(ev.late_brake_full_throttle_accel)
            v_end = v0 + accel * duration
            travel = v0 * duration + 0.5 * accel * duration * duration
            needed = travel + v_end * v_end / (2.0 * float(ev.late_brake_recoverable_decel)) + float(ev.late_brake_margin_m)
            late = bool(float(hazard_m) >= needed)
        return hold, late

    def _start_event(self, kind: int) -> None:
        ev = self.events
        if kind == EVENT_HOLD:
            lo, hi = ev.hold_steps_min, ev.hold_steps_max
        elif kind == EVENT_HAZARD_BRAKE:
            lo, hi = ev.hazard_brake_steps_min, ev.hazard_brake_steps_max
        else:
            lo, hi = ev.late_brake_steps_min, ev.late_brake_steps_max
        self.event_kind = int(kind)
        self.event_steps_left = int(self.rng.integers(int(lo), int(hi) + 1))
        self.event_counts[int(kind)] = self.event_counts.get(int(kind), 0) + 1
        if kind == EVENT_LATE_BRAKE:
            # "keep doing what it was doing": the throttle executed just before the teacher started braking
            self.late_brake_hold_acc = (
                float(ev.late_brake_acc) if ev.late_brake_acc is not None
                else float(max(0.0, float(self.last_executed[0])))
            )
        elif kind == EVENT_HAZARD_BRAKE:
            self.hazard_brake_acc = float(self.rng.uniform(float(ev.hazard_brake_acc_min), float(ev.hazard_brake_acc_max)))

    def _apply_event(self, behavior: np.ndarray, teacher: np.ndarray) -> tuple[np.ndarray, dict]:
        ev = self.events
        kind = self.event_kind
        if kind == EVENT_HOLD:
            executed = np.array([-1.0, teacher[1]], dtype=np.float32)
        elif kind == EVENT_LATE_BRAKE:
            executed = np.array([self.late_brake_hold_acc, teacher[1]], dtype=np.float32)
        elif kind in (EVENT_PED_LATE, EVENT_PED_COLLIDE):
            executed = np.array([self.ped_late_acc, teacher[1]], dtype=np.float32)
        elif kind == EVENT_HAZARD_BRAKE:
            executed = np.array([self.hazard_brake_acc, teacher[1]], dtype=np.float32)
        else:                                   # recovery: the expert takes over, no noise
            executed = teacher.copy()
        executed = np.clip(executed, -1.0, 1.0).astype(np.float32)
        self.last_executed = executed.copy()
        perturbed = bool(kind != EVENT_RECOVERY or not np.allclose(executed, behavior, atol=1e-6))
        self.event_steps_left -= 1
        if self.event_steps_left <= 0:
            if kind == EVENT_RECOVERY:
                self.event_kind = EVENT_NONE
                self.steps_since_event = 0
            else:
                self.event_kind = EVENT_RECOVERY
                self.event_steps_left = int(self.rng.integers(int(ev.recovery_steps_min), int(ev.recovery_steps_max) + 1))
        return executed, {
            "teacher_action": teacher,
            "proposed_action_noise": (executed - behavior).astype(np.float32),
            "action_residual": (executed - teacher).astype(np.float32),
            "action_saturated": np.zeros(2, dtype=np.bool_),
            "expert_policy_flag": not perturbed,
            "perturbed_action_flag": perturbed,
            "noise_sigma": self.sigma.copy(),
            "corruption_block_id": -1,
            "event_kind": int(kind),
        }

    def _sample_sigma(self) -> np.ndarray:
        cfg = self.config
        return np.array(
            [
                self.rng.uniform(cfg.sigma_acc_min, cfg.sigma_acc_max),
                self.rng.uniform(cfg.sigma_steer_min, cfg.sigma_steer_max),
            ],
            dtype=np.float32,
        )

    def _sample_severity_duration(self) -> int:
        return int(
            self.rng.integers(
                int(self.config.severity_steps_min),
                int(self.config.severity_steps_max) + 1,
            )
        )

    def _sample_duration(self, corrupt: bool) -> int:
        prefix = "corrupt" if corrupt else "clean"
        lo = int(getattr(self.config, f"{prefix}_steps_min"))
        hi = int(getattr(self.config, f"{prefix}_steps_max"))
        return int(self.rng.integers(lo, hi + 1))

    def _advance_phase(self) -> None:
        if self.clean_only:
            self.corrupt = False
            self.steps_left = self._sample_duration(False)
            return
        self.corrupt = not self.corrupt
        self.steps_left = self._sample_duration(self.corrupt)
        if self.corrupt:
            self.block_id += 1

    def apply(
        self,
        behavior_action: np.ndarray,
        *,
        teacher_action: np.ndarray | None = None,
        context: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Executed action for this step.

        behavior_action  what the behaviour policy proposes (noise is added to it);
        teacher_action   the expert's action (event overrides keep its steering and recovery executes it);
        context          trigger inputs: speed, desired_speed (previous step's simulator value),
                         teacher_acc, hazard_m, hazard_in_path. None disables the events for this call.
        """
        behavior = np.asarray(behavior_action, dtype=np.float32).reshape(2)
        teacher = behavior if teacher_action is None else np.asarray(teacher_action, dtype=np.float32).reshape(2)
        if self.events.enabled and context is not None:
            hold, late = self._update_triggers(context)
            if self.event_kind == EVENT_NONE:
                gap_ok = self.steps_since_event >= int(self.events.min_gap_steps)
                light_gap_ok = self.steps_since_event >= int(self.events.hold_light_min_gap_steps)
                hold_ok = gap_ok or (self.hold_at_light and light_gap_ok)
                if hold and hold_ok and self.rng.random() < float(self.events.hold_prob):
                    self._start_event(EVENT_HOLD)
                elif late and gap_ok and self.rng.random() < float(self.events.late_brake_prob):
                    self._start_event(EVENT_LATE_BRAKE)
                elif (float(self.events.hazard_brake_prob) > 0.0 and gap_ok and self._hazard_brake_trigger(context)
                      and self.rng.random() < float(self.events.hazard_brake_prob)):
                    # checked last and only when enabled, so configurations without it draw the same numbers
                    self._start_event(EVENT_HAZARD_BRAKE)
                elif (float(self.events.ped_late_prob) > 0.0 and gap_ok and self._ped_late_trigger(context)
                      and self.rng.random() < float(self.events.ped_late_prob)):
                    # likewise only when enabled, so the other configurations draw the same numbers
                    plan = self._ped_late_plan(float(context["speed"]), float(context["hazard_m"]))
                    if plan is not None:
                        kind, steps, acc_cmd = plan
                        self.event_kind = int(kind)
                        self.event_steps_left = int(steps)
                        self.ped_late_acc = float(acc_cmd)
                        self.event_counts[int(kind)] = self.event_counts.get(int(kind), 0) + 1
        if self.event_kind != EVENT_NONE:
            # The noise schedule is paused for the whole event + recovery.
            return self._apply_event(behavior, teacher)
        self.steps_since_event += 1
        teacher = behavior                      # noise is applied around the behaviour policy's action
        if self.severity_steps_left <= 0:
            self.sigma = self._sample_sigma()
            self.severity_steps_left = self._sample_severity_duration()
        if self.steps_left <= 0:
            self._advance_phase()

        active = bool(self.corrupt and not self.clean_only)
        proposed = np.zeros(2, dtype=np.float32)
        if active:
            proposed = self.rng.normal(0.0, self.sigma, size=2).astype(np.float32)
        proposed_action = teacher + proposed
        executed = np.clip(proposed_action, -1.0, 1.0).astype(np.float32)
        self.last_executed = executed.copy()
        actual = (executed - teacher).astype(np.float32)
        saturated = np.abs(proposed_action - executed) > 1e-6
        self.steps_left -= 1
        self.severity_steps_left -= 1
        return executed, {
            "teacher_action": teacher,
            "proposed_action_noise": proposed.copy(),
            "action_residual": actual,
            "action_saturated": saturated.astype(np.bool_),
            "expert_policy_flag": not active,
            "perturbed_action_flag": active,
            "noise_sigma": self.sigma.copy(),
            "corruption_block_id": self.block_id if active else -1,
            "event_kind": EVENT_NONE,
        }
