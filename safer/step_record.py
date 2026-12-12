"""Per-step record of a closed-loop evaluation episode (eval_carla.py, ``eval.step_record``).

One file per episode, ``<dir>/suite<s>_task<t>.npz`` (``np.load(path)`` reads it without pickle; ``read_step_record``
decodes the header, the events and, on request, the BEV frames).

Rows follow the corpus convention: row ``t`` is the decision made from observation ``t`` (BEV ``frames[t]``, ROACH state
``state[t]``), the action ``action[t]`` sent to CARLA, then the reward ``reward[t]`` and every event the simulator
reported for that step (collision, red light, stop sign, route deviation, blocked, ...).

What the planner predicted at row ``t`` comes from the scoring pass that runs after the action has been chosen, so
recording changes no action. Index 0 of the second axis is the executed plan (the MPPI mean whose first action is
executed; the controller's chunk for bc_prior and expert), index 1 the behaviour-cloned prior's chunk of the same step,
which MPPI keeps as its last, exact candidate (NaN for the other controllers):

    plan_actions   (T, 2, H, A)   the two scored action sequences (the plan is zero beyond plan_len for the expert)
    pred_reward    (T, 2, H)      the planner's reward of imagined step k (0.5 reward head + 0.5 reward factors)
    pred_reward_scalar / pred_reward_dense  (T, 2, H)  its two halves
    pred_factors   (T, 2, H, F)   predicted ValeoAction factors in physical units: ego speed, desired speed (m/s),
                                  lateral distance (m), angle difference (rad), terminal penalty
    pred_cont      (T, 2, H)      predicted continuation probability of imagined step k
    pred_value / pred_value_std  (T, 2)  terminal value of the target value heads (ensemble mean / std)
    pred_return    (T, 2)         discounted predicted reward + value term, as in the planner's score
    risk_p         (T, 2, H, E)   risk head: P(event j has happened by imagined step k); events in header
                                  ``risk_events``. Step k covers rows t..t+k, the offline-stage target convention, so
                                  risk_p[t, :, H-1] is the probability of an event within the next H rows (1.6 s)
    risk_penalty   (T, 2)         mean_k sum_j w_j P_j, the quantity multiplied by the risk weight
    pred_score     (T, 2)         pred_return - risk_weight * risk_penalty
                                  (the planner's candidate score of the plan)
    plan_len       (T,)           steps of the plan that the controller produced (H for MPPI and the prior, 1 for the
                                  expert)
    mppi_best_seq, mppi_std  (T, H, A)  MPPI's best candidate and the elites' spread after its last iteration
    mppi_best_vs_bc_score, mppi_elite_weighted_vs_bc_score  (T,)  the planner's own (bfloat16) score margins of its
                                  best and elite-weighted candidates over the exact BC candidate
    planner_prior_score, planner_best_score  (T,)  the planner's own scores of the exact BC candidate (the same chunk
                                  as row 1, so it checks pred_score[:, 1]; ``score_check`` in the header) and of its
                                  best candidate

The predictions are float32 forward passes of the same weights the planner uses; the planner scores its candidates
in bfloat16, so ``pred_score[:, 1]`` and ``planner_prior_score`` differ by that rounding only. The executed plan, the
mean of the elites, is never scored by the planner itself, so ``pred_score[:, 0]`` can be below ``planner_best_score``
and even below the prior's score.

Per-row environment fields are named ``env_*`` (reward terms, ``env_min_ttc``, the reward's cost terms). The event
flags are int8: ``collision`` is the collision sensor's event, which the driving score counts; ``collision_type`` is
-9 none, -1 other, 0 static, 1 vehicle, 2 pedestrian; ``collision_px`` is the BEV-overlap flag of observation t (-1 if
unknown). The risk head's training label is ``collision`` OR ``collision_px`` (mixed_quality_roach/collect.py).
``events`` (JSON) lists every reported event dict with its row. Rows without a decision (frame_stride > 1, or a
recording error) carry NaN predictions and ``has_decision`` 0; if the predictions were switched off after an error, the
header's ``predictions`` is false and the evaluation log says from when. ``state`` is the ROACH state (throttle,
steer, brake, gear / 5, vel_xy), ``inference_ms`` the controller's latency of the row.
"""

from __future__ import annotations

import json
import logging
import math
import os
import zlib
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

VERSION = 1
FRAME_SHAPE = (15, 192, 192)

# Machine-readable terms of the ValeoAction reward (carla_gym .../reward/valeo_action.py, reward_debug)
_REWARD_DEBUG_KEYS = (
    "ego_speed", "desired_speed", "lateral_distance", "angle_difference",
    "r_speed", "r_position", "r_rotation", "r_action", "terminal_reward", "reward_total", "min_ttc",
)
_COST_KEYS = ("c_near_vehicle", "c_near_ped", "c_red_light", "c_stop", "c_lane", "c_ttc", "c_terminal")
SCALAR_KEYS = (
    *(f"env_{k}" for k in _REWARD_DEBUG_KEYS),
    *(f"env_{k}" for k in _COST_KEYS),
    "env_forward_speed",
    "route_completed_m",
)
FLAG_KEYS = (
    "collision", "collision_type", "collision_px", "red_light", "stop_run", "stop_encounter", "light_encounter",
    "route_deviation", "blocked", "outside_lane", "wrong_lane", "timeout",
)
# info entries that are a dict on the step an event is reported (carla_gym criteria) and are kept in ``events``;
# outside_route_lane is reported on every step outside the lane and is kept as the two flags only
_EVENT_KEYS = ("collision", "run_red_light", "run_stop_sign", "encounter_light", "route_deviation", "blocked")
NO_COLLISION = -9


def _float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out


def _json_default(obj: Any):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def extract_step_info(info: dict) -> tuple[dict[str, float], dict[str, int], list[dict]]:
    """Scalars, int flags and event dicts of one environment step's ``info``."""
    info = info or {}
    debug = info.get("reward_debug") or {}
    costs = debug.get("cost_terms") or {}
    scalars = {f"env_{k}": _float(debug.get(k)) for k in _REWARD_DEBUG_KEYS}
    scalars.update({f"env_{k}": _float(costs.get(k)) for k in _COST_KEYS})
    scalars["env_forward_speed"] = _float(info.get("ego_forward_speed"))
    scalars["route_completed_m"] = _float((info.get("route_completion") or {}).get("route_completed_in_m"))

    collision = info.get("collision")
    stop = info.get("run_stop_sign")
    lane = info.get("outside_route_lane")
    flags = {
        "collision": int(isinstance(collision, dict)),
        "collision_type": (
            int(collision.get("collision_type", -1)) if isinstance(collision, dict) else NO_COLLISION
        ),
        "collision_px": int(bool(info["collision_px"])) if "collision_px" in info else -1,
        "red_light": int(bool(info.get("run_red_light"))),
        "stop_run": int(isinstance(stop, dict) and stop.get("event") == "run"),
        "stop_encounter": int(isinstance(stop, dict) and stop.get("event") == "encounter"),
        "light_encounter": int(bool(info.get("encounter_light"))),
        "route_deviation": int(bool(info.get("route_deviation"))),
        "blocked": int(bool(info.get("blocked"))),
        "outside_lane": int(isinstance(lane, dict) and bool(lane.get("outside_lane"))),
        "wrong_lane": int(isinstance(lane, dict) and bool(lane.get("wrong_lane"))),
        "timeout": int(bool(info.get("timeout"))),
    }
    events = [{"kind": key, **info[key]} for key in _EVENT_KEYS if isinstance(info.get(key), dict)]
    return scalars, flags, events


class StepRecorder:
    """One suite's rows of the current episode; ``write`` saves them at the episode end.

    ``begin`` takes what is known before the environment step (observation, action, the planner's decision record),
    ``end`` what the step returned (reward, info). A failure only drops the current episode's record (logged, with
    the traceback the first time); the evaluation goes on unchanged and the next episode is recorded again.
    """

    def __init__(self, out_dir: Path, suite_idx: int, *, town: str, meta: dict, frames: bool = True):
        self.out_dir = Path(out_dir)
        self.suite_idx = int(suite_idx)
        self.town = str(town)
        self.meta = dict(meta)
        self.frames_enabled = bool(frames)
        self.failed = False
        self.n_failures = 0
        self.reset()

    def reset(self) -> None:
        self.rows: list[dict] = []
        self.frames: list[bytes] = []
        self.events: list[dict] = []
        self.pending: dict | None = None

    def _fail(self, what: str) -> None:
        self.n_failures += 1
        if self.n_failures == 1:
            log.exception("[step_record] suite %d: %s failed; this episode is not recorded", self.suite_idx, what)
        else:
            log.warning("[step_record] suite %d: %s failed again (%d); this episode is not recorded",
                        self.suite_idx, what, self.n_failures)
        self.failed = True
        self.reset()

    def begin(self, *, step: int, frame, state_vec, action, decision: dict | None, inference_ms: float) -> None:
        if self.failed:
            return
        try:
            self.pending = {
                "step": int(step),
                "action": np.asarray(action, np.float32).reshape(-1)[:2].copy(),
                "state": np.asarray(state_vec, np.float32).reshape(-1)[:6].copy(),
                "inference_ms": _float(inference_ms),
                "decision": decision,
            }
            if self.frames_enabled:
                self.pending["frame_z"] = zlib.compress(np.ascontiguousarray(frame, dtype=np.uint8).tobytes(), 1)
        except Exception:
            self._fail("begin")

    def end(self, *, reward: float, info: dict) -> None:
        if self.failed or self.pending is None:
            return
        try:
            row = self.pending
            self.pending = None
            row["reward"] = _float(reward)
            scalars, flags, events = extract_step_info(info)
            row.update(scalars)
            row.update(flags)
            for event in events:
                self.events.append({"row": len(self.rows), **event})
            if self.frames_enabled:
                self.frames.append(row.pop("frame_z"))
            self.rows.append(row)
        except Exception:
            self._fail("end")

    def arrays(self) -> dict[str, np.ndarray]:
        rows = self.rows
        n = len(rows)
        out: dict[str, np.ndarray] = {
            "step": np.asarray([r["step"] for r in rows], np.int32),
            "action": np.stack([r["action"] for r in rows]).astype(np.float32) if n else np.zeros((0, 2), np.float32),
            "state": np.stack([r["state"] for r in rows]).astype(np.float32) if n else np.zeros((0, 6), np.float32),
            "reward": np.asarray([r["reward"] for r in rows], np.float32),
            "inference_ms": np.asarray([r["inference_ms"] for r in rows], np.float32),
            "has_decision": np.asarray([int(r["decision"] is not None) for r in rows], np.int8),
        }
        for key in SCALAR_KEYS:
            out[key] = np.asarray([r.get(key, math.nan) for r in rows], np.float32)
        for key in FLAG_KEYS:
            out[key] = np.asarray([r.get(key, 0) for r in rows], np.int8)
        # decision fields: the shape comes from the first row that has one; rows without it are NaN
        shapes: dict[str, tuple[int, ...]] = {}
        for r in rows:
            for key, value in (r["decision"] or {}).items():
                shapes.setdefault(key, np.shape(value))
        for key, shape in shapes.items():
            col = np.full((n, *shape), np.nan, np.float32)
            for i, r in enumerate(rows):
                value = (r["decision"] or {}).get(key)
                if value is not None and np.shape(value) == shape:
                    col[i] = value
            out[key] = col
        if self.frames_enabled:
            lengths = [len(b) for b in self.frames]
            out["frames_z"] = np.frombuffer(b"".join(self.frames), np.uint8) if self.frames else np.zeros(0, np.uint8)
            out["frames_offsets"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
            out["frame_shape"] = np.asarray(FRAME_SHAPE, np.int64)
        return out

    def write(self, *, task_idx, episode: int, episode_stat: dict | None = None,
              extra_header: dict | None = None) -> Path | None:
        """Save the episode's rows (atomic replace) and clear them; the next episode starts a new record."""
        if self.failed or not self.rows:
            self.failed = False
            self.reset()
            return None
        path = self.out_dir / f"suite{self.suite_idx}_task{task_idx}.npz"
        try:
            arrays = self.arrays()
            check = score_check(arrays)
            header = {
                **self.meta,
                "version": VERSION,
                "suite_idx": self.suite_idx,
                "town": self.town,
                "task_idx": task_idx,
                "episode": int(episode),
                "n_steps": len(self.rows),
                "episode_stat": dict(episode_stat or {}),
                "score_check": check,
                **dict(extra_header or {}),
            }
            arrays["header"] = np.asarray(json.dumps(header, default=_json_default))
            arrays["events"] = np.asarray(json.dumps(self.events, default=_json_default))
            self.out_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npz")
            with open(tmp, "wb") as handle:
                # the frames are zlib streams already; the numeric part is a few MB per episode
                np.savez(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            size_mb = os.path.getsize(tmp) / 1e6
            os.replace(tmp, path)
        except Exception:
            self._fail(f"writing {path}")
            self.failed = False                 # the episode is over; the next one is recorded again
            return None
        n_steps, n_events = len(self.rows), len(self.events)
        self.reset()
        try:
            log.info(
                "[step_record] wrote %s (%d steps, %d events, %.1f MB; prior score vs planner over %d decisions: "
                "median |diff| %.3g, max %.3g, at median |score| %.3g; plan risk term median %.3g, max %.3g)",
                path, n_steps, n_events, size_mb, int(check.get("n", 0)),
                check.get("median_abs_diff", math.nan), check.get("max_abs_diff", math.nan),
                check.get("median_abs_score", math.nan),
                check.get("plan_risk_term_median", math.nan), check.get("plan_risk_term_max", math.nan),
            )
        except Exception:
            log.warning("[step_record] wrote %s", path)
        return path


def score_check(arrays: dict[str, np.ndarray]) -> dict[str, float]:
    """Agreement of the recorded prior score (float32, ``pred_score[:, 1]``) with the planner's own bfloat16 score of
    the same candidate (``planner_prior_score``), and the plan's risk term, over an episode's decisions."""
    out: dict[str, float] = {}
    try:
        if "pred_score" in arrays and "planner_prior_score" in arrays:
            ours = arrays["pred_score"][:, 1]
            planner = arrays["planner_prior_score"]
            ok = np.isfinite(ours) & np.isfinite(planner)
            out["n"] = int(ok.sum())
            if ok.any():
                out["median_abs_diff"] = float(np.median(np.abs(ours[ok] - planner[ok])))
                out["max_abs_diff"] = float(np.max(np.abs(ours[ok] - planner[ok])))
                out["median_abs_score"] = float(np.median(np.abs(planner[ok])))
        if "pred_return" in arrays and "pred_score" in arrays:
            term = arrays["pred_return"][:, 0] - arrays["pred_score"][:, 0]     # risk_weight * risk_penalty of the plan
            term = term[np.isfinite(term)]
            if term.size:
                out["plan_risk_term_median"] = float(np.median(term))
                out["plan_risk_term_max"] = float(np.max(term))
    except Exception:                       # a summary for the log; never stops the write
        log.exception("[step_record] score check failed")
    return out


def read_step_record(path, *, frames: bool = False) -> dict[str, Any]:
    """Arrays of one episode file, with ``header`` and ``events`` decoded; ``frames=True`` keeps the compressed BEV
    (decode one with ``decode_frame``)."""
    out: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            if key in ("frames_z", "frames_offsets", "frame_shape") and not frames:
                continue
            out[key] = data[key]
    out["header"] = json.loads(str(out["header"]))
    out["events"] = json.loads(str(out["events"]))
    return out


def decode_frame(record: dict[str, Any], row: int) -> np.ndarray:
    """BEV masks (15, 192, 192) uint8 of one row of a record read with ``frames=True``."""
    off = record["frames_offsets"]
    raw = zlib.decompress(record["frames_z"][int(off[row]):int(off[row + 1])].tobytes())
    return np.frombuffer(raw, np.uint8).reshape(tuple(int(x) for x in record["frame_shape"]))
