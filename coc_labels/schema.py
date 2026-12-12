"""Label vocabulary (enum id = list position) and per-row field layout of labels.pt."""
import numpy as np

LABEL_TYPES = ["NORMAL", "COC", "ABNORMAL_LATERAL", "ABNORMAL_LONG", "UNKNOWN"]
SUBTYPES = ["", "red_light_or_stop_sign", "yellow_light", "pedestrian", "lead_vehicle", "lead_direct", "crossing_vehicle",
            "turn", "sharp_bend", "intersection", "overspeed", "over_braking", "light_turned_green", "lead_vehicle_moved"]
CAUSES = ["red_light_or_stop_sign", "yellow_light", "pedestrian", "lead_vehicle", "lead_direct", "crossing_vehicle",
          "turn", "sharp_bend", "intersection", "overspeed"]
DECISIONS = ["keep_speed", "speed_up", "slow_down", "stop", "stopped"]
ADVICE = ["", "speed up", "slow down", "keep its speed", "start moving", "stay stopped"]
RISKS = ["", "run_light", "collide_pedestrian", "collide_lead_vehicle", "collide_lead_direct", "collide_crossing_vehicle",
         "hit_pedestrian", "leave_route"]
POSITIONS = ["", "off_road", "route_lane_left", "route_lane_right", "drifted_left", "drifted_right",
             "half_out_left", "half_out_right"]
GEOS = ["no_route", "none", "bend", "turn"]
PEDESTRIANS = ["none", "near", "crossing"]
MAX_CAUSES = 4

VOCAB = dict(label_type=LABEL_TYPES, subtype=SUBTYPES, causes=CAUSES, decision=DECISIONS, advice=ADVICE, risk=RISKS,
             position=POSITIONS, geo=GEOS, pedestrian=PEDESTRIANS)

FIELD_DOC = {
    "episode": "chunk index = metadata td['episode'] (also the order of collection_manifest entry_index)",
    "t": "frame index inside the chunk (row - chunk start)",
    "labeled": "features and label were computed for this row",
    "valid": "labeled and a real transition: t <= done step, and never the chunk's last row, which is the terminal "
             "observation (action 0, teacher and reward invalid) kept for bootstrapping",
    "history_complete": "t >= 2 s (frames t-1 s and t-2 s exist in this chunk)",
    "future_complete": "the 2 s decision window ends before the done step / chunk end",
    "chunk_continued": "this chunk continues the previous one (storage flush); history/future do not cross the boundary",
    "duplicate_row": "first row of a continued chunk, a copy of the previous chunk's last row",
    "label_type": "NORMAL / COC / ABNORMAL_LATERAL / ABNORMAL_LONG / UNKNOWN",
    "subtype": "COC: first listed cause or light_turned_green / lead_vehicle_moved / turn; ABNORMAL_LONG: '' (no reason), "
               "over_braking, overspeed or the not-slowed-for hazard",
    "decision": "executed longitudinal decision over [t, t+2 s]",
    "causes": f"ordered causes listed by the label (first {MAX_CAUSES}; -1 = none)",
    "cause_mask": "bit i set = CAUSES[i] identified at t (all identified causes, not only the listed ones)",
    "advice": "expert (teacher) longitudinal advice at t",
    "risk": "hedged risk sentence kind ('' = none)",
    "position": "ego position statement kind of the scene rule ('' = none; not stated on turns)",
    "geo": "route shape at t", "geo_dir": "-1 left / +1 right", "geo_then": "second direction of an S-shaped route",
    "pedestrian": "pedestrian at t: none / near its path / crossing",
    "tl_on_route": "a traffic light stop line lies on the route at t", "leaving_intersection": "ego is leaving an intersection",
    "on_route": "ego footprint overlaps its route", "off_road": "ego footprint is off the road",
    "red_m": "red light / stop sign distance at t (m, NaN = none)", "yellow_m": "yellow light distance", "green_m": "green light distance",
    "lead_m": "vehicle ahead on the route (m, internal only, never written in text)", "lead_direct_m": "vehicle directly ahead (m, internal)",
    "crossing_vehicle_m": "crossing vehicle (m, internal)", "pedestrian_m": "pedestrian (m, internal)",
    "speed": "ego speed at t (m/s)", "speed_2s": "ego speed at t+2 s", "desired_speed": "reward desired speed at t",
    "exec_dev": "mean |executed - teacher| acceleration over [t, t+1 s]", "steer_dev": "mean |executed - teacher| steer over [t-2 s, t]",
    "text_id": "index into texts.jsonl (-1 = no label)",
}


def row_fields():
    """name -> (dtype, trailing shape, fill value)."""
    f = {"episode": (np.int32, (), -1), "t": (np.int32, (), -1)}
    for k in ("labeled", "valid", "history_complete", "future_complete", "chunk_continued", "duplicate_row",
              "tl_on_route", "leaving_intersection", "on_route", "off_road"):
        f[k] = (np.bool_, (), False)
    for k in ("label_type", "subtype", "decision", "advice", "risk", "position", "geo", "pedestrian"):
        f[k] = (np.int8, (), -1)
    f["geo_dir"] = (np.int8, (), 0)
    f["geo_then"] = (np.int8, (), 0)
    f["causes"] = (np.int8, (MAX_CAUSES,), -1)
    f["cause_mask"] = (np.int16, (), 0)
    for k in ("red_m", "yellow_m", "green_m", "lead_m", "lead_direct_m", "crossing_vehicle_m", "pedestrian_m",
              "speed", "speed_2s", "desired_speed", "exec_dev", "steer_dev"):
        f[k] = (np.float32, (), np.nan)
    f["text_id"] = (np.int32, (), -1)
    return f


def empty_rows(n):
    return {k: np.full((n, *shape), fill, dtype=dt) for k, (dt, shape, fill) in row_fields().items()}


def code(table, name):
    key = "" if name is None else name
    try:
        return table.index(key)
    except ValueError:
        raise ValueError(f"unknown vocabulary entry {key!r}")
