"""Stage B: decision, causes, CoC / scene text for one keyframe.

Label version v11 (the paper's labels, rule_coc_v11), computed from the f11 features. Wording and precedence:
  * off route, a vehicle in the route lane is "a vehicle in its route lane" (a cause only within 8 m, merge conflict),
    and the vehicle on the ego's own path is "the vehicle ahead in its lane";
  * scene text: "a vehicle ahead on its route" / "no vehicle close ahead on its route" on route, "a vehicle ahead in its
    lane" / "a vehicle in its route lane" / "no vehicle close ahead" off route;
  * position wording by lateral offset: drifted (0.6-1.2 m) / half out of its route lane (1.2-2.6 m) / one lane to the
    left or right of its route (2.6-5 m) / far off its route (>= 5 m);
  * a close hazard ahead outranks the lateral-drift label (own-path vehicle within max(4 m, 2.5 s * v) while moving
    >= 2 m/s, route-lane vehicle <= 8 m, pedestrian, crossing vehicle, red / yellow light);
  * the risk sentence names the hazard with the cause wording.
Principles: every sentence must be true at keyframe t; no object distances for vehicles or pedestrians; future
outcomes only as a hedged risk tied to a hazard visible at t; the deviation source is never written.
"""
import json

import numpy as np

from .bev import SIDE

DT, RAD = 0.1, 57.29577951308232
V_CRUISE_HI = 7.3                 # overspeed cause (lb expert cruises 6.0-6.8 m/s)
PLANNED_SHIFT_M = 2.0
ROUTE_HALF_W = 1.6                # route polyline is 16 px = 3.2 m wide
EGO_HALF_W = 1.0
HALF_OUT_M = 1.2                  # v11 position levels: drifted < 1.2 m <= half out < 2.6 m <= one lane < 5 m <= far off
FAR_OFF_M = 5.0
ROUTE_LANE_CONFLICT_M = 8.0       # off route, a vehicle in the route lane is a cause only this close (merge conflict)
CRUISE_TEXT = "normal cruising speed (6 m/s)"
SPATIAL_NAMES = {"red_light_or_stop_sign", "yellow_light", "pedestrian", "lead_vehicle", "lead_direct", "crossing_vehicle"}
ROAD_USERS = ("pedestrian", "lead_vehicle", "lead_direct", "crossing_vehicle")
CONSTANTS = dict(decision_window_s=2.0, history_s=2.0, outcome_window_s=3.0, dt=DT, v_cruise_text_mps=6.0,
                 v_cruise_hi_mps=V_CRUISE_HI, planned_shift_m=PLANNED_SHIFT_M, route_half_width_m=ROUTE_HALF_W,
                 ego_half_width_m=EGO_HALF_W, light_range_m=30.0, lead_range_m=30.0, turn_deg=45.0, veer_heading_deg=12.0,
                 veer_shift_m=3.5, crossing_angle_deg=45.0, pedestrian_near_m=2.5, pedestrian_towards_m=5.0,
                 urgent_turn_speed_mps=6.8, half_out_m=1.2, far_off_m=5.0, route_lane_conflict_m=8.0,
                 pedestrian_touch_m=1.5, own_path_route_m=15.0, own_path_straight_m=10.0)


# ----------------------------------------------------------------------------- clip arrays / kinematics
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def clip_outcome(c, stat):
    if c["t_done"] is None:
        return None
    j = c["t_done"]
    se = c["se"][j]
    if se[0]:
        kinds = [(_num(stat.get("collisions_vehicle")), "a vehicle"), (_num(stat.get("collisions_pedestrian")), "a pedestrian"),
                 (_num(stat.get("collisions_layout")), "a static object"), (_num(stat.get("collisions_others")), "an object")]
        best = max(kinds)
        if best[0] <= 0:
            return "comes into contact with another road user"
        return f"has a collision with {best[1]}" if best[0] >= 1.0 else f"makes light contact with {best[1]}"
    if se[1]:
        return "runs the red light"
    if se[2]:
        return "runs the stop sign"
    if _num(stat.get("vehicle_blocked")) > 0:
        return "gets stuck"
    if c["rf"][j, 2] >= 3.0:
        return "leaves its route"
    return None


def clip_arrays(meta, stat):
    """meta: per-chunk slices of the cached metadata columns (see paths.META_COLUMNS)."""
    sxy, sv = meta["speed_xy"], meta["state_vec_2_5"]
    c = dict(v=np.hypot(sxy[:, 0], sxy[:, 1]), hd=-sv[:, 1].astype(float) / RAD / RAD * DT, off=sv[:, 0].astype(float),
             tea=meta["teacher_action"], tv=meta["teacher_action_valid"], act=meta["action"],
             pert=meta["perturbed_action_flag"], done=meta["done"], se=meta["safety_events"],
             rf=meta["reward_factors"], rfv=meta["reward_factor_valid"])
    dn = np.flatnonzero(c["done"])
    c["t_done"] = int(dn[-1]) if len(dn) else None
    c["outcome"] = clip_outcome(c, stat)
    return c


def kin(c, t):
    T = len(c["v"])
    T_eff = c["t_done"] + 1 if c["t_done"] is not None else T
    t = min(t, T_eff - 1)
    t2 = min(T_eff - 1, t + 20)
    v = c["v"]
    k = dict(v=float(v[t]), v2=float(v[t2]), dv=float(v[t2] - v[t]))
    k["stopped"] = bool(v[t] < 0.3 and v[t:t2 + 1].max() < 0.5)
    k["stopping"] = bool(v[t] >= 0.3 and v[t2] < 0.3)
    k["head3"] = float(np.degrees(c["hd"][t:min(T_eff - 1, t + 30)].sum()))
    k["offset"], k["off_prev"] = float(c["off"][t]), float(c["off"][max(0, t - 10)])
    seg = c["off"][max(0, t - 30):min(T_eff, t + 30)]
    k["lane_jump"] = bool((np.abs(np.diff(seg)) > 2.0).any()) if len(seg) > 1 else False
    k["from_stop"] = bool(v[max(0, t - 10)] < 0.3 and k["dv"] >= 1.0)
    lo, hi = t, max(t + 1, min(T_eff, t + 10))
    k["teacher_valid"] = bool(c["tv"][lo:hi].all())
    k["teacher_acc"] = float(c["tea"][lo:hi, 0].mean())
    k["teacher_steer"] = float(c["tea"][lo:hi, 1].mean())
    k["exec_dev"] = float(np.abs(c["act"][lo:hi, 0] - c["tea"][lo:hi, 0]).mean())
    k["steer_dev_hist"] = float(np.abs(c["act"][max(0, t - 20):t + 1, 1] - c["tea"][max(0, t - 20):t + 1, 1]).mean())
    k["desired"] = float(c["rf"][t, 1]) if c["rfv"][t] else 6.0
    k["latdist"], k["latdist_prev"] = float(c["rf"][t, 2]), float(c["rf"][max(0, t - 10), 2])
    k["sim_hazard"] = bool(c["rfv"][t] and k["desired"] < 5.9)
    k["outcome"] = c["outcome"] if (c["t_done"] is not None and 0 <= c["t_done"] - t <= 30) else None
    return k


def lon_decision(k):
    if k["stopped"]:
        return "stopped"
    if k["stopping"]:
        return "stop"
    return "slow_down" if k["dv"] <= -1.0 else "speed_up" if k["dv"] >= 1.0 else "keep_speed"


def join(items, n=3):
    t = [c["text"] for c in items[:n]]
    return t[0] if len(t) == 1 else (" and ".join(t) if len(t) == 2 else ", ".join(t[:-1]) + ", and " + t[-1])


# ----------------------------------------------------------------------------- expert advice
class ExpertLUT:
    """Mean realised acceleration per (speed bin, teacher acceleration-command bin), fitted on roach_lb (teacher == executed)."""
    SPEED_BINS = np.array([0, 2, 5, 8, 100.0])
    ACC_BINS = np.array([-1.01, -0.5, -0.1, 0.1, 0.3, 0.5, 0.7, 1.01])

    def __init__(self, lut, v_ref=None, n_samples=None):
        self.lut = np.asarray(lut, dtype=float)
        self.v_ref, self.n_samples = v_ref, n_samples

    @classmethod
    def fit(cls, clips):
        """clips: iterable of (speed array, teacher acc-command array) per chunk."""
        xs, vs, ys, moving = [], [], [], []
        for v, tea0 in clips:
            v, tea0 = np.asarray(v), np.asarray(tea0)
            idx = np.arange(0, len(v) - 11, 5)
            if len(idx):
                # float32 window means, float64 speed change
                xs.append(np.lib.stride_tricks.sliding_window_view(tea0, 10)[idx].mean(axis=1))
                vs.append(v[idx])
                ys.append((v[idx + 10] - v[idx]).astype(np.float64))
            moving.append(v[v > 1])
        xs, vs, ys = np.concatenate(xs), np.concatenate(vs), np.concatenate(ys)
        lut = np.full((len(cls.SPEED_BINS) - 1, len(cls.ACC_BINS) - 1), np.nan)
        for i in range(len(cls.SPEED_BINS) - 1):
            for j in range(len(cls.ACC_BINS) - 1):
                m = (vs >= cls.SPEED_BINS[i]) & (vs < cls.SPEED_BINS[i + 1]) & (xs >= cls.ACC_BINS[j]) & (xs < cls.ACC_BINS[j + 1])
                if m.sum() >= 30:
                    lut[i, j] = ys[m].mean()
        return cls(lut, v_ref=float(np.percentile(np.concatenate(moving), 90)), n_samples=int(len(xs)))

    def to_json(self):
        return dict(speed_bins=self.SPEED_BINS.tolist(), acc_bins=self.ACC_BINS.tolist(),
                    lut=[[None if np.isnan(x) else float(x) for x in row] for row in self.lut],
                    v_ref=self.v_ref, n_samples=self.n_samples)

    @classmethod
    def from_json(cls, obj):
        if isinstance(obj, str):
            obj = json.load(open(obj))
        lut = [[np.nan if x is None else x for x in row] for row in obj["lut"]]
        return cls(lut, v_ref=obj.get("v_ref"), n_samples=obj.get("n_samples"))

    def advice(self, k):
        if not k["teacher_valid"]:
            return None, None
        i = int(np.clip(np.searchsorted(self.SPEED_BINS, k["v"], side="right") - 1, 0, len(self.SPEED_BINS) - 2))
        j = int(np.clip(np.searchsorted(self.ACC_BINS, k["teacher_acc"], side="right") - 1, 0, len(self.ACC_BINS) - 2))
        a = self.lut[i, j]
        if np.isnan(a):
            a = k["teacher_acc"]
        lon = ("speed up" if a >= 0.5 and not (k["v"] < 0.3 and k["teacher_acc"] < 0.1) else
               "slow down" if a <= -0.5 else ("stay stopped" if k["v"] < 0.3 else "keep its speed"))
        if k["v"] < 0.3:
            lon = "start moving" if k["teacher_acc"] >= 0.2 else "stay stopped"
        steer = "steer slightly left" if k["teacher_steer"] <= -0.05 else ("steer slightly right" if k["teacher_steer"] >= 0.05 else None)
        return lon, steer


# ----------------------------------------------------------------------------- causes / text pieces
def passed_green(fs):
    return any(f["green_near"] is not None for f in fs)


def leaving_intersection(fs):
    ft = fs[-1]
    return any(f["green_near"] is not None for f in fs[:-1]) and (ft["green"] is None or ft["green"] <= 0)


def planned_shift(ft, k):
    return (ft["has_route"] and not ft["on_route"] and ft["route_y0"] is not None
            and abs(ft["route_y0"]) >= PLANNED_SHIFT_M and k["steer_dev_hist"] < 0.03)


def causes(fs, k, ps):
    ft = fs[-1]
    v, vv = k["v"], max(k["v"], 2.0)
    ldist = lambda x: "right at the ego" if x < 1 else f"{x:.0f} m ahead"
    red, yel, lead = ft["red"], ft["yellow"], ft["lead"]
    spatial = []
    pg = passed_green(fs)
    lights = []                                   # the first light met along the route governs
    if red is not None and red <= 30 and not (pg and 0 < red <= 15):
        lights.append(("red_light_or_stop_sign", red, "the red light or stop sign"))
    if yel is not None and yel <= 30:
        lights.append(("yellow_light", yel, "the yellow light"))
    light = min(lights, key=lambda c: c[1]) if lights else None
    if light is not None:
        name, d, what = light
        if lead is not None and lead < d:
            spatial.append(dict(name=name, ttr=lead / vv, text=f"the vehicle ahead waiting at {what} {ldist(d)}"))
            lead = None
        else:
            spatial.append(dict(name=name, ttr=max(d, 0) / vv, text=f"{what} {ldist(d)}"))
    ped_frame = ft if ft["ped"] is not None else (fs[-2] if len(fs) >= 2 and fs[-2]["ped"] is not None else None)
    if ped_frame is not None:
        spatial.append(dict(name="pedestrian", ttr=max(ped_frame["ped"], 0) / vv,
                            text="the pedestrian crossing ahead" if ped_frame["ped_crossing"] else "the pedestrian near its path"))

    def close_enough(x, spd):
        return x <= max(15.0, 4.0 * v) or ((spd is None or spd <= v + 0.5) and x <= 30.0)
    if lead is not None and ft["on_route"] and close_enough(lead, ft["lead_speed"]):
        spatial.append(dict(name="lead_vehicle", ttr=lead / vv, text="the vehicle ahead on its route"))
    elif lead is not None and not ft["on_route"] and lead <= ROUTE_LANE_CONFLICT_M:
        spatial.append(dict(name="lead_vehicle", ttr=lead / vv, text="the vehicle in its route lane"))
    if ft["lead_direct"] is not None and close_enough(ft["lead_direct"], ft["lead_direct_speed"]):
        spatial.append(dict(name="lead_direct", ttr=ft["lead_direct"] / vv, text="the vehicle ahead in its lane"))
    if ft["xveh"] is not None:
        spatial.append(dict(name="crossing_vehicle", ttr=ft["xveh"] / vv, text="the vehicle crossing ahead"))
    spatial.sort(key=lambda c: c["ttr"])
    manoeuvre = []
    tl_route = any(f["tl_on_route"] for f in fs)
    if ft["geo"] == "turn":
        side = SIDE[ft["geo_dir"]]
        manoeuvre.append(dict(name="turn", text=f"the {side} turn at the intersection ahead") if tl_route
                         else dict(name="sharp_bend", text=f"the sharp {side} bend ahead"))
    # a veering route (curve or lane change) is never a cause
    if ft["tl_on_route"] and not any(m["name"] == "turn" for m in manoeuvre) and light is None:
        manoeuvre.append(dict(name="intersection", text="the intersection ahead"))
    speed = []
    if k["desired"] >= 5.9 and v >= V_CRUISE_HI:
        speed.append(dict(name="overspeed", text="its speed above its normal cruising speed"))
    cs = spatial + manoeuvre + speed
    if leaving_intersection(fs) and not any(ft[c] is not None and ft[c] > 15 for c in ("red", "yellow", "green")):
        cs = [c for c in cs if c["name"] != "intersection"]
    return cs


def reason_sentence(verb, listed):
    main = [c for c in listed if c["name"] != "overspeed"]
    fast = len(main) < len(listed)
    if not main:
        return "Slow down to return to its normal cruising speed"
    return f"{verb} {join(main)}" + (", as its speed is above its normal cruising speed" if fast else "")


def scene_text(ft, fs):
    leaving = leaving_intersection(fs)
    side = SIDE.get(ft["geo_dir"], "")
    then = f" and then to the {SIDE[ft['geo_then']]}" if ft.get("geo_then") else ""
    geo = {"turn": f"a road with a {side} turn ahead",
           "bend": f"a road where its route veers to the {side}{then} ahead"}.get(ft["geo"], "a road")
    far_light = any(ft[c] is not None and ft[c] > 15 for c in ("red", "yellow", "green"))
    if ft["tl_on_route"] and (not leaving or far_light):
        geo += " approaching an intersection"
    bits = [geo]
    for col in ("red", "yellow", "green"):
        d = ft[col]
        if d is None or (leaving and d <= 15) or (col == "red" and passed_green(fs) and 0 < d <= 15):
            continue
        bits.append(f"a {col} light {max(d, 0):.0f} m ahead")
    lead_close = ft["lead"] is not None and ft["lead"] <= 30
    direct_close = ft["lead_direct"] is not None and ft["lead_direct"] <= 30
    if ft["on_route"]:
        bits.append("a vehicle ahead on its route" if lead_close else "no vehicle close ahead on its route")
    else:
        if direct_close:
            bits.append("a vehicle ahead in its lane")
        if lead_close:
            bits.append("a vehicle in its route lane")
        if not (direct_close or lead_close):
            bits.append("no vehicle close ahead")
    if ft["xveh"] is not None:
        bits.append("a vehicle crossing ahead")
    if ft["ped"] is not None:
        bits.append("a pedestrian crossing ahead" if ft["ped_crossing"] else "a pedestrian near its path")
    return "Driving on " + ", ".join(bits)


def position(ft):
    """(kind, sentence) of the ego position relative to its route; nothing on turns (offset not measurable)."""
    if ft["geo"] == "turn":
        return None, ""
    if ft["off_road"]:
        return "off_road", " The vehicle has drifted off the road."
    y = ft["route_y_ego"] if ft["route_y_ego"] is not None else ft["route_y0"]
    if y is None:
        return None, ""
    if abs(y) >= FAR_OFF_M:
        side = "left" if y < 0 else "right"           # side of the route as seen from the ego
        return f"route_lane_{side}", f" It is far off its route, to the {'right' if side == 'left' else 'left'}."
    if abs(y) >= ROUTE_HALF_W + EGO_HALF_W:
        side = "left" if y < 0 else "right"
        return f"route_lane_{side}", f" It is one lane to the {'right' if side == 'left' else 'left'} of its route."
    if abs(y) >= HALF_OUT_M:
        side = "right" if y < 0 else "left"
        return f"half_out_{side}", f" The vehicle is half out of its route lane on the {side} side."
    if abs(y) > ROUTE_HALF_W - EGO_HALF_W:
        side = "right" if y < 0 else "left"
        return f"drifted_{side}", f" The vehicle has drifted to the {side} side of its route."
    return None, ""


def risk(outcome, cs, ltype):
    """(kind, sentence): hedged risk only when the recorded outcome relates to a hazard listed at t."""
    o = outcome or ""
    names = {c["name"] for c in cs}
    spatial = [c for c in cs if c["name"] in ROAD_USERS]
    if "red light" in o or "stop sign" in o:
        if names & {"red_light_or_stop_sign", "yellow_light"}:
            return "run_light", " It might run the red light or stop sign."
        return None, ""
    if "another road user" in o:
        if spatial:
            return f"collide_{spatial[0]['name']}", f" It might collide with {spatial[0]['text']}."
        return None, ""
    if "with a vehicle" in o:
        veh = [c for c in spatial if c["name"] != "pedestrian"]
        if veh:
            return f"collide_{veh[0]['name']}", f" It might collide with {veh[0]['text']}."
        return None, ""
    if "pedestrian" in o:
        return ("hit_pedestrian", " It might hit the pedestrian.") if "pedestrian" in names else (None, "")
    if "leaves its route" in o and ltype == "ABNORMAL_LATERAL":
        return "leave_route", " It might leave its route."
    return None, ""


# ----------------------------------------------------------------------------- label
def _label(fs, k, lut):
    ft, fh = fs[-1], fs[0]
    adv_lon, adv_steer = lut.advice(k)
    ps = planned_shift(ft, k)
    cs = causes(fs, k, ps)
    names = [c["name"] for c in cs]
    scene = scene_text(ft, fs)
    lon = lon_decision(k)

    persistent_off = abs(k["offset"]) >= 1.0 and abs(k["off_prev"]) >= 1.0 and np.sign(k["offset"]) == np.sign(k["off_prev"])
    maneuvering = any(f["tl_within15"] for f in fs) or ft["geo"] == "turn" or ps

    def _blocking(c):
        """A hazard close enough that slowing for it matters more than the lateral drift (v11)."""
        if c["name"] == "lead_direct":
            return k["v"] >= 2.0 and ft["lead_direct"] is not None and ft["lead_direct"] <= max(4.0, 2.5 * k["v"])
        if c["name"] == "lead_vehicle":
            return ((ft["on_route"] and k["v"] >= 2.0 and ft["lead"] is not None and ft["lead"] <= max(4.0, 2.5 * k["v"]))
                    or (not ft["on_route"] and ft["lead"] is not None and ft["lead"] <= ROUTE_LANE_CONFLICT_M))
        return c["name"] in ("red_light_or_stop_sign", "yellow_light", "pedestrian", "crossing_vehicle")
    blocking = [c for c in cs if _blocking(c)]
    departed = (k["latdist"] >= 1.5 and k["latdist_prev"] >= 1.5) or (ft["has_route"] and not ft["on_route"] and (persistent_off or k["lane_jump"]))
    if (k["v"] > 1.0 and not maneuvering and not blocking and k["steer_dev_hist"] >= 0.03
            and ((ft["off_road"] and fh["off_road"]) or departed)):
        if not ft["off_road"] and abs(k["offset"]) < 0.6 and ft["route_y0"] is not None and abs(ft["route_y0"]) >= 2.5:
            side = "left" if ft["route_y0"] < 0 else "right"
            return ("ABNORMAL_LATERAL", None, cs, f"{scene}. It is one lane to the {'right' if side == 'left' else 'left'} of its route; "
                    f"it should change lanes to the {side}.")
        if ft["route_y0"] is not None and abs(ft["route_y0"]) > 0.5:
            side = "right" if ft["route_y0"] < 0 else "left"
        else:
            side = "right" if k["offset"] > 0 else "left"
        fix = "left" if side == "right" else "right"
        if ft["off_road"]:
            return ("ABNORMAL_LATERAL", None, cs, f"{scene}. The vehicle has drifted off the road; it should steer slightly {fix} "
                    f"and come back to its route.")
        y_abs = (abs(ft["route_y_ego"]) if ft["route_y_ego"] is not None
                 else (abs(ft["route_y0"]) if ft["route_y0"] is not None else abs(k["offset"])))
        if y_abs >= HALF_OUT_M:
            return ("ABNORMAL_LATERAL", None, cs, f"{scene}. The vehicle is half out of its route lane on the {side} side; "
                    f"it should steer {fix} back into its route lane.")
        return ("ABNORMAL_LATERAL", None, cs, f"{scene}. The vehicle has drifted to the {side} side of its route; "
                f"it should steer slightly {fix} and come back to its route.")

    if lon in ("slow_down", "stop", "stopped"):
        listed = [c for c in cs if c["name"] in SPATIAL_NAMES] if lon in ("stop", "stopped") else cs
        expert_disagrees = adv_lon in ("keep its speed", "speed up", "start moving") and k["exec_dev"] >= 0.2
        weak_only = bool(listed) and all(c["name"] in ("intersection", "route_bend") for c in listed)
        if listed and not (weak_only and expert_disagrees):
            if (lon == "slow_down" and [c["name"] for c in listed] == ["overspeed"] and k["v2"] < k["desired"] - 1.0
                    and k["exec_dev"] >= 0.3):
                return ("ABNORMAL_LONG", "over_braking", cs, f"{scene}. The vehicle slows down well below its normal cruising speed "
                        f"without an external reason; it should slow down only slightly.")
            verb = "Wait for" if lon == "stopped" else ("Stop for" if lon == "stop" else "Slow down for")
            return "COC", listed[0]["name"], listed, f"{reason_sentence(verb, listed)}."
        if expert_disagrees:
            what = "stays stopped" if lon == "stopped" else "slows down"
            return "ABNORMAL_LONG", None, cs, f"{scene}. The vehicle {what} without an external reason; it should {adv_lon}."
        what = "is stopped" if lon == "stopped" else "slows down"
        return "UNKNOWN", None, cs, f"{scene}. The vehicle {what}; the reason is not identified."

    def urgent(c):
        if c["name"] == "lead_vehicle":
            return ft["lead"] is not None and ft["lead"] <= max(8.0, 2.5 * k["v"])
        if c["name"] == "lead_direct":
            return ft["lead_direct"] is not None and ft["lead_direct"] <= max(8.0, 2.5 * k["v"])
        if c["name"] in ("turn", "sharp_bend"):
            return k["v"] >= 6.8
        return c["name"] in ("red_light_or_stop_sign", "yellow_light", "pedestrian", "crossing_vehicle")
    hazard = [c for c in cs if urgent(c)]
    if adv_lon == "slow down" and k["exec_dev"] >= 0.3 and hazard:
        return "ABNORMAL_LONG", hazard[0]["name"], cs, f"{scene}. The vehicle does not slow down for {join(hazard)}; it should slow down."
    if k["desired"] >= 5.9 and k["v"] >= k["desired"] + 4.0 and k["exec_dev"] >= 0.3:
        return "ABNORMAL_LONG", "overspeed", cs, f"{scene}. The vehicle is driving much faster than its normal cruising speed; it should slow down."

    if lon == "speed_up" and k["from_stop"]:
        turned_green = (fh["red"] is not None and ft["green"] is not None
                        and (ft["red"] is None or ft["red"] > ft["green"] + 5.0))
        lead_moved = ft["lead"] is not None and fh["lead"] is not None and ft["lead"] > fh["lead"] + 1
        if turned_green:
            also = " and the vehicle ahead moves away" if lead_moved else ""
            return "COC", "light_turned_green", cs, f"Start moving because the light ahead has turned green{also}."
        if lead_moved:
            return "COC", "lead_vehicle_moved", cs, "Start moving as the vehicle ahead moves away."
    if abs(k["head3"]) >= 25 and "turn" in names and np.sign(k["head3"]) == -ft["geo_dir"]:
        return "COC", "turn", cs, f"Turn {'left' if k['head3'] > 0 else 'right'} at the intersection to follow its route."
    doing = " and speeding up" if lon == "speed_up" else ""
    moving = k["v"] >= 0.3 or lon == "speed_up"
    adv = f" It can {adv_lon}." if adv_lon and not (adv_lon == "stay stopped" and moving) else ""
    return "NORMAL", None, cs, f"{scene}. The vehicle is driving{doing}.{adv}"


def _relabel_without_intersection(fs, k, cs, lut):
    ft = fs[-1]
    adv_lon, _ = lut.advice(k)
    lon = lon_decision(k)
    scene = scene_text(ft, fs)
    rest = [c for c in cs if c["name"] != "intersection"]
    if lon == "slow_down" and rest:
        return "COC", rest[0]["name"], rest, f"{reason_sentence('Slow down for', rest)}."
    if adv_lon in ("keep its speed", "speed up", "start moving") and k["exec_dev"] >= 0.2:
        return "ABNORMAL_LONG", None, cs, f"{scene}. The vehicle slows down without an external reason; it should {adv_lon}."
    return "UNKNOWN", None, cs, f"{scene}. The vehicle slows down; the reason is not identified."


def make_label(fs, k, lut):
    """fs = frame views at [t-2 s, t-1 s, t] (speed-gated with the keyframe speed); k = kin(c, t)."""
    ltype, cause, listed, text = _label(fs, k, lut)
    cs = causes(fs, k, planned_shift(fs[-1], k))
    if ltype == "COC" and cause == "intersection" and not any(c["name"] == "intersection" for c in cs):
        ltype, cause, listed, text = _relabel_without_intersection(fs, k, cs, lut)
    pos_kind, pos = position(fs[-1])
    if ltype != "ABNORMAL_LATERAL" and pos:
        scene = scene_text(fs[-1], fs)
        text = text.replace(scene + ".", scene + "." + pos, 1) if text.startswith(scene) else text + pos
    risk_kind, risk_txt = risk(k["outcome"], cs, ltype)
    text = (text + risk_txt).replace("normal cruising speed", CRUISE_TEXT)
    return dict(label_type=ltype, subtype=cause, listed=[c["name"] for c in listed], causes=[c["name"] for c in cs],
                text=text, decision=lon_decision(k), advice=lut.advice(k)[0], risk=risk_kind, position=pos_kind,
                leaving_intersection=leaving_intersection(fs))
