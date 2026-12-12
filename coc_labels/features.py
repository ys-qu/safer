"""Stage A: per-frame BEV evidence that does not depend on the ego speed.

Feature version f11: tracks, lights and pedestrians, vehicles, route shape and ego offset. How the detections are
bounded:
  * traffic lights count only where the stop line crosses the route core (a dilated band would also touch the
    cross street's and the oncoming lane's stop lines);
  * "vehicle directly ahead" (off route / no route) lies on the ego's own path = the route band shifted sideways by
    the ego's lateral offset, <= 15 m, or a straight 1.2 m half-width band <= 10 m when there is no usable route
    (a longer straight band picks up next-lane, oncoming and cross traffic);
  * with no route there is no "vehicle ahead on its route";
  * a pedestrian is "near its path" only when its blob touches the route (<= 1.5 m) or it is crossing.
The speed-dependent range gates (crossing vehicles <= max(20, 3 v), pedestrians <= max(25, 3.5 v), applied with the
keyframe speed) are applied in FeatureStore.view, so one cached record per frame serves the labels of t, t+1 s and
t+2 s. Forward distances are cached as BEV row indices.
"""
import cv2
import numpy as np

from .bev import EGO_C, EGO_R, FOOT, KER, PPM, XF, YR, YY, row_to_x

FEATURE_VERSION = "f11"
NO_ROW = -1
EGO_HALF_W = 1.0                 # ego footprint half width (FOOT, +-5 px)
DECISION_STEPS = 4               # 2 s decision window in 0.5 s history steps
LANE_WIDTH = 3.5
CURVE_DEG = 12.0
DIST = np.hypot(XF, YR)          # metres from the ego centre
OWN_PATH_HALF_W = 1.2            # straight fallback band half width (m)
OWN_PATH_STRAIGHT_M = 10.0       # reach of the straight fallback band
OWN_PATH_ROUTE_M = 15.0          # reach of the shifted route band
OWN_PATH_MAX_SHIFT_M = 4.5       # beyond this the route is on another lane group; shifting it is meaningless
PED_TOUCH_M = 1.5                # a pedestrian is near the path only if its blob centre is this close to the route
GEO_CODES = {"no_route": 0, "none": 1, "bend": 2, "turn": 3}
GEO_NAMES = {v: k for k, v in GEO_CODES.items()}

SCALAR_SPEC = {                  # name -> dtype (per frame)
    "has_route": np.uint8, "tl_on_route": np.uint8, "tl_within15": np.uint8, "off_road": np.uint8, "on_route": np.uint8,
    "red_row": np.int16, "yellow_row": np.int16, "green_row": np.int16, "green_near_row": np.int16,
    "lead_row": np.int16, "direct_row": np.int16,
    "lead_speed": np.float64, "direct_speed": np.float64, "route_y0": np.float64, "route_y_ego": np.float64,
    "lead_r": np.float32, "lead_c": np.float32, "direct_r": np.float32, "direct_c": np.float32,
    "geo": np.int8, "geo_dir": np.int8, "geo_then": np.int8,
}
XC_SPEC = {"xc_frame": np.int32, "xc_row": np.int16, "xc_kind": np.int8, "xc_r": np.float32, "xc_c": np.float32}
PC_SPEC = {"pc_frame": np.int32, "pc_row": np.int16, "pc_cross": np.uint8, "pc_r": np.float32, "pc_c": np.float32}


# ----------------------------------------------------------------------------- tracking (v5)
def _blobs(m15, ch, min_area, with_mask):
    n, lab, st, cen = cv2.connectedComponentsWithStats((m15[ch] > 0).astype(np.uint8))
    return [dict(r=float(cen[i][1]), c=float(cen[i][0]), area=int(st[i, 4]), mask=(lab == i) if with_mask else None)
            for i in range(1, n) if st[i, 4] >= min_area]


def tracks(m15, chans, min_area, first_step_px, later_tol_px):
    """chain[0] = current blob, chain[k] = blob k history steps (0.5 s each) earlier."""
    layers = [_blobs(m15, ch, min_area, with_mask=(n == len(chans) - 1)) for n, ch in enumerate(chans)]
    out = []
    for b in layers[-1]:
        chain = [b]
        for layer in reversed(layers[:-1]):
            cur = chain[-1]
            if len(chain) >= 2:
                pr, tol = (2 * cur["r"] - chain[-2]["r"], 2 * cur["c"] - chain[-2]["c"]), later_tol_px
            else:
                pr, tol = (cur["r"], cur["c"]), first_step_px
            best, bd = None, None
            for cand in layer:
                if not (0.6 <= cand["area"] / max(cur["area"], 1) <= 1.67):
                    continue
                d2 = (cand["r"] - pr[0]) ** 2 + (cand["c"] - pr[1]) ** 2
                if d2 <= tol ** 2 and (bd is None or d2 < bd):
                    best, bd = cand, d2
            if best is None:
                break
            chain.append(best)
        out.append(chain)
    return out


# ----------------------------------------------------------------------------- route geometry
def route_centerline(route):
    pts = []
    for x0 in np.arange(2.0, 30.0, 2.0):
        m = route & (XF > x0) & (XF <= x0 + 2)
        if m.sum() >= 8:
            pts.append((x0 + 1.0, float(np.median(YR[m]))))
    return pts


def route_geometry_v4(route):
    pts = route_centerline(route)
    side = route & (XF > 4) & (XF <= 30) & (np.abs(YR) >= 15)
    side_sign = int(np.sign(YR[side].mean())) if side.sum() >= 20 else 0
    if len(pts) < 5:
        if side_sign:
            return "turn", side_sign
        return ("straight", 0) if pts else ("no_route", 0)
    xs, ys = np.asarray(pts).T
    n = max(2, len(pts) // 3)
    near = np.polyfit(xs[:n + 1], ys[:n + 1], 1)
    far = np.polyfit(xs[-(n + 1):], ys[-(n + 1):], 1)
    dtheta = float(np.degrees(np.arctan(far[0])) - np.degrees(np.arctan(near[0])))
    if abs(dtheta) >= 45 or side_sign:
        return "turn", int(np.sign(dtheta)) if abs(dtheta) >= 45 else side_sign
    if abs(dtheta) >= 12:
        return "curve", int(np.sign(dtheta))
    step = float(np.mean(ys[-(n + 1):] - np.polyval(near, xs[-(n + 1):])))
    if abs(dtheta) < 8 and abs(step) >= 2.5:
        return "lane_change", int(np.sign(step))
    return "straight", 0


def route_shape(route):
    """(geo, dir, then_dir): turn (v4), or 'bend' = the route clearly changes (heading >= 12 deg or a full-lane shift),
    S-shape = shift and curve in opposite directions; 'none' otherwise."""
    g, d = route_geometry_v4(route)
    if g in ("no_route", "turn"):
        return g, d, 0
    pts = route_centerline(route)
    if len(pts) < 5:
        return "none", 0, 0
    xs, ys = np.asarray(pts).T
    near = xs <= 10
    if near.sum() < 2:
        return "none", 0, 0
    a, b = np.polyfit(xs[near], ys[near], 1)
    dh = float(np.degrees(np.arctan(np.polyfit(xs[-3:], ys[-3:], 1)[0])) - np.degrees(np.arctan(a)))
    dev = ys - (a * xs + b)
    maxdev = float(dev[int(np.argmax(np.abs(dev)))])
    curve = int(np.sign(dh)) if abs(dh) >= CURVE_DEG else 0
    side = int(np.sign(maxdev)) if abs(maxdev) >= LANE_WIDTH / 2 else 0
    if curve and side and curve != side:
        return "bend", side, curve
    if curve:
        return "bend", curve, 0
    if abs(maxdev) >= LANE_WIDTH:
        return "bend", int(np.sign(maxdev)), 0
    return "none", 0, 0


def route_axis_at(route, r, c, rad=15):
    r0, c0 = max(0, r - rad), max(0, c - rad)
    rr, cc = np.nonzero(route[r0:r + rad + 1, c0:c + rad + 1])
    if len(rr) < 20:
        return None
    p = np.stack([rr, cc], 1).astype(float)
    w, vec = np.linalg.eigh(np.cov((p - p.mean(0)).T))
    return vec[:, 1] if w[1] >= 2 * max(w[0], 1e-6) else None


def crossing_motion(b, p, route, route_touch):
    """The blob's 2 s path meets the route ahead at >= 45 deg to the local route direction (v9)."""
    dr, dc = b["r"] - p["r"], b["c"] - p["c"]
    for kk in np.linspace(0, DECISION_STEPS, DECISION_STEPS * 8 + 1):
        r, c = int(round(b["r"] + dr * kk)), int(round(b["c"] + dc * kk))
        if not (0 <= r < 192 and 0 <= c < 192):
            return False
        if route_touch[r, c] and XF[r, c] > 0:
            axis = route_axis_at(route, r, c)
            if axis is None:
                return False
            cos = abs(dr * axis[0] + dc * axis[1]) / max(np.hypot(dr, dc), 1e-6)
            return bool(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))) >= 45)
    return False


def shifted_route(route, lateral_m):
    """The route mask moved sideways so that it passes under the ego (lateral_m = route position, + = right)."""
    dx = int(round(-lateral_m * PPM))
    out = np.zeros_like(route)
    if dx >= 0:
        out[:, dx:] = route[:, :192 - dx] if dx else route
    else:
        out[:, :192 + dx] = route[:, -dx:]
    return out


def own_path_mask(route, has_route, on_route, route_y_ego, route_y0):
    """Where a vehicle counts as 'directly ahead' of an off-route ego (v11); None when the ego is on its route."""
    if on_route:
        return None
    straight = (np.abs(YR) <= OWN_PATH_HALF_W) & (XF > 2.5) & (DIST <= OWN_PATH_STRAIGHT_M)
    if not has_route or (route_y_ego is None and route_y0 is None):
        return straight
    y = route_y_ego if route_y_ego is not None else route_y0
    if abs(float(y)) > OWN_PATH_MAX_SHIFT_M:
        return straight
    return shifted_route(route, float(y)) & (XF > 2.5) & (DIST <= OWN_PATH_ROUTE_M)


def route_offset_at_ego(route):
    """Lateral position (m, + = right) of the ego's own route band on the rows 0-3 m ahead."""
    centers = []
    for r in range(EGO_R - 15, EGO_R + 1):
        idx = np.flatnonzero(route[r])
        if len(idx) == 0:
            continue
        cuts = np.flatnonzero(np.diff(idx) > 1)
        starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]
        mids = (starts + ends) / 2.0
        centers.append(float(mids[int(np.argmin(np.abs(mids - EGO_C)))]))
    return (float(np.median(centers)) - EGO_C) / PPM if len(centers) >= 3 else None


# ----------------------------------------------------------------------------- one frame
def _max_row(mask):
    return int(YY[mask].max()) if mask.any() else NO_ROW


def raw_frame_features(m15):
    route = m15[1] > 0
    has_route = bool((route & (XF > 0) & (XF <= 12)).sum() >= 30)
    base = route if has_route else (np.abs(YR) <= 1.6)
    base_u8 = base.astype(np.uint8)
    core = cv2.erode(base_u8, np.ones((5, 5), np.uint8)).astype(bool)
    route_touch = cv2.dilate(base_u8, KER[5]).astype(bool)
    dist_route = cv2.distanceTransform((~base).astype(np.uint8), cv2.DIST_L2, 3) / PPM
    at = lambda r, c: float(dist_route[int(np.clip(round(r), 0, 191)), int(np.clip(round(c), 0, 191))])
    tl = m15[14]
    on_route = bool(route[FOOT].mean() > 0.3)
    near = route & (XF > 0) & (XF <= 8)
    route_y0 = float(np.median(YR[near])) if near.sum() >= 10 else None
    route_y_ego = route_offset_at_ego(route)

    # lights (f11): a stop line counts only where it crosses the route core (>= 4 px)
    win = (XF > -3) & (XF <= 35)
    core_line = lambda m: _max_row(m) if m.sum() >= 4 else NO_ROW
    f = dict(has_route=has_route, on_route=on_route)
    f["red_row"] = core_line((tl == 255) & core & win)
    f["yellow_row"] = core_line((tl == 170) & core & win)
    f["green_row"] = core_line((tl == 80) & core & win)
    f["green_near_row"] = core_line((tl == 80) & core & (XF > -4) & (XF <= 6))
    f["tl_on_route"] = bool(((tl > 0) & core & win).sum() >= 4)
    f["tl_within15"] = bool(((tl > 0) & (XF > -5) & (XF <= 15)).any())

    # vehicles: each blob is exactly one of crossing / directly ahead (own path, off route) / ahead on the route
    pm = own_path_mask(route, has_route, on_route, route_y_ego, route_y0)
    lead = direct = None
    lead_row = direct_row = NO_ROW
    lead_speed = direct_speed = None
    lead_rc = direct_rc = (np.nan, np.nan)
    lead_track = direct_track = None          # blob centre (r, c) now, 0.5 s ago, 1.0 s ago, ... (not cached; planner only)
    xc = []                                   # crossing-vehicle candidates in track order: (row, kind, r, c)
    for chain in tracks(m15, (3, 4, 5, 6), 6, 50, 15):
        b = chain[0]
        mask = b["mask"]
        speed = (np.hypot(b["r"] - chain[-1]["r"], b["c"] - chain[-1]["c"]) / PPM / (0.5 * (len(chain) - 1))
                 if len(chain) >= 2 else None)
        moving = len(chain) >= 2 and np.hypot(b["r"] - chain[1]["r"], b["c"] - chain[1]["c"]) / PPM >= 0.75
        on_core = mask & core & (XF > 2.5) & (XF <= 40)
        on_band = on_core.sum() >= 6
        if on_band and moving and crossing_motion(b, chain[1], base, route_touch):
            xc.append((_max_row(on_core), 0, b["r"], b["c"]))              # gate x <= max(20, 3 v) in Stage B
            continue
        if pm is not None:
            in_path = mask & pm
            if in_path.sum() >= 6:
                x = float(XF[in_path].min())
                if direct is None or x < direct:
                    direct, direct_row, direct_speed, direct_rc = x, _max_row(in_path), speed, (b["r"], b["c"])
                    direct_track = [(bb["r"], bb["c"]) for bb in chain]
                continue
        if on_band:
            if has_route:                     # no route: the straight band is not "its route"
                x = float(XF[on_core].min())
                if lead is None or x < lead:
                    lead, lead_row, lead_speed, lead_rc = x, _max_row(on_core), speed, (b["r"], b["c"])
                    lead_track = [(bb["r"], bb["c"]) for bb in chain]
            continue
        if len(chain) < 3 or b["area"] > 400 or not moving:
            continue
        p, q = chain[1], chain[2]
        dx, dy = (p["r"] - b["r"]) / PPM, (b["c"] - p["c"]) / PPM
        dx2, dy2 = (q["r"] - p["r"]) / PPM, (p["c"] - q["c"]) / PPM
        step, step2 = float(np.hypot(dx, dy)), float(np.hypot(dx2, dy2))
        if step2 < 0.5 or np.degrees(np.arccos(np.clip((dx * dx2 + dy * dy2) / (step * step2), -1.0, 1.0))) > 35:
            continue
        x = float(XF[mask].min())
        if 2.5 < x and crossing_motion(b, p, base, route_touch):
            xc.append((_max_row(mask), 1, b["r"], b["c"]))                 # gate x <= max(20, 3 v) in Stage B
    f.update(lead_row=lead_row, lead_speed=lead_speed, lead_rc=lead_rc, lead_track=lead_track,
             direct_row=direct_row, direct_speed=direct_speed, direct_rc=direct_rc, direct_track=direct_track, xc=xc)

    pc = []                                   # pedestrian candidates in track order: (row, crossing, r, c)
    for chain in tracks(m15, (7, 8, 9, 10), 2, 8, 5):
        b = chain[0]
        x = float(XF[b["mask"]].min())
        if not (-1.0 < x):                    # upper gate x <= max(25, 3.5 v) in Stage B
            continue
        d_min = float(dist_route[b["mask"]].min())
        moving, approach = False, 0.0
        if len(chain) >= 2:
            o = chain[-1]
            moving = np.hypot(b["r"] - o["r"], b["c"] - o["c"]) / PPM >= 0.4
            approach = at(o["r"], o["c"]) - at(b["r"], b["c"]) if moving else 0.0
        towards = moving and approach >= 0.4
        if d_min <= 2.5 or (towards and d_min <= 5.0):
            on_road = bool((m15[0] > 0)[b["mask"]].any())
            pc.append((_max_row(b["mask"]), bool(towards and on_road), b["r"], b["c"]))
    if has_route:                             # f11: near its path only when touching the route, or crossing
        pc = [p for p in pc if p[1] or at(p[2], p[3]) <= PED_TOUCH_M]
    f["pc"] = pc

    f["route_y0"] = route_y0
    f["off_road"] = bool((m15[0] == 0)[FOOT].mean() > 0.5)
    f["geo"], f["geo_dir"], f["geo_then"] = route_shape(route) if has_route else ("no_route", 0, 0)
    f["route_y_ego"] = route_y_ego
    return f


# ----------------------------------------------------------------------------- packing / cache view
def pack_raws(raws, frame_ids):
    n = len(raws)
    arr = {k: np.empty(n, dt) for k, dt in SCALAR_SPEC.items()}
    xc = {k: [] for k in XC_SPEC}
    pc = {k: [] for k in PC_SPEC}
    for i, (fid, r) in enumerate(zip(frame_ids, raws)):
        for k in ("has_route", "tl_on_route", "tl_within15", "off_road", "on_route"):
            arr[k][i] = bool(r[k])
        for k in ("red_row", "yellow_row", "green_row", "green_near_row", "lead_row", "direct_row"):
            arr[k][i] = r[k]
        for k in ("lead_speed", "direct_speed", "route_y0", "route_y_ego"):
            arr[k][i] = np.nan if r[k] is None else r[k]
        arr["lead_r"][i], arr["lead_c"][i] = r["lead_rc"]
        arr["direct_r"][i], arr["direct_c"][i] = r["direct_rc"]
        arr["geo"][i], arr["geo_dir"][i], arr["geo_then"][i] = GEO_CODES[r["geo"]], r["geo_dir"], r["geo_then"]
        for row, kind, rr, cc in r["xc"]:
            xc["xc_frame"].append(fid); xc["xc_row"].append(row); xc["xc_kind"].append(kind)
            xc["xc_r"].append(rr); xc["xc_c"].append(cc)
        for row, cross, rr, cc in r["pc"]:
            pc["pc_frame"].append(fid); pc["pc_row"].append(row); pc["pc_cross"].append(cross)
            pc["pc_r"].append(rr); pc["pc_c"].append(cc)
    for spec, lists in ((XC_SPEC, xc), (PC_SPEC, pc)):
        for k, dt in spec.items():
            arr[k] = np.asarray(lists[k], dtype=dt)
    return arr


def concat_packs(packs):
    return {k: np.concatenate([p[k] for p in packs]) for k in packs[0]}


class FeatureStore:
    """Per-frame features of one chunk; view(i, v) returns the frame dict used by the rules at keyframe speed v."""

    def __init__(self, arrays):
        self.a = {k: np.asarray(arrays[k]) for k in arrays.files} if hasattr(arrays, "files") else dict(arrays)
        self.n = len(self.a["has_route"])
        fr = np.arange(self.n)
        self.xc_lo = np.searchsorted(self.a["xc_frame"], fr, "left")
        self.xc_hi = np.searchsorted(self.a["xc_frame"], fr, "right")
        self.pc_lo = np.searchsorted(self.a["pc_frame"], fr, "left")
        self.pc_hi = np.searchsorted(self.a["pc_frame"], fr, "right")
        self._base = {}

    def _row_x(self, name, i):
        r = int(self.a[name][i])
        return None if r < 0 else row_to_x(r)

    def _float(self, name, i):
        val = float(self.a[name][i])
        return None if np.isnan(val) else val

    def base(self, i):
        b = self._base.get(i)
        if b is None:
            a = self.a
            b = dict(
                has_route=bool(a["has_route"][i]), tl_on_route=bool(a["tl_on_route"][i]), tl_within15=bool(a["tl_within15"][i]),
                off_road=bool(a["off_road"][i]), on_route=bool(a["on_route"][i]),
                red=self._row_x("red_row", i), yellow=self._row_x("yellow_row", i), green=self._row_x("green_row", i),
                green_near=self._row_x("green_near_row", i),
                lead=self._row_x("lead_row", i), lead_speed=self._float("lead_speed", i),
                lead_rc=None if a["lead_row"][i] < 0 else (float(a["lead_r"][i]), float(a["lead_c"][i])),
                lead_direct=self._row_x("direct_row", i), lead_direct_speed=self._float("direct_speed", i),
                lead_direct_rc=None if a["direct_row"][i] < 0 else (float(a["direct_r"][i]), float(a["direct_c"][i])),
                route_y0=self._float("route_y0", i), route_y_ego=self._float("route_y_ego", i),
                geo=GEO_NAMES[int(a["geo"][i])], geo_dir=int(a["geo_dir"][i]), geo_then=int(a["geo_then"][i]),
            )
            self._base[i] = b
        return b

    def view(self, i, v):
        f = dict(self.base(i))
        a = self.a
        gate = max(20.0, 3.0 * v)
        xv = xv_rc = None
        for j in range(self.xc_lo[i], self.xc_hi[i]):
            x = row_to_x(int(a["xc_row"][j]))
            if x <= gate and (xv is None or x < xv):
                xv, xv_rc = x, (float(a["xc_r"][j]), float(a["xc_c"][j]))
        pgate = max(25.0, 3.5 * v)
        ped = ped_rc = None
        ped_crossing = False
        for j in range(self.pc_lo[i], self.pc_hi[i]):
            x = row_to_x(int(a["pc_row"][j]))
            if not (x <= pgate):
                continue
            if ped is None or x < ped:
                ped, ped_rc, ped_crossing = x, (float(a["pc_r"][j]), float(a["pc_c"][j])), bool(a["pc_cross"][j])
        f.update(xveh=xv, xveh_rc=xv_rc, ped=ped, ped_rc=ped_rc, ped_crossing=ped_crossing)
        return f
