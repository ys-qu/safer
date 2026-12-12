"""Hazard candidates ahead of the ego in a ROACH bird's-eye view.

The same BEV rules that produce the scene labels (``coc_labels.features``) name what is ahead in one observation:
the lead or directly-ahead vehicle on the route, crossing vehicles, pedestrians on or near the route, and vehicles
and walkers in the straight-ahead corridor, each with its forward distance and, for a tracked vehicle, its speed over
the last 0.5 s and its deceleration. The data collector uses them to trigger its scripted events
(mixed_quality_roach/collect.py).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_EGO_ROW = 151
_PIXELS_PER_METRE = 5.0
_TRACK_STEP_S = 0.5                               # spacing of the ROACH history channels


def _row_to_metres(row) -> Optional[float]:
    if row is None:
        return None
    row = int(row)
    if row < 0 or row >= 192:
        return None
    return float(_EGO_ROW - row) / _PIXELS_PER_METRE


_YY, _XX = np.mgrid[0:192, 0:192]
_XF = (_EGO_ROW - _YY) / _PIXELS_PER_METRE        # metres ahead of the ego centre
_YR = (_XX - 96) / _PIXELS_PER_METRE              # metres to the right
_VEH_NOW, _PED_NOW = 6, 10                        # ROACH channels rendered at time t

# Straight-ahead corridor in the ego frame. The label rules only count a "lead" whose pixels
# lie on the eroded route core, so a car straddling the ego's lane edge can be missed; the
# corridor (kept on the ego's own lane by the slightly dilated route) catches it.
CORRIDOR_HALF_WIDTH_M = 1.2
CORRIDOR_MIN_AHEAD_M = 2.3                        # beyond the ego's own front bumper
CORRIDOR_MAX_AHEAD_M = 12.0


def _corridor_nearest(m15: np.ndarray, channel: int, path_mask: Optional[np.ndarray] = None) -> Optional[float]:
    """Nearest pixel of ``channel`` in the straight-ahead band; ``path_mask`` (the dilated
    route) keeps the band on the ego's own lane so next-lane traffic on bends is not counted."""
    band = (np.abs(_YR) <= CORRIDOR_HALF_WIDTH_M) & (_XF > CORRIDOR_MIN_AHEAD_M) & (_XF <= CORRIDOR_MAX_AHEAD_M)
    if path_mask is not None:
        band = band & path_mask
    hit = (m15[channel] > 0) & band
    if hit.sum() < 4:                             # ignore stray pixels
        return None
    return float(_XF[hit].min())


def _dilated_route(m15: np.ndarray, px: int = 1) -> Optional[np.ndarray]:
    """Route (channel 1) grown by ``px`` pixels (0.2 m of tolerance): a car straddling the ego's lane
    edge still overlaps it, next-lane traffic on a bend does not. None without a usable route."""
    route = m15[1] > 0
    if (route & (_XF > 0) & (_XF <= 12)).sum() < 30:
        return None
    import cv2  # available wherever the label rules are
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(route.astype(np.uint8), kernel).astype(bool)


def _track_kinematics(track, fallback_speed) -> tuple[float, float]:
    """(speed over the last 0.5 s, deceleration >= 0 in m/s^2) of a tracked blob.

    ``track`` = blob centres (r, c) now, 0.5 s ago, 1.0 s ago, ... from the label rules. The rules'
    own ``lead_speed`` averages the whole chain (up to 1.5 s) and lags a braking lead; the last
    segment is what the gap calculation needs.
    """
    if not track or len(track) < 2:
        return float(fallback_speed or 0.0), 0.0

    def seg(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1])) / _PIXELS_PER_METRE / _TRACK_STEP_S

    recent = seg(track[0], track[1])
    if len(track) < 3:
        return recent, 0.0
    older = seg(track[1], track[2])
    return recent, max(0.0, (older - recent) / _TRACK_STEP_S)


def hazard_details(masks: np.ndarray) -> dict:
    """Every hazard candidate in one 15-channel ROACH birdview (15, 192, 192) uint8.

    Sources: the CoC label rules (route lead, directly-ahead vehicle, crossing vehicles,
    pedestrians on/near the route) plus the ego-frame corridor for vehicles and walkers.
    Candidates are (distance_m, speed_mps, decel_mps2, source, in_path), nearest first; in_path is true for
    vehicles on the ego's path, crossing vehicles and crossing or in-corridor pedestrians, false for a pedestrian
    merely near the path.
    """
    m15 = np.asarray(masks, dtype=np.uint8).reshape(15, 192, 192)
    from coc_labels.features import raw_frame_features  # cv2-based; imported lazily

    f = raw_frame_features(m15)
    cands: list[tuple[float, float, float, str, bool]] = []
    lead = _row_to_metres(f.get("lead_row"))
    lead_speed = lead_decel = 0.0
    if lead is not None:
        lead_speed, lead_decel = _track_kinematics(f.get("lead_track"), f.get("lead_speed"))
        cands.append((lead, lead_speed, lead_decel, "rule_lead", True))
    direct = _row_to_metres(f.get("direct_row"))
    if direct is not None:
        sp, de = _track_kinematics(f.get("direct_track"), f.get("direct_speed"))
        cands.append((direct, sp, de, "rule_direct", True))
    for entry in f.get("xc", []) or []:            # crossing vehicles: (row, kind, r, c)
        x = _row_to_metres(entry[0])
        if x is not None:
            cands.append((x, 0.0, 0.0, "rule_crossing", True))
    for entry in f.get("pc", []) or []:            # pedestrians on/near the route: (row, crossing, r, c)
        x = _row_to_metres(entry[0])
        if x is not None:
            cands.append((x, 0.0, 0.0, "rule_pedestrian", bool(entry[1])))   # in the path only when crossing
    path = _dilated_route(m15)
    cv = _corridor_nearest(m15, _VEH_NOW, path)
    if cv is not None:
        # Reuse the tracked lead kinematics when the corridor vehicle is the rule lead; else static.
        if lead is not None and abs(lead - cv) <= 1.0:
            cands.append((cv, lead_speed, lead_decel, "corridor_vehicle", True))
        else:
            cands.append((cv, 0.0, 0.0, "corridor_vehicle", True))
    cp = _corridor_nearest(m15, _PED_NOW, path)
    if cp is not None:
        cands.append((cp, 0.0, 0.0, "corridor_pedestrian", True))
    cands.sort(key=lambda c: c[0])
    return {"candidates": cands, "on_route": bool(f.get("on_route", True)), "geo": f.get("geo")}
