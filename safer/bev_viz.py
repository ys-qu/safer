"""
BEV mask → RGB visualization using chauffeurnet color mapping.
Channel order: [road, route, lane, *vehicle_hist, *walker_hist, *tl_hist].
See: found_rl/carla_gym/core/obs_manager/birdview/chauffeurnet.py

For semantic label maps (C=14): use labels_json (bev_labels.json) for correct colors.
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def _load_labels_colors(path: Path, num_classes: int = 14) -> np.ndarray:
    """Load (num_classes, 3) RGB uint8 from JSON."""
    with open(path) as f:
        data = json.load(f)
    colors = np.zeros((num_classes, 3), dtype=np.uint8)
    for e in data.get("labels", []):
        i = e["index"]
        if i < num_classes:
            colors[i] = e["color"]
    return colors


# Chauffeurnet colors (BGR for opencv, we use RGB)
COLOR_BLACK = (0, 0, 0)
COLOR_RED = (255, 0, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_BLUE = (0, 0, 255)
COLOR_CYAN = (0, 255, 255)
COLOR_MAGENTA = (255, 0, 255)
COLOR_MAGENTA_2 = (255, 140, 255)
COLOR_YELLOW = (255, 255, 0)
COLOR_YELLOW_2 = (160, 160, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_ALUMINIUM_3 = (136, 138, 133)
COLOR_ALUMINIUM_5 = (46, 52, 54)


def tint(color, factor):
    r, g, b = color
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    r = min(r, 255)
    g = min(g, 255)
    b = min(b, 255)
    return (r, g, b)


def _bev_masks_to_rgb_np(masks: np.ndarray) -> np.ndarray:
    """
    Convert BEV masks (C,H,W) uint8 0/255 to RGB (H,W,3) using chauffeurnet colors.
    Channel order: [road, route, lane, *vehicle_hist, *walker_hist, *tl_hist].
    Masks are drawn bottom-to-top so later channels (vehicles, walkers, tl) overlay.
    """
    if masks.ndim == 4:
        masks = masks[0]
    C, H, W = masks.shape
    n_hist = (C - 3) // 3 if C >= 3 else 0
    if n_hist <= 0 or 3 + 3 * n_hist != C:
        n_hist = 4
        if C < 15:
            n_hist = max(1, (C - 3) // 3)

    h_len = n_hist - 1
    factors = [(h_len - i) * 0.2 for i in range(n_hist)]
    veh_cols = [tint(COLOR_BLUE, f) for f in factors]
    wlk_cols = [tint(COLOR_CYAN, f) for f in factors]
    tl_green_cols = [tint(COLOR_GREEN, f) for f in factors]
    tl_yellow_cols = [tint(COLOR_YELLOW, f) for f in factors]
    tl_red_cols = [tint(COLOR_RED, f) for f in factors]

    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    if C >= 3:
        m_road = masks[0] > 0
        m_route = masks[1] > 0
        rgb[m_road] = COLOR_ALUMINIUM_5
        rgb[m_route] = COLOR_ALUMINIUM_3
        rgb[masks[2] == 255] = COLOR_MAGENTA
        rgb[masks[2] == 120] = COLOR_MAGENTA_2
    v_start = 3
    w_start = 3 + n_hist
    tl_start = 3 + 2 * n_hist
    for i in range(n_hist):
        if v_start + i < C:
            m = masks[v_start + i] > 0
            rgb[m] = veh_cols[i]
        if w_start + i < C:
            m = masks[w_start + i] > 0
            rgb[m] = wlk_cols[i]
        if tl_start + i < C:
            traffic = masks[tl_start + i]
            rgb[traffic == 80] = tl_green_cols[i]
            rgb[traffic == 170] = tl_yellow_cols[i]
            rgb[traffic == 255] = tl_red_cols[i]
    return rgb


def semantic_labels_to_rgb(
    x: torch.Tensor,
    labels_json: Optional[Path] = None,
    num_classes: int = 14,
) -> torch.Tensor:
    """
    Convert semantic labels to RGB. x: (...,C,H,W) one-hot 0/1 or (...,1,H,W) int 0-255.
    Uses bev_labels.json colors when labels_json provided.
    Returns (...,3,H,W) uint8.
    """
    path = labels_json or Path(__file__).resolve().parent / "bev_labels.json"
    colors = _load_labels_colors(path, num_classes)
    nd = x.dim()
    if nd == 5:
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
    elif nd == 3:
        C, H, W = x.shape
        x = x.unsqueeze(0)

    if x.shape[1] == 1:
        labels = (x[:, 0].float() * 255).round().long().clamp(0, num_classes - 1)
    else:
        labels = x.argmax(dim=1)
    labels = labels.cpu().numpy()
    rgb = colors[np.clip(labels, 0, num_classes - 1)]
    rgb = torch.from_numpy(rgb)
    if nd == 5:
        rgb = rgb.view(B, T, H, W, 3).permute(0, 1, 4, 2, 3).contiguous()
    elif nd == 3:
        rgb = rgb.squeeze(0).permute(2, 0, 1)  # (H,W,3) -> (3,H,W) for consistency
    return rgb.to(x.device) if x.is_cuda else rgb


def bev_masks_to_rgb(x: torch.Tensor, C: int, labels_json: Optional[Path] = None) -> torch.Tensor:
    """
    Convert BEV masks to RGB for visualization. If C==3 treat as RGB; else use chauffeurnet mapping.
    x: (B,T,C,H,W) or (C,H,W) float [0,1] or uint8 [0,255]
    Returns: (B,T,3,H,W) or (3,H,W) uint8
    """
    if C == 3:
        out = (x.clamp(0, 1) * 255).to(torch.uint8)
        return out
    if C == 14 and labels_json is not None:
        return semantic_labels_to_rgb(x, labels_json, num_classes=14)
    if C == 1 and labels_json is not None:
        return semantic_labels_to_rgb(x, labels_json, num_classes=14)
    if x.dtype == torch.uint8:
        scale = 1.0
    else:
        scale = 255.0
    if x.dim() == 5:
        B, T, _, H, W = x.shape
        out = []
        for b in range(B):
            row = []
            for t in range(T):
                m = (x[b, t].float() * scale).clamp(0, 255).to(torch.uint8).cpu().numpy()
                rgb = _bev_masks_to_rgb_np(m)
                row.append(torch.from_numpy(rgb).permute(2, 0, 1))
            out.append(torch.stack(row, dim=0))
        return torch.stack(out, dim=0)
    elif x.dim() == 4:
        m = (x.float() * scale).clamp(0, 255).to(torch.uint8).cpu().numpy()
        rgb = _bev_masks_to_rgb_np(m)
        return torch.from_numpy(rgb).permute(2, 0, 1).to(x.device)
    elif x.dim() == 3:
        m = (x.float() * scale).clamp(0, 255).to(torch.uint8).cpu().numpy()
        rgb = _bev_masks_to_rgb_np(m)
        return torch.from_numpy(rgb).permute(2, 0, 1).to(x.device)
    raise ValueError(f"Expected 3D, 4D or 5D tensor, got {x.dim()}D")
