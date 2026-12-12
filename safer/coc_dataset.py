"""Attach the rule-based scene labels to WMDataset samples without modifying the loader.

``WMDataset`` concatenates one metadata segment per (task, source) and exposes enough structure to rebuild that
layout from outside: ``demo_paths[task][seg]`` names the source of each segment and ``seg_cum_frames[task]`` gives
its truncated row count, which the label files match row for row. So this wrapper loads each source's
``coc_labels/<version>/labels.pt`` once, derives the per-row scene targets in the same order, and slices them with
the sample's own ``start`` / stride / terminal padding.

    base = WMDataset(...)
    ds   = CocLabelledDataset(base, version="rule_coc_v11")
    ds[i]["scene_targets"]  # (T, SCENE_TARGET_DIM) int8, zero where there is no usable label
    ds[i]["scene_valid"]    # (T,) bool

The wrapper adds fields only; every key produced by ``WMDataset`` is passed through unchanged.
"""
from __future__ import annotations

import json
import os

import torch
from torch.utils.data import Dataset

# Scene-factor targets derived from the per-row rule label table (labels.pt). Column 0 is the traffic-light
# class (nearest light on the route), columns 1.. are binary presence flags. The model head emits
# SCENE_FACTOR_DIM logits: 4 for the light class followed by one per binary flag.
SCENE_LIGHT_CLASSES = ("none", "red", "yellow", "green")
SCENE_BINARY_NAMES = ("lead", "direct", "pedestrian", "tl_on_route", "on_route")
SCENE_TARGET_DIM = 1 + len(SCENE_BINARY_NAMES)
SCENE_FACTOR_DIM = len(SCENE_LIGHT_CLASSES) + len(SCENE_BINARY_NAMES)


def label_dir_for_data_dir(data_dir: str, version: str) -> str:
    """``<root>/<ds>/data`` -> ``<root>/<ds>/coc_labels/<version>``."""
    return os.path.join(os.path.dirname(os.path.abspath(data_dir)), "coc_labels", version)


def scene_targets_from_labels(payload: dict) -> torch.Tensor:
    """(N, SCENE_TARGET_DIM) int8 scene targets from a labels.pt payload.

    Light class = the nearest of red/yellow/green with a finite distance (0 when none is on the route);
    the binary flags are finite ``lead_m`` / ``lead_direct_m`` / ``pedestrian_m`` and the stored
    ``tl_on_route`` / ``on_route`` booleans.
    """
    dists = torch.stack(
        [payload["red_m"].float(), payload["yellow_m"].float(), payload["green_m"].float()], dim=1
    )
    dists = torch.where(torch.isfinite(dists), dists, torch.full_like(dists, float("inf")))
    nearest = dists.min(dim=1)
    light = torch.where(torch.isfinite(nearest.values), nearest.indices + 1, torch.zeros_like(nearest.indices))
    flags = [
        torch.isfinite(payload["lead_m"].float()),
        torch.isfinite(payload["lead_direct_m"].float()),
        torch.isfinite(payload["pedestrian_m"].float()),
        payload["tl_on_route"].bool(),
        payload["on_route"].bool(),
    ]
    return torch.cat([light.to(torch.int8)[:, None]] + [f.to(torch.int8)[:, None] for f in flags], dim=1)


class CocLabelledDataset(Dataset):
    def __init__(
        self,
        base,
        *,
        version: str = "rule_coc_v11",
        verbose: bool = True,
    ):
        super().__init__()
        self.base = base
        self.version = str(version)
        self.T = int(base.T)
        self.frame_stride = int(base.frame_stride)

        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.label_valid: list[torch.Tensor] = []
        self.scene_targets: list[torch.Tensor] = []

        for task_idx, task in enumerate(base.tasks):
            seg_cum = base.seg_cum_frames[task_idx]
            demo_paths = base.demo_paths[task_idx]
            if len(demo_paths) != len(seg_cum):
                raise RuntimeError(
                    f"task {task}: {len(demo_paths)} segments but {len(seg_cum)} frame counts"
                )
            valid_parts, scene_parts = [], []
            for seg_idx, demo_path in enumerate(demo_paths):
                prev = 0 if seg_idx == 0 else seg_cum[seg_idx - 1]
                n_rows = int(seg_cum[seg_idx]) - int(prev)
                data_dir = os.path.dirname(demo_path)
                directory = label_dir_for_data_dir(data_dir, self.version)
                valid, scene = self._source_arrays(directory)
                if valid.numel() < n_rows:
                    raise RuntimeError(
                        f"{directory}: {valid.numel()} label rows < {n_rows} rows used from {demo_path}"
                    )
                seg_valid = valid[:n_rows].clone()
                seg_scene = scene[:n_rows].clone()
                seg_scene[~seg_valid] = 0
                valid_parts.append(seg_valid)
                scene_parts.append(seg_scene)
            self.label_valid.append(torch.cat(valid_parts))
            self.scene_targets.append(torch.cat(scene_parts))

        if verbose:
            n_rows = sum(int(x.numel()) for x in self.label_valid)
            n_valid = sum(int(x.sum()) for x in self.label_valid)
            print(
                f"[CocLabelledDataset] version={self.version} rows={n_rows} labelled={n_valid} "
                f"({100.0 * n_valid / max(n_rows, 1):.2f}%)"
            )

    # ------------------------------------------------------------------ sources
    def _source_arrays(self, directory: str):
        cached = self._cache.get(directory)
        if cached is not None:
            return cached
        labels_path = os.path.join(directory, "labels.pt")
        if not os.path.isfile(labels_path):
            raise FileNotFoundError(f"scene labels not found: {labels_path}")
        payload = torch.load(labels_path, map_location="cpu", weights_only=True, mmap=True)
        valid = payload["valid"].to(torch.bool).clone()
        scene = scene_targets_from_labels(payload)
        del payload
        manifest = json.load(open(os.path.join(directory, "manifest.json")))
        if manifest.get("version") != self.version:
            raise RuntimeError(f"{directory}: manifest version {manifest.get('version')} != {self.version}")
        self._cache[directory] = (valid, scene)
        return valid, scene

    def scene_class_stats(self) -> dict[str, torch.Tensor]:
        """Prevalence over labelled rows: ``light`` (4,) class fractions and ``binary`` (5,) positive fractions."""
        light = torch.zeros(len(SCENE_LIGHT_CLASSES), dtype=torch.float64)
        binary = torch.zeros(len(SCENE_BINARY_NAMES), dtype=torch.float64)
        n_rows = 0
        for scene, valid in zip(self.scene_targets, self.label_valid):
            rows = scene[valid].long()
            if rows.numel() == 0:
                continue
            light += torch.bincount(rows[:, 0], minlength=len(SCENE_LIGHT_CLASSES)).double()
            binary += rows[:, 1:].sum(dim=0).double()
            n_rows += int(rows.shape[0])
        denom = max(n_rows, 1)
        return {"light": (light / denom).float(), "binary": (binary / denom).float(), "rows": torch.tensor(n_rows)}

    # ------------------------------------------------------------------ samples
    def __getattr__(self, name):
        """Delegate everything else to the wrapped dataset (locality_blocks, source_sample_indices, tasks, ...)."""
        if name in {"base", "_cache"}:      # avoid recursion before __init__ completes
            raise AttributeError(name)
        return getattr(self.__dict__["base"], name)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        out = self.base[int(idx)]
        task_idx, start, real_raw, _ = self.base._lookup(int(idx))
        s, T = self.frame_stride, self.T
        valid = self.label_valid[task_idx][start : start + real_raw]
        scene = self.scene_targets[task_idx][start : start + real_raw]
        raw_pad = T * s - int(valid.shape[0])
        if raw_pad > 0:                                   # terminal padding is never a real transition
            valid = torch.cat([valid, torch.zeros(raw_pad, dtype=torch.bool)])
            scene = torch.cat([scene, torch.zeros(raw_pad, scene.shape[1], dtype=scene.dtype)])
        if s > 1:
            valid = valid[::s]
            scene = scene[::s]
        transition_valid = out.get("transition_valid")
        if transition_valid is not None:
            valid = valid & transition_valid.bool()
        out["scene_targets"] = torch.where(valid[:, None], scene, torch.zeros_like(scene)).contiguous()
        out["scene_valid"] = valid.clone()
        return out
