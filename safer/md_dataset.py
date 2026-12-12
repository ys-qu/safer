"""Training windows over a mixed_quality_md collection (CAT's MetaDrive benchmark) for the chunk world model.

Every transition of every episode is a planning keyframe. A window is ``context_length + horizon`` observations
around keyframe k (context k-15..k, future k+1..k+16 for the defaults) and the transitions between them, in the
layout ``train_chunk_bc._build_batch`` expects:

  context before the episode start   the first observation repeated with zero actions, exactly as the planner
                                     pads its history at run time (``left_padded_context`` below, the same
                                     rule as ``train_online_loop._policy_step_from_frame_uint8``)
  future after the last transition   the terminal observation repeated, transitions masked
                                     (``transition_valid`` False, ``done`` 1), as WMDataset's terminal padding

The terminal observation is a real observation (the collector stores it), so the transition into it keeps
``next_obs_valid`` and its latent target; it has no value label. Value labels are the expert's
``teacher_value``; policy targets are the expert's ``teacher_action``. Actions are in SAFER's order
(throttle/brake, steering), as stored. ``safety_events`` are the risk-head events ``RISK_EVENTS``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .risk_head import MD_EVENTS
except ImportError:  # direct execution through the training scripts
    from risk_head import MD_EVENTS

# columns of the collector's ``events`` (mixed_quality_md/collect.py EVENTS)
COLLECT_EVENTS = ("arrive_dest", "out_of_road", "crash_vehicle", "crash_object", "crash_building", "timeout")
RISK_EVENT_COLUMNS = {"vehicle_contact": "crash_vehicle", "object_contact": "crash_object",
                      "out_of_road": "out_of_road"}
RISK_EVENTS = MD_EVENTS
STATE_DIM = 6        # train_chunk_bc requires a state_vec field; md_vector models do not use it (zeros)


def left_padded_context(latents: Sequence[torch.Tensor], actions: Sequence[torch.Tensor], ctx: int,
                        action_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Planner context from the episode so far, padded like ``_policy_step_from_frame_uint8``.

    latents  per observation (1,1,N,D), oldest first, at most ``ctx`` kept (the caller trims)
    actions  per executed action (action_dim,), oldest first; ``actions[j]`` led from observation j to j+1
    returns  z_ctx (1,ctx,N,D) and ctx_act (1,ctx,action_dim): the first observation repeated before the
             episode start, a zero action at every slot without a preceding executed action
    """
    history = list(latents)[-ctx:]
    n = len(history)
    observed = torch.cat(history, dim=1)
    if n < ctx:
        observed = torch.cat([observed[:, :1].expand(-1, ctx - n, -1, -1), observed], dim=1)
    recent = list(actions)[-(n - 1):] if n > 1 else []
    zeros = [torch.zeros(action_dim, dtype=observed.dtype, device=observed.device) for _ in range(ctx - len(recent))]
    ctx_act = torch.stack([*zeros, *[a.to(observed.dtype).to(observed.device) for a in recent]], dim=0)
    return observed, ctx_act[None]


def episode_window(cols: dict[str, np.ndarray], r0: int, T: int, k: int, ctx: int, H: int) -> dict[str, torch.Tensor]:
    """The window of keyframe k of one episode stored as rows r0..r0+T of ``cols`` (layout in the module doc).

    ``cols`` needs obs, action, reward, done, reward_components and risk_events; teacher_action, teacher_value
    and expert_policy_flag are optional (online episodes have no expert labels) and add their window keys.
    The live part of an online episode uses the same layout with its current observation as row T.
    """
    L = ctx + H
    t_frames = k - (ctx - 1) + np.arange(L)                      # times of the L observations
    t_trans = t_frames[:-1]                                      # transition j leads from frame j to j+1
    frame_rows = r0 + np.clip(t_frames, 0, T)
    valid = (t_trans >= 0) & (t_trans <= T - 1)
    trans_rows = r0 + np.clip(t_trans, 0, max(T - 1, 0))
    vmask = valid.astype(np.float32)
    after_end = t_trans > T - 1
    c = cols
    out = {
        "obs": torch.from_numpy(c["obs"][frame_rows].astype(np.float32)),
        "act": torch.from_numpy(c["action"][trans_rows] * vmask[:, None]),
        "act_mask": torch.from_numpy(np.repeat(vmask[:, None], 2, axis=1)),
        "rew": torch.from_numpy(c["reward"][trans_rows] * vmask),
        "reward_components": torch.from_numpy(c["reward_components"][trans_rows] * vmask[:, None]),
        "safety_events": torch.from_numpy(c["risk_events"][trans_rows] & valid[:, None]),
        "done": torch.from_numpy(np.where(after_end, 1.0, c["done"][trans_rows] * vmask).astype(np.float32)),
        "transition_valid": torch.from_numpy(valid.copy()),
        "next_obs_valid": torch.from_numpy(valid.copy()),
        "state_vec": torch.zeros(L, STATE_DIM),
        "emb_id": torch.zeros((), dtype=torch.long),
    }
    if "teacher_action" in c:
        out["teacher_act"] = torch.from_numpy(c["teacher_action"][trans_rows] * vmask[:, None])
        out["teacher_action_valid"] = torch.from_numpy(valid.copy())
    if "teacher_value" in c:
        value_valid = (t_frames >= 0) & (t_frames <= T - 1)
        out["value"] = torch.from_numpy(c["teacher_value"][r0 + np.clip(t_frames, 0, T)] * value_valid)
        out["value_valid"] = torch.from_numpy(value_valid)
    if "expert_policy_flag" in c:
        out["expert_policy_flag"] = torch.from_numpy(c["expert_policy_flag"][trans_rows] & valid)
    return out


class MdWindowDataset(Dataset):
    """All keyframes of a collection, kept in memory (101-dim vectors: ~0.6 KB per transition)."""

    def __init__(self, collection_dir: str | Path, *, context_length: int = 16, horizon: int = 16,
                 value_labels: str = "teacher", verbose: bool = True):
        """value_labels: "teacher" = the collector's teacher_value (the expert TD3 critic's min(Q1, Q2)); "fqe" =
        <collection>/value_labels/fqe.pt from mixed_quality_md/fqe_values.py (the deterministic expert's value)."""
        self.root = Path(collection_dir)
        self.ctx = int(context_length)
        self.H = int(horizon)
        self.L = self.ctx + self.H
        if value_labels not in ("teacher", "fqe"):
            raise ValueError(f"value_labels must be 'teacher' or 'fqe', got {value_labels!r}")
        self.value_labels = value_labels
        config = json.loads((self.root / "config.json").read_text())
        if tuple(config.get("events", COLLECT_EVENTS)) != COLLECT_EVENTS:
            raise ValueError(f"{self.root}: unexpected event columns {config.get('events')}")
        if tuple(config.get("action_order", ())) != ("throttle_brake", "steering"):
            raise ValueError(f"{self.root}: actions are not stored in SAFER's (throttle_brake, steering) order")
        self.config = config
        shards = sorted((self.root / "data").glob("w*_s*.pt"))
        if not shards:
            raise FileNotFoundError(f"no shards in {self.root / 'data'}")
        fields = ("obs", "action", "teacher_action", "teacher_value", "reward", "done", "reward_components",
                  "events", "transition_valid", "expert_policy_flag", "episode_id", "step")
        parts = {k: [] for k in fields}
        used = []
        for shard in shards:
            payload = torch.load(shard, map_location="cpu", weights_only=True)
            if "obs" not in payload:                   # a shard of failed pairs only
                continue
            for k in fields:
                parts[k].append(payload[k].numpy())
            used.append(shard.name)
        cols = {k: np.concatenate(v) for k, v in parts.items()}
        if value_labels == "fqe":
            label_file = self.root / "value_labels" / "fqe.pt"
            if not label_file.is_file():
                raise FileNotFoundError(f"{label_file} not found: run mixed_quality_md/fqe_values.py first")
            labels = torch.load(label_file, map_location="cpu", weights_only=True)["shards"]
            missing = [name for name in used if name not in labels]
            if missing:
                raise RuntimeError(f"{label_file} has no labels for {len(missing)} shards, e.g. {missing[:3]}")
            fqe = np.concatenate([labels[name].numpy() for name in used]).astype(np.float32)
            if fqe.shape != cols["teacher_value"].shape:
                raise RuntimeError(f"{label_file}: {fqe.shape[0]} labels for {cols['teacher_value'].shape[0]} rows")
            cols["teacher_value"] = fqe
        ev = cols.pop("events")
        cols["risk_events"] = np.stack([ev[:, COLLECT_EVENTS.index(RISK_EVENT_COLUMNS[name])] for name in RISK_EVENTS],
                                       axis=1)
        self.cols = cols
        # episodes are contiguous runs of rows with step 0..T (T transitions + the terminal row)
        starts = np.flatnonzero(cols["step"] == 0)
        ends = np.append(starts[1:], len(cols["step"]))
        T = ends - starts - 1
        eid = cols["episode_id"]
        if not (np.all(eid[starts] == eid[ends - 1]) and np.all(cols["step"][ends - 1] == T)):
            raise RuntimeError(f"{self.root}: episode rows are not contiguous")
        if not np.all(cols["transition_valid"][ends - 1] == 0):
            raise RuntimeError(f"{self.root}: last row of an episode is not the terminal observation")
        self.ep_start, self.ep_T = starts.astype(np.int64), T.astype(np.int64)
        # keyframe table: (episode index, k)
        self.key_ep = np.repeat(np.arange(len(starts)), T)
        self.key_k = np.concatenate([np.arange(t) for t in T]) if len(T) else np.zeros(0, dtype=np.int64)
        if verbose:
            print(f"[MdWindowDataset] {self.root}: {len(shards)} shards, {len(starts)} episodes, "
                  f"{int(T.sum())} transitions = keyframes (context {self.ctx}, horizon {self.H}), value labels {self.value_labels}", flush=True)

    def __len__(self) -> int:
        return int(len(self.key_k))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        e, k = int(self.key_ep[index]), int(self.key_k[index])
        return episode_window(self.cols, int(self.ep_start[e]), int(self.ep_T[e]), k, self.ctx, self.H)
