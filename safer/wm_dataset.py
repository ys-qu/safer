# wm_dataset.py
import os
import glob
import json
import bisect
from collections import OrderedDict
from typing import Dict, Optional, Sequence, Union

import sys

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

try:
    from .ppo_birdview import is_packed_ppo_birdview, unpack_ppo_birdview
except ImportError:
    from ppo_birdview import is_packed_ppo_birdview, unpack_ppo_birdview


def _discounted_values_stride1(
    episode: torch.Tensor,
    reward: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Compute exact per-transition returns without a Python loop per row.

    A segment ends after a terminal transition or before the episode id changes.
    Reversing each segment turns ``V[t] = r[t] + gamma * V[t+1]`` into a
    standard first-order causal filter. The loop below is therefore over
    episodes/terminal segments (thousands), not transitions (millions).
    """
    n = int(reward.numel())
    if n == 0:
        return torch.zeros_like(reward, dtype=torch.float32)

    ep_np = episode.detach().cpu().numpy()
    rew_np = reward.detach().float().cpu().numpy()
    done_np = done.detach().bool().cpu().numpy()
    segment_end = np.empty(n, dtype=np.bool_)
    if n > 1:
        segment_end[:-1] = done_np[:-1] | (ep_np[:-1] != ep_np[1:])
    segment_end[-1] = True
    ends = np.flatnonzero(segment_end)
    values = np.empty(n, dtype=np.float32)

    try:
        from scipy.signal import lfilter
    except ImportError:
        # Keep the dataset usable in minimal environments. Formal training
        # environments include scipy and take the vectorized branch above.
        out = torch.zeros(n, dtype=torch.float32)
        for i in range(n - 1, -1, -1):
            out[i] = float(reward[i])
            if (
                not bool(done[i])
                and i + 1 < n
                and episode[i + 1] == episode[i]
            ):
                out[i] += float(gamma) * out[i + 1]
        return out

    start = 0
    denominator = np.asarray([1.0, -float(gamma)], dtype=np.float64)
    for end in ends:
        stop = int(end) + 1
        reversed_rewards = rew_np[start:stop][::-1].astype(np.float64, copy=False)
        reversed_values = lfilter([1.0], denominator, reversed_rewards)
        values[start:stop] = reversed_values[::-1].astype(np.float32, copy=False)
        start = stop
    return torch.from_numpy(values)


def resolve_frame_shard_paths(frames_root: str, task: str) -> list:
    """
    Find shard .pt files for a task.

    1) Standard: ``<frames_root>/<task>/*shard*.pt`` (frames_root is e.g. .../roach_lb/frames).
    2) Leaf dir: ``<frames_root>/*shard*.pt`` when frames_root is already the task folder
       (e.g. .../frames/safer_roach_carla_semantic_roach_lb with shards next to each other).
    """
    nested = sorted(glob.glob(os.path.join(frames_root, task, "*shard*.pt")))
    if nested:
        return nested
    flat = sorted(glob.glob(os.path.join(frames_root, "*shard*.pt")))
    return flat


class WMDataset(Dataset):
    """
    RGB-native world model dataset.

    Now supports multiple roots for demos/frames:
      data_dir:   str or list[str]
      frames_dir: str or list[str]

    If lists are provided, they are treated as paired roots. If one is length-1
    and the other is longer, the length-1 root is broadcast.

    ``frames_dir`` may be either the parent ``.../frames`` (shards under ``<task>/``) or the
    leaf directory that already contains ``*_shard*.pt`` files (see ``resolve_frame_shard_paths``).
    """
    def __init__(
        self,
        data_dir: Union[str, Sequence[str]],
        frames_dir: Union[str, Sequence[str]],
        seq_len: int,
        img_size: int = 128,
        img_h: Optional[int] = None,
        img_w: Optional[int] = None,
        action_dim: int = 16,
        state_dim: int = 7,
        lang_dim: int = 512,
        shard_size: int = 2048,
        cache_mb: int = 2048,
        verbose: bool = True,
        tasks_json: str = "../tasks.json",
        tasks: Optional[list[str]] = None,
        strict_tasks: bool = True,
        frame_stride: int = 1,
        load_latents: bool = False,
        terminal_padding: bool = True,
        min_valid_transitions: Optional[int] = None,
        terminal_window_stride: int = 0,
        source_groups: Optional[Sequence[int]] = None,
        value_gamma: Optional[float] = None,
        observation_key: str = "frames",
        state_key: str = "state_vec",
        value_source: Optional[str] = None,
        frame_mmap_index: Optional[str] = None,
        keep_packed_observations: bool = False,
        mmap_cache_files: int = 128,
        build_source_sample_indices: bool = True,
    ):
        super().__init__()

        # --- NEW: normalize data_dir / frames_dir to lists, and pair them ---
        if isinstance(data_dir, (str, os.PathLike)):
            data_dirs = [str(data_dir)]
        else:
            data_dirs = [str(x) for x in data_dir]

        if isinstance(frames_dir, (str, os.PathLike)):
            frames_dirs = [str(frames_dir)]
        else:
            frames_dirs = [str(x) for x in frames_dir]

        if len(data_dirs) != len(frames_dirs):
            if len(data_dirs) == 1:
                data_dirs = data_dirs * len(frames_dirs)
            elif len(frames_dirs) == 1:
                frames_dirs = frames_dirs * len(data_dirs)
            else:
                raise ValueError(f"data_dir and frames_dir must have same length (or one must be length-1). "
                                 f"Got {len(data_dirs)} and {len(frames_dirs)}")

        self.data_dirs = data_dirs
        self.frames_dirs = frames_dirs
        self.sources = list(zip(self.data_dirs, self.frames_dirs))
        # --- END NEW ---

        self.T = int(seq_len)
        self.H = int(img_h) if img_h is not None else int(img_size)
        self.W = int(img_w) if img_w is not None else int(img_size)
        self.A = int(action_dim)
        self.S = int(state_dim)
        self.lang_dim = int(lang_dim)
        self.shard_size = int(shard_size)
        self.cache_bytes = int(cache_mb) * 1024 * 1024
        self.verbose = bool(verbose)
        self.tasks_filter = None if tasks is None else set(tasks)
        self.strict_tasks = bool(strict_tasks)
        self.terminal_padding = bool(terminal_padding)
        self.min_valid_transitions = (
            int(min_valid_transitions) if min_valid_transitions is not None else self.T
        )
        if self.min_valid_transitions < 1 or self.min_valid_transitions > self.T:
            raise ValueError(
                f"min_valid_transitions must be in [1, seq_len={self.T}], "
                f"got {self.min_valid_transitions}"
            )
        # > 0: also add terminal-padded windows that start every `stride` ticks before each
        # terminal, so the terminal transition can fall at any offset of a window instead of
        # only at the last transition of a full window (full windows never cross a terminal).
        self.terminal_window_stride = max(0, int(terminal_window_stride))
        if source_groups is None:
            self.source_groups = [0] * len(self.sources)
        else:
            self.source_groups = [int(x) for x in source_groups]
            if len(self.source_groups) != len(self.sources):
                raise ValueError(
                    f"source_groups must match paired data/frame roots: "
                    f"{len(self.source_groups)} != {len(self.sources)}"
                )

        # Temporal subsampling at load time.
        # A sample of T transitions needs T+1 strided observations, which
        # corresponds to `T * frame_stride + 1` contiguous raw ticks starting
        # at `start`. Strided observations are at raw indices
        # [start, start+s, ..., start+T*s]; strided transitions (act/rew/done)
        # are at raw indices [start, start+s, ..., start+(T-1)*s].
        self.frame_stride = max(1, int(frame_stride))
        self.load_latents = bool(load_latents)
        self.observation_key = str(observation_key)
        self.state_key = str(state_key)
        self.keep_packed_observations = bool(keep_packed_observations)
        self.mmap_cache_files = max(1, int(mmap_cache_files))
        self.build_source_sample_indices = bool(build_source_sample_indices)
        self._frame_mmap_entries: Optional[dict[str, dict]] = None
        if frame_mmap_index:
            index_path = os.path.abspath(os.path.expanduser(frame_mmap_index))
            with open(index_path, "r") as handle:
                mmap_payload = json.load(handle)
            if mmap_payload.get("dtype") != "uint8":
                raise ValueError(f"unsupported frame mmap dtype in {index_path}")
            if tuple(mmap_payload.get("packed_shape", ())) != (3, 192, 192):
                raise ValueError(
                    f"frame mmap index {index_path} does not describe packed "
                    "ROACH PPO observations"
                )
            if self.load_latents or self.observation_key != "ppo_birdview":
                raise ValueError(
                    "frame_mmap_index is only supported for raw ppo_birdview data"
                )
            if not self.keep_packed_observations:
                raise ValueError(
                    "frame_mmap_index requires keep_packed_observations=True so "
                    "the complete shard is not expanded on CPU"
                )
            self._frame_mmap_entries = mmap_payload["entries"]
        if self.load_latents and self.observation_key != "frames":
            raise ValueError(
                "load_latents cannot be combined with a custom observation_key"
            )
        if value_source is None:
            value_source = "return" if value_gamma is not None else "none"
        self.value_source = str(value_source)
        if self.value_source not in {"none", "return", "teacher"}:
            raise ValueError(
                "value_source must be one of none, return, teacher; got "
                f"{self.value_source!r}"
            )
        if self.value_source == "return" and value_gamma is None:
            raise ValueError("value_source=return requires value_gamma")
        self.value_gamma = None if value_gamma is None else float(value_gamma)
        if self.value_gamma is not None and not (0.0 <= self.value_gamma <= 1.0):
            raise ValueError(f"value_gamma must be in [0, 1], got {self.value_gamma}")
        # Raw-tick window length needed for a single sample: T*s + 1.
        self._raw_window = self.T * self.frame_stride + 1

        # --- Task metadata (action_dim + text_embedding) ---
        self.task_meta: Optional[dict] = None
        if tasks_json and os.path.exists(tasks_json):
            try:
                with open(tasks_json, "r") as f:
                    self.task_meta = json.load(f)
            except Exception as e:
                if self.verbose:
                    print(f"[WMDataset] Warning: failed to load tasks_json={tasks_json}: {e}")
                self.task_meta = None
        elif tasks_json and self.verbose:
            print(f"[WMDataset] Warning: tasks_json not found at {tasks_json} (continuing with zeros lang_emb + default action masks).")

        self._zero_lang = torch.zeros(self.lang_dim, dtype=torch.float32)

        # LRU cache for shards: key=(task_idx, seg_idx, shard_idx) -> frames tensor
        self._cache = OrderedDict()
        self._cache_nbytes = 0
        # Memory maps consume virtual address space, not their full file size in
        # RAM. Bound them by file count and let the OS page cache own residency.
        self._mmap_cache = OrderedDict()

        if self.verbose:
            print("[WMDataset] Discovering tasks and loading metadata...", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()

        # --- NEW: Discover tasks from ALL data_dirs/*.pt (dedup, preserve first-seen order) ---
        found_tasks = []
        seen = set()
        for dd in self.data_dirs:
            demo_paths = sorted(glob.glob(os.path.join(dd, "*.pt")))
            for p in demo_paths:
                t = os.path.splitext(os.path.basename(p))[0]
                if t not in seen:
                    seen.add(t)
                    found_tasks.append(t)
        # --- END NEW ---

        if self.tasks_filter is not None:
            requested = [t for t in tasks if t in self.tasks_filter] if tasks is not None else []
            if len(requested) == 0:
                requested = [t for t in found_tasks if t in self.tasks_filter]
            # Only use requested tasks that actually exist in data_dir (e.g. CARLA-only training)
            tasks = [t for t in requested if t in set(found_tasks)]

            if self.verbose:
                missing = [t for t in self.tasks_filter if t not in set(found_tasks)]
                print(f"[WMDataset] Task filter: using {len(tasks)} task(s) from data ({len(missing)} requested but not found)")
                if missing:
                    msg = f"[WMDataset] WARNING: {len(missing)} requested tasks not found in data_dir(s) (e.g. {missing[:5]})"
                    if self.strict_tasks:
                        raise FileNotFoundError(msg)
                    else:
                        print(msg)
        else:
            tasks = found_tasks

        # Stored per-task
        self.tasks = []
        self.demo_paths = []     # kept for compatibility/debug; now stores list of per-task demo paths (joined)
        self.shard_lists = []    # NOW: per task -> list[segments], each segment is list[shard_paths]
        self.seg_shard_cumsum = []  # per task -> list[seg_shard_cum], seg_shard_cum = [0,n0,n0+n1,...] per segment
        self.seg_cum_frames = [] # per task -> cumulative frame counts across segments (for indexing)

        self.ep = []
        self.act = []
        self.teacher_act = []
        self.teacher_action_valid = []
        self.rew = []
        self.reward_factors = []
        self.terminal_reward = []
        self.terminal_reward_valid = []
        self.safety_events = []
        self.reward_factor_valid = []
        self.done = []
        self.expert_policy_flag = []
        self.svec = []
        self.value = []
        self.value_valid = []
        self.valid_starts = []
        self.valid_real_transitions = []
        self.valid_source_groups = []
        self.source_sample_indices: Dict[int, list[int]] = {}
        self._cum_counts = []

        # Precomputed per-task metadata used by __getitem__
        self._emb_ids = []
        self._act_dims = []
        self._act_mask_1d = []
        self._lang_embs = []

        total = 0
        for task in tasks:
            # --- NEW: gather segments for this task from each (data_dir, frames_dir) source ---
            seg_eps = []
            seg_acts = []
            seg_teacher_acts = []
            seg_teacher_action_valid = []
            seg_rews = []
            seg_reward_factors = []
            seg_terminal_rewards = []
            seg_terminal_reward_valid = []
            seg_safety_events = []
            seg_reward_factor_valid = []
            seg_dones = []
            seg_expert_flags = []
            seg_svecs = []
            seg_values = []
            seg_value_valid = []
            seg_shards = []
            seg_shard_cumsum = []
            seg_num_frames = []
            seg_demo_paths = []
            seg_source_groups = []

            ep_offset = 0  # ensures episode ids are unique across segments

            for source_i, (dd, fd) in enumerate(self.sources):
                dp = os.path.join(dd, f"{task}.pt")
                shards = resolve_frame_shard_paths(fd, task)
                if not os.path.exists(dp) or len(shards) == 0:
                    continue

                # Load demo tensors
                try:
                    td = torch.load(
                        dp,
                        map_location="cpu",
                        weights_only=False,
                        mmap=(self._frame_mmap_entries is not None),
                    )
                except Exception as e:
                    if self.verbose:
                        print(f"[WMDataset] Skipping task={task} source=({dd},{fd}): torch.load demo failed: {e}")
                    continue

                try:
                    ep = td["episode"].to(torch.int64).cpu()
                    act = td["action"].cpu()
                    teacher_act = td.get("teacher_action", None)
                    stored_teacher_action_valid = td.get(
                        "teacher_action_valid", None
                    )
                    rew = td["reward"].cpu()
                    reward_factors = td.get("reward_factors", None)
                    reward_components = td.get("reward_components", None)
                    stored_terminal_reward = td.get("terminal_reward", None)
                    safety_events = td.get("safety_events", None)
                    reward_factor_valid = td.get("reward_factor_valid", None)
                    done = td.get("done", None)
                    expert_policy_flag = td.get("expert_policy_flag", None)
                    svec = td.get(self.state_key, None)
                    teacher_value = td.get("teacher_value", None)
                    teacher_value_valid = td.get("teacher_value_valid", None)
                except Exception as e:
                    if self.verbose:
                        print(f"[WMDataset] Skipping task={task} source=({dd},{fd}): missing keys in demo: {e}")
                    continue

                if rew.ndim == 2 and rew.shape[-1] == 1:
                    rew = rew.squeeze(-1)
                rew = rew.to(torch.float32)
                if reward_factors is None:
                    reward_factors = torch.zeros(rew.shape[0], 4, dtype=torch.float32)
                    reward_factor_valid = torch.zeros(rew.shape[0], dtype=torch.bool)
                else:
                    reward_factors = reward_factors.to(torch.float32).cpu().reshape(-1, 4)
                if stored_terminal_reward is not None:
                    terminal_reward = (
                        stored_terminal_reward.to(torch.float32).cpu().view(-1)
                    )
                    terminal_reward_valid = torch.isfinite(terminal_reward)
                    terminal_reward = torch.nan_to_num(
                        terminal_reward, nan=0.0, posinf=0.0, neginf=0.0
                    )
                elif reward_components is None:
                    terminal_reward = torch.zeros(rew.shape[0], dtype=torch.float32)
                    terminal_reward_valid = torch.zeros(rew.shape[0], dtype=torch.bool)
                else:
                    reward_components = (
                        reward_components.to(torch.float32).cpu().reshape(-1, 5)
                    )
                    terminal_reward = reward_components[:, 3].contiguous()
                    terminal_reward_valid = torch.isfinite(terminal_reward)
                    terminal_reward = torch.nan_to_num(
                        terminal_reward, nan=0.0, posinf=0.0, neginf=0.0
                    )
                if safety_events is None:
                    safety_events = torch.zeros(rew.shape[0], 3, dtype=torch.bool)
                else:
                    safety_events = safety_events.to(torch.bool).cpu().reshape(-1, 3)
                if reward_factor_valid is None:
                    reward_factor_valid = torch.ones(rew.shape[0], dtype=torch.bool)
                else:
                    reward_factor_valid = reward_factor_valid.to(torch.bool).cpu().view(-1)

                if done is None:
                    # Backward-compatible fallback for older demo.pt files that only
                    # stored episode ids. This recovers all interior episode ends.
                    done = torch.zeros_like(ep, dtype=torch.bool)
                    if ep.numel() > 1:
                        done[:-1] = ep[:-1] != ep[1:]
                else:
                    done = done.to(torch.bool).cpu().view(-1)

                if expert_policy_flag is None:
                    # Existing demonstration datasets are expert-only.
                    expert_policy_flag = torch.ones_like(ep, dtype=torch.bool)
                else:
                    expert_policy_flag = expert_policy_flag.to(torch.bool).cpu().view(-1)

                if svec is None:
                    svec = torch.zeros(ep.shape[0], self.S, dtype=torch.float32)
                else:
                    svec = svec.to(torch.float32).cpu()
                    if svec.ndim == 1:
                        svec = svec.unsqueeze(-1)
                    if svec.ndim != 2:
                        if self.verbose:
                            print(
                                f"[WMDataset] Skipping task={task} source=({dd},{fd}): "
                                f"state_vec must be 2D, got {tuple(svec.shape)}."
                            )
                        continue
                    if svec.shape[1] > self.S:
                        # Legacy CARLA shards have a seventh traffic-light
                        # scalar. The current state branch intentionally uses
                        # only the first six continuous ego-state features.
                        svec = svec[:, : self.S].contiguous()
                    elif svec.shape[1] < self.S:
                        svec = torch.cat(
                            [
                                svec,
                                torch.zeros(
                                    svec.shape[0], self.S - svec.shape[1],
                                    dtype=svec.dtype,
                                ),
                            ],
                            dim=1,
                        )

                if self.value_source == "teacher":
                    if teacher_value is None or teacher_value_valid is None:
                        if self.verbose:
                            print(
                                f"[WMDataset] Skipping task={task} source=({dd},{fd}): "
                                "teacher value labels are required."
                            )
                        continue
                    teacher_value = teacher_value.to(torch.float32).cpu().view(-1)
                    teacher_value_valid = (
                        teacher_value_valid.to(torch.bool).cpu().view(-1)
                        & torch.isfinite(teacher_value)
                    )
                    teacher_value = torch.nan_to_num(
                        teacher_value, nan=0.0, posinf=0.0, neginf=0.0
                    )
                else:
                    teacher_value = torch.zeros(rew.shape[0], dtype=torch.float32)
                    teacher_value_valid = torch.zeros(rew.shape[0], dtype=torch.bool)

                if act.ndim == 1:
                    act = act.unsqueeze(-1)
                act = act.to(torch.float32)
                if teacher_act is None:
                    # Expert-only legacy datasets did not store a separate
                    # teacher action. Their executed action is the target.
                    teacher_act = act.clone()
                else:
                    teacher_act = teacher_act.to(torch.float32).cpu()
                    if teacher_act.ndim == 1:
                        teacher_act = teacher_act.unsqueeze(-1)
                if stored_teacher_action_valid is None:
                    teacher_action_valid = torch.isfinite(teacher_act).all(dim=-1)
                else:
                    teacher_action_valid = (
                        stored_teacher_action_valid.to(torch.bool).cpu().view(-1)
                        & torch.isfinite(teacher_act).all(dim=-1)
                    )

                N = int(rew.shape[0])
                if (
                    act.shape[0] != N
                    or teacher_act.shape[0] != N
                    or teacher_action_valid.shape[0] != N
                    or ep.shape[0] != N
                    or done.shape[0] != N
                    or expert_policy_flag.shape[0] != N
                    or reward_factors.shape[0] != N
                    or terminal_reward.shape[0] != N
                    or terminal_reward_valid.shape[0] != N
                    or safety_events.shape[0] != N
                    or reward_factor_valid.shape[0] != N
                    or teacher_value.shape[0] != N
                    or teacher_value_valid.shape[0] != N
                ):
                    if self.verbose:
                        print(
                            f"[WMDataset] Skipping task={task} source=({dd},{fd}): "
                            "length mismatch in trajectory metadata."
                        )
                    continue

                # Determine frames available: variable shards (shard_size==0) or fixed
                shard_frame_counts = []
                if self.shard_size <= 0:
                    if self._frame_mmap_entries is not None:
                        missing = []
                        for sp in shards:
                            entry = self._frame_mmap_entries.get(
                                os.path.abspath(os.path.expanduser(sp))
                            )
                            if entry is None:
                                missing.append(sp)
                            else:
                                shard_frame_counts.append(int(entry["num_frames"]))
                        if missing:
                            raise RuntimeError(
                                f"frame mmap index is missing {len(missing)} shards; "
                                f"first={missing[0]}. Rebuild the index."
                            )
                    elif self.verbose:
                        print(f"[WMDataset] Loading {len(shards)} shards for task {task}...", flush=True)
                        sys.stderr.flush()
                    if self._frame_mmap_entries is None:
                        for sp in tqdm(
                            shards,
                            desc=f"Loading {task}",
                            unit="shard",
                            disable=not self.verbose,
                            file=sys.stderr,
                            mininterval=1.0,
                        ):
                            try:
                                sh = torch.load(sp, map_location="cpu", weights_only=False)
                                arr = (
                                    sh.get("latents", sh.get("z", None))
                                    if self.load_latents
                                    else sh.get(self.observation_key, None)
                                )
                                if arr is None:
                                    key = (
                                        "'latents'/'z'"
                                        if self.load_latents
                                        else repr(self.observation_key)
                                    )
                                    raise KeyError(f"missing {key}")
                                shard_frame_counts.append(int(arr.shape[0]))
                            except Exception as e:
                                if self.verbose:
                                    print(f"[WMDataset] Skipping task={task} source=({dd},{fd}): load shard failed: {e}")
                                break
                    if len(shard_frame_counts) != len(shards):
                        continue
                    N_frames_avail = sum(shard_frame_counts)
                    seg_shard_cum = [0]
                    for n in shard_frame_counts:
                        seg_shard_cum.append(seg_shard_cum[-1] + n)
                else:
                    try:
                        last = torch.load(shards[-1], map_location="cpu", weights_only=False)
                        arr = (
                            last.get("latents", last.get("z", None))
                            if self.load_latents
                            else last.get(self.observation_key, None)
                        )
                        if arr is None:
                            key = (
                                "'latents'/'z'"
                                if self.load_latents
                                else repr(self.observation_key)
                            )
                            raise KeyError(f"missing {key}")
                        last_len = int(arr.shape[0])
                    except Exception as e:
                        if self.verbose:
                            print(f"[WMDataset] Skipping task={task} source=({dd},{fd}): torch.load last shard failed: {e}")
                        continue
                    N_frames_avail = (len(shards) - 1) * self.shard_size + last_len
                    seg_shard_cum = [i * self.shard_size for i in range(len(shards))]
                    seg_shard_cum.append((len(shards) - 1) * self.shard_size + last_len)
                N_eff = min(N, N_frames_avail)
                min_frames_required = (
                    self.min_valid_transitions * self.frame_stride + 1
                    if self.terminal_padding else self._raw_window
                )
                if N_eff < min_frames_required:
                    if self.verbose:
                        print(
                            f"[WMDataset] Skipping task={task} source=({dd},{fd}): "
                            f"not enough frames (N_eff={N_eff}, need={min_frames_required})."
                        )
                    continue

                ep = ep[:N_eff]
                act = act[:N_eff]
                teacher_act = teacher_act[:N_eff]
                teacher_action_valid = teacher_action_valid[:N_eff]
                rew = rew[:N_eff]
                reward_factors = reward_factors[:N_eff]
                terminal_reward = terminal_reward[:N_eff]
                terminal_reward_valid = terminal_reward_valid[:N_eff]
                safety_events = safety_events[:N_eff]
                reward_factor_valid = reward_factor_valid[:N_eff]
                done = done[:N_eff]
                expert_policy_flag = expert_policy_flag[:N_eff]
                svec = svec[:N_eff] if svec.shape[0] >= N_eff else torch.cat([svec, torch.zeros(N_eff - svec.shape[0], self.S)], dim=0)
                teacher_value = teacher_value[:N_eff]
                teacher_value_valid = teacher_value_valid[:N_eff]

                # Make episode IDs unique across segments to prevent windows crossing boundaries
                if ep.numel() > 0:
                    seg_max = int(ep.max().item())
                else:
                    seg_max = 0
                ep = ep + ep_offset
                ep_offset += seg_max + 1

                seg_eps.append(ep)
                seg_acts.append(act)
                seg_teacher_acts.append(teacher_act)
                seg_teacher_action_valid.append(teacher_action_valid)
                seg_rews.append(rew)
                seg_reward_factors.append(reward_factors)
                seg_terminal_rewards.append(terminal_reward)
                seg_terminal_reward_valid.append(terminal_reward_valid)
                seg_safety_events.append(safety_events)
                seg_reward_factor_valid.append(reward_factor_valid)
                seg_dones.append(done)
                seg_expert_flags.append(expert_policy_flag)
                seg_svecs.append(svec)
                seg_values.append(teacher_value)
                seg_value_valid.append(teacher_value_valid)
                seg_shards.append(shards)
                seg_shard_cumsum.append(seg_shard_cum)
                seg_num_frames.append(int(N_eff))
                seg_demo_paths.append(dp)
                seg_source_groups.append(int(self.source_groups[source_i]))

            if len(seg_eps) == 0:
                if self.verbose:
                    print(f"[WMDataset] Skipping task={task}: missing demo+shards across all sources.")
                continue

            # Concatenate segments for this task
            ep = torch.cat(seg_eps, dim=0)
            act = torch.cat(seg_acts, dim=0)
            teacher_act = torch.cat(seg_teacher_acts, dim=0)
            teacher_action_valid = torch.cat(seg_teacher_action_valid, dim=0)
            rew = torch.cat(seg_rews, dim=0)
            reward_factors = torch.cat(seg_reward_factors, dim=0)
            terminal_reward = torch.cat(seg_terminal_rewards, dim=0)
            terminal_reward_valid = torch.cat(seg_terminal_reward_valid, dim=0)
            safety_events = torch.cat(seg_safety_events, dim=0)
            reward_factor_valid = torch.cat(seg_reward_factor_valid, dim=0)
            done = torch.cat(seg_dones, dim=0)
            expert_policy_flag = torch.cat(seg_expert_flags, dim=0)
            svec = torch.cat(seg_svecs, dim=0)
            teacher_value = torch.cat(seg_values, dim=0)
            teacher_value_valid = torch.cat(seg_value_valid, dim=0)

            N_eff = int(rew.shape[0])
            value = None
            value_valid = None
            if self.value_source == "teacher":
                value = teacher_value
                value_valid = teacher_value_valid
            elif self.value_source == "return":
                if self.verbose:
                    print(
                        f"[WMDataset] Computing full-episode value targets for "
                        f"{N_eff:,} transitions (stride={self.frame_stride})...",
                        flush=True,
                    )
                # Behavior return at every raw observation index under the
                # dataset's action-repeat convention:
                #   V[i] = sum(rew[i:i+s]) + gamma * V[i+s].
                # Episode boundaries and done transitions stop the bootstrap.
                s = self.frame_stride
                gamma = self.value_gamma
                if s == 1:
                    value = _discounted_values_stride1(ep, rew, done, gamma)
                else:
                    value = torch.zeros(N_eff, dtype=torch.float32)
                    for i in range(N_eff - 1, -1, -1):
                        episode_i = ep[i]
                        reward_sum = 0.0
                        continues = True
                        for j in range(i, min(i + s, N_eff)):
                            if ep[j] != episode_i:
                                continues = False
                                break
                            reward_sum += float(rew[j])
                            if bool(done[j]):
                                continues = False
                                break
                        target = reward_sum
                        next_i = i + s
                        if continues and next_i < N_eff and ep[next_i] == episode_i:
                            target += gamma * float(value[next_i])
                        value[i] = target
                if self.verbose:
                    print("[WMDataset] Full-episode value targets ready.", flush=True)
                value_valid = torch.ones(N_eff, dtype=torch.bool)
            # --- END NEW segment gathering/concat ---

            # Valid starts with stride: a sample consumes raw ticks
            # [start, start + T*s]. We need the last tick inside the segment,
            # so start <= N_eff - 1 - T*s, i.e., start_count = N_eff - T*s.
            raw_transitions = self.T * self.frame_stride  # raw ticks spanned by T strided transitions
            start_count = N_eff - raw_transitions  # i in [0, start_count-1]
            act_nan = torch.isnan(act).any(dim=-1)
            rew_nan = torch.isnan(rew)
            step_ok = ~(act_nan | rew_nan)  # length N_eff
            step_ok2 = step_ok[:-1]         # length N_eff-1

            if start_count > 0:
                # Episode ids are contiguous, so checking both endpoints is sufficient.
                ep_ok = ep[:start_count] == ep[raw_transitions:raw_transitions + start_count]
                cs = torch.cumsum(step_ok2.to(torch.int32), dim=0)
                end = torch.arange(start_count) + (raw_transitions - 1)
                prev = torch.arange(start_count) - 1
                prev_cs = torch.zeros(start_count, dtype=cs.dtype)
                m = prev >= 0
                prev_cs[m] = cs[prev[m]]
                window_sum = cs[end] - prev_cs
                valid_idx = (ep_ok & (window_sum == raw_transitions)).nonzero(as_tuple=False).flatten()
            else:
                valid_idx = torch.zeros(0, dtype=torch.long)
            valid_real = torch.full_like(valid_idx, raw_transitions)

            # One padded sample per short terminal episode. The stored datasets
            # contain the pre-action observation at each transition but no
            # separate post-terminal observation. __getitem__ therefore repeats
            # the final frame only as a masked placeholder after done.
            if self.terminal_padding:
                min_raw = self.min_valid_transitions * self.frame_stride
                changes = (ep[1:] != ep[:-1]).nonzero(as_tuple=False).flatten() + 1
                bounds = torch.cat([
                    torch.tensor([0], dtype=torch.long),
                    changes,
                    torch.tensor([N_eff], dtype=torch.long),
                ])
                padded_starts = []
                padded_lengths = []
                for bound_i in range(bounds.numel() - 1):
                    ep_start = int(bounds[bound_i].item())
                    ep_end = int(bounds[bound_i + 1].item())
                    terminals = done[ep_start:ep_end].nonzero(as_tuple=False).flatten()
                    if terminals.numel() == 0:
                        continue
                    terminal = ep_start + int(terminals[0].item())
                    real_raw = terminal - ep_start + 1
                    added_starts = set()
                    if min_raw <= real_raw < raw_transitions and bool(
                        step_ok[ep_start:terminal + 1].all()
                    ):
                        padded_starts.append(ep_start)
                        padded_lengths.append(real_raw)
                        added_starts.add(ep_start)
                    if self.terminal_window_stride > 0:
                        # Windows [s, terminal] with min_raw..raw_transitions-1 real
                        # transitions, ascending start so consecutive ones share frames.
                        first = max(ep_start, terminal - raw_transitions + 2)
                        last = terminal - min_raw + 1
                        for s_start in range(first, last + 1, self.terminal_window_stride):
                            if s_start in added_starts:
                                continue
                            if not bool(step_ok[s_start:terminal + 1].all()):
                                continue
                            padded_starts.append(s_start)
                            padded_lengths.append(terminal - s_start + 1)
                if padded_starts:
                    valid_idx = torch.cat([valid_idx, torch.tensor(padded_starts, dtype=torch.long)])
                    valid_real = torch.cat([valid_real, torch.tensor(padded_lengths, dtype=torch.long)])

            if valid_idx.numel() == 0:
                if self.verbose:
                    print(f"[WMDataset] Skipping task={task}: no valid windows after filtering.")
                continue

            frame_source_group = torch.empty(N_eff, dtype=torch.long)
            seg_lo = 0
            for seg_n, source_group in zip(seg_num_frames, seg_source_groups):
                frame_source_group[seg_lo:seg_lo + seg_n] = int(source_group)
                seg_lo += seg_n
            valid_groups = frame_source_group[valid_idx]

            # --- per-task action_dim + mask from tasks.json ---
            act_dim = self.A
            if self.task_meta is not None and task in self.task_meta:
                md = self.task_meta[task]
                if "action_dim" in md:
                    try:
                        act_dim = int(md["action_dim"])
                    except Exception:
                        act_dim = self.A
            act_dim = max(0, min(act_dim, self.A))

            act_mask_1d = torch.zeros(self.A, dtype=torch.float32)
            if act_dim > 0:
                act_mask_1d[:act_dim] = 1.0

            # --- per-task language embedding from tasks.json ---
            lang = self._zero_lang
            if self.task_meta is not None and task in self.task_meta and "text_embedding" in self.task_meta[task]:
                te = self.task_meta[task]["text_embedding"]
                l = torch.tensor(te, dtype=torch.float32)
                if l.numel() != self.lang_dim:
                    raise RuntimeError(f"text_embedding dim mismatch for task {task}: {tuple(l.shape)} vs {self.lang_dim}")
                lang = l

            # Store
            self.tasks.append(task)

            # keep a debug string of demo paths used
            self.demo_paths.append(seg_demo_paths)

            # NEW: per-task segments of shard lists + per-segment shard cumsum + cumulative frame counts
            self.shard_lists.append(seg_shards)
            self.seg_shard_cumsum.append(seg_shard_cumsum)
            cum = []
            s = 0
            for nf in seg_num_frames:
                s += int(nf)
                cum.append(s)
            self.seg_cum_frames.append(cum)

            self.ep.append(ep)
            self.act.append(act)
            self.teacher_act.append(teacher_act)
            self.teacher_action_valid.append(teacher_action_valid)
            self.rew.append(rew)
            self.reward_factors.append(reward_factors)
            self.terminal_reward.append(terminal_reward)
            self.terminal_reward_valid.append(terminal_reward_valid)
            self.safety_events.append(safety_events)
            self.reward_factor_valid.append(reward_factor_valid)
            self.done.append(done)
            self.expert_policy_flag.append(expert_policy_flag)
            self.svec.append(svec)
            self.value.append(value)
            self.value_valid.append(value_valid)
            self.valid_starts.append(valid_idx)
            self.valid_real_transitions.append(valid_real)
            self.valid_source_groups.append(valid_groups)

            # precomputed metadata per task index
            task_idx = len(self.tasks) - 1
            self._emb_ids.append(torch.tensor(task_idx, dtype=torch.long))
            self._act_dims.append(act_dim)
            self._act_mask_1d.append(act_mask_1d)
            self._lang_embs.append(lang)

            if self.build_source_sample_indices:
                task_global_start = total
                for source_group in valid_groups.unique().tolist():
                    local = (
                        valid_groups == int(source_group)
                    ).nonzero(as_tuple=False).flatten().tolist()
                    self.source_sample_indices.setdefault(
                        int(source_group), []
                    ).extend(task_global_start + int(i) for i in local)
            total += int(valid_idx.numel())
            self._cum_counts.append(total)

            if self.verbose:
                print(f"[WMDataset] task={task} segments={len(seg_shards)} N_eff={N_eff} "
                      f"valid={valid_idx.numel()} padded={(valid_real < raw_transitions).sum().item()} "
                      f"act_dim={act_dim} lang={'yes' if lang is not self._zero_lang else 'no'}")

        self.num_tasks = len(self.tasks)
        assert self.num_tasks > 0, "No tasks found with both demo .pt and frame shards."
        if self.verbose:
            print(f"[WMDataset] Total valid sequences: {self._cum_counts[-1]} across {self.num_tasks} tasks.")

    def __len__(self):
        return self._cum_counts[-1]

    def locality_blocks(self, max_windows: int = 512) -> list[tuple[int, int]]:
        """Return contiguous dataset-index blocks without crossing trajectories."""
        max_windows = max(1, int(max_windows))
        blocks: list[tuple[int, int]] = []
        task_base = 0
        for starts, real, groups in zip(
            self.valid_starts,
            self.valid_real_transitions,
            self.valid_source_groups,
        ):
            full = real == self.T * self.frame_stride
            # Terminal-padded windows that end at the same terminal (terminal_window_stride)
            # share frames the same way consecutive full windows do; keep them in one run.
            last_tick = starts + real - 1
            same_kind = (full[1:] & full[:-1]) | (
                ~full[1:] & ~full[:-1] & (last_tick[1:] == last_tick[:-1])
            )
            contiguous = (
                same_kind
                & (starts[1:] == starts[:-1] + 1)
                & (groups[1:] == groups[:-1])
            )
            run_start_mask = torch.ones_like(full)
            run_end_mask = torch.ones_like(full)
            if full.numel() > 1:
                run_start_mask[1:] &= ~contiguous
                run_end_mask[:-1] &= ~contiguous
            run_starts = run_start_mask.nonzero(as_tuple=False).flatten().tolist()
            run_ends = run_end_mask.nonzero(as_tuple=False).flatten().tolist()
            if len(run_starts) != len(run_ends):
                raise RuntimeError("mismatched locality run boundaries")
            for run_start, run_end in zip(run_starts, run_ends):
                run_count = int(run_end) - int(run_start) + 1
                for consumed in range(0, run_count, max_windows):
                    count = min(max_windows, run_count - consumed)
                    blocks.append((task_base + int(run_start) + consumed, count))
            task_base += int(starts.numel())
        if sum(count for _, count in blocks) != len(self):
            raise RuntimeError("locality block construction did not cover the dataset")
        return blocks

    def _lookup(self, idx: int):
        lo, hi = 0, len(self._cum_counts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if idx < self._cum_counts[mid]:
                hi = mid
            else:
                lo = mid + 1
        task_idx = lo
        prev = 0 if task_idx == 0 else self._cum_counts[task_idx - 1]
        local = idx - prev
        start = int(self.valid_starts[task_idx][local].item())
        real_transitions = int(self.valid_real_transitions[task_idx][local].item())
        source_group = int(self.valid_source_groups[task_idx][local].item())
        return task_idx, start, real_transitions, source_group

    def _cache_get(self, key):
        if key in self._cache:
            v = self._cache.pop(key)
            self._cache[key] = v
            return v
        return None

    def _cache_put(self, key, tensor):
        nbytes = tensor.nbytes
        while self._cache_nbytes + nbytes > self.cache_bytes and len(self._cache) > 0:
            _, v = self._cache.popitem(last=False)
            self._cache_nbytes -= v.nbytes
        self._cache[key] = tensor
        self._cache_nbytes += nbytes

    def _mmap_cache_get(self, key):
        if key in self._mmap_cache:
            value = self._mmap_cache.pop(key)
            self._mmap_cache[key] = value
            return value
        return None

    def _mmap_cache_put(self, key, tensor):
        while len(self._mmap_cache) >= self.mmap_cache_files:
            self._mmap_cache.popitem(last=False)
        self._mmap_cache[key] = tensor

    # --- CHANGED: add seg_idx to shard cache/load ---
    def _load_shard_frames(self, task_idx: int, seg_idx: int, shard_idx: int) -> torch.Tensor:
        key = (task_idx, seg_idx, shard_idx)
        if self._frame_mmap_entries is not None:
            cached = self._mmap_cache_get(key)
            if cached is not None:
                return cached
            path = os.path.abspath(
                os.path.expanduser(self.shard_lists[task_idx][seg_idx][shard_idx])
            )
            entry = self._frame_mmap_entries.get(path)
            if entry is None:
                raise RuntimeError(
                    f"frame mmap index has no entry for {path}; rebuild the index"
                )
            expected_bytes = int(entry["num_frames"]) * 3 * 192 * 192
            if int(entry["storage_bytes"]) != expected_bytes:
                raise RuntimeError(f"invalid packed PPO storage size in index for {path}")
            mapped = np.memmap(
                path,
                mode="c",
                dtype=np.uint8,
                offset=int(entry["offset"]),
                shape=(int(entry["num_frames"]), 3, 192, 192),
            )
            frames = torch.from_numpy(mapped)
            self._mmap_cache_put(key, frames)
            return frames

        cached = self._cache_get(key)
        if cached is not None:
            return cached

        path = self.shard_lists[task_idx][seg_idx][shard_idx]
        td = torch.load(path, map_location="cpu", weights_only=False)
        if self.load_latents:
            frames = td.get("latents", td.get("z", None))
            if frames is None:
                raise KeyError(f"Latent shard {path} must contain key 'latents' or 'z'")
            if frames.ndim != 3:
                raise RuntimeError(f"Latent shard {path} has shape {tuple(frames.shape)}, expected (N,S,D)")
            self._cache_put(key, frames.contiguous())
            return frames

        if self.observation_key not in td:
            raise KeyError(
                f"Observation shard {path} must contain key "
                f"{self.observation_key!r}"
            )
        frames = td[self.observation_key]

        if (
            self.observation_key == "ppo_birdview"
            and is_packed_ppo_birdview(frames)
            and not self.keep_packed_observations
        ):
            frames = unpack_ppo_birdview(frames)

        # Normalize to (N,C,H,W): permute if stored as (N,H,W,C) (last dim small = channels)
        if frames.ndim == 4 and frames.shape[-1] <= 32 and frames.shape[1] > 32:
            frames = frames.permute(0, 3, 1, 2).contiguous()

        # Ensure uint8 storage (robust to float in [0,1] or [0,255])
        if frames.dtype != torch.uint8:
            frames_f = frames.to(torch.float32)
            mx = float(frames_f.max().item()) if frames_f.numel() > 0 else 0.0
            if mx > 1.5:
                frames = frames_f.clamp(0, 255).to(torch.uint8)
            else:
                frames = (frames_f.clamp(0, 1) * 255.0).to(torch.uint8)

        if frames.shape[-2] != self.H or frames.shape[-1] != self.W:
            raise RuntimeError(f"Shard frame size {tuple(frames.shape[-2:])} != {(self.H, self.W)} in {path}")

        self._cache_put(key, frames)
        return frames

    # --- CHANGED: map global frame idx -> segment -> shard within segment ---
    def _get_frames(self, task_idx: int, start: int, length: int) -> torch.Tensor:
        out = []
        idx = int(start)
        remaining = int(length)

        seg_cum = self.seg_cum_frames[task_idx]

        while remaining > 0:
            seg_idx = bisect.bisect_right(seg_cum, idx)
            prev_cum = 0 if seg_idx == 0 else seg_cum[seg_idx - 1]
            seg_end = seg_cum[seg_idx]
            local_idx = idx - prev_cum

            shard_cum = self.seg_shard_cumsum[task_idx][seg_idx]
            shard_idx = bisect.bisect_right(shard_cum, local_idx) - 1
            off = local_idx - shard_cum[shard_idx]

            frames = self._load_shard_frames(task_idx, seg_idx, shard_idx)

            take = min(remaining, frames.shape[0] - off)

            # don't read past the segment's N_eff (important if segment was truncated)
            seg_remaining = seg_end - idx
            take = min(take, seg_remaining)

            if take <= 0:
                raise RuntimeError(
                    f"Frame indexing error task={self.tasks[task_idx]} idx={idx} seg_idx={seg_idx} "
                    f"local_idx={local_idx} shard_idx={shard_idx} off={off} shard_len={frames.shape[0]}"
                )

            out.append(frames[off:off + take])
            idx += take
            remaining -= take

        return torch.cat(out, dim=0)  # raw: (length,C,H,W), latent: (length,S,D)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        task_idx, start, real_raw_transitions, source_group = self._lookup(int(idx))

        s = self.frame_stride
        # Load T*s + 1 contiguous raw frames; subsample to T+1 strided observations.
        # Strided obs indices (relative to `start`): 0, s, 2s, ..., T*s.
        padded_terminal = real_raw_transitions < self.T * s
        post_idx = start + real_raw_transitions
        has_post_terminal_obs = bool(
            padded_terminal
            and post_idx < self.ep[task_idx].shape[0]
            and self.ep[task_idx][post_idx] == self.ep[task_idx][start]
        )
        obs_count = (
            real_raw_transitions + 1
            if (not padded_terminal or has_post_terminal_obs)
            else real_raw_transitions
        )
        obs_raw = self._get_frames(task_idx, start, obs_count)
        if padded_terminal and not has_post_terminal_obs:
            # There is no post-terminal frame in the offline files. This copy is
            # never supervised as a next state because next_obs_valid is false
            # for the terminal chunk.
            obs_raw = torch.cat([obs_raw, obs_raw[-1:]], dim=0)
        if padded_terminal:
            obs_raw = torch.cat(
                [
                    obs_raw,
                    obs_raw[-1:].expand(self._raw_window - obs_raw.shape[0], *obs_raw.shape[1:]),
                ],
                dim=0,
            )
        obs = obs_raw[::s] if s > 1 else obs_raw
        assert obs.shape[0] == self.T + 1, (
            f"strided obs has {obs.shape[0]} frames, expected {self.T + 1} "
            f"(start={start}, stride={s}, raw_window={self._raw_window})"
        )
        observation_state_raw = self.svec[task_idx][start : start + obs_count]
        if padded_terminal and not has_post_terminal_obs:
            observation_state_raw = torch.cat(
                [observation_state_raw, observation_state_raw[-1:]], dim=0
            )
        if padded_terminal:
            observation_state_raw = torch.cat(
                [
                    observation_state_raw,
                    observation_state_raw[-1:].expand(
                        self._raw_window - observation_state_raw.shape[0], -1
                    ),
                ],
                dim=0,
            )
        observation_state = (
            observation_state_raw[::s] if s > 1 else observation_state_raw
        )
        if observation_state.shape != (self.T + 1, self.S):
            raise RuntimeError(
                "observation-state sequence is not aligned with observations: "
                f"{tuple(observation_state.shape)} vs {(self.T + 1, self.S)}"
            )

        # Same-index semantics: act[t] is the action taken when observing obs[t] (produces obs[t+1]).
        # Under frame_stride=s, strided act[t] is taken at raw obs index start + t*s; it is a
        # summary (first-tick sample) of the s-tick chunk until the next strided observation.
        # This matches the standard "action-repeat" convention used in Atari/DreamerV2/V3.
        act_raw = self.act[task_idx][start : start + real_raw_transitions]
        teacher_act_raw = self.teacher_act[task_idx][start : start + real_raw_transitions]
        teacher_action_valid_raw = self.teacher_action_valid[task_idx][
            start : start + real_raw_transitions
        ]
        rew_raw = self.rew[task_idx][start : start + real_raw_transitions]
        reward_factors_raw = self.reward_factors[task_idx][
            start : start + real_raw_transitions
        ]
        terminal_reward_raw = self.terminal_reward[task_idx][
            start : start + real_raw_transitions
        ]
        terminal_reward_valid_raw = self.terminal_reward_valid[task_idx][
            start : start + real_raw_transitions
        ]
        safety_events_raw = self.safety_events[task_idx][
            start : start + real_raw_transitions
        ]
        reward_factor_valid_raw = self.reward_factor_valid[task_idx][
            start : start + real_raw_transitions
        ]
        done_raw = self.done[task_idx][start : start + real_raw_transitions]
        expert_raw = self.expert_policy_flag[task_idx][start : start + real_raw_transitions]
        svec_raw = self.svec[task_idx][start : start + real_raw_transitions]
        value_raw = None
        value_valid_raw = None
        if self.value[task_idx] is not None:
            value_count = real_raw_transitions if padded_terminal else real_raw_transitions + 1
            value_raw = self.value[task_idx][start : start + value_count]
            value_valid_raw = self.value_valid[task_idx][
                start : start + value_count
            ]
            if padded_terminal:
                value_raw = torch.cat(
                    [value_raw, torch.zeros(1, dtype=value_raw.dtype)], dim=0
                )
                value_valid_raw = torch.cat(
                    [value_valid_raw, torch.zeros(1, dtype=torch.bool)], dim=0
                )
        transition_valid_raw = torch.ones(real_raw_transitions, dtype=torch.bool)
        raw_pad = self.T * s - real_raw_transitions
        if raw_pad > 0:
            act_raw = torch.cat(
                [act_raw, torch.zeros(raw_pad, act_raw.shape[-1], dtype=act_raw.dtype)], dim=0
            )
            teacher_act_raw = torch.cat(
                [
                    teacher_act_raw,
                    torch.zeros(raw_pad, teacher_act_raw.shape[-1], dtype=teacher_act_raw.dtype),
                ],
                dim=0,
            )
            teacher_action_valid_raw = torch.cat(
                [teacher_action_valid_raw, torch.zeros(raw_pad, dtype=torch.bool)], dim=0
            )
            rew_raw = torch.cat([rew_raw, torch.zeros(raw_pad, dtype=rew_raw.dtype)], dim=0)
            reward_factors_raw = torch.cat(
                [reward_factors_raw, torch.zeros(raw_pad, 4, dtype=torch.float32)], dim=0
            )
            terminal_reward_raw = torch.cat(
                [terminal_reward_raw, torch.zeros(raw_pad, dtype=torch.float32)], dim=0
            )
            terminal_reward_valid_raw = torch.cat(
                [terminal_reward_valid_raw, torch.zeros(raw_pad, dtype=torch.bool)], dim=0
            )
            safety_events_raw = torch.cat(
                [safety_events_raw, torch.zeros(raw_pad, 3, dtype=torch.bool)], dim=0
            )
            reward_factor_valid_raw = torch.cat(
                [reward_factor_valid_raw, torch.zeros(raw_pad, dtype=torch.bool)], dim=0
            )
            done_raw = torch.cat([done_raw, torch.ones(raw_pad, dtype=torch.bool)], dim=0)
            expert_raw = torch.cat([expert_raw, torch.zeros(raw_pad, dtype=torch.bool)], dim=0)
            terminal_state = self.svec[task_idx][start + real_raw_transitions]
            svec_raw = torch.cat(
                [svec_raw, terminal_state[None].expand(raw_pad, -1)], dim=0
            )
            transition_valid_raw = torch.cat(
                [transition_valid_raw, torch.zeros(raw_pad, dtype=torch.bool)], dim=0
            )
        if value_raw is not None:
            value_pad = self._raw_window - value_raw.shape[0]
            if value_pad > 0:
                value_raw = torch.cat(
                    [value_raw, torch.zeros(value_pad, dtype=value_raw.dtype)], dim=0
                )
                value_valid_raw = torch.cat(
                    [value_valid_raw, torch.zeros(value_pad, dtype=torch.bool)], dim=0
                )

        if s > 1:
            # act: first tick of each s-chunk (aligned with strided obs[t])
            act = act_raw[::s]                                        # (T, A_raw)
            teacher_act = teacher_act_raw[::s]
            teacher_action_valid = teacher_action_valid_raw[::s]
            # rew: Bellman-style sum over the s-chunk (matches action-repeat)
            rew = rew_raw.view(self.T, s).sum(dim=1).to(torch.float32)
            # The factor labels describe individual CARLA transitions. They
            # are deliberately disabled for action-repeat windows because a
            # single four-vector cannot exactly represent a summed reward.
            reward_factors = reward_factors_raw[::s]
            terminal_reward = terminal_reward_raw.view(self.T, s).sum(dim=1)
            terminal_reward_valid = torch.zeros(self.T, dtype=torch.bool)
            safety_events = safety_events_raw.view(self.T, s, 3).any(dim=1)
            reward_factor_valid = torch.zeros(self.T, dtype=torch.bool)
            # done: any terminal inside the s-chunk
            done = done_raw.view(self.T, s).any(dim=1)
            expert_policy_flag = expert_raw.view(self.T, s).all(dim=1)
            # state_vec: sample at the strided tick (state at obs[t*s])
            svec = svec_raw[::s]                                       # (T, S)
            transition_valid = transition_valid_raw.view(self.T, s).any(dim=1)
            next_obs_valid = (
                transition_valid_raw.view(self.T, s).all(dim=1) & ~done
            )
        else:
            act = act_raw
            teacher_act = teacher_act_raw
            teacher_action_valid = teacher_action_valid_raw
            rew = rew_raw
            reward_factors = reward_factors_raw
            terminal_reward = terminal_reward_raw
            terminal_reward_valid = terminal_reward_valid_raw
            safety_events = safety_events_raw
            reward_factor_valid = reward_factor_valid_raw
            done = done_raw
            expert_policy_flag = expert_raw
            svec = svec_raw
            transition_valid = transition_valid_raw
            next_obs_valid = transition_valid & ~done
        if padded_terminal and has_post_terminal_obs:
            terminal_chunks = done.nonzero(as_tuple=False).flatten()
            if terminal_chunks.numel() > 0:
                next_obs_valid[int(terminal_chunks[0].item())] = True
        value = value_raw[::s] if value_raw is not None else None
        value_valid = value_valid_raw[::s] if value_valid_raw is not None else None

        Ad = int(self._act_dims[task_idx])
        act_padded = torch.zeros(self.T, self.A, dtype=torch.float32)
        teacher_act_padded = torch.zeros(self.T, self.A, dtype=torch.float32)
        copy_dim = min(Ad, self.A, int(act.shape[1]))
        if copy_dim > 0:
            act_padded[:, :copy_dim] = torch.nan_to_num(act[:, :copy_dim], nan=0.0)
        teacher_copy_dim = min(Ad, self.A, int(teacher_act.shape[1]))
        if teacher_copy_dim > 0:
            teacher_act_padded[:, :teacher_copy_dim] = torch.nan_to_num(
                teacher_act[:, :teacher_copy_dim], nan=0.0, posinf=0.0, neginf=0.0
            )

        act_mask = self._act_mask_1d[task_idx][None, :].expand(self.T, self.A).contiguous()
        act_mask = act_mask * transition_valid[:, None].to(act_mask.dtype)

        out = {
            "obs": obs,
            "act": act_padded,
            "teacher_act": teacher_act_padded,
            "teacher_action_valid": teacher_action_valid & transition_valid,
            "act_mask": act_mask,
            "rew": rew,
            "reward_factors": reward_factors,
            "terminal_reward": terminal_reward,
            "terminal_reward_valid": terminal_reward_valid & transition_valid,
            "safety_events": safety_events,
            "reward_factor_valid": reward_factor_valid & transition_valid,
            "done": done,
            "expert_policy_flag": expert_policy_flag,
            "transition_valid": transition_valid,
            "next_obs_valid": next_obs_valid,
            "source_group": torch.tensor(source_group, dtype=torch.long),
            "state_vec": svec,
            "observation_state": observation_state,
            "lang_emb": self._lang_embs[task_idx],
            "emb_id": self._emb_ids[task_idx],
        }
        if value is not None:
            if value.shape[0] != self.T + 1:
                raise RuntimeError(
                    f"strided value has {value.shape[0]} entries, expected {self.T + 1}"
                )
            out["value"] = value
            out["value_valid"] = value_valid
        return out


def collate_batch(batch):
    out = {}
    for k in batch[0].keys():
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out
