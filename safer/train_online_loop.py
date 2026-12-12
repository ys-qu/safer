#!/usr/bin/env python3
"""
train_online_loop.py - SAFER's online stage: the planner drives in CARLA and the model keeps adapting.

One W&B run. Collection and adaptation are interleaved within each cycle; the code calls them phases:

  Phase B   collection. The planner (MPPI over the chunk world model) drives the CARLA episodes on rank 0.
            After every burst of transitions the live episodes are snapshotted without being ended. The
            snapshots stay in memory and are broadcast to all DDP ranks.

  Phase AC  adaptation, as in SimDist: the chunk world model is fine-tuned on windows from the offline
            corpus and from the online replay. With --online_update_scope ema_scorers the reward heads and
            the continuation head adapt too, and the planner scores with slowly moving copies of them; with
            --risk_online the risk head adapts on the collected safety events. The value heads
            (--pretrained_value_scoring) and the BC prior stay those of the offline stage.

  Collection then resumes the same episodes and planner states. The number of updates follows the
  collected transitions (--online_utd); --training_steps caps them per cycle.

Launch (scripts/train_online.sh holds the paper's settings):
  torchrun --standalone --nproc_per_node=2  safer/train_online_loop.py  [args]
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, DistributedSampler

try:
    import imageio.v2 as imageio
except ImportError:
    imageio = None  # type: ignore[assignment]

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None  # type: ignore[assignment]

PKG_DIR = Path(__file__).resolve().parent
ROOT = PKG_DIR.parent
for _p in (ROOT, PKG_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model import (
    denormalize_reward_factors,
    denormalize_state_vec,
    normalize_reward_factors,
    normalize_state_vec,
)
from chunk_world_model import (
    ChunkWorldModel,
    OBSERVATION_REPRESENTATION_ROACH_PPO,
    remap_legacy_value_target_keys,
    value_ensemble_logits,
    value_ensemble_stats,
)
from wm_dataset import WMDataset, collate_batch
from risk_head import RiskHead
import md_reward
from block_shuffle_sampler import BlockShuffleBatchSampler
from ppo_birdview import (
    is_packed_ppo_birdview,
    pack_ppo_birdview,
    unpack_ppo_birdview,
)

try:
    import wandb  # type: ignore
except ImportError:
    wandb = None  # type: ignore[assignment]

log = logging.getLogger(__name__)
_BEV_COLOR_LUT: Optional[np.ndarray] = None
_ONLINE_WINDOW_REWARD_KEYS = (
    "r_speed",
    "r_position",
    "r_rotation",
    "r_action",
    "terminal_reward",
)
_POLICY_TIMING_KEYS = (
    "policy_input_s",
    "policy_encode_s",
    "policy_context_s",
    "policy_prior_s",
    "policy_candidate_s",
    "policy_expand_s",
    "policy_model_s",
    "policy_score_s",
    "policy_elite_s",
    "policy_finalize_s",
    "policy_output_s",
)


class _OnlineWindowMetrics:
    """Fixed-transition online metrics, independent of CARLA episode resets."""

    _VERSION = 1

    def __init__(
        self,
        state: dict,
        *,
        window_steps: int,
        ema_tau: float,
        baseline_windows: int,
    ) -> None:
        self.state = state
        config = {
            "version": self._VERSION,
            "window_steps": int(window_steps),
            "ema_tau": float(ema_tau),
            "baseline_windows": int(baseline_windows),
        }
        if any(state.get(key) != value for key, value in config.items()):
            state.clear()
            state.update(config)
        state.setdefault("expected_envs", [])
        state.setdefault("accumulators", {})
        state.setdefault("ready", {})
        state.setdefault("window_index", 0)
        state.setdefault("return_ema", None)
        state.setdefault("speed_ema", None)
        state.setdefault("initial_returns", [])
        state.setdefault("initial_return_baseline", None)

    @staticmethod
    def _empty_accumulator() -> dict:
        return {
            "steps": 0,
            "return": 0.0,
            "speed_sum": 0.0,
            "speed_count": 0,
            "terminal_count": 0,
            "collision_count": 0,
            "red_light_count": 0,
            "stop_sign_count": 0,
            "reward_part_count": 0,
            **{f"{key}_sum": 0.0 for key in _ONLINE_WINDOW_REWARD_KEYS},
        }

    def set_active_envs(self, env_ids) -> None:
        expected = sorted(str(int(env_id)) for env_id in env_ids)
        previous = list(self.state.get("expected_envs", []))
        if previous and previous != expected:
            # Partial rounds from different active-env sets cannot be combined.
            self.state["accumulators"] = {}
            self.state["ready"] = {}
        self.state["expected_envs"] = expected
        for env_id in expected:
            self.state["accumulators"].setdefault(
                env_id, self._empty_accumulator()
            )
            self.state["ready"].setdefault(env_id, [])

    def add(
        self,
        env_id: int,
        *,
        reward: float,
        speed: Optional[float],
        terminal: bool,
        safety_events: tuple[bool, bool, bool],
        reward_parts: Optional[dict[str, float]],
    ) -> list[dict[str, float]]:
        if int(self.state["window_steps"]) <= 0:
            return []
        env_key = str(int(env_id))
        if env_key not in self.state["expected_envs"]:
            return []
        acc = self.state["accumulators"].setdefault(
            env_key, self._empty_accumulator()
        )
        acc["steps"] += 1
        acc["return"] += float(reward)
        if speed is not None and np.isfinite(float(speed)):
            acc["speed_sum"] += float(speed)
            acc["speed_count"] += 1
        acc["terminal_count"] += int(bool(terminal))
        acc["collision_count"] += int(bool(safety_events[0]))
        acc["red_light_count"] += int(bool(safety_events[1]))
        acc["stop_sign_count"] += int(bool(safety_events[2]))
        if reward_parts is not None and all(
            key in reward_parts and np.isfinite(float(reward_parts[key]))
            for key in _ONLINE_WINDOW_REWARD_KEYS
        ):
            acc["reward_part_count"] += 1
            for part_key in _ONLINE_WINDOW_REWARD_KEYS:
                acc[f"{part_key}_sum"] += float(reward_parts[part_key])

        window_steps = int(self.state["window_steps"])
        if acc["steps"] == window_steps:
            self.state["ready"].setdefault(env_key, []).append(acc)
            self.state["accumulators"][env_key] = self._empty_accumulator()
        elif acc["steps"] > window_steps:
            raise RuntimeError(
                f"online metric window overflow for env {env_id}: {acc['steps']}"
            )

        completed = []
        expected = self.state["expected_envs"]
        while expected and all(self.state["ready"].get(key) for key in expected):
            windows = [self.state["ready"][key].pop(0) for key in expected]
            completed.append(self._summarize(windows))
        return completed

    def _summarize(self, windows: list[dict]) -> dict[str, float]:
        total_steps = int(sum(item["steps"] for item in windows))
        total_return = float(sum(item["return"] for item in windows))
        return_mean = float(np.mean([item["return"] for item in windows]))
        speed_count = int(sum(item["speed_count"] for item in windows))
        speed_mean = (
            float(sum(item["speed_sum"] for item in windows) / speed_count)
            if speed_count > 0
            else 0.0
        )
        tau = float(self.state["ema_tau"])
        previous_return_ema = self.state.get("return_ema")
        previous_speed_ema = self.state.get("speed_ema")
        return_ema = (
            return_mean
            if previous_return_ema is None
            else (1.0 - tau) * float(previous_return_ema) + tau * return_mean
        )
        speed_ema = (
            speed_mean
            if previous_speed_ema is None
            else (1.0 - tau) * float(previous_speed_ema) + tau * speed_mean
        )
        self.state["return_ema"] = return_ema
        self.state["speed_ema"] = speed_ema

        initial_returns = self.state["initial_returns"]
        if self.state.get("initial_return_baseline") is None:
            initial_returns.append(return_mean)
            baseline_windows = int(self.state["baseline_windows"])
            if len(initial_returns) >= baseline_windows:
                self.state["initial_return_baseline"] = float(
                    np.mean(initial_returns[:baseline_windows])
                )

        self.state["window_index"] = int(self.state["window_index"]) + 1
        payload = {
            "online/window_index": int(self.state["window_index"]),
            "online/window_env_count": len(windows),
            "online/window_steps_per_env": int(self.state["window_steps"]),
            "online/window_total_steps": total_steps,
            "online/window_return_mean": return_mean,
            "online/window_reward_mean": total_return / max(1, total_steps),
            "online/window_speed_mean": speed_mean,
            "online/window_return_ema": float(return_ema),
            "online/window_speed_ema": float(speed_ema),
            "online/window_terminal_rate": float(
                sum(item["terminal_count"] for item in windows) / max(1, total_steps)
            ),
            "online/window_collision_rate": float(
                sum(item["collision_count"] for item in windows) / max(1, total_steps)
            ),
            "online/window_red_light_rate": float(
                sum(item["red_light_count"] for item in windows) / max(1, total_steps)
            ),
            "online/window_stop_sign_rate": float(
                sum(item["stop_sign_count"] for item in windows) / max(1, total_steps)
            ),
        }
        baseline = self.state.get("initial_return_baseline")
        if baseline is not None:
            payload["online/window_return_initial_baseline"] = float(baseline)
            payload["online/window_return_delta_from_initial"] = (
                return_mean - float(baseline)
            )
        reward_part_count = int(sum(item["reward_part_count"] for item in windows))
        if reward_part_count > 0:
            for part_key in _ONLINE_WINDOW_REWARD_KEYS:
                metric_key = "r_terminal" if part_key == "terminal_reward" else part_key
                payload[f"online/window_{metric_key}_mean"] = float(
                    sum(item[f"{part_key}_sum"] for item in windows)
                    / reward_part_count
                )
        return payload


class _PolicySectionTimer:
    """Synchronized wall-clock attribution for the online controller."""

    def __init__(
        self,
        device: torch.device,
        profile: Optional[dict[str, float]],
    ):
        self.device = device
        self.profile = profile
        self.enabled = profile is not None
        self.last_t = 0.0
        if self.enabled:
            self._sync()
            self.last_t = time.perf_counter()
            self.profile["policy_profile_calls"] = (
                self.profile.get("policy_profile_calls", 0.0) + 1.0
            )

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def mark(self, key: str) -> None:
        if not self.enabled:
            return
        self._sync()
        now = time.perf_counter()
        self.profile[key] = self.profile.get(key, 0.0) + now - self.last_t
        self.last_t = now


def _wandb_ready() -> bool:
    return wandb is not None and hasattr(wandb, "init") and hasattr(wandb, "log")


def _wandb_running() -> bool:
    return _wandb_ready() and getattr(wandb, "run", None) is not None


def _bev_color_lut() -> np.ndarray:
    global _BEV_COLOR_LUT
    if _BEV_COLOR_LUT is not None:
        return _BEV_COLOR_LUT
    lut = np.zeros((256, 3), dtype=np.uint8)
    labels_path = PKG_DIR / "bev_labels.json"
    try:
        with open(labels_path, "r") as f:
            data = json.load(f)
        for item in data.get("labels", []):
            idx = int(item["index"])
            if 0 <= idx < lut.shape[0]:
                lut[idx] = np.asarray(item["color"], dtype=np.uint8)
    except Exception:
        fallback = {
            0: (0, 0, 0), 1: (180, 130, 100), 2: (34, 139, 34),
            3: (46, 52, 54), 4: (136, 138, 133), 5: (255, 0, 255),
            6: (255, 140, 255), 7: (160, 160, 0), 8: (0, 255, 0),
            9: (255, 255, 0), 10: (255, 0, 0), 11: (0, 0, 255),
            12: (0, 255, 255), 13: (255, 255, 255),
        }
        for idx, color in fallback.items():
            lut[idx] = np.asarray(color, dtype=np.uint8)
    _BEV_COLOR_LUT = lut
    return lut


def _bev_frame_chw_to_rgb(frame) -> np.ndarray:
    arr = frame.detach().cpu().numpy() if isinstance(frame, torch.Tensor) else np.asarray(frame)
    arr = np.asarray(arr, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[0] == 1:
        return _bev_color_lut()[arr[0]]
    if arr.ndim == 2:
        return _bev_color_lut()[arr]
    if arr.ndim == 3 and arr.shape[0] == 3:
        return np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[0] == 15:
        # Exact ROACH masks: road, route, lane, four vehicle histories,
        # four walker histories, and four traffic-control histories.
        image = np.zeros((*arr.shape[1:], 3), dtype=np.uint8)
        image[arr[0] > 0] = (46, 52, 54)
        image[arr[1] > 0] = (136, 138, 133)
        image[arr[2] > 0] = (255, 0, 255)
        for channel in range(3, 7):
            image[arr[channel] > 0] = (0, 0, 255)
        for channel in range(7, 11):
            image[arr[channel] > 0] = (0, 255, 255)
        traffic = arr[14]
        image[traffic == 80] = (0, 255, 0)
        image[traffic == 170] = (255, 255, 0)
        image[traffic == 255] = (255, 0, 0)
        return image
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr
    raise ValueError(f"Cannot convert BEV frame with shape {arr.shape} to RGB")


class ImageEncoder:
    def __init__(self, output_path, frame_shape, fps=10):
        self.height, self.width = frame_shape[:2]
        self.writer = None
        self.ffmpeg_writer = None
        if imageio is not None:
            try:
                self.writer = imageio.get_writer(
                    output_path,
                    format="FFMPEG",
                    fps=max(1, int(fps)),
                    codec="libx264",
                )
            except Exception:
                self.writer = None
        if self.writer is None:
            if imageio_ffmpeg is None:
                raise ImportError(
                    "Online rollout videos require imageio or imageio-ffmpeg"
                )
            self.ffmpeg_writer = imageio_ffmpeg.write_frames(
                output_path,
                (self.width, self.height),
                fps=max(1, int(fps)),
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                macro_block_size=1,
            )
            self.ffmpeg_writer.send(None)

    def capture_frame(self, frame):
        frame = np.asarray(frame)
        if frame.dtype != np.uint8:
            frame = frame.astype(np.float32, copy=False)
            frame_min = float(np.nanmin(frame))
            frame_max = float(np.nanmax(frame))
            if math.isfinite(frame_min) and math.isfinite(frame_max) and frame_max > frame_min:
                frame = (frame - frame_min) / (frame_max - frame_min)
            else:
                frame = np.zeros_like(frame, dtype=np.float32)
            frame = (255 * np.clip(frame, 0, 1)).astype(np.uint8)
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"video frame shape {frame.shape[:2]} does not match "
                f"{(self.height, self.width)}"
            )
        frame = np.ascontiguousarray(frame)
        if self.writer is not None:
            self.writer.append_data(frame)
        else:
            self.ffmpeg_writer.send(frame.tobytes())

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        if self.ffmpeg_writer is not None:
            self.ffmpeg_writer.close()
            self.ffmpeg_writer = None


def _action_sequence_path_pixels(
    actions,
    *,
    initial_speed: float,
    dt: float,
    pixels_per_meter: float,
    ego_x: float,
    ego_y: float,
    wheelbase: float = 2.8,
    max_steer_angle: float = 0.55,
    throttle_accel: float = 3.0,
    brake_decel: float = 8.0,
) -> list[tuple[float, float]]:
    """Qualitative bicycle rollout used only to draw an action sequence."""
    seq = np.asarray(actions, dtype=np.float32)
    speed = float(np.clip(initial_speed, 0.0, 40.0))
    lateral = 0.0
    forward = 0.0
    yaw = 0.0
    points = [(float(ego_x), float(ego_y))]
    for action in seq:
        acc = float(np.clip(action[0], -1.0, 1.0))
        steer = float(np.clip(action[1] if action.shape[0] > 1 else 0.0, -1.0, 1.0))
        longitudinal_accel = (
            throttle_accel * max(acc, 0.0)
            - brake_decel * max(-acc, 0.0)
        )
        speed = float(np.clip(speed + longitudinal_accel * dt, 0.0, 40.0))
        yaw += speed / max(wheelbase, 1e-3) * math.tan(
            max_steer_angle * steer
        ) * dt
        lateral += speed * math.sin(yaw) * dt
        forward += speed * math.cos(yaw) * dt
        points.append(
            (
                float(ego_x + lateral * pixels_per_meter),
                float(ego_y - forward * pixels_per_meter),
            )
        )
    return points


def _draw_action_sequences_on_bev(
    frame,
    *,
    bc_actions,
    mppi_actions,
    executed_action=None,
    candidate_actions=None,
    best_candidate_actions=None,
    initial_speed: float,
    dt: float,
    pixels_per_meter: float,
    ego_x: float,
    ego_y: float,
) -> np.ndarray:
    rgb = _bev_frame_chw_to_rgb(frame)
    scale = 4
    image = Image.fromarray(rgb).resize(
        (rgb.shape[1] * scale, rgb.shape[0] * scale),
        resample=Image.Resampling.NEAREST,
    ).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    def draw_path(actions, color, width: int) -> None:
        points = _action_sequence_path_pixels(
            actions,
            initial_speed=initial_speed,
            dt=dt,
            pixels_per_meter=pixels_per_meter,
            ego_x=ego_x,
            ego_y=ego_y,
        )
        scaled = [(x * scale, y * scale) for x, y in points]
        draw.line(scaled, fill=color, width=width, joint="curve")

    if candidate_actions is not None:
        for actions in np.asarray(candidate_actions, dtype=np.float32):
            draw_path(actions, (215, 215, 215, 60), 2)
    draw_path(bc_actions, (35, 140, 255, 235), 3)
    if best_candidate_actions is not None:
        draw_path(best_candidate_actions, (20, 220, 90, 245), 3)
    draw_path(mppi_actions, (255, 190, 0, 255), 4)
    if executed_action is not None:
        executed = np.asarray(executed_action, dtype=np.float32).reshape(1, -1)
        points = _action_sequence_path_pixels(
            executed,
            initial_speed=initial_speed,
            dt=dt,
            pixels_per_meter=pixels_per_meter,
            ego_x=ego_x,
            ego_y=ego_y,
        )
        scaled = [(x * scale, y * scale) for x, y in points]
        draw.line(scaled, fill=(255, 45, 45, 255), width=8, joint="curve")
        end_x, end_y = scaled[-1]
        radius = 4
        draw.ellipse(
            (
                end_x - radius,
                end_y - radius,
                end_x + radius,
                end_y + radius,
            ),
            fill=(255, 45, 45, 255),
        )

    image = Image.alpha_composite(image, overlay).convert("RGB").resize(
        (rgb.shape[1], rgb.shape[0]),
        resample=Image.Resampling.LANCZOS,
    )
    return np.asarray(image, dtype=np.uint8)


def _assert_finite_tensor(name: str, x: torch.Tensor) -> None:
    if torch.isfinite(x).all():
        return
    bad = ~torch.isfinite(x)
    finite = x[~bad]
    if finite.numel() > 0:
        mn = float(finite.min().detach().cpu())
        mx = float(finite.max().detach().cpu())
        mean = float(finite.mean().detach().cpu())
        extra = f" finite_min={mn:.6g} finite_max={mx:.6g} finite_mean={mean:.6g}"
    else:
        extra = " no finite values"
    raise RuntimeError(
        f"Non-finite tensor {name}: shape={tuple(x.shape)} dtype={x.dtype} "
        f"nan={int(torch.isnan(x).sum().detach().cpu())} "
        f"inf={int(torch.isinf(x).sum().detach().cpu())}{extra}"
    )


def _grads_finite(params: list[nn.Parameter]) -> bool:
    for p in params:
        if p.grad is not None and not torch.isfinite(p.grad).all().item():
            return False
    return True


def _grad_norm(params: list[nn.Parameter]) -> float:
    norms = [
        p.grad.detach().float().norm(2)
        for p in params
        if p.grad is not None
    ]
    if not norms:
        return 0.0
    return float(torch.stack(norms).norm(2).item())


# ─────────────────────────────────────────────────────────────────────────────
# DDP helpers
# ─────────────────────────────────────────────────────────────────────────────

def setup_ddp(timeout_minutes: float = 240.0) -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_sz = int(os.environ.get("WORLD_SIZE", 1))
    if world_sz > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            "nccl",
            timeout=timedelta(minutes=max(1.0, float(timeout_minutes))),
        )
    return rank, local_rank, world_sz


def is_rank0() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def sync_grads(params: list[nn.Parameter]):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    w = dist.get_world_size()
    for p in params:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(w)


def _set_trainable(modules, trainable: bool, training: Optional[bool] = None):
    """Set requires_grad and train/eval mode for a module or iterable of modules."""
    if isinstance(modules, nn.Module) or modules is None:
        modules = (modules,)
    for m in modules:
        if not isinstance(m, nn.Module):
            continue
        if training is not None:
            m.train(training)
        for p in m.parameters():
            p.requires_grad = trainable


def _online_count(total: int, online_frac: float, has_online: bool) -> int:
    if total <= 0 or not has_online or online_frac <= 0:
        return 0
    frac = min(1.0, max(0.0, float(online_frac)))
    return min(total, max(1, int(round(total * frac))))


ONLINE_LOOP_MODE = "simdist_mppi"


class CarlaProcessManager:
    """Launch and restart CARLA servers used by online collection."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.procs: dict[int, subprocess.Popen] = {}
        self.log_files = {}
        self.log_dir = Path(args.ckpt_dir) / "carla_logs"

    def _cmd(self, port: int) -> list[str]:
        cmd = [
            "bash", self.args.carla_sh_path,
            f"-fps={int(self.args.carla_fps)}",
            f"-carla-rpc-port={port}",
            "-RenderOffScreen",
            f"-quality-level={self.args.carla_quality}",
            "-nosound",
        ]
        if self.args.carla_nullrhi:
            cmd.insert(5, "-nullrhi")
        if self.args.carla_extra_args:
            cmd.extend(shlex.split(self.args.carla_extra_args))
        return cmd

    def start(self, port: int, restart: bool = False, wait: bool = True) -> None:
        if not self.args.manage_carla:
            return
        if not self.args.carla_sh_path:
            raise RuntimeError("--manage_carla requires --carla_sh_path")
        if restart:
            self.stop(port)
        proc = self.procs.get(port)
        if proc is not None and proc.poll() is None:
            return

        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_f = open(self.log_dir / f"carla_port_{port}.log", "ab", buffering=0)
        env = os.environ.copy()
        env.setdefault("SDL_HINT_CUDA_DEVICE", str(self.args.carla_cuda_device))
        cmd = self._cmd(port)
        print(f"[online_loop] Launching CARLA port {port}: {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd, stdout=log_f, stderr=subprocess.STDOUT,
            env=env, preexec_fn=os.setsid,
        )
        self.procs[port] = proc
        self.log_files[port] = log_f
        if wait:
            time.sleep(max(0.0, float(self.args.carla_start_sleep)))

    def stop(self, port: int) -> None:
        proc = self.procs.pop(port, None)
        if proc is not None:
            # Popen created the launcher as the process-group leader, so its PID
            # remains the PGID even when the shell has already exited.
            pgid = proc.pid
            try:
                pgid = os.getpgid(proc.pid)
            except Exception:
                pass
        else:
            pgid = None
        if proc is not None and proc.poll() is None:
            try:
                if pgid is not None:
                    os.killpg(pgid, signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                pass
        # CarlaUE4.sh is a launcher. Its shell may exit before the UE4 child, so
        # always kill any remaining members of the original process group.
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass
        if proc is not None:
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        log_f = self.log_files.pop(port, None)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass

    def stop_all(self) -> None:
        for port in list(self.procs):
            self.stop(port)

    def kill_running(self) -> None:
        if not self.args.manage_carla or not self.args.carla_kill_running:
            return
        print("[online_loop] Killing existing CARLA servers before managed launch")
        for cmd in (
            "killall -9 -r CarlaUE4-Linux",
            "pkill -9 CarlaUE4",
            "pkill -9 -f '/[C]arlaUE4-Linux-Shipping'",
            "pkill -9 -f '[C]arlaUE4.sh.*-carla-rpc-port'",
        ):
            subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2.0)

    @staticmethod
    def wait_until_ports_free(ports: list[int], timeout: float = 30.0) -> None:
        """Wait for stale CARLA listeners to release their RPC ports."""
        pending = set(int(port) for port in ports)
        deadline = time.monotonic() + max(1.0, float(timeout))
        while pending and time.monotonic() < deadline:
            for port in list(pending):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                        pass
                except OSError:
                    pending.remove(port)
            if pending:
                time.sleep(0.5)
        if pending:
            raise RuntimeError(
                f"stale CARLA listeners still own RPC ports after {float(timeout):.1f}s: "
                f"{sorted(pending)}"
            )

    def wait_until_ready(self, ports: list[int], timeout: float = 120.0) -> None:
        """Wait until every managed CARLA server answers an RPC request."""
        if not self.args.manage_carla:
            return
        try:
            import carla
        except ImportError as exc:
            raise ImportError("CARLA Python API is required for managed-server readiness checks") from exc

        pending = set(int(port) for port in ports)
        deadline = time.monotonic() + max(1.0, float(timeout))
        last_errors: dict[int, str] = {}
        while pending and time.monotonic() < deadline:
            for port in list(pending):
                proc = self.procs.get(port)
                if proc is None or proc.poll() is not None:
                    code = None if proc is None else proc.returncode
                    raise RuntimeError(
                        f"CARLA port {port} exited before becoming ready (returncode={code}); "
                        f"inspect {self.log_dir / f'carla_port_{port}.log'}"
                    )
                try:
                    client = carla.Client("localhost", port)
                    client.set_timeout(2.0)
                    client.get_server_version()
                    pending.remove(port)
                    last_errors.pop(port, None)
                except RuntimeError as exc:
                    last_errors[port] = str(exc)
            if pending:
                time.sleep(1.0)
        if pending:
            detail = "; ".join(
                f"{port}: {last_errors.get(port, 'not responding')}" for port in sorted(pending)
            )
            raise RuntimeError(
                f"CARLA servers did not become RPC-ready within {float(timeout):.1f}s: {detail}"
            )
        print(f"[online_loop] CARLA RPC ready on ports={list(map(int, ports))}")


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_chunk_online_models(args: argparse.Namespace, device: torch.device) -> dict:
    """Load the self-contained offline-stage chunk world model for online MPPI.

    In this path the old denoising Dynamics/TaskEmbedder/BC heads are not
    instantiated. The chunk checkpoint owns the world model, reward/value/cont
    heads, and continuous policy head.
    """
    chunk_ckpt_path = str(getattr(args, "chunk_world_ckpt", "") or "")
    if not chunk_ckpt_path:
        raise RuntimeError("MPPI online loop now requires --chunk_world_ckpt")
    chunk_ckpt = torch.load(chunk_ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(chunk_ckpt.get("model_config", {}))
    chunk_args = chunk_ckpt.get("args", {})
    if not isinstance(chunk_args, dict) and hasattr(chunk_args, "__dict__"):
        chunk_args = vars(chunk_args)
    if not isinstance(chunk_args, dict):
        chunk_args = {}
    if not bool(cfg.get("use_agent_heads", True)):
        raise RuntimeError(
            f"chunk checkpoint {chunk_ckpt_path} has use_agent_heads=False; "
            "online MPPI needs the offline-stage chunk BC checkpoint with reward/value/cont/policy heads."
        )
    observation_representation = str(
        cfg.get(
            "observation_representation",
            chunk_args.get("observation_representation", ""),
        )
    )
    if observation_representation != OBSERVATION_REPRESENTATION_ROACH_PPO:
        raise RuntimeError(
            f"unsupported chunk observation representation "
            f"{observation_representation!r}"
        )
    H, W, C = 192, 192, 15
    n_latents, d_bottleneck = 1, 256
    n_spatial   = int(cfg.get("n_spatial", 0))
    d_spatial   = int(cfg.get("d_spatial", 0))
    if n_spatial <= 0 or d_spatial <= 0:
        raise RuntimeError(f"chunk checkpoint {chunk_ckpt_path} missing n_spatial/d_spatial in model_config")
    if n_latents % n_spatial != 0:
        raise RuntimeError(
            f"n_latents={n_latents} is not divisible by chunk n_spatial={n_spatial}"
        )
    pf = n_latents // n_spatial
    if d_bottleneck * pf != d_spatial:
        raise RuntimeError(
            f"packed latent dim {d_bottleneck * pf} does not match chunk d_spatial={d_spatial}"
        )

    ck_horizon = int(cfg.get("horizon", args.horizon))
    if int(args.horizon) > ck_horizon:
        raise RuntimeError(f"--horizon {args.horizon} exceeds chunk checkpoint horizon {ck_horizon}")
    action_dim = int(cfg.get("action_dim", args.action_dim))
    model_action_dim = int(cfg.get("model_action_dim", 16))
    if action_dim < int(args.action_dim):
        raise RuntimeError(
            f"chunk action_dim={action_dim} is smaller than requested action_dim={args.action_dim}"
        )
    state_dim = int(cfg.get("state_dim", 6))
    chunk_world_model = ChunkWorldModel(
        d_model=int(cfg.get("d_model", 384)),
        d_spatial=d_spatial,
        n_spatial=n_spatial,
        horizon=ck_horizon,
        action_dim=action_dim,
        model_action_dim=model_action_dim,
        n_register=int(cfg.get("n_register", 4)),
        n_agent=int(cfg.get("n_agent", 1)),
        n_heads=int(cfg.get("n_heads", 4)),
        depth=int(cfg.get("depth", 6)),
        policy_depth=int(cfg.get("policy_depth", 3)),
        dropout=0.0,
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        time_every=int(cfg.get("time_every", 1)),
        space_mode=str(cfg.get("space_mode", "wm_agent_cautious")),
        n_tasks=int(cfg.get("n_tasks", 128)),
        reward_num_bins=int(cfg.get("num_reward_bins", 101)),
        reward_log_low=float(cfg.get("reward_log_low", -3.0)),
        reward_log_high=float(cfg.get("reward_log_high", 3.0)),
        value_num_bins=int(cfg.get("num_value_bins", 101)),
        value_log_low=float(cfg.get("value_log_low", -10.0)),
        value_log_high=float(cfg.get("value_log_high", 10.0)),
        policy_log_std_init=float(cfg.get("policy_log_std_init", -2.0)),
        use_states=bool(cfg.get("use_states", False)),
        state_dim=state_dim,
        use_agent_heads=True,
        scorer_arch=str(cfg.get("scorer_arch", "legacy_hidden")),
        dynamics_arch=str(cfg.get("dynamics_arch", "simdist_action_decoder")),
        latent_codec_arch=str(cfg.get("latent_codec_arch", "mlp")),
        observation_representation=observation_representation,
        # offline-stage add-ins: value ensemble size and the scene-factor auxiliary head (frozen online;
        # it has no labels here and never enters the planner score).
        value_num_heads=int(cfg.get("value_num_heads", 1)),
        scene_factor_dim=int(cfg.get("scene_factor_dim", 0)),
    ).to(device)
    chunk_world_model.load_state_dict(chunk_ckpt["chunk_world_model"], strict=True)
    chunk_world_model.eval()
    for p in chunk_world_model.parameters():
        p.requires_grad = False
    # Learned collision-risk head (risk_head.py), trained on recorded safety events only.
    # Frozen here; it enters MPPI scoring when --risk_weight > 0.
    risk_head = None
    risk_head_live = None
    risk_weight = float(getattr(args, "risk_weight", 0.0) or 0.0)
    risk_online = bool(getattr(args, "risk_online", False))
    if "risk_head" in chunk_ckpt:
        head_cfg = dict(chunk_ckpt.get("risk_head_config", {}))
        risk_head = RiskHead(
            d_latent=int(head_cfg.get("d_latent", int(cfg.get("d_model", 256)))),
            n_events=int(head_cfg.get("n_events", 3)),
            detach_inputs=bool(head_cfg.get("detach_inputs", True)),
            event_weights=head_cfg.get("event_weights"),
        ).to(device)
        risk_head.load_state_dict(chunk_ckpt["risk_head"], strict=True)
        risk_head.eval()
        for p_ in risk_head.parameters():
            p_.requires_grad = False
        if risk_online:
            # --risk_online: the dynamics adapt online, so the head that reads the imagined
            # latents adapts with them. Same split as the scorers: this live copy trains on
            # the collected safety events, the planner keeps scoring with the EMA copy above.
            risk_head_live = copy.deepcopy(risk_head).train()
            for p_ in risk_head_live.parameters():
                p_.requires_grad = True
        log.info(
            "[online_loop] Loaded learned risk head (%s); MPPI risk weight=%.3f; online fine-tuning=%s",
            head_cfg, risk_weight, risk_online,
        )
    elif risk_weight > 0.0 or risk_online:
        raise RuntimeError(
            f"--risk_weight={risk_weight} / --risk_online={risk_online} but {chunk_ckpt_path} has no "
            "risk_head (train stage 2 with --risk_head)"
        )
    target_scorers = None
    if str(args.online_update_scope) == "ema_scorers":
        if not hasattr(chunk_world_model, "reward_scorer"):
            raise RuntimeError(
                "--online_update_scope ema_scorers requires an offline-stage checkpoint "
                "with scorer_arch=simdist_latent"
            )
        target_scorers = nn.ModuleDict({
            "reward_head": copy.deepcopy(chunk_world_model.reward_head),
            "reward_scorer": copy.deepcopy(chunk_world_model.reward_scorer),
            "reward_factor_head": copy.deepcopy(chunk_world_model.reward_factor_head),
            "continuation_head": copy.deepcopy(chunk_world_model.continuation_head),
        }).to(device)
        target_scorers.eval()
        for p in target_scorers.parameters():
            p.requires_grad = False
    target_value_head = None
    if bool(getattr(args, "pretrained_value_scoring", False)):
        # The target is the whole ensemble (a ModuleList); scoring uses its mean.
        target_value_head = copy.deepcopy(chunk_world_model.value_heads).to(device)
        target_value_head.eval()
        for p in target_value_head.parameters():
            p.requires_grad = False

    def _cfg_float(name: str, default: float) -> float:
        value = cfg.get(name, chunk_args.get(name, default))
        return float(default if value is None else value)

    policy_log_std_min = _cfg_float("policy_log_std_min", -5.0)
    policy_log_std_max = _cfg_float("policy_log_std_max", 1.0)
    log.info(
        "[online_loop] Loaded self-contained chunk actor/scorer for %s: %s "
        "(representation=%s, space_mode=%s, use_states=%s, horizon=%d, "
        "log_std clamp %.2f..%.2f)",
        ONLINE_LOOP_MODE.upper(),
        chunk_ckpt_path,
        observation_representation,
        str(cfg.get("space_mode", "wm_agent_cautious")),
        bool(cfg.get("use_states", False)),
        ck_horizon,
        policy_log_std_min,
        policy_log_std_max,
    )

    return dict(
        policy_action_type="continuous",
        policy_backend="chunk",
        policy_log_std_min=policy_log_std_min,
        policy_log_std_max=policy_log_std_max,
        chunk_world_model=chunk_world_model,
        target_scorers=target_scorers,
        target_value_head=target_value_head,
        value_score_weight=(
            1.0 if bool(getattr(args, "pretrained_value_scoring", False)) else 0.0
        ),
        H=H, W=W, C=C,
        action_dim=int(args.action_dim),
        model_action_dim=model_action_dim,
        n_spatial=n_spatial, d_spatial=d_spatial,
        use_states=bool(cfg.get("use_states", False)), state_dim=state_dim,
        observation_representation=observation_representation,
        risk_head=risk_head,
        risk_head_live=risk_head_live,
        risk_weight=risk_weight,
    )


def load_models(args: argparse.Namespace, device: torch.device) -> dict:
    if not str(getattr(args, "chunk_world_ckpt", "") or ""):
        raise RuntimeError("train_online_loop.py requires --chunk_world_ckpt")
    return _load_chunk_online_models(args, device)


def _copy_frozen_chunk_policy(chunk_wm: ChunkWorldModel, device: torch.device) -> nn.ModuleDict:
    """Snapshot only the offline-stage modules that turn policy tokens into actions.

    Spatial/action/state/task input modules are shared with the chunk model, but
    every online update scope keeps them frozen. Copying the policy-specific
    transformer and output heads is therefore sufficient to make the BC prior
    immutable without duplicating the dynamics or scorer networks.
    """
    prior = nn.ModuleDict({
        "policy_transformer": copy.deepcopy(chunk_wm.policy_transformer),
        "policy_head": copy.deepcopy(chunk_wm.policy_head),
        "policy_logstd_head": copy.deepcopy(chunk_wm.policy_logstd_head),
    }).to(device)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad = False
    return prior


def _chunk_policy_mean_logstd(
    chunk_wm: ChunkWorldModel,
    z_ctx: torch.Tensor,
    ctx_act: torch.Tensor,
    task_ids: torch.Tensor,
    *,
    action_dim: int,
    horizon: int,
    log_std_min: float,
    log_std_max: float,
    state_ctx: Optional[torch.Tensor] = None,
    policy_modules: Optional[nn.ModuleDict] = None,
    context_memory: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return chunk-policy future tanh-normal parameters."""
    out = chunk_wm.predict_policy(
        z_ctx.float(),
        ctx_act.float(),
        task_ids,
        state_context=state_ctx.float() if state_ctx is not None else None,
        policy_modules=policy_modules,
        context_memory=context_memory,
    )
    mean_pre = out["policy_mean_pre"].float()[:, :horizon, :action_dim]
    log_std = out["policy_logstd"].float()[:, :horizon, :action_dim]
    log_std = log_std.clamp(min=float(log_std_min), max=float(log_std_max))
    return mean_pre, log_std


def _symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def _symexp(y: torch.Tensor) -> torch.Tensor:
    return torch.sign(y) * (torch.expm1(torch.abs(y)))


def symlog_mean_from_logits(logits: torch.Tensor, centers_log: torch.Tensor) -> torch.Tensor:
    """Expectation of symlog value from categorical logits. (B,T) or (B,T,K)."""
    if logits.dim() == 2:
        return logits  # already scalar
    probs = F.softmax(logits, dim=-1)
    if probs.dim() == 4:
        probs = probs[:, :, 0, :]
    return (probs * centers_log.view(1, 1, -1)).sum(dim=-1)


def _twohot_symlog_targets(values: torch.Tensor, centers_log: torch.Tensor) -> torch.Tensor:
    y = _symlog(values.float())
    centers = centers_log.to(device=values.device, dtype=y.dtype)
    K = int(centers.numel())
    idx_r = torch.searchsorted(centers, y, right=True)
    idx_l = torch.clamp(idx_r - 1, min=0)
    idx_r = torch.clamp(idx_r, max=K - 1)
    idx_l = torch.clamp(idx_l, max=K - 1)
    c_l = centers[idx_l]
    c_r = centers[idx_r]
    denom = (c_r - c_l).clamp(min=1e-8)
    frac = torch.where(idx_r == idx_l, torch.zeros_like(denom), (y - c_l) / denom)
    oh_l = F.one_hot(idx_l, K).float()
    oh_r = F.one_hot(idx_r, K).float()
    return oh_l * (1.0 - frac).unsqueeze(-1) + oh_r * frac.unsqueeze(-1)


def _valid_future_mask(done_future: torch.Tensor, act_mask_future: Optional[torch.Tensor]) -> torch.Tensor:
    """Keep terminal transitions, mask steps after a previous terminal."""
    B, H = done_future.shape
    prev_done = torch.cat(
        [
            torch.zeros(B, 1, device=done_future.device, dtype=done_future.dtype),
            done_future[:, :-1].float(),
        ],
        dim=1,
    )
    alive = torch.cumprod(1.0 - prev_done.float(), dim=1) > 0.5
    if act_mask_future is not None:
        alive = alive & (act_mask_future > 0)
    return alive


def _future_state_returns(
    rewards_tail: torch.Tensor,
    dones_tail: torch.Tensor,
    horizon: int,
    gamma: float,
) -> torch.Tensor:
    B, R = rewards_tail.shape
    H = int(horizon)
    if R < H:
        raise ValueError(f"need at least horizon={H} rewards, got {R}")
    out_tail = torch.zeros_like(rewards_tail)
    for j in range(R - 2, -1, -1):
        cont_after_j = 1.0 - dones_tail[:, j].float()
        out_tail[:, j] = cont_after_j * (
            rewards_tail[:, j + 1] + float(gamma) * out_tail[:, j + 1]
        )
    return out_tail[:, :H]


def _update_rms_sq_ema(state: dict, key: str, value: torch.Tensor, decay: float) -> float:
    v = float(value.detach().float().cpu().item())
    if not math.isfinite(v):
        old = state.get(key)
        if old is None or not math.isfinite(float(old)) or float(old) <= 0:
            state[key] = 1.0
        return float(state[key])
    sq = v * v
    old = state.get(key)
    if old is None or not math.isfinite(float(old)) or float(old) <= 0:
        state[key] = sq
    else:
        state[key] = float(decay) * float(old) + (1.0 - float(decay)) * sq
    return float(state[key])


def _normalize_with_running_rms(
    value: torch.Tensor,
    *,
    key: str,
    state: dict,
    decay: float,
    eps: float,
) -> tuple[torch.Tensor, float]:
    rms_sq = _update_rms_sq_ema(state, key, value, decay)
    rms = math.sqrt(max(rms_sq, float(eps)))
    return value / rms, rms


def _make_loader(dataset, args, rank, world_sz, collate=None):
    if bool(getattr(args, "block_shuffle", False)):
        sampler = BlockShuffleBatchSampler(
            dataset.locality_blocks(args.shuffle_block_size),
            args.batch_size,
            rank=rank,
            world_size=world_sz,
            seed=args.seed,
            active_blocks=args.shuffle_buffer_blocks,
            drop_last=True,
        )
        kw = dict(
            dataset=dataset,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
        )
    else:
        sampler = DistributedSampler(
            dataset, num_replicas=world_sz, rank=rank, shuffle=True
        ) if world_sz > 1 else None
        kw = dict(dataset=dataset, batch_size=args.batch_size, sampler=sampler,
                  shuffle=(sampler is None), num_workers=args.num_workers,
                  pin_memory=True, drop_last=True,
                  persistent_workers=(args.num_workers > 0))
    if collate:
        kw["collate_fn"] = collate
    return DataLoader(**kw), sampler


def _make_expert_loader(args, mdl, rank, world_sz):
    if not _chunk_uses_ppo_observation(mdl):
        raise RuntimeError("the offline loader of the online loop reads the ROACH PPO corpus")
    if not args.data_dirs or not args.frame_dirs or not args.tasks_json:
        raise RuntimeError("--data_dirs, --frame_dirs and --tasks_json (the offline corpus) are required")
    ds = WMDataset(
        data_dir=args.data_dirs, frames_dir=args.frame_dirs,
        seq_len=args.seq_len,
        img_h=192,
        img_w=192,
        shard_size=0, cache_mb=args.cache_mb,
        action_dim=16, tasks_json=args.tasks_json, strict_tasks=False,
        verbose=is_rank0(), frame_stride=args.frame_stride,
        load_latents=False,
        state_dim=6,
        terminal_padding=True,
        min_valid_transitions=int(args.context_length),
        value_gamma=None,
        observation_key="ppo_birdview",
        state_key="ppo_state",
        value_source="teacher",
        frame_mmap_index=args.frame_mmap_index,
        keep_packed_observations=bool(args.frame_mmap_index),
        mmap_cache_files=int(args.mmap_cache_files),
        build_source_sample_indices=False,
    )
    return _make_loader(ds, args, rank, world_sz, collate=collate_batch)


def _sample_buffer_batch(
    buffer: list[dict],
    B: int,
    win_len: int,
    device: torch.device,
    action_dim: int = 2,
    gamma: float = 0.99,
    min_valid_transitions: int = 1,
) -> Optional[dict]:
    """
    Sample B windows from the in-memory replay buffer matching WMDataset format:
      obs:  (B, win_len + 1, C, H, W)  — one extra "next-obs" frame, same as WMDataset
      act:  (B, win_len, 16)
      rew:  (B, win_len)
      done: (B, win_len)

    Each episode has N+1 observations for N transitions. Windows shorter than
    ``win_len`` are terminal-padded exactly like WMDataset, while padded
    transitions remain masked. This keeps short failure episodes useful for
    dynamics and decomposed reward/safety supervision.
    """
    eligible = []
    window_counts = []
    min_valid_transitions = max(1, min(int(min_valid_transitions), int(win_len)))
    for ep in buffer:
        n_obs = int(ep["obs"].shape[0])
        n_act = int(ep["act"].shape[0])
        if n_obs >= n_act + 1 and n_act >= min_valid_transitions:
            eligible.append(ep)
            window_counts.append(n_act - min_valid_transitions + 1)
    if not eligible:
        return None

    obs_list, act_list, rew_list, done_list = [], [], [], []
    reward_factor_list, terminal_reward_list = [], []
    safety_event_list, reward_factor_valid_list, terminal_reward_valid_list = [], [], []
    value_list, value_valid_list = [], []
    state_list, observation_state_list, transition_valid_list = [], [], []
    weights = torch.tensor(window_counts, dtype=torch.float32)
    for _ in range(B):
        ep_idx = int(torch.multinomial(weights, 1).item())
        ep = eligible[ep_idx]
        N_act = int(ep["act"].shape[0])
        s_max = N_act - min_valid_transitions
        s = 0 if s_max <= 0 else int(torch.randint(0, s_max + 1, (1,)).item())
        real = min(win_len, N_act - s)
        pad = win_len - real

        obs = ep["obs"][s : s + real + 1]
        if pad > 0:
            obs = torch.cat(
                [obs, obs[-1:].expand(pad, *obs.shape[1:])],
                dim=0,
            )
        obs_list.append(obs)

        act = ep["act"][s : s + real]
        rew = ep["rew"][s : s + real]
        done = ep["done"][s : s + real]
        reward_factors = ep.get("reward_factors", torch.zeros(N_act, 4))[s : s + real]
        terminal_reward = ep.get(
            "terminal_reward", torch.zeros(N_act, dtype=torch.float32)
        )[s : s + real]
        safety_events = ep.get("safety_events", torch.zeros(N_act, 3, dtype=torch.bool))[s : s + real]
        reward_factor_valid = ep.get(
            "reward_factor_valid", torch.zeros(N_act, dtype=torch.bool)
        )[s : s + real]
        terminal_reward_valid = ep.get(
            "terminal_reward_valid", torch.zeros(N_act, dtype=torch.bool)
        )[s : s + real]
        valid = torch.ones(real, dtype=torch.bool)
        if pad > 0:
            act = torch.cat(
                [act, torch.zeros(pad, act.shape[-1], dtype=act.dtype)],
                dim=0,
            )
            rew = torch.cat([rew, torch.zeros(pad, dtype=rew.dtype)], dim=0)
            done = torch.cat([done, torch.ones(pad, dtype=done.dtype)], dim=0)
            valid = torch.cat([valid, torch.zeros(pad, dtype=torch.bool)], dim=0)
            reward_factors = torch.cat(
                [reward_factors, torch.zeros(pad, 4, dtype=torch.float32)], dim=0
            )
            safety_events = torch.cat(
                [safety_events, torch.zeros(pad, 3, dtype=torch.bool)], dim=0
            )
            reward_factor_valid = torch.cat(
                [reward_factor_valid, torch.zeros(pad, dtype=torch.bool)], dim=0
            )
            terminal_reward = torch.cat(
                [terminal_reward, torch.zeros(pad, dtype=torch.float32)], dim=0
            )
            terminal_reward_valid = torch.cat(
                [terminal_reward_valid, torch.zeros(pad, dtype=torch.bool)], dim=0
            )
        act_list.append(act)
        rew_list.append(rew)
        done_list.append(done)
        transition_valid_list.append(valid)
        reward_factor_list.append(reward_factors)
        terminal_reward_list.append(terminal_reward)
        safety_event_list.append(safety_events)
        reward_factor_valid_list.append(reward_factor_valid)
        terminal_reward_valid_list.append(terminal_reward_valid)

        ep_value = ep.get("_behavior_value")
        if ep_value is None:
            ep_rew = ep["rew"].float()
            ep_done = ep["done"].bool()
            ep_value = torch.zeros(ep_rew.shape[0] + 1, dtype=torch.float32)
            for j in range(ep_rew.shape[0] - 1, -1, -1):
                ep_value[j] = ep_rew[j] + float(gamma) * (
                    ~ep_done[j]
                ).float() * ep_value[j + 1]
            ep["_behavior_value"] = ep_value
        value = ep_value[s : s + real + 1]
        if pad > 0:
            value = torch.cat(
                [value, torch.zeros(pad, dtype=value.dtype)],
                dim=0,
            )
        value_list.append(value)
        value_valid = torch.zeros(win_len + 1, dtype=torch.bool)
        if not bool(ep.get("partial", False)):
            value_valid[: real + 1] = True
        value_valid_list.append(value_valid)

        if "state_vec" in ep:
            state = ep["state_vec"][s : s + real]
            if pad > 0:
                state = torch.cat(
                    [state, state[-1:].expand(pad, -1)],
                    dim=0,
                )
            state_list.append(state)

        if "observation_state" in ep:
            observation_state = ep["observation_state"][s : s + real + 1]
            if int(observation_state.shape[0]) != real + 1:
                raise RuntimeError(
                    "online observation_state is not aligned with replay observations: "
                    f"states={int(observation_state.shape[0])}, expected={real + 1}"
                )
            if pad > 0:
                observation_state = torch.cat(
                    [
                        observation_state,
                        observation_state[-1:].expand(pad, -1),
                    ],
                    dim=0,
                )
            observation_state_list.append(observation_state)

    act_msk = torch.zeros(B, win_len, 16)
    act_msk[:, :, :action_dim] = 1.0
    transition_valid = torch.stack(transition_valid_list)
    act_msk *= transition_valid[:, :, None].to(act_msk.dtype)
    done = torch.stack(done_list)
    out = {
        "obs":      torch.stack(obs_list).to(device),   # (B, win_len+1, C, H, W)
        "act":      torch.stack(act_list).to(device),   # (B, win_len,   16)
        "act_mask": act_msk.to(device),
        "rew":      torch.stack(rew_list).to(device),   # (B, win_len)
        "reward_factors": torch.stack(reward_factor_list).to(device),
        "terminal_reward": torch.stack(terminal_reward_list).to(device),
        "terminal_reward_valid": torch.stack(terminal_reward_valid_list).to(device),
        "safety_events": torch.stack(safety_event_list).to(device),
        "reward_factor_valid": torch.stack(reward_factor_valid_list).to(device),
        "done":     done.to(device),                    # (B, win_len)
        "value":    torch.stack(value_list).to(device), # (B, win_len+1)
        "value_valid": torch.stack(value_valid_list).to(device),
        "transition_valid": transition_valid.to(device),
        "next_obs_valid": (transition_valid & ~done.bool()).to(device),
        "emb_id":   torch.zeros(B, dtype=torch.long, device=device),
    }
    if len(state_list) == B:
        out["state_vec"] = torch.stack(state_list).to(device)
    if len(observation_state_list) == B:
        out["observation_state"] = torch.stack(observation_state_list).to(device)
    return out


def _concat_online_batches(
    batches: list[dict[str, torch.Tensor]],
) -> Optional[dict[str, torch.Tensor]]:
    """Concatenate identically structured replay samples along batch dimension."""
    batches = [batch for batch in batches if batch]
    if not batches:
        return None
    expected = set(batches[0])
    for batch in batches[1:]:
        if set(batch) != expected:
            raise RuntimeError(
                "online replay batch keys differ: "
                f"expected={sorted(expected)}, got={sorted(batch)}"
            )
    return {
        key: torch.cat([batch[key] for batch in batches], dim=0)
        for key in batches[0]
    }


def _sample_online_replay_batch(
    replay_buffer: list[dict],
    recent_replay_buffer: Optional[list[dict]],
    B: int,
    win_len: int,
    device: torch.device | str,
    *,
    recent_frac: float,
    action_dim: int,
    gamma: float,
    min_valid_transitions: int,
) -> tuple[Optional[dict[str, torch.Tensor]], int]:
    """Sample online windows while reserving part of the batch for fresh data."""
    if B <= 0:
        return None, 0
    recent = recent_replay_buffer or []
    requested_recent = (
        min(B, max(1, int(round(B * min(1.0, max(0.0, recent_frac))))))
        if recent and recent_frac > 0.0
        else 0
    )
    recent_batch = None
    actual_recent = 0
    if requested_recent > 0:
        recent_batch = _sample_buffer_batch(
            recent,
            requested_recent,
            win_len,
            device,
            action_dim=action_dim,
            gamma=gamma,
            min_valid_transitions=min_valid_transitions,
        )
        if recent_batch is not None:
            actual_recent = int(recent_batch["obs"].shape[0])

    replay_count = B - actual_recent
    replay_batch = None
    if replay_count > 0:
        replay_batch = _sample_buffer_batch(
            replay_buffer,
            replay_count,
            win_len,
            device,
            action_dim=action_dim,
            gamma=gamma,
            min_valid_transitions=min_valid_transitions,
        )
    batch = _concat_online_batches(
        [part for part in (recent_batch, replay_batch) if part is not None]
    )
    return batch, actual_recent


def _interleaved_update_budget(
    new_transitions: int,
    online_utd: float,
    credit: float,
    remaining_updates: int,
) -> tuple[int, float]:
    """Convert transition-proportional fractional credit into whole updates."""
    credit = float(credit) + max(0, int(new_transitions)) * max(0.0, float(online_utd))
    available = max(0, int(math.floor(credit + 1e-9)))
    updates = min(max(0, int(remaining_updates)), available)
    return updates, credit - updates


def _burst_scorer_ema_tau(
    cycle_tau: float,
    burst_transitions: int,
    reference_transitions: int,
) -> float:
    """Preserve a cycle-level EMA timescale across smaller collection bursts."""
    cycle_tau = float(cycle_tau)
    if not 0.0 < cycle_tau <= 1.0:
        raise ValueError(f"cycle_tau must be in (0, 1], got {cycle_tau}")
    if burst_transitions <= 0:
        return 0.0
    exponent = float(burst_transitions) / float(max(1, reference_transitions))
    return 1.0 - (1.0 - cycle_tau) ** exponent


# ─────────────────────────────────────────────────────────────────────────────
# Phase AC — SimDist-style chunk world-model adaptation
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_online_param_groups(
    chunk_wm: ChunkWorldModel,
    update_scope: str,
) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Parameters updated during online model adaptation.

    ``dynamics_only`` matches SimDist real-data adaptation and updates only the
    compact transition model. The pretrained latent compressor/decompressor stay
    frozen online so scorer inputs keep their offline-stage coordinates.
    ``ema_scorers`` additionally adapts the directly supervised state, scalar/decomposed reward, and continuation
    predictions. The value heads and all input encoders remain frozen.
    """
    if update_scope == "dynamics_only":
        group_prefixes = {
            "world": ("dynamics.", "latent_head."),
            "scorer": (),
        }
    elif update_scope == "ema_scorers":
        group_prefixes = {
            "world": (
                "dynamics.",
                "latent_head.",
                "state_head.",
                "state_scorer.",
            ),
            "scorer": (
                "reward_head.",
                "reward_factor_head.",
                "reward_scorer.",
                "continuation_head.",
            ),
        }
    else:
        raise ValueError(f"unsupported online_update_scope={update_scope!r}")

    groups: dict[str, list[tuple[str, nn.Parameter]]] = {
        name: [] for name in group_prefixes
    }
    for name, p in chunk_wm.named_parameters():
        owner = next(
            (
                group_name
                for group_name, prefixes in group_prefixes.items()
                if prefixes and name.startswith(prefixes)
            ),
            None,
        )
        p.requires_grad = owner is not None
        if owner is not None:
            groups[owner].append((name, p))
    return groups


def _activate_online_phase_param_groups(
    chunk_wm: ChunkWorldModel,
    update_scope: str,
    opts: dict,
) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Restore every optimizer-owned parameter after the phase-wide freeze."""
    return _chunk_online_param_groups(chunk_wm, update_scope)


def _live_scorer_modules(chunk_wm: ChunkWorldModel) -> dict[str, nn.Module]:
    if not hasattr(chunk_wm, "reward_scorer"):
        raise RuntimeError(
            "EMA scorer targets require scorer_arch=simdist_latent"
        )
    return {
        "reward_head": chunk_wm.reward_head,
        "reward_scorer": chunk_wm.reward_scorer,
        "reward_factor_head": chunk_wm.reward_factor_head,
        "continuation_head": chunk_wm.continuation_head,
    }


@torch.no_grad()
def _scorer_target_relative_distance(
    chunk_wm: ChunkWorldModel,
    target_scorers: nn.ModuleDict,
) -> float:
    live_modules = _live_scorer_modules(chunk_wm)
    delta_sq = torch.zeros((), device=next(chunk_wm.parameters()).device)
    target_sq = torch.zeros_like(delta_sq)
    for name, target_module in target_scorers.items():
        live_params = dict(live_modules[name].named_parameters())
        for param_name, target_param in target_module.named_parameters():
            live_param = live_params[param_name]
            delta_sq.add_(
                (live_param.detach().float() - target_param.detach().float())
                .pow(2)
                .sum()
            )
            target_sq.add_(target_param.detach().float().pow(2).sum())
    return float(torch.sqrt(delta_sq / target_sq.clamp(min=1e-12)).cpu())


@torch.no_grad()
@torch.no_grad()
def _update_risk_head_target(
    mdl: dict,
    risk_head_live: RiskHead,
    args: argparse.Namespace,
    ema_state: dict,
    *,
    successful_steps: int,
    nonfinite_steps: int,
    step: int,
) -> None:
    """EMA the live risk head into the planner's copy (mdl["risk_head"]) once per phase.

    Skipped, like the scorer targets, when the phase made no finite optimizer step.
    """
    target = mdl.get("risk_head")
    if not isinstance(target, nn.Module):
        raise RuntimeError("--risk_online requires the planner's risk head in mdl['risk_head']")
    live_finite = all(bool(torch.isfinite(p).all()) for p in risk_head_live.parameters())
    applied = successful_steps > 0 and nonfinite_steps == 0 and live_finite
    tau = float(args.risk_online_ema_tau)
    if applied:
        live_params = dict(risk_head_live.named_parameters())
        num = torch.zeros((), dtype=torch.float64)
        den = torch.zeros((), dtype=torch.float64)
        for name, target_param in target.named_parameters():
            live_param = live_params[name].detach().to(dtype=target_param.dtype)
            num += (target_param.detach() - live_param).double().pow(2).sum().cpu()
            den += target_param.detach().double().pow(2).sum().cpu()
            target_param.mul_(1.0 - tau).add_(live_param, alpha=tau)
        live_buffers = dict(risk_head_live.named_buffers())
        for name, target_buffer in target.named_buffers():
            target_buffer.copy_(live_buffers[name].detach())
        target.eval()
        for p in target.parameters():
            p.requires_grad = False
        rel_before = float((num / den.clamp(min=1e-12)).sqrt())
        ema_state["target_risk_updates"] = int(ema_state.get("target_risk_updates", 0)) + 1
    else:
        rel_before = float("nan")
    if is_rank0():
        print(
            "[online_loop] EMA risk-head target update: "
            f"applied={applied} count={int(ema_state.get('target_risk_updates', 0))} tau={tau:g} "
            f"live_steps={successful_steps} nonfinite={nonfinite_steps} live_target_rel={rel_before:.6f}"
        )
        if _wandb_running():
            wandb.log(
                {
                    "target_risk/update_applied": float(applied),
                    "target_risk/update_count": int(ema_state.get("target_risk_updates", 0)),
                    "target_risk/tau": tau,
                    "target_risk/live_target_rel_before": rel_before,
                    "target_risk/live_optimizer_steps": successful_steps,
                    "target_risk/nonfinite_steps": nonfinite_steps,
                },
                step=step,
            )


def _update_scorer_targets(
    chunk_wm: ChunkWorldModel,
    target_scorers: nn.ModuleDict,
    tau: float,
) -> tuple[float, float]:
    """Advance reward/continuation scorer targets once per cycle."""
    tau = float(tau)
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"online_scorer_ema_tau must be in (0, 1], got {tau}")
    before = _scorer_target_relative_distance(chunk_wm, target_scorers)
    live_modules = _live_scorer_modules(chunk_wm)
    for name, target_module in target_scorers.items():
        live_module = live_modules[name]
        live_params = dict(live_module.named_parameters())
        for param_name, target_param in target_module.named_parameters():
            live_param = live_params[param_name]
            target_param.mul_(1.0 - tau).add_(
                live_param.detach().to(dtype=target_param.dtype),
                alpha=tau,
            )
        live_buffers = dict(live_module.named_buffers())
        for buffer_name, target_buffer in target_module.named_buffers():
            target_buffer.copy_(live_buffers[buffer_name].detach())
    target_scorers.eval()
    for p in target_scorers.parameters():
        p.requires_grad = False
    after = _scorer_target_relative_distance(chunk_wm, target_scorers)
    return before, after


@torch.no_grad()
def _target_scorer_batch_metrics(
    chunk_wm: ChunkWorldModel,
    target_scorers: nn.ModuleDict,
    bb: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Evaluate live and target scorer quality on one identical batch."""
    kwargs = dict(
        z_context=bb["z_context"],
        actions_context=bb["actions_context"],
        actions_future=bb["actions_future"],
        task_ids=bb["task_ids"],
        compute_policy=False,
        detach_scorer_inputs=True,
        state_context=(
            bb["state_context"] if getattr(chunk_wm, "use_states", False) else None
        ),
    )
    with torch.amp.autocast(
        device_type=bb["z_context"].device.type,
        enabled=False,
    ):
        live_out = chunk_wm(**kwargs)
        target_out = chunk_wm(**kwargs, scorer_modules=target_scorers)

    transition_valid = bb["transition_valid"].float()
    transition_denom = transition_valid.sum().clamp(min=1.0)
    factor_valid = (bb["reward_factor_valid"] & bb["transition_valid"]).float()
    terminal_valid = (
        bb["terminal_reward_valid"] & bb["transition_valid"]
    ).float()
    reconstructed_valid = factor_valid * terminal_valid
    factor_denom = factor_valid.sum().clamp(min=1.0)
    terminal_denom = terminal_valid.sum().clamp(min=1.0)
    reconstructed_denom = reconstructed_valid.sum().clamp(min=1.0)
    result: dict[str, float] = {}
    for prefix, out in (("live", live_out), ("target", target_out)):
        scalar_reward = _decode_reward_distribution(
            out["reward_logits"], out["reward_centers"]
        )
        scalar_reward_mae = (
            (scalar_reward - bb["rewards"].float()).abs() * transition_valid
        ).sum() / transition_denom
        all_factors = denormalize_reward_factors(out["reward_factors"].float())
        terminal_reward = -all_factors[..., 4]
        terminal_reward_mae = (
            (terminal_reward - bb["terminal_reward"].float()).abs()
            * terminal_valid
        ).sum() / terminal_denom
        factors = all_factors[..., :4]
        factor_mae = (
            (factors - bb["reward_factors"].float()).abs().mean(dim=-1)
            * factor_valid
        ).sum() / factor_denom
        _, _, decomposed_reward = _blended_predicted_rewards(
            out,
            bb["actions_future"][:, :, :2],
            bb["actions_context"][:, -1:, 1],
        )
        decomposed_reward_mae = (
            (decomposed_reward - bb["rewards"].float()).abs()
            * reconstructed_valid
        ).sum() / reconstructed_denom
        blended_reward = 0.5 * scalar_reward + 0.5 * decomposed_reward
        blended_reward_mae = (
            (blended_reward - bb["rewards"].float()).abs()
            * reconstructed_valid
        ).sum() / reconstructed_denom
        cont_targets = 1.0 - bb["dones"].float()
        cont_bce = F.binary_cross_entropy_with_logits(
            out["cont_logits"].float(), cont_targets, reduction="none"
        )
        cont_bce = (cont_bce * transition_valid).sum() / transition_denom
        result[f"wm/{prefix}_scalar_reward_mae"] = float(scalar_reward_mae.cpu())
        result[f"wm/{prefix}_reward_factor_mae"] = float(factor_mae.cpu())
        result[f"wm/{prefix}_terminal_reward_mae"] = float(
            terminal_reward_mae.cpu()
        )
        result[f"wm/{prefix}_reconstructed_reward_mae"] = float(
            decomposed_reward_mae.cpu()
        )
        result[f"wm/{prefix}_blended_reward_mae"] = float(
            blended_reward_mae.cpu()
        )
        result[f"wm/{prefix}_cont_bce"] = float(cont_bce.cpu())
    result["wm/target_scorer_factor_valid_frac"] = float(factor_valid.mean().cpu())
    result["wm/target_scorer_terminal_valid_frac"] = float(
        terminal_valid.mean().cpu()
    )
    return result


def _build_opts(args: argparse.Namespace, mdl: dict, device: torch.device) -> dict:
    """Create and return optimizer + scaler dict. Call once in main(), pass to run_phase_ac."""
    chunk_wm = mdl.get("chunk_world_model")
    if chunk_wm is None:
        raise RuntimeError("online MPPI requires chunk_world_model")
    named_groups = _chunk_online_param_groups(
        chunk_wm,
        str(args.online_update_scope),
    )
    named_dyn = named_groups["world"]
    dyn_params = [p for _, p in named_dyn]
    named_scorer = named_groups["scorer"]
    scorer_params = [p for _, p in named_scorer]
    opts = {
        "dyn_opt": (
            torch.optim.AdamW(
                dyn_params,
                lr=args.world_lr,
                weight_decay=args.world_weight_decay,
            )
            if dyn_params else None
        ),
        # Online adaptation explicitly runs in full FP32. Scaling an FP32 loss
        # provides no benefit and can itself overflow otherwise-finite grads.
        "dyn_sc": GradScaler(enabled=False),
        "dyn_named_params": named_dyn,
        "scorer_opt": None,
        "scorer_named_params": named_scorer,
    }
    if scorer_params:
        opts["scorer_opt"] = torch.optim.AdamW(
            scorer_params,
            lr=args.online_scorer_lr,
            weight_decay=args.world_weight_decay,
        )
    risk_head_live = mdl.get("risk_head_live")
    opts["risk_opt"] = (
        torch.optim.AdamW(
            risk_head_live.parameters(),
            lr=float(args.risk_online_lr),
            weight_decay=1e-4,
        )
        if isinstance(risk_head_live, nn.Module) else None
    )
    return opts


def _dense_rewards_from_factors(
    normalized_factors: torch.Tensor,
    actions: torch.Tensor,
    previous_steer: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct ValeoAction reward from five nonnegative factors."""
    factors = denormalize_reward_factors(normalized_factors.float())
    (
        ego_speed,
        desired_speed,
        lateral_distance,
        angle_difference,
        terminal_penalty,
    ) = factors.unbind(-1)
    r_speed = 1.0 - (ego_speed - desired_speed).abs() / 6.0
    r_position = -lateral_distance / 2.0
    r_rotation = -angle_difference
    steer = actions[..., 1].float()
    prior_steer = torch.cat([previous_steer.float(), steer[:, :-1]], dim=1)
    r_action = torch.where(
        (steer - prior_steer).abs() > 0.01,
        torch.full_like(steer, -0.1),
        torch.zeros_like(steer),
    )
    return r_speed + r_position + r_rotation + r_action - terminal_penalty


def _decode_reward_distribution(
    logits: torch.Tensor,
    centers: torch.Tensor,
) -> torch.Tensor:
    return _symexp(symlog_mean_from_logits(logits.float(), centers))


def _blended_predicted_rewards(
    out: dict[str, torch.Tensor],
    actions: torch.Tensor,
    previous_steer: torch.Tensor,
    reward_factor_kind: str = "valeo",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the fixed 50/50 scalar and decomposed planner reward.

    The decomposed reward rebuilds the environment's reward from the reward-factor head: ValeoAction for
    CARLA (``reward_factor_kind="valeo"``), CAT's replacement rule for MetaDrive (``"cat"``, md_reward.py).
    """
    scalar_reward = _decode_reward_distribution(
        out["reward_logits"], out["reward_centers"]
    )
    if reward_factor_kind == "cat":
        decomposed_reward = md_reward.expected_reward(out["reward_factors"])
    else:
        decomposed_reward = _dense_rewards_from_factors(
            out["reward_factors"], actions, previous_steer
        )
    blended_reward = 0.5 * scalar_reward + 0.5 * decomposed_reward
    return blended_reward, scalar_reward, decomposed_reward


def _online_value_score_weight(args: argparse.Namespace, global_step: int) -> float:
    """Weight of the terminal value in the planner's score: 1 with the frozen stage-2 value ensemble
    (--pretrained_value_scoring), else 0."""
    return 1.0 if bool(getattr(args, "pretrained_value_scoring", False)) else 0.0


def _effective_mppi_cfg(args: argparse.Namespace, cycle: Optional[int] = None) -> dict[str, float | int]:
    """Planner settings as the planner reads them (``cycle`` is unused: the settings are fixed over the run)."""
    k = max(1, int(args.mppi_k))
    num_elites = max(1, int(args.mppi_num_elites))
    mix = max(0.0, float(args.mppi_mixture_coef))
    num_base = int(round(k * mix))
    num_base = max(1, num_base) if mix > 0 else 0
    # The exact frozen-BC sequence is appended to every sampled set. It anchors
    # the elite update and guarantees that MPPI explicitly scores its BC prior.
    total_candidates = max(1, k + num_base + 1)
    num_elites = min(num_elites, total_candidates)
    return {
        "k": int(k),
        "iterations": max(1, int(args.mppi_iterations)),
        "num_elites": int(num_elites),
        "total_candidates": int(total_candidates),
        "elite_frac": float(num_elites) / float(total_candidates),
        "mixture_coef": mix,
        "temperature": float(args.mppi_temperature),
        "momentum": min(1.0, max(0.0, float(args.mppi_momentum))),
        "init_acc_std": max(0.0, float(args.mppi_init_acc_std)),
        "init_steer_std": max(0.0, float(args.mppi_init_steer_std)),
        "min_acc_std": max(0.0, float(args.mppi_min_acc_std)),
        "min_steer_std": max(0.0, float(args.mppi_min_steer_std)),
        "base_acc_std": max(0.0, float(args.mppi_base_acc_std)),
        "base_steer_std": max(0.0, float(args.mppi_base_steer_std)),
        "smooth_penalty": float(args.mppi_smooth_penalty),
    }


def _mppi_cfg_log_payload(cfg: dict[str, float | int]) -> dict[str, float | int]:
    return {
        "mppi/effective_k": int(cfg["k"]),
        "mppi/effective_iterations": int(cfg["iterations"]),
        "mppi/effective_num_elites": int(cfg["num_elites"]),
        "mppi/effective_total_candidates": int(cfg["total_candidates"]),
        "mppi/effective_elite_frac": float(cfg["elite_frac"]),
        "mppi/effective_mixture_coef": float(cfg["mixture_coef"]),
        "mppi/effective_init_acc_std": float(cfg["init_acc_std"]),
        "mppi/effective_init_steer_std": float(cfg["init_steer_std"]),
        "mppi/effective_min_acc_std": float(cfg["min_acc_std"]),
        "mppi/effective_min_steer_std": float(cfg["min_steer_std"]),
        "mppi/effective_base_acc_std": float(cfg["base_acc_std"]),
        "mppi/effective_base_steer_std": float(cfg["base_steer_std"]),
    }


def _bound_mppi_action_sequences(actions: torch.Tensor) -> torch.Tensor:
    """Apply only the normalized physical action bounds used by CARLA."""
    return actions.clamp(-0.999, 0.999)


def _sample_mppi_action_candidates(
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    bc_policy_actions: torch.Tensor,
    num_samples: int,
    num_base: int,
    base_acc_std: float,
    base_steer_std: float,
    fixed_bc_candidates: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample around the MPPI mean plus a frozen-BC proposal mixture.

    ``fixed_bc_candidates`` lets the controller reuse the same noised BC
    trajectories across MPPI iterations, matching SimDist's proposal mixture.
    The final candidate is always the exact frozen offline-stage BC sequence.
    """
    B, H, A = mean.shape
    noise = torch.randn(B, num_samples, H, A, device=mean.device, dtype=mean.dtype)
    candidates = _bound_mppi_action_sequences(
        mean[:, None] + noise * std[:, None]
    )
    parts = [candidates]
    if num_base > 0:
        if fixed_bc_candidates is None:
            base_std = torch.zeros(A, device=mean.device, dtype=mean.dtype)
            base_std[0] = float(base_acc_std)
            if A > 1:
                base_std[1] = float(base_steer_std)
            base_noise = torch.randn(
                B, num_base, H, A,
                device=mean.device,
                dtype=mean.dtype,
            ) * base_std.view(1, 1, 1, A)
            fixed_bc_candidates = _bound_mppi_action_sequences(
                bc_policy_actions[:, None] + base_noise
            )
        expected = (B, num_base, H, A)
        if tuple(fixed_bc_candidates.shape) != expected:
            raise ValueError(
                "fixed BC candidate shape mismatch: "
                f"got {tuple(fixed_bc_candidates.shape)}, expected {expected}"
            )
        parts.append(fixed_bc_candidates)

    exact_bc = bc_policy_actions.clamp(-0.999, 0.999)[:, None]
    parts.append(exact_bc)
    return torch.cat(parts, dim=1).contiguous()


def _mppi_score_candidates(
    *,
    mdl: dict,
    z_ctx: torch.Tensor,
    ctx_act: torch.Tensor,
    task_ids_ctx: torch.Tensor,
    state_ctx: Optional[torch.Tensor],
    candidates: torch.Tensor,
    args: argparse.Namespace,
    mppi_cfg: dict[str, float | int],
    device: torch.device,
    policy_timer: Optional[_PolicySectionTimer] = None,
    context_memory: Optional[torch.Tensor] = None,
    planning_context: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll out candidates with live dynamics and score with stable target heads."""
    chunk_wm = mdl.get("chunk_world_model")
    if chunk_wm is None:
        raise RuntimeError("MPPI online loop requires a loaded chunk_world_model; old denoising fallback is disabled")
    B, K, H, A = candidates.shape
    z_source = z_ctx if planning_context is None else planning_context
    z_rep = (
        z_source[:, None]
        .expand(B, K, *z_source.shape[1:])
        .reshape(B * K, *z_source.shape[1:])
        .contiguous()
    )
    act_rep = (
        ctx_act[:, None]
        .expand(B, K, *ctx_act.shape[1:])
        .reshape(B * K, *ctx_act.shape[1:])
        .contiguous()
    )
    task_rep = task_ids_ctx[:, None].expand(B, K).reshape(B * K).contiguous()
    state_rep = None
    if state_ctx is not None:
        state_rep = (
            state_ctx[:, None]
            .expand(B, K, *state_ctx.shape[1:])
            .reshape(B * K, *state_ctx.shape[1:])
            .contiguous()
        )
    flat_actions = candidates.reshape(B * K, H, A).contiguous()
    expanded_memory = None
    if context_memory is not None:
        if int(context_memory.shape[0]) != B:
            raise ValueError(
                f"MPPI context-memory batch {int(context_memory.shape[0])} != {B}"
            )
        expanded_memory = (
            context_memory[:, None]
            .expand(B, K, *context_memory.shape[1:])
            .reshape(B * K, *context_memory.shape[1:])
            .contiguous()
        )
    model_action_dim = int(getattr(chunk_wm, "model_action_dim", 16))
    fut_actions = torch.zeros(
        B * K,
        H,
        model_action_dim,
        device=device,
        dtype=flat_actions.dtype,
    )
    fut_actions[:, :, :A] = flat_actions
    if policy_timer is not None:
        policy_timer.mark("policy_expand_s")
    # Candidate scoring dominates collection time. Keep master weights and
    # return accumulation in FP32, but run the transformer/scorer forward in
    # BF16 where available and FP16 on pre-Ampere CUDA devices.
    use_mixed_precision = device.type == "cuda"
    inference_dtype = (
        torch.bfloat16
        if use_mixed_precision and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    with torch.amp.autocast(
        device_type=device.type,
        dtype=inference_dtype,
        enabled=use_mixed_precision,
    ):
        out = chunk_wm(
            z_rep,
            act_rep,
            fut_actions,
            task_rep,
            compute_policy=False,
            scorer_modules=mdl.get("target_scorers"),
            state_context=state_rep,
            context_memory=expanded_memory,
            planning_context=(z_rep if planning_context is not None else None),
            decode_latents=False,
        )
    if policy_timer is not None:
        policy_timer.mark("policy_model_s")
    rewards, _, _ = _blended_predicted_rewards(
        out, flat_actions, act_rep[:, -1:, 1],
        reward_factor_kind=str(getattr(chunk_wm, "reward_factor_kind", "valeo")),
    )
    continuations = torch.sigmoid(out["cont_logits"].float()).clamp(0.0, 1.0)
    discounts = torch.pow(
        torch.full((H,), float(args.gamma), device=device, dtype=rewards.dtype),
        torch.arange(H, device=device, dtype=rewards.dtype),
    )
    survival_before = torch.cat(
        [
            torch.ones(
                continuations.shape[0], 1,
                device=continuations.device,
                dtype=continuations.dtype,
            ),
            torch.cumprod(continuations[:, :-1], dim=1),
        ],
        dim=1,
    )
    reward_returns = (rewards * discounts * survival_before).sum(dim=1)
    target_value_head = mdl.get("target_value_head")
    value_weight = float(mdl.get("value_score_weight", 0.0))
    terminal_values = torch.zeros_like(reward_returns)
    if value_weight > 0.0 and target_value_head is not None:
        # Terminal value: the mean over the value heads.
        value_logits_all, value_centers = value_ensemble_logits(
            target_value_head, out["value_features"][:, -1:]
        )
        value_mean, _ = value_ensemble_stats(value_logits_all, value_centers)
        terminal_values = value_mean[:, 0]
    terminal_survival = torch.prod(continuations, dim=1)
    returns = reward_returns + (
        value_weight
        * (float(args.gamma) ** H)
        * terminal_survival
        * terminal_values
    )
    returns = returns.reshape(B, K)
    rewards = rewards.reshape(B, K, H)

    # Steering smoothness is already represented by the environment's exact
    # r_action term above; adding another planner-only penalty would optimize a
    # reward different from CARLA's.
    risk_head = mdl.get("risk_head")
    risk_weight = float(mdl.get("risk_weight", 0.0) or 0.0)
    if risk_head is not None and risk_weight > 0.0:
        # Same term as _FixedShapeMPPICore._score_candidates, for the eager path.
        penalty = risk_head.penalty(z_rep, out["h"]).reshape(B, K)
        returns = returns - risk_weight * penalty.to(dtype=returns.dtype)
    scores = returns
    _assert_finite_tensor("mppi/chunk_scores", scores)
    if policy_timer is not None:
        policy_timer.mark("policy_score_s")
    return scores, returns, rewards, terminal_values.reshape(B, K)


class _FixedShapeMPPICore(nn.Module):
    """Tensor-only fixed-shape MPPI update suitable for ``torch.compile``.

    Context encoding and the frozen BC proposal are computed once outside this
    module. Candidate construction, chunk scoring, elite selection, and every
    MPPI refinement iteration stay in one graph. Random normal tensors are
    explicit inputs so CUDA graph replay receives fresh samples on every call.
    """

    def __init__(
        self,
        chunk_world_model: ChunkWorldModel,
        target_scorers: Optional[nn.ModuleDict],
        target_value_head: Optional[nn.Module],
        *,
        horizon: int,
        action_dim: int,
        num_samples: int,
        num_base: int,
        num_elites: int,
        iterations: int,
        gamma: float,
        temperature: float,
        momentum: float,
        min_acc_std: float,
        min_steer_std: float,
        base_acc_std: float,
        base_steer_std: float,
        risk_head: Optional[nn.Module] = None,
        risk_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.chunk_world_model = chunk_world_model
        # Learned risk head, registered as a submodule so torch.compile traces it inside the same graph;
        # the weight is a buffer so the graph input tuple is unchanged.
        self.risk_head = risk_head
        self.register_buffer(
            "risk_weight", torch.tensor(float(risk_weight), dtype=torch.float32), persistent=False
        )
        self.target_scorers = target_scorers
        self.target_value_head = target_value_head
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.num_samples = int(num_samples)
        self.num_base = int(num_base)
        self.num_elites = int(num_elites)
        self.iterations = int(iterations)
        self.temperature = float(temperature)
        self.momentum = float(momentum)
        self.model_action_dim = int(chunk_world_model.model_action_dim)
        self.use_states = bool(chunk_world_model.use_states)

        discounts = torch.pow(
            torch.full((self.horizon,), float(gamma), dtype=torch.float32),
            torch.arange(self.horizon, dtype=torch.float32),
        )
        min_std = torch.zeros(self.action_dim, dtype=torch.float32)
        min_std[0] = float(min_acc_std)
        base_std = torch.zeros(self.action_dim, dtype=torch.float32)
        base_std[0] = float(base_acc_std)
        if self.action_dim > 1:
            min_std[1] = float(min_steer_std)
            base_std[1] = float(base_steer_std)
        self.register_buffer("discounts", discounts, persistent=False)
        self.register_buffer(
            "terminal_discount",
            torch.tensor(float(gamma) ** self.horizon, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "min_std", min_std.view(1, 1, self.action_dim), persistent=False
        )
        self.register_buffer(
            "base_std", base_std.view(1, 1, 1, self.action_dim), persistent=False
        )

    def _score_candidates(
        self,
        planning_context: torch.Tensor,
        actions_context: torch.Tensor,
        task_ids: torch.Tensor,
        state_context: torch.Tensor,
        context_memory: torch.Tensor,
        candidates: torch.Tensor,
        value_score_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, H, A = candidates.shape
        z_rep = (
            planning_context[:, None]
            .expand(B, K, *planning_context.shape[1:])
            .reshape(B * K, *planning_context.shape[1:])
            .contiguous()
        )
        act_rep = (
            actions_context[:, None]
            .expand(B, K, *actions_context.shape[1:])
            .reshape(B * K, *actions_context.shape[1:])
            .contiguous()
        )
        task_rep = task_ids[:, None].expand(B, K).reshape(B * K).contiguous()
        memory_rep = (
            context_memory[:, None]
            .expand(B, K, *context_memory.shape[1:])
            .reshape(B * K, *context_memory.shape[1:])
            .contiguous()
        )
        state_rep = None
        if self.use_states:
            state_rep = (
                state_context[:, None]
                .expand(B, K, *state_context.shape[1:])
                .reshape(B * K, *state_context.shape[1:])
                .contiguous()
            )

        flat_actions = candidates.reshape(B * K, H, A).contiguous()
        future_actions = torch.zeros(
            B * K,
            H,
            self.model_action_dim,
            device=candidates.device,
            dtype=candidates.dtype,
        )
        future_actions[:, :, :A] = flat_actions
        out = self.chunk_world_model(
            z_rep,
            act_rep,
            future_actions,
            task_rep,
            compute_policy=False,
            scorer_modules=self.target_scorers,
            state_context=state_rep,
            context_memory=memory_rep,
            planning_context=z_rep,
            decode_latents=False,
        )

        rewards, _, _ = _blended_predicted_rewards(
            out, flat_actions, act_rep[:, -1:, 1],
            reward_factor_kind=str(getattr(self.chunk_world_model, "reward_factor_kind", "valeo")),
        )
        continuations = torch.sigmoid(out["cont_logits"].float()).clamp(0.0, 1.0)
        survival_before = torch.cat(
            [
                torch.ones_like(continuations[:, :1]),
                torch.cumprod(continuations[:, :-1], dim=1),
            ],
            dim=1,
        )
        reward_returns = (
            rewards * self.discounts.to(dtype=rewards.dtype) * survival_before
        ).sum(dim=1)

        terminal_values = torch.zeros_like(reward_returns)
        if self.target_value_head is not None:
            value_logits_all, value_centers = value_ensemble_logits(
                self.target_value_head, out["value_features"][:, -1:]
            )
            value_mean, _ = value_ensemble_stats(value_logits_all, value_centers)
            terminal_values = value_mean[:, 0]
        terminal_survival = torch.prod(continuations, dim=1)
        returns = reward_returns + (
            value_score_weight.to(dtype=reward_returns.dtype)
            * self.terminal_discount.to(dtype=reward_returns.dtype)
            * terminal_survival
            * terminal_values
        )
        if self.risk_head is not None:
            # P(recorded safety event by imagined step k), averaged over the horizon.
            learned = self.risk_head.penalty(z_rep, out["h"])
            returns = returns - self.risk_weight.to(dtype=returns.dtype) * learned.to(dtype=returns.dtype)
        returns = returns.reshape(B, K)
        return returns, rewards.reshape(B, K, H)

    def forward(
        self,
        planning_context: torch.Tensor,
        actions_context: torch.Tensor,
        task_ids: torch.Tensor,
        state_context: torch.Tensor,
        context_memory: torch.Tensor,
        bc_policy_actions: torch.Tensor,
        initial_mean: torch.Tensor,
        initial_std: torch.Tensor,
        sample_noise: torch.Tensor,
        base_noise: torch.Tensor,
        value_score_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        mean = initial_mean
        std = initial_std
        fixed_bc_candidates = _bound_mppi_action_sequences(
            bc_policy_actions[:, None] + base_noise * self.base_std
        )
        fixed_parts = [fixed_bc_candidates]
        fixed_parts.append(bc_policy_actions[:, None])
        fixed_candidates = torch.cat(fixed_parts, dim=1)

        best_scores = torch.zeros(
            mean.shape[0], device=mean.device, dtype=torch.float32
        )
        best_returns = torch.zeros_like(best_scores)
        bc_scores = torch.zeros_like(best_scores)
        elite_weighted_scores = torch.zeros_like(best_scores)
        best_candidate_sequences = mean
        visual_candidate_sequences = mean[:, None]

        for iteration in range(self.iterations):
            sampled = _bound_mppi_action_sequences(
                mean[:, None] + sample_noise[iteration] * std[:, None]
            )
            candidates = torch.cat([sampled, fixed_candidates], dim=1).contiguous()
            scores, _rewards = self._score_candidates(
                planning_context,
                actions_context,
                task_ids,
                state_context,
                context_memory,
                candidates,
                value_score_weight,
            )
            elite_scores, elite_idx = torch.topk(
                scores, self.num_elites, dim=1
            )
            elite_actions = candidates.gather(
                1,
                elite_idx[:, :, None, None].expand(
                    -1, -1, self.horizon, self.action_dim
                ),
            )
            centered = elite_scores - elite_scores.max(dim=1, keepdim=True).values
            weights = torch.softmax(self.temperature * centered, dim=1)
            new_mean = (
                weights[:, :, None, None] * elite_actions
            ).sum(dim=1)
            new_mean = _bound_mppi_action_sequences(new_mean)
            new_std = (
                weights[:, :, None, None]
                * (elite_actions - new_mean[:, None]).pow(2)
            ).sum(dim=1).sqrt().clamp_min(self.min_std)
            mean = self.momentum * mean + (1.0 - self.momentum) * new_mean
            mean = _bound_mppi_action_sequences(mean)
            std = new_std

            best_scores = elite_scores[:, 0]
            best_returns = scores.gather(1, elite_idx[:, :1]).squeeze(1)
            bc_scores = scores[:, -1]
            elite_weighted_scores = (weights * elite_scores).sum(dim=1)
            best_candidate_sequences = candidates.gather(
                1,
                elite_idx[:, :1, None, None].expand(
                    -1, -1, self.horizon, self.action_dim
                ),
            ).squeeze(1)
            visual_candidate_sequences = candidates[:, : min(24, candidates.shape[1])]

        return (
            mean,
            std,
            best_scores,
            best_returns,
            bc_scores,
            elite_weighted_scores,
            best_candidate_sequences,
            visual_candidate_sequences,
        )


def _fixed_mppi_runtime(
    mdl: dict,
    args: argparse.Namespace,
    mppi_cfg: dict[str, float | int],
    device: torch.device,
) -> Optional[dict]:
    """Create and cache the eager/compiled fixed-shape MPPI core."""
    if not bool(getattr(args, "compile_mppi", False)):
        return None
    if device.type != "cuda":
        warnings.warn(
            "MPPI torch.compile was requested, but the active device is "
            f"{device}; using eager MPPI.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    existing = mdl.get("_fixed_mppi_runtime")
    if isinstance(existing, dict):
        return existing

    chunk_wm = mdl.get("chunk_world_model")
    if not isinstance(chunk_wm, ChunkWorldModel):
        warnings.warn(
            "MPPI torch.compile was requested, but chunk_world_model is not a "
            "ChunkWorldModel; using eager MPPI.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    num_samples = int(mppi_cfg["k"])
    num_base = int(round(num_samples * float(mppi_cfg["mixture_coef"])))
    num_base = max(1, num_base) if float(mppi_cfg["mixture_coef"]) > 0 else 0
    total_candidates = num_samples + num_base + 1
    num_elites = min(int(mppi_cfg["num_elites"]), total_candidates)

    def _core(m: dict) -> _FixedShapeMPPICore:
        return _FixedShapeMPPICore(
            m["chunk_world_model"],
            m.get("target_scorers"),
            m.get("target_value_head"),
            horizon=int(args.horizon),
            action_dim=int(args.action_dim),
            num_samples=num_samples,
            num_base=num_base,
            num_elites=num_elites,
            iterations=int(mppi_cfg["iterations"]),
            gamma=float(args.gamma),
            temperature=float(mppi_cfg["temperature"]),
            momentum=float(mppi_cfg["momentum"]),
            min_acc_std=float(mppi_cfg["min_acc_std"]),
            min_steer_std=float(mppi_cfg["min_steer_std"]),
            base_acc_std=float(mppi_cfg["base_acc_std"]),
            base_steer_std=float(mppi_cfg["base_steer_std"]),
            risk_head=m.get("risk_head"),
            risk_weight=float(m.get("risk_weight", 0.0) or 0.0),
        )

    eager_core = _core(mdl).to(device).eval()
    compile_error = None
    try:
        compiled_core = torch.compile(
            eager_core,
            mode=str(getattr(args, "mppi_compile_mode", "reduce-overhead")),
            fullgraph=True,
            dynamic=False,
        )
    except Exception as exc:
        compiled_core = None
        compile_error = exc
    runtime = {
        "eager": eager_core,
        "compiled": compiled_core,
        "compile_ready": False,
        "compile_failed": compile_error is not None,
        "compile_seconds": 0.0,
        "num_samples": num_samples,
        "num_base": num_base,
        "iterations": int(mppi_cfg["iterations"]),
    }
    mdl["_fixed_mppi_runtime"] = runtime
    if compile_error is not None:
        warnings.warn(
            "Failed to create the full MPPI torch.compile wrapper; using "
            f"eager MPPI. {type(compile_error).__name__}: {compile_error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return runtime
    print(
        "[online_loop] Fixed-shape full MPPI compilation enabled: "
        f"K={num_samples}, base={num_base}, total={total_candidates}, "
        f"elites={num_elites}, iterations={int(mppi_cfg['iterations'])}, "
        f"mode={getattr(args, 'mppi_compile_mode', 'reduce-overhead')}"
    )
    return runtime


def _run_fixed_mppi_core(
    runtime: dict,
    inputs: tuple[torch.Tensor, ...],
) -> tuple[tuple[torch.Tensor, ...], bool, float]:
    """Run compiled MPPI, falling back only after verifying eager execution."""
    compiled = runtime.get("compiled")
    if compiled is None:
        return runtime["eager"](*inputs), False, 0.0

    first_compile = not bool(runtime.get("compile_ready", False))
    if first_compile:
        print(
            "[online_loop] Compiling the full MPPI CUDA graph now. The first "
            "call can take several minutes on Turing GPUs; do not interrupt it."
        )
    started = time.perf_counter()
    try:
        outputs = compiled(*inputs)
    except Exception as compile_exc:
        try:
            outputs = runtime["eager"](*inputs)
        except Exception:
            raise compile_exc
        runtime["compiled"] = None
        runtime["compile_failed"] = True
        warnings.warn(
            "Full MPPI torch.compile failed during graph execution; verified "
            f"eager fallback will be used. {type(compile_exc).__name__}: "
            f"{compile_exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return outputs, False, 0.0

    compile_seconds = 0.0
    if first_compile:
        if inputs[0].device.type == "cuda":
            torch.cuda.synchronize(inputs[0].device)
        compile_seconds = time.perf_counter() - started
        runtime["compile_ready"] = True
        runtime["compile_seconds"] = float(compile_seconds)
        print(
            "[online_loop] Full MPPI graph compiled successfully in "
            f"{compile_seconds:.1f}s; subsequent calls reuse this graph."
        )
    return outputs, True, compile_seconds


@torch.inference_mode()
def _mppi_plan_actions(
    *,
    mdl: dict,
    z_ctx: torch.Tensor,
    ctx_act: torch.Tensor,
    task_ids_ctx: torch.Tensor,
    state_ctx: Optional[torch.Tensor],
    args: argparse.Namespace,
    mppi_cfg: Optional[dict[str, float | int]] = None,
    device: torch.device,
    states: Optional[list[dict]] = None,
    policy_timer: Optional[_PolicySectionTimer] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SimDist-style MPPI controller over the chunk world model."""
    chunk_wm = mdl.get("chunk_world_model")
    if chunk_wm is None:
        raise RuntimeError("MPPI planning requires chunk_world_model")
    B = int(z_ctx.shape[0])
    H = int(args.horizon)
    A = int(args.action_dim)
    if mppi_cfg is None:
        mppi_cfg = _effective_mppi_cfg(args, cycle=None)
    frozen_prior = mdl.get("bc_policy_prior")
    use_mixed_precision = device.type == "cuda"
    inference_dtype = (
        torch.bfloat16
        if use_mixed_precision and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    with torch.amp.autocast(
        device_type=device.type,
        dtype=inference_dtype,
        enabled=use_mixed_precision,
    ):
        planning_context = (
            chunk_wm.compress_latents(z_ctx)
            if hasattr(chunk_wm, "compress_latents")
            else z_ctx
        )
        context_memory = None
        if hasattr(chunk_wm, "encode_context"):
            context_memory = chunk_wm.encode_context(
                z_ctx.float(),
                ctx_act.float(),
                task_ids_ctx,
                state_context=state_ctx.float() if state_ctx is not None else None,
                planning_context=planning_context,
            )
        bc_mean_pre, bc_log_std = _chunk_policy_mean_logstd(
            chunk_wm,
            z_ctx,
            ctx_act,
            task_ids_ctx,
            action_dim=A,
            horizon=H,
            log_std_min=float(mdl.get("policy_log_std_min", -5.0)),
            log_std_max=float(mdl.get("policy_log_std_max", 1.0)),
            state_ctx=state_ctx,
            policy_modules=(
                frozen_prior if isinstance(frozen_prior, nn.ModuleDict) else None
            ),
            context_memory=context_memory,
        )
    bc_policy_actions = torch.tanh(bc_mean_pre[:, :H]).clamp(-0.999, 0.999).contiguous()
    if policy_timer is not None:
        policy_timer.mark("policy_prior_s")

    # MPPI starts from frozen offline-stage BC and then carries its shifted solution
    # forward independently (--no-mppi_warm_start: every step starts from BC).
    mean = bc_policy_actions.clone()
    if states is not None and bool(getattr(args, "mppi_warm_start", True)):
        for i, st in enumerate(states):
            prev = st.get("mppi_mean")
            if isinstance(prev, torch.Tensor) and tuple(prev.shape) == (H, A):
                shifted = torch.roll(prev.to(device=device, dtype=mean.dtype), shifts=-1, dims=0)
                shifted[-1] = bc_policy_actions[i, -1]
                mean[i] = _bound_mppi_action_sequences(shifted.unsqueeze(0))[0]

    base_std = torch.zeros(A, device=device, dtype=mean.dtype)
    base_std[0] = float(mppi_cfg["init_acc_std"])
    if A > 1:
        base_std[1] = float(mppi_cfg["init_steer_std"])
    std = base_std.view(1, 1, A).expand(B, H, A).clone()
    min_std = torch.zeros_like(base_std)
    min_std[0] = float(mppi_cfg["min_acc_std"])
    if A > 1:
        min_std[1] = float(mppi_cfg["min_steer_std"])
    min_std = min_std.view(1, 1, A)

    num_samples = max(1, int(mppi_cfg["k"]))
    mix = max(0.0, float(mppi_cfg["mixture_coef"]))
    num_base = int(round(num_samples * mix))
    num_base = max(1, num_base) if mix > 0 else 0
    num_elites = max(1, int(mppi_cfg["num_elites"]))
    temperature = float(mppi_cfg["temperature"])
    momentum = min(1.0, max(0.0, float(mppi_cfg["momentum"])))

    runtime = _fixed_mppi_runtime(mdl, args, mppi_cfg, device)
    if runtime is not None:
        # The candidate noise is a graph input.
        sample_noise = torch.randn(
            int(runtime["iterations"]), B, int(runtime["num_samples"]), H, A,
            device=device,
            dtype=mean.dtype,
        )
        base_noise = torch.randn(
            B,
            int(runtime["num_base"]),
            H,
            A,
            device=device,
            dtype=mean.dtype,
        )
        state_input = state_ctx
        if state_input is None:
            state_input = torch.empty(
                B,
                z_ctx.shape[1],
                0,
                device=device,
                dtype=z_ctx.dtype,
            )
        if context_memory is None:
            raise RuntimeError("compiled MPPI requires candidate-invariant context memory")
        if policy_timer is not None:
            policy_timer.mark("policy_candidate_s")
        core_inputs = (
            planning_context,
            ctx_act,
            task_ids_ctx,
            state_input,
            context_memory,
            bc_policy_actions,
            mean,
            std,
            sample_noise,
            base_noise,
            torch.as_tensor(
                float(mdl.get("value_score_weight", 0.0)),
                device=device,
                dtype=torch.float32,
            ),
        )
        with torch.amp.autocast(
            device_type=device.type,
            dtype=inference_dtype,
            enabled=use_mixed_precision,
        ):
            (
                mean,
                std,
                best_scores,
                best_returns,
                bc_policy_scores,
                elite_weighted_scores,
                best_candidate_sequences,
                visual_candidate_sequences,
            ), used_compiled_graph, compile_seconds = _run_fixed_mppi_core(
                runtime, core_inputs
            )
        _assert_finite_tensor("mppi/fixed_mean", mean)
        _assert_finite_tensor("mppi/fixed_std", std)
        _assert_finite_tensor("mppi/fixed_best_scores", best_scores)
        if policy_timer is not None:
            policy_timer.mark("policy_model_s")

        selected_action_sequences = mean
        elite_vs_bc = elite_weighted_scores - bc_policy_scores
        if states is not None:
            for i, st in enumerate(states):
                st["mppi_mean"] = mean[i].detach().cpu()
                st["mppi_std"] = std[i].detach().cpu()
                st["bc_action_seq"] = bc_policy_actions[i].detach().cpu()
                st["mppi_action_seq"] = selected_action_sequences[i].detach().cpu()
                st["mppi_elite_weighted_vs_bc_score"] = float(
                    elite_vs_bc[i].detach().cpu()
                )
                st["mppi_best_vs_bc_score"] = float(
                    (best_scores[i] - bc_policy_scores[i]).detach().cpu()
                )
                st["mppi_best_candidate_seq"] = best_candidate_sequences[i].detach().cpu()
                st["mppi_candidate_seqs"] = visual_candidate_sequences[i].detach().cpu()
        action = selected_action_sequences[:, 0]
        metrics = {
            "mppi/score_best_mean": float(best_scores.mean().detach().cpu()),
            "mppi/return_best_mean": float(best_returns.mean().detach().cpu()),
            "mppi/bc_policy_score_mean": float(bc_policy_scores.mean().detach().cpu()),
            "mppi/best_vs_bc_score_mean": float(
                (best_scores - bc_policy_scores).mean().detach().cpu()
            ),
            "mppi/elite_weighted_score_mean": float(
                elite_weighted_scores.mean().detach().cpu()
            ),
            "mppi/elite_weighted_vs_bc_score_mean": float(
                elite_vs_bc.mean().detach().cpu()
            ),
            "mppi/action_acc_mean": float(action[:, 0].mean().detach().cpu()),
            "mppi/action_acc_std": (
                float(action[:, 0].std(unbiased=False).detach().cpu())
                if B > 1 else 0.0
            ),
            "mppi/action_steer_mean": float(
                action[:, min(1, A - 1)].mean().detach().cpu()
            ),
            "mppi/action_steer_std": (
                float(
                    action[:, min(1, A - 1)]
                    .std(unbiased=False)
                    .detach()
                    .cpu()
                )
                if B > 1 else 0.0
            ),
            "mppi/compiled_graph": float(used_compiled_graph),
            "mppi/compile_seconds": float(compile_seconds),
        }
        metrics.update(
            {k: float(v) for k, v in _mppi_cfg_log_payload(mppi_cfg).items()}
        )
        if policy_timer is not None:
            policy_timer.mark("policy_finalize_s")
        return action, metrics

    fixed_bc_candidates = None
    if num_base > 0:
        bc_std = torch.zeros(A, device=device, dtype=mean.dtype)
        bc_std[0] = float(mppi_cfg["base_acc_std"])
        if A > 1:
            bc_std[1] = float(mppi_cfg["base_steer_std"])
        bc_noise = torch.randn(
            B, num_base, H, A,
            device=device,
            dtype=mean.dtype,
        ) * bc_std.view(1, 1, 1, A)
        fixed_bc_candidates = _bound_mppi_action_sequences(
            bc_policy_actions[:, None] + bc_noise
        )

    best_scores = None
    best_returns = None
    best_candidate_sequences = None
    visual_candidate_sequences = None
    bc_policy_scores = None
    elite_weighted_scores = None
    for _iter in range(max(1, int(mppi_cfg["iterations"]))):
        candidates = _sample_mppi_action_candidates(
            mean=mean,
            std=std,
            bc_policy_actions=bc_policy_actions,
            num_samples=num_samples,
            num_base=num_base,
            base_acc_std=float(mppi_cfg["base_acc_std"]),
            base_steer_std=float(mppi_cfg["base_steer_std"]),
            fixed_bc_candidates=fixed_bc_candidates,
        )
        if policy_timer is not None:
            policy_timer.mark("policy_candidate_s")
        scores, returns, _rewards, _ = _mppi_score_candidates(
            mdl=mdl,
            z_ctx=z_ctx,
            ctx_act=ctx_act,
            task_ids_ctx=task_ids_ctx,
            state_ctx=state_ctx,
            candidates=candidates,
            args=args,
            mppi_cfg=mppi_cfg,
            device=device,
            policy_timer=policy_timer,
            context_memory=context_memory,
            planning_context=planning_context,
        )
        K_total = int(candidates.shape[1])
        E = min(num_elites, K_total)
        elite_scores, elite_idx = torch.topk(scores, E, dim=1)
        elite_actions = candidates.gather(
            1,
            elite_idx[:, :, None, None].expand(-1, -1, H, A),
        )
        centered = elite_scores - elite_scores.max(dim=1, keepdim=True).values
        weights = torch.softmax(temperature * centered, dim=1)
        # The exact frozen BC sequence is always the final candidate.
        bc_policy_scores = scores[:, -1]
        elite_weighted_scores = (weights * elite_scores).sum(dim=1)
        new_mean = (weights[:, :, None, None] * elite_actions).sum(dim=1)
        new_mean = _bound_mppi_action_sequences(new_mean)
        new_std = (
            weights[:, :, None, None] * (elite_actions - new_mean[:, None]).pow(2)
        ).sum(dim=1).sqrt().clamp_min(min_std)
        mean = momentum * mean + (1.0 - momentum) * new_mean
        mean = _bound_mppi_action_sequences(mean)
        std = new_std
        best_scores = elite_scores[:, 0]
        best_returns = returns.gather(1, elite_idx[:, :1]).squeeze(1)
        best_candidate_sequences = candidates.gather(
            1,
            elite_idx[:, :1, None, None].expand(-1, -1, H, A),
        ).squeeze(1)
        visual_candidate_sequences = candidates[:, : min(24, K_total)]
        if policy_timer is not None:
            policy_timer.mark("policy_elite_s")

    if (
        best_candidate_sequences is None
        or best_scores is None
        or bc_policy_scores is None
        or elite_weighted_scores is None
    ):
        raise RuntimeError("MPPI requires at least one planning iteration")
    # SimDist executes the optimized distribution mean instead of one noisy
    # top-ranked sample.
    selected_action_sequences = mean
    elite_vs_bc = elite_weighted_scores - bc_policy_scores
    if states is not None:
        for i, st in enumerate(states):
            st["mppi_mean"] = mean[i].detach().cpu()
            st["mppi_std"] = std[i].detach().cpu()
            st["bc_action_seq"] = bc_policy_actions[i].detach().cpu()
            st["mppi_action_seq"] = selected_action_sequences[i].detach().cpu()
            st["mppi_elite_weighted_vs_bc_score"] = float(
                elite_vs_bc[i].detach().cpu()
            )
            st["mppi_best_vs_bc_score"] = float(
                (best_scores[i] - bc_policy_scores[i]).detach().cpu()
            )
            st["mppi_best_candidate_seq"] = (
                best_candidate_sequences[i].detach().cpu()
                if best_candidate_sequences is not None else None
            )
            st["mppi_candidate_seqs"] = (
                visual_candidate_sequences[i].detach().cpu()
                if visual_candidate_sequences is not None else None
            )
    action = selected_action_sequences[:, 0]
    metrics = {
        "mppi/score_best_mean": float(best_scores.mean().detach().cpu()) if best_scores is not None else 0.0,
        "mppi/return_best_mean": float(best_returns.mean().detach().cpu()) if best_returns is not None else 0.0,
        "mppi/bc_policy_score_mean": float(bc_policy_scores.mean().detach().cpu()),
        "mppi/best_vs_bc_score_mean": float((best_scores - bc_policy_scores).mean().detach().cpu()),
        "mppi/elite_weighted_score_mean": float(elite_weighted_scores.mean().detach().cpu()),
        "mppi/elite_weighted_vs_bc_score_mean": float(elite_vs_bc.mean().detach().cpu()),
        "mppi/action_acc_mean": float(action[:, 0].mean().detach().cpu()),
        "mppi/action_acc_std": float(action[:, 0].std(unbiased=False).detach().cpu()) if B > 1 else 0.0,
        "mppi/action_steer_mean": float(action[:, min(1, A - 1)].mean().detach().cpu()),
        "mppi/action_steer_std": float(action[:, min(1, A - 1)].std(unbiased=False).detach().cpu()) if B > 1 else 0.0,
    }
    metrics.update({k: float(v) for k, v in _mppi_cfg_log_payload(mppi_cfg).items()})
    if policy_timer is not None:
        policy_timer.mark("policy_finalize_s")
    return action, metrics


@torch.no_grad()
def _obs_seq_to_spatial_latents(
    args: argparse.Namespace,
    mdl: dict,
    obs_seq: torch.Tensor,
    device: torch.device,
    observation_state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if _chunk_uses_ppo_observation(mdl):
        if observation_state is None:
            raise RuntimeError(
                "ROACH PPO observations require aligned observation_state"
            )
        expected_state_shape = (*obs_seq.shape[:2], 6)
        if tuple(observation_state.shape) != expected_state_shape:
            raise RuntimeError(
                "ROACH PPO observation/state sequence mismatch: "
                f"obs={tuple(obs_seq.shape)}, state={tuple(observation_state.shape)}, "
                f"expected_state={expected_state_shape}"
            )
        ppo_obs = obs_seq.to(device, non_blocking=True)
        if is_packed_ppo_birdview(ppo_obs):
            ppo_obs = unpack_ppo_birdview(ppo_obs)
        elif tuple(ppo_obs.shape[-3:]) != (15, 192, 192):
            raise RuntimeError(
                "ROACH PPO replay observations must be packed (3,192,192) or "
                f"dense (15,192,192), got {tuple(ppo_obs.shape)}"
            )
        return mdl["chunk_world_model"].encode_ppo_observations(
            ppo_obs,
            observation_state.to(device, non_blocking=True).float(),
        ).detach()
    raise RuntimeError("online adaptation reads ROACH PPO observations")


def _build_chunk_supervised_batch(
    args: argparse.Namespace,
    mdl: dict,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    obs = batch["obs"]
    act = batch["act"].to(device, non_blocking=True).float().clamp(-1.0, 1.0)
    act_mask = batch["act_mask"].to(device, non_blocking=True).float()
    rew = batch["rew"].to(device, non_blocking=True).float()
    reward_factors = batch.get("reward_factors")
    terminal_reward = batch.get("terminal_reward")
    terminal_reward_valid = batch.get("terminal_reward_valid")
    safety_events = batch.get("safety_events")
    reward_factor_valid = batch.get("reward_factor_valid")
    if reward_factors is not None:
        reward_factors = reward_factors.to(device, non_blocking=True).float()
    if terminal_reward is not None:
        terminal_reward = terminal_reward.to(device, non_blocking=True).float()
    if terminal_reward_valid is not None:
        terminal_reward_valid = terminal_reward_valid.to(
            device, non_blocking=True
        ).bool()
    if safety_events is not None:
        safety_events = safety_events.to(device, non_blocking=True).float()
    if reward_factor_valid is not None:
        reward_factor_valid = reward_factor_valid.to(device, non_blocking=True).bool()
    done = batch["done"].to(device, non_blocking=True).float()
    transition_valid = batch.get("transition_valid")
    if transition_valid is not None:
        transition_valid = transition_valid.to(device, non_blocking=True).bool()
    next_obs_valid = batch.get("next_obs_valid")
    if next_obs_valid is not None:
        next_obs_valid = next_obs_valid.to(device, non_blocking=True).bool()
    behavior_value = batch.get("value")
    if behavior_value is not None:
        behavior_value = behavior_value.to(device, non_blocking=True).float()
    value_valid = batch.get("value_valid")
    if value_valid is not None:
        value_valid = value_valid.to(device, non_blocking=True).bool()
    task_ids = batch["emb_id"].to(device, non_blocking=True).long()

    ctx = int(args.context_length)
    H = int(args.horizon)
    if obs.shape[1] < ctx + H:
        raise ValueError(f"obs length {obs.shape[1]} too short for context={ctx}, horizon={H}")
    if act.shape[1] < ctx - 1 + H:
        raise ValueError(f"act length {act.shape[1]} too short for context={ctx}, horizon={H}")

    observation_state = batch.get("observation_state")
    if observation_state is not None:
        observation_state = observation_state[:, :ctx + H].contiguous()
    z_seq = _obs_seq_to_spatial_latents(
        args,
        mdl,
        obs[:, :ctx + H],
        device,
        observation_state=observation_state,
    )
    z_context = z_seq[:, :ctx].contiguous()
    z_target = z_seq[:, ctx:ctx + H].contiguous()

    model_action_dim = int(mdl.get("model_action_dim", 16))
    if act.shape[-1] < model_action_dim:
        pad = torch.zeros(*act.shape[:-1], model_action_dim - act.shape[-1], device=device, dtype=act.dtype)
        act = torch.cat([act, pad], dim=-1)
    act = act[:, :, :model_action_dim]
    local_mask = torch.zeros(model_action_dim, device=device, dtype=act.dtype)
    local_mask[: int(args.action_dim)] = 1.0
    act = act * local_mask.view(1, 1, -1)

    actions_context = torch.zeros(act.shape[0], ctx, model_action_dim, device=device, dtype=act.dtype)
    actions_context[:, 1:] = act[:, :ctx - 1]
    future_start = ctx - 1
    actions_future = act[:, future_start:future_start + H].contiguous()
    rewards_future = rew[:, future_start:future_start + H].contiguous()
    reward_factors_future = (
        reward_factors[:, future_start:future_start + H].contiguous()
        if reward_factors is not None else None
    )
    terminal_reward_future = (
        terminal_reward[:, future_start:future_start + H].contiguous()
        if terminal_reward is not None else None
    )
    safety_events_future = (
        safety_events[:, future_start:future_start + H].contiguous()
        if safety_events is not None else None
    )
    dones_future = done[:, future_start:future_start + H].contiguous()
    reward_factor_valid_future = (
        reward_factor_valid[:, future_start:future_start + H].contiguous()
        if reward_factor_valid is not None else torch.zeros_like(dones_future, dtype=torch.bool)
    )
    terminal_reward_valid_future = (
        terminal_reward_valid[:, future_start:future_start + H].contiguous()
        if terminal_reward_valid is not None
        else torch.zeros_like(dones_future, dtype=torch.bool)
    )
    value_rewards = rew[:, future_start:].contiguous()
    value_dones = done[:, future_start:].contiguous()
    mask_future = act_mask[:, future_start:future_start + H, 0].contiguous()
    if transition_valid is not None:
        mask_future = mask_future * transition_valid[
            :, future_start:future_start + H
        ].to(mask_future.dtype)
    transition_valid_future = _valid_future_mask(dones_future, mask_future)
    if next_obs_valid is None:
        state_valid = transition_valid_future & ~dones_future.bool()
    else:
        state_valid = (
            transition_valid_future
            & next_obs_valid[:, future_start:future_start + H]
        )
    value_targets = None
    if behavior_value is not None:
        value_targets = behavior_value[:, ctx:ctx + H].contiguous()
    value_valid_future = state_valid
    if value_valid is not None:
        value_valid_future = (
            value_valid_future
            & value_valid[:, ctx:ctx + H].contiguous()
        )

    state_context = state_target = None
    if _chunk_uses_states(mdl):
        if "state_vec" not in batch:
            raise RuntimeError("chunk_world_model uses states, but sampled batch is missing state_vec")
        state_vec = batch["state_vec"].to(device, non_blocking=True).float()
        state_dim = _chunk_state_dim(mdl)
        if state_vec.shape[1] < ctx + H:
            raise ValueError(
                f"state_vec length {state_vec.shape[1]} too short for context={ctx}, horizon={H}"
            )
        state_context = state_vec[:, :ctx, :state_dim].contiguous()
        state_target = state_vec[:, ctx:ctx + H, :state_dim].contiguous()

    return {
        "z_context": z_context,
        "actions_context": actions_context,
        "actions_future": actions_future,
        "z_target": z_target,
        "state_context": state_context,
        "state_target": state_target,
        "rewards": rewards_future,
        "reward_factors": reward_factors_future,
        "terminal_reward": terminal_reward_future,
        "terminal_reward_valid": terminal_reward_valid_future,
        "safety_events": safety_events_future,
        "reward_factor_valid": reward_factor_valid_future,
        "dones": dones_future,
        "value_rewards": value_rewards,
        "value_dones": value_dones,
        "transition_valid": transition_valid_future,
        "state_valid": state_valid,
        "value_valid": value_valid_future,
        "value_targets": value_targets,
        "task_ids": task_ids,
    }


def _online_risk_head_objective(
    model: ChunkWorldModel,
    risk_head: RiskHead,
    out: dict[str, torch.Tensor],
    bb: dict[str, torch.Tensor],
    args: argparse.Namespace,
    state_context: Optional[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Online fine-tuning objective of the live risk head on the mixed offline/online batch.

    Same supervision as the offline stage (train_chunk_bc.py): cumulative event targets from the recorded
    safety events, plus the braking-monotonicity hinge on a second imagined rollout. The inputs are
    detached, so this never shapes the world model and the head only follows the adapting latents.
    """
    targets, valid = RiskHead.targets(bb["safety_events"], bb["transition_valid"])
    logits = risk_head(out["planning_context"].detach(), out["h"].detach())
    bce = risk_head.loss(logits, targets, valid, pos_weight=float(args.risk_online_pos_weight))
    objective = float(args.risk_online_weight) * bce["loss"]
    metrics = {f"risk/{k}": v.detach() for k, v in bce.items() if k != "loss"}
    metrics["risk/bce"] = bce["loss"].detach()
    mono_weight = float(args.risk_online_mono_weight)
    if mono_weight > 0.0:
        with torch.no_grad():
            braked = bb["actions_future"].clone()
            delta = torch.empty(braked.shape[0], 1, device=braked.device, dtype=braked.dtype).uniform_(
                float(args.risk_mono_delta_min), float(args.risk_mono_delta_max)
            )
            braked[:, :, 0] = (braked[:, :, 0] - delta).clamp(-1.0, 1.0)
            out_b = model(
                bb["z_context"],
                bb["actions_context"],
                braked,
                bb["task_ids"],
                compute_policy=False,
                compute_agent_heads=False,
                decode_latents=False,
                state_context=state_context,
                context_memory=out["context_memory"],
                planning_context=out["planning_context"],
            )
        mono = risk_head.monotonicity_loss(out["planning_context"], out["h"], out_b["h"])
        objective = objective + mono_weight * mono
        metrics["risk/mono"] = mono.detach()
    metrics["risk/objective"] = objective.detach()
    return objective, metrics


def _chunk_supervised_losses(
    model: ChunkWorldModel,
    bb: dict[str, torch.Tensor],
    args: argparse.Namespace,
    loss_rms_state: dict,
    risk_head: Optional[RiskHead] = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    update_scope = str(args.online_update_scope)
    state_context = bb["state_context"] if _chunk_uses_states({"chunk_world_model": model}) else None
    out = model(
        bb["z_context"],
        bb["actions_context"],
        bb["actions_future"],
        bb["task_ids"],
        compute_policy=False,
        detach_scorer_inputs=(update_scope == "ema_scorers"),
        state_context=state_context,
    )
    risk_objective = None
    risk_metrics: dict[str, torch.Tensor] = {}
    if risk_head is not None and bb.get("safety_events") is not None:
        risk_objective, risk_metrics = _online_risk_head_objective(
            model, risk_head, out, bb, args, state_context
        )
    transition_valid_f = bb["transition_valid"].float()
    state_valid_f = bb["state_valid"].float()
    transition_denom = transition_valid_f.sum().clamp(min=1.0)
    state_denom = state_valid_f.sum().clamp(min=1.0)

    latent_per = F.smooth_l1_loss(
        out["latents"].float(), bb["z_target"].float(), reduction="none"
    ).mean(dim=(2, 3))
    latent_loss = (latent_per * state_valid_f).sum() / state_denom

    rew_twohot = _twohot_symlog_targets(bb["rewards"], out["reward_centers"])
    rew_logq = F.log_softmax(out["reward_logits"].float(), dim=-1)
    rew_ce = -(rew_twohot * rew_logq).sum(dim=-1)
    reward_loss = (rew_ce * transition_valid_f).sum() / transition_denom

    factor_valid = (
        bb["reward_factor_valid"]
        & bb["terminal_reward_valid"]
        & bb["transition_valid"]
    )
    factor_valid_f = factor_valid.float()
    factor_denom = factor_valid_f.sum().clamp(min=1.0)
    if (
        getattr(model, "reward_factor_kind", "valeo") == "cat"
        and bb.get("reward_components") is not None
    ):
        # CAT's MetaDrive reward components (md_reward.py), as in the offline stage
        factor_valid = bb["transition_valid"]
        factor_valid_f = factor_valid.float()
        md_factor = md_reward.factor_loss(out["reward_factors"], bb["reward_components"], factor_valid)
        reward_factor_loss = md_factor["loss"]
        reconstructed_reward = md_reward.expected_reward(out["reward_factors"])
        consistency_valid_f = factor_valid_f
        reward_consistency_loss = (
            F.smooth_l1_loss(reconstructed_reward, bb["rewards"].float(), reduction="none") * consistency_valid_f
        ).sum() / consistency_valid_f.sum().clamp(min=1.0)
        reward_factor_mae = md_factor["progress_mae"]
        with torch.no_grad():
            event_rows = (factor_valid & (bb["reward_components"][..., 1:5] > 0.5).any(dim=-1)).float()
            terminal_reward_mae = (
                (reconstructed_reward - bb["rewards"].float()).abs() * event_rows
            ).sum() / event_rows.sum().clamp(min=1.0)
    elif bb["reward_factors"] is None or bb["terminal_reward"] is None:
        reward_factor_loss = torch.zeros_like(reward_loss)
        reward_consistency_loss = torch.zeros_like(reward_loss)
        reward_factor_mae = torch.zeros_like(reward_loss)
        terminal_reward_mae = torch.zeros_like(reward_loss)
        reconstructed_reward = torch.zeros_like(bb["rewards"])
        consistency_valid_f = torch.zeros_like(transition_valid_f)
    else:
        factor_targets = torch.cat(
            [bb["reward_factors"].float(), bb["terminal_reward"].abs().unsqueeze(-1)],
            dim=-1,
        )
        reward_factor_loss = (
            F.smooth_l1_loss(
                out["reward_factors"].float(),
                normalize_reward_factors(factor_targets),
                reduction="none",
            ).mean(dim=-1) * factor_valid_f
        ).sum() / factor_denom
        pred_all_factors = denormalize_reward_factors(
            out["reward_factors"].float()
        )
        pred_factors_raw = pred_all_factors[..., :4]
        terminal_reward_pred = -pred_all_factors[..., 4]
        reward_factor_mae = (
            (pred_factors_raw - bb["reward_factors"].float()).abs().mean(dim=-1)
            * factor_valid_f
        ).sum() / factor_denom
        terminal_reward_mae = (
            (terminal_reward_pred - bb["terminal_reward"].float()).abs()
            * factor_valid_f
        ).sum() / factor_denom
        ego_speed, desired_speed, lateral_distance, angle_difference = (
            pred_factors_raw.unbind(-1)
        )
        steer = bb["actions_future"][:, :, 1].float()
        previous_steer = torch.cat(
            [bb["actions_context"][:, -1:, 1].float(), steer[:, :-1]], dim=1
        )
        r_action = torch.where(
            (steer - previous_steer).abs() > 0.01,
            torch.full_like(steer, -0.1),
            torch.zeros_like(steer),
        )
        reconstructed_reward = (
            1.0 - (ego_speed - desired_speed).abs() / 6.0
            - lateral_distance / 2.0
            - angle_difference
            + r_action
            + terminal_reward_pred
        )
        consistency_valid_f = factor_valid_f
        consistency_denom = consistency_valid_f.sum().clamp(min=1.0)
        reward_consistency_loss = (
            F.smooth_l1_loss(
                reconstructed_reward, bb["rewards"].float(), reduction="none"
            ) * consistency_valid_f
        ).sum() / consistency_denom

    cont_targets = 1.0 - bb["dones"].float()
    cont_bce = F.binary_cross_entropy_with_logits(
        out["cont_logits"].float(), cont_targets.float(), reduction="none"
    )
    cont_loss = (cont_bce * transition_valid_f).sum() / transition_denom

    if getattr(model, "use_states", False) and bb["state_target"] is not None:
        state_target_norm = normalize_state_vec(bb["state_target"].float())
        state_per = F.smooth_l1_loss(
            out["state_pred"].float(), state_target_norm, reduction="none"
        ).mean(dim=-1)
        state_loss = (state_per * state_valid_f).sum() / state_denom
    else:
        state_loss = torch.zeros((), device=state_denom.device, dtype=torch.float32)

    if bool(getattr(args, "use_loss_rms", True)):
        latent_term, latent_rms = _normalize_with_running_rms(
            latent_loss, key="latent_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        reward_term, reward_rms = _normalize_with_running_rms(
            reward_loss, key="reward_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        reward_factor_term, reward_factor_rms = _normalize_with_running_rms(
            reward_factor_loss, key="reward_factor_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        reward_consistency_term, reward_consistency_rms = _normalize_with_running_rms(
            reward_consistency_loss, key="reward_consistency_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        cont_term, cont_rms = _normalize_with_running_rms(
            cont_loss, key="cont_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
        state_term, state_rms = _normalize_with_running_rms(
            state_loss, key="state_loss", state=loss_rms_state,
            decay=float(args.loss_rms_decay), eps=float(args.loss_rms_eps),
        )
    else:
        (
            latent_term,
            reward_term,
            reward_factor_term,
            reward_consistency_term,
            cont_term,
            state_term,
        ) = (
            latent_loss,
            reward_loss,
            reward_factor_loss,
            reward_consistency_loss,
            cont_loss,
            state_loss,
        )
        latent_rms = reward_rms = reward_factor_rms = 1.0
        reward_consistency_rms = cont_rms = state_rms = 1.0

    scorer_objective = torch.zeros_like(latent_term)
    if update_scope == "dynamics_only":
        # Match SimDist fine-tuning: transition consistency is the only online
        # optimization objective. Scorer losses below remain diagnostics only.
        world_objective = float(args.latent_loss_weight) * latent_term
    elif update_scope == "ema_scorers":
        # State prediction is directly supervised system identification and
        # stays on the fast world-model timescale. Reward and continuation
        # scorers use detached rollout predictions and a slow optimizer.
        world_objective = (
            float(args.latent_loss_weight) * latent_term
            + float(args.state_loss_weight) * state_term
        )
        scorer_objective = (
            float(args.reward_loss_weight) * reward_term
            + float(args.reward_factor_loss_weight) * reward_factor_term
            + float(args.reward_consistency_loss_weight) * reward_consistency_term
            + float(args.cont_loss_weight) * cont_term
        )
    else:
        raise ValueError(f"unsupported online_update_scope={update_scope!r}")
    total = world_objective + scorer_objective

    with torch.no_grad():
        rew_pred = _symexp(
            symlog_mean_from_logits(out["reward_logits"].float(), out["reward_centers"])
        )
        rew_mae = (
            (rew_pred - bb["rewards"]).abs() * transition_valid_f
        ).sum() / transition_denom
        cont_acc = (
            ((torch.sigmoid(out["cont_logits"].float()) > 0.5).float() == cont_targets).float()
            * transition_valid_f
        ).sum() / transition_denom
        if getattr(model, "use_states", False) and bb["state_target"] is not None:
            state_pred_raw = denormalize_state_vec(out["state_pred"].float())
            state_mae = (
                (state_pred_raw - bb["state_target"].float()).abs().mean(dim=-1)
                * state_valid_f
            ).sum() / state_denom
        else:
            state_mae = torch.zeros((), device=state_denom.device, dtype=torch.float32)
        z_rel = (
            (out["latents"].float() - bb["z_target"].float()).pow(2).mean(dim=(2, 3)).sqrt()
            / bb["z_target"].float().pow(2).mean(dim=(2, 3)).sqrt().clamp(min=1e-6)
        )
        z_rel = (z_rel * state_valid_f).sum() / state_denom

    metrics = {
        "wm/loss": total.detach(),
        "wm/world_objective": world_objective.detach(),
        "wm/scorer_objective": scorer_objective.detach(),
        "wm/latent_loss": latent_loss.detach(),
        "wm/reward_factor_loss": reward_factor_loss.detach(),
        "wm/reward_consistency_loss": reward_consistency_loss.detach(),
        "wm/reward_factor_loss_norm": reward_factor_term.detach(),
        "wm/reward_consistency_loss_norm": reward_consistency_term.detach(),
        "wm/reconstructed_reward_mae": (
            ((reconstructed_reward - bb["rewards"]).abs() * consistency_valid_f).sum()
            / consistency_valid_f.sum().clamp(min=1.0)
        ).detach(),
        "wm/reward_factor_valid_frac": factor_valid_f.mean().detach(),
        "wm/reward_factor_mae": reward_factor_mae.detach(),
        "wm/terminal_reward_mae": terminal_reward_mae.detach(),
        "wm/terminal_reward_valid_frac": factor_valid_f.mean().detach(),
        "wm/reward_loss": reward_loss.detach(),
        "wm/cont_loss": cont_loss.detach(),
        "wm/state_loss": state_loss.detach(),
        "wm/reward_mae": rew_mae.detach(),
        "wm/state_mae": state_mae.detach(),
        "wm/cont_acc": cont_acc.detach(),
        "wm/z_rel": z_rel.detach(),
        "wm/transition_valid_frac": transition_valid_f.mean().detach(),
        "wm/state_valid_frac": state_valid_f.mean().detach(),
        "wm/rms_latent": torch.tensor(latent_rms, device=total.device),
        "wm/rms_reward": torch.tensor(reward_rms, device=total.device),
        "wm/rms_reward_factors": torch.tensor(reward_factor_rms, device=total.device),
        "wm/rms_reward_consistency": torch.tensor(
            reward_consistency_rms, device=total.device
        ),
        "wm/rms_cont": torch.tensor(cont_rms, device=total.device),
        "wm/rms_state": torch.tensor(state_rms, device=total.device),
    }
    metrics.update(risk_metrics)
    objectives = {
        "world": world_objective,
        "scorer": scorer_objective,
        "risk": risk_objective,
    }
    return objectives, metrics, out["latents"].detach()


def _merge_expert_online_batch(
    expert_batch: dict[str, torch.Tensor],
    online_batch: Optional[dict[str, torch.Tensor]],
    B_ex: int,
    state_dim: int = 0,
) -> dict[str, torch.Tensor]:
    def _fit_state_dim(x: torch.Tensor) -> torch.Tensor:
        if state_dim <= 0:
            return x
        if x.shape[-1] == state_dim:
            return x
        if x.shape[-1] > state_dim:
            return x[..., :state_dim]
        pad = torch.zeros(
            *x.shape[:-1],
            state_dim - x.shape[-1],
            dtype=x.dtype,
            device=x.device,
        )
        return torch.cat([x, pad], dim=-1)

    if online_batch is None:
        out = {k: v[:B_ex] for k, v in expert_batch.items()}
        if "state_vec" in out:
            out["state_vec"] = _fit_state_dim(out["state_vec"])
        return out
    B_on = int(online_batch["obs"].shape[0])
    parts: dict[str, torch.Tensor] = {}
    keys = set(expert_batch.keys()).intersection(online_batch.keys())
    for k in keys:
        ex_v = expert_batch[k][:B_ex]
        on_v = online_batch[k][:B_on]
        if k == "state_vec":
            ex_v = _fit_state_dim(ex_v)
            on_v = _fit_state_dim(on_v)
        parts[k] = torch.cat([ex_v, on_v], dim=0)
    if "value_valid" in online_batch:
        online_value_valid = online_batch["value_valid"][:B_on]
        if "value_valid" in expert_batch:
            # the dataset's own mask (teacher value present and finite), as the offline stage uses it
            expert_value_valid = expert_batch["value_valid"][:B_ex].to(
                dtype=online_value_valid.dtype, device=online_value_valid.device
            )
        else:
            expert_value_valid = torch.ones(
                B_ex,
                *online_value_valid.shape[1:],
                dtype=online_value_valid.dtype,
                device=online_value_valid.device,
            )
        parts["value_valid"] = torch.cat(
            [expert_value_valid, online_value_valid],
            dim=0,
        )
    return parts




def run_phase_ac_simdist(
    args: argparse.Namespace,
    mdl: dict,
    device: torch.device,
    rank: int,
    world_sz: int,
    global_step_ref: list[int],
    ema_state: dict,
    replay_buffer: list[dict],
    opts: dict,
    training_steps: Optional[int] = None,
    recent_replay_buffer: Optional[list[dict]] = None,
    scorer_ema_tau_override: Optional[float] = None,
    expert_loader: Optional[DataLoader] = None,
    expert_sampler: Optional[DistributedSampler] = None,
    expert_epoch_ref: Optional[list[int]] = None,
    current_cycle: Optional[int] = None,
) -> None:
    """SimDist-style supervised adaptation of the chunk world model/scorer."""
    chunk_wm = mdl.get("chunk_world_model")
    if chunk_wm is None:
        raise RuntimeError("SimDist online loop requires offline-stage chunk_world_ckpt")

    phase_steps = int(args.training_steps if training_steps is None else training_steps)
    phase_steps = max(0, phase_steps)
    if phase_steps <= 0:
        if is_rank0():
            log.info("[online_loop] Phase AC skipped: training_steps=0")
        return

    _set_trainable(chunk_wm, False, True)
    named_groups = _activate_online_phase_param_groups(
        chunk_wm,
        str(args.online_update_scope),
        opts,
    )
    named_dyn = named_groups["world"]
    dyn_params = [p for _, p in named_dyn]
    named_scorer = named_groups["scorer"]
    scorer_params = [p for _, p in named_scorer]
    dyn_opt = opts.get("dyn_opt")
    dyn_sc = opts["dyn_sc"]
    scorer_opt = opts.get("scorer_opt")
    target_value_head = mdl.get("target_value_head")
    if scorer_params and scorer_opt is None:
        raise RuntimeError("scorer parameters selected without scorer optimizer")
    if bool(getattr(args, "pretrained_value_scoring", False)):
        if target_value_head is None:
            raise RuntimeError("pretrained value scoring is missing its frozen target head")
    elif target_value_head is not None:
        raise RuntimeError("value scoring is disabled but a value target remains active")
    target_scorers = mdl.get("target_scorers")
    use_ema_scorers = str(args.online_update_scope) == "ema_scorers"
    if use_ema_scorers and not isinstance(target_scorers, nn.ModuleDict):
        raise RuntimeError(
            "ema_scorers update scope requires initialized target_scorers"
        )
    # Live risk head (--risk_online): trained here, EMA-averaged into mdl["risk_head"] (the
    # planner's copy) once per phase, like the scorer targets.
    risk_head_live = mdl.get("risk_head_live")
    risk_opt = opts.get("risk_opt")
    risk_params = list(risk_head_live.parameters()) if isinstance(risk_head_live, nn.Module) else []
    if risk_params and risk_opt is None:
        raise RuntimeError("--risk_online requires the risk optimizer from _build_opts")
    if risk_params:
        risk_head_live.train()
        for p_ in risk_params:
            p_.requires_grad = True
    risk_successful_steps = 0
    risk_nonfinite_steps = 0

    if expert_loader is None:
        expert_loader, expert_sampler = _make_expert_loader(
            args, mdl, rank, world_sz
        )
    if expert_epoch_ref is None:
        expert_epoch_ref = [0]

    loss_rms_state = ema_state.setdefault("loss_rms", {
        "latent_loss": None,
        "reward_loss": None,
        "reward_factor_loss": None,
        "reward_consistency_loss": None,
        "cont_loss": None,
        "state_loss": None,
    })
    ctx = int(args.context_length)
    win_len = int(args.seq_len)
    has_online = len(replay_buffer) > 0
    if has_online and is_rank0():
        eligible = sum(
            1 for ep in replay_buffer
            if int(ep["act"].shape[0]) >= ctx
            and int(ep["obs"].shape[0]) >= int(ep["act"].shape[0]) + 1
        )
        log.info(
            f"[online_loop] In-memory buffer: {len(replay_buffer)} episodes "
            f"({eligible} usable with terminal padding; min transitions={ctx})"
        )

    prof_data_s = prof_build_s = prof_update_s = 0.0
    scorer_successful_steps = 0
    scorer_nonfinite_steps = 0
    last_bb: Optional[dict[str, torch.Tensor]] = None
    last_recent_rows = 0
    step = 0
    epoch = int(expert_epoch_ref[0])
    while step < phase_steps:
        if expert_sampler is not None:
            expert_sampler.set_epoch(epoch)
        for batch in expert_loader:
            if step >= phase_steps:
                break
            t0 = time.perf_counter()
            last_recent_rows = 0
            B_total = int(batch["obs"].shape[0])
            if B_total <= 0:
                continue
            has_online = len(replay_buffer) > 0
            B_on = _online_count(B_total, args.online_model_frac, has_online)
            online_batch = None
            if B_on > 0:
                online_batch, last_recent_rows = _sample_online_replay_batch(
                    replay_buffer,
                    recent_replay_buffer,
                    B_on,
                    win_len,
                    device="cpu",
                    recent_frac=float(args.recent_online_frac),
                    action_dim=int(args.action_dim),
                    gamma=float(args.gamma),
                    min_valid_transitions=ctx,
                )
                if online_batch is None:
                    B_on = 0
                else:
                    B_on = int(online_batch["obs"].shape[0])
            B_ex = B_total - B_on
            if B_ex <= 0 and online_batch is None:
                continue
            train_batch = _merge_expert_online_batch(
                batch,
                online_batch,
                B_ex,
                state_dim=_chunk_state_dim(mdl) if _chunk_uses_states(mdl) else 0,
            )
            prof_data_s += time.perf_counter() - t0

            t1 = time.perf_counter()
            bb = _build_chunk_supervised_batch(args, mdl, train_batch, device)
            last_bb = bb
            _assert_finite_tensor("simdist/z_context", bb["z_context"])
            _assert_finite_tensor("simdist/actions_future", bb["actions_future"])
            prof_build_s += time.perf_counter() - t1

            t2 = time.perf_counter()
            if dyn_opt is not None:
                dyn_opt.zero_grad(set_to_none=True)
            if scorer_opt is not None:
                scorer_opt.zero_grad(set_to_none=True)
            if risk_opt is not None:
                risk_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                objectives, metrics, pred_latents = _chunk_supervised_losses(
                    chunk_wm,
                    bb,
                    args,
                    loss_rms_state,
                    risk_head=risk_head_live if risk_params else None,
                )
            world_objective = objectives["world"]
            scorer_objective = objectives["scorer"]
            _assert_finite_tensor("simdist/world_objective", world_objective)
            risk_objective = objectives.get("risk")
            if dyn_opt is not None:
                dyn_sc.scale(world_objective).backward()
            if scorer_opt is not None:
                _assert_finite_tensor("simdist/scorer_objective", scorer_objective)
                scorer_objective.backward()
            if risk_opt is not None and risk_objective is not None:
                _assert_finite_tensor("simdist/risk_objective", risk_objective)
                risk_objective.backward()
            if dyn_opt is not None:
                dyn_sc.unscale_(dyn_opt)
                sync_grads(dyn_params)
            if scorer_params:
                sync_grads(scorer_params)
            if risk_params:
                sync_grads(risk_params)
            if dyn_opt is None:
                grad_nonfinite = 0.0
                grad_norm = 0.0
            elif not _grads_finite(dyn_params):
                dyn_opt.zero_grad(set_to_none=True)
                grad_nonfinite = 1.0
                grad_norm = 0.0
            else:
                grad_nonfinite = 0.0
                grad_norm = _grad_norm(dyn_params)
                torch.nn.utils.clip_grad_norm_(dyn_params, float(args.world_grad_clip))
                dyn_sc.step(dyn_opt)
            if scorer_opt is None:
                scorer_grad_nonfinite = 0.0
                scorer_grad_norm = 0.0
            elif not _grads_finite(scorer_params):
                scorer_opt.zero_grad(set_to_none=True)
                scorer_grad_nonfinite = 1.0
                scorer_grad_norm = 0.0
                scorer_nonfinite_steps += 1
            else:
                scorer_grad_nonfinite = 0.0
                scorer_grad_norm = _grad_norm(scorer_params)
                torch.nn.utils.clip_grad_norm_(
                    scorer_params,
                    float(args.online_scorer_grad_clip),
                )
                scorer_opt.step()
                scorer_successful_steps += 1
            if risk_opt is None or risk_objective is None:
                risk_grad_nonfinite = 0.0
                risk_grad_norm = 0.0
            elif not _grads_finite(risk_params):
                risk_opt.zero_grad(set_to_none=True)
                risk_grad_nonfinite = 1.0
                risk_grad_norm = 0.0
                risk_nonfinite_steps += 1
            else:
                risk_grad_nonfinite = 0.0
                risk_grad_norm = _grad_norm(risk_params)
                torch.nn.utils.clip_grad_norm_(risk_params, float(args.risk_online_grad_clip))
                risk_opt.step()
                risk_successful_steps += 1
            if dyn_opt is not None:
                dyn_sc.update()
                dyn_opt.zero_grad(set_to_none=True)
            if scorer_opt is not None:
                scorer_opt.zero_grad(set_to_none=True)
            if risk_opt is not None:
                risk_opt.zero_grad(set_to_none=True)
            prof_update_s += time.perf_counter() - t2

            step += 1
            global_step_ref[0] += 1
            gstep = global_step_ref[0]

            log_due = (
                step == phase_steps
                or (
                    int(args.log_every) > 0
                    and gstep % int(args.log_every) == 0
                )
            )
            if is_rank0() and log_due and _wandb_running():
                payload = {
                    k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
                    for k, v in metrics.items()
                }
                payload.update({
                    "loop/online_model_frac_actual": float(B_on) / float(max(1, B_total)),
                    "loop/recent_online_frac_actual": (
                        float(last_recent_rows) / float(max(1, B_on))
                    ),
                    "loop/trainable_world_params": float(sum(p.numel() for p in dyn_params)),
                    "loop/trainable_scorer_params": float(sum(p.numel() for p in scorer_params)),
                    "grad/world_norm": float(grad_norm),
                    "grad/world_nonfinite": float(grad_nonfinite),
                    "grad/scorer_norm": float(scorer_grad_norm),
                    "grad/scorer_nonfinite": float(scorer_grad_nonfinite),
                    "grad/risk_norm": float(risk_grad_norm),
                    "grad/risk_nonfinite": float(risk_grad_nonfinite),
                    "loop/trainable_risk_params": float(sum(p.numel() for p in risk_params)),
                    "value/score_weight": float(
                        _online_value_score_weight(args, gstep)
                    ),
                })
                profile_due = (
                    step == phase_steps
                    or (
                        int(args.profile_log_every) > 0
                        and gstep % int(args.profile_log_every) == 0
                    )
                )
                if bool(args.profile_phase_ac) and profile_due:
                    denom = float(max(1, step))
                    payload.update({
                        "time/phase_ac_data_s": prof_data_s / denom,
                        "time/phase_ac_build_s": prof_build_s / denom,
                        "time/phase_ac_update_s": prof_update_s / denom,
                    })
                wandb.log(payload, step=gstep)

        epoch += 1
        expert_epoch_ref[0] = epoch

    if risk_params:
        _update_risk_head_target(
            mdl, risk_head_live, args, ema_state,
            successful_steps=risk_successful_steps,
            nonfinite_steps=risk_nonfinite_steps,
            step=global_step_ref[0],
        )

    if use_ema_scorers:
        live_scorer_finite = all(
            bool(torch.isfinite(p.detach()).all())
            for module in _live_scorer_modules(chunk_wm).values()
            for p in module.parameters()
        )
        if (
            scorer_successful_steps <= 0
            or scorer_nonfinite_steps > 0
            or not live_scorer_finite
        ):
            if is_rank0():
                log.warning(
                    "[online_loop] EMA scorer target not updated: "
                    "finite_steps=%d nonfinite_steps=%d live_params_finite=%s",
                    scorer_successful_steps,
                    scorer_nonfinite_steps,
                    live_scorer_finite,
                )
                if _wandb_running():
                    wandb.log(
                        {
                            "target_scorer/update_applied": 0.0,
                            "target_scorer/live_optimizer_steps": scorer_successful_steps,
                            "target_scorer/nonfinite_steps": scorer_nonfinite_steps,
                            "target_scorer/live_params_finite": float(live_scorer_finite),
                        },
                        step=global_step_ref[0],
                    )
        else:
            scorer_ema_tau = (
                float(args.online_scorer_ema_tau)
                if scorer_ema_tau_override is None
                else float(scorer_ema_tau_override)
            )
            before, after = _update_scorer_targets(
                chunk_wm,
                target_scorers,
                scorer_ema_tau,
            )
            update_count = int(ema_state.get("target_scorer_updates", 0)) + 1
            ema_state["target_scorer_updates"] = update_count
            if is_rank0():
                print(
                    "[online_loop] EMA scorer target update: "
                    f"count={update_count}, tau={scorer_ema_tau:g}, "
                    f"live_target_rel={before:.6f}->{after:.6f}"
                )
                if _wandb_running():
                    payload = {
                        "target_scorer/update_applied": 1.0,
                        "target_scorer/update_count": update_count,
                        "target_scorer/tau": scorer_ema_tau,
                        "target_scorer/live_target_rel_before": before,
                        "target_scorer/live_target_rel_after": after,
                        "target_scorer/live_optimizer_steps": scorer_successful_steps,
                        "target_scorer/nonfinite_steps": scorer_nonfinite_steps,
                        "target_scorer/live_params_finite": 1.0,
                    }
                    if last_bb is not None:
                        payload.update(
                            _target_scorer_batch_metrics(
                                chunk_wm,
                                target_scorers,
                                last_bb,
                            )
                        )
                    wandb.log(payload, step=global_step_ref[0])



def _load_suite_yamls(suite_yaml_paths: list[str]) -> list[dict]:
    """Load suite configs from YAML files (same format as config/test_suites/*.yaml)."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML required for suite YAML loading: pip install pyyaml")
    if isinstance(suite_yaml_paths, str):
        suite_yaml_paths = [suite_yaml_paths]
    suites = []
    for p in suite_yaml_paths:
        with open(p) as f:
            raw = yaml.safe_load(f)
        # Each YAML is a list (prefixed with `# @package _group_`)
        if isinstance(raw, list):
            suites.extend(raw)
        elif isinstance(raw, dict) and "_group_" in raw and isinstance(raw["_group_"], list):
            suites.extend(raw["_group_"])
        else:
            suites.append(raw)
    bad = [(i, type(c).__name__, c) for i, c in enumerate(suites) if not isinstance(c, dict)]
    if bad:
        preview = "; ".join(f"idx={i} type={t} value={v!r}" for i, t, v in bad[:5])
        raise ValueError(f"Invalid suite config entries loaded from {suite_yaml_paths}: {preview}")
    missing = [(i, c) for i, c in enumerate(suites) if "env_id" not in c]
    if missing:
        preview = "; ".join(f"idx={i} keys={list(c.keys())}" for i, c in missing[:5])
        raise ValueError(f"Suite configs missing env_id loaded from {suite_yaml_paths}: {preview}")
    return suites


def _select_suite_indices(args: argparse.Namespace, suite_cfgs: list[dict]) -> list[dict]:
    indices = getattr(args, "suite_indices", None)
    if not indices:
        return suite_cfgs
    out = []
    for raw_idx in indices:
        idx = int(raw_idx)
        if idx < 0 or idx >= len(suite_cfgs):
            raise ValueError(
                f"--suite_indices contains {idx}, but loaded {len(suite_cfgs)} suite entries"
            )
        out.append(copy.deepcopy(suite_cfgs[idx]))
    if is_rank0():
        selected = ", ".join(
            f"{out_i}<-{raw_i}:{carla_map}"
            for out_i, raw_i, carla_map in (
                (i, int(raw_i), out[i].get("env_configs", {}).get("carla_map", "?"))
                for i, raw_i in enumerate(indices)
            )
        )
        print(f"[online_loop] Selected suite indices: {selected}")
    return out


def _load_online_obs_configs(args: argparse.Namespace, mdl: dict) -> dict:
    """Load CARLA obs-manager config in the same schema used by eval_carla."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML required for obs config loading: pip install pyyaml")

    cfg_path = Path(args.obs_config_yaml)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    raw = yaml.safe_load(cfg_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"obs_config_yaml must load to a dict, got {type(raw).__name__}: {cfg_path}")

    if "birdview" not in raw:
        raise ValueError(f"obs_config_yaml missing 'birdview' entry: {cfg_path}")
    if mdl.get("observation_representation") == OBSERVATION_REPRESENTATION_ROACH_PPO:
        if "velocity" not in raw:
            raise ValueError(
                f"ROACH PPO observations require velocity in {cfg_path}"
            )
        ppo_birdview = {
            "module": "birdview.chauffeurnet",
            "width_in_pixels": 192,
            "pixels_ev_to_bottom": 40,
            "pixels_per_meter": 5.0,
            "history_idx": [-16, -11, -6, -1],
            "scale_bbox": True,
            "scale_mask_col": 1.0,
            "bev_dilate_classes": [],
            "bev_dilate_radius": 0,
        }
        print(
            f"[online_loop] Loaded exact ROACH PPO observation config {cfg_path} "
            "(birdview=15x192x192, state=[control,vel_xy])"
        )
        return {
            "hero": {
                "ppo_birdview": ppo_birdview,
                "control": {"module": "actor_state.control"},
                "velocity": copy.deepcopy(raw["velocity"]),
            }
        }
    raise RuntimeError("online collection reads ROACH PPO observations")


def _chunk_uses_states(mdl: dict) -> bool:
    chunk_wm = mdl.get("chunk_world_model")
    return bool(chunk_wm is not None and getattr(chunk_wm, "use_states", False))


def _chunk_uses_ppo_observation(mdl: dict) -> bool:
    return (
        mdl.get("observation_representation")
        == OBSERVATION_REPRESENTATION_ROACH_PPO
    )


def _chunk_state_dim(mdl: dict) -> int:
    chunk_wm = mdl.get("chunk_world_model")
    if chunk_wm is not None and hasattr(chunk_wm, "state_dim"):
        return int(getattr(chunk_wm, "state_dim"))
    return int(mdl.get("state_dim", 0) or 0)


def _obs_ev_to_ppo_state_np(obs_ev: dict) -> np.ndarray:
    control = obs_ev["control"]
    velocity = obs_ev["velocity"]
    state = np.concatenate(
        [
            np.asarray(control["throttle"], dtype=np.float32).reshape(-1),
            np.asarray(control["steer"], dtype=np.float32).reshape(-1),
            np.asarray(control["brake"], dtype=np.float32).reshape(-1),
            np.asarray(control["gear"], dtype=np.float32).reshape(-1) / 5.0,
            np.asarray(velocity["vel_xy"], dtype=np.float32).reshape(-1),
        ]
    )
    if state.shape != (6,):
        raise RuntimeError(f"invalid online ROACH PPO state shape {state.shape}")
    return np.nan_to_num(
        state, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)


def _obs_ev_to_online_state_np(obs_ev: dict, mdl: dict) -> np.ndarray:
    if _chunk_uses_ppo_observation(mdl):
        return _obs_ev_to_ppo_state_np(obs_ev)
    raise RuntimeError("online collection reads ROACH PPO observations")


def _pack_online_obs_np(
    obs_ev: dict,
    include_state: bool,
):
    frame = np.asarray(obs_ev["ppo_birdview"]["masks"], dtype=np.uint8)
    if frame.shape != (15, 192, 192):
        raise RuntimeError(
            f"online ROACH PPO birdview has shape {frame.shape}, "
            "expected (15,192,192)"
        )
    if not include_state:
        return frame
    packed = {"frame": frame}
    packed["state_vec"] = _obs_ev_to_ppo_state_np(obs_ev)
    return packed


def _vec_obs_frames(obs_batch):
    if isinstance(obs_batch, dict):
        return obs_batch["frame"]
    return obs_batch


def _vec_obs_states(obs_batch):
    if isinstance(obs_batch, dict):
        return obs_batch.get("state_vec")
    return None


def _action_to_carla_control(action_np):
    import carla
    acc, steer = float(action_np[0]), float(action_np[1])
    ctrl = carla.VehicleControl()
    if acc >= 0:
        ctrl.throttle = min(1.0, acc)
        ctrl.brake = 0.0
    else:
        ctrl.throttle = 0.0
        ctrl.brake = min(1.0, -acc)
    ctrl.steer = float(np.clip(steer, -1.0, 1.0))
    return ctrl


def _make_online_carla_env(
    env_cfg: dict,
    port: int,
    obs_cfg: dict,
    rew_cfg: dict,
    term_cfg: dict,
    seed: int,
    ev_id: str,
    env_index: int = 0,
    include_state: bool = False,
    state_dim: int = 0,
    random_task_reset: bool = True,
):
    """SubprocVecEnv factory: one CARLA process/env worker."""
    import gym
    import carla_gym  # noqa: F401

    if not isinstance(env_cfg, dict):
        raise ValueError(f"Suite config must be dict, got {type(env_cfg).__name__}: {env_cfg!r}")
    if "env_id" not in env_cfg:
        raise ValueError(f"Suite config missing env_id: {env_cfg!r}")

    base_env = gym.make(
        env_cfg["env_id"],
        obs_configs=obs_cfg,
        reward_configs=rew_cfg,
        terminal_configs=term_cfg,
        host="localhost",
        port=port,
        seed=seed,
        no_rendering=True,
        **env_cfg.get("env_configs", {}),
    )

    class OnlineFrameActionWrapper(gym.Env):
        metadata = getattr(base_env, "metadata", {})

        def __init__(self, env):
            super().__init__()
            self.env = env
            self.ev_id = ev_id
            self.include_state = bool(include_state)
            self.state_dim = int(state_dim)
            self.num_tasks = max(1, int(getattr(env, "num_tasks", 1)))
            self.task_cursor = int(env_index) % self.num_tasks
            self.random_task_reset = bool(random_task_reset)
            self.rng = np.random.default_rng(int(seed) + 1009 * int(env_index))
            self.current_task_i = -1
            self.forced_task_queue = []
            frame_space = gym.spaces.Box(low=0, high=255, shape=(15, 192, 192), dtype=np.uint8)
            if self.include_state:
                spaces = {"frame": frame_space}
                spaces["state_vec"] = gym.spaces.Box(
                    low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
                )
                self.observation_space = gym.spaces.Dict(spaces)
            else:
                self.observation_space = frame_space
            self.action_space = gym.spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )

        @property
        def unwrapped(self):
            return getattr(self.env, "unwrapped", self.env)

        def get_wrapper_attr(self, name):
            if hasattr(self, name):
                return getattr(self, name)
            return getattr(self.env, name)

        def set_task_idx(self, task_i: int):
            self.current_task_i = int(task_i) % self.num_tasks
            self.task_cursor = (self.current_task_i + 1) % self.num_tasks
            return self.env.set_task_idx(self.current_task_i)

        def set_task_queue(self, task_indices):
            """Force upcoming resets to replay a recorded task sequence."""
            self.forced_task_queue = [
                int(task_i) % self.num_tasks for task_i in task_indices
            ]
            return len(self.forced_task_queue)

        def _next_task(self):
            if self.forced_task_queue:
                task_i = self.forced_task_queue.pop(0)
            elif self.random_task_reset and self.num_tasks > 1:
                task_i = int(self.rng.integers(0, self.num_tasks))
            else:
                task_i = self.task_cursor % self.num_tasks
                self.task_cursor += 1
            self.current_task_i = task_i
            self.env.set_task_idx(task_i)

        def reset(self, **kwargs):
            try:
                self._next_task()
                obs = self.env.reset()
                return _pack_online_obs_np(
                    obs[self.ev_id],
                    self.include_state,
                )
            except Exception as exc:
                import sys
                import traceback
                print(
                    f"[online_loop][worker env={env_index} port={port}] "
                    f"reset failed task={self.current_task_i}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                traceback.print_exc()
                raise

        def step(self, action):
            try:
                obs, rew_d, done_d, info = self.env.step({
                    self.ev_id: _action_to_carla_control(np.asarray(action, dtype=np.float32))
                })
                packed_obs = _pack_online_obs_np(
                    obs[self.ev_id],
                    self.include_state,
                )
                reward = float(rew_d[self.ev_id])
                done = bool(done_d[self.ev_id])
                info = dict(info or {})
                info["task_i"] = self.current_task_i
                return packed_obs, reward, done, info
            except Exception as exc:
                import sys
                import traceback
                print(
                    f"[online_loop][worker env={env_index} port={port}] "
                    f"step failed task={self.current_task_i}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                traceback.print_exc()
                raise

        def close(self):
            return self.env.close()

    return OnlineFrameActionWrapper(base_env)


@torch.no_grad()
def _obs_ev_to_frame_uint8(obs_ev: dict, mdl: dict) -> torch.Tensor:
    """Extract the (15, 192, 192) uint8 ROACH bird's-eye-view masks from a CARLA obs_ev dict."""
    if _chunk_uses_ppo_observation(mdl):
        frame = torch.from_numpy(
            np.asarray(obs_ev["ppo_birdview"]["masks"], dtype=np.uint8)
        ).contiguous()
        if tuple(frame.shape) != (15, 192, 192):
            raise RuntimeError(
                f"online ROACH PPO birdview has shape {tuple(frame.shape)}"
            )
        return frame
    raise RuntimeError("online collection reads ROACH PPO observations")


@torch.no_grad()
def _policy_step_from_frame_uint8(
    frame_uint8,
    z_history: list,
    a_history: list,
    mdl: dict,
    args: argparse.Namespace,
    device: torch.device,
    ctx_len: int,
    state_vec=None,
    state_history: Optional[list] = None,
    planner_state: Optional[dict] = None,
    mppi_cfg: Optional[dict[str, float | int]] = None,
) -> tuple[np.ndarray, float, torch.Tensor]:
    model_action_dim = int(mdl.get("model_action_dim", 16))
    act_mask = torch.zeros(model_action_dim, device=device); act_mask[:2] = 1.0

    if isinstance(frame_uint8, torch.Tensor):
        frame_cpu = frame_uint8.detach().to("cpu", dtype=torch.uint8).contiguous()
    else:
        frame_cpu = torch.from_numpy(np.asarray(frame_uint8)).to(dtype=torch.uint8).contiguous()

    if _chunk_uses_ppo_observation(mdl):
        if state_vec is None:
            raise RuntimeError("ROACH PPO policy step requires PPO state")
        z_sp = mdl["chunk_world_model"].encode_ppo_observations(
            frame_cpu.to(device).view(1, 1, 15, 192, 192),
            torch.as_tensor(
                state_vec, device=device, dtype=torch.float32
            ).view(1, 1, 6),
        )
    else:
        raise RuntimeError("the online policy step reads ROACH PPO observations")
    z_history.append(z_sp)
    if len(z_history) > ctx_len:
        z_history.pop(0)
    if _chunk_uses_states(mdl) and state_history is not None:
        state_dim = _chunk_state_dim(mdl)
        if state_vec is None:
            cur_state = torch.zeros(state_dim, dtype=torch.float32)
        else:
            cur_state = torch.as_tensor(state_vec, dtype=torch.float32).reshape(-1)[:state_dim].cpu()
            if cur_state.numel() < state_dim:
                cur_state = F.pad(cur_state, (0, state_dim - cur_state.numel()))
        state_history.append(cur_state.contiguous())
        if len(state_history) > ctx_len:
            state_history.pop(0)

    history_len = min(len(z_history), ctx_len)
    observed_z = torch.cat(z_history[-history_len:], dim=1)
    if history_len < ctx_len:
        initial_z = observed_z[:, :1].expand(
            -1, ctx_len - history_len, -1, -1
        )
        z_ctx = torch.cat([initial_z, observed_z], dim=1)
    else:
        z_ctx = observed_z
    # Match training exactly: actions_context[:, 0] is a boundary zero and
    # actions_context[:, j] produced z_context[:, j] from the preceding state.
    # Once history is full, the oldest stored action produced a state that has
    # already been evicted and must not be paired with the new first state.
    num_recent_actions = max(0, history_len - 1)
    recent_actions = a_history[-num_recent_actions:] if num_recent_actions else []
    a_list = [
        *[
            torch.zeros(model_action_dim, device=device)
            for _ in range(ctx_len - len(recent_actions))
        ],
        *[a.to(device) for a in recent_actions],
    ]
    a_ctx = torch.stack(a_list, dim=0).unsqueeze(0) * act_mask.view(1, 1, -1)

    chunk_wm = mdl.get("chunk_world_model")
    if chunk_wm is not None:
        state_ctx = None
        if _chunk_uses_states(mdl):
            state_dim = _chunk_state_dim(mdl)
            hist = state_history if state_history is not None else []
            observed_states = [s.to(device) for s in hist[-history_len:]]
            if observed_states:
                initial_state = observed_states[0]
            else:
                initial_state = torch.zeros(state_dim, device=device)
            s_list = [initial_state] * (ctx_len - len(observed_states))
            s_list.extend(observed_states)
            state_ctx = torch.stack(s_list, dim=0).unsqueeze(0).float()
        task_ids = torch.zeros(1, dtype=torch.long, device=device)
        action_vals, plan_metrics = _mppi_plan_actions(
            mdl=mdl,
            z_ctx=z_ctx.float(),
            ctx_act=a_ctx.float(),
            task_ids_ctx=task_ids,
            state_ctx=state_ctx,
            args=args,
            mppi_cfg=mppi_cfg,
            device=device,
            states=[planner_state] if planner_state is not None else None,
        )
        action_vals = action_vals.clamp(-1.0, 1.0)
        acc_val = float(action_vals[0, 0])
        steer_val = float(action_vals[0, 1]) if action_vals.shape[-1] > 1 else 0.0
        pred_rew = float(plan_metrics.get("mppi/return_best_mean", 0.0))
        a_vec = torch.zeros(model_action_dim, device=device)
        a_vec[0] = acc_val; a_vec[1] = steer_val
        a_history.append(a_vec)
        if len(a_history) > ctx_len:
            a_history.pop(0)
        action_np = np.array([acc_val, steer_val], dtype=np.float32)
        replay_item = pack_ppo_birdview(frame_cpu)
        return action_np, pred_rew, replay_item

    raise RuntimeError("online policy step requires an offline-stage chunk_world_model")


@torch.no_grad()
def _policy_step_batch_from_frames_uint8(
    frames_uint8,
    states: list[dict],
    mdl: dict,
    args: argparse.Namespace,
    device: torch.device,
    ctx_len: int,
    state_vecs=None,
    mppi_cfg: Optional[dict[str, float | int]] = None,
    controller: str = "mppi",
    timing_profile: Optional[dict[str, float]] = None,
) -> tuple[np.ndarray, list[float], list[torch.Tensor]]:
    policy_timer = _PolicySectionTimer(device, timing_profile)
    model_action_dim = int(mdl.get("model_action_dim", 16))
    act_mask = torch.zeros(model_action_dim, device=device); act_mask[:2] = 1.0

    if isinstance(frames_uint8, torch.Tensor):
        frames_cpu = frames_uint8.detach().to("cpu", dtype=torch.uint8).contiguous()
    else:
        frames_cpu = torch.from_numpy(np.asarray(frames_uint8)).to(dtype=torch.uint8).contiguous()
    if frames_cpu.ndim == 3:
        frames_cpu = frames_cpu.unsqueeze(0)
    B = frames_cpu.shape[0]
    if B != len(states):
        raise ValueError(f"frames batch B={B} does not match states={len(states)}")

    policy_timer.mark("policy_input_s")
    if _chunk_uses_ppo_observation(mdl):
        if state_vecs is None:
            raise RuntimeError(
                "ROACH PPO online policy requires the exact six-dimensional PPO state"
            )
        ppo_state_t = torch.as_tensor(
            np.asarray(state_vecs, dtype=np.float32),
            device=device,
            dtype=torch.float32,
        )
        chunk_wm = mdl["chunk_world_model"]
        z_sp = chunk_wm.encode_ppo_observations(
            frames_cpu.to(device).view(B, 1, 15, 192, 192),
            ppo_state_t.view(B, 1, 6),
        )
    else:
        raise RuntimeError("the online policy step reads ROACH PPO observations")
    policy_timer.mark("policy_encode_s")

    hist_lens = []
    for i, st in enumerate(states):
        st["z_hist"].append(z_sp[i:i+1])
        if len(st["z_hist"]) > ctx_len:
            st["z_hist"].pop(0)
        if _chunk_uses_states(mdl):
            state_dim = _chunk_state_dim(mdl)
            if "state_hist" not in st:
                st["state_hist"] = []
            if state_vecs is None:
                cur_state = torch.zeros(state_dim, dtype=torch.float32)
            else:
                cur_state = torch.as_tensor(
                    np.asarray(state_vecs[i], dtype=np.float32),
                    dtype=torch.float32,
                ).reshape(-1)[:state_dim].cpu()
                if cur_state.numel() < state_dim:
                    cur_state = F.pad(cur_state, (0, state_dim - cur_state.numel()))
            st["state_hist"].append(cur_state.contiguous())
            if len(st["state_hist"]) > ctx_len:
                st["state_hist"].pop(0)
        hist_lens.append(len(st["z_hist"]))
    # A fixed context length avoids one torch.compile graph for every history
    # fill level. Match SimDist's reset buffer by repeating the initial
    # observation/state and retaining zero boundary actions in the prefix.
    T = int(ctx_len)
    Sz, Dz = z_sp.shape[-2], z_sp.shape[-1]
    z_ctx = torch.zeros(B, T, Sz, Dz, device=device, dtype=z_sp.dtype)
    a_ctx = torch.zeros(B, T, model_action_dim, device=device, dtype=torch.float32)
    state_ctx = None
    if _chunk_uses_states(mdl):
        state_dim = _chunk_state_dim(mdl)
        state_ctx = torch.zeros(B, T, state_dim, device=device, dtype=torch.float32)
    for i, st in enumerate(states):
        h = hist_lens[i]
        observed_z = torch.cat(st["z_hist"][-h:], dim=1)
        if h < T:
            z_ctx[i:i+1, :T-h] = observed_z[:, :1].expand(
                -1, T - h, -1, -1
            )
        z_ctx[i:i+1, -h:] = observed_z
        a_hist = st["a_hist"]
        num_recent_actions = max(0, h - 1)
        recent_actions = a_hist[-num_recent_actions:] if num_recent_actions else []
        a_list = [
            *[
                torch.zeros(model_action_dim, device=device)
                for _ in range(h - len(recent_actions))
            ],
            *[a.to(device) for a in recent_actions],
        ]
        a_ctx[i, -h:] = torch.stack(a_list, dim=0)
        if state_ctx is not None:
            s_hist = st.get("state_hist", [])
            observed_states = [s.to(device) for s in s_hist[-h:]]
            if observed_states:
                initial_state = observed_states[0]
            else:
                initial_state = torch.zeros(state_dim, device=device)
            if h < T:
                state_ctx[i, :T-h] = initial_state
            state_ctx[i, -h:] = torch.stack(
                [initial_state] * (h - len(observed_states)) + observed_states,
                dim=0,
            )
    a_ctx = a_ctx * act_mask.view(1, 1, -1)
    policy_timer.mark("policy_context_s")

    chunk_wm = mdl.get("chunk_world_model")
    if chunk_wm is not None:
        task_ids = torch.zeros(B, dtype=torch.long, device=device)
        if controller == "mppi":
            action_vals, plan_metrics = _mppi_plan_actions(
                mdl=mdl,
                z_ctx=z_ctx.float(),
                ctx_act=a_ctx.float(),
                task_ids_ctx=task_ids,
                state_ctx=state_ctx.float() if state_ctx is not None else None,
                args=args,
                mppi_cfg=mppi_cfg,
                device=device,
                states=states,
                policy_timer=policy_timer,
            )
        elif controller == "bc_prior":
            prior_mean, _ = _chunk_policy_mean_logstd(
                chunk_wm,
                z_ctx.float(),
                a_ctx.float(),
                task_ids,
                action_dim=int(args.action_dim),
                horizon=int(args.horizon),
                log_std_min=float(mdl.get("policy_log_std_min", -5.0)),
                log_std_max=float(mdl.get("policy_log_std_max", 1.0)),
                state_ctx=state_ctx.float() if state_ctx is not None else None,
                policy_modules=mdl.get("bc_policy_prior"),
            )
            action_vals = torch.tanh(
                prior_mean[:, 0, : int(args.action_dim)]
            ).clamp(-1.0, 1.0)
            plan_metrics = {}
            policy_timer.mark("policy_prior_s")
        else:
            raise ValueError(f"unsupported online controller={controller!r}")
        action_vals = action_vals.clamp(-1.0, 1.0)
        acc_vals = action_vals[:, 0]
        steer_vals = action_vals[:, 1] if action_vals.shape[-1] > 1 else torch.zeros_like(acc_vals)
        actions = torch.stack([acc_vals, steer_vals], dim=-1).detach().cpu().numpy().astype(np.float32)
        a_vecs = torch.zeros(B, model_action_dim, device=device)
        a_vecs[:, 0] = acc_vals
        a_vecs[:, 1] = steer_vals
        for i, st in enumerate(states):
            st["a_hist"].append(a_vecs[i].detach())
            if len(st["a_hist"]) > ctx_len:
                st["a_hist"].pop(0)
        pred_rews_l = [float(plan_metrics.get("mppi/return_best_mean", 0.0)) for _ in range(B)]
        replay_frames = pack_ppo_birdview(frames_cpu)
        replay_items = [replay_frames[i].cpu().contiguous() for i in range(B)]
        policy_timer.mark("policy_output_s")
        return actions, pred_rews_l, replay_items

    raise RuntimeError("batched online policy step requires an offline-stage chunk_world_model")


@torch.no_grad()
def _policy_step_online(
    obs_ev: dict,
    z_history: list,
    a_history: list,
    mdl: dict,
    args: argparse.Namespace,
    device: torch.device,
    ctx_len: int,
    state_history: Optional[list] = None,
    planner_state: Optional[dict] = None,
    mppi_cfg: Optional[dict[str, float | int]] = None,
) -> tuple[np.ndarray, float, torch.Tensor]:
    frame_uint8 = _obs_ev_to_frame_uint8(obs_ev, mdl)
    state_vec = None
    if _chunk_uses_ppo_observation(mdl):
        state_vec = _obs_ev_to_ppo_state_np(obs_ev)
    return _policy_step_from_frame_uint8(
        frame_uint8, z_history, a_history, mdl, args, device, ctx_len,
        state_vec=state_vec,
        state_history=state_history,
        planner_state=planner_state,
        mppi_cfg=mppi_cfg,
    )


def run_phase_b(
    args: argparse.Namespace,
    cycle: int,
    mdl: dict,
    device: torch.device,
    replay_buffer: list[dict],
    global_step: int | Callable[[], int] = 0,
    burst_callback: Optional[
        Callable[[list[dict], list[dict], int, int, dict], None]
    ] = None,
    virtual_cycle_steps: int = 0,
    monitor_state: Optional[dict] = None,
) -> int:
    """
    Rank-0 only: drive in CARLA with current policy, append episodes to replay_buffer.
    Uses suite configs loaded from --suite_yamls YAML paths.
    No disk I/O — everything stays in the in-memory replay_buffer.

    CARLA crash recovery:
      - Up to MAX_ENV_RETRIES attempts to (re)connect the gym env per suite.
      - Up to MAX_TASK_RETRIES attempts per task: if env crashes mid-episode the
        env is closed, a brief sleep is inserted, and we reconnect before retrying.
      - If reconnection keeps failing the suite is skipped (CARLA server is down).
    """
    if not args.suite_yamls:
        print("[online_loop] Phase B: --suite_yamls not set, skipping CARLA collection.")
        return 0

    def _current_log_step() -> int:
        return int(global_step() if callable(global_step) else global_step)

    phase_modules = [
        mdl.get("chunk_world_model"),
        mdl.get("bc_policy_prior"),
    ]
    phase_modes = [(m, m.training) for m in phase_modules if isinstance(m, nn.Module)]
    for m, _ in phase_modes:
        m.eval()

    try:
        import gym
        import carla_gym  # noqa: F401
    except ImportError as exc:
        print(f"[online_loop] Phase B: CARLA not available ({exc}). Skipping.")
        for m, was_training in phase_modes:
            m.train(was_training)
        return 0

    MAX_ENV_RETRIES  = 3    # attempts to (re)create the gym env per suite
    MAX_TASK_RETRIES = 2    # attempts per task on transient crash
    RETRY_SLEEP_S    = 5.0  # seconds to wait before reconnecting

    cycle_seed = int(args.seed) + 10007 * int(cycle)
    suite_cfgs = _select_suite_indices(args, _load_suite_yamls(args.suite_yamls))
    for _src_i, _cfg in enumerate(suite_cfgs):
        _cfg.setdefault("_source_suite_i", _src_i)
    if bool(getattr(args, "random_suite_order", True)) and len(suite_cfgs) > 1:
        rng_suite = np.random.default_rng(cycle_seed + 17)
        order = rng_suite.permutation(len(suite_cfgs)).tolist()
        suite_cfgs = [suite_cfgs[i] for i in order]
        if is_rank0():
            maps = [
                str(c.get("env_configs", {}).get("carla_map", f"suite{c.get('_source_suite_i', i)}"))
                for i, c in enumerate(suite_cfgs)
            ]
            print(f"[online_loop] Randomized suite order for cycle {cycle}: {maps}")
    suite_cfgs = copy.deepcopy(suite_cfgs)
    carla_mgr = CarlaProcessManager(args)
    ev_id = "hero"
    obs_cfg = _load_online_obs_configs(args, mdl)
    rew_cfg = {"hero": {"entry_point": "reward.valeo_action:ValeoAction", "kwargs": {}}}
    term_cfg = {
        "hero": {
            "entry_point": "terminal.valeo_no_det_px:ValeoNoDetPx",
            "kwargs": {"eval_mode": False},
        }
    }
    ctx_len = args.context_length
    collect_state = _chunk_uses_states(mdl) or _chunk_uses_ppo_observation(mdl)
    online_state_dim = (
        6 if _chunk_uses_ppo_observation(mdl)
        else (_chunk_state_dim(mdl) if collect_state else 0)
    )

    def _make_env(port: int, cfg: dict):
        if not isinstance(cfg, dict):
            raise ValueError(f"Suite config must be dict, got {type(cfg).__name__}: {cfg!r}")
        if "env_id" not in cfg:
            raise ValueError(f"Suite config missing env_id: {cfg!r}")
        return gym.make(
            cfg["env_id"], obs_configs=obs_cfg, reward_configs=rew_cfg,
            terminal_configs=term_cfg, host="localhost", port=port,
            seed=cycle_seed, no_rendering=True, **cfg.get("env_configs", {}),
        )

    def _close_env(env):
        try:
            if env is not None:
                env.close()
        except Exception:
            pass

    n_added = 0
    n_seen_steps = 0
    n_eps_added = 0
    n_complete_eps = 0
    n_partial_eps = 0
    recent_completed: list[dict] = []
    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    episode_speeds: list[float] = []
    episode_partials: list[int] = []
    completed_episode_returns: list[float] = []
    completed_episode_lengths: list[int] = []
    completed_episode_speeds: list[float] = []
    partial_episode_returns: list[float] = []
    partial_episode_lengths: list[int] = []
    partial_episode_speeds: list[float] = []
    mppi_elite_weighted_vs_bc_scores: list[float] = []
    mppi_best_vs_bc_scores: list[float] = []
    video_episodes: dict[int, list[dict]] = {}
    video_enabled = (
        is_rank0()
        and _wandb_running()
        and int(args.online_video_every_cycles) > 0
        and cycle % int(args.online_video_every_cycles) == 0
    )
    video_record_limit = max(
        1,
        int(round(60.0 * float(args.carla_fps) / max(1, int(args.frame_stride)))),
    )
    collect_start_t = time.perf_counter()
    interleaved_pause_s = 0.0
    collect_prof = dict(
        raw_env_steps=0,
        policy_s=0.0,
        policy_profile_calls=0.0,
        env_step_s=0.0,
        carla_info_n=0,
        carla_tick_s=0.0,
        carla_reward_s=0.0,
        carla_obs_s=0.0,
        carla_total_s=0.0,
        per_env_total_s=[],
        per_env_info_n=[],
    )
    collect_prof.update({key: 0.0 for key in _POLICY_TIMING_KEYS})
    collect_last_log = dict(
        t=collect_start_t,
        live=0,
        raw=0,
        policy_s=0.0,
        policy_profile_calls=0.0,
        env_step_s=0.0,
        pause_s=0.0,
        **{key: 0.0 for key in _POLICY_TIMING_KEYS},
    )
    target_total_steps = max(0, int(args.min_collect_steps))
    target_total_eps = max(0, int(args.min_collect_episodes))
    collect_burst_steps = max(1, int(args.collect_burst_steps))
    last_burst_seen_steps = 0
    burst_index = 0
    burst_steps_by_env: dict[int, int] = {}
    virtual_cycle_steps = max(0, int(virtual_cycle_steps))
    mppi_cycle = int(cycle)
    mppi_cfg = _effective_mppi_cfg(args, mppi_cycle)
    if monitor_state is None:
        monitor_state = {}

    def _clear_live_segment(st: dict) -> None:
        """Clear replay fields without resetting the CARLA episode or planner."""
        st["ep_frames"] = []
        st["ep_acts"] = []
        st["ep_rews"] = []
        st["ep_dones"] = []
        st["ep_reward_factors"] = []
        st["ep_terminal_rewards"] = []
        st["ep_safety_events"] = []
        st["ep_reward_factor_valid"] = []
        st["ep_terminal_reward_valid"] = []
        st["ep_states"] = []

    def _record_mppi_diagnostics(st: dict) -> None:
        mppi_elite_weighted_vs_bc_scores.append(
            float(st.get("mppi_elite_weighted_vs_bc_score", 0.0))
        )
        mppi_best_vs_bc_scores.append(
            float(st.get("mppi_best_vs_bc_score", 0.0))
        )

    def _build_episode_payload(
        st: dict,
        final_frame: torch.Tensor,
        *,
        final_state: Optional[torch.Tensor] = None,
        partial: bool,
    ) -> dict:
        """Materialize one trajectory without modifying its live buffers."""
        n_actions = len(st["ep_acts"])
        if n_actions <= 0:
            raise RuntimeError("cannot materialize an empty online trajectory")
        aligned = {
            "frames": len(st["ep_frames"]),
            "rewards": len(st["ep_rews"]),
            "dones": len(st["ep_dones"]),
            "reward_factors": len(st["ep_reward_factors"]),
            "terminal_rewards": len(st["ep_terminal_rewards"]),
            "safety_events": len(st["ep_safety_events"]),
            "reward_factor_valid": len(st["ep_reward_factor_valid"]),
            "terminal_reward_valid": len(st["ep_terminal_reward_valid"]),
        }
        bad = {name: count for name, count in aligned.items() if count != n_actions}
        if bad:
            raise RuntimeError(
                "online trajectory fields are not action-aligned: "
                f"actions={n_actions}, mismatches={bad}"
            )
        final_frame = final_frame.cpu().contiguous()
        if _chunk_uses_ppo_observation(mdl):
            final_frame = final_frame.to(dtype=torch.uint8)
            if tuple(final_frame.shape) == (15, 192, 192):
                final_frame = pack_ppo_birdview(final_frame)
            elif tuple(final_frame.shape) != (3, 192, 192):
                raise RuntimeError(
                    f"invalid final PPO replay frame shape {tuple(final_frame.shape)}"
                )
            if any(tuple(frame.shape) != (3, 192, 192) for frame in st["ep_frames"]):
                raise RuntimeError("online PPO replay contains an unpacked history frame")
        ep_payload = {
            "obs": torch.stack([*st["ep_frames"], final_frame]),
            "act": torch.stack(st["ep_acts"]),
            "rew": torch.tensor(st["ep_rews"], dtype=torch.float32),
            "done": torch.tensor(st["ep_dones"], dtype=torch.float32),
            "reward_factors": torch.stack(st["ep_reward_factors"]),
            "terminal_reward": torch.tensor(
                st["ep_terminal_rewards"], dtype=torch.float32
            ),
            "safety_events": torch.stack(st["ep_safety_events"]),
            "reward_factor_valid": torch.tensor(
                st["ep_reward_factor_valid"], dtype=torch.bool
            ),
            "terminal_reward_valid": torch.tensor(
                st["ep_terminal_reward_valid"], dtype=torch.bool
            ),
            "partial": bool(partial),
        }
        if int(ep_payload["obs"].shape[0]) != n_actions + 1:
            raise RuntimeError(
                "online replay requires N+1 observations for N actions: "
                f"obs={int(ep_payload['obs'].shape[0])}, actions={n_actions}"
            )
        if partial and bool(ep_payload["done"][-1].item()):
            raise RuntimeError("a live burst snapshot cannot end with done=True")
        if collect_state:
            if len(st.get("ep_states", [])) != n_actions:
                raise RuntimeError(
                    "online state/action length mismatch: "
                    f"states={len(st.get('ep_states', []))} actions={n_actions}"
                )
            ep_payload["state_vec"] = torch.stack(st["ep_states"])
            if _chunk_uses_ppo_observation(mdl):
                if final_state is None:
                    final_state = st["ep_states"][-1]
                final_state = torch.as_tensor(
                    final_state, dtype=torch.float32
                ).reshape(-1).cpu().contiguous()
                if tuple(final_state.shape) != (6,):
                    raise RuntimeError(
                        "final ROACH PPO state must have shape (6,), got "
                        f"{tuple(final_state.shape)}"
                    )
                ep_payload["observation_state"] = torch.stack(
                    [*st["ep_states"], final_state]
                )
                if int(ep_payload["observation_state"].shape[0]) != n_actions + 1:
                    raise RuntimeError(
                        "online PPO replay requires N+1 observation states for N actions"
                    )
        return ep_payload

    def _run_collection_burst(
        active_snapshots: list[dict],
        active_states: Optional[list[dict]] = None,
        *,
        force: bool = False,
    ) -> None:
        nonlocal last_burst_seen_steps, burst_index, interleaved_pause_s
        nonlocal n_added, n_partial_eps, mppi_cycle, mppi_cfg
        if burst_callback is None:
            return
        fresh_steps = int(n_seen_steps - last_burst_seen_steps)
        if fresh_steps <= 0 or (not force and fresh_steps < collect_burst_steps):
            return
        accounted_steps = int(sum(burst_steps_by_env.values()))
        if accounted_steps != fresh_steps:
            raise RuntimeError(
                "interleaved burst step accounting mismatch: "
                f"aggregate={fresh_steps}, per_env={accounted_steps}, "
                f"breakdown={burst_steps_by_env}"
            )
        max_ep = int(args.max_buffer_episodes)
        if max_ep > 0 and len(replay_buffer) > max_ep:
            del replay_buffer[:len(replay_buffer) - max_ep]
        training_replay = [*replay_buffer, *active_snapshots]
        recent_replay = [*recent_completed, *active_snapshots]
        burst_stats = {
            "steps_by_env": dict(sorted(burst_steps_by_env.items())),
            "contributing_envs": len(burst_steps_by_env),
            "active_trajectories": len(active_snapshots),
            "completed_trajectories": len(recent_completed),
        }
        print(
            "[online_loop] Interleaved burst ready: "
            f"burst={burst_index}, fresh_steps={fresh_steps}, "
            f"replay={len(training_replay)} trajectories, "
            f"recent={len(recent_replay)} trajectories, "
            f"env_steps={burst_stats['steps_by_env']}"
        )
        pause_start = time.perf_counter()
        burst_callback(
            training_replay,
            recent_replay,
            fresh_steps,
            burst_index,
            burst_stats,
        )
        interleaved_pause_s += time.perf_counter() - pause_start
        if active_states is not None:
            if len(active_states) != len(active_snapshots):
                raise RuntimeError(
                    "active replay snapshot/state count mismatch: "
                    f"{len(active_snapshots)} != {len(active_states)}"
                )
            for snapshot, st in zip(active_snapshots, active_states):
                segment_steps = int(snapshot["act"].shape[0])
                replay_buffer.append(snapshot)
                n_added += segment_steps
                n_partial_eps += 1
                st["suite_steps"] = int(st.get("suite_steps", 0)) + segment_steps
                if force:
                    _store_video_episode(st)
                _clear_live_segment(st)
            if max_ep > 0 and len(replay_buffer) > max_ep:
                del replay_buffer[:len(replay_buffer) - max_ep]
        recent_completed.clear()
        burst_steps_by_env.clear()
        last_burst_seen_steps = n_seen_steps
        burst_index += 1
        if virtual_cycle_steps > 0:
            next_cycle = int(cycle) + int(n_seen_steps // virtual_cycle_steps)
            next_cycle = min(next_cycle, int(args.total_cycles) - 1)
            if next_cycle != mppi_cycle:
                mppi_cycle = next_cycle
                mppi_cfg = _effective_mppi_cfg(args, mppi_cycle)
                print(
                    "[online_loop] Persistent collection advanced to virtual "
                    f"cycle {mppi_cycle}"
                )
        # Training switches the live model to train mode. Collection must remain
        # deterministic and must never run transformer dropout.
        for module, _ in phase_modes:
            module.eval()
    if is_rank0():
        print(
            "[online_loop] MPPI effective params: "
            f"K={int(mppi_cfg['k'])}, "
            f"iters={int(mppi_cfg['iterations'])}, "
            f"elites={int(mppi_cfg['num_elites'])}, "
            f"elite_frac={float(mppi_cfg['elite_frac']):.3f}, "
            f"mix={float(mppi_cfg['mixture_coef']):.3f}, "
            f"init_std=({float(mppi_cfg['init_acc_std']):.3f},"
            f"{float(mppi_cfg['init_steer_std']):.3f}), "
            f"base_std=({float(mppi_cfg['base_acc_std']):.3f},"
            f"{float(mppi_cfg['base_steer_std']):.3f})"
        )

    try:
        carla_mgr.kill_running()
        online_stride = max(1, getattr(args, "frame_stride", 1))
        window_metrics = _OnlineWindowMetrics(
            monitor_state,
            window_steps=int(args.online_metric_window_steps),
            ema_tau=float(args.online_metric_ema_tau),
            baseline_windows=int(args.online_metric_baseline_windows),
        )

        def _targets_met() -> bool:
            return (
                (target_total_steps <= 0 or n_seen_steps >= target_total_steps)
                and (target_total_eps <= 0 or n_complete_eps >= target_total_eps)
            )

        def _record_live_step(env_i: int) -> None:
            nonlocal n_seen_steps
            n_seen_steps += 1
            env_i = int(env_i)
            burst_steps_by_env[env_i] = burst_steps_by_env.get(env_i, 0) + 1
            if args.collect_log_every > 0 and n_seen_steps % args.collect_log_every == 0:
                now = time.perf_counter()
                elapsed = max(
                    1e-6, now - collect_start_t - interleaved_pause_s
                )
                win_elapsed = max(
                    1e-6,
                    now
                    - collect_last_log["t"]
                    - (interleaved_pause_s - collect_last_log["pause_s"]),
                )
                live_rate = n_seen_steps / elapsed
                raw_rate = collect_prof["raw_env_steps"] / elapsed
                win_live = n_seen_steps - collect_last_log["live"]
                win_raw = collect_prof["raw_env_steps"] - collect_last_log["raw"]
                win_policy_s = collect_prof["policy_s"] - collect_last_log["policy_s"]
                win_env_s = collect_prof["env_step_s"] - collect_last_log["env_step_s"]
                msg = (
                    f"[online_loop] Phase B progress: live_steps="
                    f"{n_seen_steps}/{target_total_steps}, "
                    f"committed_steps={n_added}, eps={n_complete_eps}/{target_total_eps}, "
                    f"live_sps={live_rate:.2f} ({win_live / win_elapsed:.2f} win), "
                    f"raw_env_sps={raw_rate:.2f} ({win_raw / win_elapsed:.2f} win), "
                    f"policy_s={collect_prof['policy_s']:.1f} (+{win_policy_s:.1f}), "
                    f"env_step_s={collect_prof['env_step_s']:.1f} (+{win_env_s:.1f})"
                )
                info_n = int(collect_prof.get("carla_info_n", 0))
                if info_n > 0:
                    avg_tick = collect_prof["carla_tick_s"] / info_n
                    avg_reward = collect_prof["carla_reward_s"] / info_n
                    avg_obs = collect_prof["carla_obs_s"] / info_n
                    avg_total = collect_prof["carla_total_s"] / info_n
                    per_env = []
                    for env_i, total_s in enumerate(collect_prof.get("per_env_total_s", [])):
                        cnt = collect_prof.get("per_env_info_n", [])[env_i]
                        if cnt > 0:
                            per_env.append(f"{env_i}:{total_s / cnt:.3f}")
                    msg += (
                        f", carla_avg_s(tick={avg_tick:.3f}, reward={avg_reward:.3f}, "
                        f"obs={avg_obs:.3f}, total={avg_total:.3f})"
                    )
                    if per_env:
                        msg += f", per_env_total=[{','.join(per_env)}]"
                print(msg)
                if bool(args.profile_policy_timing):
                    win_calls = int(
                        collect_prof["policy_profile_calls"]
                        - collect_last_log["policy_profile_calls"]
                    )
                    section_values = {
                        key: collect_prof[key] - collect_last_log[key]
                        for key in _POLICY_TIMING_KEYS
                    }
                    accounted_s = sum(section_values.values())
                    denom = max(win_policy_s, 1e-9)
                    labels = (
                        ("input", "policy_input_s"),
                        ("encode", "policy_encode_s"),
                        ("context", "policy_context_s"),
                        ("prior", "policy_prior_s"),
                        ("candidate", "policy_candidate_s"),
                        ("expand", "policy_expand_s"),
                        ("wm_forward", "policy_model_s"),
                        ("score", "policy_score_s"),
                        ("elite", "policy_elite_s"),
                        ("finalize", "policy_finalize_s"),
                        ("output", "policy_output_s"),
                    )
                    parts = [
                        f"{label}={section_values[key]:.2f}s/"
                        f"{100.0 * section_values[key] / denom:.1f}%"
                        for label, key in labels
                    ]
                    unaccounted_s = max(0.0, win_policy_s - accounted_s)
                    per_call_ms = (
                        1000.0 * win_policy_s / win_calls if win_calls > 0 else 0.0
                    )
                    print(
                        "[online_loop] Policy timing window: "
                        f"calls={win_calls}, per_call={per_call_ms:.1f}ms, "
                        f"accounted={accounted_s:.2f}/{win_policy_s:.2f}s, "
                        + ", ".join(parts)
                        + f", other={unaccounted_s:.2f}s/"
                        f"{100.0 * unaccounted_s / denom:.1f}%"
                    )
                collect_last_log.update(
                    t=now, live=n_seen_steps, raw=collect_prof["raw_env_steps"],
                    policy_s=collect_prof["policy_s"],
                    policy_profile_calls=collect_prof["policy_profile_calls"],
                    env_step_s=collect_prof["env_step_s"],
                    pause_s=interleaved_pause_s,
                    **{key: collect_prof[key] for key in _POLICY_TIMING_KEYS},
                )

        def _record_carla_info(env_i: int, info: dict) -> None:
            if not isinstance(info, dict):
                return
            ev_info = info.get(ev_id, info)
            if not isinstance(ev_info, dict):
                return
            vals = {
                "carla_tick_s": ev_info.get("world_tick_time", None),
                "carla_reward_s": ev_info.get("reward_tick_time", None),
                "carla_obs_s": ev_info.get("obs_time", None),
                "carla_total_s": ev_info.get("step_total_time", None),
            }
            if vals["carla_total_s"] is None:
                return
            collect_prof["carla_info_n"] += 1
            for k, v in vals.items():
                if v is not None:
                    collect_prof[k] += float(v)
            per_total = collect_prof.get("per_env_total_s", [])
            per_count = collect_prof.get("per_env_info_n", [])
            if env_i < len(per_total):
                per_total[env_i] += float(vals["carla_total_s"])
                per_count[env_i] += 1

        def _extract_info_speed(info: dict) -> float | None:
            if not isinstance(info, dict):
                return None
            ev_info = info.get(ev_id, info)
            if not isinstance(ev_info, dict):
                return None
            for key in ("ego_speed", "ego_speed_xy", "ego_forward_speed"):
                if key not in ev_info:
                    continue
                try:
                    arr = np.asarray(ev_info[key], dtype=np.float32).reshape(-1)
                except Exception:
                    continue
                if arr.size == 0:
                    continue
                speed = float(arr[0])
                if np.isfinite(speed):
                    return speed
            return None

        def _record_step_speed(st: dict, info: dict) -> None:
            speed = _extract_info_speed(info)
            if speed is None:
                return
            st["last_speed"] = float(speed)
            st["ep_speed_sum"] = float(st.get("ep_speed_sum", 0.0)) + speed
            st["ep_speed_n"] = int(st.get("ep_speed_n", 0)) + 1

        def _reward_factor_labels(
            info: dict,
        ) -> tuple[torch.Tensor, float, torch.Tensor, bool, bool]:
            ev_info = info.get(ev_id, info) if isinstance(info, dict) else {}
            reward_debug = ev_info.get("reward_debug", {}) if isinstance(ev_info, dict) else {}
            terminal_debug = ev_info.get("terminal_debug", {}) if isinstance(ev_info, dict) else {}
            keys = ("ego_speed", "desired_speed", "lateral_distance", "angle_difference")
            factor_valid = all(key in reward_debug for key in keys) and online_stride == 1
            terminal_valid = "terminal_reward" in reward_debug and online_stride == 1
            factors = torch.tensor(
                [float(reward_debug.get(key, 0.0)) for key in keys],
                dtype=torch.float32,
            )
            events = torch.tensor(
                [
                    bool(terminal_debug.get("collision", False) or terminal_debug.get("collision_px", False)),
                    bool(terminal_debug.get("run_red_light", False)),
                    bool(terminal_debug.get("run_stop_sign", False)),
                ],
                dtype=torch.bool,
            )
            terminal_reward = float(reward_debug.get("terminal_reward", 0.0))
            return (
                factors,
                terminal_reward,
                events,
                bool(factor_valid),
                bool(terminal_valid),
            )

        def _record_window_metric(st: dict, info: dict) -> None:
            ev_info = info.get(ev_id, info) if isinstance(info, dict) else {}
            reward_debug = (
                ev_info.get("reward_debug", {}) if isinstance(ev_info, dict) else {}
            )
            reward_parts = None
            if online_stride == 1 and isinstance(reward_debug, dict):
                if all(key in reward_debug for key in _ONLINE_WINDOW_REWARD_KEYS):
                    reward_parts = {
                        key: float(reward_debug[key])
                        for key in _ONLINE_WINDOW_REWARD_KEYS
                    }
            events = st.get("pending_safety_events")
            if isinstance(events, torch.Tensor) and int(events.numel()) >= 3:
                safety_events = tuple(bool(value) for value in events[:3].tolist())
            else:
                safety_events = (False, False, False)
            payloads = window_metrics.add(
                int(st["suite_i"]),
                reward=float(st["acc_rew"]),
                speed=st.get("last_speed"),
                terminal=bool(st["acc_done"]),
                safety_events=safety_events,
                reward_parts=reward_parts,
            )
            for payload in payloads:
                print(
                    "[online_loop] Fixed window: "
                    f"index={int(payload['online/window_index'])}, "
                    f"steps={int(payload['online/window_total_steps'])}, "
                    f"return_mean={payload['online/window_return_mean']:.3f}, "
                    f"return_ema={payload['online/window_return_ema']:.3f}, "
                    f"speed_mean={payload['online/window_speed_mean']:.3f}, "
                    f"terminal_rate={payload['online/window_terminal_rate']:.5f}"
                )
                if _wandb_running():
                    wandb.log(payload, step=_current_log_step())

        def _record_video_decision(st: dict, frame, state_vec=None) -> None:
            if not video_enabled or int(st["suite_i"]) in video_episodes:
                return
            bc_seq = st.get("bc_action_seq")
            mppi_seq = st.get("mppi_action_seq")
            if not isinstance(bc_seq, torch.Tensor) or not isinstance(mppi_seq, torch.Tensor):
                return
            speed = float(st.get("last_speed", 0.0))
            if state_vec is not None:
                state_arr = np.asarray(state_vec, dtype=np.float32).reshape(-1)
                if state_arr.size >= 5:
                    speed = float(np.linalg.norm(state_arr[3:5]))
            bc_np = bc_seq.detach().cpu().numpy().astype(np.float32, copy=True)
            mppi_np = mppi_seq.detach().cpu().numpy().astype(np.float32, copy=True)
            candidate_seqs = st.get("mppi_candidate_seqs")
            best_candidate_seq = st.get("mppi_best_candidate_seq")
            candidate_np = (
                candidate_seqs.detach().cpu().numpy().astype(np.float32, copy=True)
                if isinstance(candidate_seqs, torch.Tensor) else None
            )
            best_candidate_np = (
                best_candidate_seq.detach().cpu().numpy().astype(np.float32, copy=True)
                if isinstance(best_candidate_seq, torch.Tensor) else None
            )
            delta0 = np.abs(mppi_np[0] - bc_np[0])
            intervention = (
                float(delta0[0]) / 2.0
                + float(delta0[min(1, delta0.shape[0] - 1)])
                / 2.0
            )
            records = st.setdefault("ep_video_records", [])
            records.append({
                "frame": np.asarray(frame, dtype=np.uint8).copy(),
                "bc_actions": bc_np,
                "mppi_actions": mppi_np,
                "executed_action": np.asarray(
                    st["cur_action_np"], dtype=np.float32
                ).copy(),
                "candidate_actions": candidate_np,
                "best_candidate_actions": best_candidate_np,
                "speed": speed,
                "intervention": intervention,
            })
            if len(records) > video_record_limit:
                del records[:len(records) - video_record_limit]

        def _store_video_episode(st: dict) -> None:
            env_i = int(st["suite_i"])
            if not video_enabled or env_i in video_episodes:
                return
            records = st.get("ep_video_records", [])
            if records:
                video_episodes[env_i] = records

        def _record_episode_metrics(st: dict, *, partial: bool = False) -> tuple[float, int]:
            ret = float(st.get("episode_return", 0.0))
            length = int(st.get("episode_length", 0))
            if length > 0:
                episode_returns.append(ret)
                episode_lengths.append(length)
                speed_n = int(st.get("ep_speed_n", 0))
                speed = None
                if speed_n > 0:
                    speed = float(st.get("ep_speed_sum", 0.0)) / speed_n
                    episode_speeds.append(speed)
                episode_partials.append(int(partial))
                if partial:
                    partial_episode_returns.append(ret)
                    partial_episode_lengths.append(length)
                    if speed is not None:
                        partial_episode_speeds.append(speed)
                else:
                    completed_episode_returns.append(ret)
                    completed_episode_lengths.append(length)
                    if speed is not None:
                        completed_episode_speeds.append(speed)
            return ret, length

        def _log_collection_metrics() -> None:
            if not _wandb_running():
                return
            payload = {
                "online/collected_steps": int(n_added),
                "online/live_steps": int(n_seen_steps),
                "online/episodes": int(n_eps_added),
                "online/completed_episodes": int(n_complete_eps),
                "online/partial_episodes": int(n_partial_eps),
                "online/buffer_episodes": int(len(replay_buffer)),
            }
            payload.update(_mppi_cfg_log_payload(mppi_cfg))
            if mppi_elite_weighted_vs_bc_scores:
                payload.update({
                    "mppi/elite_weighted_vs_bc_score_mean": float(
                        np.mean(mppi_elite_weighted_vs_bc_scores)
                    ),
                    "mppi/best_vs_bc_score_mean": float(
                        np.mean(mppi_best_vs_bc_scores)
                    ),
                })
            if episode_returns:
                partials = np.asarray(episode_partials, dtype=np.float32)
                payload["online/episode_partial_frac"] = float(partials.mean())
            if completed_episode_returns:
                rets = np.asarray(completed_episode_returns, dtype=np.float32)
                lens = np.asarray(completed_episode_lengths, dtype=np.float32)
                payload.update({
                    "online/episode_return_mean": float(rets.mean()),
                    "online/episode_return_std": float(rets.std()),
                    "online/episode_return_min": float(rets.min()),
                    "online/episode_return_max": float(rets.max()),
                    "online/episode_length_mean": float(lens.mean()),
                    "online/episode_length_min": float(lens.min()),
                    "online/episode_length_max": float(lens.max()),
                })
                if completed_episode_speeds:
                    speeds = np.asarray(completed_episode_speeds, dtype=np.float32)
                    payload.update({
                        "online/episode_speed_mean": float(speeds.mean()),
                        "online/episode_speed_std": float(speeds.std()),
                        "online/episode_speed_min": float(speeds.min()),
                        "online/episode_speed_max": float(speeds.max()),
                    })
            if partial_episode_returns:
                rets = np.asarray(partial_episode_returns, dtype=np.float32)
                lens = np.asarray(partial_episode_lengths, dtype=np.float32)
                payload.update({
                    "online/partial_return_mean": float(rets.mean()),
                    "online/partial_return_min": float(rets.min()),
                    "online/partial_return_max": float(rets.max()),
                    "online/partial_length_mean": float(lens.mean()),
                    "online/partial_length_min": float(lens.min()),
                    "online/partial_length_max": float(lens.max()),
                })
                if partial_episode_speeds:
                    speeds = np.asarray(partial_episode_speeds, dtype=np.float32)
                    payload.update({
                        "online/partial_speed_mean": float(speeds.mean()),
                        "online/partial_speed_min": float(speeds.min()),
                        "online/partial_speed_max": float(speeds.max()),
                    })
            wandb.log(payload, step=_current_log_step())

        def _log_online_rollout_videos() -> None:
            if not video_episodes or not _wandb_running():
                return
            bv_cfg = obs_cfg[ev_id][
                "ppo_birdview"
                if _chunk_uses_ppo_observation(mdl)
                else "birdview"
            ]
            source_width = max(1.0, float(bv_cfg.get("width_in_pixels", mdl["W"])))
            spatial_scale = float(mdl["W"]) / source_width
            pixels_per_meter = float(bv_cfg.get("pixels_per_meter", 5.0)) * spatial_scale
            pixels_to_bottom = float(
                bv_cfg.get("pixels_ev_to_bottom", source_width / 2.0)
            ) * spatial_scale
            ego_x = float(mdl["W"]) / 2.0
            ego_y = float(mdl["H"]) - pixels_to_bottom
            video_fps = max(1, int(round(float(args.carla_fps) / online_stride)))
            target_frames = max(1, 12 * video_fps)
            pre_frames = max(0, 4 * video_fps)
            dt = float(online_stride) / max(float(args.carla_fps), 1.0)
            payload = {}
            with tempfile.TemporaryDirectory(
                prefix=f"safer_online_cycle_{cycle:04d}_",
            ) as tmp_dir:
                for env_i, records in sorted(video_episodes.items()):
                    if not records:
                        continue
                    interventions = np.asarray(
                        [float(rec["intervention"]) for rec in records],
                        dtype=np.float32,
                    )
                    event_i = int(np.argmax(interventions))
                    if float(interventions[event_i]) < 0.05:
                        start = max(0, len(records) - target_frames)
                        end = len(records)
                    else:
                        start = max(0, event_i - pre_frames)
                        end = min(len(records), start + target_frames)
                        start = max(0, end - target_frames)
                    clip = records[start:end]
                    output_path = Path(tmp_dir) / f"env_{env_i}.mp4"
                    encoder = ImageEncoder(
                        str(output_path),
                        (int(mdl["H"]), int(mdl["W"]), 3),
                        fps=video_fps,
                    )
                    try:
                        for rec in clip:
                            encoder.capture_frame(
                                _draw_action_sequences_on_bev(
                                    rec["frame"],
                                    bc_actions=rec["bc_actions"],
                                    mppi_actions=rec["mppi_actions"],
                                    executed_action=rec.get("executed_action"),
                                    candidate_actions=rec.get("candidate_actions"),
                                    best_candidate_actions=rec.get("best_candidate_actions"),
                                    initial_speed=float(rec["speed"]),
                                    dt=dt,
                                    pixels_per_meter=pixels_per_meter,
                                    ego_x=ego_x,
                                    ego_y=ego_y,
                                )
                            )
                    finally:
                        encoder.close()
                    payload[f"online_rollout/env_{env_i}"] = wandb.Video(
                        str(output_path),
                        fps=video_fps,
                        format="mp4",
                    )
                if payload:
                    wandb.log(payload, step=_current_log_step())

        def _connect_env(suite_i: int, cfg: dict, port: int, restart: bool = False, ensure_started: bool = True):
            if restart:
                carla_mgr.start(port, restart=True)
            elif ensure_started:
                carla_mgr.start(port)
            env = None
            for env_attempt in range(MAX_ENV_RETRIES):
                try:
                    return _make_env(port, cfg)
                except Exception as exc:
                    print(f"[online_loop] Suite {suite_i} port {port}: "
                          f"env create attempt {env_attempt+1}/{MAX_ENV_RETRIES}: {exc}")
                    _close_env(env)
                    env = None
                    if env_attempt < MAX_ENV_RETRIES - 1:
                        carla_mgr.start(port, restart=True)
                        time.sleep(RETRY_SLEEP_S)
            return None

        def _reset_episode(st: dict) -> bool:
            try:
                if bool(getattr(args, "random_task_reset", True)) and st["n_tasks"] > 1:
                    task_i = int(st["rng"].integers(0, st["n_tasks"]))
                else:
                    task_i = st["task_cursor"] % st["n_tasks"]
                    st["task_cursor"] += 1
                st["env"].set_task_idx(task_i)
                st["obs"] = st["env"].reset()
                st["task_i"] = task_i
                st["z_hist"] = []
                st["a_hist"] = []
                st["state_hist"] = []
                st["ep_frames"], st["ep_acts"], st["ep_rews"], st["ep_dones"] = [], [], [], []
                st["ep_reward_factors"] = []
                st["ep_terminal_rewards"] = []
                st["ep_safety_events"] = []
                st["ep_reward_factor_valid"] = []
                st["ep_terminal_reward_valid"] = []
                st["ep_states"] = []
                st["ep_video_records"] = []
                st["ep_speed_sum"] = 0.0
                st["ep_speed_n"] = 0
                st["episode_return"] = 0.0
                st["episode_length"] = 0
                st["last_speed"] = 0.0
                st["tick"] = 0
                st["cur_action_np"] = np.zeros(2, dtype=np.float32)
                st["pending_frame"] = None
                st["pending_a16"] = None
                st["pending_state"] = None
                st["pending_reward_factors"] = None
                st["pending_terminal_reward"] = 0.0
                st["pending_safety_events"] = None
                st["pending_reward_factor_valid"] = False
                st["pending_terminal_reward_valid"] = False
                st["mppi_mean"] = None
                st["mppi_std"] = None
                st["bc_action_seq"] = None
                st["mppi_action_seq"] = None
                st["mppi_elite_weighted_vs_bc_score"] = 0.0
                st["mppi_best_vs_bc_score"] = 0.0
                st["mppi_best_candidate_seq"] = None
                st["mppi_candidate_seqs"] = None
                st["acc_rew"] = 0.0
                st["acc_done"] = False
                st["done"] = False
                return True
            except Exception as exc:
                print(f"[online_loop] Suite {st['suite_i']} reset failed: {exc}")
                return False

        def _restart_state(st: dict) -> bool:
            _close_env(st.get("env"))
            env = _connect_env(st["suite_i"], st["cfg"], st["port"], restart=True)
            if env is None:
                print(f"[online_loop] Suite {st['suite_i']}: reconnect failed, dropping env.")
                return False
            st["env"] = env
            st["n_tasks"] = max(1, int(env.num_tasks))
            return _reset_episode(st)

        def _append_episode(st: dict, final_obs: dict, *, partial: bool = False) -> None:
            nonlocal n_added, n_eps_added, n_complete_eps, n_partial_eps
            if not st["ep_frames"]:
                return
            try:
                term_frame = _obs_ev_to_frame_uint8(final_obs[ev_id], mdl)
            except Exception:
                term_frame = st["ep_frames"][-1].clone()

            final_state = None
            if collect_state:
                try:
                    final_state = torch.from_numpy(
                        _obs_ev_to_online_state_np(final_obs[ev_id], mdl)
                    ).float().cpu().contiguous()
                except Exception:
                    final_state = st["ep_states"][-1].clone()

            N = len(st["ep_acts"])
            episode_length = int(st.get("episode_length", N))
            ep_payload = _build_episode_payload(
                st,
                term_frame,
                final_state=final_state,
                partial=partial,
            )
            replay_buffer.append(ep_payload)
            if not partial:
                recent_completed.append(ep_payload)
            ep_return, _ = _record_episode_metrics(st, partial=partial)
            _store_video_episode(st)
            n_added += N
            n_eps_added += 1
            if partial:
                n_partial_eps += 1
            else:
                n_complete_eps += 1
            st["suite_steps"] += N
            st["suite_eps"] += 1
            status = "partial flush" if partial else f"task {st['task_i']} →"
            print(f"[online_loop] Phase B: suite {st['suite_i']} {status} "
                  f"{episode_length if not partial else N} steps "
                  f"(suite_eps={st['suite_eps']} suite_steps={st['suite_steps']}; "
                  f"overall: {n_complete_eps}/{target_total_eps} completed eps, "
                  f"{n_seen_steps}/{target_total_steps} live steps, "
                  f"{n_added} committed; return={ep_return:.3f}; "
                  f"buffer={len(replay_buffer)} eps)")

        def _step_state(st: dict) -> None:
            obs_ev = st["obs"][ev_id]
            if st["tick"] % online_stride == 0:
                t_policy = time.perf_counter()
                action_np, _, obs_cpu = _policy_step_online(
                    obs_ev, st["z_hist"], st["a_hist"], mdl, args, device, ctx_len,
                    state_history=st.get("state_hist"),
                    planner_state=st,
                    mppi_cfg=mppi_cfg,
                )
                collect_prof["policy_s"] += time.perf_counter() - t_policy
                st["cur_action_np"] = action_np
                st["pending_frame"] = obs_cpu
                _record_mppi_diagnostics(st)
                if video_enabled:
                    video_state = (
                        _obs_ev_to_online_state_np(obs_ev, mdl)
                        if collect_state else None
                    )
                    _record_video_decision(
                        st,
                        _obs_ev_to_frame_uint8(obs_ev, mdl),
                        video_state,
                    )
                if collect_state:
                    st["pending_state"] = torch.from_numpy(
                        _obs_ev_to_online_state_np(obs_ev, mdl)
                    ).to(dtype=torch.float32).cpu().contiguous()
                a16 = torch.zeros(16)
                a16[0] = float(action_np[0])
                a16[1] = float(action_np[1])
                st["pending_a16"] = a16

            t_env = time.perf_counter()
            obs, rew_d, done_d, _ = st["env"].step({
                ev_id: _action_to_carla_control(st["cur_action_np"])
            })
            collect_prof["env_step_s"] += time.perf_counter() - t_env
            collect_prof["raw_env_steps"] += 1
            _record_carla_info(0, _)
            _record_step_speed(st, _)
            (
                st["pending_reward_factors"],
                st["pending_terminal_reward"],
                st["pending_safety_events"],
                st["pending_reward_factor_valid"],
                st["pending_terminal_reward_valid"],
            ) = _reward_factor_labels(_)
            env_rew = float(rew_d[ev_id])
            done = bool(done_d[ev_id])
            st["acc_rew"] += env_rew
            st["acc_done"] = st["acc_done"] or done

            if (st["tick"] + 1) % online_stride == 0 or done:
                if st["pending_frame"] is not None:
                    st["ep_frames"].append(st["pending_frame"])
                    st["ep_acts"].append(st["pending_a16"])
                    if collect_state:
                        if st.get("pending_state") is None:
                            raise RuntimeError("missing pending_state while collect_state=True")
                        st["ep_states"].append(st["pending_state"])
                    st["ep_rews"].append(st["acc_rew"])
                    st["ep_dones"].append(1.0 if st["acc_done"] else 0.0)
                    st["ep_reward_factors"].append(st["pending_reward_factors"])
                    st["ep_terminal_rewards"].append(
                        float(st["pending_terminal_reward"])
                    )
                    st["ep_safety_events"].append(st["pending_safety_events"])
                    st["ep_reward_factor_valid"].append(
                        bool(st["pending_reward_factor_valid"])
                    )
                    st["ep_terminal_reward_valid"].append(
                        bool(st["pending_terminal_reward_valid"])
                    )
                    st["episode_return"] += float(st["acc_rew"])
                    st["episode_length"] += 1
                    _record_window_metric(st, _)
                    _record_live_step(int(st["suite_i"]))
                st["acc_rew"] = 0.0
                st["acc_done"] = False
                st["pending_frame"] = None
                st["pending_a16"] = None
                st["pending_state"] = None
                st["pending_reward_factors"] = None
                st["pending_terminal_reward"] = 0.0
                st["pending_safety_events"] = None
                st["pending_reward_factor_valid"] = False
                st["pending_terminal_reward_valid"] = False

            st["tick"] += 1
            st["obs"] = obs
            if done:
                _append_episode(st, obs)
                if not _targets_met():
                    if not _reset_episode(st):
                        raise RuntimeError("episode reset failed")

        ports = [
            args.base_carla_port + suite_i * args.carla_port_stride
            for suite_i in range(len(suite_cfgs))
        ]
        if args.manage_carla:
            for port in ports:
                carla_mgr.start(port, wait=False)
            time.sleep(max(0.0, float(args.carla_start_sleep)))

        use_subproc = (len(suite_cfgs) > 1) and not bool(args.dummy_vec_env)
        if use_subproc:
            try:
                from stable_baselines3.common.vec_env import SubprocVecEnv
            except ImportError as exc:
                raise ImportError(
                    "SubprocVecEnv collection requires stable-baselines3. "
                    "Install it or run with --dummy_vec_env for debug."
                ) from exc

            def _collection_env_fns(session_index: int):
                session_seed = int(cycle_seed) + 104729 * int(session_index)
                return [
                    partial(
                        _make_online_carla_env,
                        cfg,
                        ports[suite_i],
                        obs_cfg,
                        rew_cfg,
                        term_cfg,
                        session_seed,
                        ev_id,
                        suite_i,
                        collect_state,
                        online_state_dim,
                        bool(args.random_task_reset),
                    )
                    for suite_i, cfg in enumerate(suite_cfgs)
                ]

            def _new_vector_state(env_i: int, port: int) -> dict:
                return {
                    "suite_i": env_i,
                    "port": port,
                    "z_hist": [],
                    "a_hist": [],
                    "state_hist": [],
                    "ep_frames": [],
                    "ep_acts": [],
                    "ep_rews": [],
                    "ep_dones": [],
                    "ep_reward_factors": [],
                    "ep_terminal_rewards": [],
                    "ep_safety_events": [],
                    "ep_reward_factor_valid": [],
                    "ep_terminal_reward_valid": [],
                    "ep_states": [],
                    "ep_video_records": [],
                    "ep_speed_sum": 0.0,
                    "ep_speed_n": 0,
                    "episode_return": 0.0,
                    "episode_length": 0,
                    "last_speed": 0.0,
                    "tick": 0,
                    "cur_action_np": np.zeros(2, dtype=np.float32),
                    "pending_frame": None,
                    "pending_a16": None,
                    "pending_state": None,
                    "pending_reward_factors": None,
                    "pending_terminal_reward": 0.0,
                    "pending_safety_events": None,
                    "pending_reward_factor_valid": False,
                    "pending_terminal_reward_valid": False,
                    "mppi_mean": None,
                    "mppi_std": None,
                    "bc_action_seq": None,
                    "mppi_action_seq": None,
                    "mppi_best_candidate_seq": None,
                    "mppi_candidate_seqs": None,
                    "acc_rew": 0.0,
                    "acc_done": False,
                    "suite_steps": 0,
                    "suite_eps": 0,
                }

            vec_env = SubprocVecEnv(
                _collection_env_fns(0),
                start_method=args.vec_start_method,
            )
            try:
                try:
                    obs_batch = vec_env.reset()  # frame array or dict(frame,state_vec)
                except EOFError as exc:
                    if is_rank0():
                        print(
                            "[online_loop] SubprocVecEnv worker died during reset. "
                            "Most often this is an invalid CARLA task/env config or "
                            "a simulator crash; rerun once with USE_DUMMY_VEC_ENV=1 "
                            "to expose the original worker traceback."
                        )
                    raise exc

                n_envs = int(vec_env.num_envs)
                ports_active = ports[:n_envs]
                states = [
                    _new_vector_state(env_i, ports_active[env_i])
                    for env_i in range(n_envs)
                ]

                window_metrics.set_active_envs(range(n_envs))
                print(f"[online_loop] SubprocVecEnv collection active: n_envs={n_envs} "
                      f"ports={ports_active} start_method={args.vec_start_method}")
                collect_prof["per_env_total_s"] = [0.0 for _ in range(n_envs)]
                collect_prof["per_env_info_n"] = [0 for _ in range(n_envs)]

                def _vector_active_snapshots(current_obs_batch) -> tuple[list[dict], list[dict]]:
                    current_frames = _vec_obs_frames(current_obs_batch)
                    current_states = _vec_obs_states(current_obs_batch)
                    snapshots = []
                    owners = []
                    for env_i, st in enumerate(states):
                        if not st["ep_frames"]:
                            continue
                        final_frame = torch.from_numpy(
                            np.asarray(current_frames[env_i])
                        ).to(dtype=torch.uint8).cpu().contiguous()
                        snapshots.append(
                            _build_episode_payload(
                                st,
                                final_frame,
                                final_state=(
                                    torch.from_numpy(
                                        np.asarray(
                                            current_states[env_i], dtype=np.float32
                                        )
                                    )
                                    if current_states is not None
                                    else None
                                ),
                                partial=True,
                            )
                        )
                        owners.append(st)
                    return snapshots, owners

                while states and not _targets_met():
                    obs_frames = _vec_obs_frames(obs_batch)
                    obs_states = _vec_obs_states(obs_batch)
                    actions = np.zeros((n_envs, 2), dtype=np.float32)
                    need_action = [
                        env_i for env_i, st in enumerate(states)
                        if st["tick"] % online_stride == 0
                    ]
                    if need_action:
                        frame_batch = obs_frames[need_action]
                        state_batch = obs_states[need_action] if obs_states is not None else None
                        t_policy = time.perf_counter()
                        action_batch, _, obs_items = _policy_step_batch_from_frames_uint8(
                            frame_batch,
                            [states[i] for i in need_action],
                            mdl,
                            args,
                            device,
                            ctx_len,
                            state_vecs=state_batch,
                            mppi_cfg=mppi_cfg,
                            timing_profile=(
                                collect_prof if bool(args.profile_policy_timing) else None
                            ),
                        )
                        collect_prof["policy_s"] += time.perf_counter() - t_policy
                        for j, env_i in enumerate(need_action):
                            st = states[env_i]
                            action_np = action_batch[j]
                            st["cur_action_np"] = action_np
                            st["pending_frame"] = obs_items[j]
                            _record_mppi_diagnostics(st)
                            if video_enabled:
                                _record_video_decision(
                                    st,
                                    frame_batch[j],
                                    state_batch[j] if state_batch is not None else None,
                                )
                            if collect_state:
                                if state_batch is None:
                                    raise RuntimeError("SubprocVecEnv did not return state_vec while collect_state=True")
                                st["pending_state"] = torch.from_numpy(
                                    np.asarray(state_batch[j], dtype=np.float32)
                                ).to(dtype=torch.float32).cpu().contiguous()
                            a16 = torch.zeros(16)
                            a16[0] = float(action_np[0])
                            a16[1] = float(action_np[1])
                            st["pending_a16"] = a16

                    for env_i, st in enumerate(states):
                        actions[env_i] = st["cur_action_np"]

                    t_env = time.perf_counter()
                    try:
                        next_obs_batch, rewards, dones, infos = vec_env.step(actions)
                    except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
                        collect_prof["env_step_s"] += time.perf_counter() - t_env
                        print(
                            "[online_loop] SubprocVecEnv worker died during step; "
                            f"ending this collection cycle with committed={n_added}, "
                            f"live={n_seen_steps}. Error: {type(exc).__name__}: {exc}"
                        )
                        print(
                            "[online_loop] Check the worker traceback above. "
                            "If none is printed, CARLA likely terminated the worker process."
                        )
                        break
                    collect_prof["env_step_s"] += time.perf_counter() - t_env
                    collect_prof["raw_env_steps"] += n_envs

                    for env_i, st in enumerate(states):
                        _record_carla_info(env_i, infos[env_i])
                        _record_step_speed(st, infos[env_i])
                        (
                            st["pending_reward_factors"],
                            st["pending_terminal_reward"],
                            st["pending_safety_events"],
                            st["pending_reward_factor_valid"],
                            st["pending_terminal_reward_valid"],
                        ) = _reward_factor_labels(infos[env_i])
                        env_rew = float(rewards[env_i])
                        done = bool(dones[env_i])
                        st["acc_rew"] += env_rew
                        st["acc_done"] = st["acc_done"] or done

                        if (st["tick"] + 1) % online_stride == 0 or done:
                            if st["pending_frame"] is not None:
                                st["ep_frames"].append(st["pending_frame"])
                                st["ep_acts"].append(st["pending_a16"])
                                if collect_state:
                                    if st.get("pending_state") is None:
                                        raise RuntimeError("missing pending_state while collect_state=True")
                                    st["ep_states"].append(st["pending_state"])
                                st["ep_rews"].append(st["acc_rew"])
                                st["ep_dones"].append(1.0 if st["acc_done"] else 0.0)
                                st["ep_reward_factors"].append(st["pending_reward_factors"])
                                st["ep_terminal_rewards"].append(
                                    float(st["pending_terminal_reward"])
                                )
                                st["ep_safety_events"].append(st["pending_safety_events"])
                                st["ep_reward_factor_valid"].append(
                                    bool(st["pending_reward_factor_valid"])
                                )
                                st["ep_terminal_reward_valid"].append(
                                    bool(st["pending_terminal_reward_valid"])
                                )
                                st["episode_return"] += float(st["acc_rew"])
                                st["episode_length"] += 1
                                _record_window_metric(st, infos[env_i])
                                _record_live_step(int(st["suite_i"]))
                            st["acc_rew"] = 0.0
                            st["acc_done"] = False
                            st["pending_frame"] = None
                            st["pending_a16"] = None
                            st["pending_state"] = None
                            st["pending_reward_factors"] = None
                            st["pending_terminal_reward"] = 0.0
                            st["pending_safety_events"] = None
                            st["pending_reward_factor_valid"] = False
                            st["pending_terminal_reward_valid"] = False

                        st["tick"] += 1
                        if done:
                            term_obs = infos[env_i].get("terminal_observation", None)
                            final_frame_np = _vec_obs_frames(term_obs) if term_obs is not None else obs_frames[env_i]
                            final_state_np = (
                                _vec_obs_states(term_obs)
                                if term_obs is not None
                                else (
                                    obs_states[env_i]
                                    if obs_states is not None
                                    else None
                                )
                            )
                            final_frame = torch.from_numpy(
                                np.asarray(final_frame_np)
                            ).to(dtype=torch.uint8).cpu().contiguous()

                            if st["ep_frames"]:
                                N = len(st["ep_acts"])
                                episode_length = int(st["episode_length"])
                                ep_payload = _build_episode_payload(
                                    st,
                                    final_frame,
                                    final_state=(
                                        torch.from_numpy(
                                            np.asarray(final_state_np, dtype=np.float32)
                                        )
                                        if final_state_np is not None
                                        else None
                                    ),
                                    partial=False,
                                )
                                replay_buffer.append(ep_payload)
                                recent_completed.append(ep_payload)
                                ep_return, _ = _record_episode_metrics(st, partial=False)
                                _store_video_episode(st)
                                n_added += N
                                n_eps_added += 1
                                n_complete_eps += 1
                                st["suite_steps"] += N
                                st["suite_eps"] += 1
                                task_i = infos[env_i].get("task_i", "?")
                                print(f"[online_loop] Phase B: env {env_i} port {st['port']} "
                                      f"task {task_i} -> {episode_length} steps "
                                      f"(env_eps={st['suite_eps']} env_steps={st['suite_steps']}; "
                                      f"overall: {n_complete_eps}/{target_total_eps} completed eps, "
                                      f"{n_seen_steps}/{target_total_steps} live steps, "
                                      f"{n_added} committed; return={ep_return:.3f}; "
                                      f"buffer={len(replay_buffer)} eps)")

                            st["z_hist"] = []
                            st["a_hist"] = []
                            st["state_hist"] = []
                            st["ep_frames"], st["ep_acts"], st["ep_rews"], st["ep_dones"] = [], [], [], []
                            st["ep_reward_factors"] = []
                            st["ep_terminal_rewards"] = []
                            st["ep_safety_events"] = []
                            st["ep_reward_factor_valid"] = []
                            st["ep_terminal_reward_valid"] = []
                            st["ep_states"] = []
                            st["ep_video_records"] = []
                            st["ep_speed_sum"] = 0.0
                            st["ep_speed_n"] = 0
                            st["episode_return"] = 0.0
                            st["episode_length"] = 0
                            st["last_speed"] = 0.0
                            st["tick"] = 0
                            st["cur_action_np"] = np.zeros(2, dtype=np.float32)
                            st["pending_frame"] = None
                            st["pending_a16"] = None
                            st["pending_state"] = None
                            st["pending_reward_factors"] = None
                            st["pending_terminal_reward"] = 0.0
                            st["pending_safety_events"] = None
                            st["pending_reward_factor_valid"] = False
                            st["pending_terminal_reward_valid"] = False
                            st["mppi_mean"] = None
                            st["mppi_std"] = None
                            st["bc_action_seq"] = None
                            st["mppi_action_seq"] = None
                            st["mppi_best_candidate_seq"] = None
                            st["mppi_candidate_seqs"] = None
                            st["acc_rew"] = 0.0
                            st["acc_done"] = False

                    obs_batch = next_obs_batch
                    if (
                        burst_callback is not None
                        and n_seen_steps - last_burst_seen_steps >= collect_burst_steps
                    ):
                        snapshots, owners = _vector_active_snapshots(obs_batch)
                        _run_collection_burst(snapshots, owners)

                obs_frames = _vec_obs_frames(obs_batch)
                obs_states = _vec_obs_states(obs_batch)
                snapshots, owners = _vector_active_snapshots(obs_batch)
                _run_collection_burst(snapshots, owners, force=True)
                for env_i, st in enumerate(states):
                    if not st["ep_frames"]:
                        continue
                    final_frame = torch.from_numpy(
                        np.asarray(obs_frames[env_i])
                    ).to(dtype=torch.uint8).cpu().contiguous()
                    N = len(st["ep_acts"])
                    ep_payload = _build_episode_payload(
                        st,
                        final_frame,
                        final_state=(
                            torch.from_numpy(
                                np.asarray(obs_states[env_i], dtype=np.float32)
                            )
                            if obs_states is not None
                            else None
                        ),
                        partial=True,
                    )
                    replay_buffer.append(ep_payload)
                    ep_return, _ = _record_episode_metrics(st, partial=True)
                    _store_video_episode(st)
                    n_added += N
                    n_eps_added += 1
                    n_partial_eps += 1
                    st["suite_steps"] += N
                    st["suite_eps"] += 1
                    print(f"[online_loop] Phase B: env {env_i} port {st['port']} "
                          f"partial flush -> {N} steps "
                          f"(env_eps={st['suite_eps']} env_steps={st['suite_steps']}; "
                          f"overall: {n_complete_eps}/{target_total_eps} completed eps, "
                          f"{n_seen_steps}/{target_total_steps} live steps, "
                          f"{n_added} committed; return={ep_return:.3f}; "
                          f"buffer={len(replay_buffer)} eps)")

                max_ep = args.max_buffer_episodes
                if max_ep > 0 and len(replay_buffer) > max_ep:
                    del replay_buffer[:len(replay_buffer) - max_ep]

                elapsed = max(
                    1e-6,
                    time.perf_counter() - collect_start_t - interleaved_pause_s,
                )
                print(f"[online_loop] Phase B done: +{n_added} steps, buffer={len(replay_buffer)} eps "
                      f"(elapsed={elapsed:.1f}s, live_sps={n_seen_steps / elapsed:.2f}, "
                      f"raw_env_sps={collect_prof['raw_env_steps'] / elapsed:.2f}, "
                      f"policy_s={collect_prof['policy_s']:.1f}, "
                      f"env_step_s={collect_prof['env_step_s']:.1f}, "
                      f"train_pause_s={interleaved_pause_s:.1f})")
                _log_collection_metrics()
                _log_online_rollout_videos()
                return n_added
            finally:
                if vec_env is not None:
                    procs = list(getattr(vec_env, "processes", []))
                    # After a dead worker, close() re-reads every pipe from the first: it stops at the dead one and
                    # leaves the workers after it running with their traffic-manager ports bound, so the next session
                    # cannot start, or it waits forever on a result already read. Those workers are killed instead.
                    if getattr(vec_env, "waiting", False) or not all(p.is_alive() for p in procs):
                        for p in procs:
                            if p.is_alive():
                                p.kill()
                            p.join(timeout=10)
                        for remote in getattr(vec_env, "remotes", []):
                            remote.close()
                    else:
                        try:
                            vec_env.close()
                        except Exception:
                            pass

        states = []
        for suite_i, cfg in enumerate(suite_cfgs):
            port = ports[suite_i]
            env = _connect_env(suite_i, cfg, port, restart=False, ensure_started=not args.manage_carla)
            if env is None:
                print(f"[online_loop] Suite {suite_i}: gave up after {MAX_ENV_RETRIES} "
                      f"connect attempts, skipping suite.")
                continue
            st = {
                "suite_i": suite_i, "cfg": cfg, "port": port, "env": env,
                "n_tasks": max(1, int(env.num_tasks)), "task_cursor": 0,
                "rng": np.random.default_rng(int(cycle_seed) + 1009 * int(suite_i)),
                "suite_steps": 0, "suite_eps": 0, "failures": 0,
            }
            if _reset_episode(st):
                states.append(st)
            else:
                _close_env(env)

        print(f"[online_loop] Vector collection active: n_envs={len(states)} "
              f"ports={[st['port'] for st in states]}")
        window_metrics.set_active_envs(st["suite_i"] for st in states)

        def _sequential_active_snapshots() -> tuple[list[dict], list[dict]]:
            snapshots = []
            owners = []
            for st in states:
                if not st.get("ep_frames"):
                    continue
                obs_ev = st["obs"][ev_id]
                final_frame = _obs_ev_to_frame_uint8(obs_ev, mdl)
                snapshots.append(
                    _build_episode_payload(
                        st,
                        final_frame,
                        final_state=(
                            torch.from_numpy(
                                _obs_ev_to_online_state_np(obs_ev, mdl)
                            )
                            if collect_state
                            else None
                        ),
                        partial=True,
                    )
                )
                owners.append(st)
            return snapshots, owners

        while states and not _targets_met():
            for st in list(states):
                if _targets_met():
                    break
                try:
                    _step_state(st)
                    st["failures"] = 0
                except Exception as exc:
                    st["failures"] += 1
                    print(f"[online_loop] Suite {st['suite_i']} task {st.get('task_i', '?')} "
                          f"step/reset failure {st['failures']}/{MAX_TASK_RETRIES}: {exc}")
                    if st["failures"] >= MAX_TASK_RETRIES or not _restart_state(st):
                        _close_env(st.get("env"))
                        states.remove(st)
                        print(f"[online_loop] Suite {st['suite_i']}: removed from vector collection.")
            if (
                burst_callback is not None
                and n_seen_steps - last_burst_seen_steps >= collect_burst_steps
            ):
                snapshots, owners = _sequential_active_snapshots()
                _run_collection_burst(snapshots, owners)

        snapshots, owners = _sequential_active_snapshots()
        _run_collection_burst(snapshots, owners, force=True)
        for st in states:
            if st.get("ep_frames"):
                _append_episode(st, st["obs"], partial=True)

        for st in states:
            _close_env(st.get("env"))

        max_ep = args.max_buffer_episodes
        if max_ep > 0 and len(replay_buffer) > max_ep:
            del replay_buffer[:len(replay_buffer) - max_ep]

        print(f"[online_loop] Phase B done: +{n_added} steps, buffer={len(replay_buffer)} eps")
        _log_collection_metrics()
        _log_online_rollout_videos()
        return n_added
    finally:
        if args.carla_stop_after_collection:
            carla_mgr.stop_all()
        for m, was_training in phase_modes:
            m.train(was_training)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

COLLECTION_RESTARTS = 10      # fresh CARLA sessions after a dead worker, per persistent run


def save_ckpt(args, mdl, cycle, global_step, ema_state, wandb_run_id, opts: Optional[dict] = None):
    if not is_rank0():
        return
    if mdl.get("chunk_world_model") is None:
        raise RuntimeError("online-loop checkpointing requires chunk_world_model")
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    payload = {
        "cycle": cycle, "global_step": global_step,
        "online_loop_mode": ONLINE_LOOP_MODE,
        "online_update_scope": str(args.online_update_scope),
        "ema_state": ema_state, "wandb_run_id": wandb_run_id,
        "pretrained_value_scoring": bool(
            getattr(args, "pretrained_value_scoring", False)
        ),
        "chunk_world_model": mdl["chunk_world_model"].state_dict(),
    }
    target_scorers = mdl.get("target_scorers")
    if isinstance(target_scorers, nn.ModuleDict):
        payload["target_scorers"] = target_scorers.state_dict()
        payload["online_scorer_ema_tau"] = float(args.online_scorer_ema_tau)
    target_value_head = mdl.get("target_value_head")
    if isinstance(target_value_head, nn.Module):
        payload["target_value_head"] = target_value_head.state_dict()
        payload["value_score_weight"] = _online_value_score_weight(
            args, int(global_step)
        )
    # Online-adapted risk head: the EMA copy is what the planner and eval_carla score with;
    # the live copy only continues training on resume.
    risk_head_live = mdl.get("risk_head_live")
    if isinstance(risk_head_live, nn.Module):
        payload["risk_head"] = mdl["risk_head"].state_dict()
        payload["risk_head_live"] = risk_head_live.state_dict()
        payload["risk_head_config"] = mdl["risk_head"].config_dict()
        payload["risk_online_ema_tau"] = float(args.risk_online_ema_tau)
    # Save optimizer + scaler states so Adam moments survive cycle boundaries.
    if opts is not None:
        for k in ("dyn_opt", "dyn_sc", "scorer_opt", "risk_opt"):
            if opts.get(k) is not None:
                payload[k] = opts[k].state_dict()
    p = Path(args.ckpt_dir) / "online_loop_latest.pt"
    torch.save(payload, str(p))
    print(f"[online_loop] Saved → {p}  (cycle={cycle}, step={global_step})")
    # Snapshots for evaluating the model after different amounts of online driving (one cycle =
    # --min_collect_steps environment steps); online_loop_latest.pt keeps being the resume point.
    every = int(getattr(args, "save_every_cycles", 0) or 0)
    if every > 0 and int(cycle) > 0 and int(cycle) % every == 0:
        snapshot = Path(args.ckpt_dir) / f"online_loop_cycle_{int(cycle):04d}.pt"
        shutil.copyfile(p, snapshot)
        print(f"[online_loop] Snapshot → {snapshot}")


def load_ckpt(args, mdl, device, opts: Optional[dict] = None):
    p = Path(args.ckpt_dir) / "online_loop_latest.pt"
    if not p.exists():
        return 0, 0, {}, None
    if mdl.get("chunk_world_model") is None:
        raise RuntimeError("online-loop resume requires chunk_world_model")
    ck = torch.load(str(p), map_location=device, weights_only=False)
    ck_mode = ck.get("online_loop_mode", None)

    actor_ok = (
        ck_mode == ONLINE_LOOP_MODE
        and ck.get("online_update_scope", None) == str(args.online_update_scope)
        and bool(ck.get("pretrained_value_scoring", False))
        == bool(getattr(args, "pretrained_value_scoring", False))
        and "chunk_world_model" in ck
        and (
            str(args.online_update_scope) != "ema_scorers"
            or "target_scorers" in ck
        )
        and (
            not bool(getattr(args, "pretrained_value_scoring", False))
            or "target_value_head" in ck
        )
    )
    if not actor_ok:
        print(
            "[online_loop] Ignoring incompatible online-loop checkpoint "
            f"(online_loop_mode={ck_mode!r}, "
            f"online_update_scope={ck.get('online_update_scope', None)!r}); "
            "starting fresh from --chunk_world_ckpt."
        )
        return 0, 0, {}, None
    mdl["chunk_world_model"].load_state_dict(ck["chunk_world_model"], strict=True)
    if str(args.online_update_scope) == "ema_scorers":
        target_scorers = mdl.get("target_scorers")
        if not isinstance(target_scorers, nn.ModuleDict):
            raise RuntimeError(
                "EMA scorer checkpoint resume requires initialized target_scorers"
            )
        target_scorers.load_state_dict(ck["target_scorers"], strict=True)
        target_scorers.eval()
        for target_param in target_scorers.parameters():
            target_param.requires_grad = False
    if bool(getattr(args, "pretrained_value_scoring", False)):
        target_value_head = mdl.get("target_value_head")
        if not isinstance(target_value_head, nn.Module):
            raise RuntimeError("value-scoring checkpoint resume requires target_value_head")
        target_value_head.load_state_dict(
            remap_legacy_value_target_keys(ck["target_value_head"]), strict=True
        )
        target_value_head.eval()
        for target_param in target_value_head.parameters():
            target_param.requires_grad = False

    risk_head_live = mdl.get("risk_head_live")
    if isinstance(risk_head_live, nn.Module):
        if "risk_head" not in ck or "risk_head_live" not in ck:
            raise RuntimeError(
                "--risk_online resume needs risk_head and risk_head_live in the online checkpoint"
            )
        mdl["risk_head"].load_state_dict(ck["risk_head"], strict=True)
        mdl["risk_head"].eval()
        for p_ in mdl["risk_head"].parameters():
            p_.requires_grad = False
        risk_head_live.load_state_dict(ck["risk_head_live"], strict=True)
    elif "risk_head" in ck and isinstance(mdl.get("risk_head"), nn.Module):
        mdl["risk_head"].load_state_dict(ck["risk_head"], strict=True)

    if opts is not None:
        for k in ("dyn_opt", "dyn_sc", "scorer_opt", "risk_opt"):
            if opts.get(k) is None:
                continue
            if k in ck:
                try:
                    opts[k].load_state_dict(ck[k])
                except ValueError as exc:
                    print(f"[online_loop] Skipped {k} resume due to optimizer shape change: {exc}")
    print(f"[online_loop] Resumed {p}  cycle={ck['cycle']}  step={ck['global_step']}")
    return ck["cycle"], ck["global_step"], ck.get("ema_state", {}), ck.get("wandb_run_id")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    rank, local_rank, world_sz = setup_ddp(args.dist_timeout_minutes)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    mdl = load_models(args, device)
    # Build optimizers once — survive cycle boundaries so Adam moments never reset.
    opts = _build_opts(args, mdl, device)
    start_cycle, global_step, ema_state, prev_run_id = load_ckpt(args, mdl, device, opts)
    global_step_ref = [global_step]
    expert_loader, expert_sampler = _make_expert_loader(
        args, mdl, rank, world_sz
    )
    expert_epoch_ref = [0]

    wandb_run_id = prev_run_id
    if is_rank0() and _wandb_ready():
        run = wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                         entity=args.wandb_entity, id=wandb_run_id,
                         resume="allow", config=vars(args))
        wandb_run_id = run.id
        print(f"[online_loop] wandb: {run.url}  id={wandb_run_id}")

    # In-memory replay buffer: list of episode dicts (obs, act, rew, done).
    # Populated on rank 0 during Phase B, then broadcast to all ranks.
    replay_buffer: list[dict] = []

    persistent_collection = bool(
        args.persistent_collection and args.interleaved_adaptation
    )
    if persistent_collection and int(args.min_collect_steps) <= 0:
        raise ValueError(
            "--persistent_collection requires --min_collect_steps > 0"
        )
    if persistent_collection and start_cycle < int(args.total_cycles):
        remaining_cycles = int(args.total_cycles) - int(start_cycle)
        collection_args = copy.copy(args)
        collection_args.min_collect_steps = (
            remaining_cycles * int(args.min_collect_steps)
        )
        collection_args.min_collect_episodes = 0
        run_cycles = (int(start_cycle),)
        if is_rank0():
            print(
                "[online_loop] Persistent step-based session: "
                f"virtual_cycles={remaining_cycles}, "
                f"target_steps={collection_args.min_collect_steps}, "
                "episode_target=disabled; CARLA resets only on terminal/crash"
            )
    else:
        remaining_cycles = 1
        collection_args = args
        run_cycles = range(start_cycle, args.total_cycles)

    for cycle in run_cycles:
        training_cap = int(args.training_steps) * (
            remaining_cycles if persistent_collection else 1
        )
        mdl["value_score_weight"] = _online_value_score_weight(
            args, global_step_ref[0]
        )
        if is_rank0():
            print(
                f"\n{'═'*60}\n  Cycle {cycle}/{args.total_cycles-1} "
                f"(value_score_weight={mdl['value_score_weight']:.3f})\n{'═'*60}"
            )

        # Phase B/AC — optionally adapt between short collection bursts while
        # preserving the live CARLA episodes and their MPPI warm starts.
        collected_steps = 0
        if bool(args.interleaved_adaptation):
            cycle_updates = 0
            cycle_collected_steps = 0
            update_credit = 0.0
            last_checkpoint_cycle = int(start_cycle)
            last_phase_ac_cycle: Optional[int] = None

            def _run_burst_command(command: dict) -> None:
                nonlocal last_phase_ac_cycle
                burst_updates = int(command["updates"])
                if is_rank0():
                    print(
                        "[online_loop] ── Interleaved Phase AC: "
                        f"burst={int(command['burst_index'])}, "
                        f"fresh={int(command['fresh_steps'])}, "
                        f"updates={burst_updates}, "
                        f"cycle_updates={int(command['cycle_updates'])}/"
                        f"{training_cap}, "
                        f"ema_tau={float(command['scorer_ema_tau']):.6f} ──"
                    )
                    if _wandb_running():
                        payload = {
                            "loop/interleaved_burst": int(command["burst_index"]),
                            "loop/burst_collected_steps": int(command["fresh_steps"]),
                            "loop/burst_updates": burst_updates,
                            "loop/cycle_updates": int(command["cycle_updates"]),
                            "loop/update_credit": float(command["update_credit"]),
                            "loop/effective_online_utd": (
                                float(command["cycle_updates"])
                                / float(max(1, command["cycle_collected_steps"]))
                            ),
                            "loop/burst_scorer_ema_tau": float(
                                command["scorer_ema_tau"]
                            ),
                            "loop/replay_trajectories": len(command["replay"]),
                            "loop/recent_trajectories": len(command["recent"]),
                            "loop/burst_contributing_envs": int(
                                command["burst_stats"]["contributing_envs"]
                            ),
                            "loop/burst_active_trajectories": int(
                                command["burst_stats"]["active_trajectories"]
                            ),
                            "loop/burst_completed_trajectories": int(
                                command["burst_stats"]["completed_trajectories"]
                            ),
                        }
                        env_steps = command["burst_stats"]["steps_by_env"]
                        if env_steps:
                            counts = [int(value) for value in env_steps.values()]
                            payload.update({
                                "loop/burst_env_steps_min": min(counts),
                                "loop/burst_env_steps_max": max(counts),
                                **{
                                    f"loop/burst_env_{env_i}_steps": int(count)
                                    for env_i, count in env_steps.items()
                                },
                            })
                        wandb.log(payload, step=global_step_ref[0])
                if burst_updates > 0:
                    run_phase_ac_simdist(
                        args,
                        mdl,
                        device,
                        rank,
                        world_sz,
                        global_step_ref,
                        ema_state,
                        command["replay"],
                        opts,
                        training_steps=burst_updates,
                        recent_replay_buffer=command["recent"],
                        scorer_ema_tau_override=float(command["scorer_ema_tau"]),
                        expert_loader=expert_loader,
                        expert_sampler=expert_sampler,
                        expert_epoch_ref=expert_epoch_ref,
                        current_cycle=(
                            int(command["virtual_cycle"])
                            if last_phase_ac_cycle != int(command["virtual_cycle"])
                            else None
                        ),
                    )
                    last_phase_ac_cycle = int(command["virtual_cycle"])
                    mdl["value_score_weight"] = _online_value_score_weight(
                        args, global_step_ref[0]
                    )
                barrier()

            def _rank0_burst_callback(
                training_replay: list[dict],
                recent_replay: list[dict],
                fresh_steps: int,
                burst_index: int,
                burst_stats: dict,
            ) -> None:
                nonlocal cycle_updates, cycle_collected_steps, update_credit
                nonlocal last_checkpoint_cycle
                cycle_collected_steps += int(fresh_steps)
                remaining = max(0, training_cap - cycle_updates)
                updates, update_credit = _interleaved_update_budget(
                    fresh_steps,
                    float(args.online_utd),
                    update_credit,
                    remaining,
                )
                cycle_updates += updates
                virtual_cycle = min(
                    int(args.total_cycles) - 1,
                    int(cycle)
                    + int(cycle_collected_steps // max(1, int(args.min_collect_steps))),
                )
                scorer_ema_tau = _burst_scorer_ema_tau(
                    float(args.online_scorer_ema_tau),
                    fresh_steps,
                    max(1, int(args.min_collect_steps)),
                )
                command = {
                    "kind": "train",
                    "replay": training_replay,
                    "recent": recent_replay,
                    "fresh_steps": int(fresh_steps),
                    "burst_index": int(burst_index),
                    "updates": int(updates),
                    "cycle_updates": int(cycle_updates),
                    "cycle_collected_steps": int(cycle_collected_steps),
                    "update_credit": float(update_credit),
                    "scorer_ema_tau": float(scorer_ema_tau),
                    "burst_stats": burst_stats,
                    "virtual_cycle": int(virtual_cycle),
                }
                if dist.is_initialized():
                    objects = [command]
                    dist.broadcast_object_list(objects, src=0)
                _run_burst_command(command)
                if persistent_collection:
                    completed_cycle = min(
                        int(args.total_cycles),
                        int(cycle)
                        + int(
                            cycle_collected_steps
                            // max(1, int(args.min_collect_steps))
                        ),
                    )
                    if completed_cycle > last_checkpoint_cycle:
                        save_ckpt(
                            args,
                            mdl,
                            completed_cycle,
                            global_step_ref[0],
                            ema_state,
                            wandb_run_id,
                            opts,
                        )
                        last_checkpoint_cycle = completed_cycle

            if is_rank0():
                print("[online_loop] ── Interleaved CARLA collection/adaptation ──")
                # A dead CARLA worker ends run_phase_b early: libcarla's walker navigation (Detour) overflows the
                # client's stack now and then (about once in 50-150 environment hours). In the persistent session
                # that would end the whole run, so the rest is collected with fresh CARLA servers and workers,
                # keeping the replay buffer, the optimisers and the update count.
                per_cycle = max(1, int(args.min_collect_steps))
                target_steps = int(collection_args.min_collect_steps)
                collected_steps = 0
                for restart in range(COLLECTION_RESTARTS + 1):
                    attempt_args = copy.copy(collection_args)
                    attempt_args.min_collect_steps = target_steps - collected_steps
                    collected_steps += run_phase_b(
                        attempt_args,
                        int(cycle) + (collected_steps // per_cycle if persistent_collection else 0),
                        mdl,
                        device,
                        replay_buffer,
                        global_step=lambda: global_step_ref[0],
                        burst_callback=_rank0_burst_callback,
                        virtual_cycle_steps=(
                            int(args.min_collect_steps)
                            if persistent_collection else 0
                        ),
                        monitor_state=ema_state.setdefault("online_window_metrics", {}),
                    )
                    if not persistent_collection or collected_steps >= target_steps:
                        break
                    if restart < COLLECTION_RESTARTS:
                        print(
                            f"[online_loop] Collection ended early at {collected_steps}/{target_steps} steps; "
                            f"restarting CARLA and the workers ({restart + 1}/{COLLECTION_RESTARTS})"
                        )
                        time.sleep(60.0)
                stop_command = {
                    "kind": "stop",
                    "replay": replay_buffer,
                    "collected_steps": int(collected_steps),
                    "cycle_updates": int(cycle_updates),
                }
                if dist.is_initialized():
                    objects = [stop_command]
                    dist.broadcast_object_list(objects, src=0)
            else:
                while True:
                    objects = [None]
                    dist.broadcast_object_list(objects, src=0)
                    command = objects[0]
                    if not isinstance(command, dict) or "kind" not in command:
                        raise RuntimeError(
                            f"invalid interleaved command on rank {rank}: {type(command)}"
                        )
                    if command["kind"] == "stop":
                        replay_buffer.clear()
                        replay_buffer.extend(command["replay"])
                        collected_steps = int(command["collected_steps"])
                        cycle_updates = int(command["cycle_updates"])
                        break
                    if command["kind"] != "train":
                        raise RuntimeError(
                            f"unknown interleaved command {command['kind']!r}"
                        )
                    _run_burst_command(command)
            barrier()
            if is_rank0() and _wandb_running():
                wandb.log(
                    {
                        "loop/cycle": cycle,
                        "loop/buffer_episodes": len(replay_buffer),
                        "loop/collected_steps": collected_steps,
                        "loop/phase_ac_steps": cycle_updates,
                    },
                    step=global_step_ref[0],
                )
        else:
            if is_rank0():
                print(f"[online_loop] ── Phase B: CARLA collection ──")
                collected_steps = run_phase_b(
                    args, cycle, mdl, device, replay_buffer,
                    global_step=global_step_ref[0],
                    monitor_state=ema_state.setdefault("online_window_metrics", {}),
                )
            if dist.is_initialized():
                obj_list = [replay_buffer, collected_steps]
                dist.broadcast_object_list(obj_list, src=0)
                if not is_rank0():
                    replay_buffer.clear()
                    replay_buffer.extend(obj_list[0])
                    collected_steps = int(obj_list[1])
            barrier()
            if args.online_utd > 0 and collected_steps > 0:
                phase_steps = min(
                    args.training_steps,
                    max(1, int(round(collected_steps * args.online_utd))),
                )
            else:
                phase_steps = args.training_steps
            run_phase_ac_simdist(
                args, mdl, device, rank, world_sz, global_step_ref, ema_state,
                replay_buffer, opts, training_steps=phase_steps,
                expert_loader=expert_loader,
                expert_sampler=expert_sampler,
                expert_epoch_ref=expert_epoch_ref,
                current_cycle=cycle,
            )
            barrier()

        if persistent_collection:
            # The cycles actually collected: a run that ended early must not be saved as the last cycle, or an
            # evaluation would start on it.
            save_cycle = min(
                int(args.total_cycles),
                int(cycle) + int(collected_steps) // max(1, int(args.min_collect_steps)),
            )
        else:
            save_cycle = cycle + 1
        save_ckpt(
            args,
            mdl,
            save_cycle,
            global_step_ref[0],
            ema_state,
            wandb_run_id,
            opts,
        )

    if is_rank0() and _wandb_running():
        wandb.finish()
    if dist.is_initialized():
        dist.destroy_process_group()


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # loop
    p.add_argument("--total_cycles",    type=int,   default=10)
    p.add_argument("--save_every_cycles", type=int, default=0,
                   help="Also keep online_loop_cycle_<cycle>.pt every N completed cycles (0 = only the latest).")
    p.add_argument("--training_steps",  type=int,   default=5000, help="Phase AC steps per cycle")
    p.add_argument("--online_utd",      type=float, default=0.125,
                   help="Update-to-data ratio. Interleaved mode accumulates fractional "
                        "update credit after every collection burst; legacy mode runs "
                        "min(training_steps, collected_steps * online_utd).")
    p.add_argument(
        "--interleaved_adaptation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pause live CARLA episodes after short transition bursts, adapt the model, "
             "then resume the same episodes. Disable for the legacy collect-then-train loop.",
    )
    p.add_argument(
        "--persistent_collection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run all remaining interleaved cycles inside one live CARLA session. "
             "Cycle boundaries only schedule/checkpoint training; environments reset "
             "only after a real terminal or simulator failure.",
    )
    p.add_argument(
        "--collect_burst_steps",
        type=int,
        default=256,
        help="Aggregate stride-level transitions across all active environments before "
             "an interleaved adaptation burst.",
    )
    p.add_argument(
        "--recent_online_frac",
        type=float,
        default=0.5,
        help="Fraction of the online portion of each model batch reserved for trajectories "
             "completed or extended by the latest collection burst.",
    )
    p.add_argument("--online_model_frac", type=float, default=0.5,
                   help="Target online fraction for supervised chunk-world adaptation batches.")
    p.add_argument(
        "--online_update_scope",
        choices=(
            "dynamics_only",
            "ema_scorers",
        ),
        default="ema_scorers",
        help="Modules/objectives updated in Phase AC. dynamics_only matches "
             "SimDist real-data fine-tuning; ema_scorers updates dynamics/state "
             "prediction at --world_lr and reward factors/continuation at "
             "--online_scorer_lr with detached rollout inputs, while MPPI reads "
             "cycle-level EMA targets of those scorers.",
    )
    p.add_argument("--min_collect_steps", type=int, default=1000,
                   help="Minimum total stride-level online transitions to collect per Phase B cycle.")
    p.add_argument("--min_collect_episodes", type=int, default=0,
                   help="Minimum completed CARLA episodes to collect per Phase B cycle. "
                        "This is checked together with --min_collect_steps, so collection can "
                        "continue past the step floor to finish full episodes. 0 disables the "
                        "episode target.")
    p.add_argument("--collect_log_every", type=int, default=100,
                   help="Print Phase B live stride-step progress every N collected transitions. "
                        "0 disables progress logs.")
    p.add_argument(
        "--online_metric_window_steps",
        type=int,
        default=250,
        help="Stride-level transitions per environment in each fixed online metric window. "
             "0 disables fixed-window monitoring.",
    )
    p.add_argument(
        "--online_metric_ema_tau",
        type=float,
        default=0.2,
        help="EMA coefficient for fixed-window return and speed metrics.",
    )
    p.add_argument(
        "--online_metric_baseline_windows",
        type=int,
        default=5,
        help="Initial fixed windows averaged into the frozen return baseline.",
    )
    p.add_argument(
        "--profile_policy_timing",
        action="store_true",
        default=True,
        help="Synchronize CUDA at online-controller section boundaries and print a "
             "detailed policy/MPPI timing breakdown with Phase B progress.",
    )
    p.add_argument(
        "--no_profile_policy_timing",
        dest="profile_policy_timing",
        action="store_false",
        help="Disable detailed synchronized online-controller timing.",
    )
    p.add_argument(
        "--online_video_every_cycles",
        type=int,
        default=1,
        help="Log one MPPI-intervention BEV clip per active CARLA environment "
             "every N cycles. 0 disables.",
    )
    p.add_argument("--dist_timeout_minutes", type=float, default=240.0,
                   help="DDP process-group timeout. Must exceed the longest rank-0-only "
                        "CARLA collection phase because nonzero ranks wait before training.")
    p.add_argument("--base_carla_port", type=int,   default=2050)
    p.add_argument("--carla_port_stride", type=int, default=5,
                   help="Port spacing between managed CARLA servers. CARLA uses adjacent "
                        "ports internally, so multi-server runs should use stride >=5.")
    p.add_argument("--dummy_vec_env", action="store_true",
                   help="Debug only: disable SubprocVecEnv and use the old single-process "
                        "round-robin collector.")
    p.add_argument("--vec_start_method", type=str, default=None,
                   choices=[None, "forkserver", "spawn", "fork"],
                   help="Multiprocessing start method passed to SubprocVecEnv. None uses "
                        "stable-baselines3's default.")
    p.add_argument("--manage_carla", action="store_true",
                   help="Launch/restart CARLA servers automatically during Phase B.")
    p.add_argument("--carla_sh_path", type=str,
                   default=os.environ.get("CARLA_SH", str(Path.home() / "CARLA_0.9.15" / "CarlaUE4.sh")),
                   help="Path to CarlaUE4.sh used when --manage_carla is enabled.")
    p.add_argument("--carla_start_sleep", type=float, default=20.0,
                   help="Seconds to wait after launching or relaunching a CARLA server.")
    p.add_argument("--carla_fps", type=int, default=10,
                   help="Fixed FPS argument passed to managed CARLA, e.g. -fps=10.")
    p.add_argument("--carla_quality", type=str, default="Epic",
                   choices=["Low", "Epic"],
                   help="CARLA quality level for managed servers. Epic is the default because "
                        "Low can fail to load reliably with some CARLA 0.9.15 maps/builds.")
    p.add_argument("--carla_nullrhi", action=argparse.BooleanOptionalAction, default=True,
                   help="Pass -nullrhi to managed CARLA servers.")
    p.add_argument("--carla_cuda_device", type=int, default=0,
                   help="SDL_HINT_CUDA_DEVICE value for managed CARLA servers.")
    p.add_argument("--carla_extra_args", type=str, default="",
                   help="Extra arguments appended to managed CARLA launch command.")
    p.add_argument("--carla_kill_running", action="store_true", default=False,
                   help="Stop every CARLA server of this user before the first managed launch (for servers "
                        "left by a crashed run). Global: other runs' servers are stopped too.")
    p.add_argument("--no_carla_kill_running", dest="carla_kill_running", action="store_false")
    p.add_argument("--carla_stop_after_collection", action="store_true", default=True,
                   help="Stop managed CARLA servers after each Phase B collection.")
    p.add_argument("--keep_carla_after_collection", dest="carla_stop_after_collection", action="store_false")

    # data
    p.add_argument("--data_dirs",   type=str, nargs="+", default=[],
                   help="<dataset>/data of every dataset of the offline corpus (scripts/env.sh lists them).")
    p.add_argument("--frame_dirs",  type=str, nargs="+", default=[],
                   help="<dataset>/frames of the same datasets, in the same order.")
    p.add_argument("--tasks_json",  type=str, default="", help="tasks.json of the first dataset.")
    p.add_argument("--suite_yamls", type=str, nargs="*", default=[],
                   help="YAML suite configs for CARLA collection, e.g. "
                        "config/test_suites/lb_data.yaml. "
                        "Suites are distributed across ports base_carla_port + carla_port_stride*i.")
    p.add_argument("--suite_indices", type=int, nargs="*", default=[],
                   help="Optional zero-based subset of loaded suite entries to collect from.")
    p.add_argument("--random_suite_order", action=argparse.BooleanOptionalAction, default=True,
                   help="Shuffle selected suite configs before assigning them to CARLA ports each Phase B cycle.")
    p.add_argument("--random_task_reset", action=argparse.BooleanOptionalAction, default=True,
                   help="Randomize task selection at every Phase B episode reset. "
                        "This affects online data collection only; eval remains deterministic.")
    p.add_argument("--obs_config_yaml", type=str,
                   default="config/safer/obs_configs/birdview.yaml",
                   help="CARLA observation config YAML. Loaded directly and wrapped as {hero: obs_cfg}. "
                        "The world model reads its ROACH bird's-eye view (ppo_birdview) and state.")
    p.add_argument("--max_buffer_episodes", type=int, default=60,
                   help="Maximum episodes kept in the in-memory replay buffer. "
                        "Oldest episodes are dropped when the limit is exceeded. "
                        "0 = unlimited.")
    p.add_argument("--seq_len",     type=int, default=48,
                   help="Must be >= context_length + horizon; WMDataset returns "
                        "seq_len + 1 observations.")
    p.add_argument("--frame_stride",type=int, default=2)
    p.add_argument("--cache_mb",    type=int, default=1024)
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument(
        "--frame_mmap_index",
        type=str,
        default="",
        help="PPO packed-frame byte-offset index produced by build_ppo_frame_mmap_index.py.",
    )
    p.add_argument(
        "--block_shuffle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Shuffle contiguous offline-window blocks for external-disk locality.",
    )
    p.add_argument("--shuffle_block_size", type=int, default=512)
    p.add_argument("--shuffle_buffer_blocks", type=int, default=128)
    p.add_argument("--mmap_cache_files", type=int, default=128)
    p.add_argument("--action_dim",  type=int, default=2)

    # model paths
    p.add_argument("--chunk_world_ckpt", type=str, default="",
                   help="The stage-2 checkpoint of the offline training (scripts/train_offline.sh): the "
                        "world model and heads that the planner uses and that adapt online, and the BC "
                        "prior, which stays frozen.")
    p.add_argument("--ckpt_dir",       type=str, default="runs/safer/online")
    p.add_argument("--seed", type=int, default=2021)

    # Policy / local planner hyper-params
    p.add_argument("--mppi_k", type=int, default=128,
                   help="Number of sampled MPPI candidate action sequences per iteration.")
    p.add_argument("--mppi_iterations", type=int, default=2,
                   help="Number of MPPI update iterations before taking the first action.")
    p.add_argument("--mppi_warm_start", action=argparse.BooleanOptionalAction, default=True,
                   help="Start each MPPI step from the previous plan shifted by one step (SimDist). With "
                        "--no-mppi_warm_start every step starts from the BC prior's current chunk.")
    p.add_argument("--mppi_num_elites", type=int, default=16,
                   help="Number of elite candidates used to update the MPPI mean/std.")
    p.add_argument("--mppi_mixture_coef", type=float, default=0.05,
                   help="Fraction of additional candidates sampled around frozen BC.")
    p.add_argument("--mppi_temperature", type=float, default=0.25,
                   help="Elite softmax temperature, matching the SimDist MPPI convention.")
    p.add_argument("--mppi_momentum", type=float, default=0.0,
                   help="Momentum used when updating the MPPI mean/std.")
    p.add_argument("--mppi_init_acc_std", type=float, default=0.25,
                   help="Initial MPPI std for acceleration/brake.")
    p.add_argument("--mppi_init_steer_std", type=float, default=0.08,
                   help="Initial MPPI std for steering.")
    p.add_argument("--mppi_min_acc_std", type=float, default=0.05,
                   help="Minimum MPPI std for acceleration/brake.")
    p.add_argument("--mppi_min_steer_std", type=float, default=0.02,
                   help="Minimum MPPI std for steering.")
    p.add_argument("--mppi_base_acc_std", type=float, default=0.10,
                   help="Std for policy-prior mixture acceleration/brake candidates.")
    p.add_argument("--mppi_base_steer_std", type=float, default=0.04,
                   help="Std for policy-prior mixture steering candidates.")
    p.add_argument("--mppi_smooth_penalty", type=float, default=0.05,
                   help="Penalty on action changes inside a candidate sequence.")
    p.add_argument(
        "--compile_mppi",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compile candidate sampling, chunk scoring, and every MPPI refinement "
             "iteration as one fixed-shape torch.compile graph. Requires "
             "CUDA; eager execution is retained as a "
             "verified fallback when the backend cannot compile the graph.",
    )
    p.add_argument(
        "--mppi_compile_mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="reduce-overhead",
        help="torch.compile mode for the full fixed-shape MPPI graph.",
    )
    p.add_argument("--risk_weight", type=float, default=0.0,
                   help="MPPI score units per unit learned risk: score -= risk_weight * mean_k sum_j w_j "
                        "P_j(safety event by step k). Requires an offline-stage checkpoint trained with "
                        "--risk_head. 0 disables (default).")
    p.add_argument("--risk_online", action=argparse.BooleanOptionalAction, default=False,
                   help="Fine-tune the learned risk head online on the collected safety events (BCE on cumulative "
                        "event targets + braking-monotonicity hinge, inputs detached). A live copy trains; the "
                        "planner scores with an EMA copy that is saved as risk_head in the online checkpoint.")
    p.add_argument("--risk_online_lr", type=float, default=1e-4)
    p.add_argument("--risk_online_weight", type=float, default=1.0, help="Weight of the BCE term.")
    p.add_argument("--risk_online_mono_weight", type=float, default=1.0, help="Weight of the monotonicity hinge.")
    p.add_argument("--risk_online_pos_weight", type=float, default=20.0)
    p.add_argument("--risk_online_grad_clip", type=float, default=1.0)
    p.add_argument("--risk_online_ema_tau", type=float, default=0.1,
                   help="EMA rate of the planner's risk head towards the live one, once per adaptation phase.")
    p.add_argument("--risk_mono_delta_min", type=float, default=0.1)
    p.add_argument("--risk_mono_delta_max", type=float, default=0.5)
    p.add_argument("--horizon",          type=int,   default=16)
    p.add_argument("--context_length",   type=int,   default=16)
    p.add_argument("--gamma",            type=float, default=0.99)
    p.add_argument("--world_lr",         type=float, default=3e-5,
                   help="Learning rate for SimDist-style online chunk-world adaptation.")
    p.add_argument("--online_scorer_lr", type=float, default=1e-5,
                   help="Live scalar/decomposed/terminal reward and continuation "
                        "learning rate (scope ema_scorers).")
    p.add_argument("--online_scorer_ema_tau", type=float, default=0.1,
                   help="Cycle-level EMA coefficient for frozen MPPI reward/continuation "
                        "targets. Applied once after all Phase AC "
                        "optimizer steps.")
    p.add_argument("--online_scorer_grad_clip", type=float, default=1.0,
                   help="Gradient-norm clip for the slow decomposed-scorer optimizer.")
    p.add_argument(
        "--pretrained_value_scoring",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the frozen offline-stage value head for MPPI terminal scoring.",
    )
    p.add_argument("--world_weight_decay", type=float, default=1e-5)
    p.add_argument("--amp_init_scale", type=float, default=128.0)
    p.add_argument("--world_grad_clip",  type=float, default=1.0)
    p.add_argument("--latent_loss_weight", type=float, default=1.0)
    p.add_argument("--reward_loss_weight", type=float, default=1.0)
    p.add_argument("--reward_factor_loss_weight", type=float, default=1.0)
    p.add_argument("--reward_consistency_loss_weight", type=float, default=1.0)
    p.add_argument("--cont_loss_weight", type=float, default=0.1)
    p.add_argument("--state_loss_weight", type=float, default=1.0)
    p.add_argument("--use_loss_rms", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--loss_rms_decay", type=float, default=0.99)
    p.add_argument("--loss_rms_eps", type=float, default=1e-8)
    # logging
    p.add_argument("--log_every",      type=int,   default=200)
    p.add_argument("--profile_phase_ac", action="store_true", default=True,
                   help="Synchronize CUDA and print/log coarse Phase AC timing breakdown.")
    p.add_argument("--no_profile_phase_ac", dest="profile_phase_ac", action="store_false",
                   help="Disable Phase AC timing logs.")
    p.add_argument("--profile_log_every", type=int, default=20,
                   help="Print/log Phase AC timing every N train steps; also logs step 1.")
    p.add_argument("--wandb_project",  type=str,   default="safer")
    p.add_argument("--wandb_run_name", type=str,   default="online-loop")
    p.add_argument("--wandb_entity",   type=str,   default=None)

    args = p.parse_args()
    args.online_model_frac = min(1.0, max(0.0, float(args.online_model_frac)))
    if bool(args.interleaved_adaptation) and float(args.online_utd) <= 0.0:
        p.error("--online_utd must be positive in interleaved mode")
    if int(args.collect_burst_steps) <= 0:
        p.error("--collect_burst_steps must be positive")
    if int(args.online_metric_window_steps) < 0:
        p.error("--online_metric_window_steps must be non-negative")
    if not 0.0 < float(args.online_metric_ema_tau) <= 1.0:
        p.error("--online_metric_ema_tau must be in (0, 1]")
    if int(args.online_metric_baseline_windows) <= 0:
        p.error("--online_metric_baseline_windows must be positive")
    if not 0.0 <= float(args.recent_online_frac) <= 1.0:
        p.error("--recent_online_frac must be in [0, 1]")
    if not 0.0 < float(args.online_scorer_ema_tau) <= 1.0:
        p.error("--online_scorer_ema_tau must be in (0, 1]")
    if int(args.mppi_k) <= 0:
        p.error("--mppi_k must be positive")
    if int(args.mppi_iterations) <= 0:
        p.error("--mppi_iterations must be positive")
    if int(args.mppi_num_elites) <= 0:
        p.error("--mppi_num_elites must be positive")
    return args


if __name__ == "__main__":
    main()
