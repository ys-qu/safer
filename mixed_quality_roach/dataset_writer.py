from __future__ import annotations

import hashlib
import json
import os
import pickletools
import re
import time
import zipfile
from pathlib import Path

import torch

from safer.ppo_birdview import (
    PPO_BIRDVIEW_BITPACK_ENCODING,
    PPO_BIRDVIEW_CHANNELS,
    PPO_BIRDVIEW_PACKED_CHANNELS,
    pack_ppo_birdview,
)


FORMAT_VERSION = 2
TASK_NAME = "safer_roach_carla_semantic"


def atomic_torch_save(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_json_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def trajectory_fingerprint(
    map_name: str,
    frames: torch.Tensor,
    states: torch.Tensor,
    actions: torch.Tensor,
) -> str:
    digest = hashlib.sha256(str(map_name).encode("utf-8"))
    for tensor in (frames, states.float(), actions.float()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        # Bound temporary allocations for long episodes while hashing every row.
        for start in range(0, int(tensor.shape[0]), 64):
            digest.update(tensor[start : start + 64].numpy().tobytes())
    return digest.hexdigest()


class DatasetWriter:
    """Atomic, resumable writer for variable-length trajectory shards."""

    def __init__(self, root: Path, config: dict, metadata_every: int = 25):
        self.root = Path(root)
        self.config = dict(config)
        self.max_episode_steps = int(self.config.get("max_episode_steps", 0))
        if self.max_episode_steps < 0:
            raise ValueError("max_episode_steps must be non-negative")
        self.metadata_every = max(1, int(metadata_every))
        self.frames_dir = self.root / "frames" / TASK_NAME
        self.sidecar_dir = self.root / ".episodes"
        self.data_file = self.root / "data" / f"{TASK_NAME}.pt"
        self.manifest_file = self.root / "collection_manifest.json"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.sidecar_dir.mkdir(parents=True, exist_ok=True)
        self.data_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_save({TASK_NAME: {"action_dim": 2}}, self.root / "tasks.json")
        self._completed_cache: set[tuple[int, int]] = set()
        self._fingerprints_cache: set[str] = set()
        self._entry_index_cache: dict[str, dict[str, object]] = {}
        self._check_manifest()
        cleaned_partial_entries = self._cleanup_partial_entries()
        if cleaned_partial_entries or not self._load_manifest_index():
            sidecar_count = sum(1 for _ in self.sidecar_dir.glob("*.pt"))
            started = time.monotonic()
            if sidecar_count:
                print(
                    "[mixed_roach] Building one-time resume index for "
                    f"{sidecar_count} existing episodes...",
                    flush=True,
                )
            self._validate_existing()
            self._persist_entry_index()
            if sidecar_count:
                print(
                    "[mixed_roach] Resume index ready: "
                    f"{len(self._completed_cache)} episodes in "
                    f"{time.monotonic() - started:.1f}s",
                    flush=True,
                )
        self._save_count = len(self._completed_cache)
        if (
            cleaned_partial_entries
            or not self.data_file.exists()
            or not self.manifest_file.exists()
        ):
            self.rebuild_metadata()

    @staticmethod
    def key(suite_index: int, episode_index: int) -> str:
        return f"s{int(suite_index):03d}_e{int(episode_index):04d}"

    def raw_path(self, key: str) -> Path:
        return self.frames_dir / f"{TASK_NAME}_shard_{key}.pt"

    def sidecar_path(self, key: str) -> Path:
        return self.sidecar_dir / f"{key}.pt"

    def _check_manifest(self) -> None:
        if not self.manifest_file.exists():
            return
        manifest = json.loads(self.manifest_file.read_text())
        if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
            raise RuntimeError(
                f"{self.root} uses incompatible format_version="
                f"{manifest.get('format_version')}; choose a new output directory"
            )
        previous = manifest.get("config", {})
        identity = (
            "benchmark",
            "suite_yaml",
            "policy_source",
            "seed",
            "noise",
            "image_shape",
            "state_dim",
            "frame_stride",
            "collector_semantics",
            "max_episode_steps",
            "timeout_terminal_reward",
            "suite_sha256",
            "dreamer_obs_sha256",
            "policy_implementation",
            "policy_checkpoint_sha256",
            "episodes_per_policy_per_suite",
            "store_ppo_observations",
            "ppo_birdview_shape",
            "ppo_state_dim",
        )
        mismatches = [key for key in identity if previous.get(key) != self.config.get(key)]
        # Removing a collector-side episode cap is a safe resume relaxation:
        # existing shards remain valid and future shards may simply be longer.
        old_max_episode_steps = int(previous.get("max_episode_steps", 0) or 0)
        if (
            "max_episode_steps" in mismatches
            and old_max_episode_steps > 0
            and self.max_episode_steps == 0
        ):
            mismatches.remove("max_episode_steps")
        if int(previous.get("episode_index_offset", 0)) != int(
            self.config.get("episode_index_offset", 0)
        ):
            mismatches.append("episode_index_offset")
        for key in (
            "behavior_policy_steps",
            "behavior_policy_checkpoint_sha256",
        ):
            old_values = list(previous.get(key) or ())
            new_values = list(self.config.get(key) or ())
            if old_values != new_values[: len(old_values)]:
                mismatches.append(key)
        old_steps = list(previous.get("behavior_policy_steps") or ())
        new_steps = list(self.config.get("behavior_policy_steps") or ())
        old_counts = list(
            previous.get("behavior_policy_episode_counts")
            or [previous.get("episodes_per_policy_per_suite", 0)] * len(old_steps)
        )
        new_counts = list(
            self.config.get("behavior_policy_episode_counts")
            or [self.config.get("episodes_per_policy_per_suite", 0)] * len(new_steps)
        )
        if old_counts != new_counts[: len(old_counts)]:
            mismatches.append("behavior_policy_episode_counts")
        if mismatches:
            detail = ", ".join(
                f"{key}: old={previous.get(key)!r}, new={self.config.get(key)!r}"
                for key in mismatches
            )
            raise RuntimeError(f"incompatible collection resume in {self.root}: {detail}")
        recorded_max = int(manifest.get("episode_transition_max", 0))
        if self.max_episode_steps and recorded_max > self.max_episode_steps:
            raise RuntimeError(
                f"incompatible collection resume in {self.root}: existing maximum "
                f"episode has {recorded_max} transitions, exceeding configured cap "
                f"{self.max_episode_steps}; use a new output directory"
            )
        old_count = int(previous.get("episodes_per_suite", 0))
        new_count = int(self.config.get("episodes_per_suite", 0))
        if (
            int(self.config.get("target_transitions_total", 0)) <= 0
            and new_count < old_count
        ):
            out_of_range = []
            for key in self._generated_keys():
                try:
                    episode_index = int(key.rsplit("_e", 1)[1])
                except (IndexError, ValueError):
                    continue
                if episode_index >= new_count:
                    out_of_range.append(key)
            if out_of_range:
                examples = ", ".join(sorted(out_of_range)[:5])
                raise RuntimeError(
                    f"episodes_per_suite cannot shrink from {old_count} to {new_count}: "
                    f"existing episodes exceed the new target ({examples})"
                )

    def _generated_keys(self) -> set[str]:
        keys = {path.stem for path in self.sidecar_dir.glob("*.pt")}
        prefix = f"{TASK_NAME}_shard_"
        keys.update(
            path.stem[len(prefix):]
            for path in self.frames_dir.glob(f"{prefix}*.pt")
        )
        return keys

    def _cleanup_partial_entries(self) -> bool:
        removed = False
        for key in self._generated_keys():
            paths = (self.raw_path(key), self.sidecar_path(key))
            if all(path.exists() for path in paths):
                continue
            for path in paths:
                if path.exists():
                    path.unlink()
                    removed = True
        return removed

    def entries(self) -> list[tuple[str, dict]]:
        entries = []
        for sidecar in sorted(self.sidecar_dir.glob("*.pt")):
            key = sidecar.stem
            if self.raw_path(key).exists():
                entries.append(
                    (key, torch.load(sidecar, map_location="cpu", weights_only=False))
                )
        return entries

    def _load_manifest_index(self) -> bool:
        if not self.manifest_file.exists():
            return False
        manifest = json.loads(self.manifest_file.read_text())
        index = manifest.get("entry_index")
        if not isinstance(index, dict):
            return False
        paired_keys = {
            sidecar.stem
            for sidecar in self.sidecar_dir.glob("*.pt")
            if self.raw_path(sidecar.stem).exists()
        }
        if set(index) != paired_keys:
            return False
        jobs: set[tuple[int, int]] = set()
        fingerprints: set[str] = set()
        for key, item in index.items():
            if not isinstance(item, dict):
                return False
            job = (int(item["suite_index"]), int(item["episode_index"]))
            fingerprint = str(item.get("trajectory_fingerprint", ""))
            if job in jobs or (fingerprint and fingerprint in fingerprints):
                raise RuntimeError(f"duplicate indexed collection entry at {key}")
            jobs.add(job)
            if fingerprint:
                fingerprints.add(fingerprint)
        self._completed_cache = jobs
        self._fingerprints_cache = fingerprints
        self._entry_index_cache = {
            str(key): dict(item) for key, item in index.items()
        }
        return True

    def _validate_existing(self) -> None:
        jobs = set()
        fingerprints = set()
        entry_index = {}
        for sidecar in sorted(self.sidecar_dir.glob("*.pt")):
            key = sidecar.stem
            if not self.raw_path(key).exists():
                continue
            try:
                suite_text, episode_text = key.split("_e", 1)
                job = (int(suite_text.removeprefix("s")), int(episode_text))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"invalid collection sidecar name: {sidecar}") from exc
            fingerprint = self._read_sidecar_fingerprint(sidecar)
            if job in jobs:
                raise RuntimeError(f"duplicate collection job {job}")
            jobs.add(job)
            if fingerprint and fingerprint in fingerprints:
                raise RuntimeError(f"duplicate trajectory fingerprint at {key}")
            if fingerprint:
                fingerprints.add(fingerprint)
            metadata = torch.load(sidecar, map_location="cpu", weights_only=False)
            behavior_policy = metadata.get("behavior_policy_id")
            entry_index[key] = {
                "suite_index": job[0],
                "episode_index": job[1],
                "trajectory_fingerprint": fingerprint,
                "transition_count": int(metadata.get("transition_count", 0)),
                "behavior_policy_id": int(
                    behavior_policy[0] if behavior_policy is not None else -1
                ),
            }
        self._completed_cache = jobs
        self._fingerprints_cache = fingerprints
        self._entry_index_cache = entry_index

    @staticmethod
    def _read_sidecar_fingerprint(sidecar: Path) -> str:
        """Read one plain-string field without materializing sidecar tensors."""
        try:
            with zipfile.ZipFile(sidecar) as archive:
                pickle_name = next(
                    name
                    for name in archive.namelist()
                    if name == "data.pkl" or name.endswith("/data.pkl")
                )
                pickle_data = archive.read(pickle_name)
            key_offset = pickle_data.find(b"trajectory_fingerprint")
            if key_offset >= 0:
                # The value is a SHA-256 hex string immediately after this key.
                # Searching a small bounded suffix avoids walking every tensor
                # opcode in legacy sidecars while still validating the value.
                suffix = pickle_data[
                    key_offset + len(b"trajectory_fingerprint") :
                    key_offset + len(b"trajectory_fingerprint") + 128
                ]
                match = re.search(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", suffix)
                if match is not None:
                    return match.group(0).decode("ascii")
            found_key = False
            for _, argument, _ in pickletools.genops(pickle_data):
                if not found_key:
                    found_key = (
                        isinstance(argument, str)
                        and argument == "trajectory_fingerprint"
                    )
                elif isinstance(argument, str):
                    return argument
        except (KeyError, StopIteration, ValueError, zipfile.BadZipFile):
            pass
        metadata = torch.load(sidecar, map_location="cpu", weights_only=False)
        return str(metadata.get("trajectory_fingerprint", ""))

    def _persist_entry_index(self) -> None:
        if not self.manifest_file.exists():
            return
        manifest = json.loads(self.manifest_file.read_text())
        manifest["entry_index"] = self._entry_index_cache
        atomic_json_save(manifest, self.manifest_file)

    def completed(self) -> set[tuple[int, int]]:
        return set(self._completed_cache)

    def fingerprints(self) -> set[str]:
        return set(self._fingerprints_cache)

    def completed_steps_by_suite(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for item in self._entry_index_cache.values():
            suite = int(item["suite_index"])
            counts[suite] = counts.get(suite, 0) + int(item.get("transition_count", 0))
        return counts

    def behavior_steps_by_suite_policy(self) -> dict[int, dict[int, int]]:
        counts: dict[int, dict[int, int]] = {}
        for item in self._entry_index_cache.values():
            policy_id = int(item.get("behavior_policy_id", -1))
            if policy_id < 0:
                continue
            suite = int(item["suite_index"])
            suite_counts = counts.setdefault(suite, {})
            suite_counts[policy_id] = (
                suite_counts.get(policy_id, 0)
                + int(item.get("transition_count", 0))
            )
        return counts

    def save_episode(
        self,
        *,
        suite_index: int,
        episode_index: int,
        task_index: int,
        map_name: str,
        policy_source_id: int,
        fingerprint: str,
        frames: torch.Tensor,
        actions: torch.Tensor,
        teacher_actions: torch.Tensor,
        proposed_action_noise: torch.Tensor,
        residuals: torch.Tensor,
        action_saturated: torch.Tensor,
        rewards: torch.Tensor,
        reward_factors: torch.Tensor,
        reward_components: torch.Tensor,
        safety_events: torch.Tensor,
        reward_factor_valid: torch.Tensor,
        dones: torch.Tensor,
        expert_flags: torch.Tensor,
        perturbed_flags: torch.Tensor,
        noise_sigma: torch.Tensor,
        block_ids: torch.Tensor,
        states: torch.Tensor,
        obj_cls: list[torch.Tensor],
        obj_xy: list[torch.Tensor],
        episode_stat: dict | None = None,
        behavior_actions: torch.Tensor | None = None,
        teacher_values: torch.Tensor | None = None,
        teacher_value_valid: torch.Tensor | None = None,
        behavior_values: torch.Tensor | None = None,
        behavior_value_valid: torch.Tensor | None = None,
        teacher_action_valid: torch.Tensor | None = None,
        behavior_policy_ids: torch.Tensor | None = None,
        event_kind: torch.Tensor | None = None,
        behavior_policy_steps: torch.Tensor | None = None,
        ppo_birdview: torch.Tensor | None = None,
        ppo_state: torch.Tensor | None = None,
        quota_truncated: bool = False,
        spawn_counts: dict | None = None,
        crossings: list | None = None,
    ) -> str:
        key = self.key(suite_index, episode_index)
        if self.sidecar_path(key).exists() and self.raw_path(key).exists():
            return key
        if behavior_actions is None:
            behavior_actions = teacher_actions
        if teacher_action_valid is None:
            teacher_action_valid = torch.isfinite(teacher_actions).all(dim=-1)
            teacher_action_valid[-1] = False
        if teacher_values is None:
            teacher_values = torch.zeros(frames.shape[0], dtype=torch.float32)
        if teacher_value_valid is None:
            teacher_value_valid = torch.zeros(frames.shape[0], dtype=torch.bool)
        if behavior_values is None:
            behavior_values = teacher_values
        if behavior_value_valid is None:
            behavior_value_valid = teacher_value_valid
        if behavior_policy_ids is None:
            behavior_policy_ids = torch.full(
                (frames.shape[0],), -1, dtype=torch.int64
            )
        if behavior_policy_steps is None:
            behavior_policy_steps = torch.full(
                (frames.shape[0],), -1, dtype=torch.int64
            )
        lengths = [
            frames.shape[0],
            actions.shape[0],
            teacher_actions.shape[0],
            teacher_values.shape[0],
            teacher_value_valid.shape[0],
            behavior_actions.shape[0],
            behavior_values.shape[0],
            behavior_value_valid.shape[0],
            teacher_action_valid.shape[0],
            behavior_policy_ids.shape[0],
            behavior_policy_steps.shape[0],
            proposed_action_noise.shape[0],
            residuals.shape[0],
            action_saturated.shape[0],
            rewards.shape[0],
            reward_factors.shape[0],
            reward_components.shape[0],
            safety_events.shape[0],
            reward_factor_valid.shape[0],
            dones.shape[0],
            expert_flags.shape[0],
            perturbed_flags.shape[0],
            noise_sigma.shape[0],
            block_ids.shape[0],
            states.shape[0],
            len(obj_cls),
            len(obj_xy),
        ]
        if ppo_birdview is not None:
            lengths.append(ppo_birdview.shape[0])
        if ppo_state is not None:
            lengths.append(ppo_state.shape[0])
        if len(set(map(int, lengths))) != 1 or lengths[0] < 2:
            raise RuntimeError(f"episode {key} has inconsistent row counts: {lengths}")
        if frames.dtype != torch.uint8 or tuple(frames.shape[1:]) != (1, 96, 96):
            raise RuntimeError(
                f"episode {key} frame schema is {frames.dtype} {tuple(frames.shape)}, "
                "expected uint8 (N,1,96,96)"
            )
        transition_count = int(frames.shape[0] - 1)
        if self.max_episode_steps and transition_count > self.max_episode_steps:
            raise RuntimeError(
                f"episode {key} has {transition_count} transitions, exceeding "
                f"configured cap {self.max_episode_steps}"
            )
        if bool(dones[transition_count - 1]) == bool(quota_truncated):
            expected = "non-terminal" if quota_truncated else "terminal"
            raise RuntimeError(
                f"episode {key} final real transition is not {expected}"
            )
        if bool(dones[-1]) or bool(expert_flags[-1]) or bool(perturbed_flags[-1]):
            raise RuntimeError(f"episode {key} terminal padding metadata is invalid")

        actions = actions.float().cpu().contiguous()
        teacher_actions = teacher_actions.float().cpu().contiguous()
        teacher_values = teacher_values.float().cpu().contiguous()
        teacher_value_valid = teacher_value_valid.bool().cpu().contiguous()
        behavior_actions = behavior_actions.float().cpu().contiguous()
        behavior_values = behavior_values.float().cpu().contiguous()
        behavior_value_valid = behavior_value_valid.bool().cpu().contiguous()
        teacher_action_valid = teacher_action_valid.bool().cpu().contiguous()
        behavior_policy_ids = behavior_policy_ids.long().cpu().contiguous()
        behavior_policy_steps = behavior_policy_steps.long().cpu().contiguous()
        proposed_action_noise = proposed_action_noise.float().cpu().contiguous()
        residuals = residuals.float().cpu().contiguous()
        action_saturated = action_saturated.bool().cpu().contiguous()
        states = states.float().cpu().contiguous()
        if (ppo_birdview is None) != (ppo_state is None):
            raise RuntimeError(
                f"episode {key} must provide both ppo_birdview and ppo_state"
            )
        store_ppo = bool(self.config.get("store_ppo_observations", False))
        if store_ppo and ppo_birdview is None:
            raise RuntimeError(
                f"episode {key} is missing required ROACH PPO observations"
            )
        if not store_ppo and ppo_birdview is not None:
            raise RuntimeError(
                f"episode {key} provided PPO observations but collection schema "
                "does not enable store_ppo_observations"
            )
        if ppo_birdview is not None:
            ppo_birdview = ppo_birdview.byte().cpu().contiguous()
            ppo_state = ppo_state.float().cpu().contiguous()
            expected_birdview_shape = tuple(
                int(value)
                for value in self.config.get(
                    "ppo_birdview_shape", (15, 192, 192)
                )
            )
            expected_state_dim = int(self.config.get("ppo_state_dim", 6))
            storage = str(
                self.config.get("ppo_birdview_storage", "dense_uint8")
            )
            if storage == PPO_BIRDVIEW_BITPACK_ENCODING:
                if tuple(ppo_birdview.shape[1:]) == expected_birdview_shape:
                    ppo_birdview = pack_ppo_birdview(ppo_birdview)
                elif tuple(ppo_birdview.shape[1:]) != (
                    PPO_BIRDVIEW_PACKED_CHANNELS,
                    *expected_birdview_shape[-2:],
                ):
                    raise RuntimeError(
                        f"episode {key} packed PPO birdview schema is "
                        f"{tuple(ppo_birdview.shape)}"
                    )
            elif storage != "dense_uint8":
                raise ValueError(f"unsupported ppo_birdview_storage={storage!r}")
            if ppo_birdview.dtype != torch.uint8 or (
                storage == "dense_uint8"
                and tuple(ppo_birdview.shape[1:]) != expected_birdview_shape
            ):
                raise RuntimeError(
                    f"episode {key} PPO birdview schema is "
                    f"{ppo_birdview.dtype} {tuple(ppo_birdview.shape)}, expected "
                    f"uint8 (N,{','.join(map(str, expected_birdview_shape))})"
                )
            if ppo_state.shape[1:] != (expected_state_dim,):
                raise RuntimeError(
                    f"episode {key} PPO state schema is {tuple(ppo_state.shape)}, "
                    f"expected (N,{expected_state_dim})"
                )
        rewards = rewards.float().cpu().contiguous()
        reward_factors = reward_factors.float().cpu().contiguous()
        reward_components = reward_components.float().cpu().contiguous()
        safety_events = safety_events.bool().cpu().contiguous()
        reward_factor_valid = reward_factor_valid.bool().cpu().contiguous()
        dones = dones.bool().cpu().contiguous()
        expert_flags = expert_flags.bool().cpu().contiguous()
        perturbed_flags = perturbed_flags.bool().cpu().contiguous()
        noise_sigma = noise_sigma.float().cpu().contiguous()
        block_ids = block_ids.long().cpu().contiguous()
        tensors = (
            actions, teacher_actions, teacher_values, behavior_actions, behavior_values,
            proposed_action_noise, residuals, states,
            rewards, reward_factors, reward_components, noise_sigma,
        )
        if ppo_state is not None:
            tensors = (*tensors, ppo_state)
        if not all(bool(torch.isfinite(tensor).all()) for tensor in tensors):
            raise RuntimeError(f"episode {key} contains non-finite values")
        if (
            bool((actions.abs() > 1.00001).any())
            or bool((teacher_actions[teacher_action_valid].abs() > 1.00001).any())
            or bool((behavior_actions.abs() > 1.00001).any())
        ):
            raise RuntimeError(f"episode {key} contains action outside [-1, 1]")
        if (
            actions.shape[1:] != (2,)
            or teacher_actions.shape[1:] != (2,)
            or behavior_actions.shape[1:] != (2,)
        ):
            raise RuntimeError(f"episode {key} has invalid action schema")
        error = (actions - teacher_actions - residuals).abs().max()
        if float(error) > 1e-5:
            raise RuntimeError(f"episode {key} residual mismatch: max error={float(error):.3g}")
        if reward_factors.shape[1:] != (4,) or reward_components.shape[1:] != (5,):
            raise RuntimeError(f"episode {key} has invalid reward-factor schema")
        if safety_events.shape[1:] != (3,) or action_saturated.shape[1:] != (2,):
            raise RuntimeError(f"episode {key} has invalid event/action schema")
        valid_rows = reward_factor_valid[:transition_count]
        if bool(valid_rows.any()):
            reconstructed = reward_components[:transition_count].sum(dim=-1)
            disagreement = (
                reconstructed[valid_rows] - rewards[:transition_count][valid_rows]
            ).abs().max()
            if float(disagreement) > 1e-5:
                raise RuntimeError(
                    f"episode {key} reward decomposition mismatch: {float(disagreement):.3g}"
                )
        real_policy_ids = behavior_policy_ids[:transition_count]
        bank_rows = real_policy_ids >= 0
        unique_policy_ids = torch.unique(real_policy_ids)
        if unique_policy_ids.numel() != 1:
            raise RuntimeError(
                f"episode {key} changes behavior policy within an episode: "
                f"{unique_policy_ids.tolist()}"
            )
        real_policy_steps = behavior_policy_steps[:transition_count]
        if torch.unique(real_policy_steps).numel() != 1:
            raise RuntimeError(
                f"episode {key} changes behavior-policy step within an episode"
            )
        if bool(bank_rows.any()) and int(real_policy_steps[0]) < 0:
            raise RuntimeError(f"episode {key} lacks intermediate-policy step metadata")
        if int(policy_source_id) == 2 and not bool(
            teacher_action_valid[:transition_count].all()
        ):
            raise RuntimeError(f"episode {key} lacks a final-expert teacher label")
        if bool((expert_flags[:transition_count] & bank_rows).any()):
            raise RuntimeError(f"episode {key} marks intermediate-policy rows as expert")
        legacy_rows = ~bank_rows
        if bool(legacy_rows.any()) and not torch.equal(
            expert_flags[:transition_count][legacy_rows],
            (~perturbed_flags[:transition_count])[legacy_rows],
        ):
            raise RuntimeError(f"episode {key} expert/perturbed flags disagree")
        clean_rows = ~perturbed_flags[:transition_count]
        if bool(clean_rows.any()):
            behavior_error = (
                actions[:transition_count][clean_rows]
                - behavior_actions[:transition_count][clean_rows]
            ).abs().max()
            if float(behavior_error) > 1e-5:
                raise RuntimeError(
                    f"episode {key} clean behavior/action mismatch: "
                    f"{float(behavior_error):.3g}"
                )
        if (
            bool(teacher_action_valid[-1])
            or bool(teacher_value_valid[-1])
            or bool(behavior_value_valid[-1])
            or int(behavior_policy_ids[-1]) != -1
            or int(behavior_policy_steps[-1]) != -1
        ):
            raise RuntimeError(f"episode {key} terminal padding provenance is invalid")

        object_classes = [tensor.long().cpu().reshape(-1) for tensor in obj_cls]
        object_xy = [tensor.float().cpu().reshape(-1, 2) for tensor in obj_xy]
        for row, (classes, xy) in enumerate(zip(object_classes, object_xy)):
            if classes.shape[0] != xy.shape[0]:
                raise RuntimeError(f"episode {key} object row {row} has mismatched targets")
            if classes.numel() and bool(((classes < 0) | (classes > 5)).any()):
                raise RuntimeError(f"episode {key} object class outside [0,5]")

        # event_kind (perturbation.EventConfig): 0 none, 1 hold, 2 late-brake, 3 recovery; zeros for legacy episodes
        if event_kind is None:
            event_kind_t = torch.zeros(int(actions.shape[0]), dtype=torch.int8)
        else:
            event_kind_t = event_kind.to(torch.int8).cpu().contiguous().reshape(-1)
            if int(event_kind_t.shape[0]) != int(actions.shape[0]):
                raise RuntimeError(
                    f"episode {key} event_kind has {int(event_kind_t.shape[0])} rows, expected {int(actions.shape[0])}"
                )
        common = {
            "action": actions,
            "teacher_action": teacher_actions,
            "teacher_value": teacher_values,
            "teacher_value_valid": teacher_value_valid,
            "behavior_action": behavior_actions,
            "behavior_value": behavior_values,
            "behavior_value_valid": behavior_value_valid,
            "teacher_action_valid": teacher_action_valid,
            "proposed_action_noise": proposed_action_noise,
            "action_residual": residuals,
            "action_saturated": action_saturated,
            "reward": rewards,
            "reward_factors": reward_factors,
            "reward_components": reward_components,
            "terminal_reward": reward_components[:, 3].contiguous(),
            "safety_events": safety_events,
            "reward_factor_valid": reward_factor_valid,
            "done": dones,
            "expert_policy_flag": expert_flags,
            "perturbed_action_flag": perturbed_flags,
            "noise_sigma": noise_sigma,
            "corruption_block_id": block_ids,
            "policy_source_id": torch.full(
                (frames.shape[0],),
                int(policy_source_id),
                dtype=torch.int64,
            ),
            "behavior_policy_id": behavior_policy_ids,
            "behavior_policy_step": behavior_policy_steps,
            "state_vec": states,
            "event_kind": event_kind_t,
        }
        if ppo_state is not None:
            common["ppo_state"] = ppo_state
        raw_payload = {
            "frames": frames.cpu().contiguous(),
            **common,
            "obj_cls": object_classes,
            "obj_xy": object_xy,
        }
        if ppo_birdview is not None:
            raw_payload["ppo_birdview"] = ppo_birdview
            raw_payload["ppo_birdview_encoding"] = str(
                self.config.get("ppo_birdview_storage", "dense_uint8")
            )
            raw_payload["ppo_birdview_channels"] = PPO_BIRDVIEW_CHANNELS
        metadata = {
            **common,
            "suite_index": int(suite_index),
            "episode_index": int(episode_index),
            "task_index": int(task_index),
            "map": str(map_name),
            "transition_count": transition_count,
            "has_terminal_observation": True,
            "quota_truncated": bool(quota_truncated),
            "trajectory_fingerprint": str(fingerprint),
            "episode_stat": dict(episode_stat or {}),
            # walkers / vehicles requested and placed at the CARLA episode's start
            "spawn_counts": dict(spawn_counts or {}),
            # scripted pedestrian crossings started in this segment (crossing.py), with their transition row
            "crossings": list(crossings or []),
        }
        atomic_torch_save(raw_payload, self.raw_path(key))
        atomic_torch_save(metadata, self.sidecar_path(key))
        self._completed_cache.add((int(suite_index), int(episode_index)))
        if fingerprint:
            self._fingerprints_cache.add(str(fingerprint))
        self._entry_index_cache[key] = {
            "suite_index": int(suite_index),
            "episode_index": int(episode_index),
            "trajectory_fingerprint": str(fingerprint),
            "transition_count": transition_count,
            "behavior_policy_id": int(
                behavior_policy_ids[:transition_count][0]
                if transition_count else -1
            ),
        }
        self._persist_entry_index()
        self._save_count += 1
        if self._save_count % self.metadata_every == 0:
            self.rebuild_metadata()
        return key

    def rebuild_metadata(self) -> None:
        payload: dict[str, list[torch.Tensor]] = {
            "episode": [],
            "action": [],
            "teacher_action": [],
            "teacher_value": [],
            "teacher_value_valid": [],
            "behavior_action": [],
            "behavior_value": [],
            "behavior_value_valid": [],
            "teacher_action_valid": [],
            "proposed_action_noise": [],
            "action_residual": [],
            "action_saturated": [],
            "reward": [],
            "reward_factors": [],
            "reward_components": [],
            "terminal_reward": [],
            "safety_events": [],
            "reward_factor_valid": [],
            "done": [],
            "expert_policy_flag": [],
            "perturbed_action_flag": [],
            "noise_sigma": [],
            "corruption_block_id": [],
            "policy_source_id": [],
            "behavior_policy_id": [],
            "behavior_policy_step": [],
            "state_vec": [],
            "ppo_state": [],
            "event_kind": [],
        }
        transitions: list[int] = []
        expert_steps = 0
        perturbed_steps = 0
        teacher_valid_steps = 0
        behavior_steps_by_suite_policy: dict[str, dict[str, int]] = {}
        completed_by_suite: dict[str, list[int]] = {}
        task_counts: dict[str, dict[str, int]] = {}
        entry_index: dict[str, dict[str, object]] = {}
        entry_count = 0
        for sidecar in sorted(self.sidecar_dir.glob("*.pt")):
            key_name = sidecar.stem
            if not self.raw_path(key_name).exists():
                continue
            metadata = torch.load(sidecar, map_location="cpu", weights_only=False)
            rows = int(metadata["action"].shape[0])
            payload["episode"].append(
                torch.full((rows,), entry_count, dtype=torch.int64)
            )
            legacy_teacher = metadata["teacher_action"]
            legacy_rows = int(legacy_teacher.shape[0])
            legacy_teacher_valid = torch.isfinite(legacy_teacher).all(dim=-1)
            legacy_teacher_valid[-1] = False
            metadata_defaults = {
                "behavior_action": legacy_teacher,
                "teacher_action_valid": legacy_teacher_valid,
                "teacher_value": torch.zeros(legacy_rows, dtype=torch.float32),
                "teacher_value_valid": torch.zeros(legacy_rows, dtype=torch.bool),
                "behavior_value": torch.zeros(legacy_rows, dtype=torch.float32),
                "behavior_value_valid": torch.zeros(legacy_rows, dtype=torch.bool),
                "behavior_policy_id": torch.full((legacy_rows,), -1, dtype=torch.int64),
                "behavior_policy_step": torch.full((legacy_rows,), -1, dtype=torch.int64),
                "ppo_state": torch.zeros((legacy_rows, 6), dtype=torch.float32),
                "terminal_reward": metadata["reward_components"][:, 3].contiguous(),
                "event_kind": torch.zeros(legacy_rows, dtype=torch.int8),
            }
            for key in payload:
                if key != "episode":
                    payload[key].append(metadata.get(key, metadata_defaults.get(key)))
            transition_count = int(metadata["transition_count"])
            transitions.append(transition_count)
            expert_steps += int(
                metadata["expert_policy_flag"][:transition_count].sum()
            )
            perturbed_steps += int(
                metadata["perturbed_action_flag"][:transition_count].sum()
            )
            teacher_valid = metadata.get("teacher_action_valid")
            if teacher_valid is None:
                teacher_valid_steps += transition_count
            else:
                teacher_valid_steps += int(teacher_valid[:transition_count].sum())
            suite = str(int(metadata["suite_index"]))
            episode = int(metadata["episode_index"])
            task = str(int(metadata["task_index"]))
            completed_by_suite.setdefault(suite, []).append(episode)
            task_counts.setdefault(suite, {})[task] = task_counts.setdefault(suite, {}).get(task, 0) + 1
            behavior_policy = metadata.get("behavior_policy_id")
            if behavior_policy is not None and transition_count:
                behavior_policy_id = int(behavior_policy[0])
                if behavior_policy_id >= 0:
                    policy_counts = behavior_steps_by_suite_policy.setdefault(suite, {})
                    policy_key = str(behavior_policy_id)
                    policy_counts[policy_key] = (
                        policy_counts.get(policy_key, 0) + transition_count
                    )
            entry_index[key_name] = {
                "suite_index": int(metadata["suite_index"]),
                "episode_index": episode,
                "trajectory_fingerprint": str(
                    metadata.get("trajectory_fingerprint", "")
                ),
                "transition_count": transition_count,
                "behavior_policy_id": int(
                    metadata.get("behavior_policy_id", torch.tensor([-1]))[0]
                ),
            }
            entry_count += 1
            del metadata

        if entry_count:
            atomic_torch_save(
                {key: torch.cat(values, dim=0) for key, values in payload.items()},
                self.data_file,
            )
        elif self.data_file.exists():
            self.data_file.unlink()

        for episode_ids in completed_by_suite.values():
            episode_ids.sort()
        planned = None
        if int(self.config.get("target_transitions_total", 0)) <= 0:
            planned = int(self.config["num_suites"]) * int(
                self.config["episodes_per_suite"]
            )
        manifest = {
            "format_version": FORMAT_VERSION,
            "config": self.config,
            "completed_episodes": entry_count,
            "planned_episodes": planned,
            "completed_steps": int(sum(transitions)),
            "completed_steps_by_suite": {
                suite: int(sum(
                    int(entry["transition_count"])
                    for entry in entry_index.values()
                    if str(int(entry["suite_index"])) == suite
                ))
                for suite in completed_by_suite
            },
            "expert_steps": int(expert_steps),
            "perturbed_steps": int(perturbed_steps),
            "teacher_valid_steps": int(teacher_valid_steps),
            "expert_step_fraction": float(expert_steps / max(1, sum(transitions))),
            "completed_episode_ids_by_suite": completed_by_suite,
            "completed_task_counts_by_suite": task_counts,
            "behavior_steps_by_suite_policy": behavior_steps_by_suite_policy,
            "entry_index": entry_index,
            "episode_transition_min": min(transitions) if transitions else 0,
            "episode_transition_max": max(transitions) if transitions else 0,
            "episode_transition_mean": float(sum(transitions) / max(1, len(transitions))),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        atomic_json_save(manifest, self.manifest_file)

    def close(self) -> None:
        self.rebuild_metadata()
