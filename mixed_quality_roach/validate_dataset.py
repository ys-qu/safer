#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from safer.ppo_birdview import (
    PPO_BIRDVIEW_BITPACK_ENCODING,
    is_packed_ppo_birdview,
)

from .dataset_writer import TASK_NAME
from .perturbation import (
    EVENT_HAZARD_BRAKE,
    EVENT_HOLD,
    EVENT_LATE_BRAKE,
    EVENT_NONE,
    EVENT_PED_COLLIDE,
    EVENT_PED_LATE,
    EVENT_RECOVERY,
)

KNOWN_EVENT_KINDS = (EVENT_NONE, EVENT_HOLD, EVENT_LATE_BRAKE, EVENT_RECOVERY, EVENT_HAZARD_BRAKE,
                     EVENT_PED_LATE, EVENT_PED_COLLIDE)


def validate(root: Path) -> None:
    root = Path(root)
    manifest_path = root / "collection_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    config = manifest.get("config", {})
    max_episode_steps = int(config.get("max_episode_steps", 0))
    store_ppo_observations = bool(config.get("store_ppo_observations", False))
    ppo_birdview_shape = tuple(config.get("ppo_birdview_shape", (15, 192, 192)))
    ppo_state_dim = int(config.get("ppo_state_dim", 6))
    sidecars = sorted((root / ".episodes").glob("*.pt"))
    frame_dir = root / "frames" / TASK_NAME
    total_steps = expert_steps = perturbed_steps = 0
    for sidecar_path in tqdm(sidecars, desc="validate", unit="ep"):
        key = sidecar_path.stem
        raw_path = frame_dir / f"{TASK_NAME}_shard_{key}.pt"
        if not raw_path.is_file():
            raise FileNotFoundError(raw_path)
        raw = torch.load(raw_path, map_location="cpu", weights_only=False)
        metadata = torch.load(sidecar_path, map_location="cpu", weights_only=False)
        rows = int(raw["frames"].shape[0])
        if raw["frames"].dtype != torch.uint8 or tuple(raw["frames"].shape[1:]) != (1, 96, 96):
            raise RuntimeError(f"{key}: invalid frame schema {raw['frames'].dtype} {raw['frames'].shape}")
        required = (
            "action",
            "teacher_action",
            "proposed_action_noise",
            "action_residual",
            "action_saturated",
            "reward",
            "reward_factors",
            "reward_components",
            "safety_events",
            "reward_factor_valid",
            "done",
            "expert_policy_flag",
            "perturbed_action_flag",
            "noise_sigma",
            "corruption_block_id",
            "policy_source_id",
            "state_vec",
            "obj_cls",
            "obj_xy",
        )
        for name in required:
            if name not in raw:
                raise KeyError(f"{key}: missing {name}")
            if len(raw[name]) != rows:
                raise RuntimeError(f"{key}: {name} has {len(raw[name])} rows, expected {rows}")
        if "event_kind" in raw:
            kinds = raw["event_kind"]
            if len(kinds) != rows:
                raise RuntimeError(f"{key}: event_kind has {len(kinds)} rows, expected {rows}")
            known = torch.tensor(KNOWN_EVENT_KINDS, dtype=kinds.dtype)
            if bool((~torch.isin(kinds, known)).any()):
                raise RuntimeError(f"{key}: event_kind outside {KNOWN_EVENT_KINDS}")
        if store_ppo_observations:
            for name in ("ppo_birdview", "ppo_state"):
                if name not in raw:
                    raise KeyError(f"{key}: missing required {name}")
                if len(raw[name]) != rows:
                    raise RuntimeError(
                        f"{key}: {name} has {len(raw[name])} rows, expected {rows}"
                    )
            birdview = raw["ppo_birdview"]
            encoding = str(raw.get("ppo_birdview_encoding", "dense_uint8"))
            dense_schema = tuple(birdview.shape[1:]) == ppo_birdview_shape
            packed_schema = (
                encoding == PPO_BIRDVIEW_BITPACK_ENCODING
                and is_packed_ppo_birdview(birdview)
                and tuple(birdview.shape[-2:]) == ppo_birdview_shape[-2:]
            )
            if birdview.dtype != torch.uint8 or not (dense_schema or packed_schema):
                raise RuntimeError(
                    f"{key}: invalid PPO birdview schema "
                    f"{birdview.dtype} {birdview.shape} encoding={encoding!r}"
                )
            if raw["ppo_state"].dtype != torch.float32 or tuple(
                raw["ppo_state"].shape[1:]
            ) != (ppo_state_dim,):
                raise RuntimeError(
                    f"{key}: invalid PPO state schema "
                    f"{raw['ppo_state'].dtype} {raw['ppo_state'].shape}"
                )
            if not bool(torch.isfinite(raw["ppo_state"]).all()):
                raise RuntimeError(f"{key}: PPO state contains non-finite values")
        value_names = (
            "teacher_value",
            "teacher_value_valid",
            "behavior_value",
            "behavior_value_valid",
        )
        present_values = [name in raw for name in value_names]
        if any(present_values) and not all(present_values):
            missing = [name for name in value_names if name not in raw]
            raise RuntimeError(f"{key}: incomplete PPO value schema; missing {missing}")
        if all(present_values):
            for name in value_names:
                if len(raw[name]) != rows:
                    raise RuntimeError(
                        f"{key}: {name} has {len(raw[name])} rows, expected {rows}"
                    )
            if not bool(torch.isfinite(raw["teacher_value"]).all()):
                raise RuntimeError(f"{key}: teacher_value contains non-finite values")
            if not bool(torch.isfinite(raw["behavior_value"]).all()):
                raise RuntimeError(f"{key}: behavior_value contains non-finite values")
            if bool(raw["teacher_value_valid"][-1]) or bool(
                raw["behavior_value_valid"][-1]
            ):
                raise RuntimeError(f"{key}: terminal padding has a valid PPO value")
        count = int(metadata["transition_count"])
        quota_truncated = bool(metadata.get("quota_truncated", False))
        final_done = bool(raw["done"][count - 1])
        if count != rows - 1 or final_done == quota_truncated:
            raise RuntimeError(f"{key}: terminal padding is misaligned")
        if max_episode_steps and count > max_episode_steps:
            raise RuntimeError(
                f"{key}: {count} transitions exceed configured cap "
                f"{max_episode_steps}"
            )
        if bool(raw["done"][-1]):
            raise RuntimeError(f"{key}: terminal-observation padding is marked done")
        if bool(raw["expert_policy_flag"][-1]) or bool(raw["perturbed_action_flag"][-1]):
            raise RuntimeError(f"{key}: terminal padding has a policy label")
        source_ids = raw["policy_source_id"][:count].long()
        if torch.unique(source_ids).numel() != 1:
            raise RuntimeError(f"{key}: policy source changes within an episode")
        is_policy_bank = int(source_ids[0]) == 2
        is_ppo = int(source_ids[0]) == 0
        if all(present_values):
            if is_ppo or is_policy_bank:
                teacher_valid = raw["teacher_value_valid"][:count].bool()
                behavior_valid = raw["behavior_value_valid"][:count].bool()
                if bool(teacher_valid.any()) and not bool(teacher_valid.all()):
                    raise RuntimeError(f"{key}: PPO teacher values are partially valid")
                if bool(behavior_valid.any()) and not bool(behavior_valid.all()):
                    raise RuntimeError(f"{key}: PPO behavior values are partially valid")
            elif bool(raw["teacher_value_valid"][:count].any()) or bool(
                raw["behavior_value_valid"][:count].any()
            ):
                raise RuntimeError(f"{key}: rule-policy row has a PPO value")
        if is_policy_bank:
            provenance_names = (
                "behavior_action",
                "teacher_action_valid",
                "behavior_policy_id",
                "behavior_policy_step",
            )
            for name in provenance_names:
                if name not in raw or len(raw[name]) != rows:
                    raise RuntimeError(
                        f"{key}: intermediate-policy episode has invalid {name}"
                    )
            if bool(raw["expert_policy_flag"][:count].any()):
                raise RuntimeError(
                    f"{key}: intermediate-policy rows are marked as expert"
                )
            if not bool(raw["teacher_action_valid"][:count].all()):
                raise RuntimeError(
                    f"{key}: intermediate-policy row lacks final-expert target"
                )
            if torch.unique(raw["behavior_policy_id"][:count]).numel() != 1:
                raise RuntimeError(
                    f"{key}: behavior policy changes within an episode"
                )
            if torch.unique(raw["behavior_policy_step"][:count]).numel() != 1:
                raise RuntimeError(
                    f"{key}: behavior-policy step changes within an episode"
                )
            clean = ~raw["perturbed_action_flag"][:count].bool()
            if bool(clean.any()):
                behavior_error = (
                    raw["action"][:count][clean]
                    - raw["behavior_action"][:count][clean]
                ).abs().max()
                if float(behavior_error) > 1e-5:
                    raise RuntimeError(
                        f"{key}: clean action differs from behavior policy by "
                        f"{float(behavior_error):.3g}"
                    )
        elif not torch.equal(
            raw["expert_policy_flag"][:count],
            ~raw["perturbed_action_flag"][:count],
        ):
            raise RuntimeError(f"{key}: expert/perturbed labels disagree")
        residual_error = (
            raw["action"][:count]
            - raw["teacher_action"][:count]
            - raw["action_residual"][:count]
        ).abs().max()
        if float(residual_error) > 1e-5:
            raise RuntimeError(f"{key}: residual mismatch {float(residual_error):.3g}")
        valid = raw["reward_factor_valid"][:count].bool()
        if not bool(valid.all()):
            raise RuntimeError(f"{key}: real transition is missing reward-factor labels")
        reward_error = (
            raw["reward_components"][:count].sum(dim=-1)
            - raw["reward"][:count]
        ).abs().max()
        if float(reward_error) > 1e-5:
            raise RuntimeError(f"{key}: reward decomposition mismatch {float(reward_error):.3g}")
        components = raw["reward_components"][:count]
        terminal_reward = components[:, 3]
        done = raw["done"][:count].bool()
        if bool((terminal_reward[~done].abs() > 1e-5).any()):
            raise RuntimeError(f"{key}: non-terminal row has a terminal reward")
        if bool((terminal_reward > 1e-5).any()):
            raise RuntimeError(f"{key}: terminal reward contains a positive penalty")
        safety = raw["safety_events"][:count].bool().any(dim=-1)
        if bool(safety.any()):
            expected = -1.0 - raw["reward_factors"][:count, 0]
            safety_error = (terminal_reward[safety] - expected[safety]).abs().max()
            if float(safety_error) > 1e-4:
                raise RuntimeError(
                    f"{key}: safety terminal reward mismatch "
                    f"{float(safety_error):.3g}"
                )
        non_safety_terminal = done & ~safety
        if bool(non_safety_terminal.any()):
            terminal_error = (
                terminal_reward[non_safety_terminal] + 1.0
            ).abs().max()
            if float(terminal_error) > 1e-5:
                raise RuntimeError(
                    f"{key}: non-safety terminal reward mismatch "
                    f"{float(terminal_error):.3g}"
                )
        action_cost_valid = torch.isclose(components[:, 4], torch.zeros_like(components[:, 4])) \
            | torch.isclose(components[:, 4], torch.full_like(components[:, 4], -0.1))
        if not bool(action_cost_valid.all()):
            raise RuntimeError(f"{key}: action-cost column contains invalid values")
        total_steps += count
        expert_steps += int(raw["expert_policy_flag"][:count].sum())
        perturbed_steps += int(raw["perturbed_action_flag"][:count].sum())
    if len(sidecars) != int(manifest["completed_episodes"]):
        raise RuntimeError(
            f"manifest reports {manifest['completed_episodes']} episodes, found {len(sidecars)}"
        )
    print(
        f"OK: episodes={len(sidecars)} transitions={total_steps} "
        f"expert={expert_steps} perturbed={perturbed_steps} "
        f"expert_frac={expert_steps / max(1, total_steps):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    args = parser.parse_args()
    validate(Path(args.root))


if __name__ == "__main__":
    main()
