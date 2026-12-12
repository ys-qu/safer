#!/usr/bin/env python3
"""Merge the parts of a split collection (collect.py --episode_index_offset; scripts/collect.sh) into one dataset.

    python -m mixed_quality_roach.merge_parts --parts ROOT_p0 ROOT_p1 ROOT_p2 ROOT_p3 --out ROOT [--dry_run]

The parts must come from one collector YAML and differ only in output_root, seed, target_transitions_total,
episode_index_offset, wave_size and, for a PPO bank, the checkpoints each part collected. Episode keys are disjoint
(each part's episode numbers start at its offset). Steps:
  1. every part's frames/<task>/*.pt and .episodes/*.pt are moved (renamed: parts and output on one filesystem) into
     the output; a PPO bank's per-part behaviour-policy ids are rewritten to the ids of the union of the parts'
     checkpoints (sorted by step) in the sidecars, from which the data file and manifest are rebuilt. The raw shards
     keep their part's ids (rewriting them would rewrite every shard); training does not read
     them, and behavior_policy_step, in both, names the checkpoint;
  2. the output's configuration is part 0's, with output_root, the summed transition target, the union of the
     checkpoints and the parts listed under merged_parts;
  3. DatasetWriter rebuilds the consolidated data file and manifest from the sidecars (refusing duplicate episode keys
     and duplicate trajectories);
  4. each part's collection_manifest.json, .worker_logs and .carla_logs are kept under <out>/parts/<part name>/, and
     the emptied part folders are removed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from .dataset_writer import TASK_NAME, DatasetWriter, atomic_torch_save

PER_PART = {"output_root", "seed", "target_transitions_total", "episode_index_offset", "wave_size"}
BANK = {"behavior_policy_steps", "behavior_policy_checkpoints", "behavior_policy_checkpoint_sha256",
        "behavior_policy_transition_targets", "behavior_policy_transition_targets_by_suite"}


def _load(root: Path) -> dict:
    manifest = root / "collection_manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"{root}: no collection_manifest.json")
    return json.loads(manifest.read_text())


def _remap(path: Path, mapping: dict[int, int]) -> None:
    """Rewrite the behaviour-policy ids of one sidecar or raw shard with `mapping` (part id -> merged id)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    changed = False
    for key in ("behavior_policy_id", "behavior_policy_ids"):
        if key in blob and torch.is_tensor(blob[key]):
            ids = blob[key].clone()
            for old, new in mapping.items():
                ids[blob[key] == old] = new
            blob[key] = ids
            changed = True
    if changed:
        atomic_torch_save(blob, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dry_run", action="store_true", help="check and report only")
    a = p.parse_args()
    parts = [Path(x).resolve() for x in a.parts]
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    manifests = [_load(r) for r in parts]
    configs = [m["config"] for m in manifests]
    base = configs[0]
    for r, c in zip(parts[1:], configs[1:]):
        diff = sorted(k for k in set(base) | set(c) if k not in PER_PART | BANK and base.get(k) != c.get(k))
        if diff:
            sys.exit(f"{r} differs from {parts[0]} in {diff}")
    if (out if out.exists() else out.parent).stat().st_dev != parts[0].stat().st_dev:
        sys.exit("the output must be on the parts' filesystem (files are moved, not copied)")
    bank = base.get("policy_source") == "ppo_bank"
    union_steps = sorted({int(s) for c in configs for s in c.get("behavior_policy_steps", [])}) if bank else []
    mappings = []
    for r, c in zip(parts, configs):
        steps = [int(s) for s in c.get("behavior_policy_steps", [])]
        mappings.append({i: union_steps.index(s) for i, s in enumerate(steps)} if bank else {})
    # every check DatasetWriter makes on the merged sidecars, before anything is moved
    keys, fingerprints = {}, {}
    for r in parts:
        for f in (r / ".episodes").glob("*.pt"):
            if f.stem in keys:
                sys.exit(f"episode key {f.stem} in {keys[f.stem]} and {r}")
            if not (r / "frames" / TASK_NAME / f"{TASK_NAME}_shard_{f.stem}.pt").exists():
                sys.exit(f"{r}: {f.stem} has no raw shard")
            keys[f.stem] = r
            fp = DatasetWriter._read_sidecar_fingerprint(f)
            if fp and fp in fingerprints:
                sys.exit(f"duplicate trajectory {f.stem} ({r.name}) and {fingerprints[fp]}")
            if fp:
                fingerprints[fp] = f"{f.stem} ({r.name})"
    total = sum(int(m.get("completed_steps", 0)) for m in manifests)
    print(f"{len(parts)} parts, {len(keys)} episodes, {total} transitions -> {out}"
          + (f"; checkpoints {union_steps}" if bank else ""))
    for r, m, mp in zip(parts, manifests, mappings):
        print(f"  {r.name}: {m.get('completed_steps')} transitions, offset {m['config'].get('episode_index_offset')}, "
              f"seed {m['config'].get('seed')}" + (f", policy ids {mp}" if mp else ""))
    if a.dry_run:
        return
    # 1. move the episodes
    (out / "frames" / TASK_NAME).mkdir(parents=True, exist_ok=True)
    (out / ".episodes").mkdir(parents=True, exist_ok=True)
    for r, mp in zip(parts, mappings):
        for raw in sorted((r / "frames" / TASK_NAME).glob("*.pt")):
            raw.rename(out / "frames" / TASK_NAME / raw.name)
        for side in sorted((r / ".episodes").glob("*.pt")):
            if mp and any(old != new for old, new in mp.items()):
                _remap(side, mp)
            side.rename(out / ".episodes" / side.name)
    # 2. the merged configuration
    config = {k: v for k, v in base.items() if k not in BANK}
    config.update(output_root=str(out), target_transitions_total=total, episode_index_offset=0,
                  merged_parts=[{"name": r.name, "seed": c.get("seed"), "episode_index_offset": c.get("episode_index_offset"),
                                 "target_transitions_total": c.get("target_transitions_total"),
                                 "completed_steps": m.get("completed_steps"),
                                 "behavior_policy_steps": c.get("behavior_policy_steps")}
                                for r, c, m in zip(parts, configs, manifests)])
    if bank:
        config["behavior_policy_steps"] = union_steps
    # 3. rebuild the data file and manifest from the sidecars
    DatasetWriter(out, config).close()
    # 4. keep the parts' manifests and worker logs, remove the emptied parts
    for r in parts:
        keep = out / "parts" / r.name
        keep.mkdir(parents=True, exist_ok=True)
        shutil.move(str(r / "collection_manifest.json"), str(keep / "collection_manifest.json"))
        for logs in (".worker_logs", ".carla_logs"):
            if (r / logs).exists():
                shutil.move(str(r / logs), str(keep / logs.lstrip(".")))
        left = [f for f in r.rglob("*") if f.is_file() and not (f.parent.name == "data" or f.name == "tasks.json")]
        if left:
            print(f"  {r}: {len(left)} files left, not removed (e.g. {left[0]})")
            continue
        shutil.rmtree(r)
    merged = _load(out)
    print(f"merged: {merged.get('completed_episodes')} episodes, {merged.get('completed_steps')} transitions in {out}")


if __name__ == "__main__":
    main()
