#!/usr/bin/env python3
"""Index the uncompressed PPO birdview tensor inside trajectory ``.pt`` files."""

from __future__ import annotations

import argparse
import json
import os
import struct
import zipfile
from pathlib import Path

import torch
from tqdm import tqdm

try:
    from .wm_dataset import resolve_frame_shard_paths
except ImportError:
    from wm_dataset import resolve_frame_shard_paths


FORMAT_VERSION = 1
PACKED_SHAPE = (3, 192, 192)
LOCAL_FILE_HEADER = struct.Struct("<4s5H3L2H")


def _storage_offset(path: Path, info: zipfile.ZipInfo) -> int:
    with path.open("rb") as handle:
        handle.seek(info.header_offset)
        header = handle.read(LOCAL_FILE_HEADER.size)
    fields = LOCAL_FILE_HEADER.unpack(header)
    if fields[0] != b"PK\x03\x04":
        raise RuntimeError(f"invalid ZIP local header in {path}: {info.filename}")
    return int(info.header_offset + LOCAL_FILE_HEADER.size + fields[-2] + fields[-1])


def _episode_lengths(episode: torch.Tensor) -> list[int]:
    episode = episode.view(-1)
    if episode.numel() == 0:
        return []
    changes = (episode[1:] != episode[:-1]).nonzero(as_tuple=False).flatten() + 1
    bounds = torch.cat(
        [torch.tensor([0]), changes.cpu(), torch.tensor([episode.numel()])]
    )
    return [int(bounds[i + 1] - bounds[i]) for i in range(bounds.numel() - 1)]


def _source_signature(data_file: Path, frame_dir: Path, shards: list[str]) -> dict:
    data_stat = data_file.stat()
    frame_stat = frame_dir.stat()
    return {
        "data_file": str(data_file.resolve()),
        "data_size": int(data_stat.st_size),
        "data_mtime_ns": int(data_stat.st_mtime_ns),
        "frame_dir": str(frame_dir.resolve()),
        "frame_dir_mtime_ns": int(frame_stat.st_mtime_ns),
        "num_shards": len(shards),
    }


def build_index(
    data_dirs: list[str],
    frame_dirs: list[str],
    output: str,
    task: str,
    *,
    force: bool = False,
) -> dict:
    if len(data_dirs) != len(frame_dirs):
        raise ValueError("--data_dirs and --frame_dirs must have equal lengths")
    output_path = Path(output).expanduser().resolve()
    sources = []
    source_inputs = []
    for data_dir, frame_dir in zip(data_dirs, frame_dirs):
        data_file = Path(data_dir).expanduser().resolve() / f"{task}.pt"
        frame_root = Path(frame_dir).expanduser().resolve()
        shards = resolve_frame_shard_paths(str(frame_root), task)
        if not data_file.is_file() or not shards:
            raise FileNotFoundError(
                f"missing metadata or frame shards: data={data_file}, frames={frame_root}"
            )
        sources.append(_source_signature(data_file, frame_root, shards))
        source_inputs.append((data_file, shards))

    if output_path.is_file() and not force:
        old = json.loads(output_path.read_text())
        if (
            old.get("format_version") == FORMAT_VERSION
            and old.get("packed_shape") == list(PACKED_SHAPE)
            and old.get("sources") == sources
        ):
            print(
                f"[ppo_mmap_index] current index has {len(old['entries']):,} shards: "
                f"{output_path}",
                flush=True,
            )
            return old

    entries: dict[str, dict] = {}
    bytes_per_frame = PACKED_SHAPE[0] * PACKED_SHAPE[1] * PACKED_SHAPE[2]
    total_shards = sum(len(shards) for _, shards in source_inputs)
    progress = tqdm(
        total=total_shards,
        desc="PPO frame mmap index",
        unit="shard",
        mininterval=2.0,
    )
    for data_file, shards in source_inputs:
        metadata = torch.load(
            data_file, map_location="cpu", weights_only=False, mmap=True
        )
        lengths = _episode_lengths(metadata["episode"])
        if len(lengths) != len(shards):
            raise RuntimeError(
                f"episode/shard count mismatch for {data_file}: "
                f"episodes={len(lengths)}, shards={len(shards)}"
            )
        for shard, num_frames in zip(shards, lengths):
            path = Path(shard).resolve()
            expected_bytes = int(num_frames) * bytes_per_frame
            with zipfile.ZipFile(path) as archive:
                candidates = [
                    info
                    for info in archive.infolist()
                    if "/data/" in info.filename and info.file_size == expected_bytes
                ]
            if len(candidates) != 1:
                raise RuntimeError(
                    f"expected one {expected_bytes}-byte PPO storage in {path}, "
                    f"found {len(candidates)}"
                )
            info = candidates[0]
            if info.compress_type != zipfile.ZIP_STORED:
                raise RuntimeError(f"PPO storage is compressed and cannot be mmaped: {path}")
            stat = path.stat()
            entries[str(path)] = {
                "offset": _storage_offset(path, info),
                "num_frames": int(num_frames),
                "storage_bytes": int(info.file_size),
                "file_size": int(stat.st_size),
                "file_mtime_ns": int(stat.st_mtime_ns),
            }
            progress.update(1)
    progress.close()

    payload = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint8",
        "packed_shape": list(PACKED_SHAPE),
        "task": task,
        "sources": sources,
        "entries": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, sort_keys=True) + "\n")
    os.replace(temporary, output_path)
    print(
        f"[ppo_mmap_index] wrote {len(entries):,} shards to {output_path}", flush=True
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dirs", nargs="+", required=True)
    parser.add_argument("--frame_dirs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", default="safer_roach_carla_semantic")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_index(args.data_dirs, args.frame_dirs, args.output, args.task, force=args.force)


if __name__ == "__main__":
    main()
