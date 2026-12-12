"""Stage A: per-frame BEV features for every frame of a dataset, cached per chunk on the local disk.

One process reads the frame shards sequentially (rate-limited), worker processes unpack
and compute features. Resumable: finished chunks are skipped. Needs `prepare_meta` first.

  python -m coc_labels.build_features --ds my_dataset --max-mbps 60 --workers 26
"""
import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from . import paths
from .bev import FRAME_BYTES, ShardReader, unpack
from .features import FEATURE_VERSION, concat_packs, pack_raws, raw_frame_features
from .io_utils import atomic_write_json


def _init_worker():
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _process_block(key, start, packed):
    m = unpack(packed)
    raws = [raw_frame_features(m[i]) for i in range(len(m))]
    return key, start, pack_raws(raws, list(range(start, start + len(raws))))


def _write_chunk(path, blocks, n_frames):
    arr = concat_packs([blocks[s] for s in sorted(blocks)])
    if len(arr["has_route"]) != n_frames:
        raise RuntimeError(f"{path}: {len(arr['has_route'])} frames assembled, expected {n_frames}")
    arr["n_frames"] = np.asarray(n_frames)
    arr["feature_version"] = np.asarray(FEATURE_VERSION)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        np.savez(f, **arr)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", required=True, help="the dataset, a folder under DATA_ROOT (prepared by prepare_meta)")
    ap.add_argument("--cache", default=paths.CACHE_ROOT)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--max-mbps", type=float, default=60.0, help="read rate cap on the frame shards (MB/s)")
    ap.add_argument("--block", type=int, default=64, help="frames per worker task")
    ap.add_argument("--limit-chunks", type=int, default=0, help="pilot: process at most N unfinished chunks")
    ap.add_argument("--chunks", nargs="*", default=None, help="only these chunk keys")
    ap.add_argument("--log-every", type=float, default=60.0, help="seconds between progress lines")
    args = ap.parse_args()

    chunks = json.load(open(os.path.join(paths.meta_dir(args.cache, args.ds), "chunks.json")))
    out_dir = paths.features_dir(args.cache, args.ds, FEATURE_VERSION)
    os.makedirs(out_dir, exist_ok=True)
    todo = [c for c in chunks if c.get("frame_path") and not os.path.exists(os.path.join(out_dir, f"{c['key']}.npz"))]
    if args.chunks:
        want = set(args.chunks)
        todo = [c for c in todo if c["key"] in want]
    if args.limit_chunks > 0:
        todo = todo[:args.limit_chunks]
    total_frames = sum(min(c["num_frames"], c["count"]) for c in todo)
    print(f"[features] {args.ds}: {len(todo)} chunks / {total_frames} frames to do "
          f"({total_frames * FRAME_BYTES / 1e9:.1f} GB at <= {args.max_mbps:.0f} MB/s -> "
          f">= {total_frames * FRAME_BYTES / 1e6 / args.max_mbps / 3600:.1f} h of reading) -> {out_dir}")
    if not todo:
        return

    rate = args.max_mbps * 1e6
    t0 = time.time()
    last_log = t0
    n_read_bytes = n_done_frames = n_done_chunks = 0
    partial, expected, sizes = {}, {}, {}
    pending = {}
    max_inflight = 2 * args.workers

    def drain(block_until_one):
        nonlocal n_done_frames, n_done_chunks
        if not pending:
            return
        done, _ = wait(list(pending), timeout=None if block_until_one else 0, return_when=FIRST_COMPLETED)
        for fut in done:
            key = pending.pop(fut)
            _, start, arr = fut.result()
            partial[key][start] = arr
            n_done_frames += len(arr["has_route"])
            if len(partial[key]) == expected[key]:
                _write_chunk(os.path.join(out_dir, f"{key}.npz"), partial.pop(key), sizes[key])
                n_done_chunks += 1

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for c in todo:
            key, n = c["key"], min(c["num_frames"], c["count"])
            starts = list(range(0, n, args.block))
            partial[key], expected[key], sizes[key] = {}, len(starts), n
            rd = ShardReader(c["frame_path"], c["offset"], c["num_frames"])
            try:
                for s in starts:
                    cnt = min(args.block, n - s)
                    while len(pending) >= max_inflight:
                        drain(True)
                    wait_s = t0 + (n_read_bytes + cnt * FRAME_BYTES) / rate - time.time()
                    if wait_s > 0:
                        time.sleep(wait_s)
                    packed = rd.read(s, cnt)
                    n_read_bytes += cnt * FRAME_BYTES
                    pending[ex.submit(_process_block, key, s, packed)] = key
                    now = time.time()
                    if now - last_log >= args.log_every:
                        el = now - t0
                        fps = n_done_frames / max(el, 1e-6)
                        eta = (total_frames - n_done_frames) / max(fps, 1e-6)
                        print(f"[features] {el / 3600:.2f} h  chunks {n_done_chunks}/{len(todo)}  frames {n_done_frames}/{total_frames}  "
                              f"read {n_read_bytes / 1e6 / el:.0f} MB/s  {fps:.0f} frames/s  ETA {eta / 3600:.1f} h", flush=True)
                        last_log = now
            finally:
                rd.drop_page_cache()
                rd.close()
        while pending:
            drain(True)

    el = time.time() - t0
    summary = dict(dataset=args.ds, feature_version=FEATURE_VERSION, chunks=n_done_chunks, frames=n_done_frames,
                   seconds=round(el, 1), mean_read_mbps=round(n_read_bytes / 1e6 / max(el, 1e-6), 1),
                   frames_per_second=round(n_done_frames / max(el, 1e-6), 1), workers=args.workers, max_mbps=args.max_mbps,
                   finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_write_json(os.path.join(out_dir, f"run_{int(t0)}.json"), summary)
    print(f"[features] done: {summary}")


if __name__ == "__main__":
    main()
