"""Step 0: copy the metadata columns needed by the rules to the local cache, build the chunk table (aligned with the
metadata row order and the frame shards), read the per-chunk sidecar stats, detect continued chunks, record
fingerprints, and (for roach_lb) fit the expert-advice LUT on the full dataset.

  python -m coc_labels.prepare_meta --ds my_dataset --frame-index runs/frame_indexes/expert+intermediate+my_dataset.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import paths
from .io_utils import atomic_write_json, sha256_bytes, sha256_file
from .rules import ExpertLUT

STAT_KEYS = ("collisions_vehicle", "collisions_pedestrian", "collisions_layout", "collisions_others", "vehicle_blocked")


class Throttle:
    """Keeps the average read rate from the dataset drive under max_mbps (sleeps after each read)."""

    def __init__(self, max_mbps):
        self.rate, self.t0, self.n = max_mbps * 1e6, time.time(), 0

    def consumed(self, nbytes):
        self.n += nbytes
        wait_s = self.t0 + self.n / self.rate - time.time()
        if wait_s > 0:
            time.sleep(wait_s)


def _save_npy(path, arr):
    tmp = f"{path}.tmp{os.getpid()}.npy"
    np.save(tmp, np.ascontiguousarray(arr))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", required=True, help="the dataset, a folder under --data-root")
    ap.add_argument("--data-root", default=paths.DATA_ROOT)
    ap.add_argument("--frame-index", default=paths.FRAME_INDEX)
    ap.add_argument("--cache", default=paths.CACHE_ROOT)
    ap.add_argument("--limit-chunks", type=int, default=0, help="pilot only: keep the first N chunks")
    ap.add_argument("--max-mbps", type=float, default=60.0, help="average read rate cap on the dataset drive (MB/s)")
    args = ap.parse_args()
    t0 = time.time()
    ds = args.ds
    out = paths.meta_dir(args.cache, ds)
    os.makedirs(out, exist_ok=True)

    meta_file = paths.metadata_path(args.data_root, ds)
    print(f"[meta] loading {meta_file}")
    td = torch.load(meta_file, map_location="cpu", weights_only=False, mmap=True)
    ep_full = td["episode"].numpy()
    if not np.all(np.diff(ep_full) >= 0):
        raise SystemExit("metadata episode ids are not sorted; row alignment assumption broken")
    counts_full = np.bincount(ep_full)
    man = json.load(open(paths.manifest_path(args.data_root, ds)))
    keys_full = list(man["entry_index"].keys())
    if len(keys_full) != len(counts_full):
        raise SystemExit(f"manifest has {len(keys_full)} entries but metadata has {len(counts_full)} episodes")
    n_chunks = len(keys_full) if args.limit_chunks <= 0 else min(args.limit_chunks, len(keys_full))
    starts_full = np.r_[0, np.cumsum(counts_full)[:-1]]
    n_rows = int(starts_full[n_chunks - 1] + counts_full[n_chunks - 1])
    keys, counts, starts = keys_full[:n_chunks], counts_full[:n_chunks], starts_full[:n_chunks]

    # ---- metadata columns (sequential reads of the 2 GB file, then local .npy)
    cols = {
        "speed_xy": lambda: td["ppo_state"][:n_rows, 4:6],
        "state_vec_2_5": lambda: td["state_vec"][:n_rows][:, [2, 5]],
        "teacher_action": lambda: td["teacher_action"][:n_rows],
        "teacher_action_valid": lambda: td["teacher_action_valid"][:n_rows],
        "action": lambda: td["action"][:n_rows],
        "perturbed_action_flag": lambda: td["perturbed_action_flag"][:n_rows],
        "done": lambda: td["done"][:n_rows],
        "safety_events": lambda: td["safety_events"][:n_rows],
        "reward_factors": lambda: td["reward_factors"][:n_rows],
        "reward_factor_valid": lambda: td["reward_factor_valid"][:n_rows],
    }
    assert tuple(cols) == paths.META_COLUMNS
    throttle = Throttle(args.max_mbps)
    for name, get in cols.items():
        arr = get().numpy()
        throttle.consumed(arr.nbytes)
        _save_npy(os.path.join(out, f"{name}.npy"), arr)
        print(f"[meta] {name} {arr.dtype} {arr.shape}  ({time.time() - t0:.0f}s)")
    _save_npy(os.path.join(out, "episode.npy"), ep_full[:n_rows])

    # ---- frame shards
    index = json.load(open(args.frame_index))["entries"]
    frames = {p.rsplit("_shard_", 1)[1][:-3]: (p, e) for p, e in index.items() if f"/{ds}/frames/" in p}
    done = np.load(os.path.join(out, "done.npy"), mmap_mode="r")

    first_rows = td["ppo_state"][torch.as_tensor(starts, dtype=torch.long)].numpy()
    last_rows = td["ppo_state"][torch.as_tensor(starts + counts - 1, dtype=torch.long)].numpy()

    chunks, problems = [], []
    for i, key in enumerate(keys):
        a, T = int(starts[i]), int(counts[i])
        dn = np.flatnonzero(done[a:a + T])
        rec = dict(index=i, key=key, start=a, count=T, t_done=int(dn[-1]) if len(dn) else None,
                   transition_count=int(man["entry_index"][key].get("transition_count", T - 1)))
        if rec["transition_count"] != T - 1:      # the extra row is the terminal observation, never a transition
            problems.append(f"{key}: transition_count {rec['transition_count']} with {T} rows (expected rows - 1)")
        if key in frames:
            p, e = frames[key]
            rec.update(frame_path=p, offset=int(e["offset"]), num_frames=int(e["num_frames"]),
                       storage_bytes=int(e["storage_bytes"]), file_size=int(e["file_size"]), file_mtime_ns=int(e["file_mtime_ns"]))
            if rec["num_frames"] != T:
                problems.append(f"{key}: {rec['num_frames']} frames vs {T} metadata rows")
        else:
            rec["frame_path"] = None
            problems.append(f"{key}: no frame shard in index")
        chunks.append(rec)
    if chunks and all(c["frame_path"] is None for c in chunks):
        # Without shard paths build_features has nothing to read and build_labels silently publishes an
        # all-unlabelled table (this happened for roach_lb_targeted_a/b with the two-set default index).
        raise SystemExit(
            f"{args.frame_index} holds no frame shards for {ds}; build an index that covers this dataset "
            "(safer/build_ppo_frame_mmap_index.py) and pass it with --frame-index"
        )

    # ---- continued chunks: the previous episode of the same suite ended without `done` (a storage flush), this chunk
    # resumes it, and its first row repeats that chunk's terminal observation. The manifest orders keys as strings, so
    # the predecessor is found by episode number, not by list position (s000_e9999 is listed after s000_e10000).
    kidx = {r["key"]: n for n, r in enumerate(chunks)}

    def predecessor(key):
        try:
            suite, num = key.rsplit("_e", 1)
            return kidx.get(f"{suite}_e{int(num) - 1:04d}")
        except ValueError:
            return None
    for i, rec in enumerate(chunks):
        j = predecessor(rec["key"])
        rec["continued"] = bool(j is not None and chunks[j]["t_done"] is None
                                and np.array_equal(first_rows[i], last_rows[j]))
    print(f"[meta] chunks {len(chunks)}  continued {sum(c['continued'] for c in chunks)}  problems {len(problems)}")

    # ---- sidecar stats (one small file per chunk)
    stats = {}
    for i, key in enumerate(keys):
        p = paths.sidecar_path(args.data_root, ds, key)
        st = {}
        if os.path.exists(p):
            throttle.consumed(os.path.getsize(p))
            raw = torch.load(p, map_location="cpu", weights_only=False).get("episode_stat", {}) or {}
            for k in STAT_KEYS:
                try:
                    st[k] = float(raw.get(k, 0.0))
                except (TypeError, ValueError):
                    st[k] = 0.0
        else:
            problems.append(f"{key}: missing sidecar")
        stats[key] = st
        if (i + 1) % 5000 == 0:
            print(f"[meta] sidecars {i + 1}/{len(keys)}  ({time.time() - t0:.0f}s)")

    st = os.stat(meta_file)
    fingerprints = dict(
        dataset=ds, data_root=args.data_root, metadata_file=meta_file, metadata_size=st.st_size, metadata_mtime_ns=st.st_mtime_ns,
        metadata_rows=int(len(ep_full)), episode_sha256=sha256_bytes(np.ascontiguousarray(ep_full).tobytes()),
        n_chunks=len(keys_full), manifest_sha256=sha256_file(paths.manifest_path(args.data_root, ds)),
        manifest_entry_order_sha256=sha256_bytes("\n".join(keys_full).encode()),
        frame_index=args.frame_index, frame_index_sha256=sha256_file(args.frame_index),
        limit_chunks=args.limit_chunks, prepared_rows=n_rows, prepared_chunks=n_chunks)
    atomic_write_json(os.path.join(out, "chunks.json"), chunks, indent=None)
    atomic_write_json(os.path.join(out, "stats.json"), stats, indent=None)
    atomic_write_json(os.path.join(out, "fingerprints.json"), fingerprints)
    atomic_write_json(os.path.join(out, "problems.json"), problems)

    if ds == "roach_lb":
        speed = np.load(os.path.join(out, "speed_xy.npy"), mmap_mode="r")
        tea = np.load(os.path.join(out, "teacher_action.npy"), mmap_mode="r")
        def clips():
            for c in chunks:
                sxy = np.asarray(speed[c["start"]:c["start"] + c["count"]])
                yield np.hypot(sxy[:, 0], sxy[:, 1]), np.asarray(tea[c["start"]:c["start"] + c["count"], 0])
        lut = ExpertLUT.fit(clips())
        atomic_write_json(paths.lut_path(args.cache), dict(lut.to_json(), fitted_on=ds, prepared_chunks=n_chunks))
        print(f"[meta] expert LUT fitted on {lut.n_samples} samples -> {paths.lut_path(args.cache)}")
        print(np.round(lut.lut, 2))
    if problems:
        print(f"[meta] {len(problems)} problems (see problems.json), first: {problems[:5]}")
    print(f"[meta] done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
