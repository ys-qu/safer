"""Stage B: CoC labels for every metadata row from the Stage A cache, then publish next to the dataset.

Output: <data_root>/<ds>/coc_labels/<version>/{labels.pt, texts.jsonl, vocab.json, chunks.json, manifest.json}
labels.pt is a dict of tensors with one entry per metadata row, in metadata row order.

  python -m coc_labels.build_labels --ds my_dataset --workers 28            # build + publish next to the dataset
  python -m coc_labels.build_labels --ds my_dataset --limit-chunks 20 --no-publish   # pilot

The rules use a table of the expert's driving (rules.ExpertLUT). prepare_meta fits it on roach_lb, the expert's data
of lb_ppo_expert_features.yaml; without that, it is taken from the published labels (the manifest of
<data_root>/expert/coc_labels/rule_coc_v11/ holds it).
"""
import argparse
import json
import os
import shutil
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import torch

from . import paths, rules, schema
from .features import FEATURE_VERSION, FeatureStore
from .io_utils import atomic_write_json, code_hashes, git_info

G = {}


def _init_worker(cache, ds, lut_file):
    md = paths.meta_dir(cache, ds)
    G["meta"] = {n: np.load(os.path.join(md, f"{n}.npy"), mmap_mode="r") for n in paths.META_COLUMNS}
    G["chunks"] = json.load(open(os.path.join(md, "chunks.json")))
    G["stats"] = json.load(open(os.path.join(md, "stats.json")))
    G["lut"] = rules.ExpertLUT.from_json(lut_file)
    G["feat_dir"] = paths.features_dir(cache, ds, FEATURE_VERSION)


def _label_chunk(ci):
    ch = G["chunks"][ci]
    key, a, T = ch["key"], ch["start"], ch["count"]
    out = schema.empty_rows(T)
    out["episode"][:] = ci
    out["t"][:] = np.arange(T)
    out["chunk_continued"][:] = bool(ch["continued"])
    if ch["continued"] and T:
        out["duplicate_row"][0] = True
    fpath = os.path.join(G["feat_dir"], f"{key}.npz")
    if not os.path.exists(fpath):
        return ci, out, [], "missing_features", []
    with np.load(fpath) as z:
        arrays = {k: z[k] for k in z.files}
    if int(arrays["n_frames"]) != T:
        return ci, out, [], f"frame_count_mismatch {int(arrays['n_frames'])} != {T}", []
    store = FeatureStore(arrays)
    meta = {n: np.asarray(G["meta"][n][a:a + T]) for n in paths.META_COLUMNS}
    c = rules.clip_arrays(meta, G["stats"].get(key, {}))
    # the last row of every chunk is the terminal observation (action 0, teacher invalid), never a usable transition
    T_eff = min(c["t_done"] + 1 if c["t_done"] is not None else T, T - 1)
    lut = G["lut"]
    texts, text_ids, errors = [], {}, []
    for t in range(T):
        try:
            k = rules.kin(c, t)
            v = k["v"]
            fs = [store.view(max(0, t - 20), v), store.view(max(0, t - 10), v), store.view(t, v)]
            rec = rules.make_label(fs, k, lut)
            ft = fs[-1]
            out["label_type"][t] = schema.code(schema.LABEL_TYPES, rec["label_type"])
            out["subtype"][t] = schema.code(schema.SUBTYPES, rec["subtype"])
            out["decision"][t] = schema.code(schema.DECISIONS, rec["decision"])
            out["advice"][t] = schema.code(schema.ADVICE, rec["advice"])
            out["risk"][t] = schema.code(schema.RISKS, rec["risk"])
            out["position"][t] = schema.code(schema.POSITIONS, rec["position"])
            for j, name in enumerate(rec["listed"][:schema.MAX_CAUSES]):
                out["causes"][t, j] = schema.code(schema.CAUSES, name)
            mask = 0
            for name in rec["causes"]:
                mask |= 1 << schema.code(schema.CAUSES, name)
            out["cause_mask"][t] = mask
            out["geo"][t] = schema.code(schema.GEOS, ft["geo"])
            out["geo_dir"][t], out["geo_then"][t] = ft["geo_dir"], ft["geo_then"]
            out["pedestrian"][t] = 0 if ft["ped"] is None else (2 if ft["ped_crossing"] else 1)
            out["tl_on_route"][t], out["on_route"][t], out["off_road"][t] = ft["tl_on_route"], ft["on_route"], ft["off_road"]
            out["leaving_intersection"][t] = rec["leaving_intersection"]
            for field, name in (("red_m", "red"), ("yellow_m", "yellow"), ("green_m", "green"), ("lead_m", "lead"),
                                ("lead_direct_m", "lead_direct"), ("crossing_vehicle_m", "xveh"), ("pedestrian_m", "ped")):
                if ft[name] is not None:
                    out[field][t] = ft[name]
            out["speed"][t], out["speed_2s"][t], out["desired_speed"][t] = k["v"], k["v2"], k["desired"]
            out["exec_dev"][t], out["steer_dev"][t] = k["exec_dev"], k["steer_dev_hist"]
            tid = text_ids.get(rec["text"])
            if tid is None:
                tid = text_ids[rec["text"]] = len(texts)
                texts.append(rec["text"])
            out["text_id"][t] = tid
            out["labeled"][t] = True
            out["valid"][t] = t < T_eff
            out["history_complete"][t] = t >= 20
            out["future_complete"][t] = t + 20 <= T_eff - 1
        except Exception as e:                           # keep going; the row stays unlabeled and is reported
            if len(errors) < 5:
                errors.append(f"{key} t{t}: {type(e).__name__}: {e}")
    return ci, out, texts, None, errors


def _distributions(labels, valid):
    def names(field, table):
        cnt = Counter(labels[field][valid].tolist())
        return {(table[i] if i >= 0 else "<none>"): int(n) for i, n in cnt.most_common()}
    d = {f: names(f, schema.VOCAB[f]) for f in ("label_type", "decision", "advice", "risk", "position", "geo", "pedestrian")}
    lt, st = labels["label_type"][valid], labels["subtype"][valid]
    d["subtype_by_label_type"] = {schema.LABEL_TYPES[i]: {(schema.SUBTYPES[s] or "<none>"): int(n)
                                  for s, n in Counter(st[lt == i].tolist()).most_common()} for i in range(len(schema.LABEL_TYPES))}
    cm = labels["cause_mask"][valid]
    d["cause_identified"] = {name: int(((cm >> i) & 1).sum()) for i, name in enumerate(schema.CAUSES)}
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds", required=True, help="the dataset, a folder under --data-root (prepared by prepare_meta)")
    ap.add_argument("--cache", default=paths.CACHE_ROOT)
    ap.add_argument("--data-root", default=paths.DATA_ROOT)
    ap.add_argument("--version", default=paths.VERSION)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--limit-chunks", type=int, default=0, help="pilot: label only the first N chunks (implies --no-publish)")
    ap.add_argument("--no-publish", action="store_true", help="keep the result in the local stage directory only")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing published version (the old one is renamed, not deleted)")
    args = ap.parse_args()
    t0 = time.time()

    md = paths.meta_dir(args.cache, args.ds)
    chunks = json.load(open(os.path.join(md, "chunks.json")))
    fingerprints = json.load(open(os.path.join(md, "fingerprints.json")))
    lut_file = paths.lut_path(args.cache)
    if not os.path.exists(lut_file):
        published = os.path.join(paths.label_dir(args.data_root, paths.EXPERT_DATASET), "manifest.json")
        if not os.path.exists(published):
            raise SystemExit(f"missing {lut_file}, the table of the expert's driving: it comes with the published labels "
                             f"({published}), or `python -m coc_labels.prepare_meta --ds roach_lb` fits it")
        atomic_write_json(lut_file, json.load(open(published))["expert_lut"])
        print(f"[labels] table of the expert's driving from {published} -> {lut_file}")
    sel = list(range(len(chunks))) if args.limit_chunks <= 0 else list(range(min(args.limit_chunks, len(chunks))))
    publish = not args.no_publish and args.limit_chunks <= 0
    if publish and fingerprints.get("limit_chunks", 0):
        raise SystemExit("prepare_meta was run with --limit-chunks; re-run it on the full dataset before publishing")
    n_rows = int(chunks[sel[-1]]["start"] + chunks[sel[-1]]["count"])
    labels = schema.empty_rows(n_rows)
    all_texts, text_index = [], {}
    problems, errors = {}, []

    print(f"[labels] {args.ds}: {len(sel)} chunks, {n_rows} rows, {args.workers} workers")
    with Pool(args.workers, initializer=_init_worker, initargs=(args.cache, args.ds, lut_file)) as pool:
        done_rows = 0
        cs = max(1, len(sel) // (args.workers * 64))
        for n, (ci, out, texts, problem, errs) in enumerate(pool.imap_unordered(_label_chunk, sel, chunksize=cs)):
            ch = chunks[ci]
            a, T = ch["start"], ch["count"]
            if texts:
                remap = np.empty(len(texts), np.int32)
                for j, s in enumerate(texts):
                    g = text_index.get(s)
                    if g is None:
                        g = text_index[s] = len(all_texts)
                        all_texts.append(s)
                    remap[j] = g
                tid = out["text_id"]
                out["text_id"] = np.where(tid >= 0, remap[np.clip(tid, 0, None)], -1).astype(np.int32)
            for k_, v_ in out.items():
                labels[k_][a:a + T] = v_
            if problem:
                problems[ch["key"]] = problem
            errors.extend(errs)
            done_rows += T
            if (n + 1) % max(1, len(sel) // 20) == 0:
                print(f"[labels] {n + 1}/{len(sel)} chunks  {done_rows}/{n_rows} rows  texts {len(all_texts)}  "
                      f"({time.time() - t0:.0f}s)", flush=True)

    valid = labels["valid"]
    counts = {k: int(labels[k].sum()) for k in ("labeled", "valid", "history_complete", "future_complete", "chunk_continued", "duplicate_row")}
    print(f"[labels] rows {n_rows}  {counts}  unique texts {len(all_texts)}  chunk problems {len(problems)}  row errors {len(errors)}")

    stage = paths.stage_dir(args.cache, args.ds, args.version)
    tmp_stage = f"{stage}.tmp{os.getpid()}"
    shutil.rmtree(tmp_stage, ignore_errors=True)
    os.makedirs(tmp_stage)
    torch.save({k: torch.from_numpy(v) for k, v in labels.items()}, os.path.join(tmp_stage, "labels.pt"))
    with open(os.path.join(tmp_stage, "texts.jsonl"), "w") as f:
        for i, s in enumerate(all_texts):
            f.write(json.dumps({"text_id": i, "text": s}) + "\n")
    atomic_write_json(os.path.join(tmp_stage, "vocab.json"), dict(schema.VOCAB, fields=schema.FIELD_DOC))
    atomic_write_json(os.path.join(tmp_stage, "chunks.json"),
                      [dict(index=c["index"], key=c["key"], start=c["start"], count=c["count"], t_done=c["t_done"],
                            transition_count=c.get("transition_count", c["count"] - 1), continued=c["continued"])
                       for c in chunks[:len(sel)]], indent=None)
    manifest = dict(
        version=args.version, dataset=args.ds, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        rows=n_rows, chunks=len(sel), complete=len(sel) == len(chunks), feature_version=FEATURE_VERSION,
        code=dict(git=git_info(), sha256=code_hashes()), constants=rules.CONSTANTS,
        expert_lut=json.load(open(lut_file)), source=fingerprints, counts=counts, unique_texts=len(all_texts),
        chunk_problems=problems, row_errors=errors[:50], distributions=_distributions(labels, valid),
        build_seconds=round(time.time() - t0, 1))
    atomic_write_json(os.path.join(tmp_stage, "manifest.json"), manifest)
    shutil.rmtree(stage, ignore_errors=True)
    os.replace(tmp_stage, stage)
    print(f"[labels] staged -> {stage}")

    if publish:
        dst = paths.label_dir(args.data_root, args.ds, args.version)
        if os.path.exists(dst):
            if not args.overwrite:
                raise SystemExit(f"{dst} exists; pass --overwrite to replace it (the old copy is renamed)")
            os.replace(dst, f"{dst}.replaced_{int(time.time())}")
        tmp_dst = f"{dst}.tmp{os.getpid()}"
        shutil.copytree(stage, tmp_dst)
        os.replace(tmp_dst, dst)
        print(f"[labels] published -> {dst}")
    print(f"[labels] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
