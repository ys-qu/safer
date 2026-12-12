#!/usr/bin/env bash
# Mixed-quality data on CAT's MetaDrive benchmark (mixed_quality_md/collect.py).
# Every training scenario, 8 passes (4 logged / 4 adversarial pairs), per scenario:
#   bank              8 intermediate TD3 policies with SAFER's noise, in triplets: logged, adversarial, and the
#   expert_vs_attack  expert (no noise) facing the same opponent                         -> 64 + 32 episodes
#   expert            the expert without noise, logged / adversarial against its own drive  -> 8 episodes
#   targeted          the expert with noise and hazard-brake events, logged / adversarial   -> 8 episodes
# = 112 episodes per scenario, 44,800 in total, ~4 M transitions (91 steps per episode in a 20-scenario test);
# every state labelled by the expert.
# Rerunning the same command resumes.
#
#   bash mixed_quality_md/scripts/collect_cat_mixed.sh
#
# Memory: each worker starts at ~2 GB and grows by ~14.5 MB per distinct scenario it holds (MetaDrive's map cache
# plus the adversary's per-scenario storage). With 16 workers (25 scenarios each): ~2.4 GB per worker, ~38 GB in
# total, and ~1.1 GB of GPU memory per worker (DenseTNT), ~9 GB per GPU with GPUS=0,1.
# Environment variables: WORKERS (default 16), GPUS (default 0,1), TD3_DIR (default runs/md/td3_seed0), OUT_DIR
# (default data/metadrive/cat_mixed). Extra arguments are passed to the collector.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

TD3_DIR="${TD3_DIR:-runs/md/td3_seed0}"
OUT_DIR="${OUT_DIR:-data/metadrive/cat_mixed}"
mkdir -p "$OUT_DIR"

python -u -m mixed_quality_md.collect --td3_dir "$TD3_DIR" --out_dir "$OUT_DIR" \
  --workers "${WORKERS:-16}" --gpus "${GPUS:-0,1}" "$@" 2>&1 | tee -a "$OUT_DIR/collect.log"
