#!/usr/bin/env bash
# TD3 with CAT's closed-loop adversarial training on CAT's MetaDrive benchmark: the expert and the intermediate
# policies for SAFER's MetaDrive data (CAT's `cat_RLtrain.py --mode cat --seed 0`, plus per-evaluation
# checkpoints and W&B logging; see mixed_quality_md/train_td3.py). Run it in the MetaDrive environment
# (mixed_quality_md/cat_setup/README.md).
#
#   bash mixed_quality_md/scripts/train_td3_cat.sh                 # ~8-10 h, ~4-5 GB RAM, GPU 0 (DenseTNT + TD3)
#
# Environment variables: SEED (default 0), GPU (default 0), OUT_DIR (default runs/md/td3_seed${SEED}). Extra
# arguments are passed to the trainer.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SEED="${SEED:-0}"
OUT_DIR="${OUT_DIR:-runs/md/td3_seed${SEED}}"
mkdir -p "$OUT_DIR"

CUDA_VISIBLE_DEVICES="${GPU:-0}" python -u -m mixed_quality_md.train_td3 \
  --mode cat --seed "$SEED" --out_dir "$OUT_DIR" "$@" 2>&1 | tee -a "$OUT_DIR/train.log"
