#!/usr/bin/env bash
# One closed-loop evaluation run: safer/eval_carla.py with config/eval_carla.yaml. The arguments are Hydra overrides.
# The CARLA client crashes now and then; the run is then started again and continues from its progress file
# (finished routes are skipped and the W&B run is resumed), at most MAX_RESTARTS times.
#
#   bash scripts/eval_carla.sh safer.chunk_world_ckpt=runs/safer/stage2/latest.pt eval.mppi.risk_weight=50
#
# scripts/run_eval.sh runs the paper's arms and seeds with this script.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${ROOT_DIR}"
export HYDRA_FULL_ERROR=1
MAX_RESTARTS="${MAX_RESTARTS:-50}"

for attempt in $(seq 0 "${MAX_RESTARTS}"); do
  python -u safer/eval_carla.py resume=true "$@" && exit 0
  echo "evaluation stopped with exit code $? (start $((attempt + 1))); starting it again" >&2
  sleep 2
done
echo "evaluation did not finish after ${MAX_RESTARTS} restarts" >&2
exit 1
