#!/usr/bin/env bash
# Closed-loop evaluation on CAT's MetaDrive benchmark (mixed_quality_md/eval_planner.py): the 100 test scenarios,
# each in logged traffic and then with CAT's opponent generated against that drive, CAT's test rules (the first
# vehicle contact ends the episode), seeds 0,1,2.
#
#   ARM=bc_prior                                    BC prior of the offline world model
#   ARM=mppi                                        the planner on the offline world model (no online adaptation)
#   ARM=mppi ONLINE_CKPT=<file>                     the planner after online adaptation (an online_loop snapshot)
#   ARM=td3 TD3_PREFIX=runs/md/td3_seed0/expert/expert          a TD3 checkpoint (check of this harness)
# The planner's risk penalty (mppi): RISK_WEIGHT (W, default 50) and RISK_EVENT_WEIGHTS, its weight per risk event
# (vehicle_contact,object_contact,out_of_road; default 1,1,1, the paper's; empty = the checkpoint's 1,0,0). Tagged
# into NAME as -ev111.
# WORKERS defaults to 1, CAT's evaluation exactly (~20-30 min per seed for the planner); evaluate every arm that is
# compared with the same WORKERS.
#
#   ARM=mppi ONLINE_CKPT=runs/md/online_W50-ev111/online_loop_cycle_1000.pt bash mixed_quality_md/scripts/eval_md.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

: "${ARM:?set ARM=bc_prior|mppi|td3}"
PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WORKER_GPUS="${WORKER_GPUS:-${CUDA_VISIBLE_DEVICES}}"
WORKERS="${WORKERS:-1}"            # 1 = CAT's evaluation exactly; more workers are faster, rates move ~0.03
SEEDS="${SEEDS:-0,1,2}"
WM_CKPT="${WM_CKPT:-${ROOT_DIR}/runs/md/wm/latest.pt}"   # train_wm_md.sh
ONLINE_CKPT="${ONLINE_CKPT:-}"
RISK_WEIGHT="${RISK_WEIGHT:-50}"
RISK_EVENT_WEIGHTS="${RISK_EVENT_WEIGHTS-1,1,1}"
EV_TAG=""
EV_ARGS=()
if [ -n "${RISK_EVENT_WEIGHTS}" ]; then
  EV_TAG="-ev${RISK_EVENT_WEIGHTS//,/}"
  EV_ARGS=(--risk_event_weights "${RISK_EVENT_WEIGHTS}")
fi

case "${ARM}" in
  bc_prior)
    NAME="${NAME:-bc_prior}"
    ARGS=(--controller bc_prior --wm_ckpt "${WM_CKPT}") ;;
  mppi)
    if [ -n "${ONLINE_CKPT}" ]; then
      TAG="$(basename "$(dirname "${ONLINE_CKPT}")")-$(basename "${ONLINE_CKPT}" .pt)"
      NAME="${NAME:-mppi-W${RISK_WEIGHT}${EV_TAG}-${TAG}}"
      ARGS=(--controller mppi --wm_ckpt "${WM_CKPT}" --risk_weight "${RISK_WEIGHT}" --online_ckpt "${ONLINE_CKPT}"
            "${EV_ARGS[@]}")
    else
      NAME="${NAME:-mppi-W${RISK_WEIGHT}${EV_TAG}-offline}"
      ARGS=(--controller mppi --wm_ckpt "${WM_CKPT}" --risk_weight "${RISK_WEIGHT}" "${EV_ARGS[@]}")
    fi ;;
  td3)
    TD3_PREFIX="${TD3_PREFIX:-${ROOT_DIR}/runs/md/td3_seed0/expert/expert}"
    NAME="${NAME:-td3-$(basename "${TD3_PREFIX}")}"
    ARGS=(--controller td3 --td3_prefix "${TD3_PREFIX}") ;;
  *) echo "ARM must be bc_prior, mppi or td3, got ${ARM}" >&2; exit 2 ;;
esac

"${PYTHON}" -u -m mixed_quality_md.eval_planner "${ARGS[@]}" \
  --seeds "${SEEDS}" \
  --workers "${WORKERS}" \
  --gpus "${WORKER_GPUS}" \
  --out_dir "${ROOT_DIR}/outputs/md_eval/${NAME}" \
  --wandb_run_name "md-eval-${NAME}" \
  "$@"
