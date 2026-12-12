#!/usr/bin/env bash
# SAFER's online adaptation on CAT's MetaDrive benchmark (mixed_quality_md/online_loop.py).
#
# The settings of the CARLA online stage (planner.CARLA_ONLINE_SETTINGS: MPPI K 128 x 2 iterations, bursts of 256
# transitions, update-to-data 0.125, batch 16 = 8 offline + 8 online, EMA scorer and risk-head targets, frozen value
# and BC prior, a snapshot every 100 cycles), gamma 0.99, 4 MetaDrive workers on the training scenarios 0-399 under
# CAT's training rules, logged / adversarial episode pairs. The paper's values are the defaults:
#   RISK_WEIGHT         50      W in the planner's score
#   TOTAL_CYCLES        1000    cycles of 1000 transitions
#   RISK_EVENT_WEIGHTS  1,1,1   the penalty's weight per risk event (vehicle_contact,object_contact,out_of_road);
#                               evaluate the snapshots with the same weights (eval_md.sh)
#   RISK_MONO_WEIGHT    0       the risk head's braking-monotonicity hinge online: off on MetaDrive, where CAT's
#                               log-replay traffic does not react to the ego, so braking can cause a rear-end contact
#
#   bash mixed_quality_md/scripts/online_md.sh
# Rerunning the same command resumes from <OUT_DIR>/online_loop_latest.pt.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

RISK_WEIGHT="${RISK_WEIGHT:-50}"
TOTAL_CYCLES="${TOTAL_CYCLES:-1000}"
PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
WORKER_GPUS="${WORKER_GPUS:-${CUDA_VISIBLE_DEVICES}}"        # physical GPUs for the workers' DenseTNT
WORKERS="${WORKERS:-4}"
WM_CKPT="${WM_CKPT:-${ROOT_DIR}/runs/md/wm/latest.pt}"   # train_wm_md.sh
RISK_EVENT_WEIGHTS="${RISK_EVENT_WEIGHTS-1,1,1}"   # empty: the checkpoint's 1,0,0
RISK_MONO_WEIGHT="${RISK_MONO_WEIGHT:-0}"
EV_TAG=""
EV_ARGS=()
if [ -n "${RISK_EVENT_WEIGHTS}" ]; then
  EV_TAG="-ev${RISK_EVENT_WEIGHTS//,/}"
  EV_ARGS=(--risk_event_weights "${RISK_EVENT_WEIGHTS}")
fi
COLLECTION="${COLLECTION:-${ROOT_DIR}/data/metadrive/cat_mixed}"
MONO_TAG=""
if [ "${RISK_MONO_WEIGHT}" != "0" ]; then
  MONO_TAG="-mono${RISK_MONO_WEIGHT}"
fi
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/runs/md/online_W${RISK_WEIGHT}${EV_TAG}${MONO_TAG}}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-md-online-W${RISK_WEIGHT}${EV_TAG}${MONO_TAG}}"

"${PYTHON}" -u -m mixed_quality_md.online_loop \
  --wm_ckpt "${WM_CKPT}" \
  --md_collection_dir "${COLLECTION}" \
  --out_dir "${OUT_DIR}" \
  --risk_weight "${RISK_WEIGHT}" "${EV_ARGS[@]}" --risk_online_mono_weight "${RISK_MONO_WEIGHT}" \
  --total_cycles "${TOTAL_CYCLES}" \
  --workers "${WORKERS}" \
  --gpus "${WORKER_GPUS}" \
  --wandb_run_name "${WANDB_RUN_NAME}" \
  "$@"
