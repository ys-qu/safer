#!/usr/bin/env bash
# Paths and dataset lists shared by the launchers in scripts/ (sourced, not run). Export a variable to override its
# default, e.g.
#   DATA_ROOT=/data/safer_carla ROACH_PPO_CKPT=/data/roach/ckpt_11833344.pth bash scripts/train_offline.sh
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The CARLA corpus, one folder per dataset: <DATA_ROOT>/<dataset>/{data,frames,tasks.json,coc_labels}
export DATA_ROOT="${DATA_ROOT:-${ROOT_DIR}/data/carla}"
# Roach's PPO expert (github.com/zhejz/carla-roach; not redistributed here). Stage 1 initialises SAFER's observation
# encoder from it; the data collector and the `expert` evaluation arm run it.
export ROACH_PPO_CKPT="${ROACH_PPO_CKPT:-${ROOT_DIR}/pretrained/roach/ckpt/ckpt_11833344.pth}"
# CARLA 0.9.15 (online stage, evaluation, data collection)
export CARLA_SH="${CARLA_SH:-${HOME}/CARLA_0.9.15/CarlaUE4.sh}"
# One trained system: <RUN_DIR>/stage1, <RUN_DIR>/stage2, <RUN_DIR>/online
RUN_DIR="${RUN_DIR:-${ROOT_DIR}/runs/safer}"
WANDB_PROJECT="${WANDB_PROJECT:-safer}"

# The datasets to train on, folders under DATA_ROOT. The default is the published data
# (huggingface.co/datasets/ys-qu/safer_dataset), the corpus of the paper's final system: 28.5 M transitions in two
# parts. Data collected with mixed_quality_roach/ is added by naming its folders here.
DATASETS="${DATASETS:-expert intermediate}"

# DATA_DIRS / FRAME_DIRS / TASKS_JSON / FRAME_INDEX of the selected datasets. The frame index (byte offsets of the
# packed bird's-eye-view frames) belongs to one dataset list, so its file name carries the list.
corpus_paths() {
  local name
  read -r -a DATASET_NAMES <<< "${DATASETS}"
  if [ "${#DATASET_NAMES[@]}" -eq 0 ]; then
    echo "DATASETS must name at least one dataset" >&2; exit 2
  fi
  DATA_DIRS=(); FRAME_DIRS=()
  for name in "${DATASET_NAMES[@]}"; do
    DATA_DIRS+=("${DATA_ROOT}/${name}/data")
    FRAME_DIRS+=("${DATA_ROOT}/${name}/frames")
  done
  TASKS_JSON="${TASKS_JSON:-${DATA_ROOT}/${DATASET_NAMES[0]}/tasks.json}"
  FRAME_INDEX="${FRAME_INDEX:-${ROOT_DIR}/runs/frame_indexes/$(echo "${DATASETS}" | tr ' ' '+' | sed 's/roach_//g').json}"
}

# With DRY=1 a launcher prints its commands instead of running them.
run() {
  if [ "${DRY:-0}" = "1" ]; then
    printf '%q ' "$@"; printf '\n'
  else
    "$@"
  fi
}
