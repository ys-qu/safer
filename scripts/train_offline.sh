#!/usr/bin/env bash
# Offline pre-training, the paper's two stages (settings: implementation appendix of the paper).
#   stage 1  world model, BC prior, reward / continuation / value heads (ensemble of 5) and the scene-factor head:
#            1.0 M steps, learning rate 2e-4 -> 1e-4, dropout 0.05 (value heads 0.01)
#   stage 2  continues from stage 1 with the risk head trained jointly and no scene-factor head:
#            0.5 M steps, learning rate 1e-4, risk head 1e-3, dropout 0
# Each step uses 32 windows: two processes (one per GPU) with 16 each, as in the paper. A stage continues from its
# latest.pt when that file exists. Stage 1 reads the scene-factor labels of every dataset (coc_labels/README.md).
#
#   bash scripts/train_offline.sh                                        # both stages on the published data
#   STAGES=2 bash scripts/train_offline.sh                               # stage 2 only
#   DRY=1 bash scripts/train_offline.sh                                  # print the commands
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${ROOT_DIR}"
corpus_paths

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC="${NPROC:-2}"                 # processes = GPUs; NPROC=1 BATCH_SIZE=32 keeps 32 windows per step on one GPU
BATCH_SIZE="${BATCH_SIZE:-16}"      # windows per process
STAGES="${STAGES:-1 2}"
STAGE1_DIR="${RUN_DIR}/stage1"
STAGE2_DIR="${RUN_DIR}/stage2"
STAGE1_STEPS=1000001
STAGE2_STEPS=500001
LABELS="${LABELS:-rule_coc_v11}"    # version of the scene-factor labels

# what both stages share
COMMON=(
  --data_dirs "${DATA_DIRS[@]}"
  --frame_dirs "${FRAME_DIRS[@]}"
  --tasks_json "${TASKS_JSON}"
  --observation_representation roach_ppo
  --ppo_encoder_ckpt "${ROACH_PPO_CKPT}"
  --frame_mmap_index "${FRAME_INDEX}"
  --seq_len 32 --context_length 16 --horizon 16 --frame_stride 1
  --block_shuffle --shuffle_block_size 512 --shuffle_buffer_blocks 128 --mmap_cache_files 128
  --d_model 256 --n_heads 4 --depth 4 --policy_depth 3
  --model_action_dim 2 --no-use_states
  --value_loss_weight 1.0 --value_num_heads 5
  --batch_size "${BATCH_SIZE}" --num_workers 2
  --wandb_project "${WANDB_PROJECT}"
)

# a stage continues from its latest.pt when that exists
RESUME1=(); [ -f "${STAGE1_DIR}/latest.pt" ] && RESUME1=(--resume "${STAGE1_DIR}/latest.pt")
RESUME2=(); [ -f "${STAGE2_DIR}/latest.pt" ] && RESUME2=(--resume "${STAGE2_DIR}/latest.pt")

run python -u safer/build_ppo_frame_mmap_index.py \
  --data_dirs "${DATA_DIRS[@]}" --frame_dirs "${FRAME_DIRS[@]}" --output "${FRAME_INDEX}"

if [[ " ${STAGES} " == *" 1 "* ]]; then
  for name in "${DATASET_NAMES[@]}"; do
    if [ "${DRY:-0}" != "1" ] && [ ! -f "${DATA_ROOT}/${name}/coc_labels/${LABELS}/labels.pt" ]; then
      echo "no ${LABELS} scene-factor labels for ${name}: see coc_labels/README.md" >&2
      exit 2
    fi
  done
  run torchrun --standalone --nproc_per_node="${NPROC}" safer/train_chunk_bc.py "${COMMON[@]}" \
    --ckpt_dir "${STAGE1_DIR}" "${RESUME1[@]}" \
    --max_steps "${STAGE1_STEPS}" --save_every 20000 --eval_every 10000 --eval_video_fps 5 \
    --prefetch_factor 2 \
    --value_head_dropout 0.01 \
    --scene_factor --scene_factor_loss_weight 0.5 --coc_version "${LABELS}" \
    --wandb_run_name "${WANDB_RUN_PREFIX:-}stage1" \
    "$@"
fi

if [[ " ${STAGES} " == *" 2 "* ]]; then
  if [ "${DRY:-0}" != "1" ]; then
    python - "${STAGE1_DIR}/latest.pt" "${STAGE1_STEPS}" <<'PY'
import sys, torch
step = int(torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)["step"])
sys.exit(0 if step >= int(sys.argv[2]) else f"stage 1 stopped at step {step}, not {sys.argv[2]}: finish it first")
PY
  fi
  # --init_chunk_dynamics_ckpt gives the weights of stage 1 (it is ignored when stage 2 resumes its own latest.pt);
  # --terminal_window_stride 1 puts every terminal transition, where the recorded safety events are, at every
  # position of the horizon
  run torchrun --standalone --nproc_per_node="${NPROC}" safer/train_chunk_bc.py "${COMMON[@]}" \
    --ckpt_dir "${STAGE2_DIR}" "${RESUME2[@]}" \
    --init_chunk_dynamics_ckpt "${STAGE1_DIR}/latest.pt" \
    --max_steps "${STAGE2_STEPS}" --save_every 50000 --eval_every 0 \
    --prefetch_factor 4 \
    --value_head_dropout 0.0 --no-scene_factor \
    --risk_head --no-risk_head_detach_inputs \
    --dropout 0.0 --lr 1e-4 --lr_warmup_steps 2000 --seed 43 \
    --terminal_window_stride 1 \
    --wandb_run_name "${WANDB_RUN_PREFIX:-}stage2" \
    "$@"
fi
