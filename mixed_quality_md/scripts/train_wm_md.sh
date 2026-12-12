#!/usr/bin/env bash
# Offline training on CAT's MetaDrive benchmark: one run of safer/train_chunk_bc.py.
#
# CARLA trains in two stages because stage 1 carries the scene-factor head (scene labels), which stage 2 replaces by
# the jointly trained risk head. MetaDrive has no scene labels, so one run trains the world model, the BC prior, the
# value ensemble, the reward / continuation heads and the risk head (vehicle contact, object contact, out of road)
# together:
#   - CARLA stage 1's schedule: lr 2e-4 decaying to 1e-4 over 80% of the run, warmup 10k, dropout 0.05, value-head
#     dropout 0.01, seed 42, 2 GPUs x batch 16;
#   - CARLA stage 2's risk head: trained jointly, its loss reaching the world model, lr 1e-3, positive weight 20,
#     braking-monotonicity weight 1;
#   - 250k steps (~2.5 passes over the 3.17M keyframes).
# What MetaDrive changes: md_vector observations, the encoder starting from the expert TD3 actor's two hidden layers
# and training jointly; CAT's reward components as reward factors; value labels = the deterministic expert's value
# fitted by FQE (mixed_quality_md/fqe_values.py; run it once on the collection first); gamma 0.99 (the expert's
# discount); no scene-factor head; every transition a keyframe (CARLA's block-shuffle / terminal-window options do
# not apply). Data: the collection made with CAT's training rules; all training scenarios 0-399, no validation split.
#
#   bash mixed_quality_md/scripts/train_wm_md.sh          # MAX_STEPS / CKPT_DIR / NPROC_PER_NODE to override
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"

COLLECTION="${COLLECTION:-${ROOT_DIR}/data/metadrive/cat_mixed}"
TD3_ACTOR="${TD3_ACTOR:-${ROOT_DIR}/runs/md/td3_seed0/expert/expert_actor}"
CKPT_DIR="${CKPT_DIR:-${ROOT_DIR}/runs/md/wm}"
WANDB_PROJECT="${WANDB_PROJECT:-safer-metadrive}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-md-wm}"
MAX_STEPS="${MAX_STEPS:-250000}"
LR_DECAY_STEPS="${LR_DECAY_STEPS:-$(( MAX_STEPS * 4 / 5 ))}"

if [ ! -f "${COLLECTION}/value_labels/fqe.pt" ]; then
  echo "missing ${COLLECTION}/value_labels/fqe.pt: run python -m mixed_quality_md.fqe_values first" >&2
  exit 2
fi

if [ "${NPROC_PER_NODE}" -gt 1 ]; then
  LAUNCH=("${PYTHON}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE}" safer/train_chunk_bc.py)
else
  LAUNCH=("${PYTHON}" -u safer/train_chunk_bc.py)
fi

"${LAUNCH[@]}" \
  --observation_representation md_vector \
  --md_collection_dir "${COLLECTION}" \
  --md_td3_actor "${TD3_ACTOR}" \
  --md_value_labels fqe \
  --ckpt_dir "${CKPT_DIR}" \
  --seq_len 32 --context_length 16 --horizon 16 --frame_stride 1 \
  --d_model 256 --n_heads 4 --depth 4 --policy_depth 3 \
  --value_num_heads 5 --value_loss_weight 1.0 \
  --model_action_dim 2 --action_dim 2 --no-use_states --no-scene_factor \
  --gamma 0.99 \
  --batch_size 16 --num_workers 2 --prefetch_factor 2 \
  --max_steps "${MAX_STEPS}" --save_every 20000 --eval_every 0 --log_every 100 \
  --lr 2e-4 --lr_end 1e-4 --lr_warmup_steps 10000 --lr_decay_steps "${LR_DECAY_STEPS}" \
  --dropout 0.05 --value_head_dropout 0.01 \
  --risk_head --no-risk_head_probe --no-risk_head_detach_inputs \
  --risk_head_lr 1e-3 --risk_pos_weight 20.0 --risk_mono_weight 1.0 \
  --seed 42 \
  --wandb_project "${WANDB_PROJECT}" --wandb_run_name "${WANDB_RUN_NAME}" \
  "$@"
