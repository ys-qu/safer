#!/usr/bin/env bash
# Online adaptation: the planner drives in CARLA (four servers, one per training town) and the model keeps learning
# from its own driving, mixed half and half with the offline corpus. 1,000 cycles of 1,000 environment steps = 1 M
# steps, one update per 8 steps, a snapshot every 100 cycles (online_loop_cycle_<n>.pt). Running the same command
# again continues from online_loop_latest.pt.
#   UPDATE_SCOPE=ema_scorers     SAFER: dynamics at 3e-5, reward heads at 1e-5 with slowly moving copies for the
#                                planner, and the risk head adapted on the collected safety events (default)
#   UPDATE_SCOPE=dynamics_only   the ablation that adapts the dynamics only; the planner keeps the offline risk head
# Two training processes (one per GPU), as in the paper; the loop holds about 40 GB of host memory.
#
#   bash scripts/train_online.sh
#   UPDATE_SCOPE=dynamics_only bash scripts/train_online.sh
#   DRY=1 bash scripts/train_online.sh                                   # print the command
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${ROOT_DIR}"
corpus_paths

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/matplotlib-safer}"
NPROC="${NPROC:-2}"
UPDATE_SCOPE="${UPDATE_SCOPE:-ema_scorers}"
RISK_WEIGHT="${RISK_WEIGHT:-50}"                 # W of the planner's risk penalty
STAGE2_CKPT="${STAGE2_CKPT:-${RUN_DIR}/stage2/latest.pt}"
case "${UPDATE_SCOPE}" in
  ema_scorers)   ONLINE_DIR="${ONLINE_DIR:-${RUN_DIR}/online}";               SCOPE_ARGS=(--online_update_scope ema_scorers --risk_online) ;;
  dynamics_only) ONLINE_DIR="${ONLINE_DIR:-${RUN_DIR}/online_dynamics_only}"; SCOPE_ARGS=(--online_update_scope dynamics_only --no-risk_online) ;;
  *) echo "UPDATE_SCOPE must be ema_scorers or dynamics_only, got ${UPDATE_SCOPE}" >&2; exit 2 ;;
esac

run torchrun --standalone --nproc_per_node="${NPROC}" safer/train_online_loop.py \
  --chunk_world_ckpt "${STAGE2_CKPT}" \
  --ckpt_dir "${ONLINE_DIR}" \
  --data_dirs "${DATA_DIRS[@]}" \
  --frame_dirs "${FRAME_DIRS[@]}" \
  --tasks_json "${TASKS_JSON}" \
  --frame_mmap_index "${FRAME_INDEX}" \
  --block_shuffle --shuffle_block_size 512 --shuffle_buffer_blocks 128 --mmap_cache_files 128 \
  --suite_yamls "${ROOT_DIR}/config/test_suites/lb_data.yaml" \
  --obs_config_yaml "${ROOT_DIR}/config/safer/obs_configs/birdview.yaml" \
  --frame_stride 1 --action_dim 2 --seq_len 32 --context_length 16 --horizon 16 --gamma 0.985 \
  --batch_size 16 --num_workers 2 \
  --total_cycles 1000 --min_collect_steps 1000 --min_collect_episodes 0 --save_every_cycles 100 \
  --interleaved_adaptation --persistent_collection --collect_burst_steps 256 \
  --online_utd 0.125 --training_steps 5000 \
  --online_model_frac 0.5 --recent_online_frac 0.5 --max_buffer_episodes 60 \
  "${SCOPE_ARGS[@]}" \
  --world_lr 3e-5 --world_weight_decay 1e-5 --world_grad_clip 1.0 --amp_init_scale 128 \
  --online_scorer_lr 1e-5 --online_scorer_ema_tau 0.1 --online_scorer_grad_clip 1.0 \
  --pretrained_value_scoring \
  --latent_loss_weight 1.0 --reward_loss_weight 1.0 --reward_factor_loss_weight 1.0 \
  --reward_consistency_loss_weight 1.0 --cont_loss_weight 0.1 --state_loss_weight 1.0 --loss_rms_decay 0.99 \
  --risk_weight "${RISK_WEIGHT}" \
  --mppi_k 128 --mppi_iterations 2 --mppi_num_elites 16 --mppi_mixture_coef 0.05 --mppi_temperature 0.25 \
  --mppi_momentum 0.0 --mppi_smooth_penalty 0.05 \
  --mppi_init_acc_std 0.25 --mppi_init_steer_std 0.08 --mppi_min_acc_std 0.05 --mppi_min_steer_std 0.02 \
  --mppi_base_acc_std 0.10 --mppi_base_steer_std 0.04 \
  --compile_mppi --mppi_compile_mode reduce-overhead \
  --random_suite_order --random_task_reset \
  --manage_carla --carla_sh_path "${CARLA_SH}" --base_carla_port "${CARLA_PORT:-2300}" --carla_port_stride 5 \
  --carla_start_sleep 20 --carla_fps 10 --carla_quality Epic --carla_nullrhi --carla_cuda_device 0 \
  --no_carla_kill_running --carla_stop_after_collection \
  --dist_timeout_minutes 240 \
  --collect_log_every 100 --log_every 200 --profile_phase_ac --profile_policy_timing --profile_log_every 20 \
  --online_metric_window_steps 250 --online_metric_ema_tau 0.2 --online_metric_baseline_windows 5 \
  --online_video_every_cycles 1 \
  --wandb_project "${WANDB_PROJECT}" --wandb_run_name "${WANDB_RUN_PREFIX:-}online-${UPDATE_SCOPE}" \
  "$@"
