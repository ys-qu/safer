#!/usr/bin/env bash
# Collect one dataset of the corpus: mixed_quality_roach/collect.py under its supervisor, which starts the collector
# again after a CARLA crash until the config's transition target is reached (a restart continues the dataset).
#
#   bash mixed_quality_roach/scripts/collect.sh mixed_quality_roach/configs/lb_targeted_a.yaml [collector options]
#
# Collector options override the config: --output_root <dir>, --seed <n>, --target_transitions_total <n>,
# --episode_index_offset <n>, --wave_size <servers at a time>, --behavior_policy_steps <steps...>.
# Four CARLA servers (one per training town) on BASE_PORT, BASE_PORT+5, ...; with --wave_size 2 two at a time.
#
# The configs of the published data (huggingface.co/datasets/ys-qu/safer_dataset):
#   expert         lb_ppo_expert_features.yaml, lb_targeted_a.yaml, lb_targeted_b.yaml, lb_targeted_ped.yaml,
#                  lb_targeted_ped_junction.yaml
#   intermediate   lb_intermediate.yaml, lb_intermediate_v2.yaml; their 13 checkpoints come from
#                  mixed_quality_roach/train_ppo.py (config train_ppo_lb.yaml)
# A dataset can be collected in parts, one collector per part, each with its own --output_root <dataset>_p<k>, --seed
# and --episode_index_offset k*100000; mixed_quality_roach/merge_parts.py then joins them.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"
cd "${ROOT_DIR}"

CONFIG="${1:?usage: collect.sh <config.yaml> [collector options]}"
shift
BASE_PORT="${BASE_PORT:-2050}"
PORT_STRIDE="${PORT_STRIDE:-5}"
PORTS=()
for index in 0 1 2 3; do
  PORTS+=("$((BASE_PORT + index * PORT_STRIDE))")
done

exec python -u -m mixed_quality_roach.supervise_collection \
  --name "${NAME:-$(basename "${CONFIG}" .yaml)}" \
  --ports "${PORTS[@]}" \
  --restart_delay "${RESTART_DELAY:-75}" \
  -- \
  python -u -m mixed_quality_roach.collect \
    "$@" \
    --config "${CONFIG}" \
    --carla_sh_path "${CARLA_SH}" \
    --base_port "${BASE_PORT}" \
    --port_stride "${PORT_STRIDE}" \
    --carla_cuda_device "${CARLA_CUDA_DEVICE:-0}" \
    --device "${DEVICE:-cuda:0}" \
    --ppo_ckpt "${ROACH_PPO_CKPT}" \
    --no-kill_running
