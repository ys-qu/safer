#!/usr/bin/env bash
# Closed-loop evaluation in CARLA: every arm on all 76 routes of the leaderboard test set (config/test_suites/
# lb_ablation.yaml, 8 suites, one CARLA server each) for every seed, one W&B run per arm and seed. Arms:
#   bc_prior                the BC prior of the stage-2 model, no planning
#   mppi_W<w>               the planner on the stage-2 model with risk weight <w> (mppi_W0: no risk term)
#   mppi_W<w>_online_c<n>   the planner on the online snapshot after <n> cycles ($ONLINE_DIR/online_loop_cycle_<n>.pt)
#   mppi_W<w>_online        the planner on $ONLINE_DIR/online_loop_latest.pt
#   expert                  the Roach PPO expert that labelled the corpus (needs ROACH_PPO_CKPT)
# The paper's ablation: ARMS="bc_prior mppi_W0 mppi_W50 mppi_W50_online_c500 mppi_W50_online_c1000" (the default);
# dynamics-only adaptation: ONLINE_DIR=runs/safer/online_dynamics_only ARMS=mppi_W50_online_c1000.
#
# Every run writes a summary json and its log to $OUT, and a record of every step (planner predictions, simulator
# events, bird's-eye view; safer/step_record.py) to $OUT/<arm>_seed<seed>_steps/. Eight servers and the evaluation
# hold about 30 GB of host memory; a planner arm takes about 8 hours per seed.
#
#   bash scripts/run_eval.sh
#   ARMS=mppi_W50 SEEDS=2021 MAX_TASKS=1 bash scripts/run_eval.sh       # one route per suite, a smoke test
#   DRY=1 bash scripts/run_eval.sh                                      # print the commands
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "${ROOT_DIR}"

CHUNK_CKPT="${CHUNK_CKPT:-${RUN_DIR}/stage2/latest.pt}"
ONLINE_DIR="${ONLINE_DIR:-${RUN_DIR}/online}"
ONLINE_CKPT="${ONLINE_CKPT:-${ONLINE_DIR}/online_loop_latest.pt}"
OUT="${OUT:-${ROOT_DIR}/outputs/eval/$(basename "${RUN_DIR}")}"
WANDB_MODE="${WANDB_MODE:-online}"
RUN_NAME_SUFFIX="${RUN_NAME_SUFFIX:-}"         # appended to every W&B run name (the arm)
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"         # more Hydra overrides for every run
# The agent sees a bird's-eye view, not the weather, so the seed (traffic, planner noise) is the only source of
# variation: 76 routes x 3 seeds = 228 episodes per arm.
SEEDS="${SEEDS:-2021 2022 2023}"
ARMS="${ARMS:-bc_prior mppi_W0 mppi_W50 mppi_W50_online_c500 mppi_W50_online_c1000}"
SUITES="${SUITES:-lb_ablation}"
NUM_SUITES="${NUM_SUITES:-8}"
MAX_TASKS="${MAX_TASKS:-0}"                    # 0 = every route of every suite; a positive value caps each suite
# Cap on the simulated time of an episode (s). Completion, blocking (90 s below 0.1 m/s) and route deviation end an
# episode as usual; this only stops a pathological crawl (the longest route, 2.6 km at 2 m/s, takes 1300 s).
MAX_TIME="${MAX_TIME:-1500}"
# A slot is a set of NUM_SUITES servers on ports port, port+5, ... and a GPU for the model. One slot needs about
# 30 GB of host memory; give two ports and two GPUs for two slots.
PORTS=(${PORTS:-2000})
GPUS=(${GPUS:-0})
SLOT_STAGGER_S="${SLOT_STAGGER_S:-180}"        # the servers of a slot load their towns before the next slot starts
MIN_AVAILABLE_GB="${MIN_AVAILABLE_GB:-30}"
DRY="${DRY:-0}"
[ "${DRY}" = "1" ] || mkdir -p "${OUT}"

arm_overrides() {
  local arm="$1" online="safer.online_loop_ckpt=null" w
  if [ "${arm}" = "bc_prior" ] || [ "${arm}" = "expert" ]; then
    echo "eval.controller=${arm} ${online}"
    return 0
  fi
  if [[ "${arm}" =~ _online_c([0-9]+)$ ]]; then
    local snapshot="${ONLINE_DIR}/online_loop_cycle_$(printf '%04d' "$((10#${BASH_REMATCH[1]}))").pt"
    if [ "${DRY}" != "1" ] && [ ! -f "${snapshot}" ]; then
      echo "arm $1: online snapshot ${snapshot} not found" >&2
      return 1
    fi
    online="safer.online_loop_ckpt=${snapshot}"
    arm="${arm%_online_c*}"
  elif [[ "${arm}" == *_online ]]; then
    online="safer.online_loop_ckpt=${ONLINE_CKPT}"
    arm="${arm%_online}"
  fi
  case "${arm}" in
    mppi_W*) w="${arm#mppi_W}" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
  if ! [[ "${w}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "arm $1: risk weight '${w}' is not a number" >&2
    return 1
  fi
  echo "eval.controller=mppi ${online} eval.mppi.risk_weight=${w}"
}
for arm in ${ARMS}; do
  arm_overrides "${arm}" > /dev/null || exit 2
done

run_job() {
  local slot="$1" arm="$2" seed="$3"
  local port="${PORTS[$slot]}" gpu="${GPUS[$slot]}"
  local tag="${arm}_seed${seed}"
  # carla_kill_running=false: a run starts and stops its own servers only, so another slot keeps running
  local cmd=(bash scripts/eval_carla.sh
    safer.chunk_world_ckpt="${CHUNK_CKPT}"
    $(arm_overrides "${arm}")
    test_suites="${SUITES}" eval.suite_start_idx=0 eval.num_suites="${NUM_SUITES}" eval.max_tasks_per_suite="${MAX_TASKS}"
    "+actors.hero.terminal.kwargs.max_time=${MAX_TIME}"
    seed="${seed}" resume=true
    port="${port}" carla_kill_running=false carla_cuda_device="${gpu}" safer.device="cuda:${gpu}"
    wandb.project="${WANDB_PROJECT}" wandb.mode="${WANDB_MODE}" wandb.run_name="${arm}${RUN_NAME_SUFFIX}"
    eval.summary_output="${OUT}/${tag}.json"
    ${EXTRA_OVERRIDES})
  if [ "${DRY}" = "1" ]; then
    echo "[slot ${slot}] ${cmd[*]}"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] start ${tag} on slot ${slot} (port ${port}, GPU ${gpu}) -> ${OUT}/${tag}.log"
  "${cmd[@]}" > "${OUT}/${tag}.log" 2>&1
  echo "[$(date +%H:%M:%S)] done  ${tag}"
}

if [ "${DRY}" != "1" ]; then
  avail_gb=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
  if [ "${avail_gb}" -lt "${MIN_AVAILABLE_GB}" ]; then
    echo "only ${avail_gb} GB of memory available; the servers of one slot need about ${MIN_AVAILABLE_GB} GB" >&2
    exit 2
  fi
fi

JOBS=()
for seed in ${SEEDS}; do
  for arm in ${ARMS}; do
    JOBS+=("${arm} ${seed}")
  done
done
echo "evaluation: ${#JOBS[@]} runs (${ARMS}; seeds ${SEEDS}), suites=${SUITES} x${NUM_SUITES} max_tasks=${MAX_TASKS} (0 = all), ${#PORTS[@]} slot(s), results in ${OUT}"

# a job takes the first free slot
SLOT_PID=()
for s in "${!PORTS[@]}"; do SLOT_PID[$s]=""; done
for job in "${JOBS[@]}"; do
  set -- ${job}
  arm="$1"; seed="$2"
  while true; do
    started=0
    for s in "${!PORTS[@]}"; do
      pid="${SLOT_PID[$s]}"
      if [ -z "${pid}" ] || ! kill -0 "${pid}" 2>/dev/null; then
        run_job "${s}" "${arm}" "${seed}" &
        SLOT_PID[$s]=$!
        started=1
        [ "${DRY}" = "1" ] || sleep "${SLOT_STAGGER_S}"
        break
      fi
    done
    [ "${started}" = "1" ] && break
    sleep 30
  done
  [ "${DRY}" = "1" ] && wait
done
wait

[ "${DRY}" = "1" ] && exit 0

python - "${OUT}" <<'PY'
import glob, json, os, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "*_seed*.json"))):
    d = json.load(open(f)); m = d["metrics"]; tag = os.path.basename(f)[:-5]
    rows.append((tag, d["n_episodes"], m.get("score_composed"), m.get("is_route_completed"), m.get("collisions_vehicle"),
                 m.get("collisions_pedestrian"), m.get("collisions_layout"), m.get("red_light"), m.get("vehicle_blocked"),
                 m.get("timeout"), m.get("action_delta_acc"), m.get("action_delta_steer")))
hdr = ("run", "n", "score", "completed", "coll_veh/km", "coll_ped/km", "coll_lay/km", "red/km", "blocked", "timeout", "|dacc|", "|dsteer|")
print("\n" + "  ".join(f"{h:>12s}" for h in hdr))
for r in rows:
    print("  ".join(f"{(x if isinstance(x, str) else ('-' if x is None else f'{x:.3f}')):>12s}" for x in r))
print(f"\nper-episode rows are in W&B (eval/*) and the logs under {out}")
PY
