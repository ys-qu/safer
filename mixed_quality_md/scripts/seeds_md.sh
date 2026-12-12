#!/usr/bin/env bash
# Two more training seeds of SAFER on CAT's MetaDrive benchmark: the paper reports mean +- std over three trained
# systems. The first system is train_wm_md.sh (seed 42) -> online_md.sh (seed 2021) -> eval_md.sh with their
# defaults. Seed i (1, 2) repeats that pipeline with every setting unchanged except the seeds:
#   offline  train_wm_md.sh --seed 42+i                          -> runs/md/wm_seed<i>
#   online   online_md.sh --seed 2021+i: W 50, risk events 1,1,1, no braking-monotonicity hinge, 1000 cycles, from
#            that world model's final checkpoint                 -> runs/md/online_W50-ev111-seed<i>
#   eval     eval_md.sh: the cycle-1000 snapshot on its own world model (so with its own BC prior), CAT's protocol,
#            evaluation seeds 0,1,2, one worker                  -> outputs/md_eval/mppi-W50-ev111-online_W50-ev111-seed<i>-online_loop_cycle_1000
#
# Resources: an offline run takes ~7 GB of RAM and ~0.7 GB per GPU, so both seeds train at
# once on GPUs 0 and 1 (~7.8 it/s each, ~9 h); an online run takes ~38 GB of RAM, so the online runs and the
# evaluations go one at a time. A stage is skipped when its output exists; an interrupted offline run resumes from
# its latest.pt and an interrupted online run from its online_loop_latest.pt, so rerunning the script continues
# where it stopped. A watchdog stops the running stage when MemAvailable falls below MIN_AVAIL_GB, and an online
# run starts only with ONLINE_MIN_AVAIL_GB available.
#
#   nohup bash mixed_quality_md/scripts/seeds_md.sh > runs/md/seeds.log 2>&1 &
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

SEEDS="${SEEDS:-1 2}"
MIN_AVAIL_GB="${MIN_AVAIL_GB:-4}"
ONLINE_MIN_AVAIL_GB="${ONLINE_MIN_AVAIL_GB:-40}"

log() { echo "[seeds_md $(date '+%F %T')] $*"; }
avail_gb() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }

kill_tree() {
  # signal $2 to process $1 and all its descendants, children first
  local child
  for child in $(pgrep -P "$1"); do kill_tree "${child}" "$2"; done
  kill "-$2" "$1" 2>/dev/null || true
}

guarded() {
  # run "$@" in the background; stop it and all its descendants if memory runs low
  "$@" &
  local pid=$!
  while kill -0 "${pid}" 2>/dev/null; do
    if [ "$(avail_gb)" -lt "${MIN_AVAIL_GB}" ]; then
      log "MemAvailable $(avail_gb) GB < ${MIN_AVAIL_GB} GB: stopping pid ${pid} and its descendants ($*)"
      kill_tree "${pid}" TERM
      sleep 30
      kill_tree "${pid}" KILL
      wait "${pid}" 2>/dev/null || true
      return 3
    fi
    sleep 15
  done
  wait "${pid}"
}

offline_dir() { echo "runs/md/wm_seed$1"; }
online_dir() { echo "runs/md/online_W50-ev111-seed$1"; }
eval_dir() { echo "outputs/md_eval/mppi-W50-ev111-online_W50-ev111-seed$1-online_loop_cycle_1000"; }
mkdir -p runs/md outputs/md_eval

# ---------------------------------------------------------------- offline world models (both seeds at once)
offline_pids=()
for i in ${SEEDS}; do
  dir="$(offline_dir "${i}")"
  if [ -f "${dir}/step_0250000.pt" ]; then
    log "offline seed ${i}: done (${dir}/step_0250000.pt)"
  elif pgrep -f "ckpt_dir ${dir}( |$)" > /dev/null; then
    log "offline seed ${i}: already running, waiting for it"
  else
    log "offline seed ${i}: starting (--seed $((42 + i)))"
    guarded env CKPT_DIR="${dir}" WANDB_RUN_NAME="md-wm-seed${i}" \
      bash mixed_quality_md/scripts/train_wm_md.sh --seed "$((42 + i))" --resume >> "runs/md/wm_seed${i}.log" 2>&1 &
    offline_pids+=($!)
  fi
done
for pid in "${offline_pids[@]}"; do
  wait "${pid}" || { log "an offline run failed (see runs/md/wm_seed*.log)"; exit 1; }
done
for i in ${SEEDS}; do
  dir="$(offline_dir "${i}")"
  while pgrep -f "ckpt_dir ${dir}( |$)" > /dev/null; do sleep 60; done
  [ -f "${dir}/step_0250000.pt" ] || { log "offline seed ${i}: no final checkpoint in ${dir}"; exit 1; }
done
log "offline world models done"

# ---------------------------------------------------------------- online adaptation and evaluation, one at a time
for i in ${SEEDS}; do
  wm="$(offline_dir "${i}")/step_0250000.pt"
  out="$(online_dir "${i}")"
  if [ -f "${out}/online_loop_cycle_1000.pt" ]; then
    log "online seed ${i}: done (${out}/online_loop_cycle_1000.pt)"
  else
    for _ in $(seq 1 120); do
      [ "$(avail_gb)" -ge "${ONLINE_MIN_AVAIL_GB}" ] && break
      log "online seed ${i}: waiting for ${ONLINE_MIN_AVAIL_GB} GB available (now $(avail_gb) GB)"
      sleep 60
    done
    [ "$(avail_gb)" -ge "${ONLINE_MIN_AVAIL_GB}" ] || { log "online seed ${i}: not enough memory"; exit 1; }
    log "online seed ${i}: starting (--seed $((2021 + i)), world model ${wm})"
    guarded env RISK_WEIGHT=50 TOTAL_CYCLES=1000 RISK_EVENT_WEIGHTS=1,1,1 RISK_MONO_WEIGHT=0 WM_CKPT="${wm}" \
      OUT_DIR="${out}" WANDB_RUN_NAME="md-online-W50-ev111-seed${i}" \
      bash mixed_quality_md/scripts/online_md.sh --seed "$((2021 + i))" >> "${out}.log" 2>&1 \
      || { log "online seed ${i} stopped (see ${out}.log); rerun this script to resume"; exit 1; }
    [ -f "${out}/online_loop_cycle_1000.pt" ] || { log "online seed ${i}: no cycle-1000 snapshot"; exit 1; }
  fi
  ev="$(eval_dir "${i}")"
  if [ -f "${ev}/summary.json" ]; then
    log "eval seed ${i}: done (${ev}/summary.json)"
  else
    log "eval seed ${i}: starting"
    guarded env ARM=mppi RISK_WEIGHT=50 RISK_EVENT_WEIGHTS=1,1,1 WM_CKPT="${wm}" \
      ONLINE_CKPT="${out}/online_loop_cycle_1000.pt" bash mixed_quality_md/scripts/eval_md.sh >> "${ev}.log" 2>&1 \
      || { log "eval seed ${i} failed (see ${ev}.log)"; exit 1; }
  fi
done

log "all seeds done"
