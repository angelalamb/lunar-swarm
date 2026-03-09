#!/usr/bin/env bash
# ablation.sh
#
# Runs ablation runs comparing urgency-based communication vs no communication.
# Each run is 5M steps (~8 hours on M4 CPU). Total wall time ~16 hours.
# Run overnight: nohup bash ablation.sh &> ablation.log &
#
# Output layout:
#   checkpoints/ablation-comm/    — urgency-based communication (baseline)
#   checkpoints/ablation-no-comm/ — communication disabled (comm_radius=0)
#   logs/ablation-comm_MM_DD_YYYY_N.csv
#   logs/ablation-no-comm_MM_DD_YYYY_N.csv
#
# W&B: runs offline. Sync after all runs complete with:
#   wandb sync wandb/offline-run-*/
#
# To monitor progress while running:
#   tail -f ablation.log
#   watch -n 30 "tail -2 logs/ablation-comm_*.csv"

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TOTAL_TIMESTEPS=5000000
N_ENVS=4
N_EPOCHS=4
LR=3e-4
ENTROPY_COEF=0.01
RUN_NAMES=("comm_full_run" "no-comm_full_run")

export WANDB_MODE=offline

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

run_ablation() {
    local name=$1
    local extra_args="${2:-}"
    log "Starting ablation run=${name}"

    python3 ppo/train.py \
        --total-timesteps "${TOTAL_TIMESTEPS}" \
        --n-envs          "${N_ENVS}" \
        --n-epochs        "${N_EPOCHS}" \
        --lr              "${LR}" \
        --entropy-coef    "${ENTROPY_COEF}" \
        --checkpoint-dir  "checkpoints/ablation-${name}" \
        --wandb-run-name  "ablation-${name}" \
        --csv-log-path    "logs/ablation-${name}.csv" \
        ${extra_args}

    log "Finished ablation run=${name}"
}

summarise() {
    log "All runs complete. Final mean_episode_reward per run:"
    for name in "${RUN_NAMES[@]}"; do
        # train.py appends _MM_DD_YYYY_N to the log path; find the newest match
        local csv
        csv=$(ls -t logs/ablation-"${name}"_*.csv 2>/dev/null | head -1)
        if [[ -n "${csv}" ]]; then
            local reward
            reward=$(python3 -c "
import csv
name = '${name}'
rows = [r for r in csv.DictReader(open('${csv}')) if r.get('mean_episode_reward')]
print(f'{name}: {float(rows[-1][\"mean_episode_reward\"]):.2f}' if rows else f'{name}: no episodes completed')
")
            log "${reward}"
        else
            log "${name}: no CSV found"
        fi
    done
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

log "Ablation sweep started | runs: ${RUN_NAMES[*]} | timesteps: ${TOTAL_TIMESTEPS}"
log "Estimated wall time: ~$((${#RUN_NAMES[@]} * 8)) hours"

mkdir -p logs checkpoints

run_ablation "comm"
run_ablation "no-comm" "--comm-radius 0"

summarise
log "Ablation sweep complete"