#!/usr/bin/env bash
# ablation.sh
#
# Runs the full bandwidth ablation sweep — K=0, 1, 2, 6 — sequentially.
# Each run is 5M steps (~8 hours on M4 CPU). Total wall time ~32 hours.
# Run overnight: nohup bash ablation.sh &> ablation.log &
#
# Output layout:
#   checkpoints/ablation-k0/   — no communication
#   checkpoints/ablation-k1/   — 1 message per drone per step
#   checkpoints/ablation-k2/   — 2 messages (matches baseline)
#   checkpoints/ablation-k6/   — full communication (all agents)
#   logs/ablation-k{0,1,2,6}.csv
#
# W&B: runs offline. Sync after all runs complete with:
#   wandb sync wandb/offline-run-*/
#
# To monitor progress while running:
#   tail -f ablation.log
#   watch -n 30 "tail -2 logs/ablation-k2.csv"

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TOTAL_TIMESTEPS=5000000
N_ENVS=4
N_EPOCHS=4
LR=3e-4
ENTROPY_COEF=0.01
K_VALUES=(0 1 2 6)

export WANDB_MODE=offline

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

run_ablation() {
    local k=$1
    log "Starting ablation k=${k}"

    python3 ppo/train.py \
        --comm-k          "${k}" \
        --total-timesteps "${TOTAL_TIMESTEPS}" \
        --n-envs          "${N_ENVS}" \
        --n-epochs        "${N_EPOCHS}" \
        --lr              "${LR}" \
        --entropy-coef    "${ENTROPY_COEF}" \
        --checkpoint-dir  "checkpoints/ablation-k${k}" \
        --wandb-run-name  "ablation-k${k}" \
        --csv-log-path    "logs/ablation-k${k}.csv"

    log "Finished ablation k=${k}"
}

summarise() {
    log "All runs complete. Final mean_episode_reward per K:"
    for k in "${K_VALUES[@]}"; do
        local csv="logs/ablation-k${k}.csv"
        if [[ -f "${csv}" ]]; then
            # Extract last value of mean_episode_reward column
            local reward
            reward=$(python3 -c "
import csv
rows = [r for r in csv.DictReader(open('${csv}')) if r.get('mean_episode_reward')]
print(f'K={${k}}: {float(rows[-1][\"mean_episode_reward\"]):.2f}' if rows else 'K=${k}: no episodes completed')
")
            log "${reward}"
        else
            log "K=${k}: no CSV found"
        fi
    done
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

log "Ablation sweep started | K values: ${K_VALUES[*]} | timesteps: ${TOTAL_TIMESTEPS}"
log "Estimated wall time: ~$((${#K_VALUES[@]} * 8)) hours"
log "Logs: ablation.log | CSVs: logs/ablation-k{0,1,2,6}.csv"

mkdir -p logs checkpoints

for k in "${K_VALUES[@]}"; do
    run_ablation "${k}"
done

summarise
log "Ablation sweep complete"