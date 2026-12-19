#!/bin/bash
# P2: 2 tasks x 3 seeds on one GPU, sequential. Usage: GPU=1 bash scripts/run_p2.sh
set -u
cd "$(dirname "$0")/.."
GPU=${GPU:?set GPU}
MIN_FREE_MB=14000
for task in task1 task2; do
  for seed in 42 1337 2024; do
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
    echo "[$(date '+%F %T')] $task seed $seed | GPU$GPU free ${free}MB"
    if [ "$free" -lt "$MIN_FREE_MB" ]; then echo "STOP: not enough free memory on GPU$GPU"; exit 1; fi
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m src.aiums.train --config configs/aiums_$task.yaml --seed $seed 2>&1 \
      | grep -vE "UNEXPECTED|^lm_head|^-+\+|Notes:|can be ignored|Token indices|new embeddings|scaler.step" || true
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "STOP: run failed"; exit 1; }
  done
done
echo "[$(date '+%F %T')] ALL DONE"
