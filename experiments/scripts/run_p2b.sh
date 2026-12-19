#!/bin/bash
# P2b: SG-UniBuc 7-fold on one GPU. Usage: GPU=0 bash scripts/run_p2b.sh
set -u
cd "$(dirname "$0")/.."
GPU=${GPU:?set GPU}
free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "[$(date '+%F %T')] start | GPU$GPU free ${free}MB"
[ "$free" -ge 24000 ] || { echo "STOP: not enough free memory on GPU$GPU"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m src.sgunibuc.train_kfold
rc=$?
echo "[$(date '+%F %T')] exit $rc"
[ $rc -eq 0 ] && echo "ALL DONE" || echo "STOP: run failed"
