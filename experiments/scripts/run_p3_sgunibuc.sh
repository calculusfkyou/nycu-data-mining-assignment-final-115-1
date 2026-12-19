#!/bin/bash
# P3: SG-UniBuc on team URL 5-fold. Usage: GPU=1 bash scripts/run_p3_sgunibuc.sh
set -u
cd "$(dirname "$0")/.."
GPU=${GPU:?set GPU}
FOLDS=repo/outputs/handoff/folds_url_5fold.csv
free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "[$(date '+%F %T')] start | GPU$GPU free ${free}MB"
[ "$free" -ge 24000 ] || { echo "STOP: not enough free memory on GPU$GPU"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m src.sgunibuc.train_kfold --folds $FOLDS --limit 70 --epochs 1 --max_folds 1 --tag _urlsmoke \
  || { echo "STOP: smoke failed"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m src.sgunibuc.train_kfold --folds $FOLDS --tag _urlfold
rc=$?
echo "[$(date '+%F %T')] exit $rc"
[ $rc -eq 0 ] && echo "ALL DONE" || echo "STOP: run failed"
