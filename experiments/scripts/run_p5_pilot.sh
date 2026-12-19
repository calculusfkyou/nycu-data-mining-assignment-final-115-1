#!/bin/bash
# P5 pilot: both models sequentially on one GPU. Usage: GPU=0 bash scripts/run_p5_pilot.sh
set -u
cd "$(dirname "$0")/.."
for m in qwen25_7b llama31_8b; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU)
  procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $GPU | wc -l)
  echo "[$(date +%T)] GPU $GPU free=${free}MiB procs=$procs model=$m"
  if [ "$free" -lt 30000 ]; then echo "STOP: GPU $GPU busy"; exit 1; fi
  HF_HOME=$PWD/model/hf CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m src.pcq.pilot --config configs/p5_pilot.yaml --model $m || { echo "STOP: $m failed"; exit 1; }
done
echo "PILOT ALL DONE"
