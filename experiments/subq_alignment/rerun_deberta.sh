#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export HF_HOME=/tmp/hf_cache
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

GPU_PY="/home/cthou/NAS2/cthou/llm/envs/finetune/bin/python"
CPU_PY="/tmp/venv-now-dong/bin/python"

echo "=== Running DeBERTa arms on GPUs 1 & 2 in parallel ==="
CUDA_VISIBLE_DEVICES=1 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm deberta_ce3 &
PID1=$!

CUDA_VISIBLE_DEVICES=2 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm deberta_ce9to3_pair &
PID2=$!

wait $PID1
wait $PID2

echo "=== Running Track 1 & Synthesis (CPU) ==="
"$CPU_PY" -u experiments/subq_alignment/track1_and_synthesis.py

echo "DEBERTA_AND_SYNTHESIS_DONE"
