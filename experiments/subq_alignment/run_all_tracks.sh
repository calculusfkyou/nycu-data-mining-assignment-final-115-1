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

mkdir -p /tmp/hf_cache outputs/subq_alignment

echo "=== [1/3] Track 2: Semantic Evidence Selection (GPU 1) ==="
CUDA_VISIBLE_DEVICES=1 "$GPU_PY" -u experiments/subq_alignment/track2_semantic_evidence.py

echo "=== [2/3] Track 3: Neural Cross-Encoders + Pairwise Loss (GPUs 1 & 2 in parallel) ==="
(
  CUDA_VISIBLE_DEVICES=1 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm roberta_ce3
  CUDA_VISIBLE_DEVICES=1 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm roberta_ce9to3
  CUDA_VISIBLE_DEVICES=1 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm roberta_ce9to3_pair
) &
PID_GPU1=$!

(
  CUDA_VISIBLE_DEVICES=2 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm roberta_ev_ce9to3_pair
  CUDA_VISIBLE_DEVICES=2 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm deberta_ce3
  CUDA_VISIBLE_DEVICES=2 "$GPU_PY" -u experiments/subq_alignment/track3_neural_pairwise.py --arm deberta_ce9to3_pair
) &
PID_GPU2=$!

wait $PID_GPU1
wait $PID_GPU2

echo "=== [3/3] Track 1 & Synthesis (CPU) ==="
"$CPU_PY" -u experiments/subq_alignment/track1_and_synthesis.py

echo "ALL_TRACKS_DONE"
