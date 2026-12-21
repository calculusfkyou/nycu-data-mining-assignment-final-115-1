"""Configuration and pre-registered constants for CLARITY Phase 6 (Tracks 0-3)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_P6_DIR = ROOT / "outputs" / "phase6_unified"
CACHE_P6_DIR = OUT_P6_DIR / "local_cache"
CPOE_MIRROR_DIR = CACHE_P6_DIR / "cpoe_mirror"
FIG_P6_DIR = OUT_P6_DIR / "figures"

# Upstream Phase 4/5 directories
EM_OUT_DIR = ROOT / "outputs" / "error_mining"
EM_LOCAL_CACHE = EM_OUT_DIR / "local_cache"
P5_OUT_DIR = ROOT / "outputs" / "phase5_llm"
P5_CACHE_DIR = P5_OUT_DIR / "local_cache"
SUBQ_OUT_DIR = ROOT / "outputs" / "subq_alignment"
FOLDS_PATH = ROOT / "outputs" / "handoff" / "folds_url_5fold.csv"

# Cross-branch source (read-only mirror via git show; zero Eval gold access)
CPOE_REF = "origin/experiments-cpoe"
EXPECTED_FOLDS_SHA = "93db904fd6353bc6d8b4413ada79cf6683c9b410"

CPOE_FILES: dict[str, str] = {
    "sg42_val": "experiments/results/runs/20261218_sgunibuc_urlfold_task1_kfold/probs_val.parquet",
    "sg42_dev": "experiments/results/runs/20261218_sgunibuc_urlfold_task1_kfold/probs_test.parquet",
    "sg43_val": "experiments/results/runs/20261220_sg_s43_task1_kfold/probs_val.parquet",
    "sg43_dev": "experiments/results/runs/20261220_sg_s43_task1_kfold/probs_test.parquet",
    "sg43_t2_val": "experiments/results/runs/20261220_sg_s43_task2_kfold/probs_val.parquet",
    "sg43_t2_dev": "experiments/results/runs/20261220_sg_s43_task2_kfold/probs_test.parquet",
    "d0_val": "experiments/results/runs/20261219_enc_d0_task1_kfold/probs_val.parquet",
    "d0_dev": "experiments/results/runs/20261219_enc_d0_task1_kfold/probs_test.parquet",
    "d0_t2_val": "experiments/results/runs/20261219_enc_d0_task2_kfold/probs_val.parquet",
    "d0_t2_dev": "experiments/results/runs/20261219_enc_d0_task2_kfold/probs_test.parquet",
    "concepts_tr": "experiments/results/runs/20261219_p5_concepts_llama31_8b/train.parquet",
    "concepts_dv": "experiments/results/runs/20261219_p5_concepts_llama31_8b/dev.parquet",
}

# Forbidden substrings to guarantee zero Eval-237 gold label access
FORBIDDEN_EVAL_TOKENS = (
    "eval_237",
    "eval_gold",
    "probs_eval",
    "official_eval",
    "clarity_eval_gold",
)

# Canonical labels & indices
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}
SUFFICIENCY_LEVELS = ("Sufficient", "Partial", "Missing", "Refused")
SUFFICIENCY_ORDINAL = {
    "Refused": 0.0,
    "Missing": 1.0,
    "Partial": 2.0,
    "Sufficient": 3.0,
}

# Llama-3.1-8B Concept columns (origin/experiments-cpoe)
RCN_COLS = [f"R{i}" for i in range(1, 7)] + [f"C{i}" for i in range(1, 7)] + [f"N{i}" for i in range(1, 5)]
PLACEBO_X_COLS = [f"X{i}" for i in range(1, 9)]
PROBE_T_COLS = [f"T{i}" for i in range(1, 10)]

# Pre-registered hyperparameters & evaluation constants
LR_C_GRID = (0.03, 0.1, 0.3, 1.0)
POE_REG_GRID = (0.01, 0.1, 1.0)
ALPHA_MARG_F1_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)
BUDGETS = (0.0, 0.05, 0.10, 0.20, 0.25, 0.30, 0.50, 0.75, 1.0)
N_BOOT = 5000
N_TIE_TRIALS = 1000
N_PLACEBO_SEEDS = 10
SEED = 42


def ensure_p6_dirs() -> None:
    OUT_P6_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_P6_DIR.mkdir(parents=True, exist_ok=True)
    CPOE_MIRROR_DIR.mkdir(parents=True, exist_ok=True)
    FIG_P6_DIR.mkdir(parents=True, exist_ok=True)
