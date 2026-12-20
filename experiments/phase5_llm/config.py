"""Configuration & canonical paths for CLARITY Phase 5 (Generative LLM Intervention)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
_FAST_DIR = os.environ.get("CLARITY_FAST_LOCAL_DIR", "").strip()
SUBQ_OUT_DIR = Path(_FAST_DIR) if _FAST_DIR else (ROOT / "outputs" / "subq_alignment")
EM_OUT_DIR = ROOT / "outputs" / "error_mining"
EM_LOCAL_CACHE = Path(_FAST_DIR) if _FAST_DIR else (EM_OUT_DIR / "local_cache")

OUT_P5_DIR = ROOT / "outputs" / "phase5_llm"
CACHE_P5_DIR = OUT_P5_DIR / "local_cache"
FIG_P5_DIR = OUT_P5_DIR / "figures"

# Canonical labels via existing src/now_dong/common.py (read-only reuse)
if str(ROOT / "src" / "now_dong") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "now_dong"))
import common as nd  # noqa: E402

LABELS: list[str] = list(nd.LABELS)  # ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABEL_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(LABELS)}
EVASION_LABELS: list[str] = list(nd.EVASION_LABELS)
EVASION_TO_CLARITY: dict[str, str] = dict(nd.EVASION_TO_CLARITY)

# Fixed Round-1 backbone & deterministic decoding protocol
DEFAULT_MODEL = "qwen3.5-9b"
DEFAULT_MODEL_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DEFAULT_BASE_URL = "http://127.0.0.1:8768/v1"
DEFAULT_API_KEY_FILE = Path.home() / ".config" / "lab-llm" / "api-key"

DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_SEED = 42
DEFAULT_MAX_TOKENS = 1024
DEFAULT_ENABLE_THINKING = False

PROMPT_OVERHEAD_TOK = 220

EXPERIMENTS = (
    "exp1_direct",
    "exp2_joint",
    "exp3_evidence",
    "exp5_judge",
    "exp6_multirole",
)

BASE9_DISPLAY = [
    ("l2_lgbm", "L2 LGBM"),
    ("l3a_lr3", "L3a LR3"),
    ("l3b_lr9to3", "L3b LR9to3"),
    ("roberta_ce3", "RoBERTa CE3"),
    ("roberta_ce9to3", "RoBERTa CE9to3"),
    ("roberta_ce9to3_pair", "RoBERTa Pair"),
    ("roberta_ev_ce9to3_pair", "RoBERTa Ev-Pair"),
    ("deberta_ce3", "DeBERTa CE3"),
    ("deberta_ce9to3_pair", "DeBERTa Pair"),
]


def ensure_p5_dirs(out_dir: Path = OUT_P5_DIR, cache_dir: Path = CACHE_P5_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
