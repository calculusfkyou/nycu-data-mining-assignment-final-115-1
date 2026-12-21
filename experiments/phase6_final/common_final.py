"""Locked constants, metrics, blind Eval input loader, and helper utilities for Phase 6 Final."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
for _sub in (
    ROOT / "experiments" / "phase6_unified",
    ROOT / "experiments" / "phase5_llm",
    ROOT / "experiments" / "error_mining",
):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

from common_em import (  # noqa: E402
    exact_mcnemar,
    holm_bonferroni,
    mixed_turn_breakdown,
    same_turn_breakdown,
    url_bootstrap_macro_f1_diff,
)

OUT_FINAL_DIR = ROOT / "outputs" / "phase6_final"
CACHE_FINAL_DIR = OUT_FINAL_DIR / "local_cache"
CPOE_EVAL_DIR = CACHE_FINAL_DIR / "cpoe_eval"
PORTABLE_DIR = OUT_FINAL_DIR / "portable"
FIG_FINAL_DIR = OUT_FINAL_DIR / "figures"

DATA_DIR = ROOT / "data"
EVAL_CSV_PATH = DATA_DIR / "eval.csv"
FOLDS_PATH = ROOT / "outputs" / "handoff" / "folds_url_5fold.csv"
OUT_P6_DIR = ROOT / "outputs" / "phase6_unified"
P5_CACHE_DIR = ROOT / "outputs" / "phase5_llm" / "local_cache"

CPOE_REF = "origin/experiments-cpoe"
EXPECTED_FOLDS_SHA = "93db904fd6353bc6d8b4413ada79cf6683c9b410"
EXPECTED_EVAL_CSV_SHA = "8d70692c262985819c8d08e59e5e11b4ed984fd951aa4a2c016cf5439bfb374e"
EXPECTED_EVAL_GOLD_SHA_PREFIX = "d452123c7afd"
EVAL_GOLD_URL = (
    "https://raw.githubusercontent.com/tzouvarasc/CSE-UOI-at-SemEval-2026-Task-6/"
    "5d62a9b5cc865027588fed1ecddf484b4bf05190/files/task1_eval_labels.txt"
)

LABELS: list[str] = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABEL_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(LABELS)}
SEED = 42
N_BOOT = 5000
LR_C_GRID: tuple[float, ...] = (0.03, 0.1, 0.3, 1.0)

# Verbatim from outputs/handoff/column_whitelist.json
SPEAKER_PREFIX_RE = (
    r"^\s*(?:THE\s+PRESIDENT\.|The\s+President\.|PRESIDENT:|"
    r"President\s+[^\W\d_]+(?:\s+[^\W\d_]+)?\.|Vice\s+President(?:\s+[^\W\d_]+)?\.|"
    r"Prime\s+Minister(?:\s+[^\W\d_]+)?\.|Secretary\s+[^\W\d_]+\.|Q\.|A\.)\s*"
)

CPOE_EVAL_FILES: dict[str, str] = {
    "sg42_eval": "experiments/results/runs/20261218_sgunibuc_urlfold_task1_kfold/probs_eval.parquet",
    "d0_eval": "experiments/results/runs/20261219_enc_d0_task1_kfold/probs_eval.parquet",
    "sg43_eval": "experiments/results/runs/20261220_sg_s43_task1_kfold/probs_eval.parquet",
    "llama_concepts_eval": "experiments/results/runs/20261219_p5_concepts_llama31_8b/eval.parquet",
}

PRIMARY_MODELS: tuple[str, ...] = (
    "our_arch_c_nested_clean",
    "M6_archc_plus_llama_concepts",
    "M10_unified_full",
    "F4b_lr_stack_expert_probs",
    "F6_conditional_gating",
)

REFERENCE_MODELS: tuple[str, ...] = (
    "majority_ambivalent",
    "tfidf_lr",
    "M1_sg43_sel_raw",
    "M2_d0_sel_raw",
    "M3a_sg43_d0_avg_raw",
    "E2u_llama_concepts_lr",
    "our_qwen_exp1_direct",
    "our_qwen_exp3_evidence",
    "E3u_qwen_evid_sib_lr",
    "F1_avg_3exp_E1_E2_E3",
    "F2_fixed_poe_3exp_CPoE",
)


def ensure_final_dirs() -> None:
    OUT_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    CPOE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PORTABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_FINAL_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return sha256_bytes(blob)


def format_p_value(p: float) -> str:
    """Never print exact zero p-values."""
    if not np.isfinite(p):
        return "nan"
    if p < 1e-5:
        return "<1e-5"
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.5f}"


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y = np.asarray(y, dtype=int)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    corr = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        m = (conf >= bins[b]) & (conf <= bins[b + 1]) if b == 0 else (conf > bins[b]) & (conf <= bins[b + 1])
        if m.any():
            ece += (m.sum() / n) * abs(corr[m].mean() - conf[m].mean())
    return float(ece)


def compute_brier_multiclass(probs: np.ndarray, y: np.ndarray) -> float:
    """Standard multiclass Brier score: mean_i sum_c (p_ic - 1[y_i == c])^2 in [0, 2]."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    y = np.asarray(y, dtype=int)
    y_oh = np.eye(3, dtype=np.float64)[y]
    return float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))


def _df_turn_tmp(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "turn_key": df["turn_key"].to_numpy(),
            "clarity_label": df["gold_3class"].to_numpy(),
            "strict_same": df["strict_same"].to_numpy(),
            "strict_mixed": df["strict_mixed"].to_numpy(),
            "strict_mixed_two": df["strict_mixed_two"].to_numpy(),
        },
        index=df.index,
    )


def attach_turn_structure_flags(df: pd.DataFrame, gold_labels: list[str] | np.ndarray) -> pd.DataFrame:
    """Compute strict_same, strict_mixed, strict_mixed_two, turn_size deterministically from gold labels."""
    out = df.copy()
    g_arr = np.asarray(gold_labels, dtype=object)
    out["gold_3class"] = g_arr
    out["gold_3class_idx"] = np.array([LABEL_TO_IDX[str(v)] for v in g_arr], dtype=int)

    turn_sizes = out.groupby("turn_key")["turn_key"].transform("size").to_numpy(int)
    turn_n_uniq = out.groupby("turn_key")["gold_3class_idx"].transform("nunique").to_numpy(int)
    out["turn_size"] = turn_sizes
    out["strict_same"] = (turn_sizes >= 2) & (turn_n_uniq == 1)
    out["strict_mixed"] = (turn_sizes >= 2) & (turn_n_uniq >= 2)
    out["strict_mixed_two"] = (turn_sizes == 2) & (turn_n_uniq == 2)
    return out


def evaluate_full_metrics(
    df: pd.DataFrame,
    probs: np.ndarray | None,
    pred_idx: np.ndarray,
    ref_pred_idx: np.ndarray,
    model_name: str,
    subset_name: str,
    folds: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Canonical unified evaluator including P/R/F1, ECE-10, Log-loss, Brier, turn metrics, bootstrap, McNemar."""
    y = df["gold_3class_idx"].to_numpy(int)
    p_idx = np.asarray(pred_idx, dtype=int)
    p_ref = np.asarray(ref_pred_idx, dtype=int)
    urls = df["url_key"].to_numpy()

    prec_pc, rec_pc, f1_pc, _ = precision_recall_fscore_support(
        y, p_idx, labels=[0, 1, 2], zero_division=0
    )
    macro_f1 = float(f1_pc.mean())

    fold_mean = np.nan
    fold_std = np.nan
    if folds is not None:
        f_arr = np.asarray(folds, dtype=int)
        ff = [
            float(f1_score(y[f_arr == fd], p_idx[f_arr == fd], labels=[0, 1, 2], average="macro", zero_division=0))
            for fd in sorted(np.unique(f_arr))
        ]
        fold_mean = float(np.mean(ff))
        fold_std = float(np.std(ff, ddof=0))

    ll = ece10 = brier = non_cr_auc = np.nan
    if probs is not None:
        pr = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        pr = pr / pr.sum(axis=1, keepdims=True)
        ll = float(log_loss(y, pr, labels=[0, 1, 2]))
        ece10 = compute_ece(pr, y, n_bins=10)
        brier = compute_brier_multiclass(pr, y)
        y_non_cr = (y != 0).astype(int)
        if len(np.unique(y_non_cr)) == 2:
            non_cr_auc = float(roc_auc_score(y_non_cr, 1.0 - pr[:, 0]))

    mb = mixed_turn_breakdown(_df_turn_tmp(df), p_idx, "strict_mixed")
    sb = same_turn_breakdown(_df_turn_tmp(df), p_idx)

    c_new = p_idx == y
    c_ref = p_ref == y
    resc = int((~c_ref & c_new).sum())
    harm = int((c_ref & ~c_new).sum())
    df1, ci_lo, ci_hi = url_bootstrap_macro_f1_diff(urls, y, p_idx, p_ref, n_boot=n_boot, seed=seed)
    _, _, p_mcn = exact_mcnemar(c_ref, c_new)

    return {
        "model": model_name,
        "eval_subset": subset_name,
        "n_rows": int(len(df)),
        "macro_f1": round(macro_f1, 4),
        "fold_mean_f1": round(fold_mean, 4) if np.isfinite(fold_mean) else np.nan,
        "fold_std_f1": round(fold_std, 4) if np.isfinite(fold_std) else np.nan,
        "accuracy": round(float(c_new.mean()), 4),
        "prec_cr": round(float(prec_pc[0]), 4),
        "rec_cr": round(float(rec_pc[0]), 4),
        "f1_cr": round(float(f1_pc[0]), 4),
        "prec_amb": round(float(prec_pc[1]), 4),
        "rec_amb": round(float(rec_pc[1]), 4),
        "f1_amb": round(float(f1_pc[1]), 4),
        "prec_cnr": round(float(prec_pc[2]), 4),
        "rec_cnr": round(float(rec_pc[2]), 4),
        "f1_cnr": round(float(f1_pc[2]), 4),
        "non_cr_auc": round(non_cr_auc, 4) if np.isfinite(non_cr_auc) else np.nan,
        "ece_10": round(ece10, 4) if np.isfinite(ece10) else np.nan,
        "log_loss": round(ll, 4) if np.isfinite(ll) else np.nan,
        "brier_score": round(brier, 4) if np.isfinite(brier) else np.nan,
        "mixed_n": int(mb["n"]),
        "mixed_exact": int(mb["exact"]),
        "mixed_collapsed": int(mb["failed_constant"]),
        "same_n": int(sb["n"]),
        "same_exact": int(sb["same_exact"]),
        "same_false_div": int(sb["same_false_div"]),
        "same_const_wrong": int(sb["same_const_wrong"]),
        "df1_vs_ref": round(float(df1), 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "mcnemar_p_vs_ref": float(p_mcn),
        "mcnemar_p_display": format_p_value(float(p_mcn)),
        "rescues_vs_ref": resc,
        "regressions_vs_ref": harm,
        "net_benefit_vs_ref": resc - harm,
    }


def load_eval_inputs_blind(eval_csv: Path = EVAL_CSV_PATH) -> pd.DataFrame:
    """Load ONLY blind input columns from data/eval.csv (NEVER reads gold labels).

    Applies exact Eval text normalization matching teammate scripts:
      - interview_answer: replace \\r\\n -> ' ', strip SPEAKER_PREFIX_RE once, strip outer whitespace
      - interview_question: replace \\r\\n -> ' ', strip outer whitespace (preserving Q. like train/dev)
      - question: strip outer whitespace
    Groups turns deterministically by (url_key, interview_answer_clean) -> 191 turns across 43 URLs.
    """
    actual_sha = sha256_file(eval_csv)
    if actual_sha != EXPECTED_EVAL_CSV_SHA:
        raise RuntimeError(f"data/eval.csv SHA mismatch: got {actual_sha}, expected {EXPECTED_EVAL_CSV_SHA}")

    safe_cols = ["url", "question_order", "interview_question", "interview_answer", "question", "index"]
    raw = pd.read_csv(eval_csv, usecols=safe_cols).reset_index(drop=True)
    if len(raw) != 237:
        raise ValueError(f"Expected 237 Eval rows, got {len(raw)}")

    url_key = raw["url"].fillna("").astype(str).str.strip().str.lower().str.rstrip("/")
    iq_clean = raw["interview_question"].fillna("").astype(str).str.replace("\r\n", " ", regex=False).str.strip()
    ia_clean = (
        raw["interview_answer"]
        .fillna("")
        .astype(str)
        .str.replace("\r\n", " ", regex=False)
        .str.replace(SPEAKER_PREFIX_RE, "", n=1, regex=True)
        .str.strip()
    )
    q_clean = raw["question"].fillna("").astype(str).str.strip()

    turn_key = url_key + "\x01" + ia_clean
    turn_id_codes, _ = pd.factorize(turn_key, sort=False)

    out = pd.DataFrame(
        {
            "row_idx": np.arange(len(raw), dtype=int),
            "uid": [f"eval_{i:04d}" for i in range(len(raw))],
            "url_key": url_key.to_numpy(),
            "question_order": raw["question_order"].to_numpy(),
            "interview_question": iq_clean.to_numpy(),
            "interview_answer": ia_clean.to_numpy(),
            "question": q_clean.to_numpy(),
            "turn_key": turn_key.to_numpy(),
            "turn_id": turn_id_codes.astype(int),
        }
    )
    out["turn_size"] = out.groupby("turn_key")["turn_key"].transform("size").to_numpy(int)
    out["is_strict_multi"] = (out["turn_size"] >= 2).astype(float)
    out["answer_words"] = out["interview_answer"].map(lambda s: len(str(s).split())).to_numpy(float)

    n_urls = out["url_key"].nunique()
    n_turns = out["turn_key"].nunique()
    assert n_urls == 43, f"Expected 43 Eval URLs, got {n_urls}"
    assert n_turns == 191, f"Expected 191 Eval turns, got {n_turns}"
    return out


def validate_probs_array(p: np.ndarray, name: str, expected_n: int) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (expected_n, 3):
        raise ValueError(f"{name}: expected shape ({expected_n}, 3), got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError(f"{name}: contains NaN or Inf")
    if (p < -1e-6).any() or (p > 1.0 + 1e-6).any():
        raise ValueError(f"{name}: out of [0,1] range [{p.min()}, {p.max()}]")
    p = np.clip(p, 0.0, 1.0)
    max_err = float(np.max(np.abs(p.sum(axis=1) - 1.0)))
    if max_err > 1e-2:
        raise ValueError(f"{name}: row sum deviates from 1.0 (max_err={max_err:.6f})")
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)


__all__ = [
    "CACHE_FINAL_DIR",
    "CPOE_EVAL_DIR",
    "CPOE_EVAL_FILES",
    "CPOE_REF",
    "DATA_DIR",
    "EVAL_CSV_PATH",
    "EVAL_GOLD_URL",
    "EXPECTED_EVAL_CSV_SHA",
    "EXPECTED_EVAL_GOLD_SHA_PREFIX",
    "EXPECTED_FOLDS_SHA",
    "FIG_FINAL_DIR",
    "FOLDS_PATH",
    "LABELS",
    "LABEL_TO_IDX",
    "LR_C_GRID",
    "N_BOOT",
    "OUT_FINAL_DIR",
    "OUT_P6_DIR",
    "P5_CACHE_DIR",
    "PORTABLE_DIR",
    "PRIMARY_MODELS",
    "REFERENCE_MODELS",
    "ROOT",
    "SEED",
    "SPEAKER_PREFIX_RE",
    "attach_turn_structure_flags",
    "compute_brier_multiclass",
    "compute_ece",
    "ensure_final_dirs",
    "evaluate_full_metrics",
    "format_p_value",
    "holm_bonferroni",
    "load_eval_inputs_blind",
    "sha256_bytes",
    "sha256_file",
    "sha256_json",
    "validate_probs_array",
]
