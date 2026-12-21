"""Unified metrics, calibration, 3-axis routing cost, and true nested URL 5-fold CV utilities."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from common_em import (  # noqa: E402
    exact_mcnemar,
    holm_bonferroni,
    macro_f1_idx,
    mixed_turn_breakdown,
    same_turn_breakdown,
    url_bootstrap_macro_f1_diff,
)


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Standard equal-width confidence Expected Calibration Error."""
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
        if b == 0:
            m = (conf >= bins[b]) & (conf <= bins[b + 1])
        else:
            m = (conf > bins[b]) & (conf <= bins[b + 1])
        if m.any():
            ece += (m.sum() / n) * abs(corr[m].mean() - conf[m].mean())
    return float(ece)


def _df_turn_tmp(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "turn_key": df["turn_key"].to_numpy(),
        "clarity_label": df["gold_3class"].to_numpy(),
        "strict_same": df["strict_same"].to_numpy(),
        "strict_mixed": df["strict_mixed"].to_numpy(),
        "strict_mixed_two": df["strict_mixed_two"].to_numpy(),
    }, index=df.index)


def evaluate_predictions(
    df: pd.DataFrame,
    probs: np.ndarray | None,
    pred_idx: np.ndarray,
    ref_pred_idx: np.ndarray,
    model_name: str,
    subset_name: str,
    folds: np.ndarray | None = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Single canonical evaluator for all Phase 6 baselines, ablations, and fusion laws."""
    y = df["gold_3class_idx"].to_numpy(int)
    p_idx = np.asarray(pred_idx, dtype=int)
    p_ref = np.asarray(ref_pred_idx, dtype=int)
    urls = df["url_key"].to_numpy()

    f1_pc = f1_score(y, p_idx, labels=[0, 1, 2], average=None, zero_division=0)
    rec_pc = recall_score(y, p_idx, labels=[0, 1, 2], average=None, zero_division=0)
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

    ll = np.nan
    ece10 = np.nan
    ece15 = np.nan
    non_cr_auc = np.nan
    if probs is not None:
        pr = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        pr = pr / pr.sum(axis=1, keepdims=True)
        ll = float(log_loss(y, pr, labels=[0, 1, 2]))
        ece10 = compute_ece(pr, y, n_bins=10)
        ece15 = compute_ece(pr, y, n_bins=15)
        y_non_cr = (y != 0).astype(int)
        if len(np.unique(y_non_cr)) == 2:
            non_cr_auc = float(roc_auc_score(y_non_cr, 1.0 - pr[:, 0]))

    mb = mixed_turn_breakdown(_df_turn_tmp(df), p_idx, "strict_mixed")
    sb = same_turn_breakdown(_df_turn_tmp(df), p_idx)

    c_new = (p_idx == y)
    c_ref = (p_ref == y)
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
        "f1_cr": round(float(f1_pc[0]), 4),
        "f1_amb": round(float(f1_pc[1]), 4),
        "f1_cnr": round(float(f1_pc[2]), 4),
        "recall_cnr": round(float(rec_pc[2]), 4),
        "non_cr_auc": round(non_cr_auc, 4) if np.isfinite(non_cr_auc) else np.nan,
        "log_loss": round(ll, 4) if np.isfinite(ll) else np.nan,
        "ece_10": round(ece10, 4) if np.isfinite(ece10) else np.nan,
        "ece_15": round(ece15, 4) if np.isfinite(ece15) else np.nan,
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
        "mcnemar_p_vs_ref": round(float(p_mcn), 5),
        "rescues_vs_ref": resc,
        "regressions_vs_ref": harm,
        "net_benefit_vs_ref": resc - harm,
    }


def _estimate_row_tokens(df: pd.DataFrame) -> np.ndarray:
    """Deterministic input token proxy: (interview_question + interview_answer words) * 1.35 + 120 overhead."""
    q_words = df["interview_question"].fillna("").astype(str).map(lambda s: len(s.split())).to_numpy(float)
    a_words = df["interview_answer"].fillna("").astype(str).map(lambda s: len(s.split())).to_numpy(float)
    return np.round((q_words + a_words) * 1.35 + 120.0, 1)


def compute_3axis_cost(df: pd.DataFrame, route_mask: np.ndarray) -> dict[str, Any]:
    """Compute exact 3-axis routing cost: Row %, Turn Call %, and Estimated Input Token %."""
    m = np.asarray(route_mask, dtype=bool)
    n_rows = len(df)
    turns = df["turn_key"].astype(str).to_numpy()
    uniq_turns = set(turns)
    touched_turns = set(turns[m])
    total_turns = max(len(uniq_turns), 1)

    row_toks = _estimate_row_tokens(df)
    tot_tok_row = float(row_toks.sum())
    used_tok_row = float(row_toks[m].sum())

    # Turn-joint token proxy: sum once per unique turn
    turn_tok_map: dict[str, float] = {}
    for tk, rt in zip(turns, row_toks):
        if tk not in turn_tok_map:
            turn_tok_map[tk] = float(rt)
    tot_tok_turn = float(sum(turn_tok_map.values()))
    used_tok_turn = float(sum(turn_tok_map[tk] for tk in touched_turns))

    return {
        "routed_rows": int(m.sum()),
        "row_pct": round(100.0 * float(m.sum()) / max(n_rows, 1), 2),
        "routed_turns": int(len(touched_turns)),
        "total_turns": int(len(uniq_turns)),
        "turn_pct": round(100.0 * float(len(touched_turns)) / total_turns, 2),
        "est_tokens_row": round(used_tok_row, 0),
        "token_row_pct": round(100.0 * used_tok_row / max(tot_tok_row, 1.0), 2),
        "est_tokens_turn_joint": round(used_tok_turn, 0),
        "token_turn_joint_pct": round(100.0 * used_tok_turn / max(tot_tok_turn, 1.0), 2),
    }


def nested_url_cv_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    X_dv: np.ndarray,
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, Any], np.ndarray],
    param_grid: list[Any] | tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray, list[Any], Any]:
    """True Nested URL 5-fold CV: inner 4-fold tunes hyperparam, outer fold evaluates strictly OOS.

    Returns (oof_probs, dev_probs, outer_selected_params, full_selected_param).
    fit_predict_fn(X_fit, y_fit, X_eval, param) -> probs (len(X_eval), 3).
    """
    X_tr = np.nan_to_num(np.asarray(X_tr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X_dv = np.nan_to_num(np.asarray(X_dv, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = np.asarray(y_tr, dtype=int)
    folds = np.asarray(folds, dtype=int)
    uniq_folds = sorted(np.unique(folds))

    oof_probs = np.zeros((len(y_tr), 3), dtype=np.float64)
    outer_params: list[Any] = []

    for fd in uniq_folds:
        outer_tr_m = folds != fd
        outer_va_m = folds == fd
        inner_folds = sorted(np.unique(folds[outer_tr_m]))

        if len(param_grid) == 1:
            best_p = param_grid[0]
        else:
            best_p = param_grid[0]
            best_score = -1.0
            X_ot, y_ot, f_ot = X_tr[outer_tr_m], y_tr[outer_tr_m], folds[outer_tr_m]
            for param in param_grid:
                inner_oof = np.zeros((len(y_ot), 3), dtype=np.float64)
                for ifd in inner_folds:
                    itr = f_ot != ifd
                    iva = f_ot == ifd
                    inner_oof[iva] = fit_predict_fn(X_ot[itr], y_ot[itr], X_ot[iva], param)
                score = macro_f1_idx(y_ot, inner_oof.argmax(axis=1))
                if score > best_score:
                    best_score = score
                    best_p = param

        outer_params.append(best_p)
        oof_probs[outer_va_m] = fit_predict_fn(X_tr[outer_tr_m], y_tr[outer_tr_m], X_tr[outer_va_m], best_p)

    # Full-train fit for zero-shot Dev prediction: choose param strictly on 5-fold Train OOF Macro-F1
    if len(param_grid) == 1:
        full_best_p = param_grid[0]
    else:
        full_best_p = param_grid[0]
        full_best_score = -1.0
        for param in param_grid:
            p_oof = np.zeros((len(y_tr), 3), dtype=np.float64)
            for fd in uniq_folds:
                tr_m = folds != fd
                va_m = folds == fd
                p_oof[va_m] = fit_predict_fn(X_tr[tr_m], y_tr[tr_m], X_tr[va_m], param)
            score = macro_f1_idx(y_tr, p_oof.argmax(axis=1))
            if score > full_best_score:
                full_best_score = score
                full_best_p = param

    dev_probs = fit_predict_fn(X_tr, y_tr, X_dv, full_best_p)
    return oof_probs, dev_probs, outer_params, full_best_p


def compute_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-12)


def apply_holm(pvals: list[float]) -> list[float]:
    return [float(x) for x in holm_bonferroni(pvals)]
