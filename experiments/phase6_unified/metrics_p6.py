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

from config_p6 import (  # noqa: E402
    DECODE_TO_PREFILL_WEIGHT,
    LLAMA_ALL35_SUFFIX_TOKENS_PER_ROW,
    LLAMA_ALL_N_CONCEPTS,
    LLAMA_MEASURED_DEV_SEC_ALL35,
    LLAMA_MEASURED_TRAIN_SEC_ALL35,
    LLAMA_PREFIX_TIME_SHARE,
    LLAMA_RCN_N_CONCEPTS,
    LLAMA_RCN_SUFFIX_TOKENS_PER_ROW,
)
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


def compute_measured_routing_cost(
    df: pd.DataFrame,
    route_mask: np.ndarray,
    qwen_turn_costs: pd.DataFrame | None = None,
    concepts_df: pd.DataFrame | None = None,
    uses_llama: bool = False,
    llama_n_concepts: int = LLAMA_RCN_N_CONCEPTS,
    decode_weight: float = DECODE_TO_PREFILL_WEIGHT,
    llama_sec_per_row_all35: float | None = None,
) -> dict[str, Any]:
    """Compute measured multi-mode Dual-LLM routing cost alongside legacy 3-axis proxy.

    Separates:
      1. Qwen3.5-9B turn-level autoregressive JSON generation (exact prompt, completion, 4:1 weighted, latency_ms)
      2. Llama-3.1-8B row-level shared-prefix KV cache + batched concept suffixes (0 generation tokens)
      3. Combined LLM stack cost % (relative to 100% of that target's LLM stack; Base Encoder overhead NOT zeroed)
    """
    out = compute_3axis_cost(df, route_mask)
    m = np.asarray(route_mask, dtype=bool)
    n_rows = len(df)
    turns = df["turn_key"].astype(str).to_numpy()
    uniq_turns = pd.Index(np.unique(turns))
    touched_turns = pd.Index(np.unique(turns[m])) if m.any() else pd.Index([])

    # 1. Qwen3.5-9B measured turn-level costs
    q_pt_used = q_ct_used = q_tot_used = q_w_used = q_lat_used = 0.0
    q_pt_full = q_ct_full = q_tot_full = q_w_full = q_lat_full = 0.0
    if qwen_turn_costs is not None:
        all_q = qwen_turn_costs.loc[uniq_turns]
        q_pt_full = float(all_q["prompt_tokens"].sum())
        q_ct_full = float(all_q["completion_tokens"].sum())
        q_tot_full = q_pt_full + q_ct_full
        q_w_full = q_pt_full + decode_weight * q_ct_full
        q_lat_full = float(all_q["latency_ms"].sum()) / 1000.0
        if len(touched_turns) > 0:
            sel_q = qwen_turn_costs.loc[touched_turns]
            q_pt_used = float(sel_q["prompt_tokens"].sum())
            q_ct_used = float(sel_q["completion_tokens"].sum())
            q_tot_used = q_pt_used + q_ct_used
            q_w_used = q_pt_used + decode_weight * q_ct_used
            q_lat_used = float(sel_q["latency_ms"].sum()) / 1000.0

    # 2. Llama-3.1-8B row-level shared-prefix KV cache + batched concept suffixes (0 decode tokens)
    l_rows_used = 0
    l_pre_used = l_suf_used = l_fwd_used = 0.0
    l_pre_full = l_suf_full = l_fwd_full = 0.0
    l_sec_all35_used = l_sec_rcn_used = 0.0
    if uses_llama and concepts_df is not None:
        if len(concepts_df) != n_rows:
            raise ValueError(f"concepts_df length {len(concepts_df)} != df length {n_rows}")
        suf_per_row = (
            LLAMA_RCN_SUFFIX_TOKENS_PER_ROW
            if llama_n_concepts == LLAMA_RCN_N_CONCEPTS
            else (
                LLAMA_ALL35_SUFFIX_TOKENS_PER_ROW
                if llama_n_concepts == LLAMA_ALL_N_CONCEPTS
                else LLAMA_ALL35_SUFFIX_TOKENS_PER_ROW * (llama_n_concepts / float(LLAMA_ALL_N_CONCEPTS))
            )
        )
        pref_arr = concepts_df["prefix_tokens"].to_numpy(dtype=np.float64)
        l_rows_used = int(m.sum())
        l_pre_full = float(pref_arr.sum())
        l_suf_full = float(n_rows) * suf_per_row
        l_fwd_full = l_pre_full + l_suf_full
        l_pre_used = float(pref_arr[m].sum())
        l_suf_used = float(l_rows_used) * suf_per_row
        l_fwd_used = l_pre_used + l_suf_used
        sec_per_row = llama_sec_per_row_all35
        if sec_per_row is None:
            sec_per_row = (
                LLAMA_MEASURED_DEV_SEC_ALL35 / 308.0
                if n_rows <= 400
                else LLAMA_MEASURED_TRAIN_SEC_ALL35 / 3448.0
            )
        l_sec_all35_used = float(l_rows_used) * float(sec_per_row)
        scale = LLAMA_PREFIX_TIME_SHARE + (1.0 - LLAMA_PREFIX_TIME_SHARE) * (
            llama_n_concepts / float(LLAMA_ALL_N_CONCEPTS)
        )
        l_sec_rcn_used = l_sec_all35_used * scale

    # 3. Combined LLM stack (Qwen + Llama if used; excludes fixed Base Encoder forward cost)
    comb_raw_used = q_tot_used + l_fwd_used
    comb_raw_full = q_tot_full + l_fwd_full
    comb_w_used = q_w_used + l_fwd_used
    comb_w_full = q_w_full + l_fwd_full
    comb_w_pct = round(100.0 * comb_w_used / max(comb_w_full, 1.0), 2) if comb_w_full > 0 else 0.0

    out.update({
        "uses_llama": int(bool(uses_llama)),
        "qwen_prompt_tokens": round(q_pt_used, 0),
        "qwen_prompt_tok_pct": round(100.0 * q_pt_used / max(q_pt_full, 1.0), 2) if q_pt_full > 0 else 0.0,
        "qwen_completion_tokens": round(q_ct_used, 0),
        "qwen_comp_tok_pct": round(100.0 * q_ct_used / max(q_ct_full, 1.0), 2) if q_ct_full > 0 else 0.0,
        "qwen_total_tokens": round(q_tot_used, 0),
        "qwen_total_tok_pct": round(100.0 * q_tot_used / max(q_tot_full, 1.0), 2) if q_tot_full > 0 else 0.0,
        "qwen_weighted_4to1_tokens": round(q_w_used, 0),
        "qwen_weighted_4to1_pct": round(100.0 * q_w_used / max(q_w_full, 1.0), 2) if q_w_full > 0 else 0.0,
        "qwen_latency_s": round(q_lat_used, 2),
        "qwen_latency_pct": round(100.0 * q_lat_used / max(q_lat_full, 1.0), 2) if q_lat_full > 0 else 0.0,
        "llama_routed_rows": l_rows_used,
        "llama_prefix_tokens": round(l_pre_used, 0),
        "llama_prefix_tok_pct": round(100.0 * l_pre_used / max(l_pre_full, 1.0), 2) if l_pre_full > 0 else 0.0,
        "llama_suffix_tokens": round(l_suf_used, 0),
        "llama_total_fwd_tokens": round(l_fwd_used, 0),
        "llama_fwd_tok_pct": round(100.0 * l_fwd_used / max(l_fwd_full, 1.0), 2) if l_fwd_full > 0 else 0.0,
        "llama_est_gpu_sec_all35": round(l_sec_all35_used, 2),
        "llama_est_gpu_sec_rcn16": round(l_sec_rcn_used, 2),
        "combined_raw_tokens": round(comb_raw_used, 0),
        "combined_raw_tok_pct": round(100.0 * comb_raw_used / max(comb_raw_full, 1.0), 2) if comb_raw_full > 0 else 0.0,
        "combined_weighted_tokens": round(comb_w_used, 0),
        "combined_weighted_tok_pct": comb_w_pct,
        "effective_llm_saving_pct": round(100.0 - comb_w_pct, 2) if comb_w_full > 0 else 0.0,
    })
    return out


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
