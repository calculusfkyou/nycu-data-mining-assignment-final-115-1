"""Track 3: Macro-F1-aware utility routing & end-to-end Router -> Stacking (weak base & strong encoder SG43+D0)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config_p6 import (  # noqa: E402
    ALPHA_MARG_F1_GRID,
    BUDGETS,
    CACHE_P6_DIR,
    DECODE_TO_PREFILL_WEIGHT,
    LABEL_TO_IDX,
    LLAMA_ALL35_SUFFIX_TOKENS_PER_ROW,
    LLAMA_ALL_N_CONCEPTS,
    LLAMA_MEASURED_DEV_SEC_ALL35,
    LLAMA_MEASURED_TRAIN_SEC_ALL35,
    LLAMA_PREFIX_TIME_SHARE,
    LLAMA_RCN_N_CONCEPTS,
    LLAMA_RCN_SUFFIX_TOKENS_PER_ROW,
    LR_C_GRID,
    N_TIE_TRIALS,
    OUT_P6_DIR,
    RCN_COLS,
    SEED,
    ensure_p6_dirs,
)
from data_loader import UnifiedData, load_unified_data  # noqa: E402
from metrics_p6 import compute_ece, compute_measured_routing_cost, nested_url_cv_fit_predict  # noqa: E402
from sibling_features import (  # noqa: E402
    build_base_features,
    build_evidence_features_clean,
    build_sibling_relative_evidence,
)
from common_em import mixed_turn_breakdown, same_turn_breakdown  # noqa: E402
from utility_router import DEFAULT_ROUTER_FEATURES, assert_zero_gt_features, select_budget_mask  # noqa: E402


def _lr_fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, c_val: float) -> np.ndarray:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=float(c_val), max_iter=2000, solver="lbfgs"))
    pipe.fit(X_fit, y_fit)
    return pipe.predict_proba(X_eval)


STRONG_ENC_ROUTER_FEATURES = [
    "enc_inv_max_prob",
    "enc_entropy",
    "enc_inv_margin",
    "sg43_d0_jsd",
    "sg43_d0_disagree",
    "p_enc_cnr",
    "turn_best_sent_collision",
    "neg_sem_exclusive_gap",
    "is_strict_multi",
    "is_hard_qtype",
    "answer_words",
]


def _jsd_two(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1.0)
    q = np.clip(q, 1e-9, 1.0)
    m = 0.5 * (p + q)
    return 0.5 * (np.sum(p * np.log(p / m), axis=1) + np.sum(q * np.log(q / m), axis=1))


def _build_strong_enc_router_features(
    p_sg43: np.ndarray,
    p_d0: np.ndarray,
    sigs: dict[str, np.ndarray],
) -> pd.DataFrame:
    p_avg = 0.5 * (p_sg43 + p_d0)
    p_s = np.sort(p_avg, axis=1)
    max_p = p_s[:, -1]
    margin = p_s[:, -1] - p_s[:, -2]
    ent = -np.sum(np.clip(p_avg, 1e-9, 1.0) * np.log(np.clip(p_avg, 1e-9, 1.0)), axis=1)
    feat = pd.DataFrame({
        "enc_inv_max_prob": 1.0 - max_p,
        "enc_entropy": ent,
        "enc_inv_margin": 1.0 - margin,
        "sg43_d0_jsd": _jsd_two(p_sg43, p_d0),
        "sg43_d0_disagree": (p_sg43.argmax(1) != p_d0.argmax(1)).astype(float),
        "p_enc_cnr": p_avg[:, 2],
        "turn_best_sent_collision": sigs["turn_best_sent_collision"],
        "neg_sem_exclusive_gap": sigs["neg_sem_exclusive_gap"],
        "is_strict_multi": sigs["is_strict_multi"],
        "is_hard_qtype": sigs["is_hard_qtype"],
        "answer_words": sigs["answer_words"],
    })
    assert_zero_gt_features(list(feat.columns))
    return feat


def _fit_dual_lr_utility(
    X_fit: np.ndarray,
    outcome_fit: np.ndarray,
    y_fit: np.ndarray,
    weighted: bool = False,
    c_reg: float = 0.5,
) -> tuple[StandardScaler, LogisticRegression | float, LogisticRegression | float]:
    sc = StandardScaler()
    Xs = sc.fit_transform(np.nan_to_num(X_fit, nan=0.0))
    if weighted:
        cnt = np.bincount(y_fit, minlength=3).astype(float)
        cw = len(y_fit) / np.maximum(3.0 * cnt, 1.0)
        sw = cw[y_fit]
    else:
        sw = np.ones(len(y_fit), dtype=float)

    y_r = (outcome_fit == 1).astype(int)
    y_h = (outcome_fit == -1).astype(int)
    if len(np.unique(y_r)) > 1:
        cr = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
        cr.fit(Xs, y_r, sample_weight=sw)
        mr: LogisticRegression | float = cr
    else:
        mr = float(y_r.mean())
    if len(np.unique(y_h)) > 1:
        ch = LogisticRegression(C=c_reg, max_iter=1000, solver="lbfgs")
        ch.fit(Xs, y_h, sample_weight=sw)
        mh: LogisticRegression | float = ch
    else:
        mh = float(y_h.mean())
    return sc, mr, mh


def _predict_dual_lr_utility(
    model: tuple[StandardScaler, LogisticRegression | float, LogisticRegression | float],
    X_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc, mr, mh = model
    Xs = sc.transform(np.nan_to_num(X_ev, nan=0.0))
    pr = np.full(len(X_ev), mr) if isinstance(mr, float) else mr.predict_proba(Xs)[:, 1]
    ph = np.full(len(X_ev), mh) if isinstance(mh, float) else mh.predict_proba(Xs)[:, 1]
    return pr, ph, pr - ph


def _cross_fit_routers(
    feat_tr: pd.DataFrame,
    feat_dv: pd.DataFrame,
    outcome_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    p_base_tr: np.ndarray,
    p_base_dv: np.ndarray,
    p_tgt_tr: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]], float]:
    """Fit u_acc, u_f1_sw, and u_marg_f1 strictly on Train URL 5-fold OOF -> zero-shot Dev."""
    assert_zero_gt_features(list(feat_tr.columns))
    assert_zero_gt_features(list(feat_dv.columns))
    cols = list(feat_tr.columns)
    X_tr = feat_tr[cols].to_numpy(float)
    X_dv = feat_dv[cols].to_numpy(float)
    uniq_f = sorted(np.unique(folds))

    oof_acc = np.zeros(len(y_tr), dtype=float)
    oof_sw = np.zeros(len(y_tr), dtype=float)
    for fd in uniq_f:
        tm, vm = folds != fd, folds == fd
        m_acc = _fit_dual_lr_utility(X_tr[tm], outcome_tr[tm], y_tr[tm], weighted=False)
        m_sw = _fit_dual_lr_utility(X_tr[tm], outcome_tr[tm], y_tr[tm], weighted=True)
        _, _, oof_acc[vm] = _predict_dual_lr_utility(m_acc, X_tr[vm])
        _, _, oof_sw[vm] = _predict_dual_lr_utility(m_sw, X_tr[vm])

    m_acc_full = _fit_dual_lr_utility(X_tr, outcome_tr, y_tr, weighted=False)
    m_sw_full = _fit_dual_lr_utility(X_tr, outcome_tr, y_tr, weighted=True)
    _, _, dv_acc = _predict_dual_lr_utility(m_acc_full, X_dv)
    _, _, dv_sw = _predict_dual_lr_utility(m_sw_full, X_dv)

    # Select alpha for u_marg_f1 strictly on Train OOF Macro-F1 AUC over budgets {10,20,25,30%}
    base_pred_tr = p_base_tr.argmax(1)
    tgt_pred_tr = p_tgt_tr.argmax(1)
    w_tr = 1.0 * p_base_tr[:, 2] + 0.5 * p_base_tr[:, 0]
    w_dv = 1.0 * p_base_dv[:, 2] + 0.5 * p_base_dv[:, 0]

    best_alpha = 0.0
    best_auc = -1.0
    for alpha in ALPHA_MARG_F1_GRID:
        sc_a = oof_acc * (1.0 + alpha * w_tr)
        f1s = []
        for b in (0.10, 0.20, 0.25, 0.30):
            mk = select_budget_mask(sc_a, b, level="row")
            pr = np.where(mk, tgt_pred_tr, base_pred_tr)
            f1s.append(float(f1_score(y_tr, pr, labels=[0, 1, 2], average="macro", zero_division=0)))
        if np.mean(f1s) > best_auc:
            best_auc = float(np.mean(f1s))
            best_alpha = float(alpha)

    # Also test u_marg_f1 on top of weighted u_f1_sw (no tuning — fixed alpha=best_alpha)
    oof_marg = oof_acc * (1.0 + best_alpha * w_tr)
    dv_marg = dv_acc * (1.0 + best_alpha * w_dv)

    # Extract standardized coefficients
    w_rows: list[dict[str, Any]] = []
    for rtype, mod in (("u_acc", m_acc_full), ("u_f1_sw", m_sw_full)):
        _, mr, mh = mod
        cr = np.zeros(len(cols)) if isinstance(mr, float) else mr.coef_[0]
        ch = np.zeros(len(cols)) if isinstance(mh, float) else mh.coef_[0]
        for f, r_c, h_c in zip(cols, cr, ch):
            w_rows.append({
                "router_type": rtype,
                "feature": f,
                "beta_rescue": round(float(r_c), 5),
                "beta_harm": round(float(h_c), 5),
                "beta_net": round(float(r_c - h_c), 5),
            })

    return (
        {"u_acc": oof_acc, "u_f1_sw": oof_sw, "u_marg_f1": oof_marg},
        {"u_acc": dv_acc, "u_f1_sw": dv_sw, "u_marg_f1": dv_marg},
        w_rows,
        best_alpha,
    )


def _select_alpha_marg_f1(
    acc_scores: np.ndarray,
    w_vec: np.ndarray,
    base_pred: np.ndarray,
    tgt_pred: np.ndarray,
    y_vec: np.ndarray,
) -> float:
    best_alpha = 0.0
    best_auc = -1.0
    for alpha in ALPHA_MARG_F1_GRID:
        sc_a = acc_scores * (1.0 + alpha * w_vec)
        f1s = []
        for b in (0.10, 0.20, 0.25, 0.30):
            mk = select_budget_mask(sc_a, b, level="row")
            pr = np.where(mk, tgt_pred, base_pred)
            f1s.append(_fast_macro_f1(y_vec, pr))
        if np.mean(f1s) > best_auc:
            best_auc = float(np.mean(f1s))
            best_alpha = float(alpha)
    return best_alpha


def _cross_fit_routers_strict(
    feat_tr: pd.DataFrame,
    feat_dv: pd.DataFrame,
    y_tr: np.ndarray,
    folds: np.ndarray,
    p_base_tr: np.ndarray,
    p_base_dv: np.ndarray,
    p_tgt_tr_full: np.ndarray,
    X_tgt_tr: np.ndarray | None = None,
    tgt_fit_fn=None,
    tgt_param_grid: tuple | list = LR_C_GRID,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]], float, list[float]]:
    """Strictly outer-fold isolated u_acc, u_f1_sw, and u_marg_f1 routers.

    When (X_tgt_tr, tgt_fit_fn) are provided, the stacking target is refit strictly inside each
    outer training split `ot = folds != fd` via nested_url_cv_fit_predict so Fold-fd labels never
    enter the training outcomes or alpha selection for Fold-fd router scores.
    """
    assert_zero_gt_features(list(feat_tr.columns))
    assert_zero_gt_features(list(feat_dv.columns))
    cols = list(feat_tr.columns)
    X_tr = feat_tr[cols].to_numpy(float)
    X_dv = feat_dv[cols].to_numpy(float)
    y_tr = np.asarray(y_tr, dtype=int)
    folds = np.asarray(folds, dtype=int)
    uniq_f = sorted(np.unique(folds))

    base_pred_tr = p_base_tr.argmax(1)
    tgt_pred_tr_full = p_tgt_tr_full.argmax(1)
    outcome_full = np.where(
        (base_pred_tr != y_tr) & (tgt_pred_tr_full == y_tr),
        1,
        np.where((base_pred_tr == y_tr) & (tgt_pred_tr_full != y_tr), -1, 0),
    )

    w_tr = 1.0 * p_base_tr[:, 2] + 0.5 * p_base_tr[:, 0]
    w_dv = 1.0 * p_base_dv[:, 2] + 0.5 * p_base_dv[:, 0]

    oof_acc = np.zeros(len(y_tr), dtype=float)
    oof_sw = np.zeros(len(y_tr), dtype=float)
    oof_marg = np.zeros(len(y_tr), dtype=float)
    outer_alphas: list[float] = []

    for fd in uniq_f:
        tm, vm = folds != fd, folds == fd
        if X_tgt_tr is not None and tgt_fit_fn is not None:
            # Dummy 1-row eval array only to retrieve strictly isolated inner OOF on tm
            p_tgt_in_oof, _, _, _ = nested_url_cv_fit_predict(
                X_tgt_tr[tm], y_tr[tm], folds[tm], X_tgt_tr[vm], tgt_fit_fn, tgt_param_grid
            )
            tgt_pred_tm = p_tgt_in_oof.argmax(1)
        else:
            tgt_pred_tm = tgt_pred_tr_full[tm]

        out_tm = np.where(
            (base_pred_tr[tm] != y_tr[tm]) & (tgt_pred_tm == y_tr[tm]),
            1,
            np.where((base_pred_tr[tm] == y_tr[tm]) & (tgt_pred_tm != y_tr[tm]), -1, 0),
        )
        m_acc = _fit_dual_lr_utility(X_tr[tm], out_tm, y_tr[tm], weighted=False)
        m_sw = _fit_dual_lr_utility(X_tr[tm], out_tm, y_tr[tm], weighted=True)
        _, _, oof_acc[vm] = _predict_dual_lr_utility(m_acc, X_tr[vm])
        _, _, oof_sw[vm] = _predict_dual_lr_utility(m_sw, X_tr[vm])

        # Strictly nested alpha selection inside tm (inner 4-fold CV for u_acc scores)
        in_acc = np.zeros(int(tm.sum()), dtype=float)
        X_tm, y_tm, f_tm = X_tr[tm], y_tr[tm], folds[tm]
        for ifd in sorted(np.unique(f_tm)):
            itr, iva = f_tm != ifd, f_tm == ifd
            im_acc = _fit_dual_lr_utility(X_tm[itr], out_tm[itr], y_tm[itr], weighted=False)
            _, _, in_acc[iva] = _predict_dual_lr_utility(im_acc, X_tm[iva])
        alpha_fd = _select_alpha_marg_f1(in_acc, w_tr[tm], base_pred_tr[tm], tgt_pred_tm, y_tm)
        outer_alphas.append(alpha_fd)
        oof_marg[vm] = oof_acc[vm] * (1.0 + alpha_fd * w_tr[vm])

    m_acc_full = _fit_dual_lr_utility(X_tr, outcome_full, y_tr, weighted=False)
    m_sw_full = _fit_dual_lr_utility(X_tr, outcome_full, y_tr, weighted=True)
    _, _, dv_acc = _predict_dual_lr_utility(m_acc_full, X_dv)
    _, _, dv_sw = _predict_dual_lr_utility(m_sw_full, X_dv)

    full_alpha = _select_alpha_marg_f1(oof_acc, w_tr, base_pred_tr, tgt_pred_tr_full, y_tr)
    dv_marg = dv_acc * (1.0 + full_alpha * w_dv)

    w_rows: list[dict[str, Any]] = []
    for rtype, mod in (("u_acc", m_acc_full), ("u_f1_sw", m_sw_full)):
        _, mr, mh = mod
        cr = np.zeros(len(cols)) if isinstance(mr, float) else mr.coef_[0]
        ch = np.zeros(len(cols)) if isinstance(mh, float) else mh.coef_[0]
        for f, r_c, h_c in zip(cols, cr, ch):
            w_rows.append({
                "router_type": rtype,
                "feature": f,
                "beta_rescue": round(float(r_c), 5),
                "beta_harm": round(float(h_c), 5),
                "beta_net": round(float(r_c - h_c), 5),
            })

    return (
        {"u_acc": oof_acc, "u_f1_sw": oof_sw, "u_marg_f1": oof_marg},
        {"u_acc": dv_acc, "u_f1_sw": dv_sw, "u_marg_f1": dv_marg},
        w_rows,
        full_alpha,
        outer_alphas,
    )


def _df_turn_tmp(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "turn_key": df["turn_key"].to_numpy(),
        "clarity_label": df["gold_3class"].to_numpy(),
        "strict_same": df["strict_same"].to_numpy(),
        "strict_mixed": df["strict_mixed"].to_numpy(),
        "strict_mixed_two": df["strict_mixed_two"].to_numpy(),
    }, index=df.index)


def _eval_mask_full(
    df: pd.DataFrame,
    mask: np.ndarray,
    p_base_idx: np.ndarray,
    p_tgt_idx: np.ndarray,
    p_base_prob: np.ndarray | None,
    p_tgt_prob: np.ndarray | None,
    budget: float,
    router_name: str,
    regime: str,
    target_name: str,
    subset_name: str,
    level: str,
    qwen_turn_costs: pd.DataFrame | None = None,
    concepts_df: pd.DataFrame | None = None,
    uses_llama: bool = False,
    llama_sec_per_row_all35: float | None = None,
) -> dict[str, Any]:
    y = df["gold_3class_idx"].to_numpy(int)
    pr = np.where(mask, p_tgt_idx, p_base_idx)
    f1_pc = f1_score(y, pr, labels=[0, 1, 2], average=None, zero_division=0)
    mb = mixed_turn_breakdown(_df_turn_tmp(df), pr, "strict_mixed")
    sb = same_turn_breakdown(_df_turn_tmp(df), pr)
    c_b = p_base_idx == y
    c_n = pr == y
    resc = int((~c_b & c_n).sum())
    harm = int((c_b & ~c_n).sum())
    ece = np.nan
    if p_base_prob is not None and p_tgt_prob is not None:
        pb = np.where(mask[:, None], p_tgt_prob, p_base_prob)
        ece = compute_ece(pb, y, n_bins=10)
    c_meas = compute_measured_routing_cost(
        df,
        mask,
        qwen_turn_costs=qwen_turn_costs,
        concepts_df=concepts_df,
        uses_llama=uses_llama,
        llama_sec_per_row_all35=llama_sec_per_row_all35,
    )
    return {
        "regime": regime,
        "target": target_name,
        "eval_subset": subset_name,
        "level": level,
        "router": router_name,
        "budget": float(budget),
        "macro_f1": round(float(f1_pc.mean()), 4),
        "f1_cr": round(float(f1_pc[0]), 4),
        "f1_amb": round(float(f1_pc[1]), 4),
        "f1_cnr": round(float(f1_pc[2]), 4),
        "accuracy": round(float(c_n.mean()), 4),
        "ece_10": round(float(ece), 4) if np.isfinite(ece) else np.nan,
        "rescues": resc,
        "regressions": harm,
        "net_benefit": resc - harm,
        "mixed_exact": int(mb["exact"]),
        "mixed_n": int(mb["n"]),
        "same_false_div": int(sb["same_false_div"]),
        "same_n": int(sb["n"]),
        **c_meas,
    }


def _fast_macro_f1(y: np.ndarray, pr: np.ndarray) -> float:
    """Exact 3-class macro-F1 using bincount (~250x faster than sklearn.metrics.f1_score)."""
    cm = np.bincount(y * 3 + pr, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    denom = (cm.sum(axis=1) + cm.sum(axis=0)).astype(np.float64)
    f1 = np.where(denom > 0, 2.0 * tp / denom, 0.0)
    return float(f1.mean())


def _eval_random_baseline(
    df: pd.DataFrame,
    p_base_idx: np.ndarray,
    p_tgt_idx: np.ndarray,
    budget: float,
    regime: str,
    target_name: str,
    subset_name: str,
    n_trials: int = 200,
    qwen_turn_costs: pd.DataFrame | None = None,
    concepts_df: pd.DataFrame | None = None,
    uses_llama: bool = False,
    llama_sec_per_row_all35: float | None = None,
) -> dict[str, Any]:
    y = df["gold_3class_idx"].to_numpy(int)
    n = len(df)
    k = 0 if budget <= 0 else (n if budget >= 1 else max(1, int(round(n * budget))))
    rng = np.random.default_rng(SEED)
    turns_cat = pd.Categorical(df["turn_key"].astype(str))
    turn_codes = turns_cat.codes
    turn_names = turns_cat.categories
    n_turns = len(turn_names)
    q_w = df["interview_question"].fillna("").astype(str).map(lambda s: len(s.split())).to_numpy(float)
    a_w = df["interview_answer"].fillna("").astype(str).map(lambda s: len(s.split())).to_numpy(float)
    row_toks = np.round((q_w + a_w) * 1.35 + 120.0, 1)
    turn_toks = np.zeros(n_turns, dtype=float)
    for tc, rt in zip(turn_codes, row_toks):
        if turn_toks[tc] == 0.0:
            turn_toks[tc] = rt
    tot_tok_turn = max(float(turn_toks.sum()), 1.0)

    # Precompute measured turn-level Qwen arrays
    q_pt_arr = np.zeros(n_turns, dtype=float)
    q_ct_arr = np.zeros(n_turns, dtype=float)
    q_tot_arr = np.zeros(n_turns, dtype=float)
    q_wt_arr = np.zeros(n_turns, dtype=float)
    q_lat_arr = np.zeros(n_turns, dtype=float)
    if qwen_turn_costs is not None:
        aq = qwen_turn_costs.loc[turn_names]
        q_pt_arr = aq["prompt_tokens"].to_numpy(float)
        q_ct_arr = aq["completion_tokens"].to_numpy(float)
        q_tot_arr = q_pt_arr + q_ct_arr
        q_wt_arr = q_pt_arr + DECODE_TO_PREFILL_WEIGHT * q_ct_arr
        q_lat_arr = aq["latency_ms"].to_numpy(float) / 1000.0
    q_pt_full = float(q_pt_arr.sum())
    q_ct_full = float(q_ct_arr.sum())
    q_tot_full = float(q_tot_arr.sum())
    q_wt_full = float(q_wt_arr.sum())
    q_lat_full = float(q_lat_arr.sum())

    # Precompute measured row-level Llama arrays
    l_pre_arr = np.zeros(n, dtype=float)
    l_suf_arr = np.zeros(n, dtype=float)
    l_fwd_arr = np.zeros(n, dtype=float)
    if uses_llama and concepts_df is not None:
        l_pre_arr = concepts_df["prefix_tokens"].to_numpy(float)
        l_suf_arr = np.full(n, LLAMA_RCN_SUFFIX_TOKENS_PER_ROW, dtype=float)
        l_fwd_arr = l_pre_arr + l_suf_arr
    l_pre_full = float(l_pre_arr.sum())
    l_fwd_full = float(l_fwd_arr.sum())
    comb_raw_full = q_tot_full + l_fwd_full
    comb_wt_full = q_wt_full + l_fwd_full
    sec_per_row = llama_sec_per_row_all35 if llama_sec_per_row_all35 is not None else (
        LLAMA_MEASURED_DEV_SEC_ALL35 / 308.0 if n <= 400 else LLAMA_MEASURED_TRAIN_SEC_ALL35 / 3448.0
    )
    l_scale = LLAMA_PREFIX_TIME_SHARE + (1.0 - LLAMA_PREFIX_TIME_SHARE) * (LLAMA_RCN_N_CONCEPTS / float(LLAMA_ALL_N_CONCEPTS))

    f1s, nets, row_pcts, turn_pcts, tok_pcts = [], [], [], [], []
    q_pt_pcts, q_ct_pcts, q_tot_pcts, q_wt_pcts, q_lat_pcts = [], [], [], [], []
    l_pre_pcts, l_fwd_pcts, c_raw_pcts, c_wt_pcts = [], [], [], []
    c_b = p_base_idx == y
    for _ in range(n_trials):
        mk = np.zeros(n, dtype=bool)
        if k > 0:
            mk[rng.choice(n, size=k, replace=False)] = True
        pr = np.where(mk, p_tgt_idx, p_base_idx)
        f1s.append(_fast_macro_f1(y, pr))
        c_n = pr == y
        nets.append(int((~c_b & c_n).sum() - (c_b & ~c_n).sum()))
        if k == 0 or k == n:
            pct = 100.0 * k / n
            row_pcts.append(pct)
            turn_pcts.append(pct)
            tok_pcts.append(pct)
            q_pt_pcts.append(pct if q_pt_full > 0 else 0.0)
            q_ct_pcts.append(pct if q_ct_full > 0 else 0.0)
            q_tot_pcts.append(pct if q_tot_full > 0 else 0.0)
            q_wt_pcts.append(pct if q_wt_full > 0 else 0.0)
            q_lat_pcts.append(pct if q_lat_full > 0 else 0.0)
            l_pre_pcts.append(pct if l_pre_full > 0 else 0.0)
            l_fwd_pcts.append(pct if l_fwd_full > 0 else 0.0)
            c_raw_pcts.append(pct if comb_raw_full > 0 else 0.0)
            c_wt_pcts.append(pct if comb_wt_full > 0 else 0.0)
        else:
            touched = np.unique(turn_codes[mk])
            row_pcts.append(100.0 * k / n)
            turn_pcts.append(100.0 * len(touched) / max(n_turns, 1))
            tok_pcts.append(100.0 * float(turn_toks[touched].sum()) / tot_tok_turn)
            q_pt_u = float(q_pt_arr[touched].sum())
            q_ct_u = float(q_ct_arr[touched].sum())
            q_tot_u = float(q_tot_arr[touched].sum())
            q_wt_u = float(q_wt_arr[touched].sum())
            q_lat_u = float(q_lat_arr[touched].sum())
            l_pre_u = float(l_pre_arr[mk].sum())
            l_fwd_u = float(l_fwd_arr[mk].sum())
            q_pt_pcts.append(100.0 * q_pt_u / max(q_pt_full, 1.0) if q_pt_full > 0 else 0.0)
            q_ct_pcts.append(100.0 * q_ct_u / max(q_ct_full, 1.0) if q_ct_full > 0 else 0.0)
            q_tot_pcts.append(100.0 * q_tot_u / max(q_tot_full, 1.0) if q_tot_full > 0 else 0.0)
            q_wt_pcts.append(100.0 * q_wt_u / max(q_wt_full, 1.0) if q_wt_full > 0 else 0.0)
            q_lat_pcts.append(100.0 * q_lat_u / max(q_lat_full, 1.0) if q_lat_full > 0 else 0.0)
            l_pre_pcts.append(100.0 * l_pre_u / max(l_pre_full, 1.0) if l_pre_full > 0 else 0.0)
            l_fwd_pcts.append(100.0 * l_fwd_u / max(l_fwd_full, 1.0) if l_fwd_full > 0 else 0.0)
            c_raw_pcts.append(100.0 * (q_tot_u + l_fwd_u) / max(comb_raw_full, 1.0) if comb_raw_full > 0 else 0.0)
            c_wt_pcts.append(100.0 * (q_wt_u + l_fwd_u) / max(comb_wt_full, 1.0) if comb_wt_full > 0 else 0.0)
    c_wt_m = round(float(np.mean(c_wt_pcts)), 2)
    return {
        "regime": regime,
        "target": target_name,
        "eval_subset": subset_name,
        "level": "row",
        "router": "random_200seed",
        "budget": float(budget),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "f1_cr": np.nan, "f1_amb": np.nan, "f1_cnr": np.nan,
        "accuracy": np.nan, "ece_10": np.nan,
        "rescues": np.nan, "regressions": np.nan,
        "net_benefit": round(float(np.mean(nets)), 2),
        "mixed_exact": np.nan, "mixed_n": np.nan,
        "same_false_div": np.nan, "same_n": np.nan,
        "routed_rows": k, "row_pct": round(float(np.mean(row_pcts)), 2),
        "routed_turns": np.nan, "total_turns": int(n_turns),
        "turn_pct": round(float(np.mean(turn_pcts)), 2),
        "est_tokens_row": np.nan, "token_row_pct": np.nan,
        "est_tokens_turn_joint": np.nan, "token_turn_joint_pct": round(float(np.mean(tok_pcts)), 2),
        "uses_llama": int(bool(uses_llama)),
        "qwen_prompt_tokens": np.nan, "qwen_prompt_tok_pct": round(float(np.mean(q_pt_pcts)), 2),
        "qwen_completion_tokens": np.nan, "qwen_comp_tok_pct": round(float(np.mean(q_ct_pcts)), 2),
        "qwen_total_tokens": np.nan, "qwen_total_tok_pct": round(float(np.mean(q_tot_pcts)), 2),
        "qwen_weighted_4to1_tokens": np.nan, "qwen_weighted_4to1_pct": round(float(np.mean(q_wt_pcts)), 2),
        "qwen_latency_s": np.nan, "qwen_latency_pct": round(float(np.mean(q_lat_pcts)), 2),
        "llama_routed_rows": k if uses_llama else 0,
        "llama_prefix_tokens": np.nan, "llama_prefix_tok_pct": round(float(np.mean(l_pre_pcts)), 2),
        "llama_suffix_tokens": round(float(k * LLAMA_RCN_SUFFIX_TOKENS_PER_ROW), 0) if uses_llama else 0.0,
        "llama_total_fwd_tokens": np.nan, "llama_fwd_tok_pct": round(float(np.mean(l_fwd_pcts)), 2),
        "llama_est_gpu_sec_all35": round(float(k * sec_per_row), 2) if uses_llama else 0.0,
        "llama_est_gpu_sec_rcn16": round(float(k * sec_per_row * l_scale), 2) if uses_llama else 0.0,
        "combined_raw_tokens": np.nan, "combined_raw_tok_pct": round(float(np.mean(c_raw_pcts)), 2),
        "combined_weighted_tokens": np.nan, "combined_weighted_tok_pct": c_wt_m,
        "effective_llm_saving_pct": round(100.0 - c_wt_m, 2) if comb_wt_full > 0 else 0.0,
    }


def _eval_tie_aware_signal(
    df: pd.DataFrame,
    scores: np.ndarray,
    p_base_idx: np.ndarray,
    p_tgt_idx: np.ndarray,
    p_base_prob: np.ndarray | None,
    p_tgt_prob: np.ndarray | None,
    budget: float,
    router_name: str,
    regime: str,
    target_name: str,
    subset_name: str,
    qwen_turn_costs: pd.DataFrame | None = None,
    concepts_df: pd.DataFrame | None = None,
    uses_llama: bool = False,
    llama_sec_per_row_all35: float | None = None,
) -> dict[str, Any]:
    """Check if ties cross cutoff; if so average over N_TIE_TRIALS random tie breaks."""
    n = len(df)
    k = 0 if budget <= 0 else (n if budget >= 1 else max(1, int(round(n * budget))))
    if k == 0 or k == n:
        mk = np.zeros(n, dtype=bool) if k == 0 else np.ones(n, dtype=bool)
        return _eval_mask_full(
            df, mk, p_base_idx, p_tgt_idx, p_base_prob, p_tgt_prob, budget, router_name, regime, target_name, subset_name, "row",
            qwen_turn_costs=qwen_turn_costs, concepts_df=concepts_df, uses_llama=uses_llama, llama_sec_per_row_all35=llama_sec_per_row_all35,
        )
    s_sorted = np.sort(scores)[::-1]
    cutoff = s_sorted[k - 1]
    n_above = int((scores > cutoff).sum())
    n_eq = int((scores == cutoff).sum())
    if n_above + n_eq == k:
        mk = scores >= cutoff
        return _eval_mask_full(
            df, mk, p_base_idx, p_tgt_idx, p_base_prob, p_tgt_prob, budget, router_name, regime, target_name, subset_name, "row",
            qwen_turn_costs=qwen_turn_costs, concepts_df=concepts_df, uses_llama=uses_llama, llama_sec_per_row_all35=llama_sec_per_row_all35,
        )
    # Random tie breaking across N_TIE_TRIALS
    rng = np.random.default_rng(SEED)
    above_idx = np.where(scores > cutoff)[0]
    eq_idx = np.where(scores == cutoff)[0]
    need = k - len(above_idx)
    y = df["gold_3class_idx"].to_numpy(int)
    c_b = p_base_idx == y
    f1s, nets, rcs, hms = [], [], [], []
    # Keep first trial cost proxy for turn/token metrics
    for t in range(N_TIE_TRIALS):
        pick = rng.choice(eq_idx, size=need, replace=False)
        mk = np.zeros(n, dtype=bool)
        mk[above_idx] = True
        mk[pick] = True
        pr = np.where(mk, p_tgt_idx, p_base_idx)
        f1s.append(_fast_macro_f1(y, pr))
        c_n = pr == y
        r = int((~c_b & c_n).sum())
        h = int((c_b & ~c_n).sum())
        rcs.append(r)
        hms.append(h)
        nets.append(r - h)
        if t == 0:
            rep = _eval_mask_full(
                df, mk, p_base_idx, p_tgt_idx, p_base_prob, p_tgt_prob, budget, router_name, regime, target_name, subset_name, "row_tie_avg",
                qwen_turn_costs=qwen_turn_costs, concepts_df=concepts_df, uses_llama=uses_llama, llama_sec_per_row_all35=llama_sec_per_row_all35,
            )
    rep["macro_f1"] = round(float(np.mean(f1s)), 4)
    rep["rescues"] = round(float(np.mean(rcs)), 2)
    rep["regressions"] = round(float(np.mean(hms)), 2)
    rep["net_benefit"] = round(float(np.mean(nets)), 2)
    return rep


def run_track3(data: UnifiedData | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_p6_dirs()
    if data is None:
        data = load_unified_data()

    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    y_dv = dv["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    disj_idx = np.flatnonzero(disj)
    dv_disj = dv.iloc[disj_idx].reset_index(drop=True)
    concepts_tr = data.concepts_tr
    concepts_dv = data.concepts_dv
    concepts_dj = data.concepts_dv.iloc[disj_idx].reset_index(drop=True)

    q_tr_ev = data.qwen_turn_costs["train_evid"]
    q_dv_ev = data.qwen_turn_costs["dev_evid"]
    q_dv_jg = data.qwen_turn_costs["dev_judge"]
    l_sec_tr = LLAMA_MEASURED_TRAIN_SEC_ALL35 / float(len(tr))
    l_sec_dv = LLAMA_MEASURED_DEV_SEC_ALL35 / float(len(dv))

    t1z = np.load(CACHE_P6_DIR / "t1_archc_probs.npz")
    t2z = np.load(CACHE_P6_DIR / "t2_unified_probs.npz")

    # Rebuild exact raw stacking feature matrices for strictly outer-fold isolated router training
    X_base_tr = build_base_features(tr, data.sigs_tr)
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_sib_ob_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, tr["p_cr__ensemble_raw"].to_numpy(float))
    X_s2_tr = np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_ob_tr])

    p_sg43_tr, p_sg43_dv = t2z["sg43_oof"], t2z["sg43_dev"]
    p_d0_tr, p_d0_dv = t2z["d0_oof"], t2z["d0_dev"]
    p_enc_tr, p_enc_dv = t2z["enc_avg_oof"], t2z["enc_avg_dev"]
    X_enc_tr = np.hstack([p_sg43_tr, p_d0_tr])
    X_rcn_tr = concepts_tr[RCN_COLS].to_numpy(np.float64)
    X_sib_enc_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, p_enc_tr[:, 0])
    X_es_enc_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_enc_tr])
    X_m9_tr = np.hstack([X_enc_tr, X_rcn_tr, X_es_enc_tr])

    # =========================================================================
    # REGIME A: Weak Base (internal_ensemble_raw) -> Arch C+Sibling vs Hard Override
    # =========================================================================
    p_base_a_tr = tr[["p_cr__ensemble_raw", "p_amb__ensemble_raw", "p_cnr__ensemble_raw"]].to_numpy(float)
    p_base_a_dv = dv[["p_cr__ensemble_raw", "p_amb__ensemble_raw", "p_cnr__ensemble_raw"]].to_numpy(float)
    p_ac_tr = t1z["archc_sib_lr_oof"]
    p_ac_dv = t1z["archc_sib_lr_dev"]
    p_ev_tr_idx = np.array([LABEL_TO_IDX[str(v)] for v in data.tr_evid["clarity_from_9class"]], dtype=int)
    p_ev_dv_idx = np.array([LABEL_TO_IDX[str(v)] for v in data.dv_evid["clarity_from_9class"]], dtype=int)
    p_jg_dv_idx = np.array([LABEL_TO_IDX[str(v)] for v in data.dv_judge["clarity_from_9class"]], dtype=int)

    feat_a_tr = pd.DataFrame({c: data.sigs_tr[c] for c in DEFAULT_ROUTER_FEATURES})
    feat_a_dv = pd.DataFrame({c: data.sigs_dv[c] for c in DEFAULT_ROUTER_FEATURES})
    assert_zero_gt_features(list(feat_a_tr.columns))

    base_a_tr_idx, base_a_dv_idx = p_base_a_tr.argmax(1), p_base_a_dv.argmax(1)
    ac_tr_idx, ac_dv_idx = p_ac_tr.argmax(1), p_ac_dv.argmax(1)
    out_a_tr_leaky = np.where((base_a_tr_idx != y_tr) & (ac_tr_idx == y_tr), 1, np.where((base_a_tr_idx == y_tr) & (ac_tr_idx != y_tr), -1, 0))

    # Strict outer-fold isolated routers for Regime A
    ra_oof, ra_dv, wa_rows, alpha_a, outer_alphas_a = _cross_fit_routers_strict(
        feat_a_tr, feat_a_dv, y_tr, folds, p_base_a_tr, p_base_a_dv, p_ac_tr,
        X_tgt_tr=X_s2_tr, tgt_fit_fn=_lr_fit_predict, tgt_param_grid=LR_C_GRID,
    )
    for r in wa_rows:
        r.update({
            "regime": "RegimeA_WeakBase_to_ArchCSib",
            "selected_alpha_marg_f1": alpha_a,
            "outer_alphas_marg_f1": str(outer_alphas_a),
        })

    # Add heuristics & oracle
    ra_scores_tr = {
        **ra_oof,
        "b9_vote_entropy": data.sigs_tr["b9_vote_entropy"],
        "entropy": data.sigs_tr["entropy"],
        "inv_margin": data.sigs_tr["inv_margin"],
        "turn_best_sent_collision": data.sigs_tr["turn_best_sent_collision"],
    }
    ra_scores_dv = {
        **ra_dv,
        "b9_vote_entropy": data.sigs_dv["b9_vote_entropy"],
        "entropy": data.sigs_dv["entropy"],
        "inv_margin": data.sigs_dv["inv_margin"],
        "turn_best_sent_collision": data.sigs_dv["turn_best_sent_collision"],
    }

    reg_a_rows: list[dict[str, Any]] = []
    # (tgt_nm, sname, df_s, pb_i, pt_i, pb_p, pt_p, sdict, ys, q_costs, c_df, uses_l, l_spr)
    targets_a = [
        ("A1_ArchC_Sibling_Stacking", "train_url5fold_oof", tr, base_a_tr_idx, ac_tr_idx, p_base_a_tr, p_ac_tr, ra_scores_tr, y_tr, q_tr_ev, None, False, None),
        ("A1_ArchC_Sibling_Stacking", "dev_all_308", dv, base_a_dv_idx, ac_dv_idx, p_base_a_dv, p_ac_dv, ra_scores_dv, y_dv, q_dv_ev, None, False, None),
        ("A1_ArchC_Sibling_Stacking", "dev_disjoint_190", dv_disj, base_a_dv_idx[disj], ac_dv_idx[disj], p_base_a_dv[disj], p_ac_dv[disj], {k: v[disj] for k, v in ra_scores_dv.items()}, y_dv[disj], q_dv_ev, None, False, None),
        ("A2_Exp3_Evidence_Override", "train_url5fold_oof", tr, base_a_tr_idx, p_ev_tr_idx, None, None, ra_scores_tr, y_tr, q_tr_ev, None, False, None),
        ("A2_Exp3_Evidence_Override", "dev_all_308", dv, base_a_dv_idx, p_ev_dv_idx, None, None, ra_scores_dv, y_dv, q_dv_ev, None, False, None),
        ("A2_Exp3_Evidence_Override", "dev_disjoint_190", dv_disj, base_a_dv_idx[disj], p_ev_dv_idx[disj], None, None, {k: v[disj] for k, v in ra_scores_dv.items()}, y_dv[disj], q_dv_ev, None, False, None),
        ("A3_Exp5_Judge_Override", "dev_all_308", dv, base_a_dv_idx, p_jg_dv_idx, None, None, ra_scores_dv, y_dv, q_dv_jg, None, False, None),
        ("A3_Exp5_Judge_Override", "dev_disjoint_190", dv_disj, base_a_dv_idx[disj], p_jg_dv_idx[disj], None, None, {k: v[disj] for k, v in ra_scores_dv.items()}, y_dv[disj], q_dv_jg, None, False, None),
    ]
    for tgt_nm, sname, df_s, pb_i, pt_i, pb_p, pt_p, sdict, ys, qc, cdf, ul, lspr in targets_a:
        oracle_sc = np.where((pb_i != ys) & (pt_i == ys), 1.0, np.where((pb_i == ys) & (pt_i != ys), -1.0, 0.0))
        ckw = dict(qwen_turn_costs=qc, concepts_df=cdf, uses_llama=ul, llama_sec_per_row_all35=lspr)
        for b in BUDGETS:
            reg_a_rows.append(_eval_random_baseline(df_s, pb_i, pt_i, b, "RegimeA_WeakBase", tgt_nm, sname, **ckw))
            reg_a_rows.append(_eval_tie_aware_signal(df_s, oracle_sc, pb_i, pt_i, pb_p, pt_p, b, "NON_DEPLOYABLE_ORACLE", "RegimeA_WeakBase", tgt_nm, sname, **ckw))
            for rnm, sc in sdict.items():
                if rnm == "turn_best_sent_collision":
                    reg_a_rows.append(_eval_tie_aware_signal(df_s, sc, pb_i, pt_i, pb_p, pt_p, b, rnm, "RegimeA_WeakBase", tgt_nm, sname, **ckw))
                else:
                    mk_r = select_budget_mask(sc, b, level="row")
                    reg_a_rows.append(_eval_mask_full(df_s, mk_r, pb_i, pt_i, pb_p, pt_p, b, rnm, "RegimeA_WeakBase", tgt_nm, sname, "row", **ckw))
                    if rnm in ("u_acc", "u_f1_sw", "u_marg_f1"):
                        mk_t = select_budget_mask(sc, b, turn_ids=df_s["turn_key"].to_numpy(), level="turn", agg="max")
                        reg_a_rows.append(_eval_mask_full(df_s, mk_t, pb_i, pt_i, pb_p, pt_p, b, rnm, "RegimeA_WeakBase", tgt_nm, sname, "turn", **ckw))

    df_reg_a = pd.DataFrame(reg_a_rows)
    df_reg_a.to_csv(OUT_P6_DIR / "t3_macro_f1_routing_curves.csv", index=False)

    # =========================================================================
    # REGIME B: Strong Encoder (SG43+D0 avg) -> Unified Stacking (M9) & Single-LLM (M8)
    # =========================================================================
    p_m8_tr, p_m8_dv = t2z["m8_enc_evid_oof"], t2z["m8_enc_evid_dev"]
    p_m9_tr, p_m9_dv = t2z["m9_unified_oof"], t2z["m9_unified_dev"]

    feat_b_tr = _build_strong_enc_router_features(p_sg43_tr, p_d0_tr, data.sigs_tr)
    feat_b_dv = _build_strong_enc_router_features(p_sg43_dv, p_d0_dv, data.sigs_dv)

    enc_tr_i, enc_dv_i = p_enc_tr.argmax(1), p_enc_dv.argmax(1)
    m9_tr_i, m9_dv_i = p_m9_tr.argmax(1), p_m9_dv.argmax(1)
    m8_tr_i, m8_dv_i = p_m8_tr.argmax(1), p_m8_dv.argmax(1)

    out_b_tr_leaky = np.where((enc_tr_i != y_tr) & (m9_tr_i == y_tr), 1, np.where((enc_tr_i == y_tr) & (m9_tr_i != y_tr), -1, 0))
    rb_oof, rb_dv, wb_rows, alpha_b, outer_alphas_b = _cross_fit_routers_strict(
        feat_b_tr, feat_b_dv, y_tr, folds, p_enc_tr, p_enc_dv, p_m9_tr,
        X_tgt_tr=X_m9_tr, tgt_fit_fn=_lr_fit_predict, tgt_param_grid=LR_C_GRID,
    )
    for r in wb_rows:
        r.update({
            "regime": "RegimeB_StrongEnc_to_M9Unified",
            "selected_alpha_marg_f1": alpha_b,
            "outer_alphas_marg_f1": str(outer_alphas_b),
        })

    rb_scores_tr = {
        **rb_oof,
        "enc_entropy": feat_b_tr["enc_entropy"].to_numpy(float),
        "enc_inv_margin": feat_b_tr["enc_inv_margin"].to_numpy(float),
        "sg43_d0_jsd": feat_b_tr["sg43_d0_jsd"].to_numpy(float),
        "turn_best_sent_collision": feat_b_tr["turn_best_sent_collision"].to_numpy(float),
    }
    rb_scores_dv = {
        **rb_dv,
        "enc_entropy": feat_b_dv["enc_entropy"].to_numpy(float),
        "enc_inv_margin": feat_b_dv["enc_inv_margin"].to_numpy(float),
        "sg43_d0_jsd": feat_b_dv["sg43_d0_jsd"].to_numpy(float),
        "turn_best_sent_collision": feat_b_dv["turn_best_sent_collision"].to_numpy(float),
    }

    reg_b_rows: list[dict[str, Any]] = []
    targets_b = [
        ("B1_M9_Unified_Stacking", "train_url5fold_oof", tr, enc_tr_i, m9_tr_i, p_enc_tr, p_m9_tr, rb_scores_tr, y_tr, q_tr_ev, concepts_tr, True, l_sec_tr),
        ("B1_M9_Unified_Stacking", "dev_all_308", dv, enc_dv_i, m9_dv_i, p_enc_dv, p_m9_dv, rb_scores_dv, y_dv, q_dv_ev, concepts_dv, True, l_sec_dv),
        ("B1_M9_Unified_Stacking", "dev_disjoint_190", dv_disj, enc_dv_i[disj], m9_dv_i[disj], p_enc_dv[disj], p_m9_dv[disj], {k: v[disj] for k, v in rb_scores_dv.items()}, y_dv[disj], q_dv_ev, concepts_dj, True, l_sec_dv),
        ("B2_M8_Enc_QwenEvid_SingleLLM", "train_url5fold_oof", tr, enc_tr_i, m8_tr_i, p_enc_tr, p_m8_tr, rb_scores_tr, y_tr, q_tr_ev, None, False, None),
        ("B2_M8_Enc_QwenEvid_SingleLLM", "dev_all_308", dv, enc_dv_i, m8_dv_i, p_enc_dv, p_m8_dv, rb_scores_dv, y_dv, q_dv_ev, None, False, None),
        ("B2_M8_Enc_QwenEvid_SingleLLM", "dev_disjoint_190", dv_disj, enc_dv_i[disj], m8_dv_i[disj], p_enc_dv[disj], p_m8_dv[disj], {k: v[disj] for k, v in rb_scores_dv.items()}, y_dv[disj], q_dv_ev, None, False, None),
    ]
    for tgt_nm, sname, df_s, pb_i, pt_i, pb_p, pt_p, sdict, ys, qc, cdf, ul, lspr in targets_b:
        oracle_sc = np.where((pb_i != ys) & (pt_i == ys), 1.0, np.where((pb_i == ys) & (pt_i != ys), -1.0, 0.0))
        ckw = dict(qwen_turn_costs=qc, concepts_df=cdf, uses_llama=ul, llama_sec_per_row_all35=lspr)
        for b in BUDGETS:
            reg_b_rows.append(_eval_random_baseline(df_s, pb_i, pt_i, b, "RegimeB_StrongEnc", tgt_nm, sname, **ckw))
            reg_b_rows.append(_eval_tie_aware_signal(df_s, oracle_sc, pb_i, pt_i, pb_p, pt_p, b, "NON_DEPLOYABLE_ORACLE", "RegimeB_StrongEnc", tgt_nm, sname, **ckw))
            for rnm, sc in sdict.items():
                if rnm == "turn_best_sent_collision":
                    reg_b_rows.append(_eval_tie_aware_signal(df_s, sc, pb_i, pt_i, pb_p, pt_p, b, rnm, "RegimeB_StrongEnc", tgt_nm, sname, **ckw))
                else:
                    mk_r = select_budget_mask(sc, b, level="row")
                    reg_b_rows.append(_eval_mask_full(df_s, mk_r, pb_i, pt_i, pb_p, pt_p, b, rnm, "RegimeB_StrongEnc", tgt_nm, sname, "row", **ckw))
                    if rnm in ("u_acc", "u_f1_sw", "u_marg_f1"):
                        mk_t = select_budget_mask(sc, b, turn_ids=df_s["turn_key"].to_numpy(), level="turn", agg="max")
                        reg_b_rows.append(_eval_mask_full(df_s, mk_t, pb_i, pt_i, pb_p, pt_p, b, rnm, "RegimeB_StrongEnc", tgt_nm, sname, "turn", **ckw))

    df_reg_b = pd.DataFrame(reg_b_rows)
    df_reg_b.to_csv(OUT_P6_DIR / "t3_strong_encoder_routing.csv", index=False)

    df_weights = pd.DataFrame(wa_rows + wb_rows)
    df_weights.to_csv(OUT_P6_DIR / "t3_router_weights_comparison.csv", index=False)

    # =========================================================================
    # Router Outer-Fold Isolation Audit (Pre-Audit Leaky vs Strict + Canary Fold-1 Flip)
    # =========================================================================
    fd0 = sorted(np.unique(folds))[0]
    m_fd0 = folds == fd0
    y_flip = y_tr.copy()
    y_flip[m_fd0] = (y_tr[m_fd0] + 1) % 3

    ra_leaky_oof, _, _, _ = _cross_fit_routers(feat_a_tr, feat_a_dv, out_a_tr_leaky, y_tr, folds, p_base_a_tr, p_base_a_dv, p_ac_tr)
    rb_leaky_oof, _, _, _ = _cross_fit_routers(feat_b_tr, feat_b_dv, out_b_tr_leaky, y_tr, folds, p_enc_tr, p_enc_dv, p_m9_tr)

    # Leaky canary (refit precomputed target OOF on y_flip)
    ac_flip, _, _, _ = nested_url_cv_fit_predict(X_s2_tr, y_flip, folds, X_s2_tr[:1], _lr_fit_predict, LR_C_GRID)
    m9_flip, _, _, _ = nested_url_cv_fit_predict(X_m9_tr, y_flip, folds, X_m9_tr[:1], _lr_fit_predict, LR_C_GRID)
    out_a_flip_l = np.where((base_a_tr_idx != y_flip) & (ac_flip.argmax(1) == y_flip), 1, np.where((base_a_tr_idx == y_flip) & (ac_flip.argmax(1) != y_flip), -1, 0))
    out_b_flip_l = np.where((enc_tr_i != y_flip) & (m9_flip.argmax(1) == y_flip), 1, np.where((enc_tr_i == y_flip) & (m9_flip.argmax(1) != y_flip), -1, 0))
    ra_leaky_flip, _, _, _ = _cross_fit_routers(feat_a_tr, feat_a_dv, out_a_flip_l, y_flip, folds, p_base_a_tr, p_base_a_dv, ac_flip)
    rb_leaky_flip, _, _, _ = _cross_fit_routers(feat_b_tr, feat_b_dv, out_b_flip_l, y_flip, folds, p_enc_tr, p_enc_dv, m9_flip)

    # Strict canary
    ra_strict_flip, _, _, _, _ = _cross_fit_routers_strict(
        feat_a_tr, feat_a_dv, y_flip, folds, p_base_a_tr, p_base_a_dv, p_ac_tr,
        X_tgt_tr=X_s2_tr, tgt_fit_fn=_lr_fit_predict, tgt_param_grid=LR_C_GRID,
    )
    rb_strict_flip, _, _, _, _ = _cross_fit_routers_strict(
        feat_b_tr, feat_b_dv, y_flip, folds, p_enc_tr, p_enc_dv, p_m9_tr,
        X_tgt_tr=X_m9_tr, tgt_fit_fn=_lr_fit_predict, tgt_param_grid=LR_C_GRID,
    )

    r_audit_rows: list[dict[str, Any]] = []
    for reg_nm, base_i, tgt_i, l_dict, s_dict, lf_dict, sf_dict in (
        ("RegimeA_A1_ArchCSib", base_a_tr_idx, ac_tr_idx, ra_leaky_oof, ra_oof, ra_leaky_flip, ra_strict_flip),
        ("RegimeB_B1_M9Unified", enc_tr_i, m9_tr_i, rb_leaky_oof, rb_oof, rb_leaky_flip, rb_strict_flip),
    ):
        for rnm in ("u_acc", "u_f1_sw", "u_marg_f1"):
            l_mk = select_budget_mask(l_dict[rnm], 0.25, level="row")
            s_mk = select_budget_mask(s_dict[rnm], 0.25, level="row")
            l_f1 = _fast_macro_f1(y_tr, np.where(l_mk, tgt_i, base_i))
            s_f1 = _fast_macro_f1(y_tr, np.where(s_mk, tgt_i, base_i))
            l_cd = float(np.max(np.abs(l_dict[rnm][m_fd0] - lf_dict[rnm][m_fd0])))
            s_cd = float(np.max(np.abs(s_dict[rnm][m_fd0] - sf_dict[rnm][m_fd0])))
            r_audit_rows.append({
                "regime": reg_nm,
                "router": rnm,
                "budget": 0.25,
                "leaky_oof_macro_f1": round(l_f1, 4),
                "strict_oof_macro_f1": round(s_f1, 4),
                "delta_strict_minus_leaky": round(s_f1 - l_f1, 4),
                "leaky_canary_max_abs_diff": round(l_cd, 10),
                "strict_canary_max_abs_diff": round(s_cd, 10),
                "strict_canary_pass": bool(s_cd == 0.0),
            })
    r_audit_df = pd.DataFrame(r_audit_rows)
    r_audit_df.to_csv(OUT_P6_DIR / "t3_router_isolation_audit.csv", index=False)

    # =========================================================================
    # Measured Dual-LLM Cost Breakdown Table (25% vs 100% Budget)
    # =========================================================================
    cost_cols = [
        "regime", "target", "eval_subset", "router", "budget", "macro_f1", "net_benefit",
        "routed_rows", "row_pct", "routed_turns", "total_turns", "turn_pct", "token_turn_joint_pct",
        "uses_llama", "qwen_prompt_tokens", "qwen_prompt_tok_pct", "qwen_completion_tokens", "qwen_comp_tok_pct",
        "qwen_total_tokens", "qwen_total_tok_pct", "qwen_weighted_4to1_pct", "qwen_latency_s", "qwen_latency_pct",
        "llama_routed_rows", "llama_prefix_tok_pct", "llama_total_fwd_tokens", "llama_fwd_tok_pct",
        "llama_est_gpu_sec_all35", "llama_est_gpu_sec_rcn16",
        "combined_raw_tok_pct", "combined_weighted_tok_pct", "effective_llm_saving_pct",
    ]
    cb_specs = [
        (df_reg_b, "B1_M9_Unified_Stacking", ("train_url5fold_oof", "dev_all_308"), ("enc_entropy", "u_acc")),
        (df_reg_b, "B2_M8_Enc_QwenEvid_SingleLLM", ("train_url5fold_oof", "dev_all_308"), ("enc_entropy", "u_acc")),
        (df_reg_a, "A1_ArchC_Sibling_Stacking", ("train_url5fold_oof", "dev_all_308"), ("u_marg_f1", "b9_vote_entropy")),
        (df_reg_a, "A3_Exp5_Judge_Override", ("dev_all_308",), ("u_marg_f1",)),
    ]
    cb_frames = []
    for src_df, tgt, subsets, rlist in cb_specs:
        m = (
            (src_df["target"] == tgt)
            & (src_df["eval_subset"].isin(subsets))
            & (src_df["router"].isin(rlist))
            & (src_df["level"].isin(["row", "row_tie_avg"]))
            & (np.isclose(src_df["budget"], 0.25) | np.isclose(src_df["budget"], 1.0))
        )
        cb_frames.append(src_df.loc[m, cost_cols].copy())
    cb_df = pd.concat(cb_frames, ignore_index=True)
    cb_df["base_encoder_overhead_note"] = np.where(
        cb_df["regime"] == "RegimeB_StrongEnc",
        "SG43+D0 5-fold base encoder inference runs on 100% of rows (not counted in LLM saving %)",
        "Weak base ML/encoder runs on 100% of rows (negligible vs LLM, not counted in LLM saving %)",
    )
    cb_df.to_csv(OUT_P6_DIR / "t3_measured_cost_breakdown.csv", index=False)

    # Concise diagnostic print @ 25% budget
    print(f"[T3] Selected alpha_marg_f1: RegimeA full={alpha_a} outer={outer_alphas_a}, RegimeB full={alpha_b} outer={outer_alphas_b}")
    print("\n[T3] Router Outer-Fold Isolation Audit @ 25%:")
    print(r_audit_df.to_string(index=False))
    print("\n[T3] Measured Cost Breakdown @ 25% vs 100% (Qwen 4:1 weighted + Llama 16-RCN fwd):")
    for _, r in cb_df[np.isclose(cb_df["budget"], 0.25)].iterrows():
        print(
            f"  {r['target']:28s} | {r['eval_subset']:18s} | {r['router']:15s} "
            f"| F1={r['macro_f1']:.4f} | row={r['row_pct']:5.1f}% turn={r['turn_pct']:5.1f}% "
            f"old_est={r['token_turn_joint_pct']:5.1f}% | Qwen_p={r['qwen_prompt_tok_pct']:5.1f}% "
            f"Qwen_c={r['qwen_comp_tok_pct']:5.1f}% Qwen_4to1={r['qwen_weighted_4to1_pct']:5.1f}% "
            f"Qlat={r['qwen_latency_pct']:5.1f}% | Llama_fwd={r['llama_fwd_tok_pct']:5.1f}% "
            f"| Comb_4to1={r['combined_weighted_tok_pct']:5.1f}% (save={r['effective_llm_saving_pct']:5.1f}%)"
        )
    print("\n[T3] Regime A (WeakBase -> ArchC+Sibling vs Evidence Override) @ 25% Row Budget:")
    sub_a = df_reg_a[(np.isclose(df_reg_a["budget"], 0.25)) & (df_reg_a["level"].isin(["row", "row_tie_avg"])) & (df_reg_a["eval_subset"].isin(["train_url5fold_oof", "dev_all_308", "dev_disjoint_190"]))]
    for tgt in ("A1_ArchC_Sibling_Stacking", "A2_Exp3_Evidence_Override", "A3_Exp5_Judge_Override"):
        print(f"  -- {tgt} --")
        for rnm in ("random_200seed", "b9_vote_entropy", "u_acc", "u_f1_sw", "u_marg_f1", "NON_DEPLOYABLE_ORACLE"):
            vals = {}
            for sn in ("train_url5fold_oof", "dev_all_308", "dev_disjoint_190"):
                m = sub_a[(sub_a["target"] == tgt) & (sub_a["router"] == rnm) & (sub_a["eval_subset"] == sn)]
                if len(m):
                    r = m.iloc[0]
                    vals[sn] = f"{r['macro_f1']:.4f}(net={r['net_benefit']},t%={r['turn_pct']:.0f},q41={r['qwen_weighted_4to1_pct']:.0f}%)"
            if vals:
                print(f"     {rnm:22s}: " + " | ".join(f"{k}={v}" for k, v in vals.items()))

    print("\n[T3] Regime B (StrongEnc SG43+D0 -> M9 Unified / M8 Single-LLM) @ 25% Row Budget:")
    sub_b = df_reg_b[(np.isclose(df_reg_b["budget"], 0.25)) & (df_reg_b["level"].isin(["row", "row_tie_avg"]))]
    for tgt in ("B1_M9_Unified_Stacking", "B2_M8_Enc_QwenEvid_SingleLLM"):
        print(f"  -- {tgt} --")
        for rnm in ("random_200seed", "enc_entropy", "sg43_d0_jsd", "u_acc", "u_f1_sw", "u_marg_f1", "NON_DEPLOYABLE_ORACLE"):
            vals = {}
            for sn in ("train_url5fold_oof", "dev_all_308", "dev_disjoint_190"):
                m = sub_b[(sub_b["target"] == tgt) & (sub_b["router"] == rnm) & (sub_b["eval_subset"] == sn)]
                if len(m):
                    r = m.iloc[0]
                    vals[sn] = f"{r['macro_f1']:.4f}(net={r['net_benefit']},t%={r['turn_pct']:.0f},c41={r['combined_weighted_tok_pct']:.0f}%)"
            if vals:
                print(f"     {rnm:22s}: " + " | ".join(f"{k}={v}" for k, v in vals.items()))
    return df_reg_a, df_reg_b, df_weights


if __name__ == "__main__":
    run_track3()
