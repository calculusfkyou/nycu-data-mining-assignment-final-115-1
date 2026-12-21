"""Track 2: Cross-branch integration (experiments-cpoe x experiments-cthou), placebo/probe controls, and 6 Fusion Laws comparison."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config_p6 import (  # noqa: E402
    CACHE_P6_DIR,
    LR_C_GRID,
    N_BOOT,
    OUT_P6_DIR,
    PLACEBO_X_COLS,
    POE_REG_GRID,
    PROBE_T_COLS,
    RCN_COLS,
    SEED,
    ensure_p6_dirs,
)
from data_loader import UnifiedData, load_unified_data  # noqa: E402
from metrics_p6 import (  # noqa: E402
    apply_holm,
    compute_softmax,
    evaluate_predictions,
    nested_url_cv_fit_predict,
)
from sibling_features import (  # noqa: E402
    build_base_features,
    build_evidence_features_clean,
    build_sibling_relative_evidence,
    swap_evid_df_within_turns,
)


def _lr_fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, c_val: float) -> np.ndarray:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=float(c_val), max_iter=2000, solver="lbfgs"))
    pipe.fit(X_fit, y_fit)
    return pipe.predict_proba(X_eval)


def _lr_bal_fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, c_val: float) -> np.ndarray:
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(c_val), class_weight="balanced", max_iter=2000, solver="lbfgs"),
    )
    pipe.fit(X_fit, y_fit)
    return pipe.predict_proba(X_eval)


def _lgbm_fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, params: tuple[int, int, int]) -> np.ndarray:
    max_depth, min_child, n_est = params
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        max_depth=max_depth,
        num_leaves=max(2, (2 ** max_depth) - 1),
        min_child_samples=min_child,
        n_estimators=n_est,
        learning_rate=0.05,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X_fit, y_fit)
    return clf.predict_proba(X_eval)


def _weighted_poe_fit_predict(
    log_experts_fit: list[np.ndarray],
    y_fit: np.ndarray,
    log_experts_eval: list[np.ndarray],
    reg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit w >= 0 and class bias b minimizing NLL + reg * (||w - 1||^2 + ||b||^2)."""
    k = len(log_experts_fit)
    theta0 = np.concatenate([np.ones(k, dtype=np.float64), np.zeros(3, dtype=np.float64)])
    bounds = [(0.0, 5.0)] * k + [(-3.0, 3.0)] * 3

    def _loss(theta: np.ndarray) -> float:
        w = theta[:k]
        b = theta[k:]
        logits = sum(w[i] * log_experts_fit[i] for i in range(k)) + b[None, :]
        p = compute_softmax(logits)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y_fit)), y_fit], 1e-12, 1.0)))
        pen = reg * (np.sum((w - 1.0) ** 2) + np.sum(b ** 2))
        return float(nll + pen)

    res = minimize(_loss, theta0, method="L-BFGS-B", bounds=bounds)
    theta = res.x
    w, b = theta[:k], theta[k:]
    logits_ev = sum(w[i] * log_experts_eval[i] for i in range(k)) + b[None, :]
    return compute_softmax(logits_ev), theta


def _conditional_gating_fit_predict(
    p_enc_fit: np.ndarray,
    p_llm_fit: np.ndarray,
    u_fit: np.ndarray,
    y_fit: np.ndarray,
    p_enc_ev: np.ndarray,
    p_llm_ev: np.ndarray,
    u_ev: np.ndarray,
    reg: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """P_gate = g(u) * P_llm + (1 - g(u)) * P_enc where g(u) = sigmoid(w^T u + b)."""
    sc = StandardScaler()
    uf = sc.fit_transform(np.nan_to_num(u_fit, nan=0.0))
    ue = sc.transform(np.nan_to_num(u_ev, nan=0.0))
    d = uf.shape[1]
    theta0 = np.zeros(d + 1, dtype=np.float64)

    pe_y = p_enc_fit[np.arange(len(y_fit)), y_fit]
    pl_y = p_llm_fit[np.arange(len(y_fit)), y_fit]

    def _loss(theta: np.ndarray) -> float:
        w, b = theta[:d], theta[d]
        g = 1.0 / (1.0 + np.exp(-np.clip(uf @ w + b, -20.0, 20.0)))
        py = np.clip(g * pl_y + (1.0 - g) * pe_y, 1e-12, 1.0)
        return float(-np.mean(np.log(py)) + reg * np.sum(w ** 2))

    res = minimize(_loss, theta0, method="L-BFGS-B")
    w, b = res.x[:d], res.x[d]
    g_ev = 1.0 / (1.0 + np.exp(-np.clip(ue @ w + b, -20.0, 20.0)))
    p_ev = g_ev[:, None] * p_llm_ev + (1.0 - g_ev[:, None]) * p_enc_ev
    p_ev = np.clip(p_ev, 1e-12, 1.0)
    p_ev = p_ev / p_ev.sum(axis=1, keepdims=True)
    return p_ev, res.x


def _jsd_two_probs(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1.0)
    q = np.clip(q, 1e-9, 1.0)
    m = 0.5 * (p + q)
    kl1 = np.sum(p * np.log(p / m), axis=1)
    kl2 = np.sum(q * np.log(q / m), axis=1)
    return 0.5 * (kl1 + kl2)


def run_track2(data: UnifiedData | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_p6_dirs()
    if data is None:
        data = load_unified_data()

    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    dv_disj = dv.iloc[np.flatnonzero(disj)].reset_index(drop=True)

    # Raw strong encoder probabilities (sel protocol)
    p_sg42_tr, p_sg42_dv = data.enc_tr["sg42"], data.enc_dv["sg42"]
    p_sg43_tr, p_sg43_dv = data.enc_tr["sg43"], data.enc_dv["sg43"]
    p_d0_tr, p_d0_dv = data.enc_tr["d0"], data.enc_dv["d0"]
    p_enc_avg_tr = 0.5 * (p_sg43_tr + p_d0_tr)
    p_enc_avg_dv = 0.5 * (p_sg43_dv + p_d0_dv)

    ref_tr = p_sg43_tr.argmax(1)
    ref_dv = p_sg43_dv.argmax(1)
    ref_dj = p_sg43_dv[disj].argmax(1)

    # Feature blocks
    X_base_tr = build_base_features(tr, data.sigs_tr)
    X_base_dv = build_base_features(dv, data.sigs_dv)
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_suff_dv, X_ns_dv = build_evidence_features_clean(data.dv_evid)
    # Use strong encoder P(CR) for sibling CR gap on strong-encoder models
    X_sib_tr, X_sibq_tr = build_sibling_relative_evidence(tr, data.tr_evid, p_enc_avg_tr[:, 0])
    X_sib_dv, X_sibq_dv = build_sibling_relative_evidence(dv, data.dv_evid, p_enc_avg_dv[:, 0])
    # Also our-base sibling variant for M6
    X_sib_ob_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, tr["p_cr__ensemble_raw"].to_numpy(float))
    X_sib_ob_dv, _ = build_sibling_relative_evidence(dv, data.dv_evid, dv["p_cr__ensemble_raw"].to_numpy(float))

    X_rcn_tr = data.concepts_tr[RCN_COLS].to_numpy(np.float64)
    X_rcn_dv = data.concepts_dv[RCN_COLS].to_numpy(np.float64)
    X_x8_tr = data.concepts_tr[PLACEBO_X_COLS].to_numpy(np.float64)
    X_x8_dv = data.concepts_dv[PLACEBO_X_COLS].to_numpy(np.float64)
    X_t9_tr = data.concepts_tr[PROBE_T_COLS].to_numpy(np.float64)
    X_t9_dv = data.concepts_dv[PROBE_T_COLS].to_numpy(np.float64)

    X_enc_tr = np.hstack([p_sg43_tr, p_d0_tr])
    X_enc_dv = np.hstack([p_sg43_dv, p_d0_dv])
    X_es_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_tr])
    X_es_dv = np.hstack([X_suff_dv, X_ns_dv, X_sib_dv])

    # 1. Feature Matrix Progression (M0..M11) — True Nested URL 5-fold CV
    prog_specs: list[tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = [
        ("M0_our_base", X_base_tr, X_base_dv, None, None),
        ("M1_sg43_sel_raw", None, None, p_sg43_tr, p_sg43_dv),
        ("M2_d0_sel_raw", None, None, p_d0_tr, p_d0_dv),
        ("M3a_sg43_d0_avg_raw", None, None, p_enc_avg_tr, p_enc_avg_dv),
        ("M3b_sg42_sg43_d0_lr", np.hstack([p_sg42_tr, p_sg43_tr, p_d0_tr]), np.hstack([p_sg42_dv, p_sg43_dv, p_d0_dv]), None, None),
        ("M4_sg43_plus_qwen_evid_sib", np.hstack([p_sg43_tr, X_es_tr]), np.hstack([p_sg43_dv, X_es_dv]), None, None),
        ("M5_d0_plus_qwen_evid_sib", np.hstack([p_d0_tr, X_es_tr]), np.hstack([p_d0_dv, X_es_dv]), None, None),
        ("M6_archc_plus_llama_concepts", np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_ob_tr, X_rcn_tr]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_ob_dv, X_rcn_dv]), None, None),
        ("M7_enc_plus_llama_concepts", np.hstack([X_enc_tr, X_rcn_tr]), np.hstack([X_enc_dv, X_rcn_dv]), None, None),
        ("M8_enc_plus_qwen_evid_sib", np.hstack([X_enc_tr, X_es_tr]), np.hstack([X_enc_dv, X_es_dv]), None, None),
        ("M9_unified_no_ourbase", np.hstack([X_enc_tr, X_rcn_tr, X_es_tr]), np.hstack([X_enc_dv, X_rcn_dv, X_es_dv]), None, None),
        ("M10_unified_full", np.hstack([p_sg42_tr, X_enc_tr, X_base_tr, X_rcn_tr, X_es_tr]), np.hstack([p_sg42_dv, X_enc_dv, X_base_dv, X_rcn_dv, X_es_dv]), None, None),
        ("M11_unified_no_sufficiency", np.hstack([X_enc_tr, X_rcn_tr, X_ns_tr, X_sibq_tr]), np.hstack([X_enc_dv, X_rcn_dv, X_ns_dv, X_sibq_dv]), None, None),
    ]

    prog_rows: list[dict[str, Any]] = []
    m8_oof = m8_dv = m9_oof = m9_dv = m10_oof = m10_dv = None
    for name, Xt, Xd, raw_tr, raw_dv in prog_specs:
        if raw_tr is not None and raw_dv is not None:
            oof_p, dv_p, fp = raw_tr, raw_dv, "raw_probs"
            nf = 3
        else:
            assert Xt is not None and Xd is not None
            oof_p, dv_p, _, fp = nested_url_cv_fit_predict(Xt, y_tr, folds, Xd, _lr_fit_predict, LR_C_GRID)
            nf = Xt.shape[1]
        if name == "M8_enc_plus_qwen_evid_sib":
            m8_oof, m8_dv = oof_p, dv_p
        elif name == "M9_unified_no_ourbase":
            m9_oof, m9_dv = oof_p, dv_p
        elif name == "M10_unified_full":
            m10_oof, m10_dv = oof_p, dv_p
        for sname, df_s, pr_s, r_s, fls in (
            ("train_url5fold_oof", tr, oof_p, ref_tr, folds),
            ("dev_all_308", dv, dv_p, ref_dv, None),
            ("dev_disjoint_190", dv_disj, dv_p[disj], ref_dj, None),
        ):
            rec = evaluate_predictions(df_s, pr_s, pr_s.argmax(1), r_s, name, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            rec["n_features"] = nf
            rec["full_selected_param"] = str(fp)
            prog_rows.append(rec)

    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(OUT_P6_DIR / "t2_feature_progression.csv", index=False)

    # 2. Cross-Branch Placebo & Probe Controls
    sw_tr_evid = swap_evid_df_within_turns(data.tr_evid, tr["turn_key"].to_numpy())
    sw_dv_evid = swap_evid_df_within_turns(data.dv_evid, dv["turn_key"].to_numpy())
    X_suff_sw_tr, X_ns_sw_tr = build_evidence_features_clean(sw_tr_evid)
    X_suff_sw_dv, X_ns_sw_dv = build_evidence_features_clean(sw_dv_evid)
    X_sib_sw_tr, _ = build_sibling_relative_evidence(tr, sw_tr_evid, p_enc_avg_tr[:, 0])
    X_sib_sw_dv, _ = build_sibling_relative_evidence(dv, sw_dv_evid, p_enc_avg_dv[:, 0])
    X_es_sw_tr = np.hstack([X_suff_sw_tr, X_ns_sw_tr, X_sib_sw_tr])
    X_es_sw_dv = np.hstack([X_suff_sw_dv, X_ns_sw_dv, X_sib_sw_dv])

    rng = np.random.default_rng(SEED)
    X_rcn_shuf_tr = X_rcn_tr.copy()
    for fd in np.unique(folds):
        idx = np.where(folds == fd)[0]
        X_rcn_shuf_tr[idx] = X_rcn_shuf_tr[rng.permutation(idx)]
    X_rcn_shuf_dv = X_rcn_dv[rng.permutation(len(X_rcn_dv))]

    ctrl_specs = [
        ("ctrl_enc_only_lr", X_enc_tr, X_enc_dv),
        ("ctrl_enc_plus_X8_placebo", np.hstack([X_enc_tr, X_x8_tr]), np.hstack([X_enc_dv, X_x8_dv])),
        ("ctrl_enc_plus_T9_probes", np.hstack([X_enc_tr, X_t9_tr]), np.hstack([X_enc_dv, X_t9_dv])),
        ("ctrl_enc_plus_RCN_shuffled", np.hstack([X_enc_tr, X_rcn_shuf_tr]), np.hstack([X_enc_dv, X_rcn_shuf_dv])),
        ("ctrl_enc_plus_RCN_real", np.hstack([X_enc_tr, X_rcn_tr]), np.hstack([X_enc_dv, X_rcn_dv])),
        ("ctrl_enc_plus_qwen_suff_only", np.hstack([X_enc_tr, X_suff_tr]), np.hstack([X_enc_dv, X_suff_dv])),
        ("ctrl_enc_plus_qwen_evid_sib", np.hstack([X_enc_tr, X_es_tr]), np.hstack([X_enc_dv, X_es_dv])),
        ("ctrl_unified_real", np.hstack([X_enc_tr, X_rcn_tr, X_es_tr]), np.hstack([X_enc_dv, X_rcn_dv, X_es_dv])),
        ("ctrl_unified_sibling_swapped", np.hstack([X_enc_tr, X_rcn_tr, X_es_sw_tr]), np.hstack([X_enc_dv, X_rcn_dv, X_es_sw_dv])),
    ]
    ctrl_rows: list[dict[str, Any]] = []
    for name, Xt, Xd in ctrl_specs:
        oof_p, dv_p, _, fp = nested_url_cv_fit_predict(Xt, y_tr, folds, Xd, _lr_fit_predict, LR_C_GRID)
        for sname, df_s, pr_s, r_s, fls in (
            ("train_url5fold_oof", tr, oof_p, ref_tr, folds),
            ("dev_all_308", dv, dv_p, ref_dv, None),
            ("dev_disjoint_190", dv_disj, dv_p[disj], ref_dj, None),
        ):
            rec = evaluate_predictions(df_s, pr_s, pr_s.argmax(1), r_s, name, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            rec["n_features"] = Xt.shape[1]
            ctrl_rows.append(rec)

    ctrl_df = pd.DataFrame(ctrl_rows)
    ctrl_df.to_csv(OUT_P6_DIR / "t2_cross_branch_placebo.csv", index=False)

    # 3. 6 Fusion Laws on Identical Expert Pool:
    # E1 = Strong Enc (SG43+D0 avg), E2 = Llama Concepts LR(C=0.1, balanced), E3 = Qwen Evidence+Sibling LR(C=0.1, balanced)
    e1_tr, e1_dv = p_enc_avg_tr, p_enc_avg_dv
    e2_oof, e2_dv, _, _ = nested_url_cv_fit_predict(X_rcn_tr, y_tr, folds, X_rcn_dv, _lr_bal_fit_predict, (0.1,))
    e3_oof, e3_dv, _, _ = nested_url_cv_fit_predict(X_es_tr, y_tr, folds, X_es_dv, _lr_bal_fit_predict, (0.1,))
    # Also un-balanced E2u, E3u for fair probability calibration baseline
    e2u_oof, e2u_dv, _, _ = nested_url_cv_fit_predict(X_rcn_tr, y_tr, folds, X_rcn_dv, _lr_fit_predict, LR_C_GRID)
    e3u_oof, e3u_dv, _, _ = nested_url_cv_fit_predict(X_es_tr, y_tr, folds, X_es_dv, _lr_fit_predict, LR_C_GRID)

    le1_tr, le1_dv = np.log(e1_tr + 1e-9), np.log(e1_dv + 1e-9)
    le2_tr, le2_dv = np.log(e2_oof + 1e-9), np.log(e2_dv + 1e-9)
    le3_tr, le3_dv = np.log(e3_oof + 1e-9), np.log(e3_dv + 1e-9)

    fusion_preds: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    # F1: Equal Average (3-expert + 2-expert comparators)
    fusion_preds["F1_avg_3exp_E1_E2_E3"] = ((e1_tr + e2u_oof + e3u_oof) / 3.0, (e1_dv + e2u_dv + e3u_dv) / 3.0, "unweighted_avg")
    fusion_preds["F1b_avg_2exp_E1_E2"] = (0.5 * (e1_tr + e2u_oof), 0.5 * (e1_dv + e2u_dv), "unweighted_avg")
    fusion_preds["F1c_avg_2exp_E1_E3"] = (0.5 * (e1_tr + e3u_oof), 0.5 * (e1_dv + e3u_dv), "unweighted_avg")

    # F2: Fixed Unweighted PoE (CPoE law)
    fusion_preds["F2_fixed_poe_3exp_CPoE"] = (compute_softmax(le1_tr + le2_tr + le3_tr), compute_softmax(le1_dv + le2_dv + le3_dv), "fixed_w1_bal")
    fusion_preds["F2b_fixed_poe_2exp_E1_E2"] = (compute_softmax(le1_tr + le2_tr), compute_softmax(le1_dv + le2_dv), "fixed_w1_bal")
    fusion_preds["F2c_fixed_poe_2exp_E1_E3"] = (compute_softmax(le1_tr + le3_tr), compute_softmax(le1_dv + le3_dv), "fixed_w1_bal")

    # F3: Weighted + Temp-Scaled PoE (nested URL 5-fold CV optimizing NLL + L2)
    f3_oof = np.zeros_like(e1_tr)
    outer_thetas = []
    for fd in sorted(np.unique(folds)):
        ot = folds != fd
        ov = folds == fd
        inner_fds = sorted(np.unique(folds[ot]))
        best_reg, best_nll = POE_REG_GRID[0], 1e9
        for reg in POE_REG_GRID:
            ioof = np.zeros((int(ot.sum()), 3))
            l1, l2, l3, yo, fo = le1_tr[ot], le2_tr[ot], le3_tr[ot], y_tr[ot], folds[ot]
            for ifd in inner_fds:
                itr, iva = fo != ifd, fo == ifd
                ioof[iva], _ = _weighted_poe_fit_predict([l1[itr], l2[itr], l3[itr]], yo[itr], [l1[iva], l2[iva], l3[iva]], reg)
            nll = -np.mean(np.log(np.clip(ioof[np.arange(len(yo)), yo], 1e-12, 1.0)))
            if nll < best_nll:
                best_nll, best_reg = nll, reg
        f3_oof[ov], th = _weighted_poe_fit_predict([le1_tr[ot], le2_tr[ot], le3_tr[ot]], y_tr[ot], [le1_tr[ov], le2_tr[ov], le3_tr[ov]], best_reg)
        outer_thetas.append(th)
    f3_dv, th_full = _weighted_poe_fit_predict([le1_tr, le2_tr, le3_tr], y_tr, [le1_dv, le2_dv, le3_dv], 0.1)
    w_str = f"w={np.round(th_full[:3], 2).tolist()},b={np.round(th_full[3:], 2).tolist()}"
    fusion_preds["F3_weighted_temp_poe"] = (f3_oof, f3_dv, w_str)

    # F4: Logistic Stacking (Arch C law) — both raw unified features AND expert probs
    assert m9_oof is not None and m9_dv is not None
    fusion_preds["F4_lr_stack_unified_raw"] = (m9_oof, m9_dv, "nested_lr_raw")
    X_exp_tr = np.hstack([e1_tr, e2u_oof, e3u_oof])
    X_exp_dv = np.hstack([e1_dv, e2u_dv, e3u_dv])
    f4b_oof, f4b_dv, _, f4b_c = nested_url_cv_fit_predict(X_exp_tr, y_tr, folds, X_exp_dv, _lr_fit_predict, LR_C_GRID)
    fusion_preds["F4b_lr_stack_expert_probs"] = (f4b_oof, f4b_dv, f"C={f4b_c}")

    # F5: Nonlinear LightGBM on unified raw features
    X_m9_tr = np.hstack([X_enc_tr, X_rcn_tr, X_es_tr])
    X_m9_dv = np.hstack([X_enc_dv, X_rcn_dv, X_es_dv])
    f5_oof, f5_dv, _, f5_p = nested_url_cv_fit_predict(
        X_m9_tr, y_tr, folds, X_m9_dv, _lgbm_fit_predict,
        ((2, 30, 50), (2, 50, 100), (3, 30, 50), (3, 50, 100)),
    )
    fusion_preds["F5_lgbm_unified_raw"] = (f5_oof, f5_dv, str(f5_p))

    # F6: Conditional Gating between E1 (Strong Enc) and F4 (Unified LR Stacking)
    def _gate_u(p_a: np.ndarray, p_b: np.ndarray, p_avg: np.ndarray, sigs: dict[str, np.ndarray], df_m: pd.DataFrame) -> np.ndarray:
        ent = -np.sum(np.clip(p_avg, 1e-9, 1.0) * np.log(np.clip(p_avg, 1e-9, 1.0)), axis=1)
        jsd = _jsd_two_probs(p_a, p_b)
        tsize = df_m["turn_size"].to_numpy(float) if "turn_size" in df_m.columns else np.ones(len(df_m))
        return np.column_stack([ent, jsd, np.log1p(tsize), np.log1p(sigs["answer_words"]), sigs["is_strict_multi"]])

    U_tr = _gate_u(p_sg43_tr, p_d0_tr, p_enc_avg_tr, data.sigs_tr, tr)
    U_dv = _gate_u(p_sg43_dv, p_d0_dv, p_enc_avg_dv, data.sigs_dv, dv)
    f6_oof = np.zeros_like(e1_tr)
    for fd in sorted(np.unique(folds)):
        ot = folds != fd
        ov = folds == fd
        f6_oof[ov], _ = _conditional_gating_fit_predict(e1_tr[ot], m9_oof[ot], U_tr[ot], y_tr[ot], e1_tr[ov], m9_oof[ov], U_tr[ov], reg=0.5)
    f6_dv, g_theta = _conditional_gating_fit_predict(e1_tr, m9_oof, U_tr, y_tr, e1_dv, m9_dv, U_dv, reg=0.5)
    fusion_preds["F6_conditional_gating"] = (f6_oof, f6_dv, f"g_w={np.round(g_theta, 2).tolist()}")

    # Evaluate all fusion laws vs F2_fixed_poe_3exp_CPoE AND attach Holm-Bonferroni
    f2_ref_tr = fusion_preds["F2_fixed_poe_3exp_CPoE"][0].argmax(1)
    f2_ref_dv = fusion_preds["F2_fixed_poe_3exp_CPoE"][1].argmax(1)
    f2_ref_dj = f2_ref_dv[disj]

    fl_rows: list[dict[str, Any]] = []
    for fname, (pr_tr, pr_dv, meta) in fusion_preds.items():
        for sname, df_s, pr_s, r_cpoe, r_enc, fls in (
            ("train_url5fold_oof", tr, pr_tr, f2_ref_tr, p_enc_avg_tr.argmax(1), folds),
            ("dev_all_308", dv, pr_dv, f2_ref_dv, p_enc_avg_dv.argmax(1), None),
            ("dev_disjoint_190", dv_disj, pr_dv[disj], f2_ref_dj, p_enc_avg_dv[disj].argmax(1), None),
        ):
            rec = evaluate_predictions(df_s, pr_s, pr_s.argmax(1), r_cpoe, fname, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            rec_enc = evaluate_predictions(df_s, pr_s, pr_s.argmax(1), r_enc, fname, sname, folds=None, n_boot=500, seed=SEED)
            rec["df1_vs_enc_avg"] = rec_enc["df1_vs_ref"]
            rec["mcnemar_p_vs_enc_avg"] = rec_enc["mcnemar_p_vs_ref"]
            rec["meta"] = meta
            fl_rows.append(rec)

    fl_df = pd.DataFrame(fl_rows)
    # Apply Holm-Bonferroni per split across all fusion laws vs F2_fixed_poe_3exp_CPoE
    fl_df["holm_p_vs_cpoe"] = np.nan
    for sname in ("train_url5fold_oof", "dev_all_308", "dev_disjoint_190"):
        m = fl_df["eval_subset"] == sname
        pvals = fl_df.loc[m, "mcnemar_p_vs_ref"].to_numpy(float).tolist()
        fl_df.loc[m, "holm_p_vs_cpoe"] = [round(x, 5) for x in apply_holm(pvals)]
    fl_df.to_csv(OUT_P6_DIR / "t2_fusion_laws.csv", index=False)

    # Cache probs for Track 3
    assert m8_oof is not None and m8_dv is not None and m9_oof is not None and m9_dv is not None and m10_oof is not None and m10_dv is not None
    np.savez(
        CACHE_P6_DIR / "t2_unified_probs.npz",
        sg43_oof=p_sg43_tr, sg43_dev=p_sg43_dv,
        d0_oof=p_d0_tr, d0_dev=p_d0_dv,
        enc_avg_oof=p_enc_avg_tr, enc_avg_dev=p_enc_avg_dv,
        m8_enc_evid_oof=m8_oof, m8_enc_evid_dev=m8_dv,
        m9_unified_oof=m9_oof, m9_unified_dev=m9_dv,
        m10_unified_full_oof=m10_oof, m10_unified_full_dev=m10_dv,
        f3_wpoe_oof=f3_oof, f3_wpoe_dev=f3_dv,
        f6_gate_oof=f6_oof, f6_gate_dev=f6_dv,
    )

    print("[T2] Feature Matrix Progression:")
    for m in prog_df["model"].unique():
        r_tr = prog_df[(prog_df["model"] == m) & (prog_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        r_dv = prog_df[(prog_df["model"] == m) & (prog_df["eval_subset"] == "dev_all_308")].iloc[0]
        r_dj = prog_df[(prog_df["model"] == m) & (prog_df["eval_subset"] == "dev_disjoint_190")].iloc[0]
        print(
            f"  {m:30s} | OOF={r_tr['macro_f1']:.4f} (ECE={r_tr['ece_10']:.4f} LL={r_tr['log_loss']:.4f}) "
            f"| Dev={r_dv['macro_f1']:.4f} (Disj={r_dj['macro_f1']:.4f}) "
            f"| Mix={r_dv['mixed_exact']}/{r_dv['mixed_n']} SameFD={r_dv['same_false_div']}/{r_dv['same_n']}"
        )
    print("\n[T2] 6 Fusion Laws:")
    for m in fl_df["model"].unique():
        r_tr = fl_df[(fl_df["model"] == m) & (fl_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        r_dv = fl_df[(fl_df["model"] == m) & (fl_df["eval_subset"] == "dev_all_308")].iloc[0]
        print(
            f"  {m:28s} | OOF={r_tr['macro_f1']:.4f} (ECE={r_tr['ece_10']:.4f} LL={r_tr['log_loss']:.4f}) "
            f"| Dev={r_dv['macro_f1']:.4f} (ECE={r_dv['ece_10']:.4f} LL={r_dv['log_loss']:.4f}) "
            f"| Mix={r_dv['mixed_exact']}/{r_dv['mixed_n']} SameFD={r_dv['same_false_div']}/{r_dv['same_n']}"
        )
    return prog_df, fl_df, ctrl_df


if __name__ == "__main__":
    run_track2()
