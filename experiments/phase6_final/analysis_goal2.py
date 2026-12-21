"""GOAL 2: Explain Existing Results (2A Expert Complementarity & 7-Subset Ablation,
2B F4b vs F1 Simple Average & LR Mechanics, 2C Arch C Retrospective & Fixed-Model Sibling-Swap,
2D F4b Generalization Gap & URL-Resampling Simulation, 2E Routing & Efficiency Synthesis).

CPU only, strictly ZERO Eval gold access.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from common_em import exact_mcnemar, url_bootstrap_macro_f1_diff  # noqa: E402
from common_final import (  # noqa: E402
    LABELS,
    LR_C_GRID,
    N_BOOT,
    OUT_FINAL_DIR,
    OUT_P6_DIR,
    SEED,
    compute_brier_multiclass,
    compute_ece,
    ensure_final_dirs,
    evaluate_full_metrics,
    format_p_value,
    load_eval_inputs_blind,
)
from config_p6 import RCN_COLS  # noqa: E402
from data_loader import UnifiedData, load_unified_data  # noqa: E402
from metrics_p6 import compute_softmax, nested_url_cv_fit_predict  # noqa: E402
from sibling_features import (  # noqa: E402
    BASE_FEATURE_NAMES,
    NON_SUFF_FEATURE_NAMES,
    SIB_EVID_FEATURE_NAMES,
    SUFF_FEATURE_NAMES,
    build_base_features,
    build_evidence_features_clean,
    build_sibling_relative_evidence,
    swap_evid_df_within_turns,
)
from track2_cross_branch_fusion import (  # noqa: E402
    _lr_fit_predict,
    fit_predict_f4b_expert_stack_strict,
)


def _fit_best_lr_pipe(X_tr: np.ndarray, y_tr: np.ndarray, folds: np.ndarray) -> tuple[Any, float]:
    """Select C by nested URL 5-fold CV NLL, then fit StandardScaler+LR on all X_tr."""
    best_c, best_nll = LR_C_GRID[0], 1e9
    for c_val in LR_C_GRID:
        oof_p = np.zeros((len(y_tr), 3), dtype=np.float64)
        for fd in sorted(np.unique(folds)):
            itr, iva = folds != fd, folds == fd
            oof_p[iva] = _lr_fit_predict(X_tr[itr], y_tr[itr], X_tr[iva], c_val)
        nll = -float(np.mean(np.log(np.clip(oof_p[np.arange(len(y_tr)), y_tr], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_c = nll, c_val
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=float(best_c), max_iter=2000, solver="lbfgs"))
    pipe.fit(X_tr, y_tr)
    return pipe, float(best_c)


def _strict_stack_subset(
    subset_blocks_tr: list[np.ndarray],
    subset_blocks_dv: list[np.ndarray],
    y_tr: np.ndarray,
    folds: np.ndarray,
    is_e1_flags: list[bool],
) -> tuple[np.ndarray, np.ndarray]:
    """Strict outer-fold isolated stacking for ANY expert subset under identical F4b LR recipe."""
    n_tr = len(y_tr)
    n_dv = len(subset_blocks_dv[0])
    oof_out = np.zeros((n_tr, 3), dtype=np.float64)
    for fd in sorted(np.unique(folds)):
        ot, ov = folds != fd, folds == fd
        meta_ot, meta_ov = [], []
        for blk_tr, is_e1 in zip(subset_blocks_tr, is_e1_flags):
            if is_e1:
                meta_ot.append(blk_tr[ot])
                meta_ov.append(blk_tr[ov])
            else:
                in_oof, ov_p, _, _ = nested_url_cv_fit_predict(
                    blk_tr[ot], y_tr[ot], folds[ot], blk_tr[ov], _lr_fit_predict, LR_C_GRID
                )
                meta_ot.append(in_oof)
                meta_ov.append(ov_p)
        X_ot = np.hstack(meta_ot)
        X_ov = np.hstack(meta_ov)
        _, ov_pred, _, _ = nested_url_cv_fit_predict(X_ot, y_tr[ot], folds[ot], X_ov, _lr_fit_predict, LR_C_GRID)
        oof_out[ov] = ov_pred

    # Full-train fit -> Dev
    meta_tr_f, meta_dv_f = [], []
    for blk_tr, blk_dv, is_e1 in zip(subset_blocks_tr, subset_blocks_dv, is_e1_flags):
        if is_e1:
            meta_tr_f.append(blk_tr)
            meta_dv_f.append(blk_dv)
        else:
            e_oof, e_dv, _, _ = nested_url_cv_fit_predict(blk_tr, y_tr, folds, blk_dv, _lr_fit_predict, LR_C_GRID)
            meta_tr_f.append(e_oof)
            meta_dv_f.append(e_dv)
    _, dv_out, _, _ = nested_url_cv_fit_predict(
        np.hstack(meta_tr_f), y_tr, folds, np.hstack(meta_dv_f), _lr_fit_predict, LR_C_GRID
    )
    return oof_out, dv_out


def _fit_intercept_only_recal(p_avg_tr: np.ndarray, y_tr: np.ndarray, p_avg_ev: np.ndarray) -> np.ndarray:
    """Diagnostic control: log(F1) + 3-class intercept b (prior recalibration only)."""
    lp_tr = np.log(np.clip(p_avg_tr, 1e-9, 1.0))
    lp_ev = np.log(np.clip(p_avg_ev, 1e-9, 1.0))

    def _loss(b: np.ndarray) -> float:
        p = compute_softmax(lp_tr + b[None, :])
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_tr)), y_tr], 1e-12, 1.0))))

    res = minimize(_loss, np.zeros(3), method="L-BFGS-B")
    return compute_softmax(lp_ev + res.x[None, :])


def _fit_scalar_weighted_avg(
    exps_tr: list[np.ndarray], y_tr: np.ndarray, exps_ev: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Diagnostic control: convex scalar weighted avg w1*E1 + w2*E2 + w3*E3 (no cross-class terms)."""
    def _loss(logits: np.ndarray) -> float:
        w = compute_softmax(logits[None, :])[0]
        p = sum(w[i] * exps_tr[i] for i in range(len(exps_tr)))
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y_tr)), y_tr], 1e-12, 1.0))))

    res = minimize(_loss, np.zeros(len(exps_tr)), method="L-BFGS-B")
    w = compute_softmax(res.x[None, :])[0]
    p_ev = sum(w[i] * exps_ev[i] for i in range(len(exps_ev)))
    return p_ev, w


def run_2a_expert_complementarity(
    data: UnifiedData,
    e1_tr: np.ndarray, e1_dv: np.ndarray,
    e2_tr: np.ndarray, e2_dv: np.ndarray,
    e3_tr: np.ndarray, e3_dv: np.ndarray,
    f4b_tr: np.ndarray, f4b_dv: np.ndarray,
    X_rcn_tr: np.ndarray, X_rcn_dv: np.ndarray,
    X_es_tr: np.ndarray, X_es_dv: np.ndarray,
    X_es_no_enc_tr: np.ndarray, X_es_no_enc_dv: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    dv_disj = dv.iloc[np.flatnonzero(disj)].reset_index(drop=True)

    comp_rows: list[dict[str, Any]] = []
    disag_summary: dict[str, Any] = {}

    for sname, df_s, p1, p2, p3, pf in (
        ("train_url5fold_oof", tr, e1_tr, e2_tr, e3_tr, f4b_tr),
        ("dev_all_308", dv, e1_dv, e2_dv, e3_dv, f4b_dv),
        ("dev_disjoint_190", dv_disj, e1_dv[disj], e2_dv[disj], e3_dv[disj], f4b_dv[disj]),
    ):
        ys = df_s["gold_3class_idx"].to_numpy(int)
        n = len(ys)
        y1, y2, y3, yf = p1.argmax(1), p2.argmax(1), p3.argmax(1), pf.argmax(1)
        c1, c2, c3, cf = (y1 == ys), (y2 == ys), (y3 == ys), (yf == ys)

        # Pairwise agreement, error overlap, double-fault rate
        pairs = [("E1_E2", y1, y2, c1, c2), ("E1_E3", y1, y3, c1, c3), ("E2_E3", y2, y3, c2, c3)]
        for pname, pa, pb, ca, cb in pairs:
            agree = float((pa == pb).mean())
            both_wrong = int((~ca & ~cb).sum())
            either_wrong = int((~ca | ~cb).sum())
            comp_rows.append({
                "eval_subset": sname,
                "section": "pairwise",
                "metric_key": pname,
                "n_rows": n,
                "value_1": round(agree, 4),
                "value_2": round(both_wrong / n, 4),
                "value_3": round(both_wrong / max(either_wrong, 1), 4),
                "count_num": both_wrong,
                "count_den": either_wrong,
                "detail": "value_1=agreement, value_2=double_fault_rate, value_3=error_jaccard",
            })

        # Individual expert stats
        for ename, pe, ye, ce in (("E1_sg43_d0_avg", p1, y1, c1), ("E2_llama_rcn_lr", p2, y2, c2), ("E3_qwen_evid_sib_lr", p3, y3, c3)):
            met = evaluate_full_metrics(df_s, pe, ye, y1, ename, sname, n_boot=500, seed=SEED)
            comp_rows.append({
                "eval_subset": sname,
                "section": "individual_expert",
                "metric_key": ename,
                "n_rows": n,
                "value_1": met["macro_f1"],
                "value_2": met["accuracy"],
                "value_3": met["f1_cnr"],
                "count_num": int(ce.sum()),
                "count_den": n,
                "detail": f"CR={met['f1_cr']:.4f} Amb={met['f1_amb']:.4f} CNR={met['f1_cnr']:.4f} recCNR={met['rec_cnr']:.4f} Mix={met['mixed_exact']}/{met['mixed_n']} SFD={met['same_false_div']}/{met['same_n']} resc={met['rescues_vs_ref']} harm={met['regressions_vs_ref']}",
            })

        # Unique correct, all wrong, oracle coverage
        uniq1 = int((c1 & ~c2 & ~c3).sum())
        uniq2 = int((~c1 & c2 & ~c3).sum())
        uniq3 = int((~c1 & ~c2 & c3).sum())
        all_wrong = int((~c1 & ~c2 & ~c3).sum())
        oracle_cov = int((c1 | c2 | c3).sum())
        all_wrong_by_cls = {LABELS[c]: int(((~c1 & ~c2 & ~c3) & (ys == c)).sum()) for c in range(3)}
        for mkey, num in (
            ("unique_correct_E1_only", uniq1),
            ("unique_correct_E2_only", uniq2),
            ("unique_correct_E3_only", uniq3),
            ("all_3_experts_wrong", all_wrong),
            ("oracle_at_least_1_correct", oracle_cov),
        ):
            comp_rows.append({
                "eval_subset": sname,
                "section": "coverage",
                "metric_key": mkey,
                "n_rows": n,
                "value_1": round(num / n, 4),
                "value_2": np.nan,
                "value_3": np.nan,
                "count_num": num,
                "count_den": n,
                "detail": f"all_wrong_by_cls={all_wrong_by_cls}" if mkey == "all_3_experts_wrong" else "",
            })

        # Per-class recall of each expert and F4b
        for c, clbl in enumerate(LABELS):
            mc = ys == c
            nc = int(mc.sum())
            comp_rows.append({
                "eval_subset": sname,
                "section": "per_class_recall",
                "metric_key": clbl,
                "n_rows": nc,
                "value_1": round(float(c1[mc].mean()), 4) if nc else np.nan,
                "value_2": round(float(c2[mc].mean()), 4) if nc else np.nan,
                "value_3": round(float(c3[mc].mean()), 4) if nc else np.nan,
                "count_num": int(cf[mc].sum()),
                "count_den": nc,
                "detail": f"value_1=E1, value_2=E2, value_3=E3, F4b_rec={float(cf[mc].mean()):.4f}",
            })

        # Disagreement resolution by F4b
        unanimous = (y1 == y2) & (y2 == y3)
        disag = ~unanimous
        nd = int(disag.sum())
        d_info: dict[str, Any] = {"n_disagree": nd, "pct_disagree": round(100.0 * nd / n, 2)}
        for regime_name, rmask in (
            ("all_disagree", disag),
            ("E2_E3_agree_vs_E1", (y2 == y3) & (y1 != y2)),
            ("E1_E3_agree_vs_E2", (y1 == y3) & (y2 != y1)),
            ("E1_E2_agree_vs_E3", (y1 == y2) & (y3 != y1)),
            ("all_3_way_split", (y1 != y2) & (y2 != y3) & (y1 != y3)),
        ):
            rn = int(rmask.sum())
            if rn == 0:
                continue
            fol_e1 = int((yf[rmask] == y1[rmask]).sum())
            fol_e2 = int((yf[rmask] == y2[rmask]).sum())
            fol_e3 = int((yf[rmask] == y3[rmask]).sum())
            f_acc = float(cf[rmask].mean())
            e1_acc = float(c1[rmask].mean())
            comp_rows.append({
                "eval_subset": sname,
                "section": "disagreement_resolution",
                "metric_key": regime_name,
                "n_rows": rn,
                "value_1": round(f_acc, 4),
                "value_2": round(e1_acc, 4),
                "value_3": round(fol_e1 / rn, 4),
                "count_num": int(cf[rmask].sum()),
                "count_den": rn,
                "detail": f"follow_E1={fol_e1}/{rn}, follow_E2={fol_e2}/{rn}, follow_E3={fol_e3}/{rn}, F4b_acc={f_acc:.4f}, E1_acc={e1_acc:.4f}",
            })
            d_info[regime_name] = {
                "n": rn, "follow_E1": fol_e1, "follow_E2": fol_e2, "follow_E3": fol_e3,
                "f4b_acc": round(f_acc, 4), "e1_acc": round(e1_acc, 4),
            }
        disag_summary[sname] = d_info

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_FINAL_DIR / "expert_complementarity.csv", index=False)

    # Full 7-subset ablation under identical strict outer-fold isolated stacking protocol
    subsets = [
        ("E1_only", [e1_tr], [e1_dv], [True], "single_expert"),
        ("E2_only", [X_rcn_tr], [X_rcn_dv], [False], "single_expert"),
        ("E3_only_with_enc_sib", [X_es_tr], [X_es_dv], [False], "single_expert_note_E1_coupled_sib"),
        ("E3_only_no_enc_sib_diag", [X_es_no_enc_tr], [X_es_no_enc_dv], [False], "diagnostic_pure_qwen_no_enc_sib"),
        ("E1+E2", [e1_tr, X_rcn_tr], [e1_dv, X_rcn_dv], [True, False], "2_expert_subset"),
        ("E1+E3", [e1_tr, X_es_tr], [e1_dv, X_es_dv], [True, False], "2_expert_subset"),
        ("E2+E3_with_enc_sib", [X_rcn_tr, X_es_tr], [X_rcn_dv, X_es_dv], [False, False], "2_expert_subset_note_E1_coupled_sib"),
        ("E1+E2+E3_F4b_original", [e1_tr, X_rcn_tr, X_es_tr], [e1_dv, X_rcn_dv, X_es_dv], [True, False, False], "full_F4b"),
        ("E1+E2+E3_no_enc_sib_diag", [e1_tr, X_rcn_tr, X_es_no_enc_tr], [e1_dv, X_rcn_dv, X_es_no_enc_dv], [True, False, False], "diagnostic_decoupled_E3"),
    ]
    abl_rows: list[dict[str, Any]] = []
    ref_tr, ref_dv = e1_tr.argmax(1), e1_dv.argmax(1)
    for name, btr, bdv, flags, role in subsets:
        oof_p, dv_p = _strict_stack_subset(btr, bdv, y_tr, folds, flags)
        for sname, df_s, pr_s, r_s, fls in (
            ("train_url5fold_oof", tr, oof_p, ref_tr, folds),
            ("dev_all_308", dv, dv_p, ref_dv, None),
            ("dev_disjoint_190", dv_disj, dv_p[disj], ref_dv[disj], None),
        ):
            met = evaluate_full_metrics(df_s, pr_s, pr_s.argmax(1), r_s, name, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            met["subset_role"] = role
            met["n_experts"] = len(btr)
            met["e3_uses_enc_derived_sib"] = "E3" in name and "no_enc_sib" not in name
            abl_rows.append(met)

    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(OUT_FINAL_DIR / "expert_ablation.csv", index=False)
    print(f"[2A] Saved expert_complementarity.csv ({len(comp_df)} rows) & expert_ablation.csv ({len(abl_df)} rows)")
    return comp_df, abl_df, disag_summary


def run_2b_f4b_vs_average(
    data: UnifiedData,
    e1_tr: np.ndarray, e1_dv: np.ndarray,
    e2_tr: np.ndarray, e2_dv: np.ndarray,
    e3_tr: np.ndarray, e3_dv: np.ndarray,
    f4b_tr: np.ndarray, f4b_dv: np.ndarray,
    X_rcn_tr: np.ndarray, X_rcn_dv: np.ndarray,
    X_es_tr: np.ndarray, X_es_dv: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    dv_disj = dv.iloc[np.flatnonzero(disj)].reset_index(drop=True)

    f1_tr = (e1_tr + e2_tr + e3_tr) / 3.0
    f1_dv = (e1_dv + e2_dv + e3_dv) / 3.0

    # Diagnostic controls (fit strictly outer-fold for OOF, full train for Dev)
    f1_recal_tr = np.zeros_like(f1_tr)
    f1_wavg_tr = np.zeros_like(f1_tr)
    w_folds = []
    coef_folds = []
    inter_folds = []
    for fd in sorted(np.unique(folds)):
        ot, ov = folds != fd, folds == fd
        e2_in, e2_ov, _, _ = nested_url_cv_fit_predict(X_rcn_tr[ot], y_tr[ot], folds[ot], X_rcn_tr[ov], _lr_fit_predict, LR_C_GRID)
        e3_in, e3_ov, _, _ = nested_url_cv_fit_predict(X_es_tr[ot], y_tr[ot], folds[ot], X_es_tr[ov], _lr_fit_predict, LR_C_GRID)
        f1_ot = (e1_tr[ot] + e2_in + e3_in) / 3.0
        f1_ov = (e1_tr[ov] + e2_ov + e3_ov) / 3.0
        f1_recal_tr[ov] = _fit_intercept_only_recal(f1_ot, y_tr[ot], f1_ov)
        w_ov, w_k = _fit_scalar_weighted_avg([e1_tr[ot], e2_in, e3_in], y_tr[ot], [e1_tr[ov], e2_ov, e3_ov])
        f1_wavg_tr[ov] = w_ov
        w_folds.append(w_k)

        pipe_k, _ = _fit_best_lr_pipe(np.hstack([e1_tr[ot], e2_in, e3_in]), y_tr[ot], folds[ot])
        coef_folds.append(pipe_k.named_steps["logisticregression"].coef_.copy())
        inter_folds.append(pipe_k.named_steps["logisticregression"].intercept_.copy())

    f1_recal_dv = _fit_intercept_only_recal(f1_tr, y_tr, f1_dv)
    f1_wavg_dv, w_full = _fit_scalar_weighted_avg([e1_tr, e2_tr, e3_tr], y_tr, [e1_dv, e2_dv, e3_dv])
    pipe_full, best_c_full = _fit_best_lr_pipe(np.hstack([e1_tr, e2_tr, e3_tr]), y_tr, folds)
    lr_full = pipe_full.named_steps["logisticregression"]
    sc_full = pipe_full.named_steps["standardscaler"]

    feat_names = [f"{e}_{c}" for e in ("E1_enc", "E2_llama", "E3_qwen") for c in ("CR", "Amb", "CNR")]
    coef_arr = np.stack(coef_folds, axis=0)
    inter_arr = np.stack(inter_folds, axis=0)

    coef_payload = {
        "feature_names": feat_names,
        "class_order": LABELS,
        "full_train_selected_C": best_c_full,
        "full_train_scaler_mean": np.round(sc_full.mean_, 6).tolist(),
        "full_train_scaler_scale": np.round(sc_full.scale_, 6).tolist(),
        "full_train_coef_3x9": np.round(lr_full.coef_, 6).tolist(),
        "full_train_intercept_3": np.round(lr_full.intercept_, 6).tolist(),
        "outer_5fold_coef_mean_3x9": np.round(coef_arr.mean(axis=0), 6).tolist(),
        "outer_5fold_coef_std_3x9": np.round(coef_arr.std(axis=0), 6).tolist(),
        "outer_5fold_intercept_mean_3": np.round(inter_arr.mean(axis=0), 6).tolist(),
        "diag_scalar_wavg_full_weights": np.round(w_full, 4).tolist(),
        "diag_scalar_wavg_fold_mean": np.round(np.mean(w_folds, axis=0), 4).tolist(),
        "diag_scalar_wavg_fold_std": np.round(np.std(w_folds, axis=0), 4).tolist(),
        "note": "Standardized LR coefficients indicate linear associations within correlated expert probs, NOT causal effects.",
    }
    (OUT_FINAL_DIR / "f4b_lr_coefficients.json").write_text(json.dumps(coef_payload, indent=2))

    # Build comparison table vs F1
    rows: list[dict[str, Any]] = []
    variants = [
        ("F1_avg_3exp_E1_E2_E3", f1_tr, f1_dv, "primary_equal_avg_control"),
        ("diag_F1_intercept_recal_only", f1_recal_tr, f1_recal_dv, "diagnostic_prior_shift_only"),
        ("diag_scalar_weighted_avg", f1_wavg_tr, f1_wavg_dv, "diagnostic_scalar_weights_only"),
        ("F4b_lr_stack_expert_probs", f4b_tr, f4b_dv, "primary_learned_9x3_stacking"),
    ]
    for name, ptr, pdv, role in variants:
        for sname, df_s, pr_s, r_s, fls in (
            ("train_url5fold_oof", tr, ptr, f1_tr.argmax(1), folds),
            ("dev_all_308", dv, pdv, f1_dv.argmax(1), None),
            ("dev_disjoint_190", dv_disj, pdv[disj], f1_dv[disj].argmax(1), None),
        ):
            met = evaluate_full_metrics(df_s, pr_s, pr_s.argmax(1), r_s, name, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            met["role"] = role
            met["ref_model"] = "F1_avg_3exp_E1_E2_E3"
            met["n_flips_vs_F1"] = int((pr_s.argmax(1) != r_s).sum())
            rows.append(met)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_FINAL_DIR / "f4b_vs_average.csv", index=False)
    print(f"[2B] Saved f4b_vs_average.csv ({len(df_out)} rows) & f4b_lr_coefficients.json (wavg={coef_payload['diag_scalar_wavg_full_weights']})")
    return df_out, coef_payload


def run_2c_arch_c_retrospective(
    data: UnifiedData,
    e1_tr: np.ndarray, e1_dv: np.ndarray,
    X_rcn_tr: np.ndarray, X_rcn_dv: np.ndarray,
) -> pd.DataFrame:
    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    dv_disj = dv.iloc[np.flatnonzero(disj)].reset_index(drop=True)
    ref_tr = tr["pred__ensemble_raw"].to_numpy(int)
    ref_dv = dv["pred__ensemble_raw"].to_numpy(int)
    ref_dj = ref_dv[disj]

    X_base_tr = build_base_features(tr, data.sigs_tr)
    X_base_dv = build_base_features(dv, data.sigs_dv)
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_suff_dv, X_ns_dv = build_evidence_features_clean(data.dv_evid)
    X_sib_ob_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, tr["p_cr__ensemble_raw"].to_numpy(float))
    X_sib_ob_dv, _ = build_sibling_relative_evidence(dv, data.dv_evid, dv["p_cr__ensemble_raw"].to_numpy(float))
    X_sib_e1_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, e1_tr[:, 0])
    X_sib_e1_dv, _ = build_sibling_relative_evidence(dv, data.dv_evid, e1_dv[:, 0])
    X_enc_tr = np.hstack([data.enc_tr["sg43"], data.enc_tr["d0"]])
    X_enc_dv = np.hstack([data.enc_dv["sg43"], data.enc_dv["d0"]])

    # Swapped evidence (within m>=2 turns only, strictly zero gold)
    sw_tr_ev = swap_evid_df_within_turns(data.tr_evid, tr["turn_key"].to_numpy())
    sw_dv_ev = swap_evid_df_within_turns(data.dv_evid, dv["turn_key"].to_numpy())
    X_suff_sw_tr, X_ns_sw_tr = build_evidence_features_clean(sw_tr_ev)
    X_suff_sw_dv, X_ns_sw_dv = build_evidence_features_clean(sw_dv_ev)
    X_sib_ob_sw_tr, _ = build_sibling_relative_evidence(tr, sw_tr_ev, tr["p_cr__ensemble_raw"].to_numpy(float))
    X_sib_ob_sw_dv, _ = build_sibling_relative_evidence(dv, sw_dv_ev, dv["p_cr__ensemble_raw"].to_numpy(float))
    X_sib_e1_sw_tr, _ = build_sibling_relative_evidence(tr, sw_tr_ev, e1_tr[:, 0])
    X_sib_e1_sw_dv, _ = build_sibling_relative_evidence(dv, sw_dv_ev, e1_dv[:, 0])

    # Ladder
    ladder = [
        ("A0_base_only", X_base_tr, X_base_dv, "ladder"),
        ("evid_suff_only_no_base", X_suff_tr, X_suff_dv, "ladder"),
        ("evid_full_only_no_base", np.hstack([X_suff_tr, X_ns_tr]), np.hstack([X_suff_dv, X_ns_dv]), "ladder"),
        ("A1_base_plus_suff_only", np.hstack([X_base_tr, X_suff_tr]), np.hstack([X_base_dv, X_suff_dv]), "ladder"),
        ("A2_base_without_suff", np.hstack([X_base_tr, X_ns_tr]), np.hstack([X_base_dv, X_ns_dv]), "ladder"),
        ("A3_arch_c_original", np.hstack([X_base_tr, X_suff_tr, X_ns_tr]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv]), "ladder"),
        ("S2_arch_c_plus_sibling", np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_ob_tr]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_ob_dv]), "ladder"),
        ("M6_archc_plus_llama_concepts", np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_ob_tr, X_rcn_tr]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_ob_dv, X_rcn_dv]), "ladder"),
        ("M10_unified_full", np.hstack([data.enc_tr["sg42"], X_enc_tr, X_base_tr, X_rcn_tr, X_suff_tr, X_ns_tr, X_sib_e1_tr]), np.hstack([data.enc_dv["sg42"], X_enc_dv, X_base_dv, X_rcn_dv, X_suff_dv, X_ns_dv, X_sib_e1_dv]), "ladder"),
        # Retrained sibling-swapped controls
        ("retrained_swap_S2_archc_sib", np.hstack([X_base_tr, X_suff_sw_tr, X_ns_sw_tr, X_sib_ob_sw_tr]), np.hstack([X_base_dv, X_suff_sw_dv, X_ns_sw_dv, X_sib_ob_sw_dv]), "swap_retrained"),
        ("retrained_swap_M6", np.hstack([X_base_tr, X_suff_sw_tr, X_ns_sw_tr, X_sib_ob_sw_tr, X_rcn_tr]), np.hstack([X_base_dv, X_suff_sw_dv, X_ns_sw_dv, X_sib_ob_sw_dv, X_rcn_dv]), "swap_retrained"),
        ("retrained_swap_M9", np.hstack([X_enc_tr, X_rcn_tr, X_suff_sw_tr, X_ns_sw_tr, X_sib_e1_sw_tr]), np.hstack([X_enc_dv, X_rcn_dv, X_suff_sw_dv, X_ns_sw_dv, X_sib_e1_sw_dv]), "swap_retrained"),
    ]
    rows: list[dict[str, Any]] = []
    for name, Xt, Xd, cat in ladder:
        oof_p, dv_p, _, fp = nested_url_cv_fit_predict(Xt, y_tr, folds, Xd, _lr_fit_predict, LR_C_GRID)
        for sname, df_s, pr_s, r_s, fls in (
            ("train_url5fold_oof", tr, oof_p, ref_tr, folds),
            ("dev_all_308", dv, dv_p, ref_dv, None),
            ("dev_disjoint_190", dv_disj, dv_p[disj], ref_dj, None),
        ):
            met = evaluate_full_metrics(df_s, pr_s, pr_s.argmax(1), r_s, name, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            met["category"] = cat
            met["n_features"] = Xt.shape[1]
            met["flip_rate_vs_clean"] = np.nan
            rows.append(met)

    # Fixed-model inference-time sibling-swap intervention (CPU)
    # Train on CLEAN real evidence per outer fold -> evaluate on CLEAN vs SWAPPED at inference time
    fixed_specs = [
        ("S2_arch_c_plus_sibling",
         np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_ob_tr]), np.hstack([X_base_tr, X_suff_sw_tr, X_ns_sw_tr, X_sib_ob_sw_tr]),
         np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_ob_dv]), np.hstack([X_base_dv, X_suff_sw_dv, X_ns_sw_dv, X_sib_ob_sw_dv])),
        ("M6_archc_plus_llama_concepts",
         np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_ob_tr, X_rcn_tr]), np.hstack([X_base_tr, X_suff_sw_tr, X_ns_sw_tr, X_sib_ob_sw_tr, X_rcn_tr]),
         np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_ob_dv, X_rcn_dv]), np.hstack([X_base_dv, X_suff_sw_dv, X_ns_sw_dv, X_sib_ob_sw_dv, X_rcn_dv])),
        ("M9_unified_no_ourbase",
         np.hstack([X_enc_tr, X_rcn_tr, X_suff_tr, X_ns_tr, X_sib_e1_tr]), np.hstack([X_enc_tr, X_rcn_tr, X_suff_sw_tr, X_ns_sw_tr, X_sib_e1_sw_tr]),
         np.hstack([X_enc_dv, X_rcn_dv, X_suff_dv, X_ns_dv, X_sib_e1_dv]), np.hstack([X_enc_dv, X_rcn_dv, X_suff_sw_dv, X_ns_sw_dv, X_sib_e1_sw_dv])),
    ]
    for mname, Xc_tr, Xs_tr, Xc_dv, Xs_dv in fixed_specs:
        oof_c = np.zeros((len(tr), 3))
        oof_s = np.zeros((len(tr), 3))
        for fd in sorted(np.unique(folds)):
            ot, ov = folds != fd, folds == fd
            pipe_k, _ = _fit_best_lr_pipe(Xc_tr[ot], y_tr[ot], folds[ot])
            oof_c[ov] = pipe_k.predict_proba(Xc_tr[ov])
            oof_s[ov] = pipe_k.predict_proba(Xs_tr[ov])
        pipe_f, _ = _fit_best_lr_pipe(Xc_tr, y_tr, folds)
        dv_c = pipe_f.predict_proba(Xc_dv)
        dv_s = pipe_f.predict_proba(Xs_dv)
        for sname, df_s, pc, ps, r_s, fls in (
            ("train_url5fold_oof", tr, oof_c, oof_s, ref_tr, folds),
            ("dev_all_308", dv, dv_c, dv_s, ref_dv, None),
            ("dev_disjoint_190", dv_disj, dv_c[disj], dv_s[disj], ref_dj, None),
        ):
            met = evaluate_full_metrics(df_s, ps, ps.argmax(1), pc.argmax(1), f"fixed_swap_{mname}", sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            met["category"] = "swap_fixed_inference"
            met["n_features"] = Xc_tr.shape[1]
            met["flip_rate_vs_clean"] = round(float((ps.argmax(1) != pc.argmax(1)).mean()), 4)
            rows.append(met)

    # Also fixed-model swap on F4b (E1, E2 clean; E3 receives swapped Qwen evidence+sibling)
    X_es_c_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_e1_tr])
    X_es_s_tr = np.hstack([X_suff_sw_tr, X_ns_sw_tr, X_sib_e1_sw_tr])
    X_es_c_dv = np.hstack([X_suff_dv, X_ns_dv, X_sib_e1_dv])
    X_es_s_dv = np.hstack([X_suff_sw_dv, X_ns_sw_dv, X_sib_e1_sw_dv])
    f4b_c_oof = np.zeros((len(tr), 3))
    f4b_s_oof = np.zeros((len(tr), 3))
    for fd in sorted(np.unique(folds)):
        ot, ov = folds != fd, folds == fd
        e2_in, e2_ov, _, _ = nested_url_cv_fit_predict(X_rcn_tr[ot], y_tr[ot], folds[ot], X_rcn_tr[ov], _lr_fit_predict, LR_C_GRID)
        e3_pipe, _ = _fit_best_lr_pipe(X_es_c_tr[ot], y_tr[ot], folds[ot])
        e3_in, _, _, _ = nested_url_cv_fit_predict(X_es_c_tr[ot], y_tr[ot], folds[ot], X_es_c_tr[ov], _lr_fit_predict, LR_C_GRID)
        e3_ov_c = e3_pipe.predict_proba(X_es_c_tr[ov])
        e3_ov_s = e3_pipe.predict_proba(X_es_s_tr[ov])
        meta_pipe, _ = _fit_best_lr_pipe(np.hstack([e1_tr[ot], e2_in, e3_in]), y_tr[ot], folds[ot])
        f4b_c_oof[ov] = meta_pipe.predict_proba(np.hstack([e1_tr[ov], e2_ov, e3_ov_c]))
        f4b_s_oof[ov] = meta_pipe.predict_proba(np.hstack([e1_tr[ov], e2_ov, e3_ov_s]))

    e2_full_oof, e2_full_dv, _, _ = nested_url_cv_fit_predict(X_rcn_tr, y_tr, folds, X_rcn_dv, _lr_fit_predict, LR_C_GRID)
    e3_full_oof, _, _, _ = nested_url_cv_fit_predict(X_es_c_tr, y_tr, folds, X_es_c_dv, _lr_fit_predict, LR_C_GRID)
    e3_full_pipe, _ = _fit_best_lr_pipe(X_es_c_tr, y_tr, folds)
    e3_dv_c = e3_full_pipe.predict_proba(X_es_c_dv)
    e3_dv_s = e3_full_pipe.predict_proba(X_es_s_dv)
    f4b_full_pipe, _ = _fit_best_lr_pipe(np.hstack([e1_tr, e2_full_oof, e3_full_oof]), y_tr, folds)
    f4b_c_dv = f4b_full_pipe.predict_proba(np.hstack([e1_dv, e2_full_dv, e3_dv_c]))
    f4b_s_dv = f4b_full_pipe.predict_proba(np.hstack([e1_dv, e2_full_dv, e3_dv_s]))

    for sname, df_s, pc, ps, r_s, fls in (
        ("train_url5fold_oof", tr, f4b_c_oof, f4b_s_oof, ref_tr, folds),
        ("dev_all_308", dv, f4b_c_dv, f4b_s_dv, ref_dv, None),
        ("dev_disjoint_190", dv_disj, f4b_c_dv[disj], f4b_s_dv[disj], ref_dj, None),
    ):
        met = evaluate_full_metrics(df_s, ps, ps.argmax(1), pc.argmax(1), "fixed_swap_F4b_lr_stack_expert_probs", sname, folds=fls, n_boot=N_BOOT, seed=SEED)
        met["category"] = "swap_fixed_inference"
        met["n_features"] = 9
        met["flip_rate_vs_clean"] = round(float((ps.argmax(1) != pc.argmax(1)).mean()), 4)
        rows.append(met)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_FINAL_DIR / "arch_c_retrospective.csv", index=False)
    print(f"[2C] Saved arch_c_retrospective.csv ({len(out_df)} rows)")
    return out_df


def run_2d_generalization_gap(
    data: UnifiedData,
    e1_tr: np.ndarray, e1_dv: np.ndarray,
    e2_tr: np.ndarray, e2_dv: np.ndarray,
    e3_tr: np.ndarray, e3_dv: np.ndarray,
    f4b_tr: np.ndarray, f4b_dv: np.ndarray,
) -> pd.DataFrame:
    tr, dv, disj = data.tr, data.dv, data.disj_mask
    ev_blind = load_eval_inputs_blind()
    ov_mask = ~disj
    folds = tr["fold"].to_numpy(int)

    # Load Dev annotator agreement from data/dev.csv
    raw_dv = pd.read_csv(ROOT / "data" / "dev.csv", usecols=["annotator1", "annotator2", "annotator3", "clarity_label"])
    ev_to_cl = {
        "Explicit": "Clear Reply",
        "Implicit": "Ambivalent", "Dodging": "Ambivalent", "General": "Ambivalent",
        "Deflection": "Ambivalent", "Partial/half-answer": "Ambivalent",
        "Declining to answer": "Clear Non-Reply", "Claims ignorance": "Clear Non-Reply", "Clarification": "Clear Non-Reply",
    }
    ann_agree = []
    for _, r in raw_dv.iterrows():
        cs = [ev_to_cl.get(str(r[c]), "") for c in ("annotator1", "annotator2", "annotator3")]
        ann_agree.append(float(len(set(cs)) == 1))
    ann_agree_arr = np.array(ann_agree, dtype=float)

    rows: list[dict[str, Any]] = []

    def _add(section: str, subset: str, metric: str, val: Any, extra: str = "") -> None:
        rows.append({"section": section, "subset": subset, "metric": metric, "value": val, "evidence_tier": extra})

    # 1. Composition & prevalence
    for sname, df_s, pf, p1, p2, p3, am in (
        ("train_oof_3448", tr, f4b_tr, e1_tr, e2_tr, e3_tr, None),
        ("dev_all_308", dv, f4b_dv, e1_dv, e2_dv, e3_dv, ann_agree_arr),
        ("dev_overlap_118", dv.iloc[np.flatnonzero(ov_mask)], f4b_dv[ov_mask], e1_dv[ov_mask], e2_dv[ov_mask], e3_dv[ov_mask], ann_agree_arr[ov_mask]),
        ("dev_disjoint_190", dv.iloc[np.flatnonzero(disj)], f4b_dv[disj], e1_dv[disj], e2_dv[disj], e3_dv[disj], ann_agree_arr[disj]),
    ):
        ys = df_s["gold_3class_idx"].to_numpy(int)
        n = len(ys)
        _add("composition", sname, "n_rows", n, "observed")
        _add("composition", sname, "n_urls", int(df_s["url_key"].nunique()), "observed")
        for c, lbl in enumerate(LABELS):
            _add("composition", sname, f"class_pct_{lbl}", round(100.0 * float((ys == c).mean()), 2), "observed")
            _add("composition", sname, f"class_count_{lbl}", int((ys == c).sum()), "observed")
        aw = df_s["interview_answer"].fillna("").map(lambda s: len(str(s).split())).to_numpy(float)
        _add("composition", sname, "answer_words_median", round(float(np.median(aw)), 1), "observed")
        _add("composition", sname, "answer_words_p90", round(float(np.percentile(aw, 90)), 1), "observed")
        _add("composition", sname, "multi_q_row_pct", round(100.0 * float((df_s["turn_size"].to_numpy(int) >= 2).mean()), 2), "observed")
        if am is not None:
            _add("composition", sname, "dev_3ann_unanimous_pct", round(100.0 * float(am.mean()), 2), "observed")

        # F4b & E1 performance + calibration + confidence
        yh = pf.argmax(1)
        f1_pc = f1_score(ys, yh, labels=[0, 1, 2], average=None, zero_division=0)
        _add("performance", sname, "F4b_macro_f1", round(float(f1_pc.mean()), 4), "supported_fact")
        _add("performance", sname, "E1_macro_f1", round(float(f1_score(ys, p1.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)), 4), "supported_fact")
        _add("performance", sname, "F4b_f1_CR", round(float(f1_pc[0]), 4), "supported_fact")
        _add("performance", sname, "F4b_f1_Amb", round(float(f1_pc[1]), 4), "supported_fact")
        _add("performance", sname, "F4b_f1_CNR", round(float(f1_pc[2]), 4), "supported_fact")
        _add("performance", sname, "F4b_mean_max_conf", round(float(pf.max(1).mean()), 4), "supported_fact")
        _add("performance", sname, "E1_mean_max_conf", round(float(p1.max(1).mean()), 4), "supported_fact")
        _add("performance", sname, "E1_ece_10", round(compute_ece(p1, ys, 10), 4), "supported_fact: 1-fold OOF overconfidence vs 5-fold Dev ensemble")
        _add("performance", sname, "F4b_ece_10", round(compute_ece(pf, ys, 10), 4), "supported_fact")
        _add("performance", sname, "F4b_brier", round(compute_brier_multiclass(pf, ys), 4), "supported_fact")
        # Meta-feature shift
        for ename, pe in (("E1", p1), ("E2u", p2), ("E3u", p3)):
            ent = float((-np.sum(np.clip(pe, 1e-9, 1.0) * np.log(np.clip(pe, 1e-9, 1.0)), axis=1)).mean())
            _add("meta_shift", sname, f"{ename}_mean_entropy", round(ent, 4), "supported_fact")
            _add("meta_shift", sname, f"{ename}_mean_p_cnr", round(float(pe[:, 2].mean()), 4), "supported_fact")

    # Blind Eval text stats ONLY (no gold!)
    aw_ev = ev_blind["answer_words"].to_numpy(float)
    _add("composition", "eval_237_blind_input_only", "n_rows", len(ev_blind), "observed_no_gold")
    _add("composition", "eval_237_blind_input_only", "n_urls", int(ev_blind["url_key"].nunique()), "observed_no_gold")
    _add("composition", "eval_237_blind_input_only", "answer_words_median", round(float(np.median(aw_ev)), 1), "observed_no_gold")
    _add("composition", "eval_237_blind_input_only", "answer_words_p90", round(float(np.percentile(aw_ev, 90)), 1), "observed_no_gold")
    _add("composition", "eval_237_blind_input_only", "multi_q_row_pct", round(100.0 * float((ev_blind["turn_size"].to_numpy(int) >= 2).mean()), 2), "observed_no_gold")

    # 2. Fold-to-fold variance of F4b and E1
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    f4b_folds = [float(f1_score(y_tr[folds == fd], f4b_tr[folds == fd].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)) for fd in sorted(np.unique(folds))]
    e1_folds = [float(f1_score(y_tr[folds == fd], e1_tr[folds == fd].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)) for fd in sorted(np.unique(folds))]
    _add("fold_variance", "train_5fold", "F4b_fold_f1_list", str([round(x, 4) for x in f4b_folds]), "supported_fact")
    _add("fold_variance", "train_5fold", "F4b_fold_mean_std", f"{np.mean(f4b_folds):.4f} +/- {np.std(f4b_folds):.4f}", "supported_fact")
    _add("fold_variance", "train_5fold", "F4b_fold_range", f"[{min(f4b_folds):.4f}, {max(f4b_folds):.4f}]", "supported_fact")
    _add("fold_variance", "train_5fold", "E1_fold_mean_std", f"{np.mean(e1_folds):.4f} +/- {np.std(e1_folds):.4f}", "supported_fact")

    # 3. URL-clustered resampling simulation on Train OOF (5,000 draws matching Dev=56 URLs & Disjoint=17 URLs)
    rng = np.random.default_rng(SEED)
    urls = tr["url_key"].to_numpy()
    uniq_u = np.unique(urls)
    url_idx = {u: np.flatnonzero(urls == u) for u in uniq_u}
    f4b_pred_tr = f4b_tr.argmax(1)
    oof_f4b_f1 = float(f1_score(y_tr, f4b_pred_tr, labels=[0, 1, 2], average="macro", zero_division=0))
    dev_f4b_f1 = float(f1_score(dv["gold_3class_idx"].to_numpy(int), f4b_dv.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0))
    dj_f4b_f1 = float(f1_score(dv["gold_3class_idx"].to_numpy(int)[disj], f4b_dv[disj].argmax(1), labels=[0, 1, 2], average="macro", zero_division=0))

    for sim_name, k_urls, obs_val in (
        ("sim_dev_sized_56_urls", 56, dev_f4b_f1),
        ("sim_disjoint_sized_17_urls", 17, dj_f4b_f1),
    ):
        sim_scores = np.zeros(5000, dtype=np.float64)
        sim_sizes = np.zeros(5000, dtype=int)
        for b in range(5000):
            chosen = rng.choice(uniq_u, size=k_urls, replace=False)
            idx = np.concatenate([url_idx[u] for u in chosen])
            sim_sizes[b] = len(idx)
            sim_scores[b] = f1_score(y_tr[idx], f4b_pred_tr[idx], labels=[0, 1, 2], average="macro", zero_division=0)
        p_ge_obs = float(np.mean(sim_scores >= obs_val))
        _add("url_resampling_5000", sim_name, "mean_f1", round(float(sim_scores.mean()), 4), "simulation")
        _add("url_resampling_5000", sim_name, "std_f1", round(float(sim_scores.std()), 4), "simulation")
        _add("url_resampling_5000", sim_name, "p025_p975", f"[{np.percentile(sim_scores, 2.5):.4f}, {np.percentile(sim_scores, 97.5):.4f}]", "simulation")
        _add("url_resampling_5000", sim_name, "p005_p995", f"[{np.percentile(sim_scores, 0.5):.4f}, {np.percentile(sim_scores, 99.5):.4f}]", "simulation")
        _add("url_resampling_5000", sim_name, "observed_f1", round(obs_val, 4), "observed")
        _add("url_resampling_5000", sim_name, "observed_minus_oof", round(obs_val - oof_f4b_f1, 4), "observed")
        _add("url_resampling_5000", sim_name, "prob_sim_ge_observed", round(p_ge_obs, 4), "simulation: sampling variance only")
        _add("url_resampling_5000", sim_name, "median_rows_drawn", int(np.median(sim_sizes)), "simulation")

    # 4. Categorized gap explanations
    _add("explanation_taxonomy", "all", "1_single_fold_oof_vs_5fold_dev_ensemble", "Dev averages 5 fold encoders; E1 jumps OOF->Dev and ECE drops drastically", "experimentally_supported")
    _add("explanation_taxonomy", "all", "2_small_cnr_and_url_sampling_variance", "Dev has only 23 CNR rows (Disjoint 14); URL resampling shows wide spread", "experimentally_supported")
    _add("explanation_taxonomy", "all", "3_disjoint_vs_overlap_composition", "Overlap-118 vs Disjoint-190 differ in annotator agreement, class balance, and length", "evidence_backed_unconfirmed")
    _add("explanation_taxonomy", "all", "4_multiple_looks_at_dev_selection_bias", "F4b was highlighted after inspecting Dev among ~20+ Track 2 variants", "hypothesis_selection_bias_caveat")

    gen_df = pd.DataFrame(rows)
    gen_df.to_csv(OUT_FINAL_DIR / "generalization_analysis.csv", index=False)
    print(f"[2D] Saved generalization_analysis.csv ({len(gen_df)} rows)")
    return gen_df


def run_2e_routing_summary() -> pd.DataFrame:
    r_df = pd.read_csv(OUT_P6_DIR / "t3_strong_encoder_routing.csv")
    # Keep canonical row-level budgets 0.0, 0.1, 0.25, 0.5, 1.0 using u_marg_f1 (learned router) + enc_entropy
    keep_budgets = [0.0, 0.1, 0.25, 0.5, 1.0]
    sub = r_df[
        (r_df["level"] == "row")
        & (r_df["router"].isin(["u_marg_f1", "enc_entropy"]))
        & (r_df["budget"].isin(keep_budgets))
    ].copy()

    # Compute gain retention vs 0% and 100% per (target, eval_subset, router)
    ret_vals = []
    for _, row in sub.iterrows():
        base_m = sub[(sub["target"] == row["target"]) & (sub["eval_subset"] == row["eval_subset"]) & (sub["router"] == row["router"]) & (sub["budget"] == 0.0)]
        full_m = sub[(sub["target"] == row["target"]) & (sub["eval_subset"] == row["eval_subset"]) & (sub["router"] == row["router"]) & (sub["budget"] == 1.0)]
        if not base_m.empty and not full_m.empty:
            b0 = float(base_m.iloc[0]["macro_f1"])
            b1 = float(full_m.iloc[0]["macro_f1"])
            ret = round(100.0 * (float(row["macro_f1"]) - b0) / (b1 - b0), 1) if abs(b1 - b0) > 1e-6 else np.nan
        else:
            ret = np.nan
        ret_vals.append(ret)
    sub["gain_retention_pct"] = ret_vals
    sub["router_signal_availability"] = "pre_llm_zero_leakage (ent_enc, jsd_enc, turn_size, answer_words, is_strict_multi)"
    sub["sibling_cost_note"] = "Qwen exp3_evidence runs per turn; routing any sub-Q triggers full-turn Qwen inference (turn_pct > row_pct)."
    sub["base_encoder_overhead_note"] = "Fixed GPU cost of SG43+D0 (~3.2+ GPU-h train; forward pass required for 100% of rows) NOT included in LLM saving %."
    sub["cost_measurement_status"] = "Qwen tokens/latency=measured JSONL; Llama prefix+sec=measured meta.json; combined 4:1 weighted=model-based estimate"

    keep_cols = [
        "target", "eval_subset", "router", "budget",
        "routed_rows", "row_pct", "routed_turns", "total_turns", "turn_pct",
        "uses_llama", "est_tokens_turn_joint", "token_turn_joint_pct",
        "qwen_prompt_tokens", "qwen_completion_tokens", "qwen_weighted_4to1_tokens", "qwen_weighted_4to1_pct",
        "qwen_latency_s", "qwen_latency_pct",
        "llama_routed_rows", "llama_prefix_tokens", "llama_suffix_tokens", "llama_est_gpu_sec_rcn16",
        "combined_weighted_tok_pct", "effective_llm_saving_pct",
        "macro_f1", "gain_retention_pct", "ece_10", "mixed_exact", "mixed_n", "same_false_div", "same_n",
        "router_signal_availability", "sibling_cost_note", "base_encoder_overhead_note", "cost_measurement_status",
    ]
    out_df = sub[keep_cols].sort_values(["target", "eval_subset", "router", "budget"]).reset_index(drop=True)
    out_df.to_csv(OUT_FINAL_DIR / "routing_cost_summary.csv", index=False)
    print(f"[2E] Saved routing_cost_summary.csv ({len(out_df)} rows)")
    return out_df


def main() -> None:
    ensure_final_dirs()
    data = load_unified_data()
    tr, dv = data.tr, data.dv
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)

    e1_tr = 0.5 * (data.enc_tr["sg43"] + data.enc_tr["d0"])
    e1_dv = 0.5 * (data.enc_dv["sg43"] + data.enc_dv["d0"])
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_suff_dv, X_ns_dv = build_evidence_features_clean(data.dv_evid)
    X_sib_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, e1_tr[:, 0])
    X_sib_dv, _ = build_sibling_relative_evidence(dv, data.dv_evid, e1_dv[:, 0])
    X_rcn_tr = data.concepts_tr[RCN_COLS].to_numpy(np.float64)
    X_rcn_dv = data.concepts_dv[RCN_COLS].to_numpy(np.float64)
    X_es_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_tr])
    X_es_dv = np.hstack([X_suff_dv, X_ns_dv, X_sib_dv])
    X_es_no_enc_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_tr[:, :6]])
    X_es_no_enc_dv = np.hstack([X_suff_dv, X_ns_dv, X_sib_dv[:, :6]])

    e2_tr, e2_dv, _, _ = nested_url_cv_fit_predict(X_rcn_tr, y_tr, folds, X_rcn_dv, _lr_fit_predict, LR_C_GRID)
    e3_tr, e3_dv, _, _ = nested_url_cv_fit_predict(X_es_tr, y_tr, folds, X_es_dv, _lr_fit_predict, LR_C_GRID)
    f4b_tr, f4b_dv, _ = fit_predict_f4b_expert_stack_strict(e1_tr, X_rcn_tr, X_es_tr, y_tr, folds, e1_dv, X_rcn_dv, X_es_dv)

    comp_df, abl_df, disag = run_2a_expert_complementarity(
        data, e1_tr, e1_dv, e2_tr, e2_dv, e3_tr, e3_dv, f4b_tr, f4b_dv,
        X_rcn_tr, X_rcn_dv, X_es_tr, X_es_dv, X_es_no_enc_tr, X_es_no_enc_dv,
    )
    f4b_avg_df, coef_info = run_2b_f4b_vs_average(
        data, e1_tr, e1_dv, e2_tr, e2_dv, e3_tr, e3_dv, f4b_tr, f4b_dv,
        X_rcn_tr, X_rcn_dv, X_es_tr, X_es_dv,
    )
    ac_df = run_2c_arch_c_retrospective(data, e1_tr, e1_dv, X_rcn_tr, X_rcn_dv)
    gen_df = run_2d_generalization_gap(data, e1_tr, e1_dv, e2_tr, e2_dv, e3_tr, e3_dv, f4b_tr, f4b_dv)
    rt_df = run_2e_routing_summary()

    # Save concise diagnostic summary JSON
    (OUT_FINAL_DIR / "goal2_disagreement_summary.json").write_text(json.dumps(disag, indent=2))
    print("\n=== GOAL 2 COMPLETE ===")
    print("Expert ablation (OOF | Dev | Disj):")
    for m in abl_df["model"].unique():
        r0 = abl_df[(abl_df["model"] == m) & (abl_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        r1 = abl_df[(abl_df["model"] == m) & (abl_df["eval_subset"] == "dev_all_308")].iloc[0]
        r2 = abl_df[(abl_df["model"] == m) & (abl_df["eval_subset"] == "dev_disjoint_190")].iloc[0]
        print(f"  {m:28s} | OOF={r0['macro_f1']:.4f} | Dev={r1['macro_f1']:.4f} | Disj={r2['macro_f1']:.4f}")
    print("\nF4b vs Average (OOF | Dev | Disj):")
    for m in f4b_avg_df["model"].unique():
        r0 = f4b_avg_df[(f4b_avg_df["model"] == m) & (f4b_avg_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        r1 = f4b_avg_df[(f4b_avg_df["model"] == m) & (f4b_avg_df["eval_subset"] == "dev_all_308")].iloc[0]
        r2 = f4b_avg_df[(f4b_avg_df["model"] == m) & (f4b_avg_df["eval_subset"] == "dev_disjoint_190")].iloc[0]
        print(f"  {m:30s} | OOF={r0['macro_f1']:.4f} (CI={r0['ci95_lo']:+.4f},{r0['ci95_hi']:+.4f}) | Dev={r1['macro_f1']:.4f} | Disj={r2['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
