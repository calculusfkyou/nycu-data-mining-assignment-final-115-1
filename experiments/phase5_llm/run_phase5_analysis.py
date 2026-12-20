"""Comprehensive zero-leakage analysis for CLARITY Phase 5 (qwen3.5-9b):
- Master ablation table across Dev 308, Disjoint-190, and Train 3,448 (with paired URL 5,000-bootstrap CI + Holm)
- Exp 5.4a & 5.4b: Real routing curves & net utility U(x) incl. LearnedNetUtilityRouter (Train-OOF zero-leak + URL cross-fit)
- Exp 5.5b & Arch C: Zero-leakage Skip-Connection Meta-Arbitrator & Structured Evidence Feature Fusion
- Exp 5.5a vs 5.5b vs 5.3 Judge anchoring & Base-9 recovery diagnostics
- Exp 5.6 Multi-Role slice analysis (mixed/same/high-entropy + ΔF1 per 1k extra tokens)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config import CACHE_P5_DIR, EM_LOCAL_CACHE, EVASION_LABELS, LABELS, LABEL_TO_IDX, OUT_P5_DIR, SUBQ_OUT_DIR, ensure_p5_dirs  # noqa: E402
from common_em import (  # noqa: E402
    BASE9_MODELS,
    compute_net_utility_metrics,
    eval_routing_row_tie_aware,
    exact_mcnemar,
    holm_bonferroni,
    macro_f1_idx,
    mixed_turn_breakdown,
    same_turn_breakdown,
    url_bootstrap_macro_f1_diff,
)
from evaluate_phase5 import (  # noqa: E402
    evaluate_subset,
    fit_train_utility_router,
    load_dev_matrices,
    load_predictions_from_jsonl,
    load_train_matrices,
)
from schemas import SUFFICIENCY_LEVELS  # noqa: E402
from uncertainty_analysis import build_inference_signals  # noqa: E402
from utility_router import DEFAULT_ROUTER_FEATURES, cross_fit_utility_scores_by_url  # noqa: E402

BUDGETS = (0.0, 0.05, 0.10, 0.20, 0.25, 0.30, 0.50, 0.75, 1.0)


def _df_tmp(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "turn_key": df["turn_key"].to_numpy(),
        "clarity_label": df["gold_3class"].to_numpy(),
        "strict_same": df["strict_same"].to_numpy(),
        "strict_mixed": df["strict_mixed"].to_numpy(),
        "strict_mixed_two": df["strict_mixed_two"].to_numpy(),
    }, index=df.index)


def _build_meta_features(
    df: pd.DataFrame,
    sigs: dict[str, np.ndarray],
    llm_pred_df: pd.DataFrame,
    mode: str,
) -> np.ndarray:
    """Strictly zero-GT feature matrices for Exp 5.5b & Arch C ablations."""
    # Base ML/Enc probabilities & disagreement features
    p_ens = df[["p_cr__ensemble_raw", "p_amb__ensemble_raw", "p_cnr__ensemble_raw"]].to_numpy(float)
    p_l3b = df[["p_cr__l3b_lr9to3", "p_amb__l3b_lr9to3", "p_cnr__l3b_lr9to3"]].to_numpy(float)
    p_deb = df[["p_cr__deberta_ce9to3_pair", "p_amb__deberta_ce9to3_pair", "p_cnr__deberta_ce9to3_pair"]].to_numpy(float)
    p_rob = df[["p_cr__roberta_ce3", "p_amb__roberta_ce3", "p_cnr__roberta_ce3"]].to_numpy(float)
    base_extra = np.column_stack([
        sigs["entropy"],
        sigs["b9_vote_entropy"],
        sigs["b9_disagreement_rate"],
        sigs["turn_best_sent_collision"],
        sigs["neg_sem_exclusive_gap"],
        sigs["is_strict_multi"],
    ])
    X_base = np.hstack([p_ens, p_l3b, p_deb, p_rob, base_extra])

    # LLM structured evidence features (NO LLM label — pure Arch C!)
    suff_vals = llm_pred_df["evidence_sufficiency"].astype(str).to_numpy()
    suff_oh = np.column_stack([(suff_vals == lv).astype(float) for lv in SUFFICIENCY_LEVELS])
    qg = llm_pred_df["quote_grounded"].astype(float).to_numpy()[:, None]
    pm = llm_pred_df["projection_match"].astype(float).to_numpy()[:, None]
    q_len = llm_pred_df["answer_evidence_quote"].fillna("").astype(str).map(lambda s: 0.0 if s.upper() == "NONE" else np.log1p(len(s.split()))).to_numpy()[:, None]
    m_empty = llm_pred_df["missing_info"].fillna("").astype(str).map(lambda s: float(s.strip().lower() in {"", "none", "n/a", "no"})).to_numpy()[:, None]
    X_evid = np.hstack([suff_oh, qg, pm, q_len, m_empty])

    # LLM 9-class evasion label one-hot
    ev9_vals = llm_pred_df["evasion_9class"].astype(str).to_numpy()
    ev9_oh = np.column_stack([(ev9_vals == lbl).astype(float) for lbl in EVASION_LABELS])

    if mode == "base_only":
        return X_base
    if mode == "llm_evidence_only":
        return X_evid
    if mode == "arch_c_base_plus_evidence":
        return np.hstack([X_base, X_evid])
    if mode == "llm_label_plus_evidence":
        return np.hstack([ev9_oh, X_evid])
    if mode == "full_meta_arbitrator":
        return np.hstack([X_base, X_evid, ev9_oh])
    raise ValueError(f"Unknown meta feature mode: {mode}")


def _eval_idx_preds(
    df: pd.DataFrame,
    p_idx: np.ndarray,
    p_base: np.ndarray,
    label: str,
    subset_name: str,
    baseline_name: str = "ensemble_raw",
    cost_info: dict[str, Any] | None = None,
    n_boot: int = 5000,
    p_exp1_idx: np.ndarray | None = None,
) -> dict[str, Any]:
    y = df["gold_3class_idx"].to_numpy(int)
    urls = df["url_key"].to_numpy()
    f1_pc = f1_score(y, p_idx, labels=[0, 1, 2], average=None, zero_division=0)
    mb = mixed_turn_breakdown(_df_tmp(df), p_idx, "strict_mixed")
    sb = same_turn_breakdown(_df_tmp(df), p_idx)
    c_new = (p_idx == y)
    c_base = (p_base == y)
    resc = int((~c_base & c_new).sum())
    harm = int((c_base & ~c_new).sum())
    df1, ci_lo, ci_hi = url_bootstrap_macro_f1_diff(urls, y, p_idx, p_base, n_boot=n_boot, seed=42)
    _, _, p_mcn = exact_mcnemar(c_base, c_new)
    rec: dict[str, Any] = {
        "model": label,
        "eval_subset": subset_name,
        "n_rows": len(df),
        "macro_f1_9to3": round(float(f1_pc.mean()), 4),
        "accuracy": round(float(c_new.mean()), 4),
        "f1_cr": round(float(f1_pc[0]), 4),
        "f1_amb": round(float(f1_pc[1]), 4),
        "f1_cnr": round(float(f1_pc[2]), 4),
        "mixed_n": mb["n"],
        "mixed_exact": mb["exact"],
        "mixed_collapsed": mb["failed_constant"],
        "same_n": sb["n"],
        "same_exact": sb["same_exact"],
        "same_false_div": sb["same_false_div"],
        "same_const_wrong": sb["same_const_wrong"],
        "df1_vs_ensraw": round(df1, 4),
        "df1_ens_ci95_lo": round(ci_lo, 4),
        "df1_ens_ci95_hi": round(ci_hi, 4),
        "mcnemar_p_vs_ensraw": round(p_mcn, 5),
        "rescues_vs_ensraw": resc,
        "regressions_vs_ensraw": harm,
        "net_benefit_vs_ensraw": resc - harm,
    }
    if p_exp1_idx is not None:
        d1, l1, h1 = url_bootstrap_macro_f1_diff(urls, y, p_idx, p_exp1_idx, n_boot=n_boot, seed=43)
        _, _, pm1 = exact_mcnemar(p_exp1_idx == y, c_new)
        rec.update({
            "df1_vs_exp1": round(d1, 4),
            "df1_exp1_ci95_lo": round(l1, 4),
            "df1_exp1_ci95_hi": round(h1, 4),
            "mcnemar_p_vs_exp1": round(pm1, 5),
        })
    if cost_info:
        rec.update(cost_info)
    return rec


def run_meta_arbitrator_cv(
    tr: pd.DataFrame,
    sigs_tr: dict[str, np.ndarray],
    tr_llm_df: pd.DataFrame,
    dv: pd.DataFrame,
    sigs_dv: dict[str, np.ndarray],
    dv_llm_df: pd.DataFrame,
    disj_mask: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Zero-leakage Train URL 5-fold CV for Exp 5.5b & Arch C (hyperparameter C chosen strictly on Train CV!)."""
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    modes = [
        "base_only",
        "llm_evidence_only",
        "arch_c_base_plus_evidence",
        "llm_label_plus_evidence",
        "full_meta_arbitrator",
    ]
    rows = []
    full_tr_oof = np.zeros(len(tr), dtype=int)
    full_dv_pred = np.zeros(len(dv), dtype=int)

    for mode in modes:
        X_tr = _build_meta_features(tr, sigs_tr, tr_llm_df, mode)
        X_dv = _build_meta_features(dv, sigs_dv, dv_llm_df, mode)
        X_tr = np.nan_to_num(X_tr, nan=0.0)
        X_dv = np.nan_to_num(X_dv, nan=0.0)

        best_c = 0.5
        best_f1 = -1.0
        best_oof = np.zeros(len(tr), dtype=int)
        for c_val in [0.1, 0.5, 1.0]:
            oof_p = np.zeros(len(tr), dtype=int)
            for fd in sorted(np.unique(folds)):
                tr_m = folds != fd
                va_m = folds == fd
                sc = StandardScaler()
                Xtr_s = sc.fit_transform(X_tr[tr_m])
                Xva_s = sc.transform(X_tr[va_m])
                clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
                clf.fit(Xtr_s, y_tr[tr_m])
                oof_p[va_m] = clf.predict(Xva_s)
            mf1 = macro_f1_idx(y_tr, oof_p)
            if mf1 > best_f1:
                best_f1 = mf1
                best_c = c_val
                best_oof = oof_p

        # Fit final model strictly on FULL Train with Train-CV-selected best_c -> ZERO-SHOT Dev 308 & Disjoint-190
        sc_full = StandardScaler()
        clf_full = LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs")
        clf_full.fit(sc_full.fit_transform(X_tr), y_tr)
        dv_p = clf_full.predict(sc_full.transform(X_dv))

        if mode == "full_meta_arbitrator":
            full_tr_oof = best_oof
            full_dv_pred = dv_p

        for sname, df_s, pred_s in [
            ("train_url5fold_oof", tr, best_oof),
            ("dev_all_308", dv, dv_p),
            ("dev_disjoint_190", dv.iloc[np.flatnonzero(disj_mask)].reset_index(drop=True), dv_p[disj_mask]),
        ]:
            rec = _eval_idx_preds(
                df_s,
                pred_s,
                df_s["pred__ensemble_raw"].to_numpy(int),
                label=f"meta__{mode}",
                subset_name=sname,
                n_boot=5000,
            )
            rec["selected_C_on_train_cv"] = best_c
            rows.append(rec)

    return pd.DataFrame(rows), full_tr_oof, full_dv_pred


def _p5_cache_dir() -> Path:
    env = os.environ.get("CLARITY_P5_CACHE_DIR", "").strip()
    return Path(env) if env else CACHE_P5_DIR


def _resolve_cache_file(filename: str) -> Path:
    p = _p5_cache_dir() / filename
    if p.exists():
        return p
    return CACHE_P5_DIR / filename


def main() -> None:
    ensure_p5_dirs()
    dv, sem_dv, qt_dv, disj_mask = load_dev_matrices()
    tr, sem_tr, qt_tr = load_train_matrices()
    disj_idx = np.flatnonzero(disj_mask)
    dv_d190 = dv.iloc[disj_idx].reset_index(drop=True)

    # Load all available Dev caches (skip partial/truncated caches cleanly)
    dev_specs = [
        ("exp1_direct_nothink", "exp1_direct", _resolve_cache_file("exp1_direct_dev_qwen3.5-9b.jsonl")),
        ("exp1_direct_think", "exp1_direct", _resolve_cache_file("exp1_direct_dev_qwen3.5-9b_think.jsonl")),
        ("exp2_joint", "exp2_joint", _resolve_cache_file("exp2_joint_dev_qwen3.5-9b.jsonl")),
        ("exp3_evidence", "exp3_evidence", _resolve_cache_file("exp3_evidence_dev_qwen3.5-9b.jsonl")),
        ("exp3_evidence_think", "exp3_evidence", _resolve_cache_file("exp3_evidence_dev_qwen3.5-9b_think.jsonl")),
        ("exp5_judge", "exp5_judge", _resolve_cache_file("exp5_judge_dev_qwen3.5-9b.jsonl")),
        ("exp6_multirole", "exp6_multirole", _resolve_cache_file("exp6_multirole_dev_qwen3.5-9b.jsonl")),
    ]
    loaded_dev: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
    for label, ename, cpath in dev_specs:
        if cpath.exists():
            try:
                loaded_dev[label] = load_predictions_from_jsonl(cpath, ename, expected_n=len(dv))
            except ValueError as exc:
                print(f"[WARN] Skipping incomplete/partial cache {label} ({cpath.name}): {exc}")

    # Load Train 3,448 exp3_evidence cache
    tr_exp3_path = _resolve_cache_file("exp3_evidence_train_qwen3.5-9b.jsonl")
    assert tr_exp3_path.exists(), f"Missing Train exp3_evidence cache: {tr_exp3_path}"
    tr_exp3_df, tr_exp3_cost = load_predictions_from_jsonl(tr_exp3_path, "exp3_evidence", expected_n=len(tr))
    dv_exp3_df, _ = loaded_dev["exp3_evidence"]

    # 1. Zero-leakage Skip-Connection Meta-Arbitrator (Exp 5.5b) & Arch C feature fusion
    sigs_tr = build_inference_signals(tr, sem_tr, qt_tr, "ensemble_raw")
    sigs_dv = build_inference_signals(dv, sem_dv, qt_dv, "ensemble_raw")
    meta_df, meta_tr_oof, meta_dv_pred = run_meta_arbitrator_cv(tr, sigs_tr, tr_exp3_df, dv, sigs_dv, dv_exp3_df, disj_mask)
    meta_df.to_csv(OUT_P5_DIR / "phase5_meta_arbitrator.csv", index=False)

    # 2. Master Ablation Table (Dev 308, Disjoint-190, Train 3,448)
    p_exp1_dv = np.array([LABEL_TO_IDX[str(v)] for v in loaded_dev["exp1_direct_nothink"][0]["clarity_from_9class"]], dtype=int)
    master_rows: list[dict[str, Any]] = []
    # Baselines + External refs on Dev 308 & Disjoint-190
    for b_lbl, col in [
        ("internal_ensemble_raw", "pred__ensemble_raw"),
        ("internal_struct_routed_3route", "pred__struct_routed_3route"),
        ("ext_clac_encoder_ens", "pred__clac_encoder_ens"),
        ("ext_clac_prompt_ens", "pred__clac_prompt_ens"),
        ("ext_cse_uoi_s2", "pred__cse_uoi_s2"),
    ]:
        master_rows.append(_eval_idx_preds(dv, dv[col].to_numpy(int), dv["pred__ensemble_raw"].to_numpy(int), b_lbl, "dev_all_308", p_exp1_idx=p_exp1_dv))
        master_rows.append(_eval_idx_preds(dv_d190, dv_d190[col].to_numpy(int), dv_d190["pred__ensemble_raw"].to_numpy(int), b_lbl, "dev_disjoint_190", p_exp1_idx=p_exp1_dv[disj_idx]))

    # All qwen3.5-9b Dev experiments
    for label, (pdf, cost) in loaded_dev.items():
        pm = np.array([LABEL_TO_IDX[str(v)] for v in pdf["clarity_from_9class"]], dtype=int)
        pd_dir = np.array([LABEL_TO_IDX[str(v)] for v in pdf["clarity_3class_direct"]], dtype=int)
        for sname, df_s, pm_s, pd_s, pe1_s, c_s in [
            ("dev_all_308", dv, pm, pd_dir, p_exp1_dv, cost),
            ("dev_disjoint_190", dv_d190, pm[disj_idx], pd_dir[disj_idx], p_exp1_dv[disj_idx], None),
        ]:
            rec = _eval_idx_preds(df_s, pm_s, df_s["pred__ensemble_raw"].to_numpy(int), label, sname, cost_info=c_s, p_exp1_idx=pe1_s)
            rec["macro_f1_direct3"] = round(macro_f1_idx(df_s["gold_3class_idx"].to_numpy(int), pd_s), 4)
            rec["projection_match_rate"] = round(float(pdf["projection_match"].iloc[disj_idx].mean() if sname == "dev_disjoint_190" else pdf["projection_match"].mean()), 4)
            rec["quote_grounded_rate"] = round(float(pdf["quote_grounded"].iloc[disj_idx].mean() if sname == "dev_disjoint_190" else pdf["quote_grounded"].mean()), 4) if "quote_grounded" in pdf.columns else np.nan
            master_rows.append(rec)

    # Add Exp 5.5b full meta-arbitrator + Train 3,448 exp3_evidence & meta_arbitrator
    master_rows.append(_eval_idx_preds(dv, meta_dv_pred, dv["pred__ensemble_raw"].to_numpy(int), "exp5b_meta_arbitrator_zero_dev_leak", "dev_all_308", p_exp1_idx=p_exp1_dv))
    master_rows.append(_eval_idx_preds(dv_d190, meta_dv_pred[disj_idx], dv_d190["pred__ensemble_raw"].to_numpy(int), "exp5b_meta_arbitrator_zero_dev_leak", "dev_disjoint_190", p_exp1_idx=p_exp1_dv[disj_idx]))
    tr_exp3_idx = np.array([LABEL_TO_IDX[str(v)] for v in tr_exp3_df["clarity_from_9class"]], dtype=int)
    master_rows.append(_eval_idx_preds(tr, tr["pred__ensemble_raw"].to_numpy(int), tr["pred__ensemble_raw"].to_numpy(int), "internal_ensemble_raw", "train_3448"))
    rec_tr3 = _eval_idx_preds(tr, tr_exp3_idx, tr["pred__ensemble_raw"].to_numpy(int), "exp3_evidence", "train_3448", cost_info=tr_exp3_cost)
    rec_tr3["quote_grounded_rate"] = round(float(tr_exp3_df["quote_grounded"].mean()), 4)
    rec_tr3["projection_match_rate"] = round(float(tr_exp3_df["projection_match"].mean()), 4)
    master_rows.append(rec_tr3)
    master_rows.append(_eval_idx_preds(tr, meta_tr_oof, tr["pred__ensemble_raw"].to_numpy(int), "exp5b_meta_arbitrator_oof", "train_3448"))

    master_df = pd.DataFrame(master_rows)
    # Apply Holm-Bonferroni correction across Dev 308 qwen3.5-9b + meta models vs ensemble_raw
    m_dv = (master_df["eval_subset"] == "dev_all_308") & (master_df["model"].isin([*loaded_dev.keys(), "exp5b_meta_arbitrator_zero_dev_leak"]))
    master_df["mcnemar_p_holm_vs_ensraw"] = np.nan
    master_df.loc[m_dv, "mcnemar_p_holm_vs_ensraw"] = [round(p, 5) for p in holm_bonferroni(master_df.loc[m_dv, "mcnemar_p_vs_ensraw"].to_numpy())]
    master_df.to_csv(OUT_P5_DIR / "phase5_master_ablation.csv", index=False)

    # 3. Exp 5.4a & 5.4b: Real Routing Curves & Expected Net Utility (Dev 308, Disjoint-190, Train 3,448 OOF)
    train_router, weights_df = fit_train_utility_router(tr_exp3_path, "exp3_evidence", c_reg=0.5)
    weights_df.to_csv(OUT_P5_DIR / "phase5_utility_router_weights.csv", index=False)

    routing_rows = []
    util_rows = []
    eval_sets = [
        ("dev_all_308", dv, sem_dv, qt_dv, dv_exp3_df),
        ("dev_disjoint_190", dv_d190, sem_dv.iloc[disj_idx].reset_index(drop=True), qt_dv.iloc[disj_idx].reset_index(drop=True), dv_exp3_df.iloc[disj_idx].reset_index(drop=True)),
        ("train_3448_oof", tr, sem_tr, qt_tr, tr_exp3_df),
    ]
    heur_sigs = ["entropy", "inv_max_prob", "inv_margin", "b9_vote_entropy", "b9_disagreement_rate", "turn_best_sent_collision", "answer_words"]
    for sname, df_s, sem_s, qt_s, llm_s in eval_sets:
        sigs_s = build_inference_signals(df_s, sem_s, qt_s, "ensemble_raw")
        y_s = df_s["gold_3class_idx"].to_numpy(int)
        pi_s = df_s["pred__ensemble_raw"].to_numpy(int)
        pl_s = np.array([LABEL_TO_IDX[str(v)] for v in llm_s["clarity_from_9class"]], dtype=int)
        outcome_s = np.where((pi_s != y_s) & (pl_s == y_s), 1, np.where((pi_s == y_s) & (pl_s != y_s), -1, 0))
        feat_s = pd.DataFrame({c: sigs_s[c] for c in DEFAULT_ROUTER_FEATURES})
        dtmp_s = _df_tmp(df_s)

        sig_map: dict[str, tuple[np.ndarray, str]] = {h: (sigs_s[h], "inference_rule") for h in heur_sigs}
        u_cf = cross_fit_utility_scores_by_url(feat_s, outcome_s, df_s["url_key"].to_numpy(), n_folds=5, c_reg=0.5)
        sig_map["learned_u_hat_url_crossfit"] = (u_cf, "learned_url_crossfit")
        if sname != "train_3448_oof":
            sig_map["learned_u_hat_train_oof"] = (train_router.predict_utility(feat_s), "learned_train_oof_zero_dev_leak")
        # Non-deployable oracle rescue reference
        sig_map["oracle_perfect_llm_rescue"] = (np.where((pi_s != y_s) & (pl_s == y_s), 2.0, np.where((pi_s == y_s) & (pl_s != y_s), -1.0, 0.0)), "NON_DEPLOYABLE_ORACLE")

        n_t = 200 if sname == "train_3448_oof" else 1000
        for signame, (sval, validity) in sig_map.items():
            um = compute_net_utility_metrics(sval, outcome_s, n_trials=n_t, seed=2026)
            util_rows.append({"eval_subset": sname, "signal": signame, "validity": validity, **um})
            for b in BUDGETS:
                k = 0 if b <= 0.0 else (len(y_s) if b >= 1.0 else max(1, int(round(len(y_s) * b))))
                ev = eval_routing_row_tie_aware(sval, y_s, pi_s, pl_s, dtmp_s, df_s, k=k, n_trials=n_t, seed=2026)
                routing_rows.append({
                    "eval_subset": sname, "signal": signame, "validity": validity, "budget_target": b,
                    **{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in ev.items()},
                })

        # Random 200-seed baseline
        c_int = (pi_s == y_s)
        c_llm = (pl_s == y_s)
        for b in BUDGETS:
            k = 0 if b <= 0.0 else (len(y_s) if b >= 1.0 else max(1, int(round(len(y_s) * b))))
            rng = np.random.default_rng(42 + int(b * 1000))
            f1s, nets, rescs, regs = [], [], [], []
            for _ in range(200):
                rm = np.zeros(len(y_s), dtype=bool)
                if k > 0:
                    rm[rng.choice(len(y_s), size=k, replace=False)] = True
                pr = np.where(rm, pl_s, pi_s)
                f1s.append(macro_f1_idx(y_s, pr))
                r = int((~c_int & c_llm & rm).sum())
                h = int((c_int & ~c_llm & rm).sum())
                rescs.append(r); regs.append(h); nets.append(r - h)
            routing_rows.append({
                "eval_subset": sname, "signal": "random_200seed", "validity": "baseline", "budget_target": b,
                "routed_rows": k, "actual_budget": round(k / len(y_s), 4),
                "macro_f1": round(float(np.mean(f1s)), 4),
                "rescue_count": round(float(np.mean(rescs)), 4),
                "regression_count": round(float(np.mean(regs)), 4),
                "net_benefit": round(float(np.mean(nets)), 4),
            })

    pd.DataFrame(routing_rows).to_csv(OUT_P5_DIR / "phase5_routing_curves.csv", index=False)
    pd.DataFrame(util_rows).to_csv(OUT_P5_DIR / "phase5_net_utility.csv", index=False)

    # 3b. Real Routing Curves & Net Utility for ensemble_raw -> exp5_judge (incl. cross-arch transfer of train_router)
    if "exp5_judge" in loaded_dev:
        dv_j_df, _ = loaded_dev["exp5_judge"]
        j_routing_rows = []
        j_util_rows = []
        j_eval_sets = [
            ("dev_all_308", dv, sem_dv, qt_dv, dv_j_df),
            ("dev_disjoint_190", dv_d190, sem_dv.iloc[disj_idx].reset_index(drop=True), qt_dv.iloc[disj_idx].reset_index(drop=True), dv_j_df.iloc[disj_idx].reset_index(drop=True)),
        ]
        for sname, df_s, sem_s, qt_s, llm_s in j_eval_sets:
            sigs_s = build_inference_signals(df_s, sem_s, qt_s, "ensemble_raw")
            y_s = df_s["gold_3class_idx"].to_numpy(int)
            pi_s = df_s["pred__ensemble_raw"].to_numpy(int)
            pl_s = np.array([LABEL_TO_IDX[str(v)] for v in llm_s["clarity_from_9class"]], dtype=int)
            outcome_s = np.where((pi_s != y_s) & (pl_s == y_s), 1, np.where((pi_s == y_s) & (pl_s != y_s), -1, 0))
            feat_s = pd.DataFrame({c: sigs_s[c] for c in DEFAULT_ROUTER_FEATURES})
            dtmp_s = _df_tmp(df_s)

            sig_map_j: dict[str, tuple[np.ndarray, str]] = {h: (sigs_s[h], "inference_rule") for h in heur_sigs}
            u_cf_j = cross_fit_utility_scores_by_url(feat_s, outcome_s, df_s["url_key"].to_numpy(), n_folds=5, c_reg=0.5)
            sig_map_j["learned_u_hat_url_crossfit"] = (u_cf_j, "learned_url_crossfit")
            sig_map_j["learned_u_hat_train_oof_transfer"] = (train_router.predict_utility(feat_s), "learned_train_oof_transfer_zero_dev_leak")
            sig_map_j["oracle_perfect_llm_rescue"] = (np.where((pi_s != y_s) & (pl_s == y_s), 2.0, np.where((pi_s == y_s) & (pl_s != y_s), -1.0, 0.0)), "NON_DEPLOYABLE_ORACLE")

            for signame, (sval, validity) in sig_map_j.items():
                um = compute_net_utility_metrics(sval, outcome_s, n_trials=1000, seed=2026)
                j_util_rows.append({"eval_subset": sname, "signal": signame, "validity": validity, **um})
                for b in BUDGETS:
                    k = 0 if b <= 0.0 else (len(y_s) if b >= 1.0 else max(1, int(round(len(y_s) * b))))
                    ev = eval_routing_row_tie_aware(sval, y_s, pi_s, pl_s, dtmp_s, df_s, k=k, n_trials=1000, seed=2026)
                    j_routing_rows.append({
                        "eval_subset": sname, "signal": signame, "validity": validity, "budget_target": b,
                        **{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in ev.items()},
                    })

            c_int = (pi_s == y_s)
            c_llm = (pl_s == y_s)
            for b in BUDGETS:
                k = 0 if b <= 0.0 else (len(y_s) if b >= 1.0 else max(1, int(round(len(y_s) * b))))
                rng = np.random.default_rng(42 + int(b * 1000))
                f1s, nets, rescs, regs = [], [], [], []
                for _ in range(200):
                    rm = np.zeros(len(y_s), dtype=bool)
                    if k > 0:
                        rm[rng.choice(len(y_s), size=k, replace=False)] = True
                    pr = np.where(rm, pl_s, pi_s)
                    f1s.append(macro_f1_idx(y_s, pr))
                    r = int((~c_int & c_llm & rm).sum())
                    h = int((c_int & ~c_llm & rm).sum())
                    rescs.append(r); regs.append(h); nets.append(r - h)
                j_routing_rows.append({
                    "eval_subset": sname, "signal": "random_200seed", "validity": "baseline", "budget_target": b,
                    "routed_rows": k, "actual_budget": round(k / len(y_s), 4),
                    "macro_f1": round(float(np.mean(f1s)), 4),
                    "rescue_count": round(float(np.mean(rescs)), 4),
                    "regression_count": round(float(np.mean(regs)), 4),
                    "net_benefit": round(float(np.mean(nets)), 4),
                })

        pd.DataFrame(j_routing_rows).to_csv(OUT_P5_DIR / "phase5_routing_curves_exp5_judge.csv", index=False)
        pd.DataFrame(j_util_rows).to_csv(OUT_P5_DIR / "phase5_net_utility_exp5_judge.csv", index=False)

    # 4. Judge Anchoring & Base-9 Recovery Diagnostics (Exp 5.3 vs 5.5a vs 5.5b)
    y_dv = dv["gold_3class_idx"].to_numpy(int)
    p_ens_dv = dv["pred__ensemble_raw"].to_numpy(int)
    b9_ok = np.column_stack([dv[f"pred__{m}"].to_numpy(int) == y_dv for m in BASE9_MODELS]).any(axis=1)
    ens_err = (p_ens_dv != y_dv)
    b9_cov_err = ens_err & b9_ok
    b9_uw = ~b9_ok
    j_rows = []
    cand_models = {
        "exp3_evidence": np.array([LABEL_TO_IDX[str(v)] for v in dv_exp3_df["clarity_from_9class"]], dtype=int),
        "exp5b_meta_arbitrator": meta_dv_pred,
    }
    if "exp5_judge" in loaded_dev:
        cand_models["exp5_judge"] = np.array([LABEL_TO_IDX[str(v)] for v in loaded_dev["exp5_judge"][0]["clarity_from_9class"]], dtype=int)
    for mname, pm in cand_models.items():
        for sname, smask in [("dev_all_308", np.ones(len(dv), dtype=bool)), ("dev_disjoint_190", disj_mask)]:
            e_m = smask & ens_err
            c_m = smask & b9_cov_err
            u_m = smask & b9_uw
            ok_m = smask & ~ens_err
            j_rows.append({
                "model": mname,
                "eval_subset": sname,
                "n_ens_wrong": int(e_m.sum()),
                "agree_with_wrong_ens_anchoring_n": int((pm[e_m] == p_ens_dv[e_m]).sum()),
                "anchoring_rate_when_ens_wrong": round(float((pm[e_m] == p_ens_dv[e_m]).mean()), 4),
                "b9_covered_err_n": int(c_m.sum()),
                "b9_covered_rescued_n": int((pm[c_m] == y_dv[c_m]).sum()),
                "b9_covered_rescue_rate": round(float((pm[c_m] == y_dv[c_m]).mean()), 4),
                "b9_unanimous_wrong_n": int(u_m.sum()),
                "b9_unanimous_wrong_rescued_n": int((pm[u_m] == y_dv[u_m]).sum()),
                "ens_correct_n": int(ok_m.sum()),
                "regressions_when_ens_correct_n": int((pm[ok_m] != y_dv[ok_m]).sum()),
                "regression_rate": round(float((pm[ok_m] != y_dv[ok_m]).mean()), 4),
            })
    pd.DataFrame(j_rows).to_csv(OUT_P5_DIR / "phase5_judge_diagnostics.csv", index=False)

    # 5. Multi-Role Slice Analysis (Exp 5.6 vs Exp 5.3)
    mr_rows = []
    if "exp6_multirole" in loaded_dev:
        mr_df, mr_cost = loaded_dev["exp6_multirole"]
        _, e3_cost = loaded_dev["exp3_evidence"]
        pm3 = np.array([LABEL_TO_IDX[str(v)] for v in dv_exp3_df["clarity_from_9class"]], dtype=int)
        pm6 = np.array([LABEL_TO_IDX[str(v)] for v in mr_df["clarity_from_9class"]], dtype=int)
        ent_dv = sigs_dv["entropy"]
        top25_ent = ent_dv >= np.quantile(ent_dv, 0.75)
        extra_tok_k = max((mr_cost["total_tokens"] - e3_cost["total_tokens"]) / 1000.0, 1e-6)
        for sname, smask in [
            ("all_dev_308", np.ones(len(dv), dtype=bool)),
            ("disjoint_190", disj_mask),
            ("strict_mixed_rows", dv["strict_mixed"].to_numpy(bool)),
            ("strict_same_rows", dv["strict_same"].to_numpy(bool)),
            ("top25_entropy_rows", top25_ent),
        ]:
            f3 = macro_f1_idx(y_dv[smask], pm3[smask])
            f6 = macro_f1_idx(y_dv[smask], pm6[smask])
            df1 = f6 - f3
            mr_rows.append({
                "slice": sname,
                "n_rows": int(smask.sum()),
                "exp3_macro_f1": round(f3, 4),
                "exp6_macro_f1": round(f6, 4),
                "delta_f1_exp6_minus_exp3": round(df1, 4),
                "exp3_total_tokens": e3_cost["total_tokens"] if sname == "all_dev_308" else np.nan,
                "exp6_total_tokens": mr_cost["total_tokens"] if sname == "all_dev_308" else np.nan,
                "df1_per_1k_extra_tokens": round(df1 / extra_tok_k, 6) if sname == "all_dev_308" else np.nan,
            })
    pd.DataFrame(mr_rows).to_csv(OUT_P5_DIR / "phase5_multirole_slice.csv", index=False)

    print("=== PHASE 5 MASTER ABLATION (DEV ALL 308) ===")
    print(master_df[master_df["eval_subset"] == "dev_all_308"][
        ["model", "macro_f1_9to3", "accuracy", "mixed_exact", "same_false_div", "df1_vs_ensraw", "mcnemar_p_holm_vs_ensraw", "net_benefit_vs_ensraw"]
    ].to_string(index=False))
    print("\n=== PHASE 5 ROUTING AT 25% BUDGET (DEV ALL 308, ENSRAW -> EXP3_EVIDENCE) ===")
    rc = pd.DataFrame(routing_rows)
    print(rc[(rc["eval_subset"] == "dev_all_308") & (rc["budget_target"] == 0.25)].sort_values("macro_f1", ascending=False)[
        ["signal", "validity", "macro_f1", "rescue_count", "regression_count", "net_benefit"]
    ].to_string(index=False))
    print("\n=== META-ARBITRATOR & ARCH C (ZERO-SHOT DEV) ===")
    print(meta_df[meta_df["eval_subset"].isin(["train_url5fold_oof", "dev_all_308", "dev_disjoint_190"])][
        ["model", "eval_subset", "selected_C_on_train_cv", "macro_f1_9to3", "mixed_exact", "same_false_div", "net_benefit_vs_ensraw"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
