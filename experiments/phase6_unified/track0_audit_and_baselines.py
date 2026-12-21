"""Track 0: Audit corrections, cross-branch SHA/alignment verification, and unified protocol baselines."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config_p6 import (  # noqa: E402
    LABEL_TO_IDX,
    LABELS,
    LR_C_GRID,
    N_BOOT,
    OUT_P6_DIR,
    P5_OUT_DIR,
    RCN_COLS,
    SEED,
    ensure_p6_dirs,
)
from data_loader import UnifiedData, load_unified_data  # noqa: E402
from metrics_p6 import (  # noqa: E402
    compute_3axis_cost,
    compute_softmax,
    evaluate_predictions,
    nested_url_cv_fit_predict,
)
from sibling_features import build_base_features, build_evidence_features_clean  # noqa: E402


def _lr_fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, c_val: float) -> np.ndarray:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=float(c_val), max_iter=2000, solver="lbfgs"))
    pipe.fit(X_fit, y_fit)
    return pipe.predict_proba(X_eval)


def _fit_cpoe_concept_expert(
    X_tr: np.ndarray, y_tr: np.ndarray, folds: np.ndarray, X_dv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reproduction of teammate cpoe.py expert: StandardScaler + LR(C=0.1, balanced)."""
    oof_p = np.zeros((len(y_tr), 3), dtype=np.float64)
    for fd in sorted(np.unique(folds)):
        tr_m = folds != fd
        va_m = folds == fd
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
        m.fit(X_tr[tr_m], y_tr[tr_m])
        oof_p[va_m] = m.predict_proba(X_tr[va_m])
    m_full = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    m_full.fit(X_tr, y_tr)
    dv_p = m_full.predict_proba(X_dv)
    return oof_p, dv_p


def _probs_from_cols(df: pd.DataFrame, model_name: str) -> np.ndarray | None:
    cols = [f"p_cr__{model_name}", f"p_amb__{model_name}", f"p_cnr__{model_name}"]
    if all(c in df.columns for c in cols):
        p = df[cols].to_numpy(dtype=np.float64)
        p = np.clip(p, 0.0, 1.0)
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return None


def _build_sufficiency_crosstab(data: UnifiedData) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split_name, df_meta, ev_df in (
        ("train_3448", data.tr, data.tr_evid),
        ("dev_308", data.dv, data.dv_evid),
    ):
        suff = ev_df["evidence_sufficiency"].astype(str).to_numpy()
        p_llm = ev_df["clarity_from_9class"].astype(str).to_numpy()
        gold = df_meta["gold_3class"].astype(str).to_numpy()
        pm = ev_df["projection_match"].astype(float).to_numpy()
        pm_std = float(np.std(pm))
        pm_mean = float(np.mean(pm))
        for lv in ("Sufficient", "Partial", "Missing", "Refused"):
            m = suff == lv
            tot = int(m.sum())
            c_cr = int((m & (p_llm == "Clear Reply")).sum())
            c_amb = int((m & (p_llm == "Ambivalent")).sum())
            c_cnr = int((m & (p_llm == "Clear Non-Reply")).sum())
            g_cr = int((m & (gold == "Clear Reply")).sum())
            g_amb = int((m & (gold == "Ambivalent")).sum())
            g_cnr = int((m & (gold == "Clear Non-Reply")).sum())
            rows.append({
                "split": split_name,
                "evidence_sufficiency": lv,
                "count": tot,
                "llm_CR": c_cr,
                "llm_Amb": c_amb,
                "llm_CNR": c_cnr,
                "llm_CR_pct": round(100.0 * c_cr / max(tot, 1), 2),
                "llm_Amb_pct": round(100.0 * c_amb / max(tot, 1), 2),
                "llm_CNR_pct": round(100.0 * c_cnr / max(tot, 1), 2),
                "gold_CR": g_cr,
                "gold_Amb": g_amb,
                "gold_CNR": g_cnr,
                "projection_match_mean": round(pm_mean, 4),
                "projection_match_std": round(pm_std, 6),
            })
    return pd.DataFrame(rows)


def _build_phase5_audit_addendum(data: UnifiedData) -> pd.DataFrame:
    """Compile exact numeric proof for the 4 Phase 5 audit clarifications."""
    rows: list[dict[str, Any]] = []

    # 1. Learned Router vs b9_vote_entropy on Evidence & Judge (Dev 308, Disjoint-190, Train OOF)
    for label, fname in (
        ("exp3_evidence", "phase5_routing_curves.csv"),
        ("exp5_judge", "phase5_routing_curves_exp5_judge.csv"),
    ):
        rc = pd.read_csv(P5_OUT_DIR / fname)
        sub = rc[
            (np.isclose(rc["budget_target"], 0.25))
            & (rc["signal"].isin(["learned_u_hat_train_oof", "learned_u_hat_train_oof_transfer", "learned_u_hat_url_crossfit", "b9_vote_entropy"]))
        ]
        for _, r in sub.iterrows():
            rows.append({
                "audit_item": "item1_router_vs_b9_entropy",
                "target": label,
                "split": r["eval_subset"],
                "method": r["signal"],
                "macro_f1": float(r["macro_f1"]),
                "net_benefit": float(r["net_benefit"]),
                "detail": (
                    f"budget=25%, rescues={r['rescue_count']}, harms={r['regression_count']}, "
                    f"turn_calls={r['turn_joint_calls']}, est_tok_turn={r['est_tokens_turn_joint']}"
                ),
            })

    # 2. 3-axis routing cost at 25% row budget (Dev 308) using Phase 5 exact router outputs
    rc_j = pd.read_csv(P5_OUT_DIR / "phase5_routing_curves_exp5_judge.csv")
    row_25 = rc_j[(np.isclose(rc_j["budget_target"], 0.25)) & (rc_j["signal"] == "learned_u_hat_train_oof_transfer") & (rc_j["eval_subset"] == "dev_all_308")]
    # Recompute exact 3-axis mask using Phase 5 utility_router fit on Train exp3_evidence outcomes
    from evaluate_phase5 import fit_train_utility_router  # noqa: E402
    from config import CACHE_P5_DIR  # noqa: E402
    from utility_router import DEFAULT_ROUTER_FEATURES, select_budget_mask  # noqa: E402
    router_p5, _ = fit_train_utility_router(CACHE_P5_DIR / "exp3_evidence_train_qwen3.5-9b.jsonl", "exp3_evidence")
    feat_dv = pd.DataFrame({c: data.sigs_dv[c] for c in DEFAULT_ROUTER_FEATURES})
    u_dv = router_p5.predict_utility(feat_dv)
    mask_25 = select_budget_mask(u_dv, budget=0.25, level="row")
    c3 = compute_3axis_cost(data.dv, mask_25)
    f1_str = f"dev_f1={float(row_25['macro_f1'].iloc[0]):.4f}" if len(row_25) else "dev_f1=NA"
    rows.append({
        "audit_item": "item2_3axis_routing_cost",
        "target": "learned_u_hat_train_oof_at_25pct_rows",
        "split": "dev_all_308",
        "method": "row_budget_25pct",
        "macro_f1": float(row_25["macro_f1"].iloc[0]) if len(row_25) else np.nan,
        "net_benefit": float(row_25["net_benefit"].iloc[0]) if len(row_25) else np.nan,
        "detail": (
            f"rows={c3['routed_rows']}/{len(data.dv)} ({c3['row_pct']:.1f}%), "
            f"turns={c3['routed_turns']}/{c3['total_turns']} ({c3['turn_pct']:.1f}%), "
            f"tok_turn={c3['token_turn_joint_pct']:.1f}%, tok_row={c3['token_row_pct']:.1f}%, {f1_str}"
        ),
    })

    # 3. Holm p=0.00255 scope clarification (Judge vs Ensemble Raw vs Exp1 Direct)
    ma = pd.read_csv(P5_OUT_DIR / "phase5_master_ablation.csv")
    j_dev = ma[(ma["model"] == "exp5_judge") & (ma["eval_subset"] == "dev_all_308")].iloc[0]
    rows.append({
        "audit_item": "item3_holm_scope",
        "target": "exp5_judge_vs_ensemble_raw",
        "split": "dev_all_308",
        "method": "mcnemar_holm",
        "macro_f1": float(j_dev["macro_f1_9to3"]),
        "net_benefit": float(j_dev["net_benefit_vs_ensraw"]),
        "detail": (
            f"df1_vs_ensraw={j_dev['df1_vs_ensraw']} [{j_dev['df1_ens_ci95_lo']}, {j_dev['df1_ens_ci95_hi']}], "
            f"holm_p={j_dev['mcnemar_p_holm_vs_ensraw']}"
        ),
    })
    rows.append({
        "audit_item": "item3_holm_scope",
        "target": "exp5_judge_vs_exp1_direct",
        "split": "dev_all_308",
        "method": "url_bootstrap_and_mcnemar",
        "macro_f1": float(j_dev["macro_f1_9to3"]),
        "net_benefit": np.nan,
        "detail": (
            f"df1_vs_exp1={j_dev['df1_vs_exp1']} [{j_dev['df1_exp1_ci95_lo']}, {j_dev['df1_exp1_ci95_hi']}], "
            f"mcnemar_p={j_dev['mcnemar_p_vs_exp1']} (CI crosses 0)"
        ),
    })

    # 4. Old 0.6047 non-nested quarantine note
    rows.append({
        "audit_item": "item4_06047_quarantine",
        "target": "legacy_non_nested_stacking_0.6047",
        "split": "train_url5fold_oof",
        "method": "quarantined_tier_b",
        "macro_f1": 0.6047,
        "net_benefit": np.nan,
        "detail": "Quarantined in outputs/error_mining/validation_dependency_audit.md; leak-free=0.5970, ensemble_raw=0.6026",
    })
    return pd.DataFrame(rows)


def run_track0(data: UnifiedData | None = None) -> pd.DataFrame:
    ensure_p6_dirs()
    if data is None:
        data = load_unified_data()

    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    dv_disj = dv.iloc[np.flatnonzero(disj)].reset_index(drop=True)

    ref_tr = tr["pred__ensemble_raw"].to_numpy(int)
    ref_dv = dv["pred__ensemble_raw"].to_numpy(int)
    ref_dj = dv_disj["pred__ensemble_raw"].to_numpy(int)

    # Build Concept LR expert (exact cpoe.py reproduction)
    X_rcn_tr = data.concepts_tr[RCN_COLS].to_numpy(dtype=np.float64)
    X_rcn_dv = data.concepts_dv[RCN_COLS].to_numpy(dtype=np.float64)
    c_oof_p, c_dv_p = _fit_cpoe_concept_expert(X_rcn_tr, y_tr, folds, X_rcn_dv)

    # Reproduce Phase 5 Arch C under nested URL 5-fold CV
    X_base_tr = build_base_features(tr, data.sigs_tr)
    X_base_dv = build_base_features(dv, data.sigs_dv)
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_suff_dv, X_ns_dv = build_evidence_features_clean(data.dv_evid)
    X_ac_tr = np.hstack([X_base_tr, X_suff_tr, X_ns_tr])
    X_ac_dv = np.hstack([X_base_dv, X_suff_dv, X_ns_dv])
    ac_oof_p, ac_dv_p, _, _ = nested_url_cv_fit_predict(
        X_ac_tr, y_tr, folds, X_ac_dv, _lr_fit_predict, LR_C_GRID
    )

    def _poe(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        return compute_softmax(np.log(p1 + 1e-9) + np.log(p2 + 1e-9))

    rows: list[dict[str, Any]] = []

    def _add_model(
        name: str,
        family: str,
        protocol: str,
        tr_probs: np.ndarray | None,
        tr_pred: np.ndarray | None,
        dv_probs: np.ndarray | None,
        dv_pred: np.ndarray,
    ) -> None:
        if tr_pred is not None:
            r_tr = evaluate_predictions(
                tr, tr_probs, tr_pred, ref_tr, name, "train_url5fold_oof", folds=folds, n_boot=N_BOOT, seed=SEED
            )
            r_tr.update({"family": family, "protocol": protocol})
            rows.append(r_tr)
        r_dv = evaluate_predictions(
            dv, dv_probs, dv_pred, ref_dv, name, "dev_all_308", folds=None, n_boot=N_BOOT, seed=SEED
        )
        r_dv.update({"family": family, "protocol": protocol})
        rows.append(r_dv)
        r_dj = evaluate_predictions(
            dv_disj,
            dv_probs[disj] if dv_probs is not None else None,
            dv_pred[disj],
            ref_dj,
            name,
            "dev_disjoint_190",
            folds=None,
            n_boot=N_BOOT,
            seed=SEED,
        )
        r_dj.update({"family": family, "protocol": protocol})
        rows.append(r_dj)

    # Our Phase 4/5 internal models
    for col_name, disp in (
        ("l3b_lr9to3", "our_l3b_lr9to3"),
        ("roberta_ce3", "our_roberta_ce3"),
        ("deberta_ce9to3_pair", "our_deberta_ce9to3_pair"),
        ("ensemble_raw", "our_internal_ensemble_raw"),
    ):
        _add_model(
            disp,
            "ours_base",
            "url_5fold_oof",
            _probs_from_cols(tr, col_name),
            tr[f"pred__{col_name}"].to_numpy(int),
            _probs_from_cols(dv, col_name),
            dv[f"pred__{col_name}"].to_numpy(int),
        )

    # Our Phase 5 LLM models
    p_ev_tr = np.array([LABEL_TO_IDX[str(v)] for v in data.tr_evid["clarity_from_9class"]], dtype=int)
    p_ev_dv = np.array([LABEL_TO_IDX[str(v)] for v in data.dv_evid["clarity_from_9class"]], dtype=int)
    p_jg_dv = np.array([LABEL_TO_IDX[str(v)] for v in data.dv_judge["clarity_from_9class"]], dtype=int)
    _add_model("our_qwen_exp3_evidence", "ours_llm_9b", "zero_shot_9b", None, p_ev_tr, None, p_ev_dv)
    _add_model("our_qwen_exp5_judge", "ours_llm_9b", "zero_shot_9b_dev", None, None, None, p_jg_dv)
    _add_model("our_arch_c_nested_clean", "ours_stacking", "nested_url5fold", ac_oof_p, ac_oof_p.argmax(1), ac_dv_p, ac_dv_p.argmax(1))

    # Teammate cpoe models (sel protocol)
    for nm in ("sg42", "sg43", "d0"):
        pt, pdv = data.enc_tr[nm], data.enc_dv[nm]
        _add_model(f"cpoe_{nm}_sel", "cpoe_encoder", "sel", pt, pt.argmax(1), pdv, pdv.argmax(1))

    _add_model("cpoe_concepts_rcn_lr", "cpoe_llm_8b", "url5fold_bal_lr", c_oof_p, c_oof_p.argmax(1), c_dv_p, c_dv_p.argmax(1))

    for nm in ("sg42", "sg43", "d0"):
        pt = _poe(data.enc_tr[nm], c_oof_p)
        pdv = _poe(data.enc_dv[nm], c_dv_p)
        _add_model(f"cpoe_poe_{nm}_sel", "cpoe_fusion", "sel_fixed_poe", pt, pt.argmax(1), pdv, pdv.argmax(1))

    # External Dev benchmarks (hard labels only)
    for col_name, disp in (
        ("clac_encoder_ens", "ext_clac_encoder"),
        ("clac_prompt_ens", "ext_clac_prompt"),
        ("cse_uoi_s2", "ext_cse_uoi_s2"),
    ):
        pc = f"pred__{col_name}"
        if pc in dv.columns:
            _add_model(disp, "external_dev", "published_hard_label", None, None, None, dv[pc].to_numpy(int))

    base_df = pd.DataFrame(rows)
    base_df.to_csv(OUT_P6_DIR / "t0_unified_baselines.csv", index=False)

    ct_df = _build_sufficiency_crosstab(data)
    ct_df.to_csv(OUT_P6_DIR / "t0_arch_c_sufficiency_crosstab.csv", index=False)

    audit_df = _build_phase5_audit_addendum(data)
    audit_df.to_csv(OUT_P6_DIR / "t0_phase5_audit_addendum_metrics.csv", index=False)

    print(f"[T0] Verified folds SHA: {data.folds_sha}")
    print("[T0] Unified Baseline Summary (Pooled OOF / Fold-Mean±Std / Dev 308 / Disjoint-190):")
    piv = base_df.pivot_table(index="model", columns="eval_subset", values="macro_f1", aggfunc="first")
    print(piv.to_string())
    print("\n[T0] Teammate sel sanity check (cpoe_sg43_sel, cpoe_d0_sel, cpoe_concepts_rcn_lr):")
    for m in ("cpoe_sg42_sel", "cpoe_sg43_sel", "cpoe_d0_sel", "cpoe_concepts_rcn_lr", "cpoe_poe_sg43_sel"):
        s = base_df[(base_df["model"] == m) & (base_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        d = base_df[(base_df["model"] == m) & (base_df["eval_subset"] == "dev_all_308")].iloc[0]
        print(
            f"  {m:22s} | OOF={s['macro_f1']:.4f} (fold {s['fold_mean_f1']:.4f}±{s['fold_std_f1']:.4f}) "
            f"| Dev={d['macro_f1']:.4f} | ECE={d['ece_10']:.4f} LL={d['log_loss']:.4f} "
            f"| Mix={d['mixed_exact']}/{d['mixed_n']} SameFD={d['same_false_div']}/{d['same_n']}"
        )
    print("\n[T0] Sufficiency crosstab saved -> t0_arch_c_sufficiency_crosstab.csv")
    print("[T0] Audit addendum saved -> t0_phase5_audit_addendum_metrics.csv")
    return base_df


if __name__ == "__main__":
    run_track0()
