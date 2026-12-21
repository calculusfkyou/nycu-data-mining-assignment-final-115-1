"""Track 1: Arch C deep dissection, 5 placebo controls, same-turn sibling relative evidence, stacking models, and Judge vs Arch C complementarity."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config_p6 import (  # noqa: E402
    CACHE_P6_DIR,
    LABEL_TO_IDX,
    LR_C_GRID,
    N_BOOT,
    N_PLACEBO_SEEDS,
    OUT_P6_DIR,
    SEED,
    ensure_p6_dirs,
)
from data_loader import UnifiedData, load_unified_data  # noqa: E402
from metrics_p6 import (  # noqa: E402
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


def _cal_lr_fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, c_val: float) -> np.ndarray:
    base = make_pipeline(StandardScaler(), LogisticRegression(C=float(c_val), max_iter=2000, solver="lbfgs"))
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    cal.fit(X_fit, y_fit)
    return cal.predict_proba(X_eval)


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


def _mlp_fit_predict(X_fit: np.ndarray, y_fit: np.ndarray, X_eval: np.ndarray, alpha: float) -> np.ndarray:
    sc = StandardScaler()
    Xfs = sc.fit_transform(X_fit)
    Xes = sc.transform(X_eval)
    clf = MLPClassifier(
        hidden_layer_sizes=(32,),
        alpha=float(alpha),
        max_iter=400,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=SEED,
    )
    clf.fit(Xfs, y_fit)
    return clf.predict_proba(Xes)


def _prior_only_nested_cv(
    X_base_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    X_base_dv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Placebo: Base LR + inverse-prior log-odds adjustment fit strictly inside each fold."""
    oof_raw, dv_raw, _, _ = nested_url_cv_fit_predict(
        X_base_tr, y_tr, folds, X_base_dv, _lr_fit_predict, LR_C_GRID
    )
    oof_adj = np.zeros_like(oof_raw)
    for fd in sorted(np.unique(folds)):
        tr_m = folds != fd
        va_m = folds == fd
        cnt = np.bincount(y_tr[tr_m], minlength=3).astype(float)
        prior = cnt / cnt.sum()
        adj = -0.5 * np.log(np.clip(prior, 1e-6, 1.0))
        oof_adj[va_m] = compute_softmax(np.log(np.clip(oof_raw[va_m], 1e-7, 1.0)) + adj[None, :])
    cnt_f = np.bincount(y_tr, minlength=3).astype(float)
    prior_f = cnt_f / cnt_f.sum()
    adj_f = -0.5 * np.log(np.clip(prior_f, 1e-6, 1.0))
    dv_adj = compute_softmax(np.log(np.clip(dv_raw, 1e-7, 1.0)) + adj_f[None, :])
    return oof_adj, dv_adj


def _eval_stochastic_placebo(
    name: str,
    make_X_fn,
    data: UnifiedData,
    ref_tr: np.ndarray,
    ref_dv: np.ndarray,
    ref_dj: np.ndarray,
    n_seeds: int = N_PLACEBO_SEEDS,
) -> list[dict[str, Any]]:
    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)
    dv_disj = dv.iloc[np.flatnonzero(disj)].reset_index(drop=True)

    f1_tr_list, f1_dv_list, f1_dj_list = [], [], []
    mix_dv_list, sfd_dv_list = [], []
    seed0_oof, seed0_dv = None, None
    for sd in range(n_seeds):
        X_tr_s, X_dv_s = make_X_fn(sd)
        oof_p, dv_p, _, _ = nested_url_cv_fit_predict(
            X_tr_s, y_tr, folds, X_dv_s, _lr_fit_predict, LR_C_GRID
        )
        if sd == 0:
            seed0_oof, seed0_dv = oof_p, dv_p
        r_tr = evaluate_predictions(tr, oof_p, oof_p.argmax(1), ref_tr, name, "train_url5fold_oof", folds=folds, n_boot=500, seed=SEED)
        r_dv = evaluate_predictions(dv, dv_p, dv_p.argmax(1), ref_dv, name, "dev_all_308", n_boot=500, seed=SEED)
        r_dj = evaluate_predictions(dv_disj, dv_p[disj], dv_p[disj].argmax(1), ref_dj, name, "dev_disjoint_190", n_boot=500, seed=SEED)
        f1_tr_list.append(r_tr["macro_f1"])
        f1_dv_list.append(r_dv["macro_f1"])
        f1_dj_list.append(r_dj["macro_f1"])
        mix_dv_list.append(r_dv["mixed_exact"])
        sfd_dv_list.append(r_dv["same_false_div"])

    # Full bootstrap CI on seed 0 + attach multi-seed mean/std
    out_rows = []
    for sname, df_s, pr_s, r_s, fl, m_str in (
        ("train_url5fold_oof", tr, seed0_oof, ref_tr, f1_tr_list, "train"),
        ("dev_all_308", dv, seed0_dv, ref_dv, f1_dv_list, "dev"),
        ("dev_disjoint_190", dv_disj, seed0_dv[disj], ref_dj, f1_dj_list, "disj"),
    ):
        rec = evaluate_predictions(
            df_s, pr_s, pr_s.argmax(1), r_s, name, sname,
            folds=folds if m_str == "train" else None, n_boot=N_BOOT, seed=SEED,
        )
        rec["group"] = "placebo_10seed"
        rec["seed_mean_f1"] = round(float(np.mean(fl)), 4)
        rec["seed_std_f1"] = round(float(np.std(fl)), 4)
        if m_str == "dev":
            rec["seed_mean_mixed_exact"] = round(float(np.mean(mix_dv_list)), 2)
            rec["seed_mean_same_fd"] = round(float(np.mean(sfd_dv_list)), 2)
        else:
            rec["seed_mean_mixed_exact"] = np.nan
            rec["seed_mean_same_fd"] = np.nan
        out_rows.append(rec)
    return out_rows


def _build_judge_vs_arch_c(
    data: UnifiedData,
    ac_dv_pred: np.ndarray,
    ref_dv: np.ndarray,
) -> pd.DataFrame:
    dv = data.dv
    y_dv = dv["gold_3class_idx"].to_numpy(int)
    jg_pred = np.array([LABEL_TO_IDX[str(v)] for v in data.dv_judge["clarity_from_9class"]], dtype=int)
    qg = data.dv_evid["quote_grounded"].astype(int).to_numpy()
    aw = data.sigs_dv["answer_words"]
    q_edges = np.quantile(aw, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    disag = data.sigs_dv["b9_disagreement_rate"]

    slices: list[tuple[str, str, np.ndarray]] = [
        ("overall", "dev_all_308", np.ones(len(dv), dtype=bool)),
        ("overall", "dev_disjoint_190", data.disj_mask),
        ("class", "Clear Reply", y_dv == 0),
        ("class", "Ambivalent", y_dv == 1),
        ("class", "Clear Non-Reply", y_dv == 2),
        ("turn_structure", "strict_mixed", dv["strict_mixed"].to_numpy(bool)),
        ("turn_structure", "strict_same", dv["strict_same"].to_numpy(bool)),
        ("turn_structure", "true_single", ~dv["strict_mixed"].to_numpy(bool) & ~dv["strict_same"].to_numpy(bool)),
        ("quote_grounded", "grounded_1", qg == 1),
        ("quote_grounded", "grounded_0", qg == 0),
        ("answer_words", f"short (<={int(q_edges[1])})", aw <= q_edges[1]),
        ("answer_words", f"mid ({int(q_edges[1])}-{int(q_edges[2])})", (aw > q_edges[1]) & (aw <= q_edges[2])),
        ("answer_words", f"long (>{int(q_edges[2])})", aw > q_edges[2]),
        ("b9_disagreement", "low (<=0.33)", disag <= 0.33),
        ("b9_disagreement", "high (>0.33)", disag > 0.33),
    ]

    from common_em import exact_mcnemar, macro_f1_idx, url_bootstrap_macro_f1_diff  # noqa: E402
    rows: list[dict[str, Any]] = []
    for grp, sname, mask in slices:
        n = int(mask.sum())
        if n == 0:
            continue
        ys = y_dv[mask]
        pa = ac_dv_pred[mask]
        pj = jg_pred[mask]
        ca = pa == ys
        cj = pj == ys
        both_c = int((ca & cj).sum())
        j_resc = int((~ca & cj).sum())
        a_resc = int((ca & ~cj).sum())
        both_w = int((~ca & ~cj).sum())
        _, _, p_mcn = exact_mcnemar(ca, cj)
        df1, lo, hi = (np.nan, np.nan, np.nan)
        if grp == "overall":
            df1, lo, hi = url_bootstrap_macro_f1_diff(
                dv["url_key"].to_numpy()[mask], ys, pj, pa, n_boot=N_BOOT, seed=SEED
            )
        rows.append({
            "slice_group": grp,
            "slice_name": sname,
            "n_rows": n,
            "arch_c_acc": round(float(ca.mean()), 4),
            "judge_acc": round(float(cj.mean()), 4),
            "arch_c_f1": round(float(macro_f1_idx(ys, pa)), 4) if grp == "overall" else np.nan,
            "judge_f1": round(float(macro_f1_idx(ys, pj)), 4) if grp == "overall" else np.nan,
            "both_correct": both_c,
            "judge_rescues_arch_c": j_resc,
            "arch_c_rescues_judge": a_resc,
            "both_wrong": both_w,
            "net_judge_minus_arch_c": j_resc - a_resc,
            "oracle_union_acc": round(float((ca | cj).mean()), 4),
            "df1_judge_minus_arch_c": round(float(df1), 4) if np.isfinite(df1) else np.nan,
            "ci95_lo": round(float(lo), 4) if np.isfinite(lo) else np.nan,
            "ci95_hi": round(float(hi), 4) if np.isfinite(hi) else np.nan,
            "mcnemar_p": round(float(p_mcn), 5),
        })
    return pd.DataFrame(rows)


def run_track1(data: UnifiedData | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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

    # Feature blocks (strictly zero-GT, constant projection_match DROPPED)
    X_base_tr = build_base_features(tr, data.sigs_tr)
    X_base_dv = build_base_features(dv, data.sigs_dv)
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_suff_dv, X_ns_dv = build_evidence_features_clean(data.dv_evid)
    p_base_cr_tr = tr["p_cr__ensemble_raw"].to_numpy(float)
    p_base_cr_dv = dv["p_cr__ensemble_raw"].to_numpy(float)
    X_sib_tr, X_sibq_tr = build_sibling_relative_evidence(tr, data.tr_evid, p_base_cr_tr)
    X_sib_dv, X_sibq_dv = build_sibling_relative_evidence(dv, data.dv_evid, p_base_cr_dv)

    # Verify sibling-swapped derangement builds cleanly
    sw_tr_evid = swap_evid_df_within_turns(data.tr_evid, tr["turn_key"].to_numpy())
    sw_dv_evid = swap_evid_df_within_turns(data.dv_evid, dv["turn_key"].to_numpy())
    X_suff_sw_tr, X_ns_sw_tr = build_evidence_features_clean(sw_tr_evid)
    X_suff_sw_dv, X_ns_sw_dv = build_evidence_features_clean(sw_dv_evid)
    X_sib_sw_tr, X_sibq_sw_tr = build_sibling_relative_evidence(tr, sw_tr_evid, p_base_cr_tr)
    X_sib_sw_dv, X_sibq_sw_dv = build_sibling_relative_evidence(dv, sw_dv_evid, p_base_cr_dv)

    ablation_specs: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("ablation", "A0_base_only", X_base_tr, X_base_dv),
        ("ablation", "A1_base_plus_suff_only", np.hstack([X_base_tr, X_suff_tr]), np.hstack([X_base_dv, X_suff_dv])),
        ("ablation", "A2_base_plus_non_suff_only", np.hstack([X_base_tr, X_ns_tr]), np.hstack([X_base_dv, X_ns_dv])),
        ("ablation", "A3_base_plus_evid_clean", np.hstack([X_base_tr, X_suff_tr, X_ns_tr]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv])),
        ("loo", "L1_evid_clean_drop_quote_grounded", np.hstack([X_base_tr, X_suff_tr, X_ns_tr[:, [1, 2]]]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv[:, [1, 2]]])),
        ("loo", "L2_evid_clean_drop_quote_len", np.hstack([X_base_tr, X_suff_tr, X_ns_tr[:, [0, 2]]]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv[:, [0, 2]]])),
        ("loo", "L3_evid_clean_drop_missing_empty", np.hstack([X_base_tr, X_suff_tr, X_ns_tr[:, [0, 1]]]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv[:, [0, 1]]])),
        ("sibling", "S1_base_plus_non_suff_plus_sib_quote", np.hstack([X_base_tr, X_ns_tr, X_sibq_tr]), np.hstack([X_base_dv, X_ns_dv, X_sibq_dv])),
        ("sibling", "S2_arch_c_plus_sibling", np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_tr]), np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_dv])),
        ("placebo_det", "P1_sibling_swapped_full", np.hstack([X_base_tr, X_suff_sw_tr, X_ns_sw_tr, X_sib_sw_tr]), np.hstack([X_base_dv, X_suff_sw_dv, X_ns_sw_dv, X_sib_sw_dv])),
        ("placebo_det", "P2_sibling_swapped_non_suff_quote", np.hstack([X_base_tr, X_ns_sw_tr, X_sibq_sw_tr]), np.hstack([X_base_dv, X_ns_sw_dv, X_sibq_sw_dv])),
    ]

    abl_rows: list[dict[str, Any]] = []
    archc_sib_oof: np.ndarray | None = None
    archc_sib_dv: np.ndarray | None = None

    for grp, name, Xt, Xd in ablation_specs:
        oof_p, dv_p, op, fp = nested_url_cv_fit_predict(Xt, y_tr, folds, Xd, _lr_fit_predict, LR_C_GRID)
        if name == "S2_arch_c_plus_sibling":
            archc_sib_oof, archc_sib_dv = oof_p, dv_p
        for sname, df_s, pr_s, r_s, fls in (
            ("train_url5fold_oof", tr, oof_p, ref_tr, folds),
            ("dev_all_308", dv, dv_p, ref_dv, None),
            ("dev_disjoint_190", dv_disj, dv_p[disj], ref_dj, None),
        ):
            rec = evaluate_predictions(df_s, pr_s, pr_s.argmax(1), r_s, name, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            rec["group"] = grp
            rec["n_features"] = Xt.shape[1]
            rec["full_selected_param"] = str(fp)
            rec["seed_mean_f1"] = rec["macro_f1"]
            rec["seed_std_f1"] = 0.0
            rec["seed_mean_mixed_exact"] = np.nan
            rec["seed_mean_same_fd"] = np.nan
            abl_rows.append(rec)

    # Deterministic placebo: Prior-only correction
    pr_oof, pr_dv = _prior_only_nested_cv(X_base_tr, y_tr, folds, X_base_dv)
    for sname, df_s, pr_s, r_s, fls in (
        ("train_url5fold_oof", tr, pr_oof, ref_tr, folds),
        ("dev_all_308", dv, pr_dv, ref_dv, None),
        ("dev_disjoint_190", dv_disj, pr_dv[disj], ref_dj, None),
    ):
        rec = evaluate_predictions(df_s, pr_s, pr_s.argmax(1), r_s, "P3_prior_only_correction", sname, folds=fls, n_boot=N_BOOT, seed=SEED)
        rec["group"] = "placebo_det"
        rec["n_features"] = X_base_tr.shape[1]
        rec["full_selected_param"] = "inv_prior_0.5"
        rec["seed_mean_f1"] = rec["macro_f1"]
        rec["seed_std_f1"] = 0.0
        rec["seed_mean_mixed_exact"] = np.nan
        rec["seed_mean_same_fd"] = np.nan
        abl_rows.append(rec)

    # Stochastic 10-seed Placebos: Random Evidence & Fold-Shuffled Evidence
    X_es_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_tr])
    X_es_dv = np.hstack([X_suff_dv, X_ns_dv, X_sib_dv])
    mu_es = X_es_tr.mean(axis=0)
    sd_es = np.maximum(X_es_tr.std(axis=0), 1e-6)

    def _make_random(sd: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(100 + sd)
        r_tr = rng.normal(mu_es, sd_es, size=X_es_tr.shape)
        r_dv = rng.normal(mu_es, sd_es, size=X_es_dv.shape)
        return np.hstack([X_base_tr, r_tr]), np.hstack([X_base_dv, r_dv])

    def _make_fold_shuffled(sd: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(200 + sd)
        fs_tr = X_es_tr.copy()
        for fd in np.unique(folds):
            idx = np.where(folds == fd)[0]
            fs_tr[idx] = fs_tr[rng.permutation(idx)]
        fs_dv = X_es_dv[rng.permutation(len(X_es_dv))]
        return np.hstack([X_base_tr, fs_tr]), np.hstack([X_base_dv, fs_dv])

    abl_rows.extend(_eval_stochastic_placebo("P4_random_evid_10seed", _make_random, data, ref_tr, ref_dv, ref_dj))
    abl_rows.extend(_eval_stochastic_placebo("P5_fold_shuffled_evid_10seed", _make_fold_shuffled, data, ref_tr, ref_dv, ref_dj))

    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(OUT_P6_DIR / "t1_arch_c_ablation_placebo.csv", index=False)

    # Stacking Meta-Learner Comparison on S2_arch_c_plus_sibling
    X_s2_tr = np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_tr])
    X_s2_dv = np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_dv])
    stack_specs = [
        ("L2_LR", _lr_fit_predict, LR_C_GRID),
        ("L2_LR_balanced", _lr_bal_fit_predict, LR_C_GRID),
        ("Calibrated_LR_sigmoid", _cal_lr_fit_predict, (0.1, 0.3, 1.0)),
        ("LightGBM_shallow", _lgbm_fit_predict, ((2, 30, 50), (2, 50, 100), (3, 30, 50), (3, 50, 100))),
        ("MLP_small", _mlp_fit_predict, (0.1, 1.0)),
    ]
    st_rows: list[dict[str, Any]] = []
    cached_probs: dict[str, np.ndarray] = {}
    for m_name, fit_fn, pgrid in stack_specs:
        oof_p, dv_p, _, fp = nested_url_cv_fit_predict(X_s2_tr, y_tr, folds, X_s2_dv, fit_fn, pgrid)
        cached_probs[f"{m_name}_oof"] = oof_p
        cached_probs[f"{m_name}_dev"] = dv_p
        for sname, df_s, pr_s, r_s, fls in (
            ("train_url5fold_oof", tr, oof_p, ref_tr, folds),
            ("dev_all_308", dv, dv_p, ref_dv, None),
            ("dev_disjoint_190", dv_disj, dv_p[disj], ref_dj, None),
        ):
            rec = evaluate_predictions(df_s, pr_s, pr_s.argmax(1), r_s, m_name, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            rec["full_selected_param"] = str(fp)
            st_rows.append(rec)

    st_df = pd.DataFrame(st_rows)
    st_df.to_csv(OUT_P6_DIR / "t1_stacking_models.csv", index=False)

    # Save best Arch C + Sibling probs (using L2_LR pre-registered default)
    assert archc_sib_oof is not None and archc_sib_dv is not None
    np.savez(
        CACHE_P6_DIR / "t1_archc_probs.npz",
        archc_sib_lr_oof=archc_sib_oof,
        archc_sib_lr_dev=archc_sib_dv,
        **{k: v for k, v in cached_probs.items() if k.startswith("LightGBM_shallow") or k.startswith("Calibrated_LR")},
    )

    # Judge vs Arch C (+Sibling) Row-level Complementarity on Dev 308 & Disjoint-190
    jva_df = _build_judge_vs_arch_c(data, archc_sib_dv.argmax(1), ref_dv)
    jva_df.to_csv(OUT_P6_DIR / "t1_judge_vs_arch_c.csv", index=False)

    print("[T1] Arch C Ablation & Placebo (Pooled OOF | Dev 308 | Disjoint-190 | Mixed | SameFD):")
    for m in abl_df["model"].unique():
        r_tr = abl_df[(abl_df["model"] == m) & (abl_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        r_dv = abl_df[(abl_df["model"] == m) & (abl_df["eval_subset"] == "dev_all_308")].iloc[0]
        r_dj = abl_df[(abl_df["model"] == m) & (abl_df["eval_subset"] == "dev_disjoint_190")].iloc[0]
        print(
            f"  {m:35s} | OOF={r_tr['seed_mean_f1']:.4f} | Dev={r_dv['seed_mean_f1']:.4f} "
            f"| Disj={r_dj['seed_mean_f1']:.4f} | Mix={r_dv['mixed_exact']}/{r_dv['mixed_n']} "
            f"SameFD={r_dv['same_false_div']}/{r_dv['same_n']}"
        )
    print("\n[T1] Stacking Models:")
    for m in st_df["model"].unique():
        r_tr = st_df[(st_df["model"] == m) & (st_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        r_dv = st_df[(st_df["model"] == m) & (st_df["eval_subset"] == "dev_all_308")].iloc[0]
        print(
            f"  {m:24s} | OOF={r_tr['macro_f1']:.4f} (ECE={r_tr['ece_10']:.4f}) "
            f"| Dev={r_dv['macro_f1']:.4f} (ECE={r_dv['ece_10']:.4f} LL={r_dv['log_loss']:.4f}) "
            f"| Mix={r_dv['mixed_exact']}/{r_dv['mixed_n']} SameFD={r_dv['same_false_div']}/{r_dv['same_n']}"
        )
    print("\n[T1] Judge vs Arch C (+Sibling) overall:")
    print(jva_df[jva_df["slice_group"] == "overall"].to_string(index=False))
    return abl_df, st_df, jva_df


if __name__ == "__main__":
    run_track1()
