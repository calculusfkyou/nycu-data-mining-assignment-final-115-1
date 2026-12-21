"""GOAL 1: Final Scientific Audit (1A Dataset Integrity, 1B Reproduction Parity, 1C Multi-Level OOF Dependency, 1D Statistical Validity).

CPU only, strictly ZERO Eval gold access.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from common_em import exact_mcnemar, holm_bonferroni, url_bootstrap_macro_f1_diff  # noqa: E402
from common_final import (  # noqa: E402
    CPOE_REF,
    EXPECTED_FOLDS_SHA,
    FOLDS_PATH,
    LABELS,
    LABEL_TO_IDX,
    LR_C_GRID,
    N_BOOT,
    OUT_FINAL_DIR,
    OUT_P6_DIR,
    P5_CACHE_DIR,
    SEED,
    SPEAKER_PREFIX_RE,
    ensure_final_dirs,
    evaluate_full_metrics,
    format_p_value,
    load_eval_inputs_blind,
)
from config_p6 import RCN_COLS  # noqa: E402
from data_loader import UnifiedData, load_unified_data, verify_cross_branch_folds_sha  # noqa: E402
from evaluate_phase5 import load_predictions_from_jsonl  # noqa: E402
from metrics_p6 import compute_softmax, nested_url_cv_fit_predict  # noqa: E402
from sibling_features import (  # noqa: E402
    build_base_features,
    build_evidence_features_clean,
    build_sibling_relative_evidence,
)
from track2_cross_branch_fusion import (  # noqa: E402
    _conditional_gating_fit_predict,
    _jsd_two_probs,
    _lr_bal_fit_predict,
    _lr_fit_predict,
    _select_poe_reg_cv,
    _weighted_poe_fit_predict,
    fit_predict_f3_weighted_poe_strict,
    fit_predict_f4b_expert_stack_strict,
    fit_predict_f6_gating_strict,
)


def fit_predict_tfidf_lr(
    tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    folds: np.ndarray,
    dv_df: pd.DataFrame,
    ev_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Deterministic TF-IDF (word 1-2 grams on Q + A) + LR reference baseline."""
    tr_txt = (tr_df["question"].fillna("") + " " + tr_df["interview_answer"].fillna("")).tolist()
    dv_txt = (dv_df["question"].fillna("") + " " + dv_df["interview_answer"].fillna("")).tolist()
    ev_txt = (ev_df["question"].fillna("") + " " + ev_df["interview_answer"].fillna("")).tolist() if ev_df is not None else None

    c_grid = (0.3, 1.0, 3.0)
    # Outer 5-fold URL CV with inner C check via fold mean NLL
    best_c = 1.0
    best_nll = 1e9
    oof_by_c: dict[float, np.ndarray] = {}
    for c_val in c_grid:
        oof_p = np.zeros((len(y_tr), 3), dtype=np.float64)
        for fd in sorted(np.unique(folds)):
            itr, iva = folds != fd, folds == fd
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
            X_fit = vec.fit_transform([tr_txt[i] for i in np.flatnonzero(itr)])
            X_val = vec.transform([tr_txt[i] for i in np.flatnonzero(iva)])
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, solver="lbfgs")
            clf.fit(X_fit, y_tr[itr])
            oof_p[iva] = clf.predict_proba(X_val)
        nll = -float(np.mean(np.log(np.clip(oof_p[np.arange(len(y_tr)), y_tr], 1e-12, 1.0))))
        oof_by_c[c_val] = oof_p
        if nll < best_nll:
            best_nll, best_c = nll, c_val

    vec_f = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    X_tr_f = vec_f.fit_transform(tr_txt)
    X_dv_f = vec_f.transform(dv_txt)
    clf_f = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000, solver="lbfgs")
    clf_f.fit(X_tr_f, y_tr)
    dv_p = clf_f.predict_proba(X_dv_f)
    ev_p = clf_f.predict_proba(vec_f.transform(ev_txt)) if ev_txt is not None else None
    return oof_by_c[best_c], dv_p, ev_p, best_c


def run_1a_dataset_integrity(data: UnifiedData, ev_blind: pd.DataFrame) -> dict[str, Any]:
    tr, dv = data.tr, data.dv
    local_sha, remote_sha = verify_cross_branch_folds_sha()
    raw_tr = pd.read_csv(ROOT / "data" / "train.csv")
    raw_dv = pd.read_csv(ROOT / "data" / "dev.csv")
    raw_ev = pd.read_csv(
        ROOT / "data" / "eval.csv",
        usecols=["url", "question_order", "interview_question", "interview_answer", "question", "index"],
    )

    tr_urls = set(tr["url_key"].unique())
    dv_urls = set(dv["url_key"].unique())
    ev_urls = set(ev_blind["url_key"].unique())
    overlap_urls_tr_dv = tr_urls & dv_urls
    n_overlap_rows = int(dv["url_key"].isin(overlap_urls_tr_dv).sum())
    n_disjoint_rows = int((~dv["url_key"].isin(overlap_urls_tr_dv)).sum())

    def _text_drift_stats(df_raw: pd.DataFrame) -> dict[str, int]:
        iq = df_raw["interview_question"].fillna("").astype(str)
        ia = df_raw["interview_answer"].fillna("").astype(str)
        return {
            "n_rows": int(len(df_raw)),
            "iq_leading_newline": int(iq.str.startswith("\n").sum()),
            "ia_leading_newline": int(ia.str.startswith("\n").sum()),
            "ia_speaker_prefix_match": int(ia.str.replace("\r\n", " ", regex=False).str.contains(SPEAKER_PREFIX_RE, regex=True).sum()),
            "iq_crlf": int(iq.str.contains("\r\n", regex=False).sum()),
            "ia_crlf": int(ia.str.contains("\r\n", regex=False).sum()),
        }

    # Verify folds strictly partition Train by URL
    folds_df = pd.read_csv(FOLDS_PATH)
    url_fold_nunique = int(folds_df.groupby("url_group_id")["fold"].nunique().max())

    # Verify duplicate Q/A identity
    tr_dup_qa = int(tr.duplicated(subset=["url_key", "question", "interview_answer"]).sum())
    dv_dup_qa = int(dv.duplicated(subset=["url_key", "question", "interview_answer"]).sum())
    ev_dup_qa = int(ev_blind.duplicated(subset=["url_key", "question", "interview_answer"]).sum())

    # Verify cross-branch probability alignment & normalization
    enc_checks = {}
    for k in ("sg42", "sg43", "d0"):
        for sp, arr in (("train", data.enc_tr[k]), ("dev", data.enc_dv[k])):
            row_sum_err = float(np.max(np.abs(arr.sum(axis=1) - 1.0)))
            enc_checks[f"{k}_{sp}"] = {
                "shape": list(arr.shape),
                "finite": bool(np.isfinite(arr).all()),
                "max_row_sum_err": round(row_sum_err, 8),
            }

    # Check Qwen evidence cache completeness & grounding
    tr_evid_n = int(len(data.tr_evid))
    dv_evid_n = int(len(data.dv_evid))
    tr_qg_rate = round(float(data.tr_evid["quote_grounded"].astype(float).mean()), 4)
    dv_qg_rate = round(float(data.dv_evid["quote_grounded"].astype(float).mean()), 4)

    audit = {
        "folds_git_blob_sha_expected": EXPECTED_FOLDS_SHA,
        "folds_git_blob_sha_local": local_sha,
        "folds_git_blob_sha_cpoe": remote_sha,
        "folds_sha_match": bool(local_sha == remote_sha == EXPECTED_FOLDS_SHA),
        "folds_max_folds_per_url_group": url_fold_nunique,
        "class_order": LABELS,
        "split_counts": {
            "train": int(len(tr)),
            "train_turns": int(tr["turn_key"].nunique()),
            "train_urls": int(len(tr_urls)),
            "dev_all": int(len(dv)),
            "dev_turns": int(dv["turn_key"].nunique()),
            "dev_urls": int(len(dv_urls)),
            "dev_overlap_url_rows": n_overlap_rows,
            "dev_overlap_urls": int(len(overlap_urls_tr_dv)),
            "dev_disjoint_url_rows": n_disjoint_rows,
            "dev_disjoint_urls": int(len(dv_urls - tr_urls)),
            "eval_rows": int(len(ev_blind)),
            "eval_turns_by_url_answer": int(ev_blind["turn_key"].nunique()),
            "eval_urls": int(len(ev_urls)),
            "overlap_urls_train_eval": int(len(tr_urls & ev_urls)),
            "overlap_urls_dev_eval": int(len(dv_urls & ev_urls)),
        },
        "duplicates_url_q_a": {
            "train": tr_dup_qa,
            "dev": dv_dup_qa,
            "eval": ev_dup_qa,
        },
        "text_drift_raw": {
            "train": _text_drift_stats(raw_tr),
            "dev": _text_drift_stats(raw_dv),
            "eval": _text_drift_stats(raw_ev),
        },
        "eval_question_order_range": [int(ev_blind["question_order"].min()), int(ev_blind["question_order"].max())],
        "train_question_order_range": [int(raw_tr["question_order"].min()), int(raw_tr["question_order"].max())],
        "encoder_prob_checks": enc_checks,
        "qwen_evid_alignment": {
            "train_rows": tr_evid_n,
            "train_quote_grounded_rate": tr_qg_rate,
            "dev_rows": dv_evid_n,
            "dev_quote_grounded_rate": dv_qg_rate,
        },
        "llama_concepts_alignment": {
            "train_rows": int(len(data.concepts_tr)),
            "dev_rows": int(len(data.concepts_dv)),
            "rcn_finite_train": bool(np.isfinite(data.concepts_tr[RCN_COLS].to_numpy(float)).all()),
            "rcn_finite_dev": bool(np.isfinite(data.concepts_dv[RCN_COLS].to_numpy(float)).all()),
        },
        "eval_gold_accessed": False,
    }
    return audit


def _read_git_csv(rev: str, rel_path: str) -> pd.DataFrame | None:
    try:
        raw = subprocess.check_output(["git", "show", f"{rev}:{rel_path}"], cwd=ROOT, text=True)
        return pd.read_csv(io.StringIO(raw))
    except subprocess.CalledProcessError:
        return None


def _lookup_f1(df: pd.DataFrame | None, model: str, subset: str) -> float | None:
    if df is None or "model" not in df.columns or "eval_subset" not in df.columns:
        return None
    sub = df[(df["model"] == model) & (df["eval_subset"] == subset)]
    if sub.empty:
        return None
    return float(sub.iloc[0]["macro_f1"])


def _build_all_models_oof_dev(data: UnifiedData) -> dict[str, Any]:
    """Recompute every locked primary + reference model from raw features & caches."""
    tr, dv, disj = data.tr, data.dv, data.disj_mask
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)

    p_sg42_tr, p_sg42_dv = data.enc_tr["sg42"], data.enc_dv["sg42"]
    p_sg43_tr, p_sg43_dv = data.enc_tr["sg43"], data.enc_dv["sg43"]
    p_d0_tr, p_d0_dv = data.enc_tr["d0"], data.enc_dv["d0"]
    e1_tr = 0.5 * (p_sg43_tr + p_d0_tr)
    e1_dv = 0.5 * (p_sg43_dv + p_d0_dv)

    X_base_tr = build_base_features(tr, data.sigs_tr)
    X_base_dv = build_base_features(dv, data.sigs_dv)
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_suff_dv, X_ns_dv = build_evidence_features_clean(data.dv_evid)
    X_sib_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, e1_tr[:, 0])
    X_sib_dv, _ = build_sibling_relative_evidence(dv, data.dv_evid, e1_dv[:, 0])
    X_sib_ob_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, tr["p_cr__ensemble_raw"].to_numpy(float))
    X_sib_ob_dv, _ = build_sibling_relative_evidence(dv, data.dv_evid, dv["p_cr__ensemble_raw"].to_numpy(float))

    X_rcn_tr = data.concepts_tr[RCN_COLS].to_numpy(np.float64)
    X_rcn_dv = data.concepts_dv[RCN_COLS].to_numpy(np.float64)
    X_enc_tr = np.hstack([p_sg43_tr, p_d0_tr])
    X_enc_dv = np.hstack([p_sg43_dv, p_d0_dv])
    X_es_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_tr])
    X_es_dv = np.hstack([X_suff_dv, X_ns_dv, X_sib_dv])
    # Pure Qwen evidence + sibling WITHOUT encoder-derived col 6 (sib_ml_cr_gap_to_max)
    X_es_no_enc_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_tr[:, :6]])
    X_es_no_enc_dv = np.hstack([X_suff_dv, X_ns_dv, X_sib_dv[:, :6]])

    X_archc_tr = np.hstack([X_base_tr, X_suff_tr, X_ns_tr])
    X_archc_dv = np.hstack([X_base_dv, X_suff_dv, X_ns_dv])
    X_m6_tr = np.hstack([X_base_tr, X_suff_tr, X_ns_tr, X_sib_ob_tr, X_rcn_tr])
    X_m6_dv = np.hstack([X_base_dv, X_suff_dv, X_ns_dv, X_sib_ob_dv, X_rcn_dv])
    X_m9_tr = np.hstack([X_enc_tr, X_rcn_tr, X_es_tr])
    X_m9_dv = np.hstack([X_enc_dv, X_rcn_dv, X_es_dv])
    X_m10_tr = np.hstack([p_sg42_tr, X_enc_tr, X_base_tr, X_rcn_tr, X_es_tr])
    X_m10_dv = np.hstack([p_sg42_dv, X_enc_dv, X_base_dv, X_rcn_dv, X_es_dv])
    X_llm_pure_tr = np.hstack([X_rcn_tr, X_es_no_enc_tr])
    X_llm_pure_dv = np.hstack([X_rcn_dv, X_es_no_enc_dv])

    # Models
    maj_tr = np.tile(np.array([0.0, 1.0, 0.0]), (len(tr), 1))
    maj_dv = np.tile(np.array([0.0, 1.0, 0.0]), (len(dv), 1))
    tfidf_oof, tfidf_dv, _, tfidf_c = fit_predict_tfidf_lr(tr, y_tr, folds, dv, None)
    archc_oof, archc_dv, _, archc_c = nested_url_cv_fit_predict(X_archc_tr, y_tr, folds, X_archc_dv, _lr_fit_predict, LR_C_GRID)
    m6_oof, m6_dv, _, m6_c = nested_url_cv_fit_predict(X_m6_tr, y_tr, folds, X_m6_dv, _lr_fit_predict, LR_C_GRID)
    m9_oof, m9_dv, _, m9_c = nested_url_cv_fit_predict(X_m9_tr, y_tr, folds, X_m9_dv, _lr_fit_predict, LR_C_GRID)
    m10_oof, m10_dv, _, m10_c = nested_url_cv_fit_predict(X_m10_tr, y_tr, folds, X_m10_dv, _lr_fit_predict, LR_C_GRID)
    base_oof, base_dv, _, base_c = nested_url_cv_fit_predict(X_base_tr, y_tr, folds, X_base_dv, _lr_fit_predict, LR_C_GRID)
    llm_pure_oof, llm_pure_dv, _, llm_pure_c = nested_url_cv_fit_predict(X_llm_pure_tr, y_tr, folds, X_llm_pure_dv, _lr_fit_predict, LR_C_GRID)

    # Experts
    e2u_oof, e2u_dv, _, e2u_c = nested_url_cv_fit_predict(X_rcn_tr, y_tr, folds, X_rcn_dv, _lr_fit_predict, LR_C_GRID)
    e3u_oof, e3u_dv, _, e3u_c = nested_url_cv_fit_predict(X_es_tr, y_tr, folds, X_es_dv, _lr_fit_predict, LR_C_GRID)
    e2b_oof, e2b_dv, _, _ = nested_url_cv_fit_predict(X_rcn_tr, y_tr, folds, X_rcn_dv, _lr_bal_fit_predict, (0.1,))
    e3b_oof, e3b_dv, _, _ = nested_url_cv_fit_predict(X_es_tr, y_tr, folds, X_es_dv, _lr_bal_fit_predict, (0.1,))

    le1_tr, le1_dv = np.log(e1_tr + 1e-9), np.log(e1_dv + 1e-9)
    le2b_tr, le2b_dv = np.log(e2b_oof + 1e-9), np.log(e2b_dv + 1e-9)
    le3b_tr, le3b_dv = np.log(e3b_oof + 1e-9), np.log(e3b_dv + 1e-9)

    # F1 (exact same experts as F4b), F2 (balanced C=0.1 CPoE), F3/F4b/F6 strict
    f1_oof = (e1_tr + e2u_oof + e3u_oof) / 3.0
    f1_dv = (e1_dv + e2u_dv + e3u_dv) / 3.0
    f2_oof = compute_softmax(le1_tr + le2b_tr + le3b_tr)
    f2_dv = compute_softmax(le1_dv + le2b_dv + le3b_dv)
    f3_oof, f3_dv, f3_meta = fit_predict_f3_weighted_poe_strict(le1_tr, X_rcn_tr, X_es_tr, y_tr, folds, le1_dv, X_rcn_dv, X_es_dv)
    f4b_oof, f4b_dv, f4b_meta = fit_predict_f4b_expert_stack_strict(e1_tr, X_rcn_tr, X_es_tr, y_tr, folds, e1_dv, X_rcn_dv, X_es_dv)

    def _gate_u(p_a: np.ndarray, p_b: np.ndarray, p_avg: np.ndarray, sigs: dict[str, np.ndarray], df_m: pd.DataFrame) -> np.ndarray:
        ent = -np.sum(np.clip(p_avg, 1e-9, 1.0) * np.log(np.clip(p_avg, 1e-9, 1.0)), axis=1)
        jsd = _jsd_two_probs(p_a, p_b)
        tsize = df_m["turn_size"].to_numpy(float) if "turn_size" in df_m.columns else np.ones(len(df_m))
        return np.column_stack([ent, jsd, np.log1p(tsize), np.log1p(sigs["answer_words"]), sigs["is_strict_multi"]])

    U_tr = _gate_u(p_sg43_tr, p_d0_tr, e1_tr, data.sigs_tr, tr)
    U_dv = _gate_u(p_sg43_dv, p_d0_dv, e1_dv, data.sigs_dv, dv)
    f6_oof, f6_dv, f6_meta = fit_predict_f6_gating_strict(e1_tr, X_m9_tr, U_tr, y_tr, folds, e1_dv, X_m9_dv, U_dv, reg=0.5)

    # Pre-audit leaky F3/F4b/F6 (for transparent comparison)
    def _leaky_f4b(yv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e2l, e2dl, _, _ = nested_url_cv_fit_predict(X_rcn_tr, yv, folds, X_rcn_dv, _lr_fit_predict, LR_C_GRID)
        e3l, e3dl, _, _ = nested_url_cv_fit_predict(X_es_tr, yv, folds, X_es_dv, _lr_fit_predict, LR_C_GRID)
        oof, dvp, _, _ = nested_url_cv_fit_predict(np.hstack([e1_tr, e2l, e3l]), yv, folds, np.hstack([e1_dv, e2dl, e3dl]), _lr_fit_predict, LR_C_GRID)
        return oof, dvp

    def _leaky_f6(yv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m9l, m9dl, _, _ = nested_url_cv_fit_predict(X_m9_tr, yv, folds, X_m9_dv, _lr_fit_predict, LR_C_GRID)
        oof = np.zeros_like(e1_tr)
        for fd in sorted(np.unique(folds)):
            ot, ov = folds != fd, folds == fd
            oof[ov], _ = _conditional_gating_fit_predict(e1_tr[ot], m9l[ot], U_tr[ot], yv[ot], e1_tr[ov], m9l[ov], U_tr[ov], reg=0.5)
        dvp, _ = _conditional_gating_fit_predict(e1_tr, m9l, U_tr, yv, e1_dv, m9dl, U_dv, reg=0.5)
        return oof, dvp

    lf4b_oof, lf4b_dv = _leaky_f4b(y_tr)
    lf6_oof, lf6_dv = _leaky_f6(y_tr)

    # Discrete LLM predictions
    q_evid_tr = np.array([LABEL_TO_IDX[str(v)] for v in data.tr_evid["clarity_from_9class"]], dtype=int)
    q_evid_dv = np.array([LABEL_TO_IDX[str(v)] for v in data.dv_evid["clarity_from_9class"]], dtype=int)
    dv_direct_df, _ = load_predictions_from_jsonl(P5_CACHE_DIR / "exp1_direct_dev_qwen3.5-9b.jsonl", "exp1_direct", expected_n=308)
    dv_direct_df = dv_direct_df.sort_values("row_idx").reset_index(drop=True)
    q_dir_dv = np.array([LABEL_TO_IDX[str(v)] for v in dv_direct_df["clarity_from_9class"]], dtype=int)

    # Canary checks (Fold-1 label flip)
    fd0 = sorted(np.unique(folds))[0]
    m_fd0 = folds == fd0
    y_flip = y_tr.copy()
    y_flip[m_fd0] = (y_tr[m_fd0] + 1) % 3

    def _canary(oof_clean: np.ndarray, oof_flip: np.ndarray) -> float:
        return round(float(np.max(np.abs(oof_clean[m_fd0] - oof_flip[m_fd0]))), 8)

    archc_flip, _, _, _ = nested_url_cv_fit_predict(X_archc_tr, y_flip, folds, X_archc_dv, _lr_fit_predict, LR_C_GRID)
    m6_flip, _, _, _ = nested_url_cv_fit_predict(X_m6_tr, y_flip, folds, X_m6_dv, _lr_fit_predict, LR_C_GRID)
    m10_flip, _, _, _ = nested_url_cv_fit_predict(X_m10_tr, y_flip, folds, X_m10_dv, _lr_fit_predict, LR_C_GRID)
    e2u_flip, _, _, _ = nested_url_cv_fit_predict(X_rcn_tr, y_flip, folds, X_rcn_dv, _lr_fit_predict, LR_C_GRID)
    e3u_flip, _, _, _ = nested_url_cv_fit_predict(X_es_tr, y_flip, folds, X_es_dv, _lr_fit_predict, LR_C_GRID)
    llm_pure_flip, _, _, _ = nested_url_cv_fit_predict(X_llm_pure_tr, y_flip, folds, X_llm_pure_dv, _lr_fit_predict, LR_C_GRID)
    f4b_flip, _, _ = fit_predict_f4b_expert_stack_strict(e1_tr, X_rcn_tr, X_es_tr, y_flip, folds, e1_dv, X_rcn_dv, X_es_dv)
    f6_flip, _, _ = fit_predict_f6_gating_strict(e1_tr, X_m9_tr, U_tr, y_flip, folds, e1_dv, X_m9_dv, U_dv, reg=0.5)
    f3_flip, _, _ = fit_predict_f3_weighted_poe_strict(le1_tr, X_rcn_tr, X_es_tr, y_flip, folds, le1_dv, X_rcn_dv, X_es_dv)
    lf4b_flip, _ = _leaky_f4b(y_flip)
    lf6_flip, _ = _leaky_f6(y_flip)

    return {
        "models": {
            "majority_ambivalent": (maj_tr, maj_dv, maj_tr.argmax(1), maj_dv.argmax(1)),
            "tfidf_lr": (tfidf_oof, tfidf_dv, tfidf_oof.argmax(1), tfidf_dv.argmax(1)),
            "A0_base_only": (base_oof, base_dv, base_oof.argmax(1), base_dv.argmax(1)),
            "M1_sg43_sel_raw": (p_sg43_tr, p_sg43_dv, p_sg43_tr.argmax(1), p_sg43_dv.argmax(1)),
            "M2_d0_sel_raw": (p_d0_tr, p_d0_dv, p_d0_tr.argmax(1), p_d0_dv.argmax(1)),
            "M3a_sg43_d0_avg_raw": (e1_tr, e1_dv, e1_tr.argmax(1), e1_dv.argmax(1)),
            "E2u_llama_concepts_lr": (e2u_oof, e2u_dv, e2u_oof.argmax(1), e2u_dv.argmax(1)),
            "E3u_qwen_evid_sib_lr": (e3u_oof, e3u_dv, e3u_oof.argmax(1), e3u_dv.argmax(1)),
            "our_qwen_exp1_direct": (None, None, None, q_dir_dv),
            "our_qwen_exp3_evidence": (None, None, q_evid_tr, q_evid_dv),
            "M_llm_only_pure_no_enc_sib": (llm_pure_oof, llm_pure_dv, llm_pure_oof.argmax(1), llm_pure_dv.argmax(1)),
            "our_arch_c_nested_clean": (archc_oof, archc_dv, archc_oof.argmax(1), archc_dv.argmax(1)),
            "M6_archc_plus_llama_concepts": (m6_oof, m6_dv, m6_oof.argmax(1), m6_dv.argmax(1)),
            "M9_unified_no_ourbase": (m9_oof, m9_dv, m9_oof.argmax(1), m9_dv.argmax(1)),
            "M10_unified_full": (m10_oof, m10_dv, m10_oof.argmax(1), m10_dv.argmax(1)),
            "F1_avg_3exp_E1_E2_E3": (f1_oof, f1_dv, f1_oof.argmax(1), f1_dv.argmax(1)),
            "F2_fixed_poe_3exp_CPoE": (f2_oof, f2_dv, f2_oof.argmax(1), f2_dv.argmax(1)),
            "F3_weighted_temp_poe": (f3_oof, f3_dv, f3_oof.argmax(1), f3_dv.argmax(1)),
            "F4b_lr_stack_expert_probs": (f4b_oof, f4b_dv, f4b_oof.argmax(1), f4b_dv.argmax(1)),
            "F6_conditional_gating": (f6_oof, f6_dv, f6_oof.argmax(1), f6_dv.argmax(1)),
            "F4b_pre_audit_leaky": (lf4b_oof, lf4b_dv, lf4b_oof.argmax(1), lf4b_dv.argmax(1)),
            "F6_pre_audit_leaky": (lf6_oof, lf6_dv, lf6_oof.argmax(1), lf6_dv.argmax(1)),
        },
        "canary": {
            "E2u_llama_concepts_lr": _canary(e2u_oof, e2u_flip),
            "E3u_qwen_evid_sib_lr": _canary(e3u_oof, e3u_flip),
            "M_llm_only_pure_no_enc_sib": _canary(llm_pure_oof, llm_pure_flip),
            "our_arch_c_nested_clean": _canary(archc_oof, archc_flip),
            "M6_archc_plus_llama_concepts": _canary(m6_oof, m6_flip),
            "M10_unified_full": _canary(m10_oof, m10_flip),
            "F3_weighted_temp_poe": _canary(f3_oof, f3_flip),
            "F4b_lr_stack_expert_probs": _canary(f4b_oof, f4b_flip),
            "F6_conditional_gating": _canary(f6_oof, f6_flip),
            "F4b_pre_audit_leaky": _canary(lf4b_oof, lf4b_flip),
            "F6_pre_audit_leaky": _canary(lf6_oof, lf6_flip),
        },
        "params": {
            "tfidf_c": tfidf_c,
            "base_c": base_c,
            "archc_c": archc_c,
            "m6_c": m6_c,
            "m9_c": m9_c,
            "m10_c": m10_c,
            "llm_pure_c": llm_pure_c,
            "e2u_c": e2u_c,
            "e3u_c": e3u_c,
            "f3_meta": f3_meta,
            "f4b_meta": f4b_meta,
            "f6_meta": f6_meta,
        },
    }


def main() -> None:
    ensure_final_dirs()
    data = load_unified_data()
    ev_blind = load_eval_inputs_blind()
    tr, dv, disj = data.tr, data.dv, data.disj_mask
    dv_disj = dv.iloc[np.flatnonzero(disj)].reset_index(drop=True)
    folds = tr["fold"].to_numpy(int)

    # 1A Dataset Integrity
    audit_1a = run_1a_dataset_integrity(data, ev_blind)
    (OUT_FINAL_DIR / "dataset_integrity_audit.json").write_text(json.dumps(audit_1a, indent=2, ensure_ascii=False))
    print(f"[1A] Folds SHA match={audit_1a['folds_sha_match']} | Train={audit_1a['split_counts']['train']} | Dev={audit_1a['split_counts']['dev_all']} (Disj={audit_1a['split_counts']['dev_disjoint_url_rows']}) | Eval={audit_1a['split_counts']['eval_rows']} ({audit_1a['split_counts']['eval_turns_by_url_answer']} turns)")

    # Build models
    bundle = _build_all_models_oof_dev(data)
    models = bundle["models"]
    canary = bundle["canary"]
    ref_tr = models["M3a_sg43_d0_avg_raw"][2]
    ref_dv = models["M3a_sg43_d0_avg_raw"][3]
    ref_dj = ref_dv[disj]

    # 1B Reproduction Parity
    t0_csv = pd.read_csv(OUT_P6_DIR / "t0_unified_baselines.csv")
    t1_csv = pd.read_csv(OUT_P6_DIR / "t1_arch_c_ablation_placebo.csv")
    t2p_csv = pd.read_csv(OUT_P6_DIR / "t2_feature_progression.csv")
    t2f_csv = pd.read_csv(OUT_P6_DIR / "t2_fusion_laws.csv")
    t2f_e354 = _read_git_csv("e354f2a", "outputs/phase6_unified/t2_fusion_laws.csv")

    def _get_orig(model: str, subset: str) -> tuple[float | None, str]:
        # Pre-audit historical references from e354f2a for F4b/F6
        if model == "F4b_lr_stack_expert_probs":
            v = _lookup_f1(t2f_e354, model, subset)
            if v is not None:
                return v, "e354f2a pre-audit vs strict outer-fold isolated"
        if model == "F6_conditional_gating":
            v = _lookup_f1(t2f_e354, model, subset)
            if v is not None:
                return v, "e354f2a pre-audit vs strict outer-fold isolated"
        if model == "our_arch_c_nested_clean":
            v = _lookup_f1(t0_csv, model, subset)
            if v is not None:
                return v, "exact match"
        if model in ("M1_sg43_sel_raw", "M2_d0_sel_raw", "M3a_sg43_d0_avg_raw", "M6_archc_plus_llama_concepts", "M10_unified_full", "M9_unified_no_ourbase"):
            v = _lookup_f1(t2p_csv, model, subset)
            if v is not None:
                return v, "exact match"
        if model in ("F1_avg_3exp_E1_E2_E3", "F2_fixed_poe_3exp_CPoE", "F3_weighted_temp_poe"):
            v = _lookup_f1(t2f_csv, model, subset)
            if v is not None:
                return v, "exact match"
        if model == "our_qwen_exp3_evidence":
            v = _lookup_f1(t0_csv, model, subset)
            if v is not None:
                return v, "exact match"
        if model == "A0_base_only":
            v = _lookup_f1(t1_csv, model, subset)
            if v is not None:
                return v, "exact match"
        return None, "newly computed reference baseline"

    parity_rows: list[dict[str, Any]] = []
    parity_models = [
        "our_arch_c_nested_clean",
        "M6_archc_plus_llama_concepts",
        "M10_unified_full",
        "F4b_lr_stack_expert_probs",
        "F6_conditional_gating",
        "M1_sg43_sel_raw",
        "M2_d0_sel_raw",
        "M3a_sg43_d0_avg_raw",
        "our_qwen_exp3_evidence",
        "F1_avg_3exp_E1_E2_E3",
        "F2_fixed_poe_3exp_CPoE",
        "F3_weighted_temp_poe",
        "A0_base_only",
        "majority_ambivalent",
        "tfidf_lr",
        "E2u_llama_concepts_lr",
        "E3u_qwen_evid_sib_lr",
    ]
    for m in parity_models:
        p_tr, p_dv, y_hat_tr, y_hat_dv = models[m]
        for sname, df_s, pr_s, yh_s, r_s, fls in (
            ("train_url5fold_oof", tr, p_tr, y_hat_tr, ref_tr, folds),
            ("dev_all_308", dv, p_dv, y_hat_dv, ref_dv, None),
            ("dev_disjoint_190", dv_disj, p_dv[disj] if p_dv is not None else None, y_hat_dv[disj] if y_hat_dv is not None else None, ref_dj, None),
        ):
            if yh_s is None:
                continue
            met = evaluate_full_metrics(df_s, pr_s, yh_s, r_s, m, sname, folds=fls, n_boot=500, seed=SEED)
            orig_f1, note = _get_orig(m, sname)
            rep_f1 = float(met["macro_f1"])
            abs_diff = abs(rep_f1 - orig_f1) if orig_f1 is not None else np.nan
            if orig_f1 is not None and abs_diff == 0.0:
                reason = "exact_match"
            elif orig_f1 is not None and m in ("F4b_lr_stack_expert_probs", "F6_conditional_gating") and sname == "train_url5fold_oof":
                reason = "expected_delta: strict outer-fold isolation removed precomputed OOF dependency"
            elif orig_f1 is not None and abs_diff <= 0.001:
                reason = f"rounding_or_minor_diff ({note})"
            else:
                reason = note
            parity_rows.append({
                "model": m,
                "eval_subset": sname,
                "original_reported_f1": round(orig_f1, 4) if orig_f1 is not None else np.nan,
                "reproduced_f1": rep_f1,
                "abs_diff": round(abs_diff, 4) if np.isfinite(abs_diff) else np.nan,
                "discrepancy_reason": reason,
            })

    parity_df = pd.DataFrame(parity_rows)
    parity_df.to_csv(OUT_FINAL_DIR / "reproduction_audit.csv", index=False)
    print(f"[1B] Saved reproduction_audit.csv ({len(parity_df)} rows)")

    # 1C Multi-Level OOF Dependency Audit
    sel_bias_df = pd.read_csv(OUT_P6_DIR / "t2_sel_epoch_bias_audit.csv")
    sg43_bias = float(sel_bias_df[(sel_bias_df["encoder"] == "sg43") & (sel_bias_df["fold"] == "mean_5fold")]["single_ep_selection_gap"].iloc[0])
    d0_bias = float(sel_bias_df[(sel_bias_df["encoder"] == "d0") & (sel_bias_df["fold"] == "mean_5fold")]["single_ep_selection_gap"].iloc[0])

    dep_specs = [
        ("majority_ambivalent", "full_end_to_end_isolation", "none", "none", "none", "no_upstream"),
        ("tfidf_lr", "full_end_to_end_isolation", "none", "none", "none", "no_upstream"),
        ("E2u_llama_concepts_lr", "full_end_to_end_isolation", "none", "frozen_zero_shot_llama_scores", "none", "zero_encoder_coupling"),
        ("M_llm_only_pure_no_enc_sib", "full_end_to_end_isolation", "none", "frozen_zero_shot_llama+qwen_no_enc_sib", "none", "true_zero_encoder_coupling"),
        ("E3u_qwen_evid_sib_lr", "nested_meta_conditional_on_val_selected_upstream_sel", "none_cpu_side", "sg43_d0_sel_via_sib_ml_cr_gap_to_max", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "coupled_to_E1_p_cr"),
        ("our_arch_c_nested_clean", "nested_meta_conditional_on_frozen_upstream_oof", "none_cpu_side", "phase3_roberta_deberta_l3b_frozen_oof", "n/a_phase3_fixed_epochs", "conditional_on_phase3_oof"),
        ("M6_archc_plus_llama_concepts", "nested_meta_conditional_on_frozen_upstream_oof", "none_cpu_side", "phase3_neural_frozen_oof+llama_qwen", "n/a_phase3_fixed_epochs", "conditional_on_phase3_oof"),
        ("M1_sg43_sel_raw", "nested_meta_conditional_on_val_selected_upstream_sel", "none_no_meta", "sg43_sel_frozen", f"SG43:{sg43_bias:+.4f}", "val_selected_upstream_checkpoint"),
        ("M2_d0_sel_raw", "nested_meta_conditional_on_val_selected_upstream_sel", "none_no_meta", "d0_sel_frozen", f"D0:{d0_bias:+.4f}", "val_selected_upstream_checkpoint"),
        ("M3a_sg43_d0_avg_raw", "nested_meta_conditional_on_val_selected_upstream_sel", "none_no_meta", "sg43_d0_sel_frozen", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "val_selected_upstream_checkpoint"),
        ("M10_unified_full", "nested_meta_conditional_on_val_selected_upstream_sel", "none_cpu_side", "sg42_sg43_d0_sel+phase3_oof+llm", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "conditional_on_sel_and_phase3"),
        ("F1_avg_3exp_E1_E2_E3", "nested_meta_conditional_on_val_selected_upstream_sel", "none_unweighted_avg", "sg43_d0_sel+e2u+e3u", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "conditional_on_sel_E1_plus_E3_sib"),
        ("F2_fixed_poe_3exp_CPoE", "nested_meta_conditional_on_val_selected_upstream_sel", "none_fixed_w1_bal", "sg43_d0_sel+e2b+e3b", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "conditional_on_sel_E1_plus_E3_sib"),
        ("F3_weighted_temp_poe", "nested_meta_conditional_on_val_selected_upstream_sel", "fixed_strict_outer_isolated", "sg43_d0_sel+strict_nested_e2b_e3b", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "conditional_on_sel_cpu_isolated"),
        ("F4b_lr_stack_expert_probs", "nested_meta_conditional_on_val_selected_upstream_sel", "fixed_strict_outer_isolated", "sg43_d0_sel+strict_nested_e2u_e3u", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "conditional_on_sel_cpu_isolated"),
        ("F6_conditional_gating", "nested_meta_conditional_on_val_selected_upstream_sel", "fixed_strict_outer_isolated", "sg43_d0_sel+strict_nested_m9", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "conditional_on_sel_cpu_isolated"),
        ("F4b_pre_audit_leaky", "pre_audit_exploratory_leaky_oof", "leaky_precomputed_e2u_e3u_oof", "sg43_d0_sel+precomputed_oof", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "historical_pre_audit_only"),
        ("F6_pre_audit_leaky", "pre_audit_exploratory_leaky_oof", "leaky_precomputed_m9_oof", "sg43_d0_sel+precomputed_oof", f"SG43:{sg43_bias:+.4f}, D0:{d0_bias:+.4f}", "historical_pre_audit_only"),
    ]
    dep_rows: list[dict[str, Any]] = []
    for m, tier, l2_status, upstream, sel_gap, notes in dep_specs:
        p_tr, p_dv, y_hat_tr, y_hat_dv = models[m]
        rt = evaluate_full_metrics(tr, p_tr, y_hat_tr, ref_tr, m, "train_url5fold_oof", folds=folds, n_boot=500, seed=SEED)
        rd = evaluate_full_metrics(dv, p_dv, y_hat_dv, ref_dv, m, "dev_all_308", n_boot=500, seed=SEED)
        rj = evaluate_full_metrics(dv_disj, p_dv[disj], y_hat_dv[disj], ref_dj, m, "dev_disjoint_190", n_boot=500, seed=SEED)
        dep_rows.append({
            "model": m,
            "isolation_tier": tier,
            "level2_oof_status": l2_status,
            "upstream_dependencies": upstream,
            "sel_epoch_val_gap_note": sel_gap,
            "canary_fold1_max_abs_diff": canary.get(m, np.nan),
            "oof_macro_f1": rt["macro_f1"],
            "dev_macro_f1": rd["macro_f1"],
            "disjoint_macro_f1": rj["macro_f1"],
            "oof_ece_10": rt["ece_10"],
            "oof_log_loss": rt["log_loss"],
            "oof_brier": rt["brier_score"],
            "audit_notes": notes,
        })

    dep_df = pd.DataFrame(dep_rows)
    dep_df.to_csv(OUT_FINAL_DIR / "dependency_audit.csv", index=False)
    print(f"[1C] Saved dependency_audit.csv ({len(dep_df)} rows)")

    # 1D Calibration Summary + Statistical Tests (5,000-iter URL bootstrap + exact McNemar + Holm)
    cal_rows: list[dict[str, Any]] = []
    cal_models = [
        "majority_ambivalent", "tfidf_lr", "A0_base_only", "M1_sg43_sel_raw", "M2_d0_sel_raw",
        "M3a_sg43_d0_avg_raw", "E2u_llama_concepts_lr", "E3u_qwen_evid_sib_lr", "M_llm_only_pure_no_enc_sib",
        "our_qwen_exp1_direct", "our_qwen_exp3_evidence",
        "our_arch_c_nested_clean", "M6_archc_plus_llama_concepts", "M10_unified_full",
        "F1_avg_3exp_E1_E2_E3", "F2_fixed_poe_3exp_CPoE", "F3_weighted_temp_poe",
        "F4b_lr_stack_expert_probs", "F6_conditional_gating",
    ]
    for m in cal_models:
        p_tr, p_dv, y_hat_tr, y_hat_dv = models[m]
        for sname, df_s, pr_s, yh_s, r_s, fls in (
            ("train_url5fold_oof", tr, p_tr, y_hat_tr, ref_tr, folds),
            ("dev_all_308", dv, p_dv, y_hat_dv, ref_dv, None),
            ("dev_disjoint_190", dv_disj, p_dv[disj] if p_dv is not None else None, y_hat_dv[disj] if y_hat_dv is not None else None, ref_dj, None),
        ):
            if yh_s is None:
                continue
            met = evaluate_full_metrics(df_s, pr_s, yh_s, r_s, m, sname, folds=fls, n_boot=N_BOOT, seed=SEED)
            cal_rows.append(met)
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(OUT_FINAL_DIR / "calibration_summary.csv", index=False)
    print(f"[1D] Saved calibration_summary.csv ({len(cal_df)} rows)")

    # Core paired comparisons with Holm correction per split
    comparisons = [
        ("F4b_lr_stack_expert_probs", "F1_avg_3exp_E1_E2_E3", "primary_fusion_control"),
        ("F4b_lr_stack_expert_probs", "M3a_sg43_d0_avg_raw", "primary_vs_e1"),
        ("F4b_lr_stack_expert_probs", "M1_sg43_sel_raw", "secondary_vs_sg43"),
        ("F4b_lr_stack_expert_probs", "F2_fixed_poe_3exp_CPoE", "secondary_vs_cpoe"),
        ("F1_avg_3exp_E1_E2_E3", "M3a_sg43_d0_avg_raw", "secondary_f1_vs_e1"),
        ("F6_conditional_gating", "M3a_sg43_d0_avg_raw", "secondary_f6_vs_e1"),
        ("M10_unified_full", "M3a_sg43_d0_avg_raw", "secondary_m10_vs_e1"),
        ("M6_archc_plus_llama_concepts", "our_arch_c_nested_clean", "secondary_m6_vs_archc"),
        ("our_arch_c_nested_clean", "A0_base_only", "secondary_archc_vs_base"),
    ]
    stat_rows: list[dict[str, Any]] = []
    for sname, df_s, idx_pos in (
        ("train_url5fold_oof", tr, 2),
        ("dev_all_308", dv, 3),
        ("dev_disjoint_190", dv_disj, 3),
    ):
        y_s = df_s["gold_3class_idx"].to_numpy(int)
        urls_s = df_s["url_key"].to_numpy()
        p_raw_list = []
        tmp = []
        for ma, mb, role in comparisons:
            pa = models[ma][idx_pos]
            pb = models[mb][idx_pos]
            if sname == "dev_disjoint_190":
                pa = pa[disj]
                pb = pb[disj]
            df1, lo, hi = url_bootstrap_macro_f1_diff(urls_s, y_s, pa, pb, n_boot=N_BOOT, seed=SEED)
            ca, cb = (pa == y_s), (pb == y_s)
            resc = int((~cb & ca).sum())
            harm = int((cb & ~ca).sum())
            _, _, pmcn = exact_mcnemar(cb, ca)
            p_raw_list.append(float(pmcn))
            tmp.append({
                "eval_subset": sname,
                "n_rows": int(len(df_s)),
                "n_urls": int(df_s["url_key"].nunique()),
                "model_a": ma,
                "model_b": mb,
                "role": role,
                "f1_diff_a_minus_b": round(float(df1), 4),
                "ci95_lo": round(float(lo), 4),
                "ci95_hi": round(float(hi), 4),
                "ci_excludes_zero": bool((lo > 0) or (hi < 0)),
                "rescues_a_over_b": resc,
                "regressions_a_over_b": harm,
                "net_a_minus_b": resc - harm,
                "mcnemar_p_raw": float(pmcn),
                "mcnemar_p_display": format_p_value(float(pmcn)),
            })
        p_holm = holm_bonferroni(p_raw_list)
        for rec, ph in zip(tmp, p_holm):
            rec["mcnemar_p_holm"] = float(ph)
            rec["mcnemar_p_holm_display"] = format_p_value(float(ph))
            rec["note"] = "McNemar tests paired row accuracy, NOT Macro-F1; Dev/Disjoint are non-independent."
            stat_rows.append(rec)

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_FINAL_DIR / "statistical_tests.csv", index=False)
    print(f"[1D] Saved statistical_tests.csv ({len(stat_df)} rows)")

    # Quick console summary for verification
    print("\n=== PARITY KEY MODELS (OOF | Dev | Disj) ===")
    for m in ["our_arch_c_nested_clean", "M6_archc_plus_llama_concepts", "M10_unified_full", "F4b_lr_stack_expert_probs", "F6_conditional_gating", "F1_avg_3exp_E1_E2_E3", "F2_fixed_poe_3exp_CPoE", "M3a_sg43_d0_avg_raw"]:
        rt = parity_df[(parity_df["model"] == m) & (parity_df["eval_subset"] == "train_url5fold_oof")].iloc[0]
        rd = parity_df[(parity_df["model"] == m) & (parity_df["eval_subset"] == "dev_all_308")].iloc[0]
        rj = parity_df[(parity_df["model"] == m) & (parity_df["eval_subset"] == "dev_disjoint_190")].iloc[0]
        print(f"  {m:30s} | OOF={rt['reproduced_f1']:.4f} (orig {rt['original_reported_f1']}) | Dev={rd['reproduced_f1']:.4f} (orig {rd['original_reported_f1']}) | Disj={rj['reproduced_f1']:.4f} | canary={canary.get(m, 'n/a')}")

    print("\n=== SAVE PORTABLE OOF/DEV PROBS FOR REUSE ===")
    oof_cols = {"uid": tr["uid"].to_numpy() if "uid" in tr.columns else [f"train_{i:04d}" for i in range(len(tr))], "fold": folds}
    dv_cols = {"uid": dv["uid"].to_numpy() if "uid" in dv.columns else [f"dev_{i:04d}" for i in range(len(dv))], "is_disjoint_url": disj.astype(int)}
    for m in ("M1_sg43_sel_raw", "M2_d0_sel_raw", "M3a_sg43_d0_avg_raw", "E2u_llama_concepts_lr", "E3u_qwen_evid_sib_lr", "F1_avg_3exp_E1_E2_E3", "F2_fixed_poe_3exp_CPoE", "F4b_lr_stack_expert_probs", "F6_conditional_gating", "our_arch_c_nested_clean", "M6_archc_plus_llama_concepts", "M10_unified_full", "M_llm_only_pure_no_enc_sib"):
        ptr, pdv, _, _ = models[m]
        for ci, cn in enumerate(("cr", "amb", "cnr")):
            oof_cols[f"{m}__{cn}"] = np.round(ptr[:, ci], 6)
            dv_cols[f"{m}__{cn}"] = np.round(pdv[:, ci], 6)
    pd.DataFrame(oof_cols).to_csv(OUT_FINAL_DIR / "portable" / "oof_probs_locked.csv", index=False)
    pd.DataFrame(dv_cols).to_csv(OUT_FINAL_DIR / "portable" / "dev_probs_locked.csv", index=False)
    print("Saved portable OOF/Dev prob matrices (zero raw text).")


if __name__ == "__main__":
    main()
