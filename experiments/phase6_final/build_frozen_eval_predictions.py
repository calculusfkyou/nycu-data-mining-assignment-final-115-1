"""GOAL 3F: Blind Prediction Lock for ALL runnable locked Eval 237 models (ZERO Eval gold access!).

Fits strictly on full Train (3,448) with pre-registered recipes (no Dev/Eval tuning),
saves portable zero-transcript prediction/prob matrices + scaler/LR parameters, and writes
`outputs/phase6_final/frozen_predictions_manifest.json` with SHA256 hashes.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from audit_goal1 import fit_predict_tfidf_lr  # noqa: E402
from common_final import (  # noqa: E402
    CACHE_FINAL_DIR,
    CPOE_EVAL_DIR,
    LABELS,
    LABEL_TO_IDX,
    LR_C_GRID,
    OUT_FINAL_DIR,
    PORTABLE_DIR,
    ensure_final_dirs,
    load_eval_inputs_blind,
    sha256_file,
    sha256_json,
    validate_probs_array,
)
from config_p6 import RCN_COLS  # noqa: E402
from data_loader import load_unified_data  # noqa: E402
from evaluate_phase5 import load_predictions_from_jsonl  # noqa: E402
from metrics_p6 import compute_softmax, nested_url_cv_fit_predict  # noqa: E402
from sibling_features import (  # noqa: E402
    NON_SUFF_FEATURE_NAMES,
    SIB_EVID_FEATURE_NAMES,
    SUFF_FEATURE_NAMES,
    build_evidence_features_clean,
    build_sibling_relative_evidence,
)
from track2_cross_branch_fusion import (  # noqa: E402
    _conditional_gating_fit_predict,
    _jsd_two_probs,
    _lr_bal_fit_predict,
    _lr_fit_predict,
)


def _fit_lr_pipe_with_nested_c(
    X_tr: np.ndarray, y_tr: np.ndarray, folds: np.ndarray
) -> tuple[Any, np.ndarray, float]:
    oof_p, _, _, best_c = nested_url_cv_fit_predict(X_tr, y_tr, folds, X_tr[:2], _lr_fit_predict, LR_C_GRID)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=float(best_c), max_iter=2000, solver="lbfgs"))
    pipe.fit(X_tr, y_tr)
    return pipe, oof_p, float(best_c)


def _export_lr_params(pipe: Any, feat_names: list[str], selected_c: float) -> dict[str, Any]:
    sc = pipe.named_steps["standardscaler"]
    lr = pipe.named_steps["logisticregression"]
    return {
        "feature_names": feat_names,
        "class_order": LABELS,
        "selected_C": selected_c,
        "scaler_mean": np.round(sc.mean_, 8).tolist(),
        "scaler_scale": np.round(sc.scale_, 8).tolist(),
        "coef_3xD": np.round(lr.coef_, 8).tolist(),
        "intercept_3": np.round(lr.intercept_, 8).tolist(),
    }


def main() -> None:
    ensure_final_dirs()
    data = load_unified_data()
    tr, dv = data.tr, data.dv
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    folds = tr["fold"].to_numpy(int)

    ev_blind = load_eval_inputs_blind()
    uids = ev_blind["uid"].tolist()
    assert len(ev_blind) == 237

    # Load verified teammate blind Eval assets
    sg43_ev_df = pd.read_parquet(CPOE_EVAL_DIR / "sg43_eval.parquet")
    d0_ev_df = pd.read_parquet(CPOE_EVAL_DIR / "d0_eval.parquet")
    llama_ev_df = pd.read_parquet(CPOE_EVAL_DIR / "llama_concepts_eval.parquet")
    assert sg43_ev_df["uid"].tolist() == uids
    assert d0_ev_df["uid"].tolist() == uids
    assert llama_ev_df["uid"].tolist() == uids

    p_sg43_ev = validate_probs_array(sg43_ev_df[LABELS].to_numpy(np.float64), "sg43_eval", 237)
    p_d0_ev = validate_probs_array(d0_ev_df[LABELS].to_numpy(np.float64), "d0_eval", 237)
    e1_ev = validate_probs_array(0.5 * (p_sg43_ev + p_d0_ev), "e1_eval", 237)
    X_rcn_ev = llama_ev_df[RCN_COLS].to_numpy(np.float64)
    assert np.isfinite(X_rcn_ev).all()

    # Load Qwen3.5-9B Eval caches (exp3_evidence mandatory; exp1_direct expected)
    q_evid_cache = CACHE_FINAL_DIR / "exp3_evidence_eval_qwen3.5-9b.jsonl"
    q_dir_cache = CACHE_FINAL_DIR / "exp1_direct_eval_qwen3.5-9b.jsonl"
    if not q_evid_cache.exists():
        raise FileNotFoundError(f"Missing Qwen Eval evidence cache: {q_evid_cache}")
    ev_evid_df, ev_evid_cost = load_predictions_from_jsonl(q_evid_cache, "exp3_evidence", expected_n=237)
    ev_evid_df = ev_evid_df.sort_values("row_idx").reset_index(drop=True)
    assert ev_evid_df["row_idx"].tolist() == list(range(237)), "exp3_evidence Eval row_idx misalignment"

    has_qdir = q_dir_cache.exists()
    ev_dir_df = None
    ev_dir_cost = None
    if has_qdir:
        ev_dir_df, ev_dir_cost = load_predictions_from_jsonl(q_dir_cache, "exp1_direct", expected_n=237)
        ev_dir_df = ev_dir_df.sort_values("row_idx").reset_index(drop=True)
        assert ev_dir_df["row_idx"].tolist() == list(range(237)), "exp1_direct Eval row_idx misalignment"

    # Build Train & Eval feature matrices (EXACT Phase 6 formulas)
    e1_tr = 0.5 * (data.enc_tr["sg43"] + data.enc_tr["d0"])
    X_enc_tr = np.hstack([data.enc_tr["sg43"], data.enc_tr["d0"]])
    X_enc_ev = np.hstack([p_sg43_ev, p_d0_ev])

    X_rcn_tr = data.concepts_tr[RCN_COLS].to_numpy(np.float64)
    X_suff_tr, X_ns_tr = build_evidence_features_clean(data.tr_evid)
    X_sib_tr, _ = build_sibling_relative_evidence(tr, data.tr_evid, e1_tr[:, 0])
    X_es_tr = np.hstack([X_suff_tr, X_ns_tr, X_sib_tr])

    X_suff_ev, X_ns_ev = build_evidence_features_clean(ev_evid_df)
    X_sib_ev, _ = build_sibling_relative_evidence(ev_blind, ev_evid_df, e1_ev[:, 0])
    X_es_ev = np.hstack([X_suff_ev, X_ns_ev, X_sib_ev])
    es_feat_names = list(SUFF_FEATURE_NAMES) + list(NON_SUFF_FEATURE_NAMES) + list(SIB_EVID_FEATURE_NAMES)

    # Fit Expert 2 (unbalanced LR & balanced C=0.1 LR) on full Train
    e2u_pipe, e2u_oof, e2u_c = _fit_lr_pipe_with_nested_c(X_rcn_tr, y_tr, folds)
    e2u_ev = validate_probs_array(e2u_pipe.predict_proba(X_rcn_ev), "e2u_eval", 237)
    e2b_oof, e2b_ev, _, _ = nested_url_cv_fit_predict(X_rcn_tr, y_tr, folds, X_rcn_ev, _lr_bal_fit_predict, (0.1,))

    # Fit Expert 3 (unbalanced LR & balanced C=0.1 LR) on full Train
    e3u_pipe, e3u_oof, e3u_c = _fit_lr_pipe_with_nested_c(X_es_tr, y_tr, folds)
    e3u_ev = validate_probs_array(e3u_pipe.predict_proba(X_es_ev), "e3u_eval", 237)
    e3b_oof, e3b_ev, _, _ = nested_url_cv_fit_predict(X_es_tr, y_tr, folds, X_es_ev, _lr_bal_fit_predict, (0.1,))

    # Fit F4b (strict full-train meta-LR on [E1, E2u_oof, E3u_oof])
    X_exp_tr = np.hstack([e1_tr, e2u_oof, e3u_oof])
    X_exp_ev = np.hstack([e1_ev, e2u_ev, e3u_ev])
    f4b_pipe, _, f4b_c = _fit_lr_pipe_with_nested_c(X_exp_tr, y_tr, folds)
    f4b_ev = validate_probs_array(f4b_pipe.predict_proba(X_exp_ev), "f4b_eval", 237)

    # Fit F1 (identical experts to F4b) & F2 (balanced C=0.1 CPoE)
    f1_ev = validate_probs_array((e1_ev + e2u_ev + e3u_ev) / 3.0, "f1_eval", 237)
    f2_ev = validate_probs_array(
        compute_softmax(np.log(e1_ev + 1e-9) + np.log(e2b_ev + 1e-9) + np.log(e3b_ev + 1e-9)),
        "f2_eval",
        237,
    )

    # Fit M9 & F6 Conditional Gating (strict full-train recipe)
    X_m9_tr = np.hstack([X_enc_tr, X_rcn_tr, X_es_tr])
    X_m9_ev = np.hstack([X_enc_ev, X_rcn_ev, X_es_ev])
    m9_pipe, m9_oof, m9_c = _fit_lr_pipe_with_nested_c(X_m9_tr, y_tr, folds)
    m9_ev = validate_probs_array(m9_pipe.predict_proba(X_m9_ev), "m9_eval", 237)

    def _gate_u(p_a: np.ndarray, p_b: np.ndarray, p_avg: np.ndarray, tsize: np.ndarray, aw: np.ndarray, is_m: np.ndarray) -> np.ndarray:
        ent = -np.sum(np.clip(p_avg, 1e-9, 1.0) * np.log(np.clip(p_avg, 1e-9, 1.0)), axis=1)
        jsd = _jsd_two_probs(p_a, p_b)
        return np.column_stack([ent, jsd, np.log1p(tsize), np.log1p(aw), is_m])

    U_tr = _gate_u(
        data.enc_tr["sg43"], data.enc_tr["d0"], e1_tr,
        tr["turn_size"].to_numpy(float), data.sigs_tr["answer_words"], data.sigs_tr["is_strict_multi"],
    )
    U_ev = _gate_u(
        p_sg43_ev, p_d0_ev, e1_ev,
        ev_blind["turn_size"].to_numpy(float), ev_blind["answer_words"].to_numpy(float), ev_blind["is_strict_multi"].to_numpy(float),
    )
    f6_ev, g_theta = _conditional_gating_fit_predict(e1_tr, m9_oof, U_tr, y_tr, e1_ev, m9_ev, U_ev, reg=0.5)
    f6_ev = validate_probs_array(f6_ev, "f6_eval", 237)

    # Fit Majority & TF-IDF + LR
    maj_ev = np.tile(np.array([0.0, 1.0, 0.0]), (237, 1))
    _, _, tfidf_ev, tfidf_c = fit_predict_tfidf_lr(tr, y_tr, folds, dv, ev_blind)
    tfidf_ev = validate_probs_array(tfidf_ev, "tfidf_eval", 237)

    # Discrete Qwen predictions
    q_evid_pred = np.array([LABEL_TO_IDX[str(v)] for v in ev_evid_df["clarity_from_9class"]], dtype=int)
    q_dir_pred = np.array([LABEL_TO_IDX[str(v)] for v in ev_dir_df["clarity_from_9class"]], dtype=int) if ev_dir_df is not None else None

    # Save portable zero-transcript Eval features (numeric only!)
    pf_cols: dict[str, Any] = {
        "uid": uids,
        "url_idx": pd.factorize(ev_blind["url_key"])[0],
        "turn_id": ev_blind["turn_id"].to_numpy(int),
        "turn_size": ev_blind["turn_size"].to_numpy(int),
        "answer_words": ev_blind["answer_words"].to_numpy(float),
    }
    for ci, cn in enumerate(("cr", "amb", "cnr")):
        pf_cols[f"sg43_{cn}"] = np.round(p_sg43_ev[:, ci], 6)
        pf_cols[f"d0_{cn}"] = np.round(p_d0_ev[:, ci], 6)
        pf_cols[f"e1_{cn}"] = np.round(e1_ev[:, ci], 6)
        pf_cols[f"e2u_{cn}"] = np.round(e2u_ev[:, ci], 6)
        pf_cols[f"e3u_{cn}"] = np.round(e3u_ev[:, ci], 6)
    for j, col in enumerate(RCN_COLS):
        pf_cols[f"rcn_{col}"] = np.round(X_rcn_ev[:, j], 6)
    for j, col in enumerate(es_feat_names):
        pf_cols[f"qwen_{col}"] = np.round(X_es_ev[:, j], 6)
    pd.DataFrame(pf_cols).to_csv(PORTABLE_DIR / "eval_features_numeric_only.csv", index=False)

    # Save portable model parameters (reproduce F4b / F6 on CPU without GPU or LLM)
    f4b_params = {
        "model": "F4b_lr_stack_expert_probs",
        "class_order": LABELS,
        "expert2_llama_rcn": _export_lr_params(e2u_pipe, list(RCN_COLS), e2u_c),
        "expert3_qwen_evid_sib": _export_lr_params(e3u_pipe, es_feat_names, e3u_c),
        "meta_lr_9x3": _export_lr_params(
            f4b_pipe,
            [f"{e}_{c}" for e in ("E1_enc", "E2_llama", "E3_qwen") for c in ("CR", "Amb", "CNR")],
            f4b_c,
        ),
        "e1_e3_coupling_note": "E3 feature 'sib_ml_cr_gap_to_max' is derived from E1 P(Clear Reply).",
    }
    (PORTABLE_DIR / "f4b_model_params.json").write_text(json.dumps(f4b_params, indent=2))

    g_sc = StandardScaler().fit(np.nan_to_num(U_tr, nan=0.0))
    f6_params = {
        "model": "F6_conditional_gating",
        "reg": 0.5,
        "gate_feature_names": ["ent_e1", "jsd_sg43_d0", "log1p_turn_size", "log1p_answer_words", "is_strict_multi"],
        "gate_scaler_mean": np.round(g_sc.mean_, 8).tolist(),
        "gate_scaler_scale": np.round(g_sc.scale_, 8).tolist(),
        "gate_theta": np.round(g_theta, 8).tolist(),
        "gate_sigmoid_b": round(float(1.0 / (1.0 + np.exp(-np.clip(g_theta[-1], -20.0, 20.0)))), 6),
        "m9_selected_C": m9_c,
    }
    (PORTABLE_DIR / "f6_model_params.json").write_text(json.dumps(f6_params, indent=2))

    # Consolidate blind Eval predictions & probabilities
    runnable: dict[str, tuple[np.ndarray | None, np.ndarray]] = {
        "majority_ambivalent": (maj_ev, maj_ev.argmax(1)),
        "tfidf_lr": (tfidf_ev, tfidf_ev.argmax(1)),
        "M1_sg43_sel_raw": (p_sg43_ev, p_sg43_ev.argmax(1)),
        "M2_d0_sel_raw": (p_d0_ev, p_d0_ev.argmax(1)),
        "M3a_sg43_d0_avg_raw": (e1_ev, e1_ev.argmax(1)),
        "E2u_llama_concepts_lr": (e2u_ev, e2u_ev.argmax(1)),
        "E3u_qwen_evid_sib_lr": (e3u_ev, e3u_ev.argmax(1)),
        "our_qwen_exp3_evidence": (None, q_evid_pred),
        "F1_avg_3exp_E1_E2_E3": (f1_ev, f1_ev.argmax(1)),
        "F2_fixed_poe_3exp_CPoE": (f2_ev, f2_ev.argmax(1)),
        "F4b_lr_stack_expert_probs": (f4b_ev, f4b_ev.argmax(1)),
        "F6_conditional_gating": (f6_ev, f6_ev.argmax(1)),
    }
    if q_dir_pred is not None:
        runnable["our_qwen_exp1_direct"] = (None, q_dir_pred)

    pred_tbl: dict[str, Any] = {"uid": uids}
    prob_tbl: dict[str, Any] = {"uid": uids}
    for m, (pr, yh) in runnable.items():
        pred_tbl[m] = [LABELS[int(i)] for i in yh]
        if pr is not None:
            for ci, cn in enumerate(("cr", "amb", "cnr")):
                prob_tbl[f"{m}__{cn}"] = np.round(pr[:, ci], 6)

    pred_csv = PORTABLE_DIR / "frozen_eval_predictions.csv"
    prob_csv = PORTABLE_DIR / "frozen_eval_probs.csv"
    pd.DataFrame(pred_tbl).to_csv(pred_csv, index=False)
    pd.DataFrame(prob_tbl).to_csv(prob_csv, index=False)

    # Source feature hashes
    source_hashes = {
        "eval_csv_blind": sha256_file(ROOT / "data" / "eval.csv"),
        "sg43_eval_parquet": sha256_file(CPOE_EVAL_DIR / "sg43_eval.parquet"),
        "d0_eval_parquet": sha256_file(CPOE_EVAL_DIR / "d0_eval.parquet"),
        "llama_concepts_eval_parquet": sha256_file(CPOE_EVAL_DIR / "llama_concepts_eval.parquet"),
        "qwen_exp3_evidence_eval_jsonl": sha256_file(q_evid_cache),
        "qwen_exp1_direct_eval_jsonl": sha256_file(q_dir_cache) if has_qdir else None,
        "portable_eval_features_numeric": sha256_file(PORTABLE_DIR / "eval_features_numeric_only.csv"),
        "f4b_model_params": sha256_file(PORTABLE_DIR / "f4b_model_params.json"),
        "f6_model_params": sha256_file(PORTABLE_DIR / "f6_model_params.json"),
    }

    reg_path = OUT_FINAL_DIR / "final_evaluation_registry.json"
    cfg_hash = sha256_file(reg_path) if reg_path.exists() else sha256_json(source_hashes)

    manifest_models: dict[str, Any] = {}
    for m, (pr, yh) in runnable.items():
        manifest_models[m] = {
            "status": "locked",
            "n_rows": 237,
            "coverage": "237/237",
            "failure_count": 0,
            "has_probs": pr is not None,
            "pred_sha256": sha256_json([int(x) for x in yh.tolist()]),
            "prob_sha256": sha256_json(np.round(pr, 6).tolist()) if pr is not None else None,
            "class_counts": {LABELS[c]: int((yh == c).sum()) for c in range(3)},
        }
    for m in ("our_arch_c_nested_clean", "M6_archc_plus_llama_concepts", "M10_unified_full"):
        manifest_models[m] = {
            "status": "unavailable",
            "reason": "Phase 3 neural model checkpoints (roberta/deberta) were not persisted on disk; Train/Dev npz only.",
            "coverage": "0/237",
            "failure_count": 0,
        }
    if not has_qdir:
        manifest_models["our_qwen_exp1_direct"] = {
            "status": "unavailable",
            "reason": "exp1_direct Eval JSONL cache missing.",
            "coverage": "0/237",
            "failure_count": 0,
        }

    manifest = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_gold_accessed": False,
        "config_registry_sha256": cfg_hash,
        "frozen_eval_predictions_csv": str(pred_csv.relative_to(ROOT)),
        "frozen_eval_predictions_sha256": sha256_file(pred_csv),
        "frozen_eval_probs_csv": str(prob_csv.relative_to(ROOT)),
        "frozen_eval_probs_sha256": sha256_file(prob_csv),
        "source_feature_hashes": source_hashes,
        "selected_hyperparams_full_train": {
            "tfidf_c": tfidf_c,
            "e2u_c": e2u_c,
            "e3u_c": e3u_c,
            "f4b_c": f4b_c,
            "m9_c": m9_c,
            "f6_reg": 0.5,
            "f6_sigmoid_b": f6_params["gate_sigmoid_b"],
        },
        "qwen_eval_measured_costs": {
            "exp3_evidence": ev_evid_cost,
            "exp1_direct": ev_dir_cost,
        },
        "models": manifest_models,
    }
    man_path = OUT_FINAL_DIR / "frozen_predictions_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[3F] LOCKED {len(runnable)} runnable Eval 237 models -> {man_path.name} (ZERO Eval gold read!)")
    for m, info in manifest_models.items():
        print(f"  {m:30s} | status={info['status']:11s} | cov={info['coverage']} | counts={info.get('class_counts', 'n/a')}")


if __name__ == "__main__":
    main()
