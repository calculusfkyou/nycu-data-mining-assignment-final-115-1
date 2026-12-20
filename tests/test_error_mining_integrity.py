#!/usr/bin/env python3
"""Integrity tests for CLARITY Phase 4 Error Mining & Pre-LLM Architecture Discovery."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "error_mining"
CACHE = OUT / "local_cache"

sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))
from common_em import BASE9_MODELS, LABELS  # noqa: E402


def test_master_matrix_alignment_and_probs() -> None:
    tr = pd.read_parquet(CACHE / "master_error_matrix_train_oof.parquet")
    dv = pd.read_parquet(CACHE / "master_error_matrix_dev.parquet")
    assert len(tr) == 3448, f"Expected 3448 train rows, got {len(tr)}"
    assert len(dv) == 308, f"Expected 308 dev rows, got {len(dv)}"

    # Check zero URL or Turn overlap across folds
    assert tr.groupby("url_key")["fold"].nunique().max() == 1
    assert tr.groupby("turn_key")["fold"].nunique().max() == 1

    # Check probabilities sum to 1 and have zero NaN/Inf
    for df, name in [(tr, "train"), (dv, "dev")]:
        for m in BASE9_MODELS + ["ensemble_raw", "global_all7_nll", "struct_routed_3route"]:
            p = df[[f"p_cr__{m}", f"p_amb__{m}", f"p_cnr__{m}"]].to_numpy(float)
            assert np.isfinite(p).all(), f"{name} {m} has NaN/Inf"
            assert np.allclose(p.sum(1), 1.0, atol=1e-4), f"{name} {m} probs do not sum to 1"


def test_schema_strict_gt_separation_and_no_eval_gold() -> None:
    schema = json.loads((OUT / "master_error_matrix_schema.json").read_text(encoding="utf-8"))
    for key in ["train_oof_schema", "dev_schema"]:
        s = schema[key]
        gt = set(s["ground_truth_dependent_columns"])
        inf = set(s["inference_available_columns"])
        meta = set(s["metadata_columns"])
        assert len(gt & inf) == 0, f"Leakage! GT and inference columns overlap: {gt & inf}"
        assert len(gt & meta) == 0
        assert len(inf & meta) == 0
    # Ensure routing script never pulls gold columns into build_inference_signals
    src = (ROOT / "experiments" / "error_mining" / "uncertainty_analysis.py").read_text(encoding="utf-8")
    fn_block = src.split("def build_inference_signals")[1].split("def main")[0]
    for forbidden in ["gold_", "corr__", "nll__", "brier__", "pgold__", "clarity_label", "evasion_label", "annotator"]:
        assert forbidden not in fn_block, f"Forbidden GT token '{forbidden}' found in build_inference_signals!"


def test_profiles_and_pairwise_identities() -> None:
    tr = pd.read_parquet(CACHE / "master_error_matrix_train_oof.parquet")
    dv = pd.read_parquet(CACHE / "master_error_matrix_dev.parquet")
    tp = pd.read_csv(OUT / "model_profiles_train.csv")
    dp = pd.read_csv(OUT / "model_profiles_dev.csv")
    for prof, df in [(tp, tr), (dp, dv)]:
        for _, r in prof.iterrows():
            assert r["same_exact"] + r["same_const_wrong"] + r["same_false_div"] == r["same_n"]
            assert r["mixed_exact"] + r["mixed_failed_const"] + r["mixed_failed_div"] == r["mixed_n"]
            m = r["model"]
            assert r["correct_rows"] == int(df[f"corr__{m}"].sum())

    pw = pd.read_csv(OUT / "pairwise_complementarity.csv")
    for _, r in pw.iterrows():
        assert r["both_correct"] + r["a_corr_b_wrong"] + r["a_wrong_b_corr"] + r["both_wrong"] == r["n"]
        expected_net = (r["a_wrong_b_corr"] - r["a_corr_b_wrong"]) / r["n"]
        assert abs(r["net_gain"] - expected_net) < 1e-3


def test_oracle_and_turn_ab_identities() -> None:
    ora = pd.read_csv(OUT / "oracle_summary.csv")
    for _, r in ora.iterrows():
        assert r["oracle_acc"] >= r["best_single_acc"] - 1e-6
        assert r["oracle_correct"] + r["irrecoverable_errors"] == r["n_rows"]

    tab = pd.read_csv(OUT / "oracle_turn_ab.csv")
    for _, r in tab.iterrows():
        assert r["oracle_B_question_level_exact"] >= r["oracle_A_turn_level_exact"] >= r["best_single_turn_exact"]
        assert r["gap_B_minus_A_turns"] == r["oracle_B_question_level_exact"] - r["oracle_A_turn_level_exact"]

    sh = pd.read_csv(OUT / "oracle_marginal_shapley.csv")
    for (sp, pool), grp in sh.groupby(["split", "pool"]):
        assert abs(grp["shapley_share_of_oracle"].sum() - 1.0) < 0.01, f"Shapley shares do not sum to 1 for {sp}/{pool}"


def test_external_rescue_and_routing_reconcile() -> None:
    ext = pd.read_csv(OUT / "external_llm_rescue.csv")
    for _, r in ext.iterrows():
        assert r["both_correct"] + r["potential_llm_rescue"] + r["potential_llm_harm"] + r["shared_blind_spot"] == r["n"]
        assert r["net_rows"] == r["potential_llm_rescue"] - r["potential_llm_harm"]

    rc = pd.read_csv(OUT / "routing_budget_curves.csv")
    non_rand = rc[rc["policy"] != "random_200seed"]
    for _, r in non_rand.iterrows():
        assert r["rescue_count"] - r["regression_count"] == r["net_benefit"]
        if r["budget_target"] == 0.0:
            assert r["routed_rows"] == 0
            assert r["net_benefit"] == 0
        if r["budget_target"] == 1.0:
            assert r["routed_rows"] == 308

    # Check non-standard exclusion in annotation summary
    ann_s = json.loads((OUT / "annotation_summary.json").read_text(encoding="utf-8"))
    assert ann_s["excluded_non_standard_rows"] == 12
    assert ann_s["std_rows"] == 296


if __name__ == "__main__":
    test_master_matrix_alignment_and_probs()
    test_schema_strict_gt_separation_and_no_eval_gold()
    test_profiles_and_pairwise_identities()
    test_oracle_and_turn_ab_identities()
    test_external_rescue_and_routing_reconcile()
    print("ALL PHASE 4 INTEGRITY TESTS PASSED!")
