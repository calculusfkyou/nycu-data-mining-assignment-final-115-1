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
        assert abs((r["rescue_count"] - r["regression_count"]) - r["net_benefit"]) < 1e-4
        if r["budget_target"] == 0.0:
            assert r["routed_rows"] == 0
            assert r["net_benefit"] == 0
        if r["budget_target"] == 1.0:
            assert r["routed_rows"] == 308

    # Check non-standard exclusion in annotation summary
    ann_s = json.loads((OUT / "annotation_summary.json").read_text(encoding="utf-8"))
    assert ann_s["excluded_non_standard_rows"] == 12
    assert ann_s["std_rows"] == 296


def test_issue1_unanimous_wrong_breakdown_reconciles() -> None:
    uw = pd.read_csv(OUT / "oracle_unanimous_wrong_breakdown.csv")
    d308 = uw[uw["eval_subset"] == "dev_all_308"].set_index("metric")
    assert int(d308.loc["unanimous_wrong_base9_total", "count"]) == 21
    assert int(d308.loc["cse_uoi_s2_alone", "count"]) == 14
    assert int(d308.loc["clac_prompt_ens_alone", "count"]) == 14
    assert int(d308.loc["cse_s2_or_clac_p_all", "count"]) == 16
    assert int(d308.loc["cse_s2_or_clac_p_excl_clac_enc", "count"]) == 15
    assert int(d308.loc["clac_encoder_ens", "count"]) == 1
    assert int(d308.loc["ext_all8_llms_excl_clac_enc", "count"]) == 16
    assert int(d308.loc["unresolved_by_all_systems", "count"]) == 4
    # CSE-UOI S2 rescue roles vs ensemble_raw
    assert int(d308.loc["cse_uoi_s2_total_rescues", "count"]) == 77
    assert int(d308.loc["cse_uoi_s2_rescues_covered_by_base9", "count"]) == 63
    assert int(d308.loc["cse_uoi_s2_rescues_outside_base9", "count"]) == 14


def test_issue2_cross_csv_tie_aware_reconciliation() -> None:
    rp = pd.read_csv(OUT / "rescue_predictability.csv")
    rc = pd.read_csv(OUT / "routing_budget_curves.csv")
    rp_sub = rp[
        (rp["eval_subset"] == "dev_all_308")
        & (rp["anchor"] == "ensemble_raw")
        & (rp["llm"] == "cse_uoi_s2")
    ].set_index("signal")
    rc_sub = rc[
        (rc["anchor"] == "ensemble_raw")
        & (rc["llm"] == "cse_uoi_s2")
        & (rc["level"] == "row")
        & (rc["budget_target"] == 0.25)
    ].set_index("policy")

    sig_to_pol = {
        "turn_best_sent_collision": "semantic_collision",
        "entropy": "high_entropy",
        "inv_max_prob": "low_confidence",
        "inv_margin": "inv_margin",
        "b9_jsd": "b9_jsd_disagree",
        "b9_vote_entropy": "b9_vote_entropy",
        "b9_disagreement_rate": "b9_disagreement_rate",
        "is_strict_multi": "multi_question",
        "is_hard_qtype": "hard_qtype",
        "answer_words": "long_answer",
    }
    for sig, pol in sig_to_pol.items():
        r_rp = rp_sub.loc[sig]
        r_rc = rc_sub.loc[pol]
        assert abs(float(r_rp["top25_rescue_mean"]) - float(r_rc["rescue_count"])) < 1e-3, f"Rescue mismatch {sig}/{pol}"
        assert abs(float(r_rp["top25_reg_mean"]) - float(r_rc["regression_count"])) < 1e-3, f"Reg mismatch {sig}/{pol}"
        assert abs(float(r_rp["top25_net_mean"]) - float(r_rc["net_benefit"])) < 1e-3, f"Net mismatch {sig}/{pol}"


def test_issue3_net_utility_bounds_and_disjoint190() -> None:
    rp = pd.read_csv(OUT / "rescue_predictability.csv")
    assert set(rp["eval_subset"]) == {"dev_all_308", "dev_disjoint_190"}
    assert (rp.loc[rp["eval_subset"] == "dev_disjoint_190", "n"] == 190).all()
    for col in ["rescue_auroc", "regression_auroc"]:
        v = rp[col].dropna()
        assert ((v >= 0.0) & (v <= 1.0)).all(), f"Out-of-bounds {col}"
    both = rp.dropna(subset=["rescue_auroc", "regression_auroc", "utility_auroc_gap"])
    assert np.allclose(both["utility_auroc_gap"], both["rescue_auroc"] - both["regression_auroc"], atol=1e-3)
    for pct in [10, 25, 50]:
        assert (rp[f"top{pct}_net_ci95_lo"] <= rp[f"top{pct}_net_mean"] + 1e-4).all()
        assert (rp[f"top{pct}_net_mean"] <= rp[f"top{pct}_net_ci95_hi"] + 1e-4).all()

    hd = pd.read_csv(OUT / "oracle_headroom_decomposition.csv")
    d190_hd = hd[(hd["split"] == "dev_disjoint_190") & (hd["anchor"] == "ensemble_raw")]
    assert int(d190_hd["count"].sum()) == 190
    d190_rt = pd.read_csv(OUT / "disjoint190_routing_summary.csv")
    assert (d190_rt["n_rows"] == 190).all()


if __name__ == "__main__":
    test_master_matrix_alignment_and_probs()
    test_schema_strict_gt_separation_and_no_eval_gold()
    test_profiles_and_pairwise_identities()
    test_oracle_and_turn_ab_identities()
    test_external_rescue_and_routing_reconcile()
    test_issue1_unanimous_wrong_breakdown_reconciles()
    test_issue2_cross_csv_tie_aware_reconciliation()
    test_issue3_net_utility_bounds_and_disjoint190()
    print("ALL PHASE 4 INTEGRITY TESTS PASSED!")
