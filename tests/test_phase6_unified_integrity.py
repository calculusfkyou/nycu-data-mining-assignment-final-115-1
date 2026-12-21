"""Integrity and anti-leakage tests for CLARITY Phase 6 (Tracks 0-3)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config_p6 import EXPECTED_FOLDS_SHA, FIG_P6_DIR, OUT_P6_DIR  # noqa: E402
from data_loader import assert_no_eval_gold_access, verify_cross_branch_folds_sha  # noqa: E402
from sibling_features import (  # noqa: E402
    build_evidence_features_clean,
    build_sibling_relative_evidence,
    build_sibling_swap_perm,
)
from utility_router import assert_zero_gt_features  # noqa: E402


def test_cross_branch_folds_sha_matches() -> None:
    local_sha, remote_sha = verify_cross_branch_folds_sha()
    assert local_sha == EXPECTED_FOLDS_SHA
    assert remote_sha == EXPECTED_FOLDS_SHA


def test_zero_eval_gold_access_across_phase6_code() -> None:
    p6_dir = ROOT / "experiments" / "phase6_unified"
    for py_file in sorted(p6_dir.glob("*.py")):
        if py_file.name == "config_p6.py":
            continue
        lines = py_file.read_text(encoding="utf-8").splitlines()
        for ln in lines:
            low = ln.lower()
            # Skip our own guard function name & docstring mentioning it
            if "assert_no_eval_gold_access" in low or "zero-eval-gold guard" in low:
                continue
            for tok in ("eval_237", "eval_gold", "probs_eval", "official_eval", "clarity_eval_gold"):
                assert tok not in low, f"Forbidden Eval token '{tok}' found in {py_file.name}: {ln}"
    with pytest.raises(PermissionError):
        assert_no_eval_gold_access("data/eval_237_gold.csv")


def test_router_zero_gt_guard_rejects_targets() -> None:
    for bad in ("gold_3class", "corr__sg43", "nll__d0", "annotator_agree", "outcome_y"):
        with pytest.raises(ValueError):
            assert_zero_gt_features(["entropy", bad])


def test_sibling_swap_is_strict_derangement_on_multi_turns() -> None:
    turn_keys = np.array(["t1", "t2", "t2", "t3", "t3", "t3", "t4"])
    perm = build_sibling_swap_perm(turn_keys)
    assert len(perm) == len(turn_keys)
    assert set(perm.tolist()) == set(range(len(turn_keys)))
    # Single-question turns map to themselves
    assert perm[0] == 0
    assert perm[6] == 6
    # Every multi-question row maps to a DIFFERENT row in the SAME turn
    for idx in (1, 2, 3, 4, 5):
        assert perm[idx] != idx
        assert turn_keys[perm[idx]] == turn_keys[idx]


def test_evidence_clean_drops_projection_match_and_sibling_handles_m1() -> None:
    ev = pd.DataFrame({
        "row_idx": [0, 1, 2],
        "evidence_sufficiency": ["Sufficient", "Missing", "Partial"],
        "quote_grounded": [1, 0, 1],
        "projection_match": [1, 1, 1],
        "answer_evidence_quote": ["the economy grew fast", "NONE", "economy grew fast today"],
        "missing_info": ["none", "missing date", "partial context"],
    })
    df_meta = pd.DataFrame({"turn_key": ["solo", "pair", "pair"]})
    X_suff, X_ns = build_evidence_features_clean(ev)
    assert X_suff.shape == (3, 4)
    assert X_ns.shape == (3, 3)  # projection_match dropped!
    X_sib, X_sibq = build_sibling_relative_evidence(df_meta, ev, np.array([0.8, 0.2, 0.5]))
    assert X_sib.shape == (3, 7)
    assert X_sibq.shape == (3, 4)
    assert np.isfinite(X_sib).all()
    # m==1 solo row checks
    assert X_sib[0, 0] == 0.0  # rank_norm
    assert X_sib[0, 1] == 0.0  # gap_to_max
    assert X_sib[0, 2] == 0.0  # std
    assert X_sib[0, 3] == 0.0  # max_jaccard
    assert X_sib[0, 4] == 1.0  # exclusivity of non-empty solo quote
    assert X_sib[0, 5] == 0.0  # exact collision
    assert X_sib[0, 6] == 0.0  # ml_cr gap
    # m==2 pair check: row 1 has empty quote -> exclusivity 0; row 2 non-empty -> exclusivity 1
    assert X_sib[1, 4] == 0.0
    assert X_sib[2, 4] == 1.0


def test_phase6_outputs_and_figures_integrity() -> None:
    expected_csvs = [
        "t0_unified_baselines.csv",
        "t0_arch_c_sufficiency_crosstab.csv",
        "t0_phase5_audit_addendum_metrics.csv",
        "t1_arch_c_ablation_placebo.csv",
        "t1_stacking_models.csv",
        "t1_judge_vs_arch_c.csv",
        "t2_feature_progression.csv",
        "t2_fusion_laws.csv",
        "t2_cross_branch_placebo.csv",
        "t3_macro_f1_routing_curves.csv",
        "t3_strong_encoder_routing.csv",
        "t3_router_weights_comparison.csv",
    ]
    for fn in expected_csvs:
        p = OUT_P6_DIR / fn
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty CSV: {fn}"

    # Denominator consistency checks
    t0 = pd.read_csv(OUT_P6_DIR / "t0_unified_baselines.csv")
    for sn, n_exp in (("train_url5fold_oof", 3448), ("dev_all_308", 308), ("dev_disjoint_190", 190)):
        sub = t0[t0["eval_subset"] == sn]
        assert len(sub) > 0
        assert (sub["n_rows"] == n_exp).all()
        assert sub["macro_f1"].notna().all()
    dev_t0 = t0[t0["eval_subset"] == "dev_all_308"]
    assert (dev_t0["mixed_n"] == 37).all()
    assert (dev_t0["same_n"] == 49).all()

    # Check exact 6 figures exist and are non-trivial PNGs
    expected_figs = [
        "fig_p6_01_arch_c_ablation_placebo.png",
        "fig_p6_02_cross_branch_progression.png",
        "fig_p6_03_fusion_laws_pareto.png",
        "fig_p6_04_macro_f1_router_3axis.png",
        "fig_p6_05_e2e_router_stacking_pareto.png",
        "fig_p6_06_turn_frontier_and_judge_comp.png",
    ]
    for fn in expected_figs:
        p = FIG_P6_DIR / fn
        assert p.exists() and p.stat().st_size > 20_000, f"Missing or tiny PNG: {fn}"
