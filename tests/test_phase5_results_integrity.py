"""Integrity & zero-leakage tests for CLARITY Phase 5 full results."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "phase5_llm"
FIG_DIR = OUT_DIR / "figures"

EXPECTED_CSVS = [
    "phase5_master_ablation.csv",
    "phase5_routing_curves.csv",
    "phase5_net_utility.csv",
    "phase5_utility_router_weights.csv",
    "phase5_meta_arbitrator.csv",
    "phase5_judge_diagnostics.csv",
    "phase5_multirole_slice.csv",
    "phase5_routing_curves_exp5_judge.csv",
    "phase5_net_utility_exp5_judge.csv",
]

EXPECTED_FIGS = [
    "fig_p5_01_ablation_f1_mixed.png",
    "fig_p5_02_real_routing_budget_curves.png",
    "fig_p5_03_real_net_utility_quadrant.png",
    "fig_p5_04_judge_anchoring_vs_meta_arb.png",
    "fig_p5_05_cost_vs_gain_frontier.png",
    "fig_p5_06_qualitative_evidence_cases.png",
]


def test_phase5_outputs_and_figures_exist() -> None:
    for name in EXPECTED_CSVS:
        p = OUT_DIR / name
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty CSV: {p}"
    for name in EXPECTED_FIGS:
        p = FIG_DIR / name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny PNG: {p}"


def test_master_ablation_integrity() -> None:
    df = pd.read_csv(OUT_DIR / "phase5_master_ablation.csv")
    core_cols = ["macro_f1_9to3", "accuracy", "f1_cr", "f1_amb", "f1_cnr", "net_benefit_vs_ensraw"]
    assert np.isfinite(df[core_cols].to_numpy(float)).all(), "NaN/Inf found in master ablation core cols"

    expected_n = {"dev_all_308": 308, "dev_disjoint_190": 190, "train_3448": 3448}
    for subset, n in expected_n.items():
        sub = df[df["eval_subset"] == subset]
        assert len(sub) > 0, f"Missing subset {subset}"
        assert (sub["n_rows"] == n).all(), f"Row count mismatch in {subset}"

    assert np.allclose(
        df["rescues_vs_ensraw"] - df["regressions_vs_ensraw"],
        df["net_benefit_vs_ensraw"],
        atol=1e-6,
    )
    # Must include key completed experiments (partial think cache excluded)
    dv = df[df["eval_subset"] == "dev_all_308"]
    for m in [
        "internal_ensemble_raw",
        "exp1_direct_nothink",
        "exp2_joint",
        "exp3_evidence",
        "exp5_judge",
        "exp5b_meta_arbitrator_zero_dev_leak",
        "exp6_multirole",
    ]:
        assert m in set(dv["model"]), f"Missing model {m} in dev_all_308"
    assert "exp1_direct_think" not in set(dv["model"]), "Partial exp1_direct_think must not be in full 308 table"


def test_routing_and_net_utility_integrity() -> None:
    for rc_name, nu_name, transfer_sig in [
        ("phase5_routing_curves.csv", "phase5_net_utility.csv", "learned_u_hat_train_oof"),
        ("phase5_routing_curves_exp5_judge.csv", "phase5_net_utility_exp5_judge.csv", "learned_u_hat_train_oof_transfer"),
    ]:
        rc = pd.read_csv(OUT_DIR / rc_name)
        nu = pd.read_csv(OUT_DIR / nu_name)
        assert np.isfinite(rc[["macro_f1", "rescue_count", "regression_count", "net_benefit"]].to_numpy(float)).all()
        assert np.allclose(rc["rescue_count"] - rc["regression_count"], rc["net_benefit"], atol=1e-3)

        sigs_rc = set(rc["signal"])
        sigs_nu = set(nu["signal"])
        for req in ["learned_u_hat_url_crossfit", transfer_sig, "b9_vote_entropy", "entropy", "turn_best_sent_collision"]:
            assert req in sigs_rc, f"Missing {req} in {rc_name}"
            assert req in sigs_nu, f"Missing {req} in {nu_name}"

        # Check tie-breaking CI ordering where present
        if {"macro_f1_ci95_lo", "macro_f1_ci95_hi"}.issubset(rc.columns):
            has_ci = rc["macro_f1_ci95_lo"].notna() & rc["macro_f1_ci95_hi"].notna()
            assert (rc.loc[has_ci, "macro_f1_ci95_lo"] <= rc.loc[has_ci, "macro_f1"] + 1e-4).all()
            assert (rc.loc[has_ci, "macro_f1"] <= rc.loc[has_ci, "macro_f1_ci95_hi"] + 1e-4).all()

    w = pd.read_csv(OUT_DIR / "phase5_utility_router_weights.csv")
    assert len(w) == 12
    assert (w["train_n"] == 3448).all()
    assert np.allclose(w["coef_rescue"] - w["coef_harm"], w["coef_net_diff"], atol=1e-4)


def test_meta_arbitrator_zero_leakage_modes() -> None:
    meta = pd.read_csv(OUT_DIR / "phase5_meta_arbitrator.csv")
    expected_modes = {
        "meta__base_only",
        "meta__llm_evidence_only",
        "meta__arch_c_base_plus_evidence",
        "meta__llm_label_plus_evidence",
        "meta__full_meta_arbitrator",
    }
    expected_subsets = {"train_url5fold_oof", "dev_all_308", "dev_disjoint_190"}
    assert set(meta["model"]) == expected_modes
    assert set(meta["eval_subset"]) == expected_subsets
    assert len(meta) == 15
    assert np.isfinite(meta[["macro_f1_9to3", "accuracy", "net_benefit_vs_ensraw"]].to_numpy(float)).all()
    # Hyperparameter C chosen strictly on Train CV must be consistent across subsets per mode
    for mode, grp in meta.groupby("model"):
        assert grp["selected_C_on_train_cv"].nunique() == 1, f"Inconsistent C for {mode}"
