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
from data_loader import assert_no_eval_gold_access, load_encoder_probs, verify_cross_branch_folds_sha  # noqa: E402
from metrics_p6 import compute_measured_routing_cost  # noqa: E402
from sibling_features import (  # noqa: E402
    build_evidence_features_clean,
    build_sibling_relative_evidence,
    build_sibling_swap_perm,
)
from track2_cross_branch_fusion import (  # noqa: E402
    _lr_fit_predict,
    fit_predict_f3_weighted_poe_strict,
    fit_predict_f4b_expert_stack_strict,
    fit_predict_f6_gating_strict,
)
from track3_macro_f1_routing import _cross_fit_routers_strict  # noqa: E402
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


def test_avg4_8_and_e8_npz_loader_train_dev_and_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_tr, n_dv, n_ep = 25, 6, 9
    folds = np.repeat(np.arange(1, 6), 5)

    def _rand_probs(shape: tuple[int, ...]) -> np.ndarray:
        x = rng.random(shape) + 0.05
        return x / x.sum(axis=-1, keepdims=True)

    run_full = tmp_path / "run_with_epoch_dev"
    run_no_ep_dev = tmp_path / "run_no_epoch_dev"
    run_full.mkdir()
    run_no_ep_dev.mkdir()

    expected_tr_avg = np.zeros((n_tr, 3))
    expected_tr_e8 = np.zeros((n_tr, 3))
    expected_dv_avg_folds = []
    expected_dv_e8_folds = []
    expected_dv_sel_folds = []

    for k in range(1, 6):
        v_idx = np.flatnonzero(folds == k)
        ep_c = _rand_probs((n_ep, len(v_idx), 3))
        val_c = ep_c[-1]
        ep_dev_c = _rand_probs((n_ep, n_dv, 3))
        dev_c = ep_dev_c[-1]
        expected_tr_avg[v_idx] = ep_c[3:8].mean(axis=0)
        expected_tr_e8[v_idx] = ep_c[7]
        expected_dv_avg_folds.append(ep_dev_c[3:8].mean(axis=0))
        expected_dv_e8_folds.append(ep_dev_c[7])
        expected_dv_sel_folds.append(dev_c)

        np.savez(
            run_full / f"fold{k}.npz",
            val_idx=v_idx, val_c=val_c, dev_c=dev_c, epoch_c=ep_c, epoch_dev_c=ep_dev_c,
        )
        np.savez(
            run_no_ep_dev / f"fold{k}.npz",
            val_idx=v_idx, val_c=val_c, dev_c=dev_c, epoch_c=ep_c,
        )

    tr_uids = [f"train_{i:04d}" for i in range(n_tr)]
    dv_uids = [f"test_{i:04d}" for i in range(n_dv)]

    # Strict avg4-8 & E8 train + dev
    rp = {}
    got_tr_avg = load_encoder_probs("sg43", "train", tr_uids, protocol="avg4-8", npz_dir=run_full, expected_folds=folds, resolved_protocol_out=rp)
    got_dv_avg = load_encoder_probs("sg43", "dev", dv_uids, protocol="avg4-8", npz_dir=run_full, resolved_protocol_out=rp)
    assert np.allclose(got_tr_avg, expected_tr_avg, atol=1e-10)
    assert np.allclose(got_dv_avg, np.mean(expected_dv_avg_folds, axis=0), atol=1e-10)
    assert rp == {"train": "avg4-8", "dev": "avg4-8"}

    rp_e8 = {}
    got_tr_e8 = load_encoder_probs("sg43", "train", tr_uids, protocol="E8", npz_dir=run_full, expected_folds=folds, resolved_protocol_out=rp_e8)
    got_dv_e8 = load_encoder_probs("sg43", "dev", dv_uids, protocol="E8", npz_dir=run_full, resolved_protocol_out=rp_e8)
    assert np.allclose(got_tr_e8, expected_tr_e8, atol=1e-10)
    assert np.allclose(got_dv_e8, np.mean(expected_dv_e8_folds, axis=0), atol=1e-10)
    assert rp_e8 == {"train": "E8", "dev": "E8"}

    # Missing epoch_dev_c raises KeyError by default, falls back cleanly when opted in
    with pytest.raises(KeyError):
        load_encoder_probs("d0", "dev", dv_uids, protocol="avg4-8", npz_dir=run_no_ep_dev)
    rp_fb = {}
    got_dv_fb = load_encoder_probs(
        "d0", "dev", dv_uids, protocol="avg4-8", npz_dir=run_no_ep_dev,
        allow_dev_sel_fallback=True, resolved_protocol_out=rp_fb,
    )
    assert np.allclose(got_dv_fb, np.mean(expected_dv_sel_folds, axis=0), atol=1e-10)
    assert rp_fb["dev"] == "sel_fallback_no_epoch_dev_c"

    # Zero-eval guard
    with pytest.raises(PermissionError):
        load_encoder_probs("sg43", "eval", dv_uids, protocol="avg4-8", npz_dir=run_full)


def test_strict_outer_fold_isolation_canary() -> None:
    rng = np.random.default_rng(123)
    n_tr, n_dv = 150, 30
    folds = np.tile(np.arange(1, 6), n_tr // 5)
    y_clean = rng.integers(0, 3, size=n_tr)
    y_flip = y_clean.copy()
    m1 = folds == 1
    y_flip[m1] = (y_clean[m1] + 1) % 3

    def _p(n: int) -> np.ndarray:
        x = rng.random((n, 3)) + 0.1
        return x / x.sum(axis=1, keepdims=True)

    e1_tr, e1_dv = _p(n_tr), _p(n_dv)
    le1_tr, le1_dv = np.log(e1_tr + 1e-9), np.log(e1_dv + 1e-9)
    X_rcn_tr, X_rcn_dv = rng.normal(size=(n_tr, 6)), rng.normal(size=(n_dv, 6))
    X_es_tr, X_es_dv = rng.normal(size=(n_tr, 5)), rng.normal(size=(n_dv, 5))
    X_m9_tr = np.hstack([e1_tr, X_rcn_tr, X_es_tr])
    X_m9_dv = np.hstack([e1_dv, X_rcn_dv, X_es_dv])
    U_tr, U_dv = rng.normal(size=(n_tr, 4)), rng.normal(size=(n_dv, 4))

    f3_c, _, _ = fit_predict_f3_weighted_poe_strict(le1_tr, X_rcn_tr, X_es_tr, y_clean, folds, le1_dv, X_rcn_dv, X_es_dv)
    f3_f, _, _ = fit_predict_f3_weighted_poe_strict(le1_tr, X_rcn_tr, X_es_tr, y_flip, folds, le1_dv, X_rcn_dv, X_es_dv)
    assert np.max(np.abs(f3_c[m1] - f3_f[m1])) == 0.0

    f4b_c, _, _ = fit_predict_f4b_expert_stack_strict(e1_tr, X_rcn_tr, X_es_tr, y_clean, folds, e1_dv, X_rcn_dv, X_es_dv)
    f4b_f, _, _ = fit_predict_f4b_expert_stack_strict(e1_tr, X_rcn_tr, X_es_tr, y_flip, folds, e1_dv, X_rcn_dv, X_es_dv)
    assert np.max(np.abs(f4b_c[m1] - f4b_f[m1])) == 0.0

    f6_c, _, _ = fit_predict_f6_gating_strict(e1_tr, X_m9_tr, U_tr, y_clean, folds, e1_dv, X_m9_dv, U_dv, reg=0.5)
    f6_f, _, _ = fit_predict_f6_gating_strict(e1_tr, X_m9_tr, U_tr, y_flip, folds, e1_dv, X_m9_dv, U_dv, reg=0.5)
    assert np.max(np.abs(f6_c[m1] - f6_f[m1])) == 0.0

    feat_tr = pd.DataFrame(U_tr, columns=[f"u{i}" for i in range(4)])
    feat_dv = pd.DataFrame(U_dv, columns=[f"u{i}" for i in range(4)])
    rc, _, _, _, _ = _cross_fit_routers_strict(
        feat_tr, feat_dv, y_clean, folds, e1_tr, e1_dv, e1_tr, X_tgt_tr=X_m9_tr, tgt_fit_fn=_lr_fit_predict, tgt_param_grid=(0.1, 1.0)
    )
    rf, _, _, _, _ = _cross_fit_routers_strict(
        feat_tr, feat_dv, y_flip, folds, e1_tr, e1_dv, e1_tr, X_tgt_tr=X_m9_tr, tgt_fit_fn=_lr_fit_predict, tgt_param_grid=(0.1, 1.0)
    )
    for key in ("u_acc", "u_f1_sw", "u_marg_f1"):
        assert np.max(np.abs(rc[key][m1] - rf[key][m1])) == 0.0


def test_measured_routing_cost_accounting_and_audit_csvs() -> None:
    df_syn = pd.DataFrame({
        "turn_key": ["t1", "t1", "t2", "t3"],
        "interview_question": ["q1 a b", "q1 a b", "q2 c", "q3 d e f"],
        "interview_answer": ["ans one two", "ans one two", "ans three", "ans four five"],
    })
    qc = pd.DataFrame({
        "prompt_tokens": [100.0, 200.0, 300.0],
        "completion_tokens": [50.0, 100.0, 50.0],
        "total_tokens": [150.0, 300.0, 350.0],
        "latency_ms": [1000.0, 2000.0, 1000.0],
    }, index=pd.Index(["t1", "t2", "t3"], name="turn_key"))
    cdf = pd.DataFrame({"prefix_tokens": [80.0, 80.0, 90.0, 100.0]})

    c0 = compute_measured_routing_cost(df_syn, np.zeros(4, bool), qwen_turn_costs=qc, concepts_df=cdf, uses_llama=True)
    assert c0["qwen_weighted_4to1_pct"] == 0.0 and c0["llama_fwd_tok_pct"] == 0.0 and c0["combined_weighted_tok_pct"] == 0.0

    c1 = compute_measured_routing_cost(df_syn, np.ones(4, bool), qwen_turn_costs=qc, concepts_df=cdf, uses_llama=True)
    assert c1["qwen_weighted_4to1_pct"] == 100.0 and c1["llama_fwd_tok_pct"] == 100.0 and c1["combined_weighted_tok_pct"] == 100.0
    assert c1["effective_llm_saving_pct"] == 0.0

    # Verify new Phase 6 audit CSVs
    t2_iso = pd.read_csv(OUT_P6_DIR / "t2_outer_fold_isolation_audit.csv")
    strict_t2 = t2_iso[t2_iso["variant"].isin(["strict_outer_isolated", "strict_zero_coupling"])]
    assert len(strict_t2) == 6
    assert (strict_t2["canary_fold1_max_abs_diff"] == 0.0).all()
    assert strict_t2["canary_isolated_pass"].all()

    t2_sel = pd.read_csv(OUT_P6_DIR / "t2_sel_epoch_bias_audit.csv")
    assert set(["sg43", "d0"]).issubset(set(t2_sel["encoder"].unique()))
    assert (t2_sel["fold"] == "mean_5fold").sum() == 2

    t3_iso = pd.read_csv(OUT_P6_DIR / "t3_router_isolation_audit.csv")
    assert len(t3_iso) == 6
    assert (t3_iso["strict_canary_max_abs_diff"] == 0.0).all()
    assert t3_iso["strict_canary_pass"].all()

    t3_cost = pd.read_csv(OUT_P6_DIR / "t3_measured_cost_breakdown.csv")
    b2 = t3_cost[t3_cost["target"] == "B2_M8_Enc_QwenEvid_SingleLLM"]
    assert len(b2) > 0 and (b2["llama_routed_rows"] == 0).all()
    assert (t3_cost[np.isclose(t3_cost["budget"], 0.25)]["qwen_completion_tokens"] > 0).all()
    assert (t3_cost[np.isclose(t3_cost["budget"], 1.0)]["combined_weighted_tok_pct"] == 100.0).all()
