"""Comprehensive verification suite for CLARITY Phase 6 Final (Track 4 — Freeze)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))

from common_final import (  # noqa: E402
    EXPECTED_FOLDS_SHA,
    FIG_FINAL_DIR,
    FOLDS_PATH,
    LABELS,
    OUT_FINAL_DIR,
    PORTABLE_DIR,
    compute_brier_multiclass,
    compute_ece,
    format_p_value,
    sha256_file,
    sha256_json,
)

PY = sys.executable


def test_dataset_integrity_and_folds_sha() -> None:
    audit = json.loads((OUT_FINAL_DIR / "dataset_integrity_audit.json").read_text(encoding="utf-8"))
    assert audit["folds_sha_match"] is True
    assert audit["folds_git_blob_sha_local"] == EXPECTED_FOLDS_SHA
    assert audit["folds_git_blob_sha_cpoe"] == EXPECTED_FOLDS_SHA
    sc = audit["split_counts"]
    assert sc["train"] == 3448
    assert sc["dev_all"] == 308
    assert sc["dev_disjoint_url_rows"] == 190
    assert sc["dev_overlap_url_rows"] == 118
    assert sc["eval_rows"] == 237
    assert sc["eval_turns_by_url_answer"] == 191
    assert sc["overlap_urls_train_eval"] == 0
    assert sc["overlap_urls_dev_eval"] == 0
    local_sha = subprocess.check_output(["git", "hash-object", str(FOLDS_PATH)], cwd=ROOT, text=True).strip()
    assert local_sha == EXPECTED_FOLDS_SHA


def test_metric_helpers_brier_ece_pvalue() -> None:
    y = np.array([0, 1, 2])
    perfect = np.eye(3)
    assert compute_brier_multiclass(perfect, y) == pytest.approx(0.0, abs=1e-12)
    assert compute_ece(perfect, y, n_bins=10) == pytest.approx(0.0, abs=1e-10)
    uniform = np.full((3, 3), 1.0 / 3.0)
    assert compute_brier_multiclass(uniform, y) == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert format_p_value(0.0) == "<1e-5"
    assert format_p_value(1e-7) == "<1e-5"
    assert format_p_value(0.03412) == "0.03412"


def test_reproduction_parity_and_canary_isolation() -> None:
    par = pd.read_csv(OUT_FINAL_DIR / "reproduction_audit.csv")
    exact_models = [
        "our_arch_c_nested_clean", "M6_archc_plus_llama_concepts",
        "M10_unified_full", "F1_avg_3exp_E1_E2_E3", "F2_fixed_poe_3exp_CPoE",
        "M3a_sg43_d0_avg_raw",
    ]
    for m in exact_models:
        sub = par[(par["model"] == m) & (par["abs_diff"].notna())]
        assert not sub.empty
        assert (sub["abs_diff"] <= 0.0005).all(), f"Parity drift on {m}: {sub[['eval_subset','original_reported_f1','reproduced_f1','abs_diff']]}"

    dep = pd.read_csv(OUT_FINAL_DIR / "dependency_audit.csv")
    for m in ("F4b_lr_stack_expert_probs", "F6_conditional_gating", "F3_weighted_temp_poe", "M_llm_only_pure_no_enc_sib", "our_arch_c_nested_clean", "M6_archc_plus_llama_concepts", "M10_unified_full"):
        row = dep[dep["model"] == m].iloc[0]
        assert float(row["canary_fold1_max_abs_diff"]) == 0.0, f"Canary failed for {m}: {row['canary_fold1_max_abs_diff']}"
    # Verify leaky historical rows are clearly tagged & actually failed canary
    for m in ("F4b_pre_audit_leaky", "F6_pre_audit_leaky"):
        row = dep[dep["model"] == m].iloc[0]
        assert row["isolation_tier"] == "pre_audit_exploratory_leaky_oof"
        assert float(row["canary_fold1_max_abs_diff"]) > 0.05


def test_no_silent_fallback_and_frozen_manifest_integrity() -> None:
    man = json.loads((OUT_FINAL_DIR / "frozen_predictions_manifest.json").read_text(encoding="utf-8"))
    assert man["eval_gold_accessed"] is False
    pred_p = ROOT / man["frozen_eval_predictions_csv"]
    prob_p = ROOT / man["frozen_eval_probs_csv"]
    assert sha256_file(pred_p) == man["frozen_eval_predictions_sha256"]
    assert sha256_file(prob_p) == man["frozen_eval_probs_sha256"]

    # Arch C, M6, M10 explicitly unavailable on Eval (no silent zero/constant substitution)
    for m in ("our_arch_c_nested_clean", "M6_archc_plus_llama_concepts", "M10_unified_full"):
        assert man["models"][m]["status"] == "unavailable"

    pred_df = pd.read_csv(pred_p)
    prob_df = pd.read_csv(prob_p)
    assert len(pred_df) == 237 and len(prob_df) == 237
    assert pred_df["uid"].tolist() == [f"eval_{i:04d}" for i in range(237)]
    for m, info in man["models"].items():
        if info["status"] == "locked":
            yh = [LABELS.index(v) for v in pred_df[m].tolist()]
            assert sha256_json(yh) == info["pred_sha256"]
            if info["has_probs"]:
                arr = prob_df[[f"{m}__cr", f"{m}__amb", f"{m}__cnr"]].to_numpy(float)
                assert np.isfinite(arr).all()
                assert np.max(np.abs(arr.sum(axis=1) - 1.0)) < 1e-3


def test_track0_3_eval_gold_guard_intact() -> None:
    from data_loader import assert_no_eval_gold_access
    with pytest.raises(PermissionError):
        assert_no_eval_gold_access("probs_eval.parquet")
    with pytest.raises(PermissionError):
        assert_no_eval_gold_access("eval_gold_237.txt")


def test_scoreboard_figures_casebook_and_no_zero_p() -> None:
    sb = pd.read_csv(OUT_FINAL_DIR / "unified_scoreboard.csv")
    for m in ("our_arch_c_nested_clean", "M6_archc_plus_llama_concepts", "M10_unified_full", "F4b_lr_stack_expert_probs", "F6_conditional_gating", "F1_avg_3exp_E1_E2_E3"):
        assert m in sb["model_id"].values

    st = pd.read_csv(OUT_FINAL_DIR / "statistical_tests.csv")
    assert not (st["mcnemar_p_display"].astype(str) == "0.00000").any()
    assert not (st["mcnemar_p_holm_display"].astype(str) == "0.00000").any()

    cb = pd.read_csv(OUT_FINAL_DIR / "error_casebook.csv")
    assert 6 <= len(cb) <= 12

    expected_figs = [
        "fig01_research_progression.png",
        "fig02_same_answer_diff_subq.png",
        "fig03_arch_c_vs_f4b_architecture.png",
        "fig04_expert_complementarity.png",
        "fig05_ablation_and_f4b_vs_avg.png",
        "fig06_generalization_oof_dev_eval.png",
        "fig07_cost_performance_frontier.png",
        "fig08_calibration_and_errors.png",
    ]
    for fn in expected_figs:
        fp = FIG_FINAL_DIR / fn
        assert fp.exists() and fp.stat().st_size > 20_000, f"Missing or tiny figure: {fp}"


def test_cli_modes_cached_verify_reproduce_f4b() -> None:
    cli = str(ROOT / "experiments" / "phase6_final" / "cli.py")
    for mode in ("cached", "verify", "reproduce-f4b"):
        res = subprocess.run([PY, cli, "--mode", mode], cwd=ROOT, capture_output=True, text=True)
        assert res.returncode == 0, f"CLI --mode {mode} failed:\n{res.stdout}\n{res.stderr}"


def test_no_sensitive_or_raw_files_tracked_in_git() -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    for path in tracked:
        pl = path.lower()
        assert not pl.startswith("outputs/phase6_final/local_cache/"), f"Local cache tracked: {path}"
        assert not pl.startswith("outputs/phase5_llm/local_cache/"), f"P5 cache tracked: {path}"
        assert not pl.startswith("data/") or pl.endswith(".md"), f"Raw data tracked: {path}"
        assert not pl.endswith(".safetensors"), f"Weights tracked: {path}"
        assert "api-key" not in pl and "api_key" not in pl, f"Possible secret tracked: {path}"
        assert "task1_eval_labels" not in pl, f"Eval gold tracked: {path}"


def test_agent_handoff_and_doc_rigor_parity() -> None:
    import re

    ah_path = ROOT / "AGENT_HANDOFF.md"
    man_path = OUT_FINAL_DIR / "agent_transfer_manifest.json"
    assert ah_path.exists() and ah_path.stat().st_size > 2000
    assert man_path.exists()

    ah_text = ah_path.read_text(encoding="utf-8")
    man = json.loads(man_path.read_text(encoding="utf-8"))

    # 1. Required rigor facts in AGENT_HANDOFF.md
    for token in ("0.35", "0.40", "0.25", "Full-Train", "SG42", "0.883", "dev_0000", "test_0000"):
        assert token in ah_text, f"Missing required rigor token '{token}' in AGENT_HANDOFF.md"

    # 2. Local relative markdown links resolve in AGENT_HANDOFF.md, FINAL_FREEZE.md, README.md
    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
    for doc_p in (ah_path, ROOT / "FINAL_FREEZE.md", ROOT / "README.md"):
        txt = doc_p.read_text(encoding="utf-8")
        for target in link_re.findall(txt):
            if target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = (doc_p.parent / target).resolve()
            assert resolved.exists(), f"Broken link '{target}' in {doc_p.name}"

    # 3. Manifest metric parity against unified_scoreboard.csv, f4b_model_params.json, f6_model_params.json
    sb = pd.read_csv(OUT_FINAL_DIR / "unified_scoreboard.csv").set_index("model_id")
    for mid, info in man["models"].items():
        if mid not in sb.index:
            continue
        row = sb.loc[mid]
        for m_key, s_col in (("oof_f1", "oof_f1"), ("dev_f1", "dev_f1"), ("disj_f1", "disj_f1"), ("eval_f1", "eval_f1")):
            sv = float(row[s_col]) if pd.notna(row[s_col]) else None
            assert info[m_key] == (round(sv, 4) if sv is not None else None), (
                f"Manifest drift {mid}.{m_key}: {info[m_key]} vs {sv}"
            )
    f4p = json.loads((PORTABLE_DIR / "f4b_model_params.json").read_text(encoding="utf-8"))
    f6p = json.loads((PORTABLE_DIR / "f6_model_params.json").read_text(encoding="utf-8"))
    assert man["code_verified_formulas"]["f4b_locked_recipe"]["locked_full_train_C"] == f4p["meta_lr_9x3"]["selected_C"]
    assert man["code_verified_formulas"]["f4b_locked_recipe"]["locked_e2u_C"] == f4p["expert2_llama_rcn"]["selected_C"]
    assert man["code_verified_formulas"]["f4b_locked_recipe"]["locked_e3u_C"] == f4p["expert3_qwen_evid_sib"]["selected_C"]
    assert man["code_verified_formulas"]["f6_gating_recipe"]["gate_sigmoid_b"] == f6p["gate_sigmoid_b"]

    # 4. Forbidden stale/erroneous strings absent from final freeze docs
    forbidden = (
        "211/231",
        "0.1770",
        "26.53%",
        "77.55%",
        "43/49",
        "依 NLL 從 (0.03, 0.1, 0.3, 1.0) 選取",
        "108.1s",
        "-0.0753",
    )
    check_docs = [ah_path, ROOT / "FINAL_FREEZE.md"] + sorted((ROOT / "reports").glob("CLARITY_*.md"))
    for dp in check_docs:
        txt = dp.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Forbidden stale string '{bad}' found in {dp.relative_to(ROOT)}"

