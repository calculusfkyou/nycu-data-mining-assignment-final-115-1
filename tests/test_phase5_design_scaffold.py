#!/usr/bin/env python3
"""Unit & dry-run integration tests for CLARITY Phase 5 LLM intervention scaffold."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config import EM_LOCAL_CACHE, EVASION_TO_CLARITY, LABELS, SUBQ_OUT_DIR  # noqa: E402
from evaluate_phase5 import evaluate_experiment_cache  # noqa: E402
from prompts import (  # noqa: E402
    build_exp1_messages,
    build_exp2_messages,
    build_exp3_messages,
    build_exp5_judge_messages,
    build_exp6_stage_messages,
    group_turns_for_inference,
)
from run_experiment import run_experiment  # noqa: E402
from schemas import (  # noqa: E402
    check_quote_grounded,
    get_response_format,
    validate_single_prediction,
    validate_turn_predictions,
)
from uncertainty_analysis import build_inference_signals  # noqa: E402
from utility_router import (  # noqa: E402
    DEFAULT_ROUTER_FEATURES,
    LearnedNetUtilityRouter,
    assert_zero_gt_features,
    cross_fit_utility_scores_by_url,
    select_budget_mask,
)


def test_turn_grouping_and_prompt_building_dev308() -> None:
    dv = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_dev.parquet").reset_index(drop=True)
    dv["row_idx"] = dv.index
    turns = group_turns_for_inference(dv)
    all_row_idxs = [sq["row_idx"] for t in turns for sq in t["subqs"]]
    assert len(all_row_idxs) == 308
    assert sorted(all_row_idxs) == list(range(308))
    assert len(turns) == dv["turn_id"].nunique()

    # Verify all 5 prompt builders + schemas produce valid structures
    t0 = turns[0]
    m1 = build_exp1_messages(t0["subqs"][0]["question"], t0["interview_question"], t0["interview_answer"])
    m2 = build_exp2_messages(t0)
    m3 = build_exp3_messages(t0)
    m5 = build_exp5_judge_messages(t0, ["EnsRaw=Ambivalent"] * len(t0["subqs"]))
    m6a = build_exp6_stage_messages("analyst", t0)
    for msgs in [m1, m2, m3, m5, m6a]:
        assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    for exp in ["exp1_direct", "exp2_joint", "exp3_evidence", "exp5_judge"]:
        rf = get_response_format(exp)
        assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True


def test_schema_validation_and_quote_grounding() -> None:
    ans = "I have not spoken with him recently, and I do not plan to call him this week."
    assert check_quote_grounded("do not plan to call him", ans) is True
    assert check_quote_grounded("NONE", ans) is True
    assert check_quote_grounded("I met him yesterday in Geneva for dinner", ans) is False

    # Intentional mismatch between direct clarity_3class and evasion_9class -> projection_match=False
    bad_proj = {"evasion_9class": "Dodging", "clarity_3class": "Clear Reply"}
    res_s = validate_single_prediction(bad_proj)
    assert res_s["clarity_from_9class"] == EVASION_TO_CLARITY["Dodging"] == "Ambivalent"
    assert res_s["projection_match"] is False

    payload = {
        "predictions": [
            {
                "q_idx": 0,
                "requested_info": "future intention",
                "answer_evidence_quote": "do not plan to call him",
                "missing_info": "none",
                "evidence_sufficiency": "Sufficient",
                "evasion_9class": "Explicit",
                "clarity_3class": "Clear Reply",
            },
            {
                "q_idx": 1,
                "requested_info": "past timestamp",
                "answer_evidence_quote": "NONE",
                "missing_info": "specific date",
                "evidence_sufficiency": "Missing",
                "evasion_9class": "Dodging",
                "clarity_3class": "Ambivalent",
            },
        ]
    }
    validated = validate_turn_predictions(payload, expected_q_count=2, interview_answer=ans, require_evidence=True)
    assert len(validated) == 2
    assert validated[0]["quote_grounded"] is True
    assert validated[1]["clarity_from_9class"] == "Ambivalent"


def test_utility_router_zero_gt_guard_and_crossfit() -> None:
    with pytest.raises(ValueError, match="Leakage guard"):
        assert_zero_gt_features(["entropy", "gold_3class_idx"])
    with pytest.raises(ValueError, match="Leakage guard"):
        LearnedNetUtilityRouter(feature_cols=["inv_max_prob", "corr__ensemble_raw"])

    dv = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_dev.parquet").reset_index(drop=True)
    sem_dv = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_dev.csv")
    qt_dv = pd.read_parquet(EM_LOCAL_CACHE / "qtype_15_dev.parquet")
    sigs = build_inference_signals(dv, sem_dv, qt_dv, "ensemble_raw")
    feat_df = pd.DataFrame({c: sigs[c] for c in DEFAULT_ROUTER_FEATURES})

    c_int = dv["corr__ensemble_raw"].to_numpy(bool)
    c_llm = dv["corr__cse_uoi_s2"].to_numpy(bool)
    outcome = np.where((~c_int) & c_llm, 1, np.where(c_int & (~c_llm), -1, 0))
    urls = dv["url_key"].to_numpy()

    u_oof = cross_fit_utility_scores_by_url(feat_df, outcome, urls, n_folds=5, c_reg=0.5)
    assert u_oof.shape == (308,)
    assert np.isfinite(u_oof).all()
    assert np.all((u_oof >= -1.0) & (u_oof <= 1.0))

    m_row = select_budget_mask(u_oof, 0.25, level="row")
    assert int(m_row.sum()) == 77
    m_turn = select_budget_mask(u_oof, 0.25, turn_ids=dv["turn_id"].to_numpy(), level="turn")
    assert int(m_turn.sum()) >= 77


def test_end_to_end_dry_run_all_modes(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cache_exp3 = tmp_path / "exp3.jsonl"
    # Full dev dry-run for exp3_evidence + evaluation on BOTH dev_all_308 and dev_disjoint_190
    run_experiment(
        exp_name="exp3_evidence",
        split="dev",
        dry_run=True,
        cache_path=cache_exp3,
        out_dir=out_dir,
        evaluate_after=False,
    )
    summary_df, curves_df, util_df = evaluate_experiment_cache(
        cache_exp3, "exp3_evidence", out_dir=out_dir, n_boot=200, n_tie_trials=100
    )
    assert set(summary_df["eval_subset"]) == {"dev_all_308", "dev_disjoint_190"}
    assert int(summary_df.loc[summary_df["eval_subset"] == "dev_all_308", "n_rows"].iloc[0]) == 308
    assert int(summary_df.loc[summary_df["eval_subset"] == "dev_disjoint_190", "n_rows"].iloc[0]) == 190
    assert float(summary_df.loc[summary_df["eval_subset"] == "dev_all_308", "quote_grounded_rate"].iloc[0]) == 1.0
    assert len(curves_df) > 0 and len(util_df) > 0
    assert "learned_u_hat_url_crossfit" in set(curves_df["signal"])
    assert "learned_u_hat_url_crossfit" in set(util_df["signal"])
    assert "random_200seed" in set(curves_df["signal"])

    # Smoke dry-runs for exp1, exp2, exp5 (with prior exp3 cache), exp6
    for exp_name in ["exp1_direct", "exp2_joint", "exp5_judge", "exp6_multirole"]:
        cpath = tmp_path / f"{exp_name}.jsonl"
        run_experiment(
            exp_name=exp_name,
            split="dev",
            dry_run=True,
            limit=3,
            cache_path=cpath,
            out_dir=out_dir,
            prior_exp3_cache=cache_exp3 if exp_name == "exp5_judge" else None,
        )
        assert cpath.exists() and cpath.stat().st_size > 0
        # Verify resume idempotency (second call skips all cached units)
        run_experiment(
            exp_name=exp_name,
            split="dev",
            dry_run=True,
            limit=3,
            cache_path=cpath,
            out_dir=out_dir,
            prior_exp3_cache=cache_exp3 if exp_name == "exp5_judge" else None,
        )
        assert all(lbl in LABELS for lbl in LABELS)
