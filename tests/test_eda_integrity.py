#!/usr/bin/env python3
"""Integrity tests for Round-2 CLARITY EDA:
1. Row-order permutation invariance of evaluate_dev_system.
2. Missing & duplicate index validation errors.
3. Answer-only TF-IDF gets 0 exact turns on strict_mixed.
4. CSE-UOI Stage 1 -> Stage 2 row-level & turn-level net deltas reconcile exactly.
5. Eval speaker-prefix cleaning matches 237/237 rows with 0 empty answers.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eda import load  # noqa: E402
from turn_diagnostics import annotate as annotate_turns  # noqa: E402
from verify_hf_and_format_audit import SPEAKER_PREFIX_RE, strip_speaker_prefix  # noqa: E402
from dev_benchmark_and_stage2_audit import evaluate_dev_system, validate_index_series  # noqa: E402


def test_eval_cleaning_237() -> None:
    eval_df = load("eval", Path("data"))
    matched = eval_df["interview_answer"].map(lambda s: bool(SPEAKER_PREFIX_RE.match(s)))
    assert matched.sum() == 237, f"Expected 237/237 Eval prefix matches, got {matched.sum()}"
    cleaned = eval_df["interview_answer"].map(strip_speaker_prefix)
    assert (cleaned.str.len() > 0).all(), "Cleaning produced empty answer!"


def test_index_validation_guards() -> None:
    try:
        validate_index_series(pd.Series([0, 1, 1]), 3, "dup_test")
        raise AssertionError("Duplicate index was not caught")
    except ValueError:
        pass
    try:
        validate_index_series(pd.Series([0, None, 2]), 3, "nan_test")
        raise AssertionError("Missing index was not caught")
    except ValueError:
        pass
    try:
        validate_index_series(pd.Series([0, 1, 3]), 3, "set_test")
        raise AssertionError("Out-of-set index was not caught")
    except ValueError:
        pass


def test_permutation_invariance() -> None:
    dev_df = load("dev", Path("data"))
    dev_turns = annotate_turns(dev_df, labeled=True)
    local_preds = pd.read_csv("data/external_cache/dev_local_preds.csv")
    pred = local_preds["Local TF-IDF+basic"].to_numpy()
    orig = evaluate_dev_system(dev_turns, pred)

    perm = np.random.default_rng(123).permutation(len(dev_df))
    dev_shuf = dev_df.iloc[perm].reset_index(drop=True)
    turns_shuf = annotate_turns(dev_shuf, labeled=True)
    pred_shuf = pred[perm]
    shuf = evaluate_dev_system(turns_shuf, pred_shuf)

    assert orig["macro_f1"] == shuf["macro_f1"], "Macro-F1 not permutation-invariant"
    assert orig["strict_mixed"] == shuf["strict_mixed"], "strict_mixed not permutation-invariant"
    assert orig["strict_same"] == shuf["strict_same"], "strict_same not permutation-invariant"


def test_a_only_zero_exact_and_stage2_reconcile() -> None:
    tbl = pd.read_csv("outputs/deep_eda/ablation_table.csv")
    a_row = tbl[tbl["model"] == "a_only_tfidf"].iloc[0]
    assert a_row["mixed416_exact_rate"] == 0.0, "a_only_tfidf must have 0 exact turns on strict_mixed"

    dev_full = json.loads(Path("outputs/deep_eda/dev_benchmark_full.json").read_text())
    rt = dev_full["cse_uoi_stage1_to_stage2"]["row_transitions"]
    net_sum = rt["single_question"]["net_correct_delta"] + rt["strict_same"]["net_correct_delta"] + rt["strict_mixed"]["net_correct_delta"]
    assert net_sum == rt["all_308"]["net_correct_delta"], "Row transition net deltas do not sum to all_308"

    mt = dev_full["cse_uoi_stage1_to_stage2"]["strict_mixed_turn_transitions"]
    s1_ex = dev_full["dev_models"]["CSE-UOI Stage 1"]["strict_mixed"]["exact_turns"]
    s2_ex = dev_full["dev_models"]["CSE-UOI Stage 2"]["strict_mixed"]["exact_turns"]
    assert s2_ex - s1_ex == mt["net_exact_delta"] == (mt["rescued_exact"] - mt["lost_exact"]), "Turn transition reconciliation failed"
    assert dev_full["dev_models"]["CSE-UOI Stage 2"]["strict_mixed"]["failed_constant"] == 15, "Expected 15/19 failed_constant on Stage 2"
    assert dev_full["dev_models"]["CSE-UOI Stage 2"]["strict_mixed_two"]["failed_constant"] == 11, "Expected 11/11 failed_constant on Stage 2 two-Q"


def test_weights_and_truncation_checks() -> None:
    hier = json.loads(Path("outputs/deep_eda/hierarchical_9to3.json").read_text())
    assert hier["models"]["balanced3_weights_on9"]["macro_f1"] > 0.51, "Expected balanced3_weights_on9 > 0.51"
    gpu = json.loads(Path("outputs/deep_eda/gpu_embedding_eda.json").read_text())
    tr = gpu["truncation_evidence_risk"]["train"]
    assert tr["gt_512_rows"] == 985
    assert tr["only_second_512_candidate_status_among_gt512"]["fully_truncated"] == 218


if __name__ == "__main__":
    test_eval_cleaning_237()
    test_index_validation_guards()
    test_permutation_invariance()
    test_a_only_zero_exact_and_stage2_reconcile()
    test_weights_and_truncation_checks()
    print("ALL 5 INTEGRITY TESTS PASSED!")
