"""Phase C: Build Master Error Matrices (Train OOF 3,448, Dev 308, Turn-level matrices)
and explicitly segregate metadata, ground_truth_dependent, and inference_available columns.
"""
from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import pandas as pd

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    MODEL_FAMILY_MAP,
    OUT_DIR,
    ensure_dirs,
    entropy_rows,
    js_divergence_matrix,
    load_core_splits,
    parse_annotator_clarity,
    y_to_idx,
)


def _vote_entropy(pred_mat: np.ndarray) -> np.ndarray:
    """Shannon entropy (base e) of hard votes across M models per row."""
    m = pred_mat.shape[1]
    ent = np.zeros(pred_mat.shape[0], dtype=np.float64)
    for c in range(3):
        p = (pred_mat == c).sum(axis=1) / max(m, 1)
        mask = p > 0
        ent[mask] -= p[mask] * np.log(p[mask])
    return ent


def _majority_vote(pred_mat: np.ndarray, tie_break: np.ndarray | None = None) -> np.ndarray:
    n = pred_mat.shape[0]
    counts = np.stack([(pred_mat == c).sum(axis=1) for c in range(3)], axis=1)
    max_c = counts.max(axis=1, keepdims=True)
    is_tie = (counts == max_c).sum(axis=1) > 1
    mv = counts.argmax(axis=1)
    if tie_break is not None and is_tie.any():
        mv[is_tie] = tie_break[is_tie]
    return mv


def _pairwise_agree_rate(pred_mat: np.ndarray) -> np.ndarray:
    """Fraction of pairs (i<j) of models agreeing on the hard prediction per row."""
    m = pred_mat.shape[1]
    if m < 2:
        return np.ones(pred_mat.shape[0], dtype=np.float64)
    agree = np.zeros(pred_mat.shape[0], dtype=np.float64)
    n_pairs = 0
    for i in range(m):
        for j in range(i + 1, m):
            agree += (pred_mat[:, i] == pred_mat[:, j]).astype(np.float64)
            n_pairs += 1
    return agree / n_pairs


def build_row_matrix(
    split: str,
    df: pd.DataFrame,
    z: np.lib.npyio.NpzFile,
    folds: np.ndarray | None,
    pred_models: list[str],
    prob_models: list[str],
    prefix: str,
    ann_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    n = len(df)
    y_idx = y_to_idx(df["clarity_label"])
    y_oh = np.eye(3, dtype=np.float64)[y_idx]

    # Factorize turn_key into clean integer turn_id per split
    turn_id, _ = pd.factorize(df["turn_key"], sort=False)

    meta_cols_dict = {
        "row_idx": np.arange(n, dtype=int),
        "split": np.repeat(split, n),
        "fold": folds.astype(int) if folds is not None else np.zeros(n, dtype=int),
        "url_key": df["url_key"].to_numpy(),
        "turn_id": turn_id.astype(int),
        "turn_key": df["turn_key"].to_numpy(),
        "question": df["question"].to_numpy(),
        "interview_question": df["interview_question"].to_numpy(),
        "interview_answer": df["interview_answer"].to_numpy(),
        "turn_size": df["turn_size"].to_numpy(dtype=int),
        "true_single_question": df["turn_size"].eq(1).to_numpy(dtype=bool),
        "repeated_subquestion": (df["turn_size"].gt(1) & ~df["no_repeats"]).to_numpy(dtype=bool),
        "strict_multi": df["no_repeats"].to_numpy(dtype=bool),
        "president": df["president"].to_numpy() if "president" in df.columns else np.repeat("", n),
        "date": df["date"].to_numpy() if "date" in df.columns else np.repeat("", n),
    }

    gt_cols_dict = {
        "gold_3class": df["clarity_label"].to_numpy(),
        "gold_3class_idx": y_idx,
        "gold_9class": df["evasion_label"].to_numpy() if "evasion_label" in df.columns else np.repeat("", n),
        "strict_same": df["strict_same"].to_numpy(dtype=bool),
        "strict_mixed": df["strict_mixed"].to_numpy(dtype=bool),
        "strict_mixed_two": df["strict_mixed_two"].to_numpy(dtype=bool),
    }
    if ann_df is not None:
        for c in ["annotator1_raw", "annotator2_raw", "annotator3_raw", "is_std_9class",
                  "n_unique_raw9", "n_unique_std3", "clarity_consensus_type", "evasion_majority_dev"]:
            gt_cols_dict[c] = ann_df[c].to_numpy()

    inf_cols: list[str] = []
    gt_cols: list[str] = list(gt_cols_dict.keys())
    meta_cols: list[str] = list(meta_cols_dict.keys())

    data = {**meta_cols_dict, **gt_cols_dict}

    # Per-model features
    for m in pred_models:
        pred_i = z[f"{prefix}_pred__{m}"].astype(int)
        data[f"pred__{m}"] = pred_i
        inf_cols.append(f"pred__{m}")
        data[f"corr__{m}"] = (pred_i == y_idx)
        gt_cols.append(f"corr__{m}")

        if m in prob_models:
            p = z[f"{prefix}_prob__{m}"].astype(np.float64)
            p_clip = np.clip(p, 1e-12, 1.0)
            p_sorted = np.sort(p, axis=1)
            max_p = p_sorted[:, -1]
            margin = p_sorted[:, -1] - p_sorted[:, -2]
            ent = entropy_rows(p)
            p_gold = p_clip[np.arange(n), y_idx]
            nll = -np.log(p_gold)
            brier = np.sum((p - y_oh) ** 2, axis=1)

            for ci, cname in enumerate(["cr", "amb", "cnr"]):
                col = f"p_{cname}__{m}"
                data[col] = p[:, ci]
                inf_cols.append(col)
            for suffix, arr in [("maxp", max_p), ("margin", margin), ("ent", ent)]:
                col = f"{suffix}__{m}"
                data[col] = arr
                inf_cols.append(col)
            for suffix, arr in [("pgold", p_gold), ("nll", nll), ("brier", brier)]:
                col = f"{suffix}__{m}"
                data[col] = arr
                gt_cols.append(col)

    # Cross-model features over CANONICAL 9 BASE INTERNAL MODELS (no double-counting ensembles!)
    base_pred_mat = np.column_stack([z[f"{prefix}_pred__{m}"].astype(int) for m in BASE9_MODELS])
    base_corr_mat = (base_pred_mat == y_idx[:, None])
    base_probs_list = [z[f"{prefix}_prob__{m}"].astype(np.float64) for m in BASE9_MODELS]
    base_prob_stack = np.stack(base_probs_list, axis=0)  # (9, N, 3)

    # Ground-truth dependent cross-model summaries (Base-9)
    n_corr_b9 = base_corr_mat.sum(axis=1)
    data["b9_n_correct"] = n_corr_b9
    data["b9_n_wrong"] = len(BASE9_MODELS) - n_corr_b9
    data["b9_unanimous_correct"] = (n_corr_b9 == len(BASE9_MODELS))
    data["b9_unanimous_wrong"] = (n_corr_b9 == 0)
    gt_cols.extend(["b9_n_correct", "b9_n_wrong", "b9_unanimous_correct", "b9_unanimous_wrong"])

    # Inference-available cross-model summaries (Base-9)
    pred_div_b9 = np.array([len(set(row)) for row in base_pred_mat], dtype=int)
    mv_b9 = _majority_vote(base_pred_mat, tie_break=z[f"{prefix}_pred__ensemble_raw"].astype(int))
    vote_ent_b9 = _vote_entropy(base_pred_mat)
    agree_b9 = _pairwise_agree_rate(base_pred_mat)
    disagree_b9 = 1.0 - agree_b9
    prob_var_b9 = base_prob_stack.var(axis=0).mean(axis=1)
    jsd_b9 = js_divergence_matrix(base_probs_list)

    # Family agreement / disagreement (Base-9: Trad = l2, l3a, l3b; Neural = 6 Track-3)
    trad_mat = base_pred_mat[:, :3]
    neural_mat = base_pred_mat[:, 3:]
    rob_mat = base_pred_mat[:, 3:7]
    deb_mat = base_pred_mat[:, 7:9]
    trad_mv = _majority_vote(trad_mat)
    neural_mv = _majority_vote(neural_mat, tie_break=z[f"{prefix}_pred__roberta_ce3"].astype(int))
    trad_vs_neural_disagree = (trad_mv != neural_mv)

    # Same-family vs cross-family pairwise agreement
    same_fam_agree = (
        _pairwise_agree_rate(trad_mat) + _pairwise_agree_rate(rob_mat) + _pairwise_agree_rate(deb_mat)
    ) / 3.0
    cross_pairs = []
    for i in range(3):
        for j in range(3, 9):
            cross_pairs.append((base_pred_mat[:, i] == base_pred_mat[:, j]).astype(np.float64))
    for i in range(3, 7):
        for j in range(7, 9):
            cross_pairs.append((base_pred_mat[:, i] == base_pred_mat[:, j]).astype(np.float64))
    cross_fam_agree = np.mean(cross_pairs, axis=0)

    # Anchor high-confidence wrong
    ens_maxp = data["maxp__ensemble_raw"]
    b9_mean_maxp = base_prob_stack.max(axis=2).mean(axis=0)
    data["b9_mean_maxp"] = b9_mean_maxp
    data["b9_pred_diversity"] = pred_div_b9
    data["b9_majority_vote"] = mv_b9
    data["b9_vote_entropy"] = vote_ent_b9
    data["b9_agreement_rate"] = agree_b9
    data["b9_disagreement_rate"] = disagree_b9
    data["b9_prob_var"] = prob_var_b9
    data["b9_jsd"] = jsd_b9
    data["trad_vs_neural_disagree"] = trad_vs_neural_disagree
    data["b9_same_family_agree"] = same_fam_agree
    data["b9_cross_family_agree"] = cross_fam_agree
    inf_cols.extend([
        "b9_mean_maxp", "b9_pred_diversity", "b9_majority_vote", "b9_vote_entropy",
        "b9_agreement_rate", "b9_disagreement_rate", "b9_prob_var", "b9_jsd",
        "trad_vs_neural_disagree", "b9_same_family_agree", "b9_cross_family_agree",
    ])

    data["ens_high_conf_wrong_70"] = (ens_maxp >= 0.70) & (~data["corr__ensemble_raw"])
    data["ens_high_conf_wrong_75"] = (ens_maxp >= 0.75) & (~data["corr__ensemble_raw"])
    data["b9_high_conf_all_wrong_60"] = (b9_mean_maxp >= 0.60) & (n_corr_b9 == 0)
    data["b9_majority_vote_correct"] = (mv_b9 == y_idx)
    gt_cols.extend([
        "ens_high_conf_wrong_70", "ens_high_conf_wrong_75",
        "b9_high_conf_all_wrong_60", "b9_majority_vote_correct",
    ])

    # Auxiliary inference-time gate / ranker outputs
    data["aux_pg_tb"] = z[f"aux_{prefix}__pg_tb"]
    data["aux_rk_tb"] = z[f"aux_{prefix}__rk_tb"]
    data["aux_rk_full"] = z[f"aux_{prefix}__rk_full"]
    inf_cols.extend(["aux_pg_tb", "aux_rk_tb", "aux_rk_full"])

    # Dev-specific External LLM cross-model features
    if split == "dev":
        llm_ens_models = ["cse_uoi_s2", "clac_prompt_ens"]
        llm5_models = ["ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"]
        llm5_mat = np.column_stack([z[f"dev_pred__{m}"].astype(int) for m in llm5_models])
        llm5_corr = (llm5_mat == y_idx[:, None])
        llm5_mv = _majority_vote(llm5_mat)
        enc_mv = _majority_vote(np.column_stack([z["dev_pred__clac_encoder_ens"].astype(int), neural_mv]))
        data["llm5_n_correct"] = llm5_corr.sum(axis=1)
        data["llm5_unanimous_correct"] = (llm5_corr.sum(axis=1) == 5)
        data["llm5_unanimous_wrong"] = (llm5_corr.sum(axis=1) == 0)
        data["all_internal_and_llm_wrong"] = (n_corr_b9 == 0) & (llm5_corr.sum(axis=1) == 0) & (~data["corr__cse_uoi_s2"]) & (~data["corr__clac_prompt_ens"])
        data["internal_all_wrong_llm_right"] = (n_corr_b9 == 0) & (data["corr__cse_uoi_s2"] | data["corr__clac_prompt_ens"])
        gt_cols.extend([
            "llm5_n_correct", "llm5_unanimous_correct", "llm5_unanimous_wrong",
            "all_internal_and_llm_wrong", "internal_all_wrong_llm_right",
        ])

        data["llm5_disagreement_rate"] = 1.0 - _pairwise_agree_rate(llm5_mat)
        data["llm5_vote_entropy"] = _vote_entropy(llm5_mat)
        data["llm5_majority_vote"] = llm5_mv
        data["encoder_vs_llm_disagree"] = (z["dev_pred__clac_encoder_ens"].astype(int) != z["dev_pred__cse_uoi_s2"].astype(int))
        data["internal_vs_cse_s2_disagree"] = (z["dev_pred__ensemble_raw"].astype(int) != z["dev_pred__cse_uoi_s2"].astype(int))
        data["internal_vs_clac_p_disagree"] = (z["dev_pred__ensemble_raw"].astype(int) != z["dev_pred__clac_prompt_ens"].astype(int))
        data["cse_s2_vs_clac_p_disagree"] = (z["dev_pred__cse_uoi_s2"].astype(int) != z["dev_pred__clac_prompt_ens"].astype(int))
        data["aux_cse_s1_grok_consistency"] = z["aux_dev__cse_s1_grok_consistency"]
        data["aux_cse_s1_gem_consistency"] = z["aux_dev__cse_s1_gem_consistency"]
        data["aux_cse_s1_vote_margin"] = z["aux_dev__cse_s1_vote_margin"]
        data["aux_cse_s2_dcg_triggered"] = z["aux_dev__cse_s2_dcg_triggered"]
        inf_cols.extend([
            "llm5_disagreement_rate", "llm5_vote_entropy", "llm5_majority_vote",
            "encoder_vs_llm_disagree", "internal_vs_cse_s2_disagree",
            "internal_vs_clac_p_disagree", "cse_s2_vs_clac_p_disagree",
            "aux_cse_s1_grok_consistency", "aux_cse_s1_gem_consistency",
            "aux_cse_s1_vote_margin", "aux_cse_s2_dcg_triggered",
        ])

    mat = pd.DataFrame(data)
    schema = {
        "metadata_columns": meta_cols,
        "ground_truth_dependent_columns": gt_cols,
        "inference_available_columns": inf_cols,
    }
    return mat, schema


def build_turn_matrix(row_df: pd.DataFrame, key_models: list[str]) -> pd.DataFrame:
    rows = []
    for tid, grp in row_df.groupby("turn_id", sort=True):
        y_vals = grp["gold_3class_idx"].to_numpy()
        y_uniq = len(set(y_vals))
        rec = {
            "turn_id": int(tid),
            "split": grp["split"].iat[0],
            "fold": int(grp["fold"].iat[0]),
            "url_key": grp["url_key"].iat[0],
            "turn_size": int(len(grp)),
            "true_single_question": bool(grp["true_single_question"].iat[0]),
            "repeated_subquestion": bool(grp["repeated_subquestion"].iat[0]),
            "strict_same": bool(grp["strict_same"].iat[0]),
            "strict_mixed": bool(grp["strict_mixed"].iat[0]),
            "strict_mixed_two": bool(grp["strict_mixed_two"].iat[0]),
            "gold_n_unique": int(y_uniq),
            "gold_tuple": "|".join(LABELS[i] for i in y_vals),
            "b9_mean_jsd": float(grp["b9_jsd"].mean()),
            "b9_mean_disagreement": float(grp["b9_disagreement_rate"].mean()),
            "b9_all_rows_unanimous_wrong": bool(grp["b9_unanimous_wrong"].all()),
            "b9_any_row_unanimous_wrong": bool(grp["b9_unanimous_wrong"].any()),
        }
        for m in key_models:
            col_p = f"pred__{m}"
            if col_p not in grp.columns:
                continue
            ps = grp[col_p].to_numpy(dtype=int)
            cs = grp[f"corr__{m}"].to_numpy(dtype=bool)
            rec[f"exact__{m}"] = bool(cs.all())
            rec[f"varied__{m}"] = bool(len(set(ps)) > 1)
            rec[f"failed_const__{m}"] = bool((~cs.all()) and (len(set(ps)) == 1))
            rec[f"row_acc__{m}"] = float(cs.mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    train, dev, _, folds = load_core_splits()
    z = np.load(LOCAL_CACHE_DIR / "aligned_predictions.npz")
    meta = json.loads((LOCAL_CACHE_DIR / "aligned_metadata.json").read_text(encoding="utf-8"))
    ann_dev = parse_annotator_clarity(dev)

    tr_mat, tr_schema = build_row_matrix(
        "train_oof", train, z, folds,
        meta["oof_pred_models"], meta["oof_prob_models"], "oof",
    )
    dv_mat, dv_schema = build_row_matrix(
        "dev", dev, z, None,
        meta["dev_pred_models"], meta["dev_prob_models"], "dev", ann_df=ann_dev,
    )

    tr_path = LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet"
    dv_path = LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet"
    tr_mat.to_parquet(tr_path, index=False)
    dv_mat.to_parquet(dv_path, index=False)

    turn_key_models = [
        "l2_lgbm", "l3a_lr3", "l3b_lr9to3", "roberta_ce3", "roberta_ce9to3",
        "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair",
        "ensemble_raw", "global_all7_nll", "struct_routed_3route",
        "global_all7_softshrink_classmult", "ens_textbge_gate_ranker", "ens_semneural_gate_fullranker",
        "clac_encoder_ens", "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2",
        "ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b",
    ]
    tr_turn = build_turn_matrix(tr_mat, turn_key_models)
    dv_turn = build_turn_matrix(dv_mat, turn_key_models)
    tr_turn.to_csv(LOCAL_CACHE_DIR / "master_turn_error_matrix_train.csv", index=False)
    dv_turn.to_csv(LOCAL_CACHE_DIR / "master_turn_error_matrix_dev.csv", index=False)

    # Save committed schema file (no raw text!)
    schema_out = {
        "train_oof_shape": list(tr_mat.shape),
        "dev_shape": list(dv_mat.shape),
        "train_turn_shape": list(tr_turn.shape),
        "dev_turn_shape": list(dv_turn.shape),
        "canonical_base9_models": BASE9_MODELS,
        "train_oof_schema": tr_schema,
        "dev_schema": dv_schema,
    }
    (OUT_DIR / "master_error_matrix_schema.json").write_text(json.dumps(schema_out, indent=2), encoding="utf-8")

    # Quick summary print
    print(f"Train OOF matrix: {tr_mat.shape}, Turns: {tr_turn.shape}")
    print(f"Dev matrix:       {dv_mat.shape}, Turns: {dv_turn.shape}")
    print(f"Train Base-9 unanimous correct: {int(tr_mat['b9_unanimous_correct'].sum())} ({tr_mat['b9_unanimous_correct'].mean():.1%})")
    print(f"Train Base-9 unanimous wrong:   {int(tr_mat['b9_unanimous_wrong'].sum())} ({tr_mat['b9_unanimous_wrong'].mean():.1%})")
    print(f"Dev Base-9 unanimous correct:   {int(dv_mat['b9_unanimous_correct'].sum())} ({dv_mat['b9_unanimous_correct'].mean():.1%})")
    print(f"Dev Base-9 unanimous wrong:     {int(dv_mat['b9_unanimous_wrong'].sum())} ({dv_mat['b9_unanimous_wrong'].mean():.1%})")
    print(f"Dev internal-all-wrong LLM-right: {int(dv_mat['internal_all_wrong_llm_right'].sum())}")
    print(f"Dev ALL systems wrong:            {int(dv_mat['all_internal_and_llm_wrong'].sum())}")


if __name__ == "__main__":
    main()
