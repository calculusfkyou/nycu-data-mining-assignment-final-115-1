"""Phase E: Oracle Upper Bound, Turn-Level Oracle A vs B, Exact Shapley Coverage & Headroom Decomposition."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    OUT_DIR,
    ensure_dirs,
    macro_f1_idx,
)


def _row_oracle_stats(
    df: pd.DataFrame,
    pool_name: str,
    pool_models: list[str],
    fallback_model: str,
    split: str,
) -> dict:
    y = df["gold_3class_idx"].to_numpy()
    p_mat = np.column_stack([df[f"pred__{m}"].to_numpy(dtype=int) for m in pool_models])
    c_mat = (p_mat == y[:, None])
    any_c = c_mat.any(axis=1)
    n = len(y)
    # Explicit fallback definition: when ALL pool models fail, use fallback_model prediction
    fb_p = df[f"pred__{fallback_model}"].to_numpy(dtype=int)
    oracle_pred = np.where(any_c, y, fb_p)
    best_single_acc = float(c_mat.mean(axis=0).max())
    best_single_name = pool_models[int(c_mat.mean(axis=0).argmax())]

    rec = {
        "split": split,
        "pool": pool_name,
        "n_models": len(pool_models),
        "n_rows": n,
        "best_single_model": best_single_name,
        "best_single_acc": round(best_single_acc, 4),
        "oracle_correct": int(any_c.sum()),
        "oracle_acc": round(float(any_c.mean()), 4),
        "oracle_gain_over_best_single": round(float(any_c.mean() - best_single_acc), 4),
        "irrecoverable_errors": int((~any_c).sum()),
        "irrecoverable_rate": round(float((~any_c).mean()), 4),
        "oracle_f1_with_fallback": round(macro_f1_idx(y, oracle_pred), 4),
        "fallback_definition": f"use {fallback_model} when all pool models wrong (NOT unconditional F1 ceiling)",
    }
    for ci, cname in enumerate(["cr", "amb", "cnr"]):
        cm = (y == ci)
        rec[f"cov_{cname}"] = round(float(any_c[cm].mean()), 4) if cm.sum() else np.nan
    for sname, scol in [
        ("singleq", "true_single_question"),
        ("repeat", "repeated_subquestion"),
        ("strict_same", "strict_same"),
        ("strict_mixed", "strict_mixed"),
    ]:
        sm = df[scol].to_numpy(dtype=bool)
        rec[f"cov_{sname}"] = round(float(any_c[sm].mean()), 4) if sm.sum() else np.nan
    return rec


def turn_oracle_ab(df: pd.DataFrame, pool_name: str, pool_models: list[str], split: str) -> list[dict]:
    """Compare Turn-Level Oracle A (1 model per whole turn) vs Oracle B (different model per sub-Q)."""
    y = df["gold_3class_idx"].to_numpy()
    p_mat = np.column_stack([df[f"pred__{m}"].to_numpy(dtype=int) for m in pool_models])
    c_mat = (p_mat == y[:, None])
    any_c = c_mat.any(axis=1)

    rows = []
    for subset_name, mask_col in [
        ("all_strict_multi", "strict_multi"),
        ("strict_mixed", "strict_mixed"),
        ("strict_same", "strict_same"),
        ("strict_mixed_two", "strict_mixed_two"),
    ]:
        sub_mask = df[mask_col].to_numpy(dtype=bool)
        if sub_mask.sum() == 0:
            continue
        n_turns = 0
        ora_a = 0
        ora_b = 0
        best_single_turn_hits = np.zeros(len(pool_models), dtype=int)
        for _, grp in df.loc[sub_mask].groupby("turn_id", sort=False):
            idx = grp.index.to_numpy()
            n_turns += 1
            m_all = c_mat[idx].all(axis=0)  # shape (M,)
            best_single_turn_hits += m_all.astype(int)
            if m_all.any():
                ora_a += 1
            if any_c[idx].all():
                ora_b += 1
        rows.append({
            "split": split,
            "pool": pool_name,
            "subset": subset_name,
            "n_turns": n_turns,
            "best_single_turn_exact": int(best_single_turn_hits.max()),
            "best_single_turn_rate": round(float(best_single_turn_hits.max() / n_turns), 4),
            "oracle_A_turn_level_exact": ora_a,
            "oracle_A_rate": round(ora_a / n_turns, 4),
            "oracle_B_question_level_exact": ora_b,
            "oracle_B_rate": round(ora_b / n_turns, 4),
            "gap_B_minus_A_turns": ora_b - ora_a,
            "gap_B_minus_A_rate": round((ora_b - ora_a) / n_turns, 4),
        })
    return rows


def exact_shapley_and_greedy(df: pd.DataFrame, models: list[str], split: str, pool_name: str) -> pd.DataFrame:
    """Exact 2^M subset enumeration -> Shapley coverage values, unique rescues, LOO drop, greedy order."""
    y = df["gold_3class_idx"].to_numpy()
    n = len(y)
    m = len(models)
    c_mat = np.column_stack([df[f"pred__{nm}"].to_numpy(dtype=int) == y for nm in models])  # (N, M)
    assert m <= 12, "Exact enumeration limited to M <= 12"

    # Encode each row's correctness bitmask (integer 0..2^M-1)
    bits = (1 << np.arange(m, dtype=np.int64))
    row_masks = (c_mat.astype(np.int64) * bits[None, :]).sum(axis=1)

    # Precompute coalition coverage v(S) = # rows with (row_mask & S) != 0
    # Fast via histogram of row_masks!
    max_s = 1 << m
    # For M=9, max_s=512 -> instant!
    hist = np.bincount(row_masks, minlength=max_s).astype(np.float64)
    # Complement counts: rows NOT covered by S are those with row_mask subset of (~S)
    # SOS DP over complements gives zero-coverage count in O(M * 2^M)!
    sos = hist.copy()
    for i in range(m):
        bit = 1 << i
        for s in range(max_s):
            if s & bit:
                sos[s] += sos[s ^ bit]
    full_mask = max_s - 1
    v = np.empty(max_s, dtype=np.float64)
    for s in range(max_s):
        v[s] = n - sos[full_mask ^ s]

    # Exact Shapley values
    fact = [math.factorial(k) for k in range(m + 1)]
    shapley = np.zeros(m, dtype=np.float64)
    for i in range(m):
        bit = 1 << i
        for s in range(max_s):
            if s & bit:
                continue
            k = s.bit_count()
            wt = fact[k] * fact[m - k - 1] / fact[m]
            shapley[i] += wt * (v[s | bit] - v[s])

    # Unique rescues & leave-one-out drop
    full_cov = v[full_mask]
    unique_rescues = []
    loo_drop = []
    for i in range(m):
        drop = full_cov - v[full_mask ^ (1 << i)]
        unique_rescues.append(int(round(drop)))
        loo_drop.append(drop / n)

    # Greedy forward selection
    chosen = []
    chosen_mask = 0
    greedy_order = {}
    greedy_cov_at_step = {}
    for step in range(1, m + 1):
        best_i = None
        best_val = -1.0
        for i in range(m):
            if i in chosen:
                continue
            val = v[chosen_mask | (1 << i)]
            if val > best_val:
                best_val = val
                best_i = i
        chosen.append(best_i)
        chosen_mask |= (1 << best_i)
        greedy_order[best_i] = step
        greedy_cov_at_step[best_i] = best_val / n

    rows = []
    for i, nm in enumerate(models):
        rows.append({
            "split": split,
            "pool": pool_name,
            "model": nm,
            "solo_correct": int(c_mat[:, i].sum()),
            "solo_acc": round(float(c_mat[:, i].mean()), 4),
            "unique_rescues": unique_rescues[i],
            "loo_drop_acc": round(float(loo_drop[i]), 4),
            "shapley_rows": round(float(shapley[i]), 2),
            "shapley_share_of_oracle": round(float(shapley[i] / max(full_cov, 1.0)), 4),
            "greedy_step": int(greedy_order[i]),
            "greedy_cum_oracle_acc": round(float(greedy_cov_at_step[i]), 4),
            "full_pool_oracle_acc": round(float(full_cov / n), 4),
        })
    return pd.DataFrame(rows).sort_values("greedy_step")


def headroom_decomposition(df: pd.DataFrame, anchor: str, split: str) -> pd.DataFrame:
    """Mutually exclusive decomposition of anchor errors."""
    y = df["gold_3class_idx"].to_numpy()
    anc_corr = (df[f"pred__{anchor}"].to_numpy(dtype=int) == y)
    anc_err = ~anc_corr

    ml_models = ["l2_lgbm", "l3a_lr3", "l3b_lr9to3"]
    neural_models = [
        "roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair",
        "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair",
    ]
    ml_ok = np.column_stack([df[f"pred__{m}"].to_numpy(dtype=int) == y for m in ml_models]).any(axis=1)
    nn_ok = np.column_stack([df[f"pred__{m}"].to_numpy(dtype=int) == y for m in neural_models]).any(axis=1)

    buckets = {
        "anchor_correct": anc_corr,
        "err_recoverable_by_ML": anc_err & ml_ok,
        "err_recoverable_by_Neural_only": anc_err & ~ml_ok & nn_ok,
    }
    if split == "dev":
        llm_models = ["cse_uoi_s1", "cse_uoi_s2", "clac_prompt_ens", "ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"]
        ext_enc_ok = (df["pred__clac_encoder_ens"].to_numpy(dtype=int) == y)
        llm_ok = np.column_stack([df[f"pred__{m}"].to_numpy(dtype=int) == y for m in llm_models]).any(axis=1)
        buckets["err_recoverable_by_CLaC_Enc_only"] = anc_err & ~ml_ok & ~nn_ok & ext_enc_ok
        buckets["err_recoverable_by_External_LLM_only"] = anc_err & ~ml_ok & ~nn_ok & ~ext_enc_ok & llm_ok
        buckets["err_unresolved_by_all_systems"] = anc_err & ~ml_ok & ~nn_ok & ~ext_enc_ok & ~llm_ok
    else:
        buckets["err_unresolved_by_internal_base9"] = anc_err & ~ml_ok & ~nn_ok

    total = sum(int(m.sum()) for m in buckets.values())
    assert total == len(df), f"Decomposition mismatch: {total} != {len(df)}"

    rows = []
    for bname, mask in buckets.items():
        n_b = int(mask.sum())
        rec = {
            "split": split,
            "anchor": anchor,
            "bucket": bname,
            "count": n_b,
            "pct_of_all": round(n_b / len(df), 4),
            "pct_of_anchor_errors": round(n_b / max(int(anc_err.sum()), 1), 4) if bname != "anchor_correct" else np.nan,
        }
        if split == "dev" and "clarity_consensus_type" in df.columns:
            std_m = mask & df["is_std_9class"].to_numpy(dtype=bool)
            dis_m = std_m & (df["clarity_consensus_type"].to_numpy() != "unanimous_3")
            rec["dev_std_n"] = int(std_m.sum())
            rec["dev_std_clarity_disagree_n"] = int(dis_m.sum())
            rec["dev_std_clarity_disagree_pct"] = round(float(dis_m.sum() / max(std_m.sum(), 1)), 4)
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    tr_df = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet")
    dv_df = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")

    pools_tr = [
        ("TradML_Base3", ["l2_lgbm", "l3a_lr3", "l3b_lr9to3"], "l3b_lr9to3"),
        ("TradML_All7_Cached", ["majority", "qa_tfidf", "tfidf_basic", "tfidf_financial", "tfidf_adapted", "l2_lgbm", "l3a_lr3", "l3b_lr9to3"], "l3b_lr9to3"),
        ("Neural_Track3_6", ["roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair"], "roberta_ce3"),
        ("Pairwise_3", ["roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce9to3_pair"], "roberta_ce9to3_pair"),
        ("Internal_Base9", BASE9_MODELS, "ensemble_raw"),
        ("Internal_Base9+EDA_Trad", [*BASE9_MODELS, "tfidf_basic", "tfidf_adapted", "eda_roberta_ce3"], "ensemble_raw"),
    ]
    pools_dv = [
        ("TradML_Base3", ["l2_lgbm", "l3a_lr3", "l3b_lr9to3"], "l3b_lr9to3"),
        ("Neural_Track3_6", ["roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair"], "roberta_ce3"),
        ("Pairwise_3", ["roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce9to3_pair"], "roberta_ce9to3_pair"),
        ("Internal_Base9", BASE9_MODELS, "ensemble_raw"),
        ("External_LLM_Ensembles2", ["cse_uoi_s2", "clac_prompt_ens"], "cse_uoi_s2"),
        ("External_LLM_All5_Members", ["ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"], "cse_uoi_s2"),
        ("Internal_Base9+External_Enc+LLM", [*BASE9_MODELS, "clac_encoder_ens", "cse_uoi_s1", "cse_uoi_s2", "clac_prompt_ens", "ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"], "cse_uoi_s2"),
    ]

    ora_rows = []
    for pname, pms, fb in pools_tr:
        ora_rows.append(_row_oracle_stats(tr_df, pname, pms, fb, "train_oof"))
    for pname, pms, fb in pools_dv:
        ora_rows.append(_row_oracle_stats(dv_df, pname, pms, fb, "dev"))
    ora_df = pd.DataFrame(ora_rows)
    ora_df.to_csv(OUT_DIR / "oracle_summary.csv", index=False)

    # E2: Turn-level Oracle A vs B
    turn_rows = []
    for pname, pms, _ in [("TradML_Base3", ["l2_lgbm", "l3a_lr3", "l3b_lr9to3"], ""), ("Neural_Track3_6", ["roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair"], ""), ("Internal_Base9", BASE9_MODELS, "")]:
        turn_rows.extend(turn_oracle_ab(tr_df, pname, pms, "train_oof"))
        turn_rows.extend(turn_oracle_ab(dv_df, pname, pms, "dev"))
    turn_rows.extend(turn_oracle_ab(dv_df, "External_LLM_All5", ["ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"], "dev"))
    turn_rows.extend(turn_oracle_ab(dv_df, "Internal_Base9+ExtLLM5", [*BASE9_MODELS[:3], *BASE9_MODELS[3:], "cse_uoi_s2", "clac_prompt_ens"], "dev"))
    pd.DataFrame(turn_rows).to_csv(OUT_DIR / "oracle_turn_ab.csv", index=False)

    # E3: Exact Shapley & Greedy forward selection
    sh_tr = exact_shapley_and_greedy(tr_df, BASE9_MODELS, "train_oof", "Internal_Base9")
    sh_dv = exact_shapley_and_greedy(dv_df, BASE9_MODELS, "dev", "Internal_Base9")
    sh_llm = exact_shapley_and_greedy(
        dv_df,
        ["ensemble_raw", "ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b", "clac_encoder_ens"],
        "dev",
        "EnsRaw+ExtMembers",
    )
    sh_all = pd.concat([sh_tr, sh_dv, sh_llm], ignore_index=True)
    sh_all.to_csv(OUT_DIR / "oracle_marginal_shapley.csv", index=False)

    # E4: Headroom Decomposition
    hd_parts = [
        headroom_decomposition(tr_df, "ensemble_raw", "train_oof"),
        headroom_decomposition(tr_df, "struct_routed_3route", "train_oof"),
        headroom_decomposition(dv_df, "ensemble_raw", "dev"),
        headroom_decomposition(dv_df, "struct_routed_3route", "dev"),
    ]
    hd_df = pd.concat(hd_parts, ignore_index=True)
    hd_df.to_csv(OUT_DIR / "oracle_headroom_decomposition.csv", index=False)

    print("=== ROW ORACLE SUMMARY ===")
    print(ora_df[["split", "pool", "best_single_acc", "oracle_acc", "oracle_gain_over_best_single", "irrecoverable_errors", "cov_strict_mixed"]].to_string(index=False))
    print("\n=== TURN ORACLE A vs B (STRICT MIXED) ===")
    tdf = pd.DataFrame(turn_rows)
    print(tdf[tdf["subset"] == "strict_mixed"][["split", "pool", "n_turns", "oracle_A_turn_level_exact", "oracle_B_question_level_exact", "gap_B_minus_A_turns"]].to_string(index=False))
    print("\n=== EXACT SHAPLEY + GREEDY (TRAIN BASE9) ===")
    print(sh_tr[["model", "solo_acc", "unique_rescues", "shapley_share_of_oracle", "greedy_step", "greedy_cum_oracle_acc"]].to_string(index=False))
    print("\n=== HEADROOM DECOMPOSITION (DEV, ENSEMBLE_RAW) ===")
    print(hd_df[(hd_df["split"] == "dev") & (hd_df["anchor"] == "ensemble_raw")].to_string(index=False))


if __name__ == "__main__":
    main()
