"""Phase D: Model Fingerprints, Pairwise Error Overlap, Rescue/Regression & Family Complementarity."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from common_em import (
    BASE9_MODELS,
    EVASION_LABELS,
    LABELS,
    LOCAL_CACHE_DIR,
    MODEL_FAMILY_MAP,
    OUT_DIR,
    ensure_dirs,
    macro_f1_idx,
    mixed_turn_breakdown,
    same_turn_breakdown,
)


def two_q_ranking_acc(df: pd.DataFrame, prob_model: str) -> tuple[float, int, float]:
    """2Q Clear vs Ambivalent pairwise ranking accuracy from p(Clear)/p(Ambiv) log-odds."""
    p0 = np.clip(df[f"p_cr__{prob_model}"].to_numpy(), 1e-8, 1.0)
    p1 = np.clip(df[f"p_amb__{prob_model}"].to_numpy(), 1e-8, 1.0)
    score = np.log(p0) - np.log(p1)
    y = df["gold_3class_idx"].to_numpy()
    wins = 0.0
    total = 0
    for _, grp in df.groupby("turn_id", sort=False):
        if len(grp) == 2 and bool(grp["strict_multi"].iat[0]):
            idx = grp.index.to_numpy()
            yi = y[idx]
            if (yi == 0).sum() == 1 and (yi == 1).sum() == 1:
                total += 1
                ic = idx[yi == 0][0]
                ia = idx[yi == 1][0]
                if score[ic] > score[ia]:
                    wins += 1.0
                elif score[ic] == score[ia]:
                    wins += 0.5
    return wins, total, (wins / total if total else np.nan)


def profile_models(df: pd.DataFrame, models: list[str], prob_models: set[str], split: str) -> pd.DataFrame:
    y = df["gold_3class_idx"].to_numpy()
    # Annotate df with minimal columns required by same_turn_breakdown/mixed_turn_breakdown
    df_tmp = pd.DataFrame({
        "turn_key": df["turn_key"].to_numpy(),
        "clarity_label": df["gold_3class"].to_numpy(),
        "strict_same": df["strict_same"].to_numpy(),
        "strict_mixed": df["strict_mixed"].to_numpy(),
        "strict_mixed_two": df["strict_mixed_two"].to_numpy(),
    }, index=df.index)

    slices = {
        "true_singleq": df["true_single_question"].to_numpy(),
        "repeat_subq": df["repeated_subquestion"].to_numpy(),
        "strict_same": df["strict_same"].to_numpy(),
        "strict_mixed": df["strict_mixed"].to_numpy(),
        "strict_mixed_two": df["strict_mixed_two"].to_numpy(),
    }

    rows = []
    for m in models:
        p = df[f"pred__{m}"].to_numpy(dtype=int)
        corr = (p == y)
        prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
        cm = confusion_matrix(y, p, labels=[0, 1, 2])
        sb = same_turn_breakdown(df_tmp, p)
        mb = mixed_turn_breakdown(df_tmp, p, "strict_mixed")
        mb2 = mixed_turn_breakdown(df_tmp, p, "strict_mixed_two")
        rk_w, rk_n, rk_acc = two_q_ranking_acc(df, m) if m in prob_models else (np.nan, 0, np.nan)

        row = {
            "split": split,
            "model": m,
            "family": MODEL_FAMILY_MAP.get(m, "Other"),
            "n_rows": len(df),
            "macro_f1": round(float(f1.mean()), 4),
            "accuracy": round(float(corr.mean()), 4),
            "correct_rows": int(corr.sum()),
            "f1_cr": round(float(f1[0]), 4), "f1_amb": round(float(f1[1]), 4), "f1_cnr": round(float(f1[2]), 4),
            "prec_cr": round(float(prec[0]), 4), "prec_amb": round(float(prec[1]), 4), "prec_cnr": round(float(prec[2]), 4),
            "rec_cr": round(float(rec[0]), 4), "rec_amb": round(float(rec[1]), 4), "rec_cnr": round(float(rec[2]), 4),
            "pred_pct_cr": round(float((p == 0).mean()), 4),
            "pred_pct_amb": round(float((p == 1).mean()), 4),
            "pred_pct_cnr": round(float((p == 2).mean()), 4),
            "cm_00": int(cm[0, 0]), "cm_01": int(cm[0, 1]), "cm_02": int(cm[0, 2]),
            "cm_10": int(cm[1, 0]), "cm_11": int(cm[1, 1]), "cm_12": int(cm[1, 2]),
            "cm_20": int(cm[2, 0]), "cm_21": int(cm[2, 1]), "cm_22": int(cm[2, 2]),
            "same_n": sb["n"], "same_exact": sb["same_exact"],
            "same_const_wrong": sb["same_const_wrong"], "same_false_div": sb["same_false_div"],
            "mixed_n": mb["n"], "mixed_exact": mb["exact"],
            "mixed_failed_const": mb["failed_constant"], "mixed_failed_div": mb["failed_diverged"],
            "mixed_collapse_rate_on_fail": round(mb["failed_constant"] / max(mb["n"] - mb["exact"], 1), 4),
            "mixed2_n": mb2["n"], "mixed2_exact": mb2["exact"],
            "mixed2_failed_const": mb2["failed_constant"],
            "rank2q_wins": round(rk_w, 1) if pd.notna(rk_w) else np.nan,
            "rank2q_n": int(rk_n),
            "rank2q_acc": round(rk_acc, 4) if pd.notna(rk_acc) else np.nan,
        }
        for sname, mask in slices.items():
            if mask.sum() > 0:
                row[f"{sname}_f1"] = round(macro_f1_idx(y[mask], p[mask]), 4)
                row[f"{sname}_acc"] = round(float(corr[mask].mean()), 4)
            else:
                row[f"{sname}_f1"] = np.nan
                row[f"{sname}_acc"] = np.nan

        # 9-class evasion recall
        ev_col = "gold_9class" if split == "train_oof" else "evasion_majority_dev"
        for ev in EVASION_LABELS:
            em = (df[ev_col].to_numpy() == ev)
            key = "ev_rec_" + ev.lower().replace("/", "_").replace(" ", "_")
            row[key] = round(float(corr[em].mean()), 4) if em.sum() > 0 else np.nan

        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_table(df: pd.DataFrame, models: list[str], split: str) -> pd.DataFrame:
    n = len(df)
    y = df["gold_3class_idx"].to_numpy()
    rows = []
    for i, a in enumerate(models):
        pa = df[f"pred__{a}"].to_numpy(dtype=int)
        ca = (pa == y)
        ea = ~ca
        for j, b in enumerate(models):
            if i == j:
                continue
            pb = df[f"pred__{b}"].to_numpy(dtype=int)
            cb = (pb == y)
            eb = ~cb
            n11 = int((ca & cb).sum())
            n10 = int((ca & eb).sum())  # A right, B wrong (damage if B overwrites A)
            n01 = int((ea & cb).sum())  # A wrong, B right (rescue of A by B)
            n00 = int((ea & eb).sum())
            assert n11 + n10 + n01 + n00 == n
            disagree = float((pa != pb).mean())
            union_err = n10 + n01 + n00
            err_jacc = n00 / union_err if union_err > 0 else 0.0
            df_rate = n00 / n
            denom_q = n11 * n00 + n10 * n01
            yule_q = (n11 * n00 - n10 * n01) / denom_q if denom_q > 0 else np.nan
            cond_rescue = n01 / (n01 + n00) if (n01 + n00) > 0 else np.nan
            cond_reg = n10 / (n11 + n10) if (n11 + n10) > 0 else np.nan
            net_gain = (n01 - n10) / n
            pair_oracle_acc = (n11 + n10 + n01) / n
            rows.append({
                "split": split,
                "model_a": a,
                "model_b": b,
                "n": n,
                "both_correct": n11,
                "a_corr_b_wrong": n10,
                "a_wrong_b_corr": n01,
                "both_wrong": n00,
                "disagreement_rate": round(disagree, 4),
                "error_jaccard": round(err_jacc, 4),
                "double_fault_rate": round(df_rate, 4),
                "yule_q": round(yule_q, 4) if pd.notna(yule_q) else np.nan,
                "cond_rescue_rate": round(cond_rescue, 4) if pd.notna(cond_rescue) else np.nan,
                "cond_regression_rate": round(cond_reg, 4) if pd.notna(cond_reg) else np.nan,
                "net_gain": round(net_gain, 4),
                "pair_oracle_acc": round(pair_oracle_acc, 4),
                "pair_oracle_gain_over_a": round(n01 / n, 4),
            })
    return pd.DataFrame(rows)


def family_complementarity(df: pd.DataFrame, fam_groups: dict[str, list[str]], split: str) -> pd.DataFrame:
    """Family-level union-correct coverage & pairwise family rescue (prevents variant-count bias)."""
    n = len(df)
    y = df["gold_3class_idx"].to_numpy()
    fam_corr = {}
    fam_best_acc = {}
    for fname, members in fam_groups.items():
        avail = [m for m in members if f"pred__{m}" in df.columns]
        if not avail:
            continue
        c_mat = np.column_stack([df[f"pred__{m}"].to_numpy(dtype=int) == y for m in avail])
        fam_corr[fname] = c_mat.any(axis=1)
        fam_best_acc[fname] = (float(c_mat.mean(axis=0).max()), float(c_mat.mean(axis=0).mean()), len(avail))

    rows = []
    fnames = list(fam_corr.keys())
    for fa in fnames:
        ca = fam_corr[fa]
        other_corr = np.zeros(n, dtype=bool)
        for fb in fnames:
            if fb != fa:
                other_corr |= fam_corr[fb]
        unique_only = int((ca & ~other_corr).sum())
        rows.append({
            "split": split,
            "family": fa,
            "n_members": fam_best_acc[fa][2],
            "mean_member_acc": round(fam_best_acc[fa][1], 4),
            "best_member_acc": round(fam_best_acc[fa][0], 4),
            "family_oracle_acc": round(float(ca.mean()), 4),
            "family_oracle_correct": int(ca.sum()),
            "unique_rescues_vs_all_other_families": unique_only,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    tr_df = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet")
    dv_df = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    meta = json.loads((LOCAL_CACHE_DIR / "aligned_metadata.json").read_text(encoding="utf-8"))

    # D1 Profiles
    tr_prof = profile_models(tr_df, meta["oof_pred_models"], set(meta["oof_prob_models"]), "train_oof")
    dv_prof = profile_models(dv_df, meta["dev_pred_models"], set(meta["dev_prob_models"]), "dev")
    tr_prof.to_csv(OUT_DIR / "model_profiles_train.csv", index=False)
    dv_prof.to_csv(OUT_DIR / "model_profiles_dev.csv", index=False)

    # D2 Pairwise Complementarity (clean representative sets so CSV stays compact & informative)
    tr_pair_models = [
        "tfidf_basic", "eda_roberta_ce3", *BASE9_MODELS,
        "trad3_nll_depth2", "ensemble_raw", "global_all7_nll",
        "struct_routed_3route", "global_all7_softshrink_classmult",
        "ens_textbge_gate_ranker", "ens_semneural_gate_fullranker",
    ]
    dv_pair_models = [
        "tfidf_basic", *BASE9_MODELS,
        "ensemble_raw", "global_all7_nll", "struct_routed_3route",
        "global_all7_softshrink_classmult", "ens_textbge_gate_ranker",
        "clac_encoder_ens", "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2",
        "ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b",
    ]
    pw_tr = pairwise_table(tr_df, tr_pair_models, "train_oof")
    pw_dv = pairwise_table(dv_df, dv_pair_models, "dev")
    pw_all = pd.concat([pw_tr, pw_dv], ignore_index=True)
    pw_all.to_csv(OUT_DIR / "pairwise_complementarity.csv", index=False)

    # D3 Family Complementarity
    tr_fams = {
        "Trad_Linear": ["l3a_lr3", "l3b_lr9to3"],
        "Trad_Tree": ["l2_lgbm"],
        "RoBERTa_CE": ["roberta_ce3", "roberta_ce9to3"],
        "RoBERTa_Pair": ["roberta_ce9to3_pair"],
        "RoBERTa_Evidence": ["roberta_ev_ce9to3_pair"],
        "DeBERTa_CE": ["deberta_ce3"],
        "DeBERTa_Pair": ["deberta_ce9to3_pair"],
    }
    dv_fams = {
        **tr_fams,
        "CLaC_Encoder": ["clac_encoder_ens"],
        "External_LLMs": ["ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"],
    }
    fc_tr = family_complementarity(tr_df, tr_fams, "train_oof")
    fc_dv = family_complementarity(dv_df, dv_fams, "dev")
    fc_all = pd.concat([fc_tr, fc_dv], ignore_index=True)
    fc_all.to_csv(OUT_DIR / "family_complementarity.csv", index=False)

    print("=== TOP TRAIN OOF PROFILES ===")
    cols = ["model", "macro_f1", "accuracy", "strict_mixed_f1", "mixed_exact", "same_false_div", "rank2q_acc"]
    print(tr_prof.sort_values("macro_f1", ascending=False)[cols].head(14).to_string(index=False))
    print("\n=== FAMILY COMPLEMENTARITY (TRAIN OOF) ===")
    print(fc_tr.to_string(index=False))
    print("\n=== FAMILY COMPLEMENTARITY (DEV) ===")
    print(fc_dv.to_string(index=False))


if __name__ == "__main__":
    main()
