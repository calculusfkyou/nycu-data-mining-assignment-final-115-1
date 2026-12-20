"""Phase K: Annotation Disagreement & Irreducible Error Analysis (Dev 308 raw & n=296 cleaned std)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    OUT_DIR,
    ensure_dirs,
    macro_f1_idx,
    parse_annotator_clarity,
)


def main() -> None:
    ensure_dirs()
    dv = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    std_m = dv["is_std_9class"].to_numpy(bool)
    n_excluded = int((~std_m).sum())
    dv_std = dv.loc[std_m].copy()

    # Exact annotator 3-class indices
    lbl_map = {lbl: i for i, lbl in enumerate(LABELS)}
    from common_em import EVASION_TO_CLARITY
    a_idx = {}
    for k in [1, 2, 3]:
        a_idx[k] = dv_std[f"annotator{k}_raw"].map(EVASION_TO_CLARITY).map(lbl_map).to_numpy(int)
    y_std = dv_std["gold_3class_idx"].to_numpy(int)

    # Human agreement slices (n=296 standard mappable)
    cons_3 = dv_std["clarity_consensus_type"].to_numpy()
    raw9_u = dv_std["n_unique_raw9"].to_numpy(int)
    slices = {
        "all_dev_308": np.ones(len(dv), dtype=bool),
        "std_all_296": std_m,
        "std_evasion9_unanimous": std_m & (dv["n_unique_raw9"].to_numpy(int) == 1),
        "std_evasion9_disagree_clarity_unanimous": std_m & (dv["n_unique_raw9"].to_numpy(int) > 1) & (dv["clarity_consensus_type"].to_numpy() == "unanimous_3"),
        "std_clarity3_unanimous": std_m & (dv["clarity_consensus_type"].to_numpy() == "unanimous_3"),
        "std_clarity3_majority_2v1": std_m & (dv["clarity_consensus_type"].to_numpy() == "majority_2v1"),
        "std_clarity3_split_1v1v1": std_m & (dv["clarity_consensus_type"].to_numpy() == "split_1v1v1"),
        "std_clarity3_any_disagree": std_m & (dv["clarity_consensus_type"].to_numpy() != "unanimous_3"),
        "non_standard_excluded_12": ~std_m,
    }

    models = [
        "l3b_lr9to3", "roberta_ce3", "roberta_ce9to3_pair", "deberta_ce9to3_pair",
        "ensemble_raw", "struct_routed_3route", "clac_encoder_ens",
        "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2",
    ]
    rows = []
    for sname, mask in slices.items():
        n_s = int(mask.sum())
        if n_s == 0:
            continue
        rec = {
            "slice": sname,
            "n": n_s,
            "pct_of_308": round(n_s / len(dv), 4),
            "b9_unanimous_wrong_rate": round(float(dv.loc[mask, "b9_unanimous_wrong"].mean()), 4),
            "all_systems_wrong_rate": round(float(dv.loc[mask, "all_internal_and_llm_wrong"].mean()), 4),
            "internal_allwrong_llm_right_rate": round(float(dv.loc[mask, "internal_all_wrong_llm_right"].mean()), 4),
            "ens_raw_mean_entropy": round(float(dv.loc[mask, "ent__ensemble_raw"].mean()), 4),
            "b9_mean_disagreement": round(float(dv.loc[mask, "b9_disagreement_rate"].mean()), 4),
        }
        c_ens = dv.loc[mask, "corr__ensemble_raw"].to_numpy(bool)
        c_cse = dv.loc[mask, "corr__cse_uoi_s2"].to_numpy(bool)
        c_clac = dv.loc[mask, "corr__clac_prompt_ens"].to_numpy(bool)
        rec["cse_s2_rescue_rate_vs_ens"] = round(float((~c_ens & c_cse).mean()), 4)
        rec["cse_s2_harm_rate_vs_ens"] = round(float((c_ens & ~c_cse).mean()), 4)
        rec["cse_s2_net_rate_vs_ens"] = round(float(((~c_ens & c_cse).sum() - (c_ens & ~c_cse).sum()) / n_s), 4)
        rec["clac_prompt_rescue_rate_vs_ens"] = round(float((~c_ens & c_clac).mean()), 4)
        rec["clac_prompt_harm_rate_vs_ens"] = round(float((c_ens & ~c_clac).mean()), 4)
        for m in models:
            rec[f"err__{m}"] = round(float((~dv.loc[mask, f"corr__{m}"].to_numpy(bool)).mean()), 4)
        rows.append(rec)

    ann_df = pd.DataFrame(rows)
    ann_df.to_csv(OUT_DIR / "annotation_analysis.csv", index=False)

    # Model agreement with each annotator (n=296 standard rows)
    agr_rows = []
    for m in models:
        pm = dv_std[f"pred__{m}"].to_numpy(int)
        agr_rows.append({
            "model": m,
            "acc_vs_gold": round(float((pm == y_std).mean()), 4),
            "agree_annotator1_lenient": round(float((pm == a_idx[1]).mean()), 4),
            "agree_annotator2_strict": round(float((pm == a_idx[2]).mean()), 4),
            "agree_annotator3_mid": round(float((pm == a_idx[3]).mean()), 4),
            "pred_clear_reply_pct": round(float((pm == 0).mean()), 4),
            "pred_ambivalent_pct": round(float((pm == 1).mean()), 4),
            "pred_non_reply_pct": round(float((pm == 2).mean()), 4),
        })
    agr_df = pd.DataFrame(agr_rows)
    agr_df.to_csv(OUT_DIR / "annotation_model_agreement.csv", index=False)

    # Correlations between human ambiguity (n_unique_std3) and model uncertainty
    hum_amb = (dv_std["n_unique_std3"].to_numpy(float) > 1).astype(float)
    hum_amb9 = dv_std["n_unique_raw9"].to_numpy(float)
    corr_summary = {
        "excluded_non_standard_rows": n_excluded,
        "std_rows": int(std_m.sum()),
        "spearman_clarity_disagree_vs_ens_entropy": round(float(spearmanr(hum_amb, dv_std["ent__ensemble_raw"]).statistic), 4),
        "spearman_clarity_disagree_vs_b9_disagree": round(float(spearmanr(hum_amb, dv_std["b9_disagreement_rate"]).statistic), 4),
        "spearman_evasion9_nunique_vs_ens_entropy": round(float(spearmanr(hum_amb9, dv_std["ent__ensemble_raw"]).statistic), 4),
        "spearman_evasion9_nunique_vs_b9_disagree": round(float(spearmanr(hum_amb9, dv_std["b9_disagreement_rate"]).statistic), 4),
        "all_systems_wrong_total_308": int(dv["all_internal_and_llm_wrong"].sum()),
        "all_systems_wrong_in_std296": int(dv_std["all_internal_and_llm_wrong"].sum()),
        "all_systems_wrong_human_disagree_in_std": int((dv_std["all_internal_and_llm_wrong"].to_numpy(bool) & (hum_amb > 0)).sum()),
        "all_systems_wrong_human_unanimous_in_std": int((dv_std["all_internal_and_llm_wrong"].to_numpy(bool) & (hum_amb == 0)).sum()),
        "annotator_clear_reply_pct": {
            f"a{k}": round(float((a_idx[k] == 0).mean()), 4) for k in [1, 2, 3]
        },
        "gold_clear_reply_pct_std296": round(float((y_std == 0).mean()), 4),
    }
    (OUT_DIR / "annotation_summary.json").write_text(json.dumps(corr_summary, indent=2), encoding="utf-8")

    print("=== K: ANNOTATION CONSENSUS SLICES ===")
    print(ann_df[["slice", "n", "err__ensemble_raw", "err__cse_uoi_s2", "err__clac_prompt_ens", "b9_unanimous_wrong_rate", "all_systems_wrong_rate", "cse_s2_net_rate_vs_ens"]].to_string(index=False))
    print("\n=== K: MODEL AGREEMENT WITH EACH ANNOTATOR (n=296) ===")
    print(agr_df.to_string(index=False))
    print("\n=== K: SUMMARY ===")
    print(corr_summary)


if __name__ == "__main__":
    main()
