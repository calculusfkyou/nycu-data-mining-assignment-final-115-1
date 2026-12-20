"""Phase G: External LLM Forensics (Dev 308):
G1. Internal x External 2x2 Rescue/Harm/BlindSpot Matrices
G2. LLM Unique Capability (All 9 internal base wrong, External LLM right)
G3. LLM Failure Mining (Internal right, External LLM wrong — behavioral patterns only)
G4. Cross-LLM Complementarity, Stage 1 -> Stage 2 transitions, 5-LLM vote & ML arbitration
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    OUT_DIR,
    ensure_dirs,
    exact_mcnemar,
    holm_bonferroni,
    url_bootstrap_macro_f1_diff,
    url_bootstrap_rate_diff,
)


def main() -> None:
    ensure_dirs()
    dv = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    qt_dv = pd.read_parquet(LOCAL_CACHE_DIR / "qtype_15_dev.parquet")
    ft_dv = pd.read_parquet(LOCAL_CACHE_DIR / "failure_indicators_dev.parquet")
    meta = json.loads((LOCAL_CACHE_DIR / "aligned_metadata.json").read_text(encoding="utf-8"))

    y = dv["gold_3class_idx"].to_numpy()
    urls = dv["url_key"].to_numpy()
    n = len(dv)

    # G1: Internal x External 2x2 Matrix
    internals = [
        "l3b_lr9to3", "roberta_ce3", "roberta_ce9to3_pair", "deberta_ce9to3_pair",
        "ensemble_raw", "struct_routed_3route", "global_all7_softshrink_classmult",
    ]
    externals = ["cse_uoi_s1", "cse_uoi_s2", "clac_prompt_ens", "clac_encoder_ens"]

    g1_rows = []
    raw_ps = []
    for im in internals:
        pi = dv[f"pred__{im}"].to_numpy(dtype=int)
        ci = (pi == y)
        for em in externals:
            pe = dv[f"pred__{em}"].to_numpy(dtype=int)
            ce = (pe == y)
            both_c = int((ci & ce).sum())
            resc = int((~ci & ce).sum())
            harm = int((ci & ~ce).sum())
            both_w = int((~ci & ~ce).sum())
            assert both_c + resc + harm + both_w == n
            _, _, pmc = exact_mcnemar(ce, ci)
            f1_d, f1_lo, f1_hi = url_bootstrap_macro_f1_diff(urls, y, pe, pi, n_boot=5000, seed=42)
            raw_ps.append(pmc)
            g1_rows.append({
                "internal": im,
                "external": em,
                "n": n,
                "both_correct": both_c,
                "potential_llm_rescue": resc,
                "potential_llm_harm": harm,
                "shared_blind_spot": both_w,
                "rescue_pct": round(resc / n, 4),
                "harm_pct": round(harm / n, 4),
                "net_rows": resc - harm,
                "f1_diff_ext_minus_int": round(f1_d, 4),
                "f1_diff_url_ci95_lo": round(f1_lo, 4),
                "f1_diff_url_ci95_hi": round(f1_hi, 4),
                "mcnemar_p": round(pmc, 8),
                # Breakdown of net rescues on strict_mixed vs singleq
                "rescue_strict_mixed": int((~ci & ce & dv["strict_mixed"].to_numpy(bool)).sum()),
                "harm_strict_mixed": int((ci & ~ce & dv["strict_mixed"].to_numpy(bool)).sum()),
                "rescue_singleq": int((~ci & ce & dv["true_single_question"].to_numpy(bool)).sum()),
                "harm_singleq": int((ci & ~ce & dv["true_single_question"].to_numpy(bool)).sum()),
            })

    # Add Internal Base-9 Oracle row
    b9_ok = (dv["b9_n_correct"].to_numpy() > 0)
    for em in externals:
        pe = dv[f"pred__{em}"].to_numpy(dtype=int)
        ce = (pe == y)
        both_c = int((b9_ok & ce).sum())
        resc = int((~b9_ok & ce).sum())
        harm = int((b9_ok & ~ce).sum())
        both_w = int((~b9_ok & ~ce).sum())
        _, _, pmc = exact_mcnemar(ce, b9_ok)
        raw_ps.append(pmc)
        g1_rows.append({
            "internal": "internal_base9_oracle",
            "external": em,
            "n": n,
            "both_correct": both_c,
            "potential_llm_rescue": resc,
            "potential_llm_harm": harm,
            "shared_blind_spot": both_w,
            "rescue_pct": round(resc / n, 4),
            "harm_pct": round(harm / n, 4),
            "net_rows": resc - harm,
            "f1_diff_ext_minus_int": np.nan,
            "f1_diff_url_ci95_lo": np.nan,
            "f1_diff_url_ci95_hi": np.nan,
            "mcnemar_p": round(pmc, 8),
            "rescue_strict_mixed": int((~b9_ok & ce & dv["strict_mixed"].to_numpy(bool)).sum()),
            "harm_strict_mixed": int((b9_ok & ~ce & dv["strict_mixed"].to_numpy(bool)).sum()),
            "rescue_singleq": int((~b9_ok & ce & dv["true_single_question"].to_numpy(bool)).sum()),
            "harm_singleq": int((b9_ok & ~ce & dv["true_single_question"].to_numpy(bool)).sum()),
        })

    g1_df = pd.DataFrame(g1_rows)
    g1_df["mcnemar_p_holm"] = [round(x, 8) for x in holm_bonferroni(raw_ps)]
    g1_df.to_csv(OUT_DIR / "external_llm_rescue.csv", index=False)

    # G2 & G3: Deep behavioral slices saved to JSON for exact reporting
    cse2_ok = dv["corr__cse_uoi_s2"].to_numpy(bool)
    clac_ok = dv["corr__clac_prompt_ens"].to_numpy(bool)
    ens_ok = dv["corr__ensemble_raw"].to_numpy(bool)
    b9_allw = dv["b9_unanimous_wrong"].to_numpy(bool)

    uniq_llm = b9_allw & (cse2_ok | clac_ok)
    uniq_cse2 = b9_allw & cse2_ok
    uniq_clac = b9_allw & clac_ok
    harm_cse2 = ens_ok & ~cse2_ok
    harm_clac = ens_ok & ~clac_ok
    harm_both_llm = ens_ok & ~cse2_ok & ~clac_ok

    def _slice_profile(mask: np.ndarray) -> dict:
        k = int(mask.sum())
        if k == 0:
            return {"n": 0}
        return {
            "n": k,
            "by_gold_3class": dv.loc[mask, "gold_3class"].value_counts().to_dict(),
            "by_evasion_maj_dev": dv.loc[mask, "evasion_majority_dev"].value_counts().head(6).to_dict(),
            "by_qtype_6": qt_dv.loc[mask, "qt_6__primary"].value_counts().to_dict(),
            "by_structure": {
                "true_singleq": int(dv.loc[mask, "true_single_question"].sum()),
                "strict_same": int(dv.loc[mask, "strict_same"].sum()),
                "strict_mixed": int(dv.loc[mask, "strict_mixed"].sum()),
            },
            "pred_cse_s2": pd.Series([LABELS[i] for i in dv.loc[mask, "pred__cse_uoi_s2"]]).value_counts().to_dict(),
            "pred_clac_prompt": pd.Series([LABELS[i] for i in dv.loc[mask, "pred__clac_prompt_ens"]]).value_counts().to_dict(),
            "pred_ens_raw": pd.Series([LABELS[i] for i in dv.loc[mask, "pred__ensemble_raw"]]).value_counts().to_dict(),
            "human_disagree_std_pct": round(
                float((dv.loc[mask & dv["is_std_9class"].to_numpy(bool), "clarity_consensus_type"] != "unanimous_3").mean()), 4
            ) if (mask & dv["is_std_9class"].to_numpy(bool)).sum() else None,
            "top_failure_indicators": {
                c: int(ft_dv.loc[mask, c].sum()) for c in ft_dv.columns if int(ft_dv.loc[mask, c].sum()) >= max(2, k // 4)
            },
        }

    # Class prediction prior comparison (checking whether LLM gains are just prior alignment!)
    gold_dist = dv["gold_3class"].value_counts(normalize=True).round(4).to_dict()
    priors = {"gold_dev": gold_dist}
    for m in ["l3b_lr9to3", "roberta_ce3", "ensemble_raw", "struct_routed_3route", "cse_uoi_s1", "cse_uoi_s2", "clac_prompt_ens", "clac_encoder_ens"]:
        ps = pd.Series([LABELS[i] for i in dv[f"pred__{m}"]]).value_counts(normalize=True).round(4).to_dict()
        priors[m] = ps

    # G4: Cross-LLM Complementarity & 5-LLM Arbitration
    llm5 = ["ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"]
    llm5_mat = np.column_stack([dv[f"pred__{m}"].to_numpy(dtype=int) for m in llm5])
    llm5_corr = (llm5_mat == y[:, None])
    llm5_unanim = np.array([len(set(row)) == 1 for row in llm5_mat], dtype=bool)
    llm5_disagree = ~llm5_unanim

    # Two-LLM ensemble agreement (CSE-UOI S2 vs CLaC Prompt)
    p_cse2 = dv["pred__cse_uoi_s2"].to_numpy(dtype=int)
    p_clac = dv["pred__clac_prompt_ens"].to_numpy(dtype=int)
    p_ens = dv["pred__ensemble_raw"].to_numpy(dtype=int)
    p_sr3 = dv["pred__struct_routed_3route"].to_numpy(dtype=int)
    two_agree = (p_cse2 == p_clac)

    # Stage 1 -> Stage 2 exact transition & DCG audit
    p_cse1 = dv["pred__cse_uoi_s1"].to_numpy(dtype=int)
    dcg_trig = dv["aux_cse_s2_dcg_triggered"].to_numpy(int) > 0
    s1_to_s2_changed = (p_cse1 != p_cse2)
    s1_to_s2 = {
        "changed_total": int(s1_to_s2_changed.sum()),
        "fixed": int((s1_to_s2_changed & (p_cse1 != y) & (p_cse2 == y)).sum()),
        "broken": int((s1_to_s2_changed & (p_cse1 == y) & (p_cse2 != y)).sum()),
        "wrong_to_wrong": int((s1_to_s2_changed & (p_cse1 != y) & (p_cse2 != y)).sum()),
        "dcg_triggered_rows": int(dcg_trig.sum()),
        "dcg_changed_label_rows": int((dcg_trig & s1_to_s2_changed).sum()),
        "dcg_fixed": int((dcg_trig & s1_to_s2_changed & (p_cse1 != y) & (p_cse2 == y)).sum()),
        "dcg_broken": int((dcg_trig & s1_to_s2_changed & (p_cse1 == y) & (p_cse2 != y)).sum()),
    }

    # Arbitration analysis when 2 LLM ensembles disagree
    arb_2 = {
        "n_agree": int(two_agree.sum()),
        "agree_acc_cse2": round(float((p_cse2[two_agree] == y[two_agree]).mean()), 4),
        "n_disagree": int((~two_agree).sum()),
        "disagree_cse2_acc": round(float((p_cse2[~two_agree] == y[~two_agree]).mean()), 4),
        "disagree_clac_acc": round(float((p_clac[~two_agree] == y[~two_agree]).mean()), 4),
        "disagree_ens_raw_acc": round(float((p_ens[~two_agree] == y[~two_agree]).mean()), 4),
        "disagree_sr3_acc": round(float((p_sr3[~two_agree] == y[~two_agree]).mean()), 4),
        "disagree_ens_agrees_with_cse2_acc": None,
        "disagree_ens_agrees_with_clac_acc": None,
    }
    ec_m = (~two_agree) & (p_ens == p_cse2)
    el_m = (~two_agree) & (p_ens == p_clac)
    if ec_m.sum():
        arb_2["disagree_ens_agrees_with_cse2_n"] = int(ec_m.sum())
        arb_2["disagree_ens_agrees_with_cse2_acc"] = round(float((p_cse2[ec_m] == y[ec_m]).mean()), 4)
    if el_m.sum():
        arb_2["disagree_ens_agrees_with_clac_n"] = int(el_m.sum())
        arb_2["disagree_ens_agrees_with_clac_acc"] = round(float((p_clac[el_m] == y[el_m]).mean()), 4)

    # Individual 5-LLM unique rescues & agreement
    cross_rows = []
    for i, nm in enumerate(llm5):
        ci = llm5_corr[:, i]
        others = np.delete(llm5_corr, i, axis=1).any(axis=1)
        cross_rows.append({
            "model": nm,
            "solo_correct": int(ci.sum()),
            "solo_acc": round(float(ci.mean()), 4),
            "unique_rescues_vs_other_4_llms": int((ci & ~others).sum()),
            "disagree_with_cse2_n": int((llm5_mat[:, i] != p_cse2).sum()),
            "rescues_when_ens_raw_wrong": int((ci & ~ens_ok).sum()),
            "harms_when_ens_raw_right": int((~ci & ens_ok).sum()),
        })
    pd.DataFrame(cross_rows).to_csv(OUT_DIR / "cross_llm_complementarity.csv", index=False)

    forensics_json = {
        "g2_all9_internal_wrong_llm_right": _slice_profile(uniq_llm),
        "g2_all9_wrong_cse_s2_right": _slice_profile(uniq_cse2),
        "g2_all9_wrong_clac_prompt_right": _slice_profile(uniq_clac),
        "g3_ens_raw_right_cse_s2_wrong": _slice_profile(harm_cse2),
        "g3_ens_raw_right_clac_prompt_wrong": _slice_profile(harm_clac),
        "g3_ens_raw_right_both_llm_wrong": _slice_profile(harm_both_llm),
        "class_priors": priors,
        "stage1_to_stage2_audit": s1_to_s2,
        "llm5_unanimous_n": int(llm5_unanim.sum()),
        "llm5_unanimous_acc": round(float(llm5_corr[llm5_unanim, 0].mean()), 4) if llm5_unanim.sum() else None,
        "llm5_disagree_n": int(llm5_disagree.sum()),
        "llm5_disagree_ens_raw_acc": round(float((p_ens[llm5_disagree] == y[llm5_disagree]).mean()), 4) if llm5_disagree.sum() else None,
        "llm2_arbitration": arb_2,
    }
    (OUT_DIR / "external_llm_forensics_summary.json").write_text(json.dumps(forensics_json, indent=2), encoding="utf-8")

    print("=== G1: ENSEMBLE_RAW & STRUCT_ROUTED_3ROUTE VS EXTERNAL ===")
    print(g1_df[g1_df["internal"].isin(["l3b_lr9to3", "roberta_ce3", "ensemble_raw", "struct_routed_3route", "internal_base9_oracle"])][
        ["internal", "external", "both_correct", "potential_llm_rescue", "potential_llm_harm", "shared_blind_spot", "net_rows", "f1_diff_ext_minus_int", "mcnemar_p_holm"]
    ].to_string(index=False))
    print("\n=== G4: 5-LLM MEMBER COMPLEMENTARITY ===")
    print(pd.DataFrame(cross_rows).to_string(index=False))
    print("\n=== G4: STAGE 1 -> 2 & 2-LLM ARBITRATION ===")
    print("Stage1->2:", s1_to_s2)
    print("LLM2 Arb:", arb_2)
    print("5-LLM Unanimous:", forensics_json["llm5_unanimous_n"], "acc=", forensics_json["llm5_unanimous_acc"])


if __name__ == "__main__":
    main()
