"""Phase I: Confidence Calibration, Error Predictability & LLM Rescue Predictability (Strictly Inference-Time Inputs)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    OUT_DIR,
    SUBQ_OUT_DIR,
    compute_net_utility_metrics,
    ensure_dirs,
)


def compute_ece(maxp: np.ndarray, corr: np.ndarray, n_bins: int = 10, strategy: str = "uniform") -> tuple[float, list[dict]]:
    n = len(maxp)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        edges = np.quantile(maxp, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] = 0.0
        edges[-1] = 1.0
    ece = 0.0
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            m = (maxp >= lo) & (maxp < hi)
        else:
            m = (maxp >= lo) & (maxp <= hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        conf = float(maxp[m].mean())
        acc = float(corr[m].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins.append({"bin": f"[{lo:.2f},{hi:.2f}]", "n": cnt, "conf": round(conf, 4), "acc": round(acc, 4), "err": round(1 - acc, 4)})
    return float(ece), bins


def compute_aurc(conf: np.ndarray, err: np.ndarray) -> float:
    """Area Under the Risk-Coverage Curve (lower is better)."""
    order = np.argsort(-conf)
    e_sorted = err[order].astype(np.float64)
    cum_err = np.cumsum(e_sorted)
    coverages = np.arange(1, len(e_sorted) + 1, dtype=np.float64)
    risks = cum_err / coverages
    return float(np.mean(risks))


def eval_error_signal(score: np.ndarray, err: np.ndarray, name: str, split: str, target: str) -> dict:
    valid = np.isfinite(score)
    s = score[valid]
    e = err[valid].astype(int)
    n = len(e)
    base_rate = float(e.mean())
    if len(set(e)) < 2 or len(set(s)) < 2:
        return {"split": split, "target": target, "signal": name, "n": n, "auroc": np.nan, "auprc": np.nan}
    auroc = float(roc_auc_score(e, s))
    auprc = float(average_precision_score(e, s))
    order = np.argsort(-s)
    e_ord = e[order]
    rec = {
        "split": split,
        "target": target,
        "signal": name,
        "n": n,
        "base_rate": round(base_rate, 4),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
    }
    for pct in [10, 20, 30]:
        k = max(1, int(round(n * pct / 100.0)))
        prec = float(e_ord[:k].mean())
        cap = float(e_ord[:k].sum() / max(e.sum(), 1))
        rec[f"top{pct}_precision"] = round(prec, 4)
        rec[f"top{pct}_capture"] = round(cap, 4)
        rec[f"top{pct}_lift"] = round(prec / max(base_rate, 1e-9), 4)
    return rec


def eval_rescue_signal(
    score: np.ndarray,
    outcome: np.ndarray,
    name: str,
    llm_name: str,
    anchor: str,
    eval_subset: str = "dev_all_308",
    n_trials: int = 1000,
    seed: int = 2026,
) -> dict:
    """outcome: +1 = rescue (int wrong, LLM right), 0 = neutral, -1 = regression (int right, LLM wrong).
    Evaluates Expected Net Utility U(x) = P(rescue|x) - P(harm|x) with 1,000-trial random tie-breaking.
    """
    metrics = compute_net_utility_metrics(score, outcome, n_trials=n_trials, seed=seed, pcts=(10, 25, 50))
    return {
        "eval_subset": eval_subset,
        "anchor": anchor,
        "llm": llm_name,
        "signal": name,
        **metrics,
    }


def build_inference_signals(df: pd.DataFrame, sem_df: pd.DataFrame, qt_df: pd.DataFrame, anchor: str) -> dict[str, np.ndarray]:
    """Strictly inference-time signals (ZERO gold or gold-derived features!)."""
    maxp = df[f"maxp__{anchor}"].to_numpy(float)
    ent = df[f"ent__{anchor}"].to_numpy(float)
    margin = df[f"margin__{anchor}"].to_numpy(float)
    # Gate uncertainty = 1 - 2*|p_gate - 0.5| (0 for SingleQ/Repeat)
    pg = df["aux_pg_tb"].to_numpy(float)
    gate_unc = np.where(np.isfinite(pg), 1.0 - 2.0 * np.abs(pg - 0.5), 0.0)
    # Ranker spread within turn (std of aux_rk_tb across turn)
    rk_series = pd.Series(df["aux_rk_tb"].to_numpy(float), index=df.index)
    rk_spread = rk_series.groupby(df["turn_id"]).transform(lambda s: s.max() - s.min() if len(s) > 1 else 0.0).to_numpy()
    # Hard question types
    hard_qt = (
        qt_df["qt__Why/Reason"].to_numpy(bool)
        | qt_df["qt__How/Method"].to_numpy(bool)
        | qt_df["qt__When/Time"].to_numpy(bool)
        | qt_df["qt__How_Many/Numerical"].to_numpy(bool)
    ).astype(float)
    a_words = df["interview_answer"].astype(str).map(lambda s: len(s.split())).to_numpy(float)
    long_flag = (a_words > 300).astype(float)
    return {
        "inv_max_prob": 1.0 - maxp,
        "entropy": ent,
        "inv_margin": 1.0 - margin,
        "b9_disagreement_rate": df["b9_disagreement_rate"].to_numpy(float),
        "b9_vote_entropy": df["b9_vote_entropy"].to_numpy(float),
        "b9_jsd": df["b9_jsd"].to_numpy(float),
        "b9_prob_var": df["b9_prob_var"].to_numpy(float),
        "trad_vs_neural_disagree": df["trad_vs_neural_disagree"].to_numpy(float),
        "gate_uncertainty": gate_unc,
        "gate_prob_mixed": np.where(np.isfinite(pg), pg, 0.0),
        "ranker_spread": rk_spread,
        "turn_best_sent_collision": sem_df["turn_best_sent_collision"].to_numpy(float),
        "neg_sem_exclusive_gap": -sem_df["sem_exclusive_gap"].to_numpy(float),
        "neg_sem_max_sim": -sem_df["sem_max_sim"].to_numpy(float),
        "is_strict_multi": df["strict_multi"].to_numpy(float),
        "is_hard_qtype": hard_qt,
        "answer_words": a_words,
        "is_long_gt300w": long_flag,
        "combined_unc_jsd_margin": 0.5 * (df["b9_jsd"].to_numpy(float) / max(df["b9_jsd"].max(), 1e-9)) + 0.5 * (1.0 - margin),
    }


def main() -> None:
    ensure_dirs()
    tr = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet")
    dv = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    sem_tr = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_train.csv")
    sem_dv = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_dev.csv")
    qt_tr = pd.read_parquet(LOCAL_CACHE_DIR / "qtype_15_train.parquet")
    qt_dv = pd.read_parquet(LOCAL_CACHE_DIR / "qtype_15_dev.parquet")

    prob_models = [*BASE9_MODELS, "trad3_nll_depth2", "ensemble_raw", "global_all7_nll", "struct_routed_3route"]

    # I1: Calibration & Selective Risk
    cal_rows = []
    for split, df in [("train_oof", tr), ("dev", dv)]:
        y = df["gold_3class_idx"].to_numpy()
        for m in prob_models:
            maxp = df[f"maxp__{m}"].to_numpy(float)
            corr = df[f"corr__{m}"].to_numpy(bool)
            err = ~corr
            nll = float(df[f"nll__{m}"].mean())
            brier = float(df[f"brier__{m}"].mean())
            ece_u, _ = compute_ece(maxp, corr, 10, "uniform")
            ece_q, _ = compute_ece(maxp, corr, 10, "quantile")
            aurc = compute_aurc(maxp, err)
            hc70_m = maxp >= 0.70
            hc80_m = maxp >= 0.80
            sm_m = df["strict_mixed"].to_numpy(bool)
            ece_sm, _ = compute_ece(maxp[sm_m], corr[sm_m], 5, "uniform") if sm_m.sum() > 0 else (np.nan, [])
            cal_rows.append({
                "split": split,
                "model": m,
                "acc": round(float(corr.mean()), 4),
                "nll": round(nll, 4),
                "brier": round(brier, 4),
                "ece_10_uniform": round(ece_u, 4),
                "ece_10_quantile": round(ece_q, 4),
                "aurc": round(aurc, 4),
                "hc70_n": int(hc70_m.sum()),
                "hc70_err_rate": round(float(err[hc70_m].mean()), 4) if hc70_m.sum() else np.nan,
                "hc80_n": int(hc80_m.sum()),
                "hc80_err_rate": round(float(err[hc80_m].mean()), 4) if hc80_m.sum() else np.nan,
                "strict_mixed_ece5": round(ece_sm, 4) if pd.notna(ece_sm) else np.nan,
                "strict_mixed_aurc": round(compute_aurc(maxp[sm_m], err[sm_m]), 4) if sm_m.sum() else np.nan,
            })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(OUT_DIR / "uncertainty_summary.csv", index=False)

    # I2: Error Predictability (on ensemble_raw anchor & Base-9 unanimous wrong)
    err_rows = []
    for anchor in ["ensemble_raw", "struct_routed_3route"]:
        sigs_tr = build_inference_signals(tr, sem_tr, qt_tr, anchor)
        sigs_dv = build_inference_signals(dv, sem_dv, qt_dv, anchor)
        e_tr = (~tr[f"corr__{anchor}"].to_numpy(bool)).astype(int)
        e_dv = (~dv[f"corr__{anchor}"].to_numpy(bool)).astype(int)
        for sname, sval in sigs_tr.items():
            err_rows.append(eval_error_signal(sval, e_tr, sname, "train_oof", f"err__{anchor}"))
        for sname, sval in sigs_dv.items():
            err_rows.append(eval_error_signal(sval, e_dv, sname, "dev", f"err__{anchor}"))
        if anchor == "ensemble_raw":
            aw_tr = tr["b9_unanimous_wrong"].to_numpy(int)
            for sname, sval in sigs_tr.items():
                err_rows.append(eval_error_signal(sval, aw_tr, sname, "train_oof", "b9_unanimous_wrong"))
    pd.DataFrame(err_rows).to_csv(OUT_DIR / "error_predictability.csv", index=False)

    # I3: Expected Net Utility U(x) = P(rescue|x) - P(harm|x) Predictability (Dev 308 & Disjoint-190)
    tr_urls = set(tr["url_key"].unique())
    disj_mask = ~dv["url_key"].isin(tr_urls).to_numpy(bool)
    resc_rows = []
    for eval_subset, sub_idx in [("dev_all_308", np.arange(len(dv))), ("dev_disjoint_190", np.flatnonzero(disj_mask))]:
        dv_sub = dv.iloc[sub_idx].reset_index(drop=True)
        sem_sub = sem_dv.iloc[sub_idx].reset_index(drop=True)
        qt_sub = qt_dv.iloc[sub_idx].reset_index(drop=True)
        for anchor in ["ensemble_raw", "struct_routed_3route"]:
            sigs_sub = build_inference_signals(dv_sub, sem_sub, qt_sub, anchor)
            c_int = dv_sub[f"corr__{anchor}"].to_numpy(bool)
            for llm in ["cse_uoi_s2", "clac_prompt_ens"]:
                c_llm = dv_sub[f"corr__{llm}"].to_numpy(bool)
                # +1 rescue, 0 neutral, -1 regression
                outcome = np.where((~c_int) & c_llm, 1, np.where(c_int & (~c_llm), -1, 0))
                for sname, sval in sigs_sub.items():
                    resc_rows.append(
                        eval_rescue_signal(sval, outcome, sname, llm, anchor, eval_subset=eval_subset, n_trials=1000, seed=2026)
                    )
    resc_df = pd.DataFrame(resc_rows)
    resc_df.to_csv(OUT_DIR / "rescue_predictability.csv", index=False)

    print("=== I1: CALIBRATION (TRAIN OOF) ===")
    print(cal_df[cal_df["split"] == "train_oof"][["model", "acc", "nll", "brier", "ece_10_uniform", "aurc", "hc70_err_rate"]].to_string(index=False))
    print("\n=== I2: TOP ERROR SIGNALS (TRAIN OOF, ENSEMBLE_RAW) ===")
    edf = pd.DataFrame(err_rows)
    print(edf[(edf["split"] == "train_oof") & (edf["target"] == "err__ensemble_raw")].sort_values("auroc", ascending=False)[
        ["signal", "auroc", "auprc", "top20_precision", "top20_capture", "top20_lift"]
    ].head(10).to_string(index=False))
    print("\n=== I3: NET UTILITY SIGNALS (DEV ALL 308, ENSEMBLE_RAW -> CSE_UOI_S2) ===")
    print(resc_df[(resc_df["eval_subset"] == "dev_all_308") & (resc_df["anchor"] == "ensemble_raw") & (resc_df["llm"] == "cse_uoi_s2")].sort_values("top25_net_mean", ascending=False)[
        ["signal", "rescue_auroc", "regression_auroc", "utility_auroc_gap", "qini_auuc", "top25_n_tied", "top25_rescue_mean", "top25_reg_mean", "top25_net_mean", "top25_net_ci95_lo", "top25_net_ci95_hi"]
    ].head(12).to_string(index=False))
    print("\n=== I3: NET UTILITY SIGNALS (DEV DISJOINT-190, ENSEMBLE_RAW -> CSE_UOI_S2) ===")
    print(resc_df[(resc_df["eval_subset"] == "dev_disjoint_190") & (resc_df["anchor"] == "ensemble_raw") & (resc_df["llm"] == "cse_uoi_s2")].sort_values("top25_net_mean", ascending=False)[
        ["signal", "rescue_auroc", "regression_auroc", "utility_auroc_gap", "qini_auuc", "top25_net_mean", "top25_net_ci95_lo", "top25_net_ci95_hi"]
    ].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
