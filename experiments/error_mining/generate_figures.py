"""Generate all 12 publication-grade figures for CLARITY Phase 4 (300 dpi, unified family palette)."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from common_em import (
    BASE9_MODELS,
    FAMILY_COLORS,
    FIG_DIR,
    LABELS,
    LOCAL_CACHE_DIR,
    MODEL_DISPLAY,
    MODEL_FAMILY_MAP,
    OUT_DIR,
    SUBQ_OUT_DIR,
    ensure_dirs,
    setup_plot_style,
)


def fig01_model_sample_correctness(tr: pd.DataFrame, dv: pd.DataFrame) -> None:
    """Fig 01: Model x Sample correctness heatmap on Dev 308 (sorted by accuracy & difficulty)."""
    models = [
        "l2_lgbm", "l3a_lr3", "l3b_lr9to3",
        "roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair",
        "deberta_ce3", "deberta_ce9to3_pair",
        "ensemble_raw", "struct_routed_3route",
        "clac_encoder_ens", "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2",
    ]
    mat = np.vstack([dv[f"corr__{m}"].to_numpy(int) for m in models])
    # Sort columns by total correct across all shown models, then by strict_mixed
    col_score = mat.sum(axis=0) + 0.01 * dv["strict_mixed"].to_numpy(int)
    order = np.argsort(-col_score)
    mat_s = mat[:, order]

    fig, ax = plt.subplots(figsize=(13, 5.6))
    cmap = sns.color_palette(["#fee2e2", "#15803d"], as_cmap=False)
    ax.imshow(mat_s, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(cmap), interpolation="nearest")
    ylabels = [f"{MODEL_DISPLAY.get(m, m)} ({dv[f'corr__{m}'].mean()*100:.1f}%)" for m in models]
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(ylabels, fontsize=8.5)
    # Divider between internal base9, ensembles, and external systems
    ax.axhline(8.5, color="black", lw=1.4, ls="--")
    ax.axhline(10.5, color="black", lw=1.4, ls="--")
    ax.set_xlabel("Dev 308 Samples (sorted from easiest [all correct] to hardest [all wrong])")
    ax.set_title("Model × Sample Correctness Matrix (Dev, n = 308; green = correct, pink = wrong)")
    fig.savefig(FIG_DIR / "fig01_model_sample_correctness_heatmap.png")
    plt.close(fig)


def fig02_pairwise_rescue_regression(pw: pd.DataFrame) -> None:
    """Fig 02: Pairwise conditional rescue rate & net gain (Train OOF Base-9 + Ensemble Raw)."""
    models = [*BASE9_MODELS, "ensemble_raw"]
    sub = pw[(pw["split"] == "train_oof") & pw["model_a"].isin(models) & pw["model_b"].isin(models)]
    resc = sub.pivot(index="model_a", columns="model_b", values="cond_rescue_rate").reindex(index=models, columns=models)
    net = sub.pivot(index="model_a", columns="model_b", values="net_gain").reindex(index=models, columns=models) * 100.0
    labels = [MODEL_DISPLAY.get(m, m) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    sns.heatmap(resc * 100, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[0],
                xticklabels=labels, yticklabels=labels, cbar_kws={"label": "P(B right | A wrong) %"})
    axes[0].set_title("Conditional Rescue Rate: B Fixes A's Errors\n(Train OOF, n = 3,448)")
    axes[0].set_xlabel("Rescuing Model B")
    axes[0].set_ylabel("Failing Model A")

    sns.heatmap(net, annot=True, fmt="+.1f", cmap="RdBu", center=0, ax=axes[1],
                xticklabels=labels, yticklabels=labels, cbar_kws={"label": "Net Accuracy Δ (B − A) pp"})
    axes[1].set_title("Net Gain if B Replaces A (Rescue − Regression)\n(Train OOF, n = 3,448)")
    axes[1].set_xlabel("Replacing Model B")
    axes[1].set_ylabel("Baseline Model A")

    for ax in axes:
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_pairwise_rescue_regression_heatmap.png")
    plt.close(fig)


def fig03_error_clustering(pw: pd.DataFrame) -> None:
    """Fig 03: Hierarchical clustering of model error Jaccard distance (Train OOF & Dev)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Train Base-9 + tfidf_basic + eda_roberta
    tr_m = ["tfidf_basic", "eda_roberta_ce3", *BASE9_MODELS]
    sub_tr = pw[(pw["split"] == "train_oof") & pw["model_a"].isin(tr_m) & pw["model_b"].isin(tr_m)]
    j_tr = sub_tr.pivot(index="model_a", columns="model_b", values="error_jaccard").reindex(index=tr_m, columns=tr_m).fillna(1.0)
    d_tr = np.clip(1.0 - j_tr.to_numpy(), 0.0, 1.0)
    d_tr = 0.5 * (d_tr + d_tr.T)
    np.fill_diagonal(d_tr, 0.0)
    Z_tr = linkage(squareform(d_tr), method="average")
    dendrogram(Z_tr, labels=[MODEL_DISPLAY.get(m, m) for m in tr_m], orientation="left", ax=axes[0], leaf_font_size=9)
    axes[0].set_title("Error Overlap Clustering (Train OOF, n = 3,448)\nDistance = 1 − Error Jaccard")
    axes[0].set_xlabel("1 − Error Jaccard (lower = more redundant)")

    # Dev Internal + External
    dv_m = ["l3b_lr9to3", "roberta_ce3", "roberta_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair",
            "clac_encoder_ens", "ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b"]
    sub_dv = pw[(pw["split"] == "dev") & pw["model_a"].isin(dv_m) & pw["model_b"].isin(dv_m)]
    j_dv = sub_dv.pivot(index="model_a", columns="model_b", values="error_jaccard").reindex(index=dv_m, columns=dv_m).fillna(1.0)
    d_dv = np.clip(1.0 - j_dv.to_numpy(), 0.0, 1.0)
    d_dv = 0.5 * (d_dv + d_dv.T)
    np.fill_diagonal(d_dv, 0.0)
    Z_dv = linkage(squareform(d_dv), method="average")
    dendrogram(Z_dv, labels=[MODEL_DISPLAY.get(m, m) for m in dv_m], orientation="left", ax=axes[1], leaf_font_size=9)
    axes[1].set_title("Error Overlap Clustering (Dev, n = 308)\nInternal vs External Encoders & LLMs")
    axes[1].set_xlabel("1 − Error Jaccard (lower = more redundant)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_model_error_clustering.png")
    plt.close(fig)


def fig04_oracle_and_shapley(ora: pd.DataFrame, sh: pd.DataFrame) -> None:
    """Fig 04: Greedy Oracle Coverage curve + Exact Shapley contribution (Train Base-9 & Dev)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    tr_sh = sh[(sh["split"] == "train_oof") & (sh["pool"] == "Internal_Base9")].sort_values("greedy_step")
    dv_sh = sh[(sh["split"] == "dev") & (sh["pool"] == "EnsRaw+ExtMembers")].sort_values("greedy_step")

    axes[0].plot(tr_sh["greedy_step"], tr_sh["greedy_cum_oracle_acc"] * 100, marker="o", lw=2.3, color="#1d4ed8", label="Internal Base-9 (Train OOF, n=3,448)")
    for _, r in tr_sh.iterrows():
        axes[0].annotate(MODEL_DISPLAY.get(r["model"], r["model"]), (r["greedy_step"], r["greedy_cum_oracle_acc"] * 100),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.2, rotation=18)
    axes[0].set_xlabel("Greedy Selection Step (# Models)")
    axes[0].set_ylabel("Cumulative Row-Level Oracle Accuracy (%)")
    axes[0].set_title("Greedy Oracle Coverage Curve\n(Internal Base-9, Train OOF)")
    axes[0].set_ylim(58, 99)
    axes[0].set_xticks(range(1, 10))
    axes[0].legend(loc="lower right")

    tr_s = tr_sh.sort_values("shapley_share_of_oracle", ascending=True)
    colors = [FAMILY_COLORS[MODEL_FAMILY_MAP.get(m, "Trad_Linear")] for m in tr_s["model"]]
    axes[1].barh([MODEL_DISPLAY.get(m, m) for m in tr_s["model"]], tr_s["shapley_share_of_oracle"] * 100, color=colors)
    for i, (_, r) in enumerate(tr_s.iterrows()):
        axes[1].text(r["shapley_share_of_oracle"] * 100 + 0.15, i,
                     f"{r['shapley_share_of_oracle']*100:.1f}% (uniq={int(r['unique_rescues'])})", va="center", fontsize=8)
    axes[1].set_xlabel("Exact Shapley Share of Oracle Coverage (%)")
    axes[1].set_title("Exact 2⁹ Shapley Coverage Value & Unique Rescues\n(Internal Base-9, Train OOF, n = 3,448)")
    axes[1].set_xlim(0, max(tr_s["shapley_share_of_oracle"] * 100) + 4.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_oracle_coverage_marginal_contribution.png")
    plt.close(fig)


def fig05_error_taxonomy(tax: pd.DataFrame) -> None:
    """Fig 05: Operational failure taxonomy distribution (Train errors vs All-Wrong vs Dev LLM-rescued)."""
    t = tax.sort_values("train_err_ens_raw_n", ascending=True).tail(14).copy()
    short_names = [s.replace("ft_", "").replace("_", " ").title() for s in t["failure_type"]]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    axes[0].barh(short_names, t["train_err_ens_raw_n"], color="#6366f1", alpha=0.85, label="EnsRaw Errors (Train OOF)")
    axes[0].barh(short_names, t["train_b9_all_wrong_n"], color="#111827", alpha=0.85, label="All-9 Base Wrong")
    axes[0].set_xlabel("Sample Count (multi-label, Train OOF n = 3,448)")
    axes[0].set_title("Top 14 Operational Failure Modes\n(Ensemble Raw Errors vs All-9 Wrong)")
    axes[0].legend(loc="lower right")

    axes[1].barh(short_names, t["dev_llm_rescued_allwrong_n"], color="#dc2626", alpha=0.85, label="All-9 Wrong → LLM Rescued (Dev)")
    axes[1].barh(short_names, -t["dev_all_systems_wrong_n"], color="#334155", alpha=0.85, label="All Systems Wrong (Dev, −)")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_xlabel("← All Systems Wrong (n=4)  |  Count (Dev)  |  Ext 8-LLM Pool Rescued All-9 Wrong (n=16 excl. CLaC-Enc) →")
    axes[1].set_title("Hardest Dev Failure Modes:\nExternal LLM Rescues vs Shared Blind Spots")
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_error_taxonomy_distribution.png")
    plt.close(fig)


def fig06_internal_vs_external_llm(ext: pd.DataFrame) -> None:
    """Fig 06: Stacked outcome decomposition (Both Correct / Rescue / Harm / Blind Spot) on Dev 308."""
    sub = ext[ext["external"].isin(["cse_uoi_s2", "clac_prompt_ens"]) &
              ext["internal"].isin(["l3b_lr9to3", "roberta_ce3", "ensemble_raw", "struct_routed_3route", "internal_base9_oracle"])].copy()
    sub["label"] = sub["internal"].map(lambda m: MODEL_DISPLAY.get(m, "Base-9 Oracle")) + " vs " + sub["external"].map({"cse_uoi_s2": "CSE-S2", "clac_prompt_ens": "CLaC-P"})
    sub = sub.iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    y_pos = np.arange(len(sub))
    b1 = sub["both_correct"].to_numpy()
    b2 = sub["potential_llm_rescue"].to_numpy()
    b3 = sub["potential_llm_harm"].to_numpy()
    b4 = sub["shared_blind_spot"].to_numpy()

    ax.barh(y_pos, b1, color="#16a34a", label="Both Correct")
    ax.barh(y_pos, b2, left=b1, color="#dc2626", label="Potential LLM Rescue (Int✗ LLM✓)")
    ax.barh(y_pos, b3, left=b1 + b2, color="#2563eb", label="Potential LLM Harm (Int✓ LLM✗)")
    ax.barh(y_pos, b4, left=b1 + b2 + b3, color="#334155", label="Shared Blind Spot (Both✗)")

    for i in range(len(sub)):
        ax.text(b1[i] / 2, i, str(b1[i]), va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        if b2[i] >= 8:
            ax.text(b1[i] + b2[i] / 2, i, f"+{b2[i]}", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        if b3[i] >= 8:
            ax.text(b1[i] + b2[i] + b3[i] / 2, i, f"−{b3[i]}", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        if b4[i] >= 12:
            ax.text(b1[i] + b2[i] + b3[i] + b4[i] / 2, i, str(b4[i]), va="center", ha="center", color="white", fontsize=8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["label"], fontsize=8.8)
    ax.set_xlabel("Number of Dev Samples (n = 308)")
    ax.set_title("Internal vs External LLM Outcome Decomposition (Dev, n = 308)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_internal_vs_external_llm_complementarity.png")
    plt.close(fig)


def fig07_question_type_heatmap(qt: pd.DataFrame) -> None:
    """Fig 07: Question type x error rate heatmap (15 multi-label types, Train & Dev)."""
    sub = qt[qt["scheme"] == "15_multilabel"].sort_values("train_n", ascending=False).copy()
    cols = ["train_err_ens_raw", "train_err_sr3", "dev_err_l3b", "dev_err_rob_ce3", "dev_err_ens_raw", "dev_err_sr3", "dev_err_cse_s2", "dev_err_clac_prompt"]
    col_labels = ["Train\nEnsRaw", "Train\nSR3", "Dev\nL3b", "Dev\nRob-CE3", "Dev\nEnsRaw", "Dev\nSR3", "Dev\nCSE-S2", "Dev\nCLaC-P"]
    ylabels = [f"{r['question_type']} (tr={int(r['train_n'])}, dv={int(r['dev_n'])})" for _, r in sub.iterrows()]
    mat = sub[cols].to_numpy(float) * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    sns.heatmap(mat, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax,
                xticklabels=col_labels, yticklabels=ylabels, cbar_kws={"label": "Error Rate (%)"})
    ax.axvline(2, color="black", lw=1.4, ls="--")
    ax.set_title("Question Information Requirement × Error Rate (%) [15 Multi-Label Types]")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_question_type_error_heatmap.png")
    plt.close(fig)


def fig08_calibration_selective_risk(tr: pd.DataFrame) -> None:
    """Fig 08: Reliability diagram + Selective Risk-Coverage curve (Train OOF, n = 3,448)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    show_models = [
        ("l3b_lr9to3", "#3b82f6"),
        ("roberta_ce3", "#0d9488"),
        ("deberta_ce9to3_pair", "#f59e0b"),
        ("ensemble_raw", "#6366f1"),
        ("struct_routed_3route", "#111827"),
    ]
    # Reliability diagram
    axes[0].plot([0.33, 1.0], [0.33, 1.0], ls="--", color="gray", lw=1.2, label="Perfect calibration")
    edges = np.linspace(0.3, 1.0, 8)
    for m, col in show_models:
        mp = tr[f"maxp__{m}"].to_numpy(float)
        cc = tr[f"corr__{m}"].to_numpy(float)
        xs, ys = [], []
        for i in range(len(edges) - 1):
            mk = (mp >= edges[i]) & (mp < edges[i + 1] if i < len(edges) - 2 else mp <= edges[i + 1])
            if mk.sum() >= 25:
                xs.append(mp[mk].mean())
                ys.append(cc[mk].mean())
        axes[0].plot(xs, ys, marker="o", lw=2, color=col, label=MODEL_DISPLAY.get(m, m))
    axes[0].set_xlabel("Mean Predicted Max Probability (Confidence)")
    axes[0].set_ylabel("Empirical Accuracy")
    axes[0].set_title("Reliability Diagram (Train OOF, n = 3,448)\nBins with n ≥ 25 shown")
    axes[0].legend(loc="upper left", fontsize=8)

    # Selective risk-coverage
    cov_grid = np.linspace(0.1, 1.0, 40)
    for m, col in show_models:
        mp = tr[f"maxp__{m}"].to_numpy(float)
        err = (~tr[f"corr__{m}"].to_numpy(bool)).astype(float)
        order = np.argsort(-mp)
        e_ord = err[order]
        risks = [e_ord[:max(1, int(round(c * len(e_ord))))].mean() * 100 for c in cov_grid]
        axes[1].plot(cov_grid * 100, risks, lw=2, color=col, label=MODEL_DISPLAY.get(m, m))
    axes[1].set_xlabel("Coverage (% Retained Samples, Highest Confidence)")
    axes[1].set_ylabel("Selective Risk / Error Rate (%)")
    axes[1].set_title("Selective Risk–Coverage Curve (Train OOF, n = 3,448)")
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_confidence_calibration_selective_risk.png")
    plt.close(fig)


def fig09_routing_budget_curve(rc: pd.DataFrame) -> None:
    """Fig 09: Offline LLM routing budget vs Macro-F1 (Row-level & Turn-level, Dev 308)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    for ax, llm, title in [
        (axes[0], "cse_uoi_s2", "Routing Ensemble Raw → CSE-UOI Stage 2 (Dev 308)"),
        (axes[1], "clac_prompt_ens", "Routing Ensemble Raw → CLaC Prompt (Dev 308)"),
    ]:
        sub = rc[(rc["anchor"] == "ensemble_raw") & (rc["llm"] == llm)]
        specs = [
            ("random_200seed", "row", "Random (200-seed avg)", "#94a3b8", "--", 1.8),
            ("long_answer", "row", "Longest Answer (row)", "#a16207", ":", 1.6),
            ("low_confidence", "row", "Low Confidence (row)", "#2563eb", "-", 1.9),
            ("high_entropy", "row", "High Entropy (row)", "#dc2626", "-", 2.3),
            ("semantic_collision", "row", "Semantic Collision* (tie-avg)", "#0d9488", "-.", 2.0),
            ("b9_vote_entropy", "row", "Base-9 Vote Entropy* (tie-avg)", "#f59e0b", "-", 1.8),
            ("url_crossfit_selector", "row", "URL Cross-Fit Selector", "#db2777", "-.", 1.9),
            ("oracle_perfect_llm_rescue", "row", "Oracle Rescue (non-deployable)", "#111827", "--", 1.6),
        ]
        for pol, lvl, lbl, col, ls, lw in specs:
            d = sub[(sub["policy"] == pol) & (sub["level"] == lvl)].sort_values("actual_budget")
            if len(d):
                ax.plot(d["actual_budget"] * 100, d["macro_f1"], marker="o", markersize=4,
                        color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax.set_xlabel("Fraction of Dev Rows Routed to LLM (%)")
        ax.set_title(title)
        ax.set_xlim(-2, 102)
    axes[0].set_ylabel("Macro-F1 (Dev, n = 308)")
    axes[1].legend(loc="lower right", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_routing_budget_performance_curve.png")
    plt.close(fig)


def fig10_failure_architecture_matrix(arch: pd.DataFrame) -> None:
    """Fig 10: Failure Mode x Proposed LLM Architecture suitability matrix."""
    modes = [
        "Implicit\nAnswer", "Sub-Q\nConfusion", "Missing\nTemp/Num/Commit",
        "Topic Overlap\nNon-Answer", "Long-Context\n>512 tok", "Political\nRhetoric",
        "Explicit Refusal\nvs Clarify", "StrictMixed\nCollapse", "Cost / Call\nEfficiency",
    ]
    arch_names = arch["architecture"].tolist()
    # Scores 0 (poor), 1 (partial), 2 (strong), 3 (primary target) derived transparently from Phase L design
    score_map = {
        "Arch_A_Direct_LLM":              [3, 1, 3, 2, 2, 2, 2, 1, 0],
        "Arch_B_Selective_Cascade":       [2, 1, 2, 2, 2, 2, 1, 1, 3],
        "Arch_C_Semantic_Feat_Extractor": [2, 2, 3, 3, 2, 2, 2, 2, 2],
        "Arch_D_Sibling_Aware_Joint":     [2, 3, 2, 2, 2, 2, 1, 3, 2],
        "Arch_E_Parallel_ML_LLM_Ens":     [2, 2, 2, 2, 2, 2, 2, 2, 1],
        "Arch_F_LLM_Arbitrator":          [2, 2, 2, 2, 1, 1, 2, 2, 3],
        "Arch_G_Specialist_Routing":      [1, 2, 3, 2, 2, 1, 2, 2, 2],
        "Arch_H_Counterfactual_Answer":   [2, 2, 3, 3, 1, 2, 1, 2, 1],
        "Arch_I_Distillation":            [2, 2, 2, 2, 1, 2, 2, 2, 3],
        "Arch_X_Hybrid_Casc_SibJoint":    [3, 3, 3, 3, 2, 2, 2, 3, 3],
    }
    mat = np.array([score_map.get(a, [1]*9) for a in arch_names], dtype=float)
    short_a = [a.replace("Arch_", "").replace("_", " ") for a in arch_names]

    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    sns.heatmap(mat, annot=True, fmt=".0f", cmap="YlGn", vmin=0, vmax=3, ax=ax,
                xticklabels=modes, yticklabels=short_a,
                cbar_kws={"label": "Target Fit (0=Low, 1=Partial, 2=Strong, 3=Primary)"})
    ax.set_title("Failure Mode × Proposed LLM Integration Architecture Matrix")
    ax.tick_params(axis="x", rotation=25, labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_failure_mode_architecture_matrix.png")
    plt.close(fig)


def fig11_human_disagreement_vs_failure(ann: pd.DataFrame) -> None:
    """Fig 11: Human 3-annotator consensus vs model error rates & LLM rescue (Dev n=296 std)."""
    order_s = [
        "std_evasion9_unanimous",
        "std_evasion9_disagree_clarity_unanimous",
        "std_clarity3_majority_2v1",
        "std_clarity3_split_1v1v1",
    ]
    labels_s = [
        "9-class\nUnanimous",
        "9-class Dis.\n3-class Unan.",
        "3-class\n2 vs 1",
        "3-class\n1 vs 1 vs 1",
    ]
    sub = ann.set_index("slice").reindex(order_s).reset_index()
    x = np.arange(len(sub))
    w = 0.2

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    for i, (m, lbl, col) in enumerate([
        ("err__l3b_lr9to3", "L3b LR9to3", "#3b82f6"),
        ("err__ensemble_raw", "Ensemble Raw", "#6366f1"),
        ("err__clac_prompt_ens", "CLaC Prompt", "#f59e0b"),
        ("err__cse_uoi_s2", "CSE-UOI S2", "#dc2626"),
    ]):
        axes[0].bar(x + (i - 1.5) * w, sub[m] * 100, w, label=lbl, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{l}\n(n={int(n)})" for l, n in zip(labels_s, sub["n"])], fontsize=8.5)
    axes[0].set_ylabel("Error Rate (%)")
    axes[0].set_title("Model Error Rate by Human Annotator Consensus\n(Dev Standard-Mappable, n = 296; 12 non-std excluded)")
    axes[0].legend(fontsize=8)

    axes[1].bar(x - 0.17, sub["b9_unanimous_wrong_rate"] * 100, 0.32, color="#475569", label="All-9 Internal Base Wrong (%)")
    axes[1].bar(x + 0.17, sub["all_systems_wrong_rate"] * 100, 0.32, color="#0f172a", label="All Internal + LLM Wrong (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{l}\n(n={int(n)})" for l, n in zip(labels_s, sub["n"])], fontsize=8.5)
    axes[1].set_ylabel("Rate within Slice (%)")
    axes[1].set_title("All-Model Failure Concentration Under Human Disagreement")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_human_disagreement_vs_model_failure.png")
    plt.close(fig)


def fig12_sibling_question_case(dv: pd.DataFrame) -> None:
    """Fig 12: Representative sibling-question turn comparison (Dev turn containing 119/299 & 77/171)."""
    pairs = [
        ([119, 299], "Dev 119 vs 299\n(Bush: 'Because Condi is handling...')"),
        ([77, 171], "Dev 77 vs 171\n(Iraq civil war / threshold)"),
    ]
    models = ["l3b_lr9to3", "roberta_ce3", "deberta_ce9to3_pair", "ensemble_raw", "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2"]
    m_labels = [MODEL_DISPLAY.get(m, m) for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, (idxs, title) in zip(axes, pairs):
        sub = dv.iloc[idxs]
        mat = np.array([[int(sub.iloc[r][f"corr__{m}"]) for m in models] for r in range(len(idxs))])
        cmap = plt.matplotlib.colors.ListedColormap(["#fca5a5", "#22c55e"])
        ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(m_labels, rotation=32, ha="right", fontsize=8.2)
        ax.set_yticks(range(len(idxs)))
        ax.set_yticklabels([f"row {idx}\nGold: {LABELS[int(dv.iloc[idx]['gold_3class_idx'])]}" for idx in idxs], fontsize=8.5)
        for r in range(len(idxs)):
            for c, m in enumerate(models):
                p_lbl = LABELS[int(sub.iloc[r][f"pred__{m}"])]
                short = {"Clear Reply": "CR", "Ambivalent": "Amb", "Clear Non-Reply": "CNR"}[p_lbl]
                mark = "✓" if mat[r, c] == 1 else "✗"
                ax.text(c, r, f"{short} {mark}", ha="center", va="center", fontsize=8.5, fontweight="bold",
                        color="#052e16" if mat[r, c] == 1 else "#7f1d1d")
        ax.set_title(title)
    fig.suptitle("Representative Same-Answer Different-Question Prediction Patterns (Dev)", y=1.03, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_sibling_question_case_visualization.png")
    plt.close(fig)


def fig13_net_utility_tie_stability(resc: pd.DataFrame) -> None:
    """Fig 13: Expected Net Utility U(x) diagnostics — Rescue vs Harm AUROC & 1,000-trial tie-breaking CI at 25%."""
    sub = resc[
        (resc["eval_subset"] == "dev_all_308")
        & (resc["anchor"] == "ensemble_raw")
        & (resc["llm"] == "cse_uoi_s2")
    ].copy()
    keep = [
        "entropy", "b9_vote_entropy", "turn_best_sent_collision", "inv_max_prob",
        "b9_disagreement_rate", "inv_margin", "b9_jsd", "trad_vs_neural_disagree",
        "is_strict_multi", "is_hard_qtype", "answer_words", "neg_sem_exclusive_gap",
    ]
    sub = sub[sub["signal"].isin(keep)].copy()
    pretty = {
        "entropy": "Entropy",
        "b9_vote_entropy": "Base-9 Vote Ent.",
        "turn_best_sent_collision": "Sem. Collision",
        "inv_max_prob": "Inv. Max Prob",
        "b9_disagreement_rate": "Base-9 Disagree",
        "inv_margin": "Inv. Margin",
        "b9_jsd": "Base-9 JSD",
        "trad_vs_neural_disagree": "Trad vs Neural",
        "is_strict_multi": "Strict Multi-Q",
        "is_hard_qtype": "Hard Q-Type",
        "answer_words": "Answer Length",
        "neg_sem_exclusive_gap": "Neg. Excl. Gap",
    }
    sub["label"] = sub["signal"].map(lambda s: pretty.get(s, s))

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Panel A: Rescue AUROC vs Regression (Harm) AUROC
    x = sub["regression_auroc"].to_numpy(float)
    y = sub["rescue_auroc"].to_numpy(float)
    gap = sub["utility_auroc_gap"].to_numpy(float)
    sc = axes[0].scatter(x, y, c=gap, cmap="RdYlGn", vmin=-0.10, vmax=0.20, s=110, edgecolors="#1e293b", lw=0.8, zorder=3)
    axes[0].plot([0.35, 0.72], [0.35, 0.72], ls="--", color="#64748b", lw=1.2, label="Zero Net Gap (Rescue = Harm)")
    for _, r in sub.iterrows():
        dx, dy = 0.005, 0.005
        if r["signal"] == "b9_disagreement_rate":
            dx, dy = -0.048, -0.018
        elif r["signal"] == "inv_max_prob":
            dx, dy = 0.005, -0.014
        elif r["signal"] == "entropy":
            dx, dy = 0.005, 0.008
        elif r["signal"] == "turn_best_sent_collision":
            dx, dy = 0.006, 0.004
        elif r["signal"] == "answer_words":
            dx, dy = -0.025, 0.012
        axes[0].text(r["regression_auroc"] + dx, r["rescue_auroc"] + dy, r["label"], fontsize=7.6, color="#0f172a")
    axes[0].set_xlim(0.35, 0.68)
    axes[0].set_ylim(0.34, 0.71)
    axes[0].set_xlabel("Regression Risk AUROC (predicting LLM harm, y = −1)")
    axes[0].set_ylabel("Rescue AUROC (predicting LLM rescue, y = +1)")
    axes[0].set_title("Expected Net Utility Trade-off: Rescue vs Harm\n(Dev 308, Ensemble Raw → CSE-UOI S2)")
    cbar = fig.colorbar(sc, ax=axes[0], shrink=0.82)
    cbar.set_label("Utility AUROC Gap (Rescue − Harm)")
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel B: Top-25% (k=77) Net Benefit with 1,000-trial random tie-breaking 95% CI
    sub_b = sub.sort_values("top25_net_mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(sub_b))
    net_m = sub_b["top25_net_mean"].to_numpy(float)
    lo_err = net_m - sub_b["top25_net_ci95_lo"].to_numpy(float)
    hi_err = sub_b["top25_net_ci95_hi"].to_numpy(float) - net_m
    is_tied = sub_b["top25_has_tie"].to_numpy(bool)
    colors = ["#f59e0b" if t else "#2563eb" for t in is_tied]
    axes[1].barh(y_pos, net_m, color=colors, alpha=0.85, edgecolor="#1e293b", lw=0.5)
    axes[1].errorbar(net_m, y_pos, xerr=[lo_err, hi_err], fmt="none", ecolor="#0f172a", elinewidth=1.4, capsize=3.5)
    # Random baseline expectation: 77/308 * (77-22) = 13.75
    rand_net = 77.0 / 308.0 * 55.0
    axes[1].axvline(rand_net, ls="--", color="#dc2626", lw=1.4, label=f"Random Expected Net ({rand_net:.2f})")
    ylabels = [f"{r['label']}*" if r["top25_has_tie"] else r["label"] for _, r in sub_b.iterrows()]
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ylabels, fontsize=8.5)
    for i, (_, r) in enumerate(sub_b.iterrows()):
        txt = f"{r['top25_net_mean']:.1f} ({r['top25_rescue_mean']:.1f}R / {r['top25_reg_mean']:.1f}H)"
        axes[1].text(max(r["top25_net_ci95_hi"], r["top25_net_mean"]) + 0.5, i, txt, va="center", fontsize=7.6)
    axes[1].set_xlim(0, 38)
    axes[1].set_xlabel("Top-25% (k = 77) Net Benefit (Rescues − Harm)\nBars: 1,000-trial random tie-breaking 95% CI")
    axes[1].set_title("Top-25% Tie-Aware Net Benefit Stability\n(Blue = tie-free, Orange* = tied at cutoff k=77)")
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig13_net_utility_tie_stability.png")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    setup_plot_style()
    tr = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet")
    dv = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    pw = pd.read_csv(OUT_DIR / "pairwise_complementarity.csv")
    ora = pd.read_csv(OUT_DIR / "oracle_summary.csv")
    sh = pd.read_csv(OUT_DIR / "oracle_marginal_shapley.csv")
    tax = pd.read_csv(OUT_DIR / "failure_taxonomy.csv")
    ext = pd.read_csv(OUT_DIR / "external_llm_rescue.csv")
    qt = pd.read_csv(OUT_DIR / "question_type_errors.csv")
    rc = pd.read_csv(OUT_DIR / "routing_budget_curves.csv")
    ann = pd.read_csv(OUT_DIR / "annotation_analysis.csv")
    arch = pd.read_csv(OUT_DIR / "architecture_evidence.csv")
    resc = pd.read_csv(OUT_DIR / "rescue_predictability.csv")

    fig01_model_sample_correctness(tr, dv)
    fig02_pairwise_rescue_regression(pw)
    fig03_error_clustering(pw)
    fig04_oracle_and_shapley(ora, sh)
    fig05_error_taxonomy(tax)
    fig06_internal_vs_external_llm(ext)
    fig07_question_type_heatmap(qt)
    fig08_calibration_selective_risk(tr)
    fig09_routing_budget_curve(rc)
    fig10_failure_architecture_matrix(arch)
    fig11_human_disagreement_vs_failure(ann)
    fig12_sibling_question_case(dv)
    fig13_net_utility_tie_stability(resc)
    print(f"Generated all 13 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
