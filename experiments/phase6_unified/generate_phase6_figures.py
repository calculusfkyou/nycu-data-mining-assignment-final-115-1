"""Generate 6 publication-quality figures for CLARITY Phase 6 (Tracks 0-3)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))

from config_p6 import FIG_P6_DIR, OUT_P6_DIR, ensure_p6_dirs  # noqa: E402

# Clean cohesive publication palette
PAL = {
    "navy": "#1B365D",
    "blue": "#2E6DA4",
    "teal": "#1F8A70",
    "amber": "#D97706",
    "red": "#B91C1C",
    "purple": "#6D28D9",
    "gray": "#6B7280",
    "light_gray": "#D1D5DB",
    "slate": "#334155",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
})


def fig01_arch_c_ablation_placebo() -> Path:
    df = pd.read_csv(OUT_P6_DIR / "t1_arch_c_ablation_placebo.csv")
    order = [
        ("A0_base_only", "Base Only (18d)", "base"),
        ("P3_prior_only_correction", "Placebo: Prior-Only", "placebo"),
        ("P4_random_evid_10seed", "Placebo: Random Evid (10s)", "placebo"),
        ("P5_fold_shuffled_evid_10seed", "Placebo: Fold-Shuffled (10s)", "placebo"),
        ("A2_base_plus_non_suff_only", "Base + Non-Suff (3d)", "abl"),
        ("S1_base_plus_non_suff_plus_sib_quote", "Base + Non-Suff + SibQuote", "sib"),
        ("P2_sibling_swapped_non_suff_quote", "Placebo: Sib-Swap (Non-Suff)", "placebo"),
        ("A1_base_plus_suff_only", "Base + Sufficiency Only", "abl"),
        ("A3_base_plus_evid_clean", "Arch C Clean (No PM)", "real"),
        ("S2_arch_c_plus_sibling", "Arch C + Sibling (7d)", "real"),
        ("P1_sibling_swapped_full", "Placebo: Sib-Swap (Full)", "placebo"),
    ]
    c_map = {"base": PAL["gray"], "placebo": PAL["red"], "abl": PAL["blue"], "sib": PAL["amber"], "real": PAL["teal"]}

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)
    y_pos = np.arange(len(order))

    for ax, split, title in (
        (axes[0], "train_url5fold_oof", "Train URL 5-Fold Pooled OOF (n=3,448)"),
        (axes[1], "dev_all_308", "Zero-Shot Dev (n=308)"),
    ):
        vals, errs, colors, labels = [], [], [], []
        for key, lbl, cat in order:
            r = df[(df["model"] == key) & (df["eval_subset"] == split)].iloc[0]
            vals.append(float(r["seed_mean_f1"]))
            errs.append(float(r["seed_std_f1"]))
            colors.append(c_map[cat])
            labels.append(lbl)
        bars = ax.barh(y_pos, vals, xerr=errs, color=colors, height=0.68, alpha=0.92, edgecolor="white", capsize=3)
        base_f1 = vals[0]
        ax.axvline(base_f1, color=PAL["navy"], linestyle=":", linewidth=1.4, label=f"Base Only = {base_f1:.4f}")
        for i, (v, bar) in enumerate(zip(vals, bars)):
            d = v - base_f1
            txt = f"{v:.4f}" if i == 0 else f"{v:.4f} ({d:+.4f})"
            ax.text(v + errs[i] + 0.004, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.5, color=PAL["slate"])
        ax.set_title(title)
        ax.set_xlabel("Macro-F1")
        ax.set_xlim(min(vals) - 0.06, max(vals) + 0.11)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle("Phase 6 Track 1: Arch C Feature Ablation & 5 Placebo Controls (Nested URL 5-Fold CV)", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_P6_DIR / "fig_p6_01_arch_c_ablation_placebo.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig02_cross_branch_progression() -> Path:
    df = pd.read_csv(OUT_P6_DIR / "t2_feature_progression.csv")
    order = [
        ("M0_our_base", "M0: Our Base\n(18d)"),
        ("M1_sg43_sel_raw", "M1: SG43\n(sel)"),
        ("M2_d0_sel_raw", "M2: D0\n(sel)"),
        ("M3a_sg43_d0_avg_raw", "M3a: SG43+D0\nAvg"),
        ("M7_enc_plus_llama_concepts", "M7: Enc+\nLlama RCN"),
        ("M8_enc_plus_qwen_evid_sib", "M8: Enc+\nQwen Evid+Sib"),
        ("M6_archc_plus_llama_concepts", "M6: ArchC+\nLlama RCN"),
        ("M9_unified_no_ourbase", "M9: Unified\n(Enc+RCN+Evid)"),
        ("M10_unified_full", "M10: Full\n(+SG42+Base)"),
        ("M11_unified_no_sufficiency", "M11: Unified\nNo Suff."),
    ]
    x = np.arange(len(order))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.8, 8.2), gridspec_kw={"height_ratios": [1.35, 1.0]})

    for offset, split, lbl, color in (
        (-w, "train_url5fold_oof", "Train OOF (n=3,448)", PAL["navy"]),
        (0.0, "dev_all_308", "Dev All (n=308)", PAL["teal"]),
        (w, "dev_disjoint_190", "Disjoint-URL Dev (n=190)", PAL["amber"]),
    ):
        vals = [float(df[(df["model"] == k) & (df["eval_subset"] == split)].iloc[0]["macro_f1"]) for k, _ in order]
        bars = ax1.bar(x + offset, vals, width=w, color=color, alpha=0.92, label=lbl, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90, color=PAL["slate"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in order], fontsize=8.8)
    ax1.set_ylabel("Macro-F1")
    ax1.set_ylim(0.50, 0.86)
    ax1.set_title("Cross-Branch Feature Progression (experiments-cpoe x experiments-cthou, sel Protocol)")
    ax1.legend(loc="upper left", ncol=3, frameon=True, fontsize=9)

    # Bottom panel: Turn metrics on Dev 308 (Mixed Exact ↑ vs Same False-Div ↓)
    mix_v = [int(df[(df["model"] == k) & (df["eval_subset"] == "dev_all_308")].iloc[0]["mixed_exact"]) for k, _ in order]
    sfd_v = [int(df[(df["model"] == k) & (df["eval_subset"] == "dev_all_308")].iloc[0]["same_false_div"]) for k, _ in order]
    b1 = ax2.bar(x - 0.19, mix_v, width=0.38, color=PAL["blue"], alpha=0.9, label="StrictMixed Exact (/37, ↑ better)")
    b2 = ax2.bar(x + 0.19, sfd_v, width=0.38, color=PAL["red"], alpha=0.82, label="StrictSame False-Div (/49, ↓ better)")
    for b, v in zip(b1, mix_v):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v}", ha="center", va="bottom", fontsize=8.5, color=PAL["navy"], fontweight="bold")
    for b, v in zip(b2, sfd_v):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v}", ha="center", va="bottom", fontsize=8.5, color=PAL["red"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l in order], fontsize=8.8)
    ax2.set_ylabel("Turn Count (Dev)")
    ax2.set_ylim(0, max(max(mix_v), max(sfd_v)) + 6)
    ax2.set_title("Sub-question Turn Consistency on Dev 308")
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=9)

    fig.tight_layout()
    out = FIG_P6_DIR / "fig_p6_02_cross_branch_progression.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig03_fusion_laws_pareto() -> Path:
    df = pd.read_csv(OUT_P6_DIR / "t2_fusion_laws.csv")
    labels_short = {
        "F1_avg_3exp_E1_E2_E3": "F1: Equal Avg (3-exp)",
        "F1b_avg_2exp_E1_E2": "F1b: Avg (Enc+RCN)",
        "F1c_avg_2exp_E1_E3": "F1c: Avg (Enc+Evid)",
        "F2_fixed_poe_3exp_CPoE": "F2: Fixed PoE (3-exp)",
        "F2b_fixed_poe_2exp_E1_E2": "F2b: CPoE (Enc+RCN)",
        "F2c_fixed_poe_2exp_E1_E3": "F2c: PoE (Enc+Evid)",
        "F3_weighted_temp_poe": "F3: Weighted+Temp PoE",
        "F4_lr_stack_unified_raw": "F4: LR Stack (Raw)",
        "F4b_lr_stack_expert_probs": "F4b: LR Stack (Probs)",
        "F5_lgbm_unified_raw": "F5: LightGBM (Raw)",
        "F6_conditional_gating": "F6: Conditional Gating",
    }
    colors = {
        "F1": PAL["blue"], "F2": PAL["red"], "F3": PAL["amber"],
        "F4": PAL["teal"], "F5": PAL["purple"], "F6": PAL["navy"],
    }

    # Explicit per-point (dx, dy) label offsets + light leader lines for zero overlap
    offsets_oof = {
        "F6_conditional_gating": (14, 14),
        "F3_weighted_temp_poe": (16, 12),
        "F4_lr_stack_unified_raw": (16, -10),
        "F4b_lr_stack_expert_probs": (16, 4),
        "F5_lgbm_unified_raw": (2, -22),
        "F1b_avg_2exp_E1_E2": (12, 8),
        "F1c_avg_2exp_E1_E3": (12, -16),
        "F1_avg_3exp_E1_E2_E3": (10, -2),
        "F2c_fixed_poe_2exp_E1_E3": (-28, 12),
        "F2_fixed_poe_3exp_CPoE": (-40, -18),
        "F2b_fixed_poe_2exp_E1_E2": (-46, -16),
    }
    offsets_dev = {
        "F4b_lr_stack_expert_probs": (10, 4),
        "F5_lgbm_unified_raw": (12, 4),
        "F6_conditional_gating": (-6, 14),
        "F2c_fixed_poe_2exp_E1_E3": (-78, -6),
        "F3_weighted_temp_poe": (18, 12),
        "F4_lr_stack_unified_raw": (-62, -26),
        "F2_fixed_poe_3exp_CPoE": (14, -12),
        "F1c_avg_2exp_E1_E3": (10, 4),
        "F1b_avg_2exp_E1_E2": (10, -12),
        "F1_avg_3exp_E1_E2_E3": (-28, 12),
        "F2b_fixed_poe_2exp_E1_E2": (10, -2),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2))
    for ax, split, title, omap in (
        (axes[0], "train_url5fold_oof", "Train URL 5-Fold OOF (n=3,448)", offsets_oof),
        (axes[1], "dev_all_308", "Zero-Shot Dev (n=308)", offsets_dev),
    ):
        sub = df[df["eval_subset"] == split]
        for _, r in sub.iterrows():
            key = str(r["model"])
            fam = key[:2]
            c = colors.get(fam, PAL["gray"])
            mk = "D" if key in ("F2_fixed_poe_3exp_CPoE", "F3_weighted_temp_poe", "F4_lr_stack_unified_raw", "F5_lgbm_unified_raw", "F6_conditional_gating") else "o"
            sz = 115 if mk == "D" else 75
            ax.scatter(r["ece_10"], r["macro_f1"], s=sz, color=c, marker=mk, alpha=0.92, edgecolor="white", linewidth=1.2, zorder=4)
            dx, dy = omap.get(key, (8, 4))
            ax.annotate(
                labels_short.get(key, key),
                (r["ece_10"], r["macro_f1"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                color=PAL["slate"],
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=1, shrinkB=4),
                zorder=5,
            )
        ax.set_xlabel("ECE-10 (← Better Calibration)")
        ax.set_ylabel("Macro-F1 (↑ Better)")
        ax.set_title(title)
        ax.text(0.02, 0.96, "Ideal: Top-Left\n(High F1, Low ECE)", transform=ax.transAxes,
                fontsize=8.2, va="top", color=PAL["teal"],
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=PAL["teal"], alpha=0.7))
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.set_xlim(max(0.0, x0 - 0.012), x1 + 0.032)
        ax.set_ylim(y0 - 0.006, y1 + 0.012)

    fig.suptitle("Phase 6 Track 2: 6 Fusion Laws — Macro-F1 vs Calibration Trade-off", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_P6_DIR / "fig_p6_03_fusion_laws_pareto.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig04_macro_f1_router_3axis() -> Path:
    df = pd.read_csv(OUT_P6_DIR / "t3_macro_f1_routing_curves.csv")
    sub = df[(df["target"] == "A1_ArchC_Sibling_Stacking") & (df["eval_subset"] == "dev_disjoint_190") & (df["level"].isin(["row", "row_tie_avg"]))]
    routers = [
        ("random_200seed", "Random (200s)", PAL["light_gray"], "--", "o"),
        ("b9_vote_entropy", "B9 Vote Entropy", PAL["amber"], "-.", "s"),
        ("u_acc", "U_acc (Unweighted)", PAL["blue"], "-", "^"),
        ("u_f1_sw", "U_f1_sw (Inv-Prior SW)", PAL["teal"], "-", "D"),
        ("u_marg_f1", "U_marg_f1 (Marginal)", PAL["purple"], "-", "P"),
        ("NON_DEPLOYABLE_ORACLE", "Oracle (Non-Deployable)", PAL["red"], ":", "*"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), sharey=True)
    for ax, xcol, xlabel in (
        (axes[0], "row_pct", "Routed Questions (Row %)"),
        (axes[1], "turn_pct", "Touched Turns (Turn Call %)"),
        (axes[2], "qwen_weighted_4to1_pct", "Measured Qwen Cost (Prompt + 4×Comp %)"),
    ):
        for rkey, lbl, c, ls, mk in routers:
            rs = sub[sub["router"] == rkey].sort_values(xcol)
            if len(rs) == 0:
                continue
            ax.plot(rs[xcol], rs["macro_f1"], color=c, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, label=lbl, alpha=0.92)
        ax.set_xlabel(xlabel)
        ax.set_xlim(-2, 102)
        if ax is axes[0]:
            ax.set_ylabel("Macro-F1 (Disjoint-190)")
        ax.set_title(f"Cost Axis: {xlabel.split('(')[0].strip()}")
    axes[2].legend(loc="lower right", fontsize=8.2, frameon=True)
    fig.suptitle("Phase 6 Track 3: Macro-F1-Aware Utility Routers Across 3 Cost Axes (WeakBase → Arch C+Sibling, Disjoint-190)", fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG_P6_DIR / "fig_p6_04_macro_f1_router_3axis.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig05_e2e_router_stacking_pareto() -> Path:
    df_a = pd.read_csv(OUT_P6_DIR / "t3_macro_f1_routing_curves.csv")
    df_b = pd.read_csv(OUT_P6_DIR / "t3_strong_encoder_routing.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Panel A: Weak Base -> Arch C+Sibling Stacking vs Exp 5.3 Evidence Override vs Exp 5.5a Judge Override (Dev 308)
    ax = axes[0]
    for tgt, rnm, lbl, c, ls, mk in (
        ("A3_Exp5_Judge_Override", "u_marg_f1", "A3: Judge Override (u_marg_f1)", PAL["purple"], "-", "^"),
        ("A2_Exp3_Evidence_Override", "b9_vote_entropy", "A2: Evid Override (b9_entropy)", PAL["amber"], "-.", "s"),
        ("A1_ArchC_Sibling_Stacking", "u_acc", "A1: Arch C+Sib (u_acc)", PAL["teal"], "--", "D"),
        ("A1_ArchC_Sibling_Stacking", "random_200seed", "Random -> Arch C+Sib", PAL["light_gray"], "--", "."),
    ):
        rs = df_a[(df_a["target"] == tgt) & (df_a["eval_subset"] == "dev_all_308") & (df_a["router"] == rnm) & (df_a["level"].isin(["row", "row_tie_avg"]))].sort_values("row_pct")
        ax.plot(rs["row_pct"], rs["macro_f1"], color=c, linestyle=ls, marker=mk, linewidth=2.1, markersize=5.8, label=lbl)
    ax.axvline(25, color=PAL["gray"], linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_title("Panel A: Weak Base (0.590) → Stacking vs Override (Dev 308)")
    ax.set_xlabel("Routed Questions (Row %)")
    ax.set_ylabel("Macro-F1")
    ax.set_xlim(-2, 102)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel B: Strong Encoder (SG43+D0 avg) -> M9 Unified Stacking & M8 Single-LLM (Train OOF & Dev 308)
    ax = axes[1]
    for tgt, split, rnm, lbl, c, ls, mk in (
        ("B1_M9_Unified_Stacking", "train_url5fold_oof", "enc_entropy", "B1: M9 Unified (OOF, enc_entropy)", PAL["navy"], "-", "D"),
        ("B1_M9_Unified_Stacking", "dev_all_308", "u_acc", "B1: M9 Unified (Dev, u_acc)", PAL["teal"], "-", "D"),
        ("B2_M8_Enc_QwenEvid_SingleLLM", "dev_all_308", "u_acc", "B2: M8 Single-LLM (Dev, u_acc)", PAL["amber"], "--", "s"),
        ("B1_M9_Unified_Stacking", "dev_all_308", "enc_entropy", "B1: M9 (Dev, enc_entropy)", PAL["blue"], "-.", "^"),
        ("B1_M9_Unified_Stacking", "dev_all_308", "random_200seed", "B1: M9 (Dev, Random)", PAL["light_gray"], "--", "."),
    ):
        rs = df_b[(df_b["target"] == tgt) & (df_b["eval_subset"] == split) & (df_b["router"] == rnm) & (df_b["level"].isin(["row", "row_tie_avg"]))].sort_values("row_pct")
        ax.plot(rs["row_pct"], rs["macro_f1"], color=c, linestyle=ls, marker=mk, linewidth=2.1, markersize=5.8, label=lbl)
    ax.axvline(25, color=PAL["gray"], linestyle=":", linewidth=1.0, alpha=0.6)
    ax.text(
        27, 0.684,
        "25% rows ≈ 32% turns\n≈ 36–39% Qwen 4:1 cost\n+ 25% Llama (M9 only;\nM8 = Qwen only)",
        fontsize=7.3, color=PAL["slate"], va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor=PAL["light_gray"], alpha=0.9),
    )
    ax.set_title("Panel B: Strong Encoder (SG43+D0) → Unified Stacking")
    ax.set_xlabel("Routed Questions (Row %)")
    ax.set_ylabel("Macro-F1")
    ax.set_xlim(-2, 102)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle("Phase 6 Track 3: End-to-End Router → Stacking vs Hard Override Pareto Curves", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_P6_DIR / "fig_p6_05_e2e_router_stacking_pareto.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig06_turn_frontier_and_judge_comp() -> Path:
    t0 = pd.read_csv(OUT_P6_DIR / "t0_unified_baselines.csv")
    t2 = pd.read_csv(OUT_P6_DIR / "t2_feature_progression.csv")
    t1_j = pd.read_csv(OUT_P6_DIR / "t1_judge_vs_arch_c.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    pts = []
    # Add baselines
    for key, lbl, c, mk in (
        ("our_internal_ensemble_raw", "Internal Ens Raw", PAL["gray"], "o"),
        ("cpoe_sg43_sel", "cpoe SG43 (sel)", PAL["blue"], "s"),
        ("cpoe_d0_sel", "cpoe D0 (sel)", PAL["blue"], "^"),
        ("cpoe_concepts_rcn_lr", "Llama Concepts LR", PAL["amber"], "o"),
        ("cpoe_poe_sg43_sel", "cpoe CPoE(SG43)", PAL["amber"], "D"),
        ("our_qwen_exp3_evidence", "Qwen Evidence", PAL["teal"], "o"),
        ("our_qwen_exp5_judge", "Qwen Judge", PAL["teal"], "^"),
        ("our_arch_c_nested_clean", "Arch C (Clean)", PAL["teal"], "D"),
        ("ext_clac_encoder", "Ext: CLaC Enc", PAL["purple"], "s"),
        ("ext_clac_prompt", "Ext: CLaC Prompt", PAL["purple"], "P"),
        ("ext_cse_uoi_s2", "Ext: CSE-UOI S2", PAL["red"], "*"),
    ):
        r = t0[(t0["model"] == key) & (t0["eval_subset"] == "dev_all_308")]
        if len(r):
            pts.append((float(r.iloc[0]["same_false_div"]), float(r.iloc[0]["mixed_exact"]), lbl, c, mk, float(r.iloc[0]["macro_f1"])))

    # Add Unified M9, M8 & M6 from Track 2
    for key, lbl, c, mk in (
        ("M9_unified_no_ourbase", "Phase6 M9 Unified", PAL["navy"], "D"),
        ("M8_enc_plus_qwen_evid_sib", "Phase6 M8 Enc+Evid", PAL["navy"], "s"),
        ("M6_archc_plus_llama_concepts", "Phase6 M6 ArchC+RCN", PAL["teal"], "P"),
    ):
        r = t2[(t2["model"] == key) & (t2["eval_subset"] == "dev_all_308")]
        if len(r):
            pts.append((float(r.iloc[0]["same_false_div"]), float(r.iloc[0]["mixed_exact"]), lbl, c, mk, float(r.iloc[0]["macro_f1"])))

    # Clean jitter-free offsets + leader arrows (especially separating the 3 points at (11, 11))
    offsets = {
        "Internal Ens Raw": (10, -4),
        "cpoe SG43 (sel)": (-56, 26),
        "cpoe D0 (sel)": (10, 6),
        "Llama Concepts LR": (10, -18),
        "cpoe CPoE(SG43)": (10, -16),
        "Qwen Evidence": (16, 26),
        "Qwen Judge": (-44, -26),
        "Arch C (Clean)": (14, 12),
        "Ext: CLaC Enc": (-60, -14),
        "Ext: CLaC Prompt": (10, -4),
        "Ext: CSE-UOI S2": (10, 6),
        "Phase6 M9 Unified": (10, 12),
        "Phase6 M8 Enc+Evid": (-62, -24),
        "Phase6 M6 ArchC+RCN": (-56, 18),
    }
    for x_v, y_v, lbl, c, mk, f1 in pts:
        ax1.scatter(x_v, y_v, s=max(70, (f1 - 0.50) * 520), color=c, marker=mk, alpha=0.9, edgecolor="white", linewidth=1.1, zorder=4)
        dx, dy = offsets.get(lbl, (8, 4))
        ax1.annotate(
            f"{lbl}\n({f1:.3f})",
            (x_v, y_v),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            color=PAL["slate"],
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75, shrinkA=1, shrinkB=5),
            zorder=5,
        )

    ax1.set_xlabel("StrictSame False-Divergence (/49, ← Better)")
    ax1.set_ylabel("StrictMixed Exact Match (/37, ↑ Better)")
    ax1.set_title("Turn-Level Structural Frontier on Dev 308\n(Bubble size ~ Dev Macro-F1)")
    ax1.set_xlim(1.5, 16.0)
    ax1.set_ylim(3.0, 21.0)
    ax1.text(0.03, 0.96, "Ideal: Top-Left\n(High Mixed, Low False-Div)", transform=ax1.transAxes,
             fontsize=8.2, va="top", color=PAL["teal"],
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=PAL["teal"], alpha=0.7))

    # Right panel: Judge vs Arch C (+Sibling) 2x2 complementarity on Dev 308 & Disjoint-190
    ov = t1_j[t1_j["slice_group"] == "overall"].reset_index(drop=True)
    cats = ["Both\nCorrect", "Judge Rescues\nArch C+Sib", "Arch C+Sib\nRescues Judge", "Both\nWrong"]
    xc = np.arange(len(cats))
    for off, sname, color in ((-0.19, "dev_all_308", PAL["navy"]), (0.19, "dev_disjoint_190", PAL["teal"])):
        r = ov[ov["slice_name"] == sname].iloc[0]
        vals = [int(r["both_correct"]), int(r["judge_rescues_arch_c"]), int(r["arch_c_rescues_judge"]), int(r["both_wrong"])]
        bars = ax2.bar(xc + off, vals, width=0.36, color=color, alpha=0.92, label=f"{sname} (Union={r['oracle_union_acc']:.1%})")
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, str(v), ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PAL["slate"])
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=9)
    ax2.set_ylabel("Question Count")
    ax2.set_title("Qwen Judge vs Arch C+Sibling\nRow-Level Complementarity (Dev)")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax2.set_ylim(0, max(int(ov["both_correct"].max()) + 30, 220))

    fig.suptitle("Phase 6: Turn-Level Structural Frontier & Judge vs Arch C+Sibling Complementarity", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_P6_DIR / "fig_p6_06_turn_frontier_and_judge_comp.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all() -> list[Path]:
    ensure_p6_dirs()
    outs = [
        fig01_arch_c_ablation_placebo(),
        fig02_cross_branch_progression(),
        fig03_fusion_laws_pareto(),
        fig04_macro_f1_router_3axis(),
        fig05_e2e_router_stacking_pareto(),
        fig06_turn_frontier_and_judge_comp(),
    ]
    for p in outs:
        print(f"[FIG] Saved {p} ({p.stat().st_size:,} bytes)")
    return outs


if __name__ == "__main__":
    generate_all()
