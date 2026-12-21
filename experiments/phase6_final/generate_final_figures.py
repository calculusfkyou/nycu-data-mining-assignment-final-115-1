"""GOAL 4E: Generate 8 publication-grade 16:9 figures strictly from outputs/phase6_final/*.csv.

Key figures (fig01, fig03, fig04, fig05, fig06, fig07) export PNG (300 DPI) + SVG + PDF.
fig02 and fig08 export PNG (300 DPI).
Zero hardcoded metric values: every number is read directly from frozen CSVs/JSONs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))

from common_final import FIG_FINAL_DIR, LABELS, OUT_FINAL_DIR, PORTABLE_DIR, ensure_final_dirs  # noqa: E402

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafbfc",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

COLORS = {
    "oof": "#2b6cb0",
    "dev": "#2f855a",
    "disj": "#b7791f",
    "eval": "#c53030",
    "e1": "#3182ce",
    "e2": "#805ad5",
    "e3": "#dd6b20",
    "f4b": "#c53030",
    "f1": "#718096",
    "archc": "#2f855a",
    "m6": "#2c7a7b",
    "m10": "#2b6cb0",
    "f6": "#d69e2e",
}


def _save(fig: plt.Figure, name: str, vec: bool = False) -> None:
    fig.savefig(FIG_FINAL_DIR / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    if vec:
        fig.savefig(FIG_FINAL_DIR / f"{name}.svg", bbox_inches="tight", facecolor="white")
        fig.savefig(FIG_FINAL_DIR / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig01_research_progression() -> None:
    sb = pd.read_csv(OUT_FINAL_DIR / "unified_scoreboard.csv")
    order = [
        "majority_ambivalent", "tfidf_lr", "A0_base_only", "our_arch_c_nested_clean",
        "M6_archc_plus_llama_concepts", "M1_sg43_sel_raw", "M3a_sg43_d0_avg_raw",
        "F1_avg_3exp_E1_E2_E3", "F2_fixed_poe_3exp_CPoE", "F4b_lr_stack_expert_probs",
        "F6_conditional_gating", "M10_unified_full",
    ]
    sub = sb.set_index("model_id").loc[[m for m in order if m in sb["model_id"].values]].reset_index()
    short_names = {
        "majority_ambivalent": "Majority",
        "tfidf_lr": "TF-IDF\n+LR",
        "A0_base_only": "Base-9\n(A0)",
        "our_arch_c_nested_clean": "Arch C\n(Orig)",
        "M6_archc_plus_llama_concepts": "M6\n(Ext AC)",
        "M1_sg43_sel_raw": "SG43\n(sel)",
        "M3a_sg43_d0_avg_raw": "E1\nSG43+D0",
        "F1_avg_3exp_E1_E2_E3": "F1\n3-Avg",
        "F2_fixed_poe_3exp_CPoE": "F2\nCPoE",
        "F4b_lr_stack_expert_probs": "F4b\nStack",
        "F6_conditional_gating": "F6\nGating",
        "M10_unified_full": "M10\nFull",
    }
    labels = [short_names.get(m, m) for m in sub["model_id"]]
    x = np.arange(len(sub))
    w = 0.20

    fig, ax = plt.subplots(figsize=(14.4, 8.1))
    for i, (col, lbl, clr) in enumerate([
        ("oof_f1", "Train Audited OOF (n=3,448)", COLORS["oof"]),
        ("dev_f1", "Dev All (n=308)", COLORS["dev"]),
        ("disj_f1", "Dev Disjoint-URL (n=190)", COLORS["disj"]),
        ("eval_f1", "Eval 237 Public Offline*", COLORS["eval"]),
    ]):
        vals = sub[col].to_numpy(float)
        bars = ax.bar(x + (i - 1.5) * w, np.nan_to_num(vals, nan=0.0), w, label=lbl, color=clr, alpha=0.9)
        for bx, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bx.get_x() + bx.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
            elif col == "eval_f1":
                ax.text(bx.get_x() + bx.get_width() / 2, 0.22, "N/A", ha="center", va="bottom", fontsize=6.0, rotation=90, color="#a0aec0")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0.20, 0.96)
    ax.set_ylabel("Macro-F1 (3-class Clarity)")
    ax.set_title("CLARITY Complete Research Progression: Baselines → Arch C → Teammate Encoders → Expert Fusion")
    ax.legend(loc="upper left", ncol=2, fontsize=9.5)
    fig.text(
        0.01, -0.01,
        "*Public-label offline reevaluation (NOT official leaderboard). N/A = Phase 3 neural checkpoints not saved on disk (Arch C/M6/M10). "
        "F4b/F6 OOF uses strict outer-fold isolation conditional on frozen sel encoders.",
        fontsize=8, color="#4a5568",
    )
    fig.tight_layout()
    _save(fig, "fig01_research_progression", vec=True)


def fig02_same_answer_diff_subq() -> None:
    cal = pd.read_csv(OUT_FINAL_DIR / "calibration_summary.csv")
    order = [
        ("majority_ambivalent", "Majority"),
        ("A0_base_only", "Base-9 (A0)"),
        ("our_arch_c_nested_clean", "Arch C"),
        ("M6_archc_plus_llama_concepts", "M6"),
        ("M1_sg43_sel_raw", "SG43 sel"),
        ("M3a_sg43_d0_avg_raw", "E1 Avg"),
        ("our_qwen_exp3_evidence", "Qwen Evid"),
        ("F1_avg_3exp_E1_E2_E3", "F1 3-Avg"),
        ("F2_fixed_poe_3exp_CPoE", "F2 CPoE"),
        ("F4b_lr_stack_expert_probs", "F4b Stack"),
        ("F6_conditional_gating", "F6 Gating"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 8.1))
    for ax, subset, title in [
        (axes[0], "train_url5fold_oof", "Train Audited OOF Turn Diagnostics"),
        (axes[1], "dev_all_308", "Dev 308 Turn Diagnostics"),
    ]:
        xs, me_rates, sf_rates, xlbls = [], [], [], []
        mn = sn = 0
        for mid, lbl in order:
            r = cal[(cal["model"] == mid) & (cal["eval_subset"] == subset)]
            if r.empty:
                continue
            row = r.iloc[0]
            mn, sn = int(row["mixed_n"]), int(row["same_n"])
            me_rates.append(100.0 * float(row["mixed_exact"]) / max(mn, 1))
            sf_rates.append(100.0 * float(row["same_false_div"]) / max(sn, 1))
            xlbls.append(lbl)
        y = np.arange(len(xlbls))
        ax.barh(y - 0.19, me_rates, 0.36, label=f"Mixed Exact % (higher better, n={mn})", color="#2f855a", alpha=0.9)
        ax.barh(y + 0.19, sf_rates, 0.36, label=f"Same False-Div % (lower better, n={sn})", color="#c53030", alpha=0.85)
        for yi, mv, sv in zip(y, me_rates, sf_rates):
            ax.text(mv + 0.8, yi - 0.19, f"{mv:.1f}%", va="center", fontsize=8)
            ax.text(sv + 0.8, yi + 0.19, f"{sv:.1f}%", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(xlbls, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 62)
        ax.set_xlabel("Turn Percentage (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8.8)

    fig.suptitle("Same-Answer Different-Subquestion Problem: Mixed Exact vs Same False-Divergence", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig02_same_answer_diff_subq", vec=False)


def fig03_arch_c_vs_f4b_architecture() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 8.1))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.grid(False)

    def _box(ax, x, y, w, h, text, fc, ec="#2d3748", fs=9.5, fw="normal"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.22", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=fw, color="#1a202c")

    def _arr(ax, x1, y1, x2, y2, color="#4a5568", ls="-", lw=1.6):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=color, lw=lw, linestyle=ls))

    sb = pd.read_csv(OUT_FINAL_DIR / "unified_scoreboard.csv").set_index("model_id")
    ac = sb.loc["our_arch_c_nested_clean"]
    f4 = sb.loc["F4b_lr_stack_expert_probs"]

    # Left: Arch C
    ax = axes[0]
    ax.set_title("Arch C — Original Research Contribution (No Teammate Encoder)", fontsize=12.5, fontweight="bold", pad=12)
    _box(ax, 0.5, 6.8, 4.0, 2.0, "Phase 2/3 Base-9\n(L3b, RoBERTa, DeBERTa,\nEnsemble Raw + Entropy\n+ Disagreement + BGE)\n18-dim", "#ebf8ff", "#2b6cb0", 9)
    _box(ax, 5.5, 6.8, 4.0, 2.0, "Qwen3.5-9B Evidence\n(Turn-joint, think=False)\nSufficiency (4-dim)\n+ Quote Grounding &\nMissing Info (3-dim)", "#fffaf0", "#dd6b20", 9)
    _box(ax, 2.2, 3.8, 5.6, 1.4, "StandardScaler + L2 Logistic Regression\n(25-dim, nested URL 5-fold CV for C)", "#f0fff4", "#2f855a", 9.5, "bold")
    _box(ax, 1.6, 1.0, 6.8, 1.6, f"Output: 3-class Clarity Probs\nOOF={ac['oof_f1']:.4f} | Dev={ac['dev_f1']:.4f} | Disj={ac['disj_f1']:.4f}\nEval: Unavailable (Phase 3 ckpts not saved)", "#e6fffa", "#2c7a7b", 9.5)
    _arr(ax, 2.5, 6.75, 4.2, 5.3)
    _arr(ax, 7.5, 6.75, 5.8, 5.3)
    _arr(ax, 5.0, 3.75, 5.0, 2.7)

    # Right: F4b
    ax = axes[1]
    ax.set_title("F4b — Primary 3-Expert LR Stacking (Audited Strict Isolation)", fontsize=12.5, fontweight="bold", pad=12)
    _box(ax, 0.25, 6.8, 2.9, 2.1, "Expert 1 (E1)\nSG43 (sel) + D0 (sel)\nAverage Probs\n(3-dim)\n*Val-selected ckpt", "#ebf8ff", "#2b6cb0", 8.6)
    _box(ax, 3.55, 6.8, 2.9, 2.1, "Expert 2 (E2u)\nLlama-3.1-8B\n16 R/C/N Concepts\n→ Nested LR\n(3-dim)", "#faf5ff", "#805ad5", 8.6)
    _box(ax, 6.85, 6.8, 2.9, 2.1, "Expert 3 (E3u)\nQwen Evidence (7d)\n+ Sibling Rel (7d)\n→ Nested LR\n(3-dim)", "#fffaf0", "#dd6b20", 8.6)
    # Explicit E1 -> E3 coupling annotation (clear above E2 box)
    ax.annotate("", xy=(8.3, 8.95), xytext=(1.7, 8.95), arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.8, linestyle="--", connectionstyle="arc3,rad=-0.09"))
    ax.text(5.0, 9.72, "Coupling: sib_ml_cr_gap_to_max from E1 P(CR)", ha="center", va="center", fontsize=8.1, color="#c53030", fontweight="bold")
    _box(ax, 1.8, 3.8, 6.4, 1.4, "Concatenated 9-dim Expert Probs [E1, E2u, E3u]\n→ StandardScaler + L2 Logistic Regression\n(Strict outer-fold isolation: inner refit of E2u/E3u)", "#fff5f5", "#c53030", 9.1, "bold")
    ev_txt = f"{f4['eval_f1']:.4f}" if pd.notna(f4["eval_f1"]) else "N/A"
    _box(ax, 1.3, 1.0, 7.4, 1.6, f"Output: 3-class Clarity Probs\nOOF={f4['oof_f1']:.4f} | Dev={f4['dev_f1']:.4f} | Disj={f4['disj_f1']:.4f} | Eval={ev_txt}*\nFair Control F1 (3-Expert Avg): identical [E1, E2u, E3u]", "#fff5f5", "#9b2c2c", 9.1)
    _arr(ax, 1.7, 6.75, 3.2, 5.3)
    _arr(ax, 5.0, 6.75, 5.0, 5.3)
    _arr(ax, 8.3, 6.75, 6.8, 5.3)
    _arr(ax, 5.0, 3.75, 5.0, 2.7)

    fig.text(0.01, -0.01, "*Eval 237 = public-label offline reevaluation. Note E3 is NOT fully independent of E1 due to sib_ml_cr_gap_to_max.", fontsize=8.2, color="#4a5568")
    fig.tight_layout()
    _save(fig, "fig03_arch_c_vs_f4b_architecture", vec=True)


def fig04_expert_complementarity() -> None:
    comp = pd.read_csv(OUT_FINAL_DIR / "expert_complementarity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 6.8))

    # Panel 1: Pairwise Agreement & Double-Fault on Train OOF
    pw = comp[(comp["eval_subset"] == "train_url5fold_oof") & (comp["section"] == "pairwise")].set_index("metric_key")
    pairs = ["E1_E2", "E1_E3", "E2_E3"]
    agree = [100 * pw.loc[p, "value_1"] for p in pairs]
    dfault = [100 * pw.loc[p, "value_2"] for p in pairs]
    x = np.arange(3)
    axes[0].bar(x - 0.18, agree, 0.35, label="Agreement %", color="#3182ce")
    axes[0].bar(x + 0.18, dfault, 0.35, label="Double-Fault %", color="#c53030")
    for xi, a, d in zip(x, agree, dfault):
        axes[0].text(xi - 0.18, a + 1.2, f"{a:.1f}%", ha="center", fontsize=8.5)
        axes[0].text(xi + 0.18, d + 1.2, f"{d:.1f}%", ha="center", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["E1 vs E2\n(Enc-Llama)", "E1 vs E3\n(Enc-Qwen)", "E2 vs E3\n(Llama-Qwen)"], fontsize=9)
    axes[0].set_ylim(0, 95)
    axes[0].set_title("Pairwise Agreement & Double-Fault\n(Train Audited OOF, n=3,448)")
    axes[0].legend(fontsize=8.5)

    # Panel 2: Unique Correct & All-Wrong Coverage (OOF vs Dev)
    cov_keys = ["unique_correct_E1_only", "unique_correct_E2_only", "unique_correct_E3_only", "all_3_experts_wrong"]
    cov_lbls = ["Only E1\nCorrect", "Only E2\nCorrect", "Only E3\nCorrect", "All 3\nWrong"]
    x2 = np.arange(4)
    for off, sub_k, lbl, clr in [(-0.18, "train_url5fold_oof", "OOF (n=3,448)", COLORS["oof"]), (0.18, "dev_all_308", "Dev (n=308)", COLORS["dev"])]:
        cs = comp[(comp["eval_subset"] == sub_k) & (comp["section"] == "coverage")].set_index("metric_key")
        vals = [100 * cs.loc[k, "value_1"] for k in cov_keys]
        axes[1].bar(x2 + off, vals, 0.34, label=lbl, color=clr, alpha=0.9)
        for xi, v in zip(x2, vals):
            axes[1].text(xi + off, v + 0.4, f"{v:.1f}%", ha="center", fontsize=7.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cov_lbls, fontsize=9)
    axes[1].set_ylim(0, 26)
    ora_oof = 100.0 * float(comp[(comp["eval_subset"] == "train_url5fold_oof") & (comp["metric_key"] == "oracle_at_least_1_correct")]["value_1"].iloc[0])
    ora_dev = 100.0 * float(comp[(comp["eval_subset"] == "dev_all_308") & (comp["metric_key"] == "oracle_at_least_1_correct")]["value_1"].iloc[0])
    axes[1].set_title(f"Unique Correct & Unsolved Cases\n(Oracle ≥1 right: {ora_oof:.1f}% OOF / {ora_dev:.1f}% Dev)")
    axes[1].legend(fontsize=8.5)

    # Panel 3: Per-class recall of E1, E2, E3 (Train OOF)
    pc = comp[(comp["eval_subset"] == "train_url5fold_oof") & (comp["section"] == "per_class_recall")].set_index("metric_key")
    x3 = np.arange(3)
    w = 0.25
    for i, (vc, ename, clr) in enumerate([("value_1", "E1 (SG43+D0)", COLORS["e1"]), ("value_2", "E2 (Llama RCN)", COLORS["e2"]), ("value_3", "E3 (Qwen Evid+Sib)", COLORS["e3"])]):
        vals = [100 * pc.loc[c, vc] for c in LABELS]
        axes[2].bar(x3 + (i - 1) * w, vals, w, label=ename, color=clr, alpha=0.9)
        for xi, v in zip(x3, vals):
            axes[2].text(xi + (i - 1) * w, v + 1.2, f"{v:.1f}%", ha="center", fontsize=7.2)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(["Clear Reply\n(n=1,052)", "Ambivalent\n(n=2,040)", "Clear Non-Reply\n(n=356)"], fontsize=9)
    axes[2].set_ylim(0, 100)
    axes[2].set_title("Per-Class Recall by Expert\n(Train Audited OOF)")
    axes[2].legend(fontsize=8.2)

    fig.suptitle("F4b Expert Complementarity: Agreement, Unique Coverage & Class Specialization", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig04_expert_complementarity", vec=True)


def fig05_ablation_and_f4b_vs_avg() -> None:
    abl = pd.read_csv(OUT_FINAL_DIR / "expert_ablation.csv")
    fva = pd.read_csv(OUT_FINAL_DIR / "f4b_vs_average.csv")
    coef = json.loads((OUT_FINAL_DIR / "f4b_lr_coefficients.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 7.0))

    # Panel 1: 7-subset Expert ablation (OOF & Dev)
    e_order = ["E1_only", "E2_only", "E3_only_with_enc_sib", "E3_only_no_enc_sib_diag", "E1+E2", "E1+E3", "E2+E3_with_enc_sib", "E1+E2+E3_no_enc_sib_diag", "E1+E2+E3_F4b_original"]
    e_lbls = ["E1", "E2", "E3 (w/E1sib)", "E3 (pure)*", "E1+E2", "E1+E3", "E2+E3", "F4b (pure E3)*", "F4b (Orig)"]
    y = np.arange(len(e_order))
    oof_v = [abl[(abl["model"] == m) & (abl["eval_subset"] == "train_url5fold_oof")]["macro_f1"].iloc[0] for m in e_order]
    dev_v = [abl[(abl["model"] == m) & (abl["eval_subset"] == "dev_all_308")]["macro_f1"].iloc[0] for m in e_order]
    axes[0].barh(y - 0.19, oof_v, 0.36, label="OOF (n=3,448)", color=COLORS["oof"], alpha=0.9)
    axes[0].barh(y + 0.19, dev_v, 0.36, label="Dev (n=308)", color=COLORS["dev"], alpha=0.9)
    for yi, o, d in zip(y, oof_v, dev_v):
        axes[0].text(o + 0.004, yi - 0.19, f"{o:.3f}", va="center", fontsize=7.5)
        axes[0].text(d + 0.004, yi + 0.19, f"{d:.3f}", va="center", fontsize=7.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(e_lbls, fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.48, 0.86)
    axes[0].set_xlabel("Macro-F1")
    axes[0].set_title("7-Subset Expert Ablation\n(*diag without E1-coupled sib)")
    axes[0].legend(loc="upper right", fontsize=8.2)

    # Panel 2: F4b vs F1 & diagnostic controls
    v_order = ["F1_avg_3exp_E1_E2_E3", "diag_F1_intercept_recal_only", "diag_scalar_weighted_avg", "F4b_lr_stack_expert_probs"]
    v_lbls = ["F1 Equal\nAverage", "F1 + Prior\nIntercept", "Scalar\nWeighted Avg", "F4b 9×3\nLR Stack"]
    x2 = np.arange(len(v_order))
    w = 0.25
    for i, (sub_k, lbl, clr) in enumerate([("train_url5fold_oof", "OOF", COLORS["oof"]), ("dev_all_308", "Dev 308", COLORS["dev"]), ("dev_disjoint_190", "Disj 190", COLORS["disj"])]):
        vals = [fva[(fva["model"] == m) & (fva["eval_subset"] == sub_k)]["macro_f1"].iloc[0] for m in v_order]
        axes[1].bar(x2 + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.9)
        for xi, v in zip(x2, vals):
            axes[1].text(xi + (i - 1) * w, v + 0.004, f"{v:.3f}", ha="center", fontsize=6.8, rotation=90)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(v_lbls, fontsize=8.5)
    axes[1].set_ylim(0.62, 0.89)
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title("F4b vs Simple Average & Controls\n(Identical [E1, E2u, E3u] Probs)")
    axes[1].legend(loc="upper left", fontsize=8.2)

    # Panel 3: F4b Standardized LR Coefficients (3x9 heatmap)
    mat = np.asarray(coef["full_train_coef_3x9"], dtype=float)
    im = axes[2].imshow(mat, cmap="RdBu_r", vmin=-np.abs(mat).max(), vmax=np.abs(mat).max(), aspect="auto")
    axes[2].set_xticks(np.arange(9))
    axes[2].set_xticklabels(["E1\nCR", "E1\nAmb", "E1\nCNR", "E2\nCR", "E2\nAmb", "E2\nCNR", "E3\nCR", "E3\nAmb", "E3\nCNR"], fontsize=7.8)
    axes[2].set_yticks(np.arange(3))
    axes[2].set_yticklabels(["Out:\nCR", "Out:\nAmb", "Out:\nCNR"], fontsize=9)
    for r in range(3):
        for c in range(9):
            v = mat[r, c]
            tclr = "white" if abs(v) >= 0.32 else "black"
            axes[2].text(c, r, f"{v:+.2f}", ha="center", va="center", fontsize=7.2, color=tclr)
    axes[2].set_title(f"F4b LR Coefs (NLL-CV diag C={coef['full_train_selected_C']})\nLocked C=0.3; assoc., not causal", fontsize=11)
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    _save(fig, "fig05_ablation_and_f4b_vs_avg", vec=True)


def fig06_generalization_oof_dev_eval() -> None:
    sb = pd.read_csv(OUT_FINAL_DIR / "unified_scoreboard.csv").set_index("model_id")
    gen = pd.read_csv(OUT_FINAL_DIR / "generalization_analysis.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.2))
    # Panel 1: Trajectory across OOF -> Dev -> Disjoint -> Eval
    xs = np.arange(4)
    xlbls = ["Train Audited OOF\n(n=3,448)", "Dev All\n(n=308)", "Dev Disjoint-URL\n(n=190)", "Eval 237 Public*\n(n=237)"]
    for mid, lbl, clr, mk in [
        ("F4b_lr_stack_expert_probs", "F4b: Expert LR Stack", COLORS["f4b"], "o"),
        ("F1_avg_3exp_E1_E2_E3", "F1: 3-Expert Avg", COLORS["f1"], "s"),
        ("F2_fixed_poe_3exp_CPoE", "F2: Fixed PoE (CPoE)", "#805ad5", "^"),
        ("M3a_sg43_d0_avg_raw", "E1: SG43+D0 Avg", COLORS["e1"], "D"),
        ("M1_sg43_sel_raw", "SG43 sel", "#4a5568", "v"),
        ("F6_conditional_gating", "F6: Cond Gating", COLORS["f6"], "P"),
        ("our_qwen_exp3_evidence", "Qwen Evid (direct)", COLORS["e3"], "X"),
    ]:
        if mid not in sb.index:
            continue
        r = sb.loc[mid]
        vals = [r["oof_f1"], r["dev_f1"], r["disj_f1"], r["eval_f1"]]
        axes[0].plot(xs, vals, marker=mk, markersize=8, linewidth=2.1, label=lbl, color=clr)
        for xi, v in zip(xs, vals):
            if mid in ("F4b_lr_stack_expert_probs", "M3a_sg43_d0_avg_raw") and np.isfinite(v):
                if xi == 0:
                    dx, dy = (-0.08 if mid == "M3a_sg43_d0_avg_raw" else 0.0), (0.015 if mid == "F4b_lr_stack_expert_probs" else -0.022)
                else:
                    dx, dy = 0.0, (0.011 if mid == "F4b_lr_stack_expert_probs" else -0.017)
                axes[0].text(xi + dx, v + dy, f"{v:.3f}", ha="center", fontsize=8, color=clr, fontweight="bold")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(xlbls, fontsize=9.5)
    axes[0].set_ylim(0.58, 0.89)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("Generalization Trajectory: OOF → Dev → Disjoint → Eval 237*")
    axes[0].legend(loc="lower left", fontsize=8.3, ncol=2)

    # Panel 2: URL Resampling Simulation Summary + Composition Bar
    s56_m = float(gen[(gen["subset"] == "sim_dev_sized_56_urls") & (gen["metric"] == "mean_f1")]["value"].iloc[0])
    s56_sd = float(gen[(gen["subset"] == "sim_dev_sized_56_urls") & (gen["metric"] == "std_f1")]["value"].iloc[0])
    s56_obs = float(gen[(gen["subset"] == "sim_dev_sized_56_urls") & (gen["metric"] == "observed_f1")]["value"].iloc[0])
    s17_m = float(gen[(gen["subset"] == "sim_disjoint_sized_17_urls") & (gen["metric"] == "mean_f1")]["value"].iloc[0])
    s17_sd = float(gen[(gen["subset"] == "sim_disjoint_sized_17_urls") & (gen["metric"] == "std_f1")]["value"].iloc[0])
    s17_obs = float(gen[(gen["subset"] == "sim_disjoint_sized_17_urls") & (gen["metric"] == "observed_f1")]["value"].iloc[0])

    s56_p_raw = float(gen[(gen["subset"] == "sim_dev_sized_56_urls") & (gen["metric"] == "prob_sim_ge_observed")]["value"].iloc[0])
    s17_p_raw = float(gen[(gen["subset"] == "sim_disjoint_sized_17_urls") & (gen["metric"] == "prob_sim_ge_observed")]["value"].iloc[0])
    s56_p = "<0.0002" if s56_p_raw == 0.0 else f"={s56_p_raw:.4f}"
    s17_p = "<0.0002" if s17_p_raw == 0.0 else f"={s17_p_raw:.4f}"

    xp = np.arange(2)
    axes[1].errorbar(xp, [s56_m, s17_m], yerr=[1.96 * s56_sd, 1.96 * s17_sd], fmt="o", capsize=10, markersize=10, linewidth=2.5, color=COLORS["oof"], label="Train OOF URL-Resampled Mean ± 1.96 SD (5,000 draws)")
    axes[1].scatter(xp, [s56_obs, s17_obs], marker="*", s=260, color=COLORS["eval"], zorder=5, label="Observed F4b Score")
    axes[1].text(0, s56_obs + 0.012, f"Obs Dev={s56_obs:.4f}\nP(sim≥obs){s56_p}", ha="center", fontsize=8.8, color=COLORS["eval"], fontweight="bold")
    axes[1].text(1, s17_obs + 0.012, f"Obs Disj={s17_obs:.4f}\nP(sim≥obs){s17_p}", ha="center", fontsize=8.8, color=COLORS["eval"], fontweight="bold")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(["56 Train URLs\n(med ~665 rows)", "17 Train URLs\n(med ~197 rows)"], fontsize=10)
    axes[1].set_xlim(-0.5, 1.5)
    axes[1].set_ylim(0.50, 0.92)
    axes[1].set_ylabel("F4b Macro-F1")
    axes[1].set_title("Sampling Variance Diagnostic (5,000 URL Draws)")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.text(0.01, -0.01, "*Eval 237 = public-label offline reevaluation (NOT official leaderboard). Dev 308 and Disjoint 190 are non-independent.", fontsize=8.2, color="#4a5568")
    fig.tight_layout()
    _save(fig, "fig06_generalization_oof_dev_eval", vec=True)


def fig07_cost_performance_frontier() -> None:
    rt = pd.read_csv(OUT_FINAL_DIR / "routing_cost_summary.csv")
    sub_oof = rt[(rt["eval_subset"] == "train_url5fold_oof") & (rt["target"] == "B1_M9_Unified_Stacking") & (rt["router"] == "u_marg_f1")].sort_values("budget")
    sub_dev = rt[(rt["eval_subset"] == "dev_all_308") & (rt["target"] == "B1_M9_Unified_Stacking") & (rt["router"] == "u_marg_f1")].sort_values("budget")
    sub_m8_oof = rt[(rt["eval_subset"] == "train_url5fold_oof") & (rt["target"] == "B2_M8_Enc_QwenEvid_SingleLLM") & (rt["router"] == "u_marg_f1")].sort_values("budget")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.2))
    # Panel 1: Macro-F1 vs Measured Weighted Token % (NOT naive row %!)
    for df_s, lbl, clr, mk, dy_pt in [
        (sub_oof, "M9 (Dual-LLM) — OOF", COLORS["oof"], "o", 8),
        (sub_m8_oof, "M8 (Qwen-only) — OOF", COLORS["e3"], "s", -13),
        (sub_dev, "M9 (Dual-LLM) — Dev 308", COLORS["dev"], "^", 8),
    ]:
        axes[0].plot(df_s["combined_weighted_tok_pct"], df_s["macro_f1"], marker=mk, markersize=8, linewidth=2.2, label=lbl, color=clr)
        for _, r in df_s.iterrows():
            b = int(round(100 * r["budget"]))
            axes[0].annotate(f"{b}%r", (r["combined_weighted_tok_pct"], r["macro_f1"]), textcoords="offset points", xytext=(0, dy_pt), ha="center", fontsize=7.5, color=clr)
    axes[0].set_xlabel("Combined Weighted LLM Token % (Qwen 4:1 + Llama Prefill)*")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("Cost-Performance Frontier (Measured Token Basis)")
    axes[0].legend(loc="lower right", fontsize=9)

    # Panel 2: Cost Misattribution Comparison at 25% Row Budget (M9 OOF)
    r25 = sub_oof[sub_oof["budget"] == 0.25].iloc[0]
    metrics = ["Row\nIntervention %", "Turn Call\n%", "Qwen Prompt\nTok %", "Qwen Gen\nTok %", "Qwen 4:1\nWeighted %", "Qwen Measured\nLatency %", "Combined\nWeighted %"]
    vals = [
        r25["row_pct"], r25["turn_pct"],
        100.0 * r25["qwen_prompt_tokens"] / max(sub_oof[sub_oof["budget"] == 1.0].iloc[0]["qwen_prompt_tokens"], 1),
        100.0 * r25["qwen_completion_tokens"] / max(sub_oof[sub_oof["budget"] == 1.0].iloc[0]["qwen_completion_tokens"], 1),
        r25["qwen_weighted_4to1_pct"], r25["qwen_latency_pct"], r25["combined_weighted_tok_pct"],
    ]
    clrs = ["#a0aec0", "#718096", "#63b3ed", "#dd6b20", "#c53030", "#9b2c2c", "#2b6cb0"]
    xb = np.arange(len(metrics))
    bars = axes[1].bar(xb, vals, color=clrs, alpha=0.9)
    for bx, v in zip(bars, vals):
        axes[1].text(bx.get_x() + bx.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].axhline(25.0, color="#2d3748", linestyle="--", linewidth=1.2, label="Naive 25% row-count claim")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(metrics, fontsize=8.2)
    axes[1].set_ylim(0, 56)
    axes[1].set_ylabel("Share of 100% LLM Stack Cost (%)")
    axes[1].set_title("Why '25% Rows ≠ 75% GPU Saved' (M9 OOF @ 25% Row Budget)")
    axes[1].legend(loc="upper left", fontsize=8.8)

    fig.text(0.01, -0.01, "*Excludes fixed base encoder (SG43+D0) training/inference overhead. Qwen tokens/latency measured from JSONL; combined 4:1 weighted is model-based.", fontsize=8, color="#4a5568")
    fig.tight_layout()
    _save(fig, "fig07_cost_performance_frontier", vec=True)


def fig08_calibration_and_errors() -> None:
    cal = pd.read_csv(OUT_FINAL_DIR / "calibration_summary.csv")
    sb = pd.read_csv(OUT_FINAL_DIR / "unified_scoreboard.csv").set_index("model_id")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.0))
    # Panel 1: Calibration (ECE-10 & Brier) on Train OOF & Eval 237
    m_order = [
        ("M1_sg43_sel_raw", "SG43 sel"),
        ("M3a_sg43_d0_avg_raw", "E1 Avg"),
        ("F2_fixed_poe_3exp_CPoE", "F2 CPoE"),
        ("F1_avg_3exp_E1_E2_E3", "F1 3-Avg"),
        ("F4b_lr_stack_expert_probs", "F4b Stack"),
        ("F6_conditional_gating", "F6 Gating"),
    ]
    x = np.arange(len(m_order))
    w = 0.20
    for i, (sub_k, col, lbl, clr) in enumerate([
        ("train_url5fold_oof", "ece_10", "OOF ECE-10", "#3182ce"),
        ("eval_237_public_offline", "ece_10", "Eval 237 ECE-10", "#c53030"),
        ("train_url5fold_oof", "brier_score", "OOF Brier", "#90cdf4"),
        ("eval_237_public_offline", "brier_score", "Eval 237 Brier", "#feb2b2"),
    ]):
        vals = []
        for mid, _ in m_order:
            r = cal[(cal["model"] == mid) & (cal["eval_subset"] == sub_k)]
            vals.append(float(r.iloc[0][col]) if not r.empty and pd.notna(r.iloc[0][col]) else np.nan)
        bars = axes[0].bar(x + (i - 1.5) * w, np.nan_to_num(vals, nan=0.0), w, label=lbl, color=clr, edgecolor="#2d3748", linewidth=0.5)
        for bx, v in zip(bars, vals):
            if np.isfinite(v):
                axes[0].text(bx.get_x() + bx.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.5, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([l for _, l in m_order], fontsize=9)
    axes[0].set_ylim(0, 0.62)
    axes[0].set_ylabel("Error (Lower Is Better)")
    axes[0].set_title("Probability Calibration: ECE-10 & Multiclass Brier Score")
    axes[0].legend(loc="upper right", ncol=2, fontsize=8.3)

    # Panel 2: Per-class F1 on Eval 237 (public offline)
    e_models = [
        ("M1_sg43_sel_raw", "SG43 sel"),
        ("M3a_sg43_d0_avg_raw", "E1 Avg"),
        ("our_qwen_exp1_direct", "Qwen Dir"),
        ("our_qwen_exp3_evidence", "Qwen Evid"),
        ("F1_avg_3exp_E1_E2_E3", "F1 3-Avg"),
        ("F2_fixed_poe_3exp_CPoE", "F2 CPoE"),
        ("F4b_lr_stack_expert_probs", "F4b Stack"),
        ("F6_conditional_gating", "F6 Gating"),
    ]
    xe = np.arange(len(e_models))
    wc = 0.25
    for i, (col, lbl, clr) in enumerate([
        ("f1_cr", "Clear Reply (n=85)", "#2b6cb0"),
        ("f1_amb", "Ambivalent (n=117)", "#2f855a"),
        ("f1_cnr", "Clear Non-Reply (n=35)", "#dd6b20"),
    ]):
        vals = []
        for mid, _ in e_models:
            r = cal[(cal["model"] == mid) & (cal["eval_subset"] == "eval_237_public_offline")]
            vals.append(float(r.iloc[0][col]) if not r.empty else np.nan)
        bars = axes[1].bar(xe + (i - 1) * wc, np.nan_to_num(vals, nan=0.0), wc, label=lbl, color=clr, alpha=0.9)
        for bx, v in zip(bars, vals):
            if np.isfinite(v):
                axes[1].text(bx.get_x() + bx.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5, rotation=90)
    axes[1].set_xticks(xe)
    axes[1].set_xticklabels([l for _, l in e_models], fontsize=8.3, rotation=15)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_ylabel("Per-Class F1")
    axes[1].set_title("Eval 237 Public-Label Per-Class F1 Breakdown")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    _save(fig, "fig08_calibration_and_errors", vec=False)


def main() -> None:
    ensure_final_dirs()
    for fn in (
        fig01_research_progression,
        fig02_same_answer_diff_subq,
        fig03_arch_c_vs_f4b_architecture,
        fig04_expert_complementarity,
        fig05_ablation_and_f4b_vs_avg,
        fig06_generalization_oof_dev_eval,
        fig07_cost_performance_frontier,
        fig08_calibration_and_errors,
    ):
        fn()
        print(f"[FIG] Generated {fn.__name__}")


if __name__ == "__main__":
    main()
