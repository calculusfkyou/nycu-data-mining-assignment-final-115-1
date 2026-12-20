"""Generate 6 publication-grade figures (300 dpi) for CLARITY Phase 5 results."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config import CACHE_P5_DIR, EM_LOCAL_CACHE, FIG_P5_DIR, LABELS, LABEL_TO_IDX, OUT_P5_DIR, ensure_p5_dirs  # noqa: E402
from common_em import setup_plot_style  # noqa: E402
from evaluate_phase5 import load_predictions_from_jsonl  # noqa: E402

DISPLAY = {
    "internal_ensemble_raw": "Ensemble Raw (Local)",
    "internal_struct_routed_3route": "StructRoute 3R (Local)",
    "exp1_direct_nothink": "Exp 5.1 Direct (no-think)",
    "exp1_direct_think": "Exp 5.1 Direct (think)",
    "exp2_joint": "Exp 5.2 Joint Turn",
    "exp3_evidence": "Exp 5.3 Evidence+Joint",
    "exp3_evidence_think": "Exp 5.3 Evidence (think)",
    "exp5_judge": "Exp 5.5a LLM Judge",
    "exp5b_meta_arbitrator_zero_dev_leak": "Exp 5.5b Meta-Arb (0-leak)",
    "exp6_multirole": "Exp 5.6 Multi-Role (3x)",
    "ext_clac_encoder_ens": "CLaC Encoder (Ext)",
    "ext_clac_prompt_ens": "CLaC Prompt (Ext)",
    "ext_cse_uoi_s2": "CSE-UOI S2 (Ext)",
}


def fig01_ablation_f1_mixed(master: pd.DataFrame) -> None:
    order = [
        "internal_ensemble_raw",
        "exp1_direct_nothink",
        "exp1_direct_think",
        "exp2_joint",
        "exp3_evidence",
        "exp3_evidence_think",
        "exp5_judge",
        "exp5b_meta_arbitrator_zero_dev_leak",
        "exp6_multirole",
        "ext_clac_prompt_ens",
        "ext_cse_uoi_s2",
    ]
    d308 = master[master["eval_subset"] == "dev_all_308"].set_index("model")
    d190 = master[master["eval_subset"] == "dev_disjoint_190"].set_index("model")
    present = [m for m in order if m in d308.index]

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.8))
    y = np.arange(len(present))
    h = 0.36
    f308 = [d308.loc[m, "macro_f1_9to3"] for m in present]
    f190 = [d190.loc[m, "macro_f1_9to3"] if m in d190.index else np.nan for m in present]
    colors_308 = ["#991b1b" if m.startswith("ext_") else ("#64748b" if m.startswith("internal_") else ("#7c3aed" if "meta" in m else "#1d4ed8")) for m in present]

    axes[0].barh(y + h / 2, f308, h, color=colors_308, alpha=0.9, label="Dev All (n=308)")
    axes[0].barh(y - h / 2, f190, h, color="#38bdf8", alpha=0.85, label="Disjoint-URL (n=190)")
    for i, (v1, v2) in enumerate(zip(f308, f190)):
        axes[0].text(v1 + 0.005, i + h / 2, f"{v1:.3f}", va="center", fontsize=7.6)
        if np.isfinite(v2):
            axes[0].text(v2 + 0.005, i - h / 2, f"{v2:.3f}", va="center", fontsize=7.2, color="#0369a1")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([DISPLAY.get(m, m) for m in present], fontsize=8.5)
    axes[0].set_xlim(0.42, 0.90)
    axes[0].set_xlabel("Macro-F1 (9→3 Mapped)")
    axes[0].set_title("Phase 5 Controlled Ablation: Macro-F1\n(Dev 308 vs Disjoint-URL 190)")
    axes[0].legend(loc="lower right", fontsize=8)

    mx = [d308.loc[m, "mixed_exact"] for m in present]
    sf = [d308.loc[m, "same_false_div"] for m in present]
    axes[1].barh(y + h / 2, mx, h, color="#16a34a", alpha=0.85, label="StrictMixed Exact (↑, /37)")
    axes[1].barh(y - h / 2, sf, h, color="#dc2626", alpha=0.78, label="StrictSame False-Div (↓, /49)")
    for i, (v1, v2) in enumerate(zip(mx, sf)):
        axes[1].text(v1 + 0.3, i + h / 2, str(int(v1)), va="center", fontsize=7.8)
        axes[1].text(v2 + 0.3, i - h / 2, str(int(v2)), va="center", fontsize=7.8)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(["" for _ in present])
    axes[1].set_xlim(0, 24)
    axes[1].set_xlabel("Number of Turns (Dev, n=37 Mixed / n=49 Same)")
    axes[1].set_title("Turn-Level Structural Consistency\n(Dev 308: Mixed Exact vs Same False-Div)")
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_P5_DIR / "fig_p5_01_ablation_f1_mixed.png")
    plt.close(fig)


def _p5_cache_path(filename: str) -> Path:
    env = os.environ.get("CLARITY_P5_CACHE_DIR", "").strip()
    if env:
        p = Path(env) / filename
        if p.exists():
            return p
    return CACHE_P5_DIR / filename


def fig02_real_routing_curves(rc: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.5), sharey=True)
    specs = [
        ("random_200seed", "Random (200-seed)", "#94a3b8", "--", 1.7),
        ("answer_words", "Longest Answer", "#a16207", ":", 1.6),
        ("entropy", "High Entropy", "#2563eb", "-", 2.0),
        ("b9_vote_entropy", "Base-9 Vote Entropy", "#7c3aed", ":", 1.9),
        ("turn_best_sent_collision", "Sem. Collision* (tie-avg)", "#0d9488", "-.", 2.0),
        ("learned_u_hat_url_crossfit", "Learned Û(x) URL-CrossFit", "#f59e0b", "-", 2.1),
        ("learned_u_hat_train_oof", "Learned Û(x) Train-OOF (0-leak)", "#dc2626", "-", 2.5),
        ("oracle_perfect_llm_rescue", "Oracle Rescue (non-deployable)", "#0f172a", "--", 1.5),
    ]
    for ax, sname, title in [
        (axes[0], "dev_all_308", "Real Selective Routing: Dev All (n=308)\nEnsemble Raw → qwen3.5-9b (Exp 5.3)"),
        (axes[1], "dev_disjoint_190", "Real Selective Routing: Disjoint-URL (n=190)\nEnsemble Raw → qwen3.5-9b (Exp 5.3)"),
    ]:
        sub = rc[rc["eval_subset"] == sname]
        for sig, lbl, col, ls, lw in specs:
            d = sub[sub["signal"] == sig].sort_values("actual_budget")
            if len(d):
                ax.plot(d["actual_budget"] * 100, d["macro_f1"], marker="o", ms=3.8, color=col, ls=ls, lw=lw, label=lbl)
        ax.set_xlabel("Fraction of Rows Routed to qwen3.5-9b (%)")
        ax.set_title(title)
        ax.set_xlim(-2, 102)
    axes[0].set_ylabel("Macro-F1")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG_P5_DIR / "fig_p5_02_real_routing_budget_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig03_net_utility_and_weights(util: pd.DataFrame, weights: pd.DataFrame) -> None:
    sub = util[util["eval_subset"] == "dev_all_308"].copy()
    sub = sub[sub["signal"] != "oracle_perfect_llm_rescue"].copy()
    pretty = {
        "entropy": "Entropy",
        "inv_max_prob": "Inv. Max Prob",
        "inv_margin": "Inv. Margin",
        "b9_vote_entropy": "Base-9 Vote Ent.",
        "b9_disagreement_rate": "Base-9 Disagree",
        "turn_best_sent_collision": "Sem. Collision",
        "answer_words": "Answer Length",
        "learned_u_hat_url_crossfit": "Learned Û(x) CF",
        "learned_u_hat_train_oof": "Learned Û(x) TrOOF",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8))
    x = sub["regression_auroc"].to_numpy(float)
    y = sub["rescue_auroc"].to_numpy(float)
    gap = sub["utility_auroc_gap"].to_numpy(float)
    sc = axes[0].scatter(x, y, c=gap, cmap="RdYlGn", vmin=-0.12, vmax=0.18, s=115, edgecolors="#1e293b", lw=0.8, zorder=3)
    lo = min(float(np.nanmin(x)), float(np.nanmin(y)), 0.38) - 0.03
    hi = max(float(np.nanmax(x)), float(np.nanmax(y)), 0.68) + 0.03
    axes[0].plot([lo, hi], [lo, hi], ls="--", color="#64748b", lw=1.2, label="Zero Gap (Rescue = Harm)")
    offsets = {
        "b9_vote_entropy": (-2, 10),
        "b9_disagreement_rate": (7, -8),
        "inv_margin": (6, 4),
        "inv_max_prob": (6, -9),
    }
    for _, r in sub.iterrows():
        lbl = pretty.get(r["signal"], r["signal"])
        dx, dy = offsets.get(r["signal"], (6, 4))
        ha = "right" if dx < 0 else "left"
        axes[0].annotate(lbl, (r["regression_auroc"], r["rescue_auroc"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, ha=ha)
    axes[0].set_xlim(lo, hi)
    axes[0].set_ylim(lo, hi)
    axes[0].set_xlabel("Regression Risk AUROC (predicting LLM harm, y = −1)")
    axes[0].set_ylabel("Rescue AUROC (predicting LLM rescue, y = +1)")
    axes[0].set_title("Real qwen3.5-9b Rescue vs Harm AUROC Quadrant\n(Dev 308, Ensemble Raw → Exp 5.3)")
    cbar = fig.colorbar(sc, ax=axes[0], shrink=0.82)
    cbar.set_label("Utility AUROC Gap (Rescue − Harm)")
    axes[0].legend(loc="lower right", fontsize=8)

    w = weights.sort_values("coef_net_diff", ascending=True).reset_index(drop=True)
    yy = np.arange(len(w))
    h = 0.28
    axes[1].barh(yy + h, w["coef_rescue"], h, color="#16a34a", alpha=0.85, label="β_rescue (+1)")
    axes[1].barh(yy, w["coef_harm"], h, color="#dc2626", alpha=0.85, label="β_harm (−1)")
    axes[1].barh(yy - h, w["coef_net_diff"], h, color="#1d4ed8", alpha=0.9, label="β_net = β_rescue − β_harm")
    axes[1].axvline(0, color="#0f172a", lw=0.9)
    axes[1].set_yticks(yy)
    axes[1].set_yticklabels(w["feature"], fontsize=8.3)
    axes[1].set_xlabel("Standardized Logistic Regression Coefficient (Train 3,448)")
    axes[1].set_title("LearnedNetUtilityRouter Feature Weights\nÛ(x) = P̂(Rescue|x) − P̂(Harm|x)")
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_P5_DIR / "fig_p5_03_real_net_utility_quadrant.png")
    plt.close(fig)


def fig04_judge_vs_meta_arb(jdiag: pd.DataFrame, meta: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    jd = jdiag[jdiag["eval_subset"] == "dev_all_308"].copy()
    mlbls = [m.replace("exp3_evidence", "Exp 5.3\nEvidence").replace("exp5_judge", "Exp 5.5a\nLLM Judge").replace("exp5b_meta_arbitrator", "Exp 5.5b\nMeta-Arb") for m in jd["model"]]
    x = np.arange(len(jd))
    w = 0.26
    axes[0].bar(x - w, jd["anchoring_rate_when_ens_wrong"] * 100, w, color="#f59e0b", label="Anchoring on Wrong EnsRaw (%) ↓")
    axes[0].bar(x, jd["b9_covered_rescue_rate"] * 100, w, color="#16a34a", label="Rescued Base-9-Covered Err (%) ↑")
    axes[0].bar(x + w, jd["regression_rate"] * 100, w, color="#dc2626", label="Harm on Correct EnsRaw (%) ↓")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mlbls, fontsize=9)
    axes[0].set_ylim(0, 88)
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_title("Skip-Connection Diagnostics: LLM Judge vs Meta-Arbitrator\n(Dev All, n = 308)")
    axes[0].legend(fontsize=7.6, loc="upper left", ncol=1)

    m_order = ["meta__base_only", "meta__llm_evidence_only", "meta__arch_c_base_plus_evidence", "meta__llm_label_plus_evidence", "meta__full_meta_arbitrator"]
    m_lbls = ["Base ML/Enc\nOnly", "LLM Evidence\nOnly", "Arch C:\nBase+Evid", "LLM Label\n+Evidence", "Exp 5.5b:\nFull Meta-Arb"]
    sub_tr = meta[meta["eval_subset"] == "train_url5fold_oof"].set_index("model").reindex(m_order)
    sub_dv = meta[meta["eval_subset"] == "dev_all_308"].set_index("model").reindex(m_order)
    sub_d190 = meta[meta["eval_subset"] == "dev_disjoint_190"].set_index("model").reindex(m_order)
    xm = np.arange(len(m_order))
    axes[1].bar(xm - w, sub_tr["macro_f1_9to3"], w, color="#64748b", label="Train 5-Fold OOF (n=3,448)")
    axes[1].bar(xm, sub_dv["macro_f1_9to3"], w, color="#1d4ed8", label="Zero-Shot Dev (n=308)")
    axes[1].bar(xm + w, sub_d190["macro_f1_9to3"], w, color="#38bdf8", label="Zero-Shot Disjoint (n=190)")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_lbls, fontsize=8)
    axes[1].set_ylim(0.35, 0.82)
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title("Arch C & Exp 5.5b Zero-Leakage Feature Fusion Ablation\n(C selected strictly on Train URL 5-Fold CV)")
    axes[1].legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_P5_DIR / "fig_p5_04_judge_anchoring_vs_meta_arb.png")
    plt.close(fig)


def fig05_cost_vs_gain_frontier(master: pd.DataFrame) -> None:
    d308 = master[(master["eval_subset"] == "dev_all_308") & master["total_tokens"].notna()].copy()
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    for _, r in d308.iterrows():
        tok_k = float(r["total_tokens"]) / 1000.0
        f1 = float(r["macro_f1_9to3"])
        nc = int(r["n_calls"])
        is_think = r["model"].endswith("_think")
        ax.scatter(tok_k, f1, s=max(90, nc * 0.55), color="#dc2626" if is_think else "#2563eb", alpha=0.85, edgecolors="#0f172a")
        ox, oy = (8, -2) if "exp6" not in r["model"] else (-8, 12)
        ha = "left" if ox > 0 else "right"
        ax.annotate(f"{DISPLAY.get(r['model'], r['model'])}\n({nc} calls)", (tok_k, f1), xytext=(ox, oy), textcoords="offset points", fontsize=8, ha=ha)
    ax.axhline(float(master[(master["eval_subset"] == "dev_all_308") & (master["model"] == "internal_ensemble_raw")]["macro_f1_9to3"].iloc[0]), ls="--", color="#64748b", label="Ensemble Raw (0 tokens)")
    ax.set_xlim(160, 540)
    ax.set_ylim(0.495, 0.76)
    ax.set_xlabel("Total Tokens on Dev 308 (thousands, prompt + completion)")
    ax.set_ylabel("Macro-F1 (Dev 308)")
    ax.set_title("Phase 5 Accuracy vs Token Cost Frontier (qwen3.5-9b, Dev 308)")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_P5_DIR / "fig_p5_05_cost_vs_gain_frontier.png")
    plt.close(fig)


def fig06_qualitative_evidence_cases() -> None:
    dv = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_dev.parquet").reset_index(drop=True)
    p1_df, _ = load_predictions_from_jsonl(_p5_cache_path("exp1_direct_dev_qwen3.5-9b.jsonl"), "exp1_direct", len(dv))
    p3_df, _ = load_predictions_from_jsonl(_p5_cache_path("exp3_evidence_dev_qwen3.5-9b.jsonl"), "exp3_evidence", len(dv))
    p5_path = _p5_cache_path("exp5_judge_dev_qwen3.5-9b.jsonl")
    p5_df = load_predictions_from_jsonl(p5_path, "exp5_judge", len(dv))[0] if p5_path.exists() else None

    # Pick up to 2 strict_mixed turns where exp3_evidence got ALL sub-Qs right and exp1_direct did NOT
    y = dv["gold_3class_idx"].to_numpy(int)
    pm1 = np.array([LABEL_TO_IDX[str(v)] for v in p1_df["clarity_from_9class"]], dtype=int)
    pm3 = np.array([LABEL_TO_IDX[str(v)] for v in p3_df["clarity_from_9class"]], dtype=int)
    pm5 = np.array([LABEL_TO_IDX[str(v)] for v in p5_df["clarity_from_9class"]], dtype=int) if p5_df is not None else None
    chosen_turns = []
    for tid, grp in dv[dv["strict_mixed"]].groupby("turn_id", sort=False):
        idx = grp.index.to_numpy()
        if np.all(pm3[idx] == y[idx]) and not np.all(pm1[idx] == y[idx]):
            chosen_turns.append((tid, idx))
        if len(chosen_turns) >= 2:
            break
    if not chosen_turns:
        # Fallback: pick first 2 strict_mixed turns
        for tid, grp in dv[dv["strict_mixed"]].groupby("turn_id", sort=False):
            chosen_turns.append((tid, grp.index.to_numpy()))
            if len(chosen_turns) >= 2:
                break

    fig, axes = plt.subplots(1, len(chosen_turns), figsize=(14.4, 4.8))
    if len(chosen_turns) == 1:
        axes = [axes]
    models = ["Base-9\nEnsRaw", "Exp 5.1\nDirect", "Exp 5.3\nEvidence"]
    if pm5 is not None:
        models.append("Exp 5.5a\nJudge")
    models.append("CSE-UOI\nS2 (Ext)")
    for ax, (tid, idx) in zip(axes, chosen_turns):
        cols = [
            dv["pred__ensemble_raw"].to_numpy(int)[idx],
            pm1[idx],
            pm3[idx],
        ]
        if pm5 is not None:
            cols.append(pm5[idx])
        cols.append(dv["pred__cse_uoi_s2"].to_numpy(int)[idx])
        preds_mat = np.column_stack(cols)
        corr_mat = (preds_mat == y[idx, None]).astype(int)
        ax.imshow(corr_mat, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#fca5a5", "#22c55e"]), vmin=0, vmax=1)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=8.5)
        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels([f"row {int(i)}\nGold: {LABELS[int(y[i])]}" for i in idx], fontsize=8.5)
        for r in range(len(idx)):
            for c in range(len(models)):
                short = {"Clear Reply": "CR", "Ambivalent": "Amb", "Clear Non-Reply": "CNR"}[LABELS[int(preds_mat[r, c])]]
                mark = "✓" if corr_mat[r, c] == 1 else "✗"
                ax.text(c, r, f"{short} {mark}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#052e16" if corr_mat[r, c] else "#7f1d1d")
        ax.set_title(f"StrictMixed Turn {tid} (n={len(idx)} sub-Qs)")
    fig.suptitle("Qualitative Comparison on Representative Dev StrictMixed Turns (qwen3.5-9b)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_P5_DIR / "fig_p5_06_qualitative_evidence_cases.png")
    plt.close(fig)


def main() -> None:
    ensure_p5_dirs()
    setup_plot_style()
    master = pd.read_csv(OUT_P5_DIR / "phase5_master_ablation.csv")
    rc = pd.read_csv(OUT_P5_DIR / "phase5_routing_curves.csv")
    util = pd.read_csv(OUT_P5_DIR / "phase5_net_utility.csv")
    weights = pd.read_csv(OUT_P5_DIR / "phase5_utility_router_weights.csv")
    jdiag = pd.read_csv(OUT_P5_DIR / "phase5_judge_diagnostics.csv")
    meta = pd.read_csv(OUT_P5_DIR / "phase5_meta_arbitrator.csv")

    fig01_ablation_f1_mixed(master)
    fig02_real_routing_curves(rc)
    fig03_net_utility_and_weights(util, weights)
    fig04_judge_vs_meta_arb(jdiag, meta)
    fig05_cost_vs_gain_frontier(master)
    fig06_qualitative_evidence_cases()
    print(f"Generated all 6 Phase 5 figures in {FIG_P5_DIR}")


if __name__ == "__main__":
    main()
