"""Phase 3: Generate 5 high-DPI figures for EDA-now-dong."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.bbox"] = "tight"


def main() -> None:
    out_dir = Path("outputs/now_dong")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "hypothesis_results.json", encoding="utf-8") as f:
        hyp = json.load(f)
    ladder = pd.read_csv(out_dir / "experiment_ladder.csv")

    # === Fig 1: Top Monroe Log-Odds Nuke Words per Class ===
    nukes = hyp["H6_nuke_words_monroe"]["answer_3class_top15"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharex=False)
    colors = {"Clear Reply": "#2a9d8f", "Ambivalent": "#e9c46a", "Clear Non-Reply": "#e76f51"}
    for ax, lab in zip(axes, ["Clear Reply", "Ambivalent", "Clear Non-Reply"]):
        items = nukes[lab][:10][::-1]
        toks = [f"{r['token']} {'[DevOK]' if r['dev_replicated'] else '[NoRep]'}" for r in items]
        zs = [r["z"] for r in items]
        bars = ax.barh(toks, zs, color=colors[lab], edgecolor="#222222", linewidth=0.5)
        for bar, r in zip(bars, items):
            if not r["dev_replicated"]:
                bar.set_alpha(0.45)
                bar.set_hatch("//")
        ax.set_title(f"{lab} Top-10 Nukes\n(Train Monroe z-score)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Log-Odds z-score")
        ax.tick_params(axis="y", labelsize=9)
    fig.suptitle(
        f"H6: Single-Word & Bigram Nukes (Dev Replication = {hyp['H6_nuke_words_monroe']['dev_replication_rate_top45']}%)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_nuke_words_log_odds.png")
    plt.close()

    # === Fig 2: First-N-Words & Punctuation / Stage-Direction Lift ===
    h1 = hyp["H1_uno_reverse_qmark"]
    h2 = hyp["H2_stutter_dash_panic"]
    h5 = hyp["H5_first_n_words_oracle"]
    h8 = hyp["H8_ejection_seat"]

    cats = [
        "Any '?' (Dev Rev)\n-> Non-Reply",
        "1st-Sent '?'\n-> Non-Reply",
        "Starts 'I don't/What'\n-> Non-Reply",
        "Ejection (last 15w)\n-> Non-Reply",
        "Starts 'Yes/No/Sure'\n-> Clear Reply",
        "Starts 'Well/Look'\n-> Ambivalent",
        "Dash Panic (>=2 '--')\n-> Ambivalent",
    ]
    tr_lifts = [
        h1["train_any_qmark_nonreply"]["lift"],
        h1["train_first_sent_q_nonreply"]["lift"],
        h5["starts_idont_what_nonreply"]["train"]["lift"],
        h8["train_eject_last15_nonreply"]["lift"],
        h5["starts_yesno_clear"]["train"]["lift"],
        h5["starts_well_look_ambiv"]["train"]["lift"],
        h2["train_2plus_dash_ambivalent"]["lift"],
    ]
    dv_lifts = [
        h1["dev_any_qmark_nonreply"]["lift"],
        h1["dev_first_sent_q_nonreply"]["lift"],
        h5["starts_idont_what_nonreply"]["dev"]["lift"],
        h8["dev_eject_last15_nonreply"]["lift"],
        h5["starts_yesno_clear"]["dev"]["lift"],
        h5["starts_well_look_ambiv"]["dev"]["lift"],
        h2["dev_2plus_dash_ambivalent"]["lift"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(x - w / 2, tr_lifts, width=w, label="Train (n=3,448)", color="#264653")
    ax.bar(x + w / 2, dv_lifts, width=w, label="Dev (n=308)", color="#e76f51")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Baseline (1.0x)")
    for i, (tl, dl) in enumerate(zip(tr_lifts, dv_lifts)):
        ax.text(i - w / 2, tl + 0.08, f"{tl:.2f}x", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + w / 2, dl + 0.08, f"{dl:.2f}x", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Class Probability Lift (Cond / Base Rate)")
    ax.set_title("H1/H2/H5/H8: Opening Words, Punctuation & Ejection Signals (Train vs Dev)", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_first_words_and_punctuation.png")
    plt.close()

    # === Fig 3: Sibling Subquestion Hunger Games & Primacy/Recency ===
    h11 = hyp["H11_primacy_vs_recency"]
    h12 = hyp["H12_sibling_hunger_games"]
    h11_lit = h11["literal_unique_subset"]["train"]
    h12_tr_eq = h12["train_equal_turn_non_tie"]
    h12_dv_eq = h12["dev_equal_turn_non_tie"]
    labels_3 = [
        f"H12 Train Post-Hoc\nEqual-Turn (n={h12_tr_eq['n_turns']})",
        f"H12 Dev Post-Hoc\nEqual-Turn (n={h12_dv_eq['n_turns']})",
        f"H11 Train Literal-Unique\n(n={h11_lit['n_turns']}, Not Sig)",
    ]
    g_win = [
        h12_tr_eq["winner_clear_rate"],
        h12_dv_eq["winner_clear_rate"],
        h11_lit["first_rate"],
    ]
    g_lose = [
        h12_tr_eq["loser_clear_rate"],
        h12_dv_eq["loser_clear_rate"],
        h11_lit["last_rate"],
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(labels_3))
    ax.bar(x - w / 2, g_win, width=w, color="#2a9d8f", label="Turn Winner / First Sub-Q")
    ax.bar(x + w / 2, g_lose, width=w, color="#6c757d", label="Turn Loser / Last Sub-Q")
    for i, (a_v, b_v) in enumerate(zip(g_win, g_lose)):
        ax.text(i - w / 2, a_v + 0.8, f"{a_v:.1f}%", ha="center", fontsize=9, fontweight="bold")
        ax.text(i + w / 2, b_v + 0.8, f"{b_v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_3, fontsize=9.5)
    ax.set_ylabel("Clear Reply Rate (%)")
    ax.set_ylim(0, max(g_win + g_lose) + 8)
    ax.set_title("H11 & H12: Sibling Subquestion Hunger Games (Same Answer, Different Questions)", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_sibling_hunger_games.png")
    plt.close()

    # === Fig 4: Forensic X-Ray (Diagnostic Only: President & Annotator Bias) ===
    h13 = hyp["H13_forensic_xray_diagnostic_only"]
    pres_df = pd.DataFrame(h13["president_clarity_pct"]).T[["Clear Reply", "Ambivalent", "Clear Non-Reply"]]
    ann_df = pd.DataFrame(h13["annotator_clarity_pct"]).T[["Clear Reply", "Ambivalent", "Clear Non-Reply"]]
    ann_df.index = [f"Annotator {i}" for i in ann_df.index]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    pres_df.plot(kind="barh", stacked=True, ax=ax1, color=["#2a9d8f", "#e9c46a", "#e76f51"], edgecolor="white")
    maj_pct = 100.0 * h13.get("president_majority_baseline_acc", 0.384)
    ax1.set_title(f"President × Clarity (chi2 p={h13['president_chi2_p']:.1e})\n14-Feat Style Acc = {100*h13['style_only_president_5fold_acc']:.1f}% (Maj = {maj_pct:.1f}%)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Percentage (%)")
    ax1.legend(loc="lower right", fontsize=8)

    ann_df.plot(kind="barh", stacked=True, ax=ax2, color=["#2a9d8f", "#e9c46a", "#e76f51"], edgecolor="white")
    ax2.set_title(f"Annotator-ID Clarity Bias (p={h13['annotator_chi2_p']:.1e})\n[DIAGNOSTIC ONLY - Excluded from Modeling]", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Percentage (%)")
    ax2.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_dataset_xray_forensics.png")
    plt.close()

    # === Fig 5: Absurd-to-Nuclear Experiment Ladder ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    models = ladder["model"].tolist()
    y_pos = np.arange(len(models))
    h_bar = 0.36
    ax1.barh(y_pos - h_bar / 2, ladder["oof_macro_f1"], height=h_bar, color="#264653", label="Train 5-Fold OOF (n=3,448)")
    ax1.barh(y_pos + h_bar / 2, ladder["dev_macro_f1"], height=h_bar, color="#e76f51", label="Dev (n=308)")
    ax1.axvline(0.5073, color="#264653", linestyle=":", linewidth=1.1, label="EDA TF-IDF+basic OOF (0.5073)")
    ax1.axvline(0.5346, color="#2a9d8f", linestyle="--", linewidth=1.2, label="EDA RoBERTa-base OOF (0.5346)")
    for i, (oof_v, dev_v) in enumerate(zip(ladder["oof_macro_f1"], ladder["dev_macro_f1"])):
        ax1.text(oof_v + 0.004, i - h_bar / 2, f"{oof_v:.4f}", va="center", fontsize=8)
        ax1.text(dev_v + 0.004, i + h_bar / 2, f"{dev_v:.4f}", va="center", fontsize=8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.25, max(ladder["oof_macro_f1"].max(), ladder["dev_macro_f1"].max()) + 0.08)
    ax1.set_xlabel("Macro-F1")
    ax1.set_title("Macro-F1 Progression (L0 Caveman -> L4 Nested Turn Stacker)", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=7.5, loc="lower right")

    # Parse exact_turns from "123/416 (29.6%)"
    mixed_pct = [float(s.split("(")[1].rstrip("%)")) for s in ladder["oof_mixed_exact"]]
    same_div = [float(s.split("(")[1].rstrip("%)")) for s in ladder["oof_same_div"]]
    ax2.barh(y_pos - h_bar / 2, mixed_pct, height=h_bar, color="#2a9d8f", label="strict_mixed Exact Turn % (↑ better)")
    ax2.barh(y_pos + h_bar / 2, same_div, height=h_bar, color="#e9c46a", label="strict_same False Div % (↓ better)")
    ax2.axvline(3.85, color="#2a9d8f", linestyle="--", linewidth=1.2, label="RoBERTa-base strict_mixed (3.85%)")
    for i, (m_v, s_v) in enumerate(zip(mixed_pct, same_div)):
        ax2.text(m_v + 0.5, i - h_bar / 2, f"{m_v:.1f}%", va="center", fontsize=8)
        ax2.text(s_v + 0.5, i + h_bar / 2, f"{s_v:.1f}%", va="center", fontsize=8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(models))
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(mixed_pct + same_div) + 12)
    ax2.set_xlabel("Turn Percentage (%)")
    ax2.set_title("Sub-Question Discrimination vs False Divergence (Train 5-Fold OOF)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=7.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_absurd_experiment_ladder.png")
    plt.close()
    print("Generated all 5 figures in", fig_dir)


if __name__ == "__main__":
    main()
