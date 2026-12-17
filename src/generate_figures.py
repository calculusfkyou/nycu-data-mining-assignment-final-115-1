#!/usr/bin/env python3
"""Generate 6 publication-quality Traditional Chinese figures (300 DPI) in outputs/figures/
using Noto Sans CJK TC, covering:
1. Class Imbalance (3-class Clarity & 9-class Evasion)
2. Same-Answer Different-Question Phenomenon & Turn Diagnostics
3. Answer Length, RoBERTa 512-Token Truncation & GPU Evidence Position
4. Split Leakage & Priority A/B4 Model Ablation Ladder
5. GPU Embedding Space (UMAP 2D & 9-class Evasion Similarity/Truncation)
6. Dev Annotator Disagreement & Directional Bias
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from eda import LABELS, load  # noqa: E402
from turn_diagnostics import annotate as annotate_turns  # noqa: E402
from verify_hf_and_format_audit import strip_speaker_prefix  # noqa: E402

# Register Noto Sans CJK TC fonts
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
for fp in (FONT_REG, FONT_BOLD):
    if Path(fp).exists():
        fm.fontManager.addfont(fp)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

COLORS = {
    "Clear Reply": "#2A9D8F",
    "Ambivalent": "#E9A03B",
    "Clear Non-Reply": "#D64550",
    "train": "#264653",
    "dev": "#2A9D8F",
    "eval": "#E76F51",
}


def fig1_class_imbalance(eda_json: dict, ev_tbl: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: Train vs Dev 3-class
    tr_c = eda_json["splits"]["train"]["clarity"]
    dv_c = eda_json["splits"]["dev"]["clarity"]
    tr_n = eda_json["splits"]["train"]["n"]
    dv_n = eda_json["splits"]["dev"]["n"]

    x = np.arange(len(LABELS))
    w = 0.36
    tr_pct = [tr_c[l] / tr_n * 100 for l in LABELS]
    dv_pct = [dv_c[l] / dv_n * 100 for l in LABELS]

    b1 = ax1.bar(x - w / 2, tr_pct, w, label=f"Train (n={tr_n:,})", color="#264653", alpha=0.92)
    b2 = ax1.bar(x + w / 2, dv_pct, w, label=f"Dev (n={dv_n})", color="#2A9D8F", alpha=0.92)
    for bar, cnt, pct in zip(b1, [tr_c[l] for l in LABELS], tr_pct):
        ax1.text(bar.get_x() + bar.get_width() / 2, pct + 1.4, f"{pct:.1f}%\n({cnt:,})", ha="center", va="bottom", fontsize=8.5)
    for bar, cnt, pct in zip(b2, [dv_c[l] for l in LABELS], dv_pct):
        ax1.text(bar.get_x() + bar.get_width() / 2, pct + 1.4, f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Clear Reply\n(明確回答)", "Ambivalent\n(含糊迂迴)", "Clear Non-Reply\n(明確未答)"], fontsize=9.5)
    ax1.set_ylabel("類別占比 (%)", fontsize=10)
    ax1.set_ylim(0, 82)
    ax1.set_title("Subtask 1：Clarity 三分類不平衡分布", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    ax1.text(
        0.03, 0.94,
        "全猜 Ambivalent：\n• Train Acc = 59.2%, Macro-F1 = 0.248\n• Dev Acc = 66.9%, Macro-F1 = 0.267",
        transform=ax1.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#E9A03B", alpha=0.95),
    )

    # Right: Train 9-class Evasion
    ev_sorted = ev_tbl.sort_values("count", ascending=True)
    bar_colors = [COLORS[c] for c in ev_sorted["clarity_label"]]
    y_pos = np.arange(len(ev_sorted))
    bars = ax2.barh(y_pos, ev_sorted["count"], color=bar_colors, alpha=0.9)
    for bar, (_, row) in zip(bars, ev_sorted.iterrows()):
        ax2.text(row["count"] + 15, bar.get_y() + bar.get_height() / 2,
                 f"{int(row['count']):,} ({row['pct']:.1f}%)", va="center", fontsize=8.5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ev_sorted["evasion_label"], fontsize=9)
    ax2.set_xlabel("Train 樣本數（分母 n = 3,448 列）", fontsize=10)
    ax2.set_xlim(0, 1280)
    ax2.set_title("Subtask 2：Evasion 九分類長尾分布（最大/最小 = 13.3x）", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=COLORS[l], label=l) for l in LABELS]
    ax2.legend(handles=legend_handles, title="對應 Clarity", frameon=False, loc="lower right", fontsize=8.5, title_fontsize=8.5)

    fig.suptitle(
        "圖 1｜類別不平衡：僅看 Accuracy 會嚴重失真，且九分類呈 13.3 倍長尾",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.01,
        "資料切分與單位：Train (n=3,448 列) / Dev (n=308 列)；Eval (n=237) 無公開標籤未納入。影響實驗：採用 Macro-F1 與 class_weight='balanced'。",
        ha="center", fontsize=8.5, color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_dir / "fig1_class_imbalance.png")
    plt.close(fig)


def fig2_same_answer_diff_question(turn_counts: pd.DataFrame, abl_tbl: pd.DataFrame, gpu_json: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.05, 1.2]})

    # Left: Train Turn Breakdown (2,062 -> 896 -> 416 mixed vs 480 same) + Case 779/780
    cats = ["全部獨立回合\n(All Turns)", "唯一多子題回合\n(Strict Multi-Q)", "同答同標籤\n(Strict Same)", "同答不同標籤\n(Strict Mixed)"]
    vals = [2062, 896, 480, 416]
    cols = ["#6C757D", "#457B9D", "#2A9D8F", "#D64550"]
    bars = ax1.bar(cats, vals, color=cols, width=0.56, alpha=0.92)
    pcts = ["100%", "43.5%\n(2,156 列)", "53.6%\n(1,107 列)", "46.4%\n(1,049 列)"]
    for bar, v, p in zip(bars, vals, pcts):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v:,}\n({p})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_ylim(0, 2450)
    ax1.set_ylabel("回合數 (Unique Turns)", fontsize=10)
    ax1.set_title("Train 2,062 回合結構拆解（分母：回合數）", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    ax1.text(
        0.37, 0.94,
        "經典雙題個案（Train index 779 vs 780）：\n"
        "同一段回答：「我沒有跟他通話，也沒打算通話。」\n"
        "• Q1（近期打算通話嗎？）→ Clear Reply (Explicit)\n"
        "• Q2（上次通話是什麼時候？）→ Ambivalent (Dodging)\n"
        "→ 只看回答的分類器必錯其中一題！",
        transform=ax1.transAxes, va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FDECEC", edgecolor="#D64550", alpha=0.95),
    )

    # Right: Model performance on 416 strict_mixed turns
    b4 = gpu_json["clarity_cv_models"]["bge_emb"]
    b4p = gpu_json["clarity_cv_models"]["tfidf+basic+bge"]
    models_plot = [
        ("Answer-only TF-IDF", float(abl_tbl.loc[abl_tbl["model"] == "a_only_tfidf", "mixed416_exact_rate"].iloc[0]) * 100,
         float(abl_tbl.loc[abl_tbl["model"] == "a_only_tfidf", "mixed416_align_delta"].iloc[0]) * 100),
        ("Q-only TF-IDF", float(abl_tbl.loc[abl_tbl["model"] == "q_only_tfidf", "mixed416_exact_rate"].iloc[0]) * 100,
         float(abl_tbl.loc[abl_tbl["model"] == "q_only_tfidf", "mixed416_align_delta"].iloc[0]) * 100),
        ("QA TF-IDF", float(abl_tbl.loc[abl_tbl["model"] == "qa_tfidf", "mixed416_exact_rate"].iloc[0]) * 100,
         float(abl_tbl.loc[abl_tbl["model"] == "qa_tfidf", "mixed416_align_delta"].iloc[0]) * 100),
        ("BGE Emb (Frozen)", b4["strict_mixed_416_exact_rate"] * 100, b4["strict_mixed_416_align_delta"] * 100),
        ("TF-IDF + Basic", float(abl_tbl.loc[abl_tbl["model"] == "tfidf+basic", "mixed416_exact_rate"].iloc[0]) * 100,
         float(abl_tbl.loc[abl_tbl["model"] == "tfidf+basic", "mixed416_align_delta"].iloc[0]) * 100),
        ("TF-IDF + Basic + BGE", b4p["strict_mixed_416_exact_rate"] * 100, b4p["strict_mixed_416_align_delta"] * 100),
    ]
    names = [m[0] for m in models_plot]
    exact_r = [m[1] for m in models_plot]
    align_d = [m[2] for m in models_plot]

    y = np.arange(len(names))
    h = 0.36
    b_ex = ax2.barh(y + h / 2, exact_r, h, label="整回合全對率 Exact Turn Rate (%)", color="#264653")
    b_al = ax2.barh(y - h / 2, align_d, h, label="子題配對增益 Alignment Delta (pp)", color="#E9A03B")
    for bar, v in zip(b_ex, exact_r):
        ax2.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    for bar, v in zip(b_al, align_d):
        ax2.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"+{v:.1f} pp", va="center", fontsize=8.5)

    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlim(0, 20)
    ax2.set_xlabel("指標數值（% 或 百分點 pp）", fontsize=10)
    ax2.set_title("416 組「同答異標」回合診斷（URL 5-Fold OOF）", fontsize=11.5, fontweight="bold")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "圖 2｜同答不同問：416 回合必須區分子問題，線性/凍結表徵全對率僅 14.4%",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.01,
        "資料切分與單位：Train (n=2,062 回合；嚴格多題無重複 896 回合，其中 416 回合含 1,049 列標籤不同)。影響實驗：優先 A 子問題敏感度對照。",
        ha="center", fontsize=8.5, color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_dir / "fig2_same_answer_diff_question.png")
    plt.close(fig)


def fig3_length_truncation_evidence(gpu_json: dict, out_dir: Path) -> None:
    data_dir = Path("data")
    rob_tok = AutoTokenizer.from_pretrained("roberta-base", use_fast=True)

    pair_lens = {}
    for sname in ["train", "dev", "eval"]:
        df = load(sname, data_dir)
        if sname == "eval":
            df["interview_answer"] = df["interview_answer"].map(strip_speaker_prefix)
        enc = rob_tok(df["question"].tolist(), df["interview_answer"].tolist(), add_special_tokens=True, truncation=False)["input_ids"]
        pair_lens[sname] = np.array([len(x) for x in enc], dtype=int)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Left: Empirical CDF of RoBERTa pair tokens across Train/Dev/Eval
    for sname, label_str, col in [
        ("train", f"Train (n=3,448, 中位 281, >512: 28.6%)", COLORS["train"]),
        ("dev", f"Dev (n=308, 中位 384, >512: 32.5%)", COLORS["dev"]),
        ("eval", f"Eval Clean (n=237, 中位 86, >512: 8.0%)", COLORS["eval"]),
    ]:
        arr = np.sort(pair_lens[sname])
        cdf = np.arange(1, len(arr) + 1) / len(arr) * 100
        ax1.plot(arr, cdf, label=label_str, color=col, linewidth=2.2)

    ax1.axvline(512, color="#D64550", linestyle="--", linewidth=1.8, label="RoBERTa 512-token 上限")
    ax1.set_xlim(0, 1500)
    ax1.set_ylim(0, 102)
    ax1.set_xlabel("完整輸入序列長度（RoBERTa Tokens: [CLS] Q [SEP] A [SEP]）", fontsize=9.8)
    ax1.set_ylabel("累積百分比 CDF (%)", fontsize=10)
    ax1.set_title("跨切分輸入長度分布偏移與 512-Token 截斷率", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: Priority B GPU Evidence-Loss Rate among >512-token rows
    tr_b = gpu_json["truncation_evidence_risk"]["train"]
    dv_b = gpu_json["truncation_evidence_risk"]["dev"]
    ev_b = gpu_json["truncation_evidence_risk"]["eval_clean"]

    cats = [
        "Train 全部\n(>512: 985 列)",
        "Train Clear Reply\n(>512: 270 列)",
        "Train Ambivalent\n(>512: 681 列)",
        "Dev 全部\n(>512: 100 列)",
        "Eval Clean\n(>512: 19 列)",
    ]
    vals = [
        tr_b["best_sent_after_512_among_gt512_pct"],
        tr_b["by_clarity"]["Clear Reply"]["best_after_512_among_gt512_pct"],
        tr_b["by_clarity"]["Ambivalent"]["best_after_512_among_gt512_pct"],
        dv_b["best_sent_after_512_among_gt512_pct"],
        ev_b["best_sent_after_512_among_gt512_pct"],
    ]
    cols = ["#264653", "#2A9D8F", "#E9A03B", "#457B9D", "#E76F51"]
    bars = ax2.bar(cats, vals, color=cols, width=0.55, alpha=0.92)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax2.set_ylim(0, 31)
    ax2.set_ylabel("最高語意相似句落於 512 Token 之後比例 (%)", fontsize=9.8)
    ax2.set_title("GPU 證據定位（BGE-base）：超長樣本截斷風險", fontsize=11.5, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    ax2.text(
        0.03, 0.94,
        f"Train 超長樣本（985 列）依 truncation='only_second'：\n"
        f"• 完整保留：{tr_b['only_second_512_candidate_status_among_gt512']['fully_retained']} 列；"
        f"部分截斷：{tr_b['only_second_512_candidate_status_among_gt512']['partially_truncated']} 列；"
        f"完全截斷：{tr_b['only_second_512_candidate_status_among_gt512']['fully_truncated']} 列\n"
        "• Ambivalent 候選句在 512 Token 後比例最高 (23.8%)。",
        transform=ax2.transAxes, va="top", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#E9A03B", alpha=0.95),
    )

    fig.suptitle(
        "圖 3｜長度偏移與截斷風險：Eval 遠短於 Train/Dev，且超長回答逾 1/5 證據在 512 Token 後",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.01,
        "資料切分與單位：每列 [CLS] Q [SEP] A [SEP]（Train 3,448 / Dev 308 / Eval Clean 237）；以 BGE-base-en-v1.5 計算問句與各句餘弦相似度。影響實驗：優先 B 選句/滑窗。",
        ha="center", fontsize=8.3, color="#444444",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_dir / "fig3_length_truncation_evidence.png")
    plt.close(fig)


def fig4_ablation_and_split_leakage(abl_json: dict, abl_tbl: pd.DataFrame, gpu_json: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Split Leakage (3 seeds)
    sp = abl_json["split_leakage_3seeds"]
    schemes = ["random_stratified", "group_by_turn", "group_by_url"]
    s_labels = ["Random\nStratified\n(59.4% 回合洩漏)", "Group by\nTurn\n(0% 回合洩漏)", "Group by\nInterview URL\n(0% 訪談洩漏)"]
    x = np.arange(len(schemes))
    w = 0.25

    mf1 = [sp[k]["macro_f1_mean"] * 100 for k in schemes]
    same_acc = [sp[k]["strict_same_acc_mean"] for k in schemes]
    mix_acc = [sp[k]["strict_mixed_acc_mean"] for k in schemes]

    b1 = ax1.bar(x - w, mf1, w, label="整體 Macro-F1 (×100)", color="#264653")
    b2 = ax1.bar(x, same_acc, w, label="同標回合準確率 (%)", color="#2A9D8F")
    b3 = ax1.bar(x + w, mix_acc, w, label="異標回合準確率 (%)", color="#D64550")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=9)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("分數 / 準確率 (%)", fontsize=10)
    ax1.set_title("驗證切分洩漏實測（QA TF-IDF, 3 Seeds 平均）", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.3)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: Priority A + B4 Ablation Ladder
    b4 = gpu_json["clarity_cv_models"]["bge_emb"]["macro_f1"]
    b4p = gpu_json["clarity_cv_models"]["tfidf+basic+bge"]["macro_f1"]
    ladder = [
        ("Majority (全猜 Ambivalent)", float(abl_tbl.loc[abl_tbl["model"] == "majority", "macro_f1"].iloc[0]), "#8D99AE"),
        ("Overlap Only (2 特徵)", float(abl_tbl.loc[abl_tbl["model"] == "overlap_only", "macro_f1"].iloc[0]), "#8D99AE"),
        ("Q-only TF-IDF", float(abl_tbl.loc[abl_tbl["model"] == "q_only_tfidf", "macro_f1"].iloc[0]), "#457B9D"),
        ("Length Only (3 特徵)", float(abl_tbl.loc[abl_tbl["model"] == "length_only", "macro_f1"].iloc[0]), "#457B9D"),
        ("Basic (Length+Overlap)", float(abl_tbl.loc[abl_tbl["model"] == "basic_len_ov", "macro_f1"].iloc[0]), "#457B9D"),
        ("QA TF-IDF", float(abl_tbl.loc[abl_tbl["model"] == "qa_tfidf", "macro_f1"].iloc[0]), "#2A9D8F"),
        ("BGE-base Emb (凍結+LR)", b4, "#E9A03B"),
        ("TF-IDF+Basic+BGE", b4p, "#E9A03B"),
        ("Answer-only TF-IDF*", float(abl_tbl.loc[abl_tbl["model"] == "a_only_tfidf", "macro_f1"].iloc[0]), "#2A9D8F"),
        ("TF-IDF + Basic (最佳線性)", float(abl_tbl.loc[abl_tbl["model"] == "tfidf+basic", "macro_f1"].iloc[0]), "#264653"),
    ]
    y = np.arange(len(ladder))
    vals = [l[1] for l in ladder]
    cols = [l[2] for l in ladder]
    bars = ax2.barh(y, vals, color=cols, alpha=0.92)
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)

    ax2.axvline(0.82, color="#D64550", linestyle="--", linewidth=1.6, label="官方 Llama 70B Baseline (0.82)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([l[0] for l in ladder], fontsize=8.8)
    ax2.set_xlim(0, 0.92)
    ax2.set_xlabel("URL 5-Fold Pooled OOF Macro-F1", fontsize=10)
    ax2.set_title("特徵與表徵消融階梯（*Answer-only 416 異標回合全錯）", fontsize=11.5, fontweight="bold")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "圖 4｜切分防漏與消融基準：必須採 URL 分組驗證，且凍結雙塔向量無法取代跨問答交互",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(out_dir / "fig4_ablation_and_split_leakage.png")
    plt.close(fig)


def fig5_gpu_embedding_space(umap_df: pd.DataFrame, ev_tbl: pd.DataFrame, gpu_json: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.1, 1.15]})

    # Left: UMAP 2D scatter
    for lbl in ["Ambivalent", "Clear Reply", "Clear Non-Reply"]:
        sub = umap_df[umap_df["clarity_label"] == lbl]
        ax1.scatter(sub["umap1"], sub["umap2"], s=10, alpha=0.55, color=COLORS[lbl], label=f"{lbl} (n={len(sub):,})")

    sep = gpu_json["embedding_separability"]
    ax1.set_title("BGE QA 交互向量 UMAP 投影（Train n=3,448）", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("UMAP-1", fontsize=9.5)
    ax1.set_ylabel("UMAP-2", fontsize=9.5)
    ax1.legend(frameon=False, loc="upper right", markerscale=2.0, fontsize=8.5)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.text(
        0.03, 0.05,
        f"3-class Silhouette = {sep['silhouette_3class_clarity']:.4f}\n"
        f"9-class Silhouette = {sep['silhouette_9class_evasion']:.4f}\n"
        "→ 凍結語意空間高度重疊，需微調 Cross-Encoder",
        transform=ax1.transAxes, va="bottom", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#ADB5BD", alpha=0.95),
    )

    # Right: 9-class Evasion mean_max_sent_sim vs gt_512_pct
    for _, row in ev_tbl.iterrows():
        c = COLORS[row["clarity_label"]]
        ax2.scatter(row["gt_512_pct"], row["mean_max_sent_sim"], s=max(row["count"] * 0.45, 50),
                    color=c, alpha=0.85, edgecolors="#222222", linewidth=0.8)
        dx = 0.8
        dy = 0.002 if row["evasion_label"] != "General" else -0.005
        ax2.text(row["gt_512_pct"] + dx, row["mean_max_sent_sim"] + dy, row["evasion_label"], fontsize=8.2)

    ax2.set_xlim(0, 54)
    ax2.set_ylim(0.50, 0.64)
    ax2.set_xlabel("超過 512 RoBERTa Token 比例 (%)", fontsize=9.8)
    ax2.set_ylabel("問句與最佳句平均相似度 (BGE max_sent_sim)", fontsize=9.8)
    ax2.set_title("九細類語意相似度 vs 超長截斷比例（氣泡大小=樣本數）", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "圖 5｜GPU 語意空間診斷：Implicit/Partial 與 Explicit 句級相似度幾乎重疊",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(out_dir / "fig5_gpu_embedding_space.png")
    plt.close(fig)


def fig6_annotator_disagreement(audit_json: dict, out_dir: Path) -> None:
    da = audit_json["dev_annotators"]
    per_a = da["per_annotator_3class"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left: Per-annotator 3-class counts
    annotators = ["annotator1", "annotator2", "annotator3"]
    a_labels = ["Annotator 1", "Annotator 2", "Annotator 3"]
    x = np.arange(len(annotators))
    bottom = np.zeros(len(annotators))
    for lbl in LABELS:
        vals = np.array([per_a[a][lbl] for a in annotators])
        bars = ax1.bar(x, vals, bottom=bottom, width=0.5, label=lbl, color=COLORS[lbl], alpha=0.92)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 20:
                ax1.text(xi, b + v / 2, f"{v}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(a_labels, fontsize=10)
    ax1.set_ylim(0, 345)
    ax1.set_ylabel("標註筆數（Dev 標準可映射子集 n = 296）", fontsize=9.8)
    ax1.set_title("Dev 三位標註者寬鬆度系統性偏差（A1 Clear Reply 為 A2 的 1.91x）", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="upper center", ncol=3, fontsize=8.5)
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: Agreement & Kappa summary
    k9 = da["evasion_9class_std"]["fleiss_kappa"]
    u9 = da["evasion_9class_std"]["unanimous_pct"]
    k3 = da["clarity_3class_std"]["fleiss_kappa"]
    u3 = da["clarity_3class_std"]["unanimous_pct"]

    metrics = ["三人完全一致率 (%)", "Fleiss' Kappa (×100)"]
    v9 = [u9, k9 * 100]
    v3 = [u3, k3 * 100]
    x2 = np.arange(len(metrics))
    w = 0.32
    b9 = ax2.bar(x2 - w / 2, v9, w, label="Evasion 9 分類", color="#E76F51")
    b3 = ax2.bar(x2 + w / 2, v3, w, label="Clarity 3 分類", color="#2A9D8F")
    for bar, val, is_k in zip(b9, v9, [False, True]):
        txt = f"{val/100:.3f}" if is_k else f"{val:.1f}%"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, txt, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    for bar, val, is_k in zip(b3, v3, [False, True]):
        txt = f"{val/100:.3f}" if is_k else f"{val:.1f}%"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, txt, ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=10)
    ax2.set_ylim(0, 110)
    ax2.set_title("人類標註共識度（Dev n=296；另有 12 筆非標準標籤）", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, loc="upper right", fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    ax2.text(
        0.04, 0.92,
        "方向性分歧（A1 vs A2）：\n"
        f"• A1=Clear, A2=Ambivalent：{da['pairwise_3class']['annotator1_vs_annotator2']['a1_clear_a2_ambiv']} 題\n"
        f"• A1=Ambivalent, A2=Clear：僅 {da['pairwise_3class']['annotator1_vs_annotator2']['a1_ambiv_a2_clear']} 題",
        transform=ax2.transAxes, va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF3CD", edgecolor="#E9A03B", alpha=0.95),
    )

    fig.suptitle(
        "圖 6｜標註分歧與主觀門檻：73.6% 三類一致，分歧集中於 Clear Reply vs Ambivalent",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(out_dir / "fig6_annotator_disagreement.png")
    plt.close(fig)


def fig7_dev_benchmark_and_stage2(dev_tbl: pd.DataFrame, dev_full: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.25, 1.05]})

    # Left: Dev 308 Benchmark (Macro-F1 vs Exact Turn Rate)
    keep = [
        "Local Majority",
        "Local A-only TF-IDF",
        "Local QA TF-IDF",
        "Local TF-IDF+basic",
        "Local TF-IDF+adapted",
        "CLaC Encoder",
        "CLaC Prompt",
        "CSE-UOI Stage 1",
        "CSE-UOI Stage 2",
    ]
    sub = dev_tbl.set_index("model").loc[keep].reset_index()
    y = np.arange(len(sub))
    h = 0.36
    b1 = ax1.barh(y + h / 2, sub["macro_f1"] * 100, h, label="Dev 308 Macro-F1 (×100)", color="#264653")
    b2 = ax1.barh(y - h / 2, sub["mixed37_exact_rate"] * 100, h, label="37 組異標回合全對率 (%)", color="#E9A03B")
    for bar, v in zip(b1, sub["macro_f1"] * 100):
        ax1.text(v + 0.9, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8)
    for bar, v, ex in zip(b2, sub["mixed37_exact_rate"] * 100, sub["mixed37_exact_turns"]):
        ax1.text(v + 0.9, bar.get_y() + bar.get_height() / 2, f"{v:.1f}% ({int(ex)}/37)", va="center", fontsize=7.8)

    ax1.set_yticks(y)
    ax1.set_yticklabels(sub["model"], fontsize=8.8)
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("分數 / 百分比", fontsize=10)
    ax1.set_title("Dev (n=308) 統一重評：總分與同答異標全對率", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    # Right: CSE-UOI Stage 1 -> Stage 2 Edit Breakdown (all 33 changed to Ambivalent)
    rt = dev_full["cse_uoi_stage1_to_stage2"]["row_transitions"]
    cats = ["單題回合\n(105 列)", "同答同標\n(112 列)", "同答異標\n(91 列)", "Dev 全部\n(308 列)"]
    keys = ["single_question", "strict_same", "strict_mixed", "all_308"]
    fixed = [rt[k]["fixed"] for k in keys]
    broken = [-rt[k]["broken"] for k in keys]
    nets = [rt[k]["net_correct_delta"] for k in keys]

    x = np.arange(len(cats))
    ax2.bar(x, fixed, width=0.5, label="改對 (Fixed → Ambivalent)", color="#2A9D8F")
    ax2.bar(x, broken, width=0.5, label="改錯 (Broken → Ambivalent)", color="#D64550")
    ax2.axhline(0, color="#333333", linewidth=1.0)
    for xi, f_v, b_v, n_v in zip(x, fixed, broken, nets):
        ax2.text(xi, f_v + 0.5, f"+{f_v}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#2A9D8F")
        ax2.text(xi, b_v - 0.6, f"{b_v}", ha="center", va="top", fontsize=9, fontweight="bold", color="#D64550")
        ax2.text(xi, max(f_v, 1) + 2.8, f"淨 {n_v:+d}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1D3557")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9)
    ax2.set_ylim(-17, 27)
    ax2.set_ylabel("預測改判列數（共 33 列，全改為 Ambivalent）", fontsize=9.8)
    ax2.set_title("CSE-UOI Stage 1 → Stage 2 DCG 改判得失拆解", fontsize=11.5, fontweight="bold")
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    ax2.text(
        0.03, 0.04,
        "同答異標回合淨 +1 列，但整回合全對 19/37 → 18/37（救回 5 組、失去 6 組）\n"
        "同標回合誤分歧大幅下降 13/49 → 7/49（Bootstrap 95% CI: [-24.2%, 0.0%]）",
        transform=ax2.transAxes, va="bottom", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F4F7FA", edgecolor="#94A3B8", alpha=0.95),
    )

    fig.suptitle(
        "圖 7｜Dev 跨隊基準與 Stage 2 機制：DCG 降噪提升總分，但未解決跨子題區分",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(out_dir / "fig7_dev_benchmark_and_stage2.png")
    plt.close(fig)


def fig8_cross_encoder_weights_infotype(hier: dict, ce_json: dict, info_tbl: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), gridspec_kw={"width_ratios": [1.15, 1.1]})

    # Left: 9->3 Weight Fix + RoBERTa-base Cross-Encoder on Train URL 5-Fold OOF
    hm = hier["models"]
    ce_tr = ce_json["train_url_5fold_oof"]
    models = [
        ("balanced9\n(1:5:3 隱含權重)", hm["balanced9"]["macro_f1"], hm["balanced9"]["mixed416_exact_rate"] * 100, "#E76F51"),
        ("balanced9 + prior\n(事後機率調整)", hm["balanced9_parent_prior"]["macro_f1"], hm["balanced9_parent_prior"]["mixed416_exact_rate"] * 100, "#E9A03B"),
        ("direct3\n(直接三分類)", hm["direct3"]["macro_f1"], hm["direct3"]["mixed416_exact_rate"] * 100, "#457B9D"),
        ("balanced3_on_9\n(三大類等權 9→3)", hm["balanced3_weights_on9"]["macro_f1"], hm["balanced3_weights_on9"]["mixed416_exact_rate"] * 100, "#2A9D8F"),
        ("RoBERTa-base CE\n(RTX 3090, 5F OOF)", ce_tr["macro_f1"], ce_tr["strict_mixed"]["exact_rate"] * 100, "#1D3557"),
    ]
    names = [m[0] for m in models]
    f1s = [m[1] for m in models]
    ex_r = [m[2] for m in models]
    cols = [m[3] for m in models]

    y = np.arange(len(models))
    bars = ax1.barh(y, f1s, height=0.55, color=cols, alpha=0.92)
    for bar, v, ex in zip(bars, f1s, ex_r):
        ax1.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"F1={v:.4f} | 416全對={ex:.1f}%", va="center", fontsize=8.3)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.8)
    ax1.set_xlim(0, 0.80)
    ax1.set_ylim(-1.15, 4.55)
    ax1.set_xlabel("Train URL 5-Fold Pooled OOF Macro-F1", fontsize=9.8)
    ax1.set_title("9→3 權重修正與 RoBERTa-base Cross-Encoder 基準", fontsize=11.2, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    ax1.text(
        0.02, 0.02,
        f"RoBERTa-base CE 總分最高 ({ce_tr['macro_f1']:.4f})，但 416 異標回合僅對 {ce_tr['strict_mixed']['exact_turns']}/416，\n"
        f"失敗回合中高達 {ce_tr['strict_mixed']['failed_constant']}/{416 - ce_tr['strict_mixed']['exact_turns']} "
        f"({ce_tr['strict_mixed']['failed_constant'] / (416 - ce_tr['strict_mixed']['exact_turns']) * 100:.1f}%) 全判成同一類！",
        transform=ax1.transAxes, va="bottom", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FDECEC", edgecolor="#D64550", alpha=0.95),
    )

    # Right: Dev Error Rate by Question Information Type (exclude n=1 Quantity)
    sub = info_tbl[info_tbl["dev_n"] >= 5].copy()
    x = np.arange(len(sub))
    w = 0.26
    b_rob = ax2.bar(x - w, sub["RoBERTa-base (5F Ens)"], w, label="RoBERTa-base (5F Ens)", color="#457B9D")
    b_clac = ax2.bar(x, sub["CLaC Prompt"], w, label="CLaC Prompt", color="#E9A03B")
    b_cse = ax2.bar(x + w, sub["CSE-UOI Stage 2"], w, label="CSE-UOI Stage 2", color="#2A9D8F")
    for bars in (b_rob, b_clac, b_cse):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r['info_type']}\n(n={int(r['dev_n'])})" for _, r in sub.iterrows()], fontsize=8.5)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Dev 錯誤率 (%)", fontsize=9.8)
    ax2.set_title("Dev (n=307, 排除 n=1 Quantity) 依問題資訊類型錯誤率", fontsize=11.2, fontweight="bold")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "圖 8｜權重修正、Cross-Encoder 子題同判瓶頸與問題資訊類型錯誤分布",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(out_dir / "fig8_cross_encoder_weights_infotype.png")
    plt.close(fig)


def main() -> None:
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    eda_json = json.loads(Path("outputs/eda/summary.json").read_text())
    audit_json = json.loads(Path("outputs/deep_eda/hf_and_format_audit.json").read_text())
    abl_json = json.loads(Path("outputs/deep_eda/ablation_and_splits.json").read_text())
    gpu_json = json.loads(Path("outputs/deep_eda/gpu_embedding_eda.json").read_text())

    turn_counts = pd.read_csv("outputs/turns/turn_counts.csv")
    abl_tbl = pd.read_csv("outputs/deep_eda/ablation_table.csv")
    ev_tbl = pd.read_csv("outputs/deep_eda/evasion_9class_stats.csv")
    umap_df = pd.read_csv("outputs/deep_eda/umap_coords.csv")
    dev_tbl = pd.read_csv("outputs/deep_eda/dev_benchmark_table.csv")
    dev_full = json.loads(Path("outputs/deep_eda/dev_benchmark_full.json").read_text())
    hier = json.loads(Path("outputs/deep_eda/hierarchical_9to3.json").read_text())
    ce_json = json.loads(Path("outputs/deep_eda/cross_encoder_baseline.json").read_text())
    info_tbl = pd.read_csv("outputs/deep_eda/question_info_type_dev_errors.csv")

    fig1_class_imbalance(eda_json, ev_tbl, out_dir)
    fig2_same_answer_diff_question(turn_counts, abl_tbl, gpu_json, out_dir)
    fig3_length_truncation_evidence(gpu_json, out_dir)
    fig4_ablation_and_split_leakage(abl_json, abl_tbl, gpu_json, out_dir)
    fig5_gpu_embedding_space(umap_df, ev_tbl, gpu_json, out_dir)
    fig6_annotator_disagreement(audit_json, out_dir)
    fig7_dev_benchmark_and_stage2(dev_tbl, dev_full, out_dir)
    fig8_cross_encoder_weights_infotype(hier, ce_json, info_tbl, out_dir)
    print("Generated all 8 figures in outputs/figures/")


if __name__ == "__main__":
    main()
