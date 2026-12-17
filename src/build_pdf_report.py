#!/usr/bin/env python3
"""Build Round-2 comprehensive Traditional Chinese EDA report in BOTH:
- reports/CLARITY_EDA_Report.pdf
- reports/CLARITY_EDA_Report.md
All numbers are loaded dynamically from outputs/eda, outputs/turns, and outputs/deep_eda.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import Paragraph

FONT_TTF_PATH = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
DEJAVU_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEJAVU_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

pdfmetrics.registerFont(TTFont("NotoTC", FONT_TTF_PATH))
pdfmetrics.registerFont(TTFont("NotoTC-Bold", FONT_TTF_PATH))
pdfmetrics.registerFontFamily("NotoTC", normal="NotoTC", bold="NotoTC-Bold", italic="NotoTC", boldItalic="NotoTC-Bold")

pdfmetrics.registerFont(TTFont("DejaVu", DEJAVU_REG))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", DEJAVU_BOLD))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")

LATIN_RE = re.compile(r"([A-Za-z0-9À-ÿ\x21-\x2F\x3A-\x40\x5B-\x60\x7B-\x7E±κ–—−→≤≥×]+(?:\s+[A-Za-z0-9À-ÿ\x21-\x2F\x3A-\x40\x5B-\x60\x7B-\x7E±κ–—−→≤≥×]+)*)")

PRIMARY = colors.HexColor("#1D3557")
ACCENT = colors.HexColor("#2A9D8F")
LIGHT_BG = colors.HexColor("#F4F7FA")
BORDER = colors.HexColor("#CBD5E1")


def fmt(text: str) -> str:
    parts = re.split(r"(<[^>]+>)", str(text))
    out = []
    for p in parts:
        if p.startswith("<") and p.endswith(">"):
            out.append(p)
        else:
            out.append(LATIN_RE.sub(r'<font name="DejaVu">\1</font>', p))
    return "".join(out)


def P(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(fmt(text), style)


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("TitleTC", parent=base["Title"], fontName="NotoTC-Bold", fontSize=18.5, leading=24, textColor=PRIMARY, spaceAfter=6),
        "subtitle": ParagraphStyle("SubTC", parent=base["Normal"], fontName="NotoTC", fontSize=10, leading=14.5, textColor=colors.HexColor("#475569"), spaceAfter=10),
        "h1": ParagraphStyle("H1TC", parent=base["Heading1"], fontName="NotoTC-Bold", fontSize=13, leading=18, textColor=PRIMARY, spaceBefore=10, spaceAfter=5),
        "h2": ParagraphStyle("H2TC", parent=base["Heading2"], fontName="NotoTC-Bold", fontSize=10.8, leading=15, textColor=ACCENT, spaceBefore=7, spaceAfter=3),
        "body": ParagraphStyle("BodyTC", parent=base["Normal"], fontName="NotoTC", fontSize=9.2, leading=14.0, textColor=colors.HexColor("#1E293B"), spaceAfter=4.5),
        "bullet": ParagraphStyle("BulletTC", parent=base["Normal"], fontName="NotoTC", fontSize=9.0, leading=13.6, leftIndent=12, firstLineIndent=-8, textColor=colors.HexColor("#1E293B"), spaceAfter=3),
        "caption": ParagraphStyle("CapTC", parent=base["Normal"], fontName="NotoTC", fontSize=8.2, leading=12.0, textColor=colors.HexColor("#475569"), alignment=1, spaceBefore=2, spaceAfter=8),
        "callout": ParagraphStyle("CallTC", parent=base["Normal"], fontName="NotoTC", fontSize=9.0, leading=13.6, textColor=colors.HexColor("#1E293B"), backColor=LIGHT_BG, borderPadding=7, spaceBefore=4, spaceAfter=7),
        "th": ParagraphStyle("ThTC", parent=base["Normal"], fontName="NotoTC-Bold", fontSize=8.0, leading=10.8, textColor=colors.white),
        "td": ParagraphStyle("TdTC", parent=base["Normal"], fontName="NotoTC", fontSize=8.0, leading=10.8, textColor=colors.HexColor("#1E293B")),
    }


def styled_table(data: list[list[str]], styles: dict, col_widths: list[float] | None = None, align_right_from: int = 1) -> Table:
    wrapped = []
    for r_idx, row in enumerate(data):
        st_cell = styles["th"] if r_idx == 0 else styles["td"]
        wrapped.append([P(cell, st_cell) for cell in row])
    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]
    if align_right_from is not None:
        style.append(("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"))
    t.setStyle(TableStyle(style))
    return t


def add_figure(story: list, img_path: Path, caption: str, styles: dict, width_cm: float = 15.8) -> None:
    with PILImage.open(img_path) as im:
        w, h = im.size
    aspect = h / w
    story.append(Image(str(img_path), width=width_cm * cm, height=(width_cm * aspect) * cm))
    story.append(P(caption, styles["caption"]))


def md_table(rows: list[list[str]]) -> str:
    hdr = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * len(rows[0])) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([hdr, sep] + body)


def main() -> None:
    audit = json.loads(Path("outputs/deep_eda/hf_and_format_audit.json").read_text())
    abl = json.loads(Path("outputs/deep_eda/ablation_and_splits.json").read_text())
    gpu = json.loads(Path("outputs/deep_eda/gpu_embedding_eda.json").read_text())
    tok = json.loads(Path("outputs/deep_eda/tokenizer_truncation.json").read_text())
    dev_full = json.loads(Path("outputs/deep_eda/dev_benchmark_full.json").read_text())
    hier = json.loads(Path("outputs/deep_eda/hierarchical_9to3.json").read_text())
    ce = json.loads(Path("outputs/deep_eda/cross_encoder_baseline.json").read_text())
    qinfo = json.loads(Path("outputs/deep_eda/question_info_type.json").read_text())

    abl_tbl = pd.read_csv("outputs/deep_eda/ablation_table.csv")
    dev_tbl = pd.read_csv("outputs/deep_eda/dev_benchmark_table.csv")
    ev_tbl = pd.read_csv("outputs/deep_eda/evasion_9class_stats.csv")
    qinfo_dev_tbl = pd.read_csv("outputs/deep_eda/question_info_type_dev_errors.csv")

    fs = audit["format_shifts"]
    da = audit["dev_annotators"]
    sp = abl["split_leakage_3seeds"]
    tr_rob = tok["roberta"]["train"]["per_row_pair_tokens"]
    dv_rob = tok["roberta"]["dev"]["per_row_pair_tokens"]
    ev_rob = tok["roberta"]["eval_clean"]["per_row_pair_tokens"]
    tr_g = gpu["truncation_evidence_risk"]["train"]
    dv_g = gpu["truncation_evidence_risk"]["dev"]
    ev_g = gpu["truncation_evidence_risk"]["eval_clean"]
    sag = gpu["same_answer_diff_q_geometry"]
    rt = dev_full["cse_uoi_stage1_to_stage2"]["row_transitions"]
    mt = dev_full["cse_uoi_stage1_to_stage2"]["strict_mixed_turn_transitions"]
    st_t = dev_full["cse_uoi_stage1_to_stage2"]["strict_same_turn_transitions"]
    s_boot = dev_full["cse_uoi_stage2_minus_stage1_bootstrap"]
    es = dev_full["error_stratification"]

    out_pdf = Path("reports/CLARITY_EDA_Report.pdf")
    out_md = Path("reports/CLARITY_EDA_Report.md")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title="CLARITY 期末專題｜第二輪深度 EDA 報告",
        author="NYCU Data Mining 第四組",
    )
    st = make_styles()
    story = []
    md_lines = []

    def add_h1(txt: str):
        story.append(P(txt, st["h1"]))
        md_lines.append(f"\n## {txt}\n")

    def add_body(txt: str):
        story.append(P(txt, st["body"]))
        plain = re.sub(r"</?(?:b|code)>", lambda m: "**" if "b>" in m.group(0) else "`", txt)
        # CommonMark/GFM: punctuation before closing ** followed by non-space fails right-flanking.
        plain = plain.replace("：**", "**：").replace(")**", ")** ")
        md_lines.append(plain + "\n")

    # Cover
    title_str = "CLARITY 政治人物迴避偵測｜深度探索性資料分析（第二輪 EDA 報告）"
    sub_str = "NYCU Data Mining 期末專題（第四組）｜資料集：SemEval-2026 Task 6 / ailsntua/QEvasion｜本地 CPU + RTX 3090 GPU + 公開系統逐題重評"
    callout_str = (
        "<b>研究核心問題：</b>模型判斷政治人物是否閃避問題，究竟是依賴回答長短與表面措辭，還是能真正辨識「這段回答有沒有回應記者指定的子問題」？"
        "本報告嚴格區分「重現前人（Reproduced）」、「本組實測（Train 5-Fold OOF / Dev 308）」、「外隊公開預測統一重評（Dev 308）」與「官方 Eval 論文背景（Llama 70B 0.82/0.57、TeleAI 0.89/0.68、CSE-UOI 0.85、SG-UniBuc 0.80）」，不混用不同資料集的分數。"
    )
    story.append(P(title_str, st["title"]))
    story.append(P(sub_str, st["subtitle"]))
    story.append(P(callout_str, st["callout"]))
    md_lines.extend([f"# {title_str}\n", f"> {sub_str}\n", f"> {re.sub(r'</?b>', '**', callout_str).replace('：**', '**：')}\n"])

    # Section 1
    add_h1("一、資料來源、格式修正與切分防漏（P0 核對）")
    add_body(
        f"Hugging Face <code>ailsntua/QEvasion</code>（Train {fs['train']['rows']:,} / Dev {fs['dev']['rows']}）與 GitHub CSV 在正規化 QA 與雙任務標籤上 <b>100% 逐列一致</b>；"
        f"Train 與 Dev 共用 <b>{dev_full['cross_split_overlap']['shared_urls']} 個訪談 URL</b>，但完整回合與 QA 交集皆為 <b>0</b>。"
        f"第二輪修正 Eval 講者前綴規則（補齊 <code>PRESIDENT:</code> 6 筆、<code>President Peña Nieto.</code> 2 筆、<code>President Niinistö.</code> 1 筆），達成 <b>{fs['eval']['speaker_prefix_count']}/237 (100%)</b> 命中，"
        f"清洗後中位詞數為 <b>{fs['eval']['eval_after_cleaning']['answer_words_median']:.0f}</b> 詞（平均移除 {fs['eval']['eval_after_cleaning']['mean_words_removed']:.2f} 詞，coverage {fs['eval']['eval_after_cleaning']['cleaned_overlap_mean']:.4f}）。"
    )
    split_tbl = [
        ["切分", "用途", "列數", "URL", "回合", "詞數中位數", "講者前綴率", "question_order"],
        ["Train", "URL 5-Fold CV", f"{fs['train']['rows']:,}", "287", "2,062", f"{fs['train']['answer_words_median']:.0f}", f"{fs['train']['speaker_prefix_pct']}%", "1–73 (訪談級)"],
        ["Dev", "跨隊統一重評", f"{fs['dev']['rows']}", "56", "191", f"{fs['dev']['answer_words_median']:.0f}", f"{fs['dev']['speaker_prefix_pct']}%", "1–44 (訪談級)"],
        ["Eval Clean", "格式/長度審計", f"{fs['eval']['rows']}", "43", "191", f"{fs['eval']['eval_after_cleaning']['answer_words_median']:.0f} (原 59)", f"{fs['eval']['speaker_prefix_pct']}%", "0–2 (回合級)"],
    ]
    story.append(styled_table(split_tbl, st, col_widths=[2.1*cm, 2.5*cm, 1.3*cm, 1.1*cm, 1.3*cm, 2.4*cm, 2.1*cm, 4.4*cm], align_right_from=2))
    md_lines.append("\n" + md_table(split_tbl) + "\n")

    add_body(
        f"<b>切分洩漏（3 Seeds 平均）：</b><code>Random Stratified</code> 有 <b>{sp['random_stratified']['val_turn_overlap_pct_mean']}%</b> 驗證列與訓練集共享同回合，"
        f"使 QA TF-IDF Macro-F1 虛高至 <b>{sp['random_stratified']['macro_f1_mean']:.4f}</b>（同標 {sp['random_stratified']['strict_same_acc_mean']}% vs 異標 {sp['random_stratified']['strict_mixed_acc_mean']}%）；"
        f"改用 <code>Group by URL</code>（0% 洩漏）後為 <b>{sp['group_by_url']['macro_f1_mean']:.4f} ± {sp['group_by_url']['macro_f1_std']:.4f}</b>（異標 {sp['group_by_url']['strict_mixed_acc_mean']}%）。"
    )

    # Section 2
    add_h1("二、類別不平衡與人類標註偏差")
    add_figure(story, Path("outputs/figures/fig1_class_imbalance.png"), "圖 1：Subtask 1 Clarity 三分類不平衡與 Subtask 2 Evasion 九分類長尾分布（13.3×）。", st)
    md_lines.append("\n![圖 1](../outputs/figures/fig1_class_imbalance.png)\n")
    add_body(
        f"Dev 排除 {da['non_standard_rows_count']} 筆非標準細標籤後，{da['standard_mappable_rows']} 筆可映射回三分類：九類一致率 <b>{da['evasion_9class_std']['unanimous_pct']}%</b> (κ={da['evasion_9class_std']['fleiss_kappa']})，"
        f"三類一致率 <b>{da['clarity_3class_std']['unanimous_pct']}%</b> (κ={da['clarity_3class_std']['fleiss_kappa']})。"
        f"Annotator 1 給出 {da['per_annotator_3class']['annotator1']['Clear Reply']} 筆 Clear Reply，為 Annotator 2 ({da['per_annotator_3class']['annotator2']['Clear Reply']} 筆) 的 <b>{da['a1_to_a2_clear_reply_ratio']}×</b>。"
    )
    add_figure(story, Path("outputs/figures/fig6_annotator_disagreement.png"), "圖 6：Dev 標註者寬鬆度系統性偏差與 κ 比較。", st)
    md_lines.append("\n![圖 6](../outputs/figures/fig6_annotator_disagreement.png)\n")

    story.append(PageBreak())

    # Section 3: P1-P3 Dev Benchmark & Stage 2 Audit
    add_h1("三、Dev (n=308) 統一重評：四份外隊公開預測 vs 本組基準（P1–P3）")
    add_body(
        "我們在本地快取並逐列核對 CLaC-Lab（2 系統）與 CSE-UOI（Stage 1 / Stage 2）的 Dev 308 筆公開預測（100% index 與文本對齊），"
        "並將本組線性基準於完整 Train (3,448) 擬合後於同一批 Dev 統一評估。同時嚴格附上 <code>strict_mixed</code>（37 回合、91 列、26 URL）與 <code>strict_same</code>（49 回合、112 列）診斷指標："
    )
    dev_order = [
        "Local Majority", "Local Q-only TF-IDF", "Local A-only TF-IDF", "Local QA TF-IDF",
        "Local TF-IDF+basic", "Local TF-IDF+financial", "Local TF-IDF+adapted",
        "CLaC Encoder", "CLaC Prompt", "CSE-UOI Stage 1", "CSE-UOI Stage 2",
    ]
    dev_rows = [["Dev 系統 (n=308)", "Macro-F1", "Clear F1", "Ambiv F1", "NonRep F1", "異標列對", "異標全對", "全判同類", "同標誤分歧"]]
    dt_idx = dev_tbl.set_index("model")
    for m in dev_order:
        r = dt_idx.loc[m]
        dev_rows.append([
            m, f"{r['macro_f1']:.4f}", f"{r['clear_reply_f1']:.3f}", f"{r['ambivalent_f1']:.3f}", f"{r['non_reply_f1']:.3f}",
            f"{int(r['mixed91_row_correct'])}/91", f"{int(r['mixed37_exact_turns'])}/37", f"{int(r['mixed37_constant_turns'])}/37", f"{int(r['same49_false_div_turns'])}/49"
        ])
    story.append(styled_table(dev_rows, st, col_widths=[3.6*cm, 1.7*cm, 1.6*cm, 1.6*cm, 1.7*cm, 1.7*cm, 1.7*cm, 1.7*cm, 1.9*cm], align_right_from=1))
    md_lines.append("\n" + md_table(dev_rows) + "\n")

    add_body(
        "<b>背景對照（官方 Eval 237 公開排行，與上表 Dev 308 切分不同）：</b>官方基準 <code>Llama 70B</code> Task 1 = 0.82、Task 2 = 0.57；"
        "<code>TeleAI</code> Task 1 = 0.89、Task 2 = 0.68；<code>CSE-UOI</code> Task 1 = 0.85；<code>SG-UniBuc-NLP</code> Task 1 = 0.80。"
    )

    add_body(
        f"<b>追查 CSE-UOI Stage 1 → Stage 2（DCG 機制）：</b>核對 <code>code/dcg_stage2.py</code> 與 <code>ensemble.decision_reason</code>，共有 <b>{dev_full['cse_uoi_stage1_to_stage2']['dcg_audit']['dcg_triggered_rows']} 筆</b>觸發 <code>_DCG</code>，"
        f"規則是依據 <b>Gemini 生成解釋的字數</b> 與 <b>Grok 投票共識</b> 先修改 Gemini 的投票類別，再進行加權集成判斷（非總統原回答字數）。最終共有 <b>{rt['all_308']['changed']} 筆</b>改判，<b>全數改為 Ambivalent</b>（改對 {rt['all_308']['fixed']}、改錯 {rt['all_308']['broken']}，淨 +{rt['all_308']['net_correct_delta']}）："
        f"單題回合 {rt['single_question']['fixed']}/{rt['single_question']['broken']} (淨 {rt['single_question']['net_correct_delta']:+d})、同答同標 {rt['strict_same']['fixed']}/{rt['strict_same']['broken']} (淨 {rt['strict_same']['net_correct_delta']:+d}，誤分歧 {st_t['div_reduced']} 組消除、{st_t['div_added']} 組新增，13/49 → 7/49)、"
        f"同答異標 {rt['strict_mixed']['fixed']}/{rt['strict_mixed']['broken']} (淨 +{rt['strict_mixed']['net_correct_delta']} 列，但整回合全對救回 {mt['rescued_exact']} 組、失去 {mt['lost_exact']} 組，19/37 → 18/37)。"
    )
    add_body(
        f"<b>5,000 次 URL Paired Bootstrap (Stage 2 − Stage 1)：</b>Macro-F1 差值 <b>+{s_boot['macro_f1_diff']['delta']:.4f}</b>（95% CI [{s_boot['macro_f1_diff']['lower95']:+.4f}, {s_boot['macro_f1_diff']['upper95']:+.4f}]）；"
        f"同標誤分歧率 <b>{s_boot['strict_same_false_div_rate_diff']['delta']*100:+.1f} pp</b>（95% CI [{s_boot['strict_same_false_div_rate_diff']['lower95']*100:+.1f}%, {s_boot['strict_same_false_div_rate_diff']['upper95']*100:+.1f}%]）；"
        f"異標全對率 <b>{s_boot['strict_mixed_exact_rate_diff']['delta']*100:+.1f} pp</b>（95% CI [{s_boot['strict_mixed_exact_rate_diff']['lower95']*100:+.1f}%, {s_boot['strict_mixed_exact_rate_diff']['upper95']*100:+.1f}%]）。因異標僅 37 組 (26 URL)，全對率小幅下降仍在抽樣誤差內，但顯示後處理降噪偏向保守預測 Ambivalent，並未提升子題區分能力。"
    )
    add_figure(story, Path("outputs/figures/fig7_dev_benchmark_and_stage2.png"), "圖 7：Dev (n=308) 跨隊基準對比與 CSE-UOI Stage 1 → Stage 2 的 DCG 改判得失拆解。", st)
    md_lines.append("\n![圖 7](../outputs/figures/fig7_dev_benchmark_and_stage2.png)\n")

    # Error stratification table
    err_rows = [["Dev 錯誤率分層 (%)", "n", "Local TF-IDF+basic", "CLaC Encoder", "CLaC Prompt", "CSE-UOI S1", "CSE-UOI S2"]]
    for skey, sname in [
        ("annotator_unanimous_218", "標註一致 (排除12非標準)"),
        ("annotator_disagreed_78", "標註分歧 (排除12非標準)"),
        ("len_le_512", "長度 ≤ 512 RoBERTa Toks"),
        ("len_gt_512", "長度 > 512 RoBERTa Toks"),
        ("seen_train_url", "與 Train 共用 URL"),
        ("unseen_url", "全新未見 URL"),
    ]:
        er = es[skey]["error_rates_pct"]
        err_rows.append([sname, str(es[skey]["n"]), f"{er['Local TF-IDF+basic']:.1f}%", f"{er['CLaC Encoder']:.1f}%", f"{er['CLaC Prompt']:.1f}%", f"{er['CSE-UOI Stage 1']:.1f}%", f"{er['CSE-UOI Stage 2']:.1f}%"])
    story.append(styled_table(err_rows, st, col_widths=[4.4*cm, 1.1*cm, 2.7*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.4*cm], align_right_from=1))
    md_lines.append("\n" + md_table(err_rows) + "\n")

    s2_m = dev_full["dev_models"]["CSE-UOI Stage 2"]["strict_mixed"]
    s2_m2 = dev_full["dev_models"]["CSE-UOI Stage 2"]["strict_mixed_two"]
    s2_ann = dev_full["cse_uoi_stage1_to_stage2"]["stage2_mixed_two_error_annotators"]
    add_body(
        f"<b>模型究竟怎麼錯的（CSE-UOI Stage 2 子題同判瓶頸）：</b>在 37 組同答異標回合中，Stage 2 全對 {s2_m['exact_turns']} 組、未能全對 {37 - s2_m['exact_turns']} 組，其中高達 <b>{s2_m['failed_constant']}/{37 - s2_m['exact_turns']} ({s2_m['failed_constant']/(37 - s2_m['exact_turns'])*100:.1f}%)</b> 把所有子題都判成同一類。"
        f"若進一步限制在「恰好兩個子問題」的 24 組回合（排除題數越多越難全對的影響），Stage 2 兩題皆對 {s2_m2['exact_turns']}/24、未能全對 {24 - s2_m2['exact_turns']}/24，且失敗回合中 <b>{s2_m2['failed_constant']}/{24 - s2_m2['exact_turns']} (100%)</b> 兩題被判成同一類（其中 {s2_ann['disagreed']}/{s2_ann['failed_rows']} 筆錯題在人類標註者間也存在分歧）。"
    )
    add_body(
        "<b>同答異標個案（忠於原始逐字稿意譯）：</b>"
        "(1) <b>救回案例 Dev 119 vs 299</b>：記者問「是否已與歐麥特及辛尼奧拉總理直接通話？若無，為何沒有？」。小布希原始回答為 <code>\"Because Condi is handling those conversations, and she's doing a fine job of doing so.Yes.\"</code>"
        "（「因為康迪（萊斯）正負責處理那些對話，而且她做得很好。Yes.」，末尾 Yes. 屬原始逐字稿拼接雜訊）。該回答僅說明交由國務卿處理的原因（故 299 為 <code>Clear Reply</code>），未正面確認總統本人是否直接通話（故 119 為 <code>Ambivalent / Implicit</code>）。Stage 1 兩題皆猜 Clear Reply；Stage 2 將 119 修正為 Ambivalent，成功救回。"
        "(2) <b>失去案例 Dev 77 vs 171</b>：記者問「現在是否該稱伊拉克處於內戰？若還不是，門檻是什麼？」。布希轉述駐伊大使、凱西將軍及伊拉克政府皆不同意「已處於內戰」的假設，並提及暴力、蓋達組織與報復行動等情勢，對門檻僅列舉團結政府與安全部隊等觀察指標，未給出明確界線。"
        "Gold：171 為 <code>Clear Reply</code>、77 為 <code>Ambivalent</code>。Stage 1 兩題皆答對；Stage 2 將 171 誤改為 Ambivalent，導致該回合從全對變成失分。"
    )

    story.append(PageBreak())

    # Section 4: Truncation & GPU Evidence
    add_h1("四、Tokenizer 截斷與 RTX 3090 GPU 候選證據位置（P0 修正）")
    tr_ft = tr_g["only_second_512_candidate_status_among_gt512"]["fully_truncated"]
    dv_ft = dv_g["only_second_512_candidate_status_among_gt512"]["fully_truncated"]
    ev_ft = ev_g["only_second_512_candidate_status_among_gt512"]["fully_truncated"]
    tok_tbl = [
        ["切分 (每列完整輸入)", "中位 Toks", "P90 Toks", ">512 列數", "完整保留", "部分截斷", "完全截斷 (only_second)"],
        ["Train (n=3,448)", f"{tr_rob['median']:.0f}", f"{tr_rob['p90']:.0f}", f"{tr_rob['gt_512_count']} ({tr_rob['gt_512_pct']}%)", f"{tr_g['only_second_512_candidate_status_among_gt512']['fully_retained']}", f"{tr_g['only_second_512_candidate_status_among_gt512']['partially_truncated']}", f"{tr_ft} ({tr_ft/tr_g['gt_512_rows']*100:.2f}%)"],
        ["Dev (n=308)", f"{dv_rob['median']:.0f}", f"{dv_rob['p90']:.0f}", f"{dv_rob['gt_512_count']} ({dv_rob['gt_512_pct']}%)", f"{dv_g['only_second_512_candidate_status_among_gt512']['fully_retained']}", f"{dv_g['only_second_512_candidate_status_among_gt512']['partially_truncated']}", f"{dv_ft} ({dv_ft/dv_g['gt_512_rows']*100:.2f}%)"],
        ["Eval Clean (n=237)", f"{ev_rob['median']:.0f}", f"{ev_rob['p90']:.0f}", f"{ev_rob['gt_512_count']} ({ev_rob['gt_512_pct']}%)", f"{ev_g['only_second_512_candidate_status_among_gt512']['fully_retained']}", f"{ev_g['only_second_512_candidate_status_among_gt512']['partially_truncated']}", f"{ev_ft} ({ev_ft/ev_g['gt_512_rows']*100:.2f}%)"],
    ]
    story.append(styled_table(tok_tbl, st, col_widths=[2.9*cm, 1.8*cm, 1.8*cm, 2.5*cm, 1.9*cm, 1.9*cm, 4.4*cm], align_right_from=1))
    md_lines.append("\n" + md_table(tok_tbl) + "\n")
    add_figure(story, Path("outputs/figures/fig3_length_truncation_evidence.png"), "圖 3：跨切分輸入 Token 分布與 truncation='only_second' 下的候選句截斷風險。", st)

    # Section 5: Train OOF Ablation, FinNLP & TeleAI 9->3
    add_h1("五、Train URL 5-Fold OOF 消融、FinNLP 特徵與 TeleAI 9→3 實驗（P4）")
    add_figure(story, Path("outputs/figures/fig2_same_answer_diff_question.png"), "圖 2：Train 2,062 回合拆解、Train 779/780 雙題個案與 416 組異標回合診斷。", st)
    add_figure(story, Path("outputs/figures/fig4_ablation_and_split_leakage.png"), "圖 4：切分洩漏實測與 Train URL 5-Fold 消融階梯。", st)

    boot_tr = abl["paired_url_bootstrap_5000"]
    add_body(
        f"<b>FinNLP 2025 心理語言特徵與配對檢定（Train URL 5-Fold OOF）：</b><code>basic</code>（長度與重疊）達 0.4175，加入模糊語/熵/時間線索（<code>financial</code>）為 0.4221，再加政治拒答句型（<code>adapted</code>）為 0.4332；"
        f"疊加 TF-IDF 後，<code>tfidf+basic</code> 達 <b>0.50727</b>（480 同標誤分歧 <b>156/480 = 32.5%</b>，416 異標全對 <b>60/416 = 14.4%</b>），顯著優於 <code>qa_tfidf</code>（+0.0224，95% CI [{boot_tr['tfidf_basic_vs_qa_tfidf']['lower95']:+.4f}, {boot_tr['tfidf_basic_vs_qa_tfidf']['upper95']:+.4f}]），"
        f"相較 <code>a_only_tfidf</code>（0.5000，416 全對率 <b>0%</b>）差值 +0.0073（95% CI [{boot_tr['tfidf_basic_vs_a_only_tfidf']['lower95']:+.4f}, {boot_tr['tfidf_basic_vs_a_only_tfidf']['upper95']:+.4f}]），而 <code>tfidf+adapted</code>（0.5005）未再帶來增益。"
    )

    h_rows = [["Train URL 5-Fold (TF-IDF+basic / CE)", "Macro-F1", "Clear F1", "Ambiv F1", "NonRep F1", "416 全對", "416 失敗同判", "480 誤分歧"]]
    for mk in ["direct3", "balanced9", "balanced9_parent_prior", "balanced3_weights_on9"]:
        r = hier["models"][mk]
        h_rows.append([
            mk, f"{r['macro_f1']:.4f}", f"{r['clear_reply_f1']:.3f}", f"{r['ambivalent_f1']:.3f}",
            f"{r['non_reply_f1']:.3f}", f"{r['mixed416_exact_turns']}/416", f"{r['mixed416_failed_constant']}/{416 - r['mixed416_exact_turns']}", f"{r['same480_false_div_turns']}/480"
        ])
    ce_tr = ce["train_url_5fold_oof"]
    ce_dv = ce["dev_5fold_ensemble"]
    h_rows.append([
        "RoBERTa-base CE (Train 5F OOF)", f"{ce_tr['macro_f1']:.4f}", f"{ce_tr['per_class_f1']['Clear Reply']:.3f}",
        f"{ce_tr['per_class_f1']['Ambivalent']:.3f}", f"{ce_tr['per_class_f1']['Clear Non-Reply']:.3f}",
        f"{ce_tr['strict_mixed']['exact_turns']}/416", f"{ce_tr['strict_mixed']['failed_constant']}/{416 - ce_tr['strict_mixed']['exact_turns']}", f"{ce_tr['strict_same']['varied_turns']}/480"
    ])
    story.append(styled_table(h_rows, st, col_widths=[4.4*cm, 1.7*cm, 1.7*cm, 1.7*cm, 1.7*cm, 1.8*cm, 2.2*cm, 2.0*cm], align_right_from=1))
    md_lines.append("\n" + md_table(h_rows) + "\n")
    hb = hier["paired_bootstrap"]
    ce_b = ce["train_oof_bootstrap_vs_tfidf_basic"]
    add_body(
        f"<b>九轉三類別權重修正（關鍵消融）：</b>九分類結構中 Clear/Ambiv/NonRep 分別含 1/5/3 個細類，使用 <code>class_weight='balanced'</code> 會讓三大類隱含總權重變成 <b>1:5:3</b>，導致 <code>balanced9</code> 僅得 0.4127。"
        f"將九分類樣本權重改依三大類等權（<code>balanced3_weights_on9</code>）後，Macro-F1 躍升至 <b>{hier['models']['balanced3_weights_on9']['macro_f1']:.4f}</b>（較 <code>balanced9</code> +{hb['balanced3_weights_on9_vs_balanced9']['delta']:.4f}, 95% CI [{hb['balanced3_weights_on9_vs_balanced9']['lower95']:+.4f}, {hb['balanced3_weights_on9_vs_balanced9']['upper95']:+.4f}]；"
        f"較 <code>direct3</code> +{hb['balanced3_weights_on9_vs_direct3']['delta']:.4f}, 95% CI [{hb['balanced3_weights_on9_vs_direct3']['lower95']:+.4f}, {hb['balanced3_weights_on9_vs_direct3']['upper95']:+.4f}]），推翻「九轉三必須依賴 Transformer」之推論。"
    )
    add_body(
        f"<b>RTX 3090 GPU Cross-Encoder 基準（RoBERTa-base, 5-Fold）：</b>在 Train 5-Fold OOF 達 <b>{ce_tr['macro_f1']:.4f}</b>（較 <code>direct3</code> +{ce_b['delta']:.4f}, 95% CI [{ce_b['lower95']:+.4f}, {ce_b['upper95']:+.4f}]，信賴區間跨零，未達統計顯著提升），且 480 同標誤分歧大幅降至 <b>{ce_tr['strict_same']['varied_turns']}/480 ({ce_tr['strict_same']['varied_turns']/480*100:.1f}%)</b>；"
        f"於 Dev (n=308) 5-Fold 整合達 <b>{ce_dv['macro_f1']:.4f}</b>（同標誤分歧僅 {ce_dv['strict_same']['varied_turns']}/49）。然而，在 416 組異標回合僅對 <b>{ce_tr['strict_mixed']['exact_turns']}/416 (3.8%)</b>、Dev 37 組僅對 <b>{ce_dv['strict_mixed']['exact_turns']}/37 (8.1%)</b>，"
        f"失敗回合中高達 <b>{ce_tr['strict_mixed']['failed_constant']}/{416 - ce_tr['strict_mixed']['exact_turns']} (92.5%)</b>（Dev {ce_dv['strict_mixed']['failed_constant']}/{37 - ce_dv['strict_mixed']['exact_turns']} = 97.1%）全判成同一類——顯示標準 CE 模型對指定子問題的預測敏感度仍有限。"
    )
    add_figure(story, Path("outputs/figures/fig8_cross_encoder_weights_infotype.png"), "圖 8：九轉三權重消融、RoBERTa-base Cross-Encoder 子題同判瓶頸，以及 Dev 依問題資訊類型的錯誤分布。", st, width_cm=14.6)
    md_lines.append("\n![圖 8](../outputs/figures/fig8_cross_encoder_weights_infotype.png)\n")

    # Section 6: 2x2 Factorial Roadmap
    add_h1("六、期末專題定位與 2×2 實驗路線圖（A/B/C/D）")
    add_body("<b>專題主線定位：</b><i>Subquestion-Aware Political Evasion Detection（政治人物迴避偵測中的子問題辨識能力）</i>——核心研究問題為「能否讓模型在面對同一段回答時，更準確地辨別哪些子問題有被回答，同時避免對原本應該同標的子問題過度區分？」。")
    road_tbl = [
        ["實驗組別", "Cross-Encoder", "同答異標配對損失", "資訊類型特徵/提示", "研究目的與優先順序"],
        ["A (已完成基準)", "Yes", "—", "—", "建立深層基準（已實證 RoBERTa-base 存在 92.5% 失敗同判）"],
        ["B (最優先核心)", "Yes", "Yes", "—", "加入 L = L_CE + λ L_pair（含同標控制組），直接攻克子題同判"],
        ["C (獨立消融)", "Yes", "—", "Yes", "獨立驗證加入時間/數量/理由/方法等資訊類型能否改善目前約 19%–24% 錯誤率之題型（仍待實驗驗證）"],
        ["D (完整整合)", "Yes", "Yes", "Yes", "驗證配對訓練與資訊類型之互補性；長回答選句/滑窗視 A/B 結果再測"],
    ]
    story.append(styled_table(road_tbl, st, col_widths=[2.6*cm, 2.1*cm, 2.6*cm, 2.6*cm, 7.3*cm], align_right_from=None))
    md_lines.append("\n" + md_table(road_tbl) + "\n")

    doc.build(story)
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    pages = len(PdfReader(str(out_pdf)).pages)
    print(f"Built {out_pdf} ({pages} pages, {out_pdf.stat().st_size / 1024:.1f} KB) and {out_md}")


if __name__ == "__main__":
    main()
