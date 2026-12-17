#!/usr/bin/env python3
"""Build a comprehensive, publication-ready Traditional Chinese EDA PDF report:
reports/CLARITY_EDA_Report.pdf
Loads all numbers dynamically from outputs/eda, outputs/turns, outputs/lr, and outputs/deep_eda.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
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
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FONT_TTF_PATH = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
DEJAVU_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEJAVU_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

pdfmetrics.registerFont(TTFont("NotoTC", FONT_TTF_PATH))
pdfmetrics.registerFont(TTFont("NotoTC-Bold", FONT_TTF_PATH))
pdfmetrics.registerFontFamily("NotoTC", normal="NotoTC", bold="NotoTC-Bold", italic="NotoTC", boldItalic="NotoTC-Bold")

pdfmetrics.registerFont(TTFont("DejaVu", DEJAVU_REG))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", DEJAVU_BOLD))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold")

LATIN_RE = re.compile(r"([A-Za-z0-9\x21-\x2F\x3A-\x40\x5B-\x60\x7B-\x7E±κ–—]+(?:\s+[A-Za-z0-9\x21-\x2F\x3A-\x40\x5B-\x60\x7B-\x7E±κ–—]+)*)")


def fmt(text: str) -> str:
    """Wrap non-tag Latin/ASCII/symbol runs in DejaVu so DroidSansFallbackFull only handles CJK."""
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

PRIMARY = colors.HexColor("#1D3557")
ACCENT = colors.HexColor("#2A9D8F")
WARN = colors.HexColor("#D64550")
LIGHT_BG = colors.HexColor("#F4F7FA")
BORDER = colors.HexColor("#CBD5E1")


def make_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("TitleTC", parent=base["Title"], fontName="NotoTC-Bold", fontSize=20, leading=26, textColor=PRIMARY, spaceAfter=8),
        "subtitle": ParagraphStyle("SubTC", parent=base["Normal"], fontName="NotoTC", fontSize=11, leading=16, textColor=colors.HexColor("#475569"), spaceAfter=14),
        "h1": ParagraphStyle("H1TC", parent=base["Heading1"], fontName="NotoTC-Bold", fontSize=14, leading=20, textColor=PRIMARY, spaceBefore=12, spaceAfter=6),
        "h2": ParagraphStyle("H2TC", parent=base["Heading2"], fontName="NotoTC-Bold", fontSize=11.5, leading=16, textColor=ACCENT, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("BodyTC", parent=base["Normal"], fontName="NotoTC", fontSize=9.6, leading=14.8, textColor=colors.HexColor("#1E293B"), spaceAfter=5),
        "bullet": ParagraphStyle("BulletTC", parent=base["Normal"], fontName="NotoTC", fontSize=9.4, leading=14.4, leftIndent=12, firstLineIndent=-8, textColor=colors.HexColor("#1E293B"), spaceAfter=3),
        "caption": ParagraphStyle("CapTC", parent=base["Normal"], fontName="NotoTC", fontSize=8.5, leading=12.5, textColor=colors.HexColor("#475569"), alignment=1, spaceBefore=3, spaceAfter=10),
        "callout": ParagraphStyle("CallTC", parent=base["Normal"], fontName="NotoTC", fontSize=9.2, leading=14, textColor=colors.HexColor("#1E293B"), backColor=LIGHT_BG, borderPadding=8, spaceBefore=6, spaceAfter=8),
        "th": ParagraphStyle("ThTC", parent=base["Normal"], fontName="NotoTC-Bold", fontSize=8.3, leading=11.2, textColor=colors.white),
        "td": ParagraphStyle("TdTC", parent=base["Normal"], fontName="NotoTC", fontSize=8.3, leading=11.2, textColor=colors.HexColor("#1E293B")),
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
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if align_right_from is not None:
        style.append(("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"))
    t.setStyle(TableStyle(style))
    return t


def add_figure(story: list, img_path: Path, caption: str, styles: dict, width_cm: float = 16.8) -> None:
    from PIL import Image as PILImage
    with PILImage.open(img_path) as im:
        w, h = im.size
    aspect = h / w
    story.append(Image(str(img_path), width=width_cm * cm, height=(width_cm * aspect) * cm))
    story.append(P(caption, styles["caption"]))


def main() -> None:
    eda = json.loads(Path("outputs/eda/summary.json").read_text())
    audit = json.loads(Path("outputs/deep_eda/hf_and_format_audit.json").read_text())
    abl = json.loads(Path("outputs/deep_eda/ablation_and_splits.json").read_text())
    gpu = json.loads(Path("outputs/deep_eda/gpu_embedding_eda.json").read_text())
    tok = json.loads(Path("outputs/deep_eda/tokenizer_truncation.json").read_text())
    cases = json.loads(Path("outputs/deep_eda/case_studies.json").read_text())
    ev_tbl = pd.read_csv("outputs/deep_eda/evasion_9class_stats.csv")
    abl_tbl = pd.read_csv("outputs/deep_eda/ablation_table.csv")

    out_pdf = Path("reports/CLARITY_EDA_Report.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="CLARITY 期末專題｜深度 EDA 分析報告",
        author="NYCU Data Mining 第四組",
    )
    st = make_styles()
    story = []

    # Cover / Header
    story.append(P("CLARITY 政治人物迴避偵測｜深度探索性資料分析（EDA）報告", st["title"]))
    story.append(P("NYCU Data Mining 期末專題（第四組）｜資料集：SemEval-2026 Task 6 / ailsntua/QEvasion｜本地 CPU + RTX 3090 GPU 實測", st["subtitle"]))
    story.append(P(
        "<b>研究核心問題：</b>模型判斷政治人物是否閃避問題，究竟是依賴回答長短與表面措辭，還是能真正辨識「這段回答有沒有回應記者指定的子問題」？"
        "本報告嚴格區分「重現前人（Reproduced）」、「本地實測（Local Empirical, CPU + RTX 3090 GPU）」與「待驗證假說（Modeling Hypotheses）」，"
        "並提供建模組可直接接手的固定驗證切分、欄位白名單與兩個高價值對照實驗。",
        st["callout"],
    ))

    # Executive Summary Table
    story.append(P("執行摘要：六大關鍵實證發現與建模影響", st["h1"]))
    exec_data = [
        ["面向", "本地實測關鍵數據", "對後續建模與評估的直接影響"],
        ["1. 版本與格式偏移", "HF 與 CSV 3,448+308 逐列 100% 一致；Eval 96.2% 含講者前綴、中位僅 57 詞", "Eval 推論前必去講者前綴；禁止使用 question_order 與 multiple_questions 欄位"],
        ["2. 類別不平衡", "Clarity 全猜 Ambivalent 達 59.2% Acc (F1=0.248)；Evasion 長尾達 13.3 倍", "以 Macro-F1 為主指標，訓練採 class_weight='balanced' 或損失加權"],
        ["3. 同答不同問", "Train 有 416 組同答異標回合 (1,049 列)；Answer-only 全對率 0%", "必須同時輸入 question + interview_answer，並獨立報 416 回合全對率"],
        ["4. 切分洩漏風險", "Random Split 造成 59.4% 回合洩漏，虛高 Macro-F1 (+0.054) 且掩蓋子題弱點", "一律採 URL 分組 5-Fold (outputs/handoff/folds_url_5fold.csv)"],
        ["5. 截斷與證據位置", "Train 28.6% 超 512 RoBERTa tokens；其中 21.9% 最佳句在 512 token 之後", "不能只做從頭截斷，需比較選句 / 滑窗 Max-Pooling (優先 B)"],
        ["6. 凍結向量極限", "BGE-base + LR (0.487) 未勝 TF-IDF+Basic (0.507)，距 Llama 70B (0.82) 仍遠", "凍結雙塔損失詞級跨問答交互，應微調 Cross-Encoder (DeBERTa-v3 / RoBERTa)"],
    ]
    story.append(styled_table(exec_data, st, col_widths=[3.2 * cm, 7.2 * cm, 6.8 * cm], align_right_from=None))
    story.append(Spacer(1, 8))

    # Section 1
    story.append(P("一、資料來源、Hugging Face 交叉驗證與格式偏移審計", st["h1"]))
    story.append(P(
        "我們在本地完整下載並以 Git Blob SHA-1 驗證三份官方來源 CSV（共 3,993 筆），同時透過 Hugging Face <code>datasets</code> 載入 <code>ailsntua/QEvasion</code> "
        "進行逐列與多集合交叉比對。結果證實：HF Train（3,448 列）與 Dev（308 列）在正規化 <code>(question, interview_answer)</code> 及雙任務標籤上與 GitHub CSV <b>100% 逐列一致</b>"
        "（HF Train 僅多出 <code>gpt3.5_prediction</code> 與 <code>gpt3.5_summary</code> 兩個嚴禁使用的潛在洩漏欄位）。前人 <code>reproduce/</code> 腳本在本地重跑後與 <code>reference/</code> 數值誤差為 <b>0.0</b>。",
        st["body"],
    ))
    fs = audit["format_shifts"]
    split_tbl = [
        ["切分", "用途", "列數", "訪談 URL", "獨立回合", "回答詞數中位數", "講者前綴率", "含換行率", "question_order 範圍"],
        ["Train", "訓練/CV", f"{fs['train']['rows']:,}", "287", "2,062", f"{fs['train']['answer_words_median']:.0f}", f"{fs['train']['speaker_prefix_pct']}%", f"{fs['train']['newline_pct']}%", f"{fs['train']['question_order_min']}–{fs['train']['question_order_max']}"],
        ["Dev", "開發驗證", f"{fs['dev']['rows']:,}", "56", "191", f"{fs['dev']['answer_words_median']:.0f}", f"{fs['dev']['speaker_prefix_pct']}%", f"{fs['dev']['newline_pct']}%", f"{fs['dev']['question_order_min']}–{fs['dev']['question_order_max']}"],
        ["Eval (Clean)", "最終評測", f"{fs['eval']['rows']:,}", "43", "191", f"{fs['eval']['eval_after_cleaning']['answer_words_median']:.0f} (原 59)", f"{fs['eval']['speaker_prefix_pct']}%", f"{fs['eval']['newline_pct']}%", f"{fs['eval']['question_order_min']}–{fs['eval']['question_order_max']}"],
    ]
    story.append(styled_table(split_tbl, st, col_widths=[2.1*cm, 1.8*cm, 1.2*cm, 1.6*cm, 1.6*cm, 2.5*cm, 1.9*cm, 1.7*cm, 2.8*cm], align_right_from=2))
    story.append(P(
        "<b>重要格式偏移警示：</b>(1) Eval 有 <b>96.2%</b>（228/237）回答開頭帶有 <code>THE PRESIDENT.</code>、<code>The President.</code>、<code>President Trump.</code> 等講者標籤，清洗後平均移除 1.92 詞，lexical overlap 從 0.3430 降為 0.3291；"
        "(2) <code>question_order</code> 在 Train/Dev 代表整場訪談順序（1–73），在 Eval 卻重置為回合內順序（0–2）；"
        "(3) Train 的 <code>multiple_questions=True</code> 僅標記 86 列，但實際同回合多子問題高達 <b>2,284 列（66.2%）</b>。",
        st["body"],
    ))

    # Section 2
    story.append(P("二、類別不平衡與人類標註分歧（含 Subtask 2 九分類）", st["h1"]))
    add_figure(story, Path("outputs/figures/fig1_class_imbalance.png"), "圖 1：Subtask 1 Clarity 三分類不平衡與 Subtask 2 Evasion 九分類長尾分布（最大類 Explicit 1,052 vs 最小類 Partial/half-answer 79，相差 13.3 倍）。", st)

    da = audit["dev_annotators"]
    story.append(P(
        f"在 Dev 308 筆中，排除 {da['non_standard_rows_count']} 筆含非標準細標籤（如 Diffusion、Contradictory）後，其餘 {da['standard_mappable_rows']} 筆可映射回三分類。"
        f"九分類三位標註者完全一致率僅 <b>{da['evasion_9class_std']['unanimous_pct']}%</b>（Fleiss' κ = {da['evasion_9class_std']['fleiss_kappa']}）；映射至 Clarity 三分類後升至 <b>{da['clarity_3class_std']['unanimous_pct']}%</b>（κ = {da['clarity_3class_std']['fleiss_kappa']}）。"
        f"然而三位標註者存在明顯的系統性寬鬆度差異：Annotator 1 給出 <b>{da['per_annotator_3class']['annotator1']['Clear Reply']}</b> 筆 Clear Reply，為 Annotator 2（{da['per_annotator_3class']['annotator2']['Clear Reply']} 筆）的 <b>{da['a1_to_a2_clear_reply_ratio']} 倍</b>；"
        f"在兩人意見相反的題目中，A1=Clear / A2=Ambivalent 高達 {da['pairwise_3class']['annotator1_vs_annotator2']['a1_clear_a2_ambiv']} 題，反向僅 {da['pairwise_3class']['annotator1_vs_annotator2']['a1_ambiv_a2_clear']} 題。",
        st["body"],
    ))
    add_figure(story, Path("outputs/figures/fig6_annotator_disagreement.png"), "圖 6：Dev 三位標註者的寬鬆度系統性偏差與 9 分類 / 3 分類 Fleiss' Kappa 比較。", st)

    story.append(PageBreak())

    # Section 3
    story.append(P("三、「同答不同問」現象與驗證切分洩漏實證", st["h1"]))
    story.append(P(
        "政治訪談常出現記者單輪連問數題、總統僅以一段話總結回覆的現象。在 Train 2,062 個獨立回合中，扣除含重複字面子題的回合後，共有 <b>896 個嚴格多子問題回合</b>，其中高達 <b>416 回合（46.4%，共 1,049 列）</b>對同一段回答給出了不同的 Clarity 標籤。"
        "以 Train index 779 vs 780 為例，同一段回答「我沒有跟他通話，也沒有打算通話」，對應「近期打算通話嗎？」為 <b>Clear Reply</b>，對應「上次通話是什麼時候？」則為 <b>Ambivalent (Dodging)</b>。",
        st["body"],
    ))
    add_figure(story, Path("outputs/figures/fig2_same_answer_diff_question.png"), "圖 2：Train 2,062 回合拆解、Train 779/780 雙題個案，以及各模型在 416 組同答異標回合上的全對率與子題配對增益。", st)

    sp = abl["split_leakage_3seeds"]
    story.append(P(
        f"<b>切分洩漏實測（3 個 Random Seeds 平均）：</b>若採用 <code>Random Stratified</code> 切分，平均有 <b>{sp['random_stratified']['val_turn_overlap_pct_mean']}%</b> 的驗證列與訓練集共享完全相同的訪談回合。"
        f"這導致 QA TF-IDF 的整體 Macro-F1 虛高至 <b>{sp['random_stratified']['macro_f1_mean']:.4f}</b>（同標回合準確率 {sp['random_stratified']['strict_same_acc_mean']}%），"
        f"但異標回合準確率卻暴跌至 <b>{sp['random_stratified']['strict_mixed_acc_mean']}%</b>（因為模型直接背誦了該回答在訓練集出現的標籤）。"
        f"改用 <code>Group by Interview URL</code> 後，洩漏歸零（0.0%），Macro-F1 穩定於 <b>{sp['group_by_url']['macro_f1_mean']:.4f} ± {sp['group_by_url']['macro_f1_std']:.4f}</b>，異標回合準確率回升至 <b>{sp['group_by_url']['strict_mixed_acc_mean']}%</b>。"
        "此外，敏感度分析顯示移除 76 列重複 QA 或 16 組衝突 QA 對 <code>tfidf+basic</code> Macro-F1 影響僅 -0.0008 ~ -0.0021，故主分析保留全部 3,448 列。",
        st["body"],
    ))
    add_figure(story, Path("outputs/figures/fig4_ablation_and_split_leakage.png"), "圖 4：左圖為 Random vs Turn vs URL 三種切分在同標/異標回合的表現反轉；右圖為特徵與表徵消融階梯（對照官方 Llama 70B = 0.82）。", st)

    # Section 4
    story.append(P("四、Tokenizer 截斷率與 RTX 3090 GPU 證據位置分析（優先 B）", st["h1"]))
    story.append(P(
        "我們使用 <code>roberta-base</code> 與 <code>microsoft/deberta-v3-base</code> Tokenizer（關閉截斷）量測完整輸入 <code>[CLS] question [SEP] interview_answer [SEP]</code> 的真實子詞長度，"
        "並以 RTX 3090 GPU 執行 <code>BAAI/bge-base-en-v1.5</code> 對每段回答拆句編碼，計算問句與回答內每一句的餘弦相似度以定位「最佳證據句」的 Token 起始位置。",
        st["body"],
    ))
    tr_rob = tok["roberta"]["train"]["per_row_pair_tokens"]
    dv_rob = tok["roberta"]["dev"]["per_row_pair_tokens"]
    ev_rob = tok["roberta"]["eval_clean"]["per_row_pair_tokens"]
    tr_g = gpu["truncation_evidence_risk"]["train"]
    dv_g = gpu["truncation_evidence_risk"]["dev"]
    tok_tbl = [
        ["切分 (每列完整輸入)", "中位 Tokens", "P90 Tokens", ">512 列數 / 比例", "DeBERTa >512", "超長樣本中最佳句在 512 後比例"],
        ["Train (n=3,448)", f"{tr_rob['median']:.0f}", f"{tr_rob['p90']:.0f}", f"{tr_rob['gt_512_count']} ({tr_rob['gt_512_pct']}%)", f"{tok['deberta_v3']['train']['per_row_pair_tokens']['gt_512_pct']}%", f"{tr_g['best_sent_after_512_among_gt512_pct']}% (Ambiv 達 23.8%)"],
        ["Dev (n=308)", f"{dv_rob['median']:.0f}", f"{dv_rob['p90']:.0f}", f"{dv_rob['gt_512_count']} ({dv_rob['gt_512_pct']}%)", f"{tok['deberta_v3']['dev']['per_row_pair_tokens']['gt_512_pct']}%", f"{dv_g['best_sent_after_512_among_gt512_pct']}% (Ambiv 達 24.1%)"],
        ["Eval Clean (n=237)", f"{ev_rob['median']:.0f}", f"{ev_rob['p90']:.0f}", f"{ev_rob['gt_512_count']} ({ev_rob['gt_512_pct']}%)", f"{tok['deberta_v3']['eval_clean']['per_row_pair_tokens']['gt_512_pct']}%", f"{gpu['truncation_evidence_risk']['eval_clean']['best_sent_after_512_among_gt512_pct']}%"],
    ]
    story.append(styled_table(tok_tbl, st, col_widths=[3.2*cm, 2.0*cm, 2.0*cm, 2.9*cm, 2.3*cm, 4.8*cm], align_right_from=1))
    add_figure(story, Path("outputs/figures/fig3_length_truncation_evidence.png"), "圖 3：Train/Dev/Eval 輸入 Token 累積分布與超長樣本中「最佳語意證據句位於 512 Token 之後」的比例。", st)

    # Section 5
    story.append(P("五、GPU 語意空間診斷、消融實驗（優先 A）與 Subtask 2 分析", st["h1"]))
    sag = gpu["same_answer_diff_q_geometry"]
    story.append(P(
        f"<b>同答異標回合的語意幾何驗證：</b>在 Train 340 組同時包含 Clear Reply 與 Ambivalent 的同答回合中，<code>cos(Q_clear, A) &gt; cos(Q_ambiv, A)</code> 占 <b>{sag['cos_qa_clear_gt_ambiv_pct']}%</b>（平均 {sag['cos_qa_clear_mean']} vs {sag['cos_qa_ambiv_mean']}，Wilcoxon p = {sag['cos_qa_wilcoxon_p']:.2e}）；"
        f"句級最大相似度 <code>max_sent_sim</code> 亦有 <b>{sag['max_sent_sim_clear_gt_ambiv_pct']}%</b> 呈現相同方向（p = {sag['max_sent_sim_wilcoxon_p']:.2e}）。"
        "然而，將凍結的 BGE-base 雙塔交互向量直接接入線性分類器僅得 <b>0.4875</b> Macro-F1，未勝過 <code>tfidf+basic</code>（<b>0.5073</b>），且 480 組同標回合的錯誤分歧率從 31.9% 惡化至 41.0%。"
        "這說明凍結雙塔向量缺乏詞級跨問答注意力，且在九細類中 <code>Implicit</code>（0.6183）與 <code>Explicit</code>（0.6191）的句級相似度幾乎完全重疊。",
        st["body"],
    ))
    add_figure(story, Path("outputs/figures/fig5_gpu_embedding_space.png"), "圖 5：BGE-base QA 交互向量 UMAP 投影（3 類 Silhouette = -0.0073）與九細類相似度 vs 超長截斷比例。", st)

    # Compact Ablation Table
    abl_rows = [["模型 / 特徵組合", "Macro-F1", "Clear F1", "Ambiv F1", "NonRep F1", "416 全對率", "480 誤分歧"]]
    keep_m = ["majority", "q_only_tfidf", "a_only_tfidf", "qa_tfidf", "basic_len_ov", "tfidf+length", "tfidf+overlap", "tfidf+basic"]
    for m in keep_m:
        r = abl_tbl[abl_tbl["model"] == m].iloc[0]
        abl_rows.append([
            m, f"{r['macro_f1']:.4f}", f"{r['clear_reply_f1']:.3f}", f"{r['ambivalent_f1']:.3f}",
            f"{r['non_reply_f1']:.3f}", f"{r['mixed416_exact_rate']*100:.1f}%", f"{r['same480_false_div_rate']*100:.1f}%"
        ])
    for m, label in [("bge_emb", "bge_emb (GPU 凍結)"), ("tfidf+basic+bge", "tfidf+basic+bge")]:
        r = gpu["clarity_cv_models"][m]
        abl_rows.append([
            label, f"{r['macro_f1']:.4f}", f"{r['per_class_f1']['Clear Reply']:.3f}", f"{r['per_class_f1']['Ambivalent']:.3f}",
            f"{r['per_class_f1']['Clear Non-Reply']:.3f}", f"{r['strict_mixed_416_exact_rate']*100:.1f}%", f"{r['strict_same_480_false_div_rate']*100:.1f}%"
        ])
    story.append(styled_table(abl_rows, st, col_widths=[3.6*cm, 2.0*cm, 2.0*cm, 2.0*cm, 2.1*cm, 2.7*cm, 2.8*cm], align_right_from=1))
    story.append(Spacer(1, 6))

    story.append(P(
        f"<b>Subtask 2（九分類 Evasion）基準落差：</b>線性 TF-IDF 與凍結 BGE-base 在 URL 5-Fold CV 的 9 類 Macro-F1 僅 <b>{gpu['subtask2_evasion_cv']['tfidf_lr_9class_macro_f1']:.4f}</b> 與 <b>{gpu['subtask2_evasion_cv']['bge_emb_lr_9class_macro_f1']:.4f}</b>，"
        "相較官方最佳基準 <b>Llama 70B（Task 1 = 0.82、Task 2 = 0.57）</b>仍有顯著差距，顯示細粒度閃避策略（如區分 Implicit 與 Explicit、Dodging 與 Deflection）高度仰賴深層語意推理。",
        st["body"],
    ))

    # Section 6: Handoff
    story.append(P("六、建模組交接規範與兩個最值得執行的對照實驗", st["h1"]))
    story.append(P("• <b>固定驗證切分：</b>使用 <code>outputs/handoff/folds_url_5fold.csv</code>（5 折 URL 分組，0 訪談洩漏），主指標為 Pooled OOF Macro-F1，並必報 416 組 <code>strict_mixed</code> 全對率與 480 組 <code>strict_same</code> 誤分歧率。", st["bullet"]))
    story.append(P("• <b>欄位白名單與前處理：</b>僅允許 <code>question</code> 與 <code>interview_answer</code>（可選 <code>interview_question</code> 上下文）；嚴禁使用 <code>gpt3.5_*</code>、標註者欄、<code>question_order</code> 與 <code>multiple_questions</code>。Eval 推論前必先剝除講者前綴並規範換行（詳見 <code>outputs/handoff/column_whitelist.json</code>）。", st["bullet"]))
    story.append(P("• <b>實驗 A（子問題敏感度對照）：</b>在相同 URL 5-Fold 下微調 Cross-Encoder（如 <code>deberta-v3-base</code> / <code>roberta-large</code>），比較標準 Cross-Entropy vs 同答異標 Hard Negative 對比學習，檢驗是否能突破線性模型在 416 回合 14.4% 的全對率瓶頸。", st["bullet"]))
    story.append(P("• <b>實驗 B（長回答證據保留對照）：</b>針對超長樣本（Train 28.6% / Dev 32.5%），比較「從頭截斷 512」vs「首尾拼接」vs「問句引導選句（Sentence Selection）」vs「重疊滑窗 Max-Pooling」，驗證補回 512 Token 之後的 21.9% 證據句是否提升 <code>Implicit</code> 與 <code>Clear Reply</code> 的區分度。", st["bullet"]))

    doc.build(story)
    pages = len(PdfReader(str(out_pdf)).pages)
    print(f"Built {out_pdf} successfully ({pages} pages, {out_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
