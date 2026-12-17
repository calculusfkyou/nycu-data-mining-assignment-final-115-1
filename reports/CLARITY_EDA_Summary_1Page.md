# CLARITY 期末專題｜EDA 重點一頁摘要（NYCU Data Mining 第四組）

> **核心研究問題**：模型判斷政治人物是否閃避問題，究竟是靠「回答長短 / 固定措辭」，還是真的理解「這段回答有沒有回應記者指定的子問題」？

---

## 1. 三張簡報核心圖與一句話結論

| 圖表 | 資料切分、單位與分母 | 一句話發現 | 影響後續哪個實驗 |
|---|---|---|---|
| **圖 1｜類別不平衡**<br>`outputs/figures/fig1_class_imbalance.png` | Train (`n=3,448` 列)、Dev (`n=308` 列)；Eval (`237` 列) 無公開標籤 | 全猜 `Ambivalent` 在 Train 就有 **59.2%** Acc（Dev **66.9%**），但 Macro-F1 僅 **0.248 / 0.267**；九分類長尾達 **13.3 倍** | 必須以 **Macro-F1** 為主指標並設 `class_weight="balanced"` |
| **圖 2｜同答不同問**<br>`outputs/figures/fig2_same_answer_diff_question.png` | Train (`n=2,062` 回合)；嚴格無重複多題 `896` 回合中 **416 回合** 標籤不同（`1,049` 列） | 同一段回答配不同子題可同時是明確回答與閃避；`Answer-only` 在 416 組全對率 **0%**，最佳線性模型僅 **14.4%** | **優先 A**：固定 URL 5-Fold CV 比較子問題敏感度與 Hard Negative |
| **圖 3｜長度與截斷**<br>`outputs/figures/fig3_length_truncation_evidence.png` | 每列 `[CLS] Q [SEP] A [SEP]`（Train `3,448` / Dev `308` / Eval Clean `237`） | Eval 回答中位數僅 **57 詞**（Train `213`、Dev `297`），且 Train 超長樣本（`28.6%` >512 tokens）中有 **21.9%** 最佳句證據在 512 token 之後 | **優先 B**：比較從頭截斷 vs 選句 / 滑窗 Max-Pooling |

---

## 2. 給組員講的第一個例子（Train index 779 vs 780）

記者在同一輪針對美中關係提了兩個子問題，拜登給出**完全相同的一段回答**（大意：「我沒有跟他通話，也沒有打算跟他通話。」）：

| Train Index | 記者指定的子問題（意譯） | 人工標籤 (Clarity / Evasion) | 判斷關鍵 |
|---|---|---|---|
| **779** | 近期有打算跟他通話嗎？ | **Clear Reply** (`Explicit`) | 明確表達沒有通話計畫 |
| **780** | 上次和習近平通話是什麼時候？ | **Ambivalent** (`Dodging`) | 主題相關，但完全沒有交代上次通話時間 |

> **實測現象**：僅用 `TF-IDF` 的線性模型兩題都猜 `Clear Reply`；加入長度與詞彙重疊特徵後才兩題都答對。在全部 **416 組「同答異標」回合**中，`Answer-only TF-IDF` 雖有整體 `0.500` Macro-F1，但整回合全對率為 **0/416 (0%)**。

---

## 3. 本地深層驗證亮點（CPU + RTX 3090 GPU）

1. **資料版本 100% 交叉驗證**：Hugging Face `ailsntua/QEvasion`（Train `3,448` / Dev `308`）與 GitHub CSV 逐列、多集合及標籤 **100% 一致**；先前 `reproduce/` 腳本在本地重跑與 `reference/` 誤差為 **0.0**。
2. **切分洩漏實測（3 Seeds 平均）**：`Random Stratified` 造成 **59.4%** 驗證列與訓練集共享同一回合，虛高 Macro-F1（`0.538` vs URL 分組 `0.484`），卻掩蓋異標回合弱點（`31.0%` vs `49.6%`）。
3. **RTX 3090 GPU 語意與截斷驗證（`BAAI/bge-base-en-v1.5`）**：
   - 在 340 組同時含 Clear Reply 與 Ambivalent 的同答回合中，`cos(Q_clear, A) > cos(Q_ambiv, A)` 占 **64.7%**（Wilcoxon $p = 7.7 \times 10^{-11}$），證實語意對齊具有顯著方向性訊號。
   - **重要反面發現**：直接用凍結雙塔向量 `BGE-base + LR`（Macro-F1 = **0.487**）並未贏過 `TF-IDF + Basic`（**0.507**），且 3 類 Silhouette 僅 `-0.0073`、`Implicit` 與 `Explicit` 句級相似度幾乎重疊（`0.618` vs `0.619`）。**結論**：必須微調 Cross-Encoder（RoBERTa / DeBERTa-v3）捕捉詞級跨問答交互，並處理 512-token 截斷。
4. **Eval 格式偏移與前處理警示**：Eval 有 **96.2%** 回答帶講者前綴（`THE PRESIDENT.` / `The President.` 等）、**97.9%** 含換行、`question_order` 語意與 Train/Dev 完全不同（Train/Dev `1..73` vs Eval `0..2`）。官方紙本參考基準 Llama 70B 在 Task 1 / Task 2 Macro-F1 分別為 **0.82 / 0.57**。

---

## 4. 交給建模組的現成資產與可直接貼群組的摘要

- **固定 5-Fold（0 訪談洩漏）**：`outputs/handoff/folds_url_5fold.csv`
- **欄位白名單與前處理規範**：`outputs/handoff/column_whitelist.json`
- **完整報告與圖表**：`reports/CLARITY_EDA_Report.pdf`、`outputs/figures/fig1~fig6.png`

> **可直接傳給組員的群組訊息**：
> 哈囉大家，我把 CLARITY 的本地完整 EDA（含 CPU 消融與 RTX 3090 GPU 語意/截斷分析）跑完並推上 `EDA` branch 了！我們整理了 3,993 筆資料的核心發現：(1) 絕對不能 Random Split（會洩漏 59.4% 同回合資料且虛高 5.4 個百分點），請直接用我建好的 `outputs/handoff/folds_url_5fold.csv`；(2) 全集有 416 組「同一段回答對不同子題有不同標籤」（如 Train 779/780），`Answer-only` 全對率是 0%；(3) Train 有 28.6% 超過 RoBERTa 512 tokens，其中 21.9% 的最佳匹配句在 512 token 之後；(4) 凍結的 BGE 雙塔向量 + LR（0.487）贏不了 TF-IDF+Basic（0.507），證實需要微調 Cross-Encoder（如 DeBERTa-v3 / RoBERTa）搭配選句或滑窗來追官方 Llama 70B（0.82）。一頁摘要跟 PDF 報告都在 `reports/`，欄位白名單在 `outputs/handoff/column_whitelist.json`，大家可以直接接續建模！
