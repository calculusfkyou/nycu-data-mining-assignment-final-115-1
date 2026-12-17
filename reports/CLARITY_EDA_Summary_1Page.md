# CLARITY 期末專題｜EDA 重點一頁摘要（第二輪更新｜NYCU Data Mining 第四組）

> **核心研究問題**：模型判斷政治人物是否閃避問題，究竟是靠「回答長短 / 固定措辭」，還是真的理解「這段回答有沒有回應記者指定的子問題」？

---

## 1. 核心圖表與一句話結論

| 圖表 | 資料切分、單位與分母 | 一句話發現 | 影響後續哪個實驗 |
|---|---|---|---|
| **圖 1｜類別不平衡**<br>`outputs/figures/fig1_class_imbalance.png` | Train (`n=3,448` 列)、Dev (`n=308` 列) | 全猜 `Ambivalent` 在 Train 有 **59.2%** Acc（Macro-F1 **0.248**），九分類長尾達 **13.3×** | 必採 **Macro-F1** 與 `class_weight="balanced"` |
| **圖 2｜同答不同問**<br>`outputs/figures/fig2_same_answer_diff_question.png` | Train (`n=2,062` 回合)；無重複多題 `896` 回合中 **416** 異標 | `Answer-only` 在 416 組全對率 **0%**（0/416），`tfidf+basic` 僅 **14.4%**（60/416） | **優先實驗 A**：Cross-Encoder 子問題配對訓練 |
| **圖 3｜截斷與證據**<br>`outputs/figures/fig3_length_truncation_evidence.png` | 每列 `[CLS] Q [SEP] A [SEP]`（Train `3,448` / Dev `308` / Eval Clean `237`） | Eval 清洗後中位 **57 詞**；Train `28.6%`（985 列）超 512 tokens，其中 **218 列（22.1%）** 候選證據句在 `only_second` 下被完全截斷 | **優先實驗 B**：選句 / 滑窗 Max-Pooling |
| **圖 7｜Dev 跨隊重評與 Stage 2**<br>`outputs/figures/fig7_dev_benchmark_and_stage2.png` | Dev (`n=308` 列、56 URL；`37` 異標回合、`49` 同標回合) | `CSE-UOI S1→S2` Macro-F1 `0.7941 → 0.8100`（33 筆全改為 Ambivalent，同標誤分歧 `13/49 → 7/49`），但異標全對反降 `19/37 → 18/37` | 證實 LLM 降噪後處理不等於理解子問題 |

---

## 2. 給組員講的第一個例子（Train index 779 vs 780）與 Dev 對照

- **Train 779 vs 780**：拜登對兩題給出同一段回答（「我沒有跟他通話，也沒打算通話」）。問「近期打算通話嗎？」為 **Clear Reply**，問「上次通話是什麼時候？」為 **Ambivalent (Dodging)**。
- **Dev 119 vs 299（Stage 2 救回）**：記者問小布希「是否直接與兩國總理通話？若無，為何？」。Stage 1 兩題都猜 Clear Reply；Stage 2 將 119 修正為 Ambivalent，救回該回合。
- **Dev 77 vs 171（Stage 2 失去）**：記者問「現在是否該稱伊拉克處於內戰？若否，門檻為何？」。Stage 1 兩題皆對；Stage 2 將 171 誤改為 Ambivalent，使整回合從全對變失分。

---

## 3. 第二輪實證摘要（CPU + RTX 3090 GPU + 公開預測重評）

1. **P0 修正與驗證防漏**：Eval 講者前綴規則補齊 `PRESIDENT:` 與非 ASCII 姓氏後命中 **237/237 (100%)**；`Random Stratified` 會造成 **59.41%** 驗證列共享同回合（`0.5381` vs URL 分組 `0.4840`）。
2. **Dev 308 統一重評（完整 Train 擬合 vs 四份公開預測）**：`Local TF-IDF+basic` = `0.4849`（8/37 全對）、`CLaC Encoder` = `0.7051`（7/37）、`CLaC Prompt` = `0.7815`（14/37）、`CSE-UOI Stage 1` = `0.7941`（19/37）、`CSE-UOI Stage 2` = `0.8100`（18/37）。
3. **CSE-UOI Stage 2 機制（`code/dcg_stage2.py`）**：共有 100 筆觸發 `_DCG`（依 Gemini 輸出字數與 Grok 共識加權），33 筆改判**全數轉為 Ambivalent**（對 20 錯 13，淨 +7）；5,000 次 URL Bootstrap 顯示 Macro-F1 差值 `+0.0160`（95% CI `[-0.0088, +0.0450]`），同標誤分歧 `-12.2 pp`（`[-24.2%, 0.0%]`）。
4. **TeleAI 9→3 線性對照（Train URL 5-Fold）**：線性模型先預測 9 類再加總機率轉 3 類（`0.4127` / `0.4144`）顯著輸給直接 3 分類（`0.5073`），顯示階層映射需強表徵模型（官方 `Llama 70B` Task 1/2 = `0.82/0.57`、`TeleAI` Eval = `0.89/0.68`）。

---

## 4. 交給建模組的現成資產

- **固定 5-Fold（0 訪談洩漏）**：`outputs/handoff/folds_url_5fold.csv`
- **欄位白名單與最新 Regex**：`outputs/handoff/column_whitelist.json`
- **完整報告**：`reports/CLARITY_EDA_Report.pdf` & `reports/CLARITY_EDA_Report.md`
