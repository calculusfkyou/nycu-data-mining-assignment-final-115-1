# 00 需求整理（P0）

來源：`refs/slides/requirements.txt`（作業投影片匯出）、`refs/task_page/index.html`（CLARITY 比賽頁）、`third_party/CSE-UOI/`（參考程式碼）。

## 1. 作業需求重點

| 項目 | 內容 |
|------|------|
| 截止 | **2026-12-28 23:59**（E3，不收遲交）；**12-29 課堂報告 8 分鐘** |
| 成績 | 報告 70% + 口頭報告 30% + LLM TA Judge bonus 最多 6% |
| 報告 | ACL 格式，≤ 6 頁（不含參考文獻），首頁要有 GitHub 連結（**沒有連結報告 0 分**） |
| 檔名 | `FinalProject_<TeamID>.zip`、`_report.pdf`、`_presentation.pptx/.pdf`（檔名錯扣 5 分） |
| 固定要求 | 和 baseline 比較；目標可量測；真實資料且來源有記錄；所有方法使用相同切分和指標 |

報告各節配分（滿分 100）：Abstract+Intro 7、Related Work 6、Task & Data 12、**EDA 10**、Method 13、Setup 10、**Results 18**（主結果 8 + **特徵 ablation 10**）、**Analysis 16**（特徵效果 8 + 錯誤分析 8）、Conclusion 5、分工 3。

**和本專題相關的評分特性：**
- 評分偏重**特徵設計和可驗證性**，不看模型多複雜：EDA 要有假設 H1/H2、要做 Set A（raw）/ B（top-k 相關）/ C（我們的特徵）的 ablation，還要有 permutation importance 或 SHAP 加 bootstrap CI。
- Baseline 要分三種強度：trivial（多數類別）、simple（單一特徵或規則）、strong（成熟的方法）。
- 至少 2 個指標，且要定義「決策門檻」。
- 調參只能用 CV 或 validation，test 只評估一次；和最強 baseline 的差距要做顯著性檢定。

## 2. 比賽任務（SemEval-2026 Task 6 CLARITY）

- 輸入：政治人物訪談的（問題, 回答）配對。
- Task 1：clarity 三分類，類別為 Clear Reply / Ambivalent / Clear Non-Reply。
- Task 2：evasion 九分類，Task 1 的類別由 Task 2 的類別決定（Explicit → Clear Reply；Dodging、Implicit、General、Deflection、Partial → Ambivalent；Declining、Claims ignorance、Clarification → Clear Non-Reply）。
- 指標：macro-F1。Task 2 在 test set 有 3 位標註者，預測命中任一位就算對。
- Leaderboard Task 1：第 1 名 TeleAI 0.89，第 3 名 **CSE-UOI 0.85**。Task 2：TeleAI 0.68，CSE-UOI 0.58。

## 3. 資料（已下載到 `data/raw/`，共約 4MB）

| Split | 筆數 | Clarity 分佈 | 備註 |
|-------|------|--------------|------|
| HF train | 3448 | Ambivalent 2040 / Clear Reply 1052 / Non-Reply 356 | 只有 2061 個不同的 interview_question，**同一段回答會被拆成多個子問題** |
| HF test | 308 | 206 / 79 / 23 | 有 3 位標註者的 evasion 標籤，`evasion_label` 欄位是空的 |
| 比賽 eval（UOI repo） | 237 | 117 / 85 / 35（`task1_eval_labels.txt`） | CSV 本身沒有標籤，標籤來自 UOI 另外提供的 txt |

**注意：** 同一個 interview_question 對應多列，切 CV 時要用 GroupKFold，以 interview 或回答為群組，否則會資料洩漏。

## 4. 參考系統：CSE-UOI（只有 repo，**不是**主要重現論文；主要論文是 AI@UMS，見 `01_paper_notes.md`）

- Stage 1：Grok（`grok-4-1-fast-reasoning`）做 k=5 次 self-consistency，加上 Gemini（`gemini-3-flash-preview`）。兩者同意就直接採用；不同意時加權投票（Grok 每票 1 票共 5 票，Gemini 4 票）。兩者都是**付費 API**。
- Stage 2，DCG（Deliberative Complexity Gating），不需要呼叫 API：當 Gemini 的平均回應長度大於第 25 百分位（θ1，用 eval 集本身的回應長度算，不用標籤），且 Grok 的 5 次答案不一致時，把 Gemini 那一票強制改成 Ambivalent，再重新投票。
- Repo 有附上 Stage 1 對 eval 和 test 每一筆的詳細輸出（JSON），所以 **Stage 2 可以在不付 API 費用的情況下重現**。

## 5. 已驗證的事實（用 repo 附的預測檔自己算的）

| 預測 | 對 eval 標籤（237）macro-F1 | 對 HF test（308）macro-F1 |
|------|------|------|
| Stage 1 | 0.8122 | 0.7941 |
| Stage 2（DCG） | **0.8505** | 0.8100 |

- Stage 2 在 eval 上的 0.8505 和 leaderboard 的 0.85 吻合，所以 `task1_eval_labels.txt` **很可能**就是官方 eval 的標籤，至少用它算得出官方分數。不過它是由參賽隊伍提供，不是主辦單位，所以只當作參考。
- DCG 的超參數（25th percentile、Grok 一致性門檻 1.0）可能是看過 eval 結果之後才選的，論文 PDF 讀到後要確認。如果是這樣，0.85 可能高估。

## 6. 待確認 / 風險

1. ~~論文 PDF 下載不到~~：已由使用者提供。**`2026.semeval-1.437` 是 AI@UMS，不是 CSE-UOI**。
2. **完整重現 Stage 1 需要 xAI 和 Gemini 的 API key，也要花錢**。3448+308+237 筆 × (5+k) 次呼叫，而且使用推理模型。
3. **作業評分以特徵為核心**，純 LLM prompting 的方法很難寫出 EDA、特徵 ablation 和特徵重要度這幾節（合計約 36 分）。
4. 時間：今天 12-14，距離截止 14 天。
