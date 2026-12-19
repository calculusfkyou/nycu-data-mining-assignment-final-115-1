# D03 證據包：更有深度、但仍貼合作業評分的方法（對抗式討論用）

本檔只列證據和限制，不含主 agent 的結論。
- 前一輪的紀錄：`D02_evidence.md`、`D02_method_direction.md`。
- 基本事實：`D01_evidence.md`。
- 文獻：`docs/references.md`。各篇的閱讀程度和核對狀態都記在那裡，**數字以該檔為準，引用時要註明閱讀程度**。

## 1. 使用者的要求（硬性限制，依時間順序）
1. 12-18：不要「把特徵疊在強 baseline 上」。那樣像是在優化別人的系統，不像我們自己提出的方法。
2. 12-18：方法要以可檢驗的假設為主軸，並貼合作業評分。評分重點是特徵設計、Set A / B / C ablation、特徵重要度、顯著性、錯誤分析。參考模型只當比較和診斷的對象。
3. 12-18：D02 的方法看起來**過於簡單**。D02 是手寫 regex 和 TF-IDF 特徵加上 LR，OOF 0.544。使用者要求參考文獻，找出更好的方法。

## 2. 目前的實驗事實（Task 1 macro-F1；主 agent 已驗證，除非另外註明）
| 方法 | Train OOF（URL 5-fold） | Dev 308 |
|------|------|------|
| 全部猜 Ambivalent | 0.248 | 0.267 |
| Set A：TF-IDF Q/A + 長度 + LR | 0.487 | 0.462 |
| D02 的 Set A + Set C（承諾 + 回應特徵）+ LR | 0.544 | 未評估 |
| RoBERTa-base cross-encoder（EDA） | 0.535 | 0.564 |
| AI@UMS（roberta-base 滑窗，3 seeds；不是 URL fold） | 0.547 | 0.582 |
| **SG-UniBuc（roberta-large、Clarity 和 Evasion 多任務），URL 5-fold** | **0.6645** | **0.6955** |
| CSE-UOI（付費 LLM 投票） | — | 0.810 |

D02 已經驗證過的發現（OOF 上的 URL-cluster bootstrap）：
- 承諾特徵：控制長度和 Q–A 對齊之後，仍有 +0.024 到 +0.037 的增益（CI > 0）。
- 「這一題」的問答交互：做同回合子題互換之後，增益掉了 0.018 到 0.023（CI > 0）。
- 問題類型 × 答案型態相符：沒有比單一對齊分數多出貢獻。
- 子問題辨識：只看「較晚的子題比較清楚」的配對（hi_later），CI 包含 0.5。Train 有位置標註偏差（第 1 個子題標成 CR 的比例是 .44，第 3 個以後是 .10；Dev 沒有這個現象）。
- Dev 上三位標註者全一致的比例：異標回合 58%，同標多子題回合 82%。
- Eval 沒有異標回合。

## 3. 文獻中和方法選擇有關的發現（詳見 `docs/references.md`；閱讀程度多為 agent 摘要）
- **錯誤結構**：各系統的錯誤幾乎都集中在 CR↔Amb 和 CNR↔Amb。CR 和 CNR 直接互相混淆的只有約 3%（T6）。Fleiss κ：CR–Amb 0.65、CNR–Amb 0.71、CR–CNR 0.97（T1）。
- **階層和 evasion 對應**：
  - 先預測 evasion 再對應到 clarity，對 prompting 和小模型有效（T1）。
  - 用 encoder 時看不出差別（W9 KCLarity：0.658 vs 0.661）。
  - overview 認為「階層分解」是最一致的致勝因素（T2）。
- **LLM 和 encoder 的差距**：
  - LLM 系統約 0.80–0.89，encoder 約 0.72–0.81（T2；eval 的評分可能比較寬鬆）。
  - 本地開源 LLM 直接做 zero-shot 分類很差：Qwen3-32B 0.34、Llama-3.3-70B 0.53（W9）。
  - QLoRA 微調 Qwen3-32B 只有 0.565（T5）。
- **CoT 蒸餾**：用 DeepSeek-V3.2 的 CoT 對 8B 到 14B 模型做 SFT，Llama-3.1-8B 從 0.530 提升到 0.718（T7，README，切分不明）。不過老師模型是大型 LLM。
- **信心門控和重新判斷**：前幾名都會找出低信心或不一致的樣本再判斷一次。AsymVerify 在 dev 上從 55.9 提升到 73.0（T6）。
- **LLM 產生可解釋特徵**：TBM（W12）、QA-Emb（W13）、CB-LLM（W14）的做法是讓 LLM 回答一組是非問題或替概念打分，再交給線性分類器。這類方法還沒有人用在 CLARITY 上（推測，依 agent 檢視過的範圍）。
- **間接回答**：Circa（W1）、SwDA-IA（W2，真實對話只有 0.46，合成資料無法遷移）。
- **Encoder 技巧**：只解凍上層 25% 的效果大幅優於全量微調（T4）；不加權的 CE 比較好（W9）；用 LLM 合成資料，對 CNR 幫助最大（W11）。
- **多子問題**：沒有任何系統針對「一段回答對應多個子問題」做專門建模（agent 檢視過的範圍）。

## 4. 資源與限制
- **時間**：今天 12-18。新方法的實驗要在約 12-24 前完成。報告 12-28 截止，12-29 口頭報告。
- **GPU**：一次只能用 1 張 A6000（48GB），而且是共用的。目前 GPU 0 有別人在用（100%），GPU 1 大致空閒。
- **不可以使用付費 API**。本地開源模型可以用；下載超過 1GB 要使用者同意，放在 `model/`。
- **已安裝**：torch、transformers 5.20、accelerate、scikit-learn。
- **未安裝**：vllm、peft、bitsandbytes、sentence-transformers、shap、trl。安裝需要使用者同意。
- **已有模型**：roberta-base、roberta-large。
- **已有預測和 checkpoint**：SG-UniBuc URL 5-fold 的 checkpoint（6.7GB），可以做推論，Task 1 和 Task 2 的機率都有；AI@UMS；CSE-UOI 的逐筆預測。
- **資料**：
  - Train 3448 筆，有 Task 2 的 evasion 標籤，但只有單一標註者。
  - Dev 308 筆，有 3 位標註者的 evasion 標籤。
  - Eval 237 筆，Task 1 標籤來自他隊。
- **評估規則**：
  - 所有方法使用同一份 URL 5-fold 切分，檔案是 `repo/outputs/handoff/folds_url_5fold.csv`。
  - 調參只在 train 的 CV 內進行。
  - Dev 只評估一次，Eval 留到最後。

## 5. 作業評分（`docs/00_requirements.md`）
- 評分項目：EDA 10、Method 13、Setup 10、Results 18（其中特徵 ablation 10）、Analysis 16（特徵效果 8 + 錯誤分析 8）。
- Baseline 要分 trivial、simple、strong 三級。
- 要和最強 baseline 做顯著性檢定。
- 評分重視特徵設計和可驗證性，**不看模型複雜度**。有創意、有特色的題目分數較高。
