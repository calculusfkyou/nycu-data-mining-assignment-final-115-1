# D04 證據包：改進特徵設計與方法，挑戰強 baseline（對抗式討論用）

本檔只列證據和限制，不含主 agent 的結論。

- 前情：`D03_evidence.md`、`D03_method_direction.md`
- 計畫與先導結果：`docs/plans/P5_construct_tool.md`（第 4 節）
- 文獻：`docs/references.md`

## 1. 使用者要求（依時間順序）

1. 12-18：不要把特徵疊在強 baseline 上，那樣像在優化別人的系統。
2. 12-18：以可檢驗的假設為主軸，貼合作業評分。評分項目是特徵設計、Set A/B/C ablation、特徵重要度、顯著性、錯誤分析。
3. 12-18：D02 的方法（手寫特徵 + LR）過於簡單。
4. 12-19：同意試做 D03「構念 × 測量工具」。看過先導試跑後，使用者認為**目前的特徵設計得不好**，要求重新做對抗式思考，**修改特徵設計和方法，去挑戰強 baseline**。

第 1 點和第 4 點之間可能有張力。提案必須說明自己和「疊在強 baseline 上」差在哪裡。

## 2. 強 baseline 和已有的結果（Task 1 macro-F1）

| 方法 | Train OOF（URL 5-fold） | Dev 308 |
|------|------|------|
| SG-UniBuc（roberta-large、滑窗 max-pool、Clarity+Evasion 多任務） | **0.6645** | **0.6955** |
| AI@UMS（roberta-base 滑窗） | 0.547（不是 URL fold） | 0.582 |
| RoBERTa-base CE（截斷到 512） | 0.535 | 0.564 |
| D02 手寫特徵（Set A + regex C）+ LR | 0.544 | 未評估 |
| Set A：TF-IDF + 長度 + LR | 0.487 | 0.462 |
| CSE-UOI（付費 LLM） | — | 0.810 |

## 3. D03 先導試跑（12-19；主 agent 執行並驗證；train 300 列，5 個 fold 各 60 列）

- 方法：讓 LLM 回答是非題，特徵值 = logit(Yes) − logit(No)。zero-shot。回答最多 1536 token。
- 原始輸出：`runs/20261219_p5_pilot_{qwen25_7b,llama31_8b}/concepts.parquet`，欄位見 `configs/p5_concepts.yaml`。
- 逐題檢查結果：同一個目錄下的 `concept_checks.csv`。

### 3.1 在 300 列上的分類結果

LR 用 class_weight=balanced，fold 用原本的 URL fold，所以每折大約只有 240 列訓練資料。

| 特徵 | Qwen2.5-7B | Llama-3.1-8B |
|------|-----------|--------------|
| R/C/N 概念（16 題） | 0.561 | 0.507 |
| R/C/N 去掉被標記為「改寫標籤」的題（14 題） | 0.557 | 0.499 |
| X 無關題（8 題） | 0.250 | 0.279 |
| T taxonomy 題（9 題） | 0.545 | 0.465 |
| direct-9（9 個 logit） | 0.477 | 0.480 |
| D02 regex G1 | 0.400 | 0.400 |
| R/C/N + G1 | 0.504 | 0.487 |
| hidden-state mean-pool，LR C=0.01 | 0.348 | 0.357 |
| **SG-UniBuc OOF，同一批 300 列**（訓練量約 2700 列） | **0.665** | 0.665 |

### 3.2 逐題鑑別力

指標是目標類別的 AUC（CR 對其他，或 CNR 對其他），CI 用 URL 分群 bootstrap。

- **Qwen 的高分題**：N1 0.80、N4 0.80、N2 0.78、R1 0.76、R2 0.75、R6 0.74。
- **Qwen 的低分題**：C6 0.44，方向反了；C4 0.58。
- **Llama**：題目和 Qwen 類似，但 logit 的分布比較窄，標準差約 1.3–3.8，Qwen 約 5–13。
- **被標記為改寫標籤的題**（單一 evasion 類別 AUC ≥ 0.85）：Qwen 是 N2；Llama 是 C1、N1。
- **換掉回答的控制組**：R1 的 AUC 從 0.76 掉到 0.49，兩個模型都一樣。
- **截斷**：1.3% 的列被截斷。
- **速度**：0.5–0.7 秒一列，全量 3993 列約 0.7 GPU 小時。

## 4. 錯誤結構（文獻和我們自己的資料）

- 各系統的錯誤主要在 Amb 和 CR、Amb 和 CNR 的邊界；CR 直接錯成 CNR 的只有約 3%（T6）。Fleiss κ：CR–Amb 0.65、CNR–Amb 0.71（T1）。
- Dev 上三位標註者全一致的比例：異標回合 58%、同標回合 82%。
- Train 有位置標註偏差，用 hi_later 配對檢驗，子問題辨識不成立。

## 5. 資源與限制

- **時間**：今天是 12-19，實驗要在 12-24 前完成，報告 12-28 截止。
- **GPU**：1 張 A6000（48GB），和他人共用，開跑前要確認沒人在用。
- **模型**：
  - 公用快取 `/mnt/NAS2/public/hub` 可以唯讀使用，可用的模型有 Qwen2.5-7B-Instruct、Llama-3.1-8B-Instruct、gemma-3-12b-it、phi-4、deberta-v3-base/large、roberta-large、bge-reranker-v2-m3、Qwen3-Embedding；
  - Qwen3-8B 在快取裡是壞的；
  - 32B 以上的模型放不進 GPU。
- **套件**：已有 torch、transformers 5.20、accelerate、sklearn；**沒有** peft、bitsandbytes、vllm、trl、shap，要安裝需要使用者同意。
- **checkpoint**：SG-UniBuc 的 URL 5-fold checkpoint 可以拿來推論，也可以接著繼續訓練；roberta-large 跑一輪 5-fold 約 4.5 小時。
- **資料**：
  - Train 3448 列，有單一標註者的 evasion 標籤；
  - Dev 308 列，3 位標註者；
  - Eval 留到最後才用。
- **評估規則**：
  - 一律用 URL 5-fold（`repo/outputs/handoff/folds_url_5fold.csv`）；
  - 調參只在 train CV 內做；
  - Dev 只評估一次；
  - 和最強 baseline 比較時要做顯著性檢定。
