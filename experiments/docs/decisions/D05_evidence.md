# D05 證據包：自訓 encoder 加上自訂特徵（Feature-augmented fine-tuning）

本檔只列證據和限制，不含主 agent 的結論。
- 前情：`D04_evidence.md`、`D04_method_direction.md`
- 先導結果：`docs/plans/P5_construct_tool.md` 第 4 節

## 1. 使用者的要求
- **12-19**
  - 「自訂特徵的部分是作業規定」。
  - 想在「可以建立或下載自己的模型進行微調」的前提下，換取更好的結果。
  - 同意試做下面的候選方法，並要求先用對抗式思考驗證。
  - 不可以污染公用模型：要微調的模型必須先**複製**到專案資料夾。
- **12-18（仍然有效）**
  - 不要把特徵疊在強 baseline 上。
  - 貼合作業評分：特徵設計、Set A/B/C ablation、特徵重要度、顯著性、錯誤分析。

## 2. 候選方法（使用者同意試做；細節還沒決定）
- **骨幹**：從 deberta-v3-large 的原始預訓練權重開始微調。不使用 SG-UniBuc 的 checkpoint，也不使用 SG 的輸出。
- **特徵**：把自訂特徵向量接在 encoder 的 pooled 表示後面，再接分類頭，一起訓練。
- **可用的自訂特徵**：
  - regex/TF-IDF 特徵（D02 的 G1/G2）；
  - LLM 問卷概念分數（D03/D04）；
  - 位置和回合結構特徵；
  - reranker ev_max。
- **ablation 構想**：在同一個微調模型上比較三種輸入：只有文字、文字 + 挑選後的特徵、文字 + 自訂特徵。
- **重要度**：permutation importance。
- **挑戰 SG**：事先登記的非劣性或超越檢定，δ = 0.02，用全量 OOF 和 URL 分群 bootstrap。

## 3. 已知數字（Task 1 macro-F1，train OOF 都是 URL 5-fold）

| 系統 | OOF | Dev |
|------|-----|-----|
| SG-UniBuc：roberta-large、滑窗 512/256、chunk max-pool、clarity + evasion 雙頭，seed 42 單次 | 0.6645 | 0.6955 |
| roberta-base CE，截斷到 512 | 0.535 | 0.564 |
| D02：TF-IDF + regex + LR | 0.544 | — |
| Set A：TF-IDF + 長度 + LR | 0.487 | 0.462 |

**SG 的子集分數**
- 單題回合（1122 列）：0.724
- 多子問題回合（2326 列）：0.628
- 兩題回合：0.653
- 三題以上回合：0.591

**位置**
- 多題回合中，gold 的 CR 比例依位置是 0.40 / 0.20 / 0.12 / 0.03；SG 預測的是 0.35 / 0.24 / 0.20 / 0.21。
- 在混合回合的配對上，「前面的子問題比較清楚」規則的正確率是 0.798，SG 約 0.66–0.67。
- 在 hi_later 配對（後面那題比較清楚）上，SG 的正確率是 0.636（165 對、110 個回合）。
- 只用位置特徵 + LR：0.404。G1+G2 是 0.501，加上位置變成 0.524。
- SG 的 logit 重新校準後是 0.635，再加位置變成 0.641（多題回合上 +0.018）。
- 這個位置偏差是否也存在於 Dev 和 Eval，還沒有檢查。

**概念特徵**
- 先導試跑 300 列上，R/C/N 16 題的 LR，URL 重切 40 次的平均：Qwen 0.519、Llama 0.514；in-sample 上限 0.598。
- 16 題實際上只有 4–5 個獨立維度，沒有任何一題是 Amb 方向。
- 和 SG 的錯誤相關 phi 是 0.22–0.25。
- 全量概念推論還沒有跑：Qwen2.5-7B 約 0.8 GPU 小時，Llama-3.1-8B 約 0.7 GPU 小時。

**長度**
- roberta tokenizer 下，(問題, 回答) 的長度中位數是 281，P90 是 864；28.6% 超過 512 token。

## 4. 資源與限制
- **時間**：今天 12-19，實驗要在 12-24 前完成，報告 12-28 截止。
- **GPU**：1 張 A6000（48GB），和他人共用，開跑前要確認沒人在用。SG 的 roberta-large 跑一輪 5-fold 約 4.5 GPU 小時（實測）。deberta-v3-large 還沒有實測。
- **模型**：已經複製到 `model/pretrained/deberta-v3-large/`（權重和 config，sha256 記錄在 SOURCE.md）。
  - 公用快取裡沒有 large 的 tokenizer。v3 的 base 和 large 共用同一個 spm.model（vocab_size 都是 128100），已經複製過來。
  - **但 `.venv` 沒有 sentencepiece、protobuf、tiktoken，也沒有 pip，目前無法載入 tokenizer**。需要使用者同意安裝 sentencepiece，或另外找轉換方式。
  - roberta-large 可以直接用，也有 tokenizer。
- **套件**：已有 torch 2.14、transformers 5.20、accelerate、sklearn；沒有 peft、bitsandbytes、sentencepiece。安裝任何套件都需要使用者同意。
- **評估規則**：
  - 切分固定用 `repo/outputs/handoff/folds_url_5fold.csv`（sha256 8fe78e50…，已記錄在 data/README.md）；
  - 調參只在 train CV 內做；
  - Dev 只評估一次；Eval 留到最後；
  - CLAUDE.md 要求主要結果 3 個 seed（時間可能不夠）。
- **SG 的 Python 實作**：`src/sgunibuc/train_kfold.py`。滑窗 512/256，所有 chunk 的 CLS 做 max-pool，雙頭。
