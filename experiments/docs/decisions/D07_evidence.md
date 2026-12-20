# D07 證據包：提出一個真正的新方法來超過 SG（對抗式討論用，包含網路文獻搜尋）

本檔只列證據和限制，不含主 agent 的結論。
前情：`D04_*`、`D05_*`、`D06_*`（`D06_method_contribution.md` 是上一輪的裁決，使用者還沒接受）。

## 1. 使用者的要求（12-20，原話摘要）
- 再開一輪對抗式討論，**這次要上網搜尋相關參考資料**，看看能不能**超過 SG**。
- 「目前的實驗結果沒有提出一個實際的新方法，只是使用舊方法換模型。」
- 「也可以從自訂特徵去做處理，因為目前的自訂特徵分數反而比較低了。」
- 先前的要求仍然有效：
  - 自訂特徵是作業規定；
  - 貼合作業評分（特徵設計、Set A/B/C ablation、特徵重要度、顯著性、錯誤分析）；
  - 12-18 說過「不要只是把特徵疊在強 baseline 上」；
  - 不使用付費 API；
  - 每個實驗只能用一張 GPU。

## 2. 任務與資料
- SemEval-2026 Task 6 CLARITY 的 Task 1：三分類（Clear Reply / Ambivalent / Clear Non-Reply），評分指標 macro-F1。
- Train 有 3448 列，每列 1 位標註者，另有 9 類 evasion 子標籤（可以當輔助標籤）。
- Dev 有 308 列，3 位標註者。Eval 有 237 列。
- 每列的輸入：記者整段提問 `interview_question`、標註者拆出的子問題 `question`、政治人物的回答 `interview_answer`。多個子問題可能共用同一個回答：67.5% 的列屬於多子問題回合。
- train 的 clarity 分布大約是 Amb 60%、CR 30%、CNR 10%。（主 agent 的大約數字，詳見 `data/README.md`）

## 3. 已驗證的結果（Task 1 macro-F1，train URL 5-fold OOF；Dev 和 Eval 都還沒評估）

| 系統 | OOF | 說明 |
|------|-----|------|
| SG-UniBuc：roberta-large，滑窗 512/256，chunk max-pool，clarity + evasion 雙頭 | **0.6645** | 要超過的對象 |
| D0：deberta-v3-large，配方和 SG 相同 | 0.6738 | D0 − SG = +0.009，CI [−0.018, +0.036]，屬於換骨幹的效果 |
| D0 + 自訂特徵，S2 stacking 的 Set C | 0.6585 | 比 D0 低 |
| D0 + 概念特徵的 log 混合 | 0.6771 | 和「D0 + SG 機率平均」0.6771 一樣；換成 placebo 也差不多，CI 含 0 |
| 只用 LLM 概念特徵 R/C/N 16 題（Llama-3.1-8B 回答是非題取 logit）+ LR | 0.586 | |
| 只用 regex 特徵（42 維）+ LR | 0.498 | 概念 − regex = +0.088，CI [+0.065, +0.110] |
| 只用 X 無關題（placebo） | 0.363 | |
| Llama 最後一層 hidden mean-pool，PCA256 + LR | 0.4675 | 可能欠擬合 |
| direct-3 zero-shot | 0.381 | |
| CSE-UOI（付費 LLM，只當參考） | Dev 0.810 | 不可使用 |

**錯誤結構**
- 各類別 F1：

  | 系統 | CR | Amb | CNR |
  |------|-----|-----|-----|
  | D0 | .642 | .777 | .602 |
  | SG | .618 | .764 | .612 |

- D0 的錯誤主要是 CR 和 Amb 互混（355 + 348 列）。
- D0 和 SG 同時錯、而且錯成同一類的列佔 18.2%。

**長答案**（DeBERTa 切出來超過 512 token 的列，共 29.3%）
- F1：D0 短列 .696、長列 .470；SG 短列 .691、長列 .481。
- CR-AUC：D0 .804 → .705；Llama 看得到全文，但也是 .804 → .689。
- SG 兩次 run 輸入格式相同，長短列的差中差是 −0.081，可見雜訊很大。
- SG 滑窗的實作：第 2 個以後的 chunk 沒有問題文字，而且取的第 0 個 token 不是 [CLS]（`src/sgunibuc/train_kfold.py` 第 159–262 行）。

**回合結構**
- 單題回合 F1：SG .724、D0 .717；多題回合：SG .628、D0 .645。
- train 有位置偏差：同一回合中，第 1/2/3/4 個子問題的 CR 比例是 .44 / .20 / .12 / .03。
- 位置校正和回合相對特徵都沒有增益。
- 4 題以上的回合在 train 佔 13.7%，在 Dev 只佔 4.2%。

**雜訊**
- 兩次 SG run 的預測翻轉率 24.5%。
- 配對 MDE 約 0.03–0.04。
- 選 epoch 的協定本身就造成 0.01–0.02 的差距：D0 用 val 挑 epoch 是 0.6738，固定 E=8 是 0.6626，epoch 4–8 平均是 0.6675。

**特徵重要度**（S2 Set C，整組打亂後 F1 下降 / 預測翻轉率）
- LLM_R：.041 / 16%
- LLM_N：.041 / 9%
- G1 regex：.018
- G2 regex：.010
- LLM_C：.004

**概念題內容**：見 `configs/p5_concepts.yaml`。16 題實際上只有 4–5 個獨立維度，而且沒有任何一題是往 Amb 方向設計的。

## 4. 已有的文獻
`docs/references.md`：R1–R5、W1–W22、T1–T7，各自標了閱讀深度和驗證狀態。重點：
- T1：CLARITY 原論文
- T4：部分凍結優於全量微調
- T7：YNU-HPCC，Llama-3.1-8B SFT 0.530 → CoT 蒸餾 0.718（評估集和我們不同）
- W12/W13：TBM、QA-Emb
- W17：distilling step-by-step
- W22：QUD

## 5. 資源與限制
- **時間**：今天 12-20，實驗要在 12-24 前完成，報告 12-28 截止，簡報 12-29。
- **GPU**：1 張 A6000（48GB），和其他人共用，開跑前要確認沒有人在用。
  - D0（deberta-v3-large）跑一次 5-fold 約 6.5 GPU 小時（實測）。
  - Llama-8B 對全量資料推論 49 個概念約 0.7 GPU 小時（實測）。
- **可以重用的東西**：
  - D0 的 5 個 fold checkpoint；
  - D0 每個 epoch 的 val 機率；
  - Llama 的概念分數和 hidden state（train/dev/eval）；
  - SG 的 OOF 機率。
- **模型**：公用快取（唯讀）裡有 Qwen2.5-7B、Llama-3.1-8B、gemma-3-12b、phi-4、deberta-v3-base/large、roberta-large、bge-reranker-v2-m3、Qwen3-Embedding。要微調必須先複製到專案資料夾。超過 1GB 的下載要先問使用者。
- **套件**：已有 torch 2.14、transformers 5.20、accelerate、sklearn、sentencepiece。**沒有** peft、bitsandbytes、vllm、trl；要安裝必須先經使用者同意。
- **評估規則**：
  - 切分一律用 URL 5-fold；
  - 調參只在 train CV 內做；
  - Dev 只評估一次；Eval 留到最後；
  - 和 SG 比較要公平：同樣的切分、相同的調參預算、相同的選 epoch 協定。
