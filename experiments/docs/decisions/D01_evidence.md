# D01 證據包：新方法方向（P4 對抗式討論用）

本檔只列證據和限制，不含主 agent 的結論。數字來源附在每一行。

## 1. 任務與資料
- SemEval-2026 Task 6 CLARITY。輸入：(子問題 `question`, 完整回答 `interview_answer`)。Task 1：三分類 Clear Reply / Ambivalent / Clear Non-Reply（主線，官方指標 macro-F1）；Task 2：九分類 evasion（輔助）。九類 → 三類是固定的對應。
- Train 3448 列 / 287 URL / 2062 回合；Dev（HF test）308 列 / 56 URL；Eval 237 列 / 43 URL（標籤來自他隊 repo，Task 1 標籤有旁證、Task 2 不確定）。來源：`data/README.md`、`repo/reports/CLARITY_EDA_Report.md`。
- 類別比例（Train）：Ambivalent 59%、Clear Reply 31%、Clear Non-Reply 10%。
- **同一段回答對應多個子問題**：Train 2062 回合中，896 回合有 ≥2 個不重複子題；其中 **416 回合子題標籤不同**（1049 列），480 回合標籤相同。來源：EDA。
- 長度：Train 28.6% 超過 512 RoBERTa tokens；用 `only_second` 截斷時，長回答中 22.1% 的候選證據句被完全截掉。Eval 回答很短（中位數 57 詞，Train 213、Dev 297）。來源：EDA §四。
- 標註一致性（Dev，3 位標註者）：三類一致率 73.65%、κ = 0.636；九類 42.2%、κ = 0.488。Dev 上標註分歧的題目，所有系統的錯誤率都高很多（例如 CSE-UOI S2：一致 11.0% vs 分歧 33.3%）。來源：EDA §二、§三。
- 切分：Train 和 Dev 共用 39 個 URL，但回合和 QA 交集為 0。隨機切分會讓 59% 驗證列和訓練集同回合，TF-IDF 分數從 0.484 虛高到 0.538。來源：EDA §一。

## 2. 現有方法的結果（Task 1 macro-F1）
| 方法 | Train CV / OOF | Dev 308 | 來源 |
|------|---------------|---------|------|
| 全猜 Ambivalent | 0.248 | 0.267 | EDA |
| TF-IDF（Q、A 分開）+ 5 個基礎特徵（長度、長度比、問題詞覆蓋率、Jaccard）+ LR | 0.507（URL 5-fold） | 0.485 | EDA |
| 再加模糊詞、熵、時間線索、拒答句型 | 0.501–0.433 | 0.491–0.495 | EDA；沒有穩定增益 |
| 九類訓練、三類等權 sample weight、預測後加總成三類 | 0.511 | — | EDA；比 `class_weight=balanced` 九類（0.413）高 +0.098 |
| RoBERTa-base Cross-Encoder（截斷 512） | 0.535（URL 5-fold） | 0.564 | EDA |
| AI@UMS 重現：roberta-base 滑窗（每 window 獨立、標籤沿用整筆）、window 機率平均、focal + class weight、3 seeds | 0.547（val 697 筆） | 0.582 | `results/results.md` P2 |
| SG-UniBuc 重現：roberta-large 滑窗、每 chunk 位置 0 向量做 max-pooling、Clarity+Evasion 雙 head 共同訓練、7-fold ensemble | 0.675（7-fold，未分組） | **0.662** | P2b |
| CLaC Encoder / Prompt（他隊預測） | — | 0.705 / 0.782 | EDA |
| CSE-UOI Stage 1 / Stage 2（Grok + Gemini 付費 LLM 投票） | — | 0.794 / 0.810 | EDA |
| Task 2：AI@UMS / SG-UniBuc（Dev，命中任一標註者） | — | 0.449 / 0.510 | P2 / P2b |

## 3. 子問題層級的失敗模式（EDA）
| 方法 | 異標回合全對 | 失敗回合中「所有子題判同一類」 | 同標回合誤分歧 |
|------|-------------|-------------------------------|---------------|
| TF-IDF + basic（Train OOF） | 60/416（14.4%） | 231/356 | 156/480（32.5%） |
| RoBERTa-base CE（Train OOF） | 16/416（3.8%） | **370/400（92.5%）** | 38/480（7.9%） |
| RoBERTa-base CE（Dev） | 3/37 | 33/34 | 2/49 |
| CSE-UOI S2（Dev） | 18/37 | 15/19 | 7/49 |
| 只看回答的模型 | 0/416（必然） | — | 0/480（必然） |
- TF-IDF+basic 逐題正確率 51.7%，回合內隨機調換預測後的期望值 47.8%。
- CSE-UOI 的 Stage 2 後處理把 33 筆全改成 Ambivalent：同標誤分歧 13/49 → 7/49，但異標全對 19/37 → 18/37。
- 依問題資訊類型（Dev，CSE-UOI S2 錯誤率）：Yes/No 12.0%；Method/How 23.5%、Reason/Why 22.2%、Entity/Fact 19.6%、Time/When 19.1%。RoBERTa-base 在 Reason/Why 錯誤率 44.4%。
- 雙題個案：Train 779/780（同一回答「沒有通話、也不打算通話」：問「近期打算通話嗎」→ Clear Reply；問「上次何時通話」→ Ambivalent）。

## 4. 已重現系統的設計細節（可能的弱點來源，未經驗證）
- AI@UMS 和 SG-UniBuc 都是把「問題 + 回答」接成一條序列再切 window，**第 2 個以後的 window 不含子問題文字**。
- SG-UniBuc 只有第 1 個 chunk 有 `<s>`，其他 chunk 的位置 0 是一般 token；它的 repo 有一個 `train_roberta_maxpool_multihead_question_per_chunk.ipynb`，論文沒有報告結果。
- SG-UniBuc 論文 ablation（7-fold）：只用第 1 個 chunk 0.67 / 平均池化 0.68 / max-pooling 0.70（Clarity）；multi-task 對 evasion 有幫助；class weight 和 focal loss 都沒有提升 macro-F1。
- AI@UMS 的 window 標籤沿用整筆資料的標籤，即使證據不在該 window。
- P2b 中，SG-UniBuc evasion 的 fold 間 std = 0.042，是論文報告值的兩倍。

## 5. 團隊 EDA 已提出、尚未驗證的實驗構想
| 代號 | 構想 |
|------|------|
| B | Cross-Encoder + 同答異標配對損失 L = L_CE + λ·L_pair，並以同標回合為控制組 |
| C | 加入問題資訊類型（時間、數量、理由、方法、是非、實體）作為特徵或提示 |
| D | B + C；長回答選句 / 滑窗視 A、B 結果再決定 |

## 6. 限制條件
- **時間**：今天 12-18，報告和投影片 12-28 23:59 截止，口頭報告 12-29（8 分鐘）。新方法的實驗必須在約 12-24 前完成。
- **硬體**：一次只能用 1 張 RTX A6000（48GB），而且是和他人共用的。roberta-large 一次 5-fold 約 4.5 小時；roberta-base 約 1 小時。
- **不使用付費 LLM API**。
- **作業評分**（滿分 100）：EDA 10、Method 13、Setup 10、**Results 18（其中特徵 ablation Set A raw / Set B top-k 相關 / Set C 我們的特徵 = 10）**、**Analysis 16（特徵效果與顯著性 8、錯誤分析 8）**。評分重視「特徵設計的用心程度」和「結果可驗證」，**不看模型複雜度**；有創意、有特色的題目分數較高。所有方法要用相同切分和指標；調參只能在 train 的 CV 內進行。
- **已決定的評估方式**：URL 5-fold OOF + Dev 308 只評估一次。主表 5 欄：Macro-F1、CNR recall、Macro PR-AUC、**回合內配對 AUC**（同一回答、標籤不同的子題配對中，較清楚的那題分數是否較高；0.5 = 對子問題無反應）、κ / 人類上限（0.636）。決策門檻：Dev 配對 AUC 的 95% CI 下界 > 0.5，且 Dev macro-F1 不低於最強 encoder baseline 的 CI 下界。

## 7. 可以參考的檔案
- 團隊 EDA 報告：`repo/reports/CLARITY_EDA_Report.md`、`repo/CLARITY_HANDOFF.md`（目前分支 `exp/p3-baselines`，內容同 `origin/EDA`）
- 論文筆記：`docs/01_paper_notes.md`；SG-UniBuc 論文全文：`refs/paper2/2604.26375v1.txt`；AI@UMS：`refs/paper/semeval437.txt`；FinNLP 2025：`refs/paper/finnlp.txt`
- 重現結果：`results/results.md`、`docs/plans/P2_reproduce_aiums.md`、`docs/plans/P2b_reproduce_sgunibuc.md`
- 程式：`src/aiums/`、`src/sgunibuc/train_kfold.py`；EDA 程式在 `repo/src/`
