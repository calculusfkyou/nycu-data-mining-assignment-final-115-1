# 01 論文筆記

## A. 主要重現目標：AI@UMS（`refs/paper/2026.semeval-1.437.pdf`）

Amal et al. (2026). *AI@UMS at SemEval-2026 Task 6: Handling Long Question-Answer Pairs with Sliding-Window Models for Clarity and Evasion Analysis.* SemEval-2026, pp. 3544–3548.

**注意：** 這篇**不是** CSE-UOI。P0 時我誤以為 `2026.semeval-1.437` 是 CSE-UOI 的論文。CSE-UOI 的 repo 只是用來取得 eval 資料集和標籤。

### 方法
| 項目 | 設定 |
|------|------|
| Backbone | `roberta-base`，取 [CLS] → dropout 0.3 → linear（3 類或 9 類） |
| 輸入 | 新增 4 個 special tokens：`<question> ... </question> <answer> ... </answer>` |
| 長文本 | token 層級的 sliding window，W=512、S=256（重疊 50%），最後一個 window 用 padding 補滿 |
| 訓練 | 每個 window 當成獨立樣本，沿用整筆資料的標籤 |
| 推論 | 對所有 window 的 softmax 取平均 → argmax |
| Loss | class-weighted CE（sklearn balanced 權重）× focal 調整因子 (1−p_t)^γ，γ=1.0；label smoothing ε=0.05 |
| 優化 | AdamW，lr 3e-5，weight decay 0.01，warmup 10% + cosine，12 epochs，batch 4 × accum 4 = 16，FP16 |
| Ensemble | 3 個 seed（42、1337、2024），把 window × seed 的機率一起平均 |
| 硬體 | 1× T4 |
| Task 2 | 同一架構，輸出 9 類 |

### 官方結果（比賽 eval set）
| Task | Macro-F1 | 排名 |
|------|---------|------|
| Task 1 clarity | **0.62** | 34/40 |
| Task 2 evasion | **0.48** | 14/33 |

論文**沒有** ablation，也沒有 test set、CV 或驗證集上的分數，只有這兩個官方數字。

### 論文沒寫清楚、需要我們假設的地方
1. **問題文字用哪個欄位**：用 `question`（子問題）還是 `interview_question`（完整問題）？
2. **驗證集與 checkpoint 選擇**：論文說「約 2,700 筆訓練資料」，但 train 有 3448 筆。可能切了約 20% 當驗證集，但切法不明；用最後一個 epoch 還是最佳 epoch 也不明。
3. **Task 1 的預測方式**：直接用 3 類 head，還是由 9 類預測對應過去？論文寫的是兩個 task 各自獨立訓練。
4. **Task 2 的訓練標籤**：train 只有一個 `evasion_label`，應該就是用它。
5. **Focal loss 的確切寫法**：class weight 和 (1−p_t)^γ 怎麼結合、label smoothing 加在哪裡，都要自己實作。
6. **Window 的組成**：每個 window 是否都包含問題？論文寫「對整個 tokenized sequence 切 window」，所以後面的 window 可能看不到問題。這個做法對「回答有沒有回應問題」的判斷很不利，是 P4 可以分析的設計弱點。
7. **沒有公開程式碼**。

### 預期的重現難度
- 單張 A6000 跑 roberta-base 很輕鬆。估計一次訓練（12 epochs × 約 5–6k 個 window）約 10–20 分鐘，3 seeds × 2 tasks 約 1–2 小時。
- 0.62 的 macro-F1 比 Thomas et al. (2024) 報告的 encoder baseline 還低，要在 P2 對照。

## B. 參考系統：CSE-UOI（只有 repo，沒有論文 PDF）
Grok + Gemini 的 LLM 投票，加上 DCG 後處理。eval 0.85（第 3 名）。細節見 `00_requirements.md` §4。repo 附了 eval 和 test 的預測檔，可以**免費當作強 LLM 系統的參考分數**：eval 0.8505、test 0.8100。

## C. Related Work：Al Nuaimi et al. (2025)（`refs/paper/2025.finnlp-2.12.pdf`）
*Detecting Evasive Answers in Financial Q&A: A Psychological Discourse Taxonomy and Lightweight Baselines.* FinNLP @ EMNLP 2025。主題是財報電話會議的迴避回答偵測，使用可解釋的特徵：表層線索、hedge 偵測、時態，以及問答之間的 embedding 相似度。和本課程評分偏重的特徵設計很合，P4 可以參考。詳細內容尚未整理。

## D. SG-UniBuc-NLP（arXiv:2604.26375，`refs/paper2/`；code: github.com/gabriel-stefan/political-evasion-detection）
Stefan & Nisioi (2026)。方法：RoBERTa-large；512/256 的 sliding window，對各 chunk 的表示做 **Max-Pooling**（不是對機率取平均）；兩個任務共用 encoder、各有一個 head 的 multi-task 架構；7-fold CV 的 7 個模型做 ensemble。**不使用** class weight、focal loss 或 label smoothing。
- 官方分數：Task 1 0.80（11/41）、Task 2 0.51（11/33），和 leaderboard 上 `gabriel_stefan` 的分數一致。
- 7-fold CV（train 內）：Max-Pooling 的 clarity 0.70 ± 0.02、evasion 0.45 ± 0.02；只用第一個 chunk 時是 0.67 / 0.42。
- 計分規則和我們一樣：dev/test 有多位標註者時，預測命中任一個就算對。
- 他們把 HF test（308）稱為 dev，比賽的 eval（237）稱為 blind test。
- **用它驗證 eval 標籤的結果（12-16）**：
  - repo 的 `official_test_dataset/clarity_task_evaluation_dataset.csv` 和 CSE-UOI repo 的檔案 git blob hash 相同（`4c9b85bc…`），**確認 eval 的輸入資料是官方版本**。
  - repo **沒有** eval 的標籤，也**沒有**正式提交的預測檔（notebook 裡打包的 `predictions/*.zip` 沒有上傳），notebook 的輸出也被清掉了。所以**沒辦法用它直接驗證 eval 標籤**。
  - CSE-UOI 自己的 `analysis/results_ALL.json` 也只有 Task 1 的分數，沒有 Task 2 的 eval 分數。
