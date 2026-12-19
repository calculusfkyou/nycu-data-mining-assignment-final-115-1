# P1：資料準備

## 計畫

### 目標
把三份資料整理成統一格式，固定切分和 CV folds，並檢查資料洩漏。之後所有方法（重現的 baseline、我們的新方法）都使用這份資料。

### 做法
1. **統一 schema**：把 HF train、HF test、比賽 eval（CSV + `task1_eval_labels.txt` / `task2_eval_labels.txt`）合成同一套欄位：
   `uid, split, president, date, url, question_order, interview_question, interview_answer, question, clarity_label, evasion_label, evasion_annotators(list), inaudible, multiple_questions, affirmative_questions`
   - `question` 是要分類的子問題，`interview_question` 是完整的問題原文。
   - test 的 evasion 標籤存成 3 位標註者的 list；eval 則來自 txt 每行逗號分隔的標籤。
2. **切分角色**：

   | Split | 用途 |
   |-------|------|
   | HF train 3448 | 訓練、EDA、5-fold CV 調參 |
   | HF test 308 | **主要 test**：標籤由主辦單位公開，只在最後評估一次 |
   | 比賽 eval 237 | **次要 test**：用來和 leaderboard 0.85 對照；標籤來自參賽隊伍，只當參考 |

3. **CV folds**：在 train 上做 5-fold `StratifiedGroupKFold`，seed 固定為 42，結果存成 `data/processed/folds.csv`。群組單位預計用**同一段回答**（`url` + `interview_answer`），因為同一段回答會被拆成多個子問題；如果同一場訪談的多段回答之間洩漏明顯，就改用 `url`。
4. **洩漏檢查**：
   - train、test、eval 之間有沒有重複的 (question, answer) 或重複的 answer。
   - test 和 eval 之間有沒有重疊。
5. **資料說明**：寫 `data/README.md`，記錄來源、下載日期、sha256、每個 split 的統計（筆數、類別分佈、總統分佈、回答長度）。

### 假設與未知
- eval 的 237 列和 txt 標籤是照行號一一對應（P0 用這個對應算出 0.8505 和官方一致，所以這個假設合理）。
- HF test 的 `clarity_label` 有值，evasion 只有 3 位標註者的欄位；計算 Task 2 分數時照比賽規則，命中任一位就算對。

### 風險
- 如果 train 和 test 有重疊的回答，要決定是要刪除，還是保留但在報告中說明。會先回報再處理。

### 預估資源
CPU 即可，不到 1 小時。

## 驗收標準
1. `data/processed/{train,test,eval}.parquet` 筆數分別為 3448 / 308 / 237，類別分佈和 P0 統計一致。
2. `folds.csv` 涵蓋全部 3448 筆 train，同一群組不會出現在兩個 fold，各 fold 的類別比例差距在 ±3 個百分點以內。
3. 洩漏檢查的結果寫在 `data/README.md`，有數字。
4. 有一個 `scripts/prepare_data.py` 可以從 `data/raw` 重新產生上述所有檔案，並內含 assert 自我檢查。
5. 重新產生的 eval 標籤，搭配 UOI 的 Stage 2 預測算出的 macro-F1 仍為 0.8505（確認對應沒有出錯）。

## Checklist
- [x] `scripts/prepare_data.py` 完成，內含 assert（筆數、標籤合法、evasion→clarity 對應、群組不跨 fold、類別比例）
- [x] 三份 processed parquet 產出：3448 / 308 / 237
- [x] `folds.csv` 產出：2054 個群組，群組不跨 fold，類別比例最大差距 2.49 個百分點
- [x] 洩漏檢查完成（`data/README.md`）
- [x] `data/README.md`（來源、sha256、統計、洩漏結果）
- [x] eval 標籤對應重新驗證：用 processed eval 算出 0.8505
- [x] 驗收標準逐條核對（見下方）

## 結果與 Review
重現指令：`.venv/bin/python scripts/prepare_data.py`（約 5 秒；統計輸出到 `data/processed/stats.json`）

| 驗收標準 | 結果 | 證據 |
|---------|------|------|
| 1. 筆數與類別分佈 | 通過 | 3448 / 308 / 237，分佈和 P0 一致 |
| 2. folds 正確 | 通過 | 群組不跨 fold；最大偏差 0.0249 ≤ 0.03 |
| 3. 洩漏檢查有數字 | 通過 | `data/README.md` 洩漏表 |
| 4. 腳本可重新產生、有 assert | 通過 | `scripts/prepare_data.py` |
| 5. eval 對應無誤 | 通過 | macro-F1 = 0.8505 |

和計畫不同的地方：
- 群組照計畫使用 `url + answer`。發現官方 test 有 39/56 場訪談也在 train 裡，因此**沒有**改用 url 當群組：用回答當群組比較貼近官方 test 的情境。這點要寫進報告的 limitations。
- 新增 `requirements.txt`（pandas 2.3.3、pyarrow 25.0.1、scikit-learn 1.7.2）。

新發現（P3/P4 會用到）：
- eval 的回答字數中位數只有 59，train 是 207、test 是 292，而且類別分佈也不同，存在分佈差異。這可能是 UOI 在 eval（0.85）和 test（0.81）分數不一樣的原因之一，要在 P2/P3 驗證。
- 有些很短的回答（例如 "Okay."）對不同問題標了不同類別，表示標籤取決於問題和回答的配對，單看回答不夠。
- test 和 eval 沒有 president 欄位，所以 president 不能當特徵。

沒做的事：沒有檢查近似重複的回答（只比對完全相同的字串）。

