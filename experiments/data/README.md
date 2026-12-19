# 資料說明

由 `scripts/prepare_data.py` 從 `data/raw/` 產生，完整統計在 `data/processed/stats.json`。

## 來源（下載日期 2026-12-14）

| 檔案 | 來源 | sha256 (前 12 碼) |
|------|------|------|
| `raw/train.parquet` | HF `ailsntua/QEvasion` `data/train-00000-of-00001.parquet` | eca7855ada11 |
| `raw/test.parquet` | HF `ailsntua/QEvasion` `data/test-00000-of-00001.parquet` | d1de67bd7b7e |
| eval CSV | `third_party/CSE-UOI/files/clarity_task_evaluation_dataset.csv`（比賽 eval，無標籤） | 8d70692c2629 |
| eval 標籤 | `third_party/CSE-UOI/files/task{1,2}_eval_labels.txt`（**參賽隊伍提供，只當參考**） | d452123c7afd / 6d6562dc3320 |

資料集論文：Thomas et al. (2024), "I Never Said That": A dataset, taxonomy and baselines on response clarity classification, EMNLP 2024 Findings（arXiv:2409.13879）。

## 輸出

| 檔案 | 筆數 | 用途 |
|------|------|------|
| `processed/train.parquet` | 3448 | 訓練、EDA、CV |
| `processed/test.parquet` | 308 | **主要 test**，只在最後評估一次 |
| `processed/eval.parquet` | 237 | 次要 test，用來和 leaderboard 對照 |
| `processed/folds.csv` | 3448 | `uid, group, fold`；5-fold StratifiedGroupKFold，seed 42 |

欄位：`uid, split, president, date, url, question_order, interview_question, interview_answer, question, clarity_label, evasion_label, evasion_annotators, inaudible, multiple_questions, affirmative_questions`
- `question`：要分類的子問題；`interview_question`：完整的問題原文（可能含多個子問題）。
- `evasion_annotators`：train 只有 1 個標籤；test 有 3 位標註者；eval 有 2 個（照 txt）。Task 2 計分時命中任一個就算對。
- `evasion_label`：只有 train 有值。test 和 eval 為空，依比賽規則改用 `evasion_annotators`。
- test 和 eval 的 `president` 欄位全部是空的。

## 統計

| Split | 筆數 | 訪談數 | 不同回答數 | Ambivalent / Clear Reply / Non-Reply | 回答字數中位數 / P90 |
|-------|------|--------|-----------|------|------|
| train | 3448 | 287 | 2004 | 2040 / 1052 / 356（59% / 31% / 10%） | 207 / 698 |
| test | 308 | 56 | 191 | 206 / 79 / 23（67% / 26% / 7%） | 292 / 673 |
| eval | 237 | 43 | 189 | 117 / 85 / 35（49% / 36% / 15%） | **59** / 360 |

**注意：** eval 的回答明顯比較短，類別分佈也不同（Clear Reply 和 Non-Reply 比較多），和 train/test 之間有分佈差異。

## CV folds

- 群組：`url + interview_answer`，共 2054 個群組。同一段回答被拆成的多個子問題都放在同一個 fold。
- 各 fold 筆數：697 / 732 / 675 / 662 / 682。
- 各 fold 的類別比例和整體差距最大 2.49 個百分點（驗收門檻 3 個百分點）。

## 洩漏檢查

| 組合 | 相同回答 | 相同 (問題, 回答) | 相同訪談 url |
|------|---------|------------------|-------------|
| train–test | 2 | 0 | **39 / 56** |
| train–eval | 0 | 0 | 0 |
| test–eval | 0 | 0 | 0 |

- train–test 的 2 個相同回答只有 "No." 和 "Okay."，問題都不一樣，不算洩漏。
- **官方 test 有 39/56 場訪談也出現在 train**，只是抽的是不同段的問答。這是官方切分，為了和其他論文比較所以保留不動。因此我們的 CV 用「回答」當群組，模擬官方 test 的情境，而不是用整場訪談當群組。這點要寫進報告的 limitations。
- eval 和 train 完全沒有重疊，是真正沒看過的訪談。
folds_url_5fold.csv sha256 (recorded 2026-12-19): 8fe78e5049fe622be2e0ff7882d1bd36518db5041a440d7ed80a8d4245099f8d
