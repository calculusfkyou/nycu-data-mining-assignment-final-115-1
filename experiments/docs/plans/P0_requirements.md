# P0：需求整理

## 計畫
- 目標：取得作業需求、比賽說明、資料集、參考論文與程式碼，整理成 `docs/00_requirements.md`，並找出需要使用者決定的事項。
- 做法：下載到 `refs/`、`data/raw/`、`third_party/`；分析資料分佈；用 repo 附的預測檔核對官方分數。
- 假設：UOI repo 中的 `task1_eval_labels.txt` 是 eval 的標籤（需驗證）。

## 驗收標準
1. 作業需求的截止日、配分、格式規定都已整理。
2. train/test/eval 三個 split 的筆數和類別分佈已列出。
3. 參考系統的方法架構已整理（模型、投票規則、DCG 規則）。
4. 用 repo 的預測檔算出的 eval macro-F1 和 leaderboard 的 0.85 差距 ≤ 0.01。
5. 需要使用者決定的事項已列出。

## Checklist
- [x] 作業投影片下載，存成 `refs/slides/requirements.{txt,pdf}`
- [x] 比賽頁下載，存成 `refs/task_page/index.html`
- [x] QEvasion train/test 下載到 `data/raw/`（3.9MB + 0.26MB）
- [x] UOI repo clone 到 `third_party/CSE-UOI`（59MB）
- [ ] **論文 PDF**：aclanthology 連線逾時，**未取得**
- [x] 資料分佈統計（見 00_requirements §3）
- [x] 用預測檔核對分數：Stage 2 在 eval 上 = 0.8505（見 00_requirements §5）
- [x] 待決事項列出（見下方）

## 結果與 Review
- 驗收標準 1、2、3、5：通過。
- 驗收標準 4：通過（0.8505 vs 0.85）。
- 驗收標準 3 的部分只根據程式碼，**還沒有對照論文本文**。
- 環境：建立了 `.venv`（Python 3.10，pandas、pyarrow、scikit-learn），用 coachME 專案裡現成的 uv 建的。
- 使用者決定（12-14）：離線重現 Stage 2，Stage 1 改用開源 LLM，**只能用單張 GPU**；專題方向等 P4 再決定。
- 還沒解決：論文 PDF 的取得方式。
