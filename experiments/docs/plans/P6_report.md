# P6 計畫：補實驗與期末報告

依據：P5 結案（`docs/plans/P5_cpoe.md` 第 4、5 節）和作業評分（`docs/00_requirements.md` 第 15–19 行）。
截止日：實驗 12-24；報告 12-28 23:59（ACL 格式，6 頁，首頁要放 GitHub 連結）；簡報 12-29。

## 1. 計畫

### 目標
1. 補齊評分需要、但現在還沒有的實驗數據。這部分全部用 CPU。
2. 最後在 Eval 上評估一次。
3. 完成報告和簡報。

### 補實驗（主 agent 執行，全部用 CPU）

| 編號 | 內容 | 對應的評分 | 產出 |
|---|---|---|---|
| X1 | **三種強度的 baseline**，全部用統一評分程式、URL 5-fold OOF，Dev 各評估一次：<br>- trivial：全猜 Ambivalent<br>- simple：單一特徵規則，只用回答長度 + 問題詞覆蓋率，配 LR<br>- simple：TF-IDF + LR<br>- strong：SG、D0（已有） | 固定要求、主結果 | `runs/<日期>_p6_baselines/` |
| X2 | **依作業定義的 Set A/B/C**，分成「只用特徵」和「CPoE expert」兩種用法：<br>- A：表層特徵，regex G1+G2，42 維<br>- B：在 fold 內用 ANOVA-F 從 A+C 中選 top-k，k=10 事先固定<br>- C：我們的 LLM 概念題 RCN，16 維<br>- 另加 A+C 和 X placebo<br>- encoder 主協定：SG43 epoch 4–8 平均 | 特徵 ablation，10 分 | `runs/<日期>_p6_sets/` |
| X3 | **重要度加上 CI**，在 CPoE(SG43) 最終模型裡做：<br>- 分組（R/C/N）和逐題的 permutation importance，重複 20 次；CI 用 URL-cluster bootstrap<br>- 只用特徵的 LR 係數也一併列出 | 特徵效果分析，8 分 | 同上 |
| X4 | **錯誤分析**：<br>- CPoE 改對和改錯的列，各按類別轉換統計，各挑 3–5 個代表案例，附上概念分數<br>- 長答案、多子問題這兩個子群的 F1 加上 CI（標明不是事先登錄的）<br>- 各類別 F1 | 錯誤分析，8 分 | 同上 |
| X5 | **EDA 假設 H1/H2 的驗證**：<br>- H1：Clear Non-Reply 的回答裡有拒答或「不知道」的訊號 → N 組題目的 AUC<br>- H2：Clear Reply 和 Ambivalent 的差別在「有沒有針對問題回答」→ R 組題目的 AUC<br>- 都在 train 上做，附 bootstrap CI | EDA，10 分 | 同上 |
| X6 | **最後在 Eval 評估一次**（237 列）。系統和協定在 X1–X5 完成後、評估前先登錄 | 主結果 | `runs/<日期>_p6_eval/` |

### 報告

| 編號 | 內容 | 由誰做 |
|---|---|---|
| R1 | 文獻：把 D07 的文獻補進 `docs/references.md`，並確認每一篇都真的存在 | Researcher（web-fetch）+ 主 agent 抽查 |
| R2 | `docs/02_design_analysis.md`：把 D04–D07 整理成設計分析 | 主 agent |
| R3 | 報告初稿（ACL、6 頁）：Abstract/Intro、Related Work、Task & Data、EDA、Method（CPoE）、Setup、Results、Analysis、Conclusion、分工（含 AI Usage） | 主 agent |
| R4 | 用作業評分標準審稿 | Reviewer（全新 context） |
| R5 | 8 分鐘簡報 | 主 agent |
| R6 | 推到 GitHub 並放上連結（push 前會先問使用者） | 主 agent |

### 假設與未知
1. **Set A/B/C 的定義**：作業寫的是 A = raw、B = top-k 相關特徵、C = 我們的特徵。我們把 regex 表層特徵當成 A。這樣選的理由：如果 raw 指的是原始文字，那就是 encoder 本身，等於 SG。這一點會在報告裡寫清楚。
2. **Set B 的 k 固定為 10**，不調。
3. **baseline 在 Dev 上評估**：每個新的 baseline 只評估一次，不會用來回頭調 CPoE。
4. **Eval 的標籤**來自 CSE-UOI repo 附的 `task1_eval_labels.txt`。可信度分析見 `docs/00_requirements.md` 第 54 行，報告要註明來源。
5. **GPU 選做項目**：D0 換 seed 43（約 6.5 小時）、M1 CORE（3.6–7.2 小時）。預設不做；如果要做，會另外寫子計畫給使用者決定。

### 風險
- X2 的 Set B 可能比 C 好，因為 B 可以從 A+C 裡挑特徵。結果照實報告，不調整定義。
- Eval 的分布和 train 不同（回答比較短，少數類別比較多），CPoE 的效果可能和 Dev 不一樣。照實報告。
- 時間：補實驗預計 12-21 到 12-22 完成，報告 12-23 到 12-27。

### 預估資源
- GPU：0 小時（不含選做項目）。
- 磁碟：小於 100 MB。

## 2. 驗收標準

| 編號 | 標準 |
|---|---|
| V1 | X1–X5 的腳本可以從頭跑完，每一個數字都能對應到 run 路徑，並登錄到 `results/results.md` |
| V2 | 每個結果表都有 bootstrap CI；不是事先登錄的分析，都標成「描述性」 |
| V3 | Eval 只評估一次，評估前已經登錄比較對象 |
| V4 | 報告不超過 6 頁（不含參考文獻），首頁有 GitHub 連結，檔名符合 `FinalProject_<TeamID>_report.pdf` |
| V5 | R4 Reviewer 對照作業評分各節，沒有缺漏的項目 |
| V6 | 引用的每一篇文獻都經過確認確實存在 |

## 3. Checklist
- [ ] X1 三種強度的 baseline
- [ ] X2 Set A/B/C
- [ ] X3 重要度加 CI
- [ ] X4 錯誤分析與案例
- [ ] X5 EDA 假設 H1/H2
- [ ] X6 Eval 事先登錄並評估一次
- [ ] R1 文獻確認
- [ ] R2 設計分析文件
- [ ] R3 報告初稿
- [ ] R4 Reviewer 審稿
- [ ] R5 簡報
- [ ] R6 GitHub（push 前先問使用者）
- [ ] 驗收標準逐條核對

## 4. 結果與 Review
（完成後填寫）
