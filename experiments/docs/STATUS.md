# 專案狀態（主 agent 每次回報前更新）

**更新時間**：2026-12-19
**截止**：報告和投影片 2026-12-28 23:59（剩 10 天）；口頭報告 12-29

## 階段
| 階段 | 狀態 |
|------|------|
| P0 需求整理 | 完成 |
| P1 資料準備 | 完成（使用者已 review） |
| P2 重現 AI@UMS | 完成，Task 1 通過、Task 2 未重現；Task 2 的敏感度分析暫緩 |
| P2b 重現 SG-UniBuc（驗證 eval 標籤） | 完成（使用者決定不重跑）：CV clarity 通過、evasion 低 0.043；標籤驗證無法判定 |
| **P3 baseline 階梯** | **進行中**：SG-UniBuc URL 5-fold 完成（12-18 20:15）：OOF macro-F1 0.6645（fold 0.663 ± 0.011）、Dev 0.6955（5 模型平均），CNR recall 0.596 / 0.652；checkpoint 保留 |
| P4 設計分析 | 完成：D03 裁決，使用者 12-19 同意試做 |
| **P5 自訓 encoder + 自訂特徵** | **12-20 結案**。最終方法是 CPoE（`docs/plans/P5_cpoe.md`）：OOF 上 SG43 0.6556→0.6732（+0.018 [+0.002, +0.035]），Dev +0.004，不顯著。沒做：M1 CORE、D0 多 seed |
| **D08（12-20 裁決，等使用者確認）** | 對抗式討論 2 輪後，裁決不加入新方法（`docs/decisions/D08_teammate_eda.md`）。依使用者流程進入步驟 3「整合進報告」。兩個選做檢查等使用者決定：Dev `
` 注入、BGE 特徵 |
| **P6 X11 額外指標** | 12-20 完成，見 `docs/plans/P6_report.md` 第 4.4 節。κ 比值修正後，沒有系統達到門檻 1（Ours .754）。CPoE 在三個資料集上都提升非 CR 的 AUC，但 OOF 上校準變差。Eval 裡沒有同回合異標的回合 |
| **P6 補實驗** | **12-20 結案**（使用者已 review）。結果見 `docs/plans/P6_report.md` 第 4 節，已 push 到 GitHub 分支 `experiments-cpoe`（最新 commit b733cc6）。下一步：報告、簡報、繳交（P6 計畫第 5 節），等使用者啟動 |

## 進行中
- 主 agent 重跑 A 第 2 輪腳本，驗證 QAEF 數字（CPU，背景）

## 待使用者決定
- [ ] `.claude/agents/` 角色設定檔要不要建立

## 已決定（12-19）
- D05：自訓 DeBERTa-v3-large + 自訂特徵；D1 先過 S2 才跑；R1 備案跑前要和使用者確認；概念 LLM 用 Llama-3.1-8B
- D03 方法試做；Llama-3.1-8B 當對照；GPU 先導試跑需確保無人使用（改用完全空閒的 GPU 0）

## 已決定（12-18）
- P5 方向：假設導向的特徵框架（使用者選項 1），貼合作業評分；接受分數可能輸給強 baseline
- 分支 `exp/p3-baselines`（從 `origin/EDA`）；push 前先問
- CV 改用團隊 URL 5-fold（已確認和我們的資料逐列對齊：URL 與 group id 一對一）
- eval 只在最後報告 Task 1，註明標籤來源；預測 eval 前去除講者前綴（237/237 命中，和 EDA 一致）
- GPU 順序：先 SG-UniBuc（最強 baseline），再 AI@UMS
- 主表 5 欄 + 決策門檻（見 P3 計畫）

## Repo
- 團隊 repo clone 在 `repo/`（`main` 只有初始 commit；EDA 內容在 `origin/EDA`）
- NAS 上要用 `git -c safe.directory=$PWD`（目錄擁有者不同），沒有改 global config
- 試跑 checkpoint 已刪除（12-18），`model/checkpoints/` 剩 13GB
- shortcut：實驗在專案目錄跑（venv、資料、模型都在這），程式和彙總結果 commit 前再同步進 `repo/`；之後若同步出錯，改成單一工作目錄

## 已知風險
- Task 2 eval 標籤可信度有疑問：CSE-UOI 用它算出 0.539，但 leaderboard 是 0.58。P2b 就是為了驗證這點。
- eval 比 val、test 簡單很多（回答比較短），報告的主要數字要用 test 和 CV。
- GPU 是共用的，開跑前要檢查。
