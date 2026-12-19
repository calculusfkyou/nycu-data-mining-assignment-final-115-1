# D01：新方法的方向

> **12-18 更新**：本檔的 QAEF stacking 裁決已被 `D02_method_direction.md` 取代（使用者要求方法不要疊在強 baseline 上）。回合定義與評估方式仍沿用本檔。

**日期**：2026-12-18　**狀態**：主 agent 已裁決，等使用者確認
**流程**：依 AGENTS.md §5。Proposer A 與 Critic B 各自獨立進行第 1 輪，再交叉攻防一輪（第 2 輪），之後由主 agent 整合。

## 背景與證據
見 `D01_evidence.md`。

## A 的提案（第 1 輪）
| 代號 | 內容 | A 的排名 |
|------|------|---------|
| P1 QAEF | Question-Anchored Evidence Features：把回答切成句子，計算每句和子問題的對齊分數（TF-IDF、encoder 相似度、SQuAD2 抽取式 QA 的 has-answer 分數），再做成特徵，例如對齊最好的句子位置、該句是否超過 512 token、問題類型和答案類型是否相符、最佳句中是否有拒答用語。用 LR / GBM 訓練，再疊在 encoder 的機率上 | 1 |
| P3 QCES | 依子問題挑出相關句子再送進 encoder，取代截斷或滑窗 | 2 |
| P4 | 每個 chunk 都加上子問題，再加一個子題配對損失 | 3 |

## B 的批判（第 1 輪，主 agent 已重算 ★ 標記的數字）
- ★ 只看回答、每個回合都猜多數標籤的「理想模型」：macro-F1 在 Train 0.856、Dev 0.850，**高於 CSE-UOI 的 0.810**。Dev 上和所屬回合多數標籤不同的只有 **39/308** 列。所以 encoder 和 LLM 的差距**主要來自整段回答層級的錯誤**，不是子問題辨識。
- ★ Train 的位置捷徑：在異標回合中，「排在前面的子題比較清楚」的比例是 **79.6%**（820 對）；Dev 只有 55.4%。
- ★ Eval（237）**沒有任何異標回合**。eval 無法獎勵子問題辨識，只會懲罰它。
- 在異標回合中，標註者三人一致的比例是 58%；同標的多題回合是 82%。
- Dev 決策門檻的檢定力不足：只有 37 個回合、56 對，而 SG-UniBuc 在 Dev 的配對 AUC 已經是 0.679。

## 交叉攻防重點（第 2 輪）
| 議題 | A | B | 主 agent 判斷 |
|------|---|---|--------------|
| 主打指標 | 接受 B 的看法：macro-F1 為主，子問題辨識為次要 | macro-F1 只能當「沒有變差」的檢查 | **macro-F1 為主要宣稱；子問題辨識為次要、要能驗證的宣稱**（見裁決） |
| QAEF 是否在利用位置捷徑 | 手工特徵和位置的相關 r ≈ 0.01；QAEF 讓 Train 配對 AUC 在「後面比較清楚」(0.585) 和「前面比較清楚」(0.583) 兩種配對上提升一樣多 | 單一 max-cos 特徵在「後面比較清楚」的配對上只有 0.507～0.518，等於隨機 | **兩邊都對**：單一特徵確實沒用，但整組 QAEF 在兩種配對上的提升一致。標準採用 A 的「增益在後面比較清楚的配對上也成立」，並同時列出位置規則的分數 |
| 疊在哪個 encoder 上 | 疊在 SG-UniBuc 的未分組 OOF 上，Dev 從 0.662 **掉到 0.577**（洩漏的機率讓 stacker 學錯） | 同意不能疊在洩漏的 OOF 上 | **只能疊在 URL-fold 的 OOF 上**。SG-UniBuc URL 5-fold 已在 GPU 1 執行中 |
| 同一回合內取機率平均 | 會讓 Dev 下降（−0.016），配對 AUC 也必然變成 0.5 | 列為應先做的簡單 baseline | 列為**對照組**，不當作方法 |
| SQuAD2 has-answer 特徵 | 有用 | 推測 Dodging/General 也常被判成「有答案」 | 納入，但**當作一個獨立的特徵組做 ablation**，不預設它有用 |
| P4 | 降為選做 | 否決 | **否決**（理由見下） |

### A 第 2 輪的 CPU 檢查（URL fold、線性模型；主 agent 正在重跑驗證）
| | OOF F1 | Dev F1 | Dev CNR recall | OOF 配對 AUC |
|---|---|---|---|---|
| Set A（Q/A TF-IDF + 長度） | 0.487 | 0.462 | 0.391 | 0.507 |
| A + QAEF | 0.502 | 0.502 | 0.478 | 0.583 |
| A + QAEF + 回合內相對特徵 | 0.501 | 0.490 | 0.435 | 0.572 |

## 裁決
| 提案 | 裁決 | 理由與條件 |
|------|------|-----------|
| **P1 QAEF** | **修改後採用，作為我們的主要方法** | 和評分標準最相符（特徵設計、Set A/B/C、特徵效果與顯著性），以 CPU 為主，而且已有初步證據（+0.015 OOF / +0.040 Dev，在後面比較清楚的配對上也成立）。**條件**：(1) 不使用 `question_order`、列索引或回合內排名；(2) 拿掉回合內相對特徵；(3) 特徵清單和問題類型規則**在跑 Dev 之前凍結**；(4) Set B 的 top-k 選擇在每個 fold 內做；(5) 只疊在 URL-fold 的 encoder OOF 上，機率校正也在 CV 內做；(6) 對照組：只用 encoder 的 stack、在回合內打亂 QAEF、位置規則、換成其他回合子問題的特徵、回合內平均；(7) SQuAD2 和 embedding 對齊分數各自是一個特徵組，用逐組移除的 ablation 判斷 |
| P3 QCES | **改為選做的次要實驗** | 只影響超過 512 token 的回答（eval 幾乎沒有），而且可能刪掉 Ambivalent 的證據。如果做：事先宣告只在長回答子集上評分，每組至少 2 個 seed，加上「頭 k 句 + 尾 k 句」的位置對照組。**GPU 優先順序在 SG-UniBuc base 之後** |
| P4 | **否決**（12-24 前不做） | 它訓練用的正是標註雜訊最多的配對；可能改善的上限只有 Dev 39 列；一次改兩樣東西，無法分清楚效果來自哪裡；評分不看模型複雜度。若 GPU 有空，最多只跑「每個 chunk 加子問題」這一組，當作 ablation |

### 宣稱與決策門檻（取代 P3 計畫中原本的門檻）
- **主要宣稱**：Set C（QAEF）的 macro-F1 高於 Set A 和 Set B，差距超過 fold 間的波動；encoder + QAEF 高於只用 encoder。兩者都附 paired bootstrap 95% CI。
- **主要門檻**（決策門檻，以指標單位表示）：Dev 上 `stack(encoder + QAEF) − stack(encoder)` 的 macro-F1 差距，95% CI 下界 ≥ −0.01（不會變差），點估計 > 0；而且 CNR recall 不下降。
- **次要宣稱（子問題辨識）**：在 Train OOF 中「後面比較清楚」的配對上，QAEF 讓配對 AUC 提升，且 95% CI > 0；把 QAEF 在回合內打亂後，提升消失。Dev 的配對 AUC 照實回報，附上 CI 和位置規則的分數，**不當作通過與否的門檻**（檢定力不足）。
- **必須一起回報**：只算 Ambivalent / Clear Reply 配對的結果；只算標註者一致列的結果；同標回合的誤分歧數；Eval 237 Task 1 macro-F1，只當「不能下降」的檢查。

### 統一定義
- **回合（turn）**：採用團隊 EDA 的定義，也就是正規化後的 `(url, interview_question, interview_answer)`，嚴格版要求回合內子問題不重複。Train 416 個異標回合、480 個同標回合；Dev 37 / 49。所有文件和程式都用這一套。A 的 url+answer 定義（767 對）和主 agent 的嚴格定義（682 對）之間的差異，以 EDA 的定義為準。

## 待驗證假設與最小驗證實驗
1. QAEF 的 +0.015 OOF / +0.040 Dev 能重現（主 agent 正在重跑 A 的腳本）。
2. 在 URL-fold 的 SG-UniBuc 上 stack 時，QAEF 仍有增益（需要等 SG-UniBuc URL 5-fold 跑完，約 12-18 21:00）。
3. SQuAD2 特徵組有增益（需要下載 `deepset/roberta-base-squad2`，約 500MB，只做推論，約 0.5 小時 GPU）。

## 時程（到 12-24）
| 日期 | 工作 |
|------|------|
| 12-18 | SG-UniBuc URL 5-fold（GPU，執行中）；凍結回合定義；寫 `eval_unified.py` |
| 12-19 | P3 的 CPU baseline 和 Set A/B/C（線性模型 + GBM）；凍結 QAEF 特徵清單 |
| 12-20 | SQuAD2 和 embedding 對齊特徵（GPU 推論）；逐組移除的 ablation；在 CV 內做機率校正 |
| 12-21 | 在 URL-fold SG-UniBuc 上 stack；paired bootstrap；所有必須回報的指標 |
| 12-22 | 選做：AI@UMS URL-fold（baseline 補齊）或 P3 QCES |
| 12-23 | 結果凍結；特徵重要度（permutation + bootstrap CI）；錯誤分析 |
| 12-24 | Dev 和 Eval 各評估一次；開始寫報告 |

## 需要使用者決定的事項
1. 是否接受本裁決：P1 QAEF 修改後為主要方法；P3 選做；P4 否決。
2. 決策門檻改成「相對於只用 encoder 的配對差距」，取代 P3 計畫中「Dev 配對 AUC 的 CI 下界 > 0.5」。
3. 下載 SQuAD2 QA 模型（約 500MB）和一個句子 embedding 模型到 `model/hf`。
4. AI@UMS 的 URL-fold 重跑降為選做（12-22），GPU 優先給 SG-UniBuc 和 QAEF。
