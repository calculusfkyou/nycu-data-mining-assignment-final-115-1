# P3：統一實驗設定下的 baseline 階梯

## 背景：兩條工作線怎麼接起來
| 來源 | 已有的東西 |
|------|-----------|
| 團隊 EDA（repo `origin/EDA`） | 研究主線「子問題辨識」；固定的 **URL 5-fold**（`outputs/handoff/folds_url_5fold.csv`）；欄位白名單；子問題診斷指標（Train 416/480 回合、Dev 37/49 回合）；LR 系列 baseline；RoBERTa-base Cross-Encoder（OOF 0.5346 / Dev 0.5641）；外隊 Dev 預測重評（CSE-UOI S2 0.8100、CLaC 0.7051/0.7815） |
| 本 session（P1–P2b） | AI@UMS 重現（Dev=HF test：Task 1 0.582 / Task 2 0.449）；SG-UniBuc 重現（Dev：Task 1 **0.662** / Task 2 **0.510**）；eval 標籤的可信度分析；評分程式（Task 2 命中任一標註者就算對、bootstrap CI） |

**兩邊數字已經互相印證**：EDA 算出 CSE-UOI Stage 2 在 Dev 是 0.8100，我們的 `evaluate.py` 也是 0.8100。

**兩邊不一致、需要統一的地方**：
1. **CV 切法**：EDA 依 URL 分組（287 組）；我們 P1 依「同一段回答」分組（2054 組）；P2b 照 SG-UniBuc 官方沒有分組。→ **P3 起全部改用團隊的 URL 5-fold**。
2. **P2/P2b 的模型訓練資料不同**：AI@UMS 只用 80% train，SG-UniBuc 用 7-fold。直接拿它們的 Dev 分數比較不公平。→ **在 URL 5-fold 下重跑**。
3. **eval（237）的用法**：EDA 規定「只做描述統計，不用於選模型」；我們的分析是 Task 1 標籤大致可信、Task 2 無法判定。→ 見「需要使用者決定」。
4. **eval 的講者前綴**：EDA 發現 eval 的回答開頭有 `THE PRESIDENT.` 之類的前綴（237/237），train/dev 沒有。P2/P2b 預測 eval 時**沒有**去除。→ P3 起預測 eval 前先去除（用白名單裡的 regex）。

## 計畫

### 目標
在同一套切分、同一套指標下，建立由弱到強的 baseline 表，直接當作報告 §7 的主表，也作為 P4 設計分析的證據。

### 實驗設定（所有方法共用）
- **Task**：Subtask 1（三分類）為主；Subtask 2（九分類）為輔，只報有九類 head 的方法。
- **輸入**：`question` + `interview_answer`（白名單），不用 `interview_question`、URL、president 等欄位。
- **CV**：`folds_url_5fold.csv`，回報合併 OOF 的 macro-F1，以及每個 fold 的 mean ± std。
- **Test**：Dev 308（HF test）。用 5 個 fold 模型的機率平均做預測，**每個方法只評估一次**。
- **主表指標（5 欄，每欄回答一個問題）**：
  | 指標 | 回答的問題 | 計算方式 | 適用 |
  |------|-----------|---------|------|
  | **Macro-F1** | 能不能和論文、leaderboard 比較？ | 三類 F1 的平均（官方指標） | 全部 |
  | **CNR recall** | 少數類別有沒有被犧牲？ | Clear Non-Reply 的 recall（只佔約 10%，最容易被 Ambivalent 吞掉） | 全部 |
  | **Macro PR-AUC** | 不靠 argmax 時，排序能力如何？ | 每一類對其他類的 average precision，取平均 | 有機率輸出的方法 |
  | **回合內配對 AUC**（研究主線指標） | 模型有沒有真的看子問題？ | 在同一段回答、標籤不同的子題配對中，依三類的順序（Clear Reply > Ambivalent > Clear Non-Reply）定義「比較清楚」的那題，用 s = P(Clear Reply) − P(Clear Non-Reply) 當分數，計算 s(較清楚) > s(較不清楚) 的比例（平手算 0.5）。0.5 = 對子問題完全沒有反應 | 有機率輸出的方法；Train 416 回合、Dev 37 回合 |
  | **κ / 人類上限** | 離人類還有多遠？ | 模型和每位標註者的三分類 Cohen's κ 取平均，除以標註者兩兩之間的平均 κ（EDA：0.636）。≈1 代表已接近人類之間的一致程度 | Dev（3 位標註者） |
  - 沒有機率輸出的參考系統（CSE-UOI、CLaC）在 PR-AUC 和配對 AUC 欄標 N/A。
  - Task 2（九分類）另外列副表：macro-F1（命中任一標註者就算對）。
- **副表 / 附錄指標**：三類各自的 F1 與混淆矩陣；異標回合全對率、失敗回合全判同類比例、同標回合誤分歧率（EDA 定義，配對 AUC 的補充，兩者要一起看，避免模型為了區分子題而亂改答案）；嚴重錯誤率（Clear Reply ↔ Clear Non-Reply 互判的比例）；ECE / Brier；GPU 時數、參數量、是否需要付費 API；依長度、問題資訊類型、標註者是否一致、URL 是否見過的分層分析。
- **不確定性**：所有主表指標都附以 URL 為單位的 bootstrap 95% CI（和 EDA 一致）；和最強 baseline 的差距用 paired bootstrap。
- **決策門檻**（作業 §6）：使用情境是「媒體分析者想知道政治人物對**每個子問題**是否給出回答」，所以門檻定在子問題層級：
  1. **主要門檻**：Dev 上的回合內配對 AUC **> 0.5，且 95% CI 下界 > 0.5**。代表模型確實會依子問題改變判斷，而不只是在判斷整段回答。
  2. **次要門檻**：Dev macro-F1 不低於最強 encoder baseline 的 95% CI 下界。代表為了子問題辨識，整體表現沒有明顯退步。
  3. 兩個門檻在 P3 只用來描述 baseline 的現況；P5 的新方法必須兩個都通過。

### Baseline 階梯
| 層級 | 方法 | 狀態 | P3 要做的事 |
|------|------|------|-----------|
| Trivial | 全猜 Ambivalent | EDA 已有 | 用統一評分程式重算 |
| Simple | TF-IDF + 5 個基礎特徵 + LR | EDA 已有（OOF 0.5073 / Dev 0.4849） | 用 EDA 的程式重跑一次，確認可重現；CPU |
| Simple | 單一特徵規則（例如只用回答長度 + 問題詞覆蓋率） | 無 | 作業要求的「single-feature model」；CPU，幾分鐘 |
| Strong | RoBERTa-base Cross-Encoder（截斷 512） | EDA 已有（3090） | 直接採用 EDA 的 OOF 和 Dev 預測（逐列檔若沒有進 repo，就在 A6000 重跑，約 30 分鐘） |
| Strong | **AI@UMS**（roberta-base 滑窗 + 機率平均） | P2 已重現 | **在 URL 5-fold 重跑**；Task 1、Task 2 各 5 次，1 個 seed，約 2.5 小時 |
| Strong | **SG-UniBuc**（roberta-large 滑窗 + max-pooling + 雙 head） | P2b 已重現 | **在 URL 5-fold 重跑**；一次得到兩個 task，約 4.5 小時 |
| 參考（不算我們的 baseline） | CSE-UOI S1/S2、CLaC Encoder/Prompt | 只有 Dev 預測 | 只放 Dev 欄；註明使用外部 LLM 或不同訓練資料 |

GPU 合計約 7 小時，依序在**單張**空閒 GPU 上跑，每次開跑前檢查。

### 程式和 repo
- 在團隊 repo 開新分支 **`exp/p3-baselines`**，從 `origin/EDA` 分出（才能直接用 fold 檔、白名單和診斷程式）。
- 搬進 repo：`src/aiums/`、`src/sgunibuc/`、統一評分程式、configs、啟動腳本，以及 P2/P2b 的彙總結果。**不提交**原始資料、逐筆預測和 checkpoint（照 EDA 的 repo 慣例）。
- 新增 `src/eval_unified.py`：一個入口算出所有指標，包含 macro-F1、各類 F1、Task 2 任一標註者規則、子問題診斷和 URL bootstrap。子問題診斷**沿用 EDA 的 `turn_diagnostics.py` 定義**，不重新發明。
- AI@UMS 和 SG-UniBuc 的訓練程式加上 `--folds` 參數，讀 URL fold 檔；其餘邏輯不動。
- **commit 只在本地**，push 到 GitHub 之前會先問你。

### Agent 分工（依 AGENTS.md）
| 子任務 | 誰做 |
|--------|------|
| 開分支、搬程式、改 fold 參數 | 主 agent |
| `eval_unified.py` | 主 agent（關鍵程式，要能和 EDA 數字逐一對上） |
| 單一特徵規則 baseline | 可派 Implementer（CPU、獨立） |
| GPU 訓練 | 主 agent |
| 檢查所有方法是否用相同切分、指標，有沒有洩漏 | **Reviewer**（只給程式和輸出，不給結論） |

### 假設與未知
| # | 項目 | 選擇 | 理由 |
|---|------|------|------|
| C1 | fold | 團隊 URL 5-fold | 全組統一；比我們的回答分組更嚴格（不會有同場訪談的其他回合出現在訓練裡） |
| C2 | Dev 的預測方式 | 5 個 fold 模型的機率平均 | 和 EDA 的 Cross-Encoder 做法一致，不另外用全部 train 重訓 |
| C3 | AI@UMS、SG-UniBuc 的超參數 | 照論文，不調 | 它們是 baseline；調參預算要和我們的新方法一致，P5 再決定 |
| C4 | seed | 每個方法 1 個 | 時間有限；5 個 fold 的 std 就當作不確定性 |

### 風險
- 用 URL 分組後，每個 fold 的訓練資料比較少、分佈也比較不一樣，分數預期會比 P2/P2b 低一些。
- GPU 要約 7 小時，共用 GPU 可能更久。截止日是 12-28，P3 必須在 12-20 前結束，才有時間做 P4–P6。
- EDA 的逐列 OOF 可能沒有進 repo（`.gitignore`），要重跑 Cross-Encoder。

## 驗收標準
1. 所有 baseline 都用同一個 fold 檔和同一個 `eval_unified.py`。Reviewer 確認沒有例外。
2. `eval_unified.py` 對 CSE-UOI Stage 2 的 Dev 結果，和 EDA 完全一致：0.8100、18/37、7/49。對 TF-IDF+basic 的 OOF 也一致：0.5073、60/416、156/480。
3. 主表 `results/p3_baselines.md`：每個方法都有 5 欄主表指標（OOF 和 Dev，附 95% CI；OOF 另附 fold mean ± std），以及副表的三類 F1、子問題診斷、成本。
3b. 每個 baseline 是否通過兩個決策門檻，在主表中標示。
3c. 新指標的自我檢查：配對 AUC 在「所有子題給相同分數」時 = 0.5、在「完美排序」時 = 1.0；κ 比值在「模型 = 某位標註者」時符合手算值。
4. 和最強 baseline 的差距附上 URL paired bootstrap CI。
5. 所有程式都在 `exp/p3-baselines` 分支 commit，可以用 README 的指令重跑。

## Checklist
- [ ] 使用者確認本計畫與「需要使用者決定」各項
- [ ] 開分支 `exp/p3-baselines`（從 `origin/EDA`），搬程式
- [ ] `eval_unified.py`，和 EDA 數字對上（CSE-UOI S2、TF-IDF+basic）
- [ ] Trivial / Simple baseline（CPU）
- [ ] RoBERTa-base CE：取得或重跑逐列預測
- [ ] AI@UMS × URL 5-fold（GPU）
- [ ] SG-UniBuc × URL 5-fold（GPU）
- [ ] Reviewer：切分與指標一致性
- [ ] 主表、bootstrap CI、`docs/STATUS.md`
- [ ] 驗收標準逐條核對，寫「結果與 Review」和 Agent 使用紀錄

## 需要使用者決定
1. 分支名稱 `exp/p3-baselines`、從 `origin/EDA` 分出，可以嗎？push 的時機？
2. fold 改用團隊的 URL 5-fold（P1 的回答分組停用）？
2b. ~~指標~~：已決定（12-18）5 欄主表 + 決策門檻，見上方。
3. eval（237）怎麼用：(a) 照 EDA 規定完全不評分；(b) **只在最後**報告 Task 1 的分數，並註明標籤來源；Task 2 不報。我建議 (b)。
4. GPU 預算約 7 小時，可以嗎？或者只重跑 SG-UniBuc（約 4.5 小時），AI@UMS 只保留 P2 的結果當補充？
