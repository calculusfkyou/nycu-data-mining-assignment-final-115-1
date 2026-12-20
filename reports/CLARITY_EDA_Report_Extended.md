# CLARITY 政治人物迴避偵測｜延伸假說驗證與特徵實證報告（EDA 延伸篇）

> **文件定位**：本報告為主報告 [`CLARITY_EDA_Report.md`](./CLARITY_EDA_Report.md) 之延伸實驗篇（摘要見 [`CLARITY_EDA_Summary_1Page.md`](./CLARITY_EDA_Summary_1Page.md)），聚焦**非傳統語言線索的統計檢定**與**嚴格防洩漏的特徵階梯消融**。  
> **資料規範與防洩漏**：所有特徵與模型均嚴格遵守 [`outputs/handoff/column_whitelist.json`](../outputs/handoff/column_whitelist.json)（僅使用 `question`、`interview_answer`、`interview_question`，零元資料洩漏），並沿用固定 URL 5-Fold 切分 [`outputs/handoff/folds_url_5fold.csv`](../outputs/handoff/folds_url_5fold.csv)。  
> **核心問題**：在不依賴微調語言模型的情況下，單靠「標點符號、開頭前幾詞、資訊理論壓縮率（Gzip / NCD）、顯著詞彙對數勝算（Log-Odds）、同回合兄弟子題詞彙競爭」等可解釋線索，能為政治人物迴避偵測帶來多少可量化的訊號與基準提升？

---

## 一、15 項延伸假設檢驗記分板（Train `3,448` / Dev `308` / Eval `237`）

| # | 假設名稱與檢驗內容 | 實測關鍵指標（Train） | Dev 複現 / Eval 分布 | 檢定結論 |
|---|---|---|---|---|
| **H1** | **反問句 (`?`) 兩項條件分開檢視**：(a) 任意位置含 `?`；(b) 首句就是 `?` | (a) 任意 `?`：`Clear Non-Reply = 12.95%` vs `8.58%`（`p=4.62e-5`）；`Clarification` **2.18×**；(b) 首句 `?`：`Non-Reply = 33.94%`（3.3×） | (a) **Dev 方向反轉**：`3.64%` vs `9.60%`；(b) 首句 `?` Dev 僅 `n=17`（`23.53%`）；Eval 含 `?` **21.52%** | **⚠️ 混合（Dev 反轉）** |
| **H2** | **破折號停頓 (`--` / `—`)**：語句斷續、`-- >= 2` 與閃躲/模糊回應相關 | `-- >= 2` 者 `Ambivalent = 63.60%`（`p=1.28e-9`）；`dash_density` Kruskal `p=2.17e-12` | Dev `70.59%`；Eval `27.43%` | **✅ 證實** |
| **H3** | **逐字稿舞台指示 (`[Laughter]` / `[Inaudible]`)**：旁白標籤能否指示迴避或聽不清 | `Laughter -> Clear = 33.33%`（`p=1.0`）；`Inaudible -> Non-Reply = 4.44%`（`p=0.318`） | Eval 含括號 **34.60%** | **❌ 未通過** |
| **H4** | **空白前綴與提問包裝 (`leading_ws` / `Inquiring...`)**：資料前處理痕跡與跨集飄移 | `question` 開頭多空白：Train **21.4%** | Dev **11.4%** → Eval **0.0%** | **⚠️ 實證飄移** |
| **H5** | **開頭前三個字訊號 (`Yes/No` vs `Well/Look` vs `I don't/What`)** | `Yes/No/Sure` 開頭 → `Clear Reply = 55.14%`（**1.81×**, `p=9.59e-43`）；`I don't/What` → `Non-Reply` **3.27×** | Dev：`Yes/No` `47.62%`、`I don't/What` **4.46×**；Eval `Yes/No` **21.1%** | **✅ 證實（強訊號）** |
| **H6** | **單字 / Bigram 顯著詞彙掃描（Monroe Log-Odds）** *(無正式檢定)* | `Non-Reply` #1 顯著詞：`don't_know`（`z=10.6`）、`i_don't`（`z=8.7`）、`i'm_not`（`z=8.4`）；`Clear` #1：`yes`（`z=8.8`）、`no_i`（`z=6.1`） | Top 45 顯著詞 Dev 同向比例 **48.9% (22/45)**；未執行正式 p-value 檢定 | **📊 描述性探索（無檢定）** |
| **H7** | **代名詞指涉轉移 (`I/we/they/you`)** | `they_rate` Kruskal `H=102.60`（`p=5.26e-23`），`Non-Reply` 明顯少談 `they` 而多用 `I / you` | 與特徵重要度第 5、6 名 (`i_rate`, `you_rate`) 吻合 | **✅ 證實** |
| **H8** | **結束語離場訊號 (`thank you` / `next` 在最後 15 詞)**：草草結束話題是否代表拒答 | Train `n=604` 僅 `8.77%` Non-Reply（低於基準 `10.32%`，`p=0.192`） | Dev `2.27%`；僅為禮貌收尾 | **❌ 未通過** |
| **H9** | **問答承諾落差與模態閃躲詞 (`would/could/hope` vs `will/did`)** | `hedge_rate` `p=6.01e-5`；Yes/No 問句配極性詞開頭 → `Clear = 33.4%`（`p=0.016`） | 單靠「缺數字」在 `HowMany` 題太稀疏 (`p=0.943`) | **✅ 部分證實** |
| **H10** | **Gzip 壓縮率 & 最小句間 NCD（無參數資訊理論偵測器）** | `gz_ratio_a` Kruskal **`H=202.72`**（**`p=9.54e-45`**）；`min_sent_NCD` `H=23.89`（`p=6.48e-6`） | Dev `min_sent_NCD` 複現 `H=10.4` | **✅ 強證實** |
| **H11** | **首因效應 vs 近因效應 (Primacy vs Recency)** *(受同分順序影響)* | 字面唯一定位子集（`n=327` 回合）：首題 `30.28%` vs 尾題 `26.91%`（差 `+3.36` pp，95% URL-bootstrap `[-2.64, +9.62]`）；原同分順序差 `7.81` pp、反轉順序降至 `2.12` pp | Dev 字面唯一（`n=25`）：`16.00%` vs `8.00%`；不具統計顯著性，僅保留為待驗證假說 | **⚠️ 未證實（受同分順序影響）** |
| **H12** | **同回合子題詞彙競爭 (`strict_mixed` 事後切片)**：同一回答底下詞彙重疊度較高者 | 等權重去平手（Train `n=357` 回合）：重疊度冠軍 `Clear Reply = 51.54%` vs 輸家 `32.26%`（逐列 `46.94%` vs `32.66%`） | Dev 等權重去平手（`n=32`）：**`60.42%` vs `28.12%`**；註：`strict_mixed` 屬事後已知異標切片，推論時無法預知 | **✅ 事後切片證實** |
| **H13** | **資料集法醫鑑識（僅診斷用，建模嚴格排除）** | **總統 × 標籤列聯表** `p=7.44e-11`；**標註者 `85/86/89` × 標籤** `p=5.57e-10`；14 項純風格特徵猜總統 5-fold Acc = `56.3%`（對照多數類基準 **`38.4%`**，未另對分類器做檢定） | 證明資料有強烈個人風格與標註者寬嚴差 | **🔍 診斷證實** |
| **H14** | **回答/提問冗長比例 (`filibuster_ratio = len_a / len_iq`)** | `H=148.54`（`p=5.55e-33`）：`Non-Reply` 均值僅 `3.92` vs `Clear` `7.08` | 為 L2 LGBM **第 2 重要特徵** | **✅ 證實** |
| **H15** | **Dev 三標註者原始細類（9 類）分歧鑑識 (`183/308`)** | 原始 9 類標註分歧最大相關特徵為**回答長度 `len_a`**：三人全同意平均 **270.6 詞** vs 分歧平均 **377.4 詞**（`p=0.00075`） | 越長越容易讓三個標註者細類意見分裂 | **✅ 證實** |

---

## 二、從極簡特徵到多視角與巢狀疊加模型階梯（URL 5-Fold OOF + Dev 308）

嚴格使用固定 5-Fold（`outputs/handoff/folds_url_5fold.csv`）與 5,000-URL Paired Bootstrap 95% CI（對照基準為**本系列 `Baseline_TFIDF+5Basic`**；另有主報告原版基準 `0.5073` OOF / `0.4849` Dev，兩者 TF-IDF 設定、長度轉換與重疊率分母不同）：

| 模型階梯 | Train OOF Macro-F1 | OOF $\Delta$ vs Branch Baseline (95% CI) | `strict_mixed` 全對 (416) | `strict_same` 誤分歧 (480) | Dev Macro-F1 (308) | Dev `strict_mixed` (37) |
|---|---:|---|---:|---:|---:|---:|
| `EDA_Orig_TFIDF+5Basic` *(主報告原版基準參考)* | **0.5073** | *(跨版本基準)* | 60/416 (14.4%) | 156/480 (32.5%) | **0.4849** | 8/37 (21.6%) |
| `Baseline_TFIDF+5Basic` *(本階梯基準)* | **0.5094** | `+0.0000` (ref) | 50/416 (12.0%) | 147/480 (30.6%) | **0.5257** | 8/37 (21.6%) |
| `L0_Caveman_First3Words+Qmark` *(極簡基準：僅前3詞+問號)* | **0.4726** | `-0.0368 [-0.0627, -0.0123]` | 0/416 (0.0%) | 0/480 (0.0%) | **0.4522** | 0/37 (0.0%) |
| `L1_ZeroVocab_LR` *(零詞彙！純標點/長度/gzip)* | **0.4370** | `-0.0723 [-0.0944, -0.0491]` | 35/416 (8.4%) | 121/480 (25.2%) | **0.3526** | 2/37 (5.4%) |
| `L1_ZeroVocab_LGBM` *(零詞彙 + 樹模型)* | **0.4556** | `-0.0538 [-0.0785, -0.0288]` | 41/416 (9.9%) | 152/480 (31.7%) | **0.4446** | 5/37 (13.5%) |
| `L2_NowDongZoo_LR` *(純 ~100 延伸語言特徵，無 TF-IDF)* | **0.4883** | `-0.0211 [-0.0433, +0.0019]` | 33/416 (7.9%) | 160/480 (33.3%) | **0.4477** | 3/37 (8.1%) |
| **`L2_NowDongZoo_LGBM`** *(純延伸語言特徵，無 TF-IDF)* | **0.5356** | **`+0.0262 [+0.0041, +0.0474]`** | 47/416 (11.3%) | 126/480 (26.2%) | **0.4956** | 4/37 (10.8%) |
| `L3a_MultiViewTFIDF+Zoo_LR3` *(C=0.6, 3類平衡)* | **0.5499** | **`+0.0405 [+0.0212, +0.0602]`** | 43/416 (10.3%) | 120/480 (25.0%) | **0.5145** | 3/37 (8.1%) |
| **`L3b_MultiViewTFIDF+Zoo_LR9to3`** *(C=0.8, 9類設3大類等權投影)* | **0.5509** | **`+0.0416 [+0.0196, +0.0634]`** | 51/416 (12.3%) | 126/480 (26.2%) | **0.5225** | 4/37 (10.8%) |
| `L4_Nested_TurnSiblingStacker_LR` *(巢狀無洩漏)* | **0.5214** | `+0.0120 [-0.0079, +0.0323]` | 57/416 (13.7%) | 158/480 (32.9%) | **0.4547** | 3/37 (8.1%) |
| `L4_Nested_TurnSiblingStacker_LGBM` *(巢狀無洩漏)* | **0.5373** | **`+0.0279 [+0.0070, +0.0493]`** | 55/416 (13.2%) | 150/480 (31.2%) | **0.4981** | 5/37 (13.5%) |
| `L4_Nested_TurnSiblingBlend` *(巢狀無洩漏)* | **0.5425** | **`+0.0331 [+0.0139, +0.0531]`** | **58/416 (13.9%)** | 147/480 (30.6%) | **0.5074** | **6/37 (16.2%)** |
| **`L4_Nested_TurnSiblingBlend+ThreshOpt`** *(巢狀無洩漏)* | **0.5532** | **`+0.0438 [+0.0225, +0.0643]`** | 46/416 (11.1%) | **121/480 (25.2%)** | **0.5326** | **6/37 (16.2%)** |

### 關鍵結論

1. **純延伸語言特徵與 GPU `RoBERTa-base` 點估計接近**：`L2_NowDongZoo_LGBM`（完全不用 TF-IDF 詞袋、也不用神經網路）在 Train 5-Fold OOF 拿到 **0.5356**，顯著超越 `Baseline_TFIDF+5Basic` (`0.5094`)；點估計與主報告在 GPU 微調的 `RoBERTa-base` (`0.5346`) 極為接近（差約 `0.001`），在未取得 RoBERTa 逐列預測做配對檢定前，不宣稱前者顯著超越。
2. **多視角詞袋 + 延伸特徵 + 9轉3投影衝到 `0.5509`**：`L3b_MultiViewTFIDF+Zoo_LR9to3` 把「問題詞+字元 n-gram」、「回答首20詞/尾20詞」與延伸特徵群結合，再用三大類等權 `9->3` 機率投影，OOF Macro-F1 來到 **`0.5509`**（`+0.0416`, 95% CI `[+0.0196, +0.0634]`）。註：`L3a` 與 `L3b` 除了 3 類 vs 9 類投影外，正則化參數亦分別為 `C=0.6` 與 `C=0.8`。
3. **L2 LightGBM 特徵重要度 Top 10（Gain）**：
   1. `a_qmark_density` (`5053.1`) — **回答問號密度（反客為主）**
   2. `filibuster_ratio` (`4043.8`) — **回答/整輪提問長度比**
   3. `a_starts_yesno` (`3778.6`) — **回答是否以 Yes/No/Sure 開頭**
   4. `all_overlap` (`3764.4`) — **QA 詞彙重疊**
   5. `i_rate` (`3699.0`) — **第一人稱單數 I/me/my 比例**
   6. `you_rate` (`3268.8`) — **第二人稱 you/your 比例**
   7. `cap_words_a` (`2808.4`) — **專有名詞大寫比例**
   8. `a_nonreply_first15` (`2480.2`) — **前 15 詞出現拒答/不知情片語**
   9. `a_commas_per_word` (`2221.1`) — **逗號密度**
   10. `certain_rate` (`2175.2`) — **確定性動詞比例**（緊追在後的還有 `gz_ratio_a` 第 14 名、`min_sent_ncd` 第 15 名、`a_dash_density` 第 16 名）
4. **為什麼 L4 巢狀兄弟競爭 Stacker 會呈現 Precision / Divergence Tradeoff？**  
   因為讓同回合的子題互相比對機率，雖然能把 `strict_mixed` 全對拉高到 `58/416 (13.9%)`（`L4_Nested_TurnSiblingBlend`，遠高於 RoBERTa-base 的 `3.85%`），但同時也會把原本應同標的 `strict_same`（480 回合）拆成不同類（誤分歧從 `26.2%` 升到 `30.6%`）；加上門檻調校後雖把誤分歧壓回 `25.2%`（`0.5532`），異標全對也隨之降回 `46/416 (11.1%)`。這正是後續建模需要把「該不該分開判（Divergence Gate）」與「哪一題答得比較好（Pairwise Ranking）」拆開研究的核心動機。

---

## 三、圖表與可重現檔案索引

![Monroe Log-Odds 顯著詞彙](../outputs/now_dong/figures/fig1_nuke_words_log_odds.png)
- `outputs/now_dong/figures/fig1_nuke_words_log_odds.png` — 三大類 Monroe Log-Odds Top-10 顯著單字與 Dev 複現標記

![開頭前幾詞與標點訊號 Lift](../outputs/now_dong/figures/fig2_first_words_and_punctuation.png)
- `outputs/now_dong/figures/fig2_first_words_and_punctuation.png` — 開頭前幾字、反問 `?`、破折號與結束語 Lift（Train vs Dev）

![同回合子題詞彙競爭與首因效應](../outputs/now_dong/figures/fig3_sibling_hunger_games.png)
- `outputs/now_dong/figures/fig3_sibling_hunger_games.png` — 同回合子題詞彙競爭與首因效應（First vs Last Sub-Q）

![資料集法醫 X 光診斷](../outputs/now_dong/figures/fig4_dataset_xray_forensics.png)
- `outputs/now_dong/figures/fig4_dataset_xray_forensics.png` — 資料集診斷：四位總統與三位標註者的迴避分布（僅診斷用）

![L0 至 L4 實驗階梯總覽](../outputs/now_dong/figures/fig5_absurd_experiment_ladder.png)
- `outputs/now_dong/figures/fig5_absurd_experiment_ladder.png` — L0 → L4 實驗階梯 Macro-F1 與子題區分率總覽

- 重現指令：
  ```bash
  python src/now_dong/hypothesis_lab.py
  python src/now_dong/experiment_ladder.py
  python src/now_dong/generate_now_dong_figures.py
  ```
