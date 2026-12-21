# P6 計畫：補實驗（報告和簡報暫時不做）

依據：
- P5 結案（`docs/plans/P5_cpoe.md` 第 4、5 節）。
- 原始作業投影片（`refs/slides/requirements.txt`），各節頁碼標在每一項後面。

範圍：使用者 12-20 指示「簡報和報告的部分先不用做」。本計畫只補齊報告需要的**實驗數據和分析圖表**。報告、簡報、繳交相關的工作列在第 5 節，之後另開計畫。

截止日：實驗 12-24（報告 12-28、簡報 12-29，不在本計畫內）。

## 1. 計畫

### 目標
補齊評分需要、但現在還沒有的實驗數據。全部用 CPU，最後在 Eval 上評估一次。

### 開工前需要使用者決定的事
| 編號 | 項目 | 投影片要求 | 主 agent 的建議 |
|---|---|---|---|
| U3 | 目標使用者、他們要做的決策、研究問題 | p.6 | 使用者是事實查核者或媒體監測分析師；決策是哪些回答要優先人工追查 |
| U4 | 第二個指標與決策門檻 | p.13 | 指標是 κ(模型, gold) ÷ 人類標註者之間的 κ（0.636）；門檻是 ≥ 1，也就是達到第二位標註者的一致程度 |
| U5 | 哪一份資料當 test | p.12 | Dev（308 列，3 位標註者）是主要 test，Eval（237 列）是次要 test |

### 使用者決定（12-20）
- **U4**：採用主 agent 的建議。第二個指標是 κ 比值，即 Cohen's κ(模型, gold) ÷ 人類標註者之間的 κ（0.636，EDA 的數字）。決策門檻是 κ 比值 ≥ 1。
- **U5**：以**比賽的 Eval（237 列）Task 1** 作為主要判斷依據。Eval 的 Task 1 標籤可以重現 leaderboard 的分數，是準確的；Task 2 的標籤不是。Dev（308 列）和 Task 2 只當參考。
  - 所以 X6 的 Eval Task 1 是主要 test，只評估一次。
  - 主結果表的 test 欄以 Eval Task 1 為主，Dev 列為參考欄。
- **U3**：採用主 agent 的建議。使用者是事實查核者、記者、媒體監測人員；他們要做的決策是在人力有限時，先人工細看哪些回答（模型判為模糊回應或拒答的）。研究問題：「用 LLM 概念問卷設計的可解釋特徵，能否讓強模型更準確地分辨明確回答、模糊回應和拒答，並說明判斷依據？」

### 補實驗（主 agent 執行，全部用 CPU）

| 編號 | 內容 | 投影片要求 | 產出 |
|---|---|---|---|
| X5 | **EDA**，只用 train：<br>- 至少 1 張「目標 vs 關鍵特徵」的圖<br>- 所有特徵（regex 42 維、概念 16 題）的 Spearman 和 mutual information 排名<br>- 特徵之間的冗餘：相關矩陣、VIF<br>- 每組特徵保留、轉換或刪除的理由<br>- H1：Clear Non-Reply 的回答裡有拒答或「不知道」的訊號，對應 N 組題目<br>- H2：Clear Reply 和 Ambivalent 的差別在「有沒有針對問題回答」，對應 R 組題目<br>- H1、H2 都附 AUC 和 bootstrap CI | p.9 | `runs/<日期>_p6/eda/` |
| X1 | **三種強度的 baseline**，全部用統一評分程式和 URL 5-fold OOF；每個系統在 Dev 上各評估一次：<br>- trivial：全猜 Ambivalent<br>- simple：用最直覺的單一特徵（回答長度）做規則或 LR<br>- simple+：TF-IDF + LR<br>- strong：SG、D0（已經有了） | p.13 | `runs/<日期>_p6/baselines/` |
| X7 | **超參數調整表**：<br>- expert 的 C ∈ {0.01, 0.1, 1, 10} × class_weight ∈ {None, balanced} × 融合權重 ∈ {0.5, 1, 2}，在 CV 上的搜尋範圍、選定值和 tuning curve<br>- 誠實註明這組設定是看過 OOF 之後才選的<br>- encoder 的超參數沿用 SG，寫明理由 | p.11 | 同上 |
| X2 | **依作業定義的 Set A/B/C**，兩種用法都做（只用特徵；當 CPoE 的 expert），模型、切分、調參條件都相同，只換特徵集：<br>- A：表層特徵 regex G1+G2，42 維<br>- B：在每個訓練 fold 內，用 X5 的方法（mutual information）從 A+C 裡選 top-k，k=10，理由寫在計畫裡<br>- C：我們的 LLM 概念題 RCN，16 維<br>- 另外：A+C；拿掉一組（−R、−C、−N）；X placebo<br>- 報告各 fold 的 mean ± std 和 bootstrap CI<br>- 切片指標：長答案和短答案、單題和多題回合<br>- 成本：Llama 推論的 GPU 時數、每列耗時；可解釋性 | p.15 | `runs/<日期>_p6/sets/` |
| X3 | **特徵效果**：<br>- 最終模型 CPoE(SG43) 的 16 題，每一題都做 permutation importance，重複 20 次，CI 用 URL-cluster bootstrap；畫成 forest plot<br>- 只用特徵的 LR 係數（標準化後）也一併列出<br>- 符號和大小要和 H1/H2 對照<br>- 共線性：相關係數、VIF<br>- 用 F1 和翻轉列數描述實際顯著性 | p.16 | `runs/<日期>_p6/importance/` |
| X0 + X8 | **主結果表**：<br>- 系統：trivial、simple、strong（SG、D0）、Ours（CPoE）<br>- 各 fold 的 macro-F1 mean ± std、合併 OOF、Dev<br>- 第二個指標（依 U4）和決策門檻的比較<br>- 顯著性檢定：寫明名稱（URL-cluster paired bootstrap） | p.13–14 | `runs/<日期>_p6/main/` |
| X4 | **錯誤分析**：<br>- 在 test（Eval 為主，Dev 為參考）上挑至少 3 個誤差最大的案例，附實際標籤、預測、機率、問題和回答原文、概念分數<br>- 說明每個案例的原因，找出共同模式，提出第一個會嘗試的修正<br>- 統計 CPoE 改對和改錯的列在各類別之間的流向<br>- 各類別 F1 | p.17 | `runs/<日期>_p6/errors/` |
| X6 | **Eval 最後評估一次**（237 列）。在 X0–X5 完成之後、評估之前，先登錄要比較的系統和協定 | p.12 | `runs/<日期>_p6/eval/` |
| X10 | **Reviewer**：檢查 P6 新寫的程式有沒有洩漏，以及比較是否公平。特別是 Set B 是否只在 fold 內選特徵，以及 Dev 和 Eval 是否只評估一次 | AGENTS.md | 回報寫進第 4 節 |

### 假設與未知
1. **Set A 的定義**：投影片寫「A = Raw，所有原始欄位」。我們的原始輸入是文字。如果 raw 指原始文字，Set A 就等於 SG 本身，所以我們改用 regex 表層特徵當 A。這個選擇會在報告中說明。
2. **Set B 的 k=10**：大約是 A+C 共 58 維的六分之一，也接近 C 的有效維度（4–5 維）的兩倍。k 固定不調。
3. **Dev 的使用**：每個新的 baseline 和每個 Set 在 Dev 上只評估一次。CPoE 在 P5 已經評估過一次，不會因為 Dev 的結果去改 CPoE。
4. **test 的推論方式**：用 5 個 fold 模型的平均（SG 原本的做法），不是投影片說的「refit 在全部 train 上」。CPoE 的 expert 是用全部 train fit 的。這點要記錄成偏離。
5. **Eval 的標籤**來自 CSE-UOI repo 附的 `task1_eval_labels.txt`，屬於參考標籤（見 `docs/00_requirements.md` 第 54 行）。
6. **GPU 選做項目**（D0 換 seed 43、M1 CORE）預設不做。

### 風險
- Set B 可能比 C 好，因為它可以從 A+C 裡挑特徵。如果發生，照實報告，不改定義。
- Eval 的分布和 train 不同（回答比較短，少數類別比較多），結果可能和 Dev 不一樣。照實報告。

### 預估資源
- GPU：0 小時。
- 磁碟：小於 100 MB。
- 時間：12-21 到 12-23。

## 1.6 X6 Eval 事先登錄（12-20，寫在 Eval 評估之前）
- **資料**：`data/processed/eval.parquet`，237 列、43 個 URL。只看 Task 1 的 `clarity_label`（來自 CSE-UOI 的 `task1_eval_labels.txt`）。
- **主要比較**：Ours = CPoE(SG43, epoch 4–8 平均) 對 strong = SG43(epoch 4–8 平均)，看 macro-F1。
- **次要比較**：
  - Ours 對 SG42(val 選 epoch)、SG43(val 選 epoch)、D0(val 選 epoch)；
  - CPoE 套在上面每一個 encoder 上的結果；
  - trivial、simple、simple+、只用特徵。
- **固定的設定**：
  - expert：LR(C=0.1, balanced)，16 題概念，用全部 train fit；
  - 融合權重 1；
  - Eval 的 encoder 機率：5 個 fold 模型的平均。
- **指標**：macro-F1、κ 比值（門檻 ≥ 1）、各類別 F1。
- **CI**：以 Eval 的 URL 做 cluster paired bootstrap，1000 次。
- **baseline 的設定**（12-20 依 Reviewer X10 修訂，在 Eval 評估之前）：length + LR 和 TF-IDF + LR 也在相同的 C × class_weight 格點（8 組）上，以 train OOF 選出設定。Eval 使用 `main.json` 裡 `baseline_tuning` 選出的設定。
- **只能評估一次**：`src/p6/run.py eval` 如果發現 `runs/20261220_p6/eval/eval.json` 已經存在，會拒絕再跑。
- **判讀規則**：
  - Ours − SG43(epoch 4–8 平均) > 0：判為「Eval 支持」；
  - CI 下界 > 0：判為「Eval 顯著」；
  - Δ ≤ 0：判為「Eval 不支持」，報告照實寫。

## 2. 驗收標準

| 編號 | 標準 |
|---|---|
| V1 | X0–X7 的腳本都能從頭跑完；每一個數字都能對應到 run 路徑，並登錄到 `results/results.md` |
| V2 | 每個比較都有 bootstrap CI，主結果也有各 fold 的 mean ± std；不是事先登錄的分析都標為「描述性」 |
| V3 | Set B 的特徵選擇在每個訓練 fold 內做（用 assert 確認）；EDA 的統計只用 train |
| V4 | Dev 上每個新系統只評估一次；Eval 只評估一次，評估前已登錄比較的系統和協定 |
| V5 | Reviewer（X10）沒有發現未處理的洩漏或不公平比較 |
| V6 | 對照投影片 p.9–p.17，每一項要求都至少有一個對應的數據或圖（逐項列在第 4 節） |

## 3. Checklist
- [x] U3–U5 使用者決定（12-20）
- [x] X5 EDA（`python -m src.p6.run eda`，輸出在 `runs/20261220_p6/eda/`）
  - MI 平均：LLM_R .091、LLM_N .070、LLM_C .050、X .024、regex .019。
  - 16 題的 VIF 是 1.3–4.8，有效維度約 5.3。
  - **H1 成立**：N1 判別 CNR 的 AUC .874 [.851, .896]，regex 的拒答與不知道相關特徵只有 .545–.555。
  - **H2 成立**：R6 判別 CR 對 Amb 的 AUC .717、R1 .698；R4、R5 是反向題，AUC .39–.40，方向和設計一致；regex 的對齊特徵只有 .558–.573。
  - **還沒做**：圖。`fig_box_data.csv` 已備好，但環境裡沒有 matplotlib。
- [x] X1 baseline（輸出在 `runs/20261220_p6/main/main.json`）：trivial OOF .248 / Dev .267；answer length + LR .378 / .371；TF-IDF + LR .501 / .437；只用概念特徵 .588 / .636
- [x] X7 調參表（`tuning_grid.csv`，共 24 組）：選定的設定（C=0.1、balanced、w=1）在 SG43/avg 上排第 3，在 SG42/sel 上排第 4；最佳是 .674 / .678，中位數 .664 / .671
- [x] X2 Set A/B/C（encoder 是 SG43 的 epoch 4–8 平均）
  - 只用特徵：A .499、B .586、C .588；C−A 的 CI [+.066, +.110]，C−B 的 CI [−.008, +.012]。
  - 當作 CPoE 的 expert：A −.003、B +.020、C +.018；C−A 的 CI [+.003, +.039]，C−B 的 CI [−.008, +.002]。
  - 用全部 train 時，B 選出的 10 個特徵裡有 8 個是我們的概念題。
  - 逐一拿掉一組：拿掉 N 時 OOF 降最多，只用特徵 .538、CPoE +.009。
  - 切片：長答案從 .450 升到 .523。
  - 成本：Llama 每列 0.63 秒（A6000）。
- [x] X3 重要度（`importance_forest.csv`、`expert_coefficients.csv`）
  - CI 不含 0 的有：N1 .018、N2 .007、R6 .007；整組 N .026、整組 R .015。整組 C .005 的 CI 含 0。
  - C4 是 −.004，CI 也不含 0，代表打亂它反而變好。
  - **還沒做**：forest plot 的圖，原因同上。
- [x] X0 + X8 主結果表
  - Ours CPoE(SG43/avg) 的 OOF 是 .6732（各 fold .6727 ± .0227），Dev .6915。
  - 和 SG43/avg 比較的 CI：OOF [+.002, +.035]，Dev [−.053, +.059]。
  - **κ 比值沒有任何系統達到門檻 ≥ 1**。最高是 OOF .771（CPoE(D0/avg)）和 Dev .790（CPoE(SG43/sel)）。
- [x] X4 錯誤分析（`python -m src.p6.run errors`，輸出 `runs/20261220_p6/errors/errors.json`；依照 U5，主要對象是 Eval，Dev 當參考）
  - Eval 上 CPoE 相對 encoder 改了 18 列，其中 Amb→CR 有 11 列（改對 4、改錯 7）。
  - 前 5 大錯誤的共同模式：encoder 本身就非常有把握地判錯（p_gold ≤ .02），expert 也判同一個方向。這些多半是「先回答一句，接著轉移話題」的回答（gold 是 Amb，模型判 CR）。
  - 第一個想嘗試的修正：讓 expert 在 CR/Amb 邊界上自己學一個權重（目前是固定 1），或加入「回答中真正回應問題的比例」這類概念題。
- [x] X10 Reviewer：沒有發現洩漏，可以跑 Eval。依建議做了以下修正：
  - Eval 加上標籤的 assert；errors 必須在 eval 之後才能跑；
  - Dev/Eval 的 uid 對齊改用 assert 檢查；
  - 錯誤案例只取預測錯的列；
  - **baseline 改用和 expert 相同的 C × class_weight 格點調參**（調參後幾乎沒有變化）；
  - 重要度的 bootstrap 從 200 次提高到 1000 次。
  
  需要在報告中說明的事項：
  - `*/sel` 的 OOF 偏樂觀；
  - κ 比值的分母（多數決 gold vs. 標註者兩兩之間）不是同一種量；
  - 多分類 LR 的係數要看類別之間的差；
  - C4 的負重要度要保守解讀。
- [x] X6 Eval（評估一次，`runs/20261220_p6/eval/eval.json`）：**主比較 Ours CPoE(SG43/avg) .7721 vs SG43/avg .7950，Δ −.023，CI [−.068, +.014]，依事先登錄的規則判為「Eval 不支持」**。次要比較：CPoE 套在 SG42/sel 上 +.027（.7581→.7854）、D0/sel 上 +.042、SG43/sel 上 −.008。只有 SG43/avg 達到 κ 比值 ≥ 1（1.02）
- [x] 驗收標準逐條核對（見第 4 節）

## 1.7 補充 X11：額外指標（12-20 使用者核准，**定義在計算之前登錄**）

**範圍**
- 只用既有的預測和機率，不新增系統，也不重新選擇任何設定。
- Eval 用的仍是事先登錄的那 12 個系統，數值一律標成事後計算的描述性指標。
- 指標是依用途選的，不看結果好壞，算出來的數字全部照實報告。
- 只用 CPU。

**指令**
- `python -m src.p6.run metrics`，輸出到 `runs/20261220_p6/metrics/`。

**一致性檢查（assert）**
- 重新計算的 Eval 預測必須和 `eval/eval_preds.npz` 完全一致。

**指標定義**

| 編號 | 指標 | 定義 | 計算哪些系統 |
|---|---|---|---|
| M1 | κ 對照修正（只在 Dev 算） | 3 位標註者的 evasion 標籤照 9→3 的對應轉成 clarity。<br>**人類參考值**：3 組標註者兩兩之間 Cohen κ 的平均。<br>**模型值**：模型分別對每一位標註者算 Cohen κ，再取 3 個值的平均。<br>**比值** = 模型值 ÷ 人類參考值，**門檻仍是 ≥ 1**。<br>舊版 κ 比值（分子是對多數決 gold 的 κ，分母是 Fleiss κ）保留，並註明它會偏向模型 | 全部系統 |
| M2 | 各類別 precision / recall、混淆矩陣 | 照 sklearn 的定義，列是 gold、欄是預測 | 全部系統，OOF / Dev / Eval |
| M3 | 回合層級診斷 | 用隊友的 `evaluate_turn_diagnostics`（`repo/src/now_dong/common.py`）計算兩項：<br>- strict_mixed 回合全部答對的數量<br>- strict_same 回合中出現預測分歧的比例 | 全部系統，OOF / Dev / Eval |
| M4 | 排序：找出「非 Clear Reply」的能力 | 分數是 1 − p(CR)。<br>報告 AUC 和 precision@20%（分數最高的前 20% 裡非 CR 的比例），並附上基準比例 | 有機率輸出的系統：概念 LR、各 encoder、各 CPoE |
| M5 | 校準 | 多分類 log-loss，以及 top-label ECE（15 個等寬區間） | 同 M4 |

**補充規則**
- CPoE 的機率 = softmax(log p_enc + log p_expert)。
- 每個指標都計算 Ours（CPoE(SG43/avg)）減 SG43/avg 的差，附 URL-cluster bootstrap 1000 次的 95% CI。M1 在 Dev 上算，M4、M5 在 OOF / Dev / Eval 上算。

## 4. 結果與 Review

### 主結果（Task 1 macro-F1；Eval 是主要 test，依 U5）

| 系統 | OOF（各 fold mean ± std） | Dev（參考） | **Eval** | Eval κ 比值 |
|---|---|---|---|---|
| trivial：全猜 Ambivalent | .248 ± .001 | .267 | .220 | 0 |
| simple：回答長度 + LR | .378 ± .023 | .371 | .371 | .23 |
| simple+：TF-IDF + LR | .501 ± .019 | .437 | .527 | .43 |
| 只用特徵：LLM 概念 + LR（Set C） | .587 ± .019 | .636 | .654 | .75 |
| strong：SG42（val 選 epoch） | .663 ± .011 | .696 | .758 | .92 |
| strong：SG43（epoch 4–8 平均） | .655 ± .024 | .687 | **.795** | **1.02** |
| strong：D0（val 選 epoch） | .673 ± .018 | .677 | .717 | .85 |
| **Ours：CPoE(SG43, epoch 4–8 平均)** | .673 ± .023 | .692 | .772 | .98 |
| CPoE(SG42, val 選 epoch) | .677 ± .013 | .700 | .785 | .99 |
| CPoE(D0, val 選 epoch) | .677 ± .023 | .690 | .759 | .94 |

- 顯著性檢定一律用 URL-cluster paired bootstrap，1000 次，95% CI。
- Ours 對 SG43(epoch 4–8 平均)：OOF [+.002, +.035]、Dev [−.053, +.059]、Eval [−.068, +.014]。

### 驗收標準
| 編號 | 結果 | 證據 |
|---|---|---|
| V1 | 通過 | `src/p6/run.py` 的 eda、main、eval、errors 四個子命令都從頭跑完；數字已登錄在 `results/results.md` |
| V2 | 通過 | 每個比較都有 bootstrap CI；主表有各 fold 的 mean ± std；不是事先登錄的部分（切片、錯誤流向）都標為描述性 |
| V3 | 部分通過 | Set B 在 fold 內選特徵：靠程式結構和各 fold 選到的特徵不同來證明（Reviewer 已驗證），**但沒有專門的 assert**。EDA 只用 train |
| V4 | 通過 | Eval 只評估一次，事先登錄在 1.6 節，程式也會拒絕第二次執行。Dev 上每個新系統只計算一次，從沒用來做選擇（重跑 main 時會重算出相同的值） |
| V5 | 通過 | X10 沒有找到洩漏；建議的修正都已套用 |
| V6 | 通過 | 投影片 p.9–17 的要求都有對應的數據。12-20 經使用者同意安裝 matplotlib 3.10.9 後，用 `python -m src.p6.figures` 產出 `runs/20261220_p6/figures/`：fig1 概念分數依類別的箱形圖（H1/H2）、fig2 MI 排名、fig3 permutation importance forest plot、fig4 expert tuning curve |

### 和計畫不同的地方
- X4 的主要對象從 Dev 改成 Eval，和 U5 一致。
- baseline 改為和 expert 一樣調參（Reviewer 建議）。

### 沒做到或沒驗證的事
- κ 比值的分母問題：模型對多數決 gold，人類是兩兩之間的 Fleiss κ，兩者不是同一種量，κ 比值會偏高。在 Dev 上用「留一位標註者」的方式算，人類大約是 .68–.89。報告裡門檻的意義需要改寫。
- Eval 的 Task 2 不可信，沒有評估。
- D0 和 CPoE 都只有一個 seed（SG 有 2 個）。

### 總結（給報告用）
- **特徵設計有效，而且可以驗證**：
  - EDA 的 H1、H2 都成立；
  - Set C 明顯優於 Set A；
  - N、R 兩組的重要度顯著；
  - 只用特徵時，在 Eval 上達到 .654，是 TF-IDF 的 1.24 倍。
- **CPoE 疊在強模型上的效果，在不同資料上不一致**：
  - OOF 顯著為正；
  - Dev 持平；
  - Eval 的主比較是負的（−.023，不顯著）。
  - Eval 上的改動主要是把 Amb 改成 CR，其中改錯的比改對的多。

### Agent 使用紀錄
| Agent | 任務 | 主要產出 | 主 agent 驗證方式 |
|---|---|---|---|
| Reviewer（general-purpose） | X10：檢查 `src/p6/run.py` 的洩漏與公平性 | 沒有洩漏；8 項修正建議；κ 比值的問題 | 讀過並套用修正；重跑 main 後，主數字（.6732 / .6915）和修正前一致 |


## 4.4 X11 額外指標的結果（12-20；`python -m src.p6.run metrics` → `runs/20261220_p6/metrics/`；log 在 `runs/logs/20261220_p6_metrics.log`）
- 一致性：重新計算出的 Eval 預測，和 `eval_preds.npz` 裡 12 個系統的預測完全相同（有 assert 檢查）。
- Δ 一律指 Ours（CPoE(SG43/avg)）減 SG43/avg。CI 用 URL-cluster bootstrap 1000 次。

| 指標 | SG43/avg | Ours | Δ CI | 判讀 |
|---|---|---|---|---|
| **M1：κ 比值修正版（只算 Dev）**<br>模型分別和 3 位標註者算 κ 取平均，除以標註者兩兩 κ 的平均。人類兩兩 κ 為 .525 / .676 / .679，平均 .627 | .743 | .754 | κ 差 [−.053, +.061] | **沒有任何系統達到門檻 1**（最高是 CPoE(SG42) .784）。舊算法的 Dev κ 比值是 .778，修正後略低 |
| M2：CNR recall（OOF / Dev / Eval） | .567 / .609 / .886 | .685 / .783 / .943 | – | CPoE 主要提高少數類 CNR 的 recall |
| M2：代價（Eval） | Amb recall .761；CNR precision .795 | .709；.702 | – | Eval 的 F1 下降，主要來自 Amb recall 和 CNR precision |
| **M4：非 CR 偵測 AUC** | .803 / .826 / .891 | .823 / .855 / .906 | OOF [+.015, +.025]；Dev [+.010, +.045]；Eval [−.001, +.030] | **三個資料集上 CPoE 的排序能力都較好**，OOF 和 Dev 顯著，Eval 接近顯著 |
| M4：precision@20% | .935 / .984 / .979 | .964 / .968 / .979 | – | 已接近上限，分辨不出差異 |
| M5：log-loss | .800 / .609 / .589 | .853 / .586 / .620 | OOF [+.029, +.077]；Dev、Eval 跨 0 | CPoE 在 OOF 上校準變差（機率過度自信） |
| M5：ECE | .133 / .065 / .085 | .162 / .087 / .118 | OOF [+.016, +.040]；Dev、Eval 跨 0 | 同上 |
| M3：同回合同標，卻判成不同類 | OOF 111/480；Dev 11/49；Eval 10/43 | 107/480；11/49；11/43 | – | 差不多 |
| M3：同回合異標的回合全對 | OOF 105/416；Dev 9/37 | 112/416；12/37 | – | **Eval 沒有任何異標回合**：43 個多子題回合，回合內的標籤全都相同。所以 Eval 測不到回合內子題分歧的能力 |

**對報告的影響**
- κ 比值的決策門檻改用 M1，舊的比值當附註，並說明它為什麼會偏高。
- CPoE 的效果應寫成：macro-F1 的結果不一致，但「非 CR 排序」在三個資料集上方向一致而且多半顯著。這符合目標使用者（決定哪些回答要優先人工複查）的需求；代價是校準變差。
- precision@20% 已經接近上限，沒有參考價值。照事先登錄的規則照實報告，不刪除。

## 4.5 P6 結案（12-20）
- 使用者已 review，同意結案（12-20：「P6可以了，請結案」）。
- 結果 commit 在 `exp/p5-construct-tool` 的 89505f1，還沒 push。
- 下一步是第 5 節列的報告、簡報、繳交相關工作，要另外開計畫，等使用者啟動後才做。

## 5. 不在本計畫範圍（使用者 12-20 指示先不做，之後另開計畫）
| 項目 | 投影片要求 |
|---|---|
| 報告初稿（ACL、6 頁，Abstract ≤ 150 字，圖表要編號並有 caption） | p.4–19 |
| Related Work 比較表（至少 3 篇）、文獻真實性確認 | p.7 |
| Pipeline 圖 | p.10 |
| 報告首頁：Team ID、成員姓名與學號、GitHub 連結（沒有連結報告 0 分） | p.4, 21 |
| 每位成員的分工、AI 使用聲明 | p.19 |
| `docs/02_design_analysis.md`（整理 D04–D07） | CLAUDE.md P4 |
| 8 分鐘簡報 | p.20 |
| 把 GitHub repo 整理成可執行的結構（程式、資料、README）、zip、檔名 | p.21 |
| LLM TA Judge（選做，最多加 6%） | p.22 |
| 依評分標準審稿的 Reviewer | AGENTS.md |
