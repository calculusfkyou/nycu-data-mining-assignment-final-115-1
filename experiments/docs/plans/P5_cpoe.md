# P5 計畫：CPoE（Concept Product-of-Experts）驗證

依據：`docs/decisions/D07_method_direction.md`。使用者 12-20 核准撰寫本計畫，並依計畫進行訓練。

## 1. 計畫

### 目標
回答三個問題：
1. CPoE 在 SG 上的增益（探索期 +0.013），能不能在**沒看過的新訓練 run** 上重現？
2. 增益是否來自概念內容？用 placebo（X 組題目、打亂的 RCN）和「只做先驗校正」來對照。
3. Set A/B/C 的 ablation 與特徵重要度（作業要求）。

### 方法定義（12-20 事先登錄，之後不再改）
- **概念 expert**：
  - 用 Llama-3.1-8B 的 R/C/N 共 16 題概念分數（`runs/20261219_p5_concepts_llama31_8b/`）。
  - 分類器是 `StandardScaler` + `LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000)`，在每個 fold 的 outer-train 上 fit。
  - 測試 Dev 時，改用整個 train 來 fit。
- **融合方式**：`argmax( log p_enc + log p_expert )`，權重固定為 1，不調參。
- **encoder 機率的主協定**：epoch 4–8 的 val 機率平均（Dev 也一樣，用 5 個 fold 模型各自 epoch 4–8 的平均）。
  - 次協定：val 選 epoch（SG 原本的做法），以及固定 E=8。三種協定都要報告。
- **placebo**：
  - X 組 8 題，分類器設定相同；
  - 在 fold 內打亂的 RCN；
  - 只做先驗校正：乘上 1/train 類別頻率。
- **檢定**：URL-cluster 配對 bootstrap，重抽 1000 次，看 95% CI。

### 步驟

| 步驟 | 內容 | 資源 | 由誰做 |
|---|---|---|---|
| C0 | `src/enc/train.py` 加三個參數：`--backbone {deberta,roberta}`、`--seed`、每個 epoch 都存 Dev/Eval 的機率。deberta 的預設行為不變 | — | 主 agent |
| C0b | 冒煙測試：fold 2、limit 64、epoch 1 | GPU 0，約 5 分鐘 | 主 agent |
| **C1** | **SG seed 43 重跑**：roberta-large，使用 SG 配方，min_epochs=8，存每個 epoch 的機率 | GPU 0，約 4 小時（背景） | 主 agent |
| C2 | `src/enc/cpoe.py`：做 CPoE 和 placebo 的評估，產出 Set A/B/C ablation、分組重要度、錯誤分析表，資料用 SG42、D0、SG43 | CPU | 主 agent |
| C3 | Reviewer：檢查洩漏和比較是否公平（P5 必做） | 唯讀 | Reviewer agent |
| C4 | **M1 CORE**（訓練時融合）：**只有 C1 通過才做**，另外寫子計畫，交使用者確認 | GPU 3.6–7.2 小時 | 之後再決定 |
| C5 | Dev 只評估一次：在 C1–C3 都完成、且使用者確認後才做 | CPU | 主 agent |

### 會改動的檔案
- `src/enc/train.py`
- 新增 `src/enc/cpoe.py`
- 新增 `runs/<日期>_sg_s43/`、`model/checkpoints/enc/<日期>_sg_s43/`
- `results/results.md`
- 本計畫檔、`docs/STATUS.md`

### 假設與未知
1. **SG seed 43 的 seed 怎麼設**：每個 fold 用 `torch.manual_seed(43+fold)`，Trainer 的 seed 也是 `43+fold`。
   - SG 原版只在 import 時設一次 `manual_seed(42)`，Trainer 的 seed 是 `42+fold`，所以 seed 43 的 run 不是「只換 seed 的完全複製」。
   - 我們要的是「另一次獨立的 SG 訓練」，這個差異可以接受。
2. **SG42 沒有每個 epoch 的機率**，只能用「val 選 epoch」的協定。所以主協定下比較 SG，只能用 SG43。
3. **D0 沒有每個 epoch 的 Dev 機率**，Dev 上只能報告 val 選 epoch 的結果。
4. **min_epochs=8**：和 SG 原版不同（原版 patience 3 可能更早停）。這樣主協定所需的 epoch 4–8 才一定存在。val 選 epoch 的協定仍然從所有跑過的 epoch 裡挑。
5. **`balanced` 是看過 OOF 才定的**（D07 已記錄）。C1 和 Dev 是第一次在沒看過的資料上檢驗。

### 風險與備案
- GPU 0 有人來用：先暫停，回報使用者。
- 冒煙測試失敗：修好再開跑，不跳過冒煙測試。
- C1 沒通過：主張降級為「探索性、單一 run 的增益」，報告照實寫；不跑 C4。

### 預估資源
- GPU 約 4 小時（C1）。
- 磁碟：checkpoint 約 5 × 1.4 GB = 7 GB，放在 `model/checkpoints/enc/`，等使用者確認後再刪。

## 2. 驗收標準（C1 通過的定義，事先登錄）

| 編號 | 標準 | 判定 |
|---|---|---|
| A1 | SG43 跑完 5 個 fold，而且每個 fold 都有 ≥ 8 個 epoch 的 val、Dev、Eval 機率 | 檢查檔案 |
| A2 | 主協定下，**CPoE(SG43) − SG43 ≥ +0.005** | 數字 |
| A3 | 主協定下，CPoE(RCN) − CPoE(X) 的 95% CI 下界 > 0，而且 CPoE(RCN) − 只做先驗校正的 CI 下界 > 0 | bootstrap |
| A4 | SG43 val 選 epoch 的 OOF F1，和 SG42 的 0.6645 相差 ≤ 0.03（確認是同一個配方）。注意：SG43 設了 min_epochs=8，val 選 epoch 時是從更多 epoch 裡挑，所以會比 SG42 稍微樂觀（Reviewer C3） | 數字 |
| A5 | `cpoe.py` 從頭跑完不需要手動介入；附 assert 確認 fold 內 fit 時沒用到 val 列 | 執行 |

A2 和 A3 都通過，才能寫成「在新的訓練 run 上重現」。

## 3. Checklist
- [x] C0 `train.py` 加入 backbone、seed、每 epoch 的 Dev/Eval 機率（deberta 預設行為不變；修改前的版本備份在 scratchpad 的 train_before_cpoe.py）
- [x] C0b 冒煙測試通過：`runs/20261220_sg_s43_smoke/`，fold 2、limit 64、2 個 epoch。所有陣列的形狀都正確；best epoch 的 epoch_c、epoch_dev_c、epoch_eval_c 和重新載入的 val_c、dev_c、eval_c 相差 ≤ 0.019（bf16 誤差）
- [x] 開跑前確認 GPU 0 沒有人在用：12-20 GPU 0 用量 26 MiB、0%；GPU 1 有其他使用者在跑，99%，所以沒有使用
- [x] C1 SG43 訓練完成：12-20 12:19，5 個 fold 的 epoch 數是 15/14/8/15/14，共 3.18 GPU 小時。log 在 `runs/logs/20261220_sg_s43.log`，結果在 `runs/20261220_sg_s43/`、`runs/20261220_sg_s43_task1_kfold/`，checkpoint 在 `model/checkpoints/enc/20261220_sg_s43/`
- [x] C2（SG42、D0 部分）：`python -m src.enc.cpoe --enc SG42=... D0=...` 產出 `runs/20261220_cpoe/cpoe.json`。SG42 val 選 epoch：0.6645 → 0.6779，+0.0134 [+0.004, +0.024]；RCN−X 的 CI 是 [+0.005, +0.024]；RCN − 只做先驗校正的 CI 是 [+0.013, +0.034]。D0 epoch 4–8 平均：0.6675 → 0.6826，+0.0151 [+0.003, +0.026]。SG43 等 C1 跑完再補
- [x] C3 Reviewer 回報（12-20）：**沒有找到資料洩漏**。expert、scaler、TF-IDF 都在 fold 內 fit；概念分數不讀標籤；`EpochPredict` 不影響 early stopping 和 checkpoint 選擇；Dev 和 Eval 的標籤都是 −100。主要問題是事後選擇：
  - 50 組設定的格點中，選定的設定排第 8 名（SG42）和第 3 名（D0），樂觀偏差約 0.006–0.009。
  - 在 OOF 上直接調每類 log 偏置（oracle），最多只有 SG +0.0031、D0 +0.0046（主 agent 已重算），低於 CPoE 的 +0.013 到 +0.015。所以增益不是單純的閾值移動。
  - 已修正：cpoe.py 的註解（說明是事後選的）、confusion 的方向；新增 oracle 偏置對照欄位。
  - 其他已記錄：multi-q 的定義和資料集的 `multiple_questions` 欄不同；長列用 DeBERTa tokenizer 判定（改成 RoBERTa，結論不變）；長列和 multi-q 子群沒有事先登錄、也沒附 CI，只能當描述；20 多個 CI 沒有做多重比較校正。
- [x] 驗收標準逐條核對（見第 4 節）
- [x] C5 Dev 評估完成（12-20，使用者核准）：主比較 +0.004 [−0.053, +0.059]，形式上屬於「支持」，但不顯著
- [ ] ~~C4 M1 CORE~~：P5 結案時沒有執行。依 D07 的評估，額外增益可能量不出來；如果 P6 期間 GPU 時間有空檔，再寫子計畫給使用者決定

## 3.5 C5 Dev 評估的事先登錄（12-20，使用者核准 C5；寫在讀 Dev 標籤之前）
- **資料**：`data/processed/test.parquet`，308 列，`clarity_label`。只評估一次，之後不再改任何設定。
- **expert**：設定和 OOF 時相同（LR C=0.1、balanced、RCN 16 題），改成用整個 train（3448 列）fit。Dev 的概念分數用 `runs/20261219_p5_concepts_llama31_8b/dev.parquet`。
- **encoder 的 Dev 機率**：5 個 fold 模型的平均。
  - SG43 主協定：每個 fold 取 epoch 4–8 的 `epoch_dev_c` 平均，再對 fold 平均。
  - SG43 和 SG42 的「val 選 epoch」：用 best checkpoint 的 `dev_c` 或 `probs_test`，對 fold 平均。
  - D0：只有「val 選 epoch」（沒有每個 epoch 的 Dev 機率）。
- **主比較**：CPoE(SG43, epoch 4–8 平均) − SG43(epoch 4–8 平均)，macro-F1。
- **次要比較**：SG43、SG42、D0 的「val 選 epoch」版本；placebo 用 X 組和只做先驗校正。
- **CI**：以 Dev 的 URL（56 場訪談）做 cluster bootstrap，1000 次。
- **判讀規則**（事先定好）：
  - 主比較 Δ > 0，而且 Δ(RCN) > Δ(X)：判為「Dev 支持」。
  - 主比較的 CI 下界 > 0：判為「Dev 上顯著」。
  - Δ ≤ 0：判為「Dev 不支持」，報告照實寫。
  - Dev 只有 308 列，檢定力低，預期 CI 會含 0。

## 4. 結果與 Review

指令：`python -m src.enc.cpoe --enc SG42=runs/20261218_sgunibuc_urlfold_task1_kfold D0=runs/20261219_enc_d0 SG43=runs/20261220_sg_s43`，輸出 `runs/20261220_cpoe/cpoe.json`。

### 主結果（train URL 5-fold OOF，CI 是 URL-cluster bootstrap 1000 次）

| encoder / 協定 | base | CPoE | Δ [95% CI] | Δ X | Δ 打亂 | Δ 只做先驗校正 | Δ oracle 偏置 | RCN−X CI |
|---|---|---|---|---|---|---|---|---|
| **SG43 / epoch 4–8 平均（主，確認性）** | 0.6556 | **0.6732** | **+0.0176 [+0.002, +0.035]** | −0.003 | +0.001 | −0.017 | +0.003 | [+0.004, +0.039] |
| SG43 / val 選 epoch | 0.6641 | 0.6739 | +0.0097 [+0.001, +0.018] | +0.001 | −0.001 | −0.013 | +0.003 | [+0.002, +0.016] |
| SG43 / E8 | 0.6433 | 0.6605 | +0.0172 [+0.006, +0.030] | +0.002 | +0.001 | −0.006 | +0.009 | [+0.004, +0.026] |
| SG42 / val 選 epoch（探索） | 0.6645 | 0.6779 | +0.0134 [+0.004, +0.024] | −0.001 | +0.002 | −0.010 | +0.003 | [+0.005, +0.024] |
| D0 / epoch 4–8 平均（探索） | 0.6675 | 0.6826 | +0.0151 [+0.003, +0.026] | −0.005 | −0.005 | −0.007 | +0.005 | [+0.008, +0.032] |
| D0 / val 選 epoch | 0.6738 | 0.6776 | +0.0039 [−0.006, +0.014] | 0.000 | −0.003 | −0.014 | +0.003 | [−0.007, +0.014] |

### 驗收標準

| 編號 | 結果 | 證據 |
|---|---|---|
| A1 | **通過** | 每個 fold 的 epoch 數是 15/14/8/15/14，都 ≥ 8；npz 裡有 epoch_c、epoch_dev_c、epoch_eval_c |
| A2 | **通過** | CPoE(SG43) − SG43（主協定）= +0.0176 ≥ +0.005 |
| A3 | **通過** | RCN−X 的 CI 是 [+0.004, +0.039]；RCN − 只做先驗校正的 CI 是 [+0.021, +0.049]，兩者下界都 > 0 |
| A4 | **通過** | SG43 val 選 epoch 0.6641，SG42 0.6645，差 0.0004 |
| A5 | **通過** | cpoe.py 從頭跑完，不需要手動介入；`oof_expert` 有 assert 確認 fit 時沒用到 val 列 |

**結論**：在設定鎖定之後才產生的新 SG run 上，CPoE 的增益重現了：三種協定下都是正的，CI 下界都 > 0，placebo 和 oracle 偏置都達不到。

### SG43（主協定）的 ablation、重要度、子群
- **哪種 expert 有用**：
  - regex −0.003 [−0.016, +0.010]；
  - R +0.012 [−0.000, +0.023]；
  - C +0.003；
  - N +0.014 [+0.001, +0.028]；
  - RCN +0.018；
  - regex+RCN +0.016 [−0.002, +0.034]。
  - 手寫 regex 當 expert 沒有幫助。
- **分組重要度**（在最終模型裡把該組歸零，看 F1 下降）：N 0.022、R 0.009、C 0.001。
- **子群**（不是事先登錄的，只當描述）：
  - 長列 0.450 → 0.523；
  - 多題回合 0.623 → 0.647；
  - 短列 0.678 → 0.690；
  - 單題 0.706 → 0.715。

### 和計畫不同的地方
- 新增「oracle 偏置」對照（Reviewer 建議）。
- Reviewer 提出的修正已經套用：cpoe.py 的註解、confusion 的方向。

### 沒做到或沒驗證的事
- Dev 還沒評估（C5）；M1 CORE 沒跑（C4）。兩者都要使用者決定。
- 只有 SG 換過 seed，D0 沒有換 seed。
- 20 多個 CI 沒有做多重比較校正。子群和 R、N 單獨的結果只當描述。
- SG43 主協定的 base（0.6556）低於「val 選 epoch」的 0.6641。也就是說，就算 SG 不挑 epoch，CPoE(SG43) 的 0.6732 也只比「挑過 epoch 的 SG」高 +0.009。

### Agent 使用紀錄
| Agent | 任務 | 主要產出 | 主 agent 驗證方式 |
|---|---|---|---|
| Reviewer（general-purpose） | 檢查 cpoe.py、train.py 的洩漏和公平性 | 沒有洩漏；事後選擇的樂觀偏差約 0.006–0.009；oracle 偏置對照 | 自己重算 oracle 偏置（SG +0.0031、D0 +0.0046），讀過並套用修正 |

### C5 Dev 評估結果（12-20，只評估一次；判讀規則照 3.5 節）
指令：`python -m src.enc.cpoe --dev --enc SG43=runs/20261220_sg_s43 SG42=runs/20261218_sgunibuc_urlfold_task1_kfold D0=runs/20261219_enc_d0`，輸出 `runs/20261220_cpoe/cpoe_dev.json`。Dev 共 308 列、56 個 URL。

| encoder / 協定 | base | CPoE | Δ [95% CI] | Δ X | Δ 只做先驗校正 | RCN−X CI |
|---|---|---|---|---|---|---|
| **SG43 / epoch 4–8 平均（主）** | 0.6874 | 0.6915 | **+0.0042 [−0.053, +0.059]** | +0.003 | −0.087 | [−0.042, +0.046] |
| SG43 / val 選 epoch | 0.6868 | 0.6791 | −0.0077 [−0.053, +0.049] | −0.031 | −0.079 | [−0.022, +0.074] |
| SG42 / val 選 epoch | 0.6955 | 0.7003 | +0.0048 [−0.052, +0.061] | −0.028 | −0.075 | [−0.018, +0.082] |
| D0 / val 選 epoch | 0.6772 | 0.6903 | +0.0131 [−0.063, +0.094] | −0.022 | −0.018 | [−0.032, +0.110] |

**判讀（依事先登錄的規則）**：
- 主比較 Δ = +0.0042 > 0，而且 Δ(RCN) +0.0042 > Δ(X) +0.0030，所以形式上屬於「Dev 支持」。
- 但兩者只差 0.001，CI 下界 −0.053，**沒有達到「Dev 上顯著」**。
- 實質上，Dev 無法區分 CPoE 和 SG。

**描述性觀察**（不是事先登錄的）：
- 4 組比較的 Δ 是 +0.004、−0.008、+0.005、+0.013，平均 +0.004。這比 OOF 的 +0.010 到 +0.018 小。
- Dev 的 Ambivalent 比例是 67%，train 是 59%。只做先驗校正在 Dev 上掉了 −0.08（OOF 是 −0.01），代表 balanced expert 往少數類推的方向，在 Dev 上不利。
- Dev 的 Clear Non-Reply 只有 23 列，各類 F1 的波動主要來自這一類。

### 建議下一步
1. C5：在 Dev 上評估一次（CPoE(SG43) vs SG43、CPoE(SG42) vs SG42，主協定事先登錄為 SG43 epoch 4–8 平均）。
2. C4：M1 CORE 要另外寫子計畫。
3. 報告主軸改成 CPoE。

## 5. P5 結案（12-20）
- 驗收 A1–A5 全部通過。C3 Reviewer 完成。C5 Dev 評估一次，結果不顯著。
- 沒有完成的事項：
  - C4 M1 CORE；
  - D0 多 seed；
  - Eval 評估（留到 P6 最後）。
- 補實驗移到 P6：`docs/plans/P6_report.md`。
