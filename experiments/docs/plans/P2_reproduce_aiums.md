# P2：重現 AI@UMS（RoBERTa sliding window）

## 計畫

### 目標
照 AI@UMS 論文的設定重現 Task 1（3 類 clarity）和 Task 2（9 類 evasion），在比賽 eval set 上對照官方分數：Task 1 為 0.62、Task 2 為 0.48。同時把 CSE-UOI 的預測檔算成同樣格式的參考分數，當作強系統的對照。

### 做法
1. **環境**：在 `.venv` 安裝 `torch`（CUDA 12.x 版）和 `transformers`，並下載 `roberta-base`（約 500MB）。**安裝檔合計約 3GB，超過 1GB，需要使用者指定位置**（見下方「需要使用者決定」）。
2. **程式**：`src/aiums/`，用最小的 PyTorch 訓練迴圈，不用 HF Trainer，因為 window 聚合和自訂 loss 寫在迴圈裡比較直接。
   - `data.py`：組出 `<question> q </question> <answer> a </answer>`，先不加 `<s></s>` 做 tokenize，再切成每段 510 個 token、每次移動 255 個 token 的 window，每段前後補上 `<s>`、`</s>` 湊成 512，最後一段補 padding。
   - `model.py`：roberta-base 的 [CLS] → Dropout(0.3) → Linear。tokenizer 新增 4 個 special tokens，並呼叫 `resize_token_embeddings`。
   - `loss.py`：`loss_i = w[y_i] · (1 − p_t)^γ · CE_ls(i)`，γ=1.0，ε=0.05，w 是 sklearn 的 balanced 權重，用訓練資料算。
   - `train.py`：AdamW、lr 3e-5、wd 0.01、warmup 10% + cosine、12 epochs、batch 4 × accum 4、FP16 AMP。每個 window 當成一個樣本。
   - `predict.py`：對每筆資料的所有 window 取 softmax 平均，再把 3 個 seed 的平均機率合起來，取 argmax。輸出每筆資料的機率，存成 parquet。
   - `evaluate.py`：Task 1 用 macro-F1；Task 2 用「命中任一位標註者就算對」的 macro-F1（照比賽規則）；附上 1000 次 bootstrap 的 95% 信賴區間。
3. **實驗**：

   | 編號 | 內容 | 評估 |
   |------|------|------|
   | R1 | Task 1，seeds 42/1337/2024，以 train fold 1–4 訓練、fold 0 驗證 | eval（對照 0.62）、test |
   | R2 | Task 2，設定同上 | eval（對照 0.48）、test |
   | R0 | CSE-UOI 預測檔（Task 1 和 Task 2） | eval、test，只算分數，不訓練 |

   每個 seed 的單模型分數和 3-seed ensemble 分數都會回報。

### 假設與未知（論文沒寫清楚的地方）
| # | 問題 | 我們的選擇 | 理由 |
|---|------|-----------|------|
| A1 | 問題文字用哪個欄位 | **`question`**（子問題） | 如果改用 `interview_question`，train 有 940 組資料的「完整問題 + 回答」完全相同，其中 **431 組標籤互相衝突**。模型沒辦法分辨這些資料，所以只能用子問題。 |
| A2 | 訓練集和驗證集怎麼切 | 用我們 P1 的 fold 0 當驗證集（690 筆），fold 1–4 訓練（約 2750 筆） | 論文寫「約 2,700 筆訓練資料」，和 3448 × 80% 吻合；用 group fold 可以避免洩漏 |
| A3 | 選哪個 checkpoint | **主結果用最後一個 epoch**；另外記錄驗證集上最好的那個 epoch，只當參考 | 論文沒提到 early stopping |
| A4 | Task 1 怎麼預測 | 獨立訓練 3 類 head | 論文寫兩個 task 只差在輸出維度 |
| A5 | Window 長度的算法 | 實際內容 510 token + `<s></s>`，step 255 | 論文寫 512/256，可能把特殊 token 算在內。這個差異很小 |
| A6 | 後面的 window 是否包含問題 | **不包含**（照論文的描述，對整段 token 序列切 window） | 保持忠實重現。這是 P4 要分析的設計弱點 |
| A7 | focal 和 class weight 怎麼結合 | 上面 `loss.py` 的公式 | 論文只用文字描述，沒有給公式 |

### 風險
- 結果可能和 0.62 / 0.48 差很多。eval 只有 237 筆，macro-F1 的波動本來就大（尤其 Clear Non-Reply 只有 35 筆）。**對不上時不會調到對上為止**，而是記錄差距，並用 A1 到 A3 的其他選項做敏感度分析，每個變體只跑 1 個 seed。
- 論文的 0.62 低於 Thomas et al. (2024) 報告的 encoder baseline，所以我們的結果比論文高也有可能。如果發生，會照實記錄。

### 預估資源
- 單張 A6000，用 `CUDA_VISIBLE_DEVICES` 指定。
- 估計約 6–7k 個 window。一次訓練 12 epochs 約 15–25 分鐘，6 次（2 tasks × 3 seeds）約 2–2.5 小時，在背景執行。
- 磁碟：安裝檔約 3GB；checkpoint 每個約 500MB，6 個約 3GB，**只保留預測機率，不保留 checkpoint**，除非你要。

## 使用者決定（12-14）
1. torch/transformers 裝在專案的 `.venv`；roberta-base 下載到專案的 `model/hf`。
2. checkpoint 存在 `model/checkpoints/`，先保留，確認後再刪除。
3. P3 的定義等 P2 結束再決定。
4. 訓練前先檢查 GPU 有沒有人在用。

## 驗收標準
1. R1、R2 都完成 3 個 seed，各自有每筆資料的機率輸出和 log。
2. **重現判定**（eval set，3-seed ensemble）：Task 1 和 0.62、Task 2 和 0.48 的差距在 **±0.05** 以內，**或者**官方分數落在我們 bootstrap 95% 信賴區間內，就算重現成功。不符合時，要附上敏感度分析和可能原因，並標示為「未重現」。
3. 回報單模型的 mean ± std（3 seeds），以及 ensemble 的分數。
4. R0（CSE-UOI）在 eval 上的 Task 1 分數 = 0.8505（和 P0 一致），Task 2 也算出分數。
5. 用 `python -m src.aiums.train --config configs/aiums_task1.yaml --seed 42` 這類一行指令就能重跑，config 存在 run 資料夾。
6. 單元自我檢查：window 切分（長度、step、涵蓋全部 token）和 loss（γ=0、ε=0、權重全為 1 時等於一般 CE）用 assert 驗證。

## Checklist
- [x] 安裝位置確認（`.venv`、`model/`）
- [x] torch 2.14.1+cu126、transformers 5.20.2 安裝完成（`.venv` 6.7GB），roberta-base 在 `model/hf`
- [x] `src/aiums/{core,train,evaluate}.py` 完成；`python -m src.aiums.core` 自我檢查通過
- [x] 試跑完成（GPU 1，`runs/20261215_aiums_task1_s42_smoke`）
- [x] R1 Task 1 × 3 seeds（GPU 1，19:20–20:46，每次約 15 分鐘）
- [x] R2 Task 2 × 3 seeds
- [x] R0 CSE-UOI 分數
- [x] `results/results.md` 結果表
- [ ] （Task 2 未重現）敏感度分析：**等使用者決定**（需要再用 GPU）
- [x] 驗收標準逐條核對（見下方）

## 結果與 Review

完整表格見 `results/results.md`。重點（eval set，3-seed ensemble）：

| Task | 我們 | 論文 | 差距 | 95% CI | 判定 |
|------|------|------|------|--------|------|
| 1 | 0.685 | 0.62 | +0.065 | [0.617, 0.746]，論文分數在區間內 | **重現成功**（依「CI 涵蓋」條件；差距本身超過 ±0.05，而且區間下緣 0.617 剛好擦過） |
| 2 | 0.428 | 0.48 | −0.052 | [0.371, 0.474]，論文分數不在區間內 | **未重現**（略低） |

| 驗收標準 | 結果 |
|---------|------|
| 1. 6 次訓練完成，有機率輸出與 log | 通過 |
| 2. 重現判定 | Task 1 通過；Task 2 未通過（見下方說明） |
| 3. 單模型 mean ± std 和 ensemble 都回報 | 通過 |
| 4. CSE-UOI Task 1 eval = 0.8505；Task 2 也算出分數 | 通過（Task 2 = 0.539，**但和 leaderboard 的 0.58 對不上**，見下方） |
| 5. 一行指令可重跑，config 存在 run 資料夾 | 通過（`GPU=1 bash scripts/run_p2.sh`） |
| 6. window 和 loss 的自我檢查 | 通過 |

### Task 2 未重現的說明
- **eval 的 Task 2 標籤可能不是官方 gold。** 用同一套計分方式，CSE-UOI 的 Task 2 預測在 eval 上只有 0.539，但它在 leaderboard 上是 0.58。我試了 4 種計分規則（命中任一個時，錯的預測用第 1 個或第 2 個標註當 gold，或只用第 1 個、只用第 2 個），最高只有 0.541，都對不上 0.58。可能原因有兩個：(a) `task2_eval_labels.txt` 每行只有 2 個標籤，官方可能有 3 位標註者；(b) CSE-UOI 的 Task 2 正式提交和 repo 的 stage2 檔案不是同一版。**Task 1 的標籤則有 0.8505 ≈ 0.85 的驗證。**
- 因此 Task 2 在 eval 上 −0.052 的差距，有一部分可能是計分基準不同造成的，不能完全歸因於重現有誤。

### 其他發現
- **eval 比 val、test 簡單很多**：Task 1 在 val 0.570、test 0.582，但 eval 0.685；CSE-UOI 也是 eval 0.851 比 test 0.810 高。這和 P1 發現的「eval 的回答比較短（中位數 59 字）」一致。**報告的主要數字應該用 test 和 CV，不要用 eval。**
- **seed 之間的差異在 eval 上很大**：Task 1 單模型 eval 分數的標準差是 0.053，val 只有 0.012。eval 太小（Clear Non-Reply 只有 35 筆），單次分數不可靠。
- **訓練曲線**：Task 1 的 val F1 從第 3 個 epoch 起就停在 0.50–0.57 之間震盪，後面 9 個 epoch 幾乎沒有進步。最好的 epoch 和最後一個 epoch 差 0.01–0.02。
- **3-seed ensemble 比單模型穩定提升 0.02–0.03**，6 個比較中有 6 個提升。
- AI@UMS 和 CSE-UOI 在 test 上的 Task 1 差距是 0.58 對 0.81，很大。

### 和計畫不同的地方
- `evaluate.py` 加了 assert：不同 run 的預測必須對應到相同的資料列（第一次評估時，glob 誤抓到 smoke run 造成錯誤，修正後重跑）。
- 時間比估計的快：每次訓練約 15 分鐘，6 次共 86 分鐘。

### 沒做的事
- 敏感度分析（A1 / A2 / A3）還沒做，需要再用 GPU。
- checkpoint 共 7 個（含 smoke），約 3.3GB，照指示保留。
