# P2b：重現 SG-UniBuc，用來驗證 eval 標籤

## 計畫

### 目標
1. **驗證 eval 標籤**：SG-UniBuc 有官方分數（Task 1 0.80、Task 2 0.51）和公開的程式碼。如果我們能忠實重現它的模型，再用 eval 的標籤算分，就能判斷 `task1_eval_labels.txt` 和 `task2_eval_labels.txt` 是否等同官方的標籤。
2. 順便得到一個比 AI@UMS 更強的 encoder baseline（RoBERTa-large，官方 0.80），P3 可以使用。

### 驗證邏輯（關鍵）
只看 eval 分數的話，「重現錯了」和「標籤錯了」兩種情況分不出來。所以分成兩步：
1. **先確認重現是忠實的**：比較 7-fold CV 的 OOF 分數和論文（clarity 0.70 ± 0.02、evasion 0.45 ± 0.02）。CV 分數只用 train 的標籤，和 eval 標籤無關。
2. **再用 eval 檢查標籤**：只有在第 1 步通過時，eval 上的差距才能歸因於標籤。

| CV 對得上？ | Task 1 eval ≈ 0.80？ | Task 2 eval ≈ 0.51？ | 解讀 |
|-----------|---------------------|---------------------|------|
| 是 | 是 | 是 | **兩份標籤都等同官方** |
| 是 | 是 | 否（偏低） | Task 1 標籤可信；**Task 2 標籤和官方不同**。如果偏低的幅度和 CSE-UOI 的落差（0.539 對 0.58，約 −0.04）相近，更支持這個結論 |
| 是 | 否 | — | Task 1 標籤也有問題（但和 CSE-UOI 的 0.8505 ≈ 0.85 矛盾，要再查） |
| 否 | — | — | 重現不夠忠實，**無法**用來判斷標籤，要先找出原因 |

### 做法
1. **直接移植官方 notebook**（`third_party/sg_unibuc/final.ipynb` 的 `notebooks/final/train_roberta_maxpool_multihead_kfold.ipynb`），轉成 `src/sgunibuc/train_kfold.py`，邏輯不改。只做以下修改，每處都標 `# MODIFIED: <原因>`：
   - 資料：改讀本地的 `data/raw/train.parquet`（就是 HF 的同一個檔案，順序相同），eval 讀 `data/processed/eval.parquet`。
   - **另外預測 HF test（308）**：官方 notebook 只預測 eval；我們多預測 test，當作額外參考。
   - 輸出每個 fold 的 OOF 機率、eval 和 test 的機率（parquet），不另外打包 zip。
   - 模型路徑：`HF_HOME=model/hf`；Trainer 的輸出放在 `model/checkpoints/sgunibuc/fold{k}`。
   - `save_only_model=True`：只存模型權重，不存 optimizer state，可以省約 2/3 的磁碟。不影響訓練結果。
   - 和 transformers 5.x 不相容的 API，只做最小修正並記錄下來。
2. **設定（照論文附錄 A 和 notebook）**：roberta-large；輸入 `Question: {question}\nAnswer: {interview_answer}`；chunk 512、stride 256；每個 chunk 位置 0 的向量做 Max-Pooling；dropout 0.1；Clarity 和 Evasion 兩個 head，loss 為 CE_c + CE_e；lr 1e-5，warmup 10%；batch 8；最多 15 epochs，early stopping patience 3（以 combined F1 為準）；BF16；gradient checkpointing；grad clip 1.0；7-fold StratifiedKFold（依 clarity 分層，seed 42，每個 fold 的 seed 為 42+fold）；7 個 fold 模型的機率取平均。
3. **評估**：沿用 `src/aiums/evaluate.py` 的計分方式（Task 2 命中任一位標註者就算對，附 bootstrap 95% CI）。CV 分數照論文的算法：每個 fold 驗證集的 macro-F1，取 mean ± std。
4. **Reviewer（依 AGENTS.md，P2 必須）**：實作完成、正式訓練之前，派一個 Reviewer agent 逐段比對我們的腳本和官方 notebook，確認除了標 `MODIFIED` 的地方以外沒有其他差異。brief 只給兩份程式碼，不給我們的結論。

### 假設與未知
| # | 項目 | 選擇 | 理由 |
|---|------|------|------|
| B1 | CV 的 fold 切法 | **照官方，用 StratifiedKFold，不分群組** | 為了忠實重現。同一段回答的子問題可能被分到不同 fold，OOF 分數可能偏高，但 eval 和 test 不受影響。之後 P3 和我們自己的方法仍用 P1 的 group folds |
| B2 | seed | 只跑官方的 seed 42 一次 | 7-fold 本身已經是 7 個模型的 ensemble；跑 3 次太花時間 |
| B3 | 「重現成功」的容忍範圍 | CV ±0.03；eval 用 bootstrap CI | 只跑一次，training 本身的隨機性可能就有 ±0.02 |

### 風險
- **transformers 版本**：官方用 4.40 以上，我們是 5.20，Trainer 的 API 可能有變動。如果改動太多，就另外建一個 venv 安裝 4.x，**會先問你**。
- **時間**：論文在 3090 上要 5 小時。A6000 加上 BF16，估計 3–4 小時；early stopping 可能會縮短。GPU 1 如果有別人在用會更久。
- **共用 GPU**：開跑前會檢查 GPU。單次訓練的記憶體估計 15–20GB（batch 8，長文本會切成多個 chunk）。

### 預估資源
| 項目 | 大小 | 位置 |
|------|------|------|
| roberta-large | **約 1.4GB（超過 1GB，需要你確認）** | `model/hf`（和 roberta-base 同一個地方） |
| checkpoint | 每個 fold 約 1.4GB，7 個約 10GB | `model/checkpoints/sgunibuc/` |
| GPU | 單張 A6000，3–4 小時 | 開跑前檢查後再決定用哪張 |

## 驗收標準
1. 7 個 fold 都訓練完成，有 OOF、eval、test 的機率輸出和 log。
2. Reviewer 確認移植版本和官方 notebook 一致（除了標 `MODIFIED` 的地方）。
3. **重現是否忠實**：OOF 的 CV 分數 clarity 落在 0.70 ± 0.03、evasion 落在 0.45 ± 0.03。
4. **標籤驗證**：用 eval 標籤算出 Task 1 和 Task 2 的分數和 95% CI，並依「驗證邏輯」表格寫出結論。
5. 也算出 HF test 上的分數，放進 `results/results.md`。

## Checklist
- [x] 使用者確認（12-16）；roberta-large 已下載到 `model/hf`
- [x] `src/sgunibuc/train_kfold.py` 移植完成，所有修改都標 `MODIFIED`（transformers 5.x：`warmup_ratio` → `warmup_steps=0.1`）
- [x] 試跑（GPU 0，70 筆、1 fold、1 epoch）：流程正常，輸出欄位和 uid 正確
- [x] Reviewer 比對完成：「faithful, with caveats」，沒有 blocking。已處理 2 項：GPU 數量的 assert 改成只接受單一 GPU id；拿掉額外存的 bf16 權重（最好的 fp32 權重已經在 `checkpoint-*`）
- [x] 檢查 GPU，正式訓練 7 folds（GPU 0，12-16 19:31 開始，背景執行）
- [x] CV 分數和論文比較
- [x] eval 和 test 分數，寫出標籤驗證結論
- [x] 更新 `results/results.md`、`docs/STATUS.md`
- [x] 驗收標準逐條核對，寫「結果與 Review」和 Agent 使用紀錄

## 結果與 Review

訓練：GPU 0，12-16 19:31 到 12-17 00:39（5 小時 8 分鐘）。checkpoint 9.3GB，在 `model/checkpoints/sgunibuc/20261216_sgunibuc/`。

| 驗收標準 | 結果 |
|---------|------|
| 1. 7 個 fold 完成，有 OOF/eval/test 機率與 log | 通過 |
| 2. Reviewer 確認移植一致 | 通過（faithful, with caveats） |
| 3. CV：clarity 0.70 ± 0.03、evasion 0.45 ± 0.03 | **clarity 0.675 通過（剛好在邊界內）；evasion 0.407 未通過（低 0.043）** |
| 4. 用 eval 標籤算出分數並寫出結論 | 完成，但結論是**「無法判定」**（見下方） |
| 5. HF test 分數 | 完成：Task 1 0.662、Task 2 0.510 |

### 標籤驗證的結論
依照計畫的判讀表，**CV 沒有完全對上（evasion 低 0.043），所以這次重現不能當作判斷 eval 標籤的嚴格依據**。不過綜合現有證據：

| | 我們 vs 論文的差距 | 該 task 的 eval 標籤有沒有其他證據 |
|---|---|---|
| CV clarity | −0.025 | — |
| CV evasion | −0.043 | — |
| eval Task 1 | **−0.075**（0.725 vs 0.80） | **有**：CSE-UOI 用它算出 0.8505，leaderboard 0.85 |
| eval Task 2 | **−0.064**（0.446 vs 0.51） | 有疑點：CSE-UOI 0.539 vs leaderboard 0.58 |

1. **Task 1 的標籤已經有其他證據支持是正確的，但我們在 eval 上仍然低了 0.075。** 這表示「我們的重現本身偏弱」加上「eval 只有 237 筆的抽樣誤差」，就足以造成約 0.07 的差距。
2. **Task 2 的差距（−0.064）和 Task 1 差不多**，沒有出現「Task 2 特別低」的情況。所以這次重現**沒有找到 Task 2 標籤有問題的證據**，但也不足以證明標籤正確。
3. CSE-UOI 在 Task 2 對不上 leaderboard（0.539 vs 0.58）的原因，仍然無法解釋。可能是它正式提交的 Task 2 預測和 repo 的檔案不同。

**實務上的建議**：Task 1 的 eval 可以照常使用；Task 2 的 eval 只當參考。主要結論用 HF test（主辦單位公開的 3 位標註者標籤）和 CV。

### 其他發現
- **SG-UniBuc 是比 AI@UMS 強很多的 baseline**：在 HF test 上，Task 1 0.662 對 0.582，Task 2 0.510 對 0.449。
- **fold 之間差異很大**：evasion 的 F1 在 0.365 到 0.467 之間，std 0.042，是論文（±0.02）的兩倍。單次 7-fold 的平均值本身就不穩定。
- **重現偏弱的可能原因**（都沒有驗證）：transformers 5.x 和 4.x 在數值上的差異（例如 attention 的實作方式、gradient checkpointing 的設定）；作者論文的數字可能來自另一次訓練；GPU 和隨機數的差異。
- 在 Task 2 上，HF test（0.510）比 eval（0.446）高，和 Task 1 的情況相反。這和 eval 的 Task 2 標籤只有 2 個標註者（test 有 3 個，命中任一個就算對，比較容易拿分）的說法一致，但只是推測。

### 和計畫不同的地方
- 時間：5 小時 8 分鐘，比估計的 4–5 小時長，因為 fold 2 跑滿 15 個 epoch，而且 GPU 上有別人在算圖。
- 拿掉了 bf16 權重的額外存檔（Reviewer 建議）；GPU 數量的 assert 改得更嚴格。

### 沒做的事
- 沒有用 transformers 4.x 的環境重跑來排除版本差異（約 5 小時 GPU）。

### Agent 使用紀錄
| Agent | 任務 | 主要產出 | 主 agent 驗證方式 |
|-------|------|---------|------------------|
| Reviewer（general-purpose，唯讀） | 比對移植程式和官方 notebook | 判定「faithful, with caveats」，11 項發現，0 項 blocking | 自己確認 `warmup_steps=0.1` 那行和 training_args.py:2122 的換算；採納兩項 minor 修正；它在 CPU 上的測試只存在 scratchpad，沒有改動專案 |

Reviewer 無法驗證、仍存在的風險：
- `data/raw/train.parquet` 的列順序是否和 `load_dataset` 讀到的完全一致。它是 HF 上同一個 parquet 檔，風險低，但會影響 fold 的切法。
- 和作者的環境（transformers 4.x、可能用 eager attention）有數值上的小差異，不會是 bit-exact 的重現。
