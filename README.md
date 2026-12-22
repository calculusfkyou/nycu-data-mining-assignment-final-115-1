# NYCU Data Mining Final Project: CLARITY Task 1 實驗分支

- **任務**：SemEval-2026 Task 6 CLARITY Task 1，判斷政治訪談的回答屬於 Clear Reply、Ambivalent 還是 Clear Non-Reply，評估指標是 macro-F1。
- **資料**：[`ailsntua/QEvasion`](https://huggingface.co/datasets/ailsntua/QEvasion)。Train 3,448 列、Dev（HF test）308 列；比賽 Eval 237 列，標籤來自 CSE-UOI 公開的 `task1_eval_labels.txt`。
- **本分支內容**：
  - 論文重現與 baseline 遷移（P2–P3）。
  - 新方法 **CPoE**（P5），以及補充實驗與 Eval 評估（P6）。
  - 對抗式討論的決策紀錄（D01–D08）。
  - 實驗程式和結果都放在 [`experiments/`](experiments/)。
- **EDA 來源**：隊友的 EDA（15 個假說、L0–L4 baseline 階梯）來自 `EDA` 分支並已合併進來，見 [`reports/CLARITY_EDA_Report.md`](reports/CLARITY_EDA_Report.md)、[`reports/CLARITY_EDA_Report_Extended.md`](reports/CLARITY_EDA_Report_Extended.md)。
- **共同切分**：所有實驗都使用同一份 URL 5-fold 切分 [`outputs/handoff/folds_url_5fold.csv`](outputs/handoff/folds_url_5fold.csv)（sha256 開頭 `8fe78e50`）。

---

## 1. 方法：CPoE（Concept Product-of-Experts）

1. **概念分數**：用 Llama-3.1-8B-Instruct 回答 16 題是／否概念問題，每題取 logit(Yes) − logit(No) 當分數。題目見 [`experiments/configs/p5_concepts.yaml`](experiments/configs/p5_concepts.yaml)，分三組：
   - R1–R6：是否回應了問題。
   - C1–C6：是否給出承諾或具體內容。
   - N1–N4：拒答或不回答的訊號。
2. **概念專家**：StandardScaler 加上 Logistic Regression（C=0.1、class_weight=balanced），只用這 16 個分數做 3 類分類。
3. **融合**：預測類別 = argmax( log p_encoder + log p_concept )，融合權重固定為 1。encoder 是 SG-UniBuc 架構（roberta-large、max-pool、雙頭）。
4. **設定與驗證順序**：上述設定是在看過 SG42 和 D0 的 OOF 之後選定的，12-20 凍結。之後才訓練 SG43，因此 SG43 是確認性的驗證。

## 2. 主要結果（Task 1 macro-F1）

- 依專題設定，**比賽 Eval 是主要測試集**，Dev 只當參考。
- OOF 是 train 的 URL 5-fold，格式為各 fold mean ± std。
- Eval 只評估一次，比較方法事先登錄在 [`experiments/docs/plans/P6_report.md`](experiments/docs/plans/P6_report.md) §1.6。

| 系統 | OOF | Dev | **Eval** |
|---|---|---|---|
| trivial：全部預測 Ambivalent | .248 ± .001 | .267 | .220 |
| 回答長度 + LR | .378 ± .023 | .371 | .371 |
| TF-IDF + LR | .501 ± .019 | .437 | .527 |
| 隊友 L3b（多視角 TF-IDF + 特徵，9 類轉 3 類） | .551 | .523 | – |
| 只用 16 個 LLM 概念 + LR | .587 ± .019 | .636 | .654 |
| SG42（val 選 epoch） | .663 ± .011 | .696 | .758 |
| SG43（epoch 4–8 機率平均） | .655 ± .024 | .687 | **.795** |
| D0：deberta-v3-large（val 選 epoch） | .673 ± .018 | .677 | .717 |
| **CPoE(SG43)**（主要系統） | .673 ± .023 | .692 | .772 |
| CPoE(SG42) / CPoE(D0) | .677 / .677 | .700 / .690 | .785 / .759 |

**CPoE(SG43) 相對 SG43 的差距**（URL-cluster paired bootstrap 1000 次，95% CI）：

| 資料 | Δ | 95% CI | 解讀 |
|---|---|---|---|
| OOF | +.018 | [+.002, +.035] | 顯著 |
| Dev | +.004 | [−.053, +.059] | 不顯著 |
| Eval | −.023 | [−.068, +.014] | 依事先登錄的規則：**Eval 不支持** |

另外，CPoE 疊在 SG42 上是 +.027、疊在 D0 上是 +.042，但都是 Eval 上的次要比較。

### 分析結果摘要

詳細數字見 [`experiments/docs/plans/P6_report.md`](experiments/docs/plans/P6_report.md) §4，圖在 [`experiments/results/runs/20261220_p6/figures/`](experiments/results/runs/20261220_p6/figures/)。

- **概念特徵具體說明了模型的判斷依據**：
  - N1（拒答）區分 Clear Non-Reply 的 AUC 是 .874，regex 特徵只有 .55。
  - R6、R1 區分 Clear Reply 和 Ambivalent 的 AUC 是 .70–.72。
  - 只用概念特徵時，Set C 明顯優於 regex 的 Set A（+.066 到 +.110）。
  - 重要度方面，N 組、R 組顯著，C 組不顯著。
- **錯誤分析**：在 Eval 上，CPoE 把 11 列 Ambivalent 改成 Clear Reply，其中 4 列改對、7 列改錯，是 Eval 分數下降的主因。
- **D08：隊友 EDA 訊號的檢驗**：把隊友 EDA 的 style 特徵和回合結構方法疊在強 encoder 上，增益都是 0 或負的。這些實驗都用 OOF 判斷，沒有回頭看 Eval。詳見 [`experiments/docs/decisions/D08_teammate_eda.md`](experiments/docs/decisions/D08_teammate_eda.md)。

### 額外指標（X11，定義在計算前登錄；詳見 `experiments/docs/plans/P6_report.md` §4.4）

| 指標（OOF / Dev / Eval） | SG43 | CPoE(SG43) |
|---|---|---|
| κ 比值修正版（只算 Dev；分別對每位標註者算 κ 取平均，除以標註者兩兩 κ 的平均 .627，門檻 ≥ 1） | .743 | .754 |
| 非 Clear Reply 偵測 AUC | .803 / .826 / .891 | **.823 / .855 / .906**（OOF、Dev 顯著） |
| log-loss | .800 / .609 / .589 | .853 / .586 / .620（OOF 顯著變差） |
| Clear Non-Reply 的 recall | .567 / .609 / .886 | .685 / .783 / .943 |

- **κ 門檻**：沒有任何系統達到 1，最高是 CPoE(SG42) 的 .784。
- **macro-F1**：CPoE 的結果在不同資料集上不一致。
- **非 Clear Reply 排序**：CPoE 在三個資料集上方向一致，都比 SG43 好，代價是機率校準變差。
- **Eval 的資料結構**：Eval 的 43 個多子題回合，回合內的標籤全都相同，所以測不到子題之間的分歧。

### 限制

- 所有 κ 比值都是相對 Dev 標註者 Fleiss κ（0.636）算的，兩者不是同一種量，比較會偏向模型。
- Eval 的回答有 97.9% 含單獨的 `\n`，train 和 Dev 都是 0%。前處理只清掉了 `\r\n`。
- Dev 和 train 有 39 個 URL 重疊。
- CPoE 和 D0 都只跑了一個 seed。

### 延伸（隊友分支 `experiments-cthou`，未合併進 main）

隊友在 `experiments-cthou` 分支以本分支的 CPoE 為基礎往下做。

**做法**：把三組「專家」的預測機率交給 LR，從資料學融合權重（F4b、F6）。三組專家是：
- SG43 加 D0 的 encoder
- 本分支的 Llama 概念專家
- 新加入的 Qwen3.5-9B 證據特徵

**他們報告的 Eval Task 1 分數**（本分支沒有重算）：
- F6：.806
- F4b：.796
- 只用 Qwen 證據：.804

**解讀時請注意**：
- Eval 上所有成對比較的 CI 都跨 0，分數差異沒有統計顯著性。
- F4b 和 F6 的上游 encoder 是依 validation 選 epoch 的預測，不是端到端無洩漏的設定。

詳見該分支的 `FINAL_FREEZE.md`。

---

## 3. 如何重現

### 3.1 環境

- Python 3.10，單張 GPU（我們用 RTX A6000 48GB）。
- 套件：先安裝 `experiments/requirements.txt`，再安裝 GPU 套件。我們使用的版本是 `torch 2.14.1+cu126`、`transformers 5.20.2`、`accelerate 1.15.0`、`datasets 5.2.0`。

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r experiments/requirements.txt pyyaml numpy scipy
pip install torch==2.14.1 transformers==5.20.2 accelerate==1.15.0 datasets==5.2.0
```

### 3.2 目錄配置

程式的路徑都以**工作根目錄**為準。請把 `experiments/` 的內容複製成工作根目錄，再補上資料與模型：

```bash
WORK=../clarity_work && mkdir -p $WORK && cp -r experiments/* $WORK/
mkdir -p $WORK/repo/outputs/handoff && cp outputs/handoff/folds_url_5fold.csv $WORK/repo/outputs/handoff/
cd $WORK
```

| 需要的檔案 | 放置位置 | 來源 |
|---|---|---|
| HF train / test | `data/raw/{train,test}.parquet` | `ailsntua/QEvasion` |
| Eval 資料與標籤 | `third_party/CSE-UOI/files/{clarity_task_evaluation_dataset.csv,task1_eval_labels.txt,task2_eval_labels.txt}` | CSE-UOI 公開 repo |
| roberta-large | 從 HF 自動下載（設定 `HF_HOME=model/hf`） | HF |
| deberta-v3-large（只有 D0 需要） | `model/pretrained/deberta-v3-large` | HF |
| Llama-3.1-8B-Instruct（gated） | 修改 `configs/p5_pilot.yaml` 的 `models.llama31_8b` 路徑 | HF |

### 3.3 執行步驟

| 步驟 | 指令 | 輸出 | 時間（單張 A6000） |
|---|---|---|---|
| 1 資料 | `python scripts/prepare_data.py` | `data/processed/{train,test,eval}.parquet` | < 1 分 |
| 2 SG43 encoder | `CUDA_VISIBLE_DEVICES=0 python -m src.enc.train --backbone roberta --seed 43 --name 20261220_sg_s43` | `runs/20261220_sg_s43/fold*.npz`（每個 epoch 的 OOF、Dev、Eval 機率） | 約 3.5 小時 |
| 2' SG42（選用） | `GPU=0 bash scripts/run_p3_sgunibuc.sh` | `runs/20261218_sgunibuc_urlfold_task1_kfold/` | 約 3 小時 |
| 2'' D0（選用） | `CUDA_VISIBLE_DEVICES=0 python -m src.enc.train --backbone deberta --name 20261219_enc_d0` | `runs/20261219_enc_d0/` | 約 7 小時 |
| 3 概念分數 | `CUDA_VISIBLE_DEVICES=0 python -m src.pcq.infer --config configs/p5_pilot.yaml --model llama31_8b --out runs/20261219_p5_concepts_llama31_8b` | `runs/20261219_p5_concepts_llama31_8b/{train,dev,eval}.parquet` | 約 42 分 |
| 4 CPoE OOF 和對照組 | `python -m src.enc.cpoe --enc SG42=runs/20261218_sgunibuc_urlfold_task1_kfold D0=runs/20261219_enc_d0 SG43=runs/20261220_sg_s43` | `runs/20261220_cpoe/cpoe.json` | CPU 數分鐘 |
| 5 P6 主表、消融、重要度 | `python -m src.p6.run eda && python -m src.p6.run main` | `runs/20261220_p6/{eda,main}/` | CPU 約 20 分 |
| 6 Eval（只評估一次） | `python -m src.p6.run eval && python -m src.p6.run errors` | `runs/20261220_p6/{eval,errors}/` | CPU 數分鐘 |
| 7 圖 | `python -m src.p6.figures` | `runs/20261220_p6/figures/*.png` | < 1 分 |

注意事項：

- `src.p6.run` 讀取 SG42、SG43、D0 三組 encoder 的輸出。只跑步驟 2 的話，請只看 SG43 相關的欄位。
- `src.p6.run eval` 執行前會檢查 `eval.json` 是否已存在，已存在就不會重跑。這是為了確保 Eval 只評估一次。
- 每個 fold 的 `.npz`、checkpoint、hidden state 檔案太大，沒有放進 repo。不想重訓的話，可以直接用 [`experiments/results/runs/`](experiments/results/runs/) 裡的 OOF、Dev、Eval 機率 parquet 和概念分數核對數字。

### 3.4 只核對數字（不重訓）

- 主結果表：[`experiments/results/runs/20261220_p6/main/main.json`](experiments/results/runs/20261220_p6/main/main.json)、[`eval/eval.json`](experiments/results/runs/20261220_p6/eval/eval.json)
- CPoE 和對照組：[`experiments/results/runs/20261220_cpoe/`](experiments/results/runs/20261220_cpoe/)
- 彙整表（每列都註明 run 路徑）：[`experiments/results/results.md`](experiments/results/results.md)

---

## 4. 目錄

| 路徑 | 內容 |
|---|---|
| `experiments/src/aiums/` | P2：AI@UMS 重現（RoBERTa sliding window） |
| `experiments/src/sgunibuc/` | P2b/P3：SG-UniBuc 移植，修改處標註 `# MODIFIED` |
| `experiments/src/pcq/` | P5：LLM 概念問卷計分、regex 特徵 |
| `experiments/src/enc/` | encoder 訓練（`train.py`）、CPoE 評估（`cpoe.py`） |
| `experiments/src/p6/` | P6 補充實驗（`run.py`）和圖（`figures.py`） |
| `experiments/docs/plans/` | 各階段計畫，包含驗收標準、checklist、結果與 Review |
| `experiments/docs/decisions/` | 對抗式討論 D01–D08 的證據與裁決 |
| `experiments/results/` | 結果表和各實驗輸出（機率、概念分數、json、圖） |
| `reports/`、`src/`、`src/now_dong/`、`outputs/`、`reproduce/` | 隊友的 EDA 與 baseline 階梯（原 `EDA` 分支，重現方式見各報告） |
