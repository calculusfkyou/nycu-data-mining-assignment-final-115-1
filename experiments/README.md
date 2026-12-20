# experiments/：P2–P5 實驗快照（branch `exp/p5-construct-tool`）

這是專案工作目錄的快照，包含程式、設定、計畫、決策紀錄和小型結果檔。
大型檔案不在這裡，包括資料、模型、checkpoint、hidden-state `.npy`、每個 fold 的 `.npz`，以及第三方程式碼。

程式裡的路徑都相對於**專案根目錄**的配置，例如 `data/processed/`、`model/pretrained/`、`runs/`、`repo/outputs/handoff/folds_url_5fold.csv`，所以不能直接在 repo 裡執行。

| 路徑 | 內容 |
|------|------|
| `src/aiums/` | P2：AI@UMS 重現（RoBERTa 滑窗） |
| `src/sgunibuc/` | P2b/P3：SG-UniBuc 移植（roberta-large、max-pool、雙頭），修改處標註 `# MODIFIED` |
| `src/pcq/` | P5：LLM 概念問卷計分（`score.py`、`pilot.py`、`infer.py`、`pilot_eval.py`）、移植過來的 regex 特徵（`regex_feats.py`） |
| `src/enc/` | P5：encoder 訓練（`train.py`，可選 DeBERTa（D0）或 roberta（SG），可以設 seed，存每個 epoch 的機率）；S2 特徵疊加（`stack.py`）；**CPoE 評估（`cpoe.py`）** |
| `src/p6/` | P6 補實驗（`run.py`：eda / main / eval / errors）與圖（`figures.py`） |
| `configs/`、`scripts/` | 設定檔與執行腳本 |
| `docs/plans/` | 各階段計畫（含驗收標準、checklist、結果與 Review） |
| `docs/decisions/` | 對抗式討論 D01–D07 的證據包與裁決 |
| `results/` | 結果表、P2 / P2b 的 json |
| `results/runs/` | OOF / Dev / Eval 的預測機率（parquet）、S2 結果（`s2_stack.json`）、LLM 概念分數、先導試跑的逐題檢查、SG seed 43、CPoE 結果（`20261220_cpoe/`） |

## 主要結果（Task 1 macro-F1）

**方法 CPoE（Concept Product-of-Experts）**：用 LLM 問卷的概念分數（Llama-3.1-8B，16 題）訓練一個 balanced LR 當 expert，再和 encoder 的機率以固定權重 1 相乘（`src/enc/cpoe.py`）。

| 系統 | train URL 5-fold OOF | Dev（308 列，只評估一次） |
|------|-----|-----|
| SG-UniBuc seed 42（val 選 epoch） | 0.6645 | 0.6955 |
| SG + CPoE | 0.6779 | 0.7003 |
| SG seed 43（epoch 4–8 平均，設定鎖定後才訓練） | 0.6556 | 0.6874 |
| **SG43 + CPoE（確認性）** | **0.6732（+0.018 [+0.002, +0.035]）** | 0.6915（+0.004 [−0.053, +0.059]） |
| D0 deberta-v3-large（epoch 4–8 平均） | 0.6675 | — |
| D0 + CPoE | 0.6826 | — |

- 對照組：無關題、打亂的概念、只做先驗校正、在 OOF 上直接調閾值，這幾種都達不到同樣的增益。
- 在 Dev 上不顯著。
- 每個 fold 的 `.npz` 不在快照裡。`cpoe.py` 的 epoch 4–8 協定需要這些檔案。

### P6：補實驗與 Eval（只評估一次，Task 1，237 列）
| 系統 | Eval macro-F1 |
|---|---|
| trivial / 回答長度 + LR / TF-IDF + LR | .220 / .371 / .527 |
| 只用 LLM 概念特徵 + LR | .654 |
| SG43（epoch 4–8 平均） | .795 |
| CPoE(SG43)（主比較） | .772（Δ −.023 [−.068, +.014]，事先登錄的判讀為「Eval 不支持」） |
| CPoE(SG42) / CPoE(D0) | .785（+.027）/ .759（+.042） |

EDA、Set A/B/C、重要度、調參表、錯誤分析：`results/runs/20261220_p6/`（圖在 `figures/`），計畫與驗收見 `docs/plans/P6_report.md`。

詳細內容見 `docs/plans/P5_cpoe.md` 和 `docs/decisions/D07_method_direction.md`。下一階段的計畫在 `docs/plans/P6_report.md`。
