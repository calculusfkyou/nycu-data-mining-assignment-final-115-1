# 結果總表

Macro-F1。Task 2 照比賽規則：預測命中任一位標註者就算對。CI 為 1000 次 bootstrap 的 95% 信賴區間。
產生方式：`.venv/bin/python -m src.aiums.evaluate --runs 'runs/20261215_aiums_task?_s42' 'runs/20261215_aiums_task?_s1337' 'runs/20261215_aiums_task?_s2024'`，原始數字在 `results/p2_results.json`。

## P2：AI@UMS 重現（訓練 fold 1–4，驗證 fold 0，最後一個 epoch，3 seeds）

| 系統 | Task | Split | 單模型 mean ± std | 3-seed ensemble [95% CI] | 論文 |
|------|------|-------|------------------|-------------------------|------|
| AI@UMS（重現） | 1 | val (697) | 0.547 ± 0.012 | 0.570 [0.527, 0.612] | — |
| AI@UMS（重現） | 1 | eval (237) | 0.652 ± 0.053 | **0.685** [0.617, 0.746] | 0.62 |
| AI@UMS（重現） | 1 | test (308) | 0.555 ± 0.029 | 0.582 [0.510, 0.649] | — |
| AI@UMS（重現） | 2 | val (697) | 0.271 ± 0.002 | 0.280 [0.241, 0.314] | — |
| AI@UMS（重現） | 2 | eval (237) | 0.399 ± 0.012 | **0.428** [0.371, 0.474] | 0.48 |
| AI@UMS（重現） | 2 | test (308) | 0.417 ± 0.009 | 0.449 [0.382, 0.498] | — |
| CSE-UOI（repo 預測檔） | 1 | eval | — | 0.851 [0.799, 0.895] | 0.85 (leaderboard) |
| CSE-UOI（repo 預測檔） | 1 | test | — | 0.810 [0.757, 0.856] | — |
| CSE-UOI（repo 預測檔） | 2 | eval | — | 0.539 [0.481, 0.586] | 0.58 (leaderboard) |
| CSE-UOI（repo 預測檔） | 2 | test | — | 0.663 [0.583, 0.717] | — |

Runs：`runs/20261215_aiums_task{1,2}_s{42,1337,2024}/`；checkpoints：`model/checkpoints/` 同名資料夾。

## P2b：SG-UniBuc 重現（官方 notebook 移植，RoBERTa-large，7-fold ensemble，seed 42，單次）

產生方式：`GPU=0 bash scripts/run_p2b.sh`，再執行 `python -m src.aiums.evaluate --runs 'runs/20261216_sgunibuc_task?_kfold'`。原始數字在 `results/p2b_results.json`（json 裡的系統名稱寫成 aiums、paper 欄寫的是 AI@UMS 的數字，這是 evaluate.py 的預設值，**請以本表為準**）。

| Split | Task 1 | Task 2 | SG-UniBuc 論文 |
|-------|--------|--------|---------------|
| 7-fold CV（各 fold mean ± std） | 0.675 ± 0.020 | 0.407 ± 0.042 | 0.70 ± 0.02 / 0.45 ± 0.02 |
| OOF 合併（3448 筆） | 0.675 [0.656, 0.693] | 0.412 [0.391, 0.429] | — |
| eval（237） | 0.725 [0.652, 0.787] | 0.446 [0.370, 0.502] | 0.80 / 0.51（官方） |
| HF test（308） | 0.662 [0.593, 0.731] | 0.510 [0.443, 0.559] | — |

注意：照官方做法，CV 的 fold 沒有依「同一段回答」分組，所以 CV/OOF 的分數可能偏高；eval 和 test 不受影響。


## P5 CPoE（12-20，train URL 5-fold OOF，Task 1 macro-F1）
| 系統 | 協定 | OOF | run |
|---|---|---|---|
| SG42 | val 選 epoch | 0.6645 | runs/20261218_sgunibuc_urlfold_task1_kfold |
| SG42 + CPoE | val 選 epoch | 0.6779 | runs/20261220_cpoe/cpoe.json |
| SG43 | epoch 4–8 平均 / val 選 epoch | 0.6556 / 0.6641 | runs/20261220_sg_s43 |
| **SG43 + CPoE（確認性）** | epoch 4–8 平均 / val 選 epoch | **0.6732 / 0.6739** | runs/20261220_cpoe/cpoe.json |
| D0 | epoch 4–8 平均 / val 選 epoch | 0.6675 / 0.6738 | runs/20261219_enc_d0 |
| D0 + CPoE | epoch 4–8 平均 / val 選 epoch | 0.6826 / 0.6776 | runs/20261220_cpoe/cpoe.json |

### P5 CPoE Dev（308 列，只評估一次，`runs/20261220_cpoe/cpoe_dev.json`）
| 系統 | Dev macro-F1 |
|---|---|
| SG43（epoch 4–8 平均） → + CPoE（主比較） | 0.6874 → 0.6915（+0.004 [−0.053, +0.059]） |
| SG43（val 選 epoch） → + CPoE | 0.6868 → 0.6791 |
| SG42（val 選 epoch） → + CPoE | 0.6955 → 0.7003 |
| D0（val 選 epoch） → + CPoE | 0.6772 → 0.6903 |

## P6 主結果（12-20；Eval 為主要 test，依 U5；`runs/20261220_p6/main/main.json`、`runs/20261220_p6/eval/eval.json`）
| 系統 | OOF（各 fold mean ± std） | Dev | Eval（只評估一次） |
|---|---|---|---|
| trivial：全猜 Ambivalent | .248 ± .001 | .267 | .220 |
| 回答長度 + LR | .378 ± .023 | .371 | .371 |
| TF-IDF + LR | .501 ± .019 | .437 | .527 |
| 只用 LLM 概念 + LR | .587 ± .019 | .636 | .654 |
| SG42（val 選 epoch） | .663 ± .011 | .696 | .758 |
| SG43（epoch 4–8 平均） | .655 ± .024 | .687 | .795 |
| D0（val 選 epoch） | .673 ± .018 | .677 | .717 |
| **CPoE(SG43, epoch 4–8 平均)** | .673 ± .023 | .692 | .772（相對 SG43：Δ −.023 [−.068, +.014]） |
| CPoE(SG42, val 選 epoch) | .677 ± .013 | .700 | .785 |
| CPoE(D0, val 選 epoch) | .677 ± .023 | .690 | .759 |

## P6 X11 額外指標（12-20；`runs/20261220_p6/metrics/metrics.json`；定義在 P6 計畫 1.7 節，計算前登錄）
| 指標（OOF / Dev / Eval） | SG43/avg | CPoE(SG43/avg) |
|---|---|---|
| κ 比值修正版（只算 Dev；人類兩兩 κ 平均 .627） | .743 | .754 |
| 非 CR AUC | .803 / .826 / .891 | .823 / .855 / .906（Δ CI：OOF [+.015, +.025]；Dev [+.010, +.045]；Eval [−.001, +.030]） |
| log-loss | .800 / .609 / .589 | .853 / .586 / .620（OOF Δ [+.029, +.077]） |
| ECE | .133 / .065 / .085 | .162 / .087 / .118（OOF Δ [+.016, +.040]） |
| CNR recall | .567 / .609 / .886 | .685 / .783 / .943 |
