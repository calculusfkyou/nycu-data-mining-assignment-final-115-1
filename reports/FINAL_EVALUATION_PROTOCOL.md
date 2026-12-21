# Final Evaluation Protocol — CLARITY Eval 237 (Pre-Registration)

> **定位聲明**：**Locked evaluation of newly integrated systems following earlier teammate baseline evaluations.**（隊友先前已在 Eval 237 上評估部分基準模型；因此本研究**不宣稱整個團隊從未接觸 Eval**，而是對本次整合與審計後的新系統執行事前登錄、盲測鎖定、一次性離線評分。）
> **黃金標籤來源**：CSE-UOI `task1_eval_labels.txt`（commit `5d62a9b5cc865027588fed1ecddf484b4bf05190`，預期 SHA256 前綴 `d452123c7afd`），標記為 **public-label offline reevaluation**（非官方 leaderboard submission）。
> 機器可讀註冊檔：[final_evaluation_registry.json](../outputs/phase6_final/final_evaluation_registry.json)

## 1. 評估前已完成之鎖定條件

1. `dataset_integrity_audit.json`：確認 `folds_url_5fold.csv` Git Blob SHA = `93db904fd6353bc6d8b4413ada79cf6683c9b410`，`data/eval.csv` SHA256 = `8d70692c262985819c8d08e59e5e11b4ed984fd951aa4a2c016cf5439bfb374e`（內含 0 筆非空金標）。
2. `reproduction_audit.csv`：鎖定模型在 `LR_C_GRID = (0.03, 0.1, 0.3, 1.0)` 下達到 `0.0000` 精確重現（`F4b`/`F6` 為預期之 strict outer-fold 修正微差）。
3. `dependency_audit.csv`：確認 strict outer-fold 隔離通過 Fold-1 canary `0.0`，並誠實區分四級隔離等級。
4. `eval_asset_inventory.json`：4 份隊友盲測 Eval parquet（`sg42`, `d0`, `sg43`, `llama_concepts`）完成 237 筆 UID 對齊與雜湊記錄。

## 2. 預定角色與指標

- **主要研究模型**：`F4b_lr_stack_expert_probs`（strict 配方，完整 Train 3,448 訓練）。
- **主要融合公平對照組**：`F1_avg_3exp_E1_E2_E3`（使用與 `F4b` 完全相同的 `[E1, E2u, E3u]`）。
- **實用強基準**：`M3a_sg43_d0_avg_raw`（`E1 = 0.5 * (SG43_sel + D0_sel)`）。
- **主指標**：Macro-F1（3-class Clarity）。
- **次要指標**：Per-class P/R/F1、Accuracy、CNR recall、ECE-10、Log-loss、Brier score、Eval 真實分母下之 Mixed Exact / Collapse、Same False-Div / Const-Wrong、推論 token 與延遲成本。
- **統計檢定**：5,000 次 URL-clustered paired bootstrap（43 個 Eval URLs）、Exact McNemar、Holm-Bonferroni。

## 3. Eval 237 文本前處理與回合分組

- `interview_answer`：`\r\n → " "`，套用 `column_whitelist.json` 之 `SPEAKER_PREFIX_RE` 去除開頭發言者標記 1 次，並 `.strip()`。
- `interview_question`：`\r\n → " "`，`.strip()`（保留 `Q.` 與 Train/Dev 一致）。
- 回合分組：`(url_key, interview_answer_clean)` → **191 turns / 43 URLs / 237 rows**（嚴禁使用 `question_order`）。

## 4. Qwen3.5-9B 單卡推論設定

- 本地權重：`/mnt/NAS2/cthou/llm/models/Qwen3.5-9B`（rev `c202236235762e1c871ad0ccb60c8ee5ba337b9a`）。
- 伺服器：單張 GPU（`tensor_parallel_size=1`），`vLLM 0.34.0`，`dtype=bfloat16`，`max_model_len=8192`。
- 解碼：與 Phase 5 完全相同之 prompt、JSON schema、`quote_grounded` 驗證；`enable_thinking=False`、`temperature=0.0`、`top_p=1.0`、`seed=42`、`max_retries=3`。
- 執行項目：`exp3_evidence`（191 turns）與同一次服務期間之 `exp1_direct`（237 rows）。

## 5. Unavailable 模型處理原則

- 經 `prepare_eval_assets.py` 程式盤點，Phase 3 之 6 顆微調神經模型（`roberta_*`、`deberta_*`）僅保留 Train/Dev 預測（`neural_*.npz`），**未保存任何模型權重 checkpoints**。
- 依 Scope Freeze 原則，不進行大規模重訓，亦**絕不使用零向量、常數或其他模型替代**。
- 因此 **`Arch C`、`M6`、`M10` 正式標記為 Eval `unavailable`**，完整保留其 Train/Dev/Disjoint 成果與研究貢獻。

## 6. 盲測鎖定與一次性評分禁令

1. 所有可執行模型於不讀取金標下完成 237/237 預測，寫入 `outputs/phase6_final/frozen_predictions_manifest.json`（含 SHA256）。
2. 確認 manifest 完整且無失敗後，才下載 `task1_eval_labels.txt` 並執行 `score_frozen_eval.py` **一次**。
3. 評分後嚴禁調參、改權重、改門檻、換 Prompt、增刪候選模型或重新挑選 checkpoint。
