# FINAL FREEZE — CLARITY (`experiments-cthou`)

> **凍結日期**：2026-12-21 ｜ **負責分支**：`experiments-cthou`
> **狀態**：**RESEARCH FROZEN**（不再展開新 Phase、新模型家族或 Eval 後調參）

## 1. Source Revisions & Integrity Anchors

- **Starting Commit**: `e354f2a`
- **Pre-Evaluation Commit (before Eval gold access)**: `7fda3a4602ecadd2c1be32e3c5587b3c443889d9`
- **Teammate Reference (read-only)**: `origin/experiments-cpoe@2c25b22`
- **Shared Folds Git Blob SHA**: `93db904fd6353bc6d8b4413ada79cf6683c9b410`
- **Blind `data/eval.csv` SHA256**: `8d70692c262985819c8d08e59e5e11b4ed984fd951aa4a2c016cf5439bfb374e`
- **Eval Gold `task1_eval_labels.txt` SHA256**: `d452123c7afdd62a20aa84157572dec0a5559260055a4577376c46aed9b11fba`（CSE-UOI commit `5d62a9b5cc865027588fed1ecddf484b4bf05190`）

## 2. Frozen Scope & Configurations

- **Primary 5 Locked Models**:
  - `Arch C` (`our_arch_c_nested_clean`): OOF `0.6741` / Dev `0.7259` / Disj `0.7542` / Eval `unavailable`
  - `M6` (`M6_archc_plus_llama_concepts`): OOF `0.6936` / Dev `0.7649` / Disj `0.8267` / Eval `unavailable`
  - `M10` (`M10_unified_full`): OOF `0.7043` / Dev `0.7753` / Disj `0.8212` / Eval `unavailable`
  - `F4b` (`F4b_lr_stack_expert_probs`, strict): OOF `0.6932` / Dev `0.7920` / Disj `0.8307` / Eval `0.7960`
  - `F6` (`F6_conditional_gating`, strict): OOF `0.7050` / Dev `0.7631` / Disj `0.8010` / Eval `0.8058`
- **Key Locked References on Eval 237**: `Qwen Evidence (exp3) = 0.8035`, `F1 (3-Expert Avg) = 0.7808`, `SG43 sel = 0.7793`, `F2 (Fixed PoE CPoE) = 0.7767`, `Qwen Direct (exp1) = 0.7685`, `E1 (SG43+D0 Avg) = 0.7617`, `D0 sel = 0.7172`, `E2 (Llama 16 RCN LR) = 0.7139`, `E3 (Qwen Evid+Sib LR) = 0.6929`, `TF-IDF+LR = 0.4886`, `Majority = 0.2203`.
- **Hyperparameter Grid**: `LR_C_GRID = (0.03, 0.1, 0.3, 1.0)`；`F6 reg = 0.5`；`Qwen3.5-9B rev c202236235762e1c871ad0ccb60c8ee5ba337b9a`（`think=False`, `temp=0.0`, `top_p=1.0`, `seed=42`）。

## 3. Evaluation Protocol & Post-Eval Integrity

- Eval 237 評分屬於 **public-label offline reevaluation**（非官方 leaderboard submission）。
- 所有 13 個可執行模型皆於 **不讀取 Eval gold** 下完成盲測預測鎖定（[frozen_predictions_manifest.json](outputs/phase6_final/frozen_predictions_manifest.json)），僅於鎖定驗證通過後執行 `score_frozen_eval.py` 一次，**零事後調參**。
- `turn_15`（2 rows, 797 answer words）曾遇 JSON delimiter 錯誤，於盲測推論階段（無金標）以 `max_tokens=2048, temp=0.1, seed=43` 重試補齊；最終 `exp3_evidence` 達成 `191/191 turns`、`237/237 rows`、`0 failures`、`97.47%` quote grounding。

## 4. Key Deliverables

- [CLARITY_FINAL_RESEARCH_REPORT.md](reports/CLARITY_FINAL_RESEARCH_REPORT.md)（15 節完整報告）
- [CLARITY_FINAL_HANDOFF.md](reports/CLARITY_FINAL_HANDOFF.md)（2–3 頁組員 10 分鐘交接）
- [CLARITY_FINAL_AUDIT.md](reports/CLARITY_FINAL_AUDIT.md)（科學審計與 canary 隔離報告）
- [FINAL_EVALUATION_PROTOCOL.md](reports/FINAL_EVALUATION_PROTOCOL.md)（事前登錄協定）
- [CLARITY_MODEL_CARDS.md](reports/CLARITY_MODEL_CARDS.md)（5 主模型完整卡片）
- [CLARITY_PRESENTATION_KIT.md](reports/CLARITY_PRESENTATION_KIT.md)（8 頁簡報素材與 8 題 Q&A）
- `outputs/phase6_final/`（所有 CSV、JSON manifest、8 張 16:9 圖表、免 GPU 可攜包 `portable/`）

## 5. Known Limitations

1. `F4b`/`F6`/`M10` 條件於 validation-selected `sel` 上游預測（非端到端零洩漏）。
2. `Arch C`/`M6`/`M10` 缺少 Phase 3 checkpoints，Eval 標記 `unavailable`。
3. Eval 237 僅 43 URLs 且 `strict_mixed = 0`，所有成對 Macro-F1 bootstrap 95% CI 皆跨 0。
4. `F6` 實測近似靜態凸組合（`sigmoid(b) = 0.883`），非動態逐題 Gating。
5. `E3u` 內含 `E1`-derived `sib_ml_cr_gap_to_max`（去耦合診斷不影響結論）。

## 6. Reproducibility Commands

### Level 1 — GitHub Clone 即可執行（免 GPU / 免資料 / 免 LLM）
```bash
python experiments/phase6_final/cli.py --mode cached
python experiments/phase6_final/cli.py --mode verify
python experiments/phase6_final/cli.py --mode reproduce-f4b
python experiments/phase6_final/cli.py --mode figures
```

### Level 2 — 本地快取重算（CPU）
見 [reproducibility_manifest.json](outputs/phase6_final/reproducibility_manifest.json) 內之 `level2_local_cache_cpu_rebuild` 與 `gitignored_local_assets` 雜湊清單。
