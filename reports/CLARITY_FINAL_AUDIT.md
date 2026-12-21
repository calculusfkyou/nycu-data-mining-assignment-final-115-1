# CLARITY Phase 6 Final — Scientific Audit Report (`GOAL 1`)

> 審計日期：2026-12-21 ｜ 分支：`experiments-cthou` ｜ **Zero Eval Gold Accessed**
> 對應程式與輸出：[audit_goal1.py](../experiments/phase6_final/audit_goal1.py)、[dataset_integrity_audit.json](../outputs/phase6_final/dataset_integrity_audit.json)、[reproduction_audit.csv](../outputs/phase6_final/reproduction_audit.csv)、[dependency_audit.csv](../outputs/phase6_final/dependency_audit.csv)、[statistical_tests.csv](../outputs/phase6_final/statistical_tests.csv)、[calibration_summary.csv](../outputs/phase6_final/calibration_summary.csv)

## 1A. 資料集完整性與跨分支對齊審計

- **URL Fold 雜湊一致性**：`outputs/handoff/folds_url_5fold.csv` 之 Git Blob SHA 在本地與 `origin/experiments-cpoe` 皆為 `93db904fd6353bc6d8b4413ada79cf6683c9b410`（每個 `url_group_id` 僅對應 1 個 fold，`max_folds_per_url_group = 1`）。
- **切分筆數與 URL 結構**：
  | Split | Rows | Turns | URLs | 重複 `(url, q, a)` | 備註 |
  |---|---:|---:|---:|---:|---|
  | Train | 3,448 | 2,062 | 287 | 58 | HF 原始訓練集內建重複列（保留官方資料） |
  | Dev All | 308 | 191 | 56 | 0 | 39/56 URL（118 列）與 Train 重疊 |
  | Dev Disjoint-URL | 190 | — | 17 | 0 | Dev 之子集，**與 Dev 308 非獨立** |
  | Eval (盲測輸入) | 237 | 191 | 43 | 0 | 與 Train / Dev URL 重疊數 = **0 / 0** |
- **Eval 文本格式偏移（Text Drift）確認**：
  - Train / Dev：`interview_question` / `interview_answer` 開頭換行皆為 `0`，`SPEAKER_PREFIX_RE` 符合皆為 `0`。
  - Eval 237：`iq` 開頭 `\n` = `211/237`，`ia` 開頭 `\n` = `231/237`，`ia` 符合 `SPEAKER_PREFIX_RE`（含 `THE PRESIDENT.` 等）= `237/237`。
  - `question_order` 語意偏移：Train 為整場訪談層級 `[1, 73]`，Eval 為單回合層級 `[0, 2]`；因此 **Eval 嚴禁使用 `question_order` 分組**，改以 `(url_key, interview_answer_clean)` 分組得到精確 **191 個 turns**。
- **跨分支特徵與機率檢查**：
  - 類別與機率欄序全數鎖定為 `["Clear Reply", "Ambivalent", "Clear Non-Reply"]`。
  - `sg42` / `sg43` / `d0` 機率皆無 NaN/Inf，`max_row_sum_err = 0.0`。
  - Qwen3.5-9B `exp3_evidence` quote grounding rate：Train = `93.65%`、Dev = `94.48%`。
  - Llama-3.1-8B 16 RCN 概念特徵在 Train / Dev / Eval 皆 100% finite。

## 1B. 重現一致性審計（Reproduction Parity）

統一將 `LR_C_GRID` 鎖定為與 `config_p6.py` 完全一致的 `(0.03, 0.1, 0.3, 1.0)`（修正初版審計腳本誤用 `(0.01..3.0)` 所產生的 0.0016–0.0020 偏差後），所有鎖定模型重現結果如下（完整表見 [reproduction_audit.csv](../outputs/phase6_final/reproduction_audit.csv)）：

| Model | OOF (Orig → Repro) | Dev 308 (Orig → Repro) | Disjoint 190 | `abs_diff` (OOF / Dev) | 說明 |
|---|---:|---:|---:|---:|---|
| `Arch C (Original)` | 0.6741 → **0.6741** | 0.7259 → **0.7259** | 0.7542 | 0.0000 / 0.0000 | exact_match |
| `M6 (Extended Arch C)` | 0.6936 → **0.6936** | 0.7649 → **0.7649** | 0.8267 | 0.0000 / 0.0000 | exact_match |
| `M10 (Unified Full)` | 0.7043 → **0.7043** | 0.7753 → **0.7753** | 0.8212 | 0.0000 / 0.0000 | exact_match |
| `F4b (Expert LR Stack)` | 0.6931 → **0.6932** | 0.7920 → **0.7920** | 0.8307 | 0.0001 / 0.0000 | 移除 precomputed OOF 洩漏後預期微幅變動 |
| `F6 (Cond Gating)` | 0.7044 → **0.7050** | 0.7631 → **0.7631** | 0.8010 | 0.0006 / 0.0000 | 移除 precomputed `m9_oof` 洩漏後預期微幅變動 |
| `F1 (3-Expert Avg)` | 0.6832 → **0.6832** | 0.7354 → **0.7354** | 0.7730 | 0.0000 / 0.0000 | exact_match |
| `F2 (Fixed PoE CPoE)` | 0.7000 → **0.7000** | 0.7435 → **0.7435** | 0.7549 | 0.0000 / 0.0000 | exact_match |
| `F3 (Weighted PoE)` | 0.7037 → **0.7037** | 0.7462 → **0.7462** | 0.7572 | 0.0000 / 0.0000 | exact_match |
| `E1 (SG43+D0 Avg)` | 0.6817 → **0.6817** | 0.6741 → **0.6741** | 0.6695 | 0.0000 / 0.0000 | exact_match |

## 1C. 多層 OOF 相依性與 Canary 洩漏哨兵審計

對每一條 CPU 可重訓管線執行 **Fold-1 標籤翻轉哨兵測試（Canary Test）**：將 Fold-1 的標籤 `(y + 1) % 3` 翻轉後重新訓練，若 outer-fold 完全隔離，Fold-1 的 OOF 預測機率最大絕對差異必須為 **`0.0`**。

| 隔離等級（Honesty Tier） | 代表模型 | Canary Fold-1 `max|Δp|` | 重要限制說明 |
|---|---|---:|---|
| **Tier 1: `full_end_to_end_isolation`** | `Majority`, `TF-IDF+LR`, `E2u (Llama RCN LR)`, `M_llm_only_pure_no_enc_sib` | **0.0** | 完全不依賴微調 Encoder 或 `E1`-derived sibling 特徵；`M_llm_only_pure_no_enc_sib`（OOF **0.6667** / Dev **0.7128** / Disj **0.7455** / ECE **0.0088**）為真正的零耦合錨點。 |
| **Tier 2: `nested_meta_conditional_on_frozen_upstream_oof`** | `Arch C`, `M6` | **0.0** | CPU meta-learner 完全隔離，但條件於 Phase 3 凍結的 RoBERTa/DeBERTa/L3b OOF 預測（非端到端重訓）。 |
| **Tier 3: `nested_meta_conditional_on_val_selected_upstream_sel`** | `SG43 sel`, `D0 sel`, `E1`, `E3u`, `M10`, `F1`, `F2`, `F3`, `F4b`, `F6` | **0.0**（CPU meta 層） | 已修復 Level-2 OOF 洩漏；**但不可宣稱為完全零洩漏**，因為上游 `SG43`/`D0` 的 `sel` checkpoint 使用 validation fold 挑選 epoch（隊友 `log_history` 顯示 `SG43` `sel vs ep4-8 mean = +0.0316`、`D0 = +0.0195`），且 `E3u` 內含 `E1` 衍生之 `sib_ml_cr_gap_to_max`。 |
| **Tier 4: `pre_audit_exploratory_leaky_oof`**（歷史對照） | `F4b_pre_audit_leaky`, `F6_pre_audit_leaky` | **0.3133 / 0.3396** | 舊版 `e354f2a` 預先計算全訓練集 `e2u_oof`/`e3u_oof`/`m9_oof` 造成間接資訊流入；已保留為歷史對照並由 strict 版本取代。 |

> **關鍵誠實聲明**：雖然修復前後 Macro-F1 差距極小（`F4b`: `0.6931 → 0.6932`、`F6`: `0.7044 → 0.7050`），`sel` epoch 選擇偏差與上游凍結神經網路預測仍存在；`F4b` / `F6` / `M10` 均屬於「條件於凍結上游 `sel` 預測之嵌套 Meta-Learning」，並非端到端零洩漏。

## 1D. 統計有效性與解讀警戒

- **統一統計框架**：5,000 次 URL-clustered paired bootstrap 95% CI ＋ Exact McNemar 檢定 ＋ 各資料集內 Holm-Bonferroni 多重比較校正；統一回報 ECE-10、Log-loss 與 multiclass Brier score（`[0, 2]`）。
- **核心成對檢定摘要（Train Audited OOF / Dev 308 / Disjoint 190）**：
  - `F4b vs F1`（完全相同 3 專家，純隔離 learned stacking 效果）：
    - OOF：`ΔF1 = +0.0100`，95% CI `[-0.0020, +0.0221]`（**跨 0**），McNemar `p = 0.76879`（95 救回 vs 90 誤傷）。
    - Dev 308：`ΔF1 = +0.0566`，95% CI `[+0.0158, +0.0985]`，McNemar `p_holm = 0.33414`（13 救回 vs 6 誤傷）。
    - Disjoint 190：`ΔF1 = +0.0577`，95% CI `[+0.0071, +0.1198]`，McNemar `p_holm = 0.53369`。
  - `Arch C vs Base Only (A0)`：
    - OOF：`ΔF1 = +0.0588`，95% CI `[+0.0437, +0.0747]`，`p_holm < 1e-5`（415 救回 vs 244 誤傷）。
    - Dev 308：`ΔF1 = +0.1248`，95% CI `[+0.0560, +0.1798]`，`p_holm = 3.23e-4`。
- **四大解讀警戒**：
  1. **McNemar 檢定的是配對列正確率（Accuracy），而非 Macro-F1**；少數類別（CNR）改動會造成 Macro-F1 與 McNemar 結論分歧。
  2. **Dev 308 與 Disjoint 190 非獨立**（後者為前者子集），不可視為兩次獨立驗證。
  3. **多次檢視 Dev 偏差**：Track 2 超過 20 種候選組合在 Dev 檢視後鎖定 `F4b`，因此 `F4b` 在 Dev 的領先（`0.7920`）可能含有選擇偏差，**必須以尚未碰觸的鎖定 Eval 237 檢驗**。
  4. **極小 p 值不寫成 `0.00000`**：統一格式化為 `<1e-5` 或科學記號。
