# CLARITY Phase 4 — Validation, Integrity & Leakage Dependency Audit

本報告針對所有本地已快取模型、第二層（Layer-2）後處理／融合模組與外部系統進行逐項驗證與資料依賴追溯。

## 一、資料切分、對齊與完整性檢查結果

| 檢查項目 | 結果 | 狀態 |
|---|---:|---|
| Train 列數 / Dev 列數 / Eval 列數（未讀標籤） | 3448 / 308 / 237 | PASS |
| Train 唯一 URL / Dev 唯一 URL / Eval 唯一 URL | 287 / 56 / 43 | INFO |
| 跨 Fold 出現的 URL 數 (`folds_url_5fold.csv`) | 0 | PASS |
| 跨 Fold 出現的 Turn 數 | 0 | PASS |
| 機率矩陣 NaN / Inf / Row-sum 異常數 | 0 | PASS |
| Label 順序與機率欄位順序 | `0=Clear Reply, 1=Ambivalent, 2=Clear Non-Reply` | PASS |
| Train 重複 `(Q, A)` 群組 / 列數 | 76 組 / 152 列 | INFO |
| Train 重複 `(Q, A)` 標籤衝突群組 / 列數 | 16 組 / 32 列 | WARNING |
| Dev 重複 `(Q, A)` 群組 / 列數 | 0 組 / 0 列 | INFO |
| Dev 重複 `(Q, A)` 標籤衝突群組 / 列數 | 0 組 / 0 列 | INFO |
| Train ∩ Dev 共用 URL 數（對應 Train 列 / Dev 列） | 39 個 URL（590 / 118 列） | WARNING |
| Train ∩ Dev 完全重複 `(Q, A)` 列數 | 0 列 | PASS |
| Train ∩ Eval 共用 URL / Dev ∩ Eval 共用 URL | 0 / 0 | PASS |

## 二、模型洩漏風險分級總覽（`model_registry.csv`）

| 分級 | 模型數 | 定義與涵蓋範圍 |
|---|---:|---|
| **A. Confirmed Out-of-Sample** | 22 | 所有第一層單模（`l2`, `l3a`, `l3b`, `eda_roberta`, 6 個 Track-3 Neural arms, `outputs/lr` baselines）、`trad3_nll_depth2`（真 Depth-2 巢狀）、無 L1 機率輸入的 `TextBGE Gate/Ranker` 與固定權重 `ensemble_raw`（註：固定權重 `(0.35, 0.40, 0.25)` 為觀察 OOF/Dev 後人工選定的超參數，無 per-fold 標籤擬合）。 |
| **B. Potentially Contaminated / Non-Nested** | 9 | `global_all7_nll`, `struct_routed_2route`, `struct_routed_3route`, `global_all7_softshrink`, `global_all7_softshrink_ranker`, `global_all7_classmult`, `global_all7_softshrink_classmult`, `ens_semneural_gate_fullranker`, `trad3_nll_outer_oof`。**雖然函式命名包含 `_Nested`，但外折驗證 `k` 時，用來訓練第二層模型的 `j != k` 折 L1 預測本身是由「看過 Fold `k` 標籤」的第一層模型產生！** |
| **C. Exploratory / In-Sample** | (見 Phase J) | Phase J 中凡是直接在 Dev 308 上挑選 threshold 或規則組合的模擬結果，皆標註為 `exploratory_in_sample`，並另附 5-fold grouped-by-URL cross-fitting 結果對照。 |
| **D. Unknown / Insufficient Metadata** | 13 | 外部系統（`CSE-UOI`, `CLaC`）無法完全排除公開 Dev/test 階段的 prompt/DCG/權重調整（且 `Gemini-3-Flash`/`Qwen3-235B` 使用了 `president` 欄位）；另含缺少逐列快取的歷史模型（`L0`, `L1`, `BGE emb LR`, `L4`）。 |

## 三、實測：Non-Nested Outer-OOF 第二層融合的樂觀偏差有多大？

利用 `outputs/subq_alignment/cache/base_depth2.npz` 既有的 10 組雙折排除快取（`exclude_12..45`），我們對 `L2 + L3a + L3b` 重建了**真正的 Depth-2 巢狀 NLL 融合**，直接對照使用外折 OOF 的非巢狀版：

- **`trad3_nll_depth2`（Confirmed OOS, True Depth-2）**：OOF Macro-F1 = **`0.5610`**
- **`trad3_nll_outer_oof`（Tier B, Non-Nested Outer-OOF）**：OOF Macro-F1 = **`0.5602`**
- **偏差（Outer-OOF − True Depth-2）**：**`-0.0008`**
- 各折學到權重差異極小（3 參數低自由度凸優化），因此**單純 3 模型線性 simplex 權重**的污染幅度有限；但對於高維非凸第二層（如 131 維 `SemNeuralGate` 或 50+ 維 `FullRanker`），先前實測已證明存在明確樂觀偏差（Non-Nested `0.6047` / `77 mixed_exact` vs Leak-Free `0.5970` / `55 mixed_exact`）。
- **下一輪 GPU 需重跑清單**：若要對 `global_all7_nll`、`struct_routed_3route`、`SemNeuralGate`、`FullRanker` 取得 Tier A 無污染確認，需為 6 個 Track-3 Neural 模型補建 Depth-2 內折 OOF（或改採固定權重／獨立 Holdout 驗證集）。

## 四、Train ∩ Dev 共用 URL 診斷（39 個 URL；Dev 中 118 / 190 切分）

Dev 308 列中有 **118 列** 來自與 Train 共用的 39 個訪談網址，**190 列** 來自完全未見過的新網址。

| Model | Dev All F1 (n=308) | Shared-URL F1 (n=118) | Disjoint-URL F1 (n=190) | Δ (Shared − Disjoint) |
|---|---:|---:|---:|---:|
| `tfidf_basic` | 0.4849 | 0.4496 | 0.5055 | -0.0559 |
| `l2_lgbm` | 0.5198 | 0.4761 | 0.5412 | -0.0651 |
| `l3a_lr3` | 0.5145 | 0.4537 | 0.5481 | -0.0945 |
| `l3b_lr9to3` | 0.5225 | 0.5175 | 0.5237 | -0.0062 |
| `eda_roberta_ce3` | 0.5641 | 0.4672 | 0.6192 | -0.1521 |
| `roberta_ce3` | 0.5721 | 0.4810 | 0.6213 | -0.1403 |
| `roberta_ce9to3` | 0.5438 | 0.5000 | 0.5681 | -0.0681 |
| `roberta_ce9to3_pair` | 0.5712 | 0.4674 | 0.6266 | -0.1591 |
| `roberta_ev_ce9to3_pair` | 0.5264 | 0.4476 | 0.5694 | -0.1218 |
| `deberta_ce3` | 0.5430 | 0.4821 | 0.5767 | -0.0946 |
| `deberta_ce9to3_pair` | 0.5917 | 0.5359 | 0.6227 | -0.0868 |
| `trad3_nll_depth2` | 0.5334 | 0.4868 | 0.5568 | -0.0700 |
| `ensemble_raw` | 0.5903 | 0.5415 | 0.6146 | -0.0731 |
| `global_all7_nll` | 0.5755 | 0.4699 | 0.6342 | -0.1643 |
| `struct_routed_3route` | 0.5820 | 0.4575 | 0.6484 | -0.1909 |
| `global_all7_softshrink_classmult` | 0.5942 | 0.4965 | 0.6455 | -0.1490 |
| `ens_textbge_gate_ranker` | 0.5822 | 0.5320 | 0.6076 | -0.0756 |
| `ens_semneural_gate_fullranker` | 0.5889 | 0.5368 | 0.6164 | -0.0796 |
| `clac_encoder_ens` | 0.7051 | 0.6124 | 0.7533 | -0.1409 |
| `clac_prompt_ens` | 0.7815 | 0.7586 | 0.7961 | -0.0375 |
| `cse_uoi_s1` | 0.7941 | 0.8140 | 0.7823 | +0.0317 |
| `cse_uoi_s2` | 0.8100 | 0.8402 | 0.7914 | +0.0488 |

> **解讀提醒**：`Shared-URL` 與 `Disjoint-URL` 兩組訪談本身的主題、總統、答覆長度與類別分布可能不同，因此差值也包含「訪談難度差異」而非純粹的記憶／洩漏（可從外部零樣本 LLM 也有差值交叉驗證）。更嚴謹的對照是從 Train 移除共用 39 個 URL（剩 2,858 列、248 URL）後重訓，以下引用先前 `outputs/turn_alignment/disjoint_dev.csv` 結果：

| Model (Disjoint Retrain, n_train=2,858) | Dev F1 | Mixed Exact /37 | Same False-Div /49 | Same Exact /49 |
|---|---:|---:|---:|---:|
| `L3b` | 0.5145 | 4 | 17 | 25 |
| `reorder` | 0.5251 | 5 | 17 | 25 |
| `rank_1` | 0.5313 | 6 | 13 | 28 |
| `split_rank` | 0.5367 | 8 | 13 | 28 |
| `force_same` | 0.5041 | 0 | 0 | 33 |
