# CLARITY 最終研究報告（Phase 1–6 Freeze）

> **專案**：NYCU Data Mining Final Project — SemEval-2026 Task 6 CLARITY（政治問答閃避偵測）
> **分支**：`experiments-cthou` ｜ **Pre-Eval Commit**：`7fda3a4` ｜ **隊友參考基準**：`origin/experiments-cpoe@2c25b22`
> **Eval 237 性質聲明**：**Locked evaluation of newly integrated systems following earlier teammate baseline evaluations**（public-label offline reevaluation，使用 CSE-UOI `task1_eval_labels.txt`，SHA256 前綴 `d452123c7afd`；非官方 leaderboard submission）。

---

## 1. Executive Summary

本研究從原始 EDA 發現的「**同答異標（Same-Answer Different-Subquestion）**」結構問題出發，走完傳統特徵工程、神經模型與對齊、錯誤挖掘、結構化 LLM 證據抽取（`Qwen3.5-9B`）、跨分支專家融合（對接隊友 `SG43` / `D0` 與 `Llama-3.1-8B` 16 概念分數），最終完成科學可信度審計與鎖定 Eval 237 一次性離線評分。

**三個核心結論：**
1. **結構化原文證據（`Qwen3.5-9B exp3_evidence`）獨立即具強大泛化力**：在 **零微調、無大型 Encoder** 下，Eval 237 達 **Macro-F1 = `0.8035`**（Accuracy **`0.8059`**，原文逐字佐證率 **`97.47%` [231/237]**），勝過同模型直接分類 `Qwen Direct (0.7685)` 達 **`+0.0350`**。
2. **跨分支多專家融合顯著改善機率校準，並於 Macro-F1 方向性領先單純 Encoder 與簡單平均**：
   - **`F6: Cond Gating`（實為 `~0.883×M9 + 0.117×E1` 近似常數凸組合）**：Audited OOF **`0.7050`**（全場最高，ECE `0.0200`）｜ Dev `0.7631` ｜ **Eval 237 = `0.8058`（最高，ECE `0.0433`）**。
   - **`F4b: Expert LR Stack`（主研究模型）**：Audited OOF `0.6932` ｜ Dev **`0.7920`** ｜ Disjoint **`0.8307`** ｜ **Eval 237 = `0.7960`**（**Brier `0.2713` / Log-loss `0.4545` 全場最低**；勝 `F1` `+0.0152`、勝 `E1` `+0.0343`、勝 `F2 CPoE` `+0.0193`）。
3. **審計與 Eval 校正了早期樂觀敘事**：`F4b` 在 Dev 的大幅領先（`+0.1179` vs `E1`）於 Eval 收斂至 `+0.0343`；且因 Eval 237 僅 43 個 URLs，所有成對比較之 95% URL-bootstrap CI 皆跨 0，因此我們**不宣稱 Macro-F1 在 Eval 上已達統計顯著優越**。

---

## 2. Original Research Questions

1. **RQ1（結構痛點）**：為何政治訪談中同一段回答會對應不同子問題且產生不同清晰度標籤？模型能否真正讀取子問題專屬資訊？
2. **RQ2（原創 `Arch C`）**：在不依賴隊友大型微調 Encoder 下，弱本地模型（~0.60）加上 `Qwen3.5-9B` 結構化語意證據能否顯著提升分類與同答異標辨識力？
3. **RQ3（跨分支融合）**：結合隊友 `SG43+D0`、`Llama-3.1-8B` 16 概念與 `Qwen` 證據後，學到的 Stacking（`F4b`）是否優於使用完全相同專家的簡單平均（`F1`）？
4. **RQ4（可信度與泛化）**：既有 0.70+ OOF 與 0.79 Dev 成績是否受 multi-level OOF 洩漏或 `sel` 偏差影響？在真正未重疊訪談的 Eval 237 上是否仍成立？

---

## 3. Dataset and EDA（本地實測驗證）

透過 `audit_goal1.py`（[dataset_integrity_audit.json](../outputs/phase6_final/dataset_integrity_audit.json)）確認跨分支共享固定 `folds_url_5fold.csv`（Git Blob SHA = `93db904fd6353bc6d8b4413ada79cf6683c9b410`，每個 URL 群組僅屬 1 fold）。

| Split | Rows | Turns | URLs | 回答字數中位數 / P90 | 重複 `(url,q,a)` | 關鍵結構差異 |
|---|---:|---:|---:|---:|---:|---|
| Train | 3,448 | 2,062 | 287 | 207 / 698\* | 58 | CR 30.5% / Amb 59.2% / CNR 10.3%；單一標註者 |
| Dev All | 308 | 191 | 56 | 291.5 / 672.7 | 0 | **39/56 URL（118 列）與 Train 重疊**；3 位標註者 |
| Dev Disjoint | 190 | — | 17 | 268.0 / 661.6 | 0 | **Dev 之子集（非獨立）**；CNR 僅 14 列 |
| **Eval 237** | 237 | **191** | 43 | **57 / 358**\* | 0 | **0 URL 重疊**；CR 35.9% / Amb 49.4% / CNR 14.8%；**`mixed=0, same=43, single=148`** |

\*`generalization_analysis.csv` 清理發言者前綴後統計為 `57 / 358` 字（原始未去前綴約 `59 / 360` 字）。
**重要前處理偏移（Text Drift）**：Train / Dev 之 `interview_question` / `interview_answer` 皆無開頭 `\n` 或發言者標記；Eval 237 則有 **`211/237` `iq` 開頭 `\n`、`231/237` `ia` 開頭 `\n`、`237/237` 符合 `SPEAKER_PREFIX_RE`**，且 `question_order` 為 `[0, 2]`（Train 為 `[1, 73]`），故 Eval 強制以 `(url_key, interview_answer_clean)` 分組。

---

## 4. Same-Answer Different-Subquestion Problem

- **Train / Dev 嚴重度**：Train 有 `416` 個 `strict_mixed` turns（同答異標）與 `480` 個 `strict_same` turns（同答同標）；Dev 有 `37` 個 `strict_mixed` 與 `49` 個 `strict_same`。
- **Eval 237 重大發現**：重新計算真實標籤後，**Eval 237 含 `strict_mixed = 0`、`strict_same = 43`、`single = 148` turns**。因此 Eval 237 無法測試 `Mixed Exact`，回合診斷改以 `Same False-Divergence`（越低越好）為主。
- **固定模型推論期 Sibling-Swap 干預驗證**（NLL-CV 診斷版固定模型，區別於重訓置換與 locked Macro-F1-CV 主模型；見 [arch_c_retrospective.csv](../outputs/phase6_final/arch_c_retrospective.csv)）：
  - `S2_arch_c_plus_sibling`：OOF `0.6172`（**`Δ = -0.0619`**，Mixed Exact `27/416`）；Dev `0.6473`（`Δ = -0.0613`，flip `11.36%`）。
  - `M6`：OOF `0.6448`（`Δ = -0.0507`，Mixed Exact `35/416`）；Dev `0.7133`（`Δ = -0.0515`，flip `10.06%`）。
  - `M9`：OOF `0.6653`（`Δ = -0.0354`，Mixed Exact `53/416`）；Dev `0.6966`（`Δ = -0.0522`，flip `10.06%`）。
  - **`F4b`**：OOF `0.6706`（`Δ = -0.0212` vs clean `0.6918`，Mixed Exact `73/416`）；**Dev `0.7167`（`Δ = -0.0655` vs clean `0.7822`，95% CI `[-0.0973, -0.0405]`，Mixed Exact `→ 5/37`，flip `7.79%`）**。
  - 證實模型確實讀取子問題專屬證據，而非僅靠回答表面統計。

---

## 5. Baselines and Error Mining（本地結果 vs 前人／隊友）

- `Majority (Ambivalent)`：OOF `0.2478` / Dev `0.2672` / Eval `0.2203`。
- `TF-IDF + LR`：OOF `0.4880` / Dev `0.4072` / Eval `0.4886`。
- `Base-9 (A0)`（Phase 2/3 `X_base` 18 維：含 `ensemble_raw = 0.35*L3b + 0.40*DeBERTaPair + 0.25*RoBERTaPair`、`l3b_lr9to3`、`deberta_ce9to3_pair`、`roberta_ce3` 及跨全部 9 個 Base-9 模型之 `b9_vote_entropy`/`b9_disagreement_rate` 與 BGE 特徵）：OOF `0.6154` / Dev `0.6011` / Disj `0.6258`（Mixed Exact 僅 `48/416` OOF、`5/37` Dev）。
- 隊友基準（`origin/experiments-cpoe`，`sel` 協定）：`SG43 sel` OOF `0.6641` / Dev `0.6868` / Eval `0.7793`；`D0 sel` OOF `0.6738` / Dev `0.6772` / Eval `0.7172`。

---

## 6. Arch C and Structured Evidence（我方獨立原創貢獻）

`Arch C` 不使用隊友任何大型 Encoder，將 `Base-9 (18d)` 與 `Qwen3.5-9B exp3_evidence` 乾淨特徵（7d，移除常數 `projection_match`）交給 L2 LR 融合：

| 消融階層（Nested URL CV） | OOF F1 | Dev 308 F1 | Disj 190 F1 | Dev Mixed | Dev SameFD |
|---|---:|---:|---:|---:|---:|
| `A0 Base Only` (18d) | 0.6154 | 0.6011 | 0.6258 | 5/37 | 9/49 |
| `Sufficiency Only` (4d, 無 Base) | 0.5436 | 0.5973 | 0.5296 | 12/37 | 9/49 |
| `Evidence Full Only` (7d, 無 Base) | 0.5455 | 0.6005 | 0.5556 | 9/37 | 5/49 |
| `A1 Base + Suff Only` (22d) | 0.6698 | 0.7284 | 0.7462 | 16/37 | 5/49 |
| `A2 Base Without Suff` (21d) | 0.6577 | 0.6962 | 0.7297 | 12/37 | 3/49 |
| **`A3 Arch C Original`** (25d) | **0.6741** | **0.7259** | **0.7542** | **16/37** | **4/49** |
| `S2 Arch C + Sibling` (32d) | 0.6782 | 0.7086 | 0.7396 | 17/37 | 5/49 |
| **`M6 (Arch C + Sib + Llama 16 RCN)`** (48d) | **0.6936** | **0.7649** | **0.8267** | **17/37** | **4/49** |
| `M10 Unified Full` (57d) | 0.7043 | 0.7753 | 0.8212 | 14/37 | 4/49 |

- **為何兩組單獨 ~0.60 的特徵能融合到 `0.7259`（`+0.1248` vs Base, `p_holm = 3.23e-4`；OOF `+0.0588`, `p_holm < 1e-5`）？** 因為 `Base-9` 擅長統計詞彙與邊界機率（CNR / Amb），而 `Qwen Evidence` 提供明確的語意充分性與引文佐證（Mixed Exact 從 `5/37` 躍升至 `16/37`），兩者錯誤高度不重疊。
- **移除 Sufficiency 後仍有顯著增益**：`A2` 仍達 OOF `0.6577` / Dev `0.6962`（靠 `quote_grounded` 與 `missing_info_empty`）。
- **真正零 Encoder 耦合錨點**：`M_llm_only_pure_no_enc_sib`（僅用 Llama 16 RCN ＋ Qwen 證據，不含 `E1`-derived `sib_ml_cr_gap_to_max`）仍達 **OOF `0.6667` / Dev `0.7128` / Disj `0.7455` / ECE `0.0088`**（canary `0.0`）。

---

## 7. Teammate Encoder and Concept Expert

- 隊友提供 `SG43`（RoBERTa-large）、`D0`（DeBERTa-v3-large）之 `sel` 機率與 `Llama-3.1-8B` 16 R/C/N 概念分數（shared-prefix KV cache + batched suffix，無生成 tokens）。
- 我們透過隊友 `log_history_fold{1..5}.json` 審計出 **`sel` epoch 選擇差距**：`SG43` `sel vs ep4-8 mean = +0.0316`、`D0 = +0.0195`（包含訓練進程與驗證折選點變異）。

---

## 8. F4b Expert Fusion & Strict Isolation

- **架構**：`[E1 (SG43+D0 avg), E2u (Llama 16 RCN LR), E3u (Qwen Evid+Sib LR)]` → 9 維 `StandardScaler + LR`（Full-train locked **`C=0.3`**，Macro-F1 CV；診斷檔 `f4b_lr_coefficients.json` 以 NLL CV 選得 `C=0.03`）。
- **耦合透明揭露**：`E3u` 內含 `sib_ml_cr_gap_to_max`（衍生自 `E1 P(CR)`），因此三專家並非完全獨立。
- **Outer-Fold 洩漏修復**：舊版 `e354f2a` 的 `F4b` / `F6` 預先計算全訓練集 `e2u_oof`、`e3u_oof`、`m9_oof`，Fold-1 canary 分別高達 **`0.3133`** 與 **`0.3396`**；改為 strict outer-fold isolation 後 canary 全數降至 **`0.0`**（OOF：`F4b 0.6931 → 0.6932`、`F6 0.7044 → 0.7050`）。

---

## 9. Ablations and Expert Complementarity

- **三專家互補性（Train Audited OOF, n=3,448）**：
  - 各自獨對：`Only E1 = 203 (5.89%)`、`Only E2 = 139 (4.03%)`、`Only E3 = 207 (6.00%)`；全錯 = `383 (11.11%)`（`CR=219, Amb=57, CNR=107`）；**Oracle ≥1 正確 = `88.89%`（Dev `93.51%`、Disjoint `94.74%`）**。
  - **關鍵弱點互補**：`E3u` 的 `CNR recall` 僅 **`0.1685`**（F1 CNR `0.2570`；Disjoint `0.0000`），但 **`Mixed Exact = 140/416`（勝 `E1` `128/416`！）**；`E1` 則貢獻最強 `CNR recall (0.6124)`。
  - **意見分歧裁決**：當 `E2` 與 `E3` 一致反對 `E1`（Dev **`48` 筆**），`E1` 正確率僅 **`27.08%`**，而 `F4b` 跟隨 `E2+E3` **`42/48` 次**並取得 **`77.08%`** 正確率。
- **7 子集專家消融（Strict Stacking，統一加掛 meta-LR，OOF / Dev / Disj；與 `unified_scoreboard.csv` 原始單專家分數區別）**：
  - 單專家（stacked wrapper）：`E1 = 0.6680/0.6837/0.6869`、`E2 = 0.5832/0.6167/0.6587`、`E3 = 0.5456/0.5782/0.5183`（去 `E1` 耦合 `E3_pure = 0.5427/0.5748/0.5131`）。
  - 雙專家：`E1+E2 = 0.6753/0.7294/0.7615`、`E1+E3 = 0.6889/0.7389/0.7468`、`E2+E3 = 0.6630/0.7200/0.7512`。
  - 三專家：`F4b Original = 0.6932/0.7920/0.8307`；**去耦合診斷版 `E1+E2+E3_no_enc_sib_diag = 0.6949/0.7832/0.8126`**（證明增益並非來自 `E1→E3` 耦合！）。
- **`F4b` vs `F1` 簡單平均（完全相同專家機率）**：
  - `F1 Equal Avg`：`0.6832 / 0.7354 / 0.7730 / Eval 0.7808`
  - `F1 + Prior Intercept Only`（診斷）：`0.6839 / 0.7354 / 0.7730`（單純類別先驗偏移在 Dev 增益為 `0.0000`）
  - `Scalar Weighted Avg`（診斷 `w=[0.4274,0.2839,0.2887]`）：`0.6884 / 0.7203 / 0.7592`（單純純量權重反而傷 Dev `-0.0151`）
  - **`F4b 9×3 LR Stack`**：`0.6932 / 0.7920 / 0.8307 / Eval 0.7960` — 學到類別專屬專家信任權重（locked `C=0.3`：`Out:CNR` 給 `E1_CNR +0.42`、`E3_CR -0.21`；`Out:CR` 給 `E3_CR +0.32`、`E3_CNR -0.33`。NLL-CV 診斷 `C=0.03` 同方向：`+0.40 / -0.19 / +0.30`），但需記住相關特徵下的線性係數屬於關聯而非因果。

---

## 10. Final Evaluation — Locked Eval 237（Public-Label Offline Reevaluation）

| Model | Role | Audited OOF | Dev 308 | Disj 190 | **Eval 237 F1** | Eval Acc | Eval ECE-10 | Eval Brier | Eval LL | Eval SameFD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Majority (Ambivalent)` | ref | 0.2478 | 0.2672 | 0.2646 | **0.2203** | 0.4937 | 0.5063 | 1.0127 | 8.1611 | 0/43 |
| `TF-IDF + LR` | ref | 0.4880 | 0.4072 | 0.3989 | **0.4886** | 0.5359 | 0.0463 | 0.5639 | 0.9201 | 8/43 |
| `SG43 sel` | ref | 0.6641 | 0.6868 | 0.7194 | **0.7793** | 0.7679 | 0.1233 | 0.3617 | 0.7601 | 12/43 |
| `D0 sel` | ref | 0.6738 | 0.6772 | 0.6460 | **0.7172** | 0.7173 | 0.1587 | 0.4161 | 0.7751 | 14/43 |
| `E1: SG43+D0 Avg` | practical base | 0.6817 | 0.6741 | 0.6695 | **0.7617** | 0.7553 | 0.1244 | 0.3657 | 0.6747 | 13/43 |
| `E2: Llama 16 RCN LR` | ref | 0.5870 | 0.6429 | 0.6777 | **0.7139** | 0.7257 | 0.0488 | 0.3919 | 0.6189 | **5/43** |
| `Qwen Direct (exp1)` | ref | — | 0.6520 | 0.6737 | **0.7685** | 0.7932 | — | — | — | 9/43 |
| **`Qwen Evidence (exp3)`** | ref | 0.6492 | 0.7045 | 0.7282 | **0.8035** | **0.8059** | — | — | — | 12/43 |
| `E3: Qwen Evid+Sib LR` | ref | 0.5492 | 0.5972 | 0.5183 | **0.6929** | 0.7637 | 0.0750 | 0.3700 | 0.6123 | 11/43 |
| `F1: 3-Expert Avg` | primary ctrl | 0.6832 | 0.7354 | 0.7730 | **0.7808** | 0.7806 | 0.1158 | 0.3084 | 0.5180 | 16/43 |
| `F2: 3-Expert Fixed PoE` | ref ctrl | 0.7000 | 0.7435 | 0.7549 | **0.7767** | 0.7722 | 0.1457 | 0.3545 | 0.7509 | 10/43 |
| **`F4b: Expert LR Stack`** | **primary** | 0.6932 | **0.7920** | **0.8307** | **0.7960** | 0.7975 | 0.0718 | **0.2713** | **0.4545** | 14/43 |
| **`F6: Cond Gating`** | **primary** | **0.7050** | 0.7631 | 0.8010 | **0.8058** | 0.8017 | **0.0433** | 0.2725 | 0.4566 | 11/43 |
| `Arch C / M6 / M10` | primary | 0.6741–0.7043 | 0.7259–0.7753 | 0.7542–0.8267 | `unavailable` | — | — | — | — | — |

**Eval 237 關鍵解答**：
- `F4b` 的 Dev 優勢（`+0.1179` vs `E1`）在 Eval 上**收斂至 `+0.0343`**（仍方向性領先 `F1 +0.0152`、`SG43 +0.0167`、`F2 +0.0193`），且 **Log-loss (`0.4545`) 與 Brier (`0.2713`) 全場最佳**。
- **`Qwen Evidence (exp3)`** 在回答較短（清理後中位數 `57` 字 / 原始 `59` 字）且無 `strict_mixed` 回合的 Eval 上表現極強（**`0.8035`**，甚至高於 `F4b` `0.7960`）。
- **`F6`**（近似常數 `~0.883×M9 + 0.117×E1` 混合，Eval `g(u) ∈ [0.8808, 0.8841]`；**`0.8058` 屬於 `F6`，非獨立 `M9`**；`M10` 相對 `M9` 同時多了 `sg42` 與 `X_base`）拿下全場最高 Macro-F1 (**`0.8058`**) 與最佳 ECE (**`0.0433`**)。
- **`E2 (Llama)`** 在 Eval 取得最低 `SameFD = 5/43`。

---

## 11. Routing and Cost（實測 vs 模型估算）

來自 Track 3（[routing_cost_summary.csv](../outputs/phase6_final/routing_cost_summary.csv)）之 `M9` 實測成本拆解（`u_marg_f1`, Row budget = 25%）：
- **Row 比例**: `25.0%` ｜ **Turn 比例**: `32.4%`（因 Sibling 特徵需整回合 Qwen 推論）。
- **Qwen 實測**：Prompt token `33.1%`、Generation token **`36.9%`**、4:1 加權 **`35.1%`**、實測總延遲 **`36.7%`**。
- **Combined Weighted**（Qwen 4:1 + Llama shared-prefix）：`30.4%`（**不含** 100% 必須先跑的固定 Encoder `SG43+D0` 成本，亦不可宣稱「省 75% GPU」）。
- 全量成本參考：Qwen `exp3_evidence` Eval 237（`191 turns`）`163,204` prompt + `38,003` completion = `201,207` tokens，`sum(latency) = 1,113.41s`（6 workers 約 3.5 分鐘 wall）；`exp1_direct` Eval 237（`237 rows`）`135,534` prompt + `7,179` completion = `142,713` tokens，`sum(latency) = 305.22s`（`108.5s` wall @ 6 workers）；Train `exp3_evidence` 共 `2,062` turns（`sum(latency) = 25,540.9s`）。

---

## 12. Negative Results

- **動態 Router / Gating 未勝過靜態混合**：`F6` 在 `reg=0.5` 下學到 `sigmoid(b)=0.8832` 的近似常數混合；Track 3 動態路由無法在 25% 預算下同時保住全部增益與省下等比例 GPU。
- **純量加權平均與先驗偏移無法重現 `F4b`**：`F1 + Prior` 在 Dev `+0.0000`；`Scalar Weighted Avg` 反降 Dev `-0.0151`。
- **`E3u` 單獨用於少數類表現差**：`CNR recall = 0.1685`（Disjoint `0.0000`），不可單獨作為分類器替代 `E1`。
- **Retrained Sibling-Swap 低估子問題敏感度**：重新訓練時 LR 會降低嘈雜特徵權重；需搭配固定模型推論期干預才能揭露真實依賴。
- **隊友 D08 亦記錄的負面結果**（轉引自 `origin/experiments-cpoe`）：回合對比專家（`-0.002`）、聯合解碼（`Δ=0.000`）、風格專家（`-0.012`）皆未帶來穩定增益。

---

## 13. Statistical Validity

- **URL-clustered 5,000 次 bootstrap 95% CI**：
  - `OOF`：`Arch C vs A0` **`+0.0588 [+0.0437, +0.0747]`**（`p_holm < 1e-5`）；`F6 vs E1` **`+0.0233 [+0.0087, +0.0371]`**（`p_holm < 1e-5`）；`M10 vs E1` **`+0.0226 [+0.0061, +0.0394]`**（`p_holm = 1.27e-5`）；`F4b vs F1` `+0.0100 [-0.0020, +0.0221]`（跨 0）。
  - `Eval 237`（僅 43 URLs）：`F4b vs F1` `+0.0152 [-0.0007, +0.0406]`、`F4b vs E1` `+0.0343 [-0.0321, +0.0840]`、`F6 vs E1` `+0.0441 [-0.0250, +0.1022]`、`Qwen Evid vs Direct` `+0.0350 [-0.0417, +0.0950]` — **皆跨 0**。
- **URL 重抽模擬（5,000 次，[generalization_analysis.csv](../outputs/phase6_final/generalization_analysis.csv)）**：於 Train OOF 抽 56 URLs（中位數 **`665` rows**，因 Train 平均 `12.0` rows/URL 高於 Dev 的 `5.5` rows/URL，故真實 `308` row 波動帶應至少同樣寬）之 `F4b` 平均為 `0.6911 ± 0.0242`（95% 區間 `[0.6406, 0.7371]`，`P(sim ≥ 0.7920) < 0.0002`）；抽 17 URLs（中位數 `197` rows ≈ Disjoint `190`）為 `0.6845 ± 0.0507`（`P(sim ≥ 0.8307) = 0.0002`）。證明 Dev 的 `0.7920` 除了抽樣波動，亦來自 `E1` 5-fold 平均後校準大幅改善（OOF ECE `0.1449 → Dev 0.0688`）及 HF Dev 308 標註一致性 / 難易組成差異。

---

## 14. Limitations

1. **條件性隔離**：`F4b`/`F6`/`M10` 依賴 validation-selected `sel` 上游預測，不可稱為端到端零洩漏。
2. **Phase 3 checkpoints 遺失**：`Arch C`、`M6`、`M10` 在 Eval 237 上為 `unavailable`（`ensemble_raw = 0.35*L3b + 0.40*DeBERTaPair + 0.25*RoBERTaPair`，全部 9 個 Base-9 仍為 `b9_vote_entropy`/`b9_disagreement_rate` 所需；沿用 OOF 時理論重建需 6 次 Full Train 神經訓練［非 36 次］＋ L2/L3a/L3b ＋ BGE，但考量凍結與權重不可再現仍不補跑）。
3. **Eval 237 統計檢定力不足**：僅 43 URLs、237 rows、且 `strict_mixed = 0`；屬 public-label offline reevaluation 而非官方 leaderboard。
4. **文本分布偏移**：Eval 清理後回答中位數僅 **`57` 字**（原始 `59` 字；Train `207` / Dev `291.5`），使 `Qwen Evidence` 在短回答上尤具優勢，不必然等比例外推至長回答訪談。
5. **團隊曾有 Eval 先驗接觸**：隊友先前已在 Eval 評估基準，本次為整合系統之鎖定離線評估。
6. **模型選擇偏差**：`F4b` 在檢視 Dev 多組候選後被選為研究主對象，故 Eval 收斂屬正常預期。

---

## 15. Final Recommendations

1. **期末報告與簡報主軸**：以「`EDA 同答異標 → Qwen 結構化證據 (Arch C / exp3) → 多專家機率校準融合 (F4b / F6) → 誠實審計與 Eval 237 收斂`」作為完整敘事。
2. **實務部署建議**：若追求**零微調與最佳性價比/可解釋性**，首選 `Qwen3.5-9B exp3_evidence`（Eval `0.8035`，97.47% 原文佐證）；若追求**最佳機率校準、最低 Brier/Log-loss 與跨分布穩健性**，推薦 `F6`（OOF `0.7050` / Eval `0.8058` / ECE `0.0433`）或 `F4b`（Eval Brier `0.2713` / LL `0.4545`）。
3. **正式凍結**：不再開啟新模型家族、不調參、不追討 `avg4-8`。
