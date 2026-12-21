# CLARITY Phase 6 實驗結果報告
*(Tracks 0–3：跨分支 Evidence–Concept 統一融合與 Macro-F1 感知效用路由)*

- **日期**：2026-12-21
- **分支 / 來源**：`experiments-cthou`（整合 `origin/experiments-cpoe @ 2c25b224` 公開 Parquets，`sel` 協定）
- **計算資源**：**0 GPU / 0 新 LLM API 或推論 / 0 Eval 237 窺探**
- **預註冊設計與 Phase 5 稽核附錄**：[CLARITY_Phase6_Unified_Design.md](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/reports/CLARITY_Phase6_Unified_Design.md)
- **可重現程式目錄**：[experiments/phase6_unified/](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/phase6_unified/)
- **主要數據表**：[outputs/phase6_unified/](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/)

---

## 執行摘要（Executive Summary）

Phase 6 Tracks 0–3 在**完全零額外 GPU 推論**的條件下，完成了跨分支（`experiments-cpoe` 的強 Fine-Tuned Encoder 與 16 維 Llama-3.1-8B Concepts × `experiments-cthou` 的 Qwen3.5-9B 結構化證據與同回合相對特徵）的統一評估、嚴格 Placebo 驗證、6 種融合律比較與 Macro-F1 感知路由實驗。核心里程碑如下：

1. **打破 0.70 Pooled OOF 門檻**：統一模型 **`M10_unified_full`** 達到 **OOF `0.7043`**（`ECE=0.0208`）、**Dev `0.7753`**、**Disjoint-190 `0.8212`**（`Mixed 14/37`, `SameFD 4/49`），其中 Disjoint-190 已超越前人強系統 `CLaC Prompt (0.7961)` 與 `CSE-UOI S2 (0.7914)`。
2. **零大型 Encoder 微調也能擊敗強 Encoder**：僅用我方弱 Base + 兩顆開源 8B/9B LLM 特徵的 **`M6_archc_plus_llama_concepts`**（無任何 RoBERTa-large / DeBERTa-v3-large）即達 **OOF `0.6936` / Dev `0.7649` / Disjoint-190 `0.8267`**，且 **`StrictMixed Exact = 17/37`、`Same False-Div = 4/49`**！
3. **學習式／校準式融合徹底修復 `CPoE` 校準崩潰**：固定 `F2_fixed_poe_3exp_CPoE` 雖然 OOF 有 `0.7000`，卻造成 **`ECE = 0.1853, Log-loss = 1.1933`**；改用嚴格 outer-fold isolation 後的 **`F6_conditional_gating`** 達成全場最佳 **OOF `0.7050`**，同時把 **ECE 降 9.3× 至 `0.0200`、Log-loss 砍半至 `0.5828`**（Dev `0.7631`, `Mixed 16/37`, `SameFD 4/49`；註：`reg=0.5` 下 feature 權重收斂近 `0`，實質接近常數凸組合 `~0.883×M9 + 0.117×E1`）。
4. **`Arch C` 的結構化證據確實有效，非僅是標籤複述**：完全移除 `evidence_sufficiency` 後（`A2_base_plus_non_suff_only`），OOF 仍大漲 **`+0.0423`**、Dev 大漲 **`+0.0951`**；而將多子題證據做**同回合循環錯排（`Sibling-Swapped`）**後，Non-Suff 版 OOF 暴跌 **`-0.0389`**、Dev 暴跌 **`-0.0623`**、**`Mixed Exact` 從 `14/37` 崩塌至 `6/37`**！
5. **在強 Encoder（`SG43+D0`）之上只需路由 25% 題數就能微幅超越 100% 全量融合（但不可宣稱省 75% 推論成本）**：`enc_entropy @ 25% row budget` 將 **`SG43+D0`（OOF `0.6817`）拉升至 `0.7007`（`+71` net）**，微幅超過 100% 全量 `M9 Unified (0.6991)`；實測成本會計顯示這觸及 **`31.81%` 回合、`36.62%` Qwen 4:1 加權 Token（含 `37.93%` 生成 Token / `37.84%` 延遲）與 `26.88%` Llama 16-RCN Forward Token**（雙 LLM 合併 4:1 成本 **`32.42%`**，尚不含 100% 固定執行的 `SG43+D0` 推論成本）。

> [!IMPORTANT]
> **零洩漏聲明修正（Outer-Fold Isolation Audit 已完成）**：本報告已修復 `F3/F4b/F6` 與 Track 3 路由器的 **Level-2-on-Level-1-OOF 洩漏**，並通過 Fold-1 label-flip canary 檢驗（`max_abs_diff = 0.0`）。然而由於隊友 `sel` Encoder 仍使用 validation fold 選擇 epoch，且上游神經網路 OOF 無法在此重訓隔離，**所有含 `sel` Encoder 的 `0.70` OOF 結果皆標示為 `Tier1_OuterIsolated_NeuralOOF_Sel`，不可稱為「完全零洩漏」**。完全零耦合的 `M_llm_only_rcn_qwen_evid_sib`（無微調 Encoder）作為 `Tier0_ZeroLeak_ZeroCoupling` 基準：OOF `0.6656` / Dev `0.7258` / Disjoint-190 `0.7590`。

---

## 預註冊假說判決總表（H1–H6）

| 假說 | 判決 | 核心量化證據（誠實報告正反面） |
| :---: | :---: | :--- |
| **H1** 非充分度特徵具獨立增益 | **✅ 證實** | `A2_base_plus_non_suff_only` OOF `0.6577`（`+0.0423` vs `Base 0.6154`）、Dev `0.6962`（`+0.0951` vs `Base 0.6011`），遠勝 `Random (0.6119/0.5973)` 與 `Fold-Shuffled (0.6086/0.6016)` Placebo；加入 `SibQuote`（`S1`）更達 `Mix 14/37, SameFD 2/49`，但錯排 `P2` 跌回 `0.6237 / 0.6339 / Mix 6/37`。 |
| **H2** 同回合相對證據與配對重要性 | **🟡 部分證實** | 在 `Arch C` 層級，**`S2`（+7d Sibling）創 OOF 新高 `0.6782`（`+0.0041`）與 `Mixed 17/37`**，且錯排 `P1` 跌回 `0.6594 (-0.0188)` 與 `Mix 12/37 (-5)`；但 `S2` 在 Dev F1 略降至 `0.7086`（vs `A3 0.7259`，因 `Amb` 偏好提高而 `CNR` 召回略降）。在統一模型 `M9` 上錯排使 OOF 降 `-0.0090`、Disj 降 `-0.0222`，但 Dev 308 反而升 `+0.0167`（小樣本波動）。 |
| **H3** 跨分支整合超越單分支 | **✅ 證實** | `M10_unified_full`：OOF **`0.7043`**（vs `SG43 0.6641`, `D0 0.6738`, `Arch C 0.6741`）、Dev **`0.7753`**、Disjoint **`0.8212`**；`M9_unified_no_ourbase`：OOF **`0.6991`**、Dev **`0.7488`**、Disjoint **`0.8003`**。跨分支 `X8` Placebo（`0.6689/0.6681`）與 `RCN_shuf`（`0.6684/0.6644`）皆無增益。 |
| **H4** 校準／學習式融合勝過固定 `CPoE` | **✅ 證實** | `F2_fixed_poe_3exp_CPoE` OOF `0.7000` 但 **`ECE=0.1853, LL=1.1933`**；嚴格 outer-fold isolated 之 `F3_weighted_temp_poe`（`0.7037, ECE=0.0204, LL=0.5876`, Holm `p=0.0166`）、`F4_lr_stack_unified_raw`（`0.6991, ECE=0.0233, LL=0.5859`）、**`F6_conditional_gating`（`0.7050, ECE=0.0200, LL=0.5828`, Dev `0.7631`, Holm `p=0.00077`）**全面修復校準（ECE 降 8.0×–9.3×）。 |
| **H5** Macro-F1 感知路由器勝過 `u_acc` 與 `b9_entropy` | **🟡 部分證實（含負面發現）** | **負面結果**：反先驗樣本加權 **`u_f1_sw`** 在嚴格 OOF（`0.6260`）與 Judge Dev（`0.6485`）明顯退步，不建議部署。**正面結果**：邊際乘數版 **`u_marg_f1`（nested outer `α`，full `α=4.0`）** 在嚴格 OOF 優於 `u_acc`（`0.6378/+171` vs `0.6318`），且零樣本轉移至 **Judge (`A3`)** 取得最佳 Dev **`0.6814 (+25)`** / Disjoint **`0.7363 (+19)`**，勝過 `b9_vote_entropy`（`0.6797/+22`, `0.7082/+13`）。 |
| **H6** `Router → Stacking` 優於 `Hard Override` 且強 Encoder 仍受益 | **🟡 部分證實** | **強 Encoder 仍強烈受益（✅）**：`SG43+D0 → enc_entropy @ 25% rows (31.8% turns, 32.4% 雙 LLM 4:1 成本) → M9 Unified` 達 OOF **`0.7007 (+71)`**，超過 100% `M9 (0.6991)`；Dev `u_acc` 達 `0.7250 (+11)`。**Stacking vs Override（❌ 反轉）**：在弱基準 25% 預算下，直接路由至 **`A2/A3 Override`**（Dev `0.6672 / 0.6814`）反而優於 `A1 Arch C+Sib`（`0.6452`），因 `A1` 錨定弱基準導致 25% Oracle 上限較低（`0.7919` vs `0.8544`）。 |

---

## 1. Track 0：統一協定基準與重現驗證

所有分數皆由同一評估器 [metrics_p6.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/phase6_unified/metrics_p6.py) 計算（隊友模型為 Git 既有之 `sel` Parquets，與其 `cpoe.json` 完全一致至小數點後第三位）。完整表格見 [t0_unified_baselines.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t0_unified_baselines.csv)。

| 模型 | 來源/協定 | Pooled OOF | Fold-Mean±Std | Dev 308 | Disjoint-190 | Dev ECE-10 | Dev LL | Dev Mixed (/37) | Dev SameFD (/49) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `our_l3b_lr9to3` | 我方 Base | 0.5509 | — | 0.5225 | 0.5237 | — | — | — | — |
| `our_roberta_ce3` | 我方 Base | 0.5890 | — | 0.5721 | 0.6213 | — | — | — | — |
| `our_deberta_ce9to3_pair` | 我方 Base | 0.5210 | — | 0.5917 | 0.6227 | — | — | — | — |
| `our_internal_ensemble_raw` | 我方 Base | 0.6026 | — | 0.5903 | 0.6146 | — | — | 5 | 11 |
| `our_qwen_exp3_evidence` | Qwen 9B ZS | 0.6492 | — | 0.7045 | 0.7282 | — | — | 11 | 11 |
| `our_qwen_exp5_judge` | Qwen 9B ZS | — | — | 0.7319 | 0.7584 | — | — | 11 | 11 |
| `our_arch_c_nested_clean` | 我方 Stacking | 0.6741 | — | 0.7259 | 0.7542 | — | — | **16** | **4** |
| `cpoe_concepts_rcn_lr` | Llama 8B LR | 0.5881 | 0.5871±0.0171 | 0.6360 | 0.6625 | 0.1265 | 0.7431 | 10 | 12 |
| `cpoe_sg42_sel` | RoBERTa-L (`sel`) | 0.6645 | 0.6631±0.0095 | 0.6955 | 0.7308 | 0.1027 | 0.7367 | 10 | 12 |
| `cpoe_sg43_sel` | RoBERTa-L (`sel`) | 0.6641 | 0.6650±0.0156 | 0.6868 | 0.7194 | 0.0923 | 0.6732 | 11 | 11 |
| `cpoe_d0_sel` | DeBERTa-v3-L (`sel`) | 0.6738 | 0.6732±0.0157 | 0.6772 | 0.6460 | 0.0956 | 0.6132 | 11 | 13 |
| `cpoe_poe_sg43_sel` | 固定 CPoE (`sel`) | 0.6739 | 0.6745±0.0127 | 0.6791 | 0.7009 | **0.1182 ↑** | 0.6566 | 13 | 5 |
| `ext_clac_encoder` | 外部 Hard Label | — | — | 0.7051 | 0.7533 | — | — | 7 | 5 |
| `ext_clac_prompt` | 外部 Hard Label | — | — | 0.7815 | 0.7961 | — | — | 14 | 8 |
| `ext_cse_uoi_s2` | 外部 Hard Label | — | — | **0.8100** | 0.7914 | — | — | **18** | 7 |

---

## 2. Track 1：`Arch C` 深度解剖、5 項 Placebo 與同回合相對證據

完整數據見 [t1_arch_c_ablation_placebo.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t1_arch_c_ablation_placebo.csv)、[t1_stacking_models.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t1_stacking_models.csv) 與 [t1_judge_vs_arch_c.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t1_judge_vs_arch_c.csv)。

![Arch C Ablation and Placebo Controls](../outputs/phase6_unified/figures/fig_p6_01_arch_c_ablation_placebo.png)

### 2.1 關鍵消融與 Placebo 證據（Nested URL 5-Fold CV）
- **基礎與隨機對照組**：`A0_base_only`（OOF `0.6154` / Dev `0.6011` / `Mix 5/37`）；`P3_prior_only`（`0.6270` / `0.6074`）、`P4_random_evid_10seed`（`0.6119` / `0.5973`）、`P5_fold_shuffled_evid_10seed`（`0.6086` / `0.6016`）皆證明增益並非來自維度增加或先驗調整。
- **去掉 `evidence_sufficiency` 仍大幅領先**：`A2_base_plus_non_suff_only`（僅用 `quote_grounded`, `log1p_quote_words`, `missing_info_empty`）達 **OOF `0.6577`（`+0.0423`） / Dev `0.6962`（`+0.0951`） / `Mix 12/37` / `SameFD 3/49`**；再加 4 維無充分度引文競爭特徵 `S1` 達 **OOF `0.6626` / Disj `0.7394` / `Mix 14/37` / `SameFD 2/49`**！
- **致命反事實檢驗（`Sibling-Swapped Derangement`）**：
  - `S1` → `P2_sibling_swapped_non_suff_quote`：OOF **`0.6626 → 0.6237`（`-0.0389`）**、Dev **`0.6962 → 0.6339`（`-0.0623`）**、**`Mixed Exact` 從 `14/37` 暴跌至 `6/37`（`-8` 回合）**！
  - `S2_arch_c_plus_sibling` → `P1_sibling_swapped_full`：OOF **`0.6782 → 0.6594`（`-0.0188`）**、**`Mixed Exact` 從 `17/37` 跌至 `12/37`（`-5` 回合）**！
  - 這是本專案迄今**最具因果說服力**的證據：模型確實使用了「針對特定子問題萃取的專屬引文與覆蓋關係」，而非僅依賴整段回答的語言風格。

### 2.2 Stacking Meta-Learner 比較（於 `S2_arch_c_plus_sibling`）
| Meta-Learner | Pooled OOF | OOF ECE-10 | Dev 308 | Dev ECE-10 | Dev LL | Mixed (/37) | SameFD (/49) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L2_LR`（預註冊預設）** | **0.6782** | **0.0141** | 0.7086 | 0.0945 | **0.5119** | **17** | **5** |
| `LightGBM_shallow` | 0.6732 | 0.0217 | **0.7091** | 0.0794 | 0.5266 | **17** | 7 |
| `Calibrated_LR_sigmoid` | 0.6690 | 0.0435 | 0.7055 | 0.1037 | 0.5209 | 14 | 4 |
| `MLP_small` | 0.6621 | 0.0145 | 0.6858 | 0.0628 | 0.5554 | 16 | 7 |
| `L2_LR_balanced` | 0.6504 | 0.0610 | 0.6486 | 0.0825 | 0.6718 | 12 | 8 |

### 2.3 `Qwen Judge` vs `Arch C+Sibling` 逐題互補性（Dev 308）
- 整體 2×2：同對 **`215`**、**`Judge` 獨救 `22`**、**`Arch C+Sib` 獨救 `33`**、同錯 **`38`** → **聯集 Oracle Accuracy 達 `87.66%`**（Disjoint-190 `87.37%`）！
- `Arch C+Sib` 整體 Accuracy 明顯較高（`80.52%` vs `76.95%`），但 `Judge` Macro-F1 略高（`0.7319` vs `0.7086`，`Δ=+0.0233`, CI `[-0.0465, +0.1123]`, `mcnemar_p=0.177`）。
- **明確的類別互補機制**：
  - `Ambivalent`（`n=206`）：`Arch C+Sib` 壓倒性勝出（`90.29%` vs `77.67%`，救回 `31` vs `5`，`mcnemar_p=0.00001`）。
  - `Clear Reply`（`n=79`）：`Judge` 壓倒性勝出（`77.22%` vs `64.56%`，救回 `11` vs `1`，`mcnemar_p=0.00635`）。
  - `Clear Non-Reply`（`n=23`）：`Judge` 優勢明顯（`69.57%` vs `47.83%`，救回 `6` vs `1`，`mcnemar_p=0.125`）。

---

## 3. Track 2：跨分支整合與 6 種融合律比較

完整數據見 [t2_feature_progression.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t2_feature_progression.csv)、[t2_cross_branch_placebo.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t2_cross_branch_placebo.csv) 與 [t2_fusion_laws.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t2_fusion_laws.csv)。

![Cross-Branch Feature Progression](../outputs/phase6_unified/figures/fig_p6_02_cross_branch_progression.png)

### 3.1 跨分支特徵遞進（`SG43 / D0` × `Llama 16 RCN` × `Qwen Evidence+Sibling`）
- **`M0_our_base`**：OOF `0.6154` / Dev `0.6011` / Disj `0.6258` / `Mix 5/37` / `SameFD 9/49`
- **`M3a_sg43_d0_avg_raw`**：OOF `0.6817`（`ECE=0.1449`） / Dev `0.6741` / Disj `0.6695` / `Mix 10/37` / `SameFD 14/49`
- **`M7_enc_plus_llama_concepts`**：OOF `0.6752` / Dev `0.7353` / Disj `0.7652` / `Mix 10/37` / `SameFD 6/49`
- **`M8_enc_plus_qwen_evid_sib`**：OOF **`0.6972`**（`ECE=0.0159`） / Dev **`0.7543`** / Disj `0.7691` / **`Mix 15/37` / `SameFD 4/49`**
- **`M6_archc_plus_llama_concepts`（無大型微調 Encoder！）**：OOF **`0.6936`** / Dev **`0.7649`** / Disj **`0.8267`** / **`Mix 17/37` / `SameFD 4/49`**
- **`M9_unified_no_ourbase`**：OOF **`0.6991`**（`ECE=0.0233`） / Dev **`0.7488`** / Disj **`0.8003`** / `Mix 15/37` / `SameFD 6/49`
- **`M10_unified_full`（+`SG42`+`Our Base`）**：OOF **`0.7043`**（`ECE=0.0208, LL=0.5865`） / Dev **`0.7753`** / Disj **`0.8212`** / `Mix 14/37` / `SameFD 4/49`
- **`M11_unified_no_sufficiency`（完全不含 `evidence_sufficiency`）**：OOF **`0.6892`** / Dev **`0.7409`** / Disj **`0.7967`** / `Mix 13/37` / `SameFD 4/49`

### 3.2 跨分支 Placebo 與 `T1–T9` 複述探針對照（皆疊加於 `SG43+D0`）
| 控制組 | Pooled OOF | Dev 308 | Disjoint-190 | Mixed (/37) | SameFD (/49) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ctrl_enc_only_lr` | 0.6710 | 0.6738 | 0.6810 | 6 | 8 |
| `ctrl_enc_plus_X8_placebo`（無關主題） | 0.6689 | 0.6681 | 0.6711 | 6 | 10 |
| `ctrl_enc_plus_RCN_shuffled`（折內打亂） | 0.6684 | 0.6644 | 0.6624 | 7 | 8 |
| `ctrl_enc_plus_T9_probes`（Llama 複述） | 0.6833 | 0.7081 | 0.7227 | 10 | 9 |
| **`ctrl_enc_plus_qwen_suff_only`** | **0.6938** | **0.7399** | 0.7374 | **14** | **4** |
| **`ctrl_enc_plus_qwen_evid_sib`** | **0.6972** | **0.7543** | **0.7691** | **15** | **4** |
| `ctrl_unified_real` (`M9`) | **0.6991** | 0.7488 | **0.8003** | **15** | 6 |
| `ctrl_unified_sibling_swapped` | 0.6901 (-0.0090) | 0.7655 (+0.0167)* | 0.7781 (-0.0222) | 14 | 2 |

> *誠實附註*：在已包含強 Encoder `SG43+D0` 與 Llama `RCN`（皆未錯排）的 `M9` 上，僅錯排 Qwen 證據仍使**大樣本 OOF 降 `-0.0090`、Disjoint-190 降 `-0.0222`、`Mixed` 少 1 組**，但在 Dev 308 反而上升 `+0.0167` 與 `SameFD 6 → 2`，顯示當多個未錯排強信號同時存在時，Dev 308（`n=308`）對單一特徵子集的錯排反應具較高抽樣波動。

### 3.3 六種融合律（Macro-F1 vs 校準 Pareto）

![Six Fusion Laws Pareto](../outputs/phase6_unified/figures/fig_p6_03_fusion_laws_pareto.png)

| 融合律 | Pooled OOF | OOF ECE-10 | OOF LL | Dev 308 | Dev ECE-10 | Dev LL | Mixed (/37) | SameFD (/49) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F1_avg_3exp_E1_E2_E3` | 0.6832 | 0.0462 | 0.5970 | 0.7354 | 0.1315 | 0.5034 | 11 | **2** |
| `F2_fixed_poe_3exp_CPoE` | 0.7000 | **0.1853** | **1.1933** | 0.7435 | 0.0888 | 0.5559 | 14 | 7 |
| **`F3_weighted_temp_poe`（strict）** | 0.7037 | **0.0204** | **0.5876** | 0.7462 | 0.1061 | 0.4764 | 15 | **3** |
| `F4_lr_stack_unified_raw` | 0.6991 | 0.0233 | 0.5859 | 0.7488 | 0.0780 | **0.4524** | 15 | 6 |
| `F4b_lr_stack_expert_probs`（strict） | 0.6932 | 0.0221 | 0.5923 | **0.7920*** | 0.0995 | 0.4661 | **16** | **3** |
| `F5_lgbm_unified_raw` | 0.6924 | **0.0129** | 0.5880 | 0.7681 | 0.0933 | 0.4871 | 15 | **3** |
| **`F6_conditional_gating`（strict）** | **0.7050** | **0.0200** | **0.5828** | **0.7631** | **0.0721** | **0.4537** | **16** | **4** |

> *紀律聲明與 `F6` 權重檢查*：`F4b` 在 Dev 衝到 `0.7920` 雖高於 `CLaC Prompt (0.7815)`，但其在低變異的 **Pooled OOF 僅 `0.6932`**，低於 **`F6_conditional_gating`（OOF `0.7050`, Dev `0.7631`, 最小 Dev ECE `0.0721`）** 與 **`F3`（OOF `0.7037`）**。依預註冊原則，**推薦主融合律為 `F6_conditional_gating`**。另外必須誠實指出：在 `reg=0.5` 下，`F6` 的學習參數為 `g_w=[-0.0, -0.0, 0.0, 0.0, 0.0, 2.02]`（`sigmoid(b)=0.883`），實質表現為**接近常數的凸組合（`~0.883×M9 + 0.117×E1`）**而非動態樣本級 gating。

### 3.4 Outer-Fold Isolation 與 `sel` Epoch 選擇偏差稽核（零洩漏分級）

完整數據見 [t2_outer_fold_isolation_audit.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t2_outer_fold_isolation_audit.csv)、[t2_sel_epoch_bias_audit.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t2_sel_epoch_bias_audit.csv) 與 [t3_router_isolation_audit.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t3_router_isolation_audit.csv)。

我們以 **Fold-1 Label-Flip Canary 檢驗**（只翻轉 Fold 1 標籤 `y[fold==1] = (y+1)%3`，重跑整個多層流程並量測 Fold 1 預測最大絕對差 `canary_max_abs_diff`）區分三個洩漏層級：

| 模型 / 層級 | 修復前 (Leaky Pre-Audit) OOF / Canary | 修復後 (Strict Isolated) OOF / Canary | ΔF1 (Strict−Leaky) | 說明 |
| :--- | :---: | :---: | :---: | :--- |
| **`M_llm_only_rcn_qwen_evid_sib`** (`Tier0`) | — | **`0.6656` / `0.0`** | — | **完全零耦合錨點**：無微調 Encoder、無 `sel` 偏差、Dev `0.7258` / Disj `0.7590` |
| `M9_unified_no_ourbase` (`Tier1`) | — | `0.6991` / **`0.0`** | — | 零 Level-2 表格洩漏；含上游 `sel` Encoder OOF |
| `M10_unified_full` (`Tier1`) | — | `0.7043` / **`0.0`** | — | 零 Level-2 表格洩漏；含上游 `sel` Encoder + OurBase OOF |
| `F3_weighted_temp_poe` | `0.7004` / `0.2111` ❌ | **`0.7037` / `0.0` ✅** | `+0.0033` | 內層重訓 `E2/E3` 與 `reg` 後 OOF/ECE/LL 皆更好 |
| `F4b_lr_stack_expert_probs` | `0.6931` / `0.3133` ❌ | **`0.6932` / `0.0` ✅** | `+0.0001` | 內層重訓 `E2u/E3u` 與 meta `C` |
| `F6_conditional_gating` | `0.7044` / `0.3396` ❌ | **`0.7050` / `0.0` ✅** | `+0.0006` | 內層重訓 `M9` 後 OOF/ECE/LL 皆微幅提升 |
| Track 3 `RegimeA A1` (`u_acc / u_f1_sw / u_marg_f1`) | `0.6313 / 0.6278 / 0.6357` (canary `0.084–0.900` ❌) | **`0.6318 / 0.6260 / 0.6378` (`0.0` ✅)** | `-0.0017 ~ +0.0021` | 內層重訓 `ArchC+Sib` 並巢狀選 `α` |
| Track 3 `RegimeB B1` (`u_acc / u_f1_sw / u_marg_f1`) | `0.6929 / 0.6930 / 0.6929` (canary `0.223–0.245` ❌) | **`0.6925 / 0.6910 / 0.6912` (`0.0` ✅)** | `-0.0019 ~ -0.0003` | 內層重訓 `M9` 並巢狀選 `α` |

**隊友 `sel` Encoder 單一 Epoch 選擇差距**（從 `origin/experiments-cpoe` 的 `log_history_fold{1..5}.json` 直接計算，0 Eval 窺探）：
- **`SG43` (`20261220_sg_s43`)**：5-fold 平均 `sel = 0.6652` vs `ep4–8 mean = 0.6336` → 差距 **`+0.0316`**（range `[+0.0277, +0.0349]`）。
- **`D0` (`20261219_enc_d0`)**：5-fold 平均 `sel = 0.6732` vs `ep4–8 mean = 0.6537` → 差距 **`+0.0195`**（range `[+0.0089, +0.0246]`）。
- *重要詮釋*：上述差距同時包含「訓練從 ep 4–8 繼續收斂至 ep 9–16 的真實增益」與「以 validation fold 挑最佳 epoch 的樂觀選擇偏差」，因此**在補跑 `avg4-8` NPZ 前，不能將任何含 `sel` Encoder 的 `0.70` OOF 稱為完全零洩漏**。

---

## 4. Track 3：Macro-F1 感知效用路由與端到端 `Router → Stacking`

完整數據見 [t3_macro_f1_routing_curves.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t3_macro_f1_routing_curves.csv)、[t3_strong_encoder_routing.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t3_strong_encoder_routing.csv)、[t3_router_weights_comparison.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t3_router_weights_comparison.csv) 與實測成本分解表 [t3_measured_cost_breakdown.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t3_measured_cost_breakdown.csv)。

![Macro-F1 Router Across 3 Cost Axes](../outputs/phase6_unified/figures/fig_p6_04_macro_f1_router_3axis.png)

![End-to-End Router to Stacking vs Hard Override Pareto](../outputs/phase6_unified/figures/fig_p6_05_e2e_router_stacking_pareto.png)

### 4.1 25% 題數預算對照總表（嚴格 outer-fold isolated + 實測成本）
- **Regime A（弱基準 `EnsRaw`：OOF `0.6026` / Dev `0.5903` / Disj `0.6146`，nested outer `α` / full `α=4.0`）**：
  - `A1_ArchC_Sibling_Stacking`：`b9_vote_entropy`（OOF `0.6440/+178`, Dev `0.6381/+19`, `t%=30–32%`, `q41=30–35%`）；`u_marg_f1`（OOF `0.6378/+171`, Dev `0.6389/+24`, Disj `0.6832/+18`, `q41=28–30%`）；`u_f1_sw`（OOF `0.6260/+108`, 負面）；`Oracle`（OOF `0.7759`, Dev `0.7919`）。
  - `A2_Exp3_Evidence_Override`：`b9_vote_entropy`（OOF **`0.6484/+173`**, Dev `0.6672/+20`, `q41=30–35%`）；`Oracle`（OOF `0.8379`, Dev `0.8544`）。
  - **`A3_Exp5_Judge_Override`（零樣本跨架構轉移）**：**`u_marg_f1` 達 Dev `0.6814 (+25)` / Disjoint-190 `0.7363 (+19)`（`t%=29–30%`, `q41=29–31%`）**，勝過 `b9_vote_entropy`（`0.6797/+22`, `0.7082/+13`）與 `u_acc`（`0.6762/+24`, `0.7182/+17`）！
- **Regime B（強 Encoder `SG43+D0 avg`：OOF `0.6817` / Dev `0.6741` / Disj `0.6695`）**：
  - **`B1_M9_Unified_Stacking`（100% 全量：OOF `0.6991` / Dev `0.7488` / Disj `0.8003`）**：
    - `random_200seed`：OOF `0.6862 (+22.6)` / Dev `0.6934 (+6.2)` / Disj `0.6993 (+5.6)`
    - **`enc_entropy`（`t%=31.8%`）**：**OOF `0.7007 (+71)`（> 100% `M9` `0.6991`！）** / Dev `0.7136 (+10)` / Disj `0.7356 (+11)`，實測雙 LLM 4:1 成本 **`32.4%`**（OOF）/ **`29.5%`**（Dev）
    - **`u_acc`（`t%=31%`）**：OOF `0.6925 (+49)` / **Dev `0.7250 (+11)` / Disj `0.7614 (+12)`**，實測雙 LLM 4:1 成本 **`30.5%`**（OOF）/ **`27.9%`**（Dev）
  - **`B2_M8_Enc_QwenEvid_SingleLLM`（單 LLM，0 Llama 成本）**：`enc_entropy`（OOF `0.6930/+57` @ `36.6%` Qwen 4:1, Dev **`0.7217/+11`** @ `33.4%` Qwen 4:1, Disj `0.7409/+12`），`u_acc`（Dev **`0.7240/+12`** @ `31.8%` Qwen 4:1）— **僅需 1 顆 LLM 即取得 `B1` 絕大部分 Dev 收益！**

### 4.2 實測雙 LLM 成本分解（為何不能宣稱「節省 75% 推論成本」？）

下表直接讀取 JSONL cache 的實測 `prompt_tokens` / `completion_tokens` / `latency_ms` 與 `concepts_*.parquet` 的 `prefix_tokens`（Llama-3.1-8B 16 題 RCN suffix = `523 tok/row`、0 生成 token；時間錨定自隊友 `meta.json` 35 題實測 `2,175.8s` / `202.0s`）：

| 目標 / 拆分 / 路由器 (`25% rows`) | Macro-F1 | Row % | Turn % | 舊估算 Input % | Qwen Prompt % | Qwen Comp % | Qwen 4:1 % | Qwen Lat % | Llama Fwd % | 雙 LLM 4:1 % | LLM 實測節省 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1 M9` / OOF / `enc_entropy` | **0.7007** | 25.00% | 31.81% | 38.73% | 35.09% | **37.93%** | **36.62%** | **37.84%** | 26.88% | **32.42%** | 67.58% |
| `B1 M9` / OOF / `u_acc` | 0.6925 | 25.00% | 31.47% | 34.12% | 32.82% | 36.81% | 34.97% | 36.66% | 24.57% | 30.49% | 69.51% |
| `B2 M8` (單 LLM) / OOF / `enc_entropy` | 0.6930 | 25.00% | 31.81% | 38.73% | 35.09% | 37.93% | 36.62% | 37.84% | **0.00%** | 36.62% | 63.38% |
| `B1 M9` / Dev / `u_acc` | 0.7250 | 25.00% | 30.89% | 26.61% | 29.08% | 34.36% | 31.83% | 32.95% | 22.61% | 27.91% | 72.09% |
| `B2 M8` (單 LLM) / Dev / `u_acc` | 0.7240 | 25.00% | 30.89% | 26.61% | 29.08% | 34.36% | 31.83% | 32.95% | **0.00%** | 31.83% | 68.17% |
| `A3 Judge` / Dev / `u_marg_f1` | **0.6814** | 25.00% | 29.84% | 22.48% | 28.37% | 32.48% | 30.62% | 32.87% | **0.00%** | 30.62% | 69.38% |

> **關鍵成本洞察**：
> 1. **Qwen 的生成 Token（`37.93%`）與實測延遲（`37.84%`）皆高於 Prompt Token（`35.09%`）與 Row %（`25.00%`）**，因為高不確定度的多子題回合通常回答更長、生成更長 JSON。
> 2. **「LLM 實測節省」不含 100% 題目必跑的 Base Encoder（`SG43+D0` 5-fold 推論）**；因此只能說「相對 100% LLM stack 節省約 63%–68%（OOF）加權 LLM 成本」，**不可宣稱節省 75% 總推論成本**。
> 3. **兩種 LLM 推論架構不可混談**：`Qwen3.5-9B` 為 turn-level 自回歸 JSON 生成（vLLM 併發延遲）；`Llama-3.1-8B` 為 row-level shared-prefix KV cache + batched concept suffixes（0 生成 token，約 `337s` 16-RCN 估計 vs 35 題實測 `2,175.8s`）。

### 4.3 路由器權重洞察（`t3_router_weights_comparison.csv`）
- 在 Regime A，**`answer_words` 在 `u_acc` 與 `u_f1_sw` 上皆為強烈負權重**（`β_net = -0.271`），證明路由器穩定避開「長回答低淨收益」地雷；`inv_margin`（`β_net = +0.251`）與 `turn_best_sent_collision`（`+0.177`）為正向信號。
- 在 Regime B（強 Encoder），**`enc_inv_max_prob`（`β_net = +0.737` `u_acc` / `+0.869` `u_f1_sw`）是最強單一預測正救負害因子**，再次印證當強 Encoder 自身信心下降時呼叫雙 LLM 統一融合最划算。

---

## 5. 回合結構前沿與跨分支總覽

![Turn-Level Structural Frontier and Judge vs Arch C+Sibling Complementarity](../outputs/phase6_unified/figures/fig_p6_06_turn_frontier_and_judge_comp.png)

圖 6 左側清晰展示 Phase 6 跨分支整合（`M6 ArchC+RCN`, `M8 Enc+Evid`, `M9 Unified`）**已集體推入「高 `StrictMixed Exact (14–17/37)` × 低 `StrictSame False-Div (4–6/49)`」的左上角理想前沿**，在 `Same False-Div` 全面勝過前人最強 `CSE-UOI S2 (7/49)` 與 `CLaC Prompt (8/49)`！

---

## 6. 限制、誠實風險與下一階段（Track 4）建議

1. **`sel` vs `avg4-8` 差異與載入器已完備**：本輪使用的隊友 Encoder 為 Git 既有之 `sel` Parquets（`log_history` 顯示 `sel` 較 `ep4–8` 平均高 `+0.0316` / `+0.0195`）。[data_loader.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/phase6_unified/data_loader.py) 與 [run_all_phase6.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/phase6_unified/run_all_phase6.py) **已完整實作並通過單元測試支援 `--encoder-protocol avg4-8` / `E8`（含 Train `epoch_c` 與 Dev `epoch_dev_c`，以及 `d0` 缺 `epoch_dev_c` 時可選擇 `--allow-sel-fallback`）**，不再有 `NotImplementedError`。待隊友提供 `fold1..5.npz` 後即可直接執行：
   `python experiments/phase6_unified/run_all_phase6.py --encoder-protocol avg4-8 --npz-root <NPZ_DIR>`
2. **Outer-Fold Isolation 與小樣本 Dev 波動**：Level-2 表格洩漏已全數修復並通過 Fold-1 canary 檢驗（`max_abs_diff = 0.0`）；但因上游神經網路 OOF 仍為 `sel`，且 `Dev 308` 單題變動約影響 `0.002–0.005` F1，因此**所有模型與融合律選擇皆以 `Pooled 3,448 OOF` 與 `ECE/LL` 為主**（例：選 `F6` OOF `0.7050`，而非 Dev 最高的 `F4b` `0.7920`），並同時報告完全零耦合的 `M_llm_only_rcn_qwen_evid_sib`（OOF `0.6656`）。
3. **官方 Eval 237 保持封存**：本階段完全未觸碰官方 Eval 237（且 `load_encoder_probs` 強制封鎖任何 `eval` split 讀取）。
4. **Track 4 下一步建議（待隊友協調與單卡 GPU 預算決定）**：
   - **第一優先（0 GPU）**：向隊友索取 `SG43/D0 avg4-8` NPZ，使用已完備的 `--encoder-protocol avg4-8` 零 GPU 重驗（鎖定 **`F6_conditional_gating`** 與單 LLM `M8` / 選擇性 `enc_entropy @ 25%` 消融），確認消除 `sel` epoch 選擇偏差後表現是否穩健。
   - **可選 GPU 實驗（嚴格單卡 ≤ 1 GPU）**：若要繼續衝刺 `CSE-UOI S2 (0.8100)`，可補跑 `exp5_judge` 於 Train 3,448 讓 `Arch C` 結合 Judge 級別的 `CR/CNR` 辨識力（呼應圖 6 右側 **87.66% Union Accuracy**！），或單卡替換更強開源 LLM（如 `Qwen 14B/32B` 量化）抽取代替性 Evidence。

---

## 7. 可直接貼給組員的 LINE 短訊

> 剛用純 CPU（0 GPU）把我們跟你的 `experiments-cpoe`（`SG42/SG43/D0 sel`＋16 維 `Llama RCN`）和我們的 `Qwen Evidence+Sibling` 整完並補完三個稽核修復，SHA 完全一樣、零 Eval 237 偷看：
> 1️⃣ **Outer-Fold Isolation 已修復並過 Canary 檢驗（`max_abs_diff = 0.0`）**：`F3` OOF `0.7004 → 0.7037`、`F6` OOF **`0.7044 → 0.7050`**（`ECE=0.0200`, 降 9.3×, `Dev 0.7631`）；不過因你的 Encoder 仍是 `sel`（較 ep4-8 平均高 `+0.032 / +0.020`），我們誠實標記不稱完全零洩漏，並附上完全無 Encoder 的零耦合錨點 **`M_llm_only = 0.6656 / Dev 0.7258`**。
> 2️⃣ **`avg4-8` / `E8` NPZ 載入器已補完測試**（含 `epoch_dev_c` 與缺欄位 `--allow-sel-fallback`），你丟 `fold1..5.npz` 過來就能直接跑！
> 3️⃣ **實測成本會計更新**：`SG43+D0` 路由 25% 題數到 `M9` 雖達 OOF **`0.7007`**（> 100% `M9 0.6991`），但實測觸及 **`31.8%` 回合、`36.6%` Qwen 4:1 加權 Token（含 `37.9%` 生成 / `37.8%` 延遲）+ `26.9%` Llama Fwd**（雙 LLM 合併 **`32.4%`**，不含 100% Base Encoder），所以我們修正為只宣稱相對 LLM stack 省約 63%–68%。
> 全部報告、6 張圖、稽核 CSV 和測試都在 `experiments-cthou` 了！
