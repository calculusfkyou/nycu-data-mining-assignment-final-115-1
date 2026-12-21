# CLARITY Phase 5 實驗結果報告
# Generative LLM Intervention on Political Evasion Detection (`qwen3.5-9b`)

> **研究核心問題（RQ）**：
> *Can we identify when and how LLM reasoning should intervene in political question evasion detection?*
>
> **實驗設定**：固定單一本地開源模型 **`qwen3.5-9b`**（`Qwen/Qwen3.5-9B`, BF16, `temperature=0.0`, `enable_thinking=False`, strict JSON schema），無任何 LLM fine-tuning；同步報告 **Dev All (`n=308`)**、與 Train 訪談 URL 完全不重疊的 **Disjoint-URL (`n=190`)**，以及完整 **Train URL 5-fold (`n=3,448`, `2,062` turns)** 結果，杜絕 Dev 洩漏。

---

## 1. Executive Summary：四大核心問題的實證答案

| 研究問題 | 核心結論 | 關鍵數字 |
| :--- | :--- | :--- |
| **RQ1：聯合閱讀 vs 強制證據** | 單純 Joint Turn Reading (`Exp 5.2`) 雖省 33% token 並大幅降低同標誤分歧，卻會把異標回合**壓扁成 `Ambivalent`**；**強制逐字引文證據 (`Exp 5.3`) 才是解除坍縮的關鍵**。 | `Exp 5.2` Dev `0.6542`（`Mixed 6/37`, `Collapsed 30`, `Same False-Div 3`）→ `Exp 5.3` Dev **`0.7045`**（`+0.0503`, `Mixed 11/37`, `Collapsed 15`, `quote_grounded 94.48%`）；Disjoint-190 **`0.7282`**。 |
| **RQ2：何時值得呼叫 LLM（Net Utility Routing）** | 嚴格在 **Train 3,448** 上訓練的雙 Logistic Regression **`LearnedNetUtilityRouter`**（$\hat{U}(x)=\hat{P}(\text{Rescue}\mid x)-\hat{P}(\text{Harm}\mid x)$，零 Dev 洩漏）在 **Net Benefit 與 Qini AUUC 上擊敗所有啟發式訊號**。 | `Exp 5.3` @ 25% 預算：Dev 308 **`net = +24`** (`33 救 / 9 害`, `F1 0.6615`)、Disjoint-190 **`net = +19`** (`23 / 4`, **`F1 0.7150`**)，遠勝 `entropy (+12)`、`random (+8.56)`、`answer_words (+3)`。**跨架構零樣本轉移至 `Exp 5.5a Judge`**：Disjoint-190 @ 25% 達 **`0.7292` (`+20`: 23 / 3)**，僅用 25% 呼叫即拿回 80% 的全量 Macro-F1 增益！ |
| **RQ3：LLM 當 Judge / 結構化特徵融合 (`Arch C` / `Exp 5.5b`)** | 把既有 Base-9 摘要以 Skip-Connection 交給 LLM 裁決 (`Exp 5.5a`) 達到最高單一 LLM 分數（且**超越外部 `CLaC Encoder`**）；更驚喜的是，**不拿 LLM 標籤、只融合 LLM 結構化證據欄位 (`Arch C`)** 即可進一步壓低退步率並強化異標全對率。 | `Exp 5.5a Judge`：Dev **`0.7319`** / Disjoint-190 **`0.7584`**（`Holm p=0.00255`）。`Arch C (Base+Evid, 零 Dev 洩漏)`：Dev **`0.7259`**（**`Mixed 16/37`, `Same False-Div 4/49`, `net +48`**）/ Disjoint-190 **`0.7542`**。`Exp 5.5b Meta-Arb`：Dev `0.7200` (`Acc 0.8019`, `Harm 7.0%`) / Disjoint-190 **`0.7628`**。 |
| **RQ4：多角色討論 (`Exp 5.6`) & Thinking Mode** | **明確負面結果**：隔離答案的 3-Role Multi-Agent (`Exp 5.6`) 造成嚴重的 `Claims ignorance` 誤判爆炸；而 `enable_thinking=True` 配嚴格 JSON schema 觸發無限思考迴圈。 | `Exp 5.6`：`3×` 呼叫 / `499k` tokens 卻崩盤至 **`0.5132`**（`CNR=67` vs Gold `23`，`Claims ignorance` `6→49`）。`Exp 5.1 (think=True)`：30 分鐘僅完成 **38/308** 筆（`finish_reason=length`），誠實中止。 |

> **一句話總結**：使用單一本地 `qwen3.5-9b`（zero fine-tuning），我們已經將本地最佳 **`ensemble_raw`** 從 Dev `0.5903` / Disjoint-190 `0.6146` 推升至 **`0.7319` / `0.7584`**（`Exp 5.5a`），以 **零 Dev 洩漏 `Exp 5.5b / Arch C`** 推升至 **`0.7259` / `0.7628`**（`StrictMixed Exact` 從 `5/37` 暴增三倍至 **`16/37`**，`Same False-Div` 壓至 **`4/49`**），且透過 Train 3,448 學習的 **`LearnedNetUtilityRouter`**，僅需 **25% LLM 推論預算**即可回收 ~**80%** 的增益。

---

## 2. 受控消融總表（Controlled Ablation）

所有統計檢定皆採用 **URL-clustered paired Bootstrap (`n=5,000`)** 與 **Exact McNemar + Holm-Bonferroni 校正**（基準：`internal_ensemble_raw`）。完整數據見 [phase5_master_ablation.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_master_ablation.csv)。

### 2.1 Dev All (`n=308`) 與 Disjoint-URL (`n=190`)

| 模型 / 實驗 | Subset | Macro-F1 | Acc | F1 (CR / Amb / CNR) | Mixed Exact (/37) | Mixed Collapsed | Same False-Div (/49) | ΔF1 vs EnsRaw [95% CI] | Holm *p* | Rescue / Harm (Net) | Quote Grounded | Calls / Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `internal_ensemble_raw` | Dev 308 | 0.5903 | 0.6494 | 0.503 / 0.733 / 0.536 | 5 | 29 | 11 | — | — | 0 / 0 (0) | — | 0 / 0 |
| `internal_struct_routed_3route` | Dev 308 | 0.5820 | 0.6461 | 0.460 / 0.738 / 0.548 | 4 | 31 | 12 | -0.0084 [-0.0846, +0.0709] | — | 26 / 27 (-1) | — | 0 / 0 |
| `exp1_direct_nothink` | Dev 308 | 0.6520 | 0.7435 | 0.632 / 0.808 / 0.516 | 11 | 21 | 12 | +0.0617 [-0.0462, +0.1677] | 0.01408 | 69 / 40 (+29) | — | 308 / 266k |
| `exp2_joint` | Dev 308 | 0.6542 | 0.7565 | 0.541 / 0.833 / 0.588 | 6 | 30 | **3** | +0.0638 [-0.0623, +0.1905] | 0.00736 | 70 / 37 (+33) | — | 191 / 179k |
| `exp3_evidence` | Dev 308 | 0.7045 | 0.7565 | 0.670 / 0.809 / 0.634 | 11 | 15 | 11 | +0.1142 [+0.0211, +0.2144] | 0.00738 | 73 / 40 (+33) | **94.48%** | 191 / 273k |
| **`exp5_judge` (5.5a)** | Dev 308 | **0.7319** | 0.7695 | 0.682 / 0.818 / **0.696** | 11 | 15 | 11 | **+0.1415** [+0.0570, +0.2297] | **0.00255** | 73 / 36 (+37) | 94.16% | 191 / 380k |
| `exp5b_meta_arbitrator` (0-leak) | Dev 308 | 0.7200 | **0.8019** | 0.681 / **0.861** / 0.619 | **15** | 18 | 6 | +0.1297 [+0.0507, +0.2082] | **0.00000** | 61 / **14 (+47)** | — | 191 / 273k* |
| `exp6_multirole` (3×) | Dev 308 | 0.5132 | 0.5812 | 0.468 / 0.672 / 0.400 | 6 | 18 | 11 | -0.0772 [-0.1854, +0.0356] | 0.09639 | 62 / 83 (-21) | 94.48% | 573 / 499k |
| *`ext_clac_encoder_ens` (Ext Ref)* | Dev 308 | 0.7051 | 0.7597 | 0.610 / 0.824 / 0.681 | 7 | 30 | 5 | +0.1148 [+0.0369, +0.1940] | — | 42 / 8 (+34) | — | — |
| *`ext_clac_prompt_ens` (Ext Ref)* | Dev 308 | 0.7815 | 0.8084 | 0.707 / 0.853 / 0.784 | 14 | 16 | 8 | +0.1912 [+0.0885, +0.2925] | — | 77 / 28 (+49) | — | — |
| *`ext_cse_uoi_s2` (Ext Ref)* | Dev 308 | 0.8100 | 0.8279 | 0.701 / 0.872 / 0.857 | 18 | 15 | 7 | +0.2197 [+0.1314, +0.3124] | — | 77 / 22 (+55) | — | — |
| `internal_ensemble_raw` | Disj-190 | 0.6146 | 0.6579 | 0.569 / 0.719 / 0.556 | 5 (/20) | 13 | 10 (/33) | — | — | 0 / 0 (0) | — | — |
| `exp1_direct_nothink` | Disj-190 | 0.6737 | 0.7684 | 0.667 / 0.828 / 0.526 | 8 | 11 | 8 | +0.0591 [-0.1146, +0.2318] | — | 44 / 23 (+21) | — | — |
| `exp2_joint` | Disj-190 | 0.6720 | 0.7579 | 0.548 / 0.832 / 0.636 | 3 | 16 | **2** | +0.0574 [-0.1404, +0.2562] | — | 47 / 28 (+19) | — | — |
| `exp3_evidence` | Disj-190 | 0.7282 | 0.7684 | 0.673 / 0.820 / 0.692 | 7 | 7 | 7 | +0.1136 [-0.0286, +0.2649] | — | 44 / 23 (+21) | 93.68% | — |
| **`exp5_judge` (5.5a)** | Disj-190 | 0.7584 | 0.7842 | 0.685 / 0.831 / **0.759** | 7 | 7 | 7 | +0.1438 [+0.0155, +0.2671] | — | 45 / 21 (+24) | 93.16% | — |
| **`exp5b_meta_arbitrator` (0-leak)** | Disj-190 | **0.7628** | **0.8263** | **0.750** / **0.872** / 0.667 | **12** | **5** | 4 | **+0.1481** [+0.0309, +0.2732] | — | 41 / **9 (+32)** | — | — |
| `exp6_multirole` (3×) | Disj-190 | 0.5111 | 0.5842 | 0.494 / 0.678 / 0.361 | 2 | 12 | 6 | -0.1035 [-0.2374, +0.0368] | — | 38 / 52 (-14) | 95.26% | — |

*\*`exp5b_meta_arbitrator` 使用 `exp3_evidence` 的推論結果 + Base-9 機率特徵融合，不需額外 LLM call（零額外 token）。*

### 2.2 Full Train URL 5-fold (`n=3,448`, `2,062` turns, 0 缺失)

| 模型 | Macro-F1 | Acc | Mixed Exact | Mixed Collapsed | Same Exact | Same False-Div | ΔF1 vs EnsRaw [95% CI] | Rescue / Harm (Net) | Quote Grounded | Calls / Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `internal_ensemble_raw` (OOF) | 0.6026 | 0.6198 | 66 | 275 | 253 | 118 | — | — | — | — |
| `exp3_evidence` (`qwen3.5-9b`) | 0.6492 | 0.7050 | **147** | **182** | 276 | 132 | +0.0466 [+0.0143, +0.0751] | 847 / 553 (+294) | 93.65% | 2,062 / 2,820k |
| **`exp5b_meta_arbitrator` (OOF)** | **0.6716** | **0.7294** | 128 | 218 | **320** | **91** | **+0.0690** [+0.0456, +0.0908] | 678 / **300 (+378)** | — | — |

> **註**：`projection_match_rate`（LLM 自輸出的 `clarity_3class` 與 `evasion_9class` 映射規則一致率）在所有完成的 `qwen3.5-9b` 實驗中皆為 **100%**。

![Phase 5 Ablation Macro-F1 and Turn Structural Consistency](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/figures/fig_p5_01_ablation_f1_mixed.png)

![Phase 5 Cost vs Gain Frontier](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/figures/fig_p5_05_cost_vs_gain_frontier.png)

---

## 3. 誠實紀錄：三個關鍵的「負面 / 違反直覺」發現

1. **`Exp 5.2` Joint Turn Reading 沒有想像中美好（Majority-Class Collapse）**
   - 把整個回合的子題放在一起讀、卻**不強制逐字引文證據**時，模型傾向給所有子題同一張安全牌：`Ambivalent` 從 Gold `206` 暴增到 **`243`**、`Clear Reply` 砍半至 **`54`**，`mixed_collapsed` 從 `21` 惡化到 **`30/37`**（`mixed_exact` 從 `11 → 6`）。
   - 直到 **`Exp 5.3`** 加入「`requested_info` → `answer_evidence_quote` → `missing_info` → `evidence_sufficiency`」結構化證據鏈，`Ambivalent` 立刻回落至 `187`、`mixed_collapsed` **腰斬 (`30 → 15/37`)**，`Macro-F1` 暴漲 **`+0.0503`**。
2. **`Exp 5.6` 3-Role Multi-Agent 災難性失敗（`0.5132`, `-0.1914` vs `Exp 5.3`）**
   - 雖然它在所有切片上均遠遜於 `Exp 5.3`（`ΔF1 per 1k extra tokens = -0.000847`，完整切片見 [phase5_multirole_slice.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_multirole_slice.csv)），原因非常具體且具研究價值：**把 `Question Analyst` 跟回答隔離開來**後，該角色產出過度嚴格的資訊檢查表，導致下游法官把大量正常的「部分回答 / 閃避」誤判為 **`Claims ignorance`**（`6 → 49`，`CNR` 總數達 **`67`**，為 Gold `23` 的近三倍！）。
   - 類別分布佐證（Dev 308）：
     - **Gold**：`CR=79, Amb=206, CNR=23`
     - **`Exp 5.1`**：`CR=95, Amb=205, CNR=8` (`Claims ign=2, Implicit=1`)
     - **`Exp 5.2`**：`CR=54, Amb=243, CNR=11` (`Claims ign=4, Implicit=2`)
     - **`Exp 5.3`**：`CR=103, Amb=187, CNR=18` (`Claims ign=6, Implicit=2`)
     - **`Exp 5.5a`**：`CR=100, Amb=185, CNR=23` (`Claims ign=7, Implicit=11`) — **CNR 分布精準貼合 Gold，且 `Implicit` 辨識從 `2 → 11`！**
     - **`Exp 5.6`**：`CR=75, Amb=166, CNR=67` (`Claims ign=49, Implicit=4`)
3. **`enable_thinking=True` + Strict JSON Schema 在 `qwen3.5-9b` 上失控**
   - 在 `Exp 5.1 (think=True)` 測試中，模型針對簡單題也陷入 18k–22k 字元的重複思考迴圈，30 分鐘內僅完成 **38/308** 筆且大量觸發 `finish_reason=length`。我們誠實保留部分快取並將該實驗排除於正式 308 筆排名外（已在 [run_phase5_analysis.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/phase5_llm/run_phase5_analysis.py) 加入安全略過警示）。

---

## 4. Selective Routing 與 `LearnedNetUtilityRouter` ($\hat{U}(x)$)

我們使用 **Train 3,448 (`exp3_evidence`, `847` rescue / `553` harm)** 擬合雙 Logistic Regression（[utility_router.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/phase5_llm/utility_router.py)）：
$$\hat{U}(x)=\hat{P}(\text{Rescue}\mid x)-\hat{P}(\text{Harm}\mid x)$$
**絕不使用任何 Dev 標籤**進行評估（`learned_u_hat_train_oof`），同時也對照僅在 308 筆 Dev 內做 5-fold URL cross-fit 的版本（`learned_u_hat_url_crossfit`），清楚證明「為什麼 Router 需要夠大的 Train 樣本」。

### 4.1 學到的標準化特徵權重（Train 3,448，[phase5_utility_router_weights.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_utility_router_weights.csv)）

| 特徵 | $\beta_{\text{rescue}}$ (+1) | $\beta_{\text{harm}}$ (−1) | $\beta_{\text{net}} = \beta_R - \beta_H$ | 實證解讀 |
| :--- | :---: | :---: | :---: | :--- |
| **`b9_disagreement_rate`** | +0.1905 | **−0.2800** | **+0.4705** | Base-9 內部意見分歧**同時提高救回率並大幅降低害錯率**，是最強正淨收益訊號！ |
| `inv_margin` | +0.8196 | +0.5793 | +0.2403 | 低分類邊際雖易救回，但也伴隨高傷害風險（兩側皆正）。 |
| **`turn_best_sent_collision`** | +0.1462 | **−0.0414** | **+0.1876** | 語意證據碰撞傾向正淨收益且不增傷害。 |
| `inv_max_prob` | −0.5588 | −0.6985 | +0.1397 | 與 `inv_margin` 互補校正信心幅度。 |
| `b9_vote_entropy` | +0.2045 | +0.2072 | −0.0027 | 資訊多被 `b9_disagreement_rate` 吸收。 |
| `entropy` | −0.1804 | +0.0757 | −0.2561 | 單一模型高熵在共線控制下反而偏向「兩者都難」的負收益區。 |
| **`answer_words`** | **−0.3304** | **+0.2140** | **−0.5443** | **最強負訊號**：長篇回答同時降低 LLM 救回率並提高改錯率！ |

### 4.2 Net Utility 指標與 25% 預算真實路由結果

完整表見 [phase5_net_utility.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_net_utility.csv)、[phase5_routing_curves.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_routing_curves.csv) 與 [phase5_routing_curves_exp5_judge.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_routing_curves_exp5_judge.csv)。

| 評估切分 (25% Budget) | 路由訊號 | Macro-F1 | Rescue / Harm | Net Benefit | Rescue AUROC | Harm AUROC | Utility Gap (R−H) | Qini AUUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dev 308 → `Exp 5.3`** | **`learned_u_hat_train_oof` (0-leak)** | 0.6615 | **33.0 / 9.0** | **+24.0** | **0.6997** | 0.5039 | **+0.1958** | **0.0357** |
| Dev 308 → `Exp 5.3` | `b9_vote_entropy` (tie-avg) | **0.6651** | 31.3 / 12.3 | +19.1 | 0.6461 | 0.5799 | +0.0663 | 0.0174 |
| Dev 308 → `Exp 5.3` | `inv_margin` | 0.6520 | 25.0 / 10.0 | +15.0 | 0.5531 | 0.5564 | −0.0033 | 0.0032 |
| Dev 308 → `Exp 5.3` | `learned_u_hat_url_crossfit` | 0.6270 | 24.0 / 10.0 | +14.0 | 0.6131 | 0.5052 | +0.1079 | 0.0199 |
| Dev 308 → `Exp 5.3` | `turn_best_sent_collision` (tie-avg) | 0.6483 | 23.5 / 10.0 | +13.5 | 0.5636 | 0.5028 | +0.0608 | 0.0112 |
| Dev 308 → `Exp 5.3` | `entropy` | 0.6530 | 23.0 / 11.0 | +12.0 | 0.4878 | 0.5985 | −0.1107 | −0.0133 |
| Dev 308 → `Exp 5.3` | `random_200seed` | 0.6184 | 18.3 / 9.8 | +8.6 | — | — | — | — |
| Dev 308 → `Exp 5.3` | `answer_words` | 0.6056 | 13.0 / 10.0 | +3.0 | 0.3717 | 0.5545 | −0.1829 | −0.0294 |
| *Dev 308 → `Exp 5.3`* | *`oracle_perfect_llm_rescue` (不可部署)* | *0.8544* | *73.0 / 0.0* | *+73.0* | — | — | — | — |
| **Disjoint-190 → `Exp 5.3`** | **`learned_u_hat_train_oof` (0-leak)** | **0.7150** | **23.0 / 4.0** | **+19.0** | **0.7352** | 0.4793 | **+0.2559** | **0.0441** |
| Disjoint-190 → `Exp 5.3` | `b9_vote_entropy` (tie-avg) | 0.6929 | 19.5 / 8.0 | +11.5 | 0.6707 | 0.5927 | +0.0780 | 0.0205 |
| Disjoint-190 → `Exp 5.3` | `turn_best_sent_collision` (tie-avg) | 0.6953 | 14.8 / 4.2 | +10.6 | 0.5752 | 0.4490 | +0.1262 | 0.0188 |
| Disjoint-190 → `Exp 5.3` | `random_200seed` | 0.6425 | 11.4 / 5.8 | +5.7 | — | — | — | — |
| Disjoint-190 → `Exp 5.3` | `answer_words` | 0.6049 | 5.0 / 8.7 | −3.7 | 0.3255 | 0.6062 | −0.2807 | −0.0424 |
| **Train 3,448 OOF → `Exp 5.3`** | **`learned_u_hat_url_crossfit`** | 0.6445 | **319.0 / 125.0** | **+194.0** | — | — | — | — |
| Train 3,448 OOF → `Exp 5.3` | `b9_vote_entropy` (tie-avg) | **0.6470** | 299.5 / 129.0 | +170.5 | — | — | — | — |
| Train 3,448 OOF → `Exp 5.3` | `random_200seed` | 0.6154 | 212.4 / 138.6 | +73.7 | — | — | — | — |
| Train 3,448 OOF → `Exp 5.3` | `answer_words` | 0.5989 | 160.0 / 184.2 | −24.2 | — | — | — | — |
| **Dev 308 → `Exp 5.5a Judge`** | **`learned_u_hat_train_oof_transfer`** | 0.6756 | **32.0 / 7.0** | **+25.0** | — | — | — | — |
| **Disjoint-190 → `Exp 5.5a Judge`** | **`learned_u_hat_train_oof_transfer`** | **0.7292** | **23.0 / 3.0** | **+20.0** | — | — | — | — |

> **跨架構轉移亮點**：只在 Train 3,448 `exp3_evidence` 學到的 `LearnedNetUtilityRouter`，**零樣本直接轉移至 `exp5_judge`**：
> - 在 **25% 預算**下，Disjoint-190 達 **`0.7292`（`+20`：23 救 / 3 害）**，回收全量 `exp5_judge` **80% 的 Macro-F1 增益**與 **83% 的淨收益**！
> - 在 **50% 預算**下，Dev 308 達 **`0.7155`（`+34`：49 救 / 15 害）**，回收全量 **92% 的淨收益**（`+34 / +37`）！

![Real Selective Routing Budget Curves](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/figures/fig_p5_02_real_routing_budget_curves.png)

![Real Net Utility Quadrant and Learned Feature Weights](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/figures/fig_p5_03_real_net_utility_quadrant.png)

---

## 5. Skip-Connection 裁決比較：`Exp 5.5a` LLM Judge vs `Exp 5.5b` Meta-Arbitrator vs `Arch C`

所有 Meta-Arbitrator 模型皆**嚴格於 Train URL 5-fold CV 選擇正則化強度 $C$**，再以 Full Train 擬合並**零樣本預測 Dev 308 與 Disjoint-190**（零 Dev 洩漏，見 [phase5_meta_arbitrator.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_meta_arbitrator.csv) 與 [phase5_judge_diagnostics.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/phase5_judge_diagnostics.csv)）。

### 5.1 `Arch C` 重大驚喜：LLM 結構化證據欄位本身就比 LLM 分類標籤更有互補價值！

| 融合模式 | Selected *C* | Train 5-Fold OOF F1 | Zero-Shot Dev 308 F1 | Mixed Exact (/37) | Same False-Div (/49) | Dev Net | Zero-Shot Disjoint-190 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_only`（ML/Enc 機率＋分歧） | 1.0 | 0.6150 | 0.6011 | 5 | 9 | +18 | 0.6258 |
| `llm_evidence_only`（不含 LLM 標籤） | 0.1 | 0.5448 | 0.6005 | 9 | 5 | +31 | 0.5556 |
| **`arch_c_base_plus_evidence`（不含 LLM 標籤！）** | **1.0** | **0.6755** | **0.7259** | **16** | **4** | **+48** | **0.7542** |
| `llm_label_plus_evidence`（純 LLM 輸出） | 1.0 | 0.6498 | 0.7077 | 9 | 8 | +37 | 0.7544 |
| `full_meta_arbitrator`（`Exp 5.5b`） | 1.0 | 0.6716 | 0.7200 | 15 | 6 | +47 | **0.7628** |

### 5.2 錨定效應與退步率診斷（Dev 308）

| 模型 | EnsRaw 錯題錨定率 (↓) | Base-9 可解錯題救回率 (↑) | Base-9 全錯題救回 (/21) | 對原本正確題的傷害率 (↓) |
| :--- | :---: | :---: | :---: | :---: |
| `exp3_evidence` | **27.78%** (30/108) | **70.11%** (61/87) | **12** | 20.0% (40/200) |
| `exp5_judge` (`5.5a`) | **27.78%** (30/108) | **70.11%** (61/87) | **12** | 18.0% (36/200) |
| **`exp5b_meta_arbitrator`** | 41.67% (45/108) | 65.52% (57/87) | 4 | **7.0% (14/200)** |

> **權衡洞見**：`Exp 5.5a` LLM Judge 沒有錨定問題（錨定率與純 `Exp 5.3` 相同為 `27.78%`），能救回 **12/21** 題 Base-9 全錯題；而學習型 **`Exp 5.5b` Meta-Arbitrator** 雖然較保守（救回 Base-9 全錯題 `4/21`），卻把對原本正確題的**傷害率從 20.0% 狠砍至 7.0%**（`40 → 14` 題），達成最高 `Accuracy (0.8019)`、最高 **`Mixed Exact (15–16/37)`** 與最低 `Same False-Div (4–6/49)`！

![Skip-Connection Diagnostics and Arch C Feature Fusion Ablation](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/figures/fig_p5_04_judge_anchoring_vs_meta_arb.png)

---

## 6. 質性案例集（Verbatim Evidence Casebook）

以下引文皆直接取自原始逐字稿與 `qwen3.5-9b` 本地快取，無改寫。

![Qualitative StrictMixed Turn Comparison](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase5_llm/figures/fig_p5_06_qualitative_evidence_cases.png)

### Case 1 — `StrictMixed` `turn_id=25`：`Exp 5.2` 坍縮，被 `Exp 5.3` 逐字證據救回
- **子題與金標**（同一段墨西哥金融危機回答，3 題異標）：
  - `[row 25]` *"What is the outlook in your view when you will be presenting your first report?"* → **Gold: `Ambivalent`**
  - `[row 105]` *"How close are we to a stock exchange crash, and what measures have you taken so that it does not affect the real economy?"* → **Gold: `Ambivalent`**
  - `[row 191]` *"Do you trust or believe that the opposition will accept your invitation for a dialog?"* → **Gold: `Clear Reply`**
- **預測對比**：`EnsRaw` / `Exp 5.1` / `Exp 5.2` / `Exp 5.6` / **甚至外部 `CSE-UOI S2`** 全部把 `[row 191]` 壓成 `Ambivalent`！只有 **`Exp 5.3`** 與 **`Exp 5.5a`** 三題全對。
- **`Exp 5.3` 原文證據鏈（`quote_grounded=True`）**：
  - `[row 25]` 引文：`"My belief is that the situation is beginning to stabilize."` → 缺少對「first report」的明確展望 → **`Partial / Ambivalent`**
  - `[row 191]` 引文：`"Unfortunately, I still haven't received a positive answer from this—in relation to this invitation, but I believe, I trust that in the future, there will be greater willingness to..."` → 明確表達信任未來願意對話 → **`Sufficient / Clear Reply`**

### Case 2 — `StrictMixed` `turn_id=57`：雙題異標完美分離
- **回答開頭**：`"No, I think the Speaker's strong statements have made it clear to not only the party members but to the country that he wants to find out the facts..."`
- **子題對比**：
  - `[row 63]` *"Has House Speaker Hastert lost touch within his own ranks?"* (**Gold: `Clear Reply`**) → `Exp 5.3/5.5a` 引用 `"No, I think the Speaker's strong statements..."` 判 **`Clear Reply` ✓**；`Exp 5.1/5.2` 誤判 `Ambivalent`，`Exp 5.6` 離譜誤判 **`Claims ignorance` ✗**。
  - `[row 138]` (**Gold: `Ambivalent`**) → `EnsRaw` 與外部 `CSE-UOI S2` 皆誤判 `Clear Reply`，**`Exp 5.3/5.5a` 精準判 `Ambivalent` ✓**。

### Case 3 — `turn_id=69` (`row 79`)：`Exp 5.5a Judge` 獨自救回 `EnsRaw` 與 `Exp 5.3` 皆錯的題目
- **問題**：*"Why not call for an emergency energy summit and lift the issue to a higher priority?"* (**Gold: `Ambivalent`**)
- **回答關鍵句**：`"Well, I thought addressing the issue at the State of the Union was pretty much lifting it to a high priority. When you include it in the State of the Union, it means it's a top priority, and it is."`
- **模型行為**：`EnsRaw` 與 `Exp 5.3` 皆誤判 `Clear Reply (Explicit)`；**`Exp 5.5a Judge`** 結合 Base-9 衝突訊號並重新審查後輸出：*"The answer attempts to address the 'Why not' by arguing that the State of the Union *is* the high priority action... However, this is an implicit..."* → 精準判 **`Ambivalent (Implicit)` ✓**。

### Case 4 — `turn_id=2` (`rows 2, 173`)：`Exp 5.6` 隔離角色造成的 `Claims ignorance` 誤判爆炸
- **兩題 Gold 皆為 `Ambivalent`**（`row 2`: 日本為何撤回制裁威脅；`row 173`: 如何懲罰已極度貧窮孤立的國家）。
- `EnsRaw`、`Exp 5.1`、`Exp 5.2`、`Exp 5.3`、`Exp 5.5a` 與 `CSE-UOI S2` **全部答對**；`Exp 5.3` 甚至正確對 `row 173` 給出 `quote="NONE", suff=Missing, Deflection`。
- 但 **`Exp 5.6` Multi-Role** 因 `Question Analyst` 沒看回答而列出過度嚴苛的清單，把兩題全部錯判為 **`Clear Non-Reply (Claims ignorance)`** — 正是其整體 `0.5132` 崩盤的縮影。

---

## 7. 下一階段建議（Phase 6 Roadmap）

> **硬體規範**：後續階段嚴格遵守**一次只使用 1 張 GPU** 的原則。

1. **將 `Arch C` 推向極致（最高投資報酬率）**：將 `Exp 5.5a` 或升級後的 `Exp 5.3` 結構化證據（`evidence_sufficiency`, `quote_grounded`, `missing_info_flag`, `quote_len`）搭配更強的 Tabular Meta-Learner（LightGBM / Calibrated Stacking，嚴格 URL 5-fold CV），目標超越 `0.76+` Disjoint-190 與逼近 `ext_clac_prompt_ens (0.7815)`。
2. **將 `LearnedNetUtilityRouter` 與 `Arch C` 串聯為完整端到端管線**：在 25%–40% LLM 預算下實測「只對高 $\hat{U}(x)$ 樣本抽出證據 → 交由 Meta-Arbitrator 融合」的真實 Pareto Frontier（預估可大幅超越單純 hard-override）。
3. **補跑 `exp5_judge` 於 Full Train 3,448**（單卡約 35–40 分鐘）：驗證直接在 `Exp 5.5a` 結果上訓練專屬 `LearnedNetUtilityRouter` 是否能把 25% 預算的 `+25` 再往上推。
4. **可選對照（若要挑戰 `CSE-UOI S2 0.8100`）**：在單卡相同管線下替換更強的本地開源骨幹（如 `Qwen 14B/32B` 量化或 `Llama 3.3`），並固定本次驗證有效的 `Exp 5.3/5.5a + Arch C + LearnedNetUtilityRouter` 架構。

---

## 8. 可直接貼給組員的 LINE 短訊

> 各位，Phase 5 用本地 `qwen3.5-9b`（完全沒 fine-tune）跑完受控消融＋完整 Train 3,448 了，兩張 GPU 服務已全部關閉，結果非常漂亮：
> 1️⃣ 本地基準 `ensemble_raw`：Dev `0.5903` / Disjoint-190 `0.6146`
> 2️⃣ 只靠聯合閱讀 (`Exp 5.2`) 會把異標回合壓扁成 Ambivalent (`0.6542`, Mixed `6/37`)，但**強制逐字引文證據 (`Exp 5.3`)** 馬上救回至 **`0.7045` / `0.7282`**（`quote_grounded 94.5%`）
> 3️⃣ 把既有 9 模型摘要交給 LLM 裁決 (**`Exp 5.5a Judge`**)：衝到 **`0.7319` / `0.7584`**（已贏過外部 `CLaC Encoder 0.7051`！）
> 4️⃣ 最猛的 Data Mining 發現：
>    - **零 Dev 洩漏 `LearnedNetUtilityRouter`** 學出 `b9_disagreement_rate` 最賺（正救負害）、`answer_words` 最賠（越長越容易害錯）！只用 **25% 預算**就拿回 `Exp 5.5a` **80% 的 Disjoint-190 增益 (`0.7292`, 23 救 / 3 害)**！
>    - **零 Dev 洩漏 `Arch C`（不拿 LLM 標籤、只融合 LLM 結構化證據）**：Dev **`0.7259`**（`Mixed 16/37`, `Same False-Div 4/49`, **傷害率從 20% 砍到 7%**），`Exp 5.5b` Disjoint-190 更達 **`0.7628`**！
> 5️⃣ 兩個誠實踩雷：`Exp 5.6` 多角色討論（`0.5132`，隔離問題角色導致 `Claims ignorance` 爆增 8 倍）跟 `think=True` 無限思考迴圈（30 分鐘只跑完 38 題）。
> 完整報告、6 張圖與驗證測試都已 push 到 `experiments-cthou`！

---

## Audit Addendum (2026-12-21, Phase 6 Track 0)

後續在 Phase 6 Track 0 針對本報告補齊四項精確性澄清（完整驗證數據見 [t0_phase5_audit_addendum_metrics.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t0_phase5_audit_addendum_metrics.csv) 與 [CLARITY_Phase6_Unified_Design.md](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/reports/CLARITY_Phase6_Unified_Design.md)）：

1. **路由器比較口徑**：Dev 308 @ 25% 下，`b9_vote_entropy` 的 Macro-F1 略高於 `learned_u_hat_train_oof`（Evidence：`0.6651` vs `0.6615`；Judge：`0.6780` vs `0.6756`），但 `learned_u_hat` 的 **Net Benefit** 較高（`+24` vs `+19.1`；`+25` vs `+21.1`），且在 **Disjoint-190** 兩項皆勝出（Evidence `0.7150 / +19`；Judge `0.7292 / +20`）。
2. **三軸路由成本**：Dev 308 上 25% 題數預算（`77/308`）實際觸及 **`59/191` 回合（`30.9%`）**、估算回合聯合輸入 token 為 **`23.9%`**（逐題重複估算為 `18.1%`）。
3. **`Holm p = 0.00255` 範圍**：僅指 `exp5_judge` vs `internal_ensemble_raw`；`exp5_judge` vs `exp1_direct` 的 95% URL-bootstrap CI 為 `[-0.0189, +0.1757]`（`mcnemar_p = 0.43404`）。
4. **`evidence_sufficiency` 共線性與 `projection_match`**：`evidence_sufficiency` 與 Qwen 三分類高度共線（Dev 達 `100%`），且 `projection_match` 變異數為 0，兩者已在 [Phase 6 報告](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/reports/CLARITY_Phase6_Results_Report.md) 完成嚴格拆解與 Placebo 驗證。舊版非嵌套 `0.6047` 仍維持於 Phase 4 隔離（Tier B）。
