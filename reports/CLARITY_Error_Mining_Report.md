# CLARITY Phase 4｜錯誤探勘、模型互補性與前 LLM 架構診斷報告

> **研究定位**：在執行任何新的生成式 LLM Inference 或 API 呼叫之前，完全以本地既有快取（Train 3,448 列固定 URL 5-Fold OOF、Dev 308 列、零 GPU、零新訓練、零存取官方 Eval 標籤）進行深度診斷，找出「現有系統究竟敗在哪、模型互補極限在哪、外部 LLM 究竟解決與破壞了什麼、以及下一步算力應該投向哪裡」。
>
> **對應產出**：
> - 模型清單與洩漏審計：[model_registry.csv](../outputs/error_mining/model_registry.csv)、[validation_dependency_audit.md](../outputs/error_mining/validation_dependency_audit.md)
> - 案例手冊（85 筆原文檢視）：[CLARITY_Error_Casebook.md](./CLARITY_Error_Casebook.md)
> - 架構提案與實驗藍圖：[CLARITY_PreLLM_Architecture_Proposal.md](./CLARITY_PreLLM_Architecture_Proposal.md)
> - 一頁式摘要：[CLARITY_Error_Mining_Summary_1Page.md](./CLARITY_Error_Mining_Summary_1Page.md)

---

## 一、執行摘要：直接回答 Q1–Q15

| 問題 | 實證答案（含精確數據） |
|---|---|
| **Q1. 最嚴重的五種失敗模式？** | 依 Train OOF `b9_unanimous_wrong` (n=258) 與 `ensemble_raw` 錯誤分佈：(1) **語氣保留／模糊詞與混合證據**（`ft_20_hedging`: 819 錯 / 143 全錯；`ft_15_mixed_evidence`: 488 錯 / 119 全錯）；(2) **主題詞彙重疊但未實質作答**（`ft_01_topic_overlap_without_answering`: 499 錯 / 83 全錯；高詞彙重疊×Dodging 錯誤率 `51.14%` vs `37.68%`，BH-FDR `p=0.0355`）；(3) **答非所問與同回合子題碰撞**（`ft_04_answering_different_subq`: 462 錯 / 94 全錯；`turn_best_sent_collision` 錯誤率 `+6.82 pp`，`p=0.0034`）；(4) **澄清／委婉拒答 vs `Dodging` 混淆**（`ft_13_clarification_vs_refusal`: 256 錯 / 77 全錯）；(5) **泛論式政治修辭與隱含回答／逐字稿格式雜訊**（`ft_16_rhetoric`: 350 錯；`ft_02_implicit`: 215 錯；`ft_19_artifact`: 962 錯）。 |
| **Q2. 多少錯誤只靠現有模型互補就可能解決？** | **絕大多數！** Train OOF `Internal_Base9` Row Oracle 達 **`92.52%`（3,190/3,448）**（較最佳單模 `roberta_ce3` `61.25%` 高出 **`+31.26 pp`**）。在 Dev 308 上，`ensemble_raw` 的 **108 題錯誤**中有 **`51` 題（47.2%）**可被現有傳統 ML 救回、**`36` 題（33.3%）**可被現有 Neural-only 救回——合計 **`87/108`（80.6%）**早已在現有 9 個非生成式基模的覆蓋範圍內。 |
| **Q3. 多少錯誤連所有非生成式基模都答錯？** | Train OOF `Internal_Base9` 全錯 **`258/3,448`（7.48%）**（加上 `EDA`/`tfidf_basic`/`tfidf_adapted` 後降至 `201/3,448 = 5.83%`）；Dev 308 上 `Internal_Base9` 全錯 **`21/308`（6.82%）**。 |
| **Q4. 外部 LLM 能救回其中多少？** | 在 Dev 那 21 題「9/9 內部基模全錯」樣本中，外部 LLM（`CSE-UOI S2` 或 `CLaC Prompt`）救回 **`16/21`（76.2%；占 `ensemble_raw` 錯誤的 14.8%）**；若對單獨一個基線 `ensemble_raw` 比較，`CSE-UOI S2` 潛在救回 **`77` 題**（`ΔF1 = +0.2197`, 95% URL CI `[+0.1314, +0.3124]`）、`CLaC Prompt` 潛在救回 **`77` 題**（`ΔF1 = +0.1912`, CI `[+0.0885, +0.2925]`）。 |
| **Q5. 外部 LLM 又會破壞哪些原本正確的預測？** | vs `ensemble_raw`：`CSE-UOI S2` 破壞 **`22` 題**（淨 `+55` 題）、`CLaC Prompt` 破壞 **`28` 題**（淨 `+49` 題）；vs `struct_routed_3route`：`CSE-UOI S2` 破壞 **`20` 題**（淨 `+56` 題）。被破壞的 22 題集中在 **`Explicit`（9 題）與 `Implicit`（6 題）**、泛論長回答與 `Entity/Fact`（12 題）——表現出 LLM 過度保守（`CR→Amb`）、過度補完（`Amb→CR`）與將 `Dodging` 判 `CNR` 的傾向。 |
| **Q6. 哪些題型最值得使用 LLM？** | 依 Dev `CSE-UOI S2` 淨收益（`rescue - harm / n`）：**`Hypothetical`**（`n=38`, `44.7% → 10.5%` 錯誤，淨 **`+34.2%`**）、**`Presupposition_Challenge`**（`n=13`, 淨 **`+23.1%`**）、**`Yes/No`**（`n=118`, `34.8% → 13.6%`，淨 **`+21.2%`**）、**`Why/Reason`**（`n=19`, `42.1% → 26.3%`，淨 **`+15.8%`**）、**`Opinion/Stance`**（`n=38`, 淨 **`+15.8%`**）；另 **`Responsibility/Attribution`**（`n=4`, 淨 `+50.0%`）樣本過小僅作參考。 |
| **Q7. 哪些題型應優先保留現有模型？** | 在 Dev 上 **`Multi_Condition`**（`n=21`, `ensemble_raw` `19.1%` vs `CSE-S2` `28.6%`，淨 **`-9.5%`**）、**`How/Method`**（`n=17`, 兩者持平 `23.5%`）、**`Policy_Position`**（`n=28`, 持平 `25.0%`）與 **`Who/Entity`**（`n=8`, 持平 `37.5%`）無淨收益或為負。惟 Dev 單題型樣本數有限，不建議硬寫死題型規則，宜作為後續 Train 驗證依據。 |
| **Q8. 哪些模型具有真正的互補性？** | **Exact $2^9$ Shapley 價值**：**`l2_lgbm`（12.45%, 61 獨特救回）**最高，其次為 **`l3a_lr3`（11.53%）**、**`l3b_lr9to3`（11.37%）**、**`roberta_ev_ce9to3_pair`（11.30%, 36 獨特）**與 **`deberta_ce9to3_pair`（11.05%, 58 獨特！）**。家族層級：`Trad_Linear` 獨救 `81` 題、`Trad_Tree` 獨救 `61` 題、`DeBERTa_Pair` 獨救 `58` 題；Dev 上 5 個外部 LLM 家族 Oracle 達 `95.45%`（獨救 `16` 題）。 |
| **Q9. 哪些模型可能可以淘汰？** | **絕不可只看單模 F1 就淘汰 `deberta_ce9to3_pair`（OOF 僅 0.5210 卻是第 3 個 greedy 選擇、第 2 多獨特救回！）**。相對冗餘度最高的是：`roberta_ce9to3`（獨救 `14`、Shapley `10.56%`）、`roberta_ce9to3_pair`（獨救 `16`、Shapley `10.34%`）、`l3a_lr3`（與 `l3b` 錯誤高度重疊，若保留 `l3b` 可縮減）。僅選前 5 個 greedy 模型（`roberta_ce3 + l3b + deberta_pair + l2_lgbm + roberta_ev_pair`）Oracle 即達 **`89.88%`**（距全部 9 模 `92.52%` 僅差 `2.64 pp`）。 |
| **Q10. 目前最好的可部署 Routing 訊號是什麼？** | 嚴格推論期訊號（零標籤）：預測 **`ensemble_raw` 錯誤**最佳為 **`b9_disagreement_rate`（AUROC `0.6273`, Top-20% lift `1.39×`）**與 **`b9_vote_entropy`（`0.6248`）**；預測 **LLM 淨救回（`+1/0/-1`）**最佳為 **`b9_vote_entropy`（Rescue AUROC `0.6560`）**、**`b9_disagreement_rate`（`0.6525`）**、**`inv_margin`（`0.5974`）**，而 **`turn_best_sent_collision` 在 Top-25%（77 次呼叫）創下最高淨單次收益：`27 救回 / 1 退步 = 淨 +26`（`+33.8 / 100 calls`！）**。 |
| **Q11. 10%、25%、50% LLM 預算的離線模擬效果？** | 以 `ensemble_raw → CSE-UOI S2`（Row-level, Dev 308）：**10%（31 calls）**：`low_confidence` 達 **`0.6611`**（`+13 net`, **`+41.9/100 calls`** vs 隨機 `0.6104`）；`url_crossfit_selector` 達 **`0.6597`**（`+14 net`, **`+46.7/100 calls`**）。**25%（77 calls）**：`low_confidence` 達 **`0.6999`**（`+22 net`, **`+28.6/100 calls`** vs 隨機 `0.6415`）。**50%（154 calls）**：`low_confidence` 達 **`0.7367`**（`+34 net`, **`+22.1/100 calls`** vs 隨機 `0.6944`）。改採 Turn-joint 打包可再省 **~30% input tokens**。 |
| **Q12. 是否值得做 Multi-LLM Parallel Inference？** | **視目標而定（高準確但低性價比）**。雙 LLM（`CSE-S2` + `CLaC-P`）一致時（260/308 = 84.4%）準確率達 **`87.69%`**；5 個 LLM 全一致時（153/308 = 49.7%）達 **`92.16%`**；且 `Qwen3-235B` 有 **`10` 題獨特救回**。但 `Majority(EnsRaw, CSE-S2, CLaC-P)`（616 calls）Macro-F1 僅 **`0.8145`**（較單獨 `CSE-S2` `0.8100` 僅 `+0.0045`），且 **`mixed_exact` 反從 `18 → 12/37` 退步**。故**不建議預設全量平行推論，僅建議在衝突樣本（約 15%–25%）上進行第二 LLM 仲裁**。 |
| **Q13. 是否值得做 Sibling-Aware Joint Reasoning？** | **非常值得！這是全研究最明確的突破口。**(1) 異標回合中兄弟題高度相似時（`sim ≥ 0.70`, `n=121`），`RoBERTa CE3` 同判坍縮率高達 **`95.04%`**；(2) Turn Oracle A（整組選 1 模：`193/416 = 46.4%`）vs Oracle B（逐題可選不同模：`309/416 = 74.3%`），差距達 **`+116` 回合（`+27.9 pp`）**；(3) 連 `CSE-UOI S2` 在失敗的 19 組異標回合仍有 `15/19` 全判同類；(4) 聯合單次呼叫還可省 ~30% tokens。 |
| **Q14. 哪些問題即使加入 LLM 仍可能無法改善？** | Dev 全系統皆錯僅 **`4/308`（1.30%）**，但其中 `2/4 (50%)` 有人類標註分歧（`dev 138`、`dev 102` 需後段證據），另 `2/4` 為逐字稿缺損（`dev 281`: `[inaudible]`）與時間隱含否定邊界（`dev 212`: `"next months"` vs `"next year"`）。在 Train 上則有 `16` 組（32 列）完全重複 `(Q, A)` 卻給出**不同 gold label** 的不可約標籤衝突。 |
| **Q15. 下一輪 GPU/LLM 實驗優先順序？** | **P0**: 實作 **`Arch_X`（Selective Sibling-Aware Joint Cascade）**，先在 `strict_mixed` / `strict_same` 做 Joint vs Independent LLM 消融；**P1**: 實作 **Arch C**（LLM 抽取缺失資訊／承諾／證據 JSON 餵給 `L3b + TextBGE Gate`）與 **Arch F**（衝突仲裁），並以 **Depth-2 巢狀 OOF** 重建 Neural Layer-2 驗證；**P2**: 控制變因測試 `pair_weight ∈ {0, 0.05, 0.1, 0.2}` 與 **Arch I**（LLM 蒸餾至本地 DeBERTa-v3 學生模型）。 |

---

## 二、5 個最重要的發現、3 個最意外發現與 3 個被推翻的假說

### 5 個最重要的科學發現
1. **瓶頸不在「缺少模型多樣性」，而在「路由與表徵」**：現有 9 個非生成式基模的 Row Oracle 高達 **92.52% (Train) / 93.18% (Dev)**，涵蓋了 `ensemble_raw` 錯誤的 **80.6%**；真正的差距在於我們目前無法準確決定「哪一題該信誰」。
2. **「同答異標」的子題坍縮是系統性盲點**：在兄弟題 `BGE sim ≥ 0.70` 的異標回合上，`RoBERTa CE3` 有 **95.04% (115/121)** 坍縮成常數預測；Turn Oracle B − A 差距達 **+116 回合 (+27.9 pp)**，強證需要顯式 **Sibling-Aware** 與逐子題對齊。
3. **選擇性 LLM Routing 具有極高邊際報酬（ROI）**：僅呼叫 **10%（31 題）** 即可把 Dev Macro-F1 從 `0.5903` 推升至 **`0.6611`**（`+41.9 net / 100 calls`，為隨機呼叫 `17.4` 的 **2.4×**）；且 **`turn_best_sent_collision`** 篩出的 Top-25% 樣本高達 **27 救回 : 1 退步**。
4. **LLM 並非只是靠類別先驗或處理模糊樣本**：在 Dev 93 筆「人類細類 9 類有分歧、但 3 類全一致」的樣本上，`CLaC Prompt` 錯誤率僅 **`8.60%`**、`CSE-UOI S2` 僅 **`10.75%`**，遠低於 `ensemble_raw` 的 `33.33%`（淨救回 **`+22.6 pp`**），證實 LLM 的核心優勢在於將複雜語用策略正確映射到 3 類邊界。
5. **傳統 ML 的機率校準遠優於微調 Transformer**：`trad3_nll_depth2` 的 ECE 僅 **`0.0228`**、`l3b_lr9to3` 僅 **`0.0396`**，遠優於 `roberta_ce3`（`0.0985`）與 `roberta_ev_ce9to3_pair`（`0.1252`）；這解釋了為何加入 `L3b` 的融合能大幅改善整體 NLL 與穩定度。

### 3 個最意外、違反直覺的發現
1. **高信心區域反而最容易「9 模一致全錯」**：Train OOF 中，當 Base-9 平均最大機率 `≥ 0.60` 時，全錯率高達 **`8.90%`**，遠高於低信心區的 **`3.72%`**（`RD = +5.18 pp`, BH-FDR `p = 0.0034`）！說明極端系統性盲點（如幽默閃躲、`"I'm not telling you who"`、資料集雜訊）會**同時高信心騙倒所有非生成式模型**。
2. **單模最弱的 `deberta_ce9to3_pair`（OOF F1 僅 0.5210）竟是全場第 2 大獨特救回者**：它在 Exact $2^9$ Shapley 中位列前段，擁有 **`58` 題獨特救回**（幾乎等於 `l2_lgbm` 的 `61` 題，遠勝 `roberta_ce3` 的 `11` 題！），並在 Dev 上獨自答對了連 `CSE-UOI S2` 與 `CLaC Prompt` 都失守的 `Dev 77/171` 異標回合。
3. **我們的內部模型最貼近「最嚴格的 Annotator 2」，而 LLM 最貼近「中間派 Annotator 3」**：在 `n=296` 標準 Dev 樣本上，`struct_routed_3route` 與 `A2` 一致率 `69.3%`（高於 `A3` `63.9%`），而 `CSE-UOI S2` 與 `CLaC Prompt` 與 `A3` 一致率高達 **`82.4%` / `81.8%`**（`A3` 的 `Clear Reply` 比例 `26.0%` 幾乎精準等於 Gold `25.7%`）。

### 3 個被實驗推翻（或大幅修正）的假說
1. **「低 F1 模型應該直接剔除」→ 推翻**：`deberta_ce9to3_pair`（OOF `0.5210`）與 `roberta_ev_ce9to3_pair`（`0.5626`）在 Greedy Oracle 中高居第 3 與第 5 順位，獨救數（`58` 與 `36`）遠超較強的 `roberta_ce3`（`11`）與 `roberta_ce9to3`（`14`）。
2. **「多 LLM 投票一定全面優於單一 LLM 系統」→ 修正**：`Majority(EnsRaw, CSE-S2, CLaC-P)`（2× 呼叫量）雖將 Macro-F1 微升 `+0.0045`（`0.8100 → 0.8145`），但 **`strict_mixed` 異標全對卻暴跌 33%（`18 → 12/37`）**——投票會把少數模型抓到的細微子題差異壓回多數同判。
3. **「非巢狀外折 OOF 的樂觀偏差普遍極大」→ 精準修正**：在低自由度 3 參數凸優化（`trad3_nll_depth2` `0.5610` vs `trad3_nll_outer_oof` `0.5602`）中，偏差僅 **`-0.0008`**；真正會造成顯著樂觀偏差的是高維度非凸第二層（如 131 維 `SemNeuralGate`）。

---

## 三、Phase A–K 關鍵數據總覽

### 3.1 Validation & Leakage 審計（詳見 [validation_dependency_audit.md](../outputs/error_mining/validation_dependency_audit.md)）
- **固定 URL 5-fold 完整通過**：`0` URL 跨折、`0` Turn 跨折、`0` NaN/Inf、`0` 機率加總異常。
- **重複 QA 與衝突標籤**：Train 有 **76 組（152 列）** 重複 `(Q, A)`，其中 **16 組（32 列）** 標籤衝突；Dev 有 `0` 組重複；Train ∩ Dev 有 **39 個共用 URL（590 Train / 118 Dev / 190 Disjoint Dev 列）**，但 **`0` 筆完全相同 `(Q, A)`**。
- **模型分級**（`model_registry.csv`, 共 44 筆）：Tier A（確認無洩漏）**22 筆**、Tier B（非巢狀 L1→L2 風險）**9 筆**、Tier D 外部系統 **9 筆**、Tier D 缺失逐列快取（`L0`/`L1`/`BGE emb`/`L4`）**4 筆**。

### 3.2 模型互補、Oracle 與 Shapley 摘要

![Pairwise Rescue & Regression](../outputs/error_mining/figures/fig02_pairwise_rescue_regression_heatmap.png)

![Exact Shapley & Greedy Oracle](../outputs/error_mining/figures/fig04_oracle_coverage_marginal_contribution.png)

- **Turn-Level Oracle A vs B**（`strict_mixed`）：
  - Train (`n=416`)：`TradML_Base3` `91 vs 120` (+29)、`Neural_Track3_6` `158 vs 251` (+93)、**`Internal_Base9` `193 vs 309` (+116 turns / +27.9 pp)**。
  - Dev (`n=37`)：`Internal_Base9` `17 vs 28` (+11)、`External_LLM_All5` `26 vs 31` (+5)。
- **Error Clustering**：見 [fig03_model_error_clustering.png](../outputs/error_mining/figures/fig03_model_error_clustering.png)；**Model × Sample Heatmap**：見 [fig01_model_sample_correctness_heatmap.png](../outputs/error_mining/figures/fig01_model_sample_correctness_heatmap.png)。

### 3.3 失敗分類與題型熱圖（Phase F）

![Failure Taxonomy](../outputs/error_mining/figures/fig05_error_taxonomy_distribution.png)

![Question Type Error Heatmap](../outputs/error_mining/figures/fig07_question_type_error_heatmap.png)

### 3.4 外部 LLM 鑑識（Phase G，Dev n=308）

![Internal vs External LLM Outcome](../outputs/error_mining/figures/fig06_internal_vs_external_llm_complementarity.png)

- **CSE-UOI Stage 1 → Stage 2 DCG 審計**：Stage 2 DCG 觸發 `100` 列，實際改變預測 `33` 列（修對 **`20`**、改錯 **`13`**，淨 `+7` 列），主因將過多 `Clear Reply` 收斂至 `Ambivalent`（`Clear Reply` 預測率 `33.4% → 24.4%`，逼近 Dev Gold `25.7%`）。
- **雙 LLM 仲裁實驗**：當 `CSE-S2` 與 `CLaC-P` **一致（260/308）**，準確率 **`87.69%`**；當兩者**分歧（48/308）**，單靠 `CSE-S2` 僅 `56.25%`、`CLaC-P` 僅 `43.75%`，而我們零 LLM 成本的 `ensemble_raw` 竟達 **`54.17%`**（當 `ensemble_raw` 站在 `CSE-S2` 一邊時準確率達 `59.26%`）。
- **5 個獨立 LLM 成員獨特救回**：`Qwen3-235B` (**10**)、`Gemini-CSE` (3)、`Gemini-3-Flash` (2)、`Grok` (1)、`GPT-5` (0)。

### 3.5 信心校準與零推論路由模擬（Phase I & J）

![Calibration and Selective Risk](../outputs/error_mining/figures/fig08_confidence_calibration_selective_risk.png)

![Routing Budget Curve](../outputs/error_mining/figures/fig09_routing_budget_performance_curve.png)

- **完整預算曲線**（`ensemble_raw → CSE-UOI S2`, Dev 308）：見 [routing_budget_curves.csv](../outputs/error_mining/routing_budget_curves.csv)。
  - **Row-level vs Turn-joint Token 成本**：50% 預算（154 列，`low_confidence`）逐列需 `154 calls / 104,779 tokens`，若改採 Turn-joint 打包僅需 **`108 calls / 74,164 tokens`（省 29.2% tokens）**。註：離線外部預測僅模擬逐題選擇，非實際生成式 Sibling-Aware 推論。

### 3.6 人類標註分歧分析（Phase K，Dev n=296 標準映射，排除 12 筆非標準）

![Human Disagreement vs Model Failure](../outputs/error_mining/figures/fig11_human_disagreement_vs_model_failure.png)

- 3 類標註**全一致（n=218）**：`ensemble_raw` 錯誤率 `28.9%`、`CSE-S2` `11.0%`、`CLaC-P` `11.9%`。
- 3 類標註**有分歧（n=78）**：`ensemble_raw` 飆升至 **`51.3%`**、`CSE-S2` **`33.3%`**、`CLaC-P` **`38.5%`**。
- 9 類標註有分歧但 3 類全一致（n=93）：`ensemble_raw` `33.3%` vs `CLaC-P` **`8.6%`** / `CSE-S2` **`10.8%`**。
- 模型不確定度與人類分歧的相關性存在但屬弱正相關（Spearman `ρ = 0.1466–0.1796`）。

---

## 四、最適合期末上台展示的 5 個案例

詳見完整逐字稿分析 [CLARITY_Error_Casebook.md](./CLARITY_Error_Casebook.md) 與 [fig12_sibling_question_case_visualization.png](../outputs/error_mining/figures/fig12_sibling_question_case_visualization.png)：

1. **`Dev 254/297/167`（Turn 127）**：`"I thought you were going to ask me about the pig."` — 9/9 內部誤判 `CNR`，雙 LLM 精準辨識幽默閃躲 `Ambivalent (Dodging)`。
2. **`Dev 212`**：Q `"Will it happen in the next months?"` / A `"Sometime next year, I would say."` — 人類 3/3 一致標 `Implicit`，**所有系統（含所有 LLM）全錯**。
3. **`Dev 260`**：`"I did, and I'm not telling you who."` — 9/9 內部被後句騙成 `CNR`，雙 LLM 精準切分提問範圍救回 `CR`。
4. **`Dev 140`**：`"No, it wasn't coordinated with me..."` — 開頭 `No` 回應的是兄弟題，9/9 內部與 `CLaC-P` 全錯，僅 `CSE-S2` 救回 `Ambivalent`。
5. **`Train 626 vs 627`（Turn 400）**：同答 `"No, we—there are no details."` — `L3b` 與 `Ensemble Raw` 成功區分 `626=CR` vs `627=Amb`，`RoBERTa CE3` 坍縮為 `CNR`。

---

## 五、可直接貼給組員的 LINE 短訊

> 哈囉大家！Phase 4 錯誤探勘全部跑完了（零 GPU、純用現有快取分析 3,448 Train + 308 Dev + 外部 5 個 LLM）。先給 4 個超猛的結論：
> 1. 我們現有 9 個基模的 Oracle 其實高達 92.5%（Dev 93.2%），`Ensemble Raw` 錯的 108 題裡有 87 題（81%）現有模型早就能解，只有 16 題非靠 LLM 不可、4 題連所有 LLM 都全錯！
> 2. 別亂刪 `DeBERTa Pair`！它單模 OOF 只有 0.5210，但 Exact Shapley 有 58 題獨特救回（全場第 2），還獨自答對 Dev 77/171。
> 3. 找到超神 LLM Routing 訊號：只打 10% 預算（31 題）用 `low_confidence`，Dev F1 就從 0.5903 跳到 0.6611（CP 值是隨機的 2.4 倍）；而「兄弟題撞到同一句」的 `turn_best_sent_collision` 前 25% 是 27 救回 : 1 退步！
> 4. 下一階段最值得衝的是「**Selective Sibling-Aware Joint Cascade（Arch X）**」：多子題回合整組一次丟給 LLM 聯合比對（省 ~30% tokens + 專治 95% 子題坍縮），單題只挑低信心／高分歧送 LLM。報告跟 12 張簡報圖都推上 `experiments-cthou` 了！
