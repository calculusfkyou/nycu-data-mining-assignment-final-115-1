# CLARITY Phase 4｜錯誤探勘與前 LLM 架構一頁式摘要

> **零 GPU、零新 LLM 推論**，完整診斷 Train OOF (3,448) + Dev (308) + 外部 5 個 LLM 逐題預測（未碰 Eval 標籤）。

## 核心結論（5 個關鍵數字）

1. **現有模型潛在覆蓋極高，凸顯 LLM 三重角色**：9 個非生成式基模 Row Oracle 達 **`92.52%`（Train） / `93.18%`（Dev）**；`ensemble_raw` 在 Dev 的 108 錯中有 **`87` 題（80.6%）**可被 Base-9 覆蓋（`CSE-UOI S2` 救回的 77 題中有 **`63` 題**已在內），但推論時不知該信誰，故 LLM 同時扮演 **Classifier / Judge / Expert**。在 21 題 Base-9 全錯裡：`CSE-S2` 單獨 `14`、`CLaC-P` 單獨 `14`、`CSE-S2 ∪ CLaC-P` `16`（排除 `CLaC-Enc` `15`）、8 組外部 LLM 池排除 `CLaC-Enc` `16`、全系統皆錯 `4`。
2. **子題坍縮是致命瓶頸**：當兄弟題 `BGE sim ≥ 0.70` 且屬異標回合（`n=121`），`RoBERTa CE3` 坍縮成同判機率高達 **`95.04%`**；`strict_mixed` 的 Turn Oracle A（整組選 1 模：`193/416`）vs Oracle B（逐題選模：`309/416`）相差 **`+116` 回合（`+27.9 pp`）**。
3. **別只看單模 F1 刪模型**：`deberta_ce9to3_pair` 單模 OOF 僅 `0.5210`，卻是 Exact $2^9$ Shapley 第 2 多獨特救回（**`58` 題**，僅次於 `l2_lgbm` 的 `61` 題），且在 Dev 獨對 `77/171`。
4. **LLM 選擇性呼叫應以預期淨收益 $U(x)$ 衡量（含 1,000 次破同分）**：`ensemble_raw → CSE-UOI S2` 在 Dev 25% 預算（77 calls）下，零同分的 **`entropy`** 達 **`0.7149`（`26R / 2H = +24.0`）**；`turn_best_sent_collision` 破同分平均為 **`25.92R / 2.83H = +23.09 [20.0, 26.0]`**，且在 **Disjoint-190** 上改錯風險最低（`harm_auroc=0.3587`, `0.6146 → 0.7238`, `mixed_exact` `5→8`）；挑最長回答（`0.6014`, `+5.0`）反而差於隨機（`0.6415`, `+13.75`）。Turn-joint 打包可再省 **~29% tokens**。
5. **高信心全錯與標註分歧真相**：Train Base-9 平均信心 `≥0.60` 時全錯率反而達 **`8.90%`**（低信心僅 `3.72%`）。Dev 標準映射（`n=296`）中，人類 9 類分歧但 3 類全一致的 93 題上，外部 LLM 錯誤率僅 **`8.6%–10.8%`**（遠低於內部 `33.3%`），證明 LLM 並非只靠猜測模糊標籤。

## 推薦下一步（Phase 5）

- **P0 首選：`Arch X`（Selective Sibling-Aware Joint Cascade）** — 多子題回合整組一次送 LLM 做聯合子題證據比對，單題只挑低信心／高分歧升級，衝突切片再交由 **Arch F** 仲裁。
- **P1 補強**：`Arch C`（LLM 抽取缺失資訊／承諾 JSON 融合至現有 ML）、`Arch I`（Teacher LLM 蒸餾至本地 DeBERTa-v3），並為未來神經 Layer-2 補建 Depth-2 巢狀 OOF。
- **不優先投入**：硬寫死題型規則（`Arch G`，Dev 小樣本易過擬合）與全量多 LLM 平行投票（`Arch E`，2× 成本僅 `+0.0045` F1 且 `mixed_exact` 18→12 退步）。

## 完整文件

- 主報告：[CLARITY_Error_Mining_Report.md](./CLARITY_Error_Mining_Report.md)
- 85 筆原文案例：[CLARITY_Error_Casebook.md](./CLARITY_Error_Casebook.md)
- 架構提案與 Mermaid 圖：[CLARITY_PreLLM_Architecture_Proposal.md](./CLARITY_PreLLM_Architecture_Proposal.md)
- Phase 5 受控 LLM 實驗設計：[CLARITY_Phase5_LLM_Intervention_Design.md](./CLARITY_Phase5_LLM_Intervention_Design.md)
- 驗證與洩漏審計：[validation_dependency_audit.md](../outputs/error_mining/validation_dependency_audit.md)

## LINE 群組短訊

> Phase 4 錯誤探勘已吸收審計修訂（零 GPU、純快取分析 3,448 Train + 308 Dev + Disjoint-190 + 外部 8 LLM）：
> ✅ Base-9 Oracle 高達 92.5%（`EnsRaw` 108 錯裡 87 題已在 Base-9，`CSE-S2` 77 救回中 63 題也在內）；21 題全錯中 `CSE-S2` 單救 14、`CLaC-P` 單救 14、雙聯集 16（8 組 LLM 池 excl `CLaC-Enc` 16）、全系統皆錯 4。
> ✅ `DeBERTa Pair` 單模雖低（0.5210）但獨特救回 58 題（全場第 2），千萬別刪！
> ✅ 異標兄弟題 `sim ≥ 0.70` 時 `RoBERTa CE3` 95% 坍縮同判；Turn Oracle B−A 差 +116 回合（+27.9 pp）。
> ✅ 改以預期淨收益 $U(x)$ ＋ 1,000 次破同分評估（25% 預算）：`high_entropy` 達 **`0.7149` (26R/2H)**、`turn_best_sent_collision` 破同分平均 **`25.92R/2.83H (+23.09)`** 且在 **Disjoint-190** 改錯風險最低（`harm_auroc=0.3587`）。
> ➡️ Phase 5（固定 `qwen3.5-9b`、雙回報 Dev 308＋Disjoint-190）設計文件與 CPU Dry-Run 骨架已推上 `experiments-cthou`！
