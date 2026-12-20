# CLARITY Phase 4｜前 LLM 系統架構提案與下一輪實驗計畫（Pre-LLM Architecture Proposal）

> **依據資料**：[architecture_evidence.csv](../outputs/error_mining/architecture_evidence.csv)、[oracle_turn_ab.csv](../outputs/error_mining/oracle_turn_ab.csv)、[routing_budget_curves.csv](../outputs/error_mining/routing_budget_curves.csv)、[external_llm_rescue.csv](../outputs/error_mining/external_llm_rescue.csv) 與 [CLARITY_Error_Mining_Report.md](./CLARITY_Error_Mining_Report.md)。

---

## 一、候選架構完整實證評估（Architectures A–I ＋ 資料發現混合架構 Arch X）

![Failure Mode x Architecture Matrix](../outputs/error_mining/figures/fig10_failure_mode_architecture_matrix.png)

| 架構 | 目標失敗模式 | 實證支持摘要 | 推論成本 | 工程複雜度 | 學術貢獻 |  Leakage 風險 | 優先度 |
|---|---|---|---|---|---|---|---|
| **Arch A｜Direct LLM** | 隱含回答、缺資訊、修辭迴避 | Dev `CSE-S2` `0.8100` (`+55 net`), `CLaC-P` `0.7815` (`+49 net`)；但 `strict_mixed` 失敗中 `15/19` 仍同判坍縮 | 100%（多抽樣達 10×） | 低 | 低（對照組） | 低 | **P2** |
| **Arch B｜Selective Cascade** | 低信心、高分歧題 | 10% 預算 `0.6611` (`+41.9/100 calls`)、25% `0.6999`、50% `0.7367`；風險：漏掉高信心全錯 (`8.9%`) | 低–中 (10–50%) | 低–中 | 中 | 低（URL CV 選門檻） | **P1** |
| **Arch C｜Semantic Feature Extractor** | 高重疊未答、缺時間/數字/承諾、隱含拒答 | Base-9 Oracle 已達 `92.5%`；高重疊×Dodging 錯率 `+13.5 pp`；JSON 特徵可補齊詞袋盲點 | 中–高（一次快取） | 中 | 高 | 中（須 Depth-2 CV） | **P1** |
| **Arch D｜Sibling-Aware Joint** | `StrictMixed` 坍縮、子題碰撞 | `sim≥0.70` 異標回合 `CE3` 坍縮 `95.0%`；Turn Oracle B−A **`+116 回合 (+27.9 pp)`**；打包省 ~30% tokens | 低–中 | 中 | **極高** | 低 | **P0** |
| **Arch E｜Parallel ML+LLM Ens** | 單一 LLM 過度推論／先驗偏移 | 雙 LLM 一致率 `84.4%` (`87.7%` acc)；但 3 方投票 `0.8145` 僅 `+0.0045` 且 **`mixed_exact` 18→12 退步** | 極高 (200–500%) | 低–中 | 低–中 | 低 | **P2** |
| **Arch F｜LLM Arbitrator** | Trad vs Neural / 雙 LLM 衝突 | 雙 LLM 衝突 (`n=48`) 時 `CSE-S2` 掉至 `56.3%`、`EnsRaw` 達 `54.2%`；適合精準仲裁 | 低 (~20–40%) | 中 | 中–高 | 低 | **P1** |
| **Arch G｜Specialist Routing** | 高錯誤率題型 (`Hypothetical`/`Why`) | Dev 淨增益差異大（`Hypothetical +34.2%` vs `Multi_Condition -9.5%`），但各題型 `n` 過小 (`1–38`) | 中 (35–55%) | 中–高 | 中 | **高（易對 Dev 過擬合）** | **P3**（延後） |
| **Arch H｜Counterfactual Answer** | 高重疊假回答、缺槽位 | 直接對照「應答形式 vs 實答」，適合併入 Arch D prompt 消融 | 高 (2× 輸出) | 中 | 高 | 低 | **P2** |
| **Arch I｜Teacher→Student Distillation** | 零 LLM 成本部署（尤其 Eval 62.4% 單題） | 本地與外部 LLM 差 `~0.19 F1`；須先標註 Train 3,448 筆 | 推論 **0 LLM**（一次性訓練成本） | 高 | **極高** | 低（須 OOF teacher） | **P1（Phase 5 壓軸）** |
| **Arch X｜Selective Sibling-Aware Joint Cascade + Structured Evidence** *(資料自然發現)* | 同時解決 `StrictMixed` 坍縮、隱含回答與算力成本 | 結合 Arch D 的 Turn 聯合推理 + Arch B 的單題選擇性升級 + Arch C 的結構化證據輸出 | **低–中** | 中 | **極高** | 低 | **P0（推薦終極架構）** |

> **缺乏實證支持而不建議優先投入的架構**：
> - **Arch G（硬編碼題型路由）**：Dev 單題型 `n` 多在 `1–38` 之間，直接依 Dev 增益寫死路由極易過擬合。
> - **Arch E（全量多 LLM 平行投票）**：雙倍成本僅換 `+0.0045` F1，且會傷害 `strict_mixed`（`18 → 12/37`），應改為僅在衝突切片啟用的 **Arch F（仲裁）**。

---

## 二、六項不同維度的最佳架構推薦

| 評選目標 | 推薦架構 | 核心理由 |
|---|---|---|
| **1. 最值得優先實作的架構** | **Arch X（Selective Sibling-Aware Joint Cascade）** | 直接命中研究核心痛點（95% 子題坍縮 + Oracle B−A 27.9 pp 缺口），同時比全量單題 LLM 省 ~30% tokens。 |
| **2. 最有研究創新性的架構** | **Arch D / Arch X ＋ Arch C（語意證據 JSON 融合）** | 將政治學「子題覆蓋度／缺失槽位」結構化並做同回合聯合對比，而非單純套 Prompt 分類。 |
| **3. 最適合期末專題時程的架構** | **Arch B（Selective Cascade）＋ Arch D（Multi-Q Joint）** | 兩者皆可在 1–2 天內完成、無需全量重訓 5-fold Neural 模型，結果直觀適合簡報。 |
| **4. 最有機會提升 Macro-F1 的架構** | **Arch I（LLM 蒸餾 DeBERTa-v3）或 Arch X（全開聯合模式）** | 蒸餾可將 ~0.78–0.81 LLM 語意判準內化至本地 Cross-Encoder，搭配 `L3b` + 9→3 投影穩定拉高整體 F1。 |
| **5. 最能改善 `StrictMixed` 的架構** | **Arch D（Sibling-Aware Joint Turn Reasoning）** | 讓模型一次看到全部兄弟子題與同一段回答，直接解除獨立預測導致的 `15/19`（`CSE-S2`）與 `95%`（`CE3`）同判坍縮。 |
| **6. 最具成本效率的架構** | **Arch B（`low_confidence` + `turn_best_sent_collision` 路由）** | 僅 10% 呼叫即可取得 `+41.9 net / 100 calls`；`turn_best_sent_collision` Top-25% 達 **27 救回 : 1 退步**。 |

---

## 三、推薦最終系統架構圖（Arch X: Selective Sibling-Aware Joint Cascade）

```mermaid
flowchart TD
    A["Input Turn: (interview_question, interview_answer, sub-questions[])"] --> B["Layer 1 (Fast Local Base Ensemble, Zero LLM)<br/>L3b LR9to3 + RoBERTa CE3 + DeBERTa Pair + L2 LGBM + RoBERTa Ev-Pair"]
    B --> C["Observable Structure Split (Label-Free)"]
    C -->|"StrictMultiQ (turn_size >= 2, no repeats)"| D["Check BGE turn_best_sent_collision<br/>OR Base-9 disagreement / low margin"]
    C -->|"TrueSingleQ / RepeatSubQ"| E["Check Calibrated low_confidence<br/>OR Base-9 vote entropy / JSD"]
    D -->|"Easy & Consensus"| F["Keep Local Ensemble Prediction<br/>(Optional SoftShrink / L3b+Pair calibration)"]
    D -->|"Hard / Collision / Sub-Q Risk"| G["Arch D: Sibling-Aware Joint LLM Call<br/>(1 call per turn: ALL sub-Qs + answer)"]
    E -->|"High Conf & Consensus"| F
    E -->|"Uncertain / High Entropy"| H["Single-Q Structured LLM Call<br/>(9->3 + missing info + evidence span)"]
    G --> I["Structured JSON Output per Sub-Q:<br/>evidence_span, requested_vs_provided, missing_slot, 9->3 label"]
    H --> I
    I --> J{"Conflict Check:<br/>Internal vs LLM Strongly Contradict?"}
    J -->|"Agree / Low Internal Conf"| K["Final Prediction (Adopt LLM / Calibrated Merge)"]
    J -->|"Strong Conflict (e.g. High-Conf CR vs Amb)"| L["Arch F: Secondary Blind LLM Arbitrator<br/>(only ~10-15% of total turns)"]
    L --> K
```

---

## 四、下一輪（Phase 5）可直接執行的實驗計畫

### 階段 5.1｜最小可行 LLM 消融（控制預算，優先驗證 `Arch D` 與 `Arch X`）
1. **固定基準與資料**：完全沿用固定 URL 5-Fold CV（`folds_url_5fold.csv`）與 Dev 308（Eval 237 留到最終單次推論，絕不看標籤）。
2. **核心對照實驗（同一個本地/API LLM 模型）**：
   - **Exp 5A (`Arch A`)**：Independent single-Q 9→3 Prompt（基準線）。
   - **Exp 5B (`Arch D`)**：Sibling-Aware Joint Turn Prompt（同一回合所有子題一次輸入，輸出逐題 `evidence_span` + `covered?` + `missing_slot` + `9→3`），直接量測 `strict_mixed` exact、`same_false_div` 與 token 節省率。
   - **Exp 5C (`Arch D + Counterfactual`, `Arch H`)**：在 Joint Prompt 加入「若直接回答該題應包含哪些資訊」一句式反事實檢核，測試是否改善 `ft_01_topic_overlap` 與 `ft_06/07` 缺失資訊。
   - **Exp 5D (`Arch B / X` Budget Sweep)**：以 URL-CV 校準的 `low_confidence` + `turn_best_sent_collision` 進行 `10% / 25% / 50%` 預算曲線實測（對照本報告離線模擬！）。

### 階段 5.2｜無洩漏 Neural / Layer-2 補強（GPU）
1. **解決 Phase B 審計的 Tier B 缺口**：若未來要正式報告 `Global_All7_NLL`、`StructRouted_3Route`、`SemNeuralGate` 或 **Arch C JSON 融合**的 5-fold 分數，必須先為 Neural Cross-Encoder 補建 **Depth-2 巢狀內折 OOF**（或改用固定超參／獨立 Holdout 驗證）。
2. **受控 `pair_weight` 掃描**：針對 `deberta_ce9to3_pair`（OOF `0.5210`、獨特救回 `58`）在固定 batch 採樣下測試 `pair_weight ∈ {0, 0.05, 0.1, 0.2}`，確認能否兼顧 `0.59+` F1 與子題排序力。
3. **Sibling-Aware Cross-Encoder + Arch I 蒸餾**：
   - 將 `[SEP] other_sub_questions` 納入 `DeBERTa-v3` 上下文。
   - 若 LLM 在 Train 5-fold 展現穩定增益，使用**零樣本或 OOF Teacher LLM** 標註 Train 3,448 筆軟標籤，進行 **CE + KD 蒸餾**至本地學生模型，完成「可離線部署、零 API 成本、高 F1 + 高 `strict_mixed`」的完整期末成果！
