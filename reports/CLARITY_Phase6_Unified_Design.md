# CLARITY Phase 6 — 預註冊跨分支整合設計與 Phase 5 稽核附錄
*(Pre-Registered Unified Evidence–Concept Fusion & Macro-F1-Aware Utility Routing Protocol)*

- **日期**：2026-12-21
- **分支**：`experiments-cthou`（唯讀鏡像 `origin/experiments-cpoe @ 2c25b224`）
- **計算資源**：**0 GPU / 0 新 LLM 推論 / 0 Transformer 微調**（純 CPU 重現與整合，執行 Tracks 0–3）
- **切分驗證**：`outputs/handoff/folds_url_5fold.csv` 在兩個分支的 Git Blob SHA **100% 相同**：
  `93db904fd6353bc6d8b4413ada79cf6683c9b410`
- **零官方測試集窺探規範（Zero-Eval-237-Peeking）**：Phase 6 Tracks 0–3 **嚴禁載入、檢查或評估**官方 Eval 237 標籤（由 [data_loader.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/experiments/phase6_unified/data_loader.py) 之 `assert_no_eval_gold_access()` 與 [test_phase6_unified_integrity.py](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/tests/test_phase6_unified_integrity.py) 強制防護）。

---

## 1. 跨分支協定一致性聲明（`sel` vs `avg4-8`）

從 `origin/experiments-cpoe` 直接透過 `git show` 鏡像至本地 `.gitignore` 目錄 `outputs/phase6_unified/local_cache/cpoe_mirror/` 之資產包含：
- **Encoder Parquets（`sel` 協定，驗證折選出之最佳 epoch）**：
  - `SG42`（RoBERTa-large，`20261218_sgunibuc_urlfold_task1_kfold`）
  - `SG43`（RoBERTa-large，`20261220_sg_s43_task1_kfold`）
  - `D0`（DeBERTa-v3-large，`20261219_enc_d0_task1_kfold`）
- **Llama-3.1-8B 概念問卷 Parquet（49 欄，完整 Train 3,448 & Dev 308）**：
  - `R1–R6`（Responsiveness）、`C1–C6`（Commitment）、`N1–N4`（Non-engagement）：共 16 維連續 Log-Odds `log P(Yes) - log P(No)`
  - `X1–X8`：8 維無關主題 Placebo 控制題
  - `T1–T9`：9 維 Taxonomy 複述探針（作為 `evidence_sufficiency` 的直接對照組）
- **注意**：隊友報告中主協定為 `avg4-8`（epoch 4–8 機率平均），其原始 `.npz` 未提交進 Git。本輪 Tracks 0–3 統一於 Git 既有之 `sel` Parquets 上執行並明確標註 `sel`；`data_loader.py` 已預留 `--encoder-protocol avg4-8` 接口以便未來補齊。
- **指標雙口徑規範**：本輪主要比較基準採用 **Pooled 3,448 URL 5-Fold OOF Macro-F1**，並同步輸出 **Fold-Mean ± Std OOF**、**Zero-Shot Dev 308** 與 **Disjoint-URL Dev 190**。

---

## 2. 預註冊假說（Pre-Registered Hypotheses H1–H6）

| 編號 | 假說陳述 | 關鍵實驗設計 | 成功判準 |
| :---: | :--- | :--- | :--- |
| **H1** | `Arch C` 的增益**不全由** `evidence_sufficiency`（與 Qwen 三分類高度共線）驅動；非充分度結構特徵（`quote_grounded`, `quote_len`, `missing_info_empty`）與同回合引文特徵本身具有獨立增益。 | Track 1：`A2_base_plus_non_suff_only`、`S1_non_suff+sib_quote` vs `A0_base_only`、`P4/P5` Placebo。 | Non-suff 顯著優於 `Base Only` 與 `Random/Shuffled` Placebo，且 `Sib-Swap` 明顯掉分。 |
| **H2** | 同回合相對證據特徵（`sib_*`，7 維）與子問題專屬證據對應能提升 `StrictMixed Exact` 並降低坍縮。 | Track 1：`S2_arch_c_plus_sibling` vs `A3`、`P1/P2` 循環錯排 **Sibling-Swapped Derangement**。 | 真實配對優於 `Sibling-Swapped`（特別在 `OOF` 與 `StrictMixed Exact`）。 |
| **H3** | 跨分支整合（隊友強 Encoder `SG43/D0` + 16 維 `Llama RCN` + 我方 `Qwen Evidence+Sibling`）能穩定超越任一單分支模型。 | Track 2：`M0 → M10` 特徵遞進 + `X8 / T9 / RCN-shuffled / Sib-Swap` 控制組。 | `M9/M10` 在 Pooled OOF 與 Zero-Shot Dev/Disjoint-190 皆優於單一 `SG43/D0` 與 `Arch C`。 |
| **H4** | 學習式／校準式融合（Weighted Temp-Scaled PoE、LR Stacking、Conditional Gating）能在不犧牲 Macro-F1 下大幅改善固定 `CPoE` 的校準惡化（ECE / Log-loss）。 | Track 2：相同專家池比較 **6 種融合律 F1–F6**（嚴格 Nested URL 5-Fold CV）。 | 學習式／校準式融合顯著降低 ECE 與 Log-loss 且 F1 ≥ 固定 `CPoE`。 |
| **H5** | 考量類別邊際權重的 **Macro-F1-Aware Utility Router**（`u_f1_sw`, `u_marg_f1`）能在 25% 預算下優於未加權 `u_acc` 與 `b9_vote_entropy`。 | Track 3：比較 `u_acc`、`u_f1_sw`、`u_marg_f1`（$\alpha$ 嚴格於 Train OOF 選定）於 3 軸成本下的表現。 | 至少一組 Macro-F1 Router 在 OOF 或 Dev/Disjoint 同時優於 `u_acc` 與 `b9_vote_entropy`。 |
| **H6** | 端到端 `Router → Stacking`（`Arch C+Sibling` 或 `M9 Unified`）在 25% 預算下優於 `Router → Hard Override`，且即使在強 Encoder（`SG43+D0`）之上仍有正淨收益。 | Track 3：Regime A（弱基準）與 Regime B（強 Encoder `SG43+D0`）全預算曲線。 | 25% 預算下優於隨機與 0% 基準，並比較 `Stacking` 與 `Override` 之救回天花板。 |

---

## 3. 核心數學定義與驗證紀律

### 3.1 Clean Evidence 與 7 維同回合相對證據特徵（`sibling_features.py`）
1. **移除零變異特徵**：`projection_match` 在 Train 3,448 與 Dev 308 皆為常數 `1.0`（`std = 0.0`），全數移除。
2. **Evidence 拆解**：
   - `X_suff`（4 維 one-hot）：`Sufficient / Partial / Missing / Refused`
   - `X_non_suff`（3 維）：`quote_grounded`、`log1p(quote_words)`、`missing_info_empty`
3. **Same-Turn Sibling Relative Evidence（7 維，單子題回合 $m=1$ 安全退化）**：
   給定同回合 $T$、序數充分度 $s(q) \in \{0=\text{Refused}, 1=\text{Missing}, 2=\text{Partial}, 3=\text{Sufficient}\}$ 與正規化引文字集 $W(q)$：
   - `sib_suff_rank_norm` $= \frac{\text{rank}_{\text{avg}}(s(q)) - 1}{m - 1}$（$m=1 \Rightarrow 0$）
   - `sib_suff_gap_to_max` $= \max_{q'\in T} s(q') - s(q)$（$m=1 \Rightarrow 0$）
   - `sib_suff_std_in_turn` $= \text{std}_{q'\in T}(s(q'))$（$m=1 \Rightarrow 0$）
   - `sib_quote_max_jaccard` $= \max_{q'\neq q} \text{Jaccard}(W(q), W(q'))$（$m=1 \Rightarrow 0$）
   - `sib_quote_exclusivity` $= \frac{|W(q)\setminus\bigcup_{q'\neq q} W(q')|}{\max(|W(q)|,1)}$（$m=1 \land W(q)\neq\varnothing \Rightarrow 1$，否則 $0$）
   - `sib_quote_exact_collision` $= \mathbb{I}[m\ge 2 \land W(q)\neq\varnothing \land \exists q'\neq q: \text{norm}(q)=\text{norm}(q')]$
   - `sib_ml_cr_gap_to_max` $= \max_{q'\in T} P_{\text{base}}(\text{CR}\mid q') - P_{\text{base}}(\text{CR}\mid q)$（$m=1 \Rightarrow 0$）
4. **Sibling-Swapped Derangement**：對每個多子題回合（$m \ge 2$）施加循環錯排 $i \mapsto (i+1)\bmod m$，單元測試驗證無任何固定點且所有 $m=1$ 維持不變。

### 3.2 六種融合律（Track 2，同一專家池）
專家池：$E_1 = \frac{1}{2}(P_{\text{SG43}} + P_{\text{D0}})$、$E_2 = \text{Llama RCN LR}(C=0.1, \text{balanced})$、$E_3 = \text{Qwen Evid+Sib LR}(C=0.1, \text{balanced})$（另有無權重版 `E2u, E3u` 供平均與校準比較）：
- **F1. Equal Average**：$\frac{1}{K}\sum_k P_k$
- **F2. Fixed Unweighted PoE (`CPoE`)**：$\text{softmax}(\sum_k \log(P_k + 10^{-9}))$
- **F3. Weighted + Temp-Scaled PoE**：$\text{softmax}(\sum_k w_k \log P_k + b)$，於內折以 L-BFGS 最小化 $\text{NLL} + \lambda(\|w-1\|^2 + \|b\|^2)$（$w_k \ge 0$）
- **F4. Logistic Stacking**：`StandardScaler + L2-LR`（原始融合特徵 `F4` 與專家機率 `F4b` 雙對照）
- **F5. Nonlinear LightGBM**：淺層樹 `max_depth ∈ {2,3}, min_child_samples ∈ {30,50}`
- **F6. Conditional Gating**：$P_{\text{gate}} = g(u_x) P_{F4} + (1 - g(u_x)) P_{E_1}$，$g(u_x)=\sigma(w^\top u_x + b)$，輸入僅含 5 個零 GT 不確定性特徵（`enc_entropy`, `sg43_d0_jsd`, `log1p(turn_size)`, `log1p(answer_words)`, `is_strict_multi`）。

### 3.3 True Nested URL 5-Fold CV 與 3 軸成本會計
- **嵌套驗證**：每個外折 `fd` 僅在 `folds != fd` 內部做 4 折 URL CV 選擇超參數（如 `C ∈ {0.03, 0.1, 0.3, 1.0}`），絕不使用外折標籤或 Dev 標籤；最終 Dev 預測僅由 Train 5 折 OOF 選出最佳超參數後以 Full Train 擬合，**零樣本預測 Dev 308 與 Disjoint-190**。
- **注意層級說明**：所有第二層融合模型在 Train 評估時，系建立於各第一層模型的嚴格 URL 5-fold OOF 預測之上（Level-2-on-Level-1-OOF），並輔以完全獨立的 Zero-Shot Dev 308 與 Disjoint-190 確認。
- **3 軸路由成本**：所有路由實驗同時報告 **Row %**（題數比例）、**Turn Call %**（實際觸發回合數比例）與 **Est. Input Token %**（依 `(interview_question + interview_answer) words × 1.35 + 120` 估計之回合聯合輸入 token 比例）。

---

## 4. Phase 5 Audit Addendum（四項精確性修正）

完整驗證證據已存檔於 [t0_phase5_audit_addendum_metrics.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t0_phase5_audit_addendum_metrics.csv) 與 [t0_arch_c_sufficiency_crosstab.csv](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/phase6_unified/t0_arch_c_sufficiency_crosstab.csv)：

1. **`LearnedNetUtilityRouter` 與 `b9_vote_entropy` 在各切分的勝負界定**：
   - 在 **Dev 308 @ 25%**，`b9_vote_entropy` 的 Macro-F1 略高於 `learned_u_hat_train_oof`（Evidence：`0.6651` vs `0.6615`；Judge：`0.6780` vs `0.6756`），Train OOF 亦然（`0.6470` vs `0.6445`）；但 `learned_u_hat` 在 **淨救回數（Net Benefit）** 上全勝（Evidence：`+24` vs `+19.1`；Judge：`+25` vs `+21.1`；Train OOF：`+194` vs `+170.5`），且在 **Disjoint-190** 兩項指標皆勝出（Evidence：`0.7150 / +19`；Judge：`0.7292 / +20`）。原因在於未加權準確率效用函數忽略了少數類 `CNR` 在 Macro-F1 中的高權重（本輪 Track 3 正式檢驗加權改進版）。
2. **25% 題數預算 ≠ 25% GPU 回合成本**：
   - Dev 308 上 `learned_u_hat_train_oof_transfer @ 25%` 實際選取 **`77/308` 題（`25.0%`）**，但觸及 **`59/191` 回合（`30.9%`）**；因路由器偏好避開超長回答（`answer_words β_net = -0.535`），估算聯合回合輸入 token 比例為 **`23.9%`**（逐題重複輸入估計為 `18.1%`）。後續簡報應精確區分「題目介入率」與「回合／Token 成本」。
3. **`Holm p = 0.00255` 之比較對象邊界**：
   - 該顯著性檢定僅對應 **`exp5_judge` vs `internal_ensemble_raw`**（Dev `ΔF1 = +0.1415`, 95% URL-bootstrap CI `[+0.0570, +0.2297]`, `Holm p = 0.00255`）。對比 `exp1_direct` 時，`ΔF1 = +0.0798`，但 95% CI 為 **`[-0.0189, +0.1757]`**（`mcnemar_p = 0.43404`，跨過 0，不可宣稱顯著）。
4. **`Arch C` `evidence_sufficiency` 共線性與舊版 `0.6047` 隔離**：
   - `evidence_sufficiency` 與 Qwen 三分類高度共線（Train：`Sufficient` `98.69%` CR、`Partial` `100%` Amb、`Refused` `90.70%` CNR、`Missing` `84.69%` Amb / `15.31%` CNR；Dev 達 `100% / 100% / 100%`）；且 `projection_match` 變異數為 0，已於 Phase 6 移除。
   - 舊版非嵌套 stacking **`0.6047`** 早於 Phase 4 [validation_dependency_audit.md](file:///home/cthou/NAS2/cthou/course/data-mining/nycu-data-mining-assignment-final-115-1/outputs/error_mining/validation_dependency_audit.md) 隔離為 Tier B，正式報告一律以無洩漏 `0.5970` / `ensemble_raw 0.6026` 為基準。
