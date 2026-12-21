# CLARITY Reusable Model Cards（`Arch C` / `M6` / `M10` / `F4b` / `F6`）

> 類別欄序（全系統鎖定）：`["Clear Reply", "Ambivalent", "Clear Non-Reply"]`（index `0, 1, 2`）
> URL 5-fold 雜湊：`93db904fd6353bc6d8b4413ada79cf6683c9b410` ｜ `LR_C_GRID = (0.03, 0.1, 0.3, 1.0)`

---

## Model Card 1: `Arch C`（`our_arch_c_nested_clean`）— 獨立原創主模型

- **Architecture**: `StandardScaler` + L2 `LogisticRegression`（25 維輸入 → 3 類 Clarity 機率）。
- **Input Dependencies**:
  - Phase 2/3 Base-9 `X_base`（18 維）：`ensemble_raw`（`= 0.35*L3b + 0.40*DeBERTaPair + 0.25*RoBERTaPair`，非 9 模型平均）、`l3b_lr9to3`、`deberta_ce9to3_pair`、`roberta_ce3` 各 3 類機率（12 維）＋ `entropy`（of `ensemble_raw`）, `b9_vote_entropy`, `b9_disagreement_rate`（**此兩項需全部 9 個 Base-9 模型**）, `turn_best_sent_collision`, `neg_sem_exclusive_gap`（`BAAI/bge-base-en-v1.5`）, `is_strict_multi`（6 維）。
  - Qwen3.5-9B `exp3_evidence` 乾淨特徵（7 維）：`suff__Sufficient`, `suff__Partial`, `suff__Missing`, `suff__Refused`（4 維）＋ `quote_grounded`, `log1p_quote_words`, `missing_info_empty`（3 維）。**（移除常數 `projection_match`。）**
- **Feature Schema & Order**: `BASE_FEATURE_NAMES (18) + SUFF_FEATURE_NAMES (4) + NON_SUFF_FEATURE_NAMES (3)`（定義於 `experiments/phase6_unified/sibling_features.py`）。
- **Class Ordering**: `["Clear Reply", "Ambivalent", "Clear Non-Reply"]`。
- **Training Procedure**: Nested URL 5-fold CV；外層排除驗證 URL，內層 4-fold 依 **OOF Macro-F1**（`metrics_p6.py` `nested_url_cv_fit_predict`）從 `(0.03, 0.1, 0.3, 1.0)` 選取 `C`。
- **Inference Procedure**: 套用折內（OOF）或全訓練集（Dev）之 `StandardScaler` 與 `LogisticRegression.predict_proba`。
- **Required Checkpoints**: Phase 3 6 顆微調神經模型 checkpoints（`roberta_ce3`, `roberta_ce9to3`, `roberta_ce9to3_pair`, `roberta_ev_ce9to3_pair`, `deberta_ce3`, `deberta_ce9to3_pair` — **未落盤！**）＋ `L2`/`L3a`/`L3b` ＋ `BAAI/bge-base-en-v1.5` eval cache ＋ Qwen3.5-9B（`c202236235762e1c871ad0ccb60c8ee5ba337b9a`）。
- **Hyperparameters**: `solver="lbfgs"`, `max_iter=2000`, `class_weight=None`, `C ∈ (0.03, 0.1, 0.3, 1.0)`。
- **Performance**: Audited OOF = **`0.6741`**（ECE `0.0101`、Brier `0.3786`、Mix `127/416`、SFD `88/480`）｜ Dev 308 = **`0.7259`**（Acc `0.8052`、Mix `16/37`、SFD `4/49`）｜ Disj 190 = **`0.7542`** ｜ Eval 237 = **`unavailable`**。
- **Computational Requirements**: CPU `<5s`（使用快取）；沿用既有 OOF `.npz` 下，因 `track3_neural_pairwise.py` 之 Dev 採單次 Full Train，理論上補跑 Eval 需 **6 次 Full Train 神經訓練**（非 36 次）＋ `L2`/`L3a`/`L3b` ＋ BGE ＋ Qwen 單卡推論，但考量凍結與權重不可再現仍不補跑。
- **Known Failure Cases**: 少數類 `Clear Non-Reply` recall 偏低（OOF `0.5169`）；高度依賴 Base-9 與 Qwen 雙向校準。
- **Limitations**: 條件於凍結的 Phase 3 神經 OOF 預測；因缺少 Phase 3 checkpoints 無法於 Eval 237 重現。
- **Reproduction Command**: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase6_final/audit_goal1.py`（需要本地 Phase 3 `.npz` 與 Phase 5 `.jsonl`）。

---

## Model Card 2: `F4b`（`F4b_lr_stack_expert_probs`）— 鎖定主要融合模型

- **Architecture**: 3 專家 9 維機率拼接 → `StandardScaler` + L2 `LogisticRegression`（3 類 Clarity 機率）。
  - **Expert 1 (`E1`)**: `0.5 * (SG43_sel + D0_sel)`（3 維）。
  - **Expert 2 (`E2u`)**: Llama-3.1-8B 16 R/C/N 概念分數 → `StandardScaler + LR`（3 維）。
  - **Expert 3 (`E3u`)**: Qwen3.5-9B `exp3_evidence` 乾淨特徵（7 維）＋ 同回合 Sibling 相對特徵（7 維）→ `StandardScaler + LR`（3 維）。
- **Input Dependencies**: `SG43 sel`、`D0 sel`、`Llama-3.1-8B 16 RCN`、`Qwen3.5-9B exp3_evidence`。**耦合揭露**：`E3u` 的第 14 維 `sib_ml_cr_gap_to_max` 取自 `E1 P(Clear Reply)`，故三專家**並非完全統計獨立**（去耦合診斷版 `E1+E2+E3_no_enc_sib_diag` 仍達 OOF `0.6949` / Dev `0.7832` / Disj `0.8126`）。
- **Feature Schema & Order**: `[E1_CR, E1_Amb, E1_CNR, E2_CR, E2_Amb, E2_CNR, E3_CR, E3_Amb, E3_CNR]`（完整參數與 scaler 存於 `outputs/phase6_final/portable/f4b_model_params.json`）。
- **Class Ordering**: `["Clear Reply", "Ambivalent", "Clear Non-Reply"]`。
- **Training Procedure**: **Strict outer-fold isolation**（`fit_predict_f4b_expert_stack_strict`）：每個 outer fold 僅用 outer-train 建立 inner URL folds 重訓 `E2u`/`E3u` 並產生 cross-fitted 機率，再訓練 meta-LR 與選擇 `C`（Fold-1 canary `0.0`）。Eval 237 預測使用完整 Train 3,448 fit。
- **Inference Procedure**: `E1` + `E2u.predict_proba` + `E3u.predict_proba` → 拼接 9 維 → `meta_lr.predict_proba`。
- **Required Checkpoints**: 隊友 `SG43` / `D0`（`sel` parquets）、`Llama-3.1-8B` concept parquets、`Qwen3.5-9B` JSONL（已於 Eval 鎖定並匯出數值特徵矩陣）。
- **Hyperparameters**: `E2u`, `E3u`, `meta-LR` 皆使用 `C ∈ (0.03, 0.1, 0.3, 1.0)`（依 **OOF Macro-F1** 選取，`metrics_p6.py`）、`class_weight=None`、`solver="lbfgs"`、`max_iter=2000`。**Full-train locked 選定 `meta-LR C=0.3`、`E2u C=0.3`、`E3u C=1.0`**（見 `portable/f4b_model_params.json`）；另 `outputs/phase6_final/f4b_lr_coefficients.json` 係診斷腳本以 OOF NLL 選取（`C=0.03`）。
- **Performance**: Audited OOF = **`0.6932`**（ECE `0.0221`、Brier `0.3545`、LL `0.5923`、Mix `142/416`、SFD `100/480`）｜ Dev 308 = **`0.7920`**（Acc `0.8409`、Mix `16/37`、SFD `3/49`）｜ Disj 190 = **`0.8307`** ｜ **Eval 237\* = `0.7960`**（Acc `0.7975`、CR `0.7799`、Amb `0.8082`、CNR `0.8000`、ECE `0.0718`、**Brier `0.2713`**、**LL `0.4545`**、SameFD `14/43`）。
- **Computational Requirements**: CPU 可於 `<1s` 從可攜參數完全重現；完整雙 LLM + Encoder 重建需單卡 A6000（`SG43` 訓練 3.18 GPU-h ＋ `Llama` 全集 ~42 分鐘 ＋ `Qwen` 全集 ~7.7 GPU-h）。
- **Known Failure Cases**: `E3u` 單獨對 `CNR` recall 極低（OOF **`0.1685`**，Disjoint `0.0000`），偶爾仍會產生誤推翻（見 casebook `C07`）；Eval 237 上 `SameFD = 14/43` 略高於 `F6` (`11/43`) 與 `F2` (`10/43`)。
- **Limitations**: 上游條件於 validation-selected `sel` checkpoint（非端到端零洩漏）；Dev 308 的 `0.7920` 含有樂觀偏移，於 Eval 237 收斂為 `0.7960` 且未達統計顯著超越 `F1`/`E1`。
- **Reproduction Command**: **`python experiments/phase6_final/cli.py --mode reproduce-f4b`**（免 GPU、免原始資料、免 LLM，GitHub clone 即可精確重現 Eval 237！）。

---

## Model Card 3: `M6`（`M6_archc_plus_llama_concepts`）— Extended Arch C

- **Architecture**: `StandardScaler` + L2 `LogisticRegression`（48 維：`Base-9 (18)` + `Qwen Evid (7)` + `Base-CR Sibling (7)` + `Llama 16 RCN (16)`）。
- **Input Dependencies**: Phase 3 Base-9 ＋ Qwen Evidence ＋ Llama 16 RCN（**無隊友大型微調 Encoder**）。
- **Training / Hyperparams**: Nested URL 5-fold CV，`C ∈ (0.03, 0.1, 0.3, 1.0)`，canary `0.0`。
- **Performance**: Audited OOF = **`0.6936`**（ECE `0.0181`、Brier `0.3621`、Mix `141/416`）｜ Dev 308 = **`0.7649`**（Mix `17/37`、SFD `4/49`）｜ Disj 190 = **`0.8267`** ｜ Eval 237 = **`unavailable`**。
- **Key Takeaway**: 即使完全不依賴隊友大型微調 Encoder，結合兩種不同零樣本 LLM 語意特徵也能逼近 `F4b` 的 OOF（`0.6936` vs `0.6932`）。

---

## Model Card 4: `M10`（`M10_unified_full`）— Full Feature Reference

- **Architecture**: `StandardScaler` + L2 `LogisticRegression`（**57 維** = `M9 (36d)` + **`sg42 (3d)` + `X_base (18d)`**，完整展開為 `sg42(3) + sg43(3) + d0(3) + Base-9 X_base(18) + Llama 16 RCN(16) + Qwen Evid(7) + E1 Sibling(7)`）。
- **Performance**: Audited OOF = **`0.7043`**（ECE `0.0208`、Brier `0.3510`、Mix `153/416`）｜ Dev 308 = **`0.7753`**（Mix `14/37`、SFD `4/49`）｜ Disj 190 = **`0.8212`** ｜ Eval 237 = **`unavailable`**。
- **Limitations**: 同時依賴隊友 `sel` Encoders 與 Phase 3 遺失之 checkpoints；主要作為全特徵融合天花板參考。相對 `M9`（36 維：OOF `0.6991` / Dev `0.7488` / Disj `0.8003`，full-train `C=0.03`）同時多了 `sg42` 與 `X_base`。

---

## Model Card 5: `F6`（`F6_conditional_gating`）— 條件式 Gating（實測近似常數混合）

- **Architecture**: $P_{\text{gate}} = g(u) P_{\text{M9}} + (1 - g(u)) P_{\text{E1}}$，其中 $g(u) = \sigma(w^\top u + b)$，`reg = 0.5`，門控特徵 $u = [\text{ent}(E1), \text{JSD}(SG43, D0), \log(1+\text{turn\_size}), \log(1+\text{answer\_words}), \text{is\_strict\_multi}]$。
- **Critical Diagnostic**: 實測學到的權重使 `sigmoid(b) = 0.883208` 且特徵斜率近乎為 0（Eval 237 盲測範圍 **`g(u) ∈ [0.8808, 0.8841]`**，mean `0.8829`, std `0.00067`），故 **`F6` 實際運作如同近似常數凸組合（`~0.883 × M9 + 0.117 × E1`），而非動態逐題切換！** **歸屬提醒：`0.8058` 是 `F6` 的成績，不可直接寫成獨立 `M9` 的成績。**
- **Training / Hyperparams**: Strict outer-fold isolation（內層重訓 `M9`），canary `0.0`。參數存於 `outputs/phase6_final/portable/f6_model_params.json`。
- **Performance**: **Audited OOF = `0.7050`（最高）**（ECE **`0.0200`**、Brier `0.3523`、LL **`0.5828`**、Mix `152/416`、SFD `97/480`）｜ Dev 308 = `0.7631`（Mix `16/37`、SFD `4/49`）｜ Disj 190 = `0.8010` ｜ **Eval 237\* = `0.8058`（最高）**（Acc `0.8017`、CR `0.7805`、Amb `0.8083`、CNR `0.8286`、**ECE `0.0433`**、Brier `0.2725`、LL `0.4566`、SameFD `11/43`）。
- **Reproduction Command**: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/phase6_final/build_frozen_eval_predictions.py`（需本地快取）。
