# AGENT_HANDOFF — `experiments-cthou` Maximum-Information Transfer Brief

> **Audience**: Autonomous AI coding agent (e.g., on `origin/experiments-cpoe` preparing `P6_report.md`) or researcher absorbing **100% of verified outcomes** from `experiments-cthou` in one read.
> **Machine-Readable Companion**: [`outputs/phase6_final/agent_transfer_manifest.json`](outputs/phase6_final/agent_transfer_manifest.json)
> **Status**: **RESEARCH FROZEN (2026-12-21)** — Zero GPU / Zero Eval-gold tuning / Bit-locked Eval 237 predictions.

## Boot Header (Immutable Anchors)

| Anchor | Value |
|---|---|
| Source Branch | `experiments-cthou` (do NOT modify `main`, `EDA`, or `experiments-cpoe`) |
| Starting Commit → Pre-Eval Lock → Initial Freeze | `e354f2a` → `7fda3a4602ecadd2c1be3c5587b3c443889d9` (`7fda3a4`) → `f3aed57947845ef49f685b2c80b731c101a0c928` (`f3aed57`) |
| Teammate Reference (read-only) | `origin/experiments-cpoe@2c25b22` |
| Shared URL 5-Fold Blob SHA | `93db904fd6353bc6d8b4413ada79cf6683c9b410` (`outputs/handoff/folds_url_5fold.csv`, `max_folds_per_url_group = 1`) |
| Blind `data/eval.csv` SHA256 | `8d70692c262985819c8d08e59e5e11b4ed984fd951aa4a2c016cf5439bfb374e` |
| Eval Gold `task1_eval_labels.txt` SHA256 | `d452123c7afdd62a20aa84157572dec0a5559260055a4577376c46aed9b11fba` (CSE-UOI commit `5d62a9b5cc865027588fed1ecddf484b4bf05190`) |
| Eval Provenance Label | **Public-label offline reevaluation** following earlier teammate baseline evaluations — **NOT** official leaderboard submission |
| Class Order (all arrays & CSVs) | `["Clear Reply", "Ambivalent", "Clear Non-Reply"]` (index `0, 1, 2`) |
| Zero-GPU GitHub-Only Verify | `python experiments/phase6_final/cli.py --mode verify` (also `--mode cached`, `--mode reproduce-f4b`, `--mode figures`) |

---

## 1. Decision Matrix (Mapped to `experiments-cpoe` `P6_report.md` U3/U4/U5/X10)

### Absorb Immediately (Top 5 High-ROI Assets)
1. **`Qwen3.5-9B exp3_evidence` Structured Prompt** ([`experiments/phase5_llm/prompts.py`](experiments/phase5_llm/prompts.py)): Zero fine-tuning, Eval 237 **Macro-F1 = `0.8035`** (Acc `0.8059`, `+0.0350` vs `Qwen Direct 0.7685`), **97.47% (`231/237`) verbatim quote grounding** (Train `93.65%`, Dev `94.48%`). Directly serves `U3` fact-checkers/journalists needing explainable textual evidence.
2. **Probability-Calibrated Fusion (`F4b` / `F6`)**: Slashes Eval 237 Log-loss from `0.6747` (`E1`) / `0.7601` (`SG43`) / `0.7509` (`F2 CPoE`) down to **`0.4545` (`F4b`) / `0.4566` (`F6`)** and Brier from `0.3657` down to **`0.2713` (`F4b`) / `0.2725` (`F6`)**, with `F6` achieving lowest Eval ECE-10 (**`0.0433`**) and highest Eval Macro-F1 (**`0.8058`**).
3. **Fixed-Model Inference-Time Sibling-Swap Intervention** (`outputs/phase6_final/arch_c_retrospective.csv`): Proves models read sub-question-specific evidence rather than answer-level shortcuts — under the NLL-CV diagnostic clean baseline, swapping evidence strictly within same-turn siblings drops `S2` Dev `-0.0613`, `M6` Dev `-0.0515`, `M9` Dev `-0.0522`, and `F4b` Dev **`-0.0655`** (`0.7822 → 0.7167`, 95% CI `[-0.0973, -0.0405]`, `Mixed Exact → 5/37`, flip `7.79%`).
4. **X10 Audit & Eval 237 Text-Drift Protocol**: Fold-1 label-flip canary test (caught `0.3133` / `0.3396` indirect Level-2 OOF leakage in pre-audit `e354f2a` → fixed to **`0.0`**), `sel` epoch-selection gap measurement (`SG43 +0.0316`, `D0 +0.0195`), and verified Eval 237 normalization (`iq 211/237` and `ia 231/237` leading `\n`, `237/237` speaker prefix, `question_order` shifted `[1,73] → [0,2]`).
5. **Zero-GPU Portable Bundle** ([`outputs/phase6_final/portable/`](outputs/phase6_final/portable/)): Git-tracked numeric-only OOF/Dev/Eval probability matrices, blind numeric Eval features, and `F4b`/`F6` JSON parameters. Directly reusable to compute teammate `U4` (`Cohen's κ / 0.636`) without GPU or raw text.

### Proven Dead Ends / Do NOT Waste Time Repeating
- **Dynamic conditional gating on strong encoders**: Under `reg=0.5`, `F6` collapsed to a near-constant convex blend (`sigmoid(b) = 0.883208`, Eval `g(u) ∈ [0.8808, 0.8841]`). Do NOT market `F6` as adaptive per-instance routing.
- **Claiming "25% routed rows = 75% GPU saved"**: Measured `M9` OOF at `25.0%` row budget triggers **`32.4%` turns**, **`33.1%` Qwen prompt tokens**, **`36.9%` Qwen completion tokens**, **`35.1%` 4:1 weighted**, **`36.7%` Qwen measured latency**, and `30.4%` combined LLM stack (excluding 100% mandatory base encoder `SG43+D0` overhead).
- **Retraining Phase 3 models or chasing `avg4-8` NPZ**: Low marginal ROI; Scope Freeze is active.
- **Prior-only intercept shift or scalar weighted average on `F1`**: `F1 + Prior` gives Dev `Δ = +0.0000`; `Scalar Weighted Avg` (`w=[0.4274, 0.2839, 0.2887]`) **hurts** Dev (`-0.0151`).
- **Using `E3u` alone as a classifier**: OOF `CNR recall = 0.1685` (`Disjoint = 0.0000`); it is strong at `CR` and `Mixed Exact (140/416)`, NOT minority `CNR`.
- **Using retrained Sibling-Swap alone to test sub-question sensitivity**: LR down-weights noisy swapped features during retraining; always pair with fixed-model inference-time swap.
- **Teammate `D08` negative results (referenced read-only from `origin/experiments-cpoe`)**: Turn-contrast expert (`-0.002`), joint decoding (`Δ = 0.000`), style expert (`-0.012`).

---

## 2. Authoritative Ground-Truth Scoreboard & Statistical Tests

### Core Scoreboard (`outputs/phase6_final/unified_scoreboard.csv` + `t2_feature_progression.csv` for `M9`)

| Model ID | Role | Isolation Tier | OOF (3,448) | Dev (308) | Disj (190) | **Eval 237*** | Eval Acc | Eval ECE-10 | Eval Brier | Eval LL | Eval SameFD (`n=43`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority_ambivalent` | ref | T1 end-to-end | 0.2478 | 0.2672 | 0.2646 | **0.2203** | 0.4937 | 0.5063 | 1.0127 | 8.1611 | 0/43 |
| `tfidf_lr` | ref | T1 end-to-end | 0.4880 | 0.4072 | 0.3989 | **0.4886** | 0.5359 | 0.0463 | 0.5639 | 0.9201 | 8/43 |
| `A0_base_only` | ablation | T2 Phase3 OOF | 0.6154 | 0.6011 | 0.6258 | `not_in_locked_eval` | — | — | — | — | — |
| `M1_sg43_sel_raw` | ref | T3 `sel` upstream | 0.6641 | 0.6868 | 0.7194 | **0.7793** | 0.7679 | 0.1233 | 0.3617 | 0.7601 | 12/43 |
| `M2_d0_sel_raw` | ref | T3 `sel` upstream | 0.6738 | 0.6772 | 0.6460 | **0.7172** | 0.7173 | 0.1587 | 0.4161 | 0.7751 | 14/43 |
| `M3a_sg43_d0_avg_raw` (`E1`) | practical base | T3 `sel` upstream | 0.6817 | 0.6741 | 0.6695 | **0.7617** | 0.7553 | 0.1244 | 0.3657 | 0.6747 | 13/43 |
| `E2u_llama_concepts_lr` (`E2`) | ref | T1 end-to-end | 0.5870 | 0.6429 | 0.6777 | **0.7139** | 0.7257 | 0.0488 | 0.3919 | 0.6189 | **5/43** |
| `our_qwen_exp1_direct` | ref | zero-shot LLM | — | 0.6520 | 0.6737 | **0.7685** | 0.7932 | — | — | — | 9/43 |
| `our_qwen_exp3_evidence` | ref | zero-shot LLM | 0.6492 | 0.7045 | 0.7282 | **0.8035** | **0.8059** | — | — | — | 12/43 |
| `E3u_qwen_evid_sib_lr` (`E3`) | ref | T3 `E1 P(CR)` sib | 0.5492 | 0.5972 | 0.5183 | **0.6929** | 0.7637 | 0.0750 | 0.3700 | 0.6123 | 11/43 |
| `M_llm_only_pure_no_enc_sib` | audit anchor | T1 end-to-end | 0.6667 | 0.7128 | 0.7455 | `not_in_locked_eval` | — | — | — | — | — |
| `our_arch_c_nested_clean` | **primary** | T2 Phase3 OOF | 0.6741 | 0.7259 | 0.7542 | `unavailable`† | — | — | — | — | — |
| `M6_archc_plus_llama_concepts` | **primary** | T2 Phase3 OOF | 0.6936 | 0.7649 | 0.8267 | `unavailable`† | — | — | — | — | — |
| `M9_unified_no_ourbase`‡ | internal (`F6`) | T3 `sel` upstream | 0.6991 | 0.7488 | 0.8003 | `not_standalone`‡ | — | — | — | — | — |
| `M10_unified_full` | **primary** | T3 `sel`+Phase3 | 0.7043 | 0.7753 | 0.8212 | `unavailable`† | — | — | — | — | — |
| `F1_avg_3exp_E1_E2_E3` | primary ctrl | T3 `sel` upstream | 0.6832 | 0.7354 | 0.7730 | **0.7808** | 0.7806 | 0.1158 | 0.3084 | 0.5180 | 16/43 |
| `F2_fixed_poe_3exp_CPoE` | ref ctrl | T3 `sel` upstream | 0.7000 | 0.7435 | 0.7549 | **0.7767** | 0.7722 | 0.1457 | 0.3545 | 0.7509 | 10/43 |
| `F3_weighted_temp_poe` | secondary | T3 strict nested | 0.7037 | 0.7462 | 0.7572 | `not_in_locked_eval` | — | — | — | — | — |
| `F4b_lr_stack_expert_probs` | **primary** | T3 strict nested | 0.6932 | **0.7920** | **0.8307** | **0.7960** | 0.7975 | 0.0718 | **0.2713** | **0.4545** | 14/43 |
| `F6_conditional_gating` | **primary** | T3 strict nested | **0.7050** | 0.7631 | 0.8010 | **0.8058** | 0.8017 | **0.0433** | 0.2725 | 0.4566 | 11/43 |

\*`Eval 237` = public-label offline reevaluation; **`strict_mixed = 0`, `strict_same = 43`, `single = 148`** (`Mixed Exact` undefined on Eval).
†Missing Phase 3 neural checkpoints (see Section 3).
‡`M9` (36d) is **NOT** `0.8058`! **`0.8058` is `F6` (`~0.883*M9 + 0.117*E1`)**. `M9` was only computed internally inside `build_frozen_eval_predictions.py` to feed `F6`.

### Key Statistical Tests (`outputs/phase6_final/statistical_tests.csv`, 5,000 URL-clustered bootstrap)
- **Train Audited OOF (`287 URLs`, `n=3,448`)**:
  - `Arch C vs A0`: `+0.0588` CI `[+0.0437, +0.0747]` (excludes 0), McNemar `p_holm < 1e-5` (`415` rescue / `244` harm)
  - `F6 vs E1`: `+0.0233` CI `[+0.0087, +0.0371]` (excludes 0), `p_holm < 1e-5`
  - `M10 vs E1`: `+0.0226` CI `[+0.0061, +0.0394]` (excludes 0), `p_holm = 1.27e-5`
  - `F4b vs F1`: `+0.0100` CI `[-0.0020, +0.0221]` (crosses 0), `p_holm = 0.76879` (`95` rescue / `90` harm)
  - `F4b vs F2 CPoE`: `-0.0068` CI `[-0.0220, +0.0091]` (crosses 0), `p_holm = 0.04923` (note: McNemar tests paired accuracy, NOT Macro-F1!)
- **Dev All (`56 URLs`, `n=308`)**: `F4b vs F1` `+0.0566` CI `[+0.0158, +0.0985]`, `p_holm = 0.33414`; `F4b vs E1` `+0.1179` CI `[+0.0469, +0.2032]`, `p_holm = 0.00108`.
- **Eval 237 (`43 URLs`, `n=237`) — ALL 7 paired bootstrap 95% CIs cross zero**:
  - `F4b vs F1`: `+0.0152` CI `[-0.0007, +0.0406]`, `p_holm = 1.00000` (`7` / `3`)
  - `F4b vs E1`: `+0.0343` CI `[-0.0321, +0.0840]`, `p_holm = 0.59242` (`20` / `10`)
  - `F6 vs E1`: `+0.0441` CI `[-0.0250, +0.1022]`, `p_holm = 0.36567` (`19` / `8`)
  - `Qwen Evid vs Direct`: `+0.0350` CI `[-0.0417, +0.0950]`, `p_holm = 1.00000` (`21` / `18`)
- **Rule**: Never claim Macro-F1 superiority is statistically significant on Eval 237.

### Expert Complementarity (`outputs/phase6_final/expert_complementarity.csv`, `goal2_disagreement_summary.json`)
- **Train Audited OOF (`n=3,448`)**: Unique correct `Only E1 = 203 (5.89%)`, `Only E2 = 139 (4.03%)`, `Only E3 = 207 (6.00%)`; All-3-wrong = `383 (11.11%)` (`CR=219, Amb=57, CNR=107`); Oracle ≥1 right = **`88.89%`** (`Dev 93.51%`, `Disjoint 94.74%`).
- **Disagreement (`E2` & `E3` agree vs `E1`)**: On Dev `308`, **`n = 48`**, `F4b` follows `E2+E3` **`42/48`**, achieving **`77.08%`** accuracy vs `E1`'s **`27.08%`**. On Train OOF, `n = 450`, `F4b` follows `E2+E3` `311/450` (`56.44%` vs `43.33%`).

---

## 3. Exact Code-Verified Architecture, Feature & Formula Contracts

### 3.1 `ensemble_raw` and `X_base` (18 dims)
- **`ensemble_raw`** (`experiments/error_mining/prediction_alignment.py` L244–245) — **NOT** a 9-model average:
  $$P_{\text{ens}} = 0.35\,P_{\text{l3b\_lr9to3}} + 0.40\,P_{\text{deberta\_ce9to3\_pair}} + 0.25\,P_{\text{roberta\_ce9to3\_pair}}$$
- **`BASE9_MODELS`** (`experiments/error_mining/common_em.py` L33–43): `l2_lgbm`, `l3a_lr3`, `l3b_lr9to3`, `roberta_ce3`, `roberta_ce9to3`, `roberta_ce9to3_pair`, `roberta_ev_ce9to3_pair`, `deberta_ce3`, `deberta_ce9to3_pair`. All 9 models are required mainly for `b9_vote_entropy` and `b9_disagreement_rate` (`experiments/error_mining/build_error_matrix.py` L151–203); `roberta_ev_ce9to3_pair` also consumes BGE (`BAAI/bge-base-en-v1.5`) `evidence_answer`.
- **`BASE_FEATURE_NAMES` (18d)** (`experiments/phase6_unified/sibling_features.py` L19–26): `p_{cr,amb,cnr}__ensemble_raw`, `p_{cr,amb,cnr}__l3b_lr9to3`, `p_{cr,amb,cnr}__deberta_ce9to3_pair`, `p_{cr,amb,cnr}__roberta_ce3`, `entropy` (of `ensemble_raw`), `b9_vote_entropy`, `b9_disagreement_rate`, `turn_best_sent_collision`, `neg_sem_exclusive_gap` (BGE), `is_strict_multi`.

### 3.2 Exact Feature Blocks & Model Formulas
- **Qwen clean evidence (`7d`)**: `SUFF_FEATURE_NAMES (4)` (`suff__Sufficient|Partial|Missing|Refused`) + `NON_SUFF_FEATURE_NAMES (3)` (`quote_grounded`, `log1p_quote_words`, `missing_info_empty`). Constant `projection_match` is **dropped**.
- **Sibling relative (`7d`)**: `sib_suff_rank_norm`, `sib_suff_gap_to_max`, `sib_suff_std_in_turn`, `sib_quote_max_jaccard`, `sib_quote_exclusivity`, `sib_quote_exact_collision`, `sib_ml_cr_gap_to_max` (the 7th col uses `E1 P(CR)` for `E3u`/`M9`/`M10`, and `ensemble_raw P(CR)` for `S2`/`M6`).
- **Llama 16 R/C/N (`16d`)**: `R1..R6, C1..C6, N1..N4` from `20261219_p5_concepts_llama31_8b` (zero-shot shared-prefix KV cache + batched suffix; 0 decode tokens).
- **`Arch C` (`25d`)**: `X_base (18) + Qwen_evid (7)`.
- **`M6` (`48d`)**: `X_base (18) + Qwen_evid (7) + Sib_ensemble_raw (7) + Llama_RCN (16)`.
- **`M9` (`36d`)**: `sg43 (3) + d0 (3) + Llama_RCN (16) + Qwen_evid (7) + Sib_E1 (7)`. Full-train `C = 0.03`.
- **`M10` (`57d`)**: **`M9 (36) + sg42 (3) + X_base (18)`** — differs from `M9` by **BOTH `SG42` AND `X_base`** (21 dims total).
- **`F4b` (`9d` → 3 classes)**: `[E1_CR, E1_Amb, E1_CNR, E2u_CR, E2u_Amb, E2u_CNR, E3u_CR, E3u_Amb, E3u_CNR]` → `StandardScaler + L2 LogisticRegression`, `LR_C_GRID = (0.03, 0.1, 0.3, 1.0)`.
  - **Canonical locked `C` selection (`metrics_p6.py` `nested_url_cv_fit_predict`)**: selects `C` by **OOF Macro-F1** → locked full-train `F4b` **`C = 0.3`** (`E2u C=0.3`, `E3u C=1.0`; `Out:CNR` coef `E1_CNR=+0.42, E3_CR=-0.21`; `Out:CR` coef `E3_CR=+0.32, E3_CNR=-0.33`).
  - **Diagnostic `C` selection (`analysis_goal2.py` `_fit_best_lr_pipe`)**: selects `C` by **OOF NLL** for `f4b_lr_coefficients.json` & `fixed_swap_*` → `C = 0.03` (`Out:CNR` `E1_CNR=+0.40, E3_CR=-0.19`; `Out:CR` `E3_CR=+0.30`).
- **`F1` vs `F2`**: `F1` = `(E1 + E2u + E3u) / 3` (identical unbalanced experts to `F4b`, fair stacking control). `F2` = `softmax(log E1 + log E2_bal(C=0.1) + log E3_bal(C=0.1))` (uses `class_weight="balanced", C=0.1`, so differences vs `F4b` are NOT purely fusion law).
- **`F6`**: $P_{F6}(x) = g(u) P_{M9}(x) + (1 - g(u)) P_{E1}(x)$, `u = [ent_e1, jsd_sg43_d0, log1p_turn_size, log1p_answer_words, is_strict_multi]`, `reg = 0.5`, `gate_theta = [-0.0049, -0.0041, +0.0025, +0.0010, +0.0021, +2.0232]`, `sigmoid(b) = 0.883208`. Across all 237 blind Eval rows, `g(u) ∈ [0.8808, 0.8841]` (mean `0.8829`, std `0.00067`), i.e., $P_{F6} \approx 0.883 P_{M9} + 0.117 P_{E1}$.

### 3.3 Why `Arch C`, `M6`, and `M10` Are `unavailable` on Eval 237
- `experiments/subq_alignment/track3_neural_pairwise.py` saved only Train/Dev probability arrays (`neural_*.npz`), with **no `torch.save` / `save_pretrained` checkpoints on disk** (`project_saved_neural_checkpoints = []`).
- `bge_eval_cache_exists = false` and `l3b_eval_cache_exists = false`.
- **Theoretical retraining cost (corrected)**: In `track3_neural_pairwise.py` L343–388, Dev inference used a **single Full-Train fit per arm (`seed=42`)**, NOT a 5-fold ensemble. Therefore, reconstructing Eval neural predictions while reusing existing OOF `.npz` would theoretically require **6 Full-Train neural runs** (+ traditional ML `L2`/`L3a`/`L3b` + `BAAI/bge-base-en-v1.5` Eval features), NOT `6 × 5-fold + full = 36` neural runs.
- **Still NOT executed**: Research Scope Freeze + reproducibility fidelity (freshly retrained weights would not match original Dev Full-Train weights). Per pre-registered rules, zero/constant substitution is strictly forbidden.

---

## 4. Drop-In Integration Recipes for `experiments-cpoe`

### 4.1 Critical UID Join Contract (Trap Alert!)
| Portable File (Git-tracked) | Rows | UID Format | Join Key to `origin/experiments-cpoe` |
|---|---:|---|---|
| `outputs/phase6_final/portable/oof_probs_locked.csv` | 3,448 | `train_0000..train_3447` | Direct 1:1 match (`uid`) |
| `outputs/phase6_final/portable/dev_probs_locked.csv` | 308 | **`dev_0000..dev_0307`** | **MAP `dev_` → `test_`** (`cpoe` uses `test_0000..test_0307`, same row order!) |
| `outputs/phase6_final/portable/frozen_eval_predictions.csv` | 237 | `eval_0000..eval_0236` | Direct 1:1 match (`uid`) |
| `outputs/phase6_final/portable/frozen_eval_probs.csv` | 237 | `eval_0000..eval_0236` | Direct 1:1 match (`uid`) |
| `outputs/phase6_final/portable/eval_features_numeric_only.csv` | 237 | `eval_0000..eval_0236` | Direct 1:1 match (`uid`) |

### 4.2 Minimal Python Recipe: Load Locked Predictions & Compute Teammate `U4` (`κ / 0.636`)
```python
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# Dev join with experiments-cpoe (CRITICAL: dev_ -> test_)
dev_cthou = pd.read_csv("outputs/phase6_final/portable/dev_probs_locked.csv")
dev_cthou["cpoe_uid"] = dev_cthou["uid"].str.replace("dev_", "test_", n=1, regex=False)

# Eval 237 locked predictions (direct uid match; requires public task1_eval_labels.txt locally)
ev_pred = pd.read_csv("outputs/phase6_final/portable/frozen_eval_predictions.csv")
ev_gold = [ln.strip() for ln in open("outputs/phase6_final/local_cache/task1_eval_labels.txt") if ln.strip()]
for col in ["M3a_sg43_d0_avg_raw", "our_qwen_exp3_evidence", "F1_avg_3exp_E1_E2_E3", "F4b_lr_stack_expert_probs", "F6_conditional_gating"]:
    kap = cohen_kappa_score(ev_gold, ev_pred[col])
    print(f"{col:28s} | kappa={kap:.4f} | kappa/0.636={kap/0.636:.4f}")
```

### 4.3 Eval 237 Text-Drift Normalization & Turn Grouping Contract
- Raw `data/eval.csv` has **`211/237` `interview_question` leading `\n`**, **`231/237` `interview_answer` leading `\n`**, **`237/237` `SPEAKER_PREFIX_RE` matches** (incl. `THE PRESIDENT.`, `PRESIDENT:`, accented names), and `question_order ∈ [0, 2]` (Train is `[1, 73]`).
- Exact cleaning (`experiments/phase6_final/common_final.py` L284–338): replace `\r\n → " "`, strip `SPEAKER_PREFIX_RE` once from `interview_answer`, `.strip()` outer whitespace (keep `Q.` in `interview_question`).
- Group turns by `(url_key, interview_answer_clean)` → **`191 turns / 43 URLs / 237 rows`** (`0 strict_mixed`, `43 strict_same`, `148 single`). **NEVER** group Eval by `question_order`.

### 4.4 Asset Availability & Reproduction Levels
- **Level 1 — GitHub-only (Zero GPU / Zero raw data / Zero Eval gold)**:
  - `outputs/phase6_final/portable/*` (`oof_probs_locked.csv`, `dev_probs_locked.csv`, `eval_features_numeric_only.csv`, `frozen_eval_predictions.csv`, `frozen_eval_probs.csv`, `f4b_model_params.json`, `f6_model_params.json`) + all 12 CSVs & JSON manifests in `outputs/phase6_final/`.
  - Commands:
    - `python experiments/phase6_final/cli.py --mode cached`
    - `python experiments/phase6_final/cli.py --mode verify`
    - `python experiments/phase6_final/cli.py --mode reproduce-f4b` (exact CPU reproduction of `F4b` & `F1` Eval 237)
    - `python experiments/phase6_final/cli.py --mode figures`
- **Level 2 — Local gitignored caches (CPU rebuild)**: See SHA256 inventory in `outputs/phase6_final/reproducibility_manifest.json` (`data/eval.csv`, `task1_eval_labels.txt`, `exp3_evidence_{train,dev,eval}_qwen3.5-9b.jsonl`, `exp1_direct_{dev,eval}_qwen3.5-9b.jsonl`, mirrored `cpoe_eval/*.parquet`).
- **Level 3 — Single-GPU Qwen3.5-9B Eval rerun** (`rev c202236235762e1c871ad0ccb60c8ee5ba337b9a`, `think=False`, `temp=0.0`, `top_p=1.0`, `seed=42`): `exp3_evidence` (`191 turns`, `163,204` prompt + `38,003` completion, `1,113.41s` sum latency, ~3.5 min wall @ 6 workers; `turn_15` retried blind once at `max_tokens=2048, temp=0.1, seed=43`); `exp1_direct` (`237 rows`, `135,534` prompt + `7,179` completion, `305.22s` sum latency, `108.5s` wall @ 6 workers).

---

## 5. Non-Obvious Gotchas & Epistemic Boundaries

1. **Four-tier leakage honesty**: `F4b`/`F6`/`M10` fixed Level-2 OOF leakage (Fold-1 canary `0.3133/0.3396 → 0.0`), but remain **Tier 3 (`nested_meta_conditional_on_val_selected_upstream_sel`)**: upstream `SG43`/`D0` `sel` checkpoints used validation-fold epoch selection (`SG43 sel vs ep4-8 = +0.0316`, `D0 = +0.0195`). Only `Majority`, `TF-IDF+LR`, `E2u`, and `M_llm_only_pure_no_enc_sib` (`OOF 0.6667 / Dev 0.7128 / Disj 0.7455 / ECE 0.0088`) are Tier 1 full end-to-end isolated.
2. **`E1 → E3` coupling is disclosed AND harmless**: `E3u` col 14 (`sib_ml_cr_gap_to_max`) uses `E1 P(CR)`. Removing it (`E1+E2+E3_no_enc_sib_diag`) preserves performance (`OOF 0.6949 / Dev 0.7832 / Disj 0.8126`).
3. **`expert_ablation.csv` vs `unified_scoreboard.csv` single-expert scores**: `expert_ablation.csv` single-expert rows (`E1=0.6680, E2=0.5832, E3=0.5456`) apply the uniform meta-LR wrapper; raw scores in `unified_scoreboard.csv` are `E1=0.6817, E2u=0.5870, E3u=0.5492`.
4. **Dev → Eval shift & sampling-variance nuance**: Eval cleaned answer median is **`57` words** (`59` raw; P90 `358`/`360`) vs Train `207` and Dev `291.5`. In `generalization_analysis.csv`, `sim_dev_sized_56_urls` draws `median 665 rows` (Train averages `12.0` rows/URL vs Dev `5.5` rows/URL), so true 308-row Dev variance is at least as wide as `±0.0242`. `Dev 308` and `Disjoint 190` are **non-independent**.
5. **`sel` vs `avg4-8`**: Never mix `sel` and `avg4-8` encoder probabilities in the same run (`data_loader.py` guards this explicitly).
6. **Prior Eval exposure**: Teammates previously evaluated baselines on Eval 237; our Eval 237 run is a locked evaluation of newly integrated systems on public labels, NOT an untouched competition blind test.

---

## 6. Fast File Map & Reading Order

- **For AI Agents (minimal tokens)**: `AGENT_HANDOFF.md` → `outputs/phase6_final/agent_transfer_manifest.json` → `outputs/phase6_final/unified_scoreboard.csv` → `outputs/phase6_final/statistical_tests.csv` → `outputs/phase6_final/portable/*`.
- **For Human Teammates / Report & Slide Writers**:
  1. [`reports/CLARITY_FINAL_HANDOFF.md`](reports/CLARITY_FINAL_HANDOFF.md) (2–3 page onboarding)
  2. [`reports/CLARITY_FINAL_RESEARCH_REPORT.md`](reports/CLARITY_FINAL_RESEARCH_REPORT.md) (15-section narrative)
  3. [`reports/CLARITY_MODEL_CARDS.md`](reports/CLARITY_MODEL_CARDS.md) (5 primary model cards)
  4. [`reports/CLARITY_PRESENTATION_KIT.md`](reports/CLARITY_PRESENTATION_KIT.md) (8 slides + 30s/1m pitch + 8 Q&A)
  5. [`reports/CLARITY_FINAL_AUDIT.md`](reports/CLARITY_FINAL_AUDIT.md) & [`reports/FINAL_EVALUATION_PROTOCOL.md`](reports/FINAL_EVALUATION_PROTOCOL.md)
  6. Best 3 figures for slides: `fig01_research_progression.png`, `fig03_arch_c_vs_f4b_architecture.png`, `fig06_generalization_oof_dev_eval.png` (all 8 in `outputs/phase6_final/figures/`).
  7. Representative errors/rescues: [`outputs/phase6_final/error_casebook.csv`](outputs/phase6_final/error_casebook.csv) (9 cases: `C01..C09`).
