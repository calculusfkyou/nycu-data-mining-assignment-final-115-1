# D08 Evidence Pack: can the teammates' EDA and experiment branches improve our current method?

This file only presents evidence; it does not draw conclusions. Written 2026-12-20.

## 1. Constraints
- Deadlines: experiments by 12-24 (4 days left); report 12-28; presentation 12-29. GPU: at most 1 RTX A6000 per experiment. No paid APIs.
- Primary test set is the competition **Eval** (237 rows, Task 1). It has been **evaluated once** under a pre-registered protocol (`docs/plans/P6_report.md` §1.6). Any new system scored on Eval now is a second look made after the first results were known. Dev (308 rows, reference) has also been evaluated once per system and shares 39 URLs with train.
- The user requires a genuinely new method, not just "swap in a stronger model / stack more features". Model selection must be done on train OOF (URL 5-fold, fold-file sha256 8fe78e50…).
- Existing assets:
  - OOF, Dev, and Eval probabilities for SG42, SG43, and D0, saved per epoch.
  - Llama-3.1-8B scores for 16 concepts on all three splits. The inference prompts are in `configs/p5_concepts.yaml`; scoring takes about 0.63 s per row, so all of train takes about 36 min.
  - 42 regex features (`src/pcq/regex_feats.py`).
  - The teammates' pipelines (CPU-only) are in `repo/src/now_dong/`. Their neural/BGE experiments run on roberta-base and deberta-v3-base.

## 2. Our current results (Task 1 macro-F1; `docs/plans/P6_report.md` §4)

| System | OOF | Dev | Eval |
|---|---|---|---|
| TF-IDF + LR | .501 | .437 | .527 |
| 16 concepts + LR (Set C) | .588 | .636 | .654 |
| SG43 (mean probability over epochs 4–8) | .655 | .687 | .795 |
| SG42 (val-selected epoch) | .663 | .696 | .758 |
| D0 (DeBERTa, val-selected epoch) | .673 | .677 | .717 |
| CPoE(SG43) = argmax(log p_enc + log p_LR(16 concepts, balanced)) | .673 | .692 | .772 |
| CPoE(SG42) / CPoE(D0) | .677 / .677 | .700 / .690 | .785 / .759 |

- CPoE(SG43) vs SG43:
  - OOF: +.018, 95% CI [+.002, +.035].
  - Dev: +.004, 95% CI [−.053, +.059].
  - Eval: −.023, 95% CI [−.068, +.014].
- On Eval, CPoE changes 18 predictions:
  - Amb→CR: 11 (4 corrected, 7 made wrong).
  - CR→Amb: 5 (1 corrected, 3 made wrong).
- Per-class F1 on Eval, encoder → CPoE:
  - CR: .763 → .760
  - Amb: .784 → .751
  - CNR: .838 → .805
- Most of the top Eval errors already have encoder p_gold ≤ .02 (the encoder is confident and wrong).

### Class and turn structure (computed by the main agent)

| Split | Rows | CR / Amb / CNR | Rows from single-row turns | Rows from multi-subquestion turns |
|---|---|---|---|---|
| train | 3448 | .305 / .592 / .103 | 1122 | 2284 (plus 42 repeated-question rows) |
| dev | 308 | .256 / .669 / .075 | 105 | 203 |
| eval | 237 | .359 / .494 / .148 | 148 | 89 |

### Turn-level diagnostics (computed by the main agent with the teammates' `evaluate_turn_diagnostics`, `repo/src/now_dong/common.py:194`)
- **strict_mixed**: multi-subquestion turns, with no repeated subquestion, whose gold labels are not all the same.
  - Train: 416 turns. Dev: 37 turns.
  - "exact" = every row in the turn is predicted correctly.
  - "constant" = the predictions within the turn are all the same label, so the turn cannot be fully correct.
- **strict_same**: turns whose gold labels are all the same.
  - "false_div" = predictions within the turn disagree.
  - Train: 480 turns. Dev: 49 turns.

| Model | OOF mixed exact | OOF mixed constant | OOF same false_div | Dev mixed exact | Dev mixed constant | Dev same false_div |
|---|---|---|---|---|---|---|
| SG43 | 105/416 | 235 | 111/480 | 9/37 | 24 | 11/49 |
| SG42 | 104/416 | 228 | 116/480 | 10/37 | 20 | 12/49 |
| D0 | 126/416 | 205 | 112/480 | 11/37 | 18 | 13/49 |
| CPoE(SG43) | 112/416 | 221 | 107/480 | 12/37 | 22 | 11/49 |
| 16 concepts only | 86/416 | 245 | 145/480 | 10/37 | 21 | 12/49 |
| Teammate L3b (TF-IDF + features) | 51/416 | 263 | 126/480 | – | – | – |

## 3. Teammate work (already reviewed by the Researcher; the L3b numbers were recomputed and match)
- Both branches use the same fold file (sha256 identical), the same row order, the same Dev set, and the same macro-F1 definition. **Neither has an Eval score.** Neural models were run with one seed only.

### EDA branch: model ladder (`repo/outputs/now_dong/experiment_ladder.csv`)

| Model | OOF | Dev |
|---|---|---|
| TF-IDF + 5 basic features | .509 | .526 |
| L2: handcrafted features + LGBM | .536 | .496 |
| L3b: multi-view TF-IDF + features, 9→3 classes (main agent recomputed: .5509 / .5225) | .551 | .523 |
| L4: nested sibling blend + class multiplier | .553 | .533 |

### Experiment branch `experiments-cthou`
- Sources: `reports/CLARITY_SubQ_Alignment_Report.md`, `CLARITY_Turn_Review.md`.

| Model | OOF | Dev |
|---|---|---|
| roberta-base ce3 | .589 | .572 |
| Ensemble_Raw | .603 | .590 |
| StructRouted_3Route_NLL_Nested: route by turn structure (TrueSingleQ / RepeatSubQ / StrictMultiQ) | .624 | .582 |
| Global_All7 + ClassMult_Nested | .623 | .591 |
| Global_All7 + SoftShrink + ClassMult | .618 | .594 |

- Global_All7 vs Ensemble_Raw: +.018 [.004, .031].
- ce9to3 vs ce3: 22 more strict_mixed turns fully correct (Holm p = .017), but macro-F1 is unchanged (.587 vs .589).
- 2-subquestion pairwise ranking (209 turns), "which subquestion is answered more clearly": pair accuracy .579 → .713, +13.4 pp [6.0, 21.0]. Dev: 15/19.
- Pure-text ranker: 69.9%. With the answer swapped for an unrelated one: 56.3%.
- Divergence gate ("are the labels in this turn not all the same"): AUC about .65 (OOF and Dev).
- Adding divergence and ranking on top of L3b: OOF +.006 [−.0005, +.0125].
- BGE semantic evidence (subquestion-to-answer-sentence similarity):
  - Raises the gate's Dev AUC from .58 to .66.
  - Truncating the answer to evidence sentences before training makes it worse.
- **Leakage flag**: Ensemble + SemNeuralGate + FullRanker (.6047) uses a non-nested second layer. Do not cite it.

### 15 EDA hypotheses (`repo/outputs/now_dong/hypothesis_scoreboard.csv`; effect sizes as the teammates report them)

| Signal | Effect | Already covered on our side? |
|---|---|---|
| Answer opens with Yes/No (H5) | CR rate 55.1% vs base 25.8%, p = 1e-42; also holds on Dev | Yes: regex `polar_open`, R1, R6 |
| "I don't / don't_know" | CNR ×3.27 | Yes: N2, IGNOR |
| Question mark in the answer (H1) | train CNR ↑, **reversed on Dev** | Yes: `qmark`, N3 |
| filibuster ratio = answer length / full interview_question length (H14) | H = 148.5, p = 6e-33; LGBM importance rank 2 | Partly: we have answer length and subquestion length, but not the full question length |
| Two or more `--` dashes (H2) | Amb 63.6% vs 59.2%, p = 1e-9 | No |
| gzip compression ratio, min sentence NCD (H10) | H = 202.7 | No |
| Pronoun rates they / I / you (H7) | they H = 102.6 | Partly (`we_i` only) |
| Comma density | importance rank 9 | No |
| Sibling-subquestion competition within a turn (H12) | Post-hoc slice (needs labels to identify mixed turns), 51.5% vs 32.3% | No: all our features are single-subquestion. R5 asks whether the answer addresses other parts of the question, but there is no cross-subquestion comparison |
| President / annotator (H13) | Correlated with labels, p ≈ 1e-10 | For diagnosis only; must not be used for modeling |
| [Laughter] etc. (H3), "thank you / next" in the closing (H8) | BUSTED | – |

### Format drift
- Eval questions never begin with whitespace (train: 21.4%).
- Eval answers all carry a speaker prefix, and 97.9% contain line breaks. Our programs strip the prefix and `\r\n` but not a bare `\n`. The impact has not been measured.

## 4. Unchecked items
- The teammates' L2, L4, and neural numbers have not been recomputed (no LightGBM, no per-row predictions).
- The `\n` cleanup impact on Eval has not been measured.
- No system has been evaluated on Eval with turn-level diagnostics.
