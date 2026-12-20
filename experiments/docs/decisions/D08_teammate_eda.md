# D08: Can the teammates' EDA and experiments improve our method?

## Background and evidence
- Evidence: [D08_evidence.md](D08_evidence.md).
- Researcher survey:
  - Both teammate branches use the same fold file, Dev split, and macro-F1 as we do.
  - L3b recomputed: OOF .5509, Dev .5225, matching their reported numbers.
  - The teammates' best leak-free result is OOF .624 / Dev .594, still below CPoE (.673 / .692).
  - The .6047 result has a non-nested leak and must not be cited.

## A's proposals (round 1)
- A does not propose a new modeling method.
- A ran CPU feasibility checks on train OOF only. Scripts: `<scratchpad>/d08_A/f1–f5.py`.

| Check | Result vs CPoE(SG43) .6732 |
|---|---|
| f1: turn-contrast expert | .6711 [−.009, +.005] |
| f3: turn joint decoding, λ chosen by nested CV | Δ .0000 (D0 −.006, significant) |
| f4a: style features as a third expert | −.012, significantly worse |
| f4b: EM prior correction, simulated | mean +.004, worse 40% of the time |
| f5: evasion head 9→3 PoE | ≈ 0 / negative |

- P-A: write these up as pre-tested negative results.
- P-B: check the effect of the `\n` drift in Eval.

## B's critique (round 1)
- Teammate features stacked on SG43 OOF give no gain:
  - All 5 groups: ΔF1 −.002 [−.013, +.008].
  - All 106 dimensions: LL +.047, worse.
  - Without the encoder, the effects are mostly absorbed by answer length.
- strict_mixed oracle upper bound is +.138, but it needs labels to identify those rows.
  - Eval has only about 43 such rows.
  - In the teammates' own leak-free ablation, Gate+Ranker gets .5970, below Ensemble_Raw .6026.
- The gain from StructRouted comes from adding stronger models; mixed_exact actually drops by 26.
- Eval CI half-width is about ±.04, so a ±.01 gain cannot be detected. Scoring any new system on Eval would be a second look.

## Key points from the cross-examination (round 2; main agent reran `f2b.py` and `pair.py` and got matching results)
- On the same 209 within-turn CR+Amb pairs, ranking by SG43 probability gives .770 and by CPoE .794, both above the teammates' ranker at .713.
- But **pairs drawn across turns at random score .781 (CPoE .798)**, about the same as within-turn pairs. So the encoder discriminates row by row; there is no evidence it uses relative information between sibling sub-questions. The report must not say "the encoder already contains sibling information".
  - Correct wording: comparing within a turn adds no information beyond the per-row scores.
- Ranking accuracy is 77%, but both rows are correct in only 35%. Turn-level errors are mostly a threshold/calibration problem. "Force divergence" (negative λ) was covered by f3 and gave 0.
- The searched configurations are not too narrow: f1/f4/B together covered C=0.1/1, None/balanced, HGB, and stacking on the CPoE input.
  - Not tested: BGE semantic-evidence features, and the teammates' pair loss on a strong encoder.
- P-B: A agrees to drop the Eval run. B: if it is done at all, do the Dev injection control first.
  - Existing checkpoints only hold the val-selected epoch, so the main system (epoch 4–8 average) cannot be rerun.

## Ruling
| Proposal | Ruling | Reason |
|---|---|---|
| New modeling methods (turn contrast / joint decoding / style experts / prior correction / evasion consistency / ranker) | **Rejected** | CI includes 0 or is negative on OOF. Eval's share of multi-sub-question rows (38%) dilutes any effect further and its CI is too wide. This also violates "do not stack features on a strong baseline as the method". |
| P-A: write negative results into the report | **Adopt with changes** | Use B's wording correction (random-pair baseline .781). Do not expand the grid. Do the formal B=1000 rerun in the report plan. |
| P-B: Eval `\n` flip check | **Changed to Dev injection control (optional)** | Does not touch Eval. Note that it measures the val-selected checkpoint, not the epoch-average main system. Even if skipped, it still goes into limitations. |
| BGE semantic features on the encoder | **Not tested; user decides** | About 1 hour on CPU. Expected gain < .01, and Eval cannot verify it. |
| Eval scoring of any new system | **Rejected** | It would be a second look at Eval. |

**Outcome: no new method, which triggers user step 3 (integrate into the report).**

## Hypotheses to verify / minimal experiments (only if the user wants them)
1. Dev `\n` injection: GPU about 10 minutes; report only the flip rate and KL.
2. BGE evidence features stacked on SG43 OOF: CPU about 1 hour.

## Items for the user to decide
- Whether to run the two optional checks above (default: no).
- Report integration plan (step 3). Proposal:
  - EDA section: our H1/H2 plus the teammates' 15 hypotheses, renumbered and with authorship noted.
  - Baseline ladder: add L0–L4 and the teammates' neural models (same folds, so the numbers are comparable).
  - Analysis section: the "turn structure and EDA signals pre-tested on the strong encoder" negative-results table, plus the turn-level diagnostics table (mixed exact / false_div).
  - Limitations: Eval `\n` format drift; turn-level errors; Dev's 39 overlapping URLs.
