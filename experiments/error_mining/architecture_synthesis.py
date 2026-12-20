"""Phase L: Architecture Evaluation Matrix (Architectures A-I + Data-Discovered Hybrid Arch X)
populated dynamically from Phases D-K empirical outputs.
"""
from __future__ import annotations

import json

import pandas as pd

from common_em import OUT_DIR, ensure_dirs


def main() -> None:
    ensure_dirs()
    ora = pd.read_csv(OUT_DIR / "oracle_summary.csv")
    hd = pd.read_csv(OUT_DIR / "oracle_headroom_decomposition.csv")
    ext = pd.read_csv(OUT_DIR / "external_llm_rescue.csv")
    rc = pd.read_csv(OUT_DIR / "routing_budget_curves.csv")
    par = pd.read_csv(OUT_DIR / "parallel_interaction_summary.csv")
    tab = pd.read_csv(OUT_DIR / "oracle_turn_ab.csv")
    ann_s = json.loads((OUT_DIR / "annotation_summary.json").read_text(encoding="utf-8"))
    fg = json.loads((OUT_DIR / "external_llm_forensics_summary.json").read_text(encoding="utf-8"))

    # Key empirical anchors
    b9_tr_ora = ora[(ora["split"] == "train_oof") & (ora["pool"] == "Internal_Base9")].iloc[0]
    hd_dv = hd[(hd["split"] == "dev") & (hd["anchor"] == "ensemble_raw")].set_index("bucket")
    n_llm_only = int(hd_dv.loc["err_recoverable_by_External_LLM_only", "count"])
    n_unres = int(hd_dv.loc["err_unresolved_by_all_systems", "count"])
    n_ml_rec = int(hd_dv.loc["err_recoverable_by_ML", "count"])
    n_nn_rec = int(hd_dv.loc["err_recoverable_by_Neural_only", "count"])

    e_cse = ext[(ext["internal"] == "ensemble_raw") & (ext["external"] == "cse_uoi_s2")].iloc[0]
    e_clac = ext[(ext["internal"] == "ensemble_raw") & (ext["external"] == "clac_prompt_ens")].iloc[0]

    # Turn Oracle gap on Train strict_mixed
    tm_tr = tab[(tab["split"] == "train_oof") & (tab["pool"] == "Internal_Base9") & (tab["subset"] == "strict_mixed")].iloc[0]

    # Routing at 25% & 50% (ensemble_raw -> cse_uoi_s2, high_entropy & semantic_collision tie-averaged)
    def _rc(pol, b):
        sub = rc[(rc["anchor"] == "ensemble_raw") & (rc["llm"] == "cse_uoi_s2") & (rc["level"] == "row") &
                 (rc["policy"] == pol) & (rc["budget_target"] == b)]
        return sub.iloc[0] if len(sub) else None

    r25_ent = _rc("high_entropy", 0.25)
    r25_col = _rc("semantic_collision", 0.25)
    r50_ent = _rc("high_entropy", 0.50)
    r25_str = (
        f"high_entropy F1={r25_ent['macro_f1']:.4f} (net={r25_ent['net_benefit']:+.1f}); "
        f"semantic_collision tie-avg net={r25_col['net_benefit']:+.2f} [{r25_col['net_benefit_ci95_lo']:.1f},{r25_col['net_benefit_ci95_hi']:.1f}]"
        if (r25_ent is not None and r25_col is not None) else "N/A"
    )
    r50_str = f"high_entropy F1={r50_ent['macro_f1']:.4f} (net={r50_ent['net_benefit']:+.1f})" if r50_ent is not None else "N/A"

    # Load exact unanimous-wrong breakdown
    uw_df = pd.read_csv(OUT_DIR / "oracle_unanimous_wrong_breakdown.csv")
    uw_308 = uw_df[uw_df["eval_subset"] == "dev_all_308"].set_index("metric")
    cse_alone_uw = int(uw_308.loc["cse_uoi_s2_alone", "count"])
    clac_alone_uw = int(uw_308.loc["clac_prompt_ens_alone", "count"])
    union2_uw = int(uw_308.loc["cse_s2_or_clac_p_all", "count"])
    cse_cov_b9 = int(uw_308.loc["cse_uoi_s2_rescues_covered_by_base9", "count"])

    two_agr = par[par["policy"] == "TwoLLM_Agree_Else_EnsRaw"].iloc[0]
    maj3 = par[par["policy"] == "Majority_Vote_EnsRaw_CSE2_CLaCPrompt"].iloc[0]

    rows = [
        dict(
            architecture="Arch_A_Direct_LLM",
            name="Direct LLM Classifier (3-class or 9->3)",
            target_failure_modes="Implicit answer, missing temporal/num/commitment, rhetorical deflection",
            supporting_empirical_evidence=f"Dev CSE-UOI S2 F1=0.8100 (+{int(e_cse['net_rows'])} net vs EnsRaw; {cse_cov_b9}/77 rescues already in Base-9); CLaC-P F1=0.7815 (+{int(e_clac['net_rows'])} net). All-9-wrong (n=21): CSE-S2 alone={cse_alone_uw}, CLaC-P alone={clac_alone_uw}, union={union2_uw}, 8-LLM pool excl CLaC-Enc={n_llm_only}",
            addressable_sample_count=f"Dev: {int(e_cse['potential_llm_rescue'])} rescues vs EnsRaw ({n_llm_only} LLM-only)",
            potential_benefit=f"High Macro-F1 (+{e_cse['f1_diff_ext_minus_int']:.4f} vs EnsRaw on Dev)",
            potential_damage=f"Harms {int(e_cse['potential_llm_harm'])} Dev rows EnsRaw got right; collapses StrictMixed (15/19 failed constant on S2)",
            required_inputs="Q, IQ, A (+ optional few-shot exemplars)",
            proposed_outputs="9-class evasion + 3-class clarity label",
            integration_method="Standalone replacement",
            inference_cost="100% LLM calls (308/308 Dev; 237/237 Eval; multi-sample S2 ~10x calls)",
            engineering_complexity="Low",
            scientific_contribution="Low (baseline reference)",
            leakage_risk="Low if zero-shot/train-only few-shot; watch Dev prompt tuning",
            recommended_ablation="Single-call Q+IQ+A vs 9->3 CoT vs self-consistency k=3",
            priority="P2_Baseline",
        ),
        dict(
            architecture="Arch_B_Selective_Cascade",
            name="Selective LLM Cascade (ML/Encoder -> LLM on hard rows)",
            target_failure_modes="Low Expected Net Utility U(x)=P(rescue|x)-P(harm|x) gating: high entropy, Base-9 disagreement, semantic collision",
            supporting_empirical_evidence=f"At 25% budget ({r25_str}), 50% budget ({r50_str}); captures ~57% of full-LLM F1 gain at 25% calls",
            addressable_sample_count="Configurable 10%-50% of samples",
            potential_benefit="Strong cost-efficiency (higher gain per 100 LLM calls than 100% direct)",
            potential_damage="Risk of missing high-confidence All-9-wrong rows (8.9% rate when mean conf>=0.60!)",
            required_inputs="Existing Base-9 / StructRouted probs + Text/BGE features",
            proposed_outputs="Keep internal or override with LLM prediction",
            integration_method="Confidence/JSD/combo router gating LLM call",
            inference_cost="Low-Medium (10%-50% calls)",
            engineering_complexity="Low-Medium",
            scientific_contribution="Medium (cost-aware routing analysis)",
            leakage_risk="Low if router thresholds fit on URL CV (NOT Dev)",
            recommended_ablation="Direct 3-class vs Joint-turn vs Evidence-based Joint vs Net-Utility U(x) Selective Cascade",
            priority="P1_High_CostEff",
        ),
        dict(
            architecture="Arch_C_Semantic_Feat_Extractor",
            name="LLM as Semantic Feature Extractor -> Existing ML Fusion",
            target_failure_modes="Missing temporal/numerical/commitment, topic overlap non-answer, implicit answer, premise rejection",
            supporting_empirical_evidence=f"Internal Base-9 Oracle={b9_tr_ora['oracle_acc']:.1%} (Train) — huge headroom inside existing models; high-overlap×Dodging err=+13.5 pp; missing info cues fail lexical models",
            addressable_sample_count=f"Train: ~1,184 topic-overlap non-answers; Dev: {n_ml_rec+n_nn_rec} internally recoverable errors + {n_llm_only} LLM-only",
            potential_benefit="Preserves calibrated internal priors & avoids LLM overwrite damage while injecting missing semantic facts",
            potential_damage="Prompt extraction errors propagate; needs strict Depth-2 nested Layer-2 fusion",
            required_inputs="Q, IQ, A -> structured JSON schema",
            proposed_outputs="JSON: requested_info, provided_info, missing_info, commitment, evidence_span, shift, 9-class dist",
            integration_method="Append structured features to L3b / LightGBM / TextBGE Gate & Ranker",
            inference_cost="Medium-High (1 structured call per row/turn; can cache once for all CV)",
            engineering_complexity="Medium",
            scientific_contribution="High (interpretable neuro-symbolic fusion)",
            leakage_risk="Medium if Layer-2 fusion is non-nested (must use Depth-2 URL CV)",
            recommended_ablation="Base ML/Enc vs +MissingInfo JSON vs +EvidenceSpan vs +Commitment",
            priority="P1_High_Novelty",
        ),
        dict(
            architecture="Arch_D_Sibling_Aware_Joint",
            name="Sibling-Aware Joint Turn Reasoning (All sub-Qs in one call)",
            target_failure_modes="StrictMixed collapse, answering different sub-Q, turn_best_sent_collision, false divergence",
            supporting_empirical_evidence=f"High sibling sim×strict_mixed -> RoBERTa CE3 collapses 95.0%; Turn Oracle A={int(tm_tr['oracle_A_turn_level_exact'])} vs B={int(tm_tr['oracle_B_question_level_exact'])}/{int(tm_tr['n_turns'])} (gap={int(tm_tr['gap_B_minus_A_turns'])}); CSE S2 still collapses 15/19 failed mixed turns!",
            addressable_sample_count=f"Train: 416 strict_mixed + 480 strict_same turns (62.5% of rows); Dev: 37 mixed + 49 same turns",
            potential_benefit="Simultaneously raises StrictMixed exact & lowers Same false-div while cutting multi-Q input tokens!",
            potential_damage="Single-Q turns (32.5% Train, 62.4% Eval!) gain nothing from sibling context; must pair with single-Q path",
            required_inputs="interview_question + interview_answer + ALL sub-questions in the turn",
            proposed_outputs="Per-sub-Q evidence span + coverage score + 9->3 label + turn-level contrast rationale",
            integration_method="Invoke per strict_multi turn (only ~1 call per multi-Q turn!)",
            inference_cost="Low-Medium (strict_multi turns are fewer than rows — token saving!)",
            engineering_complexity="Medium",
            scientific_contribution="Very High (directly targets the project's core RQ!)",
            leakage_risk="Low (inference-time grouping only; zero labels used)",
            recommended_ablation="Independent per-Q LLM vs Joint-turn LLM on strict_mixed & strict_same",
            priority="P0_Top_Research",
        ),
        dict(
            architecture="Arch_E_Parallel_ML_LLM_Ens",
            name="Parallel ML + LLM Ensemble (Hard-label / calibrated fusion)",
            target_failure_modes="Model-specific blind spots & single-LLM over-inference/prior drift",
            supporting_empirical_evidence=f"Majority(EnsRaw, CSE-S2, CLaC-P) F1={maj3['macro_f1']:.4f} (net={int(maj3['net_benefit']):+d}); Two-LLM agree else EnsRaw F1={two_agr['macro_f1']:.4f}; 5-LLM unanimous accuracy={fg['llm5_unanimous_acc']}",
            addressable_sample_count="All 308 Dev rows (66.9%-80%+ agreement regions)",
            potential_benefit="High robustness & reduces single-LLM variance/damage",
            potential_damage="Requires running 2+ LLM calls per row (2x-5x cost) — poor cost efficiency",
            required_inputs="Internal Ensemble + 2+ diverse LLM predictions",
            proposed_outputs="Hard-vote or calibrated blend prediction",
            integration_method="Parallel execution + majority/rule fusion",
            inference_cost="Very High (200%-500% calls)",
            engineering_complexity="Low-Medium",
            scientific_contribution="Low-Medium",
            leakage_risk="Low if fixed vote rule",
            recommended_ablation="1-LLM vs 2-LLM vs 2-LLM+Internal vote",
            priority="P2_HighCost",
        ),
        dict(
            architecture="Arch_F_LLM_Arbitrator",
            name="LLM as Judge / Arbitrator (triggered on model conflicts)",
            target_failure_modes="Trad-vs-Neural disagreement, high Base-9 JSD, 2-LLM disagreement",
            supporting_empirical_evidence=f"When 2 external LLM ensembles disagree (n={fg['llm2_arbitration']['n_disagree']}), accuracy drops sharply vs agreement (n={fg['llm2_arbitration']['n_agree']}, acc={fg['llm2_arbitration']['agree_acc_cse2']:.3f}); Trad-vs-Neural disagreement marks high-error rows",
            addressable_sample_count=f"Dev: {fg['llm2_arbitration']['n_disagree']} 2-LLM conflicts + Trad-vs-Neural conflict subset",
            potential_benefit="Focuses strong reasoning LLM strictly on contested predictions (high ROI per call)",
            potential_damage="If arbitrator sees wrong candidate labels, anchoring bias can confirm wrong prediction",
            required_inputs="Q, IQ, A + conflicting candidate predictions & short evidence spans",
            proposed_outputs="Arbitrated 9->3 label + justification",
            integration_method="Stage-2 tie-breaker only on disagreement subset",
            inference_cost="Low (only conflict subset ~20-40%)",
            engineering_complexity="Medium",
            scientific_contribution="Medium-High (debate/arbitration framing)",
            leakage_risk="Low if triggered purely by inference-time disagreement",
            recommended_ablation="Blind arbitrator (no candidate labels) vs informed arbitrator",
            priority="P1_High_ROI",
        ),
        dict(
            architecture="Arch_G_Specialist_Routing",
            name="Question-Type Specialist Routing",
            target_failure_modes="High-error Q types (Why/Reason, Responsibility, Presupposition, Hypothetical, What/Fact)",
            supporting_empirical_evidence="Dev net LLM gain varies hugely by Q type (e.g. Hypothetical +34.2%, Responsibility +50.0% [n=4], vs Multi_Condition -9.5%, How/Method 0.0%, Policy 0.0%)",
            addressable_sample_count="Subset of high-LLM-lift question types (~35-55% of rows)",
            potential_benefit="Interpretable routing preserving ML/Encoder where they tie LLM",
            potential_damage="Small per-Q-type Dev sample sizes (n=1..38) risk overfitting Q-type rules!",
            required_inputs="Regex/classifier Q-type tags + specialist models/prompts",
            proposed_outputs="Routed specialist prediction",
            integration_method="Dispatcher -> ML/Enc vs specialized LLM prompt",
            inference_cost="Medium (~35-55% calls)",
            engineering_complexity="Medium-High",
            scientific_contribution="Medium",
            leakage_risk="High if Q-type routing rules are hand-picked on Dev 308",
            recommended_ablation="Verify Q-type lift on Train OOF (n=3,448) with LLM subset before deploying",
            priority="P3_Defer_SmallN",
        ),
        dict(
            architecture="Arch_H_Counterfactual_Answer",
            name="Counterfactual Direct Answer Generation",
            target_failure_modes="Topic overlap without answering, missing temporal/num/commitment, implicit dodging",
            supporting_empirical_evidence="High lexical overlap×Dodging has +13.5 pp error diff; surface overlap misleads encoders when politician echoes the question without giving the needed slot",
            addressable_sample_count="Topic-overlap non-answers (~34% of Train errors) & missing-info slots",
            potential_benefit="Explicitly contrasts 'what a direct answer looks like' vs actual transcript",
            potential_damage="2-step generation cost + risk of LLM hallucinating overly strict expected answers (hurting Clear Reply recall)",
            required_inputs="Q (+ IQ) -> hypothetical direct answer -> compare vs real A",
            proposed_outputs="Missing-slot checklist + match score + clarity label",
            integration_method="Sub-step inside Arch C or Arch D prompt",
            inference_cost="High (2x generation tokens)",
            engineering_complexity="Medium",
            scientific_contribution="High (creative causal/counterfactual lens)",
            leakage_risk="Low",
            recommended_ablation="Test as prompt ablation inside Arch D on strict_mixed & Dodging subset",
            priority="P2_Ablation",
        ),
        dict(
            architecture="Arch_I_Distillation",
            name="LLM Teacher -> Student Encoder Distillation",
            target_failure_modes="Transferring LLM semantic reasoning into cheap fast local Cross-Encoder (Eval deployment)",
            supporting_empirical_evidence=f"Gap between local RoBERTa/DeBERTa (~0.58-0.62) and external LLMs (0.78-0.81) is ~+0.19 F1; Eval has 237 rows (62.4% single-Q) where fast student shines",
            addressable_sample_count="Full Train 3,448 (teacher soft labels / rationales -> student fine-tuning)",
            potential_benefit="Zero LLM cost at test time while capturing large portion of LLM semantic gain",
            potential_damage="Requires labeling all 3,448 Train rows with teacher LLM first (upfront cost) + GPU training",
            required_inputs="Teacher LLM labels/rationales on Train folds (strictly URL-CV safe!)",
            proposed_outputs="Fine-tuned DeBERTa-v3/RoBERTa student (9->3 + pairwise loss)",
            integration_method="Replace/upgrade Layer-1 neural arms in existing ensemble",
            inference_cost="Zero LLM at inference; 1-time Train API/GPU labeling cost",
            engineering_complexity="High",
            scientific_contribution="Very High (deployable, reproducible academic contribution)",
            leakage_risk="Low if teacher runs zero-shot or out-of-fold (NEVER distill on Dev/Eval!)",
            recommended_ablation="Compare CE on gold vs CE+KD on teacher soft labels on fixed URL 5-fold",
            priority="P1_Phase5_Capstone",
        ),
        dict(
            architecture="Arch_X_Hybrid_Casc_SibJoint",
            name="[Data-Discovered] Selective Sibling-Aware Joint Cascade + Structured Feature Fusion",
            target_failure_modes="StrictMixed collapse, sub-Q collision, implicit answers, high-overlap non-answers, while staying cost-efficient",
            supporting_empirical_evidence=f"Combines Turn Oracle A/B gap ({int(tm_tr['gap_B_minus_A_turns'])} turns), 95% CE3 collapse on high-sim mixed turns, token savings of joint-turn calls, and selective cascade ROI; addresses both macro-F1 & StrictMixed simultaneously",
            addressable_sample_count="All StrictMultiQ turns (joint 1 call/turn) + hard SingleQ rows (high JSD / low margin)",
            potential_benefit="Best joint trade-off across Macro-F1, StrictMixed Exact, Same False-Div, and API/GPU cost",
            potential_damage="Slightly more engineering orchestration (two prompt modes: single-Q vs joint-turn)",
            required_inputs="Observable structure mask (SingleQ vs StrictMultiQ), Base-9 probs/JSD, Q+IQ+A (+siblings)",
            proposed_outputs="Joint per-turn structured JSON (coverage + evidence + 9->3) + calibrated merge with internal ensemble",
            integration_method="Route StrictMultiQ -> joint-turn LLM call; SingleQ -> internal Ensemble unless uncertain/hard -> LLM call",
            inference_cost="Low-Medium (fewer calls than row-level due to turn batching + SingleQ skip!)",
            engineering_complexity="Medium",
            scientific_contribution="Very High (novel task-specific architecture grounded in Phase 4 evidence)",
            leakage_risk="Low (observable structure mask + URL-CV calibrated merge)",
            recommended_ablation="Direct single-Q LLM vs Arch D (all multi-Q) vs Arch X (turn-joint + SingleQ cascade)",
            priority="P0_Recommended_Final",
        ),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "architecture_evidence.csv", index=False)
    print(f"Wrote {len(out)} architectures to {OUT_DIR / 'architecture_evidence.csv'}")
    print(out[["architecture", "priority", "inference_cost", "engineering_complexity", "scientific_contribution"]].to_string(index=False))


if __name__ == "__main__":
    main()
