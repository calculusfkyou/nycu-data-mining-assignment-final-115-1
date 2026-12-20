"""Phase F: Question Information Requirement (15 + 6 types), Operational Semantic Failure Taxonomy (20 types),
and Feature-Based Error Mining + Interactions with URL-clustered CIs and Holm/BH correction.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    OUT_DIR,
    SUBQ_CACHE_DIR,
    SUBQ_OUT_DIR,
    benjamini_hochberg,
    ensure_dirs,
    holm_bonferroni,
    risk_ratio_odds_ratio_ci,
)

# Original 6-class mutually exclusive mapping (backward-compatible with src/question_info_type_analysis.py)
TIME_RE = re.compile(r"\b(?:when|how long|how soon|what date|what time|what year|timeline|deadline|by when|until when|months?|years?)\b", re.I)
QUANT_RE = re.compile(r"\b(?:how many|how much|what percentage|what percent|how far|how high|how often|number of|amount of|cost)\b", re.I)
REASON_RE = re.compile(r"\b(?:why|how come|what reason|for what reason|why not|on what grounds|what prompted)\b", re.I)
METHOD_RE = re.compile(r"\b(?:how (?:will|can|could|would|do|did|does|are|is|should)|in what way|what steps|what plan|what strategy)\b", re.I)
YESNO_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|will|would|can|could|should|have|has|had|am|may|might|must)\b|"
    r"\b(?:yes or no|true or false)\b",
    re.I,
)

# Extended 15-category multi-label Question Information Requirement patterns
QTYPE_15_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("Yes/No", YESNO_RE),
    ("Who/Entity", re.compile(r"\b(?:who|whom|whose|which (?:country|nation|leader|person|company|agency|official|group|party)|name the)\b", re.I)),
    ("What/Fact", re.compile(r"\b(?:what (?:is|are|was|were|did|does|do|happened|kind|type|message|evidence|proof|outcome|result))\b", re.I)),
    ("When/Time", TIME_RE),
    ("Where/Location", re.compile(r"\b(?:where|which (?:place|city|state|region|location)|what (?:place|city|state|country))\b", re.I)),
    ("Why/Reason", REASON_RE),
    ("How/Method", METHOD_RE),
    ("How_Many/Numerical", QUANT_RE),
    ("Future_Commitment", re.compile(r"\b(?:will you|are you going to|do you plan|do you intend|commit|commitment|guarantee|promise|rule out|rule in|pledge|ready to|prepared to)\b", re.I)),
    ("Responsibility/Attribution", re.compile(r"\b(?:blame|fault|responsible|responsibility|accountable|accountability|regret|apologize|who is to blame|bear responsibility)\b", re.I)),
    ("Opinion/Stance", re.compile(r"\b(?:do you think|do you believe|your (?:view|opinion|reaction|response|thought|assessment|position)|how do you feel|concerned about|worried about|confident|agree|disagree|support|oppose|favor|approve)\b", re.I)),
    ("Policy_Position", re.compile(r"\b(?:policy|legislation|bill|law|ban|sanction|tariff|tax|budget|funding|aid|treaty|agreement|executive order|deploy|troops|negotiate|border|immigration|climate|health care|economy)\b", re.I)),
    ("Hypothetical", re.compile(r"\b(?:if\b|would you|what would|could you|suppose|in the event|should .*? happen|assuming)\b", re.I)),
    ("Multi_Condition", re.compile(r"\b(?:and\s+(?:when|how|why|who|where|what|will|would|are|is|do|did)|or\s+(?:will|would|are|is|do|not)|both .*? and|either .*? or|whether .*? or)\b", re.I)),
    ("Presupposition_Challenge", re.compile(r"\b(?:why haven't|why didn't|why won't|why aren't|why isn't|still|anymore|again|despite|even though|failed to|refuse to|contradict|critics say|some say|accuse|claim that)\b", re.I)),
]


def classify_qtype_6(q: str) -> str:
    s = " ".join(str(q).strip().split())
    if TIME_RE.search(s):
        return "Time/When"
    if QUANT_RE.search(s):
        return "Quantity/HowMuch"
    if REASON_RE.search(s):
        return "Reason/Why"
    if METHOD_RE.search(s):
        return "Method/How"
    if YESNO_RE.search(s):
        return "Yes/No"
    return "Entity/Fact"


def extract_qtype_15(questions: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=questions.index)
    for name, pat in QTYPE_15_PATTERNS:
        out[f"qt__{name}"] = questions.astype(str).map(lambda s: bool(pat.search(" ".join(s.strip().split()))))
    out["qt_6__primary"] = questions.map(classify_qtype_6)
    return out


# Operational cues for F2 semantic failure indicators (multi-label, transparent rules)
HEDGE_RE = re.compile(r"\b(?:i think|we think|maybe|perhaps|possibly|probably|might|could be|sort of|kind of|depends|we'll see|we will see|time will tell|hard to say|difficult to say|can't say|cannot say|let's see|look at|in general|broadly|we're working on|under review)\b", re.I)
SHIFT_RE = re.compile(r"\b(?:that's a different|separate issue|what's important is|the real (?:issue|question)|more importantly|let me be clear about something else|before we get to|speaking of|on a related|broader picture)\b", re.I)
REFUSAL_RE = re.compile(r"\b(?:i(?:'m| am) not going to (?:answer|comment|get into|speculate|talk about|discuss)|no comment|decline to|won't comment|will not comment|i can't (?:comment|talk about|discuss)|not here to talk about|skip that|next question|i don't know|i have no idea|i haven't seen|not aware of|i don't recall|cannot confirm)\b", re.I)
CLARIFY_RE = re.compile(r"\b(?:what do you mean|which one|are you asking|clarify|be more specific|which question|whose|whom are you|define what)\b", re.I)
PREMISE_REJ_RE = re.compile(r"\b(?:i reject that|false premise|that's not true|that's not accurate|not the case|i disagree with the premise|mischaracteriz|that's wrong|no, that's not|i don't accept|never said)\b", re.I)
TEMPORAL_ANS_RE = re.compile(r"\b(?:today|tomorrow|yesterday|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|week|weeks|month|months|year|years|day|days|hour|hours|soon|immediately|already|never|since|until|by|19\d\d|20\d\d)\b", re.I)
NUM_ANS_RE = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|dozen|hundred|thousand|million|billion|trillion|percent|%|none|zero|half|double|triple)\b", re.I)
CAUSAL_ANS_RE = re.compile(r"\b(?:because|since|the reason|due to|as a result|therefore|that's why|in order to|motivated by|caused by|driven by)\b", re.I)
COMMIT_ANS_RE = re.compile(r"\b(?:i will|we will|i won't|we won't|i am going to|we are going to|i promise|we promise|i commit|yes, i will|no, i will not|definitely|absolutely|ruled out|i have decided|we have decided)\b", re.I)
COREF_Q_RE = re.compile(r"^\s*(?:what about|how about|and (?:that|this|it|they|he|she)|does (?:that|it|this)|is (?:that|it|this)|will (?:they|he|she|it))\b|\b(?:that issue|this matter|the same|such)\b", re.I)
GENERIC_RHET_RE = re.compile(r"\b(?:american people|hardworking|our values|working together|all options are on the table|stronger|better future|bipartisan|common ground|top priority|take it very seriously|deeply committed|freedom|democracy|prosperity|security)\b", re.I)
CONTRA_RE = re.compile(r"\b(?:on the one hand|on the other hand|however|but at the same time|although|yet|nevertheless|having said that|that said)\b", re.I)


def build_failure_indicators(
    df: pd.DataFrame,
    qtype_df: pd.DataFrame,
    sem_df: pd.DataFrame,
    lex_df: pd.DataFrame,
    dense_df: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    """Compute 20 auditable operational semantic-failure indicator flags (multi-label)."""
    q = df["question"].astype(str)
    a = df["interview_answer"].astype(str)
    y_lbl = df["gold_3class"].astype(str)

    # Approximate token length (word count * 1.33 matches RoBERTa BPE median closely; mark as proxy!)
    a_words = dense_df["len_a"].to_numpy() if "len_a" in dense_df.columns else a.map(lambda s: len(s.split())).to_numpy()
    q_words = dense_df["len_q"].to_numpy() if "len_q" in dense_df.columns else q.map(lambda s: len(s.split())).to_numpy()
    approx_toks = (a_words + q_words) * 1.33
    gt512_proxy = approx_toks > 512

    sem_max = sem_df["sem_max_sim"].to_numpy()
    sem_excl = sem_df["sem_exclusive_gap"].to_numpy()
    sem_pos = sem_df["sem_best_sent_rel_pos"].to_numpy()
    turn_coll = sem_df["turn_best_sent_collision"].to_numpy()
    cw_ov = dense_df["cw_overlap"].to_numpy()

    ev_col = "gold_9class" if split == "train_oof" else "evasion_majority_dev"
    ev_vals = df[ev_col].astype(str)

    has_temp = a.map(lambda s: bool(TEMPORAL_ANS_RE.search(s))).to_numpy()
    has_num = a.map(lambda s: bool(NUM_ANS_RE.search(s))).to_numpy()
    has_causal = a.map(lambda s: bool(CAUSAL_ANS_RE.search(s))).to_numpy()
    has_commit = a.map(lambda s: bool(COMMIT_ANS_RE.search(s))).to_numpy()
    has_shift = a.map(lambda s: bool(SHIFT_RE.search(s))).to_numpy()
    has_refusal = a.map(lambda s: bool(REFUSAL_RE.search(s))).to_numpy()
    has_clarify = a.map(lambda s: bool(CLARIFY_RE.search(s))).to_numpy()
    has_premise = a.map(lambda s: bool(PREMISE_REJ_RE.search(s))).to_numpy()
    has_coref = q.map(lambda s: bool(COREF_Q_RE.search(s))).to_numpy()
    has_rhet = a.map(lambda s: len(GENERIC_RHET_RE.findall(s)) >= 2).to_numpy()
    has_contra = a.map(lambda s: len(CONTRA_RE.findall(s)) >= 2).to_numpy()
    has_hedge = a.map(lambda s: len(HEDGE_RE.findall(s)) >= 1).to_numpy()

    # Exact duplicate / noisy formatting artifact cues
    fmt_art = a.map(lambda s: bool(re.search(r"[a-z]\.[A-Z][a-z]|[a-z]\?[A-Z]|(?:Yes\.|No\.)$", s.strip()))).to_numpy()
    short_ctx = (a_words <= 15)

    if split == "dev":
        ann_disagree = (df["is_std_9class"].to_numpy(bool) & (df["clarity_consensus_type"].to_numpy() != "unanimous_3"))
    else:
        ann_disagree = np.zeros(len(df), dtype=bool)

    out = pd.DataFrame({
        "ft_01_topic_overlap_without_answering": (cw_ov >= np.quantile(cw_ov, 0.5)) & (y_lbl != "Clear Reply"),
        "ft_02_implicit_answer": (ev_vals == "Implicit").to_numpy(),
        "ft_03_partial_answer": (ev_vals == "Partial/half-answer").to_numpy(),
        "ft_04_answering_different_subq": df["strict_multi"].to_numpy(bool) & ((turn_coll > 0) | (sem_excl < 0.0)),
        "ft_05_missing_temporal_info": qtype_df["qt__When/Time"].to_numpy(bool) & (~has_temp),
        "ft_06_missing_numerical_info": qtype_df["qt__How_Many/Numerical"].to_numpy(bool) & (~has_num),
        "ft_07_missing_commitment": qtype_df["qt__Future_Commitment"].to_numpy(bool) & (~has_commit),
        "ft_08_missing_causal_explanation": qtype_df["qt__Why/Reason"].to_numpy(bool) & (~has_causal),
        "ft_09_ambiguous_coreference": has_coref,
        "ft_10_scope_entity_substitution": df["strict_multi"].to_numpy(bool) & (sem_df["sem_q_to_sibling_min_sim"].to_numpy() >= 0.70) & (sem_excl < 0.02),
        "ft_11_topic_shift_deflection": has_shift | (ev_vals == "Deflection").to_numpy(),
        "ft_12_premise_rejection": has_premise,
        "ft_13_clarification_vs_refusal": has_clarify | has_refusal | (y_lbl == "Clear Non-Reply").to_numpy(),
        "ft_14_long_context_evidence_loss": gt512_proxy & (sem_pos >= 0.5),
        "ft_15_contradictory_mixed_evidence": has_contra | df["strict_mixed"].to_numpy(bool),
        "ft_16_political_rhetoric_generic": has_rhet | (ev_vals == "General").to_numpy(),
        "ft_17_annotation_disagreement": ann_disagree,
        "ft_18_insufficient_transcript_context": short_ctx,
        "ft_19_formatting_artifact": fmt_art,
        "ft_20_hedging_uncertain_stance": has_hedge,
    }, index=df.index)
    return out


def main() -> None:
    ensure_dirs()
    tr_df = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet")
    dv_df = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    sem_tr = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_train.csv")
    sem_dv = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_dev.csv")
    lex_tr = pd.read_csv(SUBQ_CACHE_DIR / "lex_tr.csv")
    lex_dv = pd.read_csv(SUBQ_CACHE_DIR / "lex_dv.csv")
    den_tr = pd.read_csv(SUBQ_CACHE_DIR / "dense_tr.csv")
    den_dv = pd.read_csv(SUBQ_CACHE_DIR / "dense_dv.csv")

    qt_tr = extract_qtype_15(tr_df["question"])
    qt_dv = extract_qtype_15(dv_df["question"])
    ft_tr = build_failure_indicators(tr_df, qt_tr, sem_tr, lex_tr, den_tr, "train_oof")
    ft_dv = build_failure_indicators(dv_df, qt_dv, sem_dv, lex_dv, den_dv, "dev")

    # Save enriched per-row indicator cache for casebook & plots
    ft_tr.to_parquet(LOCAL_CACHE_DIR / "failure_indicators_train.parquet", index=False)
    ft_dv.to_parquet(LOCAL_CACHE_DIR / "failure_indicators_dev.parquet", index=False)
    qt_tr.to_parquet(LOCAL_CACHE_DIR / "qtype_15_train.parquet", index=False)
    qt_dv.to_parquet(LOCAL_CACHE_DIR / "qtype_15_dev.parquet", index=False)

    # --- F1: Question Type Error Rates ---
    qt_rows = []
    tr_err_ens = ~tr_df["corr__ensemble_raw"].to_numpy(bool)
    tr_err_sr3 = ~tr_df["corr__struct_routed_3route"].to_numpy(bool)
    tr_err_allw = tr_df["b9_unanimous_wrong"].to_numpy(bool)
    dv_err_ens = ~dv_df["corr__ensemble_raw"].to_numpy(bool)
    dv_err_sr3 = ~dv_df["corr__struct_routed_3route"].to_numpy(bool)
    dv_err_cse = ~dv_df["corr__cse_uoi_s2"].to_numpy(bool)
    dv_err_clac = ~dv_df["corr__clac_prompt_ens"].to_numpy(bool)
    dv_err_l3b = ~dv_df["corr__l3b_lr9to3"].to_numpy(bool)
    dv_err_rob = ~dv_df["corr__roberta_ce3"].to_numpy(bool)
    dv_llm_resc = tr_null = (dv_err_ens & ~dv_err_cse)
    dv_llm_harm = (~dv_err_ens & dv_err_cse)

    for qname, _ in QTYPE_15_PATTERNS:
        m_tr = qt_tr[f"qt__{qname}"].to_numpy(bool)
        m_dv = qt_dv[f"qt__{qname}"].to_numpy(bool)
        n_tr_q = int(m_tr.sum())
        n_dv_q = int(m_dv.sum())
        qt_rows.append({
            "scheme": "15_multilabel",
            "question_type": qname,
            "train_n": n_tr_q,
            "train_pct": round(n_tr_q / len(tr_df), 4),
            "train_clear_rate": round(float((tr_df["gold_3class"].to_numpy()[m_tr] == "Clear Reply").mean()), 4) if n_tr_q else np.nan,
            "train_err_ens_raw": round(float(tr_err_ens[m_tr].mean()), 4) if n_tr_q else np.nan,
            "train_err_sr3": round(float(tr_err_sr3[m_tr].mean()), 4) if n_tr_q else np.nan,
            "train_b9_all_wrong_rate": round(float(tr_err_allw[m_tr].mean()), 4) if n_tr_q else np.nan,
            "dev_n": n_dv_q,
            "dev_err_l3b": round(float(dv_err_l3b[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_rob_ce3": round(float(dv_err_rob[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_ens_raw": round(float(dv_err_ens[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_sr3": round(float(dv_err_sr3[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_cse_s2": round(float(dv_err_cse[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_clac_prompt": round(float(dv_err_clac[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_cse_s2_rescue_n": int(dv_llm_resc[m_dv].sum()),
            "dev_cse_s2_harm_n": int(dv_llm_harm[m_dv].sum()),
            "dev_cse_s2_net_rate": round(float((dv_llm_resc[m_dv].sum() - dv_llm_harm[m_dv].sum()) / max(n_dv_q, 1)), 4),
        })

    # Also include original 6 mutually exclusive classes
    for qname in ["Yes/No", "Entity/Fact", "Method/How", "Reason/Why", "Time/When", "Quantity/HowMuch"]:
        m_tr = (qt_tr["qt_6__primary"].to_numpy() == qname)
        m_dv = (qt_dv["qt_6__primary"].to_numpy() == qname)
        n_tr_q, n_dv_q = int(m_tr.sum()), int(m_dv.sum())
        qt_rows.append({
            "scheme": "6_exclusive",
            "question_type": qname,
            "train_n": n_tr_q,
            "train_pct": round(n_tr_q / len(tr_df), 4),
            "train_clear_rate": round(float((tr_df["gold_3class"].to_numpy()[m_tr] == "Clear Reply").mean()), 4) if n_tr_q else np.nan,
            "train_err_ens_raw": round(float(tr_err_ens[m_tr].mean()), 4) if n_tr_q else np.nan,
            "train_err_sr3": round(float(tr_err_sr3[m_tr].mean()), 4) if n_tr_q else np.nan,
            "train_b9_all_wrong_rate": round(float(tr_err_allw[m_tr].mean()), 4) if n_tr_q else np.nan,
            "dev_n": n_dv_q,
            "dev_err_l3b": round(float(dv_err_l3b[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_rob_ce3": round(float(dv_err_rob[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_ens_raw": round(float(dv_err_ens[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_sr3": round(float(dv_err_sr3[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_cse_s2": round(float(dv_err_cse[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_err_clac_prompt": round(float(dv_err_clac[m_dv].mean()), 4) if n_dv_q else np.nan,
            "dev_cse_s2_rescue_n": int(dv_llm_resc[m_dv].sum()),
            "dev_cse_s2_harm_n": int(dv_llm_harm[m_dv].sum()),
            "dev_cse_s2_net_rate": round(float((dv_llm_resc[m_dv].sum() - dv_llm_harm[m_dv].sum()) / max(n_dv_q, 1)), 4),
        })
    qt_out = pd.DataFrame(qt_rows)
    qt_out.to_csv(OUT_DIR / "question_type_errors.csv", index=False)

    # --- F2: Failure Taxonomy Distribution ---
    tax_rows = []
    tr_allw = tr_df["b9_unanimous_wrong"].to_numpy(bool)
    dv_allw = dv_df["b9_unanimous_wrong"].to_numpy(bool)
    dv_llm_only_resc = dv_df["internal_all_wrong_llm_right"].to_numpy(bool)
    dv_every_wrong = dv_df["all_internal_and_llm_wrong"].to_numpy(bool)
    for col in ft_tr.columns:
        mt = ft_tr[col].to_numpy(bool)
        md = ft_dv[col].to_numpy(bool)
        tax_rows.append({
            "failure_type": col,
            "train_all_n": int(mt.sum()),
            "train_err_ens_raw_n": int((mt & tr_err_ens).sum()),
            "train_err_ens_raw_share": round(float((mt & tr_err_ens).sum() / max(tr_err_ens.sum(), 1)), 4),
            "train_cond_err_rate": round(float(tr_err_ens[mt].mean()), 4) if mt.sum() else np.nan,
            "train_b9_all_wrong_n": int((mt & tr_allw).sum()),
            "train_b9_all_wrong_rate": round(float(tr_allw[mt].mean()), 4) if mt.sum() else np.nan,
            "dev_all_n": int(md.sum()),
            "dev_err_ens_raw_n": int((md & dv_err_ens).sum()),
            "dev_cond_err_ens_raw": round(float(dv_err_ens[md].mean()), 4) if md.sum() else np.nan,
            "dev_b9_all_wrong_n": int((md & dv_allw).sum()),
            "dev_llm_rescued_allwrong_n": int((md & dv_llm_only_resc).sum()),
            "dev_all_systems_wrong_n": int((md & dv_every_wrong).sum()),
            "dev_cse_s2_err_rate": round(float(dv_err_cse[md].mean()), 4) if md.sum() else np.nan,
        })
    tax_df = pd.DataFrame(tax_rows)
    tax_df.to_csv(OUT_DIR / "failure_taxonomy.csv", index=False)

    # --- F3: Automatic Feature-Based Error Mining & 7 Interaction Terms ---
    urls_tr = tr_df["url_key"].to_numpy()
    urls_dv = dv_df["url_key"].to_numpy()

    a_words_tr = den_tr["len_a"].to_numpy()
    approx_tok_tr = (a_words_tr + den_tr["len_q"].to_numpy()) * 1.33
    cw_tr = den_tr["cw_overlap"].to_numpy()
    sem_max_tr = sem_tr["sem_max_sim"].to_numpy()
    sem_sharp_tr = sem_tr["sem_peak_sharpness"].to_numpy()
    sem_pos_tr = sem_tr["sem_best_sent_rel_pos"].to_numpy()
    sem_excl_tr = sem_tr["sem_exclusive_gap"].to_numpy()
    q_sib_tr = sem_tr["sem_q_to_sibling_min_sim"].to_numpy()
    gz_tr = den_tr["gz_ratio_a"].to_numpy()
    qpos_tr = den_tr["q_rel_pos_in_iq"].to_numpy()
    pred_collapse_tr = tr_df["strict_mixed"].to_numpy(bool) & (tr_df["pred__roberta_ce3"].to_numpy() == tr_df.groupby("turn_id")["pred__roberta_ce3"].transform("first").to_numpy())

    features_tr = [
        ("long_answer_gt300w", a_words_tr > 300, tr_err_ens, "train_oof"),
        ("truncation_proxy_gt512tok", approx_tok_tr > 512, tr_err_ens, "train_oof"),
        ("very_short_answer_le30w", a_words_tr <= 30, tr_err_ens, "train_oof"),
        ("high_lexical_overlap_q4", cw_tr >= np.quantile(cw_tr, 0.75), tr_err_ens, "train_oof"),
        ("low_lexical_overlap_q1", cw_tr <= np.quantile(cw_tr, 0.25), tr_err_ens, "train_oof"),
        ("high_bge_max_sim_q4", sem_max_tr >= np.quantile(sem_max_tr, 0.75), tr_err_ens, "train_oof"),
        ("low_bge_peak_sharpness_q1", sem_sharp_tr <= np.quantile(sem_sharp_tr, 0.25), tr_err_ens, "train_oof"),
        ("late_evidence_pos_ge06", sem_pos_tr >= 0.60, tr_err_ens, "train_oof"),
        ("low_exclusive_gap_lt0", sem_excl_tr < 0.0, tr_err_ens, "train_oof"),
        ("turn_best_sent_collision", sem_tr["turn_best_sent_collision"].to_numpy() > 0, tr_err_ens, "train_oof"),
        ("high_sibling_q_sim_ge070", q_sib_tr >= 0.70, tr_err_ens, "train_oof"),
        ("high_gz_compression_q4", gz_tr >= np.quantile(gz_tr, 0.75), tr_err_ens, "train_oof"),
        ("has_hedge_expression", ft_tr["ft_20_hedging_uncertain_stance"].to_numpy(bool), tr_err_ens, "train_oof"),
        ("has_topic_shift_cue", tr_df["interview_answer"].astype(str).map(lambda s: bool(SHIFT_RE.search(s))).to_numpy(), tr_err_ens, "train_oof"),
        ("yesno_polarity_match", den_tr["match_yesno_polarity"].to_numpy() > 0, tr_err_ens, "train_oof"),
        ("question_late_in_iq_ge05", qpos_tr >= 0.50, tr_err_ens, "train_oof"),
        ("strict_mixed_slice", tr_df["strict_mixed"].to_numpy(bool), tr_err_ens, "train_oof"),
        ("strict_same_slice", tr_df["strict_same"].to_numpy(bool), tr_err_ens, "train_oof"),
        ("repeat_subq_slice", tr_df["repeated_subquestion"].to_numpy(bool), tr_err_ens, "train_oof"),
        # Interactions
        ("INT_high_bge_sim_x_all_wrong", sem_max_tr >= np.quantile(sem_max_tr, 0.75), tr_allw, "train_oof"),
        ("INT_high_lex_ov_x_dodging_err", (cw_tr >= np.quantile(cw_tr, 0.75)) & (tr_df["gold_9class"].to_numpy() == "Dodging"), tr_err_ens, "train_oof"),
        ("INT_long_answer_x_multiq", (a_words_tr > 300) & tr_df["strict_multi"].to_numpy(bool), tr_err_ens, "train_oof"),
        ("INT_high_sem_sim_x_low_excl", (sem_max_tr >= np.quantile(sem_max_tr, 0.75)) & (sem_excl_tr < 0.0), tr_err_ens, "train_oof"),
        ("INT_high_conf_x_all_wrong", tr_df["b9_mean_maxp"].to_numpy() >= 0.60, tr_allw, "train_oof"),
        ("INT_high_qsim_x_rob_collapse", (q_sib_tr >= 0.70) & tr_df["strict_mixed"].to_numpy(bool), pred_collapse_tr, "train_oof"),
    ]

    # Diagnostic-only president check (NOT model input)
    for pres in ["Donald J. Trump", "Joseph R. Biden", "Barack Obama", "George W. Bush", "William J. Clinton"]:
        pm = (tr_df["president"].astype(str).str.contains(pres.split()[-1], case=False, na=False)).to_numpy()
        if pm.sum() >= 50:
            features_tr.append((f"DIAG_president_{pres.split()[-1]}", pm, tr_err_ens, "train_oof"))

    # Dev annotator disagreement interaction
    std_dv = dv_df["is_std_9class"].to_numpy(bool)
    dis_dv = (dv_df["clarity_consensus_type"].to_numpy() != "unanimous_3")
    features_dv = [
        ("DEV_clarity_disagree_x_ens_err", dis_dv[std_dv], dv_err_ens[std_dv], "dev_std296"),
        ("DEV_clarity_disagree_x_b9_all_wrong", dis_dv[std_dv], dv_allw[std_dv], "dev_std296"),
        ("DEV_clarity_disagree_x_model_disagree", dis_dv[std_dv], (dv_df["b9_disagreement_rate"].to_numpy() >= 0.30)[std_dv], "dev_std296"),
        ("DEV_evasion_disagree_x_ens_err", (dv_df["n_unique_raw9"].to_numpy() > 1)[std_dv], dv_err_ens[std_dv], "dev_std296"),
        ("DEV_clarity_disagree_x_cse_s2_err", dis_dv[std_dv], dv_err_cse[std_dv], "dev_std296"),
    ]

    mine_rows = []
    for fname, mask, target, sp in features_tr:
        res = risk_ratio_odds_ratio_ci(mask, target, urls_tr, n_boot=3000, seed=42)
        mine_rows.append({"split": sp, "feature": fname, **{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in res.items()}})
    for fname, mask, target, sp in features_dv:
        res = risk_ratio_odds_ratio_ci(mask, target, urls_dv[std_dv], n_boot=3000, seed=42)
        mine_rows.append({"split": sp, "feature": fname, **{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in res.items()}})

    mine_df = pd.DataFrame(mine_rows)
    pvals = [float(x) if pd.notna(x) else 1.0 for x in mine_df["p_value"]]
    mine_df["p_holm"] = [round(x, 6) for x in holm_bonferroni(pvals)]
    mine_df["p_bh_fdr"] = [round(x, 6) for x in benjamini_hochberg(pvals)]
    mine_df["note"] = "Observational association only (non-causal; URL-clustered bootstrap)"
    mine_df.to_csv(OUT_DIR / "feature_error_mining.csv", index=False)

    print("=== TOP QUESTION TYPES BY TRAIN ENS_RAW ERROR (15-TYPE) ===")
    print(qt_out[qt_out["scheme"] == "15_multilabel"].sort_values("train_err_ens_raw", ascending=False)[
        ["question_type", "train_n", "train_err_ens_raw", "dev_n", "dev_err_ens_raw", "dev_err_cse_s2", "dev_cse_s2_net_rate"]
    ].to_string(index=False))
    print("\n=== FAILURE TAXONOMY TOP 10 (TRAIN ALL-WRONG) ===")
    print(tax_df.sort_values("train_b9_all_wrong_n", ascending=False)[
        ["failure_type", "train_all_n", "train_err_ens_raw_n", "train_b9_all_wrong_n", "dev_llm_rescued_allwrong_n", "dev_all_systems_wrong_n"]
    ].head(12).to_string(index=False))
    print("\n=== FEATURE ERROR MINING TOP RISK DIFFS ===")
    print(mine_df.sort_values("risk_diff", ascending=False)[["split", "feature", "n_pos", "err_pos", "err_neg", "risk_diff", "p_bh_fdr"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
