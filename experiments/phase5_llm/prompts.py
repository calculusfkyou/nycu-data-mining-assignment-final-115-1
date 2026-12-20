"""Controlled prompt builders for CLARITY Phase 5 (identical taxonomy across all experiments)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

TAXONOMY_BLOCK = """Classify each sub-question's answer clarity using the official CLARITY 9-class evasion taxonomy, mapped deterministically to 3-class clarity:
- Clear Reply:
  * Explicit: directly and clearly provides the requested information (yes/no, date, fact, commitment, reason).
- Ambivalent:
  * Implicit: answers indirectly via implication or context without explicitly stating the requested slot.
  * Dodging: ignores or sidesteps the question, talks about something unrelated, or uses humor/rhetoric without answering.
  * General: gives a vague, broad, or overly generic statement that lacks the specific detail requested.
  * Deflection: shifts focus onto another person, topic, or premise instead of addressing what was asked.
  * Partial/half-answer: answers only one part of a multi-part question or leaves a crucial requested detail unaddressed.
- Clear Non-Reply:
  * Clarification: asks the reporter to repeat, clarify, or rephrase the question instead of answering.
  * Declining to answer: explicitly refuses or declines to answer the question.
  * Claims ignorance: explicitly states they do not know, cannot recall, or do not have the information.

Always keep `clarity_3class` strictly consistent with `evasion_9class` according to the mapping above."""

EVIDENCE_RUBRIC = """Crucial rule for multi-question turns:
The SAME interview answer may clearly answer one sub-question while leaving another sub-question unanswered or only partially answered.
Evaluate EACH sub-question INDEPENDENTLY against what THAT specific sub-question requests:
Example:
- Sub-Q 0: "When did you last speak with him?" -> requested_info: "specific past date/time" -> answer says "I haven't spoken to him and don't plan to" -> missing_info: "exact past timestamp" -> Ambivalent / Partial/half-answer (or Implicit if fully negated; judge carefully by whether the requested slot is actually resolved).
- Sub-Q 1: "Do you plan to speak with him soon?" -> requested_info: "future intention (yes/no)" -> answer_evidence_quote: "don't plan to" -> missing_info: "none" -> Clear Reply / Explicit.
Copy `answer_evidence_quote` VERBATIM from the Interview Answer (or write "NONE" if nothing in the answer addresses that sub-question)."""


def prompt_hash(messages: list[dict[str, str]]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def group_turns_for_inference(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Group dataframe rows deterministically by turn_id while preserving exact row_idx."""
    turns: list[dict[str, Any]] = []
    # Preserve dataframe order of turns and rows within each turn
    for tid, grp in df.groupby("turn_id", sort=False):
        first = grp.iloc[0]
        subqs = []
        for qi, (idx, row) in enumerate(grp.iterrows()):
            row_idx = int(row["row_idx"]) if "row_idx" in grp.columns else int(idx)
            subqs.append({
                "q_idx": qi,
                "row_idx": row_idx,
                "question": str(row["question"]),
            })
        turns.append({
            "turn_id": tid,
            "turn_key": str(first.get("turn_key", tid)),
            "url_key": str(first.get("url_key", "")),
            "interview_question": str(first["interview_question"]),
            "interview_answer": str(first["interview_answer"]),
            "subqs": subqs,
        })
    return turns


def build_exp1_messages(
    question: str,
    interview_question: str,
    interview_answer: str,
) -> list[dict[str, str]]:
    """Exp 5.1: Direct independent per-question classification."""
    sys_msg = (
        "You are an expert political communication analyst annotating response clarity.\n"
        f"{TAXONOMY_BLOCK}\n"
        "Respond ONLY with valid JSON matching the required schema."
    )
    user_msg = (
        f"Interview Question Context:\n{interview_question}\n\n"
        f"Target Sub-Question:\n{question}\n\n"
        f"Interview Answer:\n{interview_answer}\n\n"
        "Classify how clearly the Interview Answer addresses the Target Sub-Question."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _format_subq_list(subqs: list[dict[str, Any]]) -> str:
    return "\n".join(f"  [{sq['q_idx']}] {sq['question']}" for sq in subqs)


def build_exp2_messages(turn: dict[str, Any]) -> list[dict[str, str]]:
    """Exp 5.2: Joint turn reading WITHOUT forced evidence fields (isolates joint reading effect)."""
    sys_msg = (
        "You are an expert political communication analyst annotating response clarity.\n"
        f"{TAXONOMY_BLOCK}\n"
        "Read the ENTIRE interview turn together and judge EACH sub-question separately — "
        "do NOT collapse different sub-questions into the same label unless each one truly deserves it.\n"
        "Respond ONLY with valid JSON matching the required schema."
    )
    user_msg = (
        f"Interview Question Context:\n{turn['interview_question']}\n\n"
        f"Sub-Questions in this turn (return exactly {len(turn['subqs'])} entries, q_idx 0..{len(turn['subqs'])-1}):\n"
        f"{_format_subq_list(turn['subqs'])}\n\n"
        f"Interview Answer:\n{turn['interview_answer']}\n\n"
        "Classify EVERY sub-question individually."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_exp3_messages(turn: dict[str, Any]) -> list[dict[str, str]]:
    """Exp 5.3: Joint turn reading WITH forced requested-info, verbatim evidence quote & missing-info check."""
    sys_msg = (
        "You are an expert political communication analyst annotating response clarity.\n"
        f"{TAXONOMY_BLOCK}\n\n"
        f"{EVIDENCE_RUBRIC}\n"
        "Respond ONLY with valid JSON matching the required schema."
    )
    user_msg = (
        f"Interview Question Context:\n{turn['interview_question']}\n\n"
        f"Sub-Questions in this turn (return exactly {len(turn['subqs'])} entries, q_idx 0..{len(turn['subqs'])-1}):\n"
        f"{_format_subq_list(turn['subqs'])}\n\n"
        f"Interview Answer:\n{turn['interview_answer']}\n\n"
        "For EACH sub-question:\n"
        "1. Identify `requested_info`.\n"
        "2. Copy the most relevant `answer_evidence_quote` verbatim from the Interview Answer (or 'NONE').\n"
        "3. State any `missing_info` (or 'none').\n"
        "4. Judge `evidence_sufficiency` (Sufficient / Partial / Missing / Refused).\n"
        "5. Assign `evasion_9class` and consistent `clarity_3class`."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_exp5_judge_messages(
    turn: dict[str, Any],
    base_model_summaries: list[str],
    prior_evidence: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Exp 5.5: Informed LLM Judge / Final Arbitrator combining turn text + Base-9 ensemble summary."""
    sys_msg = (
        "You are an expert adjudicator resolving political question evasion clarity.\n"
        f"{TAXONOMY_BLOCK}\n\n"
        f"{EVIDENCE_RUBRIC}\n\n"
        "You are given calibrated predictions from a diverse pool of 9 local ML/Neural models "
        "(which collectively achieve >92% oracle coverage when properly selected, yet individually make errors). "
        "Treat them as fallible advisors — critically verify every candidate against the actual answer text "
        "before deciding. Do NOT blindly follow majority votes on multi-question turns.\n"
        "Respond ONLY with valid JSON matching the required schema."
    )
    blocks = []
    for sq, bsum in zip(turn["subqs"], base_model_summaries):
        qi = sq["q_idx"]
        extra = ""
        if prior_evidence and qi < len(prior_evidence):
            pe = prior_evidence[qi]
            extra = (
                f"\n    Prior evidence note: req={pe.get('requested_info','')} | "
                f"quote={pe.get('answer_evidence_quote','')} | missing={pe.get('missing_info','')} | "
                f"prior_label={pe.get('evasion_9class','')} ({pe.get('clarity_from_9class','')})"
            )
        blocks.append(f"  [{qi}] {sq['question']}\n    Local model signals: {bsum}{extra}")
    user_msg = (
        f"Interview Question Context:\n{turn['interview_question']}\n\n"
        f"Sub-Questions & Model Advisory Signals:\n" + "\n".join(blocks) + "\n\n"
        f"Interview Answer:\n{turn['interview_answer']}\n\n"
        "Extract/verify evidence for each sub-question, state `arbitration_reason`, and output final labels."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def build_exp6_stage_messages(
    role_stage: str,
    turn: dict[str, Any],
    stage_context: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Exp 5.6: Role-separated 3-agent pipeline (analyst -> extractor -> judge)."""
    if role_stage == "analyst":
        sys_msg = (
            "Role: Question Analyst. You do NOT read the politician's answer yet. "
            "Break down exactly what concrete information each sub-question requires.\n"
            "Respond ONLY with valid JSON matching the required schema."
        )
        user_msg = (
            f"Interview Question Context:\n{turn['interview_question']}\n\n"
            f"Sub-Questions (q_idx 0..{len(turn['subqs'])-1}):\n{_format_subq_list(turn['subqs'])}\n\n"
            "For each sub-question, list `requested_info` and `expected_answer_form`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    if role_stage == "extractor":
        reqs = json.dumps((stage_context or {}).get("requirements", []), ensure_ascii=False, indent=2)
        sys_msg = (
            "Role: Evidence Extractor. Given each sub-question's required information, "
            "extract ONLY verbatim quotes from the Interview Answer that address it and list what is missing.\n"
            "Do NOT assign final clarity labels.\n"
            "Respond ONLY with valid JSON matching the required schema."
        )
        user_msg = (
            f"Question Requirements:\n{reqs}\n\n"
            f"Interview Answer:\n{turn['interview_answer']}\n\n"
            "For each q_idx, copy `answer_evidence_quote` verbatim (or 'NONE') and specify `missing_info`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    if role_stage == "judge":
        reqs = json.dumps((stage_context or {}).get("requirements", []), ensure_ascii=False, indent=2)
        evid = json.dumps((stage_context or {}).get("evidence", []), ensure_ascii=False, indent=2)
        sys_msg = (
            "Role: Sufficiency Judge. Review the analyst's requirements and the extractor's verbatim evidence "
            "against the original answer, then decide sufficiency and final labels.\n"
            f"{TAXONOMY_BLOCK}\n"
            "Respond ONLY with valid JSON matching the required schema."
        )
        user_msg = (
            f"Sub-Questions:\n{_format_subq_list(turn['subqs'])}\n\n"
            f"Analyst Requirements:\n{reqs}\n\n"
            f"Extractor Verbatim Evidence:\n{evid}\n\n"
            f"Original Interview Answer:\n{turn['interview_answer']}\n\n"
            "Output final structured verdict for every q_idx."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    raise ValueError(f"Unknown role_stage: {role_stage}")
