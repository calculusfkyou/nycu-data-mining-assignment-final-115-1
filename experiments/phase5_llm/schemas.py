"""Strict JSON schemas, validators, 9->3 projection, and verbatim quote grounding for Phase 5."""
from __future__ import annotations

import json
import re
from typing import Any

from config import EVASION_LABELS, EVASION_TO_CLARITY, LABELS

SUFFICIENCY_LEVELS = ("Sufficient", "Partial", "Missing", "Refused")

_EVASION_CANON_MAP: dict[str, str] = {lbl.lower(): lbl for lbl in EVASION_LABELS}
_EVASION_CANON_MAP.update({
    "clear reply": "Explicit",
    "explicit answer": "Explicit",
    "implicit answer": "Implicit",
    "dodge": "Dodging",
    "dodged": "Dodging",
    "deflection": "Deflection",
    "partial": "Partial/half-answer",
    "partial/half answer": "Partial/half-answer",
    "partial answer": "Partial/half-answer",
    "half-answer": "Partial/half-answer",
    "general": "General",
    "clarifying": "Clarification",
    "declining": "Declining to answer",
    "decline": "Declining to answer",
    "decline to answer": "Declining to answer",
    "claims ignorance": "Claims ignorance",
    "ignorance": "Claims ignorance",
    "pending": "Pending/unknown",
})

_CLARITY_CANON_MAP: dict[str, str] = {lbl.lower(): lbl for lbl in LABELS}
_CLARITY_CANON_MAP.update({
    "cr": "Clear Reply",
    "amb": "Ambivalent",
    "cnr": "Clear Non-Reply",
})


def _subq_item_schema(include_evidence: bool = False, include_judge_note: bool = False) -> dict[str, Any]:
    props: dict[str, Any] = {
        "q_idx": {"type": "integer", "minimum": 0},
    }
    req = ["q_idx"]
    if include_evidence:
        props.update({
            "requested_info": {"type": "string"},
            "answer_evidence_quote": {"type": "string"},
            "missing_info": {"type": "string"},
            "evidence_sufficiency": {"type": "string", "enum": list(SUFFICIENCY_LEVELS)},
        })
        req.extend(["requested_info", "answer_evidence_quote", "missing_info", "evidence_sufficiency"])
    if include_judge_note:
        props["arbitration_reason"] = {"type": "string"}
        req.append("arbitration_reason")
    props.update({
        "evasion_9class": {"type": "string", "enum": list(EVASION_LABELS)},
        "clarity_3class": {"type": "string", "enum": list(LABELS)},
    })
    req.extend(["evasion_9class", "clarity_3class"])
    return {
        "type": "object",
        "properties": props,
        "required": req,
        "additionalProperties": False,
    }


def get_response_format(exp_name: str, role_stage: str | None = None) -> dict[str, Any]:
    """Return OpenAI/vLLM structured-output response_format dict."""
    if exp_name == "exp1_direct":
        schema = {
            "type": "object",
            "properties": {
                "evasion_9class": {"type": "string", "enum": list(EVASION_LABELS)},
                "clarity_3class": {"type": "string", "enum": list(LABELS)},
            },
            "required": ["evasion_9class", "clarity_3class"],
            "additionalProperties": False,
        }
        name = "clarity_exp1_direct"
    elif exp_name == "exp2_joint":
        schema = {
            "type": "object",
            "properties": {
                "predictions": {
                    "type": "array",
                    "items": _subq_item_schema(include_evidence=False),
                }
            },
            "required": ["predictions"],
            "additionalProperties": False,
        }
        name = "clarity_exp2_joint"
    elif exp_name == "exp3_evidence":
        schema = {
            "type": "object",
            "properties": {
                "predictions": {
                    "type": "array",
                    "items": _subq_item_schema(include_evidence=True),
                }
            },
            "required": ["predictions"],
            "additionalProperties": False,
        }
        name = "clarity_exp3_evidence"
    elif exp_name == "exp5_judge":
        schema = {
            "type": "object",
            "properties": {
                "predictions": {
                    "type": "array",
                    "items": _subq_item_schema(include_evidence=True, include_judge_note=True),
                }
            },
            "required": ["predictions"],
            "additionalProperties": False,
        }
        name = "clarity_exp5_judge"
    elif exp_name == "exp6_multirole":
        if role_stage == "analyst":
            schema = {
                "type": "object",
                "properties": {
                    "requirements": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "q_idx": {"type": "integer", "minimum": 0},
                                "requested_info": {"type": "string"},
                                "expected_answer_form": {"type": "string"},
                            },
                            "required": ["q_idx", "requested_info", "expected_answer_form"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["requirements"],
                "additionalProperties": False,
            }
            name = "clarity_exp6_analyst"
        elif role_stage == "extractor":
            schema = {
                "type": "object",
                "properties": {
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "q_idx": {"type": "integer", "minimum": 0},
                                "answer_evidence_quote": {"type": "string"},
                                "missing_info": {"type": "string"},
                            },
                            "required": ["q_idx", "answer_evidence_quote", "missing_info"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["evidence"],
                "additionalProperties": False,
            }
            name = "clarity_exp6_extractor"
        elif role_stage == "judge":
            schema = {
                "type": "object",
                "properties": {
                    "predictions": {
                        "type": "array",
                        "items": _subq_item_schema(include_evidence=True, include_judge_note=True),
                    }
                },
                "required": ["predictions"],
                "additionalProperties": False,
            }
            name = "clarity_exp6_judge"
        else:
            raise ValueError(f"Unknown role_stage for exp6_multirole: {role_stage}")
    else:
        raise ValueError(f"Unknown exp_name: {exp_name}")

    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": schema,
        },
    }


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse JSON object from raw LLM output (stripping markdown fences if needed)."""
    txt = str(raw_text).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in response: {txt[:200]}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON root is not an object")
    return obj


def canonicalize_evasion(val: str) -> str:
    s = str(val).strip()
    if s in EVASION_LABELS:
        return s
    key = s.lower()
    if key in _EVASION_CANON_MAP:
        return _EVASION_CANON_MAP[key]
    raise ValueError(f"Unrecognized evasion_9class label: {val!r}")


def canonicalize_clarity(val: str) -> str:
    s = str(val).strip()
    if s in LABELS:
        return s
    key = s.lower()
    if key in _CLARITY_CANON_MAP:
        return _CLARITY_CANON_MAP[key]
    raise ValueError(f"Unrecognized clarity_3class label: {val!r}")


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip()).lower().strip("\"'`.,;:!?")


def check_quote_grounded(quote: str, interview_answer: str) -> bool:
    """Return True if quote is empty/explicitly-none or appears verbatim (ws-normalized) in answer."""
    q = str(quote or "").strip()
    if not q or q.lower() in {"none", "n/a", "no direct evidence", "not addressed", "missing"}:
        return True
    qn = _norm_ws(q)
    an = _norm_ws(interview_answer)
    if len(qn) < 4:
        return qn in an
    if qn in an:
        return True
    # Allow ellipsis-joined multi-span quotes
    parts = [p.strip() for p in re.split(r"\.\.\.|…", q) if len(_norm_ws(p)) >= 6]
    if len(parts) >= 2:
        return all(_norm_ws(p) in an for p in parts)
    return False


def validate_turn_predictions(
    payload: dict[str, Any],
    expected_q_count: int,
    interview_answer: str,
    require_evidence: bool = False,
) -> list[dict[str, Any]]:
    """Validate turn-level array output, enforce 9->3 projection, and flag quote grounding."""
    preds = payload.get("predictions")
    if not isinstance(preds, list):
        raise ValueError("Missing 'predictions' list")
    by_idx: dict[int, dict[str, Any]] = {}
    for item in preds:
        if not isinstance(item, dict):
            raise ValueError("Each prediction item must be an object")
        qi = int(item["q_idx"])
        ev9 = canonicalize_evasion(item["evasion_9class"])
        cl3_direct = canonicalize_clarity(item["clarity_3class"])
        cl3_mapped = EVASION_TO_CLARITY[ev9]
        rec: dict[str, Any] = {
            "q_idx": qi,
            "evasion_9class": ev9,
            "clarity_3class_direct": cl3_direct,
            "clarity_from_9class": cl3_mapped,
            "projection_match": bool(cl3_direct == cl3_mapped),
        }
        if require_evidence:
            quote = str(item.get("answer_evidence_quote", "")).strip()
            suff = str(item.get("evidence_sufficiency", "")).strip()
            if suff not in SUFFICIENCY_LEVELS:
                raise ValueError(f"Invalid evidence_sufficiency: {suff!r}")
            rec.update({
                "requested_info": str(item.get("requested_info", "")).strip(),
                "answer_evidence_quote": quote,
                "missing_info": str(item.get("missing_info", "")).strip(),
                "evidence_sufficiency": suff,
                "quote_grounded": check_quote_grounded(quote, interview_answer),
            })
        if "arbitration_reason" in item:
            rec["arbitration_reason"] = str(item.get("arbitration_reason", "")).strip()
        by_idx[qi] = rec

    missing = [i for i in range(expected_q_count) if i not in by_idx]
    if missing:
        raise ValueError(f"Missing q_idx entries: {missing} (expected 0..{expected_q_count - 1})")
    return [by_idx[i] for i in range(expected_q_count)]


def validate_single_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    ev9 = canonicalize_evasion(payload["evasion_9class"])
    cl3_direct = canonicalize_clarity(payload["clarity_3class"])
    cl3_mapped = EVASION_TO_CLARITY[ev9]
    return {
        "q_idx": 0,
        "evasion_9class": ev9,
        "clarity_3class_direct": cl3_direct,
        "clarity_from_9class": cl3_mapped,
        "projection_match": bool(cl3_direct == cl3_mapped),
    }
