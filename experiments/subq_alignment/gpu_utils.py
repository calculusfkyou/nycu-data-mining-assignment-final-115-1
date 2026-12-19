"""Zero-sklearn shared utilities for GPU scripts in experiments/subq_alignment."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION_LABELS = [
    "Explicit",
    "Dodging",
    "Implicit",
    "General",
    "Deflection",
    "Declining to answer",
    "Claims ignorance",
    "Clarification",
    "Partial/half-answer",
]
EVASION_TO_CLARITY = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent",
    "Implicit": "Ambivalent",
    "General": "Ambivalent",
    "Deflection": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}

SPEAKER_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"THE\s+PRESIDENT\.|"
    r"The\s+President\.|"
    r"PRESIDENT:|"
    r"President\s+[^\W\d_]+(?:\s+[^\W\d_]+)?\.|"
    r"Vice\s+President(?:\s+[^\W\d_]+)?\.|"
    r"Prime\s+Minister(?:\s+[^\W\d_]+)?\.|"
    r"Secretary\s+[^\W\d_]+\.|"
    r"Q\.|A\."
    r")\s*"
)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def clean_eval_answer(s: str) -> str:
    text = str(s or "").replace("\r\n", " ").replace("\n", " ")
    text = SPEAKER_PREFIX_RE.sub("", text, count=1)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(s: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", str(s or "").strip()) if p.strip()]
    return parts if parts else ([str(s).strip()] if str(s or "").strip() else [])


def load_datasets(data_dir: Path = Path("data")) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(data_dir / "train.csv", keep_default_na=False)
    dev = pd.read_csv(data_dir / "dev.csv", keep_default_na=False)
    ev = pd.read_csv(data_dir / "eval.csv", keep_default_na=False)
    ev["interview_answer_raw"] = ev["interview_answer"]
    ev["interview_answer"] = ev["interview_answer"].map(clean_eval_answer)
    ev["interview_question_raw"] = ev["interview_question"]
    ev["interview_question"] = ev["interview_question"].map(clean_eval_answer)
    return train, dev, ev


def annotate_turns(df: pd.DataFrame, labeled: bool = True) -> pd.DataFrame:
    d = df.copy()
    d["url_key"] = d["url"].map(norm_text)
    d["answer_key"] = d["interview_answer"].map(norm_text)
    d["question_key"] = d["question"].map(norm_text)
    d["turn_key"] = d["url_key"] + "\x01" + d["interview_question"].map(norm_text) + "\x01" + d["answer_key"]

    groups = d.groupby("turn_key", sort=False)
    n = groups["question_key"].transform("size")
    unique = groups["question_key"].transform("nunique")
    d["turn_size"] = n
    d["multirow"] = n.gt(1)
    d["multiquestion"] = unique.gt(1)
    d["no_repeats"] = d["multiquestion"] & n.eq(unique)
    if labeled:
        d["mixed"] = groups["clarity_label"].transform("nunique").gt(1)
        d["strict_mixed"] = d["no_repeats"] & d["mixed"]
        d["strict_same"] = d["no_repeats"] & ~d["mixed"]
        d["strict_mixed_two"] = d["strict_mixed"] & n.eq(2)
    return d


def load_folds(path: Path = Path("outputs/handoff/folds_url_5fold.csv")) -> np.ndarray:
    f = pd.read_csv(path).sort_values("row_idx").reset_index(drop=True)
    return f["fold"].to_numpy()


def evaluate_turn_diagnostics(df_annotated: pd.DataFrame, preds: np.ndarray) -> dict:
    """Compute strict_mixed, strict_mixed_two, strict_same turn diagnostics."""
    out = {}
    y = df_annotated["clarity_label"].to_numpy()
    pred_s = pd.Series(preds, index=df_annotated.index)
    y_s = pd.Series(y, index=df_annotated.index)
    for subset in ["strict_mixed", "strict_mixed_two", "strict_same"]:
        ix = df_annotated[subset]
        keys = df_annotated.loc[ix, "turn_key"]
        ys = y_s.loc[ix]
        ps = pred_s.loc[ix]
        correct = ys.eq(ps)
        n_turn = int(keys.nunique())
        full = int(correct.groupby(keys).all().sum()) if n_turn else 0
        varied = int(ps.groupby(keys).nunique().gt(1).sum()) if n_turn else 0
        expected = (
            sum((ys.eq(lab) * ps.eq(lab).groupby(keys).transform("mean")).sum() for lab in LABELS)
            / max(len(ys), 1)
        )
        out[subset] = {
            "turns": n_turn,
            "rows": int(len(ys)),
            "exact_turns": full,
            "exact_rate": float(full / n_turn) if n_turn else 0.0,
            "varied_turns": varied,
            "constant_turns": int(n_turn - varied),
            "false_divergence_rate": float(varied / n_turn) if n_turn else 0.0,
            "row_acc": float(correct.mean()) if len(ys) else 0.0,
            "alignment_delta": float(correct.mean() - expected) if len(ys) else 0.0,
        }
    return out


def score_predictions(df_annotated: pd.DataFrame, preds: np.ndarray) -> dict:
    y = df_annotated["clarity_label"].to_numpy()
    per_class = {}
    for lab in LABELS:
        tp = int(((y == lab) & (preds == lab)).sum())
        fp = int(((y != lab) & (preds == lab)).sum())
        fn = int(((y == lab) & (preds != lab)).sum())
        denom = 2 * tp + fp + fn
        per_class[lab] = float(2 * tp / denom) if denom > 0 else 0.0
    macro_f1 = float(np.mean([per_class[lab] for lab in LABELS]))
    acc = float((y == preds).mean())
    turns = evaluate_turn_diagnostics(df_annotated, preds)
    return {
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class_f1": per_class,
        "turns": turns,
    }
