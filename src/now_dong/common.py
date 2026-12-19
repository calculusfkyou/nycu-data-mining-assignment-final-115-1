"""Shared utilities for EDA-now-dong: data loading, turn diagnostics, and feature engineering."""
from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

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

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "of", "at", "by", "for",
    "to", "from", "in", "on", "out", "off", "over", "under", "into", "about", "as",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "must",
    "can", "shall", "that", "this", "these", "those", "it", "its", "they", "them",
    "their", "he", "she", "him", "her", "his", "we", "us", "our", "you", "your",
    "i", "me", "my", "who", "what", "which", "when", "where", "why", "how", "not",
    "no", "yes", "so", "than", "too", "very", "just", "now", "then", "there", "here",
    "all", "any", "some", "more", "most", "other", "such", "also", "up", "down",
}


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def clean_eval_answer(s: str) -> str:
    text = str(s or "").replace("\r\n", " ").replace("\n", " ")
    text = SPEAKER_PREFIX_RE.sub("", text, count=1)
    return re.sub(r"\s+", " ", text).strip()


def simple_words(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", str(s or "").lower())


def content_words(s: str) -> list[str]:
    return [w for w in simple_words(s) if w not in STOPWORDS and len(w) > 1]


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


def gzip_len(s: str) -> int:
    b = str(s or "").encode("utf-8", errors="ignore")
    if not b:
        return 0
    return len(gzip.compress(b, compresslevel=6))


def gzip_ncd(a: str, b: str) -> float:
    ca = gzip_len(a)
    cb = gzip_len(b)
    if ca == 0 or cb == 0:
        return 1.0
    cab = gzip_len(f"{a}\n{b}")
    return (cab - min(ca, cb)) / max(ca, cb)


def monroe_log_odds(
    docs: list[list[str]],
    labels: np.ndarray,
    target_label: str,
    alpha0: float = 100.0,
    min_count: int = 5,
) -> list[dict]:
    """Monroe et al. (2008) Fightin' Words smoothed log-odds z-score."""
    bg = Counter()
    c_pos = Counter()
    c_neg = Counter()
    for toks, lab in zip(docs, labels):
        uniq = set(toks)
        bg.update(uniq)
        if lab == target_label:
            c_pos.update(uniq)
        else:
            c_neg.update(uniq)

    total_bg = sum(bg.values())
    n_pos = sum(c_pos.values())
    n_neg = sum(c_neg.values())
    if total_bg == 0 or n_pos == 0 or n_neg == 0:
        return []

    rows = []
    for w, tot in bg.items():
        if tot < min_count:
            continue
        aw = alpha0 * (tot / total_bg)
        yi = c_pos[w]
        yj = c_neg[w]
        denom_i = n_pos + alpha0 - (yi + aw)
        denom_j = n_neg + alpha0 - (yj + aw)
        if denom_i <= 0 or denom_j <= 0:
            continue
        delta = math.log((yi + aw) / denom_i) - math.log((yj + aw) / denom_j)
        var = 1.0 / (yi + aw) + 1.0 / (yj + aw)
        z = delta / math.sqrt(var)
        rows.append({
            "token": w,
            "z": float(z),
            "log_odds": float(delta),
            "pos_docs": int(yi),
            "neg_docs": int(yj),
            "pos_rate": float(yi / max((labels == target_label).sum(), 1)),
            "neg_rate": float(yj / max((labels != target_label).sum(), 1)),
        })
    rows.sort(key=lambda r: r["z"], reverse=True)
    return rows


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
    macro_f1 = float(f1_score(y, preds, labels=LABELS, average="macro", zero_division=0))
    per_class = {
        lab: float(val)
        for lab, val in zip(LABELS, f1_score(y, preds, labels=LABELS, average=None, zero_division=0))
    }
    acc = float((y == preds).mean())
    turns = evaluate_turn_diagnostics(df_annotated, preds)
    return {
        "macro_f1": macro_f1,
        "accuracy": acc,
        "per_class_f1": per_class,
        "turns": turns,
    }


def paired_url_bootstrap(
    df_annotated: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """5,000-URL paired bootstrap CI for Macro-F1(A) - Macro-F1(B)."""
    rng = np.random.default_rng(seed)
    y = df_annotated["clarity_label"].to_numpy()
    urls = df_annotated["url_key"].to_numpy()
    uniq_urls, inv = np.unique(urls, return_inverse=True)
    n_u = len(uniq_urls)

    # Pre-group row indices per URL for fast bootstrap
    url_rows = [np.where(inv == i)[0] for i in range(n_u)]
    y_num = np.array([LABELS.index(v) for v in y], dtype=np.int32)
    a_num = np.array([LABELS.index(v) for v in pred_a], dtype=np.int32)
    b_num = np.array([LABELS.index(v) for v in pred_b], dtype=np.int32)

    # Confusion counts per URL: shape (n_u, 3, 3) -> [true, pred]
    ca = np.zeros((n_u, 3, 3), dtype=np.int32)
    cb = np.zeros((n_u, 3, 3), dtype=np.int32)
    for u_idx, r_idx in enumerate(url_rows):
        np.add.at(ca[u_idx], (y_num[r_idx], a_num[r_idx]), 1)
        np.add.at(cb[u_idx], (y_num[r_idx], b_num[r_idx]), 1)

    def macro_from_cm(cm: np.ndarray) -> np.ndarray:
        # cm shape: (n_boot, 3, 3)
        tp = np.diagonal(cm, axis1=1, axis2=2)
        fp = cm.sum(axis=1) - tp
        fn = cm.sum(axis=2) - tp
        denom = 2 * tp + fp + fn
        f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
        return f1.mean(axis=1)

    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    # Sum in chunks to keep memory tiny
    deltas = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 500):
        end = min(start + 500, n_boot)
        sub = idx[start:end]
        cm_a = ca[sub].sum(axis=1)
        cm_b = cb[sub].sum(axis=1)
        deltas[start:end] = macro_from_cm(cm_a) - macro_from_cm(cm_b)

    obs = float(
        f1_score(y, pred_a, labels=LABELS, average="macro")
        - f1_score(y, pred_b, labels=LABELS, average="macro")
    )
    return {
        "delta": obs,
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_le_zero": float((deltas <= 0).mean()),
    }


def locate_question_in_interview(q: str, iq: str) -> tuple[float, float]:
    """Return (relative_char_pos 0..1, exact_match 0/1) of question inside interview_question."""
    qn = norm_text(q)
    iqn = norm_text(iq)
    if not qn or not iqn:
        return 0.5, 0.0
    pos = iqn.find(qn)
    if pos >= 0:
        return pos / max(len(iqn) - len(qn), 1), 1.0
    # Fallback: sliding window by content words
    q_cw = set(content_words(qn))
    if not q_cw:
        return 0.5, 0.0
    sents = split_sentences(iqn)
    best_j, best_sim = 0, -1.0
    for j, s in enumerate(sents):
        s_cw = set(content_words(s))
        sim = len(q_cw & s_cw) / max(len(q_cw | s_cw), 1)
        if sim > best_sim:
            best_sim = sim
            best_j = j
    return best_j / max(len(sents) - 1, 1), 0.0


def extract_now_dong_features(df_annotated: pd.DataFrame) -> pd.DataFrame:
    """Extract all H1-H12 + H14 engineered features using ONLY allowed inputs."""
    n = len(df_annotated)
    rows = []

    q_list = df_annotated["question"].astype(str).tolist()
    a_list = df_annotated["interview_answer"].astype(str).tolist()
    iq_list = df_annotated["interview_question"].astype(str).tolist()

    # Regexes compiled once
    re_hesit = re.compile(r"\b(?:uh|um|er|ah|you know|i mean|sort of|kind of)\b", re.I)
    re_bracket = re.compile(r"\[[^\]]+\]|\([^\)]*(?:inaudible|laughter|applause|crosstalk)[^\)]*\)", re.I)
    re_wrapper = re.compile(r"^\s*(?:inquiring|asking|questioning|whether|how|why|what|if)\b", re.I)
    re_hedge = re.compile(r"\b(?:would|could|might|may|should|hope|try|trying|think|believe|probably|perhaps|maybe|possible|possibly|hopefully)\b", re.I)
    re_certain = re.compile(r"\b(?:will|did|have|has|had|am|is|are|was|were|definitely|certainly|absolutely)\b", re.I)
    re_i = re.compile(r"\b(?:i|me|my|mine|myself)\b", re.I)
    re_we = re.compile(r"\b(?:we|us|our|ours|ourselves)\b", re.I)
    re_they = re.compile(r"\b(?:they|them|their|theirs|themselves)\b", re.I)
    re_you = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)
    re_eject = re.compile(r"\b(?:thank you|thanks|next question|move on|go ahead)\b", re.I)
    re_nonreply_phrase = re.compile(
        r"\b(?:don't know|do not know|no comment|can't comment|cannot comment|won't comment|will not comment|"
        r"not going to|haven't seen|have not seen|not familiar|not aware|what do you mean|clarify|which one)\b",
        re.I,
    )
    re_yesno_start = re.compile(r"^\s*(?:yes|no|yeah|nope|sure|absolutely|definitely|correct|right|of course)\b", re.I)
    re_evade_start = re.compile(r"^\s*(?:well|look|listen|first|you know|let me|i think|i mean)\b", re.I)
    re_nonreply_start = re.compile(r"^\s*(?:i don't|i do not|i can't|i cannot|i'm not|i am not|no comment|what|which|who)\b", re.I)
    re_time_word = re.compile(r"\b(?:today|tomorrow|yesterday|week|month|year|years|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|soon|already|never|always|19\d\d|20\d\d)\b", re.I)
    re_negation = re.compile(r"\b(?:no|not|never|n't|none|neither|nothing)\b", re.I)

    for q, a, iq in zip(q_list, a_list, iq_list):
        q_s = q.strip()
        a_s = a.strip()
        iq_s = iq.strip()

        qw = simple_words(q_s)
        aw = simple_words(a_s)
        iqw = simple_words(iq_s)
        qcw = set(content_words(q_s))
        acw = set(content_words(a_s))
        sents = split_sentences(a_s)

        len_q = max(len(qw), 1)
        len_a = max(len(aw), 1)
        len_iq = max(len(iqw), 1)

        # H1: Uno-Reverse ?
        a_qmarks = a_s.count("?")
        a_qmark_density = a_qmarks / len_a * 100.0
        a_first_sent_q = float("?" in sents[0]) if sents else 0.0
        a_last_sent_q = float("?" in sents[-1]) if sents else 0.0

        # H2: Stutter / Dash Panic
        a_dashes = a_s.count("--") + a_s.count("—")
        a_dash_density = a_dashes / len_a * 100.0
        a_ellipsis = a_s.count("...")
        a_hesit = len(re_hesit.findall(a_s))
        a_hesit_density = a_hesit / len_a * 100.0
        a_excl = a_s.count("!")
        a_commas_per_word = a_s.count(",") / len_a

        # H3: Stage directions
        a_brackets = len(re_bracket.findall(a_s))
        a_has_inaudible = float("inaudible" in a_s.lower())
        a_has_laughter = float("laughter" in a_s.lower())

        # H4: Ghost Prompt & Question wrapper
        q_leading_ws = float(len(q) > 0 and q[0].isspace())
        q_starts_inquiring = float(bool(re.match(r"^\s*inquiring\b", q_s, re.I)))
        q_starts_wrapper = float(bool(re_wrapper.match(q_s)))
        q_ends_qmark = float(q_s.endswith("?"))
        q_ends_period = float(q_s.endswith("."))
        rel_pos, q_exact_in_iq = locate_question_in_interview(q_s, iq_s)

        # H5: First-N-Words Oracle
        first_15 = " ".join(aw[:15])
        last_15 = " ".join(aw[-15:])
        a_starts_yesno = float(bool(re_yesno_start.match(a_s)))
        a_starts_evade = float(bool(re_evade_start.match(a_s)))
        a_starts_nonreply = float(bool(re_nonreply_start.match(a_s)))
        a_starts_well = float(len(aw) > 0 and aw[0] == "well")
        a_starts_look = float(len(aw) > 0 and aw[0] == "look")
        a_starts_yes = float(len(aw) > 0 and aw[0] == "yes")
        a_starts_no = float(len(aw) > 0 and aw[0] == "no")
        a_starts_i = float(len(aw) > 0 and aw[0] == "i")

        # H7: Pronoun Blame-Shift
        n_i = len(re_i.findall(a_s))
        n_we = len(re_we.findall(a_s))
        n_they = len(re_they.findall(a_s))
        n_you = len(re_you.findall(a_s))
        i_rate = n_i / len_a
        we_rate = n_we / len_a
        they_rate = n_they / len_a
        you_rate = n_you / len_a
        i_vs_we = (n_i + 1.0) / (n_we + 1.0)

        # H8: Ejection Seat & Non-Reply Phrases
        a_eject_total = len(re_eject.findall(a_s))
        a_eject_last15 = len(re_eject.findall(last_15))
        a_nonreply_phrases = len(re_nonreply_phrase.findall(a_s))
        a_nonreply_first15 = len(re_nonreply_phrase.findall(first_15))

        # H9: Promise-Delivery Mismatch & Modal Hedges
        n_hedge = len(re_hedge.findall(a_s))
        n_certain = len(re_certain.findall(a_s))
        hedge_rate = n_hedge / len_a * 100.0
        certain_rate = n_certain / len_a * 100.0
        hedge_vs_certain = (n_hedge + 1.0) / (n_certain + 1.0)

        q_low = q_s.lower()
        q_is_when = float(bool(re.search(r"\b(?:when|what time|what year|how long|how soon)\b", q_low)))
        q_is_howmany = float(bool(re.search(r"\b(?:how many|how much|what percent|what number)\b", q_low)))
        q_is_why = float(bool(re.search(r"\bwhy\b", q_low)))
        q_is_yesno = float(bool(re.match(r"^(?:do|does|did|is|are|was|were|will|would|can|could|have|has|had|should)\b", q_low)))

        a_has_digit = float(bool(re.search(r"\d", a_s)))
        a_digit_count = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", a_s))
        a_time_count = len(re_time_word.findall(a_s))
        a_neg_count = len(re_negation.findall(a_s))
        mismatch_when = q_is_when * float(a_time_count == 0)
        mismatch_howmany = q_is_howmany * float(a_digit_count == 0)
        match_yesno_polarity = q_is_yesno * float(a_starts_yesno or a_neg_count > 0)

        # H10: Gzip BS Detector & NCD
        gz_a = gzip_len(a_s)
        gz_q = gzip_len(q_s)
        gz_ratio_a = gz_a / max(len(a_s.encode("utf-8")), 1)
        gz_ratio_q = gz_q / max(len(q_s.encode("utf-8")), 1)
        ncd_qa = gzip_ncd(q_s, a_s)
        # Sentence-level min NCD & max content overlap
        sent_ncds = [gzip_ncd(q_s, s) for s in sents[:25]]
        min_sent_ncd = min(sent_ncds) if sent_ncds else 1.0
        sent_overlaps = [
            len(qcw & set(content_words(s))) / max(len(qcw), 1)
            for s in sents[:25]
        ]
        max_sent_overlap = max(sent_overlaps) if sent_overlaps else 0.0
        argmax_sent_pos = (
            float(np.argmax(sent_overlaps)) / max(len(sent_overlaps) - 1, 1)
            if sent_overlaps else 0.5
        )

        # Overlap & Length basics
        cw_overlap = len(qcw & acw) / max(len(qcw), 1)
        cw_jaccard = len(qcw & acw) / max(len(qcw | acw), 1)
        all_overlap = len(set(qw) & set(aw)) / len_q
        all_jaccard = len(set(qw) & set(aw)) / max(len(set(qw) | set(aw)), 1)
        first15_cw_overlap = len(qcw & set(content_words(first_15))) / max(len(qcw), 1)
        last15_cw_overlap = len(qcw & set(content_words(last_15))) / max(len(qcw), 1)

        # H14: Reporter Rambling & Filibuster
        iq_qmarks = iq_s.count("?")
        filibuster_ratio = len_a / len_iq
        q_share_of_iq = len_q / len_iq

        # TTR (type-token ratio)
        ttr_a = len(set(aw)) / len_a
        cap_words_a = sum(1 for tok in a_s.split() if len(tok) > 1 and tok[0].isupper()) / len_a

        rows.append({
            "len_q": len(qw),
            "len_a": len(aw),
            "len_iq": len(iqw),
            "log_len_a": math.log1p(len(aw)),
            "len_ratio_aq": len_a / len_q,
            "n_sents_a": len(sents),
            "a_qmarks": a_qmarks,
            "a_qmark_density": a_qmark_density,
            "a_first_sent_q": a_first_sent_q,
            "a_last_sent_q": a_last_sent_q,
            "a_dashes": a_dashes,
            "a_dash_density": a_dash_density,
            "a_ellipsis": a_ellipsis,
            "a_hesit": a_hesit,
            "a_hesit_density": a_hesit_density,
            "a_excl": a_excl,
            "a_commas_per_word": a_commas_per_word,
            "a_brackets": a_brackets,
            "a_has_inaudible": a_has_inaudible,
            "a_has_laughter": a_has_laughter,
            "q_leading_ws": q_leading_ws,
            "q_starts_inquiring": q_starts_inquiring,
            "q_starts_wrapper": q_starts_wrapper,
            "q_ends_qmark": q_ends_qmark,
            "q_ends_period": q_ends_period,
            "q_rel_pos_in_iq": rel_pos,
            "q_exact_in_iq": q_exact_in_iq,
            "a_starts_yesno": a_starts_yesno,
            "a_starts_evade": a_starts_evade,
            "a_starts_nonreply": a_starts_nonreply,
            "a_starts_well": a_starts_well,
            "a_starts_look": a_starts_look,
            "a_starts_yes": a_starts_yes,
            "a_starts_no": a_starts_no,
            "a_starts_i": a_starts_i,
            "i_rate": i_rate,
            "we_rate": we_rate,
            "they_rate": they_rate,
            "you_rate": you_rate,
            "i_vs_we": i_vs_we,
            "a_eject_total": a_eject_total,
            "a_eject_last15": a_eject_last15,
            "a_nonreply_phrases": a_nonreply_phrases,
            "a_nonreply_first15": a_nonreply_first15,
            "hedge_rate": hedge_rate,
            "certain_rate": certain_rate,
            "hedge_vs_certain": hedge_vs_certain,
            "q_is_when": q_is_when,
            "q_is_howmany": q_is_howmany,
            "q_is_why": q_is_why,
            "q_is_yesno": q_is_yesno,
            "a_has_digit": a_has_digit,
            "a_digit_count": a_digit_count,
            "a_time_count": a_time_count,
            "a_neg_count": a_neg_count,
            "mismatch_when": mismatch_when,
            "mismatch_howmany": mismatch_howmany,
            "match_yesno_polarity": match_yesno_polarity,
            "gz_ratio_a": gz_ratio_a,
            "gz_ratio_q": gz_ratio_q,
            "ncd_qa": ncd_qa,
            "min_sent_ncd": min_sent_ncd,
            "max_sent_overlap": max_sent_overlap,
            "argmax_sent_pos": argmax_sent_pos,
            "cw_overlap": cw_overlap,
            "cw_jaccard": cw_jaccard,
            "all_overlap": all_overlap,
            "all_jaccard": all_jaccard,
            "first15_cw_overlap": first15_cw_overlap,
            "last15_cw_overlap": last15_cw_overlap,
            "iq_qmarks": iq_qmarks,
            "filibuster_ratio": filibuster_ratio,
            "q_share_of_iq": q_share_of_iq,
            "ttr_a": ttr_a,
            "cap_words_a": cap_words_a,
            "turn_size": int(df_annotated["turn_size"].iloc[len(rows)]),
        })

    feat = pd.DataFrame(rows, index=df_annotated.index)

    # H12: Sibling Subquestion Hunger Games (purely within-turn, zero label info)
    turn_keys = df_annotated["turn_key"]
    for col in ["cw_overlap", "cw_jaccard", "max_sent_overlap", "ncd_qa", "min_sent_ncd", "len_q", "q_rel_pos_in_iq"]:
        grp = feat[col].groupby(turn_keys)
        if "ncd" in col:
            # lower NCD = closer match
            best = grp.transform("min")
            mean = grp.transform("mean")
            feat[f"{col}_vs_turn_best"] = feat[col] - best
            feat[f"{col}_vs_turn_mean"] = feat[col] - mean
            feat[f"{col}_rank_in_turn"] = grp.rank(ascending=True, method="min")
            feat[f"{col}_is_turn_winner"] = (feat[col] == best).astype(float)
        else:
            best = grp.transform("max")
            mean = grp.transform("mean")
            feat[f"{col}_vs_turn_best"] = feat[col] - best
            feat[f"{col}_vs_turn_mean"] = feat[col] - mean
            feat[f"{col}_rank_in_turn"] = grp.rank(ascending=False, method="min")
            feat[f"{col}_is_turn_winner"] = (feat[col] == best).astype(float)

    return feat
