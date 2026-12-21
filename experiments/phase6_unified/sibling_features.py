"""Feature builders for Phase 6: Base, clean Evidence (no projection_match), Same-Turn Sibling Relative Evidence, and strict derangement swapping."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))

from config_p6 import SUFFICIENCY_LEVELS, SUFFICIENCY_ORDINAL  # noqa: E402

_WORD_RE = re.compile(r"[a-z0-9]+")

BASE_FEATURE_NAMES = [
    "p_cr__ensemble_raw", "p_amb__ensemble_raw", "p_cnr__ensemble_raw",
    "p_cr__l3b_lr9to3", "p_amb__l3b_lr9to3", "p_cnr__l3b_lr9to3",
    "p_cr__deberta_ce9to3_pair", "p_amb__deberta_ce9to3_pair", "p_cnr__deberta_ce9to3_pair",
    "p_cr__roberta_ce3", "p_amb__roberta_ce3", "p_cnr__roberta_ce3",
    "entropy", "b9_vote_entropy", "b9_disagreement_rate",
    "turn_best_sent_collision", "neg_sem_exclusive_gap", "is_strict_multi",
]

SUFF_FEATURE_NAMES = [f"suff__{lv}" for lv in SUFFICIENCY_LEVELS]
NON_SUFF_FEATURE_NAMES = ["quote_grounded", "log1p_quote_words", "missing_info_empty"]
SIB_EVID_FEATURE_NAMES = [
    "sib_suff_rank_norm",
    "sib_suff_gap_to_max",
    "sib_suff_std_in_turn",
    "sib_quote_max_jaccard",
    "sib_quote_exclusivity",
    "sib_quote_exact_collision",
    "sib_ml_cr_gap_to_max",
]
SIB_QUOTE_ONLY_FEATURE_NAMES = [
    "sib_quote_max_jaccard",
    "sib_quote_exclusivity",
    "sib_quote_exact_collision",
    "sib_ml_cr_gap_to_max",
]


def _quote_norm(val: object) -> str:
    s = "" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val).strip()
    if s.upper() in {"", "NONE", "N/A"}:
        return ""
    return " ".join(_WORD_RE.findall(s.lower()))


def _quote_tokens(norm_s: str) -> set[str]:
    return set(norm_s.split()) if norm_s else set()


def build_base_features(df: pd.DataFrame, sigs: dict[str, np.ndarray]) -> np.ndarray:
    """Exact Phase 5 18-dim base ML/Encoder + uncertainty features (strictly zero-GT)."""
    p_ens = df[["p_cr__ensemble_raw", "p_amb__ensemble_raw", "p_cnr__ensemble_raw"]].to_numpy(float)
    p_l3b = df[["p_cr__l3b_lr9to3", "p_amb__l3b_lr9to3", "p_cnr__l3b_lr9to3"]].to_numpy(float)
    p_deb = df[["p_cr__deberta_ce9to3_pair", "p_amb__deberta_ce9to3_pair", "p_cnr__deberta_ce9to3_pair"]].to_numpy(float)
    p_rob = df[["p_cr__roberta_ce3", "p_amb__roberta_ce3", "p_cnr__roberta_ce3"]].to_numpy(float)
    extra = np.column_stack([
        sigs["entropy"],
        sigs["b9_vote_entropy"],
        sigs["b9_disagreement_rate"],
        sigs["turn_best_sent_collision"],
        sigs["neg_sem_exclusive_gap"],
        sigs["is_strict_multi"],
    ])
    return np.nan_to_num(np.hstack([p_ens, p_l3b, p_deb, p_rob, extra]), nan=0.0, posinf=0.0, neginf=0.0)


def build_evidence_features_clean(evid_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Clean LLM structured evidence features (DROPS constant projection_match!).

    Returns (X_suff [N, 4], X_non_suff [N, 3]).
    """
    suff_vals = evid_df["evidence_sufficiency"].astype(str).to_numpy()
    X_suff = np.column_stack([(suff_vals == lv).astype(np.float64) for lv in SUFFICIENCY_LEVELS])
    qg = evid_df["quote_grounded"].astype(np.float64).to_numpy()
    q_len = evid_df["answer_evidence_quote"].fillna("").astype(str).map(
        lambda s: 0.0 if s.strip().upper() in {"", "NONE", "N/A"} else float(np.log1p(len(s.split())))
    ).to_numpy(np.float64)
    m_empty = evid_df["missing_info"].fillna("").astype(str).map(
        lambda s: float(s.strip().lower() in {"", "none", "n/a", "no"})
    ).to_numpy(np.float64)
    X_non_suff = np.column_stack([qg, q_len, m_empty])
    return (
        np.nan_to_num(X_suff, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(X_non_suff, nan=0.0, posinf=0.0, neginf=0.0),
    )


def build_sibling_relative_evidence(
    df: pd.DataFrame,
    evid_df: pd.DataFrame,
    p_base_cr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 7 edge-case-safe Same-Turn Relative Sibling Evidence features (zero GT).

    Returns (X_sib_evid [N, 7], X_sib_quote_only [N, 4]).
    """
    n = len(df)
    assert len(evid_df) == n and len(p_base_cr) == n
    turns = df["turn_key"].astype(str).to_numpy()
    suff_scores = np.array(
        [SUFFICIENCY_ORDINAL.get(str(v), 1.0) for v in evid_df["evidence_sufficiency"]],
        dtype=np.float64,
    )
    q_norms = [_quote_norm(v) for v in evid_df["answer_evidence_quote"]]
    q_toks = [_quote_tokens(qn) for qn in q_norms]
    p_cr = np.asarray(p_base_cr, dtype=np.float64)

    out = np.zeros((n, 7), dtype=np.float64)
    groups: dict[str, list[int]] = {}
    for idx, tk in enumerate(turns):
        groups.setdefault(tk, []).append(idx)

    for idxs in groups.values():
        m = len(idxs)
        if m == 1:
            i = idxs[0]
            out[i, 0] = 0.0  # sib_suff_rank_norm
            out[i, 1] = 0.0  # sib_suff_gap_to_max
            out[i, 2] = 0.0  # sib_suff_std_in_turn
            out[i, 3] = 0.0  # sib_quote_max_jaccard
            out[i, 4] = 1.0 if len(q_toks[i]) > 0 else 0.0  # sib_quote_exclusivity
            out[i, 5] = 0.0  # sib_quote_exact_collision
            out[i, 6] = 0.0  # sib_ml_cr_gap_to_max
            continue

        s_vals = suff_scores[idxs]
        ranks = rankdata(s_vals, method="average")
        rank_norm = (ranks - 1.0) / (m - 1.0)
        s_max = float(np.max(s_vals))
        s_std = float(np.std(s_vals))
        cr_max = float(np.max(p_cr[idxs]))

        for pos, i in enumerate(idxs):
            out[i, 0] = float(rank_norm[pos])
            out[i, 1] = s_max - float(suff_scores[i])
            out[i, 2] = s_std
            wi = q_toks[i]
            qi = q_norms[i]
            union_other: set[str] = set()
            max_jacc = 0.0
            exact_coll = 0.0
            for j in idxs:
                if j == i:
                    continue
                wj = q_toks[j]
                union_other |= wj
                if wi and wj:
                    jacc = len(wi & wj) / float(len(wi | wj))
                    if jacc > max_jacc:
                        max_jacc = jacc
                if qi and qi == q_norms[j]:
                    exact_coll = 1.0
            out[i, 3] = max_jacc
            out[i, 4] = float(len(wi - union_other)) / float(len(wi)) if wi else 0.0
            out[i, 5] = exact_coll
            out[i, 6] = cr_max - float(p_cr[i])

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    # Quote-only subset: indices [3, 4, 5, 6] (ZERO evidence_sufficiency information!)
    return out, out[:, [3, 4, 5, 6]].copy()


def build_sibling_swap_perm(turn_keys: np.ndarray) -> np.ndarray:
    """Cyclic derangement i -> (i + 1) % m strictly within every multi-subQ turn (m >= 2).

    m == 1 turns map to themselves. Raises if any m >= 2 row maps to itself.
    """
    n = len(turn_keys)
    perm = np.arange(n, dtype=int)
    groups: dict[str, list[int]] = {}
    for idx, tk in enumerate(turn_keys):
        groups.setdefault(str(tk), []).append(idx)
    for idxs in groups.values():
        m = len(idxs)
        if m >= 2:
            for pos in range(m):
                src = idxs[(pos + 1) % m]
                perm[idxs[pos]] = src
                assert perm[idxs[pos]] != idxs[pos]
    return perm


def swap_evid_df_within_turns(evid_df: pd.DataFrame, turn_keys: np.ndarray) -> pd.DataFrame:
    """Return a copy of evid_df with sub-question evidence rows cyclically deranged within m>=2 turns."""
    perm = build_sibling_swap_perm(turn_keys)
    swapped = evid_df.iloc[perm].copy().reset_index(drop=True)
    # Keep original row_idx for alignment checks while evidence payload comes from sibling
    swapped["row_idx"] = evid_df["row_idx"].to_numpy()
    return swapped
