"""Shared utilities for CLARITY Phase 4: Error Mining & Pre-LLM Architecture Discovery."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EXT_CACHE_DIR = DATA_DIR / "external_cache"
SUBQ_OUT_DIR = ROOT / "outputs" / "subq_alignment"
SUBQ_CACHE_DIR = SUBQ_OUT_DIR / "cache"
OUT_DIR = ROOT / "outputs" / "error_mining"
LOCAL_CACHE_DIR = OUT_DIR / "local_cache"
FIG_DIR = OUT_DIR / "figures"

sys.path.insert(0, str(ROOT / "src" / "now_dong"))
import common as nd  # noqa: E402

LABELS = nd.LABELS  # ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}
EVASION_LABELS = nd.EVASION_LABELS
EVASION_TO_CLARITY = nd.EVASION_TO_CLARITY

# Canonical 9 base internal Layer-1 models (no derived ensembles, no double-counting)
BASE9_MODELS = [
    "l2_lgbm",
    "l3a_lr3",
    "l3b_lr9to3",
    "roberta_ce3",
    "roberta_ce9to3",
    "roberta_ce9to3_pair",
    "roberta_ev_ce9to3_pair",
    "deberta_ce3",
    "deberta_ce9to3_pair",
]

# Unified color palette by model family
FAMILY_COLORS = {
    "Trad_Baseline": "#94a3b8",
    "Trad_Linear": "#3b82f6",
    "Trad_Tree": "#1d4ed8",
    "RoBERTa_CE": "#0d9488",
    "RoBERTa_Pair": "#059669",
    "RoBERTa_Evidence": "#10b981",
    "DeBERTa_CE": "#d97706",
    "DeBERTa_Pair": "#f59e0b",
    "Ensemble_Fixed": "#6366f1",
    "Ensemble_Nested": "#4f46e5",
    "Ensemble_Gated": "#7c3aed",
    "External_Encoder": "#db2777",
    "External_LLM": "#dc2626",
    "External_LLM_Ensemble": "#991b1b",
    "Oracle": "#111827",
}

MODEL_FAMILY_MAP = {
    "majority": "Trad_Baseline",
    "q_only_tfidf": "Trad_Baseline",
    "a_only_tfidf": "Trad_Baseline",
    "qa_tfidf": "Trad_Baseline",
    "tfidf_basic": "Trad_Baseline",
    "tfidf_financial": "Trad_Baseline",
    "tfidf_adapted": "Trad_Baseline",
    "eda_roberta_ce3": "RoBERTa_CE",
    "l2_lgbm": "Trad_Tree",
    "l3a_lr3": "Trad_Linear",
    "l3b_lr9to3": "Trad_Linear",
    "roberta_ce3": "RoBERTa_CE",
    "roberta_ce9to3": "RoBERTa_CE",
    "roberta_ce9to3_pair": "RoBERTa_Pair",
    "roberta_ev_ce9to3_pair": "RoBERTa_Evidence",
    "deberta_ce3": "DeBERTa_CE",
    "deberta_ce9to3_pair": "DeBERTa_Pair",
    "trad3_nll_depth2": "Ensemble_Nested",
    "trad3_nll_outer_oof": "Ensemble_Nested",
    "ensemble_raw": "Ensemble_Fixed",
    "global_all7_nll": "Ensemble_Nested",
    "struct_routed_2route": "Ensemble_Nested",
    "struct_routed_3route": "Ensemble_Nested",
    "global_all7_softshrink": "Ensemble_Gated",
    "global_all7_softshrink_ranker": "Ensemble_Gated",
    "global_all7_classmult": "Ensemble_Nested",
    "global_all7_softshrink_classmult": "Ensemble_Gated",
    "ens_textbge_gate_only": "Ensemble_Gated",
    "ens_textbge_ranker_only": "Ensemble_Gated",
    "ens_textbge_gate_ranker": "Ensemble_Gated",
    "ens_semneural_gate_fullranker": "Ensemble_Gated",
    "clac_encoder_ens": "External_Encoder",
    "clac_prompt_ens": "External_LLM_Ensemble",
    "cse_uoi_s1": "External_LLM_Ensemble",
    "cse_uoi_s2": "External_LLM_Ensemble",
    "ext_grok": "External_LLM",
    "ext_gemini_cse": "External_LLM",
    "ext_gpt5": "External_LLM",
    "ext_gemini3_flash": "External_LLM",
    "ext_qwen3_235b": "External_LLM",
}

MODEL_DISPLAY = {
    "majority": "Majority",
    "q_only_tfidf": "Q-only TF-IDF",
    "a_only_tfidf": "A-only TF-IDF",
    "qa_tfidf": "QA TF-IDF",
    "tfidf_basic": "TF-IDF+Basic",
    "tfidf_financial": "TF-IDF+Fin",
    "tfidf_adapted": "TF-IDF+Adapt",
    "eda_roberta_ce3": "EDA RoBERTa CE3",
    "l2_lgbm": "L2 LGBM",
    "l3a_lr3": "L3a LR3",
    "l3b_lr9to3": "L3b LR9to3",
    "roberta_ce3": "RoBERTa CE3",
    "roberta_ce9to3": "RoBERTa CE9to3",
    "roberta_ce9to3_pair": "RoBERTa Pair",
    "roberta_ev_ce9to3_pair": "RoBERTa Ev-Pair",
    "deberta_ce3": "DeBERTa CE3",
    "deberta_ce9to3_pair": "DeBERTa Pair",
    "trad3_nll_depth2": "Trad3 NLL (D2)",
    "trad3_nll_outer_oof": "Trad3 NLL (OOF)",
    "ensemble_raw": "Ensemble Raw",
    "global_all7_nll": "Global All7 NLL",
    "struct_routed_2route": "StructRoute 2R",
    "struct_routed_3route": "StructRoute 3R",
    "global_all7_softshrink": "All7+SoftShrink",
    "global_all7_softshrink_ranker": "All7+SS+Ranker",
    "global_all7_classmult": "All7+ClassMult",
    "global_all7_softshrink_classmult": "All7+SS+CM",
    "ens_textbge_gate_only": "Ens+TBGE Gate",
    "ens_textbge_ranker_only": "Ens+TBGE Ranker",
    "ens_textbge_gate_ranker": "Ens+TBGE G+R",
    "ens_semneural_gate_fullranker": "Ens+SNG+FullR",
    "clac_encoder_ens": "CLaC Encoder",
    "clac_prompt_ens": "CLaC Prompt",
    "cse_uoi_s1": "CSE-UOI S1",
    "cse_uoi_s2": "CSE-UOI S2",
    "ext_grok": "Grok (CSE)",
    "ext_gemini_cse": "Gemini (CSE)",
    "ext_gpt5": "GPT-5 (CLaC)",
    "ext_gemini3_flash": "Gemini3-F (CLaC)",
    "ext_qwen3_235b": "Qwen3-235B (CLaC)",
}


def ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_core_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load annotated train/dev, metadata-only eval (no gold accessed), and URL 5-fold array."""
    train_raw, dev_raw, eval_raw = nd.load_datasets(DATA_DIR)
    # Drop any hypothetical gold columns from eval immediately so nothing can touch them
    for col in ["clarity_label", "evasion_label", "annotator1", "annotator2", "annotator3"]:
        if col in eval_raw.columns:
            eval_raw = eval_raw.drop(columns=[col])
    train = nd.annotate_turns(train_raw, labeled=True)
    dev = nd.annotate_turns(dev_raw, labeled=True)
    ev = nd.annotate_turns(eval_raw, labeled=False)
    folds = nd.load_folds(ROOT / "outputs" / "handoff" / "folds_url_5fold.csv")
    return train, dev, ev, folds


def y_to_idx(series_or_arr) -> np.ndarray:
    return np.array([LABEL_TO_IDX[str(v)] for v in series_or_arr], dtype=int)


def idx_to_label(arr: np.ndarray) -> np.ndarray:
    return np.array(LABELS, dtype=object)[arr]


def macro_f1_idx(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0))


def same_turn_breakdown(df_ann: pd.DataFrame, preds_idx: np.ndarray) -> dict:
    ix = df_ann["strict_same"].to_numpy()
    if ix.sum() == 0:
        return {"n": 0, "same_exact": 0, "same_const_wrong": 0, "same_false_div": 0}
    keys = df_ann.loc[ix, "turn_key"]
    y_sub = pd.Series(y_to_idx(df_ann["clarity_label"].to_numpy())[ix], index=keys.index)
    p_sub = pd.Series(preds_idx[ix], index=keys.index)
    n_turn = int(keys.nunique())
    varied = p_sub.groupby(keys).nunique().gt(1)
    all_corr = y_sub.eq(p_sub).groupby(keys).all()
    all_wrong = y_sub.ne(p_sub).groupby(keys).all()
    se = int((~varied & all_corr).sum())
    scw = int((~varied & all_wrong).sum())
    sfd = int(varied.sum())
    assert se + scw + sfd == n_turn
    return {"n": n_turn, "same_exact": se, "same_const_wrong": scw, "same_false_div": sfd}


def mixed_turn_breakdown(df_ann: pd.DataFrame, preds_idx: np.ndarray, col: str = "strict_mixed") -> dict:
    ix = df_ann[col].to_numpy()
    if ix.sum() == 0:
        return {"n": 0, "exact": 0, "failed_constant": 0, "failed_diverged": 0}
    keys = df_ann.loc[ix, "turn_key"]
    y_sub = pd.Series(y_to_idx(df_ann["clarity_label"].to_numpy())[ix], index=keys.index)
    p_sub = pd.Series(preds_idx[ix], index=keys.index)
    n_turn = int(keys.nunique())
    all_corr = y_sub.eq(p_sub).groupby(keys).all()
    varied = p_sub.groupby(keys).nunique().gt(1)
    exact = int(all_corr.sum())
    failed_const = int((~all_corr & ~varied).sum())
    failed_div = int((~all_corr & varied).sum())
    assert exact + failed_const + failed_div == n_turn
    return {"n": n_turn, "exact": exact, "failed_constant": failed_const, "failed_diverged": failed_div}


def entropy_rows(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    pc = np.clip(p, eps, 1.0)
    return -np.sum(pc * np.log(pc), axis=1)


def js_divergence_matrix(probs_list: list[np.ndarray], eps: float = 1e-12) -> np.ndarray:
    """Mean Jensen-Shannon divergence across M probability distributions per sample (base e, max=ln(M))."""
    stack = np.stack([np.clip(p, eps, 1.0) for p in probs_list], axis=0)  # (M, N, C)
    stack = stack / stack.sum(axis=-1, keepdims=True)
    m_bar = stack.mean(axis=0)  # (N, C)
    h_bar = -np.sum(m_bar * np.log(np.clip(m_bar, eps, 1.0)), axis=-1)
    h_each = -np.sum(stack * np.log(stack), axis=-1).mean(axis=0)
    return np.maximum(0.0, h_bar - h_each)


def url_bootstrap_macro_f1_diff(
    urls: np.ndarray,
    y_idx: np.ndarray,
    pa_idx: np.ndarray,
    pb_idx: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    uniq_u, inv = np.unique(urls, return_inverse=True)
    n_u = len(uniq_u)
    cm_a = np.zeros((n_u, 3, 3), dtype=np.float64)
    cm_b = np.zeros((n_u, 3, 3), dtype=np.float64)
    np.add.at(cm_a, (inv, y_idx, pa_idx), 1.0)
    np.add.at(cm_b, (inv, y_idx, pb_idx), 1.0)

    def _f1(cm: np.ndarray) -> np.ndarray:
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        fp = cm.sum(axis=-2) - tp
        fn = cm.sum(axis=-1) - tp
        den = 2.0 * tp + fp + fn
        return np.where(den > 0, 2.0 * tp / np.maximum(den, 1.0), 0.0).mean(axis=-1)

    obs = float(_f1(cm_a.sum(0)) - _f1(cm_b.sum(0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    diffs = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 500):
        e = min(s + 500, n_boot)
        sub = idx[s:e]
        diffs[s:e] = _f1(cm_a[sub].sum(axis=1)) - _f1(cm_b[sub].sum(axis=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def url_bootstrap_rate_diff(
    urls: np.ndarray,
    val_a: np.ndarray,
    val_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    va = np.asarray(val_a, dtype=np.float64)
    vb = np.asarray(val_b, dtype=np.float64)
    uniq_u, inv = np.unique(urls, return_inverse=True)
    n_u = len(uniq_u)
    cnt = np.bincount(inv, minlength=n_u).astype(np.float64)
    sa = np.bincount(inv, weights=va, minlength=n_u)
    sb = np.bincount(inv, weights=vb, minlength=n_u)
    obs = float(va.mean() - vb.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    diffs = (sa[idx].sum(axis=1) - sb[idx].sum(axis=1)) / np.maximum(cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def url_clustered_sign_flip_test(
    urls: np.ndarray,
    val_a: np.ndarray,
    val_b: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided URL-clustered sign-flip permutation test on mean(val_a - val_b)."""
    d = np.asarray(val_a, dtype=np.float64) - np.asarray(val_b, dtype=np.float64)
    uniq_u, inv = np.unique(urls, return_inverse=True)
    u_sums = np.bincount(inv, weights=d, minlength=len(uniq_u))
    nonzero = u_sums[u_sums != 0]
    if len(nonzero) == 0:
        return 1.0
    obs = abs(float(nonzero.sum()))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(nonzero)))
    perm_sums = np.abs(signs @ nonzero)
    return float((np.sum(perm_sums >= obs - 1e-12) + 1.0) / (n_perm + 1.0))


def exact_mcnemar(corr_a: np.ndarray, corr_b: np.ndarray) -> tuple[int, int, float]:
    a = np.asarray(corr_a, dtype=bool)
    b = np.asarray(corr_b, dtype=bool)
    a_only = int((a & ~b).sum())
    b_only = int((~a & b).sum())
    tot = a_only + b_only
    p = float(binomtest(a_only, tot, 0.5).pvalue) if tot > 0 else 1.0
    return a_only, b_only, p


def holm_bonferroni(pvals: list[float] | np.ndarray) -> list[float]:
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    if m == 0:
        return []
    order = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, (m - k) * arr[idx])
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def benjamini_hochberg(pvals: list[float] | np.ndarray) -> list[float]:
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    if m == 0:
        return []
    order = np.argsort(arr)[::-1]
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank_rev, idx in enumerate(order):
        rank = m - rank_rev
        val = min(1.0, arr[idx] * m / rank)
        running = min(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def risk_ratio_odds_ratio_ci(
    mask: np.ndarray,
    err: np.ndarray,
    urls: np.ndarray,
    n_boot: int = 3000,
    seed: int = 42,
) -> dict:
    """Compute conditional error rates, risk diff, RR, OR, URL-clustered bootstrap CI & sign-flip p."""
    m = np.asarray(mask, dtype=bool)
    e = np.asarray(err, dtype=np.float64)
    n1 = int(m.sum())
    n0 = int((~m).sum())
    if n1 == 0 or n0 == 0:
        return {
            "n_pos": n1, "n_neg": n0, "err_pos": np.nan, "err_neg": np.nan,
            "risk_diff": np.nan, "rd_ci_lo": np.nan, "rd_ci_hi": np.nan,
            "risk_ratio": np.nan, "odds_ratio": np.nan, "p_value": 1.0,
        }
    e1 = float(e[m].mean())
    e0 = float(e[~m].mean())
    rd = e1 - e0
    # Haldane-Anscombe 0.5 correction if any cell is 0
    a = float((e[m] == 1).sum())
    b = float((e[m] == 0).sum())
    c = float((e[~m] == 1).sum())
    d = float((e[~m] == 0).sum())
    if min(a, b, c, d) == 0:
        a += 0.5; b += 0.5; c += 0.5; d += 0.5
    rr = (a / (a + b)) / (c / (c + d))
    odds_r = (a * d) / (b * c)

    # URL-clustered bootstrap CI for risk diff
    uniq_u, inv = np.unique(urls, return_inverse=True)
    n_u = len(uniq_u)
    n1_u = np.bincount(inv, weights=m.astype(float), minlength=n_u)
    n0_u = np.bincount(inv, weights=(~m).astype(float), minlength=n_u)
    e1_u = np.bincount(inv, weights=m.astype(float) * e, minlength=n_u)
    e0_u = np.bincount(inv, weights=(~m).astype(float) * e, minlength=n_u)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    den1 = n1_u[idx].sum(1)
    den0 = n0_u[idx].sum(1)
    valid = (den1 > 0) & (den0 > 0)
    rd_b = (e1_u[idx][valid].sum(1) / den1[valid]) - (e0_u[idx][valid].sum(1) / den0[valid])
    lo, hi = np.percentile(rd_b, [2.5, 97.5]) if len(rd_b) > 10 else (np.nan, np.nan)

    # URL-clustered permutation test (permuting binary mask? No, sign-flip on within-URL excess or URL-label perm)
    # Use URL-level difference in group rates with permutation of group assignment across URLs if cluster-level,
    # or simple bootstrap two-sided p-value: 2 * min(P(rd<=0), P(rd>=0))
    if len(rd_b) > 10:
        p_lo = (np.sum(rd_b <= 0.0) + 1.0) / (len(rd_b) + 1.0)
        p_hi = (np.sum(rd_b >= 0.0) + 1.0) / (len(rd_b) + 1.0)
        pval = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    else:
        pval = 1.0

    return {
        "n_pos": n1,
        "n_neg": n0,
        "err_pos": e1,
        "err_neg": e0,
        "risk_diff": rd,
        "rd_ci_lo": float(lo),
        "rd_ci_hi": float(hi),
        "risk_ratio": float(rr),
        "odds_ratio": float(odds_r),
        "p_value": pval,
    }


def setup_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.bbox": "tight",
    })


def parse_annotator_clarity(df_dev: pd.DataFrame) -> pd.DataFrame:
    """Parse Dev 3-annotator raw & mapped 3-class labels, flagging the 12 non-standard rows."""
    raw_cols = ["annotator1", "annotator2", "annotator3"]
    out = pd.DataFrame(index=df_dev.index)
    for c in raw_cols:
        out[f"{c}_raw"] = df_dev[c].astype(str).str.strip()
        out[f"{c}_3"] = out[f"{c}_raw"].map(EVASION_TO_CLARITY)
    out["is_std_9class"] = out[[f"{c}_3" for c in raw_cols]].notna().all(axis=1)
    out["n_unique_raw9"] = out[[f"{c}_raw" for c in raw_cols]].nunique(axis=1)
    out["n_unique_std3"] = np.where(
        out["is_std_9class"],
        out[[f"{c}_3" for c in raw_cols]].nunique(axis=1),
        np.nan,
    )
    # Categorize 3-class agreement among std rows
    def _agree_type(row):
        if not row["is_std_9class"]:
            return "non_standard_excluded"
        u = int(row["n_unique_std3"])
        if u == 1:
            return "unanimous_3"
        if u == 2:
            return "majority_2v1"
        return "split_1v1v1"

    out["clarity_consensus_type"] = out.apply(_agree_type, axis=1)
    # Majority 9-class label (only if >=2 agree, else first mode)
    def _maj9(row):
        vals = [row["annotator1_raw"], row["annotator2_raw"], row["annotator3_raw"]]
        counts = pd.Series(vals).value_counts()
        if counts.iloc[0] >= 2:
            return counts.index[0]
        return "NO_MAJORITY"

    out["evasion_majority_dev"] = out.apply(_maj9, axis=1)
    return out


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (max(0.0, center - half), min(1.0, center + half))


def _tie_split_indices(score: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Split indices at top-k cutoff into strictly-above and tied-at-cutoff sets."""
    s = np.asarray(score, dtype=np.float64)
    n = len(s)
    assert 0 < k <= n, f"Invalid k={k} for n={n}"
    cutoff = float(np.sort(s)[::-1][k - 1])
    above_idx = np.flatnonzero(s > cutoff)
    tie_idx = np.flatnonzero(s == cutoff)
    need_from_tie = k - len(above_idx)
    has_tie_ambiguity = (len(tie_idx) > 1) and (0 < need_from_tie < len(tie_idx))
    return above_idx, tie_idx, need_from_tie, has_tie_ambiguity


def eval_topk_tie_aware(
    score: np.ndarray,
    outcome: np.ndarray,
    k: int,
    n_trials: int = 1000,
    seed: int = 2026,
) -> dict:
    """Evaluate top-k rescue/regression/net outcome with random tie-breaking at cutoff k."""
    s = np.asarray(score, dtype=np.float64)
    o = np.asarray(outcome, dtype=int)
    n = len(s)
    k = max(1, min(int(k), n))
    above_idx, tie_idx, need_from_tie, has_tie_ambiguity = _tie_split_indices(s, k)
    n_strict_above = int(len(above_idx))
    n_tied_at_cut = int(len(tie_idx))

    if not has_tie_ambiguity:
        if need_from_tie > 0:
            sel = np.concatenate([above_idx, tie_idx[:need_from_tie]])
        else:
            sel = above_idx[:k]
        r = float((o[sel] == 1).sum())
        h = float((o[sel] == -1).sum())
        net = r - h
        return {
            "k": k,
            "n_strict_above": n_strict_above,
            "n_tied_at_cut": n_tied_at_cut,
            "need_from_tie": int(need_from_tie),
            "has_tie_ambiguity": False,
            "n_trials_used": 1,
            "rescue_mean": r,
            "rescue_ci95_lo": r,
            "rescue_ci95_hi": r,
            "reg_mean": h,
            "reg_ci95_lo": h,
            "reg_ci95_hi": h,
            "net_mean": net,
            "net_std": 0.0,
            "net_ci95_lo": net,
            "net_ci95_hi": net,
            "utility_per_call": net / k,
        }

    rng = np.random.default_rng(seed)
    base_r = int((o[above_idx] == 1).sum())
    base_h = int((o[above_idx] == -1).sum())
    rescs = np.empty(n_trials, dtype=np.float64)
    regs = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        picked = rng.choice(tie_idx, size=need_from_tie, replace=False)
        op = o[picked]
        rescs[t] = base_r + int((op == 1).sum())
        regs[t] = base_h + int((op == -1).sum())
    nets = rescs - regs
    return {
        "k": k,
        "n_strict_above": n_strict_above,
        "n_tied_at_cut": n_tied_at_cut,
        "need_from_tie": int(need_from_tie),
        "has_tie_ambiguity": True,
        "n_trials_used": int(n_trials),
        "rescue_mean": float(rescs.mean()),
        "rescue_ci95_lo": float(np.percentile(rescs, 2.5)),
        "rescue_ci95_hi": float(np.percentile(rescs, 97.5)),
        "reg_mean": float(regs.mean()),
        "reg_ci95_lo": float(np.percentile(regs, 2.5)),
        "reg_ci95_hi": float(np.percentile(regs, 97.5)),
        "net_mean": float(nets.mean()),
        "net_std": float(nets.std(ddof=0)),
        "net_ci95_lo": float(np.percentile(nets, 2.5)),
        "net_ci95_hi": float(np.percentile(nets, 97.5)),
        "utility_per_call": float(nets.mean() / k),
    }


def compute_qini_auuc(score: np.ndarray, outcome: np.ndarray) -> float:
    """Exact tie-invariant normalized Area Under Net Utility Curve (uplift above random diagonal)."""
    s = np.asarray(score, dtype=np.float64)
    o = np.asarray(outcome, dtype=np.float64)
    n = len(s)
    if n == 0:
        return float("nan")
    uniq_desc = np.sort(np.unique(s))[::-1]
    exp_u = np.empty(n, dtype=np.float64)
    pos = 0
    for val in uniq_desc:
        m = (s == val)
        cnt = int(m.sum())
        exp_u[pos:pos + cnt] = o[m].sum() / cnt
        pos += cnt
    cum_u = np.cumsum(exp_u)
    rand_u = (np.arange(1, n + 1, dtype=np.float64) / n) * o.sum()
    return float(np.mean(cum_u - rand_u) / max(n, 1))


def compute_trinary_c_index(score: np.ndarray, outcome: np.ndarray) -> float:
    """Exact pairwise concordance over all pairs (i, j) with outcome[i] > outcome[j] in {-1, 0, +1}."""
    s = np.asarray(score, dtype=np.float64)
    o = np.asarray(outcome, dtype=int)
    concord = 0.0
    total = 0.0
    for hi_val, lo_val in [(1, 0), (1, -1), (0, -1)]:
        sh = s[o == hi_val]
        sl = s[o == lo_val]
        if len(sh) == 0 or len(sl) == 0:
            continue
        diff = sh[:, None] - sl[None, :]
        concord += float((diff > 0).sum() + 0.5 * (diff == 0).sum())
        total += float(len(sh) * len(sl))
    return float(concord / total) if total > 0 else float("nan")


def compute_net_utility_metrics(
    score: np.ndarray,
    outcome: np.ndarray,
    n_trials: int = 1000,
    seed: int = 2026,
    pcts: tuple[int, ...] = (10, 25, 50),
) -> dict:
    """Compute full Expected Net Utility U(x) = P(rescue|x) - P(harm|x) diagnostics."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    valid = np.isfinite(score)
    s = np.asarray(score, dtype=np.float64)[valid]
    o = np.asarray(outcome, dtype=int)[valid]
    n = len(o)
    is_resc = (o == 1).astype(int)
    is_reg = (o == -1).astype(int)
    has_var_s = len(np.unique(s)) > 1

    r_auc = float(roc_auc_score(is_resc, s)) if (len(np.unique(is_resc)) > 1 and has_var_s) else float("nan")
    h_auc = float(roc_auc_score(is_reg, s)) if (len(np.unique(is_reg)) > 1 and has_var_s) else float("nan")
    u_gap = (r_auc - h_auc) if (np.isfinite(r_auc) and np.isfinite(h_auc)) else float("nan")

    nz = o != 0
    if nz.sum() > 0 and len(np.unique(o[nz])) > 1 and len(np.unique(s[nz])) > 1:
        rvh_auc = float(roc_auc_score((o[nz] == 1).astype(int), s[nz]))
    else:
        rvh_auc = float("nan")

    c_idx = compute_trinary_c_index(s, o) if n > 1 else float("nan")
    rho = float(spearmanr(s, o).statistic) if (has_var_s and len(np.unique(o)) > 1) else float("nan")
    qini = compute_qini_auuc(s, o)

    rec = {
        "n": n,
        "rescue_auroc": round(r_auc, 4) if np.isfinite(r_auc) else np.nan,
        "regression_auroc": round(h_auc, 4) if np.isfinite(h_auc) else np.nan,
        "utility_auroc_gap": round(u_gap, 4) if np.isfinite(u_gap) else np.nan,
        "rescue_vs_harm_auroc": round(rvh_auc, 4) if np.isfinite(rvh_auc) else np.nan,
        "trinary_c_index": round(c_idx, 4) if np.isfinite(c_idx) else np.nan,
        "net_outcome_spearman": round(rho, 4) if np.isfinite(rho) else np.nan,
        "qini_auuc": round(qini, 4) if np.isfinite(qini) else np.nan,
        "base_rescue_rate": round(float(is_resc.mean()), 4),
        "base_reg_rate": round(float(is_reg.mean()), 4),
        "base_net_rate": round(float(o.mean()), 4),
    }
    for pct in pcts:
        k = max(1, int(round(n * pct / 100.0)))
        tk = eval_topk_tie_aware(s, o, k=k, n_trials=n_trials, seed=seed)
        rec[f"top{pct}_k"] = tk["k"]
        rec[f"top{pct}_n_tied"] = tk["n_tied_at_cut"]
        rec[f"top{pct}_has_tie"] = tk["has_tie_ambiguity"]
        rec[f"top{pct}_rescue_mean"] = round(tk["rescue_mean"], 4)
        rec[f"top{pct}_reg_mean"] = round(tk["reg_mean"], 4)
        rec[f"top{pct}_net_mean"] = round(tk["net_mean"], 4)
        rec[f"top{pct}_net_ci95_lo"] = round(tk["net_ci95_lo"], 4)
        rec[f"top{pct}_net_ci95_hi"] = round(tk["net_ci95_hi"], 4)
        rec[f"top{pct}_utility_per_call"] = round(tk["utility_per_call"], 4)
    return rec


def eval_routing_row_tie_aware(
    score: np.ndarray,
    y: np.ndarray,
    p_int: np.ndarray,
    p_llm: np.ndarray,
    df_tmp: pd.DataFrame,
    dv_df: pd.DataFrame,
    k: int,
    n_trials: int = 1000,
    seed: int = 2026,
    prompt_overhead_tok: int = 220,
) -> dict:
    """Evaluate row-level top-k routing with the exact same RNG tie-break loop as eval_topk_tie_aware."""
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    p_int = np.asarray(p_int, dtype=int)
    p_llm = np.asarray(p_llm, dtype=int)
    n = len(y)

    # Precompute row token counts
    q_words = dv_df["question"].astype(str).map(lambda t: len(t.split())).to_numpy(dtype=np.float64)
    a_words = dv_df["interview_answer"].astype(str).map(lambda t: len(t.split())).to_numpy(dtype=np.float64)
    row_tok_cost = (q_words + a_words) * 1.33 + prompt_overhead_tok

    turn_ids = dv_df["turn_id"].to_numpy()
    uniq_turns, turn_inv = np.unique(turn_ids, return_inverse=True)
    turn_aw = np.zeros(len(uniq_turns), dtype=np.float64)
    turn_qw = np.zeros(len(uniq_turns), dtype=np.float64)
    np.add.at(turn_qw, turn_inv, q_words)
    # answer is identical within a turn
    _, first_idx = np.unique(turn_ids, return_index=True)
    turn_aw = a_words[first_idx]
    turn_tok_cost = (turn_aw + turn_qw) * 1.33 + prompt_overhead_tok

    def _turn_tok_and_calls(mask: np.ndarray) -> tuple[float, float]:
        if not mask.any():
            return 0.0, 0.0
        active_t = np.unique(turn_inv[mask])
        return float(len(active_t)), float(turn_tok_cost[active_t].sum())

    def _macro_f1_from_cm(cm: np.ndarray) -> tuple[float, float, float, float]:
        tp = np.diagonal(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        den = 2.0 * tp + fp + fn
        f1s = np.where(den > 0, 2.0 * tp / np.maximum(den, 1.0), 0.0)
        return float(f1s.mean()), float(f1s[0]), float(f1s[1]), float(f1s[2])

    c_int = (p_int == y)
    c_llm = (p_llm == y)
    is_resc = (~c_int) & c_llm
    is_reg = c_int & (~c_llm)

    if k <= 0:
        pred = p_int
        mb = mixed_turn_breakdown(df_tmp, pred, "strict_mixed")
        sb = same_turn_breakdown(df_tmp, pred)
        cm = np.zeros((3, 3), dtype=np.float64)
        np.add.at(cm, (y, pred), 1.0)
        mf1, f0, f1, f2 = _macro_f1_from_cm(cm)
        return {
            "routed_rows": 0, "actual_budget": 0.0,
            "turn_joint_calls": 0.0, "est_tokens_row": 0.0, "est_tokens_turn_joint": 0.0,
            "n_tied_at_cut": 0, "has_tie_ambiguity": False,
            "macro_f1": mf1, "macro_f1_ci95_lo": mf1, "macro_f1_ci95_hi": mf1,
            "accuracy": float(c_int.mean()), "f1_cr": f0, "f1_amb": f1, "f1_cnr": f2,
            "mixed_exact": float(mb["exact"]), "same_exact": float(sb["same_exact"]),
            "same_false_div": float(sb["same_false_div"]), "same_const_wrong": float(sb["same_const_wrong"]),
            "rescue_count": 0.0, "regression_count": 0.0,
            "net_benefit": 0.0, "net_benefit_ci95_lo": 0.0, "net_benefit_ci95_hi": 0.0,
        }

    k = min(int(k), n)
    above_idx, tie_idx, need_from_tie, has_tie_ambiguity = _tie_split_indices(s, k)

    # Precompute base confusion matrix (all internal) and per-row delta when switched to LLM
    cm_base = np.zeros((3, 3), dtype=np.float64)
    np.add.at(cm_base, (y, p_int), 1.0)

    def _eval_single(sel: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float]:
        mask = np.zeros(n, dtype=bool)
        mask[sel] = True
        pred = np.where(mask, p_llm, p_int)
        cm = cm_base.copy()
        np.add.at(cm, (y[sel], p_int[sel]), -1.0)
        np.add.at(cm, (y[sel], p_llm[sel]), 1.0)
        mf1, f0, f1, f2 = _macro_f1_from_cm(cm)
        r = float(is_resc[sel].sum())
        h = float(is_reg[sel].sum())
        acc = float((c_int.sum() + r - h) / n)
        mb = mixed_turn_breakdown(df_tmp, pred, "strict_mixed")
        sb = same_turn_breakdown(df_tmp, pred)
        t_calls, t_toks = _turn_tok_and_calls(mask)
        r_toks = float(row_tok_cost[sel].sum())
        return (mf1, f0, f1, f2, acc, r, h, float(mb["exact"]), float(sb["same_exact"]),
                float(sb["same_false_div"]), float(sb["same_const_wrong"]), t_calls, t_toks + 0.0 * r_toks)

    if not has_tie_ambiguity:
        sel = np.concatenate([above_idx, tie_idx[:need_from_tie]]) if need_from_tie > 0 else above_idx[:k]
        mask = np.zeros(n, dtype=bool)
        mask[sel] = True
        pred = np.where(mask, p_llm, p_int)
        cm = cm_base.copy()
        np.add.at(cm, (y[sel], p_int[sel]), -1.0)
        np.add.at(cm, (y[sel], p_llm[sel]), 1.0)
        mf1, f0, f1, f2 = _macro_f1_from_cm(cm)
        r = float(is_resc[sel].sum())
        h = float(is_reg[sel].sum())
        net = r - h
        acc = float((c_int.sum() + net) / n)
        mb = mixed_turn_breakdown(df_tmp, pred, "strict_mixed")
        sb = same_turn_breakdown(df_tmp, pred)
        t_calls, t_toks = _turn_tok_and_calls(mask)
        return {
            "routed_rows": k, "actual_budget": k / n,
            "turn_joint_calls": t_calls,
            "est_tokens_row": float(row_tok_cost[sel].sum()),
            "est_tokens_turn_joint": t_toks,
            "n_tied_at_cut": int(len(tie_idx)), "has_tie_ambiguity": False,
            "macro_f1": mf1, "macro_f1_ci95_lo": mf1, "macro_f1_ci95_hi": mf1,
            "accuracy": acc, "f1_cr": f0, "f1_amb": f1, "f1_cnr": f2,
            "mixed_exact": float(mb["exact"]), "same_exact": float(sb["same_exact"]),
            "same_false_div": float(sb["same_false_div"]), "same_const_wrong": float(sb["same_const_wrong"]),
            "rescue_count": r, "regression_count": h,
            "net_benefit": net, "net_benefit_ci95_lo": net, "net_benefit_ci95_hi": net,
        }

    # Exact same RNG draw sequence as eval_topk_tie_aware!
    rng = np.random.default_rng(seed)
    cm_above = cm_base.copy()
    np.add.at(cm_above, (y[above_idx], p_int[above_idx]), -1.0)
    np.add.at(cm_above, (y[above_idx], p_llm[above_idx]), 1.0)
    base_r = int(is_resc[above_idx].sum())
    base_h = int(is_reg[above_idx].sum())
    base_rtok = float(row_tok_cost[above_idx].sum())

    mf1s = np.empty(n_trials, dtype=np.float64)
    f0s = np.empty(n_trials, dtype=np.float64)
    f1s = np.empty(n_trials, dtype=np.float64)
    f2s = np.empty(n_trials, dtype=np.float64)
    rescs = np.empty(n_trials, dtype=np.float64)
    regs = np.empty(n_trials, dtype=np.float64)
    rtoks = np.empty(n_trials, dtype=np.float64)
    m_ex = np.empty(n_trials, dtype=np.float64)
    s_ex = np.empty(n_trials, dtype=np.float64)
    s_fd = np.empty(n_trials, dtype=np.float64)
    s_cw = np.empty(n_trials, dtype=np.float64)
    t_calls_arr = np.empty(n_trials, dtype=np.float64)
    t_toks_arr = np.empty(n_trials, dtype=np.float64)

    # Precompute turn membership arrays for fast mixed/same evaluation
    mask_buf = np.zeros(n, dtype=bool)
    mask_buf[above_idx] = True
    # Only compute turn breakdowns for every trial (308 rows is fast; 1000 trials ~0.4s)
    sm_mask = df_tmp["strict_mixed"].to_numpy(bool)
    ss_mask = df_tmp["strict_same"].to_numpy(bool)
    tkeys = df_tmp["turn_key"].to_numpy()
    _, sm_groups = np.unique(tkeys[sm_mask], return_inverse=True) if sm_mask.any() else (np.array([]), np.array([]))
    sm_indices = [np.flatnonzero(sm_mask)[sm_groups == g] for g in range(len(np.unique(sm_groups)))] if sm_mask.any() else []
    _, ss_groups = np.unique(tkeys[ss_mask], return_inverse=True) if ss_mask.any() else (np.array([]), np.array([]))
    ss_indices = [np.flatnonzero(ss_mask)[ss_groups == g] for g in range(len(np.unique(ss_groups)))] if ss_mask.any() else []

    for t in range(n_trials):
        picked = rng.choice(tie_idx, size=need_from_tie, replace=False)
        cm = cm_above.copy()
        np.add.at(cm, (y[picked], p_int[picked]), -1.0)
        np.add.at(cm, (y[picked], p_llm[picked]), 1.0)
        mf1, f0, f1, f2 = _macro_f1_from_cm(cm)
        mf1s[t] = mf1; f0s[t] = f0; f1s[t] = f1; f2s[t] = f2
        rescs[t] = base_r + int(is_resc[picked].sum())
        regs[t] = base_h + int(is_reg[picked].sum())
        rtoks[t] = base_rtok + float(row_tok_cost[picked].sum())

        mask_buf[picked] = True
        pred = np.where(mask_buf, p_llm, p_int)
        m_ex[t] = sum(1 for gidx in sm_indices if np.all(pred[gidx] == y[gidx]))
        se = 0; sfd = 0; scw = 0
        for gidx in ss_indices:
            pg = pred[gidx]
            if len(np.unique(pg)) > 1:
                sfd += 1
            elif np.all(pg == y[gidx]):
                se += 1
            else:
                scw += 1
        s_ex[t] = se; s_fd[t] = sfd; s_cw[t] = scw
        tc, tt = _turn_tok_and_calls(mask_buf)
        t_calls_arr[t] = tc; t_toks_arr[t] = tt
        mask_buf[picked] = False

    nets = rescs - regs
    accs = (c_int.sum() + nets) / n
    return {
        "routed_rows": k, "actual_budget": k / n,
        "turn_joint_calls": float(t_calls_arr.mean()),
        "est_tokens_row": float(rtoks.mean()),
        "est_tokens_turn_joint": float(t_toks_arr.mean()),
        "n_tied_at_cut": int(len(tie_idx)), "has_tie_ambiguity": True,
        "macro_f1": float(mf1s.mean()),
        "macro_f1_ci95_lo": float(np.percentile(mf1s, 2.5)),
        "macro_f1_ci95_hi": float(np.percentile(mf1s, 97.5)),
        "accuracy": float(accs.mean()),
        "f1_cr": float(f0s.mean()), "f1_amb": float(f1s.mean()), "f1_cnr": float(f2s.mean()),
        "mixed_exact": float(m_ex.mean()), "same_exact": float(s_ex.mean()),
        "same_false_div": float(s_fd.mean()), "same_const_wrong": float(s_cw.mean()),
        "rescue_count": float(rescs.mean()), "regression_count": float(regs.mean()),
        "net_benefit": float(nets.mean()),
        "net_benefit_ci95_lo": float(np.percentile(nets, 2.5)),
        "net_benefit_ci95_hi": float(np.percentile(nets, 97.5)),
    }
