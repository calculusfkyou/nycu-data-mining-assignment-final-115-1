"""Phase 2: Absurd-to-Nuclear Feature & Modeling Ladder (EDA-now-dong)."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import (
    EVASION_LABELS,
    EVASION_TO_CLARITY,
    LABELS,
    annotate_turns,
    extract_now_dong_features,
    load_datasets,
    load_folds,
    paired_url_bootstrap,
    score_predictions,
    simple_words,
)

ZERO_VOCAB_COLS = [
    "len_q", "len_a", "len_iq", "log_len_a", "len_ratio_aq", "n_sents_a",
    "a_qmarks", "a_qmark_density", "a_first_sent_q", "a_last_sent_q",
    "a_dashes", "a_dash_density", "a_ellipsis", "a_excl", "a_commas_per_word",
    "a_brackets", "q_leading_ws", "q_ends_qmark", "q_ends_period",
    "q_rel_pos_in_iq", "a_has_digit", "a_digit_count", "gz_ratio_a", "gz_ratio_q",
    "ncd_qa", "min_sent_ncd", "iq_qmarks", "filibuster_ratio", "q_share_of_iq",
    "ttr_a", "cap_words_a", "turn_size",
]

# Parent mapping from 9-class evasion to 3-class clarity
EVASION_IDX_TO_CLARITY_IDX = [LABELS.index(EVASION_TO_CLARITY[e]) for e in EVASION_LABELS]


def project_9to3(probs9: np.ndarray) -> np.ndarray:
    p3 = np.zeros((probs9.shape[0], 3), dtype=np.float64)
    for j, c_idx in enumerate(EVASION_IDX_TO_CLARITY_IDX):
        p3[:, c_idx] += probs9[:, j]
    return p3


def balanced3_sample_weights_on9(y3: np.ndarray) -> np.ndarray:
    counts = {lab: (y3 == lab).sum() for lab in LABELS}
    n = len(y3)
    weights = np.array([n / (3.0 * counts[lab]) for lab in y3], dtype=np.float64)
    return weights


def first_k_words_text(series: pd.Series, k: int) -> list[str]:
    return [" ".join(simple_words(s)[:k]) for s in series]


def last_k_words_text(series: pd.Series, k: int) -> list[str]:
    return [" ".join(simple_words(s)[-k:]) for s in series]


def optimize_class_multipliers(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Coordinate-search 3 class multipliers to maximize Macro-F1 on training OOF."""
    y_idx = np.array([LABELS.index(v) for v in y_true])

    def _macro_f1(m: np.ndarray) -> float:
        h = np.bincount(3 * y_idx + (probs * m).argmax(axis=1), minlength=9).reshape(3, 3)
        return float((2.0 * np.diag(h) / np.maximum(1, h.sum(0) + h.sum(1))).mean())

    best_m = np.ones(3, dtype=np.float64)
    best_f1 = _macro_f1(best_m)
    for _ in range(3):
        for c in range(3):
            for cand in np.linspace(0.5, 2.0, 61):
                m = best_m.copy()
                m[c] = cand
                f1 = _macro_f1(m)
                if f1 > best_f1 + 1e-6:
                    best_f1 = f1
                    best_m = m
    return best_m


def run_cv_and_dev_dense(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dv: np.ndarray,
    folds: np.ndarray,
    model_fn,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 5-fold OOF and full-train -> Dev prediction for dense features."""
    oof_probs = np.zeros((len(y_tr), 3), dtype=np.float64)
    for fd in np.unique(folds):
        tr_idx = folds != fd
        va_idx = folds == fd
        Xtr, Xva = X_tr[tr_idx], X_tr[va_idx]
        if scale:
            sc = StandardScaler()
            Xtr = sc.fit_transform(Xtr)
            Xva = sc.transform(Xva)
        clf = model_fn()
        clf.fit(Xtr, y_tr[tr_idx])
        probs = clf.predict_proba(Xva)
        col_map = [list(clf.classes_).index(lab) for lab in LABELS]
        oof_probs[va_idx] = probs[:, col_map]

    Xtr_all, Xdv_all = X_tr, X_dv
    if scale:
        sc = StandardScaler()
        Xtr_all = sc.fit_transform(Xtr_all)
        Xdv_all = sc.transform(Xdv_all)
    clf_full = model_fn()
    clf_full.fit(Xtr_all, y_tr)
    col_map = [list(clf_full.classes_).index(lab) for lab in LABELS]
    dev_probs = clf_full.predict_proba(Xdv_all)[:, col_map]

    oof_pred = np.array([LABELS[i] for i in oof_probs.argmax(axis=1)])
    dev_pred = np.array([LABELS[i] for i in dev_probs.argmax(axis=1)])
    return oof_pred, dev_pred, oof_probs, dev_probs


def build_multiview_features(
    tr_df: pd.DataFrame,
    dv_df: pd.DataFrame,
    dense_tr: np.ndarray,
    dense_dv: np.ndarray,
):
    """Fit multi-view TF-IDF + StandardScaler strictly on tr_df and transform both."""
    v_qw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True)
    v_qc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=10000, sublinear_tf=True)
    v_aw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    v_ac = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_features=15000, sublinear_tf=True)
    v_f20 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=4000, sublinear_tf=True)
    v_l20 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=4000, sublinear_tf=True)

    X_tr_sp = hstack([
        v_qw.fit_transform(tr_df["question"]),
        v_qc.fit_transform(tr_df["question"]),
        v_aw.fit_transform(tr_df["interview_answer"]),
        v_ac.fit_transform(tr_df["interview_answer"]),
        v_f20.fit_transform(first_k_words_text(tr_df["interview_answer"], 20)),
        v_l20.fit_transform(last_k_words_text(tr_df["interview_answer"], 20)),
    ]).tocsr()

    X_dv_sp = hstack([
        v_qw.transform(dv_df["question"]),
        v_qc.transform(dv_df["question"]),
        v_aw.transform(dv_df["interview_answer"]),
        v_ac.transform(dv_df["interview_answer"]),
        v_f20.transform(first_k_words_text(dv_df["interview_answer"], 20)),
        v_l20.transform(last_k_words_text(dv_df["interview_answer"], 20)),
    ]).tocsr()

    sc = StandardScaler()
    d_tr_sc = csr_matrix(sc.fit_transform(dense_tr) * 0.25)
    d_dv_sc = csr_matrix(sc.transform(dense_dv) * 0.25)

    return hstack([X_tr_sp, d_tr_sc]).tocsr(), hstack([X_dv_sp, d_dv_sc]).tocsr()


def _fit_base_excluded(args):
    """Fit L2_LGBM, L3a_LR3, and L3b_LR9 excluding `ban` folds; predict held-out folds (or Dev)."""
    ban, train_df, dev_df, X_tr_dense, X_dv_dense, folds, y_tr, y_tr9 = args
    mask = ~np.isin(folds, ban)
    tr = train_df[mask]
    x = X_tr_dense[mask]
    if ban:
        va = train_df[~mask]
        z = X_tr_dense[~mask]
        va_idx = np.where(~mask)[0]
    else:
        va = dev_df
        z = X_dv_dense
        va_idx = np.arange(len(dev_df))

    y = y_tr[mask]
    lgb_m = lgb.LGBMClassifier(
        n_estimators=350, learning_rate=0.03, num_leaves=23,
        min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=2.0,
        class_weight="balanced", random_state=42, verbose=-1, n_jobs=1, force_col_wise=True,
    )
    lgb_m.fit(x, y)
    p2 = lgb_m.predict_proba(z)[:, [list(lgb_m.classes_).index(lab) for lab in LABELS]]

    Xtr_mv, Xva_mv = build_multiview_features(tr, va, x, z)
    clf3 = LogisticRegression(C=0.6, max_iter=1500, class_weight="balanced")
    clf3.fit(Xtr_mv, y)
    p3 = clf3.predict_proba(Xva_mv)[:, [list(clf3.classes_).index(lab) for lab in LABELS]]

    clf9 = LogisticRegression(C=0.8, max_iter=1500)
    clf9.fit(Xtr_mv, y_tr9[mask], sample_weight=balanced3_sample_weights_on9(y))
    p9 = clf9.predict_proba(Xva_mv)[:, [list(clf9.classes_).index(lab) for lab in EVASION_LABELS]]
    return ban, va_idx, p2, p3, p9


def add_turn_sibling_prob_features(
    df_annotated: pd.DataFrame,
    probs_list: list[np.ndarray],
    dense_df: pd.DataFrame,
) -> np.ndarray:
    """Create Level-2 turn-aware sibling competition features from OOF/Dev probabilities."""
    turn_keys = df_annotated["turn_key"]
    blocks = []
    for probs in probs_list:
        blocks.append(probs)
        k = probs.shape[1]
        for c in range(k):
            s = pd.Series(probs[:, c], index=df_annotated.index)
            grp = s.groupby(turn_keys)
            tmax = grp.transform("max").to_numpy()
            tmean = grp.transform("mean").to_numpy()
            tstd = grp.transform("std").fillna(0.0).to_numpy()
            trank = grp.rank(ascending=False, method="min").to_numpy()
            blocks.append(np.column_stack([s.to_numpy() - tmax, s.to_numpy() - tmean, tstd, trank]))

    sib_cols = [
        "turn_size", "cw_overlap", "cw_overlap_vs_turn_best", "cw_overlap_rank_in_turn",
        "max_sent_overlap", "max_sent_overlap_vs_turn_best", "min_sent_ncd", "min_sent_ncd_vs_turn_best",
        "q_rel_pos_in_iq", "a_qmarks", "a_starts_yesno", "a_starts_evade", "a_nonreply_phrases",
        "log_len_a", "hedge_rate", "filibuster_ratio",
    ]
    blocks.append(dense_df[sib_cols].to_numpy())
    return np.hstack(blocks)


def main() -> None:
    out_dir = Path("outputs/now_dong")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw, dev_raw, _ = load_datasets()
    train = annotate_turns(train_raw, labeled=True)
    dev = annotate_turns(dev_raw, labeled=True)
    folds = load_folds()

    y_tr = train["clarity_label"].to_numpy()
    y_tr9 = train["evasion_label"].to_numpy()

    f_tr_df = extract_now_dong_features(train)
    f_dv_df = extract_now_dong_features(dev)
    feat_names = list(f_tr_df.columns)
    X_tr_dense = f_tr_df.to_numpy(dtype=np.float64)
    X_dv_dense = f_dv_df.to_numpy(dtype=np.float64)

    ladder_rows = []
    ladder_details = {}

    # === Baseline: Local TF-IDF + 5 Basic Features (matches EDA baseline) ===
    basic_cols = ["len_q", "len_a", "len_ratio_aq", "all_overlap", "all_jaccard"]
    oof_base_pred = np.empty(len(train), dtype=object)
    for fd in np.unique(folds):
        tr_idx = folds != fd
        va_idx = folds == fd
        vq = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True)
        va = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
        sc = StandardScaler()
        Xtr_b = hstack([vq.fit_transform(train.iloc[tr_idx]["question"]),
                        va.fit_transform(train.iloc[tr_idx]["interview_answer"]),
                        csr_matrix(sc.fit_transform(f_tr_df[basic_cols].iloc[tr_idx]))])
        Xva_b = hstack([vq.transform(train.iloc[va_idx]["question"]),
                        va.transform(train.iloc[va_idx]["interview_answer"]),
                        csr_matrix(sc.transform(f_tr_df[basic_cols].iloc[va_idx]))])
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        clf.fit(Xtr_b, y_tr[tr_idx])
        oof_base_pred[va_idx] = clf.predict(Xva_b)

    vq = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True)
    va = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    sc = StandardScaler()
    Xtr_b_all = hstack([vq.fit_transform(train["question"]),
                        va.fit_transform(train["interview_answer"]),
                        csr_matrix(sc.fit_transform(f_tr_df[basic_cols]))])
    Xdv_b_all = hstack([vq.transform(dev["question"]),
                        va.transform(dev["interview_answer"]),
                        csr_matrix(sc.transform(f_dv_df[basic_cols]))])
    clf_b = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
    clf_b.fit(Xtr_b_all, y_tr)
    dev_base_pred = clf_b.predict(Xdv_b_all)

    def register(name: str, oof_p: np.ndarray, dev_p: np.ndarray) -> None:
        s_tr = score_predictions(train, oof_p)
        s_dv = score_predictions(dev, dev_p)
        boot_tr = paired_url_bootstrap(train, oof_p, oof_base_pred, n_boot=5000, seed=42)
        boot_dv = paired_url_bootstrap(dev, dev_p, dev_base_pred, n_boot=5000, seed=42)
        row = {
            "model": name,
            "oof_macro_f1": round(s_tr["macro_f1"], 4),
            "oof_acc": round(s_tr["accuracy"], 4),
            "oof_f1_clear": round(s_tr["per_class_f1"]["Clear Reply"], 4),
            "oof_f1_ambiv": round(s_tr["per_class_f1"]["Ambivalent"], 4),
            "oof_f1_nonreply": round(s_tr["per_class_f1"]["Clear Non-Reply"], 4),
            "oof_mixed_exact": f"{s_tr['turns']['strict_mixed']['exact_turns']}/416 ({100*s_tr['turns']['strict_mixed']['exact_rate']:.1f}%)",
            "oof_mixed_const": f"{s_tr['turns']['strict_mixed']['constant_turns']}/416",
            "oof_same_div": f"{s_tr['turns']['strict_same']['varied_turns']}/480 ({100*s_tr['turns']['strict_same']['false_divergence_rate']:.1f}%)",
            "oof_delta_vs_base": f"{boot_tr['delta']:+.4f} [{boot_tr['ci_low']:+.4f}, {boot_tr['ci_high']:+.4f}]",
            "dev_macro_f1": round(s_dv["macro_f1"], 4),
            "dev_mixed_exact": f"{s_dv['turns']['strict_mixed']['exact_turns']}/37 ({100*s_dv['turns']['strict_mixed']['exact_rate']:.1f}%)",
            "dev_same_div": f"{s_dv['turns']['strict_same']['varied_turns']}/49 ({100*s_dv['turns']['strict_same']['false_divergence_rate']:.1f}%)",
            "dev_delta_vs_base": f"{boot_dv['delta']:+.4f} [{boot_dv['ci_low']:+.4f}, {boot_dv['ci_high']:+.4f}]",
        }
        ladder_rows.append(row)
        ladder_details[name] = {"oof": s_tr, "dev": s_dv, "boot_oof": boot_tr, "boot_dev": boot_dv}
        print(f"[{name}] OOF F1={row['oof_macro_f1']:.4f} (mixed={row['oof_mixed_exact']}, div={row['oof_same_div']}) | "
              f"Dev F1={row['dev_macro_f1']:.4f} (mixed={row['dev_mixed_exact']})")

    register("Baseline_TFIDF+5Basic", oof_base_pred, dev_base_pred)

    # === L0: Caveman Oracle (First 3 words + '?' count) ===
    oof_l0 = np.empty(len(train), dtype=object)
    f3_tr = pd.Series(first_k_words_text(train["interview_answer"], 3))
    f3_dv = pd.Series(first_k_words_text(dev["interview_answer"], 3))
    qmark_tr = f_tr_df[["a_qmarks", "a_first_sent_q"]].to_numpy()
    qmark_dv = f_dv_df[["a_qmarks", "a_first_sent_q"]].to_numpy()
    for fd in np.unique(folds):
        tr_idx = folds != fd
        va_idx = folds == fd
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
        Xtr = hstack([vec.fit_transform(f3_tr.iloc[tr_idx]), csr_matrix(qmark_tr[tr_idx])])
        Xva = hstack([vec.transform(f3_tr.iloc[va_idx]), csr_matrix(qmark_tr[va_idx])])
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        clf.fit(Xtr, y_tr[tr_idx])
        oof_l0[va_idx] = clf.predict(Xva)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
    clf.fit(hstack([vec.fit_transform(f3_tr), csr_matrix(qmark_tr)]), y_tr)
    dev_l0 = clf.predict(hstack([vec.transform(f3_dv), csr_matrix(qmark_dv)]))
    register("L0_Caveman_First3Words+Qmark", oof_l0, dev_l0)

    # === L1: Zero-Vocabulary Classifier ===
    X_tr_zv = f_tr_df[ZERO_VOCAB_COLS].to_numpy(dtype=np.float64)
    X_dv_zv = f_dv_df[ZERO_VOCAB_COLS].to_numpy(dtype=np.float64)
    oof_l1_lr, dev_l1_lr, _, _ = run_cv_and_dev_dense(
        X_tr_zv, y_tr, X_dv_zv, folds,
        lambda: LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"),
        scale=True,
    )
    register("L1_ZeroVocab_LR", oof_l1_lr, dev_l1_lr)

    oof_l1_lgb, dev_l1_lgb, _, _ = run_cv_and_dev_dense(
        X_tr_zv, y_tr, X_dv_zv, folds,
        lambda: lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.04, num_leaves=15,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", random_state=42, verbose=-1, n_jobs=4,
        ),
        scale=False,
    )
    register("L1_ZeroVocab_LGBM", oof_l1_lgb, dev_l1_lgb)

    # === L2: Pure Now-Dong Feature Zoo ===
    oof_l2_lr, dev_l2_lr, oof_p_l2_lr, dev_p_l2_lr = run_cv_and_dev_dense(
        X_tr_dense, y_tr, X_dv_dense, folds,
        lambda: LogisticRegression(C=0.3, max_iter=1000, class_weight="balanced"),
        scale=True,
    )
    register("L2_NowDongZoo_LR", oof_l2_lr, dev_l2_lr)

    # === L2_LGBM, L3a, L3b + Depth-3 Nested Base Cache for Leak-Free L4 ===
    todo_bans = [()] + [b for size in range(1, 4) for b in combinations(range(1, 6), size)]
    tasks = [(b, train, dev, X_tr_dense, X_dv_dense, folds, y_tr, y_tr9) for b in todo_bans]
    base_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for ban, va_idx, p2, p3, p9 in pool.map(_fit_base_excluded, tasks):
            base_cache[ban] = (va_idx, p2, p3, p9)

    oof_p_l2_lgb = np.zeros((len(train), 3), dtype=np.float64)
    oof_p_l3a = np.zeros((len(train), 3), dtype=np.float64)
    oof_p_l3b_9 = np.zeros((len(train), len(EVASION_LABELS)), dtype=np.float64)
    for fd in range(1, 6):
        va_idx, p2, p3, p9 = base_cache[(fd,)]
        oof_p_l2_lgb[va_idx] = p2
        oof_p_l3a[va_idx] = p3
        oof_p_l3b_9[va_idx] = p9
    _, dev_p_l2_lgb, dev_p_l3a, dev_p_l3b_9 = base_cache[()]

    oof_p_l3b = project_9to3(oof_p_l3b_9)
    dev_p_l3b = project_9to3(dev_p_l3b_9)

    register("L2_NowDongZoo_LGBM",
             np.array([LABELS[i] for i in oof_p_l2_lgb.argmax(axis=1)]),
             np.array([LABELS[i] for i in dev_p_l2_lgb.argmax(axis=1)]))

    # Save L2 LGBM feature importances
    full_lgb = lgb.LGBMClassifier(
        n_estimators=350, learning_rate=0.03, num_leaves=23,
        min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=2.0,
        class_weight="balanced", random_state=42, verbose=-1, n_jobs=4,
    )
    full_lgb.fit(X_tr_dense, y_tr)
    fi_df = pd.DataFrame({
        "feature": feat_names,
        "importance_gain": full_lgb.booster_.feature_importance(importance_type="gain"),
        "importance_split": full_lgb.booster_.feature_importance(importance_type="split"),
    }).sort_values("importance_gain", ascending=False)
    fi_df.to_csv(out_dir / "feature_importance.csv", index=False)

    register("L3a_MultiViewTFIDF+Zoo_LR3",
             np.array([LABELS[i] for i in oof_p_l3a.argmax(axis=1)]),
             np.array([LABELS[i] for i in dev_p_l3a.argmax(axis=1)]))
    register("L3b_MultiViewTFIDF+Zoo_LR9to3",
             np.array([LABELS[i] for i in oof_p_l3b.argmax(axis=1)]),
             np.array([LABELS[i] for i in dev_p_l3b.argmax(axis=1)]))

    # === L4: Leak-Free Nested Turn-Aware Sibling-Competition Stacker ===
    level1_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    stack_cache: dict[tuple[int, ...], np.ndarray] = {}

    def build_level1_nested(excluded: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        if excluded in level1_cache:
            return level1_cache[excluded]
        P = [np.full((len(train), k), np.nan) for k in (3, 9, 3)]
        for i in sorted(set(folds) - set(excluded)):
            b = tuple(sorted((*excluded, i)))
            va_idx, p2, p3, p9 = base_cache[b]
            use = folds[va_idx] == i
            for out, arr in zip(P, (p3, p9, p2)):
                out[va_idx[use]] = arr[use]
        ids, h2, h3, h9 = base_cache[excluded]
        held = [h3, h9, h2]
        if excluded:
            for out, arr in zip(P, held):
                out[ids] = arr
        X_all = add_turn_sibling_prob_features(train, P, f_tr_df)
        Z_held = X_all[ids] if excluded else add_turn_sibling_prob_features(dev, held, f_dv_df)
        level1_cache[excluded] = (X_all, Z_held)
        return X_all, Z_held

    def predict_stack_nested(excluded: tuple[int, ...]) -> np.ndarray:
        if excluded in stack_cache:
            return stack_cache[excluded]
        X_all, V_held = build_level1_nested(excluded)
        tr_mask = ~np.isin(folds, excluded)
        X_tr_l4 = X_all[tr_mask]
        y_tr_l4 = y_tr[tr_mask]
        sc_l4 = StandardScaler().fit(X_tr_l4)
        lr_l4 = LogisticRegression(C=0.2, max_iter=1500, class_weight="balanced").fit(sc_l4.transform(X_tr_l4), y_tr_l4)
        p_lr = lr_l4.predict_proba(sc_l4.transform(V_held))[:, [list(lr_l4.classes_).index(lab) for lab in LABELS]]
        gb_l4 = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.03, num_leaves=15,
            min_child_samples=30, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.5, reg_lambda=3.0,
            class_weight="balanced", random_state=42, verbose=-1, n_jobs=1, force_col_wise=True,
        ).fit(X_tr_l4, y_tr_l4)
        p_gb = gb_l4.predict_proba(V_held)[:, [list(gb_l4.classes_).index(lab) for lab in LABELS]]
        res = np.stack([p_lr, p_gb, 0.5 * (p_lr + p_gb)], axis=1)
        stack_cache[excluded] = res
        return res

    def stack_oof_nested(excluded: tuple[int, ...] = ()) -> np.ndarray:
        z = np.zeros((len(folds), 3, 3), dtype=np.float64)
        for j in sorted(set(folds) - set(excluded)):
            crossed = tuple(sorted((*excluded, j)))
            ids = np.isin(folds, crossed)
            z[folds == j] = predict_stack_nested(crossed)[folds[ids] == j]
        return z

    oof_l4_all = stack_oof_nested(())
    dev_l4_all = predict_stack_nested(())
    oof_p_l4_lr, oof_p_l4_lgb, oof_p_blend = oof_l4_all[:, 0, :], oof_l4_all[:, 1, :], oof_l4_all[:, 2, :]
    dev_p_l4_lr, dev_p_l4_lgb, dev_p_blend = dev_l4_all[:, 0, :], dev_l4_all[:, 1, :], dev_l4_all[:, 2, :]

    register("L4_Nested_TurnSiblingStacker_LR",
             np.array([LABELS[i] for i in oof_p_l4_lr.argmax(axis=1)]),
             np.array([LABELS[i] for i in dev_p_l4_lr.argmax(axis=1)]))
    register("L4_Nested_TurnSiblingStacker_LGBM",
             np.array([LABELS[i] for i in oof_p_l4_lgb.argmax(axis=1)]),
             np.array([LABELS[i] for i in dev_p_l4_lgb.argmax(axis=1)]))
    register("L4_Nested_TurnSiblingBlend",
             np.array([LABELS[i] for i in oof_p_blend.argmax(axis=1)]),
             np.array([LABELS[i] for i in dev_p_blend.argmax(axis=1)]))

    oof_blend_opt = np.empty(len(train), dtype=object)
    for fd in np.unique(folds):
        tr_idx = folds != fd
        va_idx = folds == fd
        inner_blend = stack_oof_nested((int(fd),))[:, 2, :]
        m = optimize_class_multipliers(inner_blend[tr_idx], y_tr[tr_idx])
        oof_blend_opt[va_idx] = np.array([LABELS[i] for i in (oof_p_blend[va_idx] * m).argmax(axis=1)])
    m_all = optimize_class_multipliers(oof_p_blend, y_tr)
    dev_blend_opt = np.array([LABELS[i] for i in (dev_p_blend * m_all).argmax(axis=1)])
    register("L4_Nested_TurnSiblingBlend+ThreshOpt", oof_blend_opt, dev_blend_opt)

    ladder_df = pd.DataFrame(ladder_rows)
    ladder_df.to_csv(out_dir / "experiment_ladder.csv", index=False)
    with open(out_dir / "experiment_ladder.json", "w", encoding="utf-8") as f:
        json.dump(ladder_details, f, indent=2, ensure_ascii=False)

    print("\n=== EXPERIMENT LADDER SUMMARY ===")
    print(ladder_df[["model", "oof_macro_f1", "oof_mixed_exact", "oof_same_div", "dev_macro_f1", "dev_mixed_exact"]].to_string(index=False))


if __name__ == "__main__":
    main()
