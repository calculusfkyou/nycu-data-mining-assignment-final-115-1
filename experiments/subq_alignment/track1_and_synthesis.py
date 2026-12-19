"""Track 1 & Synthesis: Divergence Gate, Fixed-False-Divergence Pareto, Pairwise Ranking & Neural Comparison."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import chain, combinations, product
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import snowballstemmer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/now_dong"))
import common as nd  # noqa: E402
import experiment_ladder as ladder  # noqa: E402

LABELS = nd.LABELS
STEMMER = snowballstemmer.stemmer("english")
STOP = nd.STOPWORDS | set(
    "q mr mrs ms president want like think go say said ask know going look see much let make get thing gonna well there person sort lot regarding tell asking whether guy lady thank sir today question".split()
)

NEURAL_ARMS = [
    "roberta_ce3",
    "roberta_ce9to3",
    "roberta_ce9to3_pair",
    "roberta_ev_ce9to3_pair",
    "deberta_ce3",
    "deberta_ce9to3_pair",
]


@lru_cache(None)
def _stem(w: str) -> str:
    return STEMMER.stemWord(w)


def _words(t: str) -> list[str]:
    return [w for w in re.findall("[a-z]+(?:'[a-z]+)?|[0-9]+", str(t).lower().replace("’", "'"))]


def _content(ts: list[str]) -> list[str]:
    return [_stem(w) for w in ts if len(w) > 1 and w not in STOP]


def _ratio(u: set, v: set) -> float:
    return len(u & v) / max(1, len(u))


def _cosine(u: set, v: set) -> float:
    return len(u & v) / max(1.0, float(np.sqrt(len(u) * len(v))))


def extract_lexical_evidence(df: pd.DataFrame) -> pd.DataFrame:
    """27 stemmed lexical evidence features matching experiments/turn_alignment/evidence.py."""
    feats = [{} for _ in range(len(df))]
    for idx in df.groupby("turn_key", sort=False).indices.values():
        a = str(df["interview_answer"].iat[idx[0]])
        sents = [set(_content(_words(s))) for s in nd.split_sentences(a)]
        aw = _words(a)
        cw = _content(aw)
        doc = set(cw)
        ab = set(zip(cw, cw[1:]))
        first = set(cw[:10])
        lead = set(cw[:30])
        last = set(cw[-20:])
        hist = Counter(cw)
        src = set(_content(_words(str(df["interview_question"].iat[idx[0]]))))
        qseqs = [_content(_words(str(df["question"].iat[i]))) for i in idx]
        allq = Counter(chain.from_iterable(set(q) for q in qseqs))
        for i, ql in zip(idx, qseqs):
            q = set(ql)
            other = {w for w in allq if w not in q or allq[w] > 1}
            unique = q - other
            qb = set(zip(ql, ql[1:]))
            freq = [hist[w] for w in q]
            question = str(df["question"].iat[i]).strip().lower()
            opt = bool(re.search(r"\bor\b", question))
            binary = bool(re.match(r"^(do|does|did|is|are|was|were|will|would|can|could|have|has|had|should|whether)\b", question))
            why = bool(re.search(r"\bwhy\b", question))
            how = bool(re.match(r"^how\b", question))
            when = bool(re.search(r"\bwhen\b|what time|how long|how soon", question))
            num = bool(re.search(r"how many|how much|how often|what percent", question))
            yes = bool(re.match(r"^(?:well[, ]+)?(?:yes|no|yeah|nope|sure|absolutely|definitely|correct|right|of course)\b", a.strip(), re.I))
            cause = bool(re.search(r"\b(?:because|reason|since)\b", a, re.I))
            temporal = bool(re.search(r"\b(?:today|tomorrow|yesterday|weeks?|months?|years?|days?|soon|never|last|19\d\d|20\d\d)\b", a, re.I))
            number = bool(re.search(r"\b(?:\d+|one|two|three|four|five|million|billion|percent|none)\b", a, re.I))
            cs = [_cosine(q, s) for s in sents] or [0.0]
            us = [_cosine(unique, s) for s in sents] or [0.0]
            dis = [_cosine(unique, s) - _cosine(other, s) for s in sents] or [0.0]
            feats[i] = dict(
                stems=np.log1p(len(q)),
                miss=np.log1p(len(q - doc)),
                hit=np.log1p(len(q & doc)),
                stem_cov=_ratio(q, doc),
                exclusive=_ratio(unique, doc),
                exclusive_n=np.log1p(len(unique & doc)),
                shared=_ratio(q, other),
                lead_cov=_ratio(q, lead),
                early=_ratio(q, first),
                tail_cov=_ratio(q, last),
                repeated=sum(c >= 2 for c in freq) / max(1, len(q)),
                mentions=np.log1p(sum(freq) / max(1, len(q))),
                local=max(cs),
                local_unique=max(us),
                local_dis=max(dis),
                local_first=cs[0],
                unique_early=_ratio(unique, lead),
                stem_pair=_ratio(qb, ab),
                iq_coverage=_ratio(q, src),
                binary=int(binary),
                either=int(opt),
                how=int(how),
                why=int(why),
                yn_yes=int(binary and yes),
                gives_reason=int(why and cause),
                missing=int((num and not number) or (when and not temporal)),
                vague=int(len(q) == 0),
            )
    out = pd.DataFrame(feats)
    assert np.isfinite(out.to_numpy()).all()
    return out


def logodds_ca(p: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(p[:, 0], 1e-8)) - np.log(np.maximum(p[:, 1], 1e-8))


def eligible_groups(df: pd.DataFrame) -> list[np.ndarray]:
    return [
        np.asarray(idx, dtype=int)
        for idx in df.groupby("turn_key", sort=False).indices.values()
        if len(idx) > 1 and bool(df["no_repeats"].iat[idx[0]])
    ]


def eval_2q_ranking_boot(df: pd.DataFrame, scores: np.ndarray, ref_scores: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    """Evaluate 209-turn (train) or 19-turn (dev) Clear vs Ambivalent ranking + URL-bootstrap CI vs ref_scores."""
    y = np.array([LABELS.index(s) for s in df["clarity_label"]])
    rows = []
    for g in eligible_groups(df):
        if len(g) == 2 and (y[g] == 0).sum() == 1 and (y[g] == 1).sum() == 1:
            ic = g[y[g] == 0][0]
            ia = g[y[g] == 1][0]
            w_m = 1.0 if scores[ic] > scores[ia] else (0.5 if scores[ic] == scores[ia] else 0.0)
            w_r = 1.0 if ref_scores[ic] > ref_scores[ia] else (0.5 if ref_scores[ic] == ref_scores[ia] else 0.0)
            rows.append((w_m, w_r, str(df["url_key"].iat[g[0]])))
    wm = np.array([r[0] for r in rows])
    wr = np.array([r[1] for r in rows])
    urls = np.array([r[2] for r in rows])
    ix, labs = pd.factorize(urls, sort=True)
    h = len(labs)
    w = np.random.default_rng(seed).multinomial(h, np.full(h, 1.0 / h), size=n_boot).astype(float)
    mat = np.column_stack([
        np.bincount(ix, weights=wm, minlength=h),
        np.bincount(ix, weights=wr, minlength=h),
        np.bincount(ix, weights=np.ones(len(rows)), minlength=h),
    ])
    tot = w @ mat
    acc_m = tot[:, 0] / np.maximum(tot[:, 2], 1e-9)
    acc_r = tot[:, 1] / np.maximum(tot[:, 2], 1e-9)
    diff = acc_m - acc_r
    lo, hi = np.quantile(diff, [0.025, 0.975])
    return {
        "wins": float(wm.sum()),
        "total": int(len(rows)),
        "acc": float(wm.mean()),
        "delta_vs_ref": float(wm.mean() - wr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def fit_and_eval_ranker(
    X_tr: np.ndarray,
    X_dv: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: list[np.ndarray],
    folds: np.ndarray,
    C: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Train conditional logistic pairwise ranker on C vs A pairs within each fold (OOF) and full train (Dev)."""
    def _fit_one(tr_mask: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
        D, w = [], []
        for g in groups_tr:
            if not tr_mask[g[0]]:
                continue
            pairs = list(product(g[y_tr[g] == 0], g[y_tr[g] == 1]))
            if not pairs:
                continue
            wt = 0.5 / len(pairs)
            for i, j in pairs:
                D.append(X_tr[i] - X_tr[j])
                D.append(X_tr[j] - X_tr[i])
                w.extend([wt, wt])
        D_arr = np.stack(D)
        w_arr = np.array(w)
        y_pair = np.tile([1, 0], len(w) // 2)
        sc = StandardScaler(with_mean=False).fit(D_arr, sample_weight=w_arr)
        clf = LogisticRegression(fit_intercept=False, C=C, max_iter=1000)
        clf.fit(sc.transform(D_arr), y_pair, sample_weight=w_arr)
        return sc, clf

    oof_scores = np.zeros(len(X_tr), dtype=np.float64)
    for fd in range(1, 6):
        sc, clf = _fit_one(folds != fd)
        va = folds == fd
        oof_scores[va] = clf.decision_function(sc.transform(X_tr[va]))

    sc_all, clf_all = _fit_one(np.ones(len(X_tr), dtype=bool))
    dev_scores = clf_all.decision_function(sc_all.transform(X_dv))
    return oof_scores, dev_scores


def build_gate_features(
    groups: list[np.ndarray],
    dense_df: pd.DataFrame,
    lex_df: pd.DataFrame,
    probs_dict: dict[str, np.ndarray],
    sem_df: pd.DataFrame | None = None,
    neural_probs: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Build turn-level feature matrix for Divergence Gate (same vs mixed)."""
    obs = dense_df[
        [
            "log_len_a", "len_iq", "a_qmark_density", "a_starts_yesno", "a_starts_nonreply",
            "a_nonreply_phrases", "a_starts_evade", "gz_ratio_a", "iq_qmarks",
        ]
    ].to_numpy()
    row_df = pd.concat([
        lex_df[["local", "exclusive_n", "stem_cov", "local_dis", "shared", "binary", "lead_cov"]],
        dense_df[["cw_overlap", "q_rel_pos_in_iq", "q_ends_qmark"]],
    ], axis=1).to_numpy()

    sem_row = None
    sem_turn = None
    if sem_df is not None:
        sem_row = sem_df[[
            "sem_max_sim", "sem_peak_sharpness", "sem_exclusive_gap",
            "sem_best_sent_rel_pos", "sem_full_qa_sim", "sem_q_to_sibling_min_sim",
        ]].to_numpy()
        sem_turn = sem_df[[
            "turn_best_sent_collision", "turn_top2_sent_jaccard", "turn_sem_q_min_sim",
            "turn_sem_q_mean_sim", "turn_sem_max_sim_range", "turn_sem_exclusive_gap_range",
            "turn_sents_per_q", "turn_n_sents",
        ]].to_numpy()

    prob_mats = [probs_dict["l3b"], probs_dict["l2"], probs_dict["l3a"]]
    if neural_probs:
        for k in sorted(neural_probs.keys()):
            prob_mats.append(neural_probs[k])

    ret = []
    for g in groups:
        d = [float(len(g)), *obs[g].mean(0), *row_df[g].mean(0), *np.ptp(row_df[g], axis=0)]
        if sem_row is not None and sem_turn is not None:
            d.extend([*sem_turn[g[0]], *sem_row[g].mean(0), *np.ptp(sem_row[g], axis=0)])
        for m in prob_mats:
            u = m[g]
            d.extend([
                *u.mean(0),
                *np.ptp(u, axis=0),
                float(np.ptp(u.argmax(1)) > 0),
                float(np.mean(u.max(1))),
                float(1.0 - np.prod(u, axis=0).sum()),
            ])
        ret.append(d)
    return np.asarray(ret, dtype=np.float64)


def run_gate_cv(
    U_tr: np.ndarray,
    y_gate_tr: np.ndarray,
    g_folds: np.ndarray,
    U_dv: np.ndarray,
    model_type: str = "lr",
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros(len(U_tr), dtype=np.float64)
    for fd in range(1, 6):
        tr = g_folds != fd
        va = g_folds == fd
        if model_type == "lr":
            sc = StandardScaler().fit(U_tr[tr])
            clf = LogisticRegression(C=0.01, max_iter=1000).fit(sc.transform(U_tr[tr]).clip(-4, 4), y_gate_tr[tr])
            oof[va] = clf.predict_proba(sc.transform(U_tr[va]).clip(-4, 4))[:, 1]
        else:
            clf = lgb.LGBMClassifier(
                n_estimators=150, learning_rate=0.03, num_leaves=11,
                min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=1.5, reg_lambda=3.0, random_state=42, verbose=-1, n_jobs=2,
            ).fit(U_tr[tr], y_gate_tr[tr])
            oof[va] = clf.predict_proba(U_tr[va])[:, 1]

    if model_type == "lr":
        sc_all = StandardScaler().fit(U_tr)
        clf_all = LogisticRegression(C=0.01, max_iter=1000).fit(sc_all.transform(U_tr).clip(-4, 4), y_gate_tr)
        dv_p = clf_all.predict_proba(sc_all.transform(U_dv).clip(-4, 4))[:, 1]
    else:
        clf_all = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=11,
            min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.5, reg_lambda=3.0, random_state=42, verbose=-1, n_jobs=2,
        ).fit(U_tr, y_gate_tr)
        dv_p = clf_all.predict_proba(U_dv)[:, 1]
    return oof, dv_p


def apply_gated_ranker(
    base_probs: np.ndarray,
    rank_scores: np.ndarray,
    groups: list[np.ndarray],
    gate_scores: np.ndarray,
    tau: float,
    scale: float = 1.0,
) -> np.ndarray:
    """If gate_score < tau -> force_same; else apply centered rank_scores on non-NonReply rows."""
    pred = base_probs.argmax(axis=1).copy()
    m = logodds_ca(base_probs)
    for gi, g in enumerate(groups):
        if gate_scores[gi] < tau:
            pred[g] = base_probs[g].mean(axis=0).argmax()
            continue
        ii = g[pred[g] != 2]
        if len(ii) < 2:
            continue
        centered = rank_scores[ii] - rank_scores[ii].mean()
        avg = m[ii].mean()
        pred[ii] = (avg + scale * centered < 0).astype(int)
    return pred


def calibrate_tau_for_falsediv(
    train_df: pd.DataFrame,
    groups_tr: list[np.ndarray],
    g_folds: np.ndarray,
    base_probs: np.ndarray,
    rank_scores: np.ndarray,
    gate_scores: np.ndarray,
    target_div_rate: float,
    scale: float = 1.0,
) -> np.ndarray:
    """For each fold, choose threshold tau on training-fold strict_same turns to hit target_div_rate, then apply to val fold."""
    is_same = np.array([bool(train_df["strict_same"].iat[g[0]]) for g in groups_tr])
    final_pred = base_probs.argmax(axis=1).copy()

    for fd in range(1, 6):
        tr_g_idx = np.where((g_folds != fd) & is_same)[0]
        va_g_idx = np.where(g_folds == fd)[0]
        if target_div_rate <= 0.0:
            tau = float("inf")
        else:
            cand_taus = np.quantile(gate_scores[tr_g_idx], np.linspace(0.0, 1.0, 101))
            best_tau = cand_taus[0]
            best_err = 1e9
            for tau in cand_taus:
                p_sub = apply_gated_ranker(base_probs, rank_scores, [groups_tr[i] for i in tr_g_idx], gate_scores[tr_g_idx], float(tau), scale=scale)
                div_cnt = sum(int(np.ptp(p_sub[groups_tr[i]]) > 0) for i in tr_g_idx)
                rate = div_cnt / max(1, len(tr_g_idx))
                err = abs(rate - target_div_rate)
                if err < best_err:
                    best_err = err
                    best_tau = float(tau)
            tau = best_tau

        p_va = apply_gated_ranker(base_probs, rank_scores, [groups_tr[i] for i in va_g_idx], gate_scores[va_g_idx], tau, scale=scale)
        for i in va_g_idx:
            g = groups_tr[i]
            final_pred[g] = p_va[g]
    return final_pred


def main() -> None:
    out_dir = ROOT / "outputs/subq_alignment"
    cache_dir = out_dir / "cache"
    fig_dir = out_dir / "figures"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_raw, dev_raw, _ = nd.load_datasets(ROOT / "data")
    train = nd.annotate_turns(train_raw, labeled=True)
    dev = nd.annotate_turns(dev_raw, labeled=True)
    folds = nd.load_folds(ROOT / "outputs/handoff/folds_url_5fold.csv")
    y_tr = np.array([LABELS.index(s) for s in train["clarity_label"]], dtype=int)
    y_tr9 = train["evasion_label"].to_numpy()
    y_tr_str = train["clarity_label"].to_numpy()

    # 1. Dense & Lexical Evidence features
    f_tr_p, f_dv_p = cache_dir / "dense_tr.csv", cache_dir / "dense_dv.csv"
    if not f_tr_p.exists():
        nd.extract_now_dong_features(train).to_csv(f_tr_p, index=False)
        nd.extract_now_dong_features(dev).to_csv(f_dv_p, index=False)
    dense_tr = pd.read_csv(f_tr_p)
    dense_dv = pd.read_csv(f_dv_p)

    l_tr_p, l_dv_p = cache_dir / "lex_tr.csv", cache_dir / "lex_dv.csv"
    if not l_tr_p.exists():
        extract_lexical_evidence(train).to_csv(l_tr_p, index=False)
        extract_lexical_evidence(dev).to_csv(l_dv_p, index=False)
    lex_tr = pd.read_csv(l_tr_p)
    lex_dv = pd.read_csv(l_dv_p)

    sem_tr = pd.read_csv(out_dir / "semantic_evidence_train.csv")
    sem_dv = pd.read_csv(out_dir / "semantic_evidence_dev.csv")

    # 2. Depth-2 Nested Base Cache (L2, L3a, L3b)
    base_npz = cache_dir / "base_depth2.npz"
    todo_bans = [()] + [b for size in range(1, 3) for b in combinations(range(1, 6), size)]
    if not base_npz.exists():
        print(f"Fitting {len(todo_bans)} depth-2 base splits (L2/L3a/L3b)...", flush=True)
        X_tr_d = dense_tr.to_numpy(dtype=np.float64)
        X_dv_d = dense_dv.to_numpy(dtype=np.float64)
        tasks = [(b, train, dev, X_tr_d, X_dv_d, folds, y_tr_str, y_tr9) for b in todo_bans]
        save_d = {}
        with ProcessPoolExecutor(max_workers=4) as pool:
            for ban, va_idx, p2, p3, p9 in pool.map(ladder._fit_base_excluded, tasks):
                tag = "".join(map(str, ban)) or "full"
                save_d[f"ix_{tag}"] = va_idx
                save_d[f"p2_{tag}"] = p2
                save_d[f"p3_{tag}"] = p3
                save_d[f"p9_{tag}"] = p9
        np.savez(base_npz, **save_d)

    bc = np.load(base_npz)

    def get_oof_probs(excluded: tuple[int, ...] = ()) -> dict[str, np.ndarray]:
        p2 = np.zeros((len(train), 3))
        p3 = np.zeros((len(train), 3))
        p9 = np.zeros((len(train), len(nd.EVASION_LABELS)))
        for i in sorted(set(range(1, 6)) - set(excluded)):
            tag = "".join(map(str, sorted((*excluded, i))))
            ix = bc[f"ix_{tag}"]
            use = folds[ix] == i
            p2[ix[use]] = bc[f"p2_{tag}"][use]
            p3[ix[use]] = bc[f"p3_{tag}"][use]
            p9[ix[use]] = bc[f"p9_{tag}"][use]
        return {"l2": p2, "l3a": p3, "l3b": ladder.project_9to3(p9)}

    oof_base = get_oof_probs(())
    dev_base = {"l2": bc["p2_full"], "l3a": bc["p3_full"], "l3b": ladder.project_9to3(bc["p9_full"])}

    # 3. Load Track 3 Neural Arms
    neural = {}
    for arm in NEURAL_ARMS:
        p = out_dir / f"neural_{arm}.npz"
        if p.exists():
            d = np.load(p)
            neural[arm] = {"oof": d["oof_probs"], "dev": d["dev_probs"]}
            print(f"Loaded neural arm: {arm}", flush=True)

    groups_tr = eligible_groups(train)
    groups_dv = eligible_groups(dev)
    g_folds = np.array([folds[g[0]] for g in groups_tr])
    y_gate_tr = np.array([int(np.ptp(y_tr[g]) > 0) for g in groups_tr])
    y_dv = np.array([LABELS.index(s) for s in dev["clarity_label"]], dtype=int)
    y_gate_dv = np.array([int(np.ptp(y_dv[g]) > 0) for g in groups_dv])

    # === TRACK 1A: Pairwise Ranking Ablation (209 Train / 19 Dev) ===
    lex_cols = list(lex_tr.columns)
    aux_cols = [
        "cw_overlap", "all_overlap", "cw_jaccard", "max_sent_overlap", "q_rel_pos_in_iq",
        "min_sent_ncd", "q_exact_in_iq", "q_ends_qmark", "q_is_when", "q_is_howmany",
        "q_starts_wrapper", "match_yesno_polarity", "first15_cw_overlap", "last15_cw_overlap",
    ]
    sem_cols = [
        "sem_max_sim", "sem_top2_mean", "sem_mean_sim", "sem_peak_sharpness",
        "sem_best_sent_rel_pos", "sem_exclusive_gap", "sem_sim_vs_turn_best",
        "sem_sim_vs_turn_mean", "sem_full_qa_sim",
    ]

    X_lex_tr = pd.concat([lex_tr[lex_cols], dense_tr[aux_cols]], axis=1).to_numpy()
    X_lex_dv = pd.concat([lex_dv[lex_cols], dense_dv[aux_cols]], axis=1).to_numpy()
    X_sem_tr = sem_tr[sem_cols].to_numpy()
    X_sem_dv = sem_dv[sem_cols].to_numpy()
    X_l3b_tr = np.column_stack([logodds_ca(oof_base["l3b"]), logodds_ca(oof_base["l3a"]), logodds_ca(oof_base["l2"])])
    X_l3b_dv = np.column_stack([logodds_ca(dev_base["l3b"]), logodds_ca(dev_base["l3a"]), logodds_ca(dev_base["l2"])])

    ref_rank_tr = logodds_ca(oof_base["l3b"])
    ref_rank_dv = logodds_ca(dev_base["l3b"])
    rank_rows = []
    rank_scores_store = {}

    def add_rank_row(name: str, tr_sc: np.ndarray, dv_sc: np.ndarray) -> None:
        r_tr = eval_2q_ranking_boot(train, tr_sc, ref_rank_tr)
        r_dv = eval_2q_ranking_boot(dev, dv_sc, ref_rank_dv)
        rank_scores_store[name] = (tr_sc, dv_sc)
        rank_rows.append({
            "method": name,
            "train_wins": r_tr["wins"],
            "train_total": r_tr["total"],
            "train_acc": round(r_tr["acc"], 4),
            "train_delta_vs_l3b": round(r_tr["delta_vs_ref"], 4),
            "train_ci95": f"[{r_tr['ci_low']:+.4f}, {r_tr['ci_high']:+.4f}]",
            "dev_wins": r_dv["wins"],
            "dev_total": r_dv["total"],
            "dev_acc": round(r_dv["acc"], 4),
        })

    add_rank_row("L3b_LogOdds", ref_rank_tr, ref_rank_dv)
    for rname, Xtr_r, Xdv_r in [
        ("Ranker_Lexical", X_lex_tr, X_lex_dv),
        ("Ranker_SemanticOnly", X_sem_tr, X_sem_dv),
        ("Ranker_Lexical+Semantic", np.hstack([X_lex_tr, X_sem_tr]), np.hstack([X_lex_dv, X_sem_dv])),
        ("Ranker_Lexical+Semantic+L3b", np.hstack([X_lex_tr, X_sem_tr, X_l3b_tr]), np.hstack([X_lex_dv, X_sem_dv, X_l3b_dv])),
    ]:
        sc_tr, sc_dv = fit_and_eval_ranker(Xtr_r, Xdv_r, y_tr, groups_tr, folds)
        add_rank_row(rname, sc_tr, sc_dv)

    for arm, nd_d in neural.items():
        add_rank_row(f"Neural_{arm}", logodds_ca(nd_d["oof"]), logodds_ca(nd_d["dev"]))

    if neural:
        n_tr = np.column_stack([logodds_ca(neural[a]["oof"]) for a in sorted(neural)])
        n_dv = np.column_stack([logodds_ca(neural[a]["dev"]) for a in sorted(neural)])
        sc_tr, sc_dv = fit_and_eval_ranker(
            np.hstack([X_lex_tr, X_sem_tr, X_l3b_tr, n_tr]),
            np.hstack([X_lex_dv, X_sem_dv, X_l3b_dv, n_dv]),
            y_tr, groups_tr, folds,
        )
        add_rank_row("Ranker_Full_Lex+Sem+Neural", sc_tr, sc_dv)

    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(out_dir / "pairwise_ranking_ablation.csv", index=False)
    print("\n=== TRACK 1A: PAIRWISE RANKING ABLATION ===", flush=True)
    print(rank_df.to_string(index=False), flush=True)

    # === TRACK 1B: Divergence Gate Ablation ===
    gate_configs = [
        ("Gate_Baseline_LR", None, None, "lr"),
        ("Gate_PlusSemantic_LR", (sem_tr, sem_dv), None, "lr"),
        ("Gate_PlusSemantic_LGBM", (sem_tr, sem_dv), None, "lgbm"),
    ]
    if neural:
        n_oof_d = {k: v["oof"] for k, v in neural.items()}
        n_dev_d = {k: v["dev"] for k, v in neural.items()}
        gate_configs.extend([
            ("Gate_PlusSem+Neural_LR", (sem_tr, sem_dv), (n_oof_d, n_dev_d), "lr"),
            ("Gate_PlusSem+Neural_LGBM", (sem_tr, sem_dv), (n_oof_d, n_dev_d), "lgbm"),
        ])

    is_2q_tr = np.array([len(g) == 2 for g in groups_tr])
    is_2q_dv = np.array([len(g) == 2 for g in groups_dv])
    gate_rows = []
    gate_preds = {}
    for gname, sem_pair, neu_pair, mtype in gate_configs:
        U_tr = build_gate_features(
            groups_tr, dense_tr, lex_tr, oof_base,
            sem_df=sem_pair[0] if sem_pair else None,
            neural_probs=neu_pair[0] if neu_pair else None,
        )
        U_dv = build_gate_features(
            groups_dv, dense_dv, lex_dv, dev_base,
            sem_df=sem_pair[1] if sem_pair else None,
            neural_probs=neu_pair[1] if neu_pair else None,
        )
        pg_tr, pg_dv = run_gate_cv(U_tr, y_gate_tr, g_folds, U_dv, model_type=mtype)
        gate_preds[gname] = (pg_tr, pg_dv)
        gate_rows.append({
            "gate_model": gname,
            "n_features": U_tr.shape[1],
            "train_all_auc": round(float(roc_auc_score(y_gate_tr, pg_tr)), 4),
            "train_2q_auc": round(float(roc_auc_score(y_gate_tr[is_2q_tr], pg_tr[is_2q_tr])), 4),
            "dev_all_auc": round(float(roc_auc_score(y_gate_dv, pg_dv)), 4),
            "dev_2q_auc": round(float(roc_auc_score(y_gate_dv[is_2q_dv], pg_dv[is_2q_dv])), 4),
        })

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(out_dir / "divergence_gate_ablation.csv", index=False)
    print("\n=== TRACK 1B: DIVERGENCE GATE ABLATION ===", flush=True)
    print(gate_df.to_string(index=False), flush=True)

    # === TRACK 1C: Fixed False-Divergence Pareto Curve ===
    best_rank_key = "Ranker_Lexical+Semantic+L3b"
    best_rank_tr, best_rank_dv = rank_scores_store[best_rank_key]
    spread_tr = np.array([float(np.ptp(best_rank_tr[g])) for g in groups_tr])

    pareto_gates = {
        "Baseline_Gate_LR": gate_preds["Gate_Baseline_LR"][0],
        "Semantic_Gate_LR": gate_preds["Gate_PlusSemantic_LR"][0],
        "Ranker_Spread_Only": spread_tr,
    }
    if "Gate_PlusSem+Neural_LR" in gate_preds:
        pareto_gates["Sem+Neural_Gate_LR"] = gate_preds["Gate_PlusSem+Neural_LR"][0]

    pareto_rows = []
    for gname, g_sc in pareto_gates.items():
        for tgt in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
            p_idx = calibrate_tau_for_falsediv(train, groups_tr, g_folds, oof_base["l3b"], best_rank_tr, g_sc, tgt, scale=1.0)
            sc_p = nd.score_predictions(train, np.array(LABELS)[p_idx])
            pareto_rows.append({
                "gate": gname,
                "target_false_div": tgt,
                "actual_false_div_rate": round(sc_p["turns"]["strict_same"]["false_divergence_rate"], 4),
                "actual_false_div_turns": sc_p["turns"]["strict_same"]["varied_turns"],
                "mixed_exact_turns": sc_p["turns"]["strict_mixed"]["exact_turns"],
                "mixed_exact_rate": round(sc_p["turns"]["strict_mixed"]["exact_rate"], 4),
                "macro_f1": round(sc_p["macro_f1"], 4),
            })
    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(out_dir / "pareto_fixed_falsediv.csv", index=False)

    # === Unified Scoreboard across All Tracks ===
    oof_l3b_pred = np.array(LABELS)[oof_base["l3b"].argmax(1)]
    dev_l3b_pred = np.array(LABELS)[dev_base["l3b"].argmax(1)]
    oof_rce3_pred = np.array(LABELS)[neural["roberta_ce3"]["oof"].argmax(1)] if "roberta_ce3" in neural else oof_l3b_pred

    sb_rows = []

    def add_sb(name: str, oof_p: np.ndarray, dev_p: np.ndarray) -> None:
        s_tr = nd.score_predictions(train, oof_p)
        s_dv = nd.score_predictions(dev, dev_p)
        b_l3b = nd.paired_url_bootstrap(train, oof_p, oof_l3b_pred, n_boot=5000, seed=42)
        b_rce = nd.paired_url_bootstrap(train, oof_p, oof_rce3_pred, n_boot=5000, seed=42)
        sb_rows.append({
            "model": name,
            "oof_macro_f1": round(s_tr["macro_f1"], 4),
            "oof_delta_vs_l3b": f"{b_l3b['delta']:+.4f} [{b_l3b['ci_low']:+.4f}, {b_l3b['ci_high']:+.4f}]",
            "oof_delta_vs_rce3": f"{b_rce['delta']:+.4f} [{b_rce['ci_low']:+.4f}, {b_rce['ci_high']:+.4f}]",
            "oof_mixed_exact": f"{s_tr['turns']['strict_mixed']['exact_turns']}/416 ({100*s_tr['turns']['strict_mixed']['exact_rate']:.1f}%)",
            "oof_same_div": f"{s_tr['turns']['strict_same']['varied_turns']}/480 ({100*s_tr['turns']['strict_same']['false_divergence_rate']:.1f}%)",
            "dev_macro_f1": round(s_dv["macro_f1"], 4),
            "dev_mixed_exact": f"{s_dv['turns']['strict_mixed']['exact_turns']}/37",
            "dev_same_div": f"{s_dv['turns']['strict_same']['varied_turns']}/49",
        })

    add_sb("L3b_MultiViewTFIDF+Zoo_LR9to3", oof_l3b_pred, dev_l3b_pred)
    for arm, nd_d in neural.items():
        add_sb(f"Track3_{arm}", np.array(LABELS)[nd_d["oof"].argmax(1)], np.array(LABELS)[nd_d["dev"].argmax(1)])

    # Ensemble of L3b + best neural models
    if "deberta_ce9to3_pair" in neural and "roberta_ce9to3_pair" in neural:
        ens_oof = 0.35 * oof_base["l3b"] + 0.40 * neural["deberta_ce9to3_pair"]["oof"] + 0.25 * neural["roberta_ce9to3_pair"]["oof"]
        ens_dev = 0.35 * dev_base["l3b"] + 0.40 * neural["deberta_ce9to3_pair"]["dev"] + 0.25 * neural["roberta_ce9to3_pair"]["dev"]
        add_sb("Ensemble_L3b+DeBERTaPair+RoBERTaPair", np.array(LABELS)[ens_oof.argmax(1)], np.array(LABELS)[ens_dev.argmax(1)])

        # Ensemble + Semantic+Neural Gate (tau=0.45) + Full Ranker
        gate_key = "Gate_PlusSem+Neural_LR"
        pg_tr, pg_dv = gate_preds[gate_key]
        rk_tr, rk_dv = rank_scores_store["Ranker_Full_Lex+Sem+Neural"]
        gated_oof = apply_gated_ranker(ens_oof, rk_tr, groups_tr, pg_tr, tau=0.45, scale=1.0)
        gated_dev = apply_gated_ranker(ens_dev, rk_dv, groups_dv, pg_dv, tau=0.45, scale=1.0)
        add_sb("Ensemble+SemNeuralGate+FullRanker", np.array(LABELS)[gated_oof], np.array(LABELS)[gated_dev])

    sb_df = pd.DataFrame(sb_rows)
    sb_df.to_csv(out_dir / "all_tracks_scoreboard.csv", index=False)
    print("\n=== UNIFIED SCOREBOARD (ALL TRACKS) ===", flush=True)
    print(sb_df.to_string(index=False), flush=True)

    # === Generate 4 High-DPI Figures ===
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.bbox"] = "tight"

    # Fig 1: Pareto curve
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for gname, grp in pareto_df.groupby("gate"):
        ax.plot(100 * grp["actual_false_div_rate"], 100 * grp["mixed_exact_rate"], marker="o", linewidth=2, label=gname)
    s_l3b = nd.score_predictions(train, oof_l3b_pred)
    ax.scatter([100 * s_l3b["turns"]["strict_same"]["false_divergence_rate"]], [100 * s_l3b["turns"]["strict_mixed"]["exact_rate"]],
               s=120, marker="*", color="black", zorder=5, label="L3b Uncontrolled")
    ax.set_xlabel("strict_same False Divergence Rate (%) [Lower = Better]")
    ax.set_ylabel("strict_mixed Exact Turn Rate (%) [Higher = Better]")
    ax.set_title("Track 1C: Mixed-Turn Recovery at Fixed False-Divergence Rate (OOF)", fontweight="bold")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_pareto_mixed_vs_falsediv.png")
    plt.close()

    # Fig 2: Pairwise Ranking Ablation
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    rdf = rank_df.sort_values("train_acc")
    y_pos = np.arange(len(rdf))
    ax.barh(y_pos, 100 * rdf["train_acc"], color="#2a9d8f", edgecolor="#222222", linewidth=0.5)
    ax.axvline(50.0, color="gray", linestyle=":", label="Random (50.0%)")
    ax.axvline(57.89, color="#e76f51", linestyle="--", label="L3b (57.9%)")
    for i, v in enumerate(rdf["train_acc"]):
        ax.text(100 * v + 0.6, i, f"{100*v:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rdf["method"], fontsize=8.5)
    ax.set_xlim(40, 88)
    ax.set_xlabel("209-Turn Clear vs Ambivalent Ranking Accuracy (%)")
    ax.set_title("Track 1A & 3: Pairwise Ranking Ablation (Train 5-Fold OOF)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_pairwise_ranking_ablation.png")
    plt.close()

    # Fig 3: Divergence Gate AUC
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(len(gate_df))
    w = 0.25
    ax.bar(x - w, gate_df["train_all_auc"], width=w, label="Train All (896)", color="#264653")
    ax.bar(x, gate_df["train_2q_auc"], width=w, label="Train 2-Q (530)", color="#2a9d8f")
    ax.bar(x + w, gate_df["dev_all_auc"], width=w, label="Dev All (86)", color="#e76f51")
    ax.axhline(0.5, color="gray", linestyle=":")
    for i, r in gate_df.iterrows():
        ax.text(i - w, r["train_all_auc"] + 0.01, f"{r['train_all_auc']:.3f}", ha="center", fontsize=7.5)
        ax.text(i, r["train_2q_auc"] + 0.01, f"{r['train_2q_auc']:.3f}", ha="center", fontsize=7.5)
        ax.text(i + w, r["dev_all_auc"] + 0.01, f"{r['dev_all_auc']:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(gate_df["gate_model"], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0.4, 0.80)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Track 1B: Divergence Gate AUC Progression", fontweight="bold")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_divergence_gate_auc.png")
    plt.close()

    # Fig 4: Neural & Ensemble Scoreboard
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    y_s = np.arange(len(sb_df))
    ax1.barh(y_s, sb_df["oof_macro_f1"], color="#264653", edgecolor="#222222", linewidth=0.5)
    for i, v in enumerate(sb_df["oof_macro_f1"]):
        ax1.text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=8)
    ax1.set_yticks(y_s)
    ax1.set_yticklabels(sb_df["model"], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.45, max(sb_df["oof_macro_f1"]) + 0.06)
    ax1.set_xlabel("Train 5-Fold OOF Macro-F1")
    ax1.set_title("Track 3 & Ensemble Macro-F1", fontweight="bold")

    mixed_p = [float(s.split("(")[1].rstrip("%)")) for s in sb_df["oof_mixed_exact"]]
    div_p = [float(s.split("(")[1].rstrip("%)")) for s in sb_df["oof_same_div"]]
    h_b = 0.36
    ax2.barh(y_s - h_b / 2, mixed_p, height=h_b, color="#2a9d8f", label="strict_mixed Exact % (↑)")
    ax2.barh(y_s + h_b / 2, div_p, height=h_b, color="#e9c46a", label="strict_same False Div % (↓)")
    ax2.set_yticks(y_s)
    ax2.set_yticklabels([""] * len(sb_df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Turn Percentage (%)")
    ax2.set_title("Sub-Question Exact vs False Divergence", fontweight="bold")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_neural_pairwise_ablation.png")
    plt.close()

    with open(out_dir / "all_tracks_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "ranking": rank_rows,
            "gate": gate_rows,
            "scoreboard": sb_rows,
        }, f, indent=2, ensure_ascii=False)
    print("\nSaved all Track 1-3 CSVs, JSON, and 4 figures in", out_dir, flush=True)


if __name__ == "__main__":
    main()
