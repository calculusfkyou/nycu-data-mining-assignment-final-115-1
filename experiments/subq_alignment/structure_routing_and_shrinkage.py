"""High-ROI Leak-Free CPU Experiments:
1. Diagnostic Base-Model x 4-Slice Matrix
2. Structure-Aware Routed Blends (Strict Outer 5-Fold URL CV)
3. Continuous Soft Shrinkage Gate + Soft Ranker (Strict Outer 5-Fold URL CV) + Pareto Curve
4. Nested Class-Prior Multiplier Calibration for Macro-F1
5. URL-Clustered Bootstrap & McNemar + Holm-Bonferroni Statistical Verification
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "now_dong"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as nd  # noqa: E402
import experiment_ladder as ladder  # noqa: E402
import track1_and_synthesis as t1  # noqa: E402
import validation_audit as va  # noqa: E402

LABELS = nd.LABELS

ALL7_KEYS = [
    "l3b",
    "roberta_ce3",
    "roberta_ce9to3",
    "roberta_ce9to3_pair",
    "roberta_ev_ce9to3_pair",
    "deberta_ce3",
    "deberta_ce9to3_pair",
]
NONMULTI_KEYS = ["l3b", "roberta_ce3", "roberta_ce9to3", "deberta_ce3"]
MULTI_KEYS = ["l3b", "roberta_ce9to3", "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce9to3_pair"]


def get_structure_masks(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 100% label-free inference-time masks: (TrueSingleQ, RepeatSubQ, StrictMultiQ)."""
    mask_single = df["turn_size"].eq(1).to_numpy()
    mask_repeat = (df["turn_size"].gt(1) & ~df["no_repeats"]).to_numpy()
    mask_multi = df["no_repeats"].to_numpy()
    assert (mask_single.astype(int) + mask_repeat.astype(int) + mask_multi.astype(int) == 1).all()
    return mask_single, mask_repeat, mask_multi


def fit_nll_simplex(prob_list: list[np.ndarray], y: np.ndarray, l2_reg: float = 0.01) -> np.ndarray:
    """Convex NLL simplex optimizer with L2 shrinkage toward uniform weights."""
    m = len(prob_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    p_stack = np.stack(prob_list, axis=0)  # (M, N, 3)
    p_target = p_stack[:, np.arange(len(y)), y]  # (M, N)
    u = np.full(m, 1.0 / m, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        blend_t = np.clip(w @ p_target, 1e-6, 1.0)
        return float(-np.mean(np.log(blend_t)) + l2_reg * np.sum((w - u) ** 2))

    res = minimize(
        obj,
        x0=u,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-9, "maxiter": 300},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / w.sum()


def blend_probs(prob_dict: dict[str, np.ndarray], keys: list[str], w: np.ndarray) -> np.ndarray:
    out = np.zeros_like(prob_dict[keys[0]], dtype=np.float64)
    for k, wk in zip(keys, w):
        out += float(wk) * prob_dict[k]
    out = np.clip(out, 1e-9, 1.0)
    return out / out.sum(axis=1, keepdims=True)


def run_nested_routed_blend(
    oof_dict: dict[str, np.ndarray],
    dev_dict: dict[str, np.ndarray],
    y_tr: np.ndarray,
    folds: np.ndarray,
    routes_tr: list[tuple[str, np.ndarray, list[str], float]],
    routes_dv: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Fit NLL simplex weights strictly inside each outer fold k and on full train for Dev."""
    oof_out = np.zeros((len(y_tr), 3), dtype=np.float64)
    dev_out = np.zeros((len(dev_dict[ALL7_KEYS[0]]), 3), dtype=np.float64)
    full_weights: dict[str, np.ndarray] = {}

    for fd in range(1, 6):
        tr_mask = folds != fd
        va_mask = folds == fd
        for _, r_mask, keys, l2_reg in routes_tr:
            fit_ix = tr_mask & r_mask
            pred_ix = va_mask & r_mask
            w = fit_nll_simplex([oof_dict[k][fit_ix] for k in keys], y_tr[fit_ix], l2_reg=l2_reg)
            oof_out[pred_ix] = blend_probs({k: oof_dict[k][pred_ix] for k in keys}, keys, w)

    for (r_name, r_mask, keys, l2_reg), dv_mask in zip(routes_tr, routes_dv):
        w_full = fit_nll_simplex([oof_dict[k][r_mask] for k in keys], y_tr[r_mask], l2_reg=l2_reg)
        full_weights[r_name] = w_full
        dev_out[dv_mask] = blend_probs({k: dev_dict[k][dv_mask] for k in keys}, keys, w_full)

    assert not np.isnan(oof_out).any() and not np.isnan(dev_out).any()
    return oof_out, dev_out, full_weights


def apply_soft_shrinkage(
    probs: np.ndarray,
    groups: list[np.ndarray],
    gate_p: np.ndarray,
    alpha_min: float,
    beta: float,
    center: float,
    group_means: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Continuous shrinkage toward turn-mean probabilities controlled by leak-free gate_p."""
    out = probs.copy()
    alphas = alpha_min + (1.0 - alpha_min) / (1.0 + np.exp(-beta * (gate_p - center)))
    for gi, g in enumerate(groups):
        a = float(alphas[gi])
        p_mean = group_means[gi] if group_means is not None else probs[g].mean(axis=0, keepdims=True)
        out[g] = (1.0 - a) * p_mean + a * probs[g]
    return out


def apply_soft_shrinkage_and_ranker(
    probs: np.ndarray,
    rank_scores: np.ndarray,
    groups: list[np.ndarray],
    gate_p: np.ndarray,
    alpha_min: float,
    beta: float,
    center: float,
    lam: float,
    group_means: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Soft shrinkage + smooth gate-weighted pairwise C-vs-A log-odds shift preserving p[:, 2]."""
    out = apply_soft_shrinkage(probs, groups, gate_p, alpha_min, beta, center, group_means=group_means)
    if lam == 0.0:
        return out
    for gi, g in enumerate(groups):
        r_c = rank_scores[g] - rank_scores[g].mean()
        delta = lam * float(gate_p[gi]) * r_c
        p0 = np.clip(out[g, 0], 1e-7, 1.0)
        p1 = np.clip(out[g, 1], 1e-7, 1.0)
        p2 = np.clip(out[g, 2], 0.0, 1.0 - 1e-7)
        rem = 1.0 - p2
        lp0 = np.log(p0) + 0.5 * delta
        lp1 = np.log(p1) - 0.5 * delta
        m = np.maximum(lp0, lp1)
        e0 = np.exp(lp0 - m)
        e1 = np.exp(lp1 - m)
        denom = e0 + e1
        out[g, 0] = rem * (e0 / denom)
        out[g, 1] = rem * (e1 / denom)
    return out


def tune_and_apply_soft_shrinkage_nested(
    oof_probs: np.ndarray,
    dev_probs: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    groups_tr: list[np.ndarray],
    groups_dv: list[np.ndarray],
    pg_tr: np.ndarray,
    pg_dv: np.ndarray,
    rk_tr: np.ndarray | None = None,
    rk_dv: np.ndarray | None = None,
    use_ranker: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tune soft shrinkage (and optional ranker lambda) strictly inside each outer fold."""
    alpha_grid = [0.0, 0.2, 0.4, 0.6, 0.8]
    beta_grid = [4.0, 8.0, 12.0]
    center_grid = [0.35, 0.45, 0.55]
    lam_grid = [0.15, 0.30, 0.50] if use_ranker else [0.0]

    g_folds = np.array([folds[g[0]] for g in groups_tr])
    group_means_tr = [oof_probs[g].mean(axis=0, keepdims=True) for g in groups_tr]
    group_means_dv = [dev_probs[g].mean(axis=0, keepdims=True) for g in groups_dv]

    oof_shrunk = oof_probs.copy()
    chosen_params = []

    def _fit_params(tr_row_mask: np.ndarray, tr_g_idx: list[int]) -> tuple[float, float, float, float]:
        sub_groups = [groups_tr[i] for i in tr_g_idx]
        sub_pg = pg_tr[tr_g_idx]
        sub_means = [group_means_tr[i] for i in tr_g_idx]
        base_f1 = f1_score(y_tr[tr_row_mask], oof_probs[tr_row_mask].argmax(1), average="macro")
        best_score = base_f1 - 1e-6
        best_p = (1.0, 8.0, 0.45, 0.0)
        work = oof_probs.copy()
        for a_min in alpha_grid:
            for beta in beta_grid:
                for ctr in center_grid:
                    for lam in lam_grid:
                        if use_ranker:
                            cand = apply_soft_shrinkage_and_ranker(
                                work, rk_tr, sub_groups, sub_pg, a_min, beta, ctr, lam, group_means=sub_means
                            )
                        else:
                            cand = apply_soft_shrinkage(
                                work, sub_groups, sub_pg, a_min, beta, ctr, group_means=sub_means
                            )
                        sc = f1_score(y_tr[tr_row_mask], cand[tr_row_mask].argmax(1), average="macro")
                        # tiny regularization toward moderate shrinkage for tie-breaking
                        reg_pen = 1e-4 * ((1.0 - a_min) ** 2 + lam ** 2)
                        if sc - reg_pen > best_score:
                            best_score = sc - reg_pen
                            best_p = (a_min, beta, ctr, lam)
        return best_p

    for fd in range(1, 6):
        tr_row = folds != fd
        va_row = folds == fd
        tr_g = [i for i, gf in enumerate(g_folds) if gf != fd]
        va_g = [i for i, gf in enumerate(g_folds) if gf == fd]
        a_min, beta, ctr, lam = _fit_params(tr_row, tr_g)
        chosen_params.append((a_min, beta, ctr, lam))
        sub_groups_va = [groups_tr[i] for i in va_g]
        sub_pg_va = pg_tr[va_g]
        sub_means_va = [group_means_tr[i] for i in va_g]
        if use_ranker:
            tmp = apply_soft_shrinkage_and_ranker(
                oof_probs, rk_tr, sub_groups_va, sub_pg_va, a_min, beta, ctr, lam, group_means=sub_means_va
            )
        else:
            tmp = apply_soft_shrinkage(
                oof_probs, sub_groups_va, sub_pg_va, a_min, beta, ctr, group_means=sub_means_va
            )
        oof_shrunk[va_row] = tmp[va_row]

    # Full-train fit for Dev
    all_tr_row = np.ones(len(y_tr), dtype=bool)
    a_full, b_full, c_full, l_full = _fit_params(all_tr_row, list(range(len(groups_tr))))
    if use_ranker:
        dev_shrunk = apply_soft_shrinkage_and_ranker(
            dev_probs, rk_dv, groups_dv, pg_dv, a_full, b_full, c_full, l_full, group_means=group_means_dv
        )
    else:
        dev_shrunk = apply_soft_shrinkage(
            dev_probs, groups_dv, pg_dv, a_full, b_full, c_full, group_means=group_means_dv
        )

    info = {"fold_params": chosen_params, "full_params": (a_full, b_full, c_full, l_full)}
    return oof_shrunk, dev_shrunk, info


def fit_class_multipliers(probs: np.ndarray, y: np.ndarray, reg: float = 0.02) -> np.ndarray:
    """Tune class multipliers [1.0, m1, m2] optimizing Macro-F1 with L2 penalty toward 1.0."""
    m1_grid = np.linspace(0.75, 1.25, 21)
    m2_grid = np.linspace(0.65, 1.50, 35)
    best_obj = -1e9
    best_m = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    for m1 in m1_grid:
        p1 = probs[:, 1] * m1
        p0 = probs[:, 0]
        for m2 in m2_grid:
            p2 = probs[:, 2] * m2
            pred = np.argmax(np.column_stack([p0, p1, p2]), axis=1)
            f1 = f1_score(y, pred, average="macro")
            obj = f1 - reg * ((m1 - 1.0) ** 2 + (m2 - 1.0) ** 2)
            if obj > best_obj:
                best_obj = obj
                best_m = np.array([1.0, float(m1), float(m2)], dtype=np.float64)
    return best_m


def run_class_mult_nested(
    oof_probs: np.ndarray,
    dev_probs: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    reg: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oof_pred = np.zeros(len(y_tr), dtype=int)
    for fd in range(1, 6):
        tr = folds != fd
        va = folds == fd
        m = fit_class_multipliers(oof_probs[tr], y_tr[tr], reg=reg)
        oof_pred[va] = (oof_probs[va] * m).argmax(1)
    m_full = fit_class_multipliers(oof_probs, y_tr, reg=reg)
    dev_pred = (dev_probs * m_full).argmax(1)
    return oof_pred, dev_pred, m_full


def url_bootstrap_macro_f1_diff(
    df_ann: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """5,000-URL paired bootstrap CI for Macro-F1(A) - Macro-F1(B)."""
    y_idx = np.array([LABELS.index(s) for s in df_ann["clarity_label"]], dtype=int)
    pa_idx = np.array([LABELS.index(s) for s in pred_a], dtype=int)
    pb_idx = np.array([LABELS.index(s) for s in pred_b], dtype=int)

    urls = df_ann["url_key"].to_numpy()
    uniq_u, inv = np.unique(urls, return_inverse=True)
    n_u = len(uniq_u)

    def _per_url_cm(p_idx: np.ndarray) -> np.ndarray:
        cm = np.zeros((n_u, 3, 3), dtype=np.float64)
        np.add.at(cm, (inv, y_idx, p_idx), 1.0)
        return cm

    cm_a = _per_url_cm(pa_idx)
    cm_b = _per_url_cm(pb_idx)

    def _macro_f1_from_cm(cm: np.ndarray) -> np.ndarray:
        # cm shape: (..., 3, 3)
        tp = np.diagonal(cm, axis1=-2, axis2=-1)
        fp = cm.sum(axis=-2) - tp
        fn = cm.sum(axis=-1) - tp
        denom = 2.0 * tp + fp + fn
        f1 = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
        return f1.mean(axis=-1)

    obs = float(_macro_f1_from_cm(cm_a.sum(0)) - _macro_f1_from_cm(cm_b.sum(0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    boot_a = _macro_f1_from_cm(cm_a[idx].sum(axis=1))
    boot_b = _macro_f1_from_cm(cm_b[idx].sum(axis=1))
    lo, hi = np.percentile(boot_a - boot_b, [2.5, 97.5])
    return obs, float(lo), float(hi)


def main() -> None:
    out_dir = ROOT / "outputs" / "subq_alignment"
    cache_dir = out_dir / "cache"

    train_raw, dev_raw, eval_raw = nd.load_datasets(ROOT / "data")
    train = nd.annotate_turns(train_raw, labeled=True)
    dev = nd.annotate_turns(dev_raw, labeled=True)
    eval_df = nd.annotate_turns(eval_raw, labeled=False)
    folds = nd.load_folds(ROOT / "outputs" / "handoff" / "folds_url_5fold.csv")

    y_tr = np.array([LABELS.index(s) for s in train["clarity_label"]], dtype=int)
    y_dv = np.array([LABELS.index(s) for s in dev["clarity_label"]], dtype=int)

    # Load 9 leak-free Layer-1 probability matrices
    bc = np.load(cache_dir / "base_depth2.npz")
    p2, p3, p9 = np.zeros((len(train), 3)), np.zeros((len(train), 3)), np.zeros((len(train), len(nd.EVASION_LABELS)))
    for fd in range(1, 6):
        ix = bc[f"ix_{fd}"]
        p2[ix], p3[ix], p9[ix] = bc[f"p2_{fd}"], bc[f"p3_{fd}"], bc[f"p9_{fd}"]

    oof_dict = {"l2": p2, "l3a": p3, "l3b": ladder.project_9to3(p9)}
    dev_dict = {"l2": bc["p2_full"], "l3a": bc["p3_full"], "l3b": ladder.project_9to3(bc["p9_full"])}
    neural_arms = [
        "roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair",
        "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair",
    ]
    for a in neural_arms:
        npz = np.load(out_dir / f"neural_{a}.npz")
        oof_dict[a] = npz["oof_probs"]
        dev_dict[a] = npz["dev_probs"]
        assert not np.isnan(oof_dict[a]).any() and not np.isnan(dev_dict[a]).any()

    # Load leak-free Text+BGE Gate & Ranker features
    sem_tr = pd.read_csv(out_dir / "semantic_evidence_train.csv")
    sem_dv = pd.read_csv(out_dir / "semantic_evidence_dev.csv")
    lex_tr = pd.read_csv(cache_dir / "lex_tr.csv")
    lex_dv = pd.read_csv(cache_dir / "lex_dv.csv")
    dense_tr = pd.read_csv(cache_dir / "dense_tr.csv")
    dense_dv = pd.read_csv(cache_dir / "dense_dv.csv")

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
    X_tb_tr = pd.concat([lex_tr[lex_cols], dense_tr[aux_cols], sem_tr[sem_cols]], axis=1).to_numpy()
    X_tb_dv = pd.concat([lex_dv[lex_cols], dense_dv[aux_cols], sem_dv[sem_cols]], axis=1).to_numpy()

    groups_tr = t1.eligible_groups(train)
    groups_dv = t1.eligible_groups(dev)
    g_folds = np.array([folds[g[0]] for g in groups_tr])
    y_gate_tr = np.array([int(np.ptp(y_tr[g]) > 0) for g in groups_tr])

    U_tb_tr = va.build_text_bge_gate_features(groups_tr, dense_tr, lex_tr, sem_tr)
    U_tb_dv = va.build_text_bge_gate_features(groups_dv, dense_dv, lex_dv, sem_dv)
    pg_tb_tr, pg_tb_dv = t1.run_gate_cv(U_tb_tr, y_gate_tr, g_folds, U_tb_dv, model_type="lr")
    rk_tb_tr, rk_tb_dv = t1.fit_and_eval_ranker(X_tb_tr, X_tb_dv, y_tr, groups_tr, folds)

    # Observable structure masks
    tr_single, tr_repeat, tr_multi = get_structure_masks(train)
    dv_single, dv_repeat, dv_multi = get_structure_masks(dev)
    ev_single, ev_repeat, ev_multi = get_structure_masks(eval_df)
    print("=== OBSERVABLE STRUCTURE PARTITION (label-free at inference) ===")
    print(f"Train (n={len(train)}): TrueSingleQ={tr_single.sum()}, RepeatSubQ={tr_repeat.sum()}, StrictMultiQ={tr_multi.sum()}")
    print(f"Dev   (n={len(dev)}): TrueSingleQ={dv_single.sum()}, RepeatSubQ={dv_repeat.sum()}, StrictMultiQ={dv_multi.sum()}")
    print(f"Eval  (n={len(eval_df)}): TrueSingleQ={ev_single.sum()}, RepeatSubQ={ev_repeat.sum()}, StrictMultiQ={ev_multi.sum()}")

    # Part A: Diagnostic Base-Model x 4-Slice Matrix
    slices_4 = {
        "true_singleq": tr_single,
        "repeat_subq": tr_repeat,
        "strict_same": train["strict_same"].to_numpy(),
        "strict_mixed": train["strict_mixed"].to_numpy(),
    }
    assert sum(int(m.sum()) for m in slices_4.values()) == len(train)

    base_order = ["l2", "l3a", "l3b"] + neural_arms
    mat_rows = []
    for m_name in base_order:
        po = oof_dict[m_name].argmax(1)
        row = {
            "model": m_name,
            "oof_macro_f1": round(float(f1_score(y_tr, po, average="macro")), 4),
            "oof_correct": int((po == y_tr).sum()),
            "dev_macro_f1": round(float(f1_score(y_dv, dev_dict[m_name].argmax(1), average="macro")), 4),
        }
        for sn, mask in slices_4.items():
            row[f"{sn}_corr"] = int((po[mask] == y_tr[mask]).sum())
            row[f"{sn}_acc"] = round(float((po[mask] == y_tr[mask]).mean()), 4)
            row[f"{sn}_f1"] = round(float(f1_score(y_tr[mask], po[mask], labels=[0, 1, 2], average="macro", zero_division=0)), 4)
        mat_rows.append(row)
    mat_df = pd.DataFrame(mat_rows)
    mat_df.to_csv(out_dir / "roi_fast_base_slice_matrix.csv", index=False)
    print("\n=== PART A: BASE MODEL x 4-SLICE MATRIX ===")
    print(mat_df.to_string(index=False))

    # Part B: Global vs Structure-Aware Routed Blends (Strict Outer 5-Fold URL CV)
    ens_raw_oof = 0.35 * oof_dict["l3b"] + 0.40 * oof_dict["deberta_ce9to3_pair"] + 0.25 * oof_dict["roberta_ce9to3_pair"]
    ens_raw_dev = 0.35 * dev_dict["l3b"] + 0.40 * dev_dict["deberta_ce9to3_pair"] + 0.25 * dev_dict["roberta_ce9to3_pair"]

    global_oof, global_dev, w_global = run_nested_routed_blend(
        oof_dict, dev_dict, y_tr, folds,
        routes_tr=[("global_all7", np.ones(len(train), dtype=bool), ALL7_KEYS, 0.01)],
        routes_dv=[np.ones(len(dev), dtype=bool)],
    )
    route2_oof, route2_dev, w_route2 = run_nested_routed_blend(
        oof_dict, dev_dict, y_tr, folds,
        routes_tr=[
            ("non_strict_multi", tr_single | tr_repeat, NONMULTI_KEYS, 0.01),
            ("strict_multi", tr_multi, MULTI_KEYS, 0.01),
        ],
        routes_dv=[dv_single | dv_repeat, dv_multi],
    )
    route3_oof, route3_dev, w_route3 = run_nested_routed_blend(
        oof_dict, dev_dict, y_tr, folds,
        routes_tr=[
            ("true_singleq", tr_single, ALL7_KEYS, 0.01),
            ("repeat_subq", tr_repeat, ALL7_KEYS, 0.10),
            ("strict_multi", tr_multi, ALL7_KEYS, 0.01),
        ],
        routes_dv=[dv_single, dv_repeat, dv_multi],
    )

    print("\n=== PART B: FULL-TRAIN LEARNED ROUTE WEIGHTS ===")
    print("Global_All7:", dict(zip(ALL7_KEYS, np.round(w_global["global_all7"], 4))))
    print("Route2 non_strict_multi:", dict(zip(NONMULTI_KEYS, np.round(w_route2["non_strict_multi"], 4))))
    print("Route2 strict_multi:", dict(zip(MULTI_KEYS, np.round(w_route2["strict_multi"], 4))))
    for rn in ["true_singleq", "repeat_subq", "strict_multi"]:
        print(f"Route3 {rn}:", dict(zip(ALL7_KEYS, np.round(w_route3[rn], 4))))

    # Pick best Part B backbone (between Global_All7 and StructRouted_2Route)
    f1_g = f1_score(y_tr, global_oof.argmax(1), average="macro")
    f1_r2 = f1_score(y_tr, route2_oof.argmax(1), average="macro")
    best_b_name = "StructRouted_2Route_NLL_Nested" if f1_r2 >= f1_g else "Global_All7_NLL_Nested"
    best_b_oof, best_b_dev = (route2_oof, route2_dev) if f1_r2 >= f1_g else (global_oof, global_dev)
    print(f"\nSelected Part B backbone for Part C/D: {best_b_name} (OOF F1={max(f1_g, f1_r2):.4f})")

    # Part C: Continuous Soft Shrinkage Gate + Soft Ranker (Strict Outer 5-Fold URL CV)
    raw_soft_oof, raw_soft_dev, info_raw_soft = tune_and_apply_soft_shrinkage_nested(
        ens_raw_oof, ens_raw_dev, y_tr, folds, groups_tr, groups_dv, pg_tb_tr, pg_tb_dv, use_ranker=False
    )
    b_soft_oof, b_soft_dev, info_b_soft = tune_and_apply_soft_shrinkage_nested(
        best_b_oof, best_b_dev, y_tr, folds, groups_tr, groups_dv, pg_tb_tr, pg_tb_dv, use_ranker=False
    )
    b_softrk_oof, b_softrk_dev, info_b_softrk = tune_and_apply_soft_shrinkage_nested(
        best_b_oof, best_b_dev, y_tr, folds, groups_tr, groups_dv, pg_tb_tr, pg_tb_dv,
        rk_tr=rk_tb_tr, rk_dv=rk_tb_dv, use_ranker=True,
    )
    print("\n=== PART C: NESTED SOFT SHRINKAGE SELECTED PARAMS ===")
    print("Ensemble_Raw+SoftShrink:", info_raw_soft)
    print(f"{best_b_name}+SoftShrink:", info_b_soft)
    print(f"{best_b_name}+SoftShrink+Ranker:", info_b_softrk)

    # Pareto curve: Soft Shrinkage vs Hard Gate on best_b backbone
    pareto_rows = []
    for a_min in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        po_p = apply_soft_shrinkage(best_b_oof, groups_tr, pg_tb_tr, a_min, 8.0, 0.45).argmax(1)
        pd_p = apply_soft_shrinkage(best_b_dev, groups_dv, pg_tb_dv, a_min, 8.0, 0.45).argmax(1)
        po_lbl = np.array(LABELS)[po_p]
        pd_lbl = np.array(LABELS)[pd_p]
        so = nd.score_predictions(train, po_lbl)
        sd = nd.score_predictions(dev, pd_lbl)
        _, se, scw, sfd = va.same_turn_breakdown(train, po_lbl)
        pareto_rows.append({
            "method": "SoftShrink(beta=8,center=0.45)",
            "param": f"alpha_min={a_min}",
            "oof_macro_f1": round(so["macro_f1"], 4),
            "mixed_exact": so["turns"]["strict_mixed"]["exact_turns"],
            "same_exact": se,
            "same_const_wrong": scw,
            "same_false_div": sfd,
            "dev_macro_f1": round(sd["macro_f1"], 4),
            "dev_mixed_exact": sd["turns"]["strict_mixed"]["exact_turns"],
        })
    for tau in [0.0, 0.30, 0.40, 0.45, 0.50, 0.60, 0.70, 1.0]:
        po_p = va.apply_gate_only(best_b_oof, groups_tr, pg_tb_tr, tau=tau)
        pd_p = va.apply_gate_only(best_b_dev, groups_dv, pg_tb_dv, tau=tau)
        po_lbl = np.array(LABELS)[po_p]
        pd_lbl = np.array(LABELS)[pd_p]
        so = nd.score_predictions(train, po_lbl)
        sd = nd.score_predictions(dev, pd_lbl)
        _, se, scw, sfd = va.same_turn_breakdown(train, po_lbl)
        pareto_rows.append({
            "method": "HardGate",
            "param": f"tau={tau}",
            "oof_macro_f1": round(so["macro_f1"], 4),
            "mixed_exact": so["turns"]["strict_mixed"]["exact_turns"],
            "same_exact": se,
            "same_const_wrong": scw,
            "same_false_div": sfd,
            "dev_macro_f1": round(sd["macro_f1"], 4),
            "dev_mixed_exact": sd["turns"]["strict_mixed"]["exact_turns"],
        })
    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(out_dir / "roi_fast_shrinkage_pareto.csv", index=False)
    print("\n=== PARETO CURVE: SOFT SHRINKAGE vs HARD GATE ===")
    print(pareto_df.to_string(index=False))

    # Part D: Leak-Free Class-Prior Multiplier Calibration (Strict Outer 5-Fold URL CV)
    cm_b_oof, cm_b_dev, m_b_full = run_class_mult_nested(best_b_oof, best_b_dev, y_tr, folds, reg=0.02)
    cm_bs_oof, cm_bs_dev, m_bs_full = run_class_mult_nested(b_soft_oof, b_soft_dev, y_tr, folds, reg=0.02)
    print("\n=== PART D: FULL-TRAIN CLASS MULTIPLIERS [C, A, N] ===")
    print(f"{best_b_name}: {np.round(m_b_full, 4)}")
    print(f"{best_b_name}+SoftShrink: {np.round(m_bs_full, 4)}")

    # Part E: Scoreboard & Statistical Tests
    arms = [
        ("L3b_MultiViewTFIDF+Zoo_LR9to3", oof_dict["l3b"].argmax(1), dev_dict["l3b"].argmax(1)),
        ("Track3_roberta_ce3", oof_dict["roberta_ce3"].argmax(1), dev_dict["roberta_ce3"].argmax(1)),
        ("Track3_roberta_ce9to3", oof_dict["roberta_ce9to3"].argmax(1), dev_dict["roberta_ce9to3"].argmax(1)),
        ("Ensemble_Raw", ens_raw_oof.argmax(1), ens_raw_dev.argmax(1)),
        ("Ensemble_Raw+TextBGE_GateOnly_tau045", va.apply_gate_only(ens_raw_oof, groups_tr, pg_tb_tr, tau=0.45), va.apply_gate_only(ens_raw_dev, groups_dv, pg_tb_dv, tau=0.45)),
        ("Ensemble_Raw+SoftShrink_Nested", raw_soft_oof.argmax(1), raw_soft_dev.argmax(1)),
        ("Global_All7_NLL_Nested", global_oof.argmax(1), global_dev.argmax(1)),
        ("StructRouted_2Route_NLL_Nested", route2_oof.argmax(1), route2_dev.argmax(1)),
        ("StructRouted_3Route_NLL_Nested", route3_oof.argmax(1), route3_dev.argmax(1)),
        (f"{best_b_name}+SoftShrink_Nested", b_soft_oof.argmax(1), b_soft_dev.argmax(1)),
        (f"{best_b_name}+SoftShrink+Ranker_Nested", b_softrk_oof.argmax(1), b_softrk_dev.argmax(1)),
        (f"{best_b_name}+ClassMult_Nested", cm_b_oof, cm_b_dev),
        (f"{best_b_name}+SoftShrink+ClassMult_Nested", cm_bs_oof, cm_bs_dev),
    ]

    sb_rows = []
    pred_oof_lbl: dict[str, np.ndarray] = {}
    pred_dev_lbl: dict[str, np.ndarray] = {}
    y_lbl = train["clarity_label"].to_numpy()

    for name, o_idx, d_idx in arms:
        po = np.array(LABELS)[o_idx]
        pdv = np.array(LABELS)[d_idx]
        pred_oof_lbl[name] = po
        pred_dev_lbl[name] = pdv
        so = nd.score_predictions(train, po)
        sd = nd.score_predictions(dev, pdv)
        _, se_tr, scw_tr, sfd_tr = va.same_turn_breakdown(train, po)
        _, se_dv, scw_dv, sfd_dv = va.same_turn_breakdown(dev, pdv)
        sb_rows.append({
            "model": name,
            "oof_macro_f1": round(so["macro_f1"], 4),
            "oof_correct_rows": int((po == y_lbl).sum()),
            "true_singleq_correct": int((po[slices_4["true_singleq"]] == y_lbl[slices_4["true_singleq"]]).sum()),
            "repeat_subq_correct": int((po[slices_4["repeat_subq"]] == y_lbl[slices_4["repeat_subq"]]).sum()),
            "strict_same_correct": int((po[slices_4["strict_same"]] == y_lbl[slices_4["strict_same"]]).sum()),
            "strict_mixed_correct": int((po[slices_4["strict_mixed"]] == y_lbl[slices_4["strict_mixed"]]).sum()),
            "oof_mixed_exact": f"{so['turns']['strict_mixed']['exact_turns']}/416",
            "oof_same_exact": f"{se_tr}/480",
            "oof_same_const_wrong": f"{scw_tr}/480",
            "oof_same_false_div": f"{sfd_tr}/480",
            "dev_macro_f1": round(sd["macro_f1"], 4),
            "dev_mixed_exact": f"{sd['turns']['strict_mixed']['exact_turns']}/37",
            "dev_same_exact": f"{se_dv}/49",
            "dev_same_const_wrong": f"{scw_dv}/49",
            "dev_same_false_div": f"{sfd_dv}/49",
        })

    sb_df = pd.DataFrame(sb_rows)
    sb_df.to_csv(out_dir / "roi_fast_ablation_scoreboard.csv", index=False)
    print("\n=== PART E: FULL LEAK-FREE SCOREBOARD ===")
    print(sb_df.to_string(index=False))

    # Statistical significance vs anchors
    def turn_exact(pred: np.ndarray, subset: str) -> pd.Series:
        ix = train[subset]
        keys = train.loc[ix, "turn_key"]
        return pd.Series(pred, index=train.index).loc[ix].eq(train.loc[ix, "clarity_label"]).groupby(keys).all()

    def turn_varied(pred: np.ndarray, subset: str) -> pd.Series:
        ix = train[subset]
        keys = train.loc[ix, "turn_key"]
        return pd.Series(pred, index=train.index).loc[ix].groupby(keys).nunique().gt(1)

    stat_pairs = [
        ("StructRouted_2Route_NLL_Nested", "Ensemble_Raw"),
        ("StructRouted_2Route_NLL_Nested", "Track3_roberta_ce3"),
        ("StructRouted_2Route_NLL_Nested", "L3b_MultiViewTFIDF+Zoo_LR9to3"),
        ("Global_All7_NLL_Nested", "Ensemble_Raw"),
        (f"{best_b_name}+SoftShrink_Nested", best_b_name),
        (f"{best_b_name}+SoftShrink_Nested", "Ensemble_Raw"),
        (f"{best_b_name}+SoftShrink+ClassMult_Nested", "Ensemble_Raw"),
    ]
    stat_rows = []
    raw_ps = []
    for a_n, b_n in stat_pairs:
        pa, pb = pred_oof_lbl[a_n], pred_oof_lbl[b_n]
        f1_diff, f1_lo, f1_hi = url_bootstrap_macro_f1_diff(train, pa, pb)

        am, bm = turn_exact(pa, "strict_mixed"), turn_exact(pb, "strict_mixed")
        wm, lm = int((am & ~bm).sum()), int((~am & bm).sum())
        pm = float(binomtest(wm, wm + lm, 0.5).pvalue) if (wm + lm) > 0 else 1.0
        _, ci_m_lo, ci_m_hi = va.url_bootstrap_turn_rate_diff(train, pa, pb, "strict_mixed", "exact")

        as_v, bs_v = turn_varied(pa, "strict_same"), turn_varied(pb, "strict_same")
        fs, rs = int((~as_v & bs_v).sum()), int((as_v & ~bs_v).sum())
        ps = float(binomtest(fs, fs + rs, 0.5).pvalue) if (fs + rs) > 0 else 1.0
        _, ci_s_lo, ci_s_hi = va.url_bootstrap_turn_rate_diff(train, pa, pb, "strict_same", "false_div")

        stat_rows.append({
            "model_a": a_n,
            "model_b": b_n,
            "oof_f1_diff": round(f1_diff, 4),
            "oof_f1_url_ci95": f"[{f1_lo:+.4f}, {f1_hi:+.4f}]",
            "mixed_exact_net": wm - lm,
            "mixed_exact_p": round(pm, 6),
            "mixed_url_ci95": f"[{100*ci_m_lo:+.2f}, {100*ci_m_hi:+.2f}] pp",
            "same_falsediv_net_reduced": fs - rs,
            "same_falsediv_p": round(ps, 6),
            "same_falsediv_url_ci95": f"[{100*ci_s_lo:+.2f}, {100*ci_s_hi:+.2f}] pp",
        })
        raw_ps.extend([pm, ps])

    holm = va.holm_bonferroni(raw_ps)
    for i, r in enumerate(stat_rows):
        r["mixed_exact_p_holm"] = holm[2 * i]
        r["same_falsediv_p_holm"] = holm[2 * i + 1]

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(out_dir / "roi_fast_mcnemar_url_stats.csv", index=False)
    print("\n=== PART E: STATISTICAL TESTS (URL BOOTSTRAP + MCNEMAR + HOLM) ===")
    print(stat_df.to_string(index=False))


if __name__ == "__main__":
    main()
