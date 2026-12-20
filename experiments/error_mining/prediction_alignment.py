"""Phase A/B helper: Align & verify ALL cached OOF (3,448) and Dev (308) predictions,
re-materialize existing deterministic Layer-2 pipelines for error auditing, and reconstruct
a TRUE Depth-2 Nested Traditional-ML NLL blend vs Outer-OOF blend to measure contamination.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common_em import (
    EXT_CACHE_DIR,
    LABELS,
    LABEL_TO_IDX,
    LOCAL_CACHE_DIR,
    ROOT,
    SUBQ_CACHE_DIR,
    SUBQ_OUT_DIR,
    ensure_dirs,
    load_core_splits,
    macro_f1_idx,
    y_to_idx,
)

sys.path.insert(0, str(ROOT / "src" / "now_dong"))
sys.path.insert(0, str(ROOT / "experiments" / "subq_alignment"))
import common as nd  # noqa: E402
import experiment_ladder as ladder  # noqa: E402
import structure_routing_and_shrinkage as srs  # noqa: E402
import track1_and_synthesis as t1  # noqa: E402
import validation_audit as va  # noqa: E402


def _check_prob_mat(name: str, p: np.ndarray, expected_n: int) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    assert p.shape == (expected_n, 3), f"{name}: bad shape {p.shape} != ({expected_n}, 3)"
    assert np.isfinite(p).all(), f"{name}: NaN/Inf detected!"
    sums = p.sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-4), f"{name}: row sums deviate from 1 (min={sums.min()}, max={sums.max()})"
    p = np.clip(p, 0.0, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _check_hard(name: str, arr: np.ndarray, expected_n: int) -> np.ndarray:
    assert len(arr) == expected_n, f"{name}: len {len(arr)} != {expected_n}"
    if arr.dtype.kind in ("i", "u"):
        assert set(np.unique(arr)).issubset({0, 1, 2}), f"{name}: unexpected int labels"
        return arr.astype(int)
    vals = set(str(x) for x in arr)
    assert vals.issubset(set(LABELS)), f"{name}: unexpected labels {vals - set(LABELS)}"
    return y_to_idx(arr)


def build_depth2_trad_nll(
    bc: np.lib.npyio.NpzFile,
    y_tr: np.ndarray,
    folds: np.ndarray,
    n_dev: int,
    l2_reg: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compare TRUE Depth-2 Nested NLL Blend vs Non-Nested Outer-OOF NLL Blend on L2+L3a+L3b."""
    n_tr = len(y_tr)
    # Assemble outer OOF probs
    oof_l2 = np.zeros((n_tr, 3))
    oof_l3a = np.zeros((n_tr, 3))
    oof_l3b = np.zeros((n_tr, 3))
    for fd in range(1, 6):
        ix = bc[f"ix_{fd}"]
        oof_l2[ix] = bc[f"p2_{fd}"]
        oof_l3a[ix] = bc[f"p3_{fd}"]
        oof_l3b[ix] = ladder.project_9to3(bc[f"p9_{fd}"])

    dev_l2 = _check_prob_mat("dev_l2", bc["p2_full"], n_dev)
    dev_l3a = _check_prob_mat("dev_l3a", bc["p3_full"], n_dev)
    dev_l3b = _check_prob_mat("dev_l3b", ladder.project_9to3(bc["p9_full"]), n_dev)

    # 1. TRUE Depth-2 nested: when holding out outer fold k, training rows in fold j!=k
    #    use predictions from models excluding BOTH k and j!
    d2_oof = np.zeros((n_tr, 3), dtype=np.float64)
    w_d2_folds = {}
    for k in range(1, 6):
        inner_l2 = np.zeros((n_tr, 3))
        inner_l3a = np.zeros((n_tr, 3))
        inner_l3b = np.zeros((n_tr, 3))
        tr_mask = folds != k
        for j in range(1, 6):
            if j == k:
                continue
            pair_key = "".join(map(str, sorted([k, j])))
            ix_pair = bc[f"ix_{pair_key}"]
            # Select only rows belonging to inner fold j
            sel = folds[ix_pair] == j
            rows_j = ix_pair[sel]
            inner_l2[rows_j] = bc[f"p2_{pair_key}"][sel]
            inner_l3a[rows_j] = bc[f"p3_{pair_key}"][sel]
            inner_l3b[rows_j] = ladder.project_9to3(bc[f"p9_{pair_key}"][sel])
        # Verify every tr_mask row is populated
        assert np.allclose(inner_l2[tr_mask].sum(1), 1.0, atol=1e-4)
        w = srs.fit_nll_simplex([inner_l2[tr_mask], inner_l3a[tr_mask], inner_l3b[tr_mask]], y_tr[tr_mask], l2_reg=l2_reg)
        w_d2_folds[str(k)] = [round(float(x), 4) for x in w]
        va_mask = folds == k
        d2_oof[va_mask] = srs.blend_probs(
            {"l2": oof_l2[va_mask], "l3a": oof_l3a[va_mask], "l3b": oof_l3b[va_mask]},
            ["l2", "l3a", "l3b"], w,
        )

    # 2. Non-nested outer-OOF (audit control)
    outer_oof = np.zeros((n_tr, 3), dtype=np.float64)
    w_outer_folds = {}
    for k in range(1, 6):
        tr_mask = folds != k
        va_mask = folds == k
        w = srs.fit_nll_simplex([oof_l2[tr_mask], oof_l3a[tr_mask], oof_l3b[tr_mask]], y_tr[tr_mask], l2_reg=l2_reg)
        w_outer_folds[str(k)] = [round(float(x), 4) for x in w]
        outer_oof[va_mask] = srs.blend_probs(
            {"l2": oof_l2[va_mask], "l3a": oof_l3a[va_mask], "l3b": oof_l3b[va_mask]},
            ["l2", "l3a", "l3b"], w,
        )

    # Full-train fit for Dev (identical for both)
    w_full = srs.fit_nll_simplex([oof_l2, oof_l3a, oof_l3b], y_tr, l2_reg=l2_reg)
    dev_blend = srs.blend_probs({"l2": dev_l2, "l3a": dev_l3a, "l3b": dev_l3b}, ["l2", "l3a", "l3b"], w_full)

    info = {
        "w_depth2_by_fold": w_d2_folds,
        "w_outer_oof_by_fold": w_outer_folds,
        "w_full_train": [round(float(x), 4) for x in w_full],
        "depth2_oof_f1": round(macro_f1_idx(y_tr, d2_oof.argmax(1)), 5),
        "outer_oof_f1": round(macro_f1_idx(y_tr, outer_oof.argmax(1)), 5),
        "gap_outer_minus_depth2": round(
            macro_f1_idx(y_tr, outer_oof.argmax(1)) - macro_f1_idx(y_tr, d2_oof.argmax(1)), 5
        ),
    }
    return d2_oof, dev_blend, outer_oof, dev_blend.copy(), info


def main() -> None:
    ensure_dirs()
    train, dev, _, folds = load_core_splits()
    n_tr, n_dv = len(train), len(dev)
    y_tr = y_to_idx(train["clarity_label"])
    y_dv = y_to_idx(dev["clarity_label"])

    oof_probs: dict[str, np.ndarray] = {}
    dev_probs: dict[str, np.ndarray] = {}
    oof_preds: dict[str, np.ndarray] = {}
    dev_preds: dict[str, np.ndarray] = {}
    extra_meta: dict = {}

    # 1. Cached outputs/lr/oof.csv & dev_local_preds.csv
    lr_oof = pd.read_csv(ROOT / "outputs" / "lr" / "oof.csv").sort_values("row").reset_index(drop=True)
    assert len(lr_oof) == n_tr
    assert (lr_oof["gold"].to_numpy() == train["clarity_label"].to_numpy()).all(), "lr/oof.csv gold mismatch"
    assert (lr_oof["fold"].to_numpy() == folds).all(), "lr/oof.csv fold mismatch"
    lr_map = {
        "majority": "majority",
        "qa_tfidf": "tfidf",
        "tfidf_basic": "tfidf+basic",
        "tfidf_financial": "tfidf+financial",
        "tfidf_adapted": "tfidf+adapted",
    }
    for m_key, col in lr_map.items():
        oof_preds[m_key] = _check_hard(f"oof_{m_key}", lr_oof[col].to_numpy(), n_tr)

    dev_loc = pd.read_csv(EXT_CACHE_DIR / "dev_local_preds.csv").sort_values("index").reset_index(drop=True)
    assert len(dev_loc) == n_dv
    assert (dev_loc["gold"].to_numpy() == dev["clarity_label"].to_numpy()).all(), "dev_local_preds gold mismatch"
    dev_map = {
        "majority": "Local Majority",
        "q_only_tfidf": "Local Q-only TF-IDF",
        "a_only_tfidf": "Local A-only TF-IDF",
        "qa_tfidf": "Local QA TF-IDF",
        "tfidf_basic": "Local TF-IDF+basic",
        "tfidf_financial": "Local TF-IDF+financial",
        "tfidf_adapted": "Local TF-IDF+adapted",
    }
    for m_key, col in dev_map.items():
        dev_preds[m_key] = _check_hard(f"dev_{m_key}", dev_loc[col].to_numpy(), n_dv)

    # 2. Phase-1 EDA RoBERTa (hard labels)
    rob_oof = pd.read_csv(EXT_CACHE_DIR / "roberta_oof.csv").sort_values("row_idx").reset_index(drop=True)
    rob_dev = pd.read_csv(EXT_CACHE_DIR / "roberta_dev_preds.csv").sort_values("index").reset_index(drop=True)
    assert (rob_oof["gold"].to_numpy() == train["clarity_label"].to_numpy()).all()
    assert (rob_oof["fold"].to_numpy() == folds).all()
    assert (rob_dev["gold"].to_numpy() == dev["clarity_label"].to_numpy()).all()
    oof_preds["eda_roberta_ce3"] = _check_hard("oof_eda_rob", rob_oof["pred"].to_numpy(), n_tr)
    dev_preds["eda_roberta_ce3"] = _check_hard("dev_eda_rob", rob_dev["pred"].to_numpy(), n_dv)

    # 3. base_depth2.npz (L2, L3a, L3b full probs + depth-2)
    bc = np.load(SUBQ_CACHE_DIR / "base_depth2.npz")
    p2, p3, p9 = np.zeros((n_tr, 3)), np.zeros((n_tr, 3)), np.zeros((n_tr, len(nd.EVASION_LABELS)))
    for fd in range(1, 6):
        ix = bc[f"ix_{fd}"]
        p2[ix], p3[ix], p9[ix] = bc[f"p2_{fd}"], bc[f"p3_{fd}"], bc[f"p9_{fd}"]

    oof_probs["l2_lgbm"] = _check_prob_mat("oof_l2", p2, n_tr)
    oof_probs["l3a_lr3"] = _check_prob_mat("oof_l3a", p3, n_tr)
    oof_probs["l3b_lr9to3"] = _check_prob_mat("oof_l3b", ladder.project_9to3(p9), n_tr)
    dev_probs["l2_lgbm"] = _check_prob_mat("dev_l2", bc["p2_full"], n_dv)
    dev_probs["l3a_lr3"] = _check_prob_mat("dev_l3a", bc["p3_full"], n_dv)
    dev_probs["l3b_lr9to3"] = _check_prob_mat("dev_l3b", ladder.project_9to3(bc["p9_full"]), n_dv)

    for k in ["l2_lgbm", "l3a_lr3", "l3b_lr9to3"]:
        oof_preds[k] = oof_probs[k].argmax(1)
        dev_preds[k] = dev_probs[k].argmax(1)

    # True Depth-2 vs Outer-OOF blend for Trad3
    d2_oof, d2_dev, o_oof, o_dev, d2_info = build_depth2_trad_nll(bc, y_tr, folds, n_dv)
    oof_probs["trad3_nll_depth2"] = _check_prob_mat("oof_trad3_d2", d2_oof, n_tr)
    dev_probs["trad3_nll_depth2"] = _check_prob_mat("dev_trad3_d2", d2_dev, n_dv)
    oof_probs["trad3_nll_outer_oof"] = _check_prob_mat("oof_trad3_outer", o_oof, n_tr)
    dev_probs["trad3_nll_outer_oof"] = _check_prob_mat("dev_trad3_outer", o_dev, n_dv)
    for k in ["trad3_nll_depth2", "trad3_nll_outer_oof"]:
        oof_preds[k] = oof_probs[k].argmax(1)
        dev_preds[k] = dev_probs[k].argmax(1)
    extra_meta["depth2_vs_outer_oof_trad3"] = d2_info

    # 4. 6 Track-3 Neural Cross-Encoders (full probs)
    neural_arms = [
        "roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair",
        "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair",
    ]
    for a in neural_arms:
        npz = np.load(SUBQ_OUT_DIR / f"neural_{a}.npz")
        oof_probs[a] = _check_prob_mat(f"oof_{a}", npz["oof_probs"], n_tr)
        dev_probs[a] = _check_prob_mat(f"dev_{a}", npz["dev_probs"], n_dv)
        oof_preds[a] = oof_probs[a].argmax(1)
        dev_preds[a] = dev_probs[a].argmax(1)

    # 5. Re-materialize existing Layer-2 ensembles / gates / rankers strictly from cached arrays
    oof_short = {
        "l2": oof_probs["l2_lgbm"], "l3a": oof_probs["l3a_lr3"], "l3b": oof_probs["l3b_lr9to3"],
        **{a: oof_probs[a] for a in neural_arms},
    }
    dev_short = {
        "l2": dev_probs["l2_lgbm"], "l3a": dev_probs["l3a_lr3"], "l3b": dev_probs["l3b_lr9to3"],
        **{a: dev_probs[a] for a in neural_arms},
    }

    ens_raw_oof = 0.35 * oof_short["l3b"] + 0.40 * oof_short["deberta_ce9to3_pair"] + 0.25 * oof_short["roberta_ce9to3_pair"]
    ens_raw_dev = 0.35 * dev_short["l3b"] + 0.40 * dev_short["deberta_ce9to3_pair"] + 0.25 * dev_short["roberta_ce9to3_pair"]
    oof_probs["ensemble_raw"] = _check_prob_mat("oof_ens_raw", ens_raw_oof, n_tr)
    dev_probs["ensemble_raw"] = _check_prob_mat("dev_ens_raw", ens_raw_dev, n_dv)
    oof_preds["ensemble_raw"] = oof_probs["ensemble_raw"].argmax(1)
    dev_preds["ensemble_raw"] = dev_probs["ensemble_raw"].argmax(1)

    # Structure-aware & NLL blends
    tr_single, tr_repeat, tr_multi = srs.get_structure_masks(train)
    dv_single, dv_repeat, dv_multi = srs.get_structure_masks(dev)

    g_oof, g_dev, w_g = srs.run_nested_routed_blend(
        oof_short, dev_short, y_tr, folds,
        routes_tr=[("global_all7", np.ones(n_tr, dtype=bool), srs.ALL7_KEYS, 0.01)],
        routes_dv=[np.ones(n_dv, dtype=bool)],
    )
    r2_oof, r2_dev, w_r2 = srs.run_nested_routed_blend(
        oof_short, dev_short, y_tr, folds,
        routes_tr=[
            ("non_strict_multi", tr_single | tr_repeat, srs.NONMULTI_KEYS, 0.01),
            ("strict_multi", tr_multi, srs.MULTI_KEYS, 0.01),
        ],
        routes_dv=[dv_single | dv_repeat, dv_multi],
    )
    r3_oof, r3_dev, w_r3 = srs.run_nested_routed_blend(
        oof_short, dev_short, y_tr, folds,
        routes_tr=[
            ("true_singleq", tr_single, srs.ALL7_KEYS, 0.01),
            ("repeat_subq", tr_repeat, srs.ALL7_KEYS, 0.10),
            ("strict_multi", tr_multi, srs.ALL7_KEYS, 0.01),
        ],
        routes_dv=[dv_single, dv_repeat, dv_multi],
    )
    for k, op, dp in [
        ("global_all7_nll", g_oof, g_dev),
        ("struct_routed_2route", r2_oof, r2_dev),
        ("struct_routed_3route", r3_oof, r3_dev),
    ]:
        oof_probs[k] = _check_prob_mat(f"oof_{k}", op, n_tr)
        dev_probs[k] = _check_prob_mat(f"dev_{k}", dp, n_dv)
        oof_preds[k] = oof_probs[k].argmax(1)
        dev_preds[k] = dev_probs[k].argmax(1)

    extra_meta["route_weights_full"] = {
        "global_all7": dict(zip(srs.ALL7_KEYS, [round(float(x), 4) for x in w_g["global_all7"]])),
        "route2_non_strict_multi": dict(zip(srs.NONMULTI_KEYS, [round(float(x), 4) for x in w_r2["non_strict_multi"]])),
        "route2_strict_multi": dict(zip(srs.MULTI_KEYS, [round(float(x), 4) for x in w_r2["strict_multi"]])),
        "route3_true_singleq": dict(zip(srs.ALL7_KEYS, [round(float(x), 4) for x in w_r3["true_singleq"]])),
        "route3_repeat_subq": dict(zip(srs.ALL7_KEYS, [round(float(x), 4) for x in w_r3["repeat_subq"]])),
        "route3_strict_multi": dict(zip(srs.ALL7_KEYS, [round(float(x), 4) for x in w_r3["strict_multi"]])),
    }

    # Gate & Ranker features (strictly from cached CSVs)
    sem_tr = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_train.csv")
    sem_dv = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_dev.csv")
    lex_tr = pd.read_csv(SUBQ_CACHE_DIR / "lex_tr.csv")
    lex_dv = pd.read_csv(SUBQ_CACHE_DIR / "lex_dv.csv")
    dense_tr = pd.read_csv(SUBQ_CACHE_DIR / "dense_tr.csv")
    dense_dv = pd.read_csv(SUBQ_CACHE_DIR / "dense_dv.csv")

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

    # Leak-free 50-dim Text+BGE Gate & Ranker
    U_tb_tr = va.build_text_bge_gate_features(groups_tr, dense_tr, lex_tr, sem_tr)
    U_tb_dv = va.build_text_bge_gate_features(groups_dv, dense_dv, lex_dv, sem_dv)
    pg_tb_tr, pg_tb_dv = t1.run_gate_cv(U_tb_tr, y_gate_tr, g_folds, U_tb_dv, model_type="lr")
    rk_tb_tr, rk_tb_dv = t1.fit_and_eval_ranker(X_tb_tr, X_tb_dv, y_tr, groups_tr, folds)

    # Save turn-level gate probabilities mapped to row-level for Uncertainty & Routing analyses!
    pg_tb_row_tr = np.full(n_tr, np.nan)
    pg_tb_row_dv = np.full(n_dv, np.nan)
    for gi, g in enumerate(groups_tr):
        pg_tb_row_tr[g] = pg_tb_tr[gi]
    for gi, g in enumerate(groups_dv):
        pg_tb_row_dv[g] = pg_tb_dv[gi]

    # Exploratory non-nested Sem+Neural Gate & Full Ranker
    n_tr_lo = np.column_stack([t1.logodds_ca(oof_short[a]) for a in sorted(neural_arms)])
    n_dv_lo = np.column_stack([t1.logodds_ca(dev_short[a]) for a in sorted(neural_arms)])
    X_l3_tr = np.column_stack([t1.logodds_ca(oof_short["l3b"]), t1.logodds_ca(oof_short["l3a"]), t1.logodds_ca(oof_short["l2"])])
    X_l3_dv = np.column_stack([t1.logodds_ca(dev_short["l3b"]), t1.logodds_ca(dev_short["l3a"]), t1.logodds_ca(dev_short["l2"])])
    rk_full_tr, rk_full_dv = t1.fit_and_eval_ranker(
        np.hstack([X_tb_tr, X_l3_tr, n_tr_lo]),
        np.hstack([X_tb_dv, X_l3_dv, n_dv_lo]),
        y_tr, groups_tr, folds,
    )
    U_sn_tr = t1.build_gate_features(groups_tr, dense_tr, lex_tr, oof_short, sem_df=sem_tr, neural_probs={a: oof_short[a] for a in neural_arms})
    U_sn_dv = t1.build_gate_features(groups_dv, dense_dv, lex_dv, dev_short, sem_df=sem_dv, neural_probs={a: dev_short[a] for a in neural_arms})
    pg_sn_tr, pg_sn_dv = t1.run_gate_cv(U_sn_tr, y_gate_tr, g_folds, U_sn_dv, model_type="lr")

    # Apply SoftShrink, SoftShrink+Ranker, ClassMult on Global_All7 (matching roi_fast_ablation_scoreboard.csv)
    ss_oof, ss_dev, ss_info = srs.tune_and_apply_soft_shrinkage_nested(
        g_oof, g_dev, y_tr, folds, groups_tr, groups_dv, pg_tb_tr, pg_tb_dv, use_ranker=False
    )
    ssr_oof, ssr_dev, ssr_info = srs.tune_and_apply_soft_shrinkage_nested(
        g_oof, g_dev, y_tr, folds, groups_tr, groups_dv, pg_tb_tr, pg_tb_dv, rk_tr=rk_tb_tr, rk_dv=rk_tb_dv, use_ranker=True
    )
    cm_oof, cm_dev, m_full = srs.run_class_mult_nested(g_oof, g_dev, y_tr, folds, reg=0.02)
    sscm_oof, sscm_dev, ms_full = srs.run_class_mult_nested(ss_oof, ss_dev, y_tr, folds, reg=0.02)

    oof_probs["global_all7_softshrink"] = _check_prob_mat("oof_ss", ss_oof, n_tr)
    dev_probs["global_all7_softshrink"] = _check_prob_mat("dev_ss", ss_dev, n_dv)
    oof_preds["global_all7_softshrink"] = ss_oof.argmax(1)
    dev_preds["global_all7_softshrink"] = ss_dev.argmax(1)

    oof_probs["global_all7_softshrink_ranker"] = _check_prob_mat("oof_ssr", ssr_oof, n_tr)
    dev_probs["global_all7_softshrink_ranker"] = _check_prob_mat("dev_ssr", ssr_dev, n_dv)
    oof_preds["global_all7_softshrink_ranker"] = ssr_oof.argmax(1)
    dev_preds["global_all7_softshrink_ranker"] = ssr_dev.argmax(1)

    oof_preds["global_all7_classmult"] = _check_hard("oof_cm", cm_oof, n_tr)
    dev_preds["global_all7_classmult"] = _check_hard("dev_cm", cm_dev, n_dv)
    oof_preds["global_all7_softshrink_classmult"] = _check_hard("oof_sscm", sscm_oof, n_tr)
    dev_preds["global_all7_softshrink_classmult"] = _check_hard("dev_sscm", sscm_dev, n_dv)

    # Hard-gate / Ranker variants on Ensemble_Raw
    oof_preds["ens_textbge_gate_only"] = va.apply_gate_only(ens_raw_oof, groups_tr, pg_tb_tr, tau=0.45)
    dev_preds["ens_textbge_gate_only"] = va.apply_gate_only(ens_raw_dev, groups_dv, pg_tb_dv, tau=0.45)
    oof_preds["ens_textbge_ranker_only"] = va.apply_ranker_only(ens_raw_oof, rk_tb_tr, groups_tr, scale=1.0)
    dev_preds["ens_textbge_ranker_only"] = va.apply_ranker_only(ens_raw_dev, rk_tb_dv, groups_dv, scale=1.0)
    oof_preds["ens_textbge_gate_ranker"] = t1.apply_gated_ranker(ens_raw_oof, rk_tb_tr, groups_tr, pg_tb_tr, tau=0.45, scale=1.0)
    dev_preds["ens_textbge_gate_ranker"] = t1.apply_gated_ranker(ens_raw_dev, rk_tb_dv, groups_dv, pg_tb_dv, tau=0.45, scale=1.0)
    oof_preds["ens_semneural_gate_fullranker"] = t1.apply_gated_ranker(ens_raw_oof, rk_full_tr, groups_tr, pg_sn_tr, tau=0.45, scale=1.0)
    dev_preds["ens_semneural_gate_fullranker"] = t1.apply_gated_ranker(ens_raw_dev, rk_full_dv, groups_dv, pg_sn_dv, tau=0.45, scale=1.0)

    # 6. External Systems (Dev 308 only — strictly aligned by index & verified against gold)
    s1_path = EXT_CACHE_DIR / "cse_uoi" / "files" / "stage1_test_set_detailed.json"
    s2_path = EXT_CACHE_DIR / "cse_uoi" / "files" / "stage2_test_set_detailed.json"
    s1_json = json.loads(s1_path.read_text(encoding="utf-8"))
    s2_json = json.loads(s2_path.read_text(encoding="utf-8"))
    s1_by_idx = {int(x["index"]): x for x in s1_json}
    s2_by_idx = {int(x["index"]): x for x in s2_json}

    cse_s1_lbl, cse_s2_lbl = [], []
    grok_lbl, gem_cse_lbl = [], []
    cse_s1_meta = {
        "grok_consistency": [], "gemini_consistency": [], "final_vote_margin": [],
        "decision_reason": [], "api_calls_est": [],
    }
    cse_s2_meta = {"decision_reason": [], "dcg_triggered": [], "final_vote_margin": []}

    for i in range(n_dv):
        x1, x2 = s1_by_idx[i], s2_by_idx[i]
        assert x1["gold"]["clarity_label"] == dev["clarity_label"].iat[i], f"CSE S1 gold mismatch idx={i}"
        assert x2["gold"]["clarity_label"] == dev["clarity_label"].iat[i], f"CSE S2 gold mismatch idx={i}"
        cse_s1_lbl.append(x1["ensemble"]["final_clarity"])
        cse_s2_lbl.append(x2["ensemble"]["final_clarity"])
        grok_lbl.append(x1["grok_round0"]["clarity"])
        gem_cse_lbl.append(x1["gemini_round0"]["clarity"])
        cse_s1_meta["grok_consistency"].append(float(x1["grok_round0"]["consistency"]))
        cse_s1_meta["gemini_consistency"].append(float(x1["gemini_round0"]["consistency"]))
        cse_s1_meta["final_vote_margin"].append(float(x1["ensemble"]["final_vote_margin"]))
        cse_s1_meta["decision_reason"].append(str(x1["ensemble"]["decision_reason"]))
        cse_s1_meta["api_calls_est"].append(int(x1["ensemble"].get("api_calls_estimated", 10)))
        r2 = str(x2["ensemble"]["decision_reason"])
        cse_s2_meta["decision_reason"].append(r2)
        cse_s2_meta["dcg_triggered"].append(int("_DCG" in r2))
        cse_s2_meta["final_vote_margin"].append(float(x2["ensemble"]["final_vote_margin"]))

    dev_preds["cse_uoi_s1"] = _check_hard("cse_uoi_s1", np.array(cse_s1_lbl), n_dv)
    dev_preds["cse_uoi_s2"] = _check_hard("cse_uoi_s2", np.array(cse_s2_lbl), n_dv)
    dev_preds["ext_grok"] = _check_hard("ext_grok", np.array(grok_lbl), n_dv)
    dev_preds["ext_gemini_cse"] = _check_hard("ext_gemini_cse", np.array(gem_cse_lbl), n_dv)

    # CLaC Encoder Ensemble + 8 constituents
    enc_files = glob.glob(str(EXT_CACHE_DIR / "clac_lab/results/predictions/encoder/encoder_ensemble/*.csv"))
    assert len(enc_files) == 1
    enc_df = pd.read_csv(enc_files[0], keep_default_na=False, dtype=str)
    enc_df["idx_int"] = enc_df["index"].astype(int)
    enc_df = enc_df.sort_values("idx_int").reset_index(drop=True)
    assert len(enc_df) == n_dv
    assert (enc_df["clarity_label"].to_numpy() == dev["clarity_label"].to_numpy()).all()
    dev_preds["clac_encoder_ens"] = _check_hard("clac_encoder_ens", enc_df["predicted_label"].to_numpy(), n_dv)

    clac_enc_member_cols = [c for c in enc_df.columns if c.endswith("__predicted_label")]
    clac_enc_members = {}
    for c in clac_enc_member_cols:
        short = c.split("_predictions__")[0].replace("t1_", "")[:28]
        clac_enc_members[short] = _check_hard(short, enc_df[c].to_numpy(), n_dv)

    # CLaC Prompt Ensemble + 3 LLMs
    pr_files = glob.glob(str(EXT_CACHE_DIR / "clac_lab/results/predictions/prompt/prompt_stage2/*.csv"))
    assert len(pr_files) == 1
    pr_df = pd.read_csv(pr_files[0], keep_default_na=False, dtype=str)
    pr_df["idx_int"] = pr_df["index"].astype(int)
    pr_df = pr_df.sort_values("idx_int").reset_index(drop=True)
    assert len(pr_df) == n_dv
    assert (pr_df["clarity_label"].to_numpy() == dev["clarity_label"].to_numpy()).all()
    dev_preds["clac_prompt_ens"] = _check_hard("clac_prompt_ens", pr_df["model_prediction"].to_numpy(), n_dv)

    for c in pr_df.columns:
        if c.startswith("gpt-5_"):
            dev_preds["ext_gpt5"] = _check_hard("ext_gpt5", pr_df[c].to_numpy(), n_dv)
        elif c.startswith("gemini-3-flash-preview_"):
            dev_preds["ext_gemini3_flash"] = _check_hard("ext_gemini3_flash", pr_df[c].to_numpy(), n_dv)
        elif c.startswith("qwen3-235b-instruct_"):
            dev_preds["ext_qwen3_235b"] = _check_hard("ext_qwen3_235b", pr_df[c].to_numpy(), n_dv)

    # Print quick sanity reconciliation against published reports
    print("=== SANITY RECONCILIATION ===")
    for name in [
        "l3b_lr9to3", "roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair",
        "deberta_ce3", "deberta_ce9to3_pair", "trad3_nll_depth2", "trad3_nll_outer_oof",
        "ensemble_raw", "global_all7_nll", "struct_routed_2route", "struct_routed_3route",
        "global_all7_softshrink", "global_all7_classmult", "ens_textbge_gate_ranker",
        "ens_semneural_gate_fullranker",
    ]:
        print(f"  {name:32s}  OOF F1={macro_f1_idx(y_tr, oof_preds[name]):.4f}  Dev F1={macro_f1_idx(y_dv, dev_preds[name]):.4f}")
    for name in [
        "clac_encoder_ens", "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2",
        "ext_grok", "ext_gemini_cse", "ext_gpt5", "ext_gemini3_flash", "ext_qwen3_235b",
    ]:
        print(f"  {name:32s}  Dev F1={macro_f1_idx(y_dv, dev_preds[name]):.4f}  Dev Acc={(dev_preds[name]==y_dv).mean():.4f}")

    # Save bundle
    save_dict: dict[str, np.ndarray] = {}
    for k, v in oof_probs.items():
        save_dict[f"oof_prob__{k}"] = v
    for k, v in dev_probs.items():
        save_dict[f"dev_prob__{k}"] = v
    for k, v in oof_preds.items():
        save_dict[f"oof_pred__{k}"] = v
    for k, v in dev_preds.items():
        save_dict[f"dev_pred__{k}"] = v
    for k, v in clac_enc_members.items():
        save_dict[f"dev_clac_enc_member__{k}"] = v

    # Save auxiliary inference-time uncertainty signals (Gate probs & Ranker scores)
    save_dict["aux_oof__pg_tb"] = pg_tb_row_tr
    save_dict["aux_dev__pg_tb"] = pg_tb_row_dv
    save_dict["aux_oof__rk_tb"] = rk_tb_tr
    save_dict["aux_dev__rk_tb"] = rk_tb_dv
    save_dict["aux_oof__rk_full"] = rk_full_tr
    save_dict["aux_dev__rk_full"] = rk_full_dv
    save_dict["aux_dev__cse_s1_grok_consistency"] = np.array(cse_s1_meta["grok_consistency"])
    save_dict["aux_dev__cse_s1_gem_consistency"] = np.array(cse_s1_meta["gemini_consistency"])
    save_dict["aux_dev__cse_s1_vote_margin"] = np.array(cse_s1_meta["final_vote_margin"])
    save_dict["aux_dev__cse_s2_dcg_triggered"] = np.array(cse_s2_meta["dcg_triggered"])
    save_dict["aux_dev__cse_s1_api_calls"] = np.array(cse_s1_meta["api_calls_est"])

    np.savez_compressed(LOCAL_CACHE_DIR / "aligned_predictions.npz", **save_dict)

    meta = {
        "n_train": n_tr,
        "n_dev": n_dv,
        "oof_pred_models": sorted(oof_preds.keys()),
        "oof_prob_models": sorted(oof_probs.keys()),
        "dev_pred_models": sorted(dev_preds.keys()),
        "dev_prob_models": sorted(dev_probs.keys()),
        "clac_enc_members": sorted(clac_enc_members.keys()),
        "cse_s1_decision_reasons": cse_s1_meta["decision_reason"],
        "cse_s2_decision_reasons": cse_s2_meta["decision_reason"],
        "class_multipliers_global_all7": [round(float(x), 4) for x in m_full],
        "class_multipliers_global_all7_ss": [round(float(x), 4) for x in ms_full],
        "softshrink_info": {
            "fold_params": [[float(z) for z in t] for t in ss_info["fold_params"]],
            "full_params": [float(z) for z in ss_info["full_params"]],
        },
        **extra_meta,
    }
    (LOCAL_CACHE_DIR / "aligned_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved aligned bundle to {LOCAL_CACHE_DIR / 'aligned_predictions.npz'}")
    print("Depth-2 vs Outer-OOF Trad3:", d2_info)


if __name__ == "__main__":
    main()
