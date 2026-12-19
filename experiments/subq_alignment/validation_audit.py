"""Leak-Free Validation Audit, Independent Gate/Ranker Ablation, and Holm/URL Stats."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "now_dong"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as nd  # noqa: E402
import experiment_ladder as ladder  # noqa: E402
import track1_and_synthesis as t1  # noqa: E402

LABELS = nd.LABELS


def build_text_bge_gate_features(
    groups: list[np.ndarray],
    dense_df: pd.DataFrame,
    lex_df: pd.DataFrame,
    sem_df: pd.DataFrame,
) -> np.ndarray:
    """50-dim 100% leak-free turn features: text stats + lexical competition + frozen BGE."""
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
    sem_row = sem_df[[
        "sem_max_sim", "sem_peak_sharpness", "sem_exclusive_gap",
        "sem_best_sent_rel_pos", "sem_full_qa_sim", "sem_q_to_sibling_min_sim",
    ]].to_numpy()
    sem_turn = sem_df[[
        "turn_best_sent_collision", "turn_top2_sent_jaccard", "turn_sem_q_min_sim",
        "turn_sem_q_mean_sim", "turn_sem_max_sim_range", "turn_sem_exclusive_gap_range",
        "turn_sents_per_q", "turn_n_sents",
    ]].to_numpy()

    ret = []
    for g in groups:
        d = [
            float(len(g)),
            *obs[g].mean(0),
            *row_df[g].mean(0),
            *np.ptp(row_df[g], axis=0),
            *sem_turn[g[0]],
            *sem_row[g].mean(0),
            *np.ptp(sem_row[g], axis=0),
        ]
        ret.append(d)
    return np.asarray(ret, dtype=np.float64)


def same_turn_breakdown(df_ann: pd.DataFrame, preds: np.ndarray) -> tuple[int, int, int, int]:
    """Return (n_turns, same_exact, same_const_wrong, same_false_div) for strict_same."""
    ix = df_ann["strict_same"]
    keys = df_ann.loc[ix, "turn_key"]
    ys = pd.Series(df_ann["clarity_label"].to_numpy(), index=df_ann.index).loc[ix]
    ps = pd.Series(preds, index=df_ann.index).loc[ix]
    n_turn = int(keys.nunique())
    varied = ps.groupby(keys).nunique().gt(1)
    all_corr = ys.eq(ps).groupby(keys).all()
    all_wrong = ys.ne(ps).groupby(keys).all()
    same_exact = int((~varied & all_corr).sum())
    same_const_wrong = int((~varied & all_wrong).sum())
    same_false_div = int(varied.sum())
    assert same_exact + same_const_wrong + same_false_div == n_turn, (
        f"Breakdown mismatch: {same_exact}+{same_const_wrong}+{same_false_div} != {n_turn}"
    )
    return n_turn, same_exact, same_const_wrong, same_false_div


def apply_gate_only(probs: np.ndarray, groups: list[np.ndarray], gate_p: np.ndarray, tau: float = 0.45) -> np.ndarray:
    """Collapse turns with gate_p < tau to turn-mean probs; keep probs as-is otherwise (no ranker)."""
    out = probs.argmax(1).copy()
    for g, gp in zip(groups, gate_p):
        if gp < tau:
            out[g] = int(probs[g].mean(0).argmax())
    return out


def apply_ranker_only(probs: np.ndarray, rank_scores: np.ndarray, groups: list[np.ndarray], scale: float = 1.0) -> np.ndarray:
    """Apply pairwise ranker adjustments to ALL multi-question turns (no gate collapse)."""
    return t1.apply_gated_ranker(probs, rank_scores, groups, np.ones(len(groups)), tau=0.0, scale=scale)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for k, idx in enumerate(order):
        val = min(1.0, (m - k) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def url_bootstrap_turn_rate_diff(
    df_ann: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    subset: str,
    mode: str,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """5,000-URL paired bootstrap CI for turn-level rate(A) - rate(B)."""
    ix = df_ann[subset]
    sub = df_ann.loc[ix]
    keys = sub["turn_key"]
    urls_per_turn = sub.groupby(keys, sort=False)["url_key"].first().to_numpy()
    ys = sub["clarity_label"]
    pa = pd.Series(pred_a, index=df_ann.index).loc[ix]
    pb = pd.Series(pred_b, index=df_ann.index).loc[ix]

    if mode == "exact":
        va = ys.eq(pa).groupby(keys, sort=False).all().to_numpy(dtype=float)
        vb = ys.eq(pb).groupby(keys, sort=False).all().to_numpy(dtype=float)
    elif mode == "false_div":
        va = pa.groupby(keys, sort=False).nunique().gt(1).to_numpy(dtype=float)
        vb = pb.groupby(keys, sort=False).nunique().gt(1).to_numpy(dtype=float)
    else:
        raise ValueError(mode)

    uniq_u, inv = np.unique(urls_per_turn, return_inverse=True)
    n_u = len(uniq_u)
    cnt_u = np.bincount(inv, minlength=n_u).astype(float)
    sum_a = np.bincount(inv, weights=va, minlength=n_u)
    sum_b = np.bincount(inv, weights=vb, minlength=n_u)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_u, size=(n_boot, n_u))
    tot_cnt = cnt_u[idx].sum(1)
    diff = (sum_a[idx].sum(1) - sum_b[idx].sum(1)) / tot_cnt
    obs = float(va.mean() - vb.mean())
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return obs, float(lo), float(hi)


def main() -> None:
    out_dir = ROOT / "outputs" / "subq_alignment"
    cache_dir = out_dir / "cache"

    train_raw, dev_raw, _ = nd.load_datasets(ROOT / "data")
    train = nd.annotate_turns(train_raw, labeled=True)
    dev = nd.annotate_turns(dev_raw, labeled=True)
    folds = nd.load_folds(ROOT / "outputs" / "handoff" / "folds_url_5fold.csv")
    y_tr = np.array([LABELS.index(s) for s in train["clarity_label"]], dtype=int)
    y_dv = np.array([LABELS.index(s) for s in dev["clarity_label"]], dtype=int)

    bc = np.load(cache_dir / "base_depth2.npz")
    p2, p3, p9 = np.zeros((len(train), 3)), np.zeros((len(train), 3)), np.zeros((len(train), len(nd.EVASION_LABELS)))
    for fd in range(1, 6):
        ix = bc[f"ix_{fd}"]
        p2[ix], p3[ix], p9[ix] = bc[f"p2_{fd}"], bc[f"p3_{fd}"], bc[f"p9_{fd}"]
    oof_base = {"l2": p2, "l3a": p3, "l3b": ladder.project_9to3(p9)}
    dev_base = {"l2": bc["p2_full"], "l3a": bc["p3_full"], "l3b": ladder.project_9to3(bc["p9_full"])}

    arms = ["roberta_ce3", "roberta_ce9to3", "roberta_ce9to3_pair", "roberta_ev_ce9to3_pair", "deberta_ce3", "deberta_ce9to3_pair"]
    neural = {a: {"oof": np.load(out_dir / f"neural_{a}.npz")["oof_probs"], "dev": np.load(out_dir / f"neural_{a}.npz")["dev_probs"]} for a in arms}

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

    X_lex_tr = pd.concat([lex_tr[lex_cols], dense_tr[aux_cols]], axis=1).to_numpy()
    X_lex_dv = pd.concat([lex_dv[lex_cols], dense_dv[aux_cols]], axis=1).to_numpy()
    X_sem_tr = sem_tr[sem_cols].to_numpy()
    X_sem_dv = sem_dv[sem_cols].to_numpy()
    X_l3b_tr = np.column_stack([t1.logodds_ca(oof_base["l3b"]), t1.logodds_ca(oof_base["l3a"]), t1.logodds_ca(oof_base["l2"])])
    X_l3b_dv = np.column_stack([t1.logodds_ca(dev_base["l3b"]), t1.logodds_ca(dev_base["l3a"]), t1.logodds_ca(dev_base["l2"])])

    groups_tr = t1.eligible_groups(train)
    groups_dv = t1.eligible_groups(dev)
    g_folds = np.array([folds[g[0]] for g in groups_tr])
    y_gate_tr = np.array([int(np.ptp(y_tr[g]) > 0) for g in groups_tr])
    y_gate_dv = np.array([int(np.ptp(y_dv[g]) > 0) for g in groups_dv])
    is_2q_tr = np.array([len(g) == 2 for g in groups_tr])
    is_2q_dv = np.array([len(g) == 2 for g in groups_dv])

    # 1. Leak-free 50-dim Text+BGE Gate
    U_tb_tr = build_text_bge_gate_features(groups_tr, dense_tr, lex_tr, sem_tr)
    U_tb_dv = build_text_bge_gate_features(groups_dv, dense_dv, lex_dv, sem_dv)
    pg_tb_tr, pg_tb_dv = t1.run_gate_cv(U_tb_tr, y_gate_tr, g_folds, U_tb_dv, model_type="lr")
    print(
        f"Gate_TextBGE_Only_LR (n_feat={U_tb_tr.shape[1]}): "
        f"TrainAll={roc_auc_score(y_gate_tr, pg_tb_tr):.4f}, "
        f"Train2Q={roc_auc_score(y_gate_tr[is_2q_tr], pg_tb_tr[is_2q_tr]):.4f}, "
        f"DevAll={roc_auc_score(y_gate_dv, pg_tb_dv):.4f}, "
        f"Dev2Q={roc_auc_score(y_gate_dv[is_2q_dv], pg_tb_dv[is_2q_dv]):.4f}"
    )

    # 2. Leak-free Text+BGE Ranker
    rk_tb_tr, rk_tb_dv = t1.fit_and_eval_ranker(
        np.hstack([X_lex_tr, X_sem_tr]),
        np.hstack([X_lex_dv, X_sem_dv]),
        y_tr, groups_tr, folds,
    )

    # 3. Exploratory Non-Nested Sem+Neural Gate & Full Ranker (exact match to prior scoreboard)
    n_tr = np.column_stack([t1.logodds_ca(neural[a]["oof"]) for a in sorted(neural)])
    n_dv = np.column_stack([t1.logodds_ca(neural[a]["dev"]) for a in sorted(neural)])
    rk_full_tr, rk_full_dv = t1.fit_and_eval_ranker(
        np.hstack([X_lex_tr, X_sem_tr, X_l3b_tr, n_tr]),
        np.hstack([X_lex_dv, X_sem_dv, X_l3b_dv, n_dv]),
        y_tr, groups_tr, folds,
    )
    U_sn_tr = t1.build_gate_features(groups_tr, dense_tr, lex_tr, oof_base, sem_df=sem_tr, neural_probs={k: v["oof"] for k, v in neural.items()})
    U_sn_dv = t1.build_gate_features(groups_dv, dense_dv, lex_dv, dev_base, sem_df=sem_dv, neural_probs={k: v["dev"] for k, v in neural.items()})
    pg_sn_tr, pg_sn_dv = t1.run_gate_cv(U_sn_tr, y_gate_tr, g_folds, U_sn_dv, model_type="lr")

    ens_oof = 0.35 * oof_base["l3b"] + 0.40 * neural["deberta_ce9to3_pair"]["oof"] + 0.25 * neural["roberta_ce9to3_pair"]["oof"]
    ens_dev = 0.35 * dev_base["l3b"] + 0.40 * neural["deberta_ce9to3_pair"]["dev"] + 0.25 * neural["roberta_ce9to3_pair"]["dev"]

    models = [
        ("L3b_MultiViewTFIDF+Zoo_LR9to3", True, oof_base["l3b"].argmax(1), dev_base["l3b"].argmax(1)),
        ("Track3_roberta_ce3", True, neural["roberta_ce3"]["oof"].argmax(1), neural["roberta_ce3"]["dev"].argmax(1)),
        ("Track3_roberta_ce9to3", True, neural["roberta_ce9to3"]["oof"].argmax(1), neural["roberta_ce9to3"]["dev"].argmax(1)),
        ("Track3_roberta_ce9to3_pair", True, neural["roberta_ce9to3_pair"]["oof"].argmax(1), neural["roberta_ce9to3_pair"]["dev"].argmax(1)),
        ("Track3_deberta_ce9to3_pair", True, neural["deberta_ce9to3_pair"]["oof"].argmax(1), neural["deberta_ce9to3_pair"]["dev"].argmax(1)),
        ("Ensemble_Raw", True, ens_oof.argmax(1), ens_dev.argmax(1)),
        ("Ensemble+TextBGE_Gate_Only", True, apply_gate_only(ens_oof, groups_tr, pg_tb_tr, tau=0.45), apply_gate_only(ens_dev, groups_dv, pg_tb_dv, tau=0.45)),
        ("Ensemble+TextBGE_Ranker_Only", True, apply_ranker_only(ens_oof, rk_tb_tr, groups_tr, scale=1.0), apply_ranker_only(ens_dev, rk_tb_dv, groups_dv, scale=1.0)),
        ("Ensemble+TextBGE_Gate+Ranker", True, t1.apply_gated_ranker(ens_oof, rk_tb_tr, groups_tr, pg_tb_tr, tau=0.45, scale=1.0), t1.apply_gated_ranker(ens_dev, rk_tb_dv, groups_dv, pg_tb_dv, tau=0.45, scale=1.0)),
        ("Ensemble+SemNeuralGate+FullRanker_NonNested", False, t1.apply_gated_ranker(ens_oof, rk_full_tr, groups_tr, pg_sn_tr, tau=0.45, scale=1.0), t1.apply_gated_ranker(ens_dev, rk_full_dv, groups_dv, pg_sn_dv, tau=0.45, scale=1.0)),
    ]

    sb_rows = []
    pred_map_oof = {}
    for name, leak_free, oof_idx, dev_idx in models:
        po = np.array(LABELS)[oof_idx]
        pdv = np.array(LABELS)[dev_idx]
        pred_map_oof[name] = po
        so = nd.score_predictions(train, po)
        sd = nd.score_predictions(dev, pdv)
        _, se_tr, scw_tr, sfd_tr = same_turn_breakdown(train, po)
        _, se_dv, scw_dv, sfd_dv = same_turn_breakdown(dev, pdv)
        sb_rows.append({
            "model": name,
            "leak_free": leak_free,
            "oof_macro_f1": round(so["macro_f1"], 4),
            "oof_correct_rows": int((po == train["clarity_label"].to_numpy()).sum()),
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
    sb_df.to_csv(out_dir / "leakfree_ablation_scoreboard.csv", index=False)
    print("\n=== LEAK-FREE & INDEPENDENT GATE/RANKER ABLATION ===")
    print(sb_df.to_string(index=False))

    # 4. Fixed 4-Way Slice Decomposition (1122 + 170 + 1107 + 1049 = 3448)
    slices_4 = {
        "true_singleq": train["turn_size"].eq(1).to_numpy(),
        "repeat_subq": (train["multirow"] & ~train["no_repeats"]).to_numpy(),
        "strict_same": train["strict_same"].to_numpy(),
        "strict_mixed": train["strict_mixed"].to_numpy(),
    }
    assert sum(int(m.sum()) for m in slices_4.values()) == len(train)
    y_lbl = train["clarity_label"].to_numpy()
    slice_rows = []
    for name, _, oof_idx, _ in models:
        po = np.array(LABELS)[oof_idx]
        pc = f1_score(y_lbl, po, labels=LABELS, average=None, zero_division=0)
        row = {
            "model": name,
            "oof_macro_f1": round(float(pc.mean()), 4),
            "oof_correct_total": int((po == y_lbl).sum()),
            "f1_clear_reply": round(float(pc[0]), 4),
            "f1_ambivalent": round(float(pc[1]), 4),
            "f1_clear_non_reply": round(float(pc[2]), 4),
        }
        for sn, mask in slices_4.items():
            row[f"{sn}_correct"] = int((y_lbl[mask] == po[mask]).sum())
            row[f"{sn}_f1"] = round(float(f1_score(y_lbl[mask], po[mask], labels=LABELS, average="macro", zero_division=0)), 4)
        slice_rows.append(row)
    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(out_dir / "gain_decomposition_per_class_slice.csv", index=False)
    print("\n=== 4-WAY SLICE DECOMPOSITION (1122 / 170 / 1107 / 1049) ===")
    print(slice_df.to_string(index=False))

    # 5. McNemar + Holm-Bonferroni + URL Paired Bootstrap
    def turn_exact(pred: np.ndarray, subset: str) -> pd.Series:
        ix = train[subset]
        keys = train.loc[ix, "turn_key"]
        return pd.Series(pred, index=train.index).loc[ix].eq(train.loc[ix, "clarity_label"]).groupby(keys).all()

    def turn_varied(pred: np.ndarray, subset: str) -> pd.Series:
        ix = train[subset]
        keys = train.loc[ix, "turn_key"]
        return pd.Series(pred, index=train.index).loc[ix].groupby(keys).nunique().gt(1)

    pairs = [
        ("Ensemble+TextBGE_Gate+Ranker", "Ensemble_Raw"),
        ("Ensemble+TextBGE_Gate+Ranker", "Track3_roberta_ce3"),
        ("Ensemble+TextBGE_Gate+Ranker", "L3b_MultiViewTFIDF+Zoo_LR9to3"),
        ("Ensemble+SemNeuralGate+FullRanker_NonNested", "Ensemble_Raw"),
        ("Track3_roberta_ce9to3", "Track3_roberta_ce3"),
    ]
    mc_rows = []
    raw_p_list = []
    for a_n, b_n in pairs:
        pa, pb = pred_map_oof[a_n], pred_map_oof[b_n]
        am, bm = turn_exact(pa, "strict_mixed"), turn_exact(pb, "strict_mixed")
        wm, lm = int((am & ~bm).sum()), int((~am & bm).sum())
        pm = float(binomtest(wm, wm + lm, 0.5).pvalue) if (wm + lm) > 0 else 1.0
        _, ci_m_lo, ci_m_hi = url_bootstrap_turn_rate_diff(train, pa, pb, "strict_mixed", "exact")

        as_v, bs_v = turn_varied(pa, "strict_same"), turn_varied(pb, "strict_same")
        fs, rs = int((~as_v & bs_v).sum()), int((as_v & ~bs_v).sum())
        ps = float(binomtest(fs, fs + rs, 0.5).pvalue) if (fs + rs) > 0 else 1.0
        _, ci_s_lo, ci_s_hi = url_bootstrap_turn_rate_diff(train, pa, pb, "strict_same", "false_div")

        mc_rows.append({
            "model_a": a_n,
            "model_b": b_n,
            "mixed_exact_net": wm - lm,
            "mixed_exact_p": round(pm, 6),
            "mixed_url_ci95": f"[{100*ci_m_lo:+.2f}, {100*ci_m_hi:+.2f}] pp",
            "same_falsediv_net_reduced": fs - rs,
            "same_falsediv_p": round(ps, 6),
            "same_falsediv_url_ci95": f"[{100*ci_s_lo:+.2f}, {100*ci_s_hi:+.2f}] pp",
        })
        raw_p_list.extend([pm, ps])

    holm_adj = holm_bonferroni(raw_p_list)
    for i, r in enumerate(mc_rows):
        r["mixed_exact_p_holm10"] = holm_adj[2 * i]
        r["same_falsediv_p_holm10"] = holm_adj[2 * i + 1]

    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(out_dir / "gain_mcnemar_holm_url.csv", index=False)
    print("\n=== MCNEMAR + HOLM-10 + URL BOOTSTRAP ===")
    print(mc_df.to_string(index=False))


if __name__ == "__main__":
    main()
