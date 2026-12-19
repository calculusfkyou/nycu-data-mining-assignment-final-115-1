"""Quantitative Gain Decomposition & Attribution Analysis for Track 1-3."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "now_dong"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as nd  # noqa: E402
import experiment_ladder as ladder  # noqa: E402
import track1_and_synthesis as t1  # noqa: E402

LABELS = nd.LABELS


def main() -> None:
    out_dir = ROOT / "outputs" / "subq_alignment"
    cache_dir = out_dir / "cache"

    train_raw, dev_raw, _ = nd.load_datasets(ROOT / "data")
    train = nd.annotate_turns(train_raw, labeled=True)
    dev = nd.annotate_turns(dev_raw, labeled=True)
    folds = nd.load_folds(ROOT / "outputs" / "handoff" / "folds_url_5fold.csv")
    y_tr = np.array([LABELS.index(s) for s in train["clarity_label"]], dtype=int)

    bc = np.load(cache_dir / "base_depth2.npz")
    p2 = np.zeros((len(train), 3))
    p3 = np.zeros((len(train), 3))
    p9 = np.zeros((len(train), len(nd.EVASION_LABELS)))
    for fd in range(1, 6):
        ix = bc[f"ix_{fd}"]
        p2[ix] = bc[f"p2_{fd}"]
        p3[ix] = bc[f"p3_{fd}"]
        p9[ix] = bc[f"p9_{fd}"]
    oof_base = {"l2": p2, "l3a": p3, "l3b": ladder.project_9to3(p9)}
    dev_base = {"l2": bc["p2_full"], "l3a": bc["p3_full"], "l3b": ladder.project_9to3(bc["p9_full"])}

    arms = [
        "roberta_ce3",
        "roberta_ce9to3",
        "roberta_ce9to3_pair",
        "roberta_ev_ce9to3_pair",
        "deberta_ce3",
        "deberta_ce9to3_pair",
    ]
    neural = {}
    for a in arms:
        d = np.load(out_dir / f"neural_{a}.npz")
        neural[a] = {"oof": d["oof_probs"], "dev": d["dev_probs"]}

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

    n_tr = np.column_stack([t1.logodds_ca(neural[a]["oof"]) for a in sorted(neural)])
    n_dv = np.column_stack([t1.logodds_ca(neural[a]["dev"]) for a in sorted(neural)])
    rk_tr, _ = t1.fit_and_eval_ranker(
        np.hstack([X_lex_tr, X_sem_tr, X_l3b_tr, n_tr]),
        np.hstack([X_lex_dv, X_sem_dv, X_l3b_dv, n_dv]),
        y_tr, groups_tr, folds,
    )

    U_tr = t1.build_gate_features(
        groups_tr, dense_tr, lex_tr, oof_base,
        sem_df=sem_tr, neural_probs={k: v["oof"] for k, v in neural.items()},
    )
    U_dv = t1.build_gate_features(
        groups_dv, dense_dv, lex_dv, dev_base,
        sem_df=sem_dv, neural_probs={k: v["dev"] for k, v in neural.items()},
    )
    pg_tr, _ = t1.run_gate_cv(U_tr, y_gate_tr, g_folds, U_dv, model_type="lr")

    ens_oof = 0.35 * oof_base["l3b"] + 0.40 * neural["deberta_ce9to3_pair"]["oof"] + 0.25 * neural["roberta_ce9to3_pair"]["oof"]
    gated_oof = t1.apply_gated_ranker(ens_oof, rk_tr, groups_tr, pg_tr, tau=0.45, scale=1.0)

    models_oof = {
        "L3b_MultiViewTFIDF+Zoo_LR9to3": np.array(LABELS)[oof_base["l3b"].argmax(1)],
        "Track3_roberta_ce3": np.array(LABELS)[neural["roberta_ce3"]["oof"].argmax(1)],
        "Track3_roberta_ce9to3": np.array(LABELS)[neural["roberta_ce9to3"]["oof"].argmax(1)],
        "Track3_roberta_ce9to3_pair": np.array(LABELS)[neural["roberta_ce9to3_pair"]["oof"].argmax(1)],
        "Track3_roberta_ev_ce9to3_pair": np.array(LABELS)[neural["roberta_ev_ce9to3_pair"]["oof"].argmax(1)],
        "Track3_deberta_ce3": np.array(LABELS)[neural["deberta_ce3"]["oof"].argmax(1)],
        "Track3_deberta_ce9to3_pair": np.array(LABELS)[neural["deberta_ce9to3_pair"]["oof"].argmax(1)],
        "Ensemble_L3b+DeBERTaPair+RoBERTaPair": np.array(LABELS)[ens_oof.argmax(1)],
        "Ensemble+SemNeuralGate+FullRanker": np.array(LABELS)[gated_oof],
    }

    # Verify exact reproduction of Ensemble+SemNeuralGate+FullRanker
    sc_chk = nd.score_predictions(train, models_oof["Ensemble+SemNeuralGate+FullRanker"])
    f1_chk = round(sc_chk["macro_f1"], 4)
    mix_chk = sc_chk["turns"]["strict_mixed"]["exact_turns"]
    div_chk = sc_chk["turns"]["strict_same"]["varied_turns"]
    print(f"Verification: OOF Macro-F1={f1_chk}, mixed={mix_chk}/416, same_div={div_chk}/480")
    assert f1_chk == 0.6047 and mix_chk == 77 and div_chk == 100, "Mismatch vs scoreboard!"

    y = train["clarity_label"].to_numpy()
    slices = {
        "singleq": ~train["no_repeats"].to_numpy(),
        "strict_same": train["strict_same"].to_numpy(),
        "strict_mixed": train["strict_mixed"].to_numpy(),
    }

    decomp_rows = []
    for name, pred in models_oof.items():
        pc = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
        row = {
            "model": name,
            "oof_macro_f1": round(float(pc.mean()), 4),
            "f1_clear_reply": round(float(pc[0]), 4),
            "f1_ambivalent": round(float(pc[1]), 4),
            "f1_clear_non_reply": round(float(pc[2]), 4),
        }
        for sn, mask in slices.items():
            row[f"{sn}_f1"] = round(float(f1_score(y[mask], pred[mask], labels=LABELS, average="macro", zero_division=0)), 4)
            row[f"{sn}_acc"] = round(float((y[mask] == pred[mask]).mean()), 4)
        decomp_rows.append(row)

    decomp_df = pd.DataFrame(decomp_rows)
    decomp_df.to_csv(out_dir / "gain_decomposition_per_class_slice.csv", index=False)
    print("\n=== PER-CLASS & SLICE GAIN DECOMPOSITION ===")
    print(decomp_df.to_string(index=False))

    def turn_exact(pred: np.ndarray, subset: str) -> pd.Series:
        ix = train[subset]
        keys = train.loc[ix, "turn_key"]
        corr = pd.Series(pred, index=train.index).loc[ix].eq(train.loc[ix, "clarity_label"])
        return corr.groupby(keys).all()

    def turn_varied(pred: np.ndarray, subset: str) -> pd.Series:
        ix = train[subset]
        keys = train.loc[ix, "turn_key"]
        return pd.Series(pred, index=train.index).loc[ix].groupby(keys).nunique().gt(1)

    pairs = [
        ("Ensemble+SemNeuralGate+FullRanker", "Ensemble_L3b+DeBERTaPair+RoBERTaPair"),
        ("Ensemble+SemNeuralGate+FullRanker", "Track3_roberta_ce3"),
        ("Ensemble+SemNeuralGate+FullRanker", "L3b_MultiViewTFIDF+Zoo_LR9to3"),
        ("Track3_roberta_ce9to3", "Track3_roberta_ce3"),
        ("Track3_roberta_ce9to3_pair", "Track3_roberta_ce9to3"),
    ]
    mc_rows = []
    for a_name, b_name in pairs:
        a_m, b_m = turn_exact(models_oof[a_name], "strict_mixed"), turn_exact(models_oof[b_name], "strict_mixed")
        w_m, l_m = int((a_m & ~b_m).sum()), int((~a_m & b_m).sum())
        p_m = float(binomtest(w_m, w_m + l_m, 0.5).pvalue) if (w_m + l_m) > 0 else 1.0

        a_s, b_s = turn_varied(models_oof[a_name], "strict_same"), turn_varied(models_oof[b_name], "strict_same")
        fix_s, reg_s = int((~a_s & b_s).sum()), int((a_s & ~b_s).sum())
        p_s = float(binomtest(fix_s, fix_s + reg_s, 0.5).pvalue) if (fix_s + reg_s) > 0 else 1.0

        mc_rows.append({
            "model_a": a_name,
            "model_b": b_name,
            "mixed_exact_wins": w_m,
            "mixed_exact_losses": l_m,
            "mixed_exact_net": w_m - l_m,
            "mixed_exact_p": round(p_m, 6),
            "same_falsediv_reduced": fix_s,
            "same_falsediv_added": reg_s,
            "same_falsediv_net_reduced": fix_s - reg_s,
            "same_falsediv_p": round(p_s, 6),
        })

    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(out_dir / "gain_mcnemar_tests.csv", index=False)
    print("\n=== TURN-LEVEL MCNEMAR TESTS ===")
    print(mc_df.to_string(index=False))


if __name__ == "__main__":
    main()
