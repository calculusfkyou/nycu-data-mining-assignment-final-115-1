#!/usr/bin/env python3
"""P4: TeleAI-inspired 9-class Evasion -> 3-class Clarity hierarchical probability-sum
baseline on the fixed Train URL 5-fold CV (outputs/handoff/folds_url_5fold.csv),
comparing direct 3-class vs 9->3 hierarchical LR under balanced & unweighted settings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from clarity_baseline import BASE, FIN, MARKERS, features as baseline_features  # noqa: E402
from eda import LABELS, load, norm  # noqa: E402
from turn_diagnostics import annotate as annotate_turns, evaluate as evaluate_turn  # noqa: E402
from ablation_and_splits import paired_url_bootstrap  # noqa: E402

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


def map_9_probs_to_3(probs_9: np.ndarray, classes_9: np.ndarray) -> np.ndarray:
    """Sum 9-class probabilities into 3 Clarity classes using explicit clf.classes_ order."""
    clarity_probs = np.zeros((probs_9.shape[0], len(LABELS)), dtype=float)
    for col_idx, ev_lbl in enumerate(classes_9):
        c_lbl = EVASION_TO_CLARITY[str(ev_lbl)]
        c_idx = LABELS.index(c_lbl)
        clarity_probs[:, c_idx] += probs_9[:, col_idx]
    return np.array([LABELS[i] for i in np.argmax(clarity_probs, axis=1)], dtype=object)


@threadpool_limits.wrap(limits=1)
def main() -> None:
    data_dir = Path("data")
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load("train", data_dir)
    turn_df = annotate_turns(train_df, labeled=True)
    folds_df = pd.read_csv("outputs/handoff/folds_url_5fold.csv")
    folds = folds_df["fold"].to_numpy()
    groups = train_df["url"].map(norm).to_numpy()

    y3 = train_df["clarity_label"].to_numpy()
    y9 = train_df["evasion_label"].to_numpy()
    x_basic = pd.DataFrame(
        [baseline_features(q, a) for q, a in zip(train_df["question"], train_df["interview_answer"])],
        columns=BASE + FIN + MARKERS,
    )[BASE]

    oof: dict[str, np.ndarray] = {
        "direct_3class_balanced": np.full(len(train_df), "", dtype=object),
        "direct_3class_unweighted": np.full(len(train_df), "", dtype=object),
        "hier_9to3_balanced": np.full(len(train_df), "", dtype=object),
        "hier_9to3_unweighted": np.full(len(train_df), "", dtype=object),
    }

    for fold_id in sorted(np.unique(folds)):
        tr = folds != fold_id
        va = folds == fold_id

        q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["question"].iloc[tr])
        a_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["interview_answer"].iloc[tr])
        X_txt = hstack([q_vec.transform(train_df["question"]), a_vec.transform(train_df["interview_answer"])], format="csr")
        X_num = csr_matrix(StandardScaler().fit(x_basic.iloc[tr]).transform(x_basic))
        X = hstack([X_txt, X_num], format="csr")

        for cw_name, cw in [("balanced", "balanced"), ("unweighted", None)]:
            clf3 = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight=cw).fit(X[tr], y3[tr])
            oof[f"direct_3class_{cw_name}"][va] = clf3.predict(X[va])

            clf9 = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight=cw).fit(X[tr], y9[tr])
            probs9 = clf9.predict_proba(X[va])
            oof[f"hier_9to3_{cw_name}"][va] = map_9_probs_to_3(probs9, clf9.classes_)

    oof_df = pd.DataFrame({"row": np.arange(len(train_df)), "fold": folds, "gold": y3, **oof})
    rows = []
    details = {}
    for mname, pred in oof.items():
        pf1 = f1_score(y3, pred, labels=LABELS, average=None, zero_division=0)
        tm = evaluate_turn(turn_df, oof_df, "strict_mixed", mname)
        ts = evaluate_turn(turn_df, oof_df, "strict_same", mname)
        row = {
            "model": mname,
            "macro_f1": round(float(pf1.mean()), 5),
            "clear_reply_f1": round(float(pf1[0]), 5),
            "ambivalent_f1": round(float(pf1[1]), 5),
            "non_reply_f1": round(float(pf1[2]), 5),
            "mixed416_exact_rate": round(tm["exact_rate"], 4),
            "same480_false_div_rate": round(ts["varied_turns"] / ts["turns"], 4),
        }
        rows.append(row)
        details[mname] = row

    boot = {
        "hier_balanced_vs_direct_balanced": paired_url_bootstrap(
            y3, groups, oof["hier_9to3_balanced"], oof["direct_3class_balanced"]
        ),
        "hier_unweighted_vs_direct_balanced": paired_url_bootstrap(
            y3, groups, oof["hier_9to3_unweighted"], oof["direct_3class_balanced"]
        ),
    }

    pd.DataFrame(rows).to_csv(out_dir / "hierarchical_9to3.csv", index=False)
    (out_dir / "hierarchical_9to3.json").write_text(json.dumps({"models": details, "paired_bootstrap": boot}, indent=2))
    print("=== TeleAI-Style 9->3 Hierarchical Baseline (Train URL 5-fold OOF) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("Bootstrap:", json.dumps(boot, indent=2))


if __name__ == "__main__":
    main()
