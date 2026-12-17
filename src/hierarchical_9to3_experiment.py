#!/usr/bin/env python3
"""P4 (Corrected): TeleAI-inspired 9-class Evasion -> 3-class Clarity hierarchical
probability-sum baseline on the fixed Train URL 5-fold CV, comparing:
1. direct3: class_weight='balanced' on 3-class Clarity
2. balanced9: class_weight='balanced' on 9-class Evasion (effective 1:5:3 coarse weights)
3. balanced9_parent_prior: balanced9 + post-hoc within-parent prior adjustment
4. balanced3_weights_on9: 9-class Evasion with sample_weight = N / (3 * count3[parent(y)])
"""
from __future__ import annotations

import json
import sys
from collections import Counter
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


def failed_constant_count(turn_df: pd.DataFrame, pred: np.ndarray, subset_col: str) -> int:
    m = turn_df[subset_col].to_numpy()
    sub = turn_df.loc[m, ["turn_key", "clarity_label"]].copy()
    sub["pred"] = pred[m]
    sub["ok"] = sub["clarity_label"].eq(sub["pred"])
    g = sub.groupby("turn_key")
    exact = g["ok"].all()
    flat = g["pred"].nunique().eq(1)
    return int((~exact & flat).sum())


@threadpool_limits.wrap(limits=1)
def main() -> None:
    data_dir = Path("data")
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load("train", data_dir)
    turn_df = annotate_turns(train_df, labeled=True)
    folds_df = pd.read_csv("outputs/handoff/folds_url_5fold.csv").sort_values("row_idx").reset_index(drop=True)
    folds = folds_df["fold"].to_numpy()
    groups = train_df["url"].map(norm).to_numpy()

    y3 = train_df["clarity_label"].to_numpy()
    y9 = train_df["evasion_label"].to_numpy()
    x_basic = pd.DataFrame(
        [baseline_features(q, a) for q, a in zip(train_df["question"], train_df["interview_answer"])],
        columns=BASE + FIN + MARKERS,
    )[BASE]

    names = ("direct3", "balanced9", "balanced9_parent_prior", "balanced3_weights_on9")
    oof: dict[str, np.ndarray] = {k: np.full(len(train_df), "", dtype=object) for k in names}
    labels_arr = np.array(LABELS)

    for fold_id in sorted(np.unique(folds)):
        tr = folds != fold_id
        va = folds == fold_id
        count3, count9 = Counter(y3[tr]), Counter(y9[tr])

        q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["question"].iloc[tr])
        a_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["interview_answer"].iloc[tr])
        X_txt = hstack([q_vec.transform(train_df["question"]), a_vec.transform(train_df["interview_answer"])], format="csr")
        X_num = csr_matrix(StandardScaler().fit(x_basic.iloc[tr]).transform(x_basic))
        X = hstack([X_txt, X_num], format="csr")

        w3 = np.array([tr.sum() / (3.0 * count3[c]) for c in y3[tr]])
        for mname, target, cw, sw in [
            ("direct3", y3, "balanced", None),
            ("balanced9", y9, "balanced", None),
            ("balanced3_weights_on9", y9, None, w3),
        ]:
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight=cw)
            clf.fit(X[tr], target[tr], sample_weight=sw)
            if mname == "direct3":
                oof[mname][va] = clf.predict(X[va])
                continue
            mapping = np.array([labels_arr == EVASION_TO_CLARITY[str(c)] for c in clf.classes_], dtype=float)
            p9 = clf.predict_proba(X[va])
            p3 = p9 @ mapping
            oof[mname][va] = labels_arr[p3.argmax(axis=1)]
            if mname == "balanced9":
                prior = np.array([count9[str(c)] / count3[EVASION_TO_CLARITY[str(c)]] for c in clf.classes_])
                scores = (p9 * prior) @ mapping
                oof["balanced9_parent_prior"][va] = labels_arr[scores.argmax(axis=1)]

    oof_df = pd.DataFrame({"row": np.arange(len(train_df)), "fold": folds, "gold": y3, **oof})
    rows = []
    details = {}
    for mname, pred in oof.items():
        pf1 = f1_score(y3, pred, labels=LABELS, average=None, zero_division=0)
        tm = evaluate_turn(turn_df, oof_df, "strict_mixed", mname)
        ts = evaluate_turn(turn_df, oof_df, "strict_same", mname)
        fc = failed_constant_count(turn_df, pred, "strict_mixed")
        row = {
            "model": mname,
            "macro_f1": round(float(pf1.mean()), 5),
            "clear_reply_f1": round(float(pf1[0]), 5),
            "ambivalent_f1": round(float(pf1[1]), 5),
            "non_reply_f1": round(float(pf1[2]), 5),
            "mixed416_exact_turns": int(tm["exact_turns"]),
            "mixed416_exact_rate": round(tm["exact_rate"], 4),
            "mixed416_constant_turns": int(tm["constant_turns"]),
            "mixed416_failed_constant": fc,
            "same480_false_div_turns": int(ts["varied_turns"]),
            "same480_false_div_rate": round(ts["varied_turns"] / ts["turns"], 4),
        }
        rows.append(row)
        details[mname] = row

    boot = {
        "balanced3_weights_on9_vs_direct3": paired_url_bootstrap(y3, groups, oof["balanced3_weights_on9"], oof["direct3"]),
        "balanced3_weights_on9_vs_balanced9": paired_url_bootstrap(y3, groups, oof["balanced3_weights_on9"], oof["balanced9"]),
        "balanced9_parent_prior_vs_direct3": paired_url_bootstrap(y3, groups, oof["balanced9_parent_prior"], oof["direct3"]),
        "balanced9_parent_prior_vs_balanced9": paired_url_bootstrap(y3, groups, oof["balanced9_parent_prior"], oof["balanced9"]),
    }

    pd.DataFrame(rows).to_csv(out_dir / "hierarchical_9to3.csv", index=False)
    (out_dir / "hierarchical_9to3.json").write_text(json.dumps({"models": details, "paired_bootstrap": boot}, indent=2))
    print("=== TeleAI-Style 9->3 Weight Comparison (Train URL 5-fold OOF) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("Bootstrap:", json.dumps(boot, indent=2))


if __name__ == "__main__":
    main()
