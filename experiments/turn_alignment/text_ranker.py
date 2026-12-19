"""A compact trained text-only conditional preference model. Needs the two branch modules on disk."""

import json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from itertools import product
from inputs import read, dense, eligible, OUT, folds, nd
from pair import ids
import evidence


def design(f, ev):
    c = [
        "cw_overlap",
        "all_overlap",
        "cw_jaccard",
        "max_sent_overlap",
        "q_rel_pos_in_iq",
        "min_sent_ncd",
        "q_exact_in_iq",
        "q_ends_qmark",
        "q_is_when",
        "q_is_howmany",
        "q_starts_wrapper",
        "match_yesno_polarity",
        "first15_cw_overlap",
        "last15_cw_overlap",
    ]
    return pd.concat([ev, f[c]], axis=1)


def text_fit(exclude=0):
    df = read("train")
    f = folds()
    y = ids(df)
    X = design(dense("train"), evidence.get("train"))
    z = X.to_numpy()
    x, w = [], []
    turns = 0
    for g in eligible(df):
        if f[g[0]] == exclude:
            continue
        pairs = list(product(g[y[g] == 0], g[y[g] == 1]))
        turns += int(len(pairs) > 0)
        for a, b in pairs:
            delta = z[a] - z[b]
            x.extend([delta, -delta])
            w.extend([0.5 / len(pairs)] * 2)
    x = np.array(x)
    w = np.array(w)
    scale = StandardScaler(with_mean=False).fit(x, sample_weight=w)
    clf = LogisticRegression(C=0.02, fit_intercept=False, max_iter=1000)
    clf.fit(scale.transform(x), np.tile([1, 0], len(w) // 2), sample_weight=w)
    return dict(
        model="conditional_logit_text",
        source_commit="af04a15461539de17c1c8eaf35a425d3a1bb406b",
        train_turns=turns,
        train_pairs=len(w) // 2,
        excluded_fold=exclude,
        columns=list(X.columns),
        coefficients=(clf.coef_[0] / scale.scale_).tolist(),
    )


def score(df, model):
    f = nd.extract_now_dong_features(df)
    X = design(f, evidence.make(df))
    assert list(X.columns) == model["columns"]
    return X.to_numpy() @ np.array(model["coefficients"])


def make_input(iq, answer, questions):
    if (
        not iq.strip()
        or not answer.strip()
        or len(questions) < 2
        or any(not q.strip() for q in questions)
    ):
        raise ValueError(
            "Provide the full interview question, answer, and two or more nonempty subquestions."
        )
    df = pd.DataFrame(
        {
            "url": "one_turn",
            "interview_question": iq,
            "interview_answer": answer,
            "question": questions,
        }
    )
    df = nd.annotate_turns(df, labeled=False)
    if not df.no_repeats.all():
        raise ValueError("Provide distinct questions in a turn.")
    return df


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path(__file__).with_name("example.json")
    )
    parser.add_argument("--weights", type=Path, default=OUT / "text_ranker.json")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if args.fit:
        args.weights.write_text(
            json.dumps(text_fit(), indent=2) + "\n", encoding="utf-8"
        )
    model = json.loads(args.weights.read_text(encoding="utf-8"))
    sample = json.loads(args.input.read_text(encoding="utf-8"))
    df = make_input(
        sample["interview_question"], sample["interview_answer"], sample["questions"]
    )
    z = score(df, model)
    print("Relative ordering only. Does not decide whether any question was answered.")
    for i in (-z).argsort():
        print("%+.4f  %s" % (z[i] - z.mean(), df.question.iat[i]))


if __name__ == "__main__":
    cli()
