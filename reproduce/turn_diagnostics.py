"""Audit repeated subquestions, then score previously generated train-only OOF predictions.

Inputs use the three CSV versions pinned in eda.py. An OOF file must have one
row per training index with row, fold, gold and one or more prediction columns.
No fit is performed. Gold-defined slices are diagnostic only.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from eda import load, features, LABELS


def annotate(frame, labeled):
    d = features(frame)
    groups = d.groupby("turn_key", sort=False)
    n = groups.question_key.transform("size")
    unique = groups.question_key.transform("nunique")
    d["multirow"] = n.gt(1)
    d["multiquestion"] = unique.gt(1)
    d["no_repeats"] = d.multiquestion & n.eq(unique)
    if labeled:
        if not d.clarity_label.isin(LABELS).all():
            raise ValueError("Unknown or missing clarity labels")
        d["mixed"] = groups.clarity_label.transform("nunique").gt(1)
        d["mixed_multiquestion"] = d.mixed & d.multiquestion
        d["strict_mixed"] = d.no_repeats & d.mixed
        d["strict_same"] = d.no_repeats & ~d.mixed
        d["strict_mixed_two"] = d.strict_mixed & n.eq(2)
    return d


def summary(split, d):
    masks = {"all": np.ones(len(d), dtype=bool)}
    for key in ["multirow", "multiquestion", "no_repeats", "mixed", "mixed_multiquestion",
                "strict_mixed", "strict_same", "strict_mixed_two"]:
        if key in d:
            masks[key] = d[key]
    for key, mask in masks.items():
        sub = d.loc[mask]
        yield dict(split=split, subset=key, turns=sub.turn_key.nunique(), rows=len(sub),
                   urls=sub.url_key.nunique(), median_answer_words_per_row=sub.a_words.median(),
                   median_answer_words_per_turn=sub.drop_duplicates("turn_key").a_words.median())


def aligned(train, path):
    p = pd.read_csv(path, keep_default_na=False).sort_values("row").reset_index(drop=True)
    if not np.array_equal(p.row.to_numpy(), np.arange(len(train))):
        raise ValueError("Missing, duplicated or extra OOF row numbers")
    if not p.gold.equals(train.clarity_label):
        raise ValueError("OOF labels and training rows do not align")
    if p.fold.eq("").any() or p.fold.nunique() < 2 or p.groupby(train.url_key).fold.nunique().max() != 1:
        raise ValueError("Check folds: expected each interview in one validation fold")
    if not p.drop(columns=["row", "fold", "gold"]).isin(LABELS).all().all():
        raise ValueError("Provide only label prediction columns in addition to row, fold and gold")
    return p


def evaluate(d, p, subset, model):
    ix = d[subset]
    keys, y, pred = d.loc[ix, "turn_key"], p.loc[ix, "gold"], p.loc[ix, model]
    correct = y.eq(pred)
    n_turn = keys.nunique()
    full = int(correct.groupby(keys).all().sum())
    varied = int(pred.groupby(keys).nunique().gt(1).sum())
    # For each true label, a random permutation of the predictions inside the
    # turn assigns that label with probability count(predicted label) / size.
    expected = sum((y.eq(label) * pred.eq(label).groupby(keys).transform("mean")).sum()
                   for label in LABELS) / len(y)
    return dict(model=model, subset=subset, turns=n_turn, rows=len(y),
                exact_turns=full, exact_rate=full/n_turn, varied_turns=varied,
                constant_turns=n_turn-varied, row_acc=correct.mean(),
                expected_row_acc_after_shuffle=expected, alignment_delta=correct.mean()-expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--oof", type=Path, help="Optional predictions from clarity_baseline.py")
    parser.add_argument("--out", type=Path, default=Path("outputs/turns"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    counts = []
    for name in ["train", "dev", "eval"]:
        frame = load(name, args.data)
        if name == "eval":
            frame = frame[["url", "question", "interview_answer", "interview_question"]]
        table = annotate(frame, name != "eval")
        counts.extend(summary(name, table))
        if name == "train":
            train = table
    out = pd.DataFrame(counts)
    out.to_csv(args.out/"turn_counts.csv", index=False)
    print(out.to_string(index=False))
    if args.oof:
        p = aligned(train, args.oof)
        models = [k for k in p.columns if k not in {"row", "fold", "gold"}]
        result = pd.DataFrame(evaluate(train, p, subset, model)
                              for subset in ["strict_mixed", "strict_same", "strict_mixed_two"]
                              for model in models)
        result.to_csv(args.out/"turn_scores.csv", index=False)
        print(result[result.subset.eq("strict_mixed")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
