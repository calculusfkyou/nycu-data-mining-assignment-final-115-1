"""P1: build unified train/test/eval tables + 5-fold StratifiedGroupKFold from data/raw.

Usage: .venv/bin/python scripts/prepare_data.py
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
UOI = ROOT / "third_party/CSE-UOI/files"
SEED, N_FOLDS = 42, 5

CLARITY = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION_TO_CLARITY = {
    "Explicit": "Clear Reply",
    "Implicit": "Ambivalent", "Dodging": "Ambivalent", "General": "Ambivalent",
    "Deflection": "Ambivalent", "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply", "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}
COLS = ["uid", "split", "president", "date", "url", "question_order", "interview_question",
        "interview_answer", "question", "clarity_label", "evasion_label", "evasion_annotators",
        "inaudible", "multiple_questions", "affirmative_questions"]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lines(p):
    return [l.strip() for l in open(p, encoding="utf8") if l.strip()]


def build():
    tr = pd.read_parquet(RAW / "train.parquet")
    tr["evasion_annotators"] = tr.evasion_label.map(lambda x: [x])

    te = pd.read_parquet(RAW / "test.parquet")
    te["evasion_annotators"] = te[["annotator1", "annotator2", "annotator3"]].values.tolist()
    te["evasion_label"] = None  # official: no single gold evasion label on test

    ev = pd.read_csv(UOI / "clarity_task_evaluation_dataset.csv")
    t1, t2 = lines(UOI / "task1_eval_labels.txt"), lines(UOI / "task2_eval_labels.txt")
    assert len(ev) == len(t1) == len(t2) == 237
    ev["clarity_label"] = t1  # labels from the UOI repo, row-aligned (reference only)
    ev["evasion_annotators"] = [[s.strip() for s in l.split(",")] for l in t2]
    ev["evasion_label"] = None

    out = {}
    for name, d in [("train", tr), ("test", te), ("eval", ev)]:
        d = d.reset_index(drop=True).copy()
        d["split"] = name
        d["uid"] = [f"{name}_{i:04d}" for i in range(len(d))]
        out[name] = d[COLS]
    return out


def check(out):
    n = {k: len(v) for k, v in out.items()}
    assert n == {"train": 3448, "test": 308, "eval": 237}, n
    for k, d in out.items():
        assert d.clarity_label.isin(CLARITY).all(), k
        ann = d.evasion_annotators.explode()
        assert ann.isin(EVASION_TO_CLARITY).all(), (k, set(ann) - set(EVASION_TO_CLARITY))
    # train clarity must be implied by its evasion label (task hierarchy)
    tr = out["train"]
    assert (tr.evasion_label.map(EVASION_TO_CLARITY) == tr.clarity_label).all()


def make_folds(tr):
    groups = (tr.url + "||" + tr.interview_answer.str.strip()).factorize()[0]
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = pd.Series(-1, index=tr.index)
    for f, (_, va) in enumerate(skf.split(tr, tr.clarity_label, groups)):
        fold.iloc[va] = f
    folds = pd.DataFrame({"uid": tr.uid, "group": groups, "fold": fold.values})
    assert (folds.fold >= 0).all()
    assert folds.groupby("group").fold.nunique().max() == 1, "group spans folds"
    dist = pd.crosstab(folds.fold, tr.clarity_label.values, normalize="index")
    overall = tr.clarity_label.value_counts(normalize=True)
    max_dev = float((dist - overall).abs().max().max())
    assert max_dev <= 0.03, f"fold class imbalance {max_dev:.3f}"
    return folds, dist, max_dev


def leakage(out):
    norm = lambda s: set(s.str.strip())
    res = {}
    for a, b in [("train", "test"), ("train", "eval"), ("test", "eval")]:
        A, B = out[a], out[b]
        res[f"{a}-{b}"] = {
            "same_answer": len(norm(A.interview_answer) & norm(B.interview_answer)),
            "same_question_answer": len(set(zip(A.question, A.interview_answer)) & set(zip(B.question, B.interview_answer))),
            "same_interview_url": len(set(A.url) & set(B.url)),
        }
    return res


def main():
    out = build()
    check(out)
    folds, dist, max_dev = make_folds(out["train"])
    OUT.mkdir(parents=True, exist_ok=True)
    for k, d in out.items():
        d.to_parquet(OUT / f"{k}.parquet", index=False)
    folds.to_csv(OUT / "folds.csv", index=False)

    stats = {
        "sha256": {p.name: sha256(p) for p in [RAW / "train.parquet", RAW / "test.parquet",
                                              UOI / "clarity_task_evaluation_dataset.csv",
                                              UOI / "task1_eval_labels.txt", UOI / "task2_eval_labels.txt"]},
        "splits": {k: {
            "rows": len(d),
            "interviews": int(d.url.nunique()),
            "answers": int(d.interview_answer.str.strip().nunique()),
            "clarity": d.clarity_label.value_counts().to_dict(),
            "evasion_first_annotator": d.evasion_annotators.str[0].value_counts().to_dict(),
            "president": d.president.fillna("NA").value_counts().to_dict(),
            "answer_words_median": float(d.interview_answer.str.split().str.len().median()),
            "answer_words_p90": float(d.interview_answer.str.split().str.len().quantile(0.9)),
        } for k, d in out.items()},
        "folds": {"n_groups": int(folds.group.nunique()), "rows_per_fold": folds.fold.value_counts().sort_index().tolist(),
                  "max_class_ratio_deviation": round(max_dev, 4), "class_ratio": dist.round(3).to_dict()},
        "leakage": leakage(out),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
