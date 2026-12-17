"""CLARITY Subtask 1 | Reproducible, train-only pilot (CPU).

Run: python clarity_baseline.py train.csv --out clarity_results
Data: https://github.com/CLaC-Lab/SemEval-2026-task6-CLARITY/blob/main/datasets/train_dataset.csv
Training CSV Git blob: 318cc1da67d501f50a8e70cdb62e905423586579
Tested: Python 3.12, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0.
No dev or official evaluation data are used. The script saves predictions by row
number, fold scores, pooled scores and paired URL bootstrap differences.

Reference: Al Nuaimi et al. (2025), https://aclanthology.org/2025.finnlp-2.12/
We adapt selected cues. The lexicons, tense proxies, cross-validation design
and feature combinations are our own. No embeddings, LLM or gold strategy
labels are used as features. The three response markers below are informed
by the CLARITY taxonomy (https://aclanthology.org/2026.semeval-1.449/).
"""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
BLOB = "318cc1da67d501f50a8e70cdb62e905423586579"
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)*|[0-9]+")
HEDGE = re.compile(r"\b(?:maybe|perhaps|probably|possibly|might|may|could|i think|i believe|it seems|sort of|kind of|roughly|approximately)\b")
PAST = re.compile(r"\b(?:did|was|were|had|yesterday|previously|last (?:year|month|week)|ago)\b")
FUTURE = re.compile(r"\b(?:will|shall|going to|tomorrow|next (?:year|month|week)|in the future)\b|'ll\b")
REFUSE = re.compile(r"\b(?:no comment|(?:can't|cannot|won't|wouldn't|will not|not going to|decline to|not prepared to) (?:answer|discuss|comment|speculate|say|get into|talk about|address)|not commenting)\b")
UNKNOWN = re.compile(r"\b(?:i|we) (?:don't know|do not know|don't recall|can't recall|have no idea|don't remember|can't remember|am not aware)\b|\bi'm not (?:sure|aware)\b")
CLARIFY = re.compile(r"\b(?:what do you mean|are you asking|can you repeat|could you repeat|could you clarify|what was (?:the|your) question|say that again)\b")
BASE = ["log_q_words", "log_a_words", "log_a_over_q", "coverage", "jaccard"]
FIN = ["log_hedges", "hedges_per_100", "answer_entropy", "q_past", "q_future",
       "a_past", "a_future", "q_past_a_future", "new_future"]
MARKERS = ["refusal", "ignorance", "clarification"]


def features(question, answer):
    q, a = [re.sub(r"\s+", " ", t.lower().replace("’", "'")).strip() for t in (question, answer)]
    qw, aw = WORDS.findall(q), WORDS.findall(a)
    qs, ans = set(qw), set(aw)
    overlap = len(qs & ans)
    nq, na = max(1, len(qw)), max(1, len(aw))
    base = [np.log1p(nq), np.log1p(na), np.log1p(na/nq),
            overlap / max(1, len(qs)), overlap / max(1, len(qs | ans))]
    p = np.unique(aw, return_counts=True)[1] / na
    hedges = len(HEDGE.findall(a))
    qp, qf, ap, af = [int(bool(pattern.search(t))) for t in (q, a) for pattern in (PAST, FUTURE)]
    fin = [np.log1p(hedges), 100*hedges/na, -np.sum(p*np.log2(p)),
           qp, qf, ap, af, qp*af, (1-qf)*af]
    markers = [int(bool(pattern.search(a))) for pattern in (REFUSE, UNKNOWN, CLARIFY)]
    return base + fin + markers


def report(y, pred, fold):
    out = []
    for model, yhat in pred.items():
        f = f1_score(y, yhat, labels=LABELS, average=None, zero_division=0)
        out.append(dict(fold=fold, model=model, macro_f1=f.mean(), **dict(zip(LABELS, f))))
    return pd.DataFrame(out)


def paired_deltas(y, groups, preds):
    """Resample whole interviews with replacement, conditioning on fixed OOF predictions."""
    contrasts = [("financial", "basic"), ("adapted", "financial"),
                 ("tfidf+basic", "tfidf"), ("tfidf+financial", "tfidf+basic"),
                 ("tfidf+adapted", "tfidf+financial"), ("tfidf+adapted", "tfidf")]
    codes, urls = pd.factorize(groups, sort=True)
    n = len(urls)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=5000)
    weights = np.vstack([np.ones(n), counts])
    scores = {}
    for key, guess in preds.items():
        per_label = []
        for label in LABELS:
            truth, pred = (y == label), (guess == label)
            tp = weights @ np.bincount(codes, weights=truth & pred, minlength=n)
            denom = weights @ np.bincount(codes, weights=truth.astype(int)+pred, minlength=n)
            per_label.append(2*tp/np.maximum(denom, 1))
        scores[key] = np.mean(per_label, axis=0)
    results = []
    for a, b in contrasts:
        diff = scores[a] - scores[b]
        lo, hi = np.quantile(diff[1:], [.025, .975])
        results.append(dict(model=a, reference=b, delta=diff[0], lower95=lo, upper95=hi))
    return pd.DataFrame(results)


@threadpool_limits.wrap(limits=1)
def main(path, out):
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    print("CSV git blob", blob)
    if blob != BLOB:
        print("Warning: CSV differs from the pilot. Check dataset version and line endings.")
    d = pd.read_csv(path, keep_default_na=False)
    y = d.clarity_label.to_numpy()
    assert set(y) == set(LABELS)
    groups = d.url.str.lower().str.split().str.join(" ").to_numpy()
    assert all(groups) and d[["question", "interview_answer"]].ne("").all().all()
    print(len(d), "rows,", len(set(groups)), "interviews")
    x = pd.DataFrame([features(q, a) for q, a in zip(d.question, d.interview_answer)],
                     columns=BASE + FIN + MARKERS)
    assert np.isfinite(x.values).all()
    splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.full(len(y), -1)
    oof, scores = {}, []
    for i, (tr, va) in enumerate(splits.split(d, y, groups), 1):
        assert not set(groups[tr]).intersection(groups[va])
        assert (folds[va] == -1).all()
        folds[va] = i
        guesses = {"majority": np.repeat(d.clarity_label.iloc[tr].mode().iat[0], len(va))}
        texts = []
        for column in ("question", "interview_answer"):
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
            vec.fit(d[column].iloc[tr])
            texts.append(vec.transform(d[column]))
        text = hstack(texts, format="csr")
        # Each column is standardized independently on training rows only.
        num = csr_matrix(StandardScaler().fit(x.iloc[tr]).transform(x))
        designs = {"tfidf": text}
        for key, width in [("basic", len(BASE)), ("financial", len(BASE+FIN)), ("adapted", x.shape[1])]:
            designs[key] = num[:, :width]
            designs["tfidf+" + key] = hstack([text, num[:, :width]], format="csr")
        for name, X in designs.items():
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            guesses[name] = clf.predict(X[va])
        for name, labels in guesses.items():
            oof.setdefault(name, np.full(len(y), "", dtype=object))[va] = labels
        scores.append(report(y[va], guesses, i))
        print("Fold", i, "complete:", len(va), "held out", flush=True)
    assert (folds > 0).all() and all((guess != "").all() for guess in oof.values())
    pooled = report(y, oof, "pooled")
    delta = paired_deltas(y, groups, oof)
    print(pooled.round(5).to_string(index=False))
    print(delta.round(5).to_string(index=False))
    out.mkdir(exist_ok=True, parents=True)
    pd.concat(scores+[pooled]).to_csv(out/"scores.csv", index=False)
    pd.DataFrame(dict(row=np.arange(len(y)), fold=folds, gold=y, **oof)).to_csv(out/"oof.csv", index=False)
    delta.to_csv(out/"paired_deltas.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Train split only")
    parser.add_argument("--out", type=Path, default=Path("clarity_results"))
    args = parser.parse_args()
    main(args.csv, args.out)
