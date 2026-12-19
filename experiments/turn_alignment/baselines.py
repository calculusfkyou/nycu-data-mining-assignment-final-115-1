"""Contrast the older EDA reference and branch reference under their actual feature definitions."""

from inputs import read, dense, folds, LABELS, old, CACHE
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.sparse import csr_matrix, hstack


def main():
    train, dev = read("train"), read("dev")
    basic = ["len_q", "len_a", "len_ratio_aq", "all_overlap", "all_jaccard"]
    f = folds()
    for modern in [False, True]:

        def x(s):
            if modern:
                return dense(s)[basic].to_numpy(float)
            return np.array(
                [
                    old.features(q, a)[:5]
                    for q, a in zip(read(s).question, read(s).interview_answer)
                ]
            )

        X = x("train")
        D = x("dev")
        oof = np.zeros((len(train), 3))
        for k in [1, 2, 3, 4, 5, 0]:
            tr = train[f != k]
            test = train[f == k] if k else dev
            T, V = [], []
            for col, max_n in zip(["question", "interview_answer"], [10000, 20000]):
                vec = TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2 if modern else 3,
                    max_features=max_n if modern else None,
                    sublinear_tf=True,
                )
                T.append(vec.fit_transform(tr[col]))
                V.append(vec.transform(test[col]))
            sc = StandardScaler()
            T.append(csr_matrix(sc.fit_transform(X[f != k])))
            V.append(csr_matrix(sc.transform(X[f == k] if k else D)))
            mod = LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=1000 if modern else 800
            )
            mod.fit(hstack(T, format="csr"), tr.clarity_label.to_numpy())
            pv = mod.predict_proba(hstack(V, format="csr"))[
                :, [list(mod.classes_).index(l) for l in LABELS]
            ]
            if k:
                oof[f == k] = pv
            else:
                devp = pv
        name = "branch" if modern else "eda"
        np.savez(CACHE / (name + ".npz"), train=oof, dev=devp)
        print(
            name,
            old.f1_score(
                train.clarity_label, np.array(LABELS)[oof.argmax(1)], average="macro"
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
