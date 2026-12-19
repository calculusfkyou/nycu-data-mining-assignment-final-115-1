"""Within-turn ranking ablation and exact cluster sign flips for differences in counts."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from itertools import product
from inputs import OUT, read, eligible, folds
from nested import level1
from pair import get_X, ids, logodds
from evaluate import bootmap, band, results


def signflip(u, delta):
    diffs = pd.Series(delta).groupby(u).sum().astype(int)
    increments = np.abs(diffs[diffs != 0].values)
    pmf = np.ones(1, dtype=float)
    for k in increments:
        pmf = (np.pad(pmf, (0, 2 * k)) + np.pad(pmf, (2 * k, 0))) * 0.5
    values = np.arange(len(pmf)) - len(pmf) // 2
    return len(increments), float(pmf[np.abs(values) >= abs(diffs.sum())].sum())


def rank_score(groups, Y, X, Xte):
    x = X.to_numpy()
    D = []
    W = []
    for g in groups:
        pairs = list(product(g[Y[g] == 0], g[Y[g] == 1]))
        for i, j in pairs:
            D.extend([x[i] - x[j], x[j] - x[i]])
            W.extend([0.5 / len(pairs)] * 2)
    D = np.array(D)
    sc = StandardScaler(with_mean=False).fit(D, sample_weight=np.array(W))
    lr = LogisticRegression(fit_intercept=False, C=0.02, max_iter=1000)
    lr.fit(sc.transform(D), np.tile([1, 0], len(W) // 2), sample_weight=np.array(W))
    return lr.decision_function(sc.transform(Xte.to_numpy()))


def run():
    f = folds()
    tr = read("train")
    Y = ids(tr)
    training_groups = eligible(tr)
    summary = []
    tests = []
    by_fd = []
    for name in ("train", "dev"):
        te = read(name)
        y = ids(te)
        groups = eligible(te)
        pred, gate, rank, base = results(name)

        def state(g, m):
            p = pred[m][g]
            return int(np.all(p == y[g])), int(np.ptp(p) != 0)

        for metric, sub, idx in [
            ("mixed_exact", True, 0),
            ("false_split", False, 1),
            ("same_exact", False, 0),
        ]:
            subset = [g for g in groups if (np.ptp(y[g]) != 0) == sub]
            url = te.url_key.values[[g[0] for g in subset]]
            diff = np.array(
                [state(g, "split_rank")[idx] - state(g, "L3b")[idx] for g in subset]
            )
            n, p = signflip(url, diff)
            tests.append(
                dict(
                    split=name,
                    contrast="split_rank vs L3b",
                    metric=metric,
                    up=(diff > 0).sum(),
                    down=(diff < 0).sum(),
                    effective_urls=n,
                    p_signflip=p,
                )
            )
        variants = {"L3b": logodds(base), "rank": rank}
        for k in range(1, 6) if name == "train" else [0]:
            P, _, _, held = level1((k,) if k else ())
            X, _ = get_X("train", P)
            V = X if k else get_X("dev", held)[0]
            sel = (f == k) if k else np.ones(len(te), dtype=bool)
            A = [g for g in training_groups if f[g[0]] != k]
            qcols = [
                "stems",
                "shared",
                "iq_coverage",
                "binary",
                "either",
                "how",
                "why",
                "vague",
                "q_rel_pos_in_iq",
                "q_exact_in_iq",
                "q_ends_qmark",
                "q_is_when",
                "q_is_howmany",
                "q_starts_wrapper",
            ]
            pcols = ["l3b", "l3a", "l2"]
            acols = [v for v in X if v not in qcols + pcols]
            for typ, cols in [
                ("question_context", qcols),
                ("answer_matching", acols),
                ("inner_probs", pcols),
                ("text_no_probs", qcols + acols),
                ("check_all", list(X)),
            ]:
                v = rank_score(A, Y, X[cols], V[cols])
                variants.setdefault(typ, np.zeros(len(te)))[sel] = v[sel]
        assert np.allclose(variants.pop("check_all"), rank)
        pairs = [g for g in groups if len(g) == 2 and set(y[g]) == {0, 1}]
        u = te.url_key.values[[g[0] for g in pairs]]
        labels, urls = pd.factorize(u, sort=True)
        w = bootmap(labels)
        sample_weight = w[:, labels]
        inds = (
            f[[g[0] for g in pairs]] if name == "train" else np.zeros(len(pairs), int)
        )
        comp = {}
        for typ, z in variants.items():
            d = np.array([z[g[y[g] == 0]][0] - z[g[y[g] == 1]][0] for g in pairs])
            comp[typ] = c = (d > 0) + 0.5 * (d == 0)
            score = sample_weight @ c / sample_weight.sum(axis=1)
            summary.append(
                dict(
                    split=name,
                    method=typ,
                    hits=sum(c),
                    n=len(c),
                    ties=(d == 0).sum(),
                    **band(score),
                )
            )
            for k in np.unique(inds):
                by_fd.append(
                    dict(
                        split=name,
                        method=typ,
                        fold=k,
                        hits=sum(c[inds == k]),
                        n=sum(inds == k),
                    )
                )
        delta = comp["rank"] - comp["L3b"]
        assert np.isin(delta, [-1, 0, 1]).all()
        n, p = signflip(u, delta)
        tests.append(
            dict(
                split=name,
                contrast="rank vs L3b",
                metric="pair_accuracy",
                up=(delta > 0).sum(),
                down=(delta < 0).sum(),
                effective_urls=n,
                p_signflip=p,
            )
        )
    for data, stem in [
        (summary, "rank_features"),
        (tests, "paired_flip"),
        (by_fd, "rank_folds"),
    ]:
        df = pd.DataFrame(data)
        df.to_csv(OUT / (stem + ".csv"), index=False, float_format="%.8f")
        if stem != "rank_folds":
            print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    run()
