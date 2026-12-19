"""A supervised distinction between 'which question?' and 'should the labels differ?'.
No validation label, annotation, or ordering signal is used in predict().
"""

import argparse
from itertools import product
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from inputs import read, dense, folds, CACHE, LABELS, eligible, ladder, nd
from nested import level1
import evidence


def logodds(p):
    return np.log(np.maximum(p[:, 0], 1e-8)) - np.log(np.maximum(p[:, 1], 1e-8))


def get_X(split, probs):
    f = dense(split)
    z = evidence.get(split)
    p3, p9, p2 = probs
    b = ladder.project_9to3(p9)
    margin = logodds(b)
    props = pd.DataFrame(dict(l3b=margin, l3a=logodds(p3), l2=logodds(p2)))
    aux = f[
        [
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
    ]
    X = pd.concat([props, z, aux], axis=1)
    return X, b


def gate_X(split, groups, P, X):
    f = dense(split)
    p3, p9, p2 = P
    b = ladder.project_9to3(p9)
    obs = f[
        [
            "log_len_a",
            "len_iq",
            "a_qmark_density",
            "a_starts_yesno",
            "a_starts_nonreply",
            "a_nonreply_phrases",
            "a_starts_evade",
            "gz_ratio_a",
            "iq_qmarks",
        ]
    ].to_numpy()
    Z = X[
        [
            "local",
            "exclusive_n",
            "stem_cov",
            "cw_overlap",
            "local_dis",
            "shared",
            "q_rel_pos_in_iq",
            "binary",
            "q_ends_qmark",
            "lead_cov",
        ]
    ].to_numpy()
    ret = []
    for g in groups:
        d = [len(g), *obs[g].mean(0), *Z[g].mean(0), *np.ptp(Z[g], axis=0)]
        for m in [b, p2, p3]:
            u = m[g]
            d.extend(
                [
                    *u.mean(0),
                    *np.ptp(u, axis=0),
                    float(np.ptp(u.argmax(1)) > 0),
                    float(np.mean(u.max(1))),
                    float(1.0 - np.prod(u, axis=0).sum()),
                ]
            )
        ret.append(d)
    return np.array(ret)


def train_models(groups, Y, X, U):
    # First learn same vs mixed from ALL eligible training turns with equal weight per turn.
    target = np.array([int(np.ptp(Y[g]) > 0) for g in groups])
    sc = StandardScaler().fit(U)
    gate = LogisticRegression(C=0.01, max_iter=1000).fit(
        sc.transform(U).clip(-4, 4), target
    )
    # Conditional logistic preference on C vs A pairs. Same answers cancel.
    # Both orientations, no intercept, total weight 1 per informative turn.
    a = X.to_numpy()
    D = []
    w = []
    for g in groups:
        pairs = list(product(g[Y[g] == 0], g[Y[g] == 1]))
        for i, j in pairs:
            D += [a[i] - a[j], a[j] - a[i]]
            w.extend([0.5 / len(pairs)] * 2)
    D = np.stack(D)
    dsc = StandardScaler(with_mean=False).fit(D, sample_weight=np.array(w))
    rank = LogisticRegression(fit_intercept=False, C=0.02, max_iter=1000)
    rank.fit(dsc.transform(D), np.tile([1, 0], len(w) // 2), sample_weight=np.array(w))
    return sc, gate, dsc, rank, target.mean()


def predict(model, X, U, b, groups, keys):
    """Strictly invariant to group row order. Keys are normalized question text, only used for exact ties."""
    sc, gate, dsc, rank, prior = model
    pg = gate.predict_proba(sc.transform(U).clip(-4, 4))[:, 1]
    scores = rank.decision_function(dsc.transform(X.to_numpy()))
    baseline = b.argmax(1)
    m = logodds(b)
    names = [
        "reorder",
        "rank_0.5",
        "rank_1",
        "rank_1.5",
        "split_rank",
        "merge_only",
        "force_same",
    ]
    P = {s: baseline.copy() for s in names}
    for gi, g in enumerate(groups):
        P["force_same"][g] = b[g].mean(0).argmax()
        if pg[gi] < 0.5:
            P["merge_only"][g] = b[g].mean(0).argmax()
        # Preserve Non-Reply decisions in the rank ablations.
        ii = g[baseline[g] != 2]
        if len(ii) < 2:
            continue
        count = (baseline[ii] == 0).sum()
        order = sorted(ii, key=lambda i: (-scores[i], keys[i]))
        P["reorder"][order[:count]] = 0
        P["reorder"][order[count:]] = 1
        centered = scores[ii] - scores[ii].mean()
        avg = m[ii].mean()
        for name, scale in [
            ("rank_0.5", 0.5),
            ("rank_1", 1),
            ("rank_1.5", 1.5),
            (
                "split_rank",
                np.clip((pg[gi] / (1 - pg[gi])) * ((1 - prior) / prior), 0.2, 3),
            ),
        ]:
            P[name][ii] = (avg + scale * centered < 0).astype(int)
    return P, pg, scores


@lru_cache(None)
def turns(split):
    return eligible(read(split))


def ids(df):
    return np.array([LABELS.index(s) for s in df.clarity_label])


def run(dev=False):
    out = {}
    train = read("train")
    f = folds()
    G = turns("train")
    Y = ids(train)
    for name in ["train"] + (["dev"] if dev else []):
        data = read(name)
        groups = turns(name)
        res = {}
        K = data.question_key.to_numpy()
        gate = np.full(len(data), np.nan)
        rank = np.full(len(data), np.nan)
        for k in [0] if name == "dev" else range(1, 6):
            P, _, _, held = level1((k,) if k else ())
            X, base = get_X("train", P)
            U = gate_X("train", G, P, X)
            use = np.array([f[g[0]] != k for g in G])
            gt = [g for g, w in zip(G, use) if w]
            assert all((f[g] != k).all() for g in gt)
            model = train_models(gt, Y, X, U[use])
            if k:
                V = U[~use]
                ge = [g for g, w in zip(G, use) if not w]
                ix = f == k
            else:
                ge = groups
                X, base = get_X("dev", held)
                V = gate_X("dev", groups, held, X)
                ix = np.ones(len(data), bool)
            yp, gatevals, scores = predict(model, X, V, base, ge, K)
            yp["L3b"] = base.argmax(1)
            rank[ix] = scores[ix]
            for g, val in zip(ge, gatevals):
                gate[g] = val
            for n, yh in yp.items():
                res.setdefault(n, np.full(len(data), -1))[ix] = yh[ix]
            # All predictions are independent of row position. Reverse sibling lists as a negative control.
            rev, _, _ = predict(model, X, V, base, [g[::-1] for g in ge], K)
            assert all(np.array_equal(v[ix], yp[n][ix]) for n, v in rev.items())
        assert all((r >= 0).all() for r in res.values())
        assert all(
            np.array_equal(np.sort(res["reorder"][g]), np.sort(res["L3b"][g]))
            for g in groups
        )
        gold = ids(data)
        gprob = np.array([gate[g[0]] for g in groups])
        gtruth = np.array([int(np.ptp(gold[g]) > 0) for g in groups])
        print(name, "gate AUC", roc_auc_score(gtruth, gprob))
        for n, p in res.items():
            t = nd.score_predictions(data, np.array(LABELS)[p])
            print(
                name,
                n,
                round(t["macro_f1"], 5),
                t["turns"]["strict_mixed"]["exact_turns"],
                t["turns"]["strict_same"]["varied_turns"],
                t["turns"]["strict_same"]["exact_turns"],
                round(t["turns"]["strict_mixed"]["alignment_delta"], 4),
            )
        np.savez(CACHE / (name + "_pair.npz"), **res, gate=gate, preference=rank)
        out[name] = res
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    run(parser.parse_args().dev)
