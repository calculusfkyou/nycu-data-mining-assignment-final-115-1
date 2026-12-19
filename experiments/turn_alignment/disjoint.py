"""Refit predictors with all Train URLs also present in Dev excluded. Dev labels only used after predicting."""

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import argparse
from inputs import read, folds, OUT, dense, nd, ladder, CACHE, LABELS, eligible
from nested import lgbm, lr, probs, LogisticRegression
from pair import ids, train_models, gate_X, get_X, predict, logodds
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


def pool_mask():
    return ~read("train").url_key.isin(set(read("dev").url_key)).to_numpy()


@threadpool_limits.wrap(limits=1)
def fit(k):
    p = CACHE / ("restricted" + str(k) + ".npz")
    if p.exists():
        return
    full = pool_mask()
    f = folds()
    use = full & (f != k)
    train = read("train")[use]
    tr = dense("train").to_numpy()[use]
    test = read("train")[full & (f == k)] if k else read("dev")
    te = dense("train").to_numpy()[full & (f == k)] if k else dense("dev").to_numpy()
    assert set(train.url_key).isdisjoint(set(test.url_key) | set(read("dev").url_key))
    a, b = ladder.build_multiview_features(train, test, tr, te)
    y = train.clarity_label.to_numpy()
    p2 = probs(lgbm().fit(tr, y), te)
    p3 = probs(lr(0.6).fit(a, y), b)
    sw = ladder.balanced3_sample_weights_on9(y)
    p9 = probs(
        LogisticRegression(C=0.8, max_iter=1500).fit(
            a, train.evasion_label.to_numpy(), sample_weight=sw
        ),
        b,
        nd.EVASION_LABELS,
    )
    np.savez(p, i=test.index.to_numpy(), p2=p2, p3=p3, p9=p9)
    print("complete", k, len(train), len(test), flush=True)


def main(jobs):
    mask = pool_mask()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(fit, [0, 1, 2, 3, 4, 5]))
    z = [np.full((len(mask), c), np.nan) for c in [3, 9, 3]]
    keys = ["p3", "p9", "p2"]
    for k in range(1, 6):
        d = np.load(CACHE / ("restricted" + str(k) + ".npz"))
        for v, key in zip(z, keys):
            v[d["i"]] = d[key]
    assert all(np.isfinite(v[mask]).all() and np.isnan(v[~mask]).all() for v in z)
    dev = read("dev")
    train = read("train")
    G = [g for g in eligible(train) if np.all(mask[g])]
    H = eligible(dev)
    X, _ = get_X("train", z)
    U = gate_X("train", G, z, X)
    assert np.isfinite(U).all()
    # Excluded Train rows never enter training features or targets.
    model = train_models(G, ids(train), X, U)
    d = np.load(CACHE / "restricted0.npz")
    v = [d[key] for key in keys]
    Z, b = get_X("dev", v)
    V = gate_X("dev", H, v, Z)
    yh, pg, rank = predict(model, Z, V, b, H, dev.question_key.to_numpy())
    yh["L3b"] = b.argmax(1)
    y = ids(dev)
    gt = np.array([int(np.ptp(y[g]) > 0) for g in H])
    two = [g for g in H if len(g) == 2 and set(y[g]) == {0, 1}]
    lines = []
    for m in ["L3b", "reorder", "rank_1", "split_rank", "force_same"]:
        met = nd.score_predictions(dev, np.array(LABELS)[yh[m]])
        u = met["turns"]
        z = logodds(b) if m == "L3b" else rank if m != "force_same" else None
        wins = (
            sum(int(z[g[y[g] == 0]][0] > z[g[y[g] == 1]][0]) for g in two)
            if z is not None
            else None
        )
        lines.append(
            dict(
                model=m,
                n_train=mask.sum(),
                n_urls=train[mask].url_key.nunique(),
                n_dev=len(y),
                macro_f1=met["macro_f1"],
                mixed_exact=u["strict_mixed"]["exact_turns"],
                same_div=u["strict_same"]["varied_turns"],
                same_exact=u["strict_same"]["exact_turns"],
                rank_hits=wins,
                rank_total=len(two),
                gate_auc=roc_auc_score(gt, pg) if m == "split_rank" else None,
            )
        )
    pd.DataFrame(lines).to_csv(
        OUT / "disjoint_dev.csv", index=False, float_format="%.7f"
    )
    print(pd.DataFrame(lines).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    main(parser.parse_args().jobs)
