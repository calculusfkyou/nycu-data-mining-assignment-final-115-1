"""Generate fold-specific base outputs, then L4 OOF and threshold tuning inside each outer train set."""

import argparse, time
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from inputs import LABELS, CACHE, nd, ladder, folds, read, dense
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def loc(ban):
    return CACHE / ("exclude_" + ("".join(map(str, sorted(ban))) or "full") + ".npz")


def probs(model, X, classes=LABELS):
    return model.predict_proba(X)[:, [list(model.classes_).index(l) for l in classes]]


def lgbm(l2=True):
    return lgb.LGBMClassifier(
        n_estimators=350 if l2 else 220,
        learning_rate=0.03,
        num_leaves=23 if l2 else 15,
        min_child_samples=25 if l2 else 30,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0 if l2 else 1.5,
        reg_lambda=2 if l2 else 3,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
        n_jobs=1,
        force_col_wise=True,
    )


def lr(c):
    return LogisticRegression(C=c, max_iter=1500, class_weight="balanced")


@threadpool_limits.wrap(limits=1)
def prepare_one(ban):
    if loc(ban).exists():
        return
    t = time.monotonic()
    train, ft = read("train"), dense("train")
    mask = ~np.isin(folds(), ban)
    tr = train[mask]
    x = ft[mask].to_numpy(float)
    if ban:
        va = train[~mask]
        assert not set(va.url_key) & set(tr.url_key)
        z = ft[~mask].to_numpy(float)
    else:
        va = read("dev")
        z = dense("dev").to_numpy(float)
    y = tr.clarity_label.to_numpy()
    p2 = probs(lgbm().fit(x, y), z)
    a, b = ladder.build_multiview_features(tr, va, x, z)
    p3 = probs(lr(0.6).fit(a, y), b)
    y9 = tr.evasion_label.to_numpy()
    w = ladder.balanced3_sample_weights_on9(y)
    p9 = probs(
        LogisticRegression(C=0.8, max_iter=1500).fit(a, y9, sample_weight=w),
        b,
        nd.EVASION_LABELS,
    )
    np.savez(loc(ban), ix=va.index.to_numpy(), p2=p2, p3=p3, p9=p9)
    print(
        "Excluded",
        ban,
        "train",
        len(tr),
        "predict",
        len(va),
        "seconds",
        round(time.monotonic() - t, 2),
        flush=True,
    )


def prepare(depth, jobs):
    dense("train")
    dense("dev")
    todo = [b for size in range(1, depth + 1) for b in combinations(range(1, 6), size)]
    todo.insert(5, ())
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(prepare_one, todo))


from functools import lru_cache


@lru_cache(None)
def level1(excluded):
    """Base features of training rows OOF within allowed folds and held-out rows predicted by allowed folds only."""
    df, ft = read("train"), dense("train")
    f = folds()
    P = [np.full((len(df), k), np.nan) for k in [3, 9, 3]]
    for i in sorted(set(f) - set(excluded)):
        b = sorted((*excluded, i))
        with np.load(loc(b)) as ret:
            va = ret["ix"]
            use = f[va] == i
            for out, k in zip(P, ["p3", "p9", "p2"]):
                out[va[use]] = ret[k][use]
    with np.load(loc(excluded)) as ret:
        ids = ret["ix"]
        held = [ret[k] for k in ["p3", "p9", "p2"]]
        if excluded:
            for out, p in zip(P, held):
                out[ids] = p
    assert all(np.isfinite(p).all() for p in P)
    X = ladder.add_turn_sibling_prob_features(df, P, ft)
    Z = (
        X[ids]
        if excluded
        else ladder.add_turn_sibling_prob_features(read("dev"), held, dense("dev"))
    )
    return P, X, Z, held


def stack_fit(X, y, V):
    sc = StandardScaler().fit(X)
    a = probs(lr(0.2).fit(sc.transform(X), y), sc.transform(V))
    b = probs(lgbm(False).fit(X, y), V)
    return np.stack([a, b, (a + b) / 2], axis=1)


@lru_cache(None)
def predict_stack(excluded):
    _, X, V, _ = level1(excluded)
    y = read("train").clarity_label.to_numpy()
    tr = ~np.isin(folds(), excluded)
    return stack_fit(X[tr], y[tr], V)


def mult(p, y):
    """Identical coordinate search to the branch, using NumPy counts to avoid 546 sklearn calls."""
    yi = np.array([LABELS.index(c) for c in y])

    def score(m):
        h = np.bincount(3 * yi + (p * m).argmax(1), minlength=9).reshape(3, 3)
        return (2 * np.diag(h) / np.maximum(1, h.sum(0) + h.sum(1))).mean()

    best = np.ones(3)
    top = score(best)
    for _ in range(3):
        for c in range(3):
            for v in np.linspace(0.5, 2.0, 61):
                cur = best.copy()
                cur[c] = v
                s = score(cur)
                if s > top + 1e-6:
                    best, top = cur, s
    return best


def stack_oof(excluded=()):
    f = folds()
    z = np.zeros((len(f), 3, 3))
    for j in sorted(set(f) - set(excluded)):
        crossed = tuple(sorted((*excluded, j)))
        ids = np.isin(f, crossed)
        z[f == j] = predict_stack(crossed)[f[ids] == j]
    return z


def rerun(depth=3):
    f = folds()
    y = read("train").clarity_label.to_numpy()
    P, X, _, Vp = level1(())
    out = {}
    for name, V in zip(["train", "dev"], [P, Vp]):
        out[name] = {"L2": V[2], "L3a": V[0], "L3b": ladder.project_9to3(V[1])}
    oof = np.zeros((len(f), 3, 3))
    for j in sorted(set(f)):
        oof[f == j] = stack_fit(X[f != j], y[f != j], X[f == j])
    dev = predict_stack(())
    for name, p in zip(["train", "dev"], [oof, dev]):
        for i, s in enumerate(["LR", "GB", "Blend"]):
            out[name]["orig_" + s] = p[:, i, :]

    def tuned(out_key, p, inner):
        adj = np.empty_like(p)
        for j in sorted(set(f)):
            tr = f != j
            bp = stack_oof((j,))[:, 2, :] if inner else p
            adj[~tr] = p[~tr] * mult(bp[tr], y[tr])
        out["train"][out_key] = adj
        out["dev"][out_key] = dev[:, 2, :] * mult(p, y)

    tuned("orig_Opt", oof[:, 2, :], False)
    if depth >= 2:
        exact = stack_oof()
        for i, s in enumerate(["LR", "GB", "Blend"]):
            out["train"]["nested_" + s] = exact[:, i, :]
            out["dev"]["nested_" + s] = dev[:, i, :]
        if depth >= 3:
            tuned("nested_Opt", exact[:, 2, :], True)
    for k, d in out.items():
        np.savez(CACHE / (k + "_stack.npz"), **d)
        df = read(k)
        for m, p in d.items():
            s = nd.score_predictions(df, np.array(LABELS)[p.argmax(axis=1)])
            print(
                k,
                m,
                round(s["macro_f1"], 5),
                s["turns"]["strict_mixed"]["exact_turns"],
                s["turns"]["strict_same"]["varied_turns"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--depth", type=int, choices=[1, 2, 3], default=3)
    args = p.parse_args()
    prepare(args.depth, args.jobs)
    rerun(args.depth)
