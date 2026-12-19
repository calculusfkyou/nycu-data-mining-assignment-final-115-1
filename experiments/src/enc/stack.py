"""D05 S2 (CPU): Set A/B/C on top of D0's OOF outputs, nested URL CV, plus grouped permutation importance.

Set A = D0 log-probs (clarity 3 + evasion 9); Set B = A + top-k features (ANOVA-F, chosen inside the fold);
Set C = A + all features (G1 19 + G2 23 regex, TF-IDF fit on the outer-train rows; Llama concepts R/C/N 16).
Gate for D1 (pre-registered): C - A >= +0.01 and bootstrap 95% CI lower bound > 0.

python -m src.enc.stack --d0 runs/20261219_enc_d0 --concepts runs/20261219_p5_concepts_llama31_8b
"""
import argparse
import json

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.pcq.regex_feats import feats, fit_vec

C = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
GRID = [dict(C=c, class_weight=w) for c in (0.01, 0.1, 1.0) for w in (None, "balanced")]
KS = (5, 10, 20)


def model(p, k=None, n_base=12):
    steps = [StandardScaler()]
    if k is not None:  # keep the D0 columns, select k of the feature columns
        from sklearn.compose import ColumnTransformer
        steps = [ColumnTransformer([("base", "passthrough", list(range(n_base))),
                                    ("sel", SelectKBest(f_classif, k=k), slice(n_base, None))]), StandardScaler()]
    return make_pipeline(*steps, LogisticRegression(max_iter=5000, **p))


def inner_pick(X, y, g, cands):
    best, bs = None, -1
    for c in cands:
        p = np.empty(len(y), dtype=object)
        for a, b in GroupKFold(4).split(X, y, g):
            p[b] = model(**c).fit(X[a], y[a]).predict(X[b])
        s = f1_score(y, p, average="macro")
        if s > bs:
            best, bs = c, s
    return best


def boot(y, pa, pb, g, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    out = []
    for _ in range(B):
        i = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        out.append(f1_score(y[i], pa[i], average="macro") - f1_score(y[i], pb[i], average="macro"))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d0", required=True)
    ap.add_argument("--concepts", required=True)
    ap.add_argument("--n_perm", type=int, default=20)
    a = ap.parse_args()
    tr = pd.read_parquet("data/processed/train.parquet").reset_index(drop=True)
    y = tr.clarity_label.values
    fo = pd.read_csv("repo/outputs/handoff/folds_url_5fold.csv").set_index("row_idx").loc[np.arange(len(tr))]
    fold, g = fo.fold.values, fo.url_group_id.values

    base = np.zeros((len(tr), 12))
    for k in range(1, 6):
        z = np.load(f"{a.d0}/fold{k}.npz")
        base[z["val_idx"]] = np.log(np.hstack([z["val_c"], z["val_e"]]) + 1e-9)
    assert (base != 0).any(1).all()
    cc = yaml.safe_load(open("configs/p5_concepts.yaml"))["groups"]
    ccols = [q for grp in "RCN" for q in cc[grp]]
    con = pd.read_parquet(f"{a.concepts}/train.parquet")
    assert (con.uid.values == tr.uid.values).all()

    preds = {s: np.empty(len(tr), dtype=object) for s in "ABC"}
    perm_rows, picks = [], []
    for k in sorted(np.unique(fold)):
        te, trn = fold == k, fold != k
        g1, g2 = feats(tr, fit_vec(tr[trn]))  # TF-IDF fit on outer-train rows only
        names = list(g1.columns) + list(g2.columns) + ccols
        groups = {"G1_regex": list(g1.columns), "G2_regex": list(g2.columns),
                  **{f"LLM_{grp}": list(cc[grp]) for grp in "RCN"}}
        F = np.hstack([g1.values, g2.values, con[ccols].values])
        XA, XC = base, np.hstack([base, F])
        pA = inner_pick(XA[trn], y[trn], g[trn], [dict(p=c) for c in GRID])
        pC = inner_pick(XC[trn], y[trn], g[trn], [dict(p=c) for c in GRID])
        pB = inner_pick(XC[trn], y[trn], g[trn], [dict(p=c, k=kk) for c in GRID for kk in KS])
        mA, mB, mC = model(**pA).fit(XA[trn], y[trn]), model(**pB).fit(XC[trn], y[trn]), model(**pC).fit(XC[trn], y[trn])
        preds["A"][te], preds["B"][te], preds["C"][te] = mA.predict(XA[te]), mB.predict(XC[te]), mC.predict(XC[te])
        picks.append(dict(fold=int(k), A=str(pA), B=str(pB), C=str(pC)))
        rng = np.random.default_rng(int(k))
        for gname, cols in groups.items():
            j = [12 + names.index(c) for c in cols]
            for r in range(a.n_perm):
                Xp = XC[te].copy()
                Xp[:, j] = Xp[rng.permutation(te.sum())][:, j]
                perm_rows.append(dict(fold=int(k), group=gname, rep=r, idx=np.where(te)[0], pred=mC.predict(Xp)))
        print(f"fold {k} done", flush=True)

    f = lambda p: f1_score(y, p, average="macro")
    res = {s: round(f(preds[s]), 4) for s in "ABC"}
    res["D0_argmax"] = round(f(np.array(C)[base[:, :3].argmax(1)]), 4)
    for s in "BC":
        lo, hi = boot(y, preds[s], preds["A"], g)
        res[f"{s}-A"] = [round(f(preds[s]) - f(preds["A"]), 4), round(lo, 4), round(hi, 4)]
    d, lo = res["C-A"][0], res["C-A"][1]
    res["gate_run_D1"] = bool(d >= 0.01 and lo > 0)
    # grouped permutation importance on Set C (pooled OOF F1 drop, flip rate), mean over repeats
    imp = []
    for gname in groups:
        drops, flips = [], []
        for r in range(a.n_perm):
            p = preds["C"].copy()
            for row in perm_rows:
                if row["group"] == gname and row["rep"] == r:
                    p[row["idx"]] = row["pred"]
            drops.append(f(preds["C"]) - f(p))
            flips.append((p != preds["C"]).mean())
        imp.append(dict(group=gname, f1_drop=round(np.mean(drops), 4), f1_drop_sd=round(np.std(drops), 4),
                        flip_rate=round(np.mean(flips), 4)))
    out = dict(scores=res, importance=imp, picks=picks)
    json.dump(out, open(f"{a.d0}/s2_stack.json", "w"), indent=1, default=str)
    pd.DataFrame({s: preds[s] for s in "ABC"}).assign(uid=tr.uid).to_parquet(f"{a.d0}/s2_oof_preds.parquet")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
