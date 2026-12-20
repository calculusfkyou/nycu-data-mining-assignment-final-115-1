"""P5_cpoe C2 (CPU): Concept Product-of-Experts, pre-registered 12-20 in docs/plans/P5_cpoe.md.

fused = argmax(log p_enc + log p_expert); expert = StandardScaler + LR(C=0.1, balanced), fit on the outer-train rows
of each URL fold. Weight is fixed at 1. These settings (and the avg4-8 protocol) were chosen after seeing SG42/D0 OOF
(D07); they were frozen 12-20, so only SG43 and Dev are confirmatory.
Placebos: X-group expert, fold-shuffled RCN expert, prior-only correction (1 / train class frequency), and an
oracle per-class log-bias tuned directly on OOF (upper bound of any threshold/prior adjustment; Reviewer C3).
Train OOF only; Dev/Eval are not touched here (C5).

python -m src.enc.cpoe --enc SG42=runs/20261218_sgunibuc_urlfold_task1_kfold D0=runs/20261219_enc_d0 [SG43=runs/20261220_sg_s43]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.enc.stack import boot
from src.pcq.regex_feats import feats, fit_vec

C = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
OUT = Path("runs/20261220_cpoe")
LOG = lambda p: np.log(p + 1e-9)


def expert():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def oof_expert(F, y, fold, shuffle=False):
    """Fold-fit expert; returns OOF probs and the per-fold fitted models."""
    P, models = np.zeros((len(y), 3)), {}
    rng = np.random.default_rng(0)
    F = F.copy()
    if shuffle:  # placebo: permute rows within each fold (keeps marginals, breaks the row-feature link)
        for k in np.unique(fold):
            i = np.where(fold == k)[0]
            F[i] = F[rng.permutation(i)]
    for k in np.unique(fold):
        trn, te = fold != k, fold == k
        assert not (trn & te).any()
        m = expert().fit(F[trn], y[trn])
        P[te], models[k] = m.predict_proba(F[te]), m
    return P, models


def load_enc(spec, uids):
    """name=path -> {protocol: OOF clarity probs}. npz runs give sel / E8 / avg4-8; parquet runs give sel only."""
    name, path = spec.split("=")
    p = Path(path)
    if (p / "probs_val.parquet").exists():
        return name, {"sel": pd.read_parquet(p / "probs_val.parquet").set_index("uid").loc[uids, C].values}
    n = len(uids)
    out = {k: np.full((n, 3), np.nan) for k in ("sel", "E8", "avg4-8")}
    for k in range(1, 6):
        z = np.load(p / f"fold{k}.npz")
        E = z["epoch_c"]
        assert E.shape[0] >= 8, f"{path} fold{k} has only {E.shape[0]} epochs"
        i = z["val_idx"]
        out["sel"][i], out["E8"][i], out["avg4-8"][i] = z["val_c"], E[7], E[3:8].mean(0)
    assert not any(np.isnan(v).any() for v in out.values())
    return name, out


def oracle_bias(L, y):
    """Best macro-F1 from adding a per-class log-bias, tuned on the evaluated rows themselves (optimistic on purpose)."""
    g = np.linspace(-2, 2, 41)
    return max(f1_score(y, (L + np.array([0, b1, b2])).argmax(1), average="macro") for b1, b2 in itertools.product(g, g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", nargs="+", required=True)
    ap.add_argument("--concepts", default="runs/20261219_p5_concepts_llama31_8b")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--dev", action="store_true", help="C5: the single pre-registered Dev evaluation (plan section 3.5)")
    a = ap.parse_args()
    if a.dev:
        return dev_eval(a)
    OUT.mkdir(parents=True, exist_ok=True)

    tr = pd.read_parquet("data/processed/train.parquet").reset_index(drop=True)
    y = tr.clarity_label.map({c: i for i, c in enumerate(C)}).values
    fo = pd.read_csv("repo/outputs/handoff/folds_url_5fold.csv").set_index("row_idx").loc[np.arange(len(tr))]
    fold, grp = fo.fold.values, fo.url_group_id.values
    cc = yaml.safe_load(open("configs/p5_concepts.yaml"))["groups"]
    con = pd.read_parquet(f"{a.concepts}/train.parquet")
    assert (con.uid.values == tr.uid.values).all()
    f1 = lambda p: f1_score(y, p, average="macro")
    ci = lambda pa, pb: [round(float(x), 4) for x in boot(y, pa, pb, grp, B=a.B)]

    # regex features: TF-IDF fit on outer-train rows of each fold, so the regex expert needs per-fold features
    regex = {}
    for k in np.unique(fold):
        g1, g2 = feats(tr, fit_vec(tr[fold != k]))
        regex[k] = np.hstack([g1.values, g2.values])

    def oof_regex(extra=None):
        P = np.zeros((len(y), 3))
        for k in np.unique(fold):
            F = regex[k] if extra is None else np.hstack([regex[k], extra])
            P[fold == k] = expert().fit(F[fold != k], y[fold != k]).predict_proba(F[fold == k])
        return P

    rcn_cols = [q for g in "RCN" for q in cc[g]]
    R = con[rcn_cols].values
    experts = {g: oof_expert(con[list(cc[g])].values, y, fold)[0] for g in "RCN"}
    experts["RCN"], rcn_models = oof_expert(R, y, fold)
    experts["X"] = oof_expert(con[list(cc["X"])].values, y, fold)[0]
    experts["RCN_shuf"] = oof_expert(R, y, fold, shuffle=True)[0]
    experts["regex"] = oof_regex()
    experts["regex+RCN"] = oof_regex(R)
    prior = np.zeros((len(y), 3))
    for k in np.unique(fold):
        prior[fold == k] = (1 / np.bincount(y[fold != k], minlength=3)) / (1 / np.bincount(y[fold != k], minlength=3)).sum()
    feats_only = {k: round(f1(v.argmax(1)), 4) for k, v in experts.items()}
    print("features-only F1:", feats_only, flush=True)

    # subgroups for error analysis
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("model/pretrained/deberta-v3-large")
    long_ = np.array([len(x) for x in tok([f"Question: {q}\nAnswer: {s}" for q, s in zip(tr.question, tr.interview_answer)]).input_ids]) > 512
    turn = tr.url + "||" + tr.interview_question + "||" + tr.interview_answer
    multi = turn.map(turn.value_counts()).values > 1
    subgroups = {"short": ~long_, "long": long_, "single-q": ~multi, "multi-q": multi}

    res = dict(settings="LR(C=0.1, balanced), weight 1, pre-registered 12-20", features_only=feats_only, main=[], ablation=[],
               importance=[], errors=[])
    for spec in a.enc:
        name, prot = load_enc(spec, tr.uid.values)
        for pname, pe in prot.items():
            base = pe.argmax(1)
            fused = {k: (LOG(pe) + LOG(v)).argmax(1) for k, v in experts.items()}
            fp = (LOG(pe) + LOG(prior)).argmax(1)
            row = dict(enc=name, protocol=pname, base=round(f1(base), 4), cpoe=round(f1(fused["RCN"]), 4),
                       d_RCN=round(f1(fused["RCN"]) - f1(base), 4), ci_RCN=ci(fused["RCN"], base),
                       d_X=round(f1(fused["X"]) - f1(base), 4), d_shuf=round(f1(fused["RCN_shuf"]) - f1(base), 4),
                       d_prior=round(f1(fp) - f1(base), 4), d_oracle_bias=round(oracle_bias(LOG(pe), y) - f1(base), 4),
                       RCN_minus_X=ci(fused["RCN"], fused["X"]), RCN_minus_prior=ci(fused["RCN"], fp),
                       flip_rate=round(float((fused["RCN"] != base).mean()), 4))
            res["main"].append(row)
            print(json.dumps(row), flush=True)
            if pname != ("avg4-8" if "avg4-8" in prot else "sel"):
                continue
            # ablation (primary protocol): which expert set
            for k in ["regex", "R", "C", "N", "RCN", "regex+RCN"]:
                res["ablation"].append(dict(enc=name, protocol=pname, expert=k, feats_only=feats_only[k],
                                            d=round(f1(fused[k]) - f1(base), 4), ci=ci(fused[k], base)))
            # group importance inside the final model: set a group's raw features to the fold-train mean (zero after scaling)
            for g in "RCN":
                Pz = np.zeros((len(y), 3))
                for k, m in rcn_models.items():
                    Xz = R[fold == k].copy()
                    j = [rcn_cols.index(c) for c in cc[g]]
                    Xz[:, j] = m[0].mean_[j]
                    Pz[fold == k] = m.predict_proba(Xz)
                pz = (LOG(pe) + LOG(Pz)).argmax(1)
                res["importance"].append(dict(enc=name, protocol=pname, group=g, f1_drop=round(f1(fused["RCN"]) - f1(pz), 4),
                                              flip_rate=round(float((pz != fused["RCN"]).mean()), 4)))
            for sname, msk in subgroups.items():
                fs = lambda p: f1_score(y[msk], p[msk], average="macro")
                res["errors"].append(dict(enc=name, protocol=pname, subgroup=sname, n=int(msk.sum()),
                                          base=round(fs(base), 4), cpoe=round(fs(fused["RCN"]), 4)))
            cm = pd.crosstab(pd.Series(np.array(C)[y], name="gold"), pd.Series(np.array(C)[fused["RCN"]], name="cpoe"))
            res.setdefault("confusion", {})[f"{name}/{pname}"] = cm.to_dict(orient="index")  # {gold: {pred: n}}

    json.dump(res, open(OUT / "cpoe.json", "w"), indent=1, default=str)
    print(f"wrote {OUT / 'cpoe.json'}")


def dev_enc(spec, n):
    """name=path -> {protocol: Dev clarity probs, mean over the 5 fold models}."""
    name, path = spec.split("=")
    p = Path(path)
    if (p / "probs_val.parquet").exists():  # assembled kfold dir: probs_test is already the fold mean
        d = pd.read_parquet(p / "probs_test.parquet")
        assert len(d) == n
        return name, {"sel": d[C].values}
    zs = [np.load(p / f"fold{k}.npz") for k in range(1, 6)]
    out = {"sel": np.mean([z["dev_c"] for z in zs], 0)}
    if all("epoch_dev_c" in z.files for z in zs):
        out["avg4-8"] = np.mean([z["epoch_dev_c"][3:8].mean(0) for z in zs], 0)
    assert all(v.shape == (n, 3) for v in out.values())
    return name, out


def dev_eval(a):
    tr = pd.read_parquet("data/processed/train.parquet").reset_index(drop=True)
    dv = pd.read_parquet("data/processed/test.parquet").reset_index(drop=True)
    assert (dv.interview_answer.values == pd.read_parquet("data/raw/test.parquet").interview_answer.values).all()  # npz dev order
    y_tr = tr.clarity_label.map({c: i for i, c in enumerate(C)}).values
    y = dv.clarity_label.map({c: i for i, c in enumerate(C)}).values
    assert not np.isnan(y).any()
    grp = dv.url.factorize()[0]
    cc = yaml.safe_load(open("configs/p5_concepts.yaml"))["groups"]
    ctr, cdv = pd.read_parquet(f"{a.concepts}/train.parquet"), pd.read_parquet(f"{a.concepts}/dev.parquet")
    assert (ctr.uid.values == tr.uid.values).all() and len(cdv) == len(dv)
    experts = {}
    for k, cols in {"RCN": [q for g in "RCN" for q in cc[g]], "X": list(cc["X"])}.items():
        experts[k] = expert().fit(ctr[cols].values, y_tr).predict_proba(cdv[cols].values)
    prior = (1 / np.bincount(y_tr, minlength=3)) / (1 / np.bincount(y_tr, minlength=3)).sum()
    f1 = lambda p: f1_score(y, p, average="macro")
    ci = lambda pa, pb: [round(float(x), 4) for x in boot(y, pa, pb, grp, B=a.B)]
    rows = []
    for spec in a.enc:
        name, prot = dev_enc(spec, len(dv))
        for pname, pe in prot.items():
            base = pe.argmax(1)
            fr, fx = (LOG(pe) + LOG(experts["RCN"])).argmax(1), (LOG(pe) + LOG(experts["X"])).argmax(1)
            fp = (LOG(pe) + LOG(prior)).argmax(1)
            row = dict(enc=name, protocol=pname, primary=(name == "SG43" and pname == "avg4-8"), base=round(f1(base), 4),
                       cpoe=round(f1(fr), 4), d_RCN=round(f1(fr) - f1(base), 4), ci_RCN=ci(fr, base),
                       d_X=round(f1(fx) - f1(base), 4), d_prior=round(f1(fp) - f1(base), 4), RCN_minus_X=ci(fr, fx),
                       flip_rate=round(float((fr != base).mean()), 4),
                       per_class_base=[round(x, 4) for x in f1_score(y, base, average=None)],
                       per_class_cpoe=[round(x, 4) for x in f1_score(y, fr, average=None)])
            rows.append(row)
            print(json.dumps(row), flush=True)
    json.dump(dict(note="C5 single pre-registered Dev evaluation (plan 3.5)", n=len(dv), n_url=int(grp.max() + 1), rows=rows),
              open(OUT / "cpoe_dev.json", "w"), indent=1)
    print(f"wrote {OUT / 'cpoe_dev.json'}")


if __name__ == "__main__":
    main()
