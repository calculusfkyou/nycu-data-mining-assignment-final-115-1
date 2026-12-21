"""P6 supplementary experiments (docs/plans/P6_report.md). CPU only.

python -m src.p6.run eda         # X5  train-only EDA: MI/Spearman ranking, redundancy (corr, VIF), H1/H2 AUC
python -m src.p6.run main        # X1 X7 X2 X3 X0/X8: baselines, tuning grid, Set A/B/C, importance, main table (OOF + Dev)
python -m src.p6.run eval        # X6  the single Eval evaluation (refuses to run twice)
python -m src.p6.run errors      # X4  largest-error cases on Eval (primary test) and Dev
python -m src.p6.run metrics     # X11 extra metrics (P/R, confusion, turn diagnostics, ranking, calibration, kappa vs each annotator)

Final model ("Ours") = CPoE(SG43, epoch 4-8 mean): argmax(log p_SG43 + log p_expert), expert = StandardScaler +
LR(C=0.1, balanced) on the 16 R/C/N concepts. Settings frozen 12-20 (P5_cpoe); chosen after seeing SG42/D0 OOF.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

from src.enc.cpoe import C, LOG
from src.enc.stack import boot
from src.pcq.regex_feats import feats, fit_vec

OUT = Path("runs/20261220_p6")
HUMAN_KAPPA = 0.6362  # Fleiss kappa of Dev's 3 annotators on clarity (repo/outputs/deep_eda/hf_and_format_audit.json)
CONCEPTS = "runs/20261219_p5_concepts_llama31_8b"
K_SETB = 10
B = 1000


def expert(C_=0.1, cw="balanced"):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_, class_weight=cw, max_iter=5000))


# ---------------------------------------------------------------- data
class D:
    """All splits, labels, groups, concept/regex features and encoder probabilities."""

    def __init__(self):
        enc = lambda s: s.map({c: i for i, c in enumerate(C)}).values
        self.tr = pd.read_parquet("data/processed/train.parquet").reset_index(drop=True)
        self.dv = pd.read_parquet("data/processed/test.parquet").reset_index(drop=True)
        self.ev = pd.read_parquet("data/processed/eval.parquet").reset_index(drop=True)
        self.y, self.y_dv, self.y_ev = enc(self.tr.clarity_label), enc(self.dv.clarity_label), enc(self.ev.clarity_label)
        fo = pd.read_csv("repo/outputs/handoff/folds_url_5fold.csv").set_index("row_idx").loc[np.arange(len(self.tr))]
        self.fold, self.grp = fo.fold.values, fo.url_group_id.values
        self.g_dv, self.g_ev = self.dv.url.factorize()[0], self.ev.url.factorize()[0]
        cc = yaml.safe_load(open("configs/p5_concepts.yaml"))["groups"]
        self.groups = {g: list(cc[g]) for g in "RCN"}
        self.rcn = [q for g in "RCN" for q in cc[g]]
        self.xcols = list(cc["X"])
        self.con = {s: pd.read_parquet(f"{CONCEPTS}/{f}.parquet") for s, f in [("tr", "train"), ("dv", "dev"), ("ev", "eval")]}
        assert (self.con["tr"].uid.values == self.tr.uid.values).all()
        assert (self.con["dv"].uid.values == self.dv.uid.values).all() and (self.con["ev"].uid.values == self.ev.uid.values).all()
        self._regex = None

    def regex(self):
        """Per-fold regex features (TF-IDF fit on that fold's training rows) + full-train fit for Dev/Eval."""
        if self._regex is None:
            r = {}
            for k in np.unique(self.fold):
                g1, g2 = feats(self.tr, fit_vec(self.tr[self.fold != k]))
                r[k] = pd.concat([g1, g2], axis=1)
            vec = fit_vec(self.tr)
            for s, df in [("full", self.tr), ("dv", self.dv), ("ev", self.ev)]:
                g1, g2 = feats(df, vec)
                r[s] = pd.concat([g1, g2], axis=1)
            self._regex = r
        return self._regex

    def X(self, split, cols, fold=None):
        """Feature matrix for a column list mixing regex and concept names. split in tr/dv/ev."""
        rx = self.regex() if any(c not in self.con["tr"].columns for c in cols) else None
        parts = []
        for c in cols:
            if c in self.con["tr"].columns:
                parts.append(self.con[split][c].values)
            else:
                src = {"tr": fold if fold is not None else "full", "dv": "dv", "ev": "ev"}[split]
                parts.append(rx[src][c].values)
        return np.column_stack(parts)


def enc_probs():
    """{name: {split: probs}} for the encoders; the final model's encoder is SG43/avg4-8."""
    tr = pd.read_parquet("data/processed/train.parquet")
    n = len(tr)
    out = {}
    for name, run in [("SG43", "runs/20261220_sg_s43"), ("D0", "runs/20261219_enc_d0")]:
        zs = [np.load(f"{run}/fold{k}.npz") for k in range(1, 6)]
        sel, avg = np.zeros((n, 3)), np.zeros((n, 3))
        for z in zs:
            sel[z["val_idx"]], avg[z["val_idx"]] = z["val_c"], z["epoch_c"][3:8].mean(0)
        out[f"{name}/sel"] = {"tr": sel, "dv": np.mean([z["dev_c"] for z in zs], 0), "ev": np.mean([z["eval_c"] for z in zs], 0)}
        out[f"{name}/avg4-8"] = {"tr": avg}
        if "epoch_dev_c" in zs[0].files:
            out[f"{name}/avg4-8"]["dv"] = np.mean([z["epoch_dev_c"][3:8].mean(0) for z in zs], 0)
            out[f"{name}/avg4-8"]["ev"] = np.mean([z["epoch_eval_c"][3:8].mean(0) for z in zs], 0)
    p = Path("runs/20261218_sgunibuc_urlfold_task1_kfold")
    out["SG42/sel"] = {"tr": pd.read_parquet(p / "probs_val.parquet").set_index("uid").loc[tr.uid, C].values,
                       "dv": pd.read_parquet(p / "probs_test.parquet")[C].values, "ev": pd.read_parquet(p / "probs_eval.parquet")[C].values}
    return out


# ---------------------------------------------------------------- metrics
def metrics(y, p, g, fold=None):
    r = dict(f1=round(f1_score(y, p, average="macro"), 4), kappa_ratio=round(cohen_kappa_score(y, p) / HUMAN_KAPPA, 4),
             f1_per_class=[round(x, 4) for x in f1_score(y, p, average=None, labels=[0, 1, 2])])
    if fold is not None:
        fs = [f1_score(y[fold == k], p[fold == k], average="macro") for k in np.unique(fold)]
        r.update(fold_mean=round(float(np.mean(fs)), 4), fold_std=round(float(np.std(fs, ddof=1)), 4))
    return r


def ci(y, pa, pb, g):
    return [round(float(x), 4) for x in boot(y, pa, pb, g, B=B)]


def oof(D_, fit_predict):
    """fit_predict(train_mask, test_mask) -> probs; returns OOF probs. Asserts the fit never sees the test fold."""
    P = np.zeros((len(D_.y), 3))
    for k in np.unique(D_.fold):
        trn, te = D_.fold != k, D_.fold == k
        assert not (trn & te).any()
        P[te] = fit_predict(trn, te, k)
    return P


def expert_oof(D_, cols, C_=0.1, cw="balanced"):
    def fp(trn, te, k):
        X = D_.X("tr", cols, fold=k)
        return expert(C_, cw).fit(X[trn], D_.y[trn]).predict_proba(X[te])
    return oof(D_, fp)


def expert_full(D_, cols, split, C_=0.1, cw="balanced"):
    return expert(C_, cw).fit(D_.X("tr", cols), D_.y).predict_proba(D_.X(split, cols))


def fuse(pe, px, w=1.0):
    return (LOG(pe) + w * LOG(px)).argmax(1)


BASE_GRID = [(c, w) for c in (0.01, 0.1, 1.0, 10.0) for w in (None, "balanced")]  # same C x class_weight grid as the expert (X7)


def lr_base(c, w):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight=w, max_iter=5000))


def tfidf_lr(c, w):
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)),
                         LogisticRegression(C=c, class_weight=w, max_iter=5000))


lenf = lambda df: np.log1p(df.interview_answer.str.split().str.len().values)[:, None]
txt = lambda df: (df.question + " [SEP] " + df.interview_answer).values


def topk_mi(X, y, k, seed=0):
    return np.argsort(-mutual_info_classif(X, y, random_state=seed))[:k]


# ---------------------------------------------------------------- X5 EDA
def run_eda():
    D_ = D()
    out = OUT / "eda"
    out.mkdir(parents=True, exist_ok=True)
    rx = D_.regex()["full"]  # TF-IDF fit on all train rows: descriptive, train only
    F = pd.concat([rx.reset_index(drop=True), D_.con["tr"][D_.rcn + D_.xcols].reset_index(drop=True)], axis=1)
    group = {c: "regex" for c in rx.columns} | {c: f"LLM_{g}" for g in "RCN" for c in D_.groups[g]} | {c: "X(placebo)" for c in D_.xcols}
    y = D_.y
    mi = mutual_info_classif(F.values, y, random_state=0)
    rows = []
    for j, c in enumerate(F.columns):
        x = F[c].values
        rows.append(dict(feature=c, group=group[c], mi=round(mi[j], 4),
                         spearman_CR=round(spearmanr(x, y == 0)[0], 4), spearman_CNR=round(spearmanr(x, y == 2)[0], 4),
                         auc_CR_vs_rest=round(roc_auc_score(y == 0, x), 4), auc_CNR_vs_rest=round(roc_auc_score(y == 2, x), 4),
                         **{f"mean_{c_[:3]}": round(float(x[y == i].mean()), 3) for i, c_ in enumerate(C)}))
    rank = pd.DataFrame(rows).sort_values("mi", ascending=False)
    rank.to_csv(out / "feature_ranking.csv", index=False)
    # redundancy among the 16 concepts: correlation + VIF
    R = D_.con["tr"][D_.rcn]
    R.corr().round(3).to_csv(out / "concept_corr.csv")
    Z = StandardScaler().fit_transform(R.values)
    vif = {c: round(1 / max(1 - LinearRegression().fit(np.delete(Z, j, 1), Z[:, j]).score(np.delete(Z, j, 1), Z[:, j]), 1e-9), 2)
           for j, c in enumerate(D_.rcn)}
    ev = np.linalg.eigvalsh(np.corrcoef(Z.T))
    regex_hi = [(a, b, round(v, 3)) for a in rx.columns for b in rx.columns if a < b
                for v in [np.corrcoef(rx[a], rx[b])[0, 1]] if abs(v) > 0.7]
    # H1 / H2 with cluster-bootstrap CI over URL groups
    rng = np.random.default_rng(0)
    ug = np.unique(D_.grp)
    idx = {u: np.where(D_.grp == u)[0] for u in ug}
    bs = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(B)]

    def auc_ci(t, x, mask=None):
        m = np.ones(len(t), bool) if mask is None else mask
        a = roc_auc_score(t[m], x[m])
        vals = []
        for b in bs:
            bm = b[m[b]]
            if len(np.unique(t[bm])) == 2:
                vals.append(roc_auc_score(t[bm], x[bm]))
        return [round(a, 4), *[round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])]]

    crs = y != 2  # H2 restricted to Clear Reply vs Ambivalent
    hyp = dict(
        H1={c: auc_ci(y == 2, F[c].values) for c in D_.groups["N"]},
        H1_regex={c: auc_ci(y == 2, F[c].values) for c in ["refuse", "ignor", "refuse_head", "ignor_head"]},
        H2={c: auc_ci(y == 0, F[c].values, crs) for c in D_.groups["R"]},
        H2_regex={c: auc_ci(y == 0, F[c].values, crs) for c in ["al_max", "al_mean", "al_head"]},
    )
    # figure data: class-wise distribution of the top concept of each hypothesis
    pd.DataFrame({"clarity": np.array(C)[y], "N1": F["N1"], "R1": F["R1"], "R2": F["R2"]}).to_csv(out / "fig_box_data.csv", index=False)
    res = dict(note="train only (3448 rows); TF-IDF fit on all train rows for this descriptive table",
               top15_by_mi=rank.head(15).to_dict("records"),
               mi_by_group=rank.groupby("group").mi.agg(["mean", "max"]).round(4).to_dict("index"),
               concept_vif=vif, concept_eig_participation_ratio=round(float(ev.sum() ** 2 / (ev ** 2).sum()), 2),
               regex_pairs_abs_corr_gt_0p7=regex_hi, hypotheses=hyp)
    json.dump(res, open(out / "eda.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["mi_by_group", "concept_vif", "concept_eig_participation_ratio", "hypotheses"]}, indent=1))


# ---------------------------------------------------------------- X1 X7 X2 X3 X0/X8
def run_main():
    D_, E = D(), enc_probs()
    out = OUT / "main"
    out.mkdir(parents=True, exist_ok=True)
    y, fold, grp = D_.y, D_.fold, D_.grp
    res = {}

    # ---- X1 baselines + strong encoders + ours (OOF and Dev)
    sysd = {}
    sysd["trivial: majority (Ambivalent)"] = dict(tr=np.full(len(y), 1), dv=np.full(len(D_.y_dv), 1))
    base_tuning = {}
    for name, mk, feat in [("simple: answer length + LR", lr_base, lenf), ("simple+: TF-IDF + LR", tfidf_lr, txt)]:
        Xtr = feat(D_.tr)
        grid_p = {cw: oof(D_, lambda trn, te, k, cw=cw: mk(*cw).fit(Xtr[trn], y[trn]).predict_proba(Xtr[te])).argmax(1) for cw in BASE_GRID}
        scores = {cw: f1_score(y, v, average="macro") for cw, v in grid_p.items()}
        best = max(scores, key=scores.get)
        base_tuning[name] = dict(selected=dict(C=best[0], class_weight=str(best[1])), grid={f"C={c},cw={w}": round(v, 4) for (c, w), v in scores.items()})
        sysd[name] = dict(tr=grid_p[best], dv=mk(*best).fit(Xtr, y).predict(feat(D_.dv)))
    feat_rcn = expert_oof(D_, D_.rcn)
    sysd["features only: LLM concepts (Set C) + LR"] = dict(tr=feat_rcn.argmax(1), dv=expert_full(D_, D_.rcn, "dv").argmax(1))
    px_dv = expert_full(D_, D_.rcn, "dv")
    for e in ["SG42/sel", "SG43/sel", "SG43/avg4-8", "D0/sel", "D0/avg4-8"]:
        sysd[f"strong: {e}"] = dict(tr=E[e]["tr"].argmax(1), dv=E[e]["dv"].argmax(1) if "dv" in E[e] else None)
        sysd[f"ours: CPoE({e})"] = dict(tr=fuse(E[e]["tr"], feat_rcn), dv=fuse(E[e]["dv"], px_dv) if "dv" in E[e] else None)
    main = []
    for name, v in sysd.items():
        r = dict(system=name, oof=metrics(y, v["tr"], grp, fold))
        if v["dv"] is not None:
            r["dev"] = metrics(D_.y_dv, v["dv"], D_.g_dv)
        main.append(r)
    ours, strong = sysd["ours: CPoE(SG43/avg4-8)"], sysd["strong: SG43/avg4-8"]
    sig = dict(test="URL-cluster paired bootstrap, 1000 resamples, 95% percentile CI of the macro-F1 difference",
               ours_vs_SG43avg_oof=ci(y, ours["tr"], strong["tr"], grp), ours_vs_SG43avg_dev=ci(D_.y_dv, ours["dv"], strong["dv"], D_.g_dv),
               ours_vs_SG42sel_oof=ci(y, ours["tr"], sysd["strong: SG42/sel"]["tr"], grp),
               ours_vs_SG42sel_dev=ci(D_.y_dv, ours["dv"], sysd["strong: SG42/sel"]["dv"], D_.g_dv),
               ours_vs_D0sel_oof=ci(y, ours["tr"], sysd["strong: D0/sel"]["tr"], grp))
    res["X1_X8_main"] = dict(rows=main, significance=sig, threshold="kappa_ratio >= 1 (Cohen kappa vs gold / human Fleiss kappa 0.6362)",
                             baseline_tuning=base_tuning)
    print("main done", flush=True)

    # ---- X7 tuning grid of the expert (CPoE on SG43/avg4-8 and SG42/sel), OOF only
    grid = []
    for C_ in [0.01, 0.1, 1.0, 10.0]:
        for cw in [None, "balanced"]:
            px = expert_oof(D_, D_.rcn, C_, cw)
            for w in [0.5, 1.0, 2.0]:
                row = dict(C=C_, class_weight=str(cw), weight=w, feats_only_f1=round(f1_score(y, px.argmax(1), average="macro"), 4))
                for e in ["SG43/avg4-8", "SG42/sel"]:
                    row[e] = round(f1_score(y, fuse(E[e]["tr"], px, w), average="macro"), 4)
                grid.append(row)
    g = pd.DataFrame(grid)
    g.to_csv(out / "tuning_grid.csv", index=False)
    sel = g[(g.C == 0.1) & (g.class_weight == "balanced") & (g.weight == 1.0)].iloc[0]
    res["X7_tuning"] = dict(selected=dict(C=0.1, class_weight="balanced", weight=1.0),
                            note="selected after seeing SG42/D0 OOF (P5 D07); frozen 12-20 before SG43 was trained",
                            rank_of_selected={e: int((g[e] > sel[e]).sum() + 1) for e in ["SG43/avg4-8", "SG42/sel"]},
                            n_configs=len(g), best={e: g.loc[g[e].idxmax()].to_dict() for e in ["SG43/avg4-8", "SG42/sel"]},
                            median={e: round(float(g[e].median()), 4) for e in ["SG43/avg4-8", "SG42/sel"]})
    print("tuning done", flush=True)

    # ---- X2 Set A / B / C (same expert, split, tuning; only the feature set changes)
    A = list(D_.regex()["full"].columns)
    sets = {"A: regex surface (42)": A, "C: LLM concepts RCN (16)": D_.rcn, "A+C (58)": A + D_.rcn,
            "C minus R": D_.groups["C"] + D_.groups["N"], "C minus C": D_.groups["R"] + D_.groups["N"],
            "C minus N": D_.groups["R"] + D_.groups["C"], "X placebo (8)": D_.xcols}
    P = {k: expert_oof(D_, v) for k, v in sets.items()}

    picks = []

    def fp_b(trn, te, k):  # Set B: top-k by mutual information from A+C, chosen inside the training fold
        X = D_.X("tr", A + D_.rcn, fold=k)
        j = topk_mi(X[trn], y[trn], K_SETB)
        picks.append([(A + D_.rcn)[i] for i in j])
        return expert().fit(X[trn][:, j], y[trn]).predict_proba(X[te][:, j])
    P[f"B: top-{K_SETB} by MI from A+C (in-fold)"] = oof(D_, fp_b)
    Xf = D_.X("tr", A + D_.rcn)
    jb = topk_mi(Xf, y, K_SETB)
    cols_b = [(A + D_.rcn)[i] for i in jb]
    long_ = np.array([len(t) for t in __import__("transformers").AutoTokenizer.from_pretrained("model/pretrained/deberta-v3-large")(
        [f"Question: {q}\nAnswer: {a}" for q, a in zip(D_.tr.question, D_.tr.interview_answer)]).input_ids]) > 512
    turn = D_.tr.url + "||" + D_.tr.interview_question + "||" + D_.tr.interview_answer
    multi = turn.map(turn.value_counts()).values > 1
    slices = {"long (>512 tok)": long_, "short": ~long_, "multi-q turn": multi, "single-q turn": ~multi}
    base = E["SG43/avg4-8"]
    setrows = []
    for k, pk in P.items():
        cols = sets.get(k, cols_b)
        dv_feat = expert_full(D_, cols, "dv")
        fused_tr, fused_dv = fuse(base["tr"], pk), fuse(base["dv"], dv_feat)
        r = dict(set=k, n_feat=len(cols), feats_only=dict(oof=metrics(y, pk.argmax(1), grp, fold), dev=round(f1_score(D_.y_dv, dv_feat.argmax(1), average="macro"), 4)),
                 cpoe_SG43avg=dict(oof=metrics(y, fused_tr, grp, fold), dev=round(f1_score(D_.y_dv, fused_dv, average="macro"), 4),
                                   d_vs_encoder_oof=round(f1_score(y, fused_tr, average="macro") - f1_score(y, base["tr"].argmax(1), average="macro"), 4),
                                   ci_vs_encoder_oof=ci(y, fused_tr, base["tr"].argmax(1), grp)),
                 slices_cpoe_oof={s: round(f1_score(y[m], fused_tr[m], average="macro"), 4) for s, m in slices.items()})
        setrows.append(r)
    Pa, Pc = P["A: regex surface (42)"], P["C: LLM concepts RCN (16)"]
    Pb = P[f"B: top-{K_SETB} by MI from A+C (in-fold)"]
    res["X2_sets"] = dict(
        encoder="SG43/avg4-8", rows=setrows, setB_picks_per_fold=picks, setB_picks_full_train=cols_b,
        C_vs_A_feats_only=ci(y, Pc.argmax(1), Pa.argmax(1), grp), C_vs_B_feats_only=ci(y, Pc.argmax(1), Pb.argmax(1), grp),
        C_vs_A_cpoe=ci(y, fuse(base["tr"], Pc), fuse(base["tr"], Pa), grp), C_vs_B_cpoe=ci(y, fuse(base["tr"], Pc), fuse(base["tr"], Pb), grp),
        slices_encoder_oof={s: round(f1_score(y[m], base["tr"].argmax(1)[m], average="macro"), 4) for s, m in slices.items()},
        slice_sizes={s: int(m.sum()) for s, m in slices.items()},
        cost=dict(llama_gpu_sec=dict(train=2176, dev=202, eval=143), sec_per_row=round((2176 + 202 + 143) / (3448 + 308 + 237), 3),
                  note="Llama-3.1-8B, 1 A6000, bf16, 49 concepts incl. X/T; the 16 RCN concepts are a subset of the same pass"))
    print("sets done", flush=True)

    # ---- X3 per-concept permutation importance in the final model + LR coefficients with bootstrap CI
    models = {}
    for k in np.unique(fold):
        models[k] = expert().fit(D_.X("tr", D_.rcn)[fold != k], y[fold != k])
    Xr = D_.X("tr", D_.rcn)
    full_pred = fuse(base["tr"], feat_rcn)
    rng = np.random.default_rng(0)
    ug = np.unique(grp)
    gi = {u: np.where(grp == u)[0] for u in ug}
    bidx = [np.concatenate([gi[u] for u in rng.choice(ug, len(ug))]) for _ in range(B)]
    f1 = lambda a, b, i: f1_score(a[i], b[i], average="macro")

    def perm_preds(cols_idx, reps=20):
        out_ = []
        for r in range(reps):
            Pp = np.zeros((len(y), 3))
            rr = np.random.default_rng(1000 + r)
            for k, m in models.items():
                te = np.where(fold == k)[0]
                Xp = Xr[te].copy()
                Xp[:, cols_idx] = Xp[rr.permutation(len(te))][:, cols_idx]
                Pp[te] = m.predict_proba(Xp)
            out_.append(fuse(base["tr"], Pp))
        return out_

    imp = []
    units = [(c, [D_.rcn.index(c)]) for c in D_.rcn] + [(f"group {g}", [D_.rcn.index(c) for c in D_.groups[g]]) for g in "RCN"]
    for name, j in units:
        pp = perm_preds(j)
        drop = np.mean([f1_score(y, full_pred, average="macro") - f1_score(y, q, average="macro") for q in pp])
        bd = [np.mean([f1(y, full_pred, i) - f1(y, q, i) for q in pp]) for i in bidx]
        imp.append(dict(feature=name, f1_drop=round(float(drop), 4), ci=[round(float(x), 4) for x in np.percentile(bd, [2.5, 97.5])],
                        flip_rows=round(float(np.mean([(q != full_pred).sum() for q in pp])), 1)))
    pd.DataFrame(imp).to_csv(out / "importance_forest.csv", index=False)
    full_m = expert().fit(Xr, y)
    coef = full_m[-1].coef_
    cb = []
    for i in bidx:
        cb.append(expert().fit(Xr[i], y[i])[-1].coef_)
    cb = np.array(cb)
    coefs = [dict(feature=c, **{f"coef_{C[k][:3]}": round(float(coef[k, j]), 3) for k in range(3)},
                  **{f"ci_{C[k][:3]}": [round(float(x), 3) for x in np.percentile(cb[:, k, j], [2.5, 97.5])] for k in range(3)})
             for j, c in enumerate(D_.rcn)]
    pd.DataFrame(coefs).to_csv(out / "expert_coefficients.csv", index=False)
    res["X3_importance"] = dict(method="permutation inside each validation fold (20 repeats), F1 drop of the final CPoE(SG43/avg4-8); "
                                       "95% CI from 1000 URL-cluster bootstrap resamples", rows=imp,
                                coef_method="standardized LR coefficients (full train), 95% CI from 1000 URL-cluster bootstrap refits",
                                coefs=coefs)
    json.dump(res, open(out / "main.json", "w"), indent=1, default=str)
    print(f"wrote {out / 'main.json'}")


# ---------------------------------------------------------------- X6 single Eval evaluation
REGISTERED = ["trivial: majority (Ambivalent)", "simple: answer length + LR", "simple+: TF-IDF + LR",
              "features only: LLM concepts (Set C) + LR", "strong: SG42/sel", "strong: SG43/sel", "strong: SG43/avg4-8",
              "strong: D0/sel", "ours: CPoE(SG43/avg4-8)", "ours: CPoE(SG43/sel)", "ours: CPoE(SG42/sel)", "ours: CPoE(D0/sel)"]


def run_eval():
    out = OUT / "eval"
    assert not (out / "eval.json").exists(), "Eval was already evaluated once; refusing to run again"
    out.mkdir(parents=True, exist_ok=True)
    D_, E = D(), enc_probs()
    y, g = D_.y_ev, D_.g_ev
    assert not np.isnan(y.astype(float)).any(), "Eval label outside the 3 clarity classes"
    bt = json.load(open(OUT / "main/main.json"))["X1_X8_main"]["baseline_tuning"]  # configs chosen on train OOF only
    cfg = lambda n: (bt[n]["selected"]["C"], None if bt[n]["selected"]["class_weight"] == "None" else "balanced")
    px = expert_full(D_, D_.rcn, "ev")
    pred = {"trivial: majority (Ambivalent)": np.full(len(y), 1),
            "simple: answer length + LR": lr_base(*cfg("simple: answer length + LR")).fit(lenf(D_.tr), D_.y).predict(lenf(D_.ev)),
            "simple+: TF-IDF + LR": tfidf_lr(*cfg("simple+: TF-IDF + LR")).fit(txt(D_.tr), D_.y).predict(txt(D_.ev)),
            "features only: LLM concepts (Set C) + LR": px.argmax(1)}
    for e in ["SG42/sel", "SG43/sel", "SG43/avg4-8", "D0/sel"]:
        pred[f"strong: {e}"] = E[e]["ev"].argmax(1)
        pred[f"ours: CPoE({e})"] = fuse(E[e]["ev"], px)
    assert set(pred) == set(REGISTERED)
    rows = [dict(system=k, **metrics(y, pred[k], g)) for k in REGISTERED]
    ours = pred["ours: CPoE(SG43/avg4-8)"]
    sig = {f"ours_vs_{e}": ci(y, ours, pred[f"strong: {e}"], g) for e in ["SG43/avg4-8", "SG42/sel", "SG43/sel", "D0/sel"]}
    json.dump(dict(note="single Eval (237 rows, Task 1 labels from CSE-UOI task1_eval_labels.txt), registered in P6 plan before running",
                   rows=rows, significance=sig, n=len(y), n_url=int(g.max() + 1)), open(out / "eval.json", "w"), indent=1)
    np.savez(out / "eval_preds.npz", **{k.replace("/", "_"): v for k, v in pred.items()}, expert_probs=px,
             enc_probs=E["SG43/avg4-8"]["ev"])
    for r in rows:
        print(json.dumps(r))
    print(json.dumps(sig, indent=1))


# ---------------------------------------------------------------- X4 errors
def run_errors():
    assert (OUT / "eval/eval.json").exists(), "run the single Eval evaluation first"
    D_, E = D(), enc_probs()
    out = OUT / "errors"
    out.mkdir(parents=True, exist_ok=True)
    full_m = expert().fit(D_.X("tr", D_.rcn), D_.y)
    sc, lr = full_m[0], full_m[-1]
    res = {}
    for split, df, y in [("ev", D_.ev, D_.y_ev), ("dv", D_.dv, D_.y_dv)]:
        pe = E["SG43/avg4-8"][split]
        Xs = sc.transform(D_.X(split, D_.rcn))
        px = full_m.predict_proba(D_.X(split, D_.rcn))
        logit = LOG(pe) + LOG(px)
        p = np.exp(logit - logit.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        pred = p.argmax(1)
        err = 1 - p[np.arange(len(y)), y]
        cases = []
        for i in [i for i in np.argsort(-err) if pred[i] != y[i]][:5]:
            contrib = Xs[i] * lr.coef_[pred[i]] - Xs[i] * lr.coef_[y[i]]  # pushes toward pred vs gold
            top = np.argsort(-contrib)[:3]
            cases.append(dict(row=int(i), gold=C[y[i]], pred=C[pred[i]], p_gold=round(float(p[i, y[i]]), 3), p_pred=round(float(p[i, pred[i]]), 3),
                              encoder_p_gold=round(float(pe[i, y[i]]), 3), expert_p_gold=round(float(px[i, y[i]]), 3),
                              question=df.question[i], answer=df.interview_answer[i][:600], answer_words=len(df.interview_answer[i].split()),
                              note="concept contribution explains only the expert half of the fused logit",
                              concepts_pushing_to_pred={D_.rcn[j]: round(float(D_.con[split][D_.rcn[j]][i]), 2) for j in top}))
        base = pe.argmax(1)
        flow = pd.crosstab(pd.Series([f"{C[a][:3]}->{C[b][:3]}" for a, b in zip(base, pred)], name="change")[base != pred].values,
                           pd.Series(np.where(pred == y, "now correct", np.where(base == y, "now wrong", "both wrong")))[base != pred].values)
        res[split] = dict(top5_errors=cases, cpoe_changes=flow.to_dict("index"),
                          f1_per_class=dict(encoder=[round(x, 4) for x in f1_score(y, base, average=None, labels=[0, 1, 2])],
                                            cpoe=[round(x, 4) for x in f1_score(y, pred, average=None, labels=[0, 1, 2])]))
    json.dump(res, open(out / "errors.json", "w"), indent=1, default=str)
    print(json.dumps({s: dict(changes=res[s]["cpoe_changes"], per_class=res[s]["f1_per_class"]) for s in res}, indent=1))


# ---------------------------------------------------------------- X11 extra metrics (registered in P6 plan section 1.7)
def _nd():
    import importlib.util
    sp = importlib.util.spec_from_file_location("nd_common", "repo/src/now_dong/common.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def softmax_fuse(pe, px):
    z = LOG(pe) + LOG(px)
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def ece(y, p, bins=15):
    conf, hit = p.max(1), (p.argmax(1) == y)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def rank_metrics(y, p, top=0.2):
    s, t = 1 - p[:, 0], (y != 0)
    k = int(round(top * len(y)))
    return dict(auc_nonCR=round(roc_auc_score(t, s), 4), p_at_20=round(float(t[np.argsort(-s)[:k]].mean()), 4), base_rate=round(float(t.mean()), 4))


def calib(y, p):
    return dict(log_loss=round(log_loss(y, np.clip(p, 1e-7, 1), labels=[0, 1, 2]), 4), ece=round(ece(y, p), 4))


def boot_fn(fn, y, pa, pb, g, B=B, seed=0):
    """URL-cluster bootstrap CI of fn(y, pa) - fn(y, pb) for any metric fn."""
    rng, ug = np.random.default_rng(seed), np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    out = []
    for _ in range(B):
        i = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        out.append(fn(y[i], pa[i]) - fn(y[i], pb[i]))
    return [round(float(x), 4) for x in np.percentile(out, [2.5, 97.5])]


def run_metrics():
    assert (OUT / "eval/eval.json").exists(), "run the single Eval evaluation first"
    out = OUT / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    nd, D_, E = _nd(), D(), enc_probs()
    bt = json.load(open(OUT / "main/main.json"))["X1_X8_main"]["baseline_tuning"]
    cfg = lambda n: (bt[n]["selected"]["C"], None if bt[n]["selected"]["class_weight"] == "None" else "balanced")
    ys = {"oof": D_.y, "dev": D_.y_dv, "eval": D_.y_ev}
    gs = {"oof": D_.grp, "dev": D_.g_dv, "eval": D_.g_ev}
    dfs = {"oof": D_.tr, "dev": D_.dv, "eval": D_.ev}

    # probabilities per system and split (label-only baselines get predictions only)
    px = {"oof": expert_oof(D_, D_.rcn), "dev": expert_full(D_, D_.rcn, "dv"), "eval": expert_full(D_, D_.rcn, "ev")}
    prob = {"features only: LLM concepts (Set C) + LR": px}
    for e in ["SG42/sel", "SG43/sel", "SG43/avg4-8", "D0/sel"]:
        sp = {"oof": E[e]["tr"], "dev": E[e]["dv"], "eval": E[e]["ev"]}
        prob[f"strong: {e}"] = sp
        prob[f"ours: CPoE({e})"] = {k: softmax_fuse(sp[k], px[k]) for k in sp}
    pred = {k: {s: v[s].argmax(1) for s in v} for k, v in prob.items()}
    pred["trivial: majority (Ambivalent)"] = {s: np.full(len(ys[s]), 1) for s in ys}
    for name, mk, feat in [("simple: answer length + LR", lr_base, lenf), ("simple+: TF-IDF + LR", tfidf_lr, txt)]:
        Xtr, c = feat(D_.tr), cfg(name)
        pred[name] = {"oof": oof(D_, lambda trn, te, k: mk(*c).fit(Xtr[trn], D_.y[trn]).predict_proba(Xtr[te])).argmax(1),
                      "dev": mk(*c).fit(Xtr, D_.y).predict(feat(D_.dv)), "eval": mk(*c).fit(Xtr, D_.y).predict(feat(D_.ev))}
    assert set(pred) == set(REGISTERED)
    saved = np.load(OUT / "eval/eval_preds.npz")
    for k in REGISTERED:  # consistency: recomputed Eval predictions are the registered ones
        assert (saved[k.replace("/", "_")] == pred[k]["eval"]).all(), k

    # M1 kappa vs each Dev annotator (same quantity for model and humans)
    m = nd.EVASION_TO_CLARITY
    ann = np.array([[C.index(m[a]) for a in row] for row in D_.dv.evasion_annotators])
    assert ann.shape == (len(D_.dv), 3)
    human_pairs = {f"{i}-{j}": round(cohen_kappa_score(ann[:, i], ann[:, j]), 4) for i in range(3) for j in range(i + 1, 3)}
    human = float(np.mean(list(human_pairs.values())))
    m1 = dict(human_pairwise=human_pairs, human_mean=round(human, 4), threshold=">= 1", rows={})
    for k in REGISTERED:
        mk_ = [cohen_kappa_score(pred[k]["dev"], ann[:, i]) for i in range(3)]
        m1["rows"][k] = dict(model_vs_each=[round(x, 4) for x in mk_], model_mean=round(float(np.mean(mk_)), 4),
                             ratio=round(float(np.mean(mk_)) / human, 4))

    # M2 P/R + confusion, M3 turn diagnostics
    m2, m3 = {}, {}
    ann_df = {s: nd.annotate_turns(dfs[s].assign(clarity_label=np.array(C)[ys[s]])) for s in ys}
    for k in REGISTERED:
        for s in ys:
            p_, r_, _, _ = precision_recall_fscore_support(ys[s], pred[k][s], labels=[0, 1, 2], zero_division=0)
            m2[f"{k} | {s}"] = dict(precision=[round(x, 4) for x in p_], recall=[round(x, 4) for x in r_],
                                    confusion=confusion_matrix(ys[s], pred[k][s], labels=[0, 1, 2]).tolist())
            t = nd.evaluate_turn_diagnostics(ann_df[s], np.array(C)[pred[k][s]])
            m3[f"{k} | {s}"] = dict(mixed_exact=f"{t['strict_mixed']['exact_turns']}/{t['strict_mixed']['turns']}",
                                    mixed_constant=t["strict_mixed"]["constant_turns"],
                                    same_false_div=f"{t['strict_same']['varied_turns']}/{t['strict_same']['turns']}")

    # M4 ranking, M5 calibration (probabilistic systems only)
    m45 = {f"{k} | {s}": dict(**rank_metrics(ys[s], v[s]), **calib(ys[s], v[s])) for k, v in prob.items() for s in ys}

    # Ours minus SG43/avg4-8, URL-cluster bootstrap
    o, b = prob["ours: CPoE(SG43/avg4-8)"], prob["strong: SG43/avg4-8"]
    auc = lambda y, p: roc_auc_score(y != 0, 1 - p[:, 0])
    ll = lambda y, p: log_loss(y, np.clip(p, 1e-7, 1), labels=[0, 1, 2])
    kap = lambda y, p: np.mean([cohen_kappa_score(p.argmax(1), y[:, i]) for i in range(3)])
    sig = {f"{n}_{s}": boot_fn(f, ys[s], o[s], b[s], gs[s]) for n, f in [("auc", auc), ("logloss", ll), ("ece", ece)] for s in ys}
    sig["kappa_each_annotator_dev"] = boot_fn(kap, ann, o["dev"], b["dev"], gs["dev"])

    res = dict(note="X11, definitions registered in P6 plan 1.7 before computing; Eval values are post-hoc descriptive",
               M1_kappa_vs_annotators_dev=m1, M2_precision_recall_confusion=m2, M3_turn=m3, M4_M5_rank_calibration=m45,
               ours_minus_SG43avg_ci=sig)
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    pd.DataFrame([dict(key=k, **v) for k, v in m45.items()]).to_csv(out / "rank_calibration.csv", index=False)
    pd.DataFrame([dict(key=k, **v) for k, v in m3.items()]).to_csv(out / "turn.csv", index=False)
    print(json.dumps(dict(M1={k: v["ratio"] for k, v in m1["rows"].items()}, human=human_pairs), indent=1))
    print(pd.DataFrame([dict(key=k, **v) for k, v in m45.items()]).to_string(index=False))
    print(pd.DataFrame([dict(key=k, **v) for k, v in m3.items()]).to_string(index=False))
    print(json.dumps(sig, indent=1))


if __name__ == "__main__":
    {"eda": run_eda, "main": run_main, "eval": run_eval, "errors": run_errors, "metrics": run_metrics}[sys.argv[1]]()
