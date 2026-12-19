"""Check the P5 pilot acceptance criteria 1-6 (train only).

python -m src.pcq.pilot_eval --runs runs/<date>_p5_pilot_qwen25_7b runs/<date>_p5_pilot_llama31_8b
"""
import argparse
import json

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# shortcut: regex features come from the D02 prototype cache; port g1() into src/pcq before the full run.
G1_CACHE = "/home/tcyang/.cache/claude-tmp/claude-1000032/s/603415528257/scratchpad/d02a/featcache.pkl"
REGEX_PAIR = {"N1": "refuse", "N2": "ignor", "N3": "clarif", "C2": "hedge", "C3": "num"}
EVA = {"Explicit": "Explicit", "Implicit": "Implicit", "Dodging": "Dodging", "Deflection": "Deflection",
       "Partial/half-answer": "Partial", "General": "General", "Declining to answer": "Declining",
       "Claims ignorance": "Claims ignorance", "Clarification": "Clarification"}


def target(df, t):
    cls = "Clear Non-Reply" if t.startswith("CNR") else "Clear Reply"
    return (df.clarity == cls).astype(int).values, (1 if t.endswith("+") else -1)


def auc_ci(y, s, groups, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    a0, vals = roc_auc_score(y, s), []
    for _ in range(B):
        i = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    return a0, np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def check(run, concepts, g1, urls):
    d = pd.read_parquet(f"{run}/concepts.parquet")
    sw = pd.read_parquet(f"{run}/swap.parquet")
    con = pd.read_parquet(f"{run}/contam.parquet")
    meta = json.load(open(f"{run}/meta.json"))
    groups = urls[d.row.values]
    rep, rows = {"model": meta["model"]}, []
    for g in ("R", "C", "N", "X", "T"):
        for name, spec in concepts["groups"][g].items():
            s = d[name].values
            r = dict(concept=name, group=g, yes_rate=(s > 0).mean(), sd=s.std(), auc=np.nan, lo=np.nan, hi=np.nan,
                     restate_auc=np.nan, top5_purity=np.nan)
            if spec["target"] != "none":
                y, sign = target(d, spec["target"])
                r["auc"], r["lo"], r["hi"] = auc_ci(y, sign * s, groups)
            # restatement check: best one-vs-rest AUC over the 9 evasion classes, and purity of the top 5%
            ev = d.evasion.map(EVA)
            aucs = {c: roc_auc_score((ev == c).astype(int), s) for c in ev.dropna().unique() if 0 < (ev == c).sum() < len(ev)}
            best = max(aucs, key=lambda c: max(aucs[c], 1 - aucs[c]))
            r["restate_auc"] = max(aucs[best], 1 - aucs[best])
            top = np.argsort(-s)[: max(1, int(0.05 * len(s)))]
            r["top5_purity"] = ev.iloc[top].value_counts(normalize=True).iloc[0]
            if name in REGEX_PAIR:
                r["regex_rho"] = spearmanr(s, g1.loc[d.row.values, REGEX_PAIR[name]].values).correlation
            rows.append(r)
    t = pd.DataFrame(rows)
    ours = t[t.group.isin(["R", "C", "N"])]
    rep["c1_est_full_hours"] = meta["est_full_hours"]
    rep["c1_pass"] = meta["est_full_hours"] <= 3
    nondeg = ((ours.yes_rate.between(0.05, 0.95)) & (ours.sd > 1)).mean()
    rep["c2_nondegenerate_frac"], rep["c2_pass"] = nondeg, nondeg >= 0.8
    disc = ((ours.auc >= 0.60) & (ours.lo > 0.5)).sum()
    rep["c3_n_discriminative"], rep["c3_pass"] = int(disc), disc >= 6
    rho_ok = (t.dropna(subset=["regex_rho"]).regex_rho >= 0.3).sum() if "regex_rho" in t else 0
    y_sw, _ = target(sw, "CR+")
    r1_orig = t.set_index("concept").loc["R1", "auc"]
    r1_sw = roc_auc_score(y_sw, sw.R1.values)
    rep.update(c4_n_regex_rho_ge_0_3=int(rho_ok), c4_R1_auc=r1_orig, c4_R1_auc_swapped=r1_sw,
               c4_pass=bool(rho_ok >= 3 and (r1_sw <= 0.55 or r1_orig - r1_sw >= 0.10)))
    flag = ours[(ours.restate_auc >= 0.85) | (ours.top5_purity >= 0.8)].concept.tolist()
    rep["c5_flagged"], rep["c5_pass"] = flag, not flag
    rep["c6_exact_rate"], rep["c6_rougeL"] = con.exact.mean(), con.rougeL.mean()
    # direct baselines (descriptive only)
    L = concepts["direct9"]["to_clarity"]
    p9 = d[[f"direct9_{c}" for c in "ABCDEFGHI"]].values.argmax(1)
    m = {"CR": "Clear Reply", "Amb": "Ambivalent", "CNR": "Clear Non-Reply"}
    rep["direct9_acc"] = (np.array([m[L[i]] for i in p9]) == d.clarity.values).mean()
    rep["direct3_acc"] = (np.array(["Clear Reply", "Ambivalent", "Clear Non-Reply"])[
        d[["direct3_A", "direct3_B", "direct3_C"]].values.argmax(1)] == d.clarity.values).mean()
    rep["truncated_frac"] = d.truncated.mean()
    return rep, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--concepts", default="configs/p5_concepts.yaml")
    args = ap.parse_args()
    concepts = yaml.safe_load(open(args.concepts))
    g1 = pd.read_pickle(G1_CACHE)[0]
    tr = pd.read_parquet("data/processed/train.parquet").reset_index(drop=True)
    assert len(g1) == len(tr)
    reps = {}
    for run in args.runs:
        rep, t = check(run, concepts, g1, tr.url.values)
        t.round(3).to_csv(f"{run}/concept_checks.csv", index=False)
        reps[rep["model"]] = rep
        print(f"\n=== {run}")
        print(t.round(3).to_string(index=False))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep.items()}, indent=1, default=str))
    if len(reps) == 2 and "qwen25_7b" in reps and "llama31_8b" in reps:
        gap = reps["qwen25_7b"]["c6_rougeL"] - reps["llama31_8b"]["c6_rougeL"]
        ex = max(r["c6_exact_rate"] for r in reps.values())
        print(f"\nc6 contamination: max exact {ex:.3f} (<0.02), Qwen-Llama ROUGE-L {gap:+.3f} (<0.05) -> pass={ex < 0.02 and gap < 0.05}")


if __name__ == "__main__":
    main()
