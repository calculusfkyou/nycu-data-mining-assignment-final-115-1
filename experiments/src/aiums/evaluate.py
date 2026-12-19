"""Score AI@UMS runs (per seed + seed ensemble) and the CSE-UOI reference on val/eval/test.

Usage: python -m src.aiums.evaluate --runs 'runs/*_aiums_task1_s*' 'runs/*_aiums_task2_s*' --out results/p2_results.json
Task 2 rule (official FAQ): a prediction is correct if it matches ANY annotator.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.aiums.core import LABELS

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data/processed"
UOI = ROOT / "third_party/CSE-UOI/files"
PAPER = {"task1": 0.62, "task2": 0.48}  # AI@UMS official eval scores


def gold(split, task):
    df = pd.read_parquet(P / ("train.parquet" if split == "val" else f"{split}.parquet"))
    if task == "task1":
        return df.set_index("uid").clarity_label.map(lambda x: [x])
    return df.set_index("uid").evasion_annotators.map(list)


def resolve(golds, preds):
    """Any-annotator match: credit the prediction if it is in the gold set, else use the first annotator."""
    return [p if p in g else g[0] for g, p in zip(golds, preds)]


def macro_f1(golds, preds, labels):
    return f1_score(resolve(golds, preds), preds, average="macro", labels=labels, zero_division=0)


def bootstrap_ci(golds, preds, labels, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    golds, preds = list(golds), np.array(preds)
    s = [macro_f1([golds[i] for i in ix], preds[ix], labels)
         for ix in (rng.integers(0, len(preds), len(preds)) for _ in range(n))]
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def score(golds, preds, labels):
    return {"macro_f1": macro_f1(golds, preds, labels), "ci95": bootstrap_ci(golds, preds, labels),
            "n": len(preds)}


def uoi_preds(split, task):
    d = json.load(open(UOI / f"stage2_{split}_set_detailed.json"))
    assert [x["index"] for x in d] == list(range(len(d)))
    key = "final_clarity" if task == "task1" else "final_evasion"
    return [x["ensemble"][key] for x in d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="glob(s) of run dirs")
    ap.add_argument("--out", default="results/p2_results.json")
    a = ap.parse_args()
    runs = sorted({r for g in a.runs for r in glob.glob(str(ROOT / g))})
    by_task = {}
    for r in runs:
        task = "task1" if "_task1_" in r else "task2"
        by_task.setdefault(task, []).append(Path(r))

    res = {}
    for task, rs in by_task.items():
        labels = LABELS[task]
        for split in ["val", "eval", "test"]:
            g = gold(split, task)
            probs = [pd.read_parquet(r / f"probs_{split}.parquet").set_index("uid") for r in rs]
            assert all(p.index.equals(probs[0].index) for p in probs), "runs cover different rows"
            gs = g.loc[probs[0].index].tolist()
            seeds = {r.name: macro_f1(gs, [labels[i] for i in p[labels].to_numpy().argmax(1)], labels)
                     for r, p in zip(rs, probs)}
            ens = np.mean([p[labels].to_numpy() for p in probs], 0)
            ens_pred = [labels[i] for i in ens.argmax(1)]
            v = list(seeds.values())
            res[f"aiums/{task}/{split}"] = {
                "per_seed": seeds, "seed_mean": float(np.mean(v)), "seed_std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "ensemble": score(gs, ens_pred, labels),
                "paper": PAPER[task] if split == "eval" else None,
            }
            if split in ("eval", "test"):
                gu = gold(split, task).tolist()
                res[f"cse_uoi/{task}/{split}"] = score(gu, uoi_preds(split, task), labels)

    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / a.out, "w"), indent=1)
    print("| system | task | split | seed mean ± std | ensemble macro-F1 [95% CI] | paper |")
    print("|---|---|---|---|---|---|")
    for k, v in res.items():
        sysn, task, split = k.split("/")
        e = v.get("ensemble", v)
        ms = f"{v['seed_mean']:.4f} ± {v['seed_std']:.4f}" if "seed_mean" in v else "—"
        print(f"| {sysn} | {task} | {split} | {ms} | {e['macro_f1']:.4f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}] | {v.get('paper') or '—'} |")


if __name__ == "__main__":
    main()
