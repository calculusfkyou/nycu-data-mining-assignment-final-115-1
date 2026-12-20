"""P6 figures from the CSV/JSON outputs of src.p6.run (no new numbers are computed here except plotting).

python -m src.p6.figures  -> runs/20261220_p6/figures/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("runs/20261220_p6")
OUT = R / "figures"
CL = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
COL = {"LLM_R": "#1f77b4", "LLM_C": "#2ca02c", "LLM_N": "#d62728", "regex": "#7f7f7f", "X(placebo)": "#bcbd22"}


def box():
    tr = pd.read_parquet("data/processed/train.parquet")
    con = pd.read_parquet("runs/20261219_p5_concepts_llama31_8b/train.parquet")
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
    for a, (c, h) in zip(ax, [("N1", "H1"), ("R1", "H2"), ("R6", "H2")]):
        a.boxplot([con[c][tr.clarity_label.values == k] for k in CL], showfliers=False)
        a.set_xticks([1, 2, 3], ["CR", "Amb", "CNR"])
        a.set_title(f"{c} ({h})")
        a.set_ylabel("Llama score: logit(Yes) - logit(No)")
    fig.suptitle("Concept score by clarity class (train, n=3448)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_concepts_by_class.png", dpi=200)


def mi_rank():
    r = pd.read_csv(R / "eda/feature_ranking.csv").head(20)[::-1]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.barh(r.feature, r.mi, color=[COL[g] for g in r.group])
    ax.set_xlabel("Mutual information with clarity (nats, train)")
    for g, c in COL.items():
        ax.barh([], [], color=c, label=g)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Top-20 features by mutual information")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_mi_ranking.png", dpi=200)


def forest():
    d = pd.read_csv(R / "main/importance_forest.csv")
    d[["lo", "hi"]] = pd.DataFrame(d.ci.apply(json.loads).tolist())
    d = d[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5, 5.5))
    sig = (d.lo > 0) | (d.hi < 0)
    ax.errorbar(d.f1_drop, d.index, xerr=[d.f1_drop - d.lo, d.hi - d.f1_drop], fmt="o",
                color="k", ecolor="gray", capsize=2)
    ax.scatter(d.f1_drop[sig], d.index[sig], color="#d62728", zorder=3, label="95% CI excludes 0")
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_yticks(d.index, d.feature)
    ax.set_xlabel("Macro-F1 drop when shuffled (OOF, final CPoE model)")
    ax.set_title("Permutation importance [95% URL-bootstrap CI]")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_importance_forest.png", dpi=200)


def tuning():
    g = pd.read_csv(R / "main/tuning_grid.csv")
    g = g[g.weight == 1.0]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for cw, m in [("balanced", "o-"), ("None", "s--")]:
        s = g[g.class_weight == cw].sort_values("C")
        ax.plot(s.C, s["SG43/avg4-8"], m, label=f"class_weight={cw}")
    ax.set_xscale("log")
    ax.set_xlabel("LR inverse regularization C (log scale)")
    ax.set_ylabel("CPoE OOF macro-F1")
    ax.axvline(0.1, color="gray", lw=0.8, ls=":")
    ax.set_title("Expert tuning curve (fusion weight 1, SG43)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_tuning_curve.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (box, mi_rank, forest, tuning):
        f()
    print(sorted(p.name for p in OUT.iterdir()))
