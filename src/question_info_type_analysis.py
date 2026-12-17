#!/usr/bin/env python3
"""Extension C: Question Information-Type Error Analysis (SyntaxMind-inspired):
Classify every question in Train (3,448) and Dev (308) into mutually exclusive
information-type buckets (Time/When, Quantity/HowMuch, Reason/Why, Method/How,
Yes/No, Entity/Fact) and evaluate error rates across local & external models.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from eda import LABELS, load, norm  # noqa: E402
from dev_benchmark_and_stage2_audit import align_and_verify_external  # noqa: E402

TIME_RE = re.compile(r"\b(?:when|how long|how soon|what date|what time|what year|timeline|deadline|by when|until when|months?|years?)\b", re.I)
QUANT_RE = re.compile(r"\b(?:how many|how much|what percentage|what percent|how far|how high|how often|number of|amount of|cost)\b", re.I)
REASON_RE = re.compile(r"\b(?:why|how come|what reason|for what reason|why not|on what grounds|what prompted)\b", re.I)
METHOD_RE = re.compile(r"\b(?:how (?:will|can|could|would|do|did|does|are|is|should)|in what way|what steps|what plan|what strategy)\b", re.I)
YESNO_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|will|would|can|could|should|have|has|had|am|may|might|must)\b|"
    r"\b(?:yes or no|true or false)\b",
    re.I,
)


def classify_info_type(question: str) -> str:
    q = " ".join(str(question).strip().split())
    if TIME_RE.search(q):
        return "Time/When"
    if QUANT_RE.search(q):
        return "Quantity/HowMuch"
    if REASON_RE.search(q):
        return "Reason/Why"
    if METHOD_RE.search(q):
        return "Method/How"
    if YESNO_RE.search(q):
        return "Yes/No"
    return "Entity/Fact"


def main() -> None:
    data_dir = Path("data")
    cache_dir = data_dir / "external_cache"
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load("train", data_dir)
    dev_df = load("dev", data_dir)

    train_types = train_df["question"].map(classify_info_type)
    dev_types = dev_df["question"].map(classify_info_type)

    # Train summary + Clarity rate + error rate for TF-IDF+basic and RoBERTa-base
    lr_oof = pd.read_csv("outputs/lr/oof.csv").sort_values("row").reset_index(drop=True)
    rob_oof = pd.read_csv(cache_dir / "roberta_oof.csv").sort_values("row_idx").reset_index(drop=True)
    y_tr = train_df["clarity_label"].to_numpy()

    tr_summary = []
    for itype in ["Yes/No", "Entity/Fact", "Method/How", "Reason/Why", "Time/When", "Quantity/HowMuch"]:
        m = (train_types == itype).to_numpy()
        n = int(m.sum())
        tr_summary.append({
            "info_type": itype,
            "train_n": n,
            "train_pct": round(n / len(train_df) * 100, 2),
            "clear_reply_pct": round(float((y_tr[m] == "Clear Reply").mean() * 100), 2),
            "ambivalent_pct": round(float((y_tr[m] == "Ambivalent").mean() * 100), 2),
            "non_reply_pct": round(float((y_tr[m] == "Clear Non-Reply").mean() * 100), 2),
            "tfidf_basic_err_pct": round(float((y_tr[m] != lr_oof["tfidf+basic"].to_numpy()[m]).mean() * 100), 2),
            "roberta_ce_err_pct": round(float((y_tr[m] != rob_oof["pred"].to_numpy()[m]).mean() * 100), 2),
        })

    # Dev error rates across Local TF-IDF+basic, RoBERTa-base, CLaC, CSE-UOI
    ext_preds, _, _, _ = align_and_verify_external(dev_df, cache_dir)
    local_dev = pd.read_csv(cache_dir / "dev_local_preds.csv")
    rob_dev = pd.read_csv(cache_dir / "roberta_dev_preds.csv")
    y_dv = dev_df["clarity_label"].to_numpy()

    dev_models = {
        "Local TF-IDF+basic": local_dev["Local TF-IDF+basic"].to_numpy(),
        "RoBERTa-base (5F Ens)": rob_dev["pred"].to_numpy(),
        "CLaC Encoder": ext_preds["CLaC Encoder"],
        "CLaC Prompt": ext_preds["CLaC Prompt"],
        "CSE-UOI Stage 1": ext_preds["CSE-UOI Stage 1"],
        "CSE-UOI Stage 2": ext_preds["CSE-UOI Stage 2"],
    }

    dev_rows = []
    for itype in ["Yes/No", "Entity/Fact", "Method/How", "Reason/Why", "Time/When", "Quantity/HowMuch"]:
        m = (dev_types == itype).to_numpy()
        n = int(m.sum())
        row = {
            "info_type": itype,
            "dev_n": n,
            "dev_pct": round(n / len(dev_df) * 100, 2),
            "clear_reply_pct": round(float((y_dv[m] == "Clear Reply").mean() * 100), 2) if n else 0.0,
        }
        for mname, pred in dev_models.items():
            row[mname] = round(float((y_dv[m] != pred[m]).mean() * 100), 2) if n else 0.0
        dev_rows.append(row)

    pd.DataFrame(dev_rows).to_csv(out_dir / "question_info_type_dev_errors.csv", index=False)
    (out_dir / "question_info_type.json").write_text(json.dumps({
        "train_by_info_type": tr_summary,
        "dev_errors_by_info_type": dev_rows,
    }, indent=2))

    print("=== Train Info-Type Summary ===")
    print(pd.DataFrame(tr_summary).to_string(index=False))
    print("\n=== Dev Error Rate (%) by Info-Type ===")
    print(pd.DataFrame(dev_rows).to_string(index=False))


if __name__ == "__main__":
    main()
