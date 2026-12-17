#!/usr/bin/env python3
"""Measure exact subword token lengths and truncation rates (>256, >384, >512, >1024)
using roberta-base and microsoft/deberta-v3-base tokenizers across Train, Dev, and Eval
(both per-row and per-unique-turn, raw and speaker-prefix-cleaned for Eval).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from eda import LABELS, load, norm  # noqa: E402
from turn_diagnostics import annotate as annotate_turns  # noqa: E402
from verify_hf_and_format_audit import strip_speaker_prefix  # noqa: E402

THRESHOLDS = [256, 384, 512, 1024]
TOKENIZERS = [
    ("roberta", "roberta-base"),
    ("deberta_v3", "microsoft/deberta-v3-base"),
]


def summarize_lengths(arr: np.ndarray) -> dict:
    s = pd.Series(arr, dtype=float)
    out = {
        "n": int(len(arr)),
        "mean": round(float(s.mean()), 2),
        "p25": round(float(s.quantile(0.25)), 1),
        "median": round(float(s.median()), 1),
        "p75": round(float(s.quantile(0.75)), 1),
        "p90": round(float(s.quantile(0.90)), 1),
        "p95": round(float(s.quantile(0.95)), 1),
        "max": int(s.max()),
    }
    for t in THRESHOLDS:
        cnt = int((arr > t).sum())
        out[f"gt_{t}_count"] = cnt
        out[f"gt_{t}_pct"] = round(cnt / max(len(arr), 1) * 100, 2)
    return out


def encode_pair_lengths(tok, questions: list[str], answers: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_enc = tok(questions, add_special_tokens=False, truncation=False)["input_ids"]
    a_enc = tok(answers, add_special_tokens=False, truncation=False)["input_ids"]
    pair_enc = tok(questions, answers, add_special_tokens=True, truncation=False)["input_ids"]
    return (
        np.array([len(x) for x in q_enc], dtype=int),
        np.array([len(x) for x in a_enc], dtype=int),
        np.array([len(x) for x in pair_enc], dtype=int),
    )


def main() -> None:
    data_dir = Path("data")
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_raw = {
        "train": annotate_turns(load("train", data_dir), labeled=True),
        "dev": annotate_turns(load("dev", data_dir), labeled=True),
        "eval_raw": annotate_turns(load("eval", data_dir), labeled=False),
    }
    eval_clean_df = splits_raw["eval_raw"].copy()
    eval_clean_df["interview_answer"] = eval_clean_df["interview_answer"].map(strip_speaker_prefix)
    splits_raw["eval_clean"] = eval_clean_df

    results: dict = {}
    csv_rows = []

    for tok_short, tok_name in TOKENIZERS:
        print(f"Loading tokenizer: {tok_name}", flush=True)
        tok = AutoTokenizer.from_pretrained(tok_name, use_fast=True)
        tok_res: dict = {}

        for split_name, df in splits_raw.items():
            q_len, a_len, pair_len = encode_pair_lengths(
                tok, df["question"].tolist(), df["interview_answer"].tolist()
            )
            df_tok = df.copy()
            df_tok["q_tok"] = q_len
            df_tok["a_tok"] = a_len
            df_tok["pair_tok"] = pair_len

            per_row_all = summarize_lengths(pair_len)
            per_row_ans = summarize_lengths(a_len)

            # Unique turn deduplicated
            turn_df = df_tok.drop_duplicates("turn_key")
            per_turn_all = summarize_lengths(turn_df["pair_tok"].to_numpy())

            # Single vs Multi-question turns
            single_mask = ~df_tok["multiquestion"].to_numpy()
            multi_mask = df_tok["multiquestion"].to_numpy()
            by_multi = {
                "single_question_rows": summarize_lengths(df_tok.loc[single_mask, "pair_tok"].to_numpy()),
                "multi_question_rows": summarize_lengths(df_tok.loc[multi_mask, "pair_tok"].to_numpy()),
            }

            by_clarity = {}
            by_evasion = {}
            if "clarity_label" in df_tok.columns and df_tok["clarity_label"].isin(LABELS).all():
                for lbl in LABELS:
                    sub = df_tok.loc[df_tok["clarity_label"] == lbl, "pair_tok"].to_numpy()
                    by_clarity[lbl] = summarize_lengths(sub)
            if "evasion_label" in df_tok.columns and split_name == "train":
                for ev, grp in df_tok.groupby("evasion_label"):
                    by_evasion[ev] = summarize_lengths(grp["pair_tok"].to_numpy())

            tok_res[split_name] = {
                "per_row_pair_tokens": per_row_all,
                "per_row_answer_tokens": per_row_ans,
                "per_turn_pair_tokens": per_turn_all,
                "by_multi_question": by_multi,
                "by_clarity": by_clarity,
                "by_evasion": by_evasion,
            }
            csv_rows.append({
                "tokenizer": tok_short,
                "split": split_name,
                "unit": "per_row_pair",
                **per_row_all,
            })
            csv_rows.append({
                "tokenizer": tok_short,
                "split": split_name,
                "unit": "per_turn_pair",
                **per_turn_all,
            })

        results[tok_short] = tok_res

    (out_dir / "tokenizer_truncation.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(csv_rows).to_csv(out_dir / "tokenizer_summary.csv", index=False)
    print(pd.DataFrame(csv_rows)[["tokenizer", "split", "unit", "n", "median", "p90", "gt_512_count", "gt_512_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
