#!/usr/bin/env python3
"""Cross-verify Hugging Face ailsntua/QEvasion vs pinned CSVs, audit Eval format shifts,
compute Dev annotator agreement/bias (Fleiss' Kappa), and export curated case studies.
No Eval gold labels are used anywhere.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from eda import LABELS, load, norm, words  # noqa: E402

EVASION_TO_CLARITY = {
    "Explicit": "Clear Reply",
    "Dodging": "Ambivalent",
    "Implicit": "Ambivalent",
    "General": "Ambivalent",
    "Deflection": "Ambivalent",
    "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply",
    "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}

SPEAKER_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"THE\s+PRESIDENT\.|"
    r"The\s+President\.|"
    r"PRESIDENT:|"
    r"President\s+[^\W\d_]+(?:\s+[^\W\d_]+)?\.|"
    r"Vice\s+President(?:\s+[^\W\d_]+)?\.|"
    r"Prime\s+Minister(?:\s+[^\W\d_]+)?\.|"
    r"Secretary\s+[^\W\d_]+\.|"
    r"Q\.|A\."
    r")\s*"
)


def strip_speaker_prefix(text: str) -> str:
    """Remove leading transcript speaker tag once (e.g. 'The President. ', 'PRESIDENT: ') and normalize whitespace."""
    cleaned = SPEAKER_PREFIX_RE.sub("", str(text), count=1)
    return " ".join(cleaned.split())


def fleiss_kappa(ratings: list[list[str]], categories: list[str]) -> float:
    """Compute Fleiss' Kappa for N items each rated by k=3 raters across given categories."""
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    N = len(ratings)
    k = len(ratings[0])
    mat = np.zeros((N, len(categories)), dtype=float)
    for i, row in enumerate(ratings):
        for r in row:
            mat[i, cat_to_idx[r]] += 1.0
    p_j = mat.sum(axis=0) / (N * k)
    P_i = (np.sum(mat ** 2, axis=1) - k) / (k * (k - 1))
    P_bar = float(np.mean(P_i))
    P_e = float(np.sum(p_j ** 2))
    return float((P_bar - P_e) / (1.0 - P_e)) if P_e < 1.0 else 1.0


def verify_hf_vs_csv(train_csv: pd.DataFrame, dev_csv: pd.DataFrame) -> dict:
    ds = load_dataset("ailsntua/QEvasion")
    out = {}
    for split_hf, split_name, csv_df in [("train", "train", train_csv), ("test", "dev", dev_csv)]:
        hf_df = ds[split_hf].to_pandas().fillna("")
        for col in hf_df.columns:
            hf_df[col] = hf_df[col].astype(str)

        hf_cols = list(hf_df.columns)
        csv_cols = list(csv_df.columns)
        extra_in_hf = sorted(set(hf_cols) - set(csv_cols))
        extra_in_csv = sorted(set(csv_cols) - set(hf_cols))

        def multiset_sig(df: pd.DataFrame) -> Counter:
            return Counter(
                zip(
                    df["question"].map(norm),
                    df["interview_answer"].map(norm),
                    df["clarity_label"].astype(str).str.strip(),
                    df["evasion_label"].astype(str).str.strip(),
                )
            )

        hf_sig = multiset_sig(hf_df)
        csv_sig = multiset_sig(csv_df)
        exact_row_order_match = (
            len(hf_df) == len(csv_df)
            and (hf_df["question"].map(norm).values == csv_df["question"].map(norm).values).all()
            and (hf_df["clarity_label"].values == csv_df["clarity_label"].values).all()
        )
        out[split_name] = {
            "hf_rows": int(len(hf_df)),
            "csv_rows": int(len(csv_df)),
            "extra_columns_in_hf": extra_in_hf,
            "extra_columns_in_csv": extra_in_csv,
            "multiset_qa_and_label_exact_match": bool(hf_sig == csv_sig),
            "exact_row_order_match": bool(exact_row_order_match),
        }
    return out


def audit_format_shifts(splits: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for name, df in splits.items():
        ans = df["interview_answer"].astype(str)
        q = df["question"].astype(str)
        iq = df["interview_question"].astype(str)

        has_speaker = ans.map(lambda s: bool(SPEAKER_PREFIX_RE.match(s)))
        has_newline = ans.str.contains(r"[\r\n]", regex=True)
        q_in_iq = [norm(qq) in norm(ii) for qq, ii in zip(q, iq)]
        a_words_raw = ans.map(lambda s: len(words(s)))
        q_words = q.map(lambda s: len(words(s)))

        turn_key = (
            df["url"].map(norm) + "\x01" + iq.map(norm) + "\x01" + ans.map(norm)
        )
        unique_q_per_turn = df.assign(tk=turn_key, qk=q.map(norm)).groupby("tk")["qk"].transform("nunique")
        actual_multi_q_rows = int((unique_q_per_turn > 1).sum())

        q_order_vals = pd.to_numeric(df["question_order"], errors="coerce").dropna() if "question_order" in df.columns else pd.Series([], dtype=float)
        mq_true = int(df["multiple_questions"].astype(str).str.lower().eq("true").sum()) if "multiple_questions" in df.columns else None

        prefix_examples = Counter(
            SPEAKER_PREFIX_RE.match(s).group(0).strip()
            for s in ans if SPEAKER_PREFIX_RE.match(s)
        ).most_common(10)

        entry = {
            "rows": int(len(df)),
            "answer_words_median": float(a_words_raw.median()),
            "answer_words_mean": round(float(a_words_raw.mean()), 2),
            "answer_le_50_words_pct": round(float((a_words_raw <= 50).mean() * 100), 2),
            "question_words_median": float(q_words.median()),
            "speaker_prefix_count": int(has_speaker.sum()),
            "speaker_prefix_pct": round(float(has_speaker.mean() * 100), 2),
            "top_speaker_prefixes": prefix_examples,
            "newline_count": int(has_newline.sum()),
            "newline_pct": round(float(has_newline.mean() * 100), 2),
            "question_verbatim_in_interview_q_pct": round(float(np.mean(q_in_iq) * 100), 2),
            "actual_multi_question_rows": actual_multi_q_rows,
            "actual_multi_question_pct": round(actual_multi_q_rows / len(df) * 100, 2),
            "multiple_questions_col_true_count": mq_true,
            "question_order_min": int(q_order_vals.min()) if len(q_order_vals) else None,
            "question_order_max": int(q_order_vals.max()) if len(q_order_vals) else None,
        }
        if name == "eval":
            cleaned_ans = ans.map(strip_speaker_prefix)
            a_words_clean = cleaned_ans.map(lambda s: len(words(s)))
            raw_ov = [len(set(words(qq)) & set(words(aa))) / max(len(set(words(qq))), 1) for qq, aa in zip(q, ans)]
            clean_ov = [len(set(words(qq)) & set(words(aa))) / max(len(set(words(qq))), 1) for qq, aa in zip(q, cleaned_ans)]
            entry["eval_after_cleaning"] = {
                "answer_words_median": float(a_words_clean.median()),
                "answer_words_mean": round(float(a_words_clean.mean()), 2),
                "mean_words_removed": round(float((a_words_raw - a_words_clean).mean()), 2),
                "raw_overlap_mean": round(float(np.mean(raw_ov)), 4),
                "cleaned_overlap_mean": round(float(np.mean(clean_ov)), 4),
            }
        out[name] = entry
    return out


def audit_dev_annotators(dev_df: pd.DataFrame) -> dict:
    cols = ["annotator1", "annotator2", "annotator3"]
    non_std_counts: Counter = Counter()
    non_std_rows = []
    valid_9 = []
    valid_3 = []

    for idx, row in dev_df.iterrows():
        vals = [str(row[c]).strip() for c in cols]
        bad = [v for v in vals if v not in EVASION_TO_CLARITY]
        if bad:
            for b in bad:
                non_std_counts[b] += 1
            non_std_rows.append({"row_idx": int(idx), "annotators": vals, "gold_clarity": row["clarity_label"]})
        else:
            valid_9.append(vals)
            valid_3.append([EVASION_TO_CLARITY[v] for v in vals])

    all_distinct_9 = dev_df[cols].nunique(axis=1)
    unanimous_all_308 = int((all_distinct_9 == 1).sum())
    two_labels_all_308 = int((all_distinct_9 == 2).sum())
    three_labels_all_308 = int((all_distinct_9 == 3).sum())

    unanimous_9_std = sum(len(set(r)) == 1 for r in valid_9)
    unanimous_3_std = sum(len(set(r)) == 1 for r in valid_3)
    kappa_9 = fleiss_kappa(valid_9, sorted(EVASION_TO_CLARITY.keys()))
    kappa_3 = fleiss_kappa(valid_3, LABELS)

    per_annotator_3 = {}
    for j, cname in enumerate(cols):
        c = Counter(r[j] for r in valid_3)
        per_annotator_3[cname] = {lbl: int(c[lbl]) for lbl in LABELS}

    pairwise = {}
    for i in range(3):
        for j in range(i + 1, 3):
            pair_name = f"annotator{i+1}_vs_annotator{j+1}"
            agree = sum(r[i] == r[j] for r in valid_3)
            i_clear_j_ambiv = sum(r[i] == "Clear Reply" and r[j] == "Ambivalent" for r in valid_3)
            i_ambiv_j_clear = sum(r[i] == "Ambivalent" and r[j] == "Clear Reply" for r in valid_3)
            pairwise[pair_name] = {
                "exact_agreement": int(agree),
                "agreement_pct": round(agree / len(valid_3) * 100, 2),
                f"a{i+1}_clear_a{j+1}_ambiv": int(i_clear_j_ambiv),
                f"a{i+1}_ambiv_a{j+1}_clear": int(i_ambiv_j_clear),
            }

    return {
        "total_dev_rows": int(len(dev_df)),
        "all_308_raw_evasion_agreement": {
            "unanimous_1_label": unanimous_all_308,
            "unanimous_pct": round(unanimous_all_308 / len(dev_df) * 100, 2),
            "two_distinct_labels": two_labels_all_308,
            "two_distinct_pct": round(two_labels_all_308 / len(dev_df) * 100, 2),
            "three_distinct_labels": three_labels_all_308,
            "three_distinct_pct": round(three_labels_all_308 / len(dev_df) * 100, 2),
        },
        "non_standard_rows_count": len(non_std_rows),
        "non_standard_label_counts": dict(non_std_counts),
        "non_standard_rows": non_std_rows,
        "standard_mappable_rows": len(valid_3),
        "evasion_9class_std": {
            "unanimous_count": int(unanimous_9_std),
            "unanimous_pct": round(unanimous_9_std / len(valid_9) * 100, 2),
            "fleiss_kappa": round(kappa_9, 4),
        },
        "clarity_3class_std": {
            "unanimous_count": int(unanimous_3_std),
            "unanimous_pct": round(unanimous_3_std / len(valid_3) * 100, 2),
            "disagreement_count": int(len(valid_3) - unanimous_3_std),
            "fleiss_kappa": round(kappa_3, 4),
        },
        "per_annotator_3class": per_annotator_3,
        "a1_to_a2_clear_reply_ratio": round(
            per_annotator_3["annotator1"]["Clear Reply"] / max(per_annotator_3["annotator2"]["Clear Reply"], 1), 3
        ),
        "pairwise_3class": pairwise,
    }


def extract_case_studies(train_df: pd.DataFrame, dev_df: pd.DataFrame) -> dict:
    def pick(df: pd.DataFrame, idxs: list[int], split: str) -> list[dict]:
        rows = []
        for i in idxs:
            r = df.iloc[i]
            rows.append({
                "split": split,
                "row_idx": int(i),
                "president": r.get("president", ""),
                "date": r.get("date", ""),
                "question": r["question"],
                "answer_excerpt": r["interview_answer"][:360] + ("..." if len(r["interview_answer"]) > 360 else ""),
                "answer_words": len(words(r["interview_answer"])),
                "clarity_label": r.get("clarity_label", ""),
                "evasion_label": r.get("evasion_label", ""),
                "annotators": [r.get("annotator1", ""), r.get("annotator2", ""), r.get("annotator3", "")],
            })
        return rows

    return {
        "train_779_780_same_answer_diff_q": pick(train_df, [779, 780], "train"),
        "train_0_1_same_answer_diff_q": pick(train_df, [0, 1], "train"),
        "train_61_62_near_duplicate_q": pick(train_df, [61, 62], "train"),
        "dev_147_206_bush_i_already_have": pick(dev_df, [147, 206], "dev"),
        "dev_212_sometime_next_year": pick(dev_df, [212], "dev"),
        "dev_145_three_way_disagreement": pick(dev_df, [145], "dev"),
    }


def main() -> None:
    data_dir = Path("data")
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load("train", data_dir)
    dev_df = load("dev", data_dir)
    eval_df = load("eval", data_dir)

    result = {
        "hf_vs_csv": verify_hf_vs_csv(train_df, dev_df),
        "format_shifts": audit_format_shifts({"train": train_df, "dev": dev_df, "eval": eval_df}),
        "dev_annotators": audit_dev_annotators(dev_df),
    }
    cases = extract_case_studies(train_df, dev_df)

    (out_dir / "hf_and_format_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (out_dir / "case_studies.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    print("Saved hf_and_format_audit.json and case_studies.json")
    print("HF vs CSV:", json.dumps(result["hf_vs_csv"], indent=2))
    print("Dev annotators 3-class kappa:", result["dev_annotators"]["clarity_3class_std"])
    print("Eval format shift:", json.dumps(result["format_shifts"]["eval"], indent=2))


if __name__ == "__main__":
    main()
