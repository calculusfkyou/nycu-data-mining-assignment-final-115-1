#!/usr/bin/env python3
"""Priority A ablation ladder, validation split-leakage experiment (Random vs Turn vs URL),
duplicate/conflict sensitivity analysis, and Modeling Team Handoff artifacts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from clarity_baseline import BASE, FIN, MARKERS, features as baseline_features  # noqa: E402
from eda import LABELS, load, norm  # noqa: E402
from turn_diagnostics import annotate as annotate_turns, evaluate as evaluate_turn  # noqa: E402
from verify_hf_and_format_audit import SPEAKER_PREFIX_RE  # noqa: E402


def paired_url_bootstrap(
    y: np.ndarray, groups: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict:
    """Resample whole interviews with replacement (5,000x, seed=42) on fixed OOF predictions."""
    codes, urls = pd.factorize(groups, sort=True)
    n = len(urls)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=5000)
    weights = np.vstack([np.ones(n), counts])
    scores = {}
    for key, guess in [("a", pred_a), ("b", pred_b)]:
        per_label = []
        for label in LABELS:
            truth, pred = (y == label), (guess == label)
            tp = weights @ np.bincount(codes, weights=truth & pred, minlength=n)
            denom = weights @ np.bincount(codes, weights=truth.astype(int) + pred, minlength=n)
            per_label.append(2 * tp / np.maximum(denom, 1))
        scores[key] = np.mean(per_label, axis=0)
    diff = scores["a"] - scores["b"]
    lo, hi = np.quantile(diff[1:], [0.025, 0.975])
    return {"delta": round(float(diff[0]), 5), "lower95": round(float(lo), 5), "upper95": round(float(hi), 5)}


def eval_predictions(y: np.ndarray, pred: np.ndarray) -> dict:
    per_f1 = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)
    return {
        "macro_f1": round(float(per_f1.mean()), 5),
        "accuracy": round(float((y == pred).mean()), 5),
        "per_class_f1": {lbl: round(float(val), 5) for lbl, val in zip(LABELS, per_f1)},
        "confusion_matrix": cm.tolist(),
    }


def run_priority_a_ablation(train_df: pd.DataFrame, turn_df: pd.DataFrame) -> tuple[dict, pd.DataFrame, np.ndarray]:
    y = train_df["clarity_label"].to_numpy()
    groups = train_df["url"].map(norm).to_numpy()

    x_all = pd.DataFrame(
        [baseline_features(q, a) for q, a in zip(train_df["question"], train_df["interview_answer"])],
        columns=BASE + FIN + MARKERS,
    )
    len_cols = BASE[:3]
    ov_cols = BASE[3:]

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.full(len(y), -1, dtype=int)
    oof: dict[str, np.ndarray] = {}

    for fold_idx, (tr, va) in enumerate(splitter.split(train_df, y, groups), 1):
        assert not set(groups[tr]).intersection(groups[va])
        folds[va] = fold_idx

        q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["question"].iloc[tr])
        a_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["interview_answer"].iloc[tr])
        Xq = q_vec.transform(train_df["question"])
        Xa = a_vec.transform(train_df["interview_answer"])
        Xqa = hstack([Xq, Xa], format="csr")

        sc_len = StandardScaler().fit(x_all[len_cols].iloc[tr])
        X_len = csr_matrix(sc_len.transform(x_all[len_cols]))

        sc_ov = StandardScaler().fit(x_all[ov_cols].iloc[tr])
        X_ov = csr_matrix(sc_ov.transform(x_all[ov_cols]))

        sc_basic = StandardScaler().fit(x_all[BASE].iloc[tr])
        X_basic = csr_matrix(sc_basic.transform(x_all[BASE]))

        sc_all = StandardScaler().fit(x_all.iloc[tr])
        X_adapted = csr_matrix(sc_all.transform(x_all))

        designs = {
            "q_only_tfidf": Xq,
            "a_only_tfidf": Xa,
            "qa_tfidf": Xqa,
            "length_only": X_len,
            "overlap_only": X_ov,
            "basic_len_ov": X_basic,
            "tfidf+length": hstack([Xqa, X_len], format="csr"),
            "tfidf+overlap": hstack([Xqa, X_ov], format="csr"),
            "tfidf+basic": hstack([Xqa, X_basic], format="csr"),
            "tfidf+adapted": hstack([Xqa, X_adapted], format="csr"),
        }

        maj_label = pd.Series(y[tr]).mode().iat[0]
        oof.setdefault("majority", np.full(len(y), "", dtype=object))[va] = maj_label

        for name, X in designs.items():
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            oof.setdefault(name, np.full(len(y), "", dtype=object))[va] = clf.predict(X[va])

    oof_df = pd.DataFrame({"row": np.arange(len(y)), "fold": folds, "gold": y, **oof})
    results = {}
    rows_table = []
    for model_name in oof:
        metrics = eval_predictions(y, oof[model_name])
        t_mixed = evaluate_turn(turn_df, oof_df, "strict_mixed", model_name)
        t_two = evaluate_turn(turn_df, oof_df, "strict_mixed_two", model_name)
        t_same = evaluate_turn(turn_df, oof_df, "strict_same", model_name)
        false_div_rate = t_same["varied_turns"] / t_same["turns"]
        results[model_name] = {
            **metrics,
            "strict_mixed_416": {
                "exact_turns": t_mixed["exact_turns"],
                "exact_rate": round(t_mixed["exact_rate"], 4),
                "constant_turns": t_mixed["constant_turns"],
                "row_acc": round(t_mixed["row_acc"], 4),
                "alignment_delta": round(t_mixed["alignment_delta"], 4),
            },
            "strict_mixed_two_266": {
                "exact_turns": t_two["exact_turns"],
                "exact_rate": round(t_two["exact_rate"], 4),
            },
            "strict_same_480": {
                "exact_turns": t_same["exact_turns"],
                "exact_rate": round(t_same["exact_rate"], 4),
                "false_divergence_turns": t_same["varied_turns"],
                "false_divergence_rate": round(false_div_rate, 4),
            },
        }
        rows_table.append({
            "model": model_name,
            "macro_f1": metrics["macro_f1"],
            "clear_reply_f1": metrics["per_class_f1"]["Clear Reply"],
            "ambivalent_f1": metrics["per_class_f1"]["Ambivalent"],
            "non_reply_f1": metrics["per_class_f1"]["Clear Non-Reply"],
            "mixed416_exact_rate": round(t_mixed["exact_rate"], 4),
            "mixed416_constant_turns": t_mixed["constant_turns"],
            "mixed416_align_delta": round(t_mixed["alignment_delta"], 4),
            "mixed266_exact_rate": round(t_two["exact_rate"], 4),
            "same480_false_div_rate": round(false_div_rate, 4),
        })

    return results, pd.DataFrame(rows_table), folds, oof_df


def run_split_leakage_experiment(train_df: pd.DataFrame, turn_df: pd.DataFrame) -> dict:
    """Compare Random Stratified vs Group by Turn vs Group by URL across 3 seeds."""
    y = train_df["clarity_label"].to_numpy()
    turn_keys = turn_df["turn_key"].to_numpy()
    url_keys = turn_df["url_key"].to_numpy()
    strict_same_mask = turn_df["strict_same"].to_numpy()
    strict_mixed_mask = turn_df["strict_mixed"].to_numpy()

    seeds = [42, 43, 44]
    out = {}
    for scheme in ["random_stratified", "group_by_turn", "group_by_url"]:
        seed_metrics = []
        for seed in seeds:
            if scheme == "random_stratified":
                splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                splits = list(splitter.split(train_df, y))
            elif scheme == "group_by_turn":
                splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                splits = list(splitter.split(train_df, y, turn_keys))
            else:
                splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
                splits = list(splitter.split(train_df, y, url_keys))

            oof_pred = np.full(len(y), "", dtype=object)
            leaked_turn_rows = 0
            leaked_url_rows = 0
            for tr, va in splits:
                tr_turns = set(turn_keys[tr])
                tr_urls = set(url_keys[tr])
                leaked_turn_rows += sum(t in tr_turns for t in turn_keys[va])
                leaked_url_rows += sum(u in tr_urls for u in url_keys[va])

                q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["question"].iloc[tr])
                a_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["interview_answer"].iloc[tr])
                X = hstack([q_vec.transform(train_df["question"]), a_vec.transform(train_df["interview_answer"])], format="csr")
                clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight="balanced")
                clf.fit(X[tr], y[tr])
                oof_pred[va] = clf.predict(X[va])

            m_f1 = float(f1_score(y, oof_pred, labels=LABELS, average="macro", zero_division=0))
            same_acc = float((y[strict_same_mask] == oof_pred[strict_same_mask]).mean())
            mixed_acc = float((y[strict_mixed_mask] == oof_pred[strict_mixed_mask]).mean())
            seed_metrics.append({
                "seed": seed,
                "macro_f1": m_f1,
                "strict_same_acc": same_acc,
                "strict_mixed_acc": mixed_acc,
                "val_turn_overlap_pct": leaked_turn_rows / len(y) * 100.0,
                "val_url_overlap_pct": leaked_url_rows / len(y) * 100.0,
            })

        out[scheme] = {
            "macro_f1_mean": round(float(np.mean([m["macro_f1"] for m in seed_metrics])), 4),
            "macro_f1_std": round(float(np.std([m["macro_f1"] for m in seed_metrics])), 4),
            "strict_same_acc_mean": round(float(np.mean([m["strict_same_acc"] for m in seed_metrics])) * 100, 2),
            "strict_mixed_acc_mean": round(float(np.mean([m["strict_mixed_acc"] for m in seed_metrics])) * 100, 2),
            "val_turn_overlap_pct_mean": round(float(np.mean([m["val_turn_overlap_pct"] for m in seed_metrics])), 2),
            "val_url_overlap_pct_mean": round(float(np.mean([m["val_url_overlap_pct"] for m in seed_metrics])), 2),
            "per_seed": seed_metrics,
        }
    return out


def run_sensitivity_analysis(train_df: pd.DataFrame, turn_df: pd.DataFrame) -> dict:
    """Check impact of deduplicating 76 duplicate QA rows and removing 16 conflicting QA groups."""
    x_all = pd.DataFrame(
        [baseline_features(q, a) for q, a in zip(train_df["question"], train_df["interview_answer"])],
        columns=BASE + FIN + MARKERS,
    )
    pair_keys = turn_df["pair_key"]
    conflict_pairs = set(
        turn_df.groupby("pair_key")["clarity_label"].nunique().pipe(lambda s: s[s > 1]).index
    )

    configs = {
        "full_3448": np.ones(len(train_df), dtype=bool),
        "dedup_qa_keep_first": ~pair_keys.duplicated(keep="first").to_numpy(),
        "drop_16_conflict_groups": ~pair_keys.isin(conflict_pairs).to_numpy(),
    }

    out = {}
    for cname, mask in configs.items():
        sub = train_df.loc[mask].reset_index(drop=True)
        sub_x = x_all.loc[mask, BASE].reset_index(drop=True)
        y = sub["clarity_label"].to_numpy()
        groups = sub["url"].map(norm).to_numpy()
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        oof_pred = np.full(len(y), "", dtype=object)
        for tr, va in splitter.split(sub, y, groups):
            q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(sub["question"].iloc[tr])
            a_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(sub["interview_answer"].iloc[tr])
            X_txt = hstack([q_vec.transform(sub["question"]), a_vec.transform(sub["interview_answer"])], format="csr")
            X_num = csr_matrix(StandardScaler().fit(sub_x.iloc[tr]).transform(sub_x))
            X = hstack([X_txt, X_num], format="csr")
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            oof_pred[va] = clf.predict(X[va])
        out[cname] = {
            "rows": int(len(sub)),
            "urls": int(len(set(groups))),
            **eval_predictions(y, oof_pred),
        }
    return out


def save_modeling_handoff(train_df: pd.DataFrame, folds: np.ndarray) -> None:
    handoff_dir = Path("outputs/handoff")
    handoff_dir.mkdir(parents=True, exist_ok=True)

    url_keys = train_df["url"].map(norm)
    url_ids, _ = pd.factorize(url_keys, sort=True)
    fold_df = pd.DataFrame({
        "row_idx": np.arange(len(train_df)),
        "fold": folds,
        "url_group_id": url_ids,
    })
    assert fold_df.groupby("url_group_id")["fold"].nunique().max() == 1
    fold_df.to_csv(handoff_dir / "folds_url_5fold.csv", index=False)

    whitelist = {
        "task": "SemEval-2026 Task 6 CLARITY (Subtask 1: 3-class Clarity; Subtask 2: 9-class Evasion)",
        "primary_metric": "Macro-F1 (pooled OOF across 5 URL-grouped folds + official Dev 308)",
        "official_baseline_reference": {
            "model": "Llama 70B (official paper baseline)",
            "task1_clarity_macro_f1": 0.82,
            "task2_evasion_macro_f1": 0.57,
        },
        "allowed_model_inputs": {
            "primary": ["question", "interview_answer"],
            "optional_context": ["interview_question"],
            "note": "Never drop 'question' or replace it with 'interview_question', because multi-question turns share identical interview_question & interview_answer.",
        },
        "forbidden_leakage_or_shift_columns": {
            "label_leakage": [
                "clarity_label",
                "evasion_label",
                "annotator1",
                "annotator2",
                "annotator3",
                "gpt3.5_prediction",
                "gpt3.5_summary",
            ],
            "metadata_or_split_leakage": ["url", "index", "date", "president", "title"],
            "cross_split_semantic_drift": [
                "question_order (Train/Dev=1..73 interview-level; Eval=0..2 turn-level)",
                "multiple_questions (Train has only 86 True vs 2,284 actual multi-question turn rows)",
            ],
        },
        "eval_preprocessing_required": {
            "speaker_prefix_regex": SPEAKER_PREFIX_RE.pattern,
            "whitespace_normalization": "Replace \\r\\n with single space; strip leading speaker prefix once before tokenization/inference (237/237 Eval rows matched).",
        },
        "validation_protocol": {
            "cv_file": "outputs/handoff/folds_url_5fold.csv",
            "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) grouped by normalized URL",
            "diagnostic_slices": [
                "strict_mixed (416 turns, 1,049 rows): report exact_turn_rate, constant_turns, row_acc, alignment_delta",
                "strict_mixed_two (266 turns, 532 rows): report exact_turn_rate",
                "strict_same (480 turns, 1,107 rows): report false_divergence_rate (varied_turns / 480)",
            ],
        },
        "recommended_controlled_experiments": [
            "Experiment A (Cross-Encoder Baseline): Fine-tuned Cross-Encoder on fixed URL 5-fold CV (roberta-base completed: 0.5346 OOF / 0.5641 Dev, 92.5% failed-constant on mixed turns).",
            "Experiment B (Highest Priority — Same-Answer Different-Question Pairwise Training): Cross-Encoder + pairwise loss L = L_CE + lambda * L_pair with strict_same turns as control.",
            "Experiment C (Question Information-Type Ablation): Cross-Encoder + question info-type features/prompting (Time, Quantity, Reason, Method, Yes/No, Entity) to test whether it reduces errors on ~19%-24% error buckets.",
            "Experiment D (Full Integration): Cross-Encoder + pairwise training + info-type; long-answer sentence selection / sliding-window pooling deferred until after A/B results.",
        ],
    }
    (handoff_dir / "column_whitelist.json").write_text(json.dumps(whitelist, indent=2, ensure_ascii=False))


@threadpool_limits.wrap(limits=1)
def main() -> None:
    data_dir = Path("data")
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load("train", data_dir)
    turn_df = annotate_turns(train_df, labeled=True)

    ablation_res, ablation_tbl, folds, oof_df = run_priority_a_ablation(train_df, turn_df)
    groups = train_df["url"].map(norm).to_numpy()
    y = train_df["clarity_label"].to_numpy()
    boot_contrasts = {
        "tfidf_basic_vs_a_only_tfidf": paired_url_bootstrap(y, groups, oof_df["tfidf+basic"].to_numpy(), oof_df["a_only_tfidf"].to_numpy()),
        "tfidf_basic_vs_qa_tfidf": paired_url_bootstrap(y, groups, oof_df["tfidf+basic"].to_numpy(), oof_df["qa_tfidf"].to_numpy()),
        "tfidf_adapted_vs_tfidf_basic": paired_url_bootstrap(y, groups, oof_df["tfidf+adapted"].to_numpy(), oof_df["tfidf+basic"].to_numpy()),
    }
    split_res = run_split_leakage_experiment(train_df, turn_df)
    sens_res = run_sensitivity_analysis(train_df, turn_df)
    save_modeling_handoff(train_df, folds)

    full = {
        "priority_a_ablation": ablation_res,
        "paired_url_bootstrap_5000": boot_contrasts,
        "split_leakage_3seeds": split_res,
        "sensitivity_analysis": sens_res,
    }
    (out_dir / "ablation_and_splits.json").write_text(json.dumps(full, indent=2, ensure_ascii=False))
    ablation_tbl.to_csv(out_dir / "ablation_table.csv", index=False)

    print("=== Priority A Ablation (URL 5-fold OOF) ===")
    print(ablation_tbl.to_string(index=False))
    print("\n=== Split Leakage (3 seeds mean) ===")
    for k, v in split_res.items():
        print(f"  {k:20s}: Macro-F1={v['macro_f1_mean']:.4f}±{v['macro_f1_std']:.4f}, "
              f"same_acc={v['strict_same_acc_mean']:.1f}%, mixed_acc={v['strict_mixed_acc_mean']:.1f}%, "
              f"turn_overlap={v['val_turn_overlap_pct_mean']:.1f}%")
    print("\n=== Sensitivity Analysis (tfidf+basic) ===")
    for k, v in sens_res.items():
        print(f"  {k:26s}: rows={v['rows']}, Macro-F1={v['macro_f1']:.5f}")


if __name__ == "__main__":
    main()
