#!/usr/bin/env python3
"""GPU-accelerated Deep EDA on RTX 3090 using BAAI/bge-base-en-v1.5:
1. Encode Question, Answer, and every Answer sentence for Train, Dev, and cleaned Eval.
2. Priority B (Evidence Position & Truncation Risk): locate best-matching sentence per QA,
   measure RoBERTa token offset vs 512-token cutoff, and export concrete >512 examples.
3. Same-Answer Different-Question semantic geometry on the 416 strict_mixed turns.
4. Embedding space separability (Silhouette, 5-NN, PCA+UMAP 2D coords).
5. B4 (BGE Emb + LR) and B4+ (TF-IDF + Basic + BGE Emb + SentSim + LR) on fixed URL 5-fold CV,
   with URL-clustered paired bootstrap 95% CI vs tfidf+basic and full turn diagnostics.
6. Subtask 2 (9-class Evasion) deep dive & 9-class URL 5-fold LR baseline vs Llama 70B (0.57).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import umap
from scipy.sparse import csr_matrix, hstack
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from clarity_baseline import BASE, FIN, MARKERS, features as baseline_features  # noqa: E402
from eda import LABELS, load, norm, words  # noqa: E402
from turn_diagnostics import annotate as annotate_turns, evaluate as evaluate_turn  # noqa: E402
from verify_hf_and_format_audit import strip_speaker_prefix  # noqa: E402

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(\[])")
MODEL_NAME = "BAAI/bge-base-en-v1.5"


def split_sentences_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Split text into non-empty sentences returning (sentence, start_char, end_char)."""
    if not text.strip():
        return [("", 0, 0)]
    spans = []
    start = 0
    for m in SENT_SPLIT_RE.finditer(text):
        end = m.start()
        seg = text[start:end].strip()
        if seg:
            spans.append((seg, start, end))
        start = m.end()
    tail = text[start:].strip()
    if tail:
        spans.append((tail, start, len(text)))
    return spans if spans else [(text.strip(), 0, len(text))]


def encode_texts(model: SentenceTransformer, texts: list[str], batch_size: int = 128) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def compute_sentence_evidence_stats(
    df: pd.DataFrame,
    q_emb: np.ndarray,
    a_emb: np.ndarray,
    model: SentenceTransformer,
    rob_tok,
) -> tuple[pd.DataFrame, list[dict]]:
    """Compute sentence-level similarity & RoBERTa token offsets for every row."""
    all_sents = []
    row_sent_slices = []
    row_spans = []
    for ans in df["interview_answer"].tolist():
        spans = split_sentences_with_spans(ans)
        s_idx = len(all_sents)
        all_sents.extend([sp[0] for sp in spans])
        e_idx = len(all_sents)
        row_sent_slices.append((s_idx, e_idx))
        row_spans.append(spans)

    sent_embs = encode_texts(model, all_sents, batch_size=256)

    q_tok_lens = [len(x) for x in rob_tok(df["question"].tolist(), add_special_tokens=False, truncation=False)["input_ids"]]
    a_encs = rob_tok(
        df["interview_answer"].tolist(),
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    trunc_encs = rob_tok(
        df["question"].tolist(),
        df["interview_answer"].tolist(),
        add_special_tokens=True,
        truncation="only_second",
        max_length=512,
        return_offsets_mapping=True,
    )

    rows_stats = []
    examples_after_512 = []

    for i in range(len(df)):
        s_idx, e_idx = row_sent_slices[i]
        s_mat = sent_embs[s_idx:e_idx]
        sims = s_mat @ q_emb[i]
        best_j = int(np.argmax(sims))
        n_sents = e_idx - s_idx

        spans = row_spans[i]
        best_sent, char_start, char_end = spans[best_j]

        # Map character offset to RoBERTa pair token index ([CLS] Q [SEP] [SEP] A [SEP])
        a_offsets = a_encs["offset_mapping"][i]
        a_tok_len = len(a_offsets)
        pair_tok_len = q_tok_lens[i] + a_tok_len + 4

        best_a_tok_start = a_tok_len
        best_a_tok_end = a_tok_len
        for t_idx, (cs, ce) in enumerate(a_offsets):
            if ce > char_start and cs < char_end:
                if best_a_tok_start == a_tok_len:
                    best_a_tok_start = t_idx
                best_a_tok_end = t_idx + 1

        pair_prefix = q_tok_lens[i] + 3
        best_pair_tok_start = pair_prefix + best_a_tok_start
        best_pair_tok_end = pair_prefix + best_a_tok_end

        # Exact truncation="only_second", max_length=512 retention status using sequence_ids
        seq_ids = trunc_encs.sequence_ids(i)
        t_offsets = trunc_encs["offset_mapping"][i]
        kept_a_offsets = [off for sid, off in zip(seq_ids, t_offsets) if sid == 1 and off != (0, 0)]
        max_kept_char = max((ce for _, ce in kept_a_offsets), default=0)
        if char_end <= max_kept_char:
            trunc_status = "fully_retained"
        elif char_start < max_kept_char:
            trunc_status = "partially_truncated"
        else:
            trunc_status = "fully_truncated"

        cos_qa = float(q_emb[i] @ a_emb[i])
        max_sim = float(sims[best_j])
        mean_sim = float(np.mean(sims))
        first_sim = float(sims[0])
        last_sim = float(sims[-1])
        rel_pos = float(best_j / max(n_sents - 1, 1))

        exceeds_512 = pair_tok_len > 512
        best_starts_after_512 = best_pair_tok_start >= 512

        rows_stats.append({
            "cos_qa": cos_qa,
            "max_sent_sim": max_sim,
            "mean_sent_sim": mean_sim,
            "first_sent_sim": first_sim,
            "last_sent_sim": last_sim,
            "best_sent_idx": best_j,
            "n_sents": n_sents,
            "best_sent_rel_pos": rel_pos,
            "pair_tok_len": pair_tok_len,
            "best_pair_tok_start": best_pair_tok_start,
            "best_pair_tok_end": best_pair_tok_end,
            "exceeds_512": exceeds_512,
            "best_starts_after_512": best_starts_after_512,
            "trunc_status_512": trunc_status,
        })

        if exceeds_512 and best_starts_after_512 and len(examples_after_512) < 8:
            examples_after_512.append({
                "row_idx": int(i),
                "clarity_label": df.iloc[i].get("clarity_label", ""),
                "evasion_label": df.iloc[i].get("evasion_label", ""),
                "pair_tok_len": int(pair_tok_len),
                "best_pair_tok_start": int(best_pair_tok_start),
                "best_sent_idx": int(best_j),
                "n_sents": int(n_sents),
                "max_sent_sim": round(max_sim, 4),
                "first_sent_sim": round(first_sim, 4),
                "question": df.iloc[i]["question"],
                "best_sentence": best_sent[:300] + ("..." if len(best_sent) > 300 else ""),
            })

    return pd.DataFrame(rows_stats), examples_after_512


def paired_url_bootstrap(
    y: np.ndarray, groups: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, labels: list[str]
) -> dict:
    codes, urls = pd.factorize(groups, sort=True)
    n = len(urls)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=5000)
    weights = np.vstack([np.ones(n), counts])
    scores = {}
    for key, guess in [("a", pred_a), ("b", pred_b)]:
        per_label = []
        for label in labels:
            truth, pred = (y == label), (guess == label)
            tp = weights @ np.bincount(codes, weights=truth & pred, minlength=n)
            denom = weights @ np.bincount(codes, weights=truth.astype(int) + pred, minlength=n)
            per_label.append(2 * tp / np.maximum(denom, 1))
        scores[key] = np.mean(per_label, axis=0)
    diff = scores["a"] - scores["b"]
    lo, hi = np.quantile(diff[1:], [0.025, 0.975])
    return {"delta": round(float(diff[0]), 5), "lower95": round(float(lo), 5), "upper95": round(float(hi), 5)}


@threadpool_limits.wrap(limits=1)
def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for gpu_embedding_eda.py"
    device = "cuda"
    print(f"Using GPU: {torch.cuda.get_device_name(0)} | Model: {MODEL_NAME}", flush=True)

    data_dir = Path("data")
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load("train", data_dir)
    dev_raw = load("dev", data_dir)
    eval_raw = load("eval", data_dir)
    eval_clean = eval_raw.copy()
    eval_clean["interview_answer"] = eval_clean["interview_answer"].map(strip_speaker_prefix)

    train_turns = annotate_turns(train_raw, labeled=True)
    dev_turns = annotate_turns(dev_raw, labeled=True)

    st_model = SentenceTransformer(MODEL_NAME, device=device, model_kwargs={"torch_dtype": torch.float16})
    rob_tok = AutoTokenizer.from_pretrained("roberta-base", use_fast=True)

    # Encode Train, Dev, Eval
    splits = {"train": train_raw, "dev": dev_raw, "eval_clean": eval_clean}
    embs = {}
    sent_stats = {}
    trunc_examples = {}

    for sname, df in splits.items():
        print(f"Encoding {sname} ({len(df)} rows)...", flush=True)
        q_e = encode_texts(st_model, df["question"].tolist(), batch_size=128)
        a_e = encode_texts(st_model, df["interview_answer"].tolist(), batch_size=128)
        embs[sname] = (q_e, a_e)
        st_df, ex = compute_sentence_evidence_stats(df, q_e, a_e, st_model, rob_tok)
        sent_stats[sname] = st_df
        trunc_examples[sname] = ex

    # 1. Priority B: Evidence Position & Truncation Risk
    trunc_summary = {}
    for sname, st_df in sent_stats.items():
        gt512 = st_df["exceeds_512"]
        after512 = st_df["best_starts_after_512"]
        ts_gt = st_df.loc[gt512, "trunc_status_512"].value_counts().to_dict()
        entry = {
            "total_rows": int(len(st_df)),
            "gt_512_rows": int(gt512.sum()),
            "gt_512_pct": round(float(gt512.mean() * 100), 2),
            "best_sent_after_512_among_all_pct": round(float((gt512 & after512).mean() * 100), 2),
            "best_sent_after_512_among_gt512_pct": round(float(after512[gt512].mean() * 100), 2) if gt512.any() else 0.0,
            "only_second_512_candidate_status_among_gt512": {
                "fully_retained": int(ts_gt.get("fully_retained", 0)),
                "partially_truncated": int(ts_gt.get("partially_truncated", 0)),
                "fully_truncated": int(ts_gt.get("fully_truncated", 0)),
            },
            "best_sent_rel_pos_median": round(float(st_df["best_sent_rel_pos"].median()), 4),
            "best_sent_rel_pos_mean": round(float(st_df["best_sent_rel_pos"].mean()), 4),
        }
        if sname in ("train", "dev"):
            df_ref = train_turns if sname == "train" else dev_turns
            by_cl = {}
            for lbl in LABELS:
                m = (df_ref["clarity_label"] == lbl).to_numpy()
                m_gt = m & gt512.to_numpy()
                by_cl[lbl] = {
                    "gt_512_rows": int(m_gt.sum()),
                    "best_after_512_among_gt512_pct": round(float(after512.to_numpy()[m_gt].mean() * 100), 2) if m_gt.any() else 0.0,
                }
            entry["by_clarity"] = by_cl
        trunc_summary[sname] = entry

    # 2. Same-Answer Different-Question semantic geometry on Train 416 strict_mixed turns
    tr_st = sent_stats["train"].copy()
    tr_st["turn_key"] = train_turns["turn_key"]
    tr_st["clarity_label"] = train_turns["clarity_label"]
    tr_st["strict_mixed"] = train_turns["strict_mixed"]

    mixed_sub = tr_st[tr_st["strict_mixed"]]
    clear_cos, ambiv_cos = [], []
    clear_max, ambiv_max = [], []
    for _, grp in mixed_sub.groupby("turn_key"):
        c_rows = grp[grp["clarity_label"] == "Clear Reply"]
        a_rows = grp[grp["clarity_label"] == "Ambivalent"]
        if len(c_rows) > 0 and len(a_rows) > 0:
            clear_cos.append(float(c_rows["cos_qa"].mean()))
            ambiv_cos.append(float(a_rows["cos_qa"].mean()))
            clear_max.append(float(c_rows["max_sent_sim"].mean()))
            ambiv_max.append(float(a_rows["max_sent_sim"].mean()))

    w_cos = wilcoxon(clear_cos, ambiv_cos, alternative="greater")
    w_max = wilcoxon(clear_max, ambiv_max, alternative="greater")
    same_ans_geo = {
        "n_clear_vs_ambiv_turns": len(clear_cos),
        "cos_qa_clear_gt_ambiv_pct": round(float(np.mean(np.array(clear_cos) > np.array(ambiv_cos)) * 100), 2),
        "cos_qa_clear_mean": round(float(np.mean(clear_cos)), 4),
        "cos_qa_ambiv_mean": round(float(np.mean(ambiv_cos)), 4),
        "cos_qa_wilcoxon_p": float(w_cos.pvalue),
        "max_sent_sim_clear_gt_ambiv_pct": round(float(np.mean(np.array(clear_max) > np.array(ambiv_max)) * 100), 2),
        "max_sent_sim_clear_mean": round(float(np.mean(clear_max)), 4),
        "max_sent_sim_ambiv_mean": round(float(np.mean(ambiv_max)), 4),
        "max_sent_sim_wilcoxon_p": float(w_max.pvalue),
    }

    # 3. Embedding Space Separability & UMAP (Train)
    q_tr, a_tr = embs["train"]
    qa_inter = np.hstack([q_tr, a_tr, np.abs(q_tr - a_tr), q_tr * a_tr])
    sim_feats = sent_stats["train"][["cos_qa", "max_sent_sim", "mean_sent_sim", "first_sent_sim", "last_sent_sim", "best_sent_rel_pos"]].to_numpy()
    y_cl = train_raw["clarity_label"].to_numpy()
    y_ev = train_raw["evasion_label"].to_numpy()

    pca50 = PCA(n_components=50, random_state=42).fit_transform(qa_inter)
    reducer = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.15, metric="cosine", random_state=42)
    coords = reducer.fit_transform(pca50)

    pd.DataFrame({
        "row_idx": np.arange(len(train_raw)),
        "umap1": np.round(coords[:, 0], 4),
        "umap2": np.round(coords[:, 1], 4),
        "clarity_label": y_cl,
        "evasion_label": y_ev,
    }).to_csv(out_dir / "umap_coords.csv", index=False)

    sil_3 = float(silhouette_score(pca50, y_cl, metric="cosine"))
    sil_9 = float(silhouette_score(pca50, y_ev, metric="cosine"))
    knn_acc = float(KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(pca50, y_cl).score(pca50, y_cl))

    # 4. B4 (bge_emb) & B4+ (tfidf+basic+bge_emb+sent_sim) on fixed URL 5-fold CV
    groups = train_raw["url"].map(norm).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    x_basic = pd.DataFrame(
        [baseline_features(q, a) for q, a in zip(train_raw["question"], train_raw["interview_answer"])],
        columns=BASE + FIN + MARKERS,
    )[BASE]

    oof_b3 = np.full(len(train_raw), "", dtype=object)
    oof_b4 = np.full(len(train_raw), "", dtype=object)
    oof_b4p = np.full(len(train_raw), "", dtype=object)
    folds = np.full(len(train_raw), -1, dtype=int)

    # Also 9-class Evasion URL 5-fold LR (TF-IDF vs BGE)
    ev_labels = sorted(train_raw["evasion_label"].unique().tolist())
    oof_ev_tfidf = np.full(len(train_raw), "", dtype=object)
    oof_ev_bge = np.full(len(train_raw), "", dtype=object)

    for fold_idx, (tr, va) in enumerate(splitter.split(train_raw, y_cl, groups), 1):
        print(f"Fitting CV fold {fold_idx}/5...", flush=True)
        folds[va] = fold_idx
        q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_raw["question"].iloc[tr])
        a_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_raw["interview_answer"].iloc[tr])
        X_tfidf = hstack([q_vec.transform(train_raw["question"]), a_vec.transform(train_raw["interview_answer"])], format="csr")
        X_num = csr_matrix(StandardScaler().fit(x_basic.iloc[tr]).transform(x_basic))
        X_b3 = hstack([X_tfidf, X_num], format="csr")

        X_bge_raw = np.hstack([qa_inter, sim_feats])
        X_bge = StandardScaler().fit(X_bge_raw[tr]).transform(X_bge_raw)
        X_b4p = hstack([X_b3, csr_matrix(X_bge)], format="csr")

        for name, X, oof_arr in [("b3", X_b3, oof_b3), ("b4", X_bge, oof_b4), ("b4p", X_b4p, oof_b4p)]:
            if name == "b3":
                clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight="balanced")
            else:
                clf = LogisticRegression(C=0.25, solver="lbfgs", max_iter=500, tol=1e-3, class_weight="balanced")
            clf.fit(X[tr], y_cl[tr])
            oof_arr[va] = clf.predict(X[va])

        # 9-class Evasion
        clf_ev1 = LogisticRegression(C=1.0, solver="lbfgs", max_iter=400, tol=1e-3, class_weight="balanced").fit(X_tfidf[tr], y_ev[tr])
        oof_ev_tfidf[va] = clf_ev1.predict(X_tfidf[va])
        clf_ev2 = LogisticRegression(C=0.25, solver="lbfgs", max_iter=400, tol=1e-3, class_weight="balanced").fit(X_bge[tr], y_ev[tr])
        oof_ev_bge[va] = clf_ev2.predict(X_bge[va])

    oof_df = pd.DataFrame({
        "row": np.arange(len(train_raw)),
        "fold": folds,
        "gold": y_cl,
        "tfidf+basic": oof_b3,
        "bge_emb": oof_b4,
        "tfidf+basic+bge": oof_b4p,
    })

    b_models = {}
    for mname in ["tfidf+basic", "bge_emb", "tfidf+basic+bge"]:
        pred = oof_df[mname].to_numpy()
        pf1 = f1_score(y_cl, pred, labels=LABELS, average=None, zero_division=0)
        tm = evaluate_turn(train_turns, oof_df, "strict_mixed", mname)
        ts = evaluate_turn(train_turns, oof_df, "strict_same", mname)
        b_models[mname] = {
            "macro_f1": round(float(pf1.mean()), 5),
            "per_class_f1": {l: round(float(v), 5) for l, v in zip(LABELS, pf1)},
            "confusion_matrix": confusion_matrix(y_cl, pred, labels=LABELS).tolist(),
            "strict_mixed_416_exact_rate": round(tm["exact_rate"], 4),
            "strict_mixed_416_align_delta": round(tm["alignment_delta"], 4),
            "strict_same_480_false_div_rate": round(ts["varied_turns"] / ts["turns"], 4),
        }

    boot_b4_vs_b3 = paired_url_bootstrap(y_cl, groups, oof_b4, oof_b3, LABELS)
    boot_b4p_vs_b3 = paired_url_bootstrap(y_cl, groups, oof_b4p, oof_b3, LABELS)

    # 5. Subtask 2 (9-class Evasion) table
    tr_ev_df = train_raw.copy()
    tr_ev_df["a_words"] = tr_ev_df["interview_answer"].map(lambda s: len(words(s)))
    tr_ev_df["pair_tok_len"] = sent_stats["train"]["pair_tok_len"]
    tr_ev_df["exceeds_512"] = sent_stats["train"]["exceeds_512"]
    tr_ev_df["cos_qa"] = sent_stats["train"]["cos_qa"]
    tr_ev_df["max_sent_sim"] = sent_stats["train"]["max_sent_sim"]
    tr_ev_df["best_sent_rel_pos"] = sent_stats["train"]["best_sent_rel_pos"]

    ev_rows = []
    for ev in ev_labels:
        sub = tr_ev_df[tr_ev_df["evasion_label"] == ev]
        ev_rows.append({
            "evasion_label": ev,
            "clarity_label": sub["clarity_label"].mode().iat[0],
            "count": int(len(sub)),
            "pct": round(len(sub) / len(tr_ev_df) * 100, 2),
            "median_a_words": float(sub["a_words"].median()),
            "median_roberta_toks": float(sub["pair_tok_len"].median()),
            "gt_512_pct": round(float(sub["exceeds_512"].mean() * 100), 2),
            "mean_cos_qa": round(float(sub["cos_qa"].mean()), 4),
            "mean_max_sent_sim": round(float(sub["max_sent_sim"].mean()), 4),
            "mean_best_rel_pos": round(float(sub["best_sent_rel_pos"].mean()), 4),
        })
    ev_tbl = pd.DataFrame(ev_rows).sort_values("count", ascending=False)
    ev_tbl.to_csv(out_dir / "evasion_9class_stats.csv", index=False)

    ev_9_f1_tfidf = float(f1_score(y_ev, oof_ev_tfidf, labels=ev_labels, average="macro", zero_division=0))
    ev_9_f1_bge = float(f1_score(y_ev, oof_ev_bge, labels=ev_labels, average="macro", zero_division=0))

    summary = {
        "model_name": MODEL_NAME,
        "truncation_evidence_risk": trunc_summary,
        "examples_best_evidence_after_512": trunc_examples["train"][:5],
        "same_answer_diff_q_geometry": same_ans_geo,
        "embedding_separability": {
            "silhouette_3class_clarity": round(sil_3, 4),
            "silhouette_9class_evasion": round(sil_9, 4),
            "train_5nn_clarity_acc": round(knn_acc, 4),
        },
        "clarity_cv_models": b_models,
        "paired_bootstrap_vs_tfidf_basic": {
            "bge_emb_vs_tfidf_basic": boot_b4_vs_b3,
            "tfidf_basic_bge_vs_tfidf_basic": boot_b4p_vs_b3,
        },
        "subtask2_evasion_cv": {
            "tfidf_lr_9class_macro_f1": round(ev_9_f1_tfidf, 4),
            "bge_emb_lr_9class_macro_f1": round(ev_9_f1_bge, 4),
            "official_llama70b_macro_f1": 0.57,
        },
    }
    (out_dir / "gpu_embedding_eda.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n=== Priority B: Evidence Position & >512 Truncation Risk ===")
    print(json.dumps(trunc_summary, indent=2))
    print("\n=== Same-Answer Diff-Question Geometry (416 strict_mixed) ===")
    print(json.dumps(same_ans_geo, indent=2))
    print("\n=== B4 / B4+ Clarity URL 5-fold CV ===")
    print(json.dumps(b_models, indent=2))
    print("Bootstrap vs tfidf+basic:", summary["paired_bootstrap_vs_tfidf_basic"])
    print("Subtask 2 9-class CV:", summary["subtask2_evasion_cv"])


if __name__ == "__main__":
    main()
