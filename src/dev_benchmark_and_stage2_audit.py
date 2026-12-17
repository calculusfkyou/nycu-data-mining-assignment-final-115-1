#!/usr/bin/env python3
"""P1–P3: Download & SHA-verify pinned public Dev predictions (CSE-UOI & CLaC-Lab),
fit local baselines on full Train (3,448) to evaluate once on Dev (308) with a unified
evaluator, and perform deep CSE-UOI Stage 1 -> Stage 2 transition, DCG, paired URL
bootstrap, error stratification, and case-study audits.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
from clarity_baseline import BASE, FIN, MARKERS, features as baseline_features  # noqa: E402
from eda import LABELS, load, norm  # noqa: E402
from turn_diagnostics import annotate as annotate_turns  # noqa: E402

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

CSE_COMMIT = "5d62a9b5cc865027588fed1ecddf484b4bf05190"
CLAC_COMMIT = "ba1349ba4d711da36c158fe6875aa7c8360b3ef6"


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_cached(url: str, dest: Path) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "NYCU-DM-EDA/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            dest.write_bytes(r.read())
    return dest.read_bytes()


def resolve_clac_glob(pattern: str, expected_prefix: str, cache_dir: Path) -> tuple[str, str]:
    tree_path = cache_dir / "clac_tree.json"
    tree_url = f"https://api.github.com/repos/CLaC-Lab/SemEval-2026-task6-CLARITY/git/trees/{CLAC_COMMIT}?recursive=1"
    tree_data = json.loads(fetch_cached(tree_url, tree_path).decode("utf-8"))
    matches = [item for item in tree_data["tree"] if fnmatch.fnmatch(item["path"], pattern)]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 match for {pattern}, got {len(matches)}: {[m['path'] for m in matches]}")
    m = matches[0]
    if not m["sha"].startswith(expected_prefix):
        raise ValueError(f"Git blob SHA mismatch for {m['path']}: {m['sha']} vs {expected_prefix}")
    return m["path"], m["sha"]


def validate_index_series(indices: pd.Series, expected_n: int, source_name: str) -> None:
    if len(indices) != expected_n:
        raise ValueError(f"{source_name}: expected {expected_n} rows, got {len(indices)}")
    if indices.isna().any():
        raise ValueError(f"{source_name}: missing index values")
    vals = indices.astype(int).tolist()
    if len(set(vals)) != expected_n:
        raise ValueError(f"{source_name}: duplicate index values detected")
    if set(vals) != set(range(expected_n)):
        raise ValueError(f"{source_name}: index set does not equal 0..{expected_n - 1}")


def align_and_verify_external(dev_df: pd.DataFrame, cache_dir: Path) -> tuple[dict[str, np.ndarray], dict, list[dict], list[dict]]:
    manifest = {"cse_uoi": {}, "clac_lab": {}}
    preds: dict[str, np.ndarray] = {}

    # 1. CSE-UOI
    cse_files = [
        "files/stage1_test_set_detailed.json",
        "files/stage2_test_set_detailed.json",
        "files/stage1_test_set_predictions.txt",
        "files/stage2_test_set_predictions.txt",
        "code/dcg_stage2.py",
    ]
    cse_raw = {}
    for rel in cse_files:
        url = f"https://raw.githubusercontent.com/tzouvarasc/CSE-UOI-at-SemEval-2026-Task-6/{CSE_COMMIT}/{rel}"
        b = fetch_cached(url, cache_dir / "cse_uoi" / rel)
        cse_raw[rel] = b
        manifest["cse_uoi"][rel] = {
            "url": url,
            "commit": CSE_COMMIT,
            "git_blob_sha1": git_blob_sha1(b),
            "sha256": sha256_hex(b),
        }

    s1_json = json.loads(cse_raw["files/stage1_test_set_detailed.json"].decode("utf-8"))
    s2_json = json.loads(cse_raw["files/stage2_test_set_detailed.json"].decode("utf-8"))
    s1_txt = [ln.strip() for ln in cse_raw["files/stage1_test_set_predictions.txt"].decode("utf-8").splitlines() if ln.strip()]
    s2_txt = [ln.strip() for ln in cse_raw["files/stage2_test_set_predictions.txt"].decode("utf-8").splitlines() if ln.strip()]

    for stage_name, jdata, txt_lines, pred_key in [
        ("CSE-UOI Stage 1", s1_json, s1_txt, "files/stage1_test_set_detailed.json"),
        ("CSE-UOI Stage 2", s2_json, s2_txt, "files/stage2_test_set_detailed.json"),
    ]:
        idxs = pd.Series([item["index"] for item in jdata])
        validate_index_series(idxs, len(dev_df), stage_name)
        by_idx = {int(item["index"]): item for item in jdata}
        arr = np.empty(len(dev_df), dtype=object)
        for i in range(len(dev_df)):
            item = by_idx[i]
            tf = item["text_features"]
            assert norm(tf["question"]) == norm(dev_df.iloc[i]["question"]), f"{stage_name} Q mismatch at {i}"
            assert norm(tf["answer"]) == norm(dev_df.iloc[i]["interview_answer"]), f"{stage_name} A mismatch at {i}"
            assert norm(tf["full_question"]) == norm(dev_df.iloc[i]["interview_question"]), f"{stage_name} full Q mismatch at {i}"
            assert item["gold"]["clarity_label"] == dev_df.iloc[i]["clarity_label"], f"{stage_name} gold mismatch at {i}"
            lbl = item["ensemble"]["final_clarity"]
            assert lbl in LABELS, f"{stage_name} invalid label {lbl}"
            assert lbl == txt_lines[i], f"{stage_name} txt mismatch at {i}"
            arr[i] = lbl
        preds[stage_name] = arr
        manifest["cse_uoi"][pred_key]["rows"] = len(jdata)
        manifest["cse_uoi"][pred_key]["alignment"] = "308/308 exact index, Q, A, interview_question, gold & txt match"

    # 2. CLaC-Lab
    clac_dev_rel = "datasets/test_dataset.csv"
    clac_dev_url = f"https://raw.githubusercontent.com/CLaC-Lab/SemEval-2026-task6-CLARITY/{CLAC_COMMIT}/{clac_dev_rel}"
    clac_dev_bytes = fetch_cached(clac_dev_url, cache_dir / "clac_lab" / clac_dev_rel)
    clac_dev_df = pd.read_csv(cache_dir / "clac_lab" / clac_dev_rel, keep_default_na=False, dtype=str)
    validate_index_series(clac_dev_df["index"], len(dev_df), "CLaC test_dataset.csv")
    assert (clac_dev_df["question"].map(norm).values == dev_df["question"].map(norm).values).all()
    assert (clac_dev_df["interview_answer"].map(norm).values == dev_df["interview_answer"].map(norm).values).all()
    assert (clac_dev_df["clarity_label"].values == dev_df["clarity_label"].values).all()
    manifest["clac_lab"][clac_dev_rel] = {
        "url": clac_dev_url,
        "commit": CLAC_COMMIT,
        "git_blob_sha1": git_blob_sha1(clac_dev_bytes),
        "sha256": sha256_hex(clac_dev_bytes),
        "rows": len(clac_dev_df),
        "alignment": "308/308 exact index, Q, A, gold match",
    }

    clac_specs = [
        ("CLaC Encoder", "results/predictions/encoder/encoder_ensemble/t1_encoder-ensemble_en+multi*_predictions.csv", "6a9934df", "predicted_label"),
        ("CLaC Prompt", "results/predictions/prompt/prompt_stage2/gpt-5-gemini-3-flash-preview-qwen3-235b-instruct_*_VALIDATED.csv", "3391d676", "model_prediction"),
    ]
    for model_name, pat, sha_pref, col_name in clac_specs:
        rel_path, tree_sha = resolve_clac_glob(pat, sha_pref, cache_dir)
        url = f"https://raw.githubusercontent.com/CLaC-Lab/SemEval-2026-task6-CLARITY/{CLAC_COMMIT}/{rel_path}"
        b = fetch_cached(url, cache_dir / "clac_lab" / rel_path)
        assert git_blob_sha1(b) == tree_sha, f"Blob SHA mismatch for {rel_path}"
        df_p = pd.read_csv(cache_dir / "clac_lab" / rel_path, keep_default_na=False, dtype=str)
        validate_index_series(df_p["index"], len(dev_df), model_name)
        df_p["idx_int"] = df_p["index"].astype(int)
        df_p = df_p.sort_values("idx_int").reset_index(drop=True)
        arr = df_p[col_name].to_numpy()
        assert set(arr).issubset(set(LABELS)), f"{model_name} unexpected labels: {set(arr) - set(LABELS)}"
        preds[model_name] = arr
        manifest["clac_lab"][rel_path] = {
            "url": url,
            "commit": CLAC_COMMIT,
            "git_blob_sha1": tree_sha,
            "sha256": sha256_hex(b),
            "columns": list(df_p.columns),
            "prediction_column": col_name,
            "rows": len(df_p),
            "alignment": "308/308 exact index match to verified test_dataset.csv",
        }

    return preds, manifest, s1_json, s2_json


def fit_local_train_predict_dev(train_df: pd.DataFrame, dev_df: pd.DataFrame) -> dict[str, np.ndarray]:
    y_tr = train_df["clarity_label"].to_numpy()
    x_tr = pd.DataFrame([baseline_features(q, a) for q, a in zip(train_df["question"], train_df["interview_answer"])], columns=BASE + FIN + MARKERS)
    x_dv = pd.DataFrame([baseline_features(q, a) for q, a in zip(dev_df["question"], dev_df["interview_answer"])], columns=BASE + FIN + MARKERS)

    q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["question"])
    a_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(train_df["interview_answer"])
    Xq_tr, Xq_dv = q_vec.transform(train_df["question"]), q_vec.transform(dev_df["question"])
    Xa_tr, Xa_dv = a_vec.transform(train_df["interview_answer"]), a_vec.transform(dev_df["interview_answer"])
    Xqa_tr, Xqa_dv = hstack([Xq_tr, Xa_tr], format="csr"), hstack([Xq_dv, Xa_dv], format="csr")

    sc_b = StandardScaler().fit(x_tr[BASE])
    Xb_tr, Xb_dv = csr_matrix(sc_b.transform(x_tr[BASE])), csr_matrix(sc_b.transform(x_dv[BASE]))
    sc_f = StandardScaler().fit(x_tr[BASE + FIN])
    Xf_tr, Xf_dv = csr_matrix(sc_f.transform(x_tr[BASE + FIN])), csr_matrix(sc_f.transform(x_dv[BASE + FIN]))
    sc_a = StandardScaler().fit(x_tr)
    Xad_tr, Xad_dv = csr_matrix(sc_a.transform(x_tr)), csr_matrix(sc_a.transform(x_dv))

    designs = {
        "Local Q-only TF-IDF": (Xq_tr, Xq_dv),
        "Local A-only TF-IDF": (Xa_tr, Xa_dv),
        "Local QA TF-IDF": (Xqa_tr, Xqa_dv),
        "Local TF-IDF+basic": (hstack([Xqa_tr, Xb_tr], format="csr"), hstack([Xqa_dv, Xb_dv], format="csr")),
        "Local TF-IDF+financial": (hstack([Xqa_tr, Xf_tr], format="csr"), hstack([Xqa_dv, Xf_dv], format="csr")),
        "Local TF-IDF+adapted": (hstack([Xqa_tr, Xad_tr], format="csr"), hstack([Xqa_dv, Xad_dv], format="csr")),
    }
    preds = {"Local Majority": np.repeat(pd.Series(y_tr).mode().iat[0], len(dev_df))}
    for name, (Xtr, Xdv) in designs.items():
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=800, class_weight="balanced")
        clf.fit(Xtr, y_tr)
        preds[name] = clf.predict(Xdv)
    return preds


def evaluate_dev_system(dev_turns: pd.DataFrame, pred: np.ndarray) -> dict:
    """Unified Dev evaluator (invariant to row permutation when turn_key/gold/pred align)."""
    y = dev_turns["clarity_label"].to_numpy()
    per_f1 = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)
    support = {l: int((y == l).sum()) for l in LABELS}

    def turn_metrics(mask_col: str) -> dict:
        ix = dev_turns[mask_col].to_numpy()
        keys = dev_turns.loc[ix, "turn_key"]
        yt = pd.Series(y[ix], index=keys.index)
        pr = pd.Series(pred[ix], index=keys.index)
        corr = yt.eq(pr)
        n_t = int(keys.nunique())
        exact = int(corr.groupby(keys).all().sum())
        varied = int(pr.groupby(keys).nunique().gt(1).sum())
        failed_const = int((~corr.groupby(keys).all() & pr.groupby(keys).nunique().eq(1)).sum())
        expected = sum(
            (yt.eq(lbl) * pr.eq(lbl).groupby(keys).transform("mean")).sum()
            for lbl in LABELS
        ) / len(yt)
        return {
            "turns": n_t,
            "rows": int(len(yt)),
            "row_correct": int(corr.sum()),
            "row_acc": round(float(corr.mean()), 4),
            "exact_turns": exact,
            "exact_rate": round(exact / n_t, 4),
            "constant_turns": n_t - varied,
            "varied_turns": varied,
            "failed_constant": failed_const,
            "alignment_delta": round(float(corr.mean() - expected), 4),
        }

    return {
        "macro_f1": round(float(per_f1.mean()), 4),
        "accuracy": round(float((y == pred).mean()), 4),
        "per_class_f1": {l: round(float(v), 4) for l, v in zip(LABELS, per_f1)},
        "support": support,
        "confusion_matrix": cm.tolist(),
        "strict_mixed": turn_metrics("strict_mixed"),
        "strict_mixed_two": turn_metrics("strict_mixed_two"),
        "strict_same": turn_metrics("strict_same"),
    }


def paired_url_bootstrap_stage2(dev_turns: pd.DataFrame, p1: np.ndarray, p2: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    y = dev_turns["clarity_label"].to_numpy()
    urls_all = dev_turns["url_key"].to_numpy()

    # 1. Macro-F1 across 56 Dev URLs
    codes, uniq_urls = pd.factorize(urls_all, sort=True)
    n_u = len(uniq_urls)
    counts = rng.multinomial(n_u, np.full(n_u, 1 / n_u), size=n_boot)
    weights = np.vstack([np.ones(n_u), counts])
    f1_scores = {}
    for key, guess in [("s1", p1), ("s2", p2)]:
        per_l = []
        for lbl in LABELS:
            t, p = (y == lbl), (guess == lbl)
            tp = weights @ np.bincount(codes, weights=t & p, minlength=n_u)
            den = weights @ np.bincount(codes, weights=t.astype(int) + p, minlength=n_u)
            per_l.append(2 * tp / np.maximum(den, 1))
        f1_scores[key] = np.mean(per_l, axis=0)
    d_f1 = f1_scores["s2"] - f1_scores["s1"]

    # Helper for turn-level rates clustered by URL
    def turn_boot(mask_col: str, fn_type: str) -> dict:
        sub = dev_turns[dev_turns[mask_col]].copy()
        sub["c1"] = (sub["clarity_label"].to_numpy() == p1[dev_turns[mask_col].to_numpy()])
        sub["c2"] = (sub["clarity_label"].to_numpy() == p2[dev_turns[mask_col].to_numpy()])
        sub["p1"] = p1[dev_turns[mask_col].to_numpy()]
        sub["p2"] = p2[dev_turns[mask_col].to_numpy()]
        t_df = sub.groupby("turn_key").agg(
            url_key=("url_key", "first"),
            ex1=("c1", "all"),
            ex2=("c2", "all"),
            div1=("p1", lambda s: s.nunique() > 1),
            div2=("p2", lambda s: s.nunique() > 1),
        ).reset_index()
        u_codes, u_uniq = pd.factorize(t_df["url_key"], sort=True)
        nu = len(u_uniq)
        cnts = np.random.default_rng(seed).multinomial(nu, np.full(nu, 1 / nu), size=n_boot)
        wts = np.vstack([np.ones(nu), cnts])
        tot_t = wts @ np.bincount(u_codes, minlength=nu)
        if fn_type == "exact":
            v1 = (wts @ np.bincount(u_codes, weights=t_df["ex1"].to_numpy(float), minlength=nu)) / tot_t
            v2 = (wts @ np.bincount(u_codes, weights=t_df["ex2"].to_numpy(float), minlength=nu)) / tot_t
        else:
            v1 = (wts @ np.bincount(u_codes, weights=t_df["div1"].to_numpy(float), minlength=nu)) / tot_t
            v2 = (wts @ np.bincount(u_codes, weights=t_df["div2"].to_numpy(float), minlength=nu)) / tot_t
        diff = v2 - v1
        lo, hi = np.quantile(diff[1:], [0.025, 0.975])
        return {"urls": int(nu), "turns": int(len(t_df)), "delta": round(float(diff[0]), 4), "lower95": round(float(lo), 4), "upper95": round(float(hi), 4)}

    lo_f1, hi_f1 = np.quantile(d_f1[1:], [0.025, 0.975])
    return {
        "n_boot": n_boot,
        "seed": seed,
        "macro_f1_diff": {"urls": int(n_u), "delta": round(float(d_f1[0]), 4), "lower95": round(float(lo_f1), 4), "upper95": round(float(hi_f1), 4)},
        "strict_mixed_exact_rate_diff": turn_boot("strict_mixed", "exact"),
        "strict_same_false_div_rate_diff": turn_boot("strict_same", "div"),
    }


def analyze_stage1_to_stage2(dev_turns: pd.DataFrame, p1: np.ndarray, p2: np.ndarray, s2_json: list[dict]) -> tuple[dict, dict]:
    y = dev_turns["clarity_label"].to_numpy()
    subsets = {
        "single_question": (~dev_turns["multiquestion"]).to_numpy(),
        "strict_same": dev_turns["strict_same"].to_numpy(),
        "strict_mixed": dev_turns["strict_mixed"].to_numpy(),
        "all_308": np.ones(len(dev_turns), dtype=bool),
    }
    row_trans = {}
    for sname, mask in subsets.items():
        yt, a, b = y[mask], p1[mask], p2[mask]
        changed = a != b
        c1, c2 = (a == yt), (b == yt)
        fixed = int((changed & (~c1) & c2).sum())
        broken = int((changed & c1 & (~c2)).sum())
        w2w = int((changed & (~c1) & (~c2)).sum())
        row_trans[sname] = {
            "rows": int(mask.sum()),
            "changed": int(changed.sum()),
            "changed_to_ambivalent": int((changed & (b == "Ambivalent")).sum()),
            "fixed": fixed,
            "broken": broken,
            "wrong_to_wrong": w2w,
            "unchanged": int((~changed).sum()),
            "net_correct_delta": fixed - broken,
        }

    # Turn-level transitions
    def turn_trans(mask_col: str) -> dict:
        m = dev_turns[mask_col].to_numpy()
        sub = dev_turns.loc[m, ["turn_key"]].copy()
        sub["c1"] = (y[m] == p1[m])
        sub["c2"] = (y[m] == p2[m])
        sub["p1"] = p1[m]
        sub["p2"] = p2[m]
        g = sub.groupby("turn_key").agg(
            ex1=("c1", "all"),
            ex2=("c2", "all"),
            div1=("p1", lambda s: s.nunique() > 1),
            div2=("p2", lambda s: s.nunique() > 1),
        )
        rescued = g[(~g["ex1"]) & g["ex2"]].index.tolist()
        lost = g[g["ex1"] & (~g["ex2"])].index.tolist()
        return {
            "turns": int(len(g)),
            "rescued_exact": len(rescued),
            "lost_exact": len(lost),
            "net_exact_delta": len(rescued) - len(lost),
            "div_reduced": int((g["div1"] & (~g["div2"])).sum()),
            "div_added": int(((~g["div1"]) & g["div2"]).sum()),
            "rescued_turn_keys": rescued,
            "lost_turn_keys": lost,
        }

    dcg_triggers = sum("_DCG" in str(item["ensemble"].get("decision_reason", "")) for item in s2_json)
    dcg_changed = sum(
        "_DCG" in str(item["ensemble"].get("decision_reason", "")) and p1[item["index"]] != p2[item["index"]]
        for item in s2_json
    )

    # Annotator-disagreement breakdown on Stage 2 strict_mixed_two errors
    ann = dev_turns[["annotator1", "annotator2", "annotator3"]].apply(lambda col: col.str.strip().map(EVASION_TO_CLARITY))
    known_ann = ann.notna().all(axis=1).to_numpy()
    disagree_ann = (ann.nunique(axis=1) > 1).to_numpy()
    two_mask = dev_turns["strict_mixed_two"].to_numpy()
    failed_two = two_mask & (y != p2)

    audit = {
        "row_transitions": row_trans,
        "strict_mixed_turn_transitions": turn_trans("strict_mixed"),
        "strict_same_turn_transitions": turn_trans("strict_same"),
        "stage2_mixed_two_error_annotators": {
            "failed_rows": int(failed_two.sum()),
            "disagreed": int((failed_two & known_ann & disagree_ann).sum()),
            "unanimous": int((failed_two & known_ann & (~disagree_ann)).sum()),
            "unknown": int((failed_two & (~known_ann)).sum()),
        },
        "dcg_audit": {
            "dcg_triggered_rows": int(dcg_triggers),
            "dcg_changed_final_clarity": int(dcg_changed),
            "mechanism_note": "In code/dcg_stage2.py (apply_dcg_sample), DCG overrides Gemini's vote label (e.g. to Ambivalent/Dodging) using Gemini's generated response word-count + Grok vote consensus before weighted ensemble voting—not the president's answer length.",
        },
    }

    # Case studies: 119/299, 77/171, plus first rescued and first lost strict_mixed turn
    def extract_rows(idxs: list[int]) -> list[dict]:
        out = []
        for idx in idxs:
            r = dev_turns.iloc[idx]
            out.append({
                "index": int(idx),
                "question": r["question"],
                "answer_excerpt": r["interview_answer"][:420] + ("..." if len(r["interview_answer"]) > 420 else ""),
                "gold": r["clarity_label"],
                "annotators": [r["annotator1"], r["annotator2"], r["annotator3"]],
                "stage1_pred": str(p1[idx]),
                "stage2_pred": str(p2[idx]),
            })
        return out

    res_keys = audit["strict_mixed_turn_transitions"]["rescued_turn_keys"]
    lost_keys = audit["strict_mixed_turn_transitions"]["lost_turn_keys"]
    res_idxs = dev_turns.index[dev_turns["turn_key"] == res_keys[0]].tolist() if res_keys else []
    lost_idxs = dev_turns.index[dev_turns["turn_key"] == lost_keys[0]].tolist() if lost_keys else []

    cases = {
        "dev_119_299": extract_rows([119, 299]),
        "dev_77_171": extract_rows([77, 171]),
        "rescued_strict_mixed_example": extract_rows(res_idxs),
        "lost_strict_mixed_example": extract_rows(lost_idxs),
    }
    return audit, cases


def error_stratification(train_df: pd.DataFrame, dev_turns: pd.DataFrame, all_preds: dict[str, np.ndarray]) -> dict:
    y = dev_turns["clarity_label"].to_numpy()
    train_urls = set(train_df["url"].map(norm))
    in_train_url = dev_turns["url_key"].isin(train_urls).to_numpy()

    rob_tok = AutoTokenizer.from_pretrained("roberta-base", use_fast=True)
    pair_lens = np.array([len(x) for x in rob_tok(dev_turns["question"].tolist(), dev_turns["interview_answer"].tolist(), add_special_tokens=True, truncation=False)["input_ids"]])
    gt_512 = pair_lens > 512

    # Annotator consensus on 296 standard rows (exclude 12 non-standard rows only here)
    cols = ["annotator1", "annotator2", "annotator3"]
    std_mask = dev_turns[cols].apply(lambda col: col.str.strip().isin(EVASION_TO_CLARITY)).all(axis=1).to_numpy()
    mapped_3 = dev_turns[cols].apply(lambda col: col.str.strip().map(EVASION_TO_CLARITY))
    unanimous = std_mask & (mapped_3.nunique(axis=1).to_numpy() == 1)
    disagreed = std_mask & (mapped_3.nunique(axis=1).to_numpy() > 1)

    slices = {
        "annotator_unanimous_218": unanimous,
        "annotator_disagreed_78": disagreed,
        "len_le_512": ~gt_512,
        "len_gt_512": gt_512,
        "seen_train_url": in_train_url,
        "unseen_url": ~in_train_url,
    }
    models = ["Local TF-IDF+basic", "CLaC Encoder", "CLaC Prompt", "CSE-UOI Stage 1", "CSE-UOI Stage 2"]
    out = {}
    for sname, m in slices.items():
        out[sname] = {"n": int(m.sum()), "error_rates_pct": {}}
        for mname in models:
            err = float((y[m] != all_preds[mname][m]).mean() * 100)
            out[sname]["error_rates_pct"][mname] = round(err, 2)
    return out


@threadpool_limits.wrap(limits=1)
def main() -> None:
    data_dir = Path("data")
    cache_dir = data_dir / "external_cache"
    out_dir = Path("outputs/deep_eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load("train", data_dir)
    dev_df = load("dev", data_dir)
    dev_turns = annotate_turns(dev_df, labeled=True)

    # Cross-split overlap check
    tr_turns = annotate_turns(train_df, labeled=True)
    cross_overlap = {
        "shared_urls": len(set(tr_turns["url_key"]) & set(dev_turns["url_key"])),
        "shared_turns": len(set(tr_turns["turn_key"]) & set(dev_turns["turn_key"])),
        "shared_qa_pairs": len(set(tr_turns["pair_key"]) & set(dev_turns["pair_key"])),
    }

    ext_preds, manifest, _, s2_json = align_and_verify_external(dev_df, cache_dir)
    local_preds = fit_local_train_predict_dev(train_df, dev_df)
    all_preds = {**local_preds, **ext_preds}

    # Save gitignored per-row predictions in external_cache for reproducibility
    pd.DataFrame({"index": np.arange(len(dev_df)), "gold": dev_df["clarity_label"], **local_preds}).to_csv(
        cache_dir / "dev_local_preds.csv", index=False
    )

    eval_results = {}
    table_rows = []
    for mname, pred in all_preds.items():
        res = evaluate_dev_system(dev_turns, pred)
        eval_results[mname] = res
        table_rows.append({
            "model": mname,
            "macro_f1": res["macro_f1"],
            "accuracy": res["accuracy"],
            "clear_reply_f1": res["per_class_f1"]["Clear Reply"],
            "ambivalent_f1": res["per_class_f1"]["Ambivalent"],
            "non_reply_f1": res["per_class_f1"]["Clear Non-Reply"],
            "mixed91_row_correct": res["strict_mixed"]["row_correct"],
            "mixed37_exact_turns": res["strict_mixed"]["exact_turns"],
            "mixed37_exact_rate": res["strict_mixed"]["exact_rate"],
            "mixed37_constant_turns": res["strict_mixed"]["constant_turns"],
            "mixed37_failed_constant": res["strict_mixed"]["failed_constant"],
            "mixed37_align_delta": res["strict_mixed"]["alignment_delta"],
            "mixed24_exact_turns": res["strict_mixed_two"]["exact_turns"],
            "mixed24_failed_constant": res["strict_mixed_two"]["failed_constant"],
            "same49_false_div_turns": res["strict_same"]["varied_turns"],
            "same49_false_div_rate": round(res["strict_same"]["varied_turns"] / res["strict_same"]["turns"], 4),
        })

    stage2_audit, stage2_cases = analyze_stage1_to_stage2(dev_turns, ext_preds["CSE-UOI Stage 1"], ext_preds["CSE-UOI Stage 2"], s2_json)
    stage2_boot = paired_url_bootstrap_stage2(dev_turns, ext_preds["CSE-UOI Stage 1"], ext_preds["CSE-UOI Stage 2"])
    err_strat = error_stratification(train_df, dev_turns, all_preds)

    (out_dir / "external_sources_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "stage2_case_studies.json").write_text(json.dumps(stage2_cases, indent=2, ensure_ascii=False))
    (out_dir / "dev_benchmark_full.json").write_text(json.dumps({
        "cross_split_overlap": cross_overlap,
        "dev_models": eval_results,
        "cse_uoi_stage1_to_stage2": stage2_audit,
        "cse_uoi_stage2_minus_stage1_bootstrap": stage2_boot,
        "error_stratification": err_strat,
    }, indent=2, ensure_ascii=False))
    tbl = pd.DataFrame(table_rows)
    tbl.to_csv(out_dir / "dev_benchmark_table.csv", index=False)

    print("=== Unified Dev (308) Benchmark ===")
    print(tbl[["model", "macro_f1", "mixed91_row_correct", "mixed37_exact_turns", "mixed37_constant_turns", "same49_false_div_turns"]].to_string(index=False))
    print("\n=== CSE-UOI Stage 1 -> Stage 2 Transitions ===")
    print(json.dumps(stage2_audit["row_transitions"], indent=2))
    print("Mixed turn transitions:", {k: v for k, v in stage2_audit["strict_mixed_turn_transitions"].items() if "keys" not in k})
    print("Bootstrap Stage2 - Stage1:", json.dumps(stage2_boot, indent=2))


if __name__ == "__main__":
    main()
