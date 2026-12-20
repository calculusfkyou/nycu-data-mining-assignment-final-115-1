"""Export ~85 unique, verbatim candidate cases for Phase H Manual Casebook across all 11 required slices.
Explicitly tags each case as representative vs stratified random_sample.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    SUBQ_OUT_DIR,
    ensure_dirs,
)


def pack_row(df: pd.DataFrame, idx: int, slice_tag: str, sel_type: str, split: str, sem_df: pd.DataFrame | None = None) -> dict:
    r = df.iloc[idx]
    preds = {}
    for m in [
        "l3b_lr9to3", "roberta_ce3", "roberta_ce9to3_pair", "deberta_ce9to3_pair",
        "ensemble_raw", "struct_routed_3route",
        "clac_encoder_ens", "clac_prompt_ens", "cse_uoi_s1", "cse_uoi_s2",
    ]:
        col = f"pred__{m}"
        if col in df.columns:
            p_i = int(r[col])
            entry = {"pred": LABELS[p_i], "correct": bool(r[f"corr__{m}"])}
            if f"maxp__{m}" in df.columns:
                entry["maxp"] = round(float(r[f"maxp__{m}"]), 3)
            preds[m] = entry
    # Sibling info within same turn
    tid = int(r["turn_id"])
    sibs = df[df["turn_id"] == tid]
    sib_summary = [
        {"row_idx": int(sr["row_idx"]), "q": str(sr["question"])[:140], "gold": str(sr["gold_3class"])}
        for _, sr in sibs.iterrows() if int(sr["row_idx"]) != int(r["row_idx"])
    ]
    rec = {
        "split": split,
        "row_idx": int(r["row_idx"]),
        "turn_id": tid,
        "turn_size": int(r["turn_size"]),
        "slice_tag": slice_tag,
        "selection_type": sel_type,
        "url_key": str(r["url_key"]),
        "president": str(r["president"]),
        "question": str(r["question"]),
        "interview_question": str(r["interview_question"]),
        "interview_answer": str(r["interview_answer"]),
        "gold_3class": str(r["gold_3class"]),
        "gold_9class": str(r["gold_9class"]) if split == "train_oof" else str(r["evasion_majority_dev"]),
        "annotators": (
            [str(r["annotator1_raw"]), str(r["annotator2_raw"]), str(r["annotator3_raw"])]
            if split == "dev" else None
        ),
        "b9_n_correct": int(r["b9_n_correct"]),
        "b9_jsd": round(float(r["b9_jsd"]), 3),
        "predictions": preds,
        "siblings": sib_summary[:4],
    }
    if sem_df is not None:
        sr = sem_df.iloc[idx]
        rec["sem_max_sim"] = round(float(sr["sem_max_sim"]), 3)
        rec["sem_exclusive_gap"] = round(float(sr["sem_exclusive_gap"]), 3)
        rec["sem_best_sent_rel_pos"] = round(float(sr["sem_best_sent_rel_pos"]), 3)
    return rec


def pick_unique(df: pd.DataFrame, mask: np.ndarray, k: int, seen: set[tuple[str, int]], split: str,
                sort_col: str | None = None, asc: bool = False, random_seed: int | None = None) -> list[int]:
    idxs = [int(i) for i in np.where(mask)[0] if (split, int(df.iloc[i]["row_idx"])) not in seen]
    if not idxs:
        return []
    if random_seed is not None:
        rng = np.random.default_rng(random_seed)
        chosen = list(rng.choice(idxs, size=min(k, len(idxs)), replace=False))
    elif sort_col is not None:
        vals = df.iloc[idxs][sort_col].to_numpy(float)
        order = np.argsort(vals if asc else -vals)
        chosen = [idxs[j] for j in order[:k]]
    else:
        chosen = idxs[:k]
    for c in chosen:
        seen.add((split, int(df.iloc[c]["row_idx"])))
    return chosen


def main() -> None:
    ensure_dirs()
    tr = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet")
    dv = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    sem_tr = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_train.csv")
    sem_dv = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_dev.csv")

    seen: set[tuple[str, int]] = set()
    cases: list[dict] = []

    # --- DEV slices (rich external LLM & annotator info!) ---
    # 1. All systems wrong (internal base9 + both external LLMs wrong)
    m_all_sys_w = dv["all_internal_and_llm_wrong"].to_numpy(bool)
    for i in pick_unique(dv, m_all_sys_w, 8, seen, "dev", sort_col="b9_mean_maxp", asc=False):
        cases.append(pack_row(dv, i, "all_systems_wrong", "representative", "dev", sem_dv))

    # 2. Internal ALL-9 wrong, External LLM RIGHT (LLM unique capability!)
    m_llm_uniq = dv["internal_all_wrong_llm_right"].to_numpy(bool)
    for i in pick_unique(dv, m_llm_uniq, 12, seen, "dev", sort_col="b9_mean_maxp", asc=False):
        cases.append(pack_row(dv, i, "internal_all_wrong_llm_right", "representative", "dev", sem_dv))

    # 3. Internal EnsRaw RIGHT, External LLM (CSE-UOI S2) WRONG (LLM failure!)
    m_llm_harm = dv["corr__ensemble_raw"].to_numpy(bool) & (~dv["corr__cse_uoi_s2"].to_numpy(bool))
    for i in pick_unique(dv, m_llm_harm, 10, seen, "dev", sort_col="maxp__ensemble_raw", asc=False):
        cases.append(pack_row(dv, i, "internal_right_external_llm_wrong", "representative", "dev", sem_dv))

    # 4. Annotation disagreement (3-class split 1v1v1 or 2v1) with model errors
    m_ann_dis = dv["is_std_9class"].to_numpy(bool) & (dv["clarity_consensus_type"].to_numpy() != "unanimous_3") & (~dv["corr__ensemble_raw"].to_numpy(bool))
    for i in pick_unique(dv, m_ann_dis, 8, seen, "dev", sort_col="b9_disagreement_rate", asc=False):
        cases.append(pack_row(dv, i, "annotation_disagreement", "representative", "dev", sem_dv))

    # 5. Stratified random sample from Dev errors (non-cherry-picked control!)
    m_dv_err = ~dv["corr__ensemble_raw"].to_numpy(bool)
    for i in pick_unique(dv, m_dv_err, 8, seen, "dev", random_seed=2026):
        cases.append(pack_row(dv, i, "dev_random_error_sample", "random_sample", "dev", sem_dv))

    # --- TRAIN OOF slices ---
    # 6. Internal unanimous wrong (Base-9 all wrong)
    m_tr_allw = tr["b9_unanimous_wrong"].to_numpy(bool)
    for i in pick_unique(tr, m_tr_allw, 6, seen, "train_oof", sort_col="b9_mean_maxp", asc=False):
        cases.append(pack_row(tr, i, "internal_unanimous_wrong", "representative", "train_oof", sem_tr))

    # 7. High-confidence wrong (Ensemble Raw maxp >= 0.75)
    m_hcw = tr["ens_high_conf_wrong_75"].to_numpy(bool) & (~tr["b9_unanimous_wrong"].to_numpy(bool))
    for i in pick_unique(tr, m_hcw, 6, seen, "train_oof", sort_col="maxp__ensemble_raw", asc=False):
        cases.append(pack_row(tr, i, "high_confidence_wrong", "representative", "train_oof", sem_tr))

    # 8. Traditional (L3b) RIGHT, Neural (RoBERTa CE3) WRONG
    m_tn = tr["corr__l3b_lr9to3"].to_numpy(bool) & (~tr["corr__roberta_ce3"].to_numpy(bool))
    for i in pick_unique(tr, m_tn, 6, seen, "train_oof", sort_col="maxp__l3b_lr9to3", asc=False):
        cases.append(pack_row(tr, i, "trad_correct_neural_wrong", "representative", "train_oof", sem_tr))

    # 9. Neural (RoBERTa CE3) RIGHT, Traditional (L3b) WRONG
    m_nt = (~tr["corr__l3b_lr9to3"].to_numpy(bool)) & tr["corr__roberta_ce3"].to_numpy(bool)
    for i in pick_unique(tr, m_nt, 6, seen, "train_oof", sort_col="maxp__roberta_ce3", asc=False):
        cases.append(pack_row(tr, i, "neural_correct_trad_wrong", "representative", "train_oof", sem_tr))

    # 10. Same-answer different-question collapse (strict_mixed where RoBERTa CE3 gives constant wrong label)
    r_turn_nuniq = tr.groupby("turn_id")["pred__roberta_ce3"].transform("nunique").to_numpy()
    m_coll = tr["strict_mixed"].to_numpy(bool) & (r_turn_nuniq == 1) & (~tr["corr__roberta_ce3"].to_numpy(bool))
    for i in pick_unique(tr, m_coll, 5, seen, "train_oof", sort_col="b9_jsd", asc=False):
        cases.append(pack_row(tr, i, "mixed_turn_collapse", "representative", "train_oof", sem_tr))

    # 11. False divergence (strict_same where Ensemble Raw splits the turn!)
    e_turn_nuniq = tr.groupby("turn_id")["pred__ensemble_raw"].transform("nunique").to_numpy()
    m_fdiv = tr["strict_same"].to_numpy(bool) & (e_turn_nuniq > 1) & (~tr["corr__ensemble_raw"].to_numpy(bool))
    for i in pick_unique(tr, m_fdiv, 4, seen, "train_oof", sort_col="b9_jsd", asc=False):
        cases.append(pack_row(tr, i, "strict_same_false_divergence", "representative", "train_oof", sem_tr))

    # 12. Ranking correct but classification wrong (2Q Clear vs Ambiv where aux_rk_tb ranks correctly, EnsRaw wrong!)
    rank_ok_idxs = []
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    for tid, grp in tr.groupby("turn_id", sort=False):
        if len(grp) == 2 and bool(grp["strict_multi"].iat[0]):
            idxs = grp.index.to_numpy()
            if (y_tr[idxs] == 0).sum() == 1 and (y_tr[idxs] == 1).sum() == 1:
                ic = idxs[y_tr[idxs] == 0][0]
                ia = idxs[y_tr[idxs] == 1][0]
                if tr.loc[ic, "aux_rk_tb"] > tr.loc[ia, "aux_rk_tb"]:
                    if (not tr.loc[ic, "corr__ensemble_raw"]) or (not tr.loc[ia, "corr__ensemble_raw"]):
                        if ("train_oof", int(tr.loc[ic, "row_idx"])) not in seen:
                            rank_ok_idxs.append(int(ic))
    for i in rank_ok_idxs[:4]:
        seen.add(("train_oof", int(tr.iloc[i]["row_idx"])))
        cases.append(pack_row(tr, i, "ranking_correct_cls_wrong", "representative", "train_oof", sem_tr))

    # 13. Stratified random sample from Train errors (control)
    m_tr_err = ~tr["corr__ensemble_raw"].to_numpy(bool)
    for i in pick_unique(tr, m_tr_err, 6, seen, "train_oof", random_seed=1234):
        cases.append(pack_row(tr, i, "train_random_error_sample", "random_sample", "train_oof", sem_tr))

    out_path = LOCAL_CACHE_DIR / "casebook_candidates.json"
    out_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    counts = pd.Series([c["slice_tag"] for c in cases]).value_counts().to_dict()
    print(f"Exported {len(cases)} unique candidate cases to {out_path}")
    print("By slice:", counts)


if __name__ == "__main__":
    main()
