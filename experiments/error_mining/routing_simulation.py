"""Phase J: Zero-Inference Architecture Simulation (Dev 308):
J1. Baselines (Internal only, External only, Random routing 200 seeds)
J2. Selective Routing (Row-level & Turn-level, inference-time signals ONLY, plus 5-fold URL cross-fit rule)
J3. Parallel Interaction (strict hard-label voting for LLMs — NO fabricated LLM probabilities!)
J4. Budget Curves at 0%, 5%, 10%, 20%, 25%, 30%, 50%, 75%, 100% + token cost & gain per 100 calls
J5. Non-Deployable Oracle Routing Benchmarks
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common_em import (
    BASE9_MODELS,
    LABELS,
    LOCAL_CACHE_DIR,
    OUT_DIR,
    SUBQ_OUT_DIR,
    ensure_dirs,
    eval_routing_row_tie_aware,
    macro_f1_idx,
    mixed_turn_breakdown,
    same_turn_breakdown,
)
from uncertainty_analysis import build_inference_signals

BUDGETS = [0.0, 0.05, 0.10, 0.20, 0.25, 0.30, 0.50, 0.75, 1.0]
PROMPT_OVERHEAD_TOK = 220  # conservative system+instruction+few-shot amortized overhead per call


def eval_preds(df_tmp: pd.DataFrame, y: np.ndarray, pred: np.ndarray, p_int: np.ndarray) -> dict:
    f1_pc = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    mb = mixed_turn_breakdown(df_tmp, pred, "strict_mixed")
    sb = same_turn_breakdown(df_tmp, pred)
    c_int = (p_int == y)
    c_cur = (pred == y)
    resc = int((~c_int & c_cur).sum())
    reg = int((c_int & ~c_cur).sum())
    return {
        "macro_f1": float(f1_pc.mean()),
        "accuracy": float(c_cur.mean()),
        "f1_cr": float(f1_pc[0]),
        "f1_amb": float(f1_pc[1]),
        "f1_cnr": float(f1_pc[2]),
        "mixed_exact": mb["exact"],
        "same_exact": sb["same_exact"],
        "same_false_div": sb["same_false_div"],
        "same_const_wrong": sb["same_const_wrong"],
        "rescue_count": resc,
        "regression_count": reg,
        "net_benefit": resc - reg,
    }


def est_tokens_row(df: pd.DataFrame, mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    q_w = df.loc[mask, "question"].astype(str).map(lambda s: len(s.split())).to_numpy()
    a_w = df.loc[mask, "interview_answer"].astype(str).map(lambda s: len(s.split())).to_numpy()
    return int(np.sum((q_w + a_w) * 1.33 + PROMPT_OVERHEAD_TOK))


def est_tokens_turn_joint(df: pd.DataFrame, routed_mask: np.ndarray) -> tuple[int, int]:
    """If calling LLM once per turn with all sub-Qs together, count unique routed turns & tokens."""
    if not routed_mask.any():
        return 0, 0
    sub = df.loc[routed_mask]
    n_calls = 0
    tot_tok = 0
    for _, grp in sub.groupby("turn_id", sort=False):
        n_calls += 1
        a_w = len(str(grp["interview_answer"].iat[0]).split())
        q_w = sum(len(str(q).split()) for q in grp["question"])
        tot_tok += int((a_w + q_w) * 1.33 + PROMPT_OVERHEAD_TOK)
    return n_calls, tot_tok


def route_top_budget(score: np.ndarray, budget: float, df: pd.DataFrame, level: str = "row") -> np.ndarray:
    n = len(score)
    if budget <= 0.0:
        return np.zeros(n, dtype=bool)
    if budget >= 1.0:
        return np.ones(n, dtype=bool)
    if level == "row":
        k = max(1, int(round(n * budget)))
        order = np.argsort(-score, kind="mergesort")
        mask = np.zeros(n, dtype=bool)
        mask[order[:k]] = True
        return mask
    # turn-level routing: aggregate max/mean score per turn and route whole turns until ~budget rows
    turn_scores = pd.Series(score, index=df.index).groupby(df["turn_id"]).mean()
    turn_sizes = df.groupby("turn_id").size()
    order_t = turn_scores.sort_values(ascending=False, kind="mergesort").index.tolist()
    target_rows = int(round(n * budget))
    chosen_turns = set()
    cur_rows = 0
    for tid in order_t:
        if cur_rows >= target_rows and len(chosen_turns) > 0:
            break
        chosen_turns.add(tid)
        cur_rows += int(turn_sizes.loc[tid])
    return df["turn_id"].isin(chosen_turns).to_numpy(dtype=bool)


def url_crossfit_rule_routing(
    df: pd.DataFrame,
    sigs: dict[str, np.ndarray],
    y: np.ndarray,
    p_int: np.ndarray,
    p_llm: np.ndarray,
    budget: float,
    candidates: list[str],
) -> tuple[np.ndarray, list[str]]:
    """5-fold grouped-by-URL cross-fitting: pick best routing signal on 4 URL folds, apply to held-out fold."""
    urls = sorted(df["url_key"].unique())
    url_to_fold = {u: i % 5 for i, u in enumerate(urls)}
    folds = df["url_key"].map(url_to_fold).to_numpy()
    routed = np.zeros(len(df), dtype=bool)
    picked = []
    for fd in range(5):
        tr_m = folds != fd
        va_m = folds == fd
        best_s = candidates[0]
        best_f1 = -1.0
        for sname in candidates:
            sc_tr = sigs[sname][tr_m]
            r_tr = route_top_budget(sc_tr, budget, df.loc[tr_m].reset_index(drop=True), level="row")
            pred_tr = np.where(r_tr, p_llm[tr_m], p_int[tr_m])
            f1_tr = macro_f1_idx(y[tr_m], pred_tr)
            if f1_tr > best_f1:
                best_f1 = f1_tr
                best_s = sname
        picked.append(best_s)
        sc_va = sigs[best_s][va_m]
        routed[va_m] = route_top_budget(sc_va, budget, df.loc[va_m].reset_index(drop=True), level="row")
    return routed, picked


def hard_majority(preds_list: list[np.ndarray], tie_break: np.ndarray) -> np.ndarray:
    mat = np.column_stack(preds_list)
    counts = np.stack([(mat == c).sum(axis=1) for c in range(3)], axis=1)
    max_c = counts.max(axis=1, keepdims=True)
    is_tie = (counts == max_c).sum(axis=1) > 1
    out = counts.argmax(axis=1)
    out[is_tie] = tie_break[is_tie]
    return out


def main() -> None:
    ensure_dirs()
    dv = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_dev.parquet")
    sem_dv = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_dev.csv")
    qt_dv = pd.read_parquet(LOCAL_CACHE_DIR / "qtype_15_dev.parquet")

    y = dv["gold_3class_idx"].to_numpy(int)
    df_tmp = pd.DataFrame({
        "turn_key": dv["turn_key"].to_numpy(),
        "clarity_label": dv["gold_3class"].to_numpy(),
        "strict_same": dv["strict_same"].to_numpy(),
        "strict_mixed": dv["strict_mixed"].to_numpy(),
        "strict_mixed_two": dv["strict_mixed_two"].to_numpy(),
    }, index=dv.index)

    curve_rows = []
    # Run across primary anchor ensemble_raw (Tier A) and struct_routed_3route (Tier B diagnostic)
    for anchor in ["ensemble_raw", "struct_routed_3route"]:
        p_int = dv[f"pred__{anchor}"].to_numpy(int)
        sigs = build_inference_signals(dv, sem_dv, qt_dv, anchor)
        # Add interpretable combo rule score
        def _z(x):
            xf = np.nan_to_num(x, nan=0.0)
            s = np.std(xf)
            return (xf - np.mean(xf)) / (s if s > 1e-9 else 1.0)
        sigs["interpretable_combo_rule"] = (
            _z(sigs["inv_margin"]) + _z(sigs["b9_jsd"]) + 0.5 * _z(sigs["is_hard_qtype"]) + 0.5 * _z(sigs["turn_best_sent_collision"])
        )

        # Ranker / Ensemble contradiction proxy: disagree between ensemble_raw and roberta_ce3 or trad_vs_neural
        sigs["ensemble_contradiction"] = (
            (dv["pred__roberta_ce3"].to_numpy(int) != dv[f"pred__{anchor}"].to_numpy(int)).astype(float)
            + sigs["trad_vs_neural_disagree"]
            + 0.5 * sigs["inv_margin"]
        )

        policies = [
            ("low_confidence", "inv_max_prob", "inference_rule"),
            ("high_entropy", "entropy", "inference_rule"),
            ("inv_margin", "inv_margin", "inference_rule"),
            ("b9_jsd_disagree", "b9_jsd", "inference_rule"),
            ("b9_vote_entropy", "b9_vote_entropy", "inference_rule"),
            ("b9_disagreement_rate", "b9_disagreement_rate", "inference_rule"),
            ("trad_vs_neural", "trad_vs_neural_disagree", "inference_rule"),
            ("multi_question", "is_strict_multi", "inference_rule"),
            ("long_answer", "answer_words", "inference_rule"),
            ("hard_qtype", "is_hard_qtype", "inference_rule"),
            ("semantic_collision", "turn_best_sent_collision", "inference_rule"),
            ("ensemble_contradiction", "ensemble_contradiction", "inference_rule"),
            ("interpretable_combo", "interpretable_combo_rule", "inference_rule"),
        ]

        for llm in ["cse_uoi_s2", "clac_prompt_ens"]:
            p_llm = dv[f"pred__{llm}"].to_numpy(int)
            c_int = (p_int == y)
            c_llm = (p_llm == y)
            # Non-deployable oracle priority scores
            ora_err_score = (~c_int).astype(float) + 1e-4 * sigs["inv_max_prob"]
            ora_resc_score = np.where((~c_int) & c_llm, 2.0, np.where(c_int & (~c_llm), -1.0, 0.0))

            for b in BUDGETS:
                # J1: Random baseline (200 seeds averaged)
                rng = np.random.default_rng(42 + int(b * 1000))
                f1s, accs, nets = [], [], []
                k_rand = int(round(len(y) * b))
                for _ in range(200):
                    rm = np.zeros(len(y), dtype=bool)
                    if k_rand > 0:
                        rm[rng.choice(len(y), size=k_rand, replace=False)] = True
                    pr = np.where(rm, p_llm, p_int)
                    f1s.append(macro_f1_idx(y, pr))
                    accs.append(float((pr == y).mean()))
                    nets.append(int((pr == y).sum() - c_int.sum()))
                curve_rows.append({
                    "anchor": anchor, "llm": llm, "level": "row", "policy": "random_200seed",
                    "validity": "baseline", "budget_target": b,
                    "routed_rows": k_rand, "actual_budget": round(k_rand / len(y), 4),
                    "turn_joint_calls": np.nan, "est_tokens_row": round(float(k_rand * 520)),
                    "est_tokens_turn_joint": np.nan,
                    "macro_f1": round(float(np.mean(f1s)), 4),
                    "accuracy": round(float(np.mean(accs)), 4),
                    "f1_cr": np.nan, "f1_amb": np.nan, "f1_cnr": np.nan,
                    "mixed_exact": np.nan, "same_exact": np.nan, "same_false_div": np.nan, "same_const_wrong": np.nan,
                    "rescue_count": np.nan, "regression_count": np.nan,
                    "net_benefit": round(float(np.mean(nets)), 2),
                    "gain_per_100_calls": round(float(np.mean(nets) / max(k_rand, 1) * 100), 2) if k_rand > 0 else 0.0,
                })

                # J2: Inference-time policies (Row-level with 1,000-trial tie-breaking matching rescue_predictability.csv!)
                k_row = 0 if b <= 0.0 else (len(y) if b >= 1.0 else max(1, int(round(len(y) * b))))
                for pname, skey, val_tag in policies:
                    levels = ["row", "turn"] if pname in ["low_confidence", "inv_margin", "b9_jsd_disagree", "interpretable_combo"] else ["row"]
                    for lvl in levels:
                        if lvl == "row":
                            ev = eval_routing_row_tie_aware(
                                sigs[skey], y, p_int, p_llm, df_tmp, dv,
                                k=k_row, n_trials=1000, seed=2026, prompt_overhead_tok=PROMPT_OVERHEAD_TOK,
                            )
                            n_rows = int(ev["routed_rows"])
                            curve_rows.append({
                                "anchor": anchor, "llm": llm, "level": lvl, "policy": pname,
                                "validity": val_tag, "budget_target": b,
                                "routed_rows": n_rows, "actual_budget": round(float(ev["actual_budget"]), 4),
                                "turn_joint_calls": round(float(ev["turn_joint_calls"]), 2),
                                "est_tokens_row": round(float(ev["est_tokens_row"])),
                                "est_tokens_turn_joint": round(float(ev["est_tokens_turn_joint"])),
                                "n_tied_at_cut": int(ev["n_tied_at_cut"]),
                                "has_tie_ambiguity": bool(ev["has_tie_ambiguity"]),
                                "macro_f1": round(float(ev["macro_f1"]), 4),
                                "macro_f1_ci95_lo": round(float(ev["macro_f1_ci95_lo"]), 4),
                                "macro_f1_ci95_hi": round(float(ev["macro_f1_ci95_hi"]), 4),
                                "accuracy": round(float(ev["accuracy"]), 4),
                                "f1_cr": round(float(ev["f1_cr"]), 4),
                                "f1_amb": round(float(ev["f1_amb"]), 4),
                                "f1_cnr": round(float(ev["f1_cnr"]), 4),
                                "mixed_exact": round(float(ev["mixed_exact"]), 2),
                                "same_exact": round(float(ev["same_exact"]), 2),
                                "same_false_div": round(float(ev["same_false_div"]), 2),
                                "same_const_wrong": round(float(ev["same_const_wrong"]), 2),
                                "rescue_count": round(float(ev["rescue_count"]), 4),
                                "regression_count": round(float(ev["regression_count"]), 4),
                                "net_benefit": round(float(ev["net_benefit"]), 4),
                                "net_benefit_ci95_lo": round(float(ev["net_benefit_ci95_lo"]), 4),
                                "net_benefit_ci95_hi": round(float(ev["net_benefit_ci95_hi"]), 4),
                                "gain_per_100_calls": round(float(ev["net_benefit"]) / max(n_rows, 1) * 100, 2) if n_rows > 0 else 0.0,
                            })
                        else:
                            rm = route_top_budget(sigs[skey], b, dv, level=lvl)
                            pred = np.where(rm, p_llm, p_int)
                            ev = eval_preds(df_tmp, y, pred, p_int)
                            n_tcalls, tok_t = est_tokens_turn_joint(dv, rm)
                            n_rows = int(rm.sum())
                            curve_rows.append({
                                "anchor": anchor, "llm": llm, "level": lvl, "policy": pname,
                                "validity": val_tag, "budget_target": b,
                                "routed_rows": n_rows, "actual_budget": round(n_rows / len(y), 4),
                                "turn_joint_calls": n_tcalls, "est_tokens_row": est_tokens_row(dv, rm),
                                "est_tokens_turn_joint": tok_t,
                                "n_tied_at_cut": np.nan, "has_tie_ambiguity": np.nan,
                                "macro_f1": round(ev["macro_f1"], 4),
                                "macro_f1_ci95_lo": round(ev["macro_f1"], 4),
                                "macro_f1_ci95_hi": round(ev["macro_f1"], 4),
                                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items() if k != "macro_f1"},
                                "net_benefit_ci95_lo": float(ev["net_benefit"]),
                                "net_benefit_ci95_hi": float(ev["net_benefit"]),
                                "gain_per_100_calls": round(ev["net_benefit"] / max(n_rows, 1) * 100, 2) if n_rows > 0 else 0.0,
                            })

                # Cross-fitted policy selection across URL folds (guards against Dev rule overfitting!)
                cands = ["inv_max_prob", "entropy", "inv_margin", "b9_jsd", "is_strict_multi", "is_hard_qtype", "interpretable_combo_rule"]
                rm_cf, _ = url_crossfit_rule_routing(dv, sigs, y, p_int, p_llm, b, cands)
                ev_cf = eval_preds(df_tmp, y, np.where(rm_cf, p_llm, p_int), p_int)
                n_tcalls, tok_t = est_tokens_turn_joint(dv, rm_cf)
                curve_rows.append({
                    "anchor": anchor, "llm": llm, "level": "row", "policy": "url_crossfit_selector",
                    "validity": "cross_fitted_by_url", "budget_target": b,
                    "routed_rows": int(rm_cf.sum()), "actual_budget": round(int(rm_cf.sum()) / len(y), 4),
                    "turn_joint_calls": n_tcalls, "est_tokens_row": est_tokens_row(dv, rm_cf),
                    "est_tokens_turn_joint": tok_t,
                    **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev_cf.items()},
                    "gain_per_100_calls": round(ev_cf["net_benefit"] / max(int(rm_cf.sum()), 1) * 100, 2) if rm_cf.sum() > 0 else 0.0,
                })

                # J5: Non-deployable Oracle Routing
                for opname, oscore in [("oracle_perfect_error_det", ora_err_score), ("oracle_perfect_llm_rescue", ora_resc_score)]:
                    rm_o = route_top_budget(oscore, b, dv, level="row")
                    ev_o = eval_preds(df_tmp, y, np.where(rm_o, p_llm, p_int), p_int)
                    n_tcalls, tok_t = est_tokens_turn_joint(dv, rm_o)
                    curve_rows.append({
                        "anchor": anchor, "llm": llm, "level": "row", "policy": opname,
                        "validity": "NON_DEPLOYABLE_ORACLE", "budget_target": b,
                        "routed_rows": int(rm_o.sum()), "actual_budget": round(int(rm_o.sum()) / len(y), 4),
                        "turn_joint_calls": n_tcalls, "est_tokens_row": est_tokens_row(dv, rm_o),
                        "est_tokens_turn_joint": tok_t,
                        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev_o.items()},
                        "gain_per_100_calls": round(ev_o["net_benefit"] / max(int(rm_o.sum()), 1) * 100, 2) if rm_o.sum() > 0 else 0.0,
                    })

    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(OUT_DIR / "routing_budget_curves.csv", index=False)

    # J3: Parallel Interaction Policies (strict hard-label voting; ZERO fabricated LLM probs!)
    p_ens = dv["pred__ensemble_raw"].to_numpy(int)
    p_sr3 = dv["pred__struct_routed_3route"].to_numpy(int)
    p_l3b = dv["pred__l3b_lr9to3"].to_numpy(int)
    p_rob = dv["pred__roberta_ce3"].to_numpy(int)
    p_cse1 = dv["pred__cse_uoi_s1"].to_numpy(int)
    p_cse2 = dv["pred__cse_uoi_s2"].to_numpy(int)
    p_clac = dv["pred__clac_prompt_ens"].to_numpy(int)
    p_cenc = dv["pred__clac_encoder_ens"].to_numpy(int)
    p_grok = dv["pred__ext_grok"].to_numpy(int)
    p_gemc = dv["pred__ext_gemini_cse"].to_numpy(int)
    p_gpt5 = dv["pred__ext_gpt5"].to_numpy(int)
    p_gem3 = dv["pred__ext_gemini3_flash"].to_numpy(int)
    p_qwen = dv["pred__ext_qwen3_235b"].to_numpy(int)

    # Internal unanimity (Base-9)
    b9_mat = np.column_stack([dv[f"pred__{m}"].to_numpy(int) for m in BASE9_MODELS])
    int_unanim = np.array([len(set(r)) == 1 for r in b9_mat], dtype=bool)
    llm5_mat = np.column_stack([p_grok, p_gemc, p_gpt5, p_gem3, p_qwen])
    llm5_unanim = np.array([len(set(r)) == 1 for r in llm5_mat], dtype=bool)
    llm2_agree = (p_cse2 == p_clac)

    par_policies = {
        "Internal_Ensemble_Raw_only": (p_ens, 0),
        "Internal_StructRouted_3Route_only": (p_sr3, 0),
        "External_CSE_UOI_S2_only": (p_cse2, 308),
        "External_CLaC_Prompt_only": (p_clac, 308),
        "External_CLaC_Encoder_only": (p_cenc, 0),
        "Majority_Vote_EnsRaw_CSE2_CLaCPrompt": (hard_majority([p_ens, p_cse2, p_clac], tie_break=p_cse2), 616),
        "Majority_Vote_FamilyBalanced_L3b_Rob_CLaCEnc_CSE2_CLaCP": (hard_majority([p_l3b, p_rob, p_cenc, p_cse2, p_clac], tie_break=p_cse2), 616),
        "TwoLLM_Agree_Else_EnsRaw": (np.where(llm2_agree, p_cse2, p_ens), 616),
        "TwoLLM_Agree_Else_SR3": (np.where(llm2_agree, p_cse2, p_sr3), 616),
        "InternalUnanimous_Keep_Else_CSE2": (np.where(int_unanim, p_ens, p_cse2), int((~int_unanim).sum())),
        "InternalUnanimous_Keep_Else_TwoLLMAgreeOrEns": (np.where(int_unanim, p_ens, np.where(llm2_agree, p_cse2, p_ens)), int((~int_unanim).sum() * 2)),
        "External5LLM_Majority_TieBreak_EnsRaw": (hard_majority([p_grok, p_gemc, p_gpt5, p_gem3, p_qwen], tie_break=p_ens), 5 * 308),
        "External5LLM_Unanimous_Else_EnsRaw": (np.where(llm5_unanim, p_grok, p_ens), 5 * 308),
        "TwoLLM_Disagree_Rule_Keep_ClearNonReply_Veto": (
            np.where(llm2_agree, p_cse2, np.where((p_ens == 2) & ((p_cse2 == 2) | (p_clac == 2)), 2, p_cse2)), 616
        ),
        "Always_Trust_CSE2_Except_Internal_HighConf085": (
            np.where(dv["maxp__ensemble_raw"].to_numpy(float) >= 0.85, p_ens, p_cse2),
            int((dv["maxp__ensemble_raw"].to_numpy(float) < 0.85).sum()),
        ),
        "ORACLE_Best_of_EnsRaw_CSE2_CLaCPrompt": (
            np.where(p_ens == y, p_ens, np.where(p_cse2 == y, p_cse2, p_clac)), 616
        ),
    }

    par_rows = []
    for pname, (pred, llm_calls) in par_policies.items():
        ev = eval_preds(df_tmp, y, pred, p_ens)
        par_rows.append({
            "policy": pname,
            "est_llm_calls": llm_calls,
            "validity": "NON_DEPLOYABLE_ORACLE" if pname.startswith("ORACLE") else "hard_label_simulation",
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()},
        })
    par_df = pd.DataFrame(par_rows)
    par_df.to_csv(OUT_DIR / "parallel_interaction_summary.csv", index=False)

    # Disjoint-URL Dev (n=190) routing & parallel baseline summary
    tr_df = pd.read_parquet(LOCAL_CACHE_DIR / "master_error_matrix_train_oof.parquet")
    tr_urls = set(tr_df["url_key"].unique())
    disj_idx = np.flatnonzero(~dv["url_key"].isin(tr_urls).to_numpy(bool))
    dv_d = dv.iloc[disj_idx].reset_index(drop=True)
    sem_d = sem_dv.iloc[disj_idx].reset_index(drop=True)
    qt_d = qt_dv.iloc[disj_idx].reset_index(drop=True)
    y_d = dv_d["gold_3class_idx"].to_numpy(int)
    p_ens_d = dv_d["pred__ensemble_raw"].to_numpy(int)
    p_sr3_d = dv_d["pred__struct_routed_3route"].to_numpy(int)
    p_cse2_d = dv_d["pred__cse_uoi_s2"].to_numpy(int)
    p_clac_d = dv_d["pred__clac_prompt_ens"].to_numpy(int)
    df_tmp_d = pd.DataFrame({
        "turn_key": dv_d["turn_key"].to_numpy(),
        "clarity_label": dv_d["gold_3class"].to_numpy(),
        "strict_same": dv_d["strict_same"].to_numpy(),
        "strict_mixed": dv_d["strict_mixed"].to_numpy(),
        "strict_mixed_two": dv_d["strict_mixed_two"].to_numpy(),
    }, index=dv_d.index)
    sigs_d = build_inference_signals(dv_d, sem_d, qt_d, "ensemble_raw")

    d190_rows = []
    # Baselines & parallel policies on Disjoint-190
    d_par = [
        ("Internal_Ensemble_Raw_only", p_ens_d, 0),
        ("Internal_StructRouted_3Route_only", p_sr3_d, 0),
        ("External_CLaC_Prompt_only", p_clac_d, len(dv_d)),
        ("External_CSE_UOI_S2_only", p_cse2_d, len(dv_d)),
        ("Majority_Vote_EnsRaw_CSE2_CLaCPrompt", hard_majority([p_ens_d, p_cse2_d, p_clac_d], tie_break=p_cse2_d), 2 * len(dv_d)),
        ("External5LLM_Majority_TieBreak_EnsRaw", hard_majority([
            dv_d["pred__ext_grok"].to_numpy(int),
            dv_d["pred__ext_gemini_cse"].to_numpy(int),
            dv_d["pred__ext_gpt5"].to_numpy(int),
            dv_d["pred__ext_gemini3_flash"].to_numpy(int),
            dv_d["pred__ext_qwen3_235b"].to_numpy(int),
        ], tie_break=p_ens_d), 5 * len(dv_d)),
    ]
    for pname, pred, calls in d_par:
        ev = eval_preds(df_tmp_d, y_d, pred, p_ens_d)
        d190_rows.append({
            "kind": "parallel_or_baseline", "policy": pname, "budget_target": round(calls / len(dv_d), 2),
            "routed_rows": calls, "n_rows": len(dv_d), "n_tied_at_cut": 0, "has_tie_ambiguity": False,
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()},
            "net_benefit_ci95_lo": float(ev["net_benefit"]), "net_benefit_ci95_hi": float(ev["net_benefit"]),
        })
    # Key routing rules at 10%, 25%, 50% on Disjoint-190 (ensemble_raw -> cse_uoi_s2)
    for b in [0.10, 0.25, 0.50]:
        k_d = max(1, int(round(len(dv_d) * b)))
        for pname, skey in [
            ("low_confidence", "inv_max_prob"),
            ("high_entropy", "entropy"),
            ("inv_margin", "inv_margin"),
            ("b9_vote_entropy", "b9_vote_entropy"),
            ("b9_disagreement_rate", "b9_disagreement_rate"),
            ("semantic_collision", "turn_best_sent_collision"),
            ("answer_words", "answer_words"),
        ]:
            ev = eval_routing_row_tie_aware(
                sigs_d[skey], y_d, p_ens_d, p_cse2_d, df_tmp_d, dv_d,
                k=k_d, n_trials=1000, seed=2026, prompt_overhead_tok=PROMPT_OVERHEAD_TOK,
            )
            d190_rows.append({
                "kind": "selective_routing_to_cse_s2", "policy": pname, "budget_target": b,
                "routed_rows": k_d, "n_rows": len(dv_d),
                "n_tied_at_cut": int(ev["n_tied_at_cut"]), "has_tie_ambiguity": bool(ev["has_tie_ambiguity"]),
                "macro_f1": round(float(ev["macro_f1"]), 4),
                "accuracy": round(float(ev["accuracy"]), 4),
                "f1_cr": round(float(ev["f1_cr"]), 4), "f1_amb": round(float(ev["f1_amb"]), 4), "f1_cnr": round(float(ev["f1_cnr"]), 4),
                "mixed_exact": round(float(ev["mixed_exact"]), 2), "same_exact": round(float(ev["same_exact"]), 2),
                "same_false_div": round(float(ev["same_false_div"]), 2), "same_const_wrong": round(float(ev["same_const_wrong"]), 2),
                "rescue_count": round(float(ev["rescue_count"]), 4), "regression_count": round(float(ev["regression_count"]), 4),
                "net_benefit": round(float(ev["net_benefit"]), 4),
                "net_benefit_ci95_lo": round(float(ev["net_benefit_ci95_lo"]), 4),
                "net_benefit_ci95_hi": round(float(ev["net_benefit_ci95_hi"]), 4),
            })
    d190_df = pd.DataFrame(d190_rows)
    d190_df.to_csv(OUT_DIR / "disjoint190_routing_summary.csv", index=False)

    print("=== J4: BUDGET CURVE SNAPSHOT (DEV, ENSEMBLE_RAW -> CSE_UOI_S2, ROW-LEVEL, 25% BUDGET) ===")
    snap25 = curves_df[
        (curves_df["anchor"] == "ensemble_raw")
        & (curves_df["llm"] == "cse_uoi_s2")
        & (curves_df["level"] == "row")
        & (curves_df["budget_target"] == 0.25)
    ].sort_values("net_benefit", ascending=False)
    print(snap25[["policy", "routed_rows", "n_tied_at_cut", "macro_f1", "rescue_count", "regression_count", "net_benefit", "net_benefit_ci95_lo", "net_benefit_ci95_hi"]].to_string(index=False))
    print("\n=== DISJOINT-URL DEV (n=190) SNAPSHOT ===")
    print(d190_df[d190_df["budget_target"].isin([0.0, 0.25, 1.0, 2.0])][["kind", "policy", "budget_target", "macro_f1", "mixed_exact", "same_false_div", "rescue_count", "regression_count", "net_benefit"]].to_string(index=False))
    print("\n=== J3: PARALLEL INTERACTION SUMMARY ===")
    print(par_df[["policy", "est_llm_calls", "macro_f1", "accuracy", "mixed_exact", "same_false_div", "net_benefit"]].to_string(index=False))


if __name__ == "__main__":
    main()
