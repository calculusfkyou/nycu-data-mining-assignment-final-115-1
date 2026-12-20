"""Dual-split (Full Dev 308 + Disjoint-URL Dev 190) evaluator for CLARITY Phase 5 experiments."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config import CACHE_P5_DIR, EM_LOCAL_CACHE, LABELS, LABEL_TO_IDX, OUT_P5_DIR, SUBQ_OUT_DIR, ensure_p5_dirs  # noqa: E402
from common_em import (  # noqa: E402
    compute_net_utility_metrics,
    eval_routing_row_tie_aware,
    exact_mcnemar,
    macro_f1_idx,
    mixed_turn_breakdown,
    same_turn_breakdown,
    url_bootstrap_macro_f1_diff,
)
from uncertainty_analysis import build_inference_signals  # noqa: E402
from utility_router import (  # noqa: E402
    DEFAULT_ROUTER_FEATURES,
    LearnedNetUtilityRouter,
    cross_fit_utility_scores_by_url,
)


def load_train_matrices() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_train_oof.parquet").reset_index(drop=True)
    sem_tr = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_train.csv")
    qt_tr = pd.read_parquet(EM_LOCAL_CACHE / "qtype_15_train.parquet")
    return tr, sem_tr, qt_tr


def fit_train_utility_router(
    train_cache_path: Path,
    exp_name: str,
    c_reg: float = 0.5,
) -> tuple[LearnedNetUtilityRouter, pd.DataFrame]:
    """Fit LearnedNetUtilityRouter strictly on Train 3,448 OOF (ZERO Dev leakage)."""
    tr, sem_tr, qt_tr = load_train_matrices()
    tr_pred, _ = load_predictions_from_jsonl(train_cache_path, exp_name, expected_n=len(tr))
    sigs_tr = build_inference_signals(tr, sem_tr, qt_tr, "ensemble_raw")
    feat_tr = pd.DataFrame({c: sigs_tr[c] for c in DEFAULT_ROUTER_FEATURES})
    y_tr = tr["gold_3class_idx"].to_numpy(int)
    p_int_tr = tr["pred__ensemble_raw"].to_numpy(int)
    p_llm_tr = np.array([LABEL_TO_IDX[str(v)] for v in tr_pred["clarity_from_9class"]], dtype=int)
    outcome_tr = np.where((p_int_tr != y_tr) & (p_llm_tr == y_tr), 1, np.where((p_int_tr == y_tr) & (p_llm_tr != y_tr), -1, 0))

    router = LearnedNetUtilityRouter(feature_cols=DEFAULT_ROUTER_FEATURES, c_reg=c_reg)
    router.fit(feat_tr, outcome_tr)

    # Extract standardized coefficients for interpretability
    coef_r = router.clf_rescue.coef_[0] if router._const_p_rescue is None else np.zeros(len(DEFAULT_ROUTER_FEATURES))
    coef_h = router.clf_harm.coef_[0] if router._const_p_harm is None else np.zeros(len(DEFAULT_ROUTER_FEATURES))
    w_rows = []
    for f, cr, ch in zip(DEFAULT_ROUTER_FEATURES, coef_r, coef_h):
        w_rows.append({
            "feature": f,
            "coef_rescue": round(float(cr), 5),
            "coef_harm": round(float(ch), 5),
            "coef_net_diff": round(float(cr - ch), 5),
            "train_n": len(tr),
            "train_rescue_n": int((outcome_tr == 1).sum()),
            "train_harm_n": int((outcome_tr == -1).sum()),
        })
    weights_df = pd.DataFrame(w_rows).sort_values("coef_net_diff", ascending=False).reset_index(drop=True)
    return router, weights_df


def load_dev_matrices() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    tr = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_train_oof.parquet")
    dv = pd.read_parquet(EM_LOCAL_CACHE / "master_error_matrix_dev.parquet")
    sem_dv = pd.read_csv(SUBQ_OUT_DIR / "semantic_evidence_dev.csv")
    qt_dv = pd.read_parquet(EM_LOCAL_CACHE / "qtype_15_dev.parquet")
    tr_urls = set(tr["url_key"].unique())
    disj_mask = ~dv["url_key"].isin(tr_urls).to_numpy(bool)
    return dv, sem_dv, qt_dv, disj_mask


def load_predictions_from_jsonl(cache_path: Path, exp_name: str, expected_n: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Expand turn-level or row-level JSONL cache records into an exact row_idx-aligned DataFrame."""
    rows: list[dict[str, Any]] = []
    tot_calls = 0
    tot_ptok = 0
    tot_ctok = 0
    tot_lat = 0.0
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("exp_name") != exp_name:
                continue
            tot_calls += int(rec.get("n_calls", 1))
            tot_ptok += int(rec.get("prompt_tokens", 0))
            tot_ctok += int(rec.get("completion_tokens", 0))
            tot_lat += float(rec.get("latency_ms", 0.0))
            for item in rec["row_predictions"]:
                rows.append(item)
    if not rows:
        raise ValueError(f"No records for exp_name='{exp_name}' in {cache_path}")
    pred_df = pd.DataFrame(rows).sort_values("row_idx").drop_duplicates("row_idx", keep="last").reset_index(drop=True)
    if len(pred_df) != expected_n:
        raise ValueError(f"Expected {expected_n} aligned row predictions for {exp_name}, got {len(pred_df)}")
    cost = {
        "n_calls": tot_calls,
        "prompt_tokens": tot_ptok,
        "completion_tokens": tot_ctok,
        "total_tokens": tot_ptok + tot_ctok,
        "total_latency_s": round(tot_lat / 1000.0, 2),
    }
    return pred_df, cost


def evaluate_subset(
    dv_sub: pd.DataFrame,
    pred_sub: pd.DataFrame,
    subset_name: str,
    exp_name: str,
    cost_info: dict[str, Any] | None = None,
    baseline_pred_idx: np.ndarray | None = None,
    baseline_name: str = "ensemble_raw",
    n_boot: int = 5000,
) -> dict[str, Any]:
    y = dv_sub["gold_3class_idx"].to_numpy(int)
    urls = dv_sub["url_key"].to_numpy()
    p_map = np.array([LABEL_TO_IDX[str(v)] for v in pred_sub["clarity_from_9class"]], dtype=int)
    p_dir = np.array([LABEL_TO_IDX[str(v)] for v in pred_sub["clarity_3class_direct"]], dtype=int)
    p_base = baseline_pred_idx if baseline_pred_idx is not None else dv_sub["pred__ensemble_raw"].to_numpy(int)

    f1_pc = f1_score(y, p_map, labels=[0, 1, 2], average=None, zero_division=0)
    f1_dir = float(f1_score(y, p_dir, labels=[0, 1, 2], average="macro", zero_division=0))
    df_tmp = pd.DataFrame({
        "turn_key": dv_sub["turn_key"].to_numpy(),
        "clarity_label": dv_sub["gold_3class"].to_numpy(),
        "strict_same": dv_sub["strict_same"].to_numpy(),
        "strict_mixed": dv_sub["strict_mixed"].to_numpy(),
        "strict_mixed_two": dv_sub["strict_mixed_two"].to_numpy(),
    }, index=dv_sub.index)
    mb = mixed_turn_breakdown(df_tmp, p_map, "strict_mixed")
    sb = same_turn_breakdown(df_tmp, p_map)

    c_new = (p_map == y)
    c_base = (p_base == y)
    resc = int((~c_base & c_new).sum())
    harm = int((c_base & ~c_new).sum())
    df1, ci_lo, ci_hi = url_bootstrap_macro_f1_diff(urls, y, p_map, p_base, n_boot=n_boot, seed=42)
    _, _, p_mcn = exact_mcnemar(c_base, c_new)

    rec: dict[str, Any] = {
        "exp_name": exp_name,
        "eval_subset": subset_name,
        "n_rows": len(dv_sub),
        "macro_f1_9to3": round(float(f1_pc.mean()), 4),
        "macro_f1_direct3": round(f1_dir, 4),
        "accuracy": round(float(c_new.mean()), 4),
        "f1_cr": round(float(f1_pc[0]), 4),
        "f1_amb": round(float(f1_pc[1]), 4),
        "f1_cnr": round(float(f1_pc[2]), 4),
        "projection_match_rate": round(float(pred_sub["projection_match"].mean()), 4) if "projection_match" in pred_sub.columns else np.nan,
        "quote_grounded_rate": round(float(pred_sub["quote_grounded"].mean()), 4) if "quote_grounded" in pred_sub.columns else np.nan,
        "mixed_n": mb["n"],
        "mixed_exact": mb["exact"],
        "mixed_collapsed": mb["failed_constant"],
        "same_n": sb["n"],
        "same_exact": sb["same_exact"],
        "same_false_div": sb["same_false_div"],
        "same_const_wrong": sb["same_const_wrong"],
        "baseline": baseline_name,
        "df1_vs_baseline": round(df1, 4),
        "df1_ci95_lo": round(ci_lo, 4),
        "df1_ci95_hi": round(ci_hi, 4),
        "mcnemar_p": round(p_mcn, 5),
        "rescues": resc,
        "regressions": harm,
        "net_benefit": resc - harm,
    }
    if cost_info:
        rec.update(cost_info)
    return rec


def evaluate_routing_curves(
    dv: pd.DataFrame,
    sem_dv: pd.DataFrame,
    qt_dv: pd.DataFrame,
    disj_mask: np.ndarray,
    pred_df: pd.DataFrame,
    exp_name: str,
    budgets: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0),
    n_trials: int = 1000,
    train_router: LearnedNetUtilityRouter | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate tie-aware selective routing & net-utility metrics on BOTH Dev 308 and Disjoint-190,
    including LearnedNetUtilityRouter (URL cross-fitted AND optional zero-Dev-leakage Train-OOF fit).
    """
    p_llm_all = np.array([LABEL_TO_IDX[str(v)] for v in pred_df["clarity_from_9class"]], dtype=int)
    p_int_all = dv["pred__ensemble_raw"].to_numpy(int)
    y_all = dv["gold_3class_idx"].to_numpy(int)
    heuristic_signals = ["entropy", "inv_max_prob", "b9_vote_entropy", "b9_disagreement_rate", "turn_best_sent_collision", "answer_words"]

    curve_rows = []
    util_rows = []
    for subset_name, idx in [("dev_all_308", np.arange(len(dv))), ("dev_disjoint_190", np.flatnonzero(disj_mask))]:
        dv_s = dv.iloc[idx].reset_index(drop=True)
        sem_s = sem_dv.iloc[idx].reset_index(drop=True)
        qt_s = qt_dv.iloc[idx].reset_index(drop=True)
        sigs_s = build_inference_signals(dv_s, sem_s, qt_s, "ensemble_raw")
        y_s = y_all[idx]
        pi_s = p_int_all[idx]
        pl_s = p_llm_all[idx]
        outcome = np.where((pi_s != y_s) & (pl_s == y_s), 1, np.where((pi_s == y_s) & (pl_s != y_s), -1, 0))
        df_tmp = pd.DataFrame({
            "turn_key": dv_s["turn_key"].to_numpy(),
            "clarity_label": dv_s["gold_3class"].to_numpy(),
            "strict_same": dv_s["strict_same"].to_numpy(),
            "strict_mixed": dv_s["strict_mixed"].to_numpy(),
            "strict_mixed_two": dv_s["strict_mixed_two"].to_numpy(),
        }, index=dv_s.index)

        # Collect all scoring signals: 6 heuristics + LearnedNetUtilityRouter (URL cross-fit + optional Train-OOF)
        score_map: dict[str, tuple[np.ndarray, str]] = {
            s: (sigs_s[s], "inference_rule") for s in heuristic_signals
        }
        feat_s = pd.DataFrame({c: sigs_s[c] for c in DEFAULT_ROUTER_FEATURES})
        u_cf = cross_fit_utility_scores_by_url(feat_s, outcome, dv_s["url_key"].to_numpy(), n_folds=5, c_reg=0.5)
        score_map["learned_u_hat_url_crossfit"] = (u_cf, "learned_url_crossfit")
        if train_router is not None:
            u_tr = train_router.predict_utility(feat_s)
            score_map["learned_u_hat_train_oof"] = (u_tr, "learned_train_oof_zero_dev_leak")

        for sname, (sval, validity) in score_map.items():
            um = compute_net_utility_metrics(sval, outcome, n_trials=n_trials, seed=2026)
            util_rows.append({"exp_name": exp_name, "eval_subset": subset_name, "signal": sname, "validity": validity, **um})
            for b in budgets:
                k = 0 if b <= 0.0 else (len(y_s) if b >= 1.0 else max(1, int(round(len(y_s) * b))))
                ev = eval_routing_row_tie_aware(sval, y_s, pi_s, pl_s, df_tmp, dv_s, k=k, n_trials=n_trials, seed=2026)
                curve_rows.append({
                    "exp_name": exp_name, "eval_subset": subset_name, "signal": sname, "validity": validity, "budget_target": b,
                    **{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in ev.items()},
                })

        # Add 200-seed random expectation baseline for direct visual/numerical comparison
        for b in budgets:
            k = 0 if b <= 0.0 else (len(y_s) if b >= 1.0 else max(1, int(round(len(y_s) * b))))
            rng = np.random.default_rng(42 + int(b * 1000))
            f1s, nets, rescs, regs = [], [], [], []
            c_int = (pi_s == y_s)
            c_llm = (pl_s == y_s)
            for _ in range(200):
                rm = np.zeros(len(y_s), dtype=bool)
                if k > 0:
                    rm[rng.choice(len(y_s), size=k, replace=False)] = True
                pr = np.where(rm, pl_s, pi_s)
                f1s.append(macro_f1_idx(y_s, pr))
                r = int((~c_int & c_llm & rm).sum())
                h = int((c_int & ~c_llm & rm).sum())
                rescs.append(r); regs.append(h); nets.append(r - h)
            curve_rows.append({
                "exp_name": exp_name, "eval_subset": subset_name, "signal": "random_200seed", "validity": "baseline", "budget_target": b,
                "routed_rows": k, "actual_budget": round(k / len(y_s), 4),
                "macro_f1": round(float(np.mean(f1s)), 4),
                "rescue_count": round(float(np.mean(rescs)), 4),
                "regression_count": round(float(np.mean(regs)), 4),
                "net_benefit": round(float(np.mean(nets)), 4),
            })
    return pd.DataFrame(curve_rows), pd.DataFrame(util_rows)


def evaluate_experiment_cache(
    cache_path: Path,
    exp_name: str,
    out_dir: Path = OUT_P5_DIR,
    n_boot: int = 5000,
    n_tie_trials: int = 1000,
    train_cache_path: Path | None = None,
    tag: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_p5_dirs(out_dir, cache_path.parent)
    dv, sem_dv, qt_dv, disj_mask = load_dev_matrices()
    pred_df, cost = load_predictions_from_jsonl(cache_path, exp_name, expected_n=len(dv))
    stem = f"{exp_name}_{tag}" if tag else exp_name

    train_router: LearnedNetUtilityRouter | None = None
    if train_cache_path is not None and train_cache_path.exists():
        train_router, weights_df = fit_train_utility_router(train_cache_path, exp_name)
        weights_df.to_csv(out_dir / f"utility_router_weights_{stem}.csv", index=False)

    s_all = evaluate_subset(dv, pred_df, "dev_all_308", stem, cost_info=cost, n_boot=n_boot)
    s_d190 = evaluate_subset(
        dv.iloc[np.flatnonzero(disj_mask)].reset_index(drop=True),
        pred_df.iloc[np.flatnonzero(disj_mask)].reset_index(drop=True),
        "dev_disjoint_190",
        stem,
        cost_info=None,
        n_boot=n_boot,
    )
    summary_df = pd.DataFrame([s_all, s_d190])
    curves_df, util_df = evaluate_routing_curves(
        dv, sem_dv, qt_dv, disj_mask, pred_df, stem, n_trials=n_tie_trials, train_router=train_router
    )

    summary_df.to_csv(out_dir / f"summary_{stem}.csv", index=False)
    curves_df.to_csv(out_dir / f"routing_curves_{stem}.csv", index=False)
    util_df.to_csv(out_dir / f"net_utility_{stem}.csv", index=False)
    return summary_df, curves_df, util_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 5 LLM experiment JSONL cache on Dev 308 & Disjoint-190.")
    parser.add_argument("--exp", required=True, help="Experiment name (e.g. exp1_direct, exp2_joint, exp3_evidence)")
    parser.add_argument("--cache", type=Path, required=True, help="Path to Dev JSONL cache file")
    parser.add_argument("--train-cache", type=Path, default=None, help="Optional Train 3,448 JSONL cache to fit zero-leakage LearnedNetUtilityRouter")
    parser.add_argument("--tag", default="", help="Optional suffix tag (e.g. think) to avoid overwriting outputs")
    parser.add_argument("--out-dir", type=Path, default=OUT_P5_DIR)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-tie-trials", type=int, default=1000)
    args = parser.parse_args()

    summary_df, _, _ = evaluate_experiment_cache(
        args.cache,
        args.exp,
        out_dir=args.out_dir,
        n_boot=args.n_boot,
        n_tie_trials=args.n_tie_trials,
        train_cache_path=args.train_cache,
        tag=args.tag,
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
