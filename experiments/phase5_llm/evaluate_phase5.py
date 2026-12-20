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
    mixed_turn_breakdown,
    same_turn_breakdown,
    url_bootstrap_macro_f1_diff,
)
from uncertainty_analysis import build_inference_signals  # noqa: E402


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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate tie-aware selective routing & net-utility metrics on BOTH Dev 308 and Disjoint-190."""
    p_llm_all = np.array([LABEL_TO_IDX[str(v)] for v in pred_df["clarity_from_9class"]], dtype=int)
    p_int_all = dv["pred__ensemble_raw"].to_numpy(int)
    y_all = dv["gold_3class_idx"].to_numpy(int)
    signals_to_eval = ["entropy", "inv_max_prob", "b9_vote_entropy", "b9_disagreement_rate", "turn_best_sent_collision", "answer_words"]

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
        for sname in signals_to_eval:
            um = compute_net_utility_metrics(sigs_s[sname], outcome, n_trials=n_trials, seed=2026)
            util_rows.append({"exp_name": exp_name, "eval_subset": subset_name, "signal": sname, **um})
            for b in budgets:
                k = 0 if b <= 0.0 else (len(y_s) if b >= 1.0 else max(1, int(round(len(y_s) * b))))
                ev = eval_routing_row_tie_aware(sigs_s[sname], y_s, pi_s, pl_s, df_tmp, dv_s, k=k, n_trials=n_trials, seed=2026)
                curve_rows.append({
                    "exp_name": exp_name, "eval_subset": subset_name, "signal": sname, "budget_target": b,
                    **{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in ev.items()},
                })
    return pd.DataFrame(curve_rows), pd.DataFrame(util_rows)


def evaluate_experiment_cache(
    cache_path: Path,
    exp_name: str,
    out_dir: Path = OUT_P5_DIR,
    n_boot: int = 5000,
    n_tie_trials: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_p5_dirs(out_dir, cache_path.parent)
    dv, sem_dv, qt_dv, disj_mask = load_dev_matrices()
    pred_df, cost = load_predictions_from_jsonl(cache_path, exp_name, expected_n=len(dv))

    s_all = evaluate_subset(dv, pred_df, "dev_all_308", exp_name, cost_info=cost, n_boot=n_boot)
    s_d190 = evaluate_subset(
        dv.iloc[np.flatnonzero(disj_mask)].reset_index(drop=True),
        pred_df.iloc[np.flatnonzero(disj_mask)].reset_index(drop=True),
        "dev_disjoint_190",
        exp_name,
        cost_info=None,
        n_boot=n_boot,
    )
    summary_df = pd.DataFrame([s_all, s_d190])
    curves_df, util_df = evaluate_routing_curves(dv, sem_dv, qt_dv, disj_mask, pred_df, exp_name, n_trials=n_tie_trials)

    summary_df.to_csv(out_dir / f"summary_{exp_name}.csv", index=False)
    curves_df.to_csv(out_dir / f"routing_curves_{exp_name}.csv", index=False)
    util_df.to_csv(out_dir / f"net_utility_{exp_name}.csv", index=False)
    return summary_df, curves_df, util_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 5 LLM experiment JSONL cache on Dev 308 & Disjoint-190.")
    parser.add_argument("--exp", required=True, help="Experiment name (e.g. exp1_direct, exp2_joint, exp3_evidence)")
    parser.add_argument("--cache", type=Path, required=True, help="Path to JSONL cache file")
    parser.add_argument("--out-dir", type=Path, default=OUT_P5_DIR)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--n-tie-trials", type=int, default=1000)
    args = parser.parse_args()

    summary_df, _, _ = evaluate_experiment_cache(
        args.cache, args.exp, out_dir=args.out_dir, n_boot=args.n_boot, n_tie_trials=args.n_tie_trials
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
