"""GOAL 3G: One-Time Final Eval 237 Scorer (public-label offline reevaluation).

Verifies `frozen_predictions_manifest.json` SHA256 hashes AND `task1_eval_labels.txt` SHA256
BEFORE scoring ONCE. Strictly zero post-Eval tuning, re-weighting, or model selection.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from common_em import exact_mcnemar, holm_bonferroni, url_bootstrap_macro_f1_diff  # noqa: E402
from common_final import (  # noqa: E402
    CACHE_FINAL_DIR,
    EXPECTED_EVAL_GOLD_SHA_PREFIX,
    LABELS,
    LABEL_TO_IDX,
    N_BOOT,
    OUT_FINAL_DIR,
    PORTABLE_DIR,
    SEED,
    attach_turn_structure_flags,
    evaluate_full_metrics,
    format_p_value,
    load_eval_inputs_blind,
    sha256_file,
    sha256_json,
)


def main() -> None:
    man_path = OUT_FINAL_DIR / "frozen_predictions_manifest.json"
    if not man_path.exists():
        raise FileNotFoundError(f"Missing frozen manifest: {man_path}. Run build_frozen_eval_predictions.py first.")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    # 1. Verify frozen prediction files have NOT changed since lock!
    pred_csv = ROOT / manifest["frozen_eval_predictions_csv"]
    prob_csv = ROOT / manifest["frozen_eval_probs_csv"]
    assert sha256_file(pred_csv) == manifest["frozen_eval_predictions_sha256"], "frozen_eval_predictions.csv mutated!"
    assert sha256_file(prob_csv) == manifest["frozen_eval_probs_sha256"], "frozen_eval_probs.csv mutated!"

    # 2. Load & verify public Eval 237 gold labels
    gold_path = CACHE_FINAL_DIR / "task1_eval_labels.txt"
    if not gold_path.exists():
        raise FileNotFoundError(f"Missing Eval gold file: {gold_path}")
    gold_sha = sha256_file(gold_path)
    if not gold_sha.startswith(EXPECTED_EVAL_GOLD_SHA_PREFIX):
        raise RuntimeError(f"Eval gold SHA256 mismatch: {gold_sha} (expected prefix {EXPECTED_EVAL_GOLD_SHA_PREFIX})")
    gold_lines = [ln.strip() for ln in gold_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(gold_lines) == 237, f"Expected 237 Eval gold lines, got {len(gold_lines)}"
    assert all(g in LABEL_TO_IDX for g in gold_lines), f"Invalid labels found: {set(gold_lines) - set(LABEL_TO_IDX)}"

    counts = {lbl: gold_lines.count(lbl) for lbl in LABELS}
    assert counts == {"Clear Reply": 85, "Ambivalent": 117, "Clear Non-Reply": 35}, f"Unexpected Eval gold counts: {counts}"

    # 3. Attach gold & recompute TRUE Eval turn structure denominators
    ev_blind = load_eval_inputs_blind()
    ev_df = attach_turn_structure_flags(ev_blind, gold_lines)
    n_mixed_turns = int(ev_df.loc[ev_df["strict_mixed"], "turn_key"].nunique())
    n_same_turns = int(ev_df.loc[ev_df["strict_same"], "turn_key"].nunique())
    n_single_turns = int(ev_df.loc[ev_df["turn_size"] == 1, "turn_key"].nunique())
    print(f"[3G] Verified Eval 237 gold (SHA {gold_sha[:12]}...): counts={counts} | turns: mixed={n_mixed_turns}, same={n_same_turns}, single={n_single_turns}")

    pred_df = pd.read_csv(pred_csv)
    prob_df = pd.read_csv(prob_csv)
    assert pred_df["uid"].tolist() == ev_df["uid"].tolist()
    assert prob_df["uid"].tolist() == ev_df["uid"].tolist()

    # Load reference E1 predictions
    ref_pred = np.array([LABEL_TO_IDX[v] for v in pred_df["M3a_sg43_d0_avg_raw"]], dtype=int)

    eval_rows: list[dict[str, Any]] = []
    locked_preds_idx: dict[str, np.ndarray] = {}
    for m, info in manifest["models"].items():
        if info["status"] != "locked":
            continue
        yh = np.array([LABEL_TO_IDX[v] for v in pred_df[m]], dtype=int)
        assert sha256_json([int(x) for x in yh.tolist()]) == info["pred_sha256"], f"{m}: pred SHA mismatch!"
        pr = None
        if info["has_probs"]:
            cols = [f"{m}__{cn}" for cn in ("cr", "amb", "cnr")]
            pr = prob_df[cols].to_numpy(dtype=np.float64)
        locked_preds_idx[m] = yh
        met = evaluate_full_metrics(ev_df, pr, yh, ref_pred, m, "eval_237_public_offline", folds=None, n_boot=N_BOOT, seed=SEED)
        met["provenance"] = "public-label offline reevaluation (NOT official leaderboard submission)"
        eval_rows.append(met)

    eval_cal_df = pd.DataFrame(eval_rows)

    # Append Eval 237 rows to calibration_summary.csv (idempotent replacement of prior eval rows if rerun)
    cal_path = OUT_FINAL_DIR / "calibration_summary.csv"
    cal_prev = pd.read_csv(cal_path)
    cal_prev = cal_prev[cal_prev["eval_subset"] != "eval_237_public_offline"].copy()
    cal_prev["provenance"] = "local_audited_oof_or_dev"
    cal_all = pd.concat([cal_prev, eval_cal_df], ignore_index=True)
    cal_all.to_csv(cal_path, index=False)

    # Append Eval 237 paired statistical tests to statistical_tests.csv
    comparisons = [
        ("F4b_lr_stack_expert_probs", "F1_avg_3exp_E1_E2_E3", "primary_fusion_control"),
        ("F4b_lr_stack_expert_probs", "M3a_sg43_d0_avg_raw", "primary_vs_e1"),
        ("F4b_lr_stack_expert_probs", "M1_sg43_sel_raw", "secondary_vs_sg43"),
        ("F4b_lr_stack_expert_probs", "F2_fixed_poe_3exp_CPoE", "secondary_vs_cpoe"),
        ("F1_avg_3exp_E1_E2_E3", "M3a_sg43_d0_avg_raw", "secondary_f1_vs_e1"),
        ("F6_conditional_gating", "M3a_sg43_d0_avg_raw", "secondary_f6_vs_e1"),
        ("our_qwen_exp3_evidence", "our_qwen_exp1_direct", "secondary_qwen_evid_vs_direct"),
    ]
    y_ev = ev_df["gold_3class_idx"].to_numpy(int)
    urls_ev = ev_df["url_key"].to_numpy()
    stat_new = []
    p_raw = []
    for ma, mb, role in comparisons:
        if ma not in locked_preds_idx or mb not in locked_preds_idx:
            continue
        pa, pb = locked_preds_idx[ma], locked_preds_idx[mb]
        df1, lo, hi = url_bootstrap_macro_f1_diff(urls_ev, y_ev, pa, pb, n_boot=N_BOOT, seed=SEED)
        ca, cb = (pa == y_ev), (pb == y_ev)
        resc, harm = int((~cb & ca).sum()), int((cb & ~ca).sum())
        _, _, pmcn = exact_mcnemar(cb, ca)
        p_raw.append(float(pmcn))
        stat_new.append({
            "eval_subset": "eval_237_public_offline",
            "n_rows": 237,
            "n_urls": 43,
            "model_a": ma,
            "model_b": mb,
            "role": role,
            "f1_diff_a_minus_b": round(float(df1), 4),
            "ci95_lo": round(float(lo), 4),
            "ci95_hi": round(float(hi), 4),
            "ci_excludes_zero": bool((lo > 0) or (hi < 0)),
            "rescues_a_over_b": resc,
            "regressions_a_over_b": harm,
            "net_a_minus_b": resc - harm,
            "mcnemar_p_raw": float(pmcn),
            "mcnemar_p_display": format_p_value(float(pmcn)),
        })
    p_holm = holm_bonferroni(p_raw)
    for rec, ph in zip(stat_new, p_holm):
        rec["mcnemar_p_holm"] = float(ph)
        rec["mcnemar_p_holm_display"] = format_p_value(float(ph))
        rec["note"] = "Public-label offline reevaluation; McNemar tests paired accuracy, NOT Macro-F1."
    st_path = OUT_FINAL_DIR / "statistical_tests.csv"
    st_prev = pd.read_csv(st_path)
    st_prev = st_prev[st_prev["eval_subset"] != "eval_237_public_offline"].copy()
    st_all = pd.concat([st_prev, pd.DataFrame(stat_new)], ignore_index=True)
    st_all.to_csv(st_path, index=False)

    # Build Unified Scoreboard (Primary 5 + Reference models across OOF / Dev / Disjoint / Eval)
    display_order = [
        ("majority_ambivalent", "Majority (Ambivalent)", "reference", "CPU 0s"),
        ("tfidf_lr", "TF-IDF + LR", "reference", "CPU ~2s"),
        ("A0_base_only", "Base Only (A0)", "ablation_ref", "Phase3 Base-9"),
        ("M1_sg43_sel_raw", "SG43 sel", "reference", "1x Enc (sel)"),
        ("M2_d0_sel_raw", "D0 sel", "reference", "1x Enc (sel)"),
        ("M3a_sg43_d0_avg_raw", "E1: SG43+D0 Avg", "reference", "2x Enc (sel)"),
        ("E2u_llama_concepts_lr", "E2: Llama 16 RCN + LR", "reference", "Llama shared-prefix"),
        ("our_qwen_exp1_direct", "Qwen Direct (exp1)", "reference", "Qwen gen (per row)"),
        ("our_qwen_exp3_evidence", "Qwen Evidence (exp3)", "reference", "Qwen gen (per turn)"),
        ("E3u_qwen_evid_sib_lr", "E3: Qwen Evid+Sib + LR", "reference", "Qwen gen + E1 P(CR)"),
        ("M_llm_only_pure_no_enc_sib", "LLM-Only Pure (No Enc Sib)", "audit_anchor", "Llama + Qwen (no Enc)"),
        ("our_arch_c_nested_clean", "Arch C (Original)", "primary", "Phase3 + Qwen Evid"),
        ("M6_archc_plus_llama_concepts", "M6 (Extended Arch C)", "primary", "Phase3 + Qwen + Llama"),
        ("M10_unified_full", "M10 (Unified Full)", "primary", "All Enc + Base9 + Both LLM"),
        ("F1_avg_3exp_E1_E2_E3", "F1: 3-Expert Avg", "reference_ctrl", "2x Enc + Both LLM"),
        ("F2_fixed_poe_3exp_CPoE", "F2: 3-Expert Fixed PoE", "reference_ctrl", "2x Enc + Both LLM (bal C=0.1)"),
        ("F3_weighted_temp_poe", "F3: Weighted PoE (strict)", "secondary", "2x Enc + Both LLM (strict)"),
        ("F4b_lr_stack_expert_probs", "F4b: Expert LR Stack (strict)", "primary", "2x Enc + Both LLM (strict)"),
        ("F6_conditional_gating", "F6: Cond Gating (strict)", "primary", "2x Enc + Both LLM (strict)"),
    ]
    sb_rows = []
    for mid, label, role, cost_tag in display_order:
        def _pick(subset: str, col: str) -> Any:
            s = cal_all[(cal_all["model"] == mid) & (cal_all["eval_subset"] == subset)]
            return s.iloc[0][col] if not s.empty else np.nan

        ev_status = manifest["models"].get(mid, {}).get("status", "not_in_eval_list")
        if mid == "A0_base_only" or mid == "M_llm_only_pure_no_enc_sib" or mid == "F3_weighted_temp_poe":
            ev_status = "not_in_locked_eval"
        sb_rows.append({
            "model_id": mid,
            "model_label": label,
            "role": role,
            "eval_status": ev_status,
            "oof_f1": _pick("train_url5fold_oof", "macro_f1"),
            "oof_fold_mean": _pick("train_url5fold_oof", "fold_mean_f1"),
            "oof_fold_std": _pick("train_url5fold_oof", "fold_std_f1"),
            "oof_ece10": _pick("train_url5fold_oof", "ece_10"),
            "oof_brier": _pick("train_url5fold_oof", "brier_score"),
            "oof_ll": _pick("train_url5fold_oof", "log_loss"),
            "dev_f1": _pick("dev_all_308", "macro_f1"),
            "dev_acc": _pick("dev_all_308", "accuracy"),
            "dev_ece10": _pick("dev_all_308", "ece_10"),
            "dev_brier": _pick("dev_all_308", "brier_score"),
            "dev_mixed_exact": _pick("dev_all_308", "mixed_exact"),
            "dev_mixed_n": _pick("dev_all_308", "mixed_n"),
            "dev_same_fd": _pick("dev_all_308", "same_false_div"),
            "dev_same_n": _pick("dev_all_308", "same_n"),
            "disj_f1": _pick("dev_disjoint_190", "macro_f1"),
            "eval_f1": _pick("eval_237_public_offline", "macro_f1") if ev_status == "locked" else np.nan,
            "eval_acc": _pick("eval_237_public_offline", "accuracy") if ev_status == "locked" else np.nan,
            "eval_f1_cr": _pick("eval_237_public_offline", "f1_cr") if ev_status == "locked" else np.nan,
            "eval_f1_amb": _pick("eval_237_public_offline", "f1_amb") if ev_status == "locked" else np.nan,
            "eval_f1_cnr": _pick("eval_237_public_offline", "f1_cnr") if ev_status == "locked" else np.nan,
            "eval_rec_cnr": _pick("eval_237_public_offline", "rec_cnr") if ev_status == "locked" else np.nan,
            "eval_ece10": _pick("eval_237_public_offline", "ece_10") if ev_status == "locked" else np.nan,
            "eval_brier": _pick("eval_237_public_offline", "brier_score") if ev_status == "locked" else np.nan,
            "eval_ll": _pick("eval_237_public_offline", "log_loss") if ev_status == "locked" else np.nan,
            "eval_mixed_exact": _pick("eval_237_public_offline", "mixed_exact") if ev_status == "locked" else np.nan,
            "eval_mixed_n": _pick("eval_237_public_offline", "mixed_n") if ev_status == "locked" else np.nan,
            "eval_same_fd": _pick("eval_237_public_offline", "same_false_div") if ev_status == "locked" else np.nan,
            "eval_same_n": _pick("eval_237_public_offline", "same_n") if ev_status == "locked" else np.nan,
            "cost_profile": cost_tag,
            "eval_provenance": "public-label offline reevaluation" if ev_status == "locked" else ev_status,
        })
    sb_df = pd.DataFrame(sb_rows)
    sb_df.to_csv(OUT_FINAL_DIR / "unified_scoreboard.csv", index=False)

    # Save scoring audit record
    score_meta = {
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_gold_source": "CSE-UOI task1_eval_labels.txt (commit 5d62a9b5cc865027588fed1ecddf484b4bf05190)",
        "eval_gold_sha256": gold_sha,
        "eval_class_counts": counts,
        "eval_turn_structure": {
            "total_rows": 237,
            "total_urls": 43,
            "total_turns": 191,
            "strict_mixed_turns": n_mixed_turns,
            "strict_same_turns": n_same_turns,
            "single_turns": n_single_turns,
        },
        "provenance": "public-label offline reevaluation (NOT official leaderboard submission)",
        "frozen_manifest_verified": True,
        "post_eval_tuning_performed": False,
    }
    (OUT_FINAL_DIR / "eval_scoring_record.json").write_text(json.dumps(score_meta, indent=2, ensure_ascii=False))

    print("\n=== UNIFIED SCOREBOARD (OOF | Dev | Disj | Eval 237) ===")
    for _, r in sb_df.iterrows():
        ev_s = f"{r['eval_f1']:.4f}" if pd.notna(r["eval_f1"]) else r["eval_status"]
        oo_s = f"{r['oof_f1']:.4f}" if pd.notna(r["oof_f1"]) else "n/a"
        dv_s = f"{r['dev_f1']:.4f}" if pd.notna(r["dev_f1"]) else "n/a"
        dj_s = f"{r['disj_f1']:.4f}" if pd.notna(r["disj_f1"]) else "n/a"
        print(f"  {r['model_label']:30s} | OOF={oo_s:>7s} | Dev={dv_s:>7s} | Disj={dj_s:>7s} | Eval={ev_s:>18s}")


if __name__ == "__main__":
    main()
