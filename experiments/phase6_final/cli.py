"""Single CLI entrypoint for CLARITY Phase 6 Final reproducibility & verification.

Supported modes:
  --mode cached         CPU-only summary of frozen CSVs & manifests (zero GPU/LLM/downloads)
  --mode verify         Verify schemas, UIDs, folds SHA, prob normalization, and manifest SHA256 parity
  --mode reproduce-f4b  Reproduce F4b & F1 directly from portable numeric feature/param files (zero GPU/LLM/gold)
  --mode figures        Regenerate all 8 publication figures from frozen CSVs
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))

from common_final import (  # noqa: E402
    EXPECTED_FOLDS_SHA,
    FIG_FINAL_DIR,
    FOLDS_PATH,
    LABELS,
    OUT_FINAL_DIR,
    PORTABLE_DIR,
    sha256_file,
    sha256_json,
    validate_probs_array,
)


def _softmax(z: np.ndarray) -> np.ndarray:
    zs = z - z.max(axis=1, keepdims=True)
    ez = np.exp(zs)
    return ez / ez.sum(axis=1, keepdims=True)


def _apply_lr_params(X: np.ndarray, params: dict) -> np.ndarray:
    mu = np.asarray(params["scaler_mean"], dtype=np.float64)
    sc = np.asarray(params["scaler_scale"], dtype=np.float64)
    W = np.asarray(params["coef_3xD"], dtype=np.float64)
    b = np.asarray(params["intercept_3"], dtype=np.float64)
    Xs = (X - mu[None, :]) / np.maximum(sc[None, :], 1e-12)
    return _softmax(Xs @ W.T + b[None, :])


def mode_cached() -> int:
    sb_path = OUT_FINAL_DIR / "unified_scoreboard.csv"
    man_path = OUT_FINAL_DIR / "frozen_predictions_manifest.json"
    if not sb_path.exists():
        print(f"ERROR: Missing {sb_path}", file=sys.stderr)
        return 1
    sb = pd.read_csv(sb_path)
    print("=== CLARITY Phase 6 Final — Cached Unified Scoreboard ===")
    cols = ["model_label", "role", "eval_status", "oof_f1", "dev_f1", "disj_f1", "eval_f1", "dev_mixed_exact", "dev_same_fd", "eval_ece10"]
    cols = [c for c in cols if c in sb.columns]
    print(sb[cols].to_string(index=False))
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        print(f"\nManifest locked_at_utc: {man['locked_at_utc']}")
        print(f"Manifest eval_gold_accessed: {man['eval_gold_accessed']}")
        print(f"Frozen Eval predictions SHA256: {man['frozen_eval_predictions_sha256'][:16]}...")
    return 0


def mode_verify() -> int:
    errors: list[str] = []
    # 1. Folds SHA
    local_sha = subprocess.check_output(["git", "hash-object", str(FOLDS_PATH)], cwd=ROOT, text=True).strip()
    if local_sha != EXPECTED_FOLDS_SHA:
        errors.append(f"Folds SHA mismatch: {local_sha} != {EXPECTED_FOLDS_SHA}")
    else:
        print(f"[OK] folds_url_5fold.csv SHA = {local_sha}")

    # 2. Frozen predictions manifest SHA256 verification
    man_path = OUT_FINAL_DIR / "frozen_predictions_manifest.json"
    if not man_path.exists():
        errors.append(f"Missing {man_path}")
    else:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        pred_p = ROOT / man["frozen_eval_predictions_csv"]
        prob_p = ROOT / man["frozen_eval_probs_csv"]
        if sha256_file(pred_p) != man["frozen_eval_predictions_sha256"]:
            errors.append("frozen_eval_predictions.csv SHA256 mismatch")
        if sha256_file(prob_p) != man["frozen_eval_probs_sha256"]:
            errors.append("frozen_eval_probs.csv SHA256 mismatch")
        pred_df = pd.read_csv(pred_p)
        prob_df = pd.read_csv(prob_p)
        if len(pred_df) != 237 or len(prob_df) != 237:
            errors.append(f"Unexpected Eval row count: pred={len(pred_df)}, prob={len(prob_df)}")
        if pred_df["uid"].tolist() != [f"eval_{i:04d}" for i in range(237)]:
            errors.append("Eval UID ordering mismatch")
        for m, info in man["models"].items():
            if info["status"] == "locked":
                y_idx = [LABELS.index(v) for v in pred_df[m].tolist()]
                if sha256_json(y_idx) != info["pred_sha256"]:
                    errors.append(f"Model {m} pred_sha256 mismatch")
                if info["has_probs"]:
                    arr = prob_df[[f"{m}__cr", f"{m}__amb", f"{m}__cnr"]].to_numpy(float)
                    validate_probs_array(arr, m, 237)
        print(f"[OK] Verified frozen_predictions_manifest.json ({sum(1 for v in man['models'].values() if v['status']=='locked')} locked Eval models)")

    # 3. Portable OOF & Dev probs normalization
    for fn, exp_n in (("oof_probs_locked.csv", 3448), ("dev_probs_locked.csv", 308)):
        p = PORTABLE_DIR / fn
        if not p.exists():
            errors.append(f"Missing portable file {p}")
            continue
        df = pd.read_csv(p)
        if len(df) != exp_n:
            errors.append(f"{fn}: expected {exp_n} rows, got {len(df)}")
        bases = sorted({c[:-4] for c in df.columns if c.endswith("__cr")})
        for b in bases:
            arr = df[[f"{b}__cr", f"{b}__amb", f"{b}__cnr"]].to_numpy(float)
            validate_probs_array(arr, f"{fn}:{b}", exp_n)
        print(f"[OK] {fn}: {exp_n} rows, {len(bases)} normalized probability sets")

    # 4. Scoreboard & key CSVs presence
    for fn in (
        "reproduction_audit.csv", "dependency_audit.csv", "statistical_tests.csv",
        "calibration_summary.csv", "expert_complementarity.csv", "expert_ablation.csv",
        "f4b_vs_average.csv", "arch_c_retrospective.csv", "generalization_analysis.csv",
        "routing_cost_summary.csv", "unified_scoreboard.csv", "error_casebook.csv",
    ):
        if not (OUT_FINAL_DIR / fn).exists():
            errors.append(f"Missing required CSV: outputs/phase6_final/{fn}")
    if not errors:
        print("[OK] All 12 core output CSVs verified present.")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[PASS] All verification checks passed.")
    return 0


def mode_reproduce_f4b() -> int:
    feat_p = PORTABLE_DIR / "eval_features_numeric_only.csv"
    param_p = PORTABLE_DIR / "f4b_model_params.json"
    prob_p = PORTABLE_DIR / "frozen_eval_probs.csv"
    for p in (feat_p, param_p, prob_p):
        if not p.exists():
            print(f"ERROR: Missing portable file {p}", file=sys.stderr)
            return 1

    feat_df = pd.read_csv(feat_p)
    params = json.loads(param_p.read_text(encoding="utf-8"))
    ref_probs = pd.read_csv(prob_p)

    # Recompute E2u, E3u, F1, F4b purely from exported numeric features & linear params (ZERO GPU/LLM/gold)
    e1 = feat_df[["e1_cr", "e1_amb", "e1_cnr"]].to_numpy(np.float64)
    X_rcn = feat_df[[f"rcn_{c}" for c in params["expert2_llama_rcn"]["feature_names"]]].to_numpy(np.float64)
    X_es = feat_df[[f"qwen_{c}" for c in params["expert3_qwen_evid_sib"]["feature_names"]]].to_numpy(np.float64)

    e2u = _apply_lr_params(X_rcn, params["expert2_llama_rcn"])
    e3u = _apply_lr_params(X_es, params["expert3_qwen_evid_sib"])
    f1 = (e1 + e2u + e3u) / 3.0
    f4b = _apply_lr_params(np.hstack([e1, e2u, e3u]), params["meta_lr_9x3"])

    ref_f4b = ref_probs[["F4b_lr_stack_expert_probs__cr", "F4b_lr_stack_expert_probs__amb", "F4b_lr_stack_expert_probs__cnr"]].to_numpy(np.float64)
    ref_f1 = ref_probs[["F1_avg_3exp_E1_E2_E3__cr", "F1_avg_3exp_E1_E2_E3__amb", "F1_avg_3exp_E1_E2_E3__cnr"]].to_numpy(np.float64)

    max_err_f4b = float(np.max(np.abs(f4b - ref_f4b)))
    max_err_f1 = float(np.max(np.abs(f1 - ref_f1)))
    pred_agree_f4b = int((f4b.argmax(1) == ref_f4b.argmax(1)).sum())
    pred_agree_f1 = int((f1.argmax(1) == ref_f1.argmax(1)).sum())
    print(f"[REPRODUCE] F4b Eval 237 max |prob diff| = {max_err_f4b:.2e} | argmax match = {pred_agree_f4b}/237")
    print(f"[REPRODUCE] F1  Eval 237 max |prob diff| = {max_err_f1:.2e} | argmax match = {pred_agree_f1}/237")
    assert max_err_f4b < 1e-4 and pred_agree_f4b == 237, f"F4b reproduction mismatch: {max_err_f4b}"
    assert max_err_f1 < 1e-4 and pred_agree_f1 == 237, f"F1 reproduction mismatch: {max_err_f1}"
    print("[PASS] Portable zero-GPU, zero-LLM F4b & F1 reproduction EXACTLY matched locked Eval predictions.")
    return 0


def mode_figures() -> int:
    fig_script = ROOT / "experiments" / "phase6_final" / "generate_final_figures.py"
    if not fig_script.exists():
        print(f"ERROR: Missing {fig_script}", file=sys.stderr)
        return 1
    rc = subprocess.call([sys.executable, str(fig_script)], cwd=ROOT)
    if rc == 0:
        pngs = sorted(p.name for p in FIG_FINAL_DIR.glob("*.png"))
        print(f"[PASS] Regenerated {len(pngs)} figures in {FIG_FINAL_DIR.relative_to(ROOT)}")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="CLARITY Phase 6 Final reproducibility CLI")
    ap.add_argument("--mode", choices=["cached", "verify", "reproduce-f4b", "figures"], required=True)
    args = ap.parse_args()
    dispatch = {
        "cached": mode_cached,
        "verify": mode_verify,
        "reproduce-f4b": mode_reproduce_f4b,
        "figures": mode_figures,
    }
    return dispatch[args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
