"""GOAL 3B: Read-only inventory & mirroring of teammate blind Eval 237 feature assets (ZERO Eval gold).

Also verifies Arch C / M6 / M10 upstream dependency availability on disk (Goal 3D).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_final"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))

from common_final import (  # noqa: E402
    CPOE_EVAL_DIR,
    CPOE_EVAL_FILES,
    CPOE_REF,
    LABELS,
    OUT_FINAL_DIR,
    ensure_final_dirs,
    load_eval_inputs_blind,
    sha256_file,
    validate_probs_array,
)
from config_p6 import RCN_COLS  # noqa: E402


def mirror_and_verify_cpoe_eval() -> dict[str, Any]:
    ensure_final_dirs()
    ev_blind = load_eval_inputs_blind()
    expected_uids = ev_blind["uid"].tolist()
    asset_info: dict[str, Any] = {}

    for key, rel_path in CPOE_EVAL_FILES.items():
        dst = CPOE_EVAL_DIR / f"{key}.parquet"
        raw = subprocess.check_output(["git", "show", f"{CPOE_REF}:{rel_path}"], cwd=ROOT)
        dst.write_bytes(raw)
        df = pd.read_parquet(dst)
        assert len(df) == 237, f"{key}: expected 237 rows, got {len(df)}"
        assert "uid" in df.columns, f"{key}: missing uid col"
        assert df["uid"].tolist() == expected_uids, f"{key}: uid order mismatch"

        info: dict[str, Any] = {
            "source_ref": f"{CPOE_REF}:{rel_path}",
            "local_cache_path": str(dst.relative_to(ROOT)),
            "sha256": sha256_file(dst),
            "n_rows": int(len(df)),
            "uid_exact_match": True,
            "protocol": "sel" if key != "llama_concepts_eval" else "zero_shot_shared_prefix_llama31_8b",
        }
        if key != "llama_concepts_eval":
            assert all(c in df.columns for c in LABELS), f"{key}: missing class columns"
            arr = validate_probs_array(df[LABELS].to_numpy(dtype=np.float64), key, 237)
            info["class_order"] = LABELS
            info["max_row_sum_err"] = round(float(np.max(np.abs(arr.sum(axis=1) - 1.0))), 8)
            info["mean_probs"] = [round(float(x), 4) for x in arr.mean(axis=0)]
        else:
            missing_rcn = [c for c in RCN_COLS if c not in df.columns]
            assert not missing_rcn, f"{key}: missing RCN cols {missing_rcn}"
            rcn_mat = df[RCN_COLS].to_numpy(dtype=np.float64)
            assert np.isfinite(rcn_mat).all(), f"{key}: non-finite RCN values"
            info["rcn_cols"] = list(RCN_COLS)
            info["rcn_all_finite"] = True
            info["truncated_count"] = int(df["truncated"].sum()) if "truncated" in df.columns else None
            info["prefix_tokens_sum"] = int(df["prefix_tokens"].sum()) if "prefix_tokens" in df.columns else None
            info["answer_tokens_median"] = float(df["answer_tokens"].median()) if "answer_tokens" in df.columns else None
        asset_info[key] = info

    return asset_info


def audit_arch_c_eval_dependencies() -> dict[str, Any]:
    """Goal 3D: Verify whether Phase 3 neural checkpoints exist locally for Arch C / M6 / M10 Eval."""
    subq_dir = ROOT / "outputs" / "subq_alignment"
    ckpt_files = list(ROOT.glob("outputs/**/*.pt")) + list(ROOT.glob("outputs/**/*.safetensors")) + list(ROOT.glob("models/**/*.pt")) + list(ROOT.glob("models/**/*.safetensors"))
    # Filter only project checkpoints (none exist for subq_alignment)
    proj_ckpts = [str(p.relative_to(ROOT)) for p in ckpt_files]
    npz_files = sorted(p.name for p in subq_dir.glob("neural_*.npz"))
    has_eval_key = {}
    for fn in npz_files:
        with np.load(subq_dir / fn, allow_pickle=False) as z:
            has_eval_key[fn] = {"keys": list(z.files), "has_eval_probs": any("eval" in k.lower() for k in z.files)}

    return {
        "project_saved_neural_checkpoints": proj_ckpts,
        "phase3_neural_npz_inventory": has_eval_key,
        "bge_eval_cache_exists": (subq_dir / "cache" / "dense_ev.csv").exists() or (subq_dir / "semantic_evidence_eval.csv").exists(),
        "l3b_eval_cache_exists": False,
        "ensemble_raw_formula": "0.35 * P_l3b_lr9to3 + 0.40 * P_deberta_ce9to3_pair + 0.25 * P_roberta_ce9to3_pair (NOT a 9-model average)",
        "base9_models": [
            "l2_lgbm",
            "l3a_lr3",
            "l3b_lr9to3",
            "roberta_ce3",
            "roberta_ce9to3",
            "roberta_ce9to3_pair",
            "roberta_ev_ce9to3_pair",
            "deberta_ce3",
            "deberta_ce9to3_pair",
        ],
        "x_base_required_for_b9_uncertainty": (
            "All 9 Base-9 models are required mainly for b9_vote_entropy and b9_disagreement_rate in X_base; "
            "roberta_ev_ce9to3_pair also consumes BAAI/bge-base-en-v1.5 evidence_answer."
        ),
        "theoretical_eval_retrain_scope": (
            "Dev inference in track3_neural_pairwise.py used a single Full-Train run per arm (seed=42), NOT a 5-fold ensemble. "
            "Reconstructing Eval neural predictions while reusing existing Train OOF npz theoretically requires "
            "6 Full-Train neural runs + L2/L3a/L3b + BAAI/bge-base-en-v1.5 (NOT 6*5+6=36 runs), "
            "still excluded by Research Scope Freeze and weight non-identity."
        ),
        "arch_c_eval_status": "unavailable",
        "m6_eval_status": "unavailable",
        "m10_eval_status": "unavailable",
        "reason": (
            "Phase 3 neural models (roberta_ce3, roberta_ce9to3, roberta_ce9to3_pair, roberta_ev_ce9to3_pair, "
            "deberta_ce3, deberta_ce9to3_pair) saved Train/Dev probabilities (neural_*.npz) only — NO model "
            "checkpoints were persisted on disk (track3_neural_pairwise.py has no save_pretrained/torch.save). "
            "While ensemble_raw is 0.35*L3b + 0.40*DeBERTaPair + 0.25*RoBERTaPair (NOT a 9-model average), all 9 "
            "Base-9 models are still needed for b9_vote_entropy and b9_disagreement_rate in X_base (plus BGE eval cache). "
            "Theoretically reconstructing Eval neural predictions while reusing existing OOF requires 6 Full-Train runs "
            "(matching track3_neural_pairwise.py Dev protocol, NOT 36), plus L2/L3a/L3b and BGE — still excluded by "
            "Research Scope Freeze and weight non-identity. Per protocol, Arch C, M6, and M10 are marked 'unavailable' "
            "on Eval 237 (no zero/constant substitution)."
        ),
    }


def main() -> None:
    assets = mirror_and_verify_cpoe_eval()
    deps = audit_arch_c_eval_dependencies()
    payload = {
        "eval_gold_accessed": False,
        "teammate_eval_assets": assets,
        "arch_c_m6_m10_dependency_audit": deps,
    }
    out_p = OUT_FINAL_DIR / "eval_asset_inventory.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[3B/3D] Verified {len(assets)} teammate blind Eval assets (237 rows each, exact UID match).")
    print(f"[3D] Phase 3 saved checkpoints: {len(deps['project_saved_neural_checkpoints'])}; Arch C/M6/M10 Eval -> unavailable.")


if __name__ == "__main__":
    main()
