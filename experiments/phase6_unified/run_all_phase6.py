"""Master runner for CLARITY Phase 6 Tracks 0-3 (0 GPU, 0 LLM calls, 0 Eval gold)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from config_p6 import ALLOWED_ENCODER_PROTOCOLS  # noqa: E402
from data_loader import load_unified_data  # noqa: E402
from track0_audit_and_baselines import run_track0  # noqa: E402
from track1_arch_c_dissection import run_track1  # noqa: E402
from track2_cross_branch_fusion import run_track2  # noqa: E402
from track3_macro_f1_routing import run_track3  # noqa: E402


def _parse_npz_dir_args(items: list[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected --npz-dir NAME=PATH, got '{item}'")
        name, path_s = item.split("=", 1)
        out[name.strip()] = Path(path_s.strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CLARITY Phase 6 Tracks 0-3.")
    ap.add_argument(
        "--encoder-protocol",
        choices=list(ALLOWED_ENCODER_PROTOCOLS),
        default="sel",
        help="Encoder checkpoint protocol: 'sel' (committed parquets), 'avg4-8', or 'E8' (teammate fold1..5.npz).",
    )
    ap.add_argument(
        "--npz-root",
        type=Path,
        default=None,
        help="Root directory containing teammate NPZ run subdirs (e.g. 20261220_sg_s43, 20261219_enc_d0).",
    )
    ap.add_argument(
        "--npz-dir",
        action="append",
        default=None,
        help="Explicit per-encoder NPZ directory mapping NAME=PATH (repeatable, e.g. --npz-dir sg43=/path/to/20261220_sg_s43).",
    )
    ap.add_argument(
        "--allow-sel-fallback",
        action="store_true",
        help="If a dev NPZ lacks epoch_dev_c (e.g., earlier d0 run), fall back to dev_c and record it explicitly.",
    )
    args = ap.parse_args()
    npz_dirs = _parse_npz_dir_args(args.npz_dir) or None

    t0 = time.time()
    print(f"=== Loading Unified Data (protocol={args.encoder_protocol}, Phase 4/5 + origin/experiments-cpoe mirror) ===")
    data = load_unified_data(
        encoder_protocol=args.encoder_protocol,
        npz_dirs=npz_dirs,
        npz_root=args.npz_root,
        allow_sel_fallback=args.allow_sel_fallback,
    )
    print(f"Loaded in {time.time() - t0:.1f}s | Train={len(data.tr)}, Dev={len(data.dv)}, Disj={int(data.disj_mask.sum())}")
    print(f"Resolved encoder protocols: {data.enc_protocols}")

    for label, fn in (
        ("Track 0: Audit & Baselines", lambda: run_track0(data)),
        ("Track 1: Arch C Dissection & Sibling Evidence", lambda: run_track1(data)),
        ("Track 2: Cross-Branch Fusion & 6 Fusion Laws", lambda: run_track2(data)),
        ("Track 3: Macro-F1-Aware Utility Routing", lambda: run_track3(data)),
    ):
        ts = time.time()
        print(f"\n==================== {label} ====================")
        fn()
        print(f"--- Finished {label} in {time.time() - ts:.1f}s ---")

    print(f"\nALL TRACKS 0-3 COMPLETE in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
