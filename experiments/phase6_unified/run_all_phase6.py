"""Master runner for CLARITY Phase 6 Tracks 0-3 (0 GPU, 0 LLM calls, 0 Eval gold)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "phase6_unified"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5_llm"))
sys.path.insert(0, str(ROOT / "experiments" / "error_mining"))

from data_loader import load_unified_data  # noqa: E402
from track0_audit_and_baselines import run_track0  # noqa: E402
from track1_arch_c_dissection import run_track1  # noqa: E402
from track2_cross_branch_fusion import run_track2  # noqa: E402
from track3_macro_f1_routing import run_track3  # noqa: E402


def main() -> None:
    t0 = time.time()
    print("=== Loading Unified Data (Phase 4/5 + origin/experiments-cpoe mirror) ===")
    data = load_unified_data(encoder_protocol="sel")
    print(f"Loaded in {time.time() - t0:.1f}s | Train={len(data.tr)}, Dev={len(data.dv)}, Disj={int(data.disj_mask.sum())}")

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
