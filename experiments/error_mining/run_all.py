"""Run the complete CLARITY Phase 4 Error Mining & Pre-LLM Architecture Discovery pipeline (CPU-only)."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "inventory.py",
    "prediction_alignment.py",
    "validation_audit.py",
    "build_error_matrix.py",
    "model_complementarity.py",
    "oracle_analysis.py",
    "failure_taxonomy.py",
    "external_llm_forensics.py",
    "uncertainty_analysis.py",
    "routing_simulation.py",
    "annotation_analysis.py",
    "export_casebook_candidates.py",
    "architecture_synthesis.py",
    "generate_figures.py",
]


def main() -> None:
    t0 = time.monotonic()
    for name in SCRIPTS:
        script = HERE / name
        if not script.exists():
            print(f"[SKIP] Missing {script}")
            continue
        ts = time.monotonic()
        print(f"=== Running {name} ===", flush=True)
        res = subprocess.run([sys.executable, "-u", str(script)], check=True)
        print(f"    -> Done {name} ({time.monotonic() - ts:.1f}s)\n", flush=True)
    print(f"ALL PHASE 4 SCRIPTS COMPLETED in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
