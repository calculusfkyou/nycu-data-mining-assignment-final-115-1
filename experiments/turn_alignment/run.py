"""Run from the project root. See README. All expensive steps are cached locally."""

import os
import sys
import argparse
import subprocess
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check the supplied tables, model and input alignment",
    )
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Resume a previous run from its cache",
    )
    args = parser.parse_args()
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[key] = "1"
    here = Path(__file__).resolve().parent

    def execute(script, *etc):
        print("Running", script, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-W",
                "ignore:X does not have valid feature names, but LGBMClassifier was fitted with feature names:UserWarning",
                "-u",
                str(here / script),
                *etc,
            ],
            check=True,
        )

    if not args.check_only:
        if not args.reuse_cache:
            import tempfile

            where = (
                Path(os.environ.get("CLARITY_ROOT", ".")).resolve()
                / "data/external_cache"
            )
            where.mkdir(parents=True, exist_ok=True)
            os.environ["CLARITY_CACHE"] = tempfile.mkdtemp(
                prefix="turn_alignment_", dir=where
            )
            print("Temporary training cache:", os.environ["CLARITY_CACHE"], flush=True)
        execute("inputs.py")
        execute("evidence.py")
        execute("baselines.py")
        execute("checks.py")
        execute("nested.py", "--depth", "3", "--jobs", str(args.jobs))
        execute("pair.py", "--dev")
        execute("evaluate.py")
        execute("rank_audit.py")
        execute("disjoint.py", "--jobs", str(args.jobs))
        execute("text_ranker.py", "--fit")
        execute("placebo.py")
    execute("verify.py")
