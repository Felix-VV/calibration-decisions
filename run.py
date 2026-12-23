"""Pipeline entry point. All paths are relative to the project, even from another cwd."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    print("\n$ python", *args, flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="CPU workers for the tree models")
    parser.add_argument("--from-scores", action="store_true", help="Use existing pool/test scores")
    parser.add_argument("--figures-only", action="store_true", help="Read precomputed CSVs only")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for key in ["OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.jobs)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    start = time.monotonic()
    if not args.figures_only:
        run("-m", "unittest", "discover", "-s", "tests", "-v")
        run("-m", "calibration.simulate")
        if not args.from_scores:
            run("-m", "calibration.train", "--jobs", str(args.jobs))
        for module in ["evaluate", "summarize", "audit"]:
            run("-m", "calibration." + module)
    run("-m", "calibration.figures")
    print(f"Finished in {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
