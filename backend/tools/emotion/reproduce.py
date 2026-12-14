"""Rebuild the experiment outside the serving directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .setup_weights import setup


def run(work, threads):
    backend = Path(__file__).resolve().parents[2]
    work = work.resolve()
    if work == backend or backend in work.parents:
        raise ValueError("Choose a separate training directory outside backend.")
    work.mkdir(exist_ok=True, parents=True)
    if any(work.iterdir()):
        raise ValueError(
            "Choose a new, empty training directory to prevent stale caches or overwrites."
        )
    env = dict(
        os.environ,
        PYTHONPATH=str(backend) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        SIXENSE_SER_BASE=str(work / "pretrained"),
    )

    def step(module, *args):
        cmd = [sys.executable, "-m", "tools.emotion." + module, *args]
        print("Running", *cmd, flush=True)
        subprocess.run(cmd, cwd=work, env=env, check=True)

    setup(work / "pretrained", work)
    step("ser.data")
    for stage in ["features", "svm", "cnn", "prefix", "finetune", "evaluate"]:
        n = {"cnn": 2, "svm": 1, "features": 1, "evaluate": 5}.get(stage, threads)
        step("ser.experiment", stage, "--threads", str(min(threads, n)))
    step("ser.analysis")
    step("verify_real_api", "--artifacts", "artifacts", "--data", "data")
    print("Complete", work / "artifacts")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("workspace", type=Path)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    if args.threads < 1:
        p.error("Need at least one thread")
    run(args.workspace, args.threads)
