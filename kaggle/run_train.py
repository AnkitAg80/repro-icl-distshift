"""Launch one full ICL training arm and append its logs beside its checkpoints."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    started_at = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", choices=("uniform", "gaussian"))
    parser.add_argument("--working", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--run-dir", type=Path, help="Override the output directory for this arm")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--cuda-memory-mib", type=int)
    parser.add_argument("--max-hours", type=float, default=11, help="Stop training cleanly at this session budget")
    parser.add_argument("--gpu", type=int, help="CUDA device to expose to the training process")
    parser.add_argument("--benchmark", action="store_true", help="Time a 60-step, batch-64, 41-point FP32 probe")
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be a non-negative CUDA device index")
    budget_seconds = args.max_hours * 3600
    if not math.isfinite(budget_seconds) or budget_seconds <= 0:
        parser.error("--max-hours must be finite and positive")
    if args.benchmark and (args.steps is not None or args.batch_size is not None or args.resume_from is not None):
        parser.error("--benchmark fixes the step and batch counts and starts with fresh weights")
    repo = Path(__file__).resolve().parents[1]
    suffix = "_paper" if args.distribution == "uniform" else ""
    run_dir = (args.run_dir or args.working / f"icl-{args.distribution}-seed{args.seed}").resolve()
    command = [
        sys.executable, "-u", str(repo / "src/train.py"),
        "--config", str(repo / f"src/conf/polynomial_regression{suffix}.yaml"),
        "--run-dir", str(run_dir), "--skip-eval", "--no-wandb", "--seed", str(args.seed),
    ]
    if args.benchmark:
        command.extend(("--test-run", "--steps", "60", "--batch-size", "64", "--benchmark-warmup", "10"))
    else:
        command.extend(("--stop-at-monotonic", str(started_at + budget_seconds)))
    for flag, value in (
        ("--resume-from", args.resume_from.resolve() if args.resume_from else None),
        ("--steps", args.steps), ("--batch-size", args.batch_size), ("--cuda-memory-mib", args.cuda_memory_mib),
    ):
        if value is not None:
            command.extend((flag, str(value)))

    environment = os.environ.copy()
    if args.gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_name = "benchmark.log" if args.benchmark else "train.log"
    with (run_dir / log_name).open("a", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(
            command, cwd=repo, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace",
        ) as process:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            return process.wait()


if __name__ == "__main__":
    sys.exit(main())
