"""Launch one full ICL training arm and append its logs beside its checkpoints."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", choices=("uniform", "gaussian"))
    parser.add_argument("--working", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--cuda-memory-mib", type=int)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    suffix = "_paper" if args.distribution == "uniform" else ""
    run_dir = args.working.resolve() / f"icl-{args.distribution}-seed{args.seed}"
    command = [
        sys.executable, "-u", str(repo / "src/train.py"),
        "--config", str(repo / f"src/conf/polynomial_regression{suffix}.yaml"),
        "--run-dir", str(run_dir), "--skip-eval", "--no-wandb", "--seed", str(args.seed),
    ]
    for flag, value in (
        ("--resume-from", args.resume_from.resolve() if args.resume_from else None),
        ("--steps", args.steps), ("--batch-size", args.batch_size),
        ("--cuda-memory-mib", args.cuda_memory_mib),
    ):
        if value is not None:
            command.extend((flag, str(value)))

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "train.log").open("a", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(
            command, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace",
        ) as process:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            return process.wait()


if __name__ == "__main__":
    sys.exit(main())
