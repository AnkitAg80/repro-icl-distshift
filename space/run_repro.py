"""Run the bounded CPU reproduction, or print and execute the full CUDA protocol."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter

from results import HERE, METHODS, markdown_table, read_data, report, score


REPRO = HERE / "repro"


def quick_run():
    started = perf_counter()
    quick = read_data("quick.json")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(quick["threads"])
    os.environ["MKL_NUM_THREADS"] = str(quick["threads"])
    from cpu_model import uniform_model

    sys.path.insert(0, str(REPRO / "src"))
    try:
        from eval_table1 import evaluate_predictions
    finally:
        sys.path.pop(0)

    model = uniform_model()
    full = report()
    protocol = full["config"]
    seed = protocol["seeds"][0]
    setup = perf_counter()
    live = evaluate_predictions(
        model, [seed], quick["functions"], quick["prompts"], protocol["points_per_prompt"], quick["prompts"],
    )
    finished = perf_counter()
    print(f"CPU model setup {setup - started:.2f}s, evaluation {finished - setup:.2f}s")
    sections = [
        "### Fresh paired CPU evaluation",
        f"Seed {seed} · {quick['functions']} functions × {quick['prompts']} prompts · "
        f"{protocol['points_per_prompt']} points · {finished - started:.2f} seconds.",
        "The full columns come from the committed five-seed run. The fresh columns use a smaller draw.",
    ]
    scales = protocol["scales"]
    for metric in ("mse", "nmse"):
        rows = [
            [f"{prefix} · {label}", *(score(result, method, scale, metric) for scale in scales)]
            for method, label in METHODS.items()
            for prefix, result in (("Quick", live), ("Full", full))
        ]
        sections.extend((f"#### {metric.upper()}", markdown_table(["Method", *(f"σ={s}" for s in scales)], rows)))
    return "\n\n".join(sections)


def full_run(args):
    run_dir = args.run_dir.resolve()
    training = [
        "repro/kaggle/run_train.py", args.arm, "--run-dir", str(run_dir),
        "--gpu", str(args.gpu), "--max-hours", str(args.max_hours),
    ]
    if args.resume_from:
        training.extend(("--resume-from", str(args.resume_from.resolve())))
    common = ["repro/src/eval_table1.py", str(run_dir), "--device", "cuda", "--batch-size", "64", "--output"]
    evaluations = [
        [*common, str(run_dir / "table1-paired.json")],
        [*common, str(run_dir / "table1-unpaired.json"), "--unpaired"],
    ]
    timings = read_data("training-times.json")[args.arm]
    print(f"Measured training-loop time on T4 for {args.arm}: {sum(timings) / 3600:.2f} hours.")
    print("Run from the Space directory in a CUDA environment.")
    print(shlex.join(["python", *training]))
    for command in evaluations:
        print(f"CUDA_VISIBLE_DEVICES={args.gpu} " + shlex.join(["python", *command]))
    if not args.execute:
        return

    subprocess.run([sys.executable, *training], cwd=HERE, check=True)
    import torch

    checkpoint = torch.load(run_dir / "state.pt", map_location="cpu", weights_only=True, mmap=True)
    updates = int(checkpoint["train_step"]) + 1
    del checkpoint
    target = read_data("weights.json")[args.arm]["completed_updates"]
    if updates < target:
        print(f"Saved {updates:,} of {target:,} updates. Resume training before full evaluation.")
        return
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for command in evaluations:
        subprocess.run([sys.executable, *command], cwd=HERE, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--arm", choices=("uniform", "gaussian"), default="uniform")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=11)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.mode == "quick":
        print(quick_run())
    else:
        if args.run_dir is None:
            args.run_dir = Path("runs") / args.arm
        full_run(args)
