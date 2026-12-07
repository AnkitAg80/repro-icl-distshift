"""Evaluate degree-one polynomial checkpoints on the paired Table 1 prompts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval import get_model_from_run


SCALES = (1, 2, 3, 5, 7, 10)
SEEDS = (42, 123, 456, 789, 1011)
RIDGE = 1e-3
BANDWIDTH = np.random.default_rng(0).uniform(-1, 1, 4096).std() + 1e-6


def baseline_predictions(xs, ys):
    """Score each query using only the preceding observations of its prompt."""
    features = np.stack((np.ones_like(xs), xs), axis=-1)
    distances = (xs[:, :, None] - xs[:, None, :]) / BANDWIDTH
    rbf = np.exp(-0.5 * distances**2)
    predictions = {
        name: np.empty((len(xs), xs.shape[1] - 2))
        for name in ("least_squares", "krr_poly", "krr_rbf", "nw_rbf")
    }
    for i in range(2, xs.shape[1]):
        context = features[:, :i]
        query = features[:, i : i + 1]
        targets = ys[:, :i, None]
        transpose = context.swapaxes(1, 2)
        # The feature map [1, x] gives the degree-one polynomial kernel 1 + x*x'.
        ordinary = np.linalg.pinv(context) @ targets
        polynomial = np.linalg.solve(transpose @ context + RIDGE * np.eye(2), transpose @ targets)
        weights = rbf[:, i : i + 1, :i]
        radial = np.linalg.solve(rbf[:, :i, :i] + RIDGE * np.eye(i), targets)
        predictions["least_squares"][:, i - 2] = (query @ ordinary)[:, 0, 0]
        predictions["krr_poly"][:, i - 2] = (query @ polynomial)[:, 0, 0]
        predictions["krr_rbf"][:, i - 2] = (weights @ radial)[:, 0, 0]
        predictions["nw_rbf"][:, i - 2] = ((weights @ targets) / weights.sum(axis=-1, keepdims=True))[:, 0, 0]
    return predictions


@torch.inference_mode()
def evaluate(model, device, seeds, functions, prompts, points, batch_size):
    per_seed = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        mse = {sigma: {"transformer": 0.0} for sigma in SCALES}
        for slope, intercept in rng.uniform(-1, 1, (functions, 2)):
            xs = rng.uniform(-1, 1, (prompts, points)).astype(np.float32)
            for first in range(0, prompts, batch_size):
                block = xs[first : first + batch_size]
                labels = slope * block.astype(np.float64) + intercept
                eval_labels = labels[:, 2:]
                kernels = baseline_predictions(block.astype(np.float64), labels)
                # Baseline predictions are linear in the context labels for a fixed input grid.
                kernel_sse = {name: float(np.square(pred - eval_labels).sum()) for name, pred in kernels.items()}
                inputs = torch.from_numpy(block).unsqueeze(-1).to(device)
                for sigma in SCALES:
                    targets = torch.as_tensor(sigma * labels, dtype=inputs.dtype, device=device)
                    pred = model(inputs, targets)[:, 2:].cpu().numpy()
                    mse[sigma]["transformer"] += float(np.square(pred - sigma * eval_labels).sum())
                    for name, sse in kernel_sse.items():
                        mse[sigma][name] = mse[sigma].get(name, 0.0) + sigma**2 * sse
        count = functions * prompts * (points - 2)
        per_seed[seed] = {
            sigma: {method: sse / count for method, sse in methods.items()}
            for sigma, methods in mse.items()
        }
    summary = {}
    for sigma in SCALES:
        summary[sigma] = {}
        for method in per_seed[seeds[0]][sigma]:
            values = [per_seed[seed][sigma][method] for seed in seeds]
            summary[sigma][method] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return {"per_seed": per_seed, "summary": summary}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--functions", type=int, default=100)
    parser.add_argument("--prompts", type=int, default=64)
    parser.add_argument("--points", type=int, default=41)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.functions, args.prompts, args.batch_size) < 1 or args.points < 3:
        parser.error("Use positive function, prompt and batch counts, and at least three points")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use unique, non-negative seeds")
    device = torch.device(args.device)
    model, config = get_model_from_run(args.run_dir, device="cpu")
    degree = config.training.curriculum.polynomial_degree
    if (
        config.training.task != "polynomial_regression" or config.model.n_dims != 1
        or degree is None or degree.start != 1 or degree.end != 1
        or args.points > config.model.n_positions
    ):
        parser.error("Expected a degree-one scalar polynomial run supporting the requested point count")
    results = evaluate(
        model.to(device).eval(), device, args.seeds, args.functions, args.prompts, args.points, args.batch_size
    )
    results["config"] = {
        "seeds": args.seeds, "functions_per_seed": args.functions, "prompts_per_function": args.prompts,
        "points_per_prompt": args.points, "batch_size": args.batch_size, "training_distribution": config.training.data,
        "scales": SCALES, "ridge": RIDGE, "rbf_bandwidth": BANDWIDTH, "polynomial_kernel": "1 + x*x'",
    }
    output = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    cli()
