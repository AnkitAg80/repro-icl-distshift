"""Evaluate degree-one checkpoints on paired or unpaired Table 1 prompts.

The top-level ``per_seed`` and ``summary`` are MSE on the literal Appendix C
slice [2:]. The added metric groups each contain their own ``per_seed`` and
``summary``. Per-position lists are indexed by the top-level ``positions``.
"""

import argparse
import json
from pathlib import Path

import numpy as np


SCALES = (1, 2, 3, 5, 7, 10)
SEEDS = (42, 123, 456, 789, 1011)
RIDGE = 1e-3
BANDWIDTH = np.random.default_rng(0).uniform(-1, 1, 4096).std() + 1e-6
BASELINES = ("least_squares", "krr_poly", "krr_rbf", "nw_rbf")
METHODS = ("transformer", *BASELINES)


def baseline_predictions(xs, ys):
    """Score each query using only the preceding observations of its prompt."""
    features = np.stack((np.ones_like(xs), xs), axis=-1)
    distances = (xs[:, :, None] - xs[:, None, :]) / BANDWIDTH
    rbf = np.exp(-0.5 * distances**2)
    predictions = {
        name: np.empty((len(xs), xs.shape[1] - 2))
        for name in BASELINES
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


def summarize(per_seed):
    summary = {}
    seed_scores = list(per_seed.values())
    for sigma in SCALES:
        summary[sigma] = {}
        for method in METHODS:
            values = [scores[sigma][method] for scores in seed_scores]
            if any(value is None for value in values):
                summary[sigma][method] = {"mean": None, "std": None}
            else:
                summary[sigma][method] = {
                    "mean": np.mean(values, axis=0).tolist(),
                    "std": np.std(values, axis=0).tolist(),
                }
    return {"per_seed": per_seed, "summary": summary}


def evaluate_predictions(predict, seeds, functions, prompts, points, batch_size, *, unpaired=False):
    positions = list(range(2, points))
    count = functions * prompts
    scale_groups = [(sigma,) for sigma in SCALES] if unpaired else [SCALES]
    metrics = {name: {} for name in ("mse", "mse_from_3", "nmse", "nmse_from_3", "per_position_mse")}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for per_seed in metrics.values():
            per_seed[seed] = {sigma: {} for sigma in SCALES}
        # One draw group preserves the original paired RNG order. Unpaired
        # groups take successive fresh draws from the same seeded stream.
        for scales in scale_groups:
            sse = {sigma: {method: np.zeros(len(positions)) for method in METHODS} for sigma in scales}
            target_squares = np.zeros(len(positions))
            for slope, intercept in rng.uniform(-1, 1, (functions, 2)):
                xs = rng.uniform(-1, 1, (prompts, points)).astype(np.float32)
                for first in range(0, prompts, batch_size):
                    block = xs[first : first + batch_size]
                    features = block.astype(np.float64)
                    labels = slope * features + intercept
                    eval_labels = labels[:, 2:]
                    target_squares += np.square(eval_labels).sum(axis=0)
                    predictions = baseline_predictions(features, labels)
                    # Kernel predictions scale linearly with the context labels.
                    kernel_sse = {
                        name: np.square(pred - eval_labels).sum(axis=0) for name, pred in predictions.items()
                    }
                    for sigma in scales:
                        scaled_labels = sigma * labels
                        pred = predict(block, scaled_labels)[:, 2:]
                        sse[sigma]["transformer"] += np.square(pred - scaled_labels[:, 2:]).sum(axis=0)
                        for name, squared_error in kernel_sse.items():
                            sse[sigma][name] += sigma**2 * squared_error

            for sigma, methods in sse.items():
                target_energy = sigma**2 * target_squares.sum()
                target_energy_from_3 = sigma**2 * target_squares[1:].sum()
                for method, error in methods.items():
                    mse_curve = error / count
                    values = {
                        "mse": float(mse_curve.mean()),
                        "mse_from_3": float(mse_curve[1:].mean()) if len(positions) > 1 else None,
                        "nmse": float(error.sum() / target_energy) if target_energy else None,
                        "nmse_from_3": float(error[1:].sum() / target_energy_from_3) if target_energy_from_3 else None,
                        "per_position_mse": mse_curve.tolist(),
                    }
                    for name, value in values.items():
                        metrics[name][seed][sigma][method] = value

    result = summarize(metrics.pop("mse"))
    result.update({name: summarize(per_seed) for name, per_seed in metrics.items()})
    result["positions"] = positions
    result["sampling"] = "unpaired" if unpaired else "paired"
    return result


def evaluate(model, device, seeds, functions, prompts, points, batch_size, *, unpaired=False):
    import torch

    def predict(block, labels):
        inputs = torch.from_numpy(block).unsqueeze(-1).to(device)
        targets = torch.as_tensor(labels, dtype=inputs.dtype, device=device)
        return model(inputs, targets).cpu().numpy()

    with torch.inference_mode():
        return evaluate_predictions(
            predict, seeds, functions, prompts, points, batch_size, unpaired=unpaired,
        )


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--functions", type=int, default=100)
    parser.add_argument("--prompts", type=int, default=64)
    parser.add_argument("--points", type=int, default=41)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--unpaired", action="store_true", help="Redraw functions and prompts for each sigma")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.functions, args.prompts, args.batch_size) < 1 or args.points < 3:
        parser.error("Use positive function, prompt and batch counts, and at least three points")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use unique, non-negative seeds")
    import torch
    from eval import get_model_from_run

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
        model.to(device).eval(), device, args.seeds, args.functions, args.prompts, args.points, args.batch_size,
        unpaired=args.unpaired,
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
