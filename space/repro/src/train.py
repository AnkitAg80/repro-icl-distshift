import argparse
import datetime
import math
from pathlib import Path
import random
import time
from time import monotonic

import numpy as np
import torch
from tqdm import tqdm
import yaml

from curriculum import Curriculum
from models import build_model
from samplers import get_data_sampler
from schema import load_config
from tasks import get_task_sampler

torch.backends.cudnn.benchmark = True


def train_step(model, xs, ys, optimizer, loss_func):
    optimizer.zero_grad()
    output = model(xs, ys)
    loss = loss_func(output, ys)
    loss.backward()
    optimizer.step()
    return loss.detach().item(), output.detach()


def sample_seeds(total_seeds, count):
    seeds = set()
    while len(seeds) < count:
        seeds.add(random.randint(0, total_seeds - 1))
    return seeds


def save_checkpoint(path, model, optimizer, step, device):
    kind, keys, position, has_gauss, cached_gauss = np.random.get_state()
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_step": step,
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "python": random.getstate(),
            "numpy": (kind, keys.tolist(), position, has_gauss, cached_gauss),
        },
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_rng(rng, device):
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda" and rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)
    random.setstate(rng["python"])
    kind, keys, position, has_gauss, cached_gauss = rng["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))


def train(
    model, args, device, *, resume_path=None, log_metrics=None, benchmark_warmup=None,
    benchmark_total_steps=None, stop_at=None,
):
    training = args.training
    optimizer = torch.optim.Adam(model.parameters(), lr=training.learning_rate)
    curriculum = Curriculum(training.curriculum)
    data_sampler = get_data_sampler(training.data, model.n_dims, **(training.data_kwargs or {}))
    task_sampler = get_task_sampler(
        training.task, model.n_dims, training.batch_size,
        num_tasks=training.num_tasks, **training.task_kwargs,
    )

    starting_step = 0
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        starting_step = state["train_step"] + 1
        for _ in range(starting_step):
            curriculum.update()
        if "rng" in state:
            restore_rng(state["rng"], device)
        del state
        print(f"Resuming at step {starting_step}", flush=True)

    state_path = Path(args.out_dir) / "state.pt"
    if resume_path is not None and starting_step >= training.train_steps and not state_path.exists():
        save_checkpoint(state_path, model, optimizer, starting_step - 1, device)
    progress = tqdm(range(starting_step, training.train_steps), mininterval=1)
    benchmark_start = None
    last_loss = None
    for step in progress:
        if stop_at is not None and monotonic() >= stop_at:
            save_checkpoint(state_path, model, optimizer, step - 1, device)
            print(f"Session budget reached after {step} updates. Saved {state_path}", flush=True)
            return True
        if benchmark_warmup is not None and step == benchmark_warmup:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            benchmark_start = time.perf_counter()
        data_kwargs = {}
        task_kwargs = {}
        if "polynomial" in training.task:
            task_kwargs["max_dim"] = curriculum.polynomial_degree
        if "sparse" in training.task:
            task_kwargs["valid_coords"] = curriculum.n_dims_truncated
        if training.num_training_examples is not None:
            assert training.num_training_examples >= training.batch_size
            seeds = sample_seeds(training.num_training_examples, training.batch_size)
            data_kwargs["seeds"] = seeds
            task_kwargs["seeds"] = [seed + 1 for seed in seeds]

        # The released mixture samplers interpret the third positional arg as mode.
        xs = data_sampler.sample_xs(
            curriculum.n_points, training.batch_size, curriculum.n_dims_truncated, **data_kwargs
        )
        task = task_sampler(**task_kwargs)
        ys = task.evaluate(xs).to(device)
        loss, output = train_step(model, xs.to(device), ys, optimizer, task.get_training_metric())
        last_loss = loss

        if log_metrics is not None and step % args.wandb.log_every_steps == 0:
            point_wise_loss = task.get_metric()(output, ys).mean(dim=0)
            baseline_loss = sum(
                max(curriculum.n_dims_truncated - i, 0) for i in range(curriculum.n_points)
            ) / curriculum.n_points
            log_metrics(
                {
                    "overall_loss": loss,
                    "excess_loss": loss / baseline_loss,
                    "pointwise/loss": dict(zip(range(curriculum.n_points), point_wise_loss.cpu().numpy())),
                    "n_points": curriculum.n_points,
                    "n_dims": curriculum.n_dims_truncated,
                    "polynomial_degree": curriculum.polynomial_degree,
                },
                step=step,
            )

        curriculum.update()
        progress.set_description(f"loss {loss:.6g}", refresh=False)
        if not args.test_run:
            if step % training.save_every_steps == 0 or step + 1 == training.train_steps:
                save_checkpoint(state_path, model, optimizer, step, device)
            if training.keep_every_steps > 0 and step > 0 and step % training.keep_every_steps == 0:
                torch.save(model.state_dict(), Path(args.out_dir) / f"model_{step}.pt")

    if last_loss is not None:
        print(f"Last training loss: {last_loss:.9g}")
    if benchmark_start is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - benchmark_start
        steps = training.train_steps - benchmark_warmup
        steps_per_second = steps / seconds
        print(f"Benchmark: {steps} steps in {seconds:.3f}s, {steps_per_second:.3f} steps/s")
        print(
            f"Projected training time at measured rate: "
            f"{benchmark_total_steps / (3600 * steps_per_second):.2f} h for {benchmark_total_steps:,} updates"
        )
        if device.type == "cuda":
            print(
                f"Peak CUDA memory: {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB allocated, "
                f"{torch.cuda.max_memory_reserved(device) / 2**20:.1f} MiB reserved"
            )
    return False


def check_resume_config(run_dir, args):
    with (run_dir / "config.yaml").open(encoding="utf-8") as stream:
        saved = yaml.safe_load(stream)
    ignored = {"train_steps", "resume_id", "save_every_steps", "keep_every_steps"}
    saved_training = {key: value for key, value in saved["training"].items() if key not in ignored}
    current = args.toDict()
    current_training = {key: value for key, value in current["training"].items() if key not in ignored}
    if (saved["model"], saved_training, saved.get("seed")) != (
        current["model"], current_training, current.get("seed")
    ):
        raise ValueError(f"Checkpoint settings differ from {run_dir / 'config.yaml'}")


def cli():
    parser = argparse.ArgumentParser(description="Train the in-context regression model")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--test_run", "--test-run", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume-from", type=Path, help="Prior run directory with state.pt and config.yaml")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--cuda-memory-mib", type=int, help="Cap the PyTorch CUDA allocator")
    parser.add_argument("--benchmark-warmup", type=int, help="Time remaining steps of a test run")
    parser.add_argument("--stop-at-monotonic", type=float, help="Absolute session deadline from the local launcher")
    options = parser.parse_args()
    args = load_config(options.config)
    benchmark_total_steps = args.training.train_steps
    args.test_run = args.test_run or options.test_run
    if args.test_run:
        curriculum = args.training.curriculum
        curriculum.points.start = curriculum.points.end
        curriculum.dims.start = curriculum.dims.end
        args.training.train_steps = 100
    if options.steps is not None:
        args.training.train_steps = options.steps
    if options.batch_size is not None:
        args.training.batch_size = options.batch_size
    if args.training.train_steps < 1 or args.training.batch_size < 1 or args.training.save_every_steps < 1:
        parser.error("Steps, batch size and save interval must be positive")
    if options.benchmark_warmup is not None and (
        not args.test_run or not 0 <= options.benchmark_warmup < args.training.train_steps
    ):
        parser.error("Benchmarking requires a test run and warm-up shorter than the run")
    if options.resume_from is not None and args.test_run:
        parser.error("A test run cannot resume a checkpoint")
    if options.stop_at_monotonic is not None and (args.test_run or not math.isfinite(options.stop_at_monotonic)):
        parser.error("A session deadline must be finite and requires a checkpointed training run")

    device = torch.device(options.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    if options.cuda_memory_mib is not None:
        if device.type != "cuda" or options.cuda_memory_mib <= 0:
            parser.error("A positive CUDA memory cap requires --device cuda")
        total_mib = torch.cuda.get_device_properties(device).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1, options.cuda_memory_mib / total_mib), device)
    if options.seed is not None:
        args.seed = options.seed
    if args.get("seed") is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)

    resume_path = None
    if not args.test_run:
        run_id = args.training.resume_id or f"{args.wandb.name}_{datetime.datetime.now():%m-%d_%H-%M}"
        out_dir = options.run_dir or Path(args.out_dir) / run_id
        source = out_dir if (out_dir / "state.pt").exists() else options.resume_from
        if source is not None:
            resume_path = source / "state.pt"
            if not resume_path.is_file():
                parser.error(f"Missing checkpoint: {resume_path}")
            check_resume_config(source, args)
        out_dir.mkdir(parents=True, exist_ok=True)
        args.out_dir = str(out_dir)
        temporary = out_dir / "config.yaml.tmp"
        temporary.write_text(yaml.safe_dump(args.toDict()), encoding="utf-8")
        temporary.replace(out_dir / "config.yaml")

    print(f"Running with: {args}", flush=True)
    wandb_run = None
    if not args.test_run and not options.no_wandb:
        import wandb

        wandb_run = wandb.init(
            dir=args.out_dir, project=args.wandb.project, entity=None,
            config=args.toDict(), notes=args.wandb.notes, name=args.wandb.name, mode="offline",
        )
    model = build_model(args.model).to(device).train()
    stopped_at_deadline = train(
        model, args, device, resume_path=resume_path,
        log_metrics=wandb_run.log if wandb_run else None,
        benchmark_warmup=options.benchmark_warmup, benchmark_total_steps=benchmark_total_steps,
        stop_at=options.stop_at_monotonic,
    )
    if wandb_run:
        wandb_run.finish()
    if not args.test_run and not options.skip_eval and not stopped_at_deadline:
        from eval import get_run_metrics

        get_run_metrics(args.out_dir, device=device)


if __name__ == "__main__":
    cli()
