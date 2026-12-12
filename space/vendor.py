"""Copy the exact reproduction inputs from the lane repo and export final weights."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
from shutil import copyfile

from results import (
    DATA, HERE, comparison, comparison_notes, gaussian_note, markdown_table, public_verdict,
    read_data, report, verification_note,
)


ROOT = HERE.parent
ARMS = ("uniform", "gaussian")
SESSION_LOGS = ("icl-train.log", "icl-train-s2.log", "icl-train-s3.log")
CODE = (
    "kaggle/run_train.py", "src/base_models.py", "src/curriculum.py", "src/eval.py",
    "src/eval_table1.py", "src/models.py", "src/samplers.py", "src/schema.py",
    "src/tasks.py", "src/train.py", "src/conf/base.yaml", "src/conf/models/standard.yaml",
    "src/conf/bigaussian_distribution.yaml", "src/conf/polynomial_regression.yaml",
    "src/conf/polynomial_regression_paper.yaml",
)


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, destination)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def copy_repo_files():
    for path in CODE:
        copy(ROOT / path, HERE / "repro" / path)
    copy(ROOT / "LICENSE", HERE / "LICENSE")
    copy(ROOT / "notes" / "preregistration.md", DATA / "preregistration.md")
    for path in (ROOT / "notes" / "table1").iterdir():
        if path.suffix in {".json", ".log"}:
            target = DATA if path.suffix == ".json" else HERE / "logs" / "table1"
            copy(path, target / path.name)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def import_runs(runs):
    import torch
    from safetensors.torch import load_file, save_file
    import yaml

    timings = {arm: [] for arm in ARMS}
    logs = HERE / "logs"
    for stage, session_log in enumerate(SESSION_LOGS, 1):
        source = runs / f"icl_train_s{stage}"
        target = logs / f"s{stage}"
        copy(source / session_log, target / "kaggle.log")
        for arm in ARMS:
            training_log = target / f"{arm}.log"
            copy(source / arm / "train.log", training_log)
            stamps = re.findall(r"\[([\d:]+)<", training_log.read_text(encoding="utf-8"))
            seconds = sum(int(unit) * 60**i for i, unit in enumerate(reversed(stamps[-1].split(":"))))
            timings[arm].append(seconds)
    for path in ("bench.json", "icl-t4-bench.log"):
        copy(runs / "icl_bench" / path, logs / "bench" / path)
    write_json(DATA / "training-times.json", timings)

    weights = {}
    models = HERE / "models"
    models.mkdir(exist_ok=True)
    for arm in ARMS:
        run = runs / "icl_train_s3" / arm
        source = run / "state.pt"
        state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        completed = int(state["train_step"]) + 1
        config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        if completed != config["training"]["train_steps"]:
            raise ValueError(f"Incomplete {arm} checkpoint")
        tensors = state["model_state_dict"]
        destination = models / f"{arm}.safetensors"
        save_file(tensors, destination)
        saved = load_file(destination)
        if set(saved) != set(tensors) or any(not torch.equal(saved[key], value) for key, value in tensors.items()):
            raise ValueError(f"Model export mismatch: {arm}")
        copy(run / "config.yaml", DATA / f"{arm}-config.yaml")
        weights[arm] = {"completed_updates": completed, "checkpoint_sha256": digest(source), "sha256": digest(destination)}
        print(f"{arm}: {completed:,} updates, model-only SHA-256 {weights[arm]['sha256']}")
        del state, tensors, saved
    write_json(DATA / "weights.json", weights)


def generated_block(path, key, contents):
    document = path.read_text(encoding="utf-8")
    opening = f"<!-- BEGIN {key} -->"
    closing = f"<!-- END {key} -->"
    before, rest = document.split(opening, 1)
    _, after = rest.split(closing, 1)
    path.write_text(before + opening + "\n\n" + contents.strip() + "\n\n" + closing + after, encoding="utf-8")


def render_readme():
    path = HERE / "README.md"
    uniform = report()
    times = read_data("training-times.json")
    hashes = read_data("weights.json")
    quick = read_data("quick.json")
    config = uniform["config"]
    rows = [
        public_verdict(),
        "### Table 1 MSE\n\n" + markdown_table(*comparison(uniform, "mse")),
        "### Table 4 Transformer NMSE\n\n" + markdown_table(*comparison(uniform, "nmse")),
        "### Run sizes and measured training time",
        f"The full evaluation uses {len(config['seeds'])} evaluation seeds, "
        f"{config['functions_per_seed']} functions per seed, {config['prompts_per_function']} prompts per function "
        f"and {config['points_per_prompt']} points per prompt. The quick check uses one of those seeds, "
        f"{quick['functions']} functions and {quick['prompts']} prompts per function, with the same points and scales.",
        markdown_table(
            ["Arm", "Completed updates", "Training-loop T4 hours", "Model SHA-256"],
            [[arm, f"{item['completed_updates']:,}", f"{sum(times[arm]) / 3600:.2f}", f"`{item['sha256']}`"]
             for arm, item in hashes.items()],
        ),
        "Training-loop time sums the elapsed times recorded in the per-arm progress logs. The two arms ran concurrently.",
    ]
    protocol = (DATA / "protocol.md").read_text(encoding="utf-8")
    generated_block(path, "GENERATED", "\n\n".join(rows))
    generated_block(path, "PROTOCOL", "\n\n".join((protocol.strip(), comparison_notes(), gaussian_note())))
    generated_block(path, "VERIFICATION", verification_note())
    report_path = ROOT / "notes" / "ckpt3_report.md"
    generated_block(report_path, "VERDICT", public_verdict("table1"))
    generated_block(report_path, "COMPARISON", comparison_notes())
    generated_block(report_path, "GAUSSIAN", gaussian_note())
    generated_block(report_path, "PROTOCOL", protocol)
    generated_block(report_path, "VERIFICATION", verification_note("../space/data/verification"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Kaggle output root containing icl_train_s1 through s3")
    parser.add_argument("--reviews", type=Path, help="Folder containing the three independent reports")
    args = parser.parse_args()
    copy_repo_files()
    if args.runs:
        import_runs(args.runs)
    if args.reviews:
        for filename in read_data("verification.json")["reports"].values():
            copy(args.reviews / filename, DATA / "verification" / filename)
    render_readme()
    build = ROOT / "build"
    if (build / "README.md").is_file():
        for name in ("results.py", "cpu_model.py"):
            copy(HERE / name, build / name)
        for name in ("paper.json", "verdict.json", "verification.json", "weights.json", "protocol.md",
                     "uniform-config.yaml", "uniform-paired.json", "uniform-unpaired.json", "gaussian-paired.json"):
            copy(DATA / name, build / "data" / name)
        for filename in read_data("verification.json")["reports"].values():
            copy(DATA / "verification" / filename, build / "data" / "verification" / filename)
        copy(HERE / "models" / "uniform.safetensors", build / "models" / "uniform.safetensors")
        copy(ROOT / "src" / "eval_table1.py", build / "eval_table1.py")
        copy(ROOT / "LICENSE", build / "LICENSE")
        generated_block(build / "README.md", "GENERATED", "\n\n".join((public_verdict(), comparison_notes(), gaussian_note())))
        generated_block(build / "README.md", "PROTOCOL", (DATA / "protocol.md").read_text(encoding="utf-8"))
        generated_block(build / "README.md", "VERIFICATION", verification_note())
