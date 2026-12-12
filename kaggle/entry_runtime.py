"""Runtime shared by the standalone Kaggle kernel entry scripts."""

import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ARMS = {"uniform": 0, "gaussian": 1}
REQUIREMENTS = ("transformers==4.53.3", "munch", "numpy", "PyYAML", "scikit-learn", "tqdm")
FULL_STEPS = 500_000


def find_code(inputs, scratch):
    roots = [inputs, *sorted(inputs.rglob("icl-code"))]
    for root in roots:
        if (root / "kaggle/run_train.py").is_file() and (root / "src/train.py").is_file():
            return root
        archive = root / "icl-code.zip"
        if archive.is_file():
            code = scratch / "code"
            with ZipFile(archive) as packed:
                packed.extractall(code)
            if (code / "kaggle/run_train.py").is_file() and (code / "src/train.py").is_file():
                return code
            raise RuntimeError(f"Invalid ICL code archive: {archive}")
    raise FileNotFoundError(f"Attach your icl-code dataset under {inputs}")


def ensure_requirements():
    missing = []
    for requirement in REQUIREMENTS:
        name, _, pin = requirement.partition("==")
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed is None or (pin and installed != pin):
            missing.append(requirement)
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)


def check_gpus():
    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run([sys.executable, "-u", "-c", """
import torch
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPUs {names}', flush=True)
if len(names) < 2 or any('T4' not in name for name in names[:2]):
    raise SystemExit('This kernel requires two visible NVIDIA T4 GPUs.')
"""], check=True)


def find_resume(inputs, scratch, arm):
    names = {arm, f"icl-{arm}-seed42"}
    candidates = [
        state.parent for state in inputs.rglob("state.pt")
        if state.is_file() and state.parent.name in names and (state.parent / "config.yaml").is_file()
    ]
    archives = [archive for name in names for archive in inputs.rglob(f"{name}.zip") if archive.is_file()]
    if len(candidates) + len(archives) > 1:
        raise RuntimeError(f"Multiple {arm} checkpoints attached: {candidates + archives}. Attach one per arm.")
    if candidates:
        return candidates[0]
    if archives:
        with ZipFile(archives[0]) as packed:
            packed.extractall(scratch / arm)
        folders = [state.parent for state in (scratch / arm).rglob("state.pt") if (state.parent / "config.yaml").is_file()]
        if len(folders) != 1:
            raise RuntimeError(f"Expected one state.pt and config.yaml pair in {archives[0]}")
        return folders[0]
    return None


def run_arms(mode, code, inputs, working, scratch):
    commands = {}
    offsets = {}
    for arm, gpu in ARMS.items():
        output = working / arm
        command = [sys.executable, "-u", str(code / "kaggle/run_train.py"), arm,
                   "--gpu", str(gpu), "--run-dir", str(output)]
        if mode == "bench":
            command.append("--benchmark")
            log = output / "benchmark.log"
            offsets[arm] = log.stat().st_size if log.is_file() else 0
        else:
            command.extend(("--max-hours", "11"))
            resume = None if (output / "state.pt").is_file() else find_resume(inputs, scratch, arm)
            if resume:
                command.extend(("--resume-from", str(resume)))
                print(f"{arm}: resume from {resume}", flush=True)
        commands[arm] = command

    processes = {}
    try:
        for arm, command in commands.items():
            processes[arm] = subprocess.Popen(command, cwd=code)
        statuses = {arm: process.wait() for arm, process in processes.items()}
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
                process.wait()
    if any(statuses.values()):
        raise RuntimeError(f"ICL {mode} worker exit codes: {statuses}")

    if mode == "train":
        missing = [working / arm / name for arm in ARMS for name in ("state.pt", "config.yaml", "train.log")
                   if not (working / arm / name).is_file()]
        if missing:
            raise RuntimeError(f"Missing training outputs: {missing}")
        return

    results = {}
    for arm, gpu in ARMS.items():
        with (working / arm / "benchmark.log").open("rb") as log:
            log.seek(offsets[arm])
            current_log = log.read().decode("utf-8")
        match = re.search(r"Benchmark: (\d+) steps in ([\d.]+)s, ([\d.]+) steps/s", current_log)
        if not match or int(match[1]) != 50 or float(match[3]) <= 0:
            raise RuntimeError(f"{arm}: expected a valid timing for 50 post-warm-up updates")
        rate = float(match[3])
        hours = FULL_STEPS / (3600 * rate)
        print(f"{arm}: {rate:.3f} steps/s, {hours:.2f} h for {FULL_STEPS:,} updates", flush=True)
        results[arm] = {"gpu": gpu, "timed_steps": 50, "seconds": float(match[2]),
                        "steps_per_second": rate, "projected_hours_500k": hours}
    report = {"batch_size": 64, "points": 41, "precision": "fp32", "warmup_steps": 10,
              "target_steps": FULL_STEPS, "arms": results}
    temp = working / "bench.json.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(working / "bench.json")


def main(mode):
    inputs = Path(os.environ.get("ICL_INPUT_DIR", "/kaggle/input")).resolve()
    working = Path(os.environ.get("ICL_WORKING_DIR", "/kaggle/working")).resolve()
    working.mkdir(parents=True, exist_ok=True)
    check_gpus()
    with TemporaryDirectory(prefix="icl-kaggle-") as temp:
        scratch = Path(temp)
        code = find_code(inputs, scratch)
        print(f"ICL code: {code}", flush=True)
        ensure_requirements()
        run_arms(mode, code, inputs, working, scratch)
