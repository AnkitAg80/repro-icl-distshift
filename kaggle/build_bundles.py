"""Build one code dataset and two standalone Kaggle kernel uploads from this checkout."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


REPO = Path(__file__).resolve().parents[1]
OWNER = os.environ.get("KAGGLE_USERNAME", "your-kaggle-username")  # Kaggle account that owns the uploads
ROOT_FILES = {"LICENSE", "README.md", "environment.yml", "readme_ckpt1.md", "requirements-ckpt1.txt"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def build(destination):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO).decode().split("\0")
    paths = {Path(name) for name in tracked if name and (
        name in ROOT_FILES or (name.startswith(("src/", "kaggle/")) and Path(name).suffix in {".py", ".yaml"})
    )}
    paths.update(path.relative_to(REPO) for path in (REPO / "kaggle").glob("*.py"))
    destination.mkdir(parents=True, exist_ok=False)
    code = destination / "code"
    code.mkdir()
    with ZipFile(code / "icl-code.zip", "w", compression=ZIP_DEFLATED) as packed:
        for relative in sorted(paths):
            copied = code / relative
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / relative, copied)
            packed.write(copied, relative.as_posix())
    write_json(code / "dataset-metadata.json", {
        "title": "icl-code", "id": f"{OWNER}/icl-code", "licenses": [{"name": "other"}],
    })

    runtime = (REPO / "kaggle/entry_runtime.py").read_text(encoding="utf-8")
    for mode, slug in (("bench", "icl-t4-bench"), ("train", "icl-train")):
        bundle = destination / mode
        bundle.mkdir()
        wrapper = (REPO / f"kaggle/{mode}_entry.py").read_text(encoding="utf-8")
        entry = runtime + "\n\n" + wrapper.removeprefix("from entry_runtime import main\n").lstrip()
        (bundle / "entry.py").write_text(entry, encoding="utf-8")
        write_json(bundle / "kernel-metadata.json", {
            "id": f"{OWNER}/{slug}", "title": slug, "code_file": "entry.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{OWNER}/icl-code"], "machine_shape": "NvidiaTeslaT4",
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory to create")
    build(parser.parse_args().destination.resolve())
