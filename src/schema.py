from pathlib import Path

from munch import Munch
import yaml


DEFAULTS = {
    "test_run": False,
    "training": {
        "task_kwargs": {},
        "data_kwargs": {},
        "num_tasks": None,
        "num_training_examples": None,
        "batch_size": 64,
        "learning_rate": 3e-4,
        "train_steps": 1000,
        "save_every_steps": 1000,
        "keep_every_steps": -1,
        "resume_id": None,
        "curriculum": {"polynomial_degree": None},
    },
    "wandb": {
        "project": "in-context-training",
        "entity": "",
        "notes": "",
        "name": None,
        "log_every_steps": 10,
    },
}


def merge_config(base, override):
    result = base.copy()
    for key, value in override.items():
        previous = result.get(key)
        if (
            key not in {"data_kwargs", "task_kwargs"}
            and isinstance(previous, dict)
            and isinstance(value, dict)
        ):
            value = merge_config(previous, value)
        result[key] = value
    return result


def read_config(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError(f"Circular config inheritance at {path}")
    # The authors' configs reference this optional, untracked W&B settings file.
    if not path.exists() and path == Path(__file__).resolve().with_name("conf") / "wandb.yaml":
        return {}
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    inherited = raw.pop("inherit", [])
    if not isinstance(inherited, list) or not all(isinstance(entry, str) for entry in inherited):
        raise ValueError(f"inherit must contain a list of paths in {path}")
    config = {}
    for entry in inherited:
        config = merge_config(config, read_config(path.parent / entry, (*parents, path)))
    return merge_config(config, raw)


def load_config(path):
    config = Munch.fromDict(merge_config(DEFAULTS, read_config(path)))
    if config.model.family != "gpt2":
        raise ValueError("This repository supports only the gpt2 model family")
    if config.training.data not in {"gaussian", "bigaussian", "biuniform", "uniform"}:
        raise ValueError(f"Unknown training data distribution: {config.training.data}")
    return config
