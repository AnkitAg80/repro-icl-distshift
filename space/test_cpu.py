"""Check the lightweight CPU forward pass against the original Transformer."""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["USE_TF"] = "0"

from munch import Munch
import numpy as np
from safetensors.torch import load_file
import torch
import yaml

from cpu_model import uniform_model
from results import DATA, HERE, report


def main():
    sys.path.insert(0, str(HERE / "repro" / "src"))
    from models import build_model

    torch.set_num_threads(2)
    eval_config = report()["config"]
    full_config = yaml.safe_load((DATA / "uniform-config.yaml").read_text(encoding="utf-8"))
    reference = build_model(Munch.fromDict(full_config["model"]))
    reference.load_state_dict(load_file(HERE / "models" / "uniform.safetensors", device="cpu"))
    reference.eval()
    fast = uniform_model()
    rng = np.random.default_rng(eval_config["seeds"][0])
    x = rng.uniform(-1.0, 1.0, (2, eval_config["points_per_prompt"])).astype(np.float32)
    labels = (0.9 * x + 0.6).astype(np.float32)
    differences = []
    with torch.inference_mode():
        for scale in eval_config["scales"]:
            expected = reference(torch.from_numpy(x)[..., None], torch.from_numpy(scale * labels)).numpy()
            actual = fast(x, scale * labels)
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
            differences.append(float(np.max(np.abs(actual - expected))))
    edited = labels.copy()
    edited[:, 2:] *= -1
    np.testing.assert_array_equal(fast(x, labels)[:, :3], fast(x, edited)[:, :3])
    print(f"NumPy/PyTorch parity at every evaluated scale, max absolute difference {max(differences):.8g}")
    print("Causal check: changing labels at or after position 2 leaves queries through position 2 unchanged.")


if __name__ == "__main__":
    main()
