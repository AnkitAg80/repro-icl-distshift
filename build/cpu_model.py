"""FP32 inference for the released scalar GPT-2, using the exported checkpoint."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors import safe_open
from threadpoolctl import threadpool_limits
import yaml


HERE = Path(__file__).resolve().parent


def layer_norm(x, weight, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(np.square(centered).mean(axis=-1, keepdims=True) + 1e-5) * weight + bias


def gelu(x):
    return (0.5 * x) * (1.0 + np.tanh(np.sqrt(np.float32(2.0 / np.pi)) * (x + 0.044715 * x**3)))


class UniformTransformer:
    def __init__(self, path, config):
        if config["family"] != "gpt2" or config["n_dims"] != 1:
            raise ValueError("Expected the scalar GPT-2 checkpoint")
        self.heads = config["n_head"]
        self.layers = config["n_layer"]
        with safe_open(path, framework="numpy") as handle:
            # The GPT-2 token embeddings are unused when inputs_embeds is supplied.
            self.weights = {key: handle.get_tensor(key) for key in handle.keys() if key != "_backbone.wte.weight"}

    def __call__(self, inputs, targets):
        if inputs.ndim != 2 or inputs.shape != targets.shape:
            raise ValueError("Expected equally sized matrices of scalar inputs and targets")
        weights = self.weights
        batch, points = inputs.shape
        tokens = np.stack((inputs, targets.astype(np.float32)), axis=-1).reshape(batch, 2 * points, 1)
        length = tokens.shape[1]
        if length > len(weights["_backbone.wpe.weight"]):
            raise ValueError("Prompt exceeds the checkpoint context length")
        mask = np.triu(np.ones((length, length), dtype=bool), k=1)

        def dense(x, name):
            return x @ weights[f"{name}.weight"] + weights[f"{name}.bias"]

        def norm(x, name):
            return layer_norm(x, weights[f"{name}.weight"], weights[f"{name}.bias"])

        with threadpool_limits(limits=2, user_api="blas"):
            hidden = tokens * weights["_read_in.weight"].T + weights["_read_in.bias"]
            hidden += weights["_backbone.wpe.weight"][:length]
            head_width = hidden.shape[-1] // self.heads
            for layer in range(self.layers):
                name = f"_backbone.h.{layer}"
                qkv = dense(norm(hidden, f"{name}.ln_1"), f"{name}.attn.c_attn")
                query, key, value = [
                    part.reshape(batch, length, self.heads, head_width).transpose(0, 2, 1, 3)
                    for part in np.split(qkv, 3, axis=-1)
                ]
                logits = (query @ key.swapaxes(-1, -2)) / np.float32(np.sqrt(head_width))
                logits[..., mask] = -np.inf
                probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
                probabilities /= probabilities.sum(axis=-1, keepdims=True)
                mixed = (probabilities @ value).transpose(0, 2, 1, 3).reshape(hidden.shape)
                hidden += dense(mixed, f"{name}.attn.c_proj")
                intermediate = gelu(dense(norm(hidden, f"{name}.ln_2"), f"{name}.mlp.c_fc"))
                hidden += dense(intermediate, f"{name}.mlp.c_proj")
            hidden = norm(hidden, "_backbone.ln_f")
            return (hidden[:, ::2] @ weights["_read_out.weight"].T + weights["_read_out.bias"])[..., 0]


@lru_cache(maxsize=1)
def uniform_model():
    config = yaml.safe_load((HERE / "data" / "uniform-config.yaml").read_text(encoding="utf-8"))
    return UniformTransformer(HERE / "models" / "uniform.safetensors", config["model"])
