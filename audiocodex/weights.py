"""Checkpoint download and loading."""

import os

import torch
from safetensors.torch import load_file

REPO_ID = "SonyCSLParis/audiocodex"
FILENAME = "audiocodex.safetensors"


def checkpoint_path(path=None):
    """Return a local checkpoint path, downloading it from the Hugging Face Hub on first use."""
    if path is not None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=REPO_ID, filename=FILENAME)


def load_weights(path, modules, device):
    """Load ``{prefix}.{name}`` tensors from a safetensors file into ``{prefix: module}``."""
    tensors = load_file(path, device=str(device))
    for prefix, module in modules.items():
        state = {k[len(prefix) + 1:]: v for k, v in tensors.items() if k.startswith(prefix + ".")}
        module.load_state_dict(state, strict=True)
    unexpected = [k for k in tensors if k.split(".", 1)[0] not in modules]
    if unexpected:
        raise RuntimeError(f"unexpected tensors in checkpoint: {unexpected[:5]}")


def build(model_cls, device):
    """Instantiate a model without initializing its parameters (they are loaded afterwards)."""
    with torch.device("meta"):
        model = model_cls()
    return model.to_empty(device=device).eval().requires_grad_(False)
