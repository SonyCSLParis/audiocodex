"""Tests of checkpoint resolution and loading (no network access needed)."""

import pytest
import torch
from safetensors.torch import save_file

from audiocodex import weights


def test_default_checkpoint_is_downloaded_from_the_hub(monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kwargs: calls.append(kwargs) or "/cache/audiocodex.safetensors")
    assert weights.checkpoint_path() == "/cache/audiocodex.safetensors"
    assert calls == [{"repo_id": "SonyCSLParis/audiocodex", "filename": "audiocodex.safetensors"}]


def test_explicit_checkpoint(tmp_path):
    path = tmp_path / "model.safetensors"
    path.touch()
    assert weights.checkpoint_path(str(path)) == str(path)
    with pytest.raises(FileNotFoundError):
        weights.checkpoint_path(str(tmp_path / "missing.safetensors"))


def test_load_weights_is_strict(tmp_path):
    model = torch.nn.Linear(3, 2)
    path = tmp_path / "w.safetensors"
    save_file({"net.weight": torch.ones(2, 3), "net.bias": torch.zeros(2)}, path)
    weights.load_weights(path, {"net": model}, "cpu")
    assert torch.equal(model.weight, torch.ones(2, 3))

    save_file({"net.weight": torch.ones(2, 3), "net.bias": torch.zeros(2), "other.x": torch.zeros(1)}, path)
    with pytest.raises(RuntimeError, match="unexpected"):
        weights.load_weights(path, {"net": model}, "cpu")
    save_file({"net.weight": torch.ones(2, 3)}, path)
    with pytest.raises(RuntimeError, match="bias"):
        weights.load_weights(path, {"net": model}, "cpu")


def test_build_creates_frozen_eval_model():
    model = weights.build(lambda: torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Dropout(0.5)), "cpu")
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert model[0].weight.device.type == "cpu"
