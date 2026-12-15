"""Tests de modelo: forward, Grad-CAM 1D y determinismo."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.gradcam1d import GradCAM1D
from src.models.resnet1d import build_model
from src.utils.config import load_config
from src.utils.seed import get_device, set_seed


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config("configs/config.yaml")


@pytest.mark.parametrize("length", [1000, 5000])  # 100 Hz y 500 Hz
def test_forward_shape_and_finite(cfg: dict, length: int) -> None:
    set_seed(cfg["seed"])
    model = build_model(cfg).eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 12, length))
    assert logits.shape == (4, cfg["model"]["num_classes"])
    assert torch.isfinite(logits).all()
    probs = torch.sigmoid(logits)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_backward_gives_finite_gradients(cfg: dict) -> None:
    model = build_model(cfg).train()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(torch.randn(4, 12, 1000)), torch.randint(0, 2, (4, 5)).float()
    )
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_gradcam_shape_range_and_restores_mode(cfg: dict) -> None:
    set_seed(cfg["seed"])
    model = build_model(cfg).train()
    x = torch.randn(3, 12, 1000)
    cam = GradCAM1D(model)(x, class_idx=2)
    assert cam.shape == (3, 1000)
    assert np.isfinite(cam).all() and cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6
    assert model.training  # restaura el modo previo
    assert not model.target_layer._forward_hooks  # no deja hooks colgando


def test_deterministic_given_seed(cfg: dict) -> None:
    x = torch.randn(2, 12, 1000, generator=torch.Generator().manual_seed(0))
    outs, cams = [], []
    for _ in range(2):
        set_seed(cfg["seed"])
        model = build_model(cfg).eval()
        with torch.no_grad():
            outs.append(model(x))
        cams.append(GradCAM1D(model)(x, 0))
    torch.testing.assert_close(outs[0], outs[1])
    np.testing.assert_allclose(cams[0], cams[1])


def test_get_device_returns_valid_device() -> None:
    assert get_device().type in {"cuda", "mps", "cpu"}
