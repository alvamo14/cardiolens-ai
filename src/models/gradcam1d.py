"""Grad-CAM 1D: mapa de relevancia temporal para una patología concreta."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn


class GradCAM1D:
    """Grad-CAM sobre la última capa convolucional.

    Los 12 canales de entrada se mezclan en la primera convolución, por lo que el mapa resultante
    es temporal y común a las 12 derivaciones: indica *cuándo* mira el modelo, no *en qué lead*.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.target_layer  # type: ignore[attr-defined]

    def __call__(self, x: torch.Tensor, class_idx: int) -> NDArray[np.float32]:
        """`x`: (B, C, T). Devuelve (B, T) en [0, 1]."""
        was_training = self.model.training
        self.model.eval()
        store: dict[str, torch.Tensor] = {}
        handle = self.target_layer.register_forward_hook(
            lambda _m, _i, out: store.__setitem__("act", out)
        )
        try:
            with torch.enable_grad():
                logits = self.model(x)
                score = logits[:, class_idx].sum()
                (grads,) = torch.autograd.grad(score, store["act"])
        finally:
            handle.remove()
            self.model.train(was_training)

        act = store["act"].detach()
        weights = grads.mean(dim=2, keepdim=True)  # (B, K, 1): importancia por canal
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (B, 1, T')
        cam = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False).squeeze(1)
        cam_min = cam.min(dim=1, keepdim=True).values
        cam_max = cam.max(dim=1, keepdim=True).values
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam.cpu().numpy().astype(np.float32)
