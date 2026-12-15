"""1D-ResNet para ECG de 12 derivaciones (salida multietiqueta en logits)."""

from __future__ import annotations

import torch
from torch import nn

from src.utils.config import Config


class BasicBlock1D(nn.Module):
    """Bloque residual: Conv-BN-ReLU-Conv-BN + atajo (proyección si cambia forma)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride, pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, 1, pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU(inplace=True)
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm1d(out_ch)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ResNet1D(nn.Module):
    """Entrada (B, 12, T) -> logits (B, num_classes). Válido para cualquier T (100/500 Hz)."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        stem_channels: int = 32,
        stage_channels: list[int] | None = None,
        blocks_per_stage: list[int] | None = None,
        kernel_size: int = 7,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        stage_channels = stage_channels or [32, 64, 128, 256]
        blocks_per_stage = blocks_per_stage or [2, 2, 2, 2]
        if len(stage_channels) != len(blocks_per_stage):
            raise ValueError("stage_channels y blocks_per_stage deben tener igual longitud")

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, 15, 2, 7, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.ReLU(inplace=True),
        )
        stages: list[nn.Module] = []
        prev = stem_channels
        for i, (ch, n_blocks) in enumerate(zip(stage_channels, blocks_per_stage, strict=True)):
            blocks = [
                BasicBlock1D(prev if b == 0 else ch, ch, 2 if (b == 0 and i > 0) else 1,
                             kernel_size, dropout)
                for b in range(n_blocks)
            ]
            stages.append(nn.Sequential(*blocks))
            prev = ch
        self.stages = nn.ModuleList(stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(prev, num_classes))

    @property
    def target_layer(self) -> nn.Module:
        """Capa cuyos mapas de activación usa Grad-CAM (último stage convolucional)."""
        return self.stages[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.head(self.pool(x).flatten(1))


def build_model(cfg: Config) -> ResNet1D:
    m = cfg["model"]
    return ResNet1D(
        in_channels=m["in_channels"],
        num_classes=m["num_classes"],
        stem_channels=m["stem_channels"],
        stage_channels=list(m["stage_channels"]),
        blocks_per_stage=list(m["blocks_per_stage"]),
        kernel_size=m["kernel_size"],
        dropout=m["dropout"],
    )
