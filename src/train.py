"""Entrenamiento: BCEWithLogits, AdamW + CosineAnnealing, early stopping sobre Macro-AUC de val."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import build_datasets
from src.evaluate import macro_auc, predict
from src.models.resnet1d import build_model
from src.utils.config import Config, parse_config_arg
from src.utils.seed import get_device, set_seed


def train(cfg: Config) -> Path:
    set_seed(cfg["seed"])
    device = get_device()
    tc = cfg["train"]
    models_dir = Path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    datasets, scaler, _ = build_datasets(cfg)
    scaler.save(models_dir / "scaler.npz")  # estadísticas calculadas solo con train
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        datasets["train"], batch_size=tc["batch_size"], shuffle=True,
        num_workers=tc["num_workers"], generator=gen, drop_last=True,
    )

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Dispositivo: {device} | parámetros: {n_params:,} | train: {len(datasets['train'])}")

    pos_weight = None
    if tc["use_pos_weight"]:
        y = datasets["train"].y
        pw = (len(y) - y.sum(axis=0)) / np.maximum(y.sum(axis=0), 1.0)
        pos_weight = torch.tensor(np.sqrt(pw), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc["epochs"])

    best_auc, best_epoch, bad_epochs = -1.0, 0, 0
    history: list[dict[str, float]] = []
    ckpt_path = models_dir / "best.pt"

    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            optimizer.step()
            total += loss.item() * len(x)
        scheduler.step()

        p_val, y_val = predict(model, datasets["val"], device)
        val_auc = macro_auc(y_val, p_val)
        train_loss = total / (len(train_loader) * tc["batch_size"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_auc": val_auc})
        print(
            f"epoch {epoch:02d} | loss {train_loss:.4f} | val macro-AUC {val_auc:.4f} | {time.time() - t0:.0f}s",
            flush=True,
        )

        if val_auc > best_auc:
            best_auc, best_epoch, bad_epochs = val_auc, epoch, 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_cfg": cfg["model"],
                    "classes": cfg["data"]["classes"],
                    "sampling_rate": cfg["data"]["sampling_rate"],
                    "best_epoch": epoch,
                    "val_macro_auc": val_auc,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= tc["patience"]:
                print(f"Early stopping en epoch {epoch} (mejor: {best_epoch}, AUC val {best_auc:.4f})")
                break

    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Mejor modelo: epoch {best_epoch}, val macro-AUC {best_auc:.4f} -> {ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    train(parse_config_arg("Entrena CardioLens-AI"))
