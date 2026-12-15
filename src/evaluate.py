"""Evaluación en el fold 10: AUC, F1 óptimo, calibración y exportación de métricas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score, roc_curve  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from src.data.dataset import build_datasets  # noqa: E402
from src.models.resnet1d import ResNet1D, build_model  # noqa: E402
from src.utils.config import Config, parse_config_arg  # noqa: E402
from src.utils.seed import get_device, set_seed  # noqa: E402

Array = NDArray[np.float64]


@torch.no_grad()
def predict(
    model: torch.nn.Module, dataset: Dataset, device: torch.device, batch_size: int = 256
) -> tuple[Array, Array]:
    """Devuelve (probabilidades, etiquetas) sobre todo el dataset."""
    model.eval()
    probs, labels = [], []
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        probs.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs).astype(np.float64), np.concatenate(labels).astype(np.float64)


def per_class_auc(y_true: Array, y_prob: Array) -> list[float]:
    return [float(roc_auc_score(y_true[:, c], y_prob[:, c])) for c in range(y_true.shape[1])]


def macro_auc(y_true: Array, y_prob: Array) -> float:
    return float(np.mean(per_class_auc(y_true, y_prob)))


def optimal_thresholds(y_true: Array, y_prob: Array, grid_size: int) -> list[float]:
    """Umbral por clase que maximiza F1. Debe calcularse sobre VALIDACIÓN, no sobre test."""
    grid = np.linspace(0.01, 0.99, grid_size)
    out = []
    for c in range(y_true.shape[1]):
        scores = [f1_score(y_true[:, c], y_prob[:, c] >= t, zero_division=0) for t in grid]
        out.append(float(grid[int(np.argmax(scores))]))
    return out


def expected_calibration_error(y: Array, p: Array, n_bins: int) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def bootstrap_macro_auc_ci(
    y_true: Array, y_prob: Array, n_boot: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if (y_true[i].sum(axis=0) == 0).any() or (y_true[i].sum(axis=0) == n).any():
            continue
        vals.append(macro_auc(y_true[i], y_prob[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[ResNet1D, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model({"model": ckpt["model_cfg"]}).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _plot_calibration(y: Array, p: Array, classes: list[str], n_bins: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Calibración perfecta")
    for c, name in enumerate(classes):
        frac_pos, mean_pred = calibration_curve(y[:, c], p[:, c], n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", ms=3, label=name)
    ax.set_xlabel("Probabilidad predicha")
    ax.set_ylabel("Fracción de positivos")
    ax.set_title("Curvas de calibración (fold 10)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_roc(y: Array, p: Array, classes: list[str], aucs: list[float], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for c, name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y[:, c], p[:, c])
        ax.plot(fpr, tpr, label=f"{name} (AUC={aucs[c]:.3f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("1 - Especificidad")
    ax.set_ylabel("Sensibilidad")
    ax.set_title("Curvas ROC (fold 10)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def evaluate(cfg: Config) -> dict[str, Any]:
    set_seed(cfg["seed"])
    device = get_device()
    models_dir, reports_dir = Path(cfg["paths"]["models_dir"]), Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    classes: list[str] = cfg["data"]["classes"]
    ev = cfg["evaluation"]

    model, ckpt = load_checkpoint(models_dir / "best.pt", device)
    datasets, _, parts = build_datasets(cfg)

    # Umbrales óptimos: solo con validación (fold 9) -> sin leakage sobre test.
    pv, yv = predict(model, datasets["val"], device)
    thresholds = optimal_thresholds(yv, pv, ev["threshold_grid_size"])

    p_test, y_test = predict(model, datasets["test"], device)
    aucs = per_class_auc(y_test, p_test)
    lo, hi = bootstrap_macro_auc_ci(y_test, p_test, ev["n_bootstrap"], cfg["seed"])

    per_class: dict[str, dict[str, float]] = {}
    for c, name in enumerate(classes):
        pred = p_test[:, c] >= thresholds[c]
        tp = float(((pred == 1) & (y_test[:, c] == 1)).sum())
        per_class[name] = {
            "auc": aucs[c],
            "threshold": thresholds[c],
            "f1": float(f1_score(y_test[:, c], pred, zero_division=0)),
            "precision": tp / max(float(pred.sum()), 1.0),
            "recall": tp / max(float(y_test[:, c].sum()), 1.0),
            "prevalence": float(y_test[:, c].mean()),
            "ece": expected_calibration_error(y_test[:, c], p_test[:, c], ev["calibration_bins"]),
        }

    metrics = {
        "n_test": int(len(y_test)),
        "best_epoch": ckpt.get("best_epoch"),
        "sampling_rate": cfg["data"]["sampling_rate"],
        "macro_auc": float(np.mean(aucs)),
        "macro_auc_ci95": [lo, hi],
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "macro_ece": float(np.mean([v["ece"] for v in per_class.values()])),
        "per_class": per_class,
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (models_dir / "thresholds.json").write_text(
        json.dumps(dict(zip(classes, thresholds, strict=True)), indent=2), encoding="utf-8"
    )
    _plot_calibration(y_test, p_test, classes, ev["calibration_bins"], reports_dir / "calibration.png")
    _plot_roc(y_test, p_test, classes, aucs, reports_dir / "roc.png")

    print(f"Macro-AUC (fold 10): {metrics['macro_auc']:.4f}  IC95% [{lo:.4f}, {hi:.4f}]")
    for name, v in per_class.items():
        print(f"  {name:5s} AUC={v['auc']:.4f}  F1={v['f1']:.4f}  thr={v['threshold']:.2f}  ECE={v['ece']:.4f}")
    return metrics


if __name__ == "__main__":
    evaluate(parse_config_arg("Evalúa el mejor modelo en el fold 10"))
