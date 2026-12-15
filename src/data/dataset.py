"""Dataset PyTorch multietiqueta de PTB-XL (superclases diagnósticas) con split por `strat_fold`."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from numpy.typing import NDArray
from torch.utils.data import Dataset

from src.data.preprocessing import LeadScaler, filter_record
from src.utils.config import Config

SPLITS = ("train", "val", "test")


def _aggregate_labels(
    scp_codes: dict[str, float], code_to_class: dict[str, str], classes: list[str], min_lik: float
) -> list[int]:
    present = {code_to_class[c] for c, lik in scp_codes.items() if c in code_to_class and lik >= min_lik}
    return [int(c in present) for c in classes]


def load_labeled_dataframe(cfg: Config) -> pd.DataFrame:
    """Metadatos de PTB-XL con columnas multi-hot por superclase; descarta ECGs sin etiqueta."""
    data_dir = Path(cfg["paths"]["data_dir"])
    classes: list[str] = cfg["data"]["classes"]
    df = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    code_to_class: dict[str, str] = scp["diagnostic_class"].to_dict()

    labels = np.array(
        [
            _aggregate_labels(c, code_to_class, classes, cfg["data"]["min_likelihood"])
            for c in df["scp_codes"]
        ],
        dtype=np.float32,
    )
    for i, name in enumerate(classes):
        df[name] = labels[:, i]
    return df[labels.sum(axis=1) > 0].copy()


def split_by_fold(df: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """Split oficial por paciente. Garantiza que los folds sean disjuntos."""
    folds = cfg["data"]["folds"]
    parts = {name: df[df["strat_fold"].isin(folds[name])] for name in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b and set(parts[a].index) & set(parts[b].index):
                raise AssertionError(f"Solapamiento de ECGs entre {a} y {b}")
    return parts


def record_path(cfg: Config, row: pd.Series) -> Path:
    key = "filename_lr" if int(cfg["data"]["sampling_rate"]) == 100 else "filename_hr"
    return Path(cfg["paths"]["data_dir"]) / str(row[key])


def load_record(cfg: Config, row: pd.Series) -> NDArray[np.float32]:
    """Lee y filtra un registro individual -> (T, 12) en mV."""
    sig, _ = wfdb.rdsamp(str(record_path(cfg, row)))
    return filter_record(sig, cfg)


def load_signals(cfg: Config, df: pd.DataFrame) -> NDArray[np.float32]:
    """Señales filtradas (N, T, 12) alineadas con `df`; cacheadas en `processed_dir`."""
    fs = int(cfg["data"]["sampling_rate"])
    cache_dir = Path(cfg["paths"]["processed_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig_path, ids_path = cache_dir / f"signals_{fs}.npy", cache_dir / f"ecg_ids_{fs}.npy"

    if sig_path.exists() and ids_path.exists():
        cached_ids = np.load(ids_path)
        if np.array_equal(cached_ids, df.index.to_numpy()):
            return np.load(sig_path)

    print(f"Leyendo y filtrando {len(df)} registros a {fs} Hz (se cachea) ...", flush=True)
    out = np.stack([load_record(cfg, row) for _, row in df.iterrows()]).astype(np.float32)
    np.save(sig_path, out)
    np.save(ids_path, df.index.to_numpy())
    return out


class PTBXLDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Devuelve (señal (12, T) normalizada, etiquetas (n_clases,))."""

    def __init__(
        self,
        signals: NDArray[np.float32],
        labels: NDArray[np.float32],
        scaler: LeadScaler,
        augment: bool = False,
        aug_cfg: dict | None = None,
        sampling_rate: int = 100,
        seed: int = 0,
    ) -> None:
        if len(signals) != len(labels):
            raise ValueError("signals y labels deben tener igual longitud")
        self.x = scaler.transform(signals)  # (N, T, 12), escalado con estadísticas de train
        self.y = labels.astype(np.float32)
        self.augment = augment and bool(aug_cfg and aug_cfg.get("enabled", False))
        self.aug_cfg = aug_cfg or {}
        self.fs = sampling_rate
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.x)

    def _augment(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        c = self.aug_cfg
        lo, hi = c["amplitude_range"]
        x = x * self.rng.uniform(lo, hi)
        x = x + self.rng.normal(0.0, c["noise_std"], size=x.shape).astype(np.float32)
        max_shift = int(c["max_shift_seconds"] * self.fs)
        if max_shift > 0:
            x = np.roll(x, int(self.rng.integers(-max_shift, max_shift + 1)), axis=0)
        return x.astype(np.float32)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x[idx]
        if self.augment:
            x = self._augment(x)
        return torch.from_numpy(np.ascontiguousarray(x.T)), torch.from_numpy(self.y[idx])


def build_datasets(cfg: Config) -> tuple[dict[str, PTBXLDataset], LeadScaler, dict[str, pd.DataFrame]]:
    """Construye train/val/test; el scaler se ajusta solo con el train."""
    df = load_labeled_dataframe(cfg)
    signals = load_signals(cfg, df)
    pos = {ecg_id: i for i, ecg_id in enumerate(df.index)}
    parts = split_by_fold(df, cfg)
    classes: list[str] = cfg["data"]["classes"]

    def take(name: str) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        idx = [pos[i] for i in parts[name].index]
        return signals[idx], parts[name][classes].to_numpy(dtype=np.float32)

    x_train, y_train = take("train")
    max_n = cfg["train"].get("max_train_samples")
    if max_n:
        x_train, y_train = x_train[:max_n], y_train[:max_n]
        parts["train"] = parts["train"].iloc[:max_n]
    scaler = LeadScaler().fit(x_train)

    datasets: dict[str, PTBXLDataset] = {}
    for name in SPLITS:
        x, y = (x_train, y_train) if name == "train" else take(name)
        datasets[name] = PTBXLDataset(
            x,
            y,
            scaler,
            augment=name == "train",
            aug_cfg=cfg["augmentation"],
            sampling_rate=int(cfg["data"]["sampling_rate"]),
            seed=cfg["seed"],
        )
    return datasets, scaler, parts
