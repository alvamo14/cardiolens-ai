"""Preprocesado de señales ECG: filtro paso banda y normalización por derivación."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfiltfilt

from src.utils.config import Config

FloatArray = NDArray[np.float32]


def bandpass_filter(
    signal: NDArray[np.floating],
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
    axis: int = 0,
) -> FloatArray:
    """Butterworth paso banda de fase cero (`sosfiltfilt`) a lo largo de `axis` (tiempo)."""
    nyq = fs / 2.0
    if not 0 < low_hz < high_hz < nyq:
        raise ValueError(f"Banda inválida: {low_hz}-{high_hz} Hz con fs={fs} Hz")
    sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return np.asarray(sosfiltfilt(sos, signal, axis=axis), dtype=np.float32)


class LeadScaler:
    """Normalización z-score por derivación. Se ajusta ÚNICAMENTE con el conjunto de train."""

    def __init__(self) -> None:
        self.mean: FloatArray | None = None
        self.std: FloatArray | None = None

    def fit(self, signals: NDArray[np.floating]) -> LeadScaler:
        """`signals`: (N, T, C). Calcula media y desviación por derivación."""
        if signals.ndim != 3:
            raise ValueError(f"Se esperaba (N, T, C), recibido {signals.shape}")
        self.mean = signals.mean(axis=(0, 1)).astype(np.float32)
        self.std = signals.std(axis=(0, 1)).astype(np.float32)
        return self

    def transform(self, signals: NDArray[np.floating]) -> FloatArray:
        """Acepta (T, C) o (N, T, C)."""
        if self.mean is None or self.std is None:
            raise RuntimeError("LeadScaler no ajustado: llamar a fit() con datos de train.")
        return ((signals - self.mean) / (self.std + 1e-8)).astype(np.float32)

    def save(self, path: str | Path) -> None:
        if self.mean is None or self.std is None:
            raise RuntimeError("LeadScaler no ajustado.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str | Path) -> LeadScaler:
        data = np.load(path)
        scaler = cls()
        scaler.mean, scaler.std = data["mean"], data["std"]
        return scaler


def filter_record(signal: NDArray[np.floating], cfg: Config) -> FloatArray:
    """Filtra una señal (T, 12) según la configuración."""
    pp = cfg["preprocessing"]
    return bandpass_filter(
        signal,
        fs=cfg["data"]["sampling_rate"],
        low_hz=pp["lowcut_hz"],
        high_hz=pp["highcut_hz"],
        order=pp["filter_order"],
        axis=0,
    )


def fix_length(signal: NDArray[np.floating], n_samples: int) -> FloatArray:
    """Recorta o rellena con ceros (por el final) hasta `n_samples`. Señal (T, C)."""
    t = signal.shape[0]
    if t >= n_samples:
        return np.asarray(signal[:n_samples], dtype=np.float32)
    pad = np.zeros((n_samples - t, signal.shape[1]), dtype=np.float32)
    return np.concatenate([signal.astype(np.float32), pad], axis=0)
