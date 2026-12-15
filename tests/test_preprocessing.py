"""Tests de preprocesado: filtros, NaNs, shapes y ausencia de leakage en el scaler."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.dataset import PTBXLDataset, split_by_fold
from src.data.preprocessing import LeadScaler, bandpass_filter, fix_length
from src.utils.config import load_config

FS = 100


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config("configs/config.yaml")


def _tone(freq: float, n: int = 1000, leads: int = 12) -> np.ndarray:
    t = np.arange(n) / FS
    return np.tile(np.sin(2 * np.pi * freq * t)[:, None], (1, leads)).astype(np.float32)


def test_bandpass_preserves_shape_and_is_finite() -> None:
    out = bandpass_filter(np.random.randn(1000, 12), FS, 0.5, 40.0)
    assert out.shape == (1000, 12) and out.dtype == np.float32
    assert np.isfinite(out).all()


def test_bandpass_attenuates_out_of_band_and_keeps_in_band() -> None:
    mid = 5.0  # dentro de banda
    kept = bandpass_filter(_tone(mid), FS, 0.5, 40.0)[100:-100].std() / _tone(mid).std()
    assert kept > 0.9
    drift = _tone(0.05, n=3000)
    assert bandpass_filter(drift, FS, 0.5, 40.0)[300:-300].std() < 0.2 * drift.std()  # deriva basal
    noise = _tone(48.0)
    assert bandpass_filter(noise, FS, 0.5, 40.0)[100:-100].std() < 0.2 * noise.std()  # ruido HF


def test_bandpass_rejects_invalid_band() -> None:
    with pytest.raises(ValueError):
        bandpass_filter(np.zeros((100, 12)), FS, 0.5, 60.0)  # por encima de Nyquist


def test_scaler_fits_only_given_data_and_normalizes() -> None:
    train = np.random.randn(50, 1000, 12).astype(np.float32) * 3 + 2
    other = np.random.randn(10, 1000, 12).astype(np.float32) * 10 - 5
    scaler = LeadScaler().fit(train)
    np.testing.assert_allclose(scaler.mean, train.mean(axis=(0, 1)), rtol=1e-5)
    z = scaler.transform(train)
    assert abs(z.mean()) < 1e-3 and abs(z.std() - 1) < 1e-3
    # Datos fuera de train NO modifican las estadísticas ya ajustadas.
    before = scaler.mean.copy()
    scaler.transform(other)
    np.testing.assert_array_equal(scaler.mean, before)
    assert np.isfinite(scaler.transform(other)).all()


def test_scaler_requires_fit_and_roundtrips(tmp_path) -> None:
    with pytest.raises(RuntimeError):
        LeadScaler().transform(np.zeros((10, 12), dtype=np.float32))
    s = LeadScaler().fit(np.random.randn(5, 100, 12).astype(np.float32))
    s.save(tmp_path / "s.npz")
    loaded = LeadScaler.load(tmp_path / "s.npz")
    np.testing.assert_array_equal(s.mean, loaded.mean)
    np.testing.assert_array_equal(s.std, loaded.std)


def test_fix_length_crop_and_pad() -> None:
    assert fix_length(np.ones((1200, 12)), 1000).shape == (1000, 12)
    padded = fix_length(np.ones((800, 12)), 1000)
    assert padded.shape == (1000, 12) and padded[800:].sum() == 0


def test_split_by_fold_is_disjoint_and_official(cfg: dict) -> None:
    df = pd.DataFrame({"strat_fold": np.repeat(np.arange(1, 11), 5)}, index=np.arange(50))
    parts = split_by_fold(df, cfg)
    assert set(parts["train"]["strat_fold"]) == set(range(1, 9))
    assert set(parts["val"]["strat_fold"]) == {9} and set(parts["test"]["strat_fold"]) == {10}
    assert len(parts["train"]) + len(parts["val"]) + len(parts["test"]) == 50


def test_dataset_item_shape_range_and_no_nans(cfg: dict) -> None:
    x = np.random.randn(8, 1000, 12).astype(np.float32)
    y = (np.random.rand(8, 5) > 0.5).astype(np.float32)
    ds = PTBXLDataset(x, y, LeadScaler().fit(x), augment=True, aug_cfg=cfg["augmentation"])
    sig, lab = ds[0]
    assert sig.shape == (12, 1000) and lab.shape == (5,)
    assert not np.isnan(sig.numpy()).any()
    assert set(lab.unique().tolist()) <= {0.0, 1.0}
