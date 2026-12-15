"""Los ECGs de `examples/` deben ser coherentes: la app depende de ellos cuando no hay dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.utils.config import load_config

EXAMPLES = Path("examples")


def test_examples_index_matches_files_and_shapes() -> None:
    cfg = load_config("configs/config.yaml")
    index = json.loads((EXAMPLES / "index.json").read_text(encoding="utf-8"))
    n = cfg["data"]["sampling_rate"] * cfg["data"]["duration_seconds"]
    assert len(index) >= 4
    for ecg_id, meta in index.items():
        sig = np.load(EXAMPLES / f"{ecg_id}.npy")
        assert sig.shape == (n, 12) and np.isfinite(sig).all()
        assert set(meta["labels"]) <= set(cfg["data"]["classes"]) and meta["labels"]
