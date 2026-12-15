"""Genera `examples/`: ECGs reales del fold 10 para probar la app sin descargar PTB-XL.

Incluye aciertos de varias clases y dos fallos del modelo (transparencia).
Uso: uv run python docs/make_examples.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import build_datasets, record_path
from src.evaluate import load_checkpoint, predict
from src.utils.config import load_config
from src.utils.seed import set_seed

cfg = load_config("configs/config.yaml")
set_seed(cfg["seed"])
classes = cfg["data"]["classes"]
model, _ = load_checkpoint("models/best.pt", torch.device("cpu"))
thr = json.loads(Path("models/thresholds.json").read_text())
thresholds = np.array([thr[c] for c in classes])

datasets, _, parts = build_datasets(cfg)
probs, y = predict(model, datasets["test"], torch.device("cpu"))
df = parts["test"]
pred = probs >= thresholds
exact = (pred == (y == 1)).all(axis=1)
single = y.sum(axis=1) == 1


def first(mask: np.ndarray) -> int | None:
    idx = np.where(mask)[0]
    return int(idx[0]) if len(idx) else None


chosen: list[int] = []
for c, name in enumerate(classes):  # un acierto claro por clase (excepto HYP, la más difícil)
    if name == "HYP":
        continue
    i = first(single & (y[:, c] == 1) & exact & (probs[:, c] > 0.9) & ~np.isin(np.arange(len(y)), chosen))
    if i is not None:
        chosen.append(i)
fails = np.where(single & ~exact & (y[:, 0] == 0))[0]
chosen += [int(i) for i in fails[:2]]

out = Path("examples")
out.mkdir(exist_ok=True)
index = {}
for i in chosen:
    row = df.iloc[i]
    ecg_id = int(df.index[i])
    sig, _ = wfdb.rdsamp(str(record_path(cfg, row)))
    np.save(out / f"{ecg_id}.npy", sig.astype(np.float32))
    index[str(ecg_id)] = {
        "age": float(row["age"]),
        "sex": int(row["sex"]),
        "labels": [c for c in classes if row[c] == 1],
        "model_detected": [c for c, f in zip(classes, pred[i], strict=True) if f],
    }
(out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
print(json.dumps(index, indent=1))
