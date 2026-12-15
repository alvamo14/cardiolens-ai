"""Genera docs/gradcam_example.png con un ECG del fold 10 (uso: uv run python docs/make_figure.py)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import load_labeled_dataframe, load_record
from src.data.preprocessing import LeadScaler
from src.evaluate import load_checkpoint
from src.models.gradcam1d import GradCAM1D
from src.utils.config import load_config
from src.utils.seed import set_seed

cfg = load_config("configs/config.yaml")
set_seed(cfg["seed"])
model, _ = load_checkpoint("models/best.pt", torch.device("cpu"))
scaler = LeadScaler.load("models/scaler.npz")
classes = cfg["data"]["classes"]
df = load_labeled_dataframe(cfg)
df = df[(df.strat_fold == 10) & (df.MI == 1) & (df[[c for c in classes if c != "MI"]].sum(axis=1) == 0)]
row = df.iloc[0]
sig = load_record(cfg, row)
x = torch.from_numpy(np.ascontiguousarray(scaler.transform(sig).T)).unsqueeze(0)
with torch.no_grad():
    probs = torch.sigmoid(model(x))[0].numpy()
cam = GradCAM1D(model)(x, classes.index("MI"))[0]
t = np.arange(len(sig)) / cfg["data"]["sampling_rate"]
names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
fig, axes = plt.subplots(6, 2, figsize=(12, 9), sharex=True)
for i, n in enumerate(names):
    ax = axes[i % 6, i // 6]
    lo, hi = sig[:, i].min(), sig[:, i].max()
    ax.imshow(cam[None], extent=[t[0], t[-1], lo, hi], aspect="auto", cmap="Reds", alpha=0.6, vmin=0, vmax=1)
    ax.plot(t, sig[:, i], "k", lw=0.8)
    ax.set_ylabel(n, rotation=0, labelpad=14)
    ax.set_yticks([])
fig.suptitle(f"ecg_id {row.name} (MI real) · P(MI)={probs[1]:.2f} · Grad-CAM para MI")
fig.tight_layout()
fig.savefig("docs/gradcam_example.png", dpi=130)
print(probs)
