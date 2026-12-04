"""Row-normalised confusion matrix for a category or multi-task run, scored on dev.

Reads only ``predictions_dev.parquet`` and ``metrics.json``; ``test`` is never opened.

Usage:
    .venv/bin/python scripts/plot_confusion.py RUN_ID [RUN_ID ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARTIFACTS = Path("artifacts")
OUT_DIR = ARTIFACTS / "cat-confusion-v2"


def plot(run_id: str) -> Path:
    run = ARTIFACTS / run_id
    pred = pd.read_parquet(run / "predictions_dev.parquet")
    metrics = json.loads((run / "metrics.json").read_text())
    # Multi-task runs suffix the category columns with _cat.
    sfx = "_cat" if "y_true_cat" in pred.columns else ""
    y_true, y_pred = pred[f"y_true{sfx}"], pred[f"y_pred{sfx}"]
    f1 = (metrics.get("metrics_cat") or metrics["metrics"])["f1_macro"]

    labels = metrics["labels"]
    idx = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)))
    np.add.at(cm, (y_true.map(idx).to_numpy(), y_pred.map(idx).to_numpy()), 1)
    cm = cm / cm.sum(1, keepdims=True).clip(min=1)
    short = ["_".join(lab.split("_")[:2]) for lab in labels]

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}".replace(".", ","), ha="center", va="center",
                        fontsize=6, color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(short)), short, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(short)), short, fontsize=7)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn gốc")
    ax.set_title(f"Ma trận nhầm lẫn chuẩn hoá theo hàng — {run_id}\n"
                 f"dev n={len(pred)}, macro-F1={f1:.4f}".replace(".", ","), fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{run_id}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="+")
    for run_id in ap.parse_args().run_ids:
        print(plot(run_id))


if __name__ == "__main__":
    main()
