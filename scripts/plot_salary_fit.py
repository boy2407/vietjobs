"""Label line vs predicted points for a salary run, scored on dev.

Postings are sorted by their true salary, so the label forms a rising line and
each prediction is a dot above or below it: the vertical gap is the error.
The y axis is log-scaled because dev salaries run from 1 to 200 trieu.

Usage:
    .venv/bin/python scripts/plot_salary_fit.py RUN_ID [RUN_ID ...]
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
OUT_DIR = ARTIFACTS / "sal-fit-v2"


def load(run_id: str) -> tuple[np.ndarray, np.ndarray, dict]:
    run = ARTIFACTS / run_id
    pred = pd.read_parquet(run / "predictions_dev.parquet")
    metrics = json.loads((run / "metrics.json").read_text())
    # Multi-task runs keep both heads in one file; salary is NaN where undisclosed.
    if "y_true_sal" in pred.columns:
        pred = pred.dropna(subset=["y_true_sal"])
        return pred["y_true_sal"].to_numpy(), pred["y_pred_sal"].to_numpy(), metrics["metrics_sal"]
    return pred["y_true"].to_numpy(), pred["y_pred"].to_numpy(), metrics["metrics"]


def plot(run_id: str) -> Path:
    y_true, y_pred, m = load(run_id)
    order = np.argsort(y_true, kind="stable")
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(x, y_pred[order], s=4, alpha=0.35, color="#d1495b", label="Dự đoán", zorder=1)
    ax.plot(x, y_true[order], color="#1f3b73", linewidth=1.8, label="Nhãn (lương thật)", zorder=2)
    ax.set_yscale("log")
    ax.set_xlabel("Tin tuyển dụng trên dev, xếp theo lương thật tăng dần")
    ax.set_ylabel("Lương (triệu đồng/tháng, thang log)")
    ax.set_title(f"{run_id}\nMAE={m['mae_trieu']:.2f} triệu · R²(log)={m['r2_log']:.3f} · "
                 f"±20%: {m['within_20pct']:.1%} · n={m['n']}", fontsize=9)
    ax.legend(loc="upper left", markerscale=3)
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{run_id}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="+")
    for run_id in ap.parse_args().run_ids:
        print(plot(run_id))


if __name__ == "__main__":
    main()
