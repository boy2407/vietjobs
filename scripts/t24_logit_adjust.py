"""T24.4 — post-hoc logit adjustment on the `t24base` dev probabilities, split v3.

The adjusted prediction is argmax_k (log p_k − τ · log π_k), τ = 1, with π_k the class
share in `train` (labels sorted as `train_dl` sorts them). Read-only: reads the five
`predictions_dev.parquet` files and `train.csv`, writes `artifacts/eda/t24-logit-adjust.json`.

    .venv/bin/python scripts/t24_logit_adjust.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/splits-sal17-11c/train.csv"
RUN = "dl-cat-cafebert-dense-sal17chunk-t24base-s{}"
SEEDS = (42, 43, 44, 45, 46)
TAU = 1.0
OUT = ROOT / "artifacts/eda/t24-logit-adjust.json"


def main() -> None:
    y_tr = pd.read_csv(TRAIN, usecols=["category"], dtype=str)["category"]
    labels = sorted(set(y_tr))
    prior = y_tr.value_counts().reindex(labels).to_numpy(dtype=np.float64)
    log_prior = np.log(prior / prior.sum())
    rows = {}
    for s in SEEDS:
        d = pd.read_parquet(ROOT / "artifacts" / RUN.format(s) / "predictions_dev.parquet")
        proba = np.stack(d["proba"].to_numpy())
        pred = np.array(labels)[proba.argmax(1)]
        assert (pred == d["y_pred"].to_numpy()).all(), "proba columns not in sorted label order"
        adj = np.log(np.clip(proba, 1e-12, None)) - TAU * log_prior
        y = d["y_true"].map({c: i for i, c in enumerate(labels)}).to_numpy()
        small = np.argsort(prior)[:5]  # the five smallest classes in train
        rows[s] = {"base": f1_score(y, proba.argmax(1), average="macro"),
                   "adjusted": f1_score(y, adj.argmax(1), average="macro"),
                   "share_true_in_5_smallest": float(np.isin(y, small).mean()),
                   "share_pred_in_5_smallest_base": float(np.isin(proba.argmax(1), small).mean()),
                   "share_pred_in_5_smallest_adjusted": float(np.isin(adj.argmax(1), small).mean())}
    base = np.array([r["base"] for r in rows.values()])
    adj = np.array([r["adjusted"] for r in rows.values()])
    out = {"tau": TAU, "prior": "train class share", "n_dev": int(len(y)), "per_seed": rows,
           "base_mean": base.mean(), "base_sd": base.std(ddof=1),
           "adjusted_mean": adj.mean(), "adjusted_sd": adj.std(ddof=1),
           "delta_mean": (adj - base).mean(), "delta_sd": (adj - base).std(ddof=1),
           "share_pred_in_5_smallest_adjusted_mean":
               float(np.mean([r["share_pred_in_5_smallest_adjusted"] for r in rows.values()])),
           "share_pred_in_5_smallest_base_mean":
               float(np.mean([r["share_pred_in_5_smallest_base"] for r in rows.values()]))}
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
