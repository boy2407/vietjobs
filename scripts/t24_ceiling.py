"""T24.1 — label-noise ceiling on split v3.

Rows of `train` that share the text the model reads for `category` (the three base
fields, joined by `dl/text.build_text`) are grouped; each row is predicted as its
group's majority label and scored against its own label. The macro-F1 of that oracle
is the best any model reading only this text could reach on `train`.

Read-only; writes `artifacts/eda/t24-ceiling.json`.

    .venv/bin/python scripts/t24_ceiling.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from vietjobs.dl.text import build_text

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/splits-sal17-11c/train.csv"
OUT = ROOT / "artifacts/eda/t24-ceiling.json"


def main() -> None:
    df = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    out = {"split": "splits-sal17-11c/train", "n_rows": len(df)}
    for segmented in (True, False):
        key = pd.Series(build_text(df, task="category", segmented=segmented), index=df.index)
        majority = df.groupby(key)["category"].agg(lambda s: s.mode().iat[0])  # ties: first label alphabetically, as dataset-diagnosis A3
        pred = key.map(majority)
        # Accuracy does not depend on how ties are broken; macro-F1 does, so record a second rule.
        freq = df["category"].value_counts()
        majority_freq = df.groupby(key)["category"].agg(
            lambda s: max(s.mode(), key=lambda c: (freq[c], c))
        )
        pred_freq = key.map(majority_freq)
        n_labels = df.groupby(key)["category"].nunique()
        n_modes = df.groupby(key)["category"].agg(lambda s: len(s.mode()))
        conflict = n_labels[n_labels > 1].index
        out["segmented" if segmented else "unsegmented"] = {
            "groups": int(key.nunique()),
            "conflict_groups": int(len(conflict)),
            "tie_groups": int((n_modes > 1).sum()),
            "rows_in_conflict_groups": int(key.isin(conflict).sum()),
            "oracle_accuracy": accuracy_score(df["category"], pred),
            "oracle_macro_f1": f1_score(df["category"], pred, average="macro"),
            "oracle_accuracy_ties_most_frequent": accuracy_score(df["category"], pred_freq),
            "oracle_macro_f1_ties_most_frequent": f1_score(df["category"], pred_freq, average="macro"),
        }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
