"""T24.1 — the five class pairs with the most label conflicts, split v3.

For each pair: the number of `train` groups (rows sharing the three base fields, as in
`t24_ceiling.py`) that hold both labels, and the dev errors of the CafeBERT RNN
`category` run between the two classes, in each direction.

Read-only; writes `artifacts/eda/t24-pairs.json`.

    .venv/bin/python scripts/t24_pairs.py
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import pandas as pd

from vietjobs.dl.text import build_text

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/splits-sal17-11c/train.csv"
PRED = ROOT / "artifacts/dl-cat-cafebert-rnn-sal17chunk-s42/predictions_dev.parquet"
OUT = ROOT / "artifacts/eda/t24-pairs.json"
TOP = 5


def main() -> None:
    df = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    key = pd.Series(build_text(df, task="category", segmented=True), index=df.index)
    labels_per_group = df.groupby(key)["category"].agg(lambda s: frozenset(s))
    counts: dict[tuple[str, str], int] = {}
    for labs in labels_per_group:
        for a, b in combinations(sorted(labs), 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    pred = pd.read_parquet(PRED)
    err = pd.crosstab(pred["y_true"], pred["y_pred"])

    def n_err(t: str, p: str) -> int:
        return int(err.at[t, p]) if t in err.index and p in err.columns else 0

    rows = [{"a": a, "b": b, "train_groups_with_both": n,
             "dev_errors_a_to_b": n_err(a, b), "dev_errors_b_to_a": n_err(b, a)}
            for (a, b), n in sorted(counts.items(), key=lambda kv: -kv[1])[:TOP]]
    out = {"split": "splits-sal17-11c", "dev_run": PRED.parent.name, "pairs": rows}
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for r in rows:
        print(f"{r['a'][:22]:22s} {r['b'][:22]:22s} {r['train_groups_with_both']:4d} "
              f"{r['dev_errors_a_to_b']:3d} {r['dev_errors_b_to_a']:3d}")


if __name__ == "__main__":
    main()
