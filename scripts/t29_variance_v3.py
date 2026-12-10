"""T29 — two variance signals on split v3, for thesis §2.5.2 and Ch.4.

1. Seed spread: sd of dev macro-F1 (category, multi-task) or dev MAE (salary) across the
   five seeds 42–46 of every `*-sal17chunk` family that has them.
2. Best vs last epoch: dev macro-F1 at the best epoch minus at the last epoch run, from
   `history.jsonl`, for every category / multi-task `*-sal17chunk` run.

Read-only over `artifacts/`; writes `artifacts/eda/variance-v3.json`.

    .venv/bin/python scripts/t29_variance_v3.py
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "eda/variance-v3.json"
RUN = re.compile(r"^(dl-(cat|sal|mtl)-.+-sal17chunk(?:-[a-z0-9]+)?)-s(4[2-6])$")


def score(m: dict, task: str) -> float:
    if task == "cat":
        return m["metrics"]["f1_macro"]
    if task == "sal":
        return m["metrics"]["mae_trieu"]
    return m["metrics_cat"]["f1_macro"]


def main() -> None:
    families = defaultdict(dict)
    drops = {}
    for d in sorted(ART.iterdir()):
        hit = RUN.match(d.name)
        if not hit or not (d / "metrics.json").exists():
            continue
        family, task, seed = hit.groups()
        if family.endswith("-t24base"):
            # T24's baseline re-runs dl-cat-cafebert-dense-sal17chunk with the same seeds
            # and gives identical numbers; counting it twice would skew both summaries.
            continue
        families[family][int(seed)] = score(json.loads((d / "metrics.json").read_text()), task)
        if task != "sal":
            f1 = [json.loads(line)["val_macro_f1"] for line in (d / "history.jsonl").open()]
            drops[d.name] = {"best": max(f1), "last": f1[-1], "drop": max(f1) - f1[-1],
                             "best_epoch": int(np.argmax(f1)) + 1, "epochs_run": len(f1)}
    spread = {f: {"metric": "mae_trieu" if "-sal-" in f else "f1_macro", "n_seeds": len(v),
                  "mean": float(np.mean(list(v.values()))),
                  "sd": float(np.std(list(v.values()), ddof=1))}
              for f, v in families.items() if len(v) == 5}
    out = {"scored_on": "dev", "seed_spread": spread, "best_vs_last": drops}
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for f, v in spread.items():
        print(f"{f:50s} {v['metric']:9s} {v['mean']:.4f} ± {v['sd']:.4f}")
    dv = np.array([v["drop"] for v in drops.values()])
    print(f"best−last drop over {len(dv)} runs: min {dv.min():.4f}  median {np.median(dv):.4f}  max {dv.max():.4f}")
    print("final:", drops.get("dl-mtl-cafebert-rnn-sal17chunk-h256-s42"))


if __name__ == "__main__":
    main()
