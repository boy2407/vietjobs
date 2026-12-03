"""T24 — are the final model's dev errors label conflicts or semantic overlap? Split v3.

Two readings on `dev` (2,422 rows) of `dl-mtl-cafebert-rnn-sal17chunk-h256-s42`:
1. Confidence: top-1 probability, top1−top2 margin, and how often the true label is the
   second choice — for correct rows, errors inside the five T24 class pairs, other errors.
2. Nearest `train` text: TF-IDF (word 1–2-grams, fitted on `train`) over the three fields
   the `category` task reads (`dl/text.build_text`). Error rate and neighbour-label agreement
   per cosine band; errors with no near-identical (cos ≥ 0.9) `train` text.
TF-IDF measures shared words, not meaning; one seed. Read-only; `test` is not read.

    PYTHONPATH=src .venv/bin/python scripts/t24_semantic_check.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from vietjobs.dl.text import build_text

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/processed/splits-sal17-11c"
RUN = "dl-mtl-cafebert-rnn-sal17chunk-h256-s42"
OUT = ROOT / "artifacts/eda/t24-semantic.json"
PAIRS = [("du_lịch", "kinh_doanh"), ("du_lịch", "sản_xuất"), ("marketing", "thiết_kế"),
         ("sản_xuất", "kinh_doanh"), ("thiết_kế", "xây_dựng")]
BANDS = [0.0, 0.4, 0.6, 0.8, 0.9, 1.0001]


def in_pair(a: str, b: str) -> bool:
    return any((a.startswith(x) and b.startswith(y)) or (a.startswith(y) and b.startswith(x))
               for x, y in PAIRS)


def main() -> None:
    tr = pd.read_csv(SPLITS / "train.csv", dtype=str, keep_default_na=False)
    dv = pd.read_csv(SPLITS / "dev.csv", dtype=str, keep_default_na=False)
    p = pd.read_parquet(ROOT / "artifacts" / RUN / "predictions_dev.parquet")
    yt, yp = p["y_true_cat"].to_numpy(), p["y_pred_cat"].to_numpy()
    assert (yt == dv["category"].to_numpy()).all()
    err = yt != yp

    labels = sorted(set(tr["category"]))
    proba = np.vstack(p["proba_cat"].to_numpy())
    top = -np.sort(-proba, 1)
    second = np.argsort(-proba, 1)[:, 1]
    true_id = np.array([labels.index(v) for v in yt])
    pair = np.array([in_pair(a, b) for a, b in zip(yt, yp)])
    conf = {}
    for name, m in [("correct", ~err), ("error_5_pairs", err & pair), ("error_other", err & ~pair)]:
        conf[name] = {"n": int(m.sum()), "mean_top1": float(top[m, 0].mean()),
                      "median_margin": float(np.median(top[m, 0] - top[m, 1])),
                      "true_is_second": float((second[m] == true_id[m]).mean())}

    t_tr = build_text(tr, task="category", segmented=True)
    t_dv = build_text(dv, task="category", segmented=True)
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=200_000)
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.fit_transform(t_tr))
    dist, idx = nn.kneighbors(vec.transform(t_dv))
    cos, nn_lab = 1 - dist[:, 0], tr["category"].to_numpy()[idx[:, 0]]
    bands = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (cos >= lo) & (cos < hi)
        bands.append({"cos": [lo, min(hi, 1.0)], "n": int(m.sum()), "error_rate": float(err[m].mean()),
                      "neighbour_has_true_label": float((nn_lab[m] == yt[m]).mean())})
    near = cos >= 0.9
    out = {"run": RUN, "n_dev": int(len(yt)), "errors": int(err.sum()),
           "errors_in_5_pairs": int((err & pair).sum()), "confidence": conf,
           "nearest_train_tfidf": bands,
           "errors_copying_near_identical_neighbour": int((err & near & (nn_lab == yp)).sum()),
           "errors_without_near_identical": int((err & ~near).sum()),
           "dev_rows_with_identical_train_text": int((cos > 1 - 1e-6).sum())}
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
