"""T29 — sai số lương của mô hình chốt theo bảy khoảng lương (mốc của Bảng 4.2), trên dev và VietJobs-37K.

Chỉ đọc dự đoán đã lưu; ghi ``artifacts/eda/sal-band-final.json``.

    .venv/bin/python scripts/t29_sal_band.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
RUN = ART / "dl-mtl-cafebert-rnn-sal17chunk-h256-s42"
EDGES = [0, 6, 10, 15, 20, 30, 50, float("inf")]
NAMES = ["<6", "6-10", "10-15", "15-20", "20-30", "30-50", ">=50"]


def bands(true: pd.Series, pred: pd.Series) -> dict:
    err = pred - true
    b = pd.cut(true, EDGES, right=False, labels=NAMES)
    g = err.groupby(b, observed=True)
    return {"n": int(len(true)), "mae": float(err.abs().mean()),
            "by_band": {k: {"n": int(g.size()[k]), "mae": float(g.apply(lambda s: s.abs().mean())[k]),
                            "mean_error": float(g.mean()[k])} for k in g.size().index}}


def main() -> None:
    dev = pd.read_parquet(RUN / "predictions_dev.parquet")
    out = {"run_id": RUN.name, "edges_trieu": EDGES[1:-1], "dev": bands(dev.y_true_sal, dev.y_pred_sal)}
    ext = pd.read_parquet(RUN / "external_37k/predictions.parquet")
    out["vietjobs_37k"] = bands(ext.y_true, ext.y_pred)  # y_true / y_pred ở tệp này là lương (triệu)
    (ART / "eda/sal-band-final.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
