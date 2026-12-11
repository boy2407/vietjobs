"""T29 — gom số độ lệch và phương sai cho mục 4.8.3 từ ``metrics_train.json`` (Đợt 33).

Độ lệch của bài toán ngành = mốc tham chiếu trên train (``t24-ceiling.json``, macro-F1 khi luôn đoán
nhãn đa số của mỗi nội dung ba cột chính) trừ macro-F1 train. Phương sai = khoảng train–dev.
Bài toán lương không có mốc tham chiếu tương tự, nên chỉ có khoảng dev–train của MAE.
Chỉ đọc ``artifacts/``; ghi ``artifacts/eda/bias-variance-v3.json``.

    .venv/bin/python scripts/t29_bias_variance.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parents[1] / "artifacts"
FINAL = "dl-mtl-cafebert-rnn-sal17chunk-h256-s42"
DENSE = [f"dl-mtl-cafebert-dense-sal17chunk-s{s}" for s in range(42, 47)]


def row(run_id: str, ref: float) -> dict:
    m = json.loads((ART / run_id / "metrics_train.json").read_text(encoding="utf-8"))
    f1_tr, f1_dev = m["train"]["metrics_cat"]["f1_macro"], m["dev"]["metrics_cat"]["f1_macro"]
    mae_tr, mae_dev = m["train"]["metrics_sal"]["mae_trieu"], m["dev"]["metrics_sal"]["mae_trieu"]
    return {"f1_train": f1_tr, "f1_dev": f1_dev, "bias_f1": ref - f1_tr, "gap_f1": f1_tr - f1_dev,
            "mae_train": mae_tr, "mae_dev": mae_dev, "gap_mae": mae_dev - mae_tr}


def main() -> None:
    ref = json.loads((ART / "eda/t24-ceiling.json").read_text())["segmented"]["oracle_macro_f1"]
    final = row(FINAL, ref)
    dense = [row(r, ref) for r in DENSE]
    summary = {k: {"mean": float(np.mean([d[k] for d in dense])),
                   "sd": float(np.std([d[k] for d in dense], ddof=1))} for k in dense[0]}
    out = {"reference_f1_train": ref, "final": {"run_id": FINAL, **final},
           "dense": {"runs": DENSE, "per_run": dense, "mean_sd": summary}}
    (ART / "eda/bias-variance-v3.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({"final": final, "dense": summary}, indent=1))


if __name__ == "__main__":
    main()
