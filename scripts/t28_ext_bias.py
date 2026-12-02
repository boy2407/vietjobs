"""T28 — lưu dự đoán lương ext37k từng tin cho MTL RNN, để đo lệch mức (bias) của CafeBERT.

Chỉ đọc ext37k, không đọc `test`. Cùng đường vào như `score_t23_mtl_rnn.py` (Rule 4);
cache token chỉ ghi vào `--tmp`. Ghi `artifacts/<run_id>/external_37k/predictions.parquet`.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src python scripts/t28_ext_bias.py --tmp <dir> cafebert bamibert
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t23_mtl_rnn import C, ext37k, predict, tokens  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("encoders", nargs="+")
    args = ap.parse_args()
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    df = ext37k()
    for enc in args.encoders:
        rid = f"dl-mtl-{enc}-rnn-sal17chunk-s42"
        rd = C.ARTIFACT_DIR / rid
        cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        labels = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))["labels"]
        p, lg = predict(rd, cfg, tokens(tmp, "ext37k", df, cfg), len(labels), torch.device("cuda"))
        out = pd.DataFrame({"y_true": df["salary_mid"].to_numpy(float), "y_pred": np.expm1(lg),
                            "strict_target": df["strict_target"], "pred_cat": np.array(labels)[p.argmax(1)]})
        out.to_parquet(rd / "external_37k" / "predictions.parquet")
        e = out["y_pred"] - out["y_true"]
        print(f"{rid} n={len(out)} MAE={e.abs().mean():.3f} lech_TB={e.mean():+.3f} "
              f"trung_vi_lech={e.median():+.3f} log_lech_TB={np.mean(lg - np.log1p(out['y_true'])):+.3f}", flush=True)


if __name__ == "__main__":
    main()
