"""T29 — 1.000 tin VietJobs-37K của Tuần 9 – V3, lấy dự đoán của mô hình chốt (h256) thay cho bản h100.

Không mã hóa lại: rút đúng 1.000 tin như `t26_ext37k_1k_v3.py` (cùng bộ lọc, cùng `random_state`) từ
`external_37k/predictions.parquet` của mô hình chốt, rồi kiểm tra trùng từng dòng với mẫu cũ.

    .venv/bin/python scripts/t29_sample1k_h256.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "artifacts/dl-mtl-cafebert-rnn-sal17chunk-s42/external_37k/sample1k/predictions.parquet"
RUN = ROOT / "artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/external_37k"
SEED = 20260826  # config.SPLIT_SEED, giống t26_ext37k_1k_v3.py

full = pd.read_parquet(RUN / "predictions.parquet")
r = full[full["strict_target"].notna()].sample(n=1000, random_state=SEED).reset_index(drop=True)
old = pd.read_parquet(OLD)
assert (r["strict_target"].values == old["strict_target"].values).all(), "mẫu lệch nhãn"
assert (r["y_true"].values == old["y_true_sal"].values).all(), "mẫu lệch lương"
(RUN / "sample1k").mkdir(exist_ok=True)
pd.DataFrame({"id": old["id"], "job_title": old["job_title"], "strict_target": r["strict_target"],
              "y_pred_cat": r["pred_cat"], "y_true_sal": r["y_true"], "y_pred_sal": r["y_pred"]}
             ).to_parquet(RUN / "sample1k/predictions.parquet")
print(RUN / "sample1k/predictions.parquet")
