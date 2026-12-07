"""Thống kê mô tả nhãn lương (salary_mid, triệu đồng/tháng) trên bộ dữ liệu đã làm sạch.

Gộp train + dev + test của splits-sal17-11c (30.279 tin) như AGENTS.md Rule 8. Chỉ đọc.
    python scripts/thong_ke_luong.py data/processed/splits-sal17-11c > artifacts/eda/thong-ke-luong.json
"""
import json, sys
import pandas as pd
d = sys.argv[1]
s = pd.concat([pd.read_csv(f"{d}/{x}.csv", usecols=["salary_mid"])["salary_mid"] for x in ("train", "dev", "test")])
q = s.quantile([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
print(json.dumps({"n": int(len(s)), "mean": float(s.mean()), "std": float(s.std()),
                  "min": float(s.min()), "max": float(s.max()),
                  "quantiles": {f"p{int(round(k*100))}": float(v) for k, v in q.items()}}, indent=1))
