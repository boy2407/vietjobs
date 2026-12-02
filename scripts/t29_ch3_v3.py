"""T29 — numbers for thesis Ch.3 §3.1–3.2 measured on the clean split v3 (`splits-sal17-11c`).

Read-only: reads the three CSVs, writes `artifacts/eda/ch3-v3.json`. Nothing selects a model here;
`test` is read as part of the corpus (Rule 8, 2026-11-30), never transformed.

    .venv/bin/python scripts/t29_ch3_v3.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/processed/splits-sal17-11c"
OUT = ROOT / "artifacts/eda/ch3-v3.json"
EXTRA = ["location_raw", "qualifications_text", "technical_skills_text", "languages_text",
         "experience_raw", "working_hours", "contract_type", "benefits"]


def psi(a: pd.Series, b: pd.Series) -> float:
    a, b = a / a.sum(), b / b.sum()
    return float(((a - b) * np.log(a / b)).sum())


def main() -> None:
    d = {s: pd.read_csv(SPLITS / f"{s}.csv", dtype=str, keep_default_na=False)
         for s in ("train", "dev", "test")}
    allv = pd.concat(d.values(), ignore_index=True)
    counts = pd.DataFrame({s: df["category"].value_counts() for s, df in d.items()}).fillna(0)
    chi2, p, _, _ = chi2_contingency(counts.values)
    sal = pd.to_numeric(allv["salary_mid"], errors="coerce").dropna()
    q1, q3 = sal.quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    out = {
        "rows": {s: len(df) for s, df in d.items()},
        "groups": {s: int(df["group_id"].nunique()) for s, df in d.items()},
        "rows_per_group": {s: round(len(df) / df["group_id"].nunique(), 2) for s, df in d.items()},
        "rows_in_multi_row_groups": {s: int(df.groupby("group_id")["group_id"].transform("size").gt(1).sum())
                                     for s, df in d.items()},
        "class_counts": counts.astype(int).to_dict(),
        "class_share_pct": (counts / counts.sum() * 100).round(2).to_dict(),
        "chi2": round(float(chi2), 2), "chi2_p": float(p),
        "psi_train_dev": round(psi(counts["train"], counts["dev"]), 4),
        "psi_train_test": round(psi(counts["train"], counts["test"]), 4),
        "salary_median": {s: float(pd.to_numeric(df["salary_mid"], errors="coerce").median()) for s, df in d.items()},
        "salary_all": {"n": int(len(sal)), "q1": float(q1), "q3": float(q3), "iqr_fence": float(fence),
                       "above_fence": int((sal > fence).sum()), "above_200": int((sal > 200).sum()),
                       "below_2": int((sal < 2).sum())},
        "extra_field_filled_pct": {c: round(float((allv[c].str.strip() != "").mean() * 100), 2)
                                   for c in EXTRA if c in allv},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("class_counts", "class_share_pct")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
