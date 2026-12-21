"""Inconsistency Rate (Liu & Setiono) trên `train` v3, bốn cấu hình trường lồng nhau.

Rows of `train` are grouped by exact equality of the chosen fields (no fuzzy match,
no de-duplication first). For each group, inconsistency = N_g - max_c n_{g,c};
IR = sum / N, and the empirical accuracy ceiling = 1 - IR.

Two column families, both read-only:
- A (`category`, segmented) — the text `scripts/t24_ceiling.py` grouped on, so
  Exp 3 must reproduce acc 0.8079. Exp 4 adds the eight extra fields; their only
  copy is the `*_masked` column (whitespace-normalised, not segmented).
- B (`masked`, segmented) — the exact string the chosen model reads
  (`dl/text.build_text` on `splits-sal17-11c`, the eight extras already appended
  to `requirements_masked_seg`), so Exp 3 is not separable there.

Writes `artifacts/eda/ir-train.{json,csv}` and two figures in `docs/figures/`.

    PYTHONPATH=src .venv/bin/python scripts/ir_train.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vietjobs.dl.text import build_text

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/splits-sal17-11c/train.csv"
OUT = ROOT / "artifacts/eda/ir-train"
FIG = ROOT / "docs/figures"
EXTRA = ("location_raw_masked", "qualifications_text_masked", "technical_skills_text_masked",
         "languages_text_masked", "experience_raw_masked", "working_hours_masked",
         "contract_type_masked", "benefits_masked")  # order of build_sal17_11c_split.FIELDS
A = {
    "Exp1": ["job_title_seg"],
    "Exp2": ["job_title_seg", "description_seg"],
    "Exp3": ["job_title_seg", "description_seg", "requirements_seg"],
    "Exp4": ["job_title_seg", "description_seg", "requirements_seg", *EXTRA],
}
B = {
    "Exp1": ["job_title_masked_seg"],
    "Exp2": ["job_title_masked_seg", "description_masked_seg"],
}


def norm(s: pd.Series) -> pd.Series:
    # The same whitespace rule build_text applies to the joined string.
    return s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def ir_stats(key: pd.Series, y: pd.Series) -> dict:
    counts = pd.crosstab(key, y)
    size = counts.sum(axis=1)
    incons = size - counts.max(axis=1)
    n = int(size.sum())
    multi = size >= 2
    ir = float(incons.sum() / n)
    return {
        "n_rows": n,
        "groups": int(len(size)),
        "singleton_groups": int((~multi).sum()),
        "multi_groups": int(multi.sum()),
        "rows_in_multi_groups": int(size[multi].sum()),
        "share_rows_in_multi_groups": float(size[multi].sum() / n),
        "groups_with_gt1_label": int(((counts > 0).sum(axis=1) > 1).sum()),
        "min_inconsistent_rows": int(incons.sum()),
        "ir": ir,
        "accuracy_ceiling": 1 - ir,
    }


def tuple_key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    # Join with a separator absent from the text, so two field tuples never collide.
    parts = [norm(df[c]) for c in cols]
    key = parts[0]
    for p in parts[1:]:
        key = key.str.cat(p, sep="\x1f")
    return key


def main() -> None:
    df = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    y = df["category"]
    rows = []
    for exp, cols in A.items():
        rows.append({"family": "A_category", "experiment": exp, "fields": "+".join(cols),
                     **ir_stats(tuple_key(df, cols), y)})
    for exp, cols in B.items():
        rows.append({"family": "B_model_input", "experiment": exp, "fields": "+".join(cols),
                     **ir_stats(tuple_key(df, cols), y)})
    key4 = pd.Series(build_text(df, task="salary", segmented=True), index=df.index)
    rows.append({"family": "B_model_input", "experiment": "Exp4", "fields": "build_text(masked, seg) = 11 fields",
                 **ir_stats(key4, y)})
    # Cross-check: t24_ceiling grouped on the " . "-joined string, not the field tuple.
    key3_joined = pd.Series(build_text(df, task="category", segmented=True), index=df.index)
    check = ir_stats(key3_joined, y)

    res = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT.with_suffix(".csv"), index=False)
    a = res[res.family == "A_category"].reset_index(drop=True)
    out = {
        "split": "splits-sal17-11c/train",
        "rows": rows,
        "exp3_joined_string_as_t24": check,
        "checks": {
            "same_n_all": bool(res.n_rows.nunique() == 1),
            "ir_non_increasing_A": bool(a.ir.is_monotonic_decreasing),
            "ceiling_plus_ir_is_1": bool(((res.ir + res.accuracy_ceiling) - 1).abs().max() < 1e-12),
            "exp3_matches_0.8079": bool(round(a.loc[2, "accuracy_ceiling"], 4) == 0.8079),
        },
    }
    OUT.with_suffix(".json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(res.drop(columns="fields").to_string())
    print(json.dumps({"joined": check, **out["checks"]}, indent=2))

    labels = ["1 trường\n(tiêu đề)", "2 trường\n(+mô tả)", "3 trường\n(+yêu cầu)", "11 trường"]
    for name, col, ylab in (("ir-01-ti-le-bat-nhat", "ir", "Tỷ lệ bất nhất (IR)"),
                            ("ir-02-ty-le-mau-nhom-lon", "share_rows_in_multi_groups",
                             "Tỷ lệ mẫu thuộc nhóm ≥ 2 mẫu")):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        bars = ax.bar(labels, a[col], color="#4C72B0")
        ax.bar_label(bars, labels=[f"{v:.4f}".replace(".", ",") for v in a[col]])
        ax.set_ylabel(ylab)
        ax.set_title(f"{ylab} theo cấu hình trường — train v3 (n = {a.n_rows[0]:,})".replace(",", "."))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
