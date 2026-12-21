"""Inconsistency Rate (Liu & Setiono [24]) on `train` of split v3, five input configurations.

A standalone copy of the measurement. It only reads `data/processed/splits-sal17-11c/train.csv`
and the CafeBERT SentencePiece model, and writes only under this folder.

Rows are grouped by exact equality of the configuration's fields (no fuzzy match, no
similarity, no clustering, no de-duplication first; empty fields are the empty string, so
nothing is dropped by groupby). For each group g: IC_g = N_g - max_c n_{g,c};
IR = sum_g IC_g / N; empirical accuracy ceiling = 1 - IR = sum_g max_c n_{g,c} / N.

Two text families, because the old number and the chosen model read different columns:

- `A` — segmented, unmasked (`job_title_seg`, ...), the text `scripts/t24_ceiling.py` grouped
  on: Exp3 must give 0.8079. Exp4 adds the eight extra fields (`*_masked`, their only copy).
- `M` — what the chosen model `dl-mtl-cafebert-rnn-sal17chunk-h256-s42` reads: the `masked`
  family, not segmented (CafeBERT `segmented=False` in `dl/encode.py`). Exp3 is
  `requirements_masked` with the appended extras cut off again (checked exact); Exp4 is the
  model's input string `dl/text.build_text(task="salary", segmented=False)`; Exp5 is that
  string after SentencePiece tokenization. Chunking at 512 keeps every token, so Exp5 loses
  nothing to truncation.

    PYTHONPATH=src .venv-dl/bin/python experiments/label_inconsistency/analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

TRAIN = ROOT / "data/processed/splits-sal17-11c/train.csv"
SPM = Path.home() / (".cache/huggingface/hub/models--uitnlp--CafeBERT/snapshots/"
                     "af76fcf2a04096b2b54b348a3e4eb48253c93c5d/sentencepiece.bpe.model")
EXTRA = ["location_raw_masked", "qualifications_text_masked", "technical_skills_text_masked",
         "languages_text_masked", "experience_raw_masked", "working_hours_masked",
         "contract_type_masked", "benefits_masked"]
SEP = "\x1f"  # absent from the text, so two field tuples never collide


def ir_stats(key: pd.Series, y: pd.Series) -> Dict[str, object]:
    """All statistics of one configuration. `key` is one hashable per row."""
    if key.isna().any() or y.isna().any():
        raise ValueError("NaN key or label: groupby would drop the row")
    counts = pd.crosstab(key, y)
    size = counts.sum(axis=1)
    top = counts.max(axis=1)
    ic = size - top
    n = int(size.sum())
    multi = size >= 2
    conflict = (counts > 0).sum(axis=1) > 1
    n_multi = int(size[multi].sum())
    return {
        "n_rows": n,
        "groups": int(len(size)),
        "singleton_groups": int((~multi).sum()),
        "multi_groups": int(multi.sum()),
        "rows_in_multi_groups": n_multi,
        "duplicate_coverage": n_multi / n,
        "conflict_groups": int(conflict.sum()),
        "rows_in_conflict_groups": int(size[conflict].sum()),
        "min_inconsistent_rows": int(ic.sum()),
        "ir": float(ic.sum() / n),
        "accuracy_ceiling": float(top.sum() / n),
        "conditional_ir": float(ic[multi].sum() / n_multi) if n_multi else None,
        "mean_group_size": n / len(size),
        "max_group_size": int(size.max()),
    }


def tuple_key(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    parts = [df[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip() for c in cols]
    key = parts[0]
    for p in parts[1:]:
        key = key.str.cat(p, sep=SEP)
    return key


def requirements_core(df: pd.DataFrame) -> pd.Series:
    """`requirements_masked` without the extras `build_sal17_11c_split` appended to it."""
    from build_sal17_11c_split import extra_text
    add = extra_text(df)
    full = df["requirements_masked"]
    tail = " . " + add
    ok = (add == "") | pd.Series([f.endswith(t) for f, t in zip(full, tail)], index=df.index)
    if not ok.all():
        raise ValueError(f"{(~ok).sum()} rows: appended extras not found at the end")
    return pd.Series([f[: len(f) - len(t)] if a else f for f, t, a in zip(full, tail, add)],
                     index=df.index)


def configurations(df: pd.DataFrame) -> Dict[str, Dict[str, pd.Series]]:
    from vietjobs.dl.text import build_text
    a3 = ["job_title_seg", "description_seg", "requirements_seg"]
    fam_a = {
        "Exp1": tuple_key(df, a3[:1]),
        "Exp2": tuple_key(df, a3[:2]),
        "Exp3": tuple_key(df, a3),
        "Exp4": tuple_key(df, a3 + EXTRA),
    }
    m = df.assign(requirements_core=requirements_core(df))
    m3 = ["job_title_masked", "description_masked", "requirements_core"]
    model_text = pd.Series(build_text(df, task="salary", segmented=False), index=df.index)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(SPM))
    ids = [" ".join(map(str, x)) for x in sp.encode(model_text.tolist())]
    fam_m = {
        "Exp1": tuple_key(m, m3[:1]),
        "Exp2": tuple_key(m, m3[:2]),
        "Exp3": tuple_key(m, m3),
        "Exp4": tuple_key(m, m3 + EXTRA),
        "Exp4_string": model_text,
        "Exp5": pd.Series(ids, index=df.index),
    }
    return {"A_seg_unmasked": fam_a, "M_model_input": fam_m}


def run() -> pd.DataFrame:
    df = pd.read_csv(TRAIN, dtype=str, keep_default_na=False)
    y = df["category"]
    rows = []
    for fam, confs in configurations(df).items():
        for exp, key in confs.items():
            rows.append({"family": fam, "experiment": exp, **ir_stats(key, y)})
    return pd.DataFrame(rows)


def step_deltas(res: pd.DataFrame) -> pd.DataFrame:
    """Change of each statistic when one field group is added (Exp1 -> Exp2 -> ...)."""
    cols = ["groups", "singleton_groups", "duplicate_coverage", "conflict_groups",
            "ir", "accuracy_ceiling", "conditional_ir"]
    out = []
    for fam in res.family.unique():
        f = res[(res.family == fam) & (res.experiment != "Exp4_string")].reset_index(drop=True)
        for i in range(1, len(f)):
            d = {"family": fam, "step": f"{f.experiment[i-1]}->{f.experiment[i]}"}
            d.update({f"d_{c}": f[c][i] - f[c][i - 1] for c in cols})
            out.append(d)
    return pd.DataFrame(out)


def size_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Groups and rows per group size, for every configuration."""
    out = []
    for fam, confs in configurations(df).items():
        for exp, key in confs.items():
            vc = key.value_counts().value_counts().sort_index()
            out += [{"family": fam, "experiment": exp, "group_size": int(k),
                     "groups": int(v), "rows": int(k * v)} for k, v in vc.items()]
    return pd.DataFrame(out)


def checks(res: pd.DataFrame) -> Dict[str, bool]:
    out = {
        "same_n_everywhere": bool(res.n_rows.nunique() == 1),
        "ir_plus_ceiling_is_1": bool(((res.ir + res.accuracy_ceiling) - 1).abs().max() < 1e-12),
        "A_exp3_reproduces_0.8079": bool(round(res.query(
            "family=='A_seg_unmasked' and experiment=='Exp3'").accuracy_ceiling.iat[0], 4) == 0.8079),
    }
    for fam in res.family.unique():
        nested = res[(res.family == fam) & res.experiment.isin(["Exp1", "Exp2", "Exp3", "Exp4"])]
        out[f"{fam}_ir_non_increasing_exp1_4"] = bool(nested.ir.is_monotonic_decreasing)
        out[f"{fam}_groups_non_decreasing_exp1_4"] = bool(nested.groups.is_monotonic_increasing)
    return out


def figures(res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam = res[res.family == "M_model_input"].set_index("experiment").loc[["Exp1", "Exp2", "Exp3", "Exp4"]]
    labels = ["Tiêu đề", "+ Mô tả", "+ Yêu cầu", "11 trường"]
    specs = (("hinh-ir-theo-cau-hinh", "ir", "Tỷ lệ bất nhất IR (%)"),
             ("hinh-do-phu-nhom-lap", "duplicate_coverage", "Tỷ lệ mẫu thuộc nhóm lặp (%)"))
    for name, col, ylab in specs:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        vals = fam[col] * 100
        bars = ax.bar(labels, vals, color="#4C72B0")
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in vals])
        ax.set_ylabel(ylab)
        ax.set_xlabel("Cấu hình trường đầu vào (lồng nhau)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(HERE / "figures" / f"{name}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    res = run()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    res.to_csv(HERE / "results/ir_results.csv", index=False)
    step_deltas(res).to_csv(HERE / "results/ir_step_deltas.csv", index=False)
    size_distribution(pd.read_csv(TRAIN, dtype=str, keep_default_na=False)).to_csv(
        HERE / "results/group_size_distribution.csv", index=False)
    chk = checks(res)
    (HERE / "results/checks.json").write_text(json.dumps(chk, indent=2))
    figures(res)
    pd.set_option("display.width", 250)
    print(res.to_string())
    print(json.dumps(chk, indent=2))


if __name__ == "__main__":
    main()
