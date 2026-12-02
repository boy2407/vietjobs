"""T30 — phép thử: mô hình MTL RNN đoán lương trên `dev` v3 khi bỏ 8 trường phụ (chỉ 3 cột, như ext37k).

Cùng 2.422 tin, cùng nhãn, cùng `best.pt`. Chỉ đổi văn bản vào: `requirements_masked` (và bản `_seg`)
lấy từ `splits-sal17/dev.csv`, bản trước khi `build_sal17_11c_split.py` nối 8 trường. Không đọc `test`,
không ghi vào `data/`. Cache token chỉ ghi vào `--tmp`.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src python scripts/t30_dev_3cot.py --tmp <dir> <run_id> ...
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
from score_t23_mtl_rnn import C, D, E, predict, sal_metrics, tokens  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    full = D.load_split("dev")
    base = pd.read_csv(C.PROCESSED_DIR / "splits-sal17" / "dev.csv",
                       usecols=["job_title_masked", "salary_mid", "requirements_masked", "requirements_masked_seg"])
    assert len(base) == len(full) and (base["salary_mid"].to_numpy() == full["salary_mid"].to_numpy()).all()
    short = full.copy()
    short["requirements_masked"] = base["requirements_masked"].to_numpy()
    short["requirements_masked_seg"] = base["requirements_masked_seg"].to_numpy()
    y = full["salary_mid"].to_numpy(float)
    for rid in args.runs:
        rd = C.ARTIFACT_DIR / rid
        cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        labels = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))["labels"]
        for name, df in (("dev", full), ("dev3cot", short)):
            p, lg = predict(rd, cfg, tokens(tmp, name, df, cfg), len(labels), torch.device("cuda"))
            s = sal_metrics(y, lg)
            f1 = E.classification_metrics(full["category"].to_numpy(), np.array(labels)[p.argmax(1)], labels)["f1_macro"]
            ratio = float(np.exp(np.median(lg - np.log1p(y))))
            print(f"{rid} {name:8s} F1={f1:.4f} MAE={s['mae_trieu']:.3f} R2log={s['r2_log']:.3f} "
                  f"lech_TB={np.mean(np.expm1(lg) - y):+.3f} du_doan/that={ratio:.3f}", flush=True)


if __name__ == "__main__":
    main()
