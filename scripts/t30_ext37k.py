"""T30 — chấm ext37k cho run MTL RNN chẩn đoán (không chấm `test`).

Cùng đường vào và cùng phép tính như `score_t23_mtl_rnn.py` (Rule 4): cổng dev trước, rồi ext37k.
Ghi `artifacts/<run_id>/external_37k/metrics.json` và `predictions.parquet`. Cache token chỉ ghi vào `--tmp`.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src python scripts/t30_ext37k.py --tmp <dir> <run_id> ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t23_mtl_rnn import C, D, E, TOL, ext37k, predict, sal_metrics, tokens  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    df_dev, df_ext = D.load_split("dev"), ext37k()
    for rid in args.runs:
        rd = C.ARTIFACT_DIR / rid
        cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        old = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        labels = old["labels"]
        lab = np.array(labels)
        p, lg = predict(rd, cfg, tokens(tmp, "dev", df_dev, cfg), len(labels), dev)
        f1 = E.classification_metrics(df_dev["category"].to_numpy(), lab[p.argmax(1)], labels)["f1_macro"]
        mae = sal_metrics(df_dev["salary_mid"].to_numpy(float), lg)["mae_trieu"]
        ok = abs(f1 - old["metrics_cat"]["f1_macro"]) <= TOL and abs(mae - old["metrics_sal"]["mae_trieu"]) <= TOL
        print(f"{rid} DEV F1={f1:.4f} MAE={mae:.3f} -> {'KHOP' if ok else 'LECH'}", flush=True)
        if not ok:
            continue
        p, lg = predict(rd, cfg, tokens(tmp, "ext37k", df_ext, cfg), len(labels), dev)
        kc = df_ext["strict_target"].notna().to_numpy()
        y = df_ext["salary_mid"].to_numpy(float)
        rs = sal_metrics(y, lg)
        rs["spearman"] = float(spearmanr(y, np.expm1(lg)).statistic)
        ext = {"run_id": rid, "n": len(df_ext),
               "metrics_cat_strict": E.classification_metrics(df_ext.loc[kc, "strict_target"].to_numpy(),
                                                              lab[p.argmax(1)][kc], labels),
               "metrics_sal": rs}
        (rd / "external_37k").mkdir(exist_ok=True)
        (rd / "external_37k" / "metrics.json").write_text(json.dumps(ext, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
        pd.DataFrame({"y_true": y, "y_pred": np.expm1(lg), "strict_target": df_ext["strict_target"],
                      "pred_cat": lab[p.argmax(1)]}).to_parquet(rd / "external_37k" / "predictions.parquet")
        e = np.expm1(lg) - y
        print(f"{rid} EXT F1={ext['metrics_cat_strict']['f1_macro']:.4f} MAE={rs['mae_trieu']:.3f} "
              f"R2log={rs['r2_log']:.3f} rho={rs['spearman']:.3f} lech_TB={e.mean():+.3f} "
              f"du_doan/that={np.exp(np.median(lg - np.log1p(y))):.3f}", flush=True)


if __name__ == "__main__":
    main()
