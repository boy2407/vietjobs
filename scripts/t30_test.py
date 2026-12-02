"""T30 — chấm `test` một lần cho run MTL RNN chẩn đoán h256 (tác giả yêu cầu 2026-12-02).

Run được chọn sau khi đã xem ext37k, nên số này là test-informed và không dùng để chọn lại.
Cổng dev trước (lệch > TOL thì dừng). Chỉ đọc `test`, không ghi vào `data/`.
Ghi `artifacts/<run_id>/metrics_test.json`, cùng phép tính như `score_t23_mtl_rnn.py`.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src python scripts/t30_test.py --tmp <dir> --confirm-test <run_id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t23_mtl_rnn import C, D, E, TOL, predict, sal_metrics, tokens  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--confirm-test", action="store_true", required=True)
    ap.add_argument("run")
    args = ap.parse_args()
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    rd = C.ARTIFACT_DIR / args.run
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    old = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    labels = old["labels"]
    lab = np.array(labels)

    df_dev = D.load_split("dev")
    p, lg = predict(rd, cfg, tokens(tmp, "dev", df_dev, cfg), len(labels), dev)
    f1 = E.classification_metrics(df_dev["category"].to_numpy(), lab[p.argmax(1)], labels)["f1_macro"]
    mae = sal_metrics(df_dev["salary_mid"].to_numpy(float), lg)["mae_trieu"]
    ok = abs(f1 - old["metrics_cat"]["f1_macro"]) <= TOL and abs(mae - old["metrics_sal"]["mae_trieu"]) <= TOL
    print(f"{args.run} DEV F1={f1:.4f} MAE={mae:.3f} -> {'KHOP' if ok else 'LECH'}", flush=True)
    if not ok:
        raise SystemExit("cổng dev lệch, không chấm test")

    df = D.load_split("test")
    p, lg = predict(rd, cfg, tokens(tmp, "test", df, cfg), len(labels), dev)
    k = ((df["salary_disclosed"] == 1) & df["salary_mid"].notna()).to_numpy()
    res = {"run_id": args.run, "eval": "test", "n_test": len(df),
           "metrics_cat": E.classification_metrics(df["category"].to_numpy(), lab[p.argmax(1)], labels),
           "metrics_sal": sal_metrics(df.loc[k, "salary_mid"].to_numpy(float), lg[k])}
    (rd / "metrics_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{args.run} TEST F1={res['metrics_cat']['f1_macro']:.4f} MAE={res['metrics_sal']['mae_trieu']:.3f} "
          f"R2log={res['metrics_sal']['r2_log']:.3f} n={len(df)}", flush=True)


if __name__ == "__main__":
    main()
