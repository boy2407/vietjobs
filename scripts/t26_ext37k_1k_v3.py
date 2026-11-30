"""T26 (Tuần 9 - V3): rút 1.000 tin ext37k có cả nhãn nghề lẫn lương, chấm run MTL RNN chia đoạn
CafeBERT trên split v3. Đường vào giống `score_t23_mtl_rnn.py` (Rule 4), chạy trên CPU.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src .venv-dl/bin/python scripts/t26_ext37k_1k_v3.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vietjobs import config as C, dataset as D  # noqa: E402
from vietjobs.dl import encode as ENC, text as T  # noqa: E402
from score_t23_mtl_rnn import ext37k, predict  # noqa: E402

RUN = "dl-mtl-cafebert-rnn-sal17chunk-s42"
N = 1000
OUT = C.ARTIFACT_DIR / RUN / "external_37k" / "sample1k"


def main() -> None:
    if os.environ.get("VIETJOBS_SPLITS") != "splits-sal17-11c":
        raise SystemExit("cần VIETJOBS_SPLITS=splits-sal17-11c")
    rd = C.ARTIFACT_DIR / RUN
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    labels = sorted(set(D.load_split("train")["category"].dropna()))
    df = ext37k()
    df = df[df["strict_target"].notna() & df["salary_mid"].notna()]
    print(f"ext37k có nhãn + lương: {len(df):,} tin", flush=True)
    df = df.sample(n=N, random_state=C.SPLIT_SEED).reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    flat, off = OUT / "tok.npy", OUT / "off.npy"
    if not (flat.exists() and off.exists()):
        texts = T.build_text(df, task=C.TASK_SALARY, segmented=ENC.ENCODERS[cfg["encoder"]]["segmented"])
        ENC.encode_tokens_chunked(texts, flat, off, max_len=cfg["max_len"], batch=8, device="cpu",
                                  encoder=cfg["encoder"], layers=4 if cfg.get("last4") else 1)
    Xr = ENC.RaggedTokens(np.load(flat, mmap_mode="r"), np.load(off))
    proba, lg = predict(rd, cfg, Xr, len(labels), torch.device("cpu"))
    pd.DataFrame({"id": df["id"], "job_title": df["job_title"], "strict_target": df["strict_target"],
                  "y_pred_cat": np.array(labels)[proba.argmax(1)],
                  "y_true_sal": df["salary_mid"].astype(float),
                  "y_pred_sal": np.expm1(lg)}).to_parquet(OUT / "predictions.parquet")
    print(f"ghi {OUT / 'predictions.parquet'}", flush=True)


if __name__ == "__main__":
    main()
