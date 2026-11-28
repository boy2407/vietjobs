"""T23.11 — chấm `test` và ext37k cho 5 run MTL RNN chia đoạn `dl-mtl-{enc}-rnn-sal17chunk-s42`.

Đường vào giống hệt lúc train (Rule 4): `T.build_text` → `encode_tokens_chunked` (mọi đoạn của
một tin nối thành một dãy) → `RaggedTokens.pad` → chuẩn hoá bằng `scaler.npz` → `MultiTaskRnn`.
Cổng: nhúng lại `dev` theo đúng đường này, so với `metrics.json`; lệch quá 1e-3 thì DỪNG, không
chấm `test` cho run đó. Cache test/ext37k chỉ ghi vào `--tmp`, không vào `artifacts/embeddings/`.

    set VIETJOBS_SPLITS=splits-sal17-11c
    PYTHONPATH=src .venv-dl/bin/python scripts/score_t23_mtl_rnn.py --tmp <dir> [--confirm-test]

Không có `--confirm-test`: chỉ chạy cổng `dev`. Có: chấm thêm `test` và ext37k, ghi
`artifacts/<run_id>/metrics_test.json` và `artifacts/<run_id>/external_37k/metrics.json`.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vietjobs import config as C, dataset as D, evaluate as E, external as X, vitext as V  # noqa: E402
from vietjobs.dl import encode as ENC, text as T  # noqa: E402
from vietjobs.dl.heads import MultiTaskRnn  # noqa: E402

ENCODERS = ["phobert", "cafebert", "xlmr", "visobert", "bamibert"]
TOL = 1e-3


def tokens(tmp: Path, name: str, df: pd.DataFrame, cfg: dict) -> ENC.RaggedTokens:
    enc, L = cfg["encoder"], cfg["max_len"]
    flat, off = tmp / f"{enc}-{name}-tok.npy", tmp / f"{enc}-{name}-off.npy"
    if not (flat.exists() and off.exists()):
        texts = T.build_text(df, task=C.TASK_SALARY, segmented=ENC.ENCODERS[enc]["segmented"])
        print(f"[{name}] {enc} · {len(texts):,} tin · len{L} · chunked", flush=True)
        ENC.encode_tokens_chunked(texts, flat, off, max_len=L, batch=32, device="cuda",
                                  encoder=enc, layers=4 if cfg.get("last4") else 1)
    return ENC.RaggedTokens(np.load(flat, mmap_mode="r"), np.load(off))


def predict(rd: Path, cfg: dict, Xr: ENC.RaggedTokens, n_cls: int, dev: torch.device):
    sc = np.load(rd / "scaler.npz")
    mu, sd = sc["mean"], sc["std"]

    def load(ck):
        m = MultiTaskRnn(ENC.hidden_of(cfg["encoder"]), cfg["hidden"], n_cls, cfg["dropout"],
                         spatial_dropout=cfg.get("spatial_dropout", 0.0),
                         conv_channels=cfg["conv_channels"], branches=cfg.get("branches", "both"))
        m.load_state_dict(torch.load(rd / ck, map_location=dev))
        return m.to(dev).eval()

    mc, ms = load("best.pt"), load("best_sal.pt")
    proba, lg = [], []
    with torch.no_grad():
        for i in range(0, len(Xr), 64):
            xb, mb = Xr.pad(np.arange(i, min(i + 64, len(Xr))))
            x = torch.from_numpy((xb.astype(np.float32) - mu) / sd).to(dev)
            m = torch.from_numpy(mb).to(dev)
            proba.append(mc(x, m)[0].cpu().numpy())
            lg.append(ms(x, m)[1].squeeze(-1).cpu().numpy())
    return np.concatenate(proba), np.concatenate(lg)


def sal_metrics(y: np.ndarray, lg: np.ndarray) -> dict:
    r = E.regression_metrics(np.log1p(y), lg)
    p = np.expm1(lg)
    r["rmse_trieu"] = float(np.sqrt(np.mean((p - y) ** 2)))
    r["within_20pct"] = float(np.mean(np.abs(p - y) <= 0.20 * y))
    return r


def ext37k() -> pd.DataFrame:
    full = pd.read_csv(X.EXTERNAL_DIR / "ext37k-sal.csv", keep_default_na=False, na_values=[""])
    for col in ("labels", "label_ids"):
        full[col] = full[col].map(ast.literal_eval)
    overlap, _ = X.overlap_mask(full, X.OurIndex())
    df, _ = X.apply_crosswalk(full[~np.asarray(overlap)].reset_index(drop=True), X.load_crosswalk())
    for col in ("job_title_masked", "description_masked", "requirements_masked"):
        if f"{col}_seg" not in df.columns:
            df[f"{col}_seg"] = V.segment_many(df[col])
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--confirm-test", action="store_true")
    args = ap.parse_args()
    if os.environ.get("VIETJOBS_SPLITS") != "splits-sal17-11c":
        raise SystemExit("cần VIETJOBS_SPLITS=splits-sal17-11c")
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    labels = sorted(set(D.load_split("train")["category"].dropna()))
    lab = np.array(labels)
    df_dev = D.load_split("dev")
    df_test = D.load_split("test") if args.confirm_test else None
    df_ext = ext37k() if args.confirm_test else None

    for enc in ENCODERS:
        rid = f"dl-mtl-{enc}-rnn-sal17chunk-s42"
        rd = C.ARTIFACT_DIR / rid
        cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        old = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))

        p, lg = predict(rd, cfg, tokens(tmp, "dev", df_dev, cfg), len(labels), dev)
        k = ((df_dev["salary_disclosed"] == 1) & df_dev["salary_mid"].notna()).to_numpy()
        f1 = E.classification_metrics(df_dev["category"].to_numpy(), lab[p.argmax(1)], labels)["f1_macro"]
        mae = sal_metrics(df_dev.loc[k, "salary_mid"].to_numpy(float), lg[k])["mae_trieu"]
        f1_0, mae_0 = old["metrics_cat"]["f1_macro"], old["metrics_sal"]["mae_trieu"]
        ok = abs(f1 - f1_0) <= TOL and abs(mae - mae_0) <= TOL
        print(f"{rid} DEV F1={f1:.4f} MAE={mae:.3f} | train F1={f1_0:.4f} MAE={mae_0:.3f} "
              f"-> {'KHOP' if ok else 'LECH'}", flush=True)
        if not ok or not args.confirm_test:
            continue

        p, lg = predict(rd, cfg, tokens(tmp, "test", df_test, cfg), len(labels), dev)
        k = ((df_test["salary_disclosed"] == 1) & df_test["salary_mid"].notna()).to_numpy()
        res = {"run_id": rid, "eval": "test", "n_test": len(df_test),
               "metrics_cat": E.classification_metrics(df_test["category"].to_numpy(), lab[p.argmax(1)], labels),
               "metrics_sal": sal_metrics(df_test.loc[k, "salary_mid"].to_numpy(float), lg[k])}
        (rd / "metrics_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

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
        print(f"{rid} TEST F1={res['metrics_cat']['f1_macro']:.4f} MAE={res['metrics_sal']['mae_trieu']:.3f} | "
              f"EXT F1={ext['metrics_cat_strict']['f1_macro']:.4f} MAE={rs['mae_trieu']:.3f} "
              f"rho={rs['spearman']:.3f}", flush=True)


if __name__ == "__main__":
    main()
