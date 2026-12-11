"""T29 — chấm các run đa nhiệm CafeBERT đã train trên ``train`` (và lại trên ``dev`` để đối chiếu).

Cần cho mục 4.8.3: khoảng cách tham chiếu–train (độ lệch) và train–dev (phương sai) đòi điểm
trên chính tập train, mà ``train_mtl.py`` chỉ chấm ``dev``/``test``. Mô hình chốt (thân RNN) và
5 lần chạy thân Dense cùng bộ mã hóa cho phép so khoảng cách train–dev theo độ phức tạp kiến trúc.

Không train, không chọn mô hình, không đọc ``test`` (Rule 5). Dữ liệu đi đúng đường của
``train_mtl.py`` (Rule 4): ``load_mtl`` → cache cùng loại lúc train → chuẩn hóa bằng
``scaler.npz`` của run → ``best.pt`` cho đầu ngành, ``best_sal.pt`` cho đầu lương. Mỗi run chạy
trên đúng thiết bị nó được train (``config.json``: Dense trên ``cpu``, RNN trên ``cuda``, Rule 13).
Điểm ``dev`` tính lại phải khớp ``metrics.json``; lệch thì run đó không được chấm train.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src python scripts/score_train_mtl.py

Ghi ``artifacts/<run_id>/metrics_train.json`` cho mỗi run qua cổng.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vietjobs import config as C  # noqa: E402
from vietjobs import evaluate as E  # noqa: E402
from vietjobs.dl import encode as ENC  # noqa: E402
from vietjobs.dl.heads import MultiTaskHead, MultiTaskRnn  # noqa: E402
from vietjobs.dl.train_mtl import load_mtl  # noqa: E402

RUNS = ["dl-mtl-cafebert-rnn-sal17chunk-h256-s42"] + [
    f"dl-mtl-cafebert-dense-sal17chunk-s{s}" for s in range(42, 47)]
TOL = 1e-4  # dev tính lại so với metrics.json


def build(cfg: dict, n_classes: int, in_dim: int):
    if cfg["head"] == "rnn":
        return MultiTaskRnn(in_dim, cfg["hidden"], n_classes, cfg["dropout"],
                            spatial_dropout=cfg["spatial_dropout"], conv_channels=cfg["conv_channels"],
                            branches=cfg["branches"])
    return MultiTaskHead(in_dim, cfg["hidden"], n_classes, cfg["dropout"], pre_hidden=cfg["pre_hidden"])


def score(m_cat, m_sal, X, mask, y_cat, y_sal, keep_sal, labels, mu, sigma, device, batch):
    """Cùng phép chuẩn hóa và cùng cách lấy batch như vòng đánh giá của train_mtl."""
    probas, sals = [], []
    with torch.no_grad():
        for i in range(0, len(y_cat), batch):
            order = np.arange(i, min(i + batch, len(y_cat)))
            if hasattr(X, "pad") or mask is not None:  # thân RNN: cache token
                xb, mb = X.pad(order) if mask is None else (X[order], mask[order])
                mb = torch.from_numpy(mb.astype(np.uint8)).to(device)
            else:  # thân Dense: vectơ đã gộp
                xb, mb = X[order], None
            xb = torch.from_numpy((np.asarray(xb, dtype=np.float32) - mu) / sigma).to(device)
            probas.append(torch.softmax(m_cat(xb, mb)[0], dim=1).cpu().numpy())
            sals.append(m_sal(xb, mb)[1].squeeze(1).cpu().numpy())
    pred_cat = np.array(labels)[np.concatenate(probas).argmax(1)]
    pred_log = np.concatenate(sals)
    return (E.classification_metrics(y_cat, pred_cat, labels),
            E.regression_metrics(y_sal[keep_sal], pred_log[keep_sal]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    cache = {}
    failed = []
    for run_id in args.runs:
        run_dir = C.ARTIFACT_DIR / run_id
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        ref = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        labels = ref["labels"]
        sc = np.load(run_dir / "scaler.npz")
        device = ENC.pick_device(cfg["device"])

        def head(ckpt):
            m = build(cfg, len(labels), ENC.hidden_of(cfg["encoder"]))
            m.load_state_dict(torch.load(run_dir / ckpt, map_location="cpu"))
            return m.eval().to(device)

        m_cat, m_sal = head("best.pt"), head("best_sal.pt")
        out = {"run_id": run_id, "head": cfg["head"], "device": str(device),
               "best_epoch": ref["best_epoch"], "best_epoch_sal": ref["best_epoch_sal"]}
        for split in ("dev", "train"):  # dev trước: lệch với metrics.json thì không chấm train
            key = (cfg["head"], split)
            if key not in cache:
                cache[key] = load_mtl(split, cfg["max_len"], cfg["encoder"], cfg["head"],
                                      last4=cfg["last4"], chunked=cfg["chunked"])
            X, mask, y_cat, y_sal, df, keep = cache[key]
            mc, ms = score(m_cat, m_sal, X, mask, y_cat, y_sal, keep, labels,
                           sc["mean"], sc["std"], device, args.batch)
            out[split] = {"n": len(df), "n_sal": int(keep.sum()), "metrics_cat": mc, "metrics_sal": ms}
            print(f"[{run_id}] {split}: macroF1={mc['f1_macro']:.4f} MAE={ms['mae_trieu']:.3f}", flush=True)
            if split == "dev":
                d_f1 = abs(mc["f1_macro"] - ref["metrics_cat"]["f1_macro"])
                d_mae = abs(ms["mae_trieu"] - ref["metrics_sal"]["mae_trieu"])
                if d_f1 > TOL or d_mae > TOL:
                    print(f"  dev lệch metrics.json (ΔF1={d_f1:.6f}, ΔMAE={d_mae:.6f}): bỏ qua run này")
                    failed.append(run_id)
                    break
        else:
            (run_dir / "metrics_train.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                        encoding="utf-8")
            print(f"  -> {run_dir / 'metrics_train.json'}", flush=True)
    if failed:
        raise SystemExit(f"cổng dev không qua: {failed}")


if __name__ == "__main__":
    main()
