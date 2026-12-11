"""T29 — chấm một run đa nhiệm đã train trên ``train`` (và lại trên ``dev`` để đối chiếu).

Cần cho mục 4.8.3: khoảng cách tham chiếu–train (độ lệch) và train–dev (phương sai) đòi điểm
của mô hình chốt trên chính tập train, mà ``train_mtl.py`` chỉ chấm ``dev``/``test``.

Không train, không chọn mô hình, không đọc ``test`` (Rule 5). Dữ liệu đi đúng đường của
``train_mtl.py`` (Rule 4): ``load_mtl`` → cache token chia đoạn → chuẩn hóa bằng
``scaler.npz`` của run → ``best.pt`` cho đầu ngành, ``best_sal.pt`` cho đầu lương.
Điểm ``dev`` tính lại phải khớp ``metrics.json``; lệch thì script dừng, không ghi gì.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src python scripts/score_train_mtl.py \
        --run-id dl-mtl-cafebert-rnn-sal17chunk-h256-s42 --device cuda

Ghi ``artifacts/<run_id>/metrics_train.json``.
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
from vietjobs.dl.heads import MultiTaskRnn  # noqa: E402
from vietjobs.dl.train_mtl import load_mtl  # noqa: E402

TOL = 1e-4  # dev tính lại so với metrics.json


def score(model_cat, model_sal, X, mask, y_cat, y_sal, keep_sal, labels, mu, sigma, device, batch):
    """Cùng phép chuẩn hóa và cùng cách lấy batch như vòng đánh giá của train_mtl."""
    probas, sals = [], []
    with torch.no_grad():
        for i in range(0, len(y_cat), batch):
            order = np.arange(i, min(i + batch, len(y_cat)))
            xb, mb = X.pad(order) if mask is None else (X[order], mask[order])
            xb = torch.from_numpy((np.asarray(xb, dtype=np.float32) - mu) / sigma).to(device)
            mb = torch.from_numpy(mb.astype(np.uint8)).to(device)
            probas.append(torch.softmax(model_cat(xb, mb)[0], dim=1).cpu().numpy())
            sals.append(model_sal(xb, mb)[1].squeeze(1).cpu().numpy())
    pred_cat = np.array(labels)[np.concatenate(probas).argmax(1)]
    pred_log = np.concatenate(sals)
    return (E.classification_metrics(y_cat, pred_cat, labels),
            E.regression_metrics(y_sal[keep_sal], pred_log[keep_sal]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="dl-mtl-cafebert-rnn-sal17chunk-h256-s42")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    run_dir = C.ARTIFACT_DIR / args.run_id
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ref = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if cfg["head"] != "rnn":
        raise SystemExit("script chỉ dành cho run --head rnn")
    labels = ref["labels"]
    sc = np.load(run_dir / "scaler.npz")
    mu, sigma = sc["mean"], sc["std"]
    device = ENC.pick_device(args.device)

    def head(ckpt):
        m = MultiTaskRnn(ENC.hidden_of(cfg["encoder"]), cfg["hidden"], len(labels), cfg["dropout"],
                         spatial_dropout=cfg["spatial_dropout"], conv_channels=cfg["conv_channels"],
                         branches=cfg["branches"])
        m.load_state_dict(torch.load(run_dir / ckpt, map_location="cpu"))
        return m.eval().to(device)

    m_cat, m_sal = head("best.pt"), head("best_sal.pt")
    out = {"run_id": args.run_id, "best_epoch": ref["best_epoch"], "best_epoch_sal": ref["best_epoch_sal"]}
    for split in ("dev", "train"):  # dev trước: lệch với metrics.json thì không chấm train
        X, mask, y_cat, y_sal, df, keep = load_mtl(split, cfg["max_len"], cfg["encoder"], "rnn",
                                                   last4=cfg["last4"], chunked=cfg["chunked"])
        mc, ms = score(m_cat, m_sal, X, mask, y_cat, y_sal, keep, labels, mu, sigma, device, args.batch)
        out[split] = {"n": len(df), "n_sal": int(keep.sum()), "metrics_cat": mc, "metrics_sal": ms}
        print(f"[{split}] macroF1={mc['f1_macro']:.4f} MAE={ms['mae_trieu']:.3f}", flush=True)
        if split == "dev":
            d_f1 = abs(mc["f1_macro"] - ref["metrics_cat"]["f1_macro"])
            d_mae = abs(ms["mae_trieu"] - ref["metrics_sal"]["mae_trieu"])
            if d_f1 > TOL or d_mae > TOL:
                raise SystemExit(f"dev tính lại lệch metrics.json (ΔF1={d_f1:.6f}, ΔMAE={d_mae:.6f}): dừng")
    (run_dir / "metrics_train.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(f"-> {run_dir / 'metrics_train.json'}")


if __name__ == "__main__":
    main()
