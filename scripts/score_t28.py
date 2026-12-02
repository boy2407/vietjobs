"""T28 — chấm `test` và ext37k cho 85 run v3 còn lại: 75 Dense (cắt bỏ `-sal17`, cắt đoạn
`-sal17chunk`) và 10 RNN đơn nhiệm (cat, sal). 5 MTL RNN chấm bằng `score_t23_mtl_rnn.py`.

Đường vào giống hệt lúc train (Rule 4): mọi run đọc họ `masked` (`cache_task` → `salary`),
`T.build_text` → Dense: `encode_texts` (last4, cắt bỏ hoặc `chunked`); RNN: `encode_tokens_chunked`
→ `RaggedTokens.pad` → chuẩn hoá bằng `scaler.npz` → đầu như lúc train. Dense chạy đầu trên `cpu`
(Rule 13), RNN trên `cuda`. Cổng: nhúng lại `dev`, so với `metrics.json`; lệch quá 1e-3 thì DỪNG
run đó (không chấm `test`). Cache chỉ ghi vào `--tmp`, không vào `artifacts/embeddings/`.

    VIETJOBS_SPLITS=splits-sal17-11c PYTHONPATH=src python scripts/score_t28.py \
        --kind dense|rnn --tmp <dir> [--encoders cafebert ...] [--confirm-test]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vietjobs import config as C, dataset as D, evaluate as E  # noqa: E402
from vietjobs.dl import encode as ENC, text as T  # noqa: E402
from vietjobs.dl.heads import BiGruLstmCnn, DenseHead, MultiTaskHead  # noqa: E402
from score_t23_mtl_rnn import ENCODERS, TOL, ext37k, sal_metrics, tokens  # noqa: E402

SEEDS = range(42, 47)


def pooled(tmp: Path, name: str, df, cfg: dict, chunked: bool) -> np.ndarray:
    enc = cfg["encoder"]
    path = tmp / f"{enc}-{name}-pooled{'-chunk' if chunked else ''}.npy"
    if not path.exists():
        texts = T.build_text(df, task=C.TASK_SALARY, segmented=ENC.ENCODERS[enc]["segmented"])
        print(f"[{name}] {enc} · {len(texts):,} tin · len{cfg['max_len']} · chunked={chunked}", flush=True)
        np.save(path, ENC.encode_texts(texts, max_len=cfg["max_len"], batch=32, device="cuda",
                                       encoder=enc, layers=4, chunked=chunked))
    return np.load(path)


def predict(rd: Path, cfg: dict, task: str, Xin, n_cls: int):
    """Trả về (logits phân lớp hoặc None, log-lương dự đoán hoặc None)."""
    sc = np.load(rd / "scaler.npz")
    mu, sd = sc["mean"], sc["std"]
    rnn = cfg["head"] == "rnn"
    dev = torch.device("cuda" if rnn else "cpu")
    d = ENC.hidden_of(cfg["encoder"])
    out = n_cls if task == "category" else 1

    def load(ck):
        if task == "mtl":
            m = MultiTaskHead(d, cfg["hidden"], n_cls, cfg["dropout"], pre_hidden=cfg["pre_hidden"])
        elif rnn:
            m = BiGruLstmCnn(d, cfg["hidden"], out, cfg["dropout"], spatial_dropout=cfg["spatial_dropout"],
                             conv_channels=cfg["conv_channels"], branches=cfg["branches"])
        else:
            m = DenseHead(d, cfg["hidden"], out, cfg["dropout"], pre_hidden=cfg["pre_hidden"])
        m.load_state_dict(torch.load(rd / ck, map_location=dev))
        return m.to(dev).eval()

    with torch.no_grad():
        if not rnn:
            x = torch.from_numpy(((Xin - mu) / sd).astype(np.float32))
            if task == "mtl":
                return load("best.pt")(x)[0].numpy(), load("best_sal.pt")(x)[1].squeeze(-1).numpy()
            y = load("best.pt")(x).numpy()
            return (y, None) if task == "category" else (None, y[:, 0])
        m, ys = load("best.pt"), []
        for i in range(0, len(Xin), 64):
            xb, mb = Xin.pad(np.arange(i, min(i + 64, len(Xin))))
            x = torch.from_numpy((xb.astype(np.float32) - mu) / sd).to(dev)
            ys.append(m(x, torch.from_numpy(mb).to(dev)).cpu().numpy())
        y = np.concatenate(ys)
        return (y, None) if task == "category" else (None, y[:, 0])


def score(df, logit, lg, lab, labels, ycol="category", sal_all=False) -> dict:
    r = {}
    if logit is not None:
        k = df[ycol].notna().to_numpy()
        r["metrics_cat"] = E.classification_metrics(df.loc[k, ycol].to_numpy(), lab[logit.argmax(1)][k], labels)
    if lg is not None:
        k = np.ones(len(df), bool) if sal_all else (
            (df["salary_disclosed"] == 1) & df["salary_mid"].notna()).to_numpy()
        y = df.loc[k, "salary_mid"].to_numpy(float)
        r["metrics_sal"] = sal_metrics(y, lg[k])
        if sal_all:
            r["metrics_sal"]["spearman"] = float(spearmanr(y, np.expm1(lg[k])).statistic)
    return r


def runs(kind: str, encs: list[str]):
    for enc in encs:
        if kind == "rnn":
            yield enc, [f"dl-{t}-{enc}-rnn-sal17chunk-s42" for t in ("cat", "sal")]
        else:
            yield enc, [f"dl-{t}-{enc}-dense-sal17{c}-s{s}" for c in ("", "chunk")
                        for t in ("cat", "sal", "mtl") for s in SEEDS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["dense", "rnn"])
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--encoders", nargs="+", default=ENCODERS, choices=ENCODERS)
    ap.add_argument("--confirm-test", action="store_true")
    args = ap.parse_args()
    if os.environ.get("VIETJOBS_SPLITS") != "splits-sal17-11c":
        raise SystemExit("cần VIETJOBS_SPLITS=splits-sal17-11c")
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    frames = {"dev": D.load_split("dev")}
    if args.confirm_test:
        frames["test"], frames["ext37k"] = D.load_split("test"), ext37k()
    n_ok = n_bad = 0
    for enc, rids in runs(args.kind, args.encoders):
        for rid in rids:
            rd = C.ARTIFACT_DIR / rid
            cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
            old = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            task = {"cat": "category", "sal": "salary", "mtl": "mtl"}[rid.split("-")[1]]
            chunked = "sal17chunk" in rid
            if not cfg.get("last4") or cfg.get("chunked", chunked) != chunked or (
                    task == "category" and cfg.get("family") != "masked"):
                raise SystemExit(f"{rid}: config.json không khớp đường chấm (last4/chunked/family)")
            labels = old["labels"] or []
            lab = np.array(labels)

            def X(name):
                return (tokens(tmp, name, frames[name], cfg) if cfg["head"] == "rnn"
                        else pooled(tmp, name, frames[name], cfg, chunked))

            r = score(frames["dev"], *predict(rd, cfg, task, X("dev"), len(labels)), lab, labels)
            got = [r[k]["f1_macro" if k == "metrics_cat" else "mae_trieu"] for k in sorted(r)]
            ref = [(old["metrics"] if task != "mtl" else old[k])["f1_macro" if k == "metrics_cat" else "mae_trieu"]
                   for k in sorted(r)]
            ok = all(abs(a - b) <= TOL for a, b in zip(got, ref))
            n_ok, n_bad = n_ok + ok, n_bad + (not ok)
            print(f"{rid} DEV {got} | train {ref} -> {'KHOP' if ok else 'LECH'}", flush=True)
            if not ok or not args.confirm_test:
                continue

            res = {"run_id": rid, "eval": "test", "n_test": len(frames["test"]),
                   **score(frames["test"], *predict(rd, cfg, task, X("test"), len(labels)), lab, labels)}
            (rd / "metrics_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            ext = score(frames["ext37k"], *predict(rd, cfg, task, X("ext37k"), len(labels)), lab, labels,
                        ycol="strict_target", sal_all=True)
            if "metrics_cat" in ext:
                ext["metrics_cat_strict"] = ext.pop("metrics_cat")
            (rd / "external_37k").mkdir(exist_ok=True)
            (rd / "external_37k" / "metrics.json").write_text(
                json.dumps({"run_id": rid, "n": len(frames["ext37k"]), **ext}, indent=2, ensure_ascii=False),
                encoding="utf-8")
            print(f"{rid} TEST {json.dumps({k: v.get('f1_macro', v.get('mae_trieu')) for k, v in res.items() if k.startswith('metrics')})}"
                  f" | EXT {json.dumps({k: v.get('f1_macro', v.get('mae_trieu')) for k, v in ext.items()})}", flush=True)
        if args.confirm_test:  # cache test/ext37k của encoder này không dùng lại — giải phóng đĩa
            for p in [*tmp.glob(f"{enc}-test-*"), *tmp.glob(f"{enc}-ext37k-*")]:
                p.unlink()
    print(f"=== {args.kind}: KHOP {n_ok}, LECH {n_bad} ===", flush=True)


if __name__ == "__main__":
    main()
