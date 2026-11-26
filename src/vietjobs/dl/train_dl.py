"""Baseline học sâu — PhoBERT đóng băng + dense, mỗi bài toán một mạng riêng.

    python -m vietjobs.dl.train_dl --task category
    python -m vietjobs.dl.train_dl --task salary

Chạy trên vector đã cache (``dl/encode.py``), nên một epoch tính bằng giây. Mỗi
lần chạy ghi ``artifacts/<run_id>/`` gồm:

    config.json      mọi siêu tham số + seed, đủ để chạy lại
    env.json         thiết bị, phiên bản torch/transformers
    history.jsonl    một dòng mỗi epoch — đường học nằm ở đây, không ở metrics
    metrics.json     số cuối cùng, cùng bộ khoá cho mọi lần chạy
    best.pt          trọng số ở epoch có val tốt nhất
    predictions_dev.parquet

và **một** dòng trong ``docs/04-results.md``. Không bao giờ ghi từng epoch vào đó.

Luật không đổi: chọn cấu hình trên ``val``; ``test`` chỉ chạm với ``--confirm-test``.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch import nn

from .. import config as C
from .. import dataset as D
from .. import evaluate as E
from . import encode as ENC
from . import extra as XF
from . import text as T
from .focal_loss import FocalLoss  # bản của itakurah/focal-loss-pytorch


class QuantileLoss(nn.Module):
    """Pinball loss trên log-lương: đoán thấp bị phạt τ, đoán cao bị phạt 1 − τ.

    τ > 0,5 đẩy dự đoán lên — câu hỏi T2.1 là liệu điều đó có kéo được đuôi phải
    (≥ 30 tr) mà không làm hỏng phần giữa. τ = 0,5 là một nửa L1.
    """

    def __init__(self, tau: float = 0.5):
        super().__init__()
        self.tau = tau

    def forward(self, pred, target):
        r = target - pred
        return torch.maximum(self.tau * r, (self.tau - 1) * r).mean()


class AsymHuberLoss(nn.Module):
    """Huber (SmoothL1) nhân 2τ khi đoán thấp, 2(1 − τ) khi đoán cao; τ = 0,5 ≡ Huber."""

    def __init__(self, tau: float = 0.5):
        super().__init__()
        self.tau = tau

    def forward(self, pred, target):
        r = target - pred
        base = nn.functional.smooth_l1_loss(pred, target, reduction="none")
        w = torch.where(r > 0, 2 * self.tau, 2 * (1 - self.tau))
        return (w * base).mean()
from .heads import BiGruLstmCnn, DenseHead, ResidualDenseHead, class_weights


class NoisyLabelLoss(nn.Module):
    """T24 — hai loss chống nhiễu nhãn, nhận mục tiêu cứng (chỉ số) hoặc mềm (phân bố).

    ``sce``: α·CE + β·RCE, RCE = −Σ p·log(q) với log 0 thay bằng ``A = −4``
    (Wang et al., ICCV 2019). ``gce``: (1 − Σ q·p^q_exp)/q_exp (Zhang & Sabuncu, 2018).
    Trọng số lớp ``w`` nhân theo phân bố mục tiêu, giống ``CrossEntropyLoss(weight=)``.
    Tham số để mặc định của bài báo — không chỉnh trên ``dev``.
    """

    def __init__(self, kind: str, n_classes: int, weight=None, alpha: float = 0.1,
                 beta: float = 1.0, q: float = 0.7):
        super().__init__()
        self.kind, self.n, self.alpha, self.beta, self.q = kind, n_classes, alpha, beta, q
        self.register_buffer("w", weight if weight is not None else torch.ones(n_classes))

    def forward(self, logits, target):
        t = target if target.dim() == 2 else nn.functional.one_hot(target, self.n).float()
        sw = (t * self.w).sum(1)                      # trọng số mỗi dòng
        p = torch.softmax(logits, 1)
        if self.kind == "gce":
            pt = (t * p.clamp_min(1e-7)).sum(1)
            return (sw * (1 - pt ** self.q) / self.q).sum() / sw.sum()
        ce = -(t * self.w * torch.log_softmax(logits, 1)).sum(1)
        log_t = torch.where(t > 0, torch.log(t.clamp_min(1e-12)), torch.full_like(t, -4.0))
        rce = -(p * log_t).sum(1)
        return (self.alpha * ce.sum() + self.beta * (sw * rce).sum()) / sw.sum()


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=C.ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def environment(device, encoder: str = ENC.DEFAULT_ENCODER) -> dict:
    # numpy/pandas/sklearn nằm trong danh sách này vì một lý do đo được: ngày
    # 2026-09-20 `dl-cat-s2` (chạy 09-15) không tái lập được — 0,6025 → 0,6013,
    # khoảng 5/3812 tin đổi nhãn — trong khi mã nguồn cũ chạy lại hôm nay cũng
    # ra 0,6013, tức code vô can. Không truy được nguyên nhân vì đúng ba thư
    # viện này không được ghi lại. Xem TASKS.md §5, mục 2026-09-20.
    import sklearn
    import transformers

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(device),
        "encoder": ENC.ENCODERS[encoder]["name"],
        "git_sha": _git("rev-parse", "HEAD") or "uncommitted",
        "git_dirty": bool(_git("status", "--porcelain")),
    }


def compute_salary_bin_weights(y_log: np.ndarray, beta_eff: float = 0.999) -> np.ndarray:
    """Trọng số mẫu theo mật độ hiệu dụng (Effective Number of Samples, Cui et al. CVPR 2019).

    Chia mức lương log1p(salary_mid) thành các khoảng (buckets), tính trọng số từng
    khoảng theo (1 - beta) / (1 - beta^n) và chuẩn hoá để mean(w) == 1.0.
    """
    bins = np.log1p([0.0, 6.0, 10.0, 15.0, 20.0, 30.0, 50.0, np.inf])
    bin_idx = np.digitize(y_log, bins) - 1
    bin_idx = np.clip(bin_idx, 0, len(bins) - 2)
    counts = np.bincount(bin_idx, minlength=len(bins) - 1)
    w_bin = np.zeros(len(counts), dtype=np.float32)
    for b, n in enumerate(counts):
        if n > 0:
            w_bin[b] = (1.0 - beta_eff) / (1.0 - (beta_eff ** n))
        else:
            w_bin[b] = 1.0
    w = w_bin[bin_idx]
    w = w / max(w.mean(), 1e-9)
    return w.astype(np.float32)


def load_task(split: str, task: str, max_len: int, head: str = "dense",
              encoder: str = ENC.DEFAULT_ENCODER, concat: tuple[str, int] | None = None,
              layers: int = 1, last4: bool | None = None, family: str | None = None,
              chunked: bool = False):
    """Trả về ``(X, mask, y, frame)`` — frame giữ lại để cắt lát kết quả theo ngành.

    ``head="dense"``  → ``X`` là ma trận ``[n, 768]`` đã gộp, ``mask`` là ``None``.
    ``head="rnn"``    → ``X`` là **memmap** ``[n, T, 768]`` float16 chưa gộp và
    ``mask`` là ``[n, T]`` uint8. Memmap không được index bằng mảng boolean (sẽ
    nạp cả 13,5 GB vào RAM), nên ở đây chỉ trả về **chỉ số dòng được giữ**; vòng
    huấn luyện đọc theo batch qua chỉ số đó.
    """
    if last4:
        layers = 4
    df = D.load_split(split)
    ctask = ENC.cache_task(task, family)  # cột và cache; nhãn vẫn theo ``task``
    if chunked and concat is not None:
        raise SystemExit("--chunked không đi cùng --concat-encoder")
    if head == "rnn":
        # chunked: X là RaggedTokens, mask = None — mặt nạ dựng theo từng batch.
        X, mask = ENC.token_cache_for(split, ctask, max_len=max_len, encoder=encoder,
                                      layers=layers, chunked=chunked)
    else:
        X, mask = ENC.embeddings_for(split, ctask, max_len=max_len, encoder=encoder,
                                     layers=layers, chunked=chunked), None
        if concat is not None:
            c_enc, c_len = concat
            ENC.check_same_rows(split, ctask, len(df), (encoder, max_len), (c_enc, c_len))
            path = ENC.cache_path(split, ctask, c_len, encoder=c_enc, layers=layers)
            if not path.exists():
                raise SystemExit(f"thiếu {path.name}: concat không nhúng lại — encode trước")
            X2 = np.load(path)
            if len(X2) != len(df):
                raise SystemExit(f"{path.name} có {len(X2)} dòng, split có {len(df)}")
            X = np.concatenate([X, X2], axis=1)
    if len(X) != len(df):
        raise SystemExit(f"cache {split} có {len(X)} dòng nhưng split có {len(df)} "
                         "— chạy lại `python -m vietjobs.dl.encode --force`")
    if task == C.TASK_CATEGORY:
        keep = df["category"].notna().to_numpy()
        y = df.loc[keep, "category"].to_numpy()
    elif task == C.TASK_SALARY:
        keep = ((df["salary_disclosed"] == 1) & df["salary_mid"].notna()).to_numpy()
        y = np.log1p(df.loc[keep, "salary_mid"].to_numpy(dtype=np.float32))
    else:
        keep = df["salary_disclosed"].notna().to_numpy()
        y = df.loc[keep, "salary_disclosed"].to_numpy(dtype=np.int64)
    if head == "rnn":
        rows = np.flatnonzero(keep)
        return (X, rows), (None if mask is None else mask[rows]), y, df[keep]
    return X[keep], None, y, df[keep]


def t22_prepare(args, Xtr, ytr, tr_df, Xev, yev, ev_df):
    """T22: lọc dòng và nối thêm cột, trước khi khớp thống kê chuẩn hoá.

    Lọc xung đột chỉ chạm ``train``; ``dev`` chỉ bị giới hạn ở tin có lương để hai
    bài chấm trên cùng tập dòng. ``test`` không đi qua đây (``--eval test`` bị chặn).
    """
    def cut(X, y, df, keep):
        return X[keep], y[keep], df[keep]

    stats = {}
    if args.disclosed_only:
        Xtr, ytr, tr_df = cut(Xtr, ytr, tr_df, (tr_df["salary_disclosed"] == 1).to_numpy())
        Xev, yev, ev_df = cut(Xev, yev, ev_df, (ev_df["salary_disclosed"] == 1).to_numpy())
    if args.drop_conflict:
        Xtr, ytr, tr_df = cut(Xtr, ytr, tr_df, XF.conflict_free(tr_df))
    if args.extra:
        stats = XF.fit_structured(tr_df)
        text_cols, prefixes = XF.EXTRA_SETS[args.extra_set]
        out = []
        for X, df, split in ((Xtr, tr_df, "train"), (Xev, ev_df, args.eval)):
            S, names = XF.structured(df, stats)
            keep = XF.select(names, prefixes)
            txt = XF.text_block(split, len(D.load_split(split)), args.encoder, text_cols)
            out.append(np.concatenate([X, txt[df.index.to_numpy()], S[:, keep]], axis=1))
        Xtr, Xev = out
        stats["structured_columns"] = [names[i] for i in keep]
        stats["text_columns"], stats["extra_set"] = list(text_cols), args.extra_set
    stats["n_train"], stats["n_eval"] = len(ytr), len(yev)
    return Xtr, ytr, tr_df, Xev, yev, ev_df, stats


def token_stats(X, rows: np.ndarray, mask: np.ndarray, chunk: int = 512):
    """μ/σ theo từng chiều, tính trên **token thật** của `train`, đọc memmap theo khối.

    Không gọi ``X.mean(0)``: mảng 13,5 GB sẽ được nạp trọn vào RAM. Một lượt cộng
    dồn ``sum`` và ``sum²`` là đủ, và cho đúng con số mà một lượt đầy đủ sẽ cho.
    """
    dim = X.shape[-1]
    total = np.zeros(dim, dtype=np.float64)
    total_sq = np.zeros(dim, dtype=np.float64)
    n_tok = 0
    t0 = time.time()
    for i in range(0, len(rows), chunk):
        if i and (i // chunk) % 10 == 0:
            # Lượt này đọc tuần tự 13,5 GB và chạy trước epoch đầu tiên. Không in
            # gì thì người chạy tưởng treo — đã xảy ra thật trên Colab 2026-09-21.
            print(f"  thống kê chuẩn hoá: {i:,}/{len(rows):,} dòng "
                  f"({100 * i / len(rows):4.1f}%, {time.time() - t0:5.0f}s)", flush=True)
        idx = rows[i:i + chunk]
        xb, mb = X.pad(idx) if mask is None else (X[idx], mask[i:i + chunk])
        xb = np.asarray(xb, dtype=np.float32)              # [c, T, 768]
        mb = mb[..., None].astype(np.float32)
        total += (xb * mb).sum((0, 1))
        total_sq += ((xb ** 2) * mb).sum((0, 1))
        n_tok += int(mb.sum())
    mu = total / max(n_tok, 1)
    var = np.clip(total_sq / max(n_tok, 1) - mu ** 2, 0, None)
    return mu.astype(np.float32)[None, None, :], np.sqrt(var).astype(np.float32)[None, None, :]


def batches(n: int, size: int, shuffle: bool, gen: torch.Generator):
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def build_parser() -> argparse.ArgumentParser:
    """Tách khỏi ``main`` để test gọi được ``run(build_parser().parse_args([...]))``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=list(C.TASKS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=1.0,
                    help="chuẩn gradient tối đa; 0 = tắt")
    ap.add_argument("--no-standardize", action="store_true",
                    help="bỏ chuẩn hoá đặc trưng — chỉ để đo lại vì sao cần nó")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--pre-hidden", type=int, default=0,
                    help="chỉ dùng với --head dense: thêm một lớp ẩn cỡ này trước --hidden "
                         "(vd 512 → 1024→512→256→128→out, T8.10); 0 = head hai lớp cũ")
    ap.add_argument("--layers", type=int, default=1,
                    help="đọc cache trung bình N lớp ẩn cuối (encode.py --layers N, hậu tố -lastN); "
                         "1 = cache lớp cuối cũ. Dense và rnn, không kèm --concat-encoder")
    ap.add_argument("--residual", action="store_true",
                    help="chỉ dùng với --head dense: thay head hai lớp bằng head có đường tắt "
                         "tuyến tính (in→2h→h) + (in→h) → LayerNorm → out")
    ap.add_argument("--head", default="dense", choices=["dense", "rnn"],
                    help="dense: đọc vector đã gộp trung bình (mặc định); "
                         "rnn: đọc từng token từ cache --pooling none, Bi-GRU ‖ Bi-LSTM "
                         "→ CNN → pooling có mặt nạ (T8)")
    ap.add_argument("--branches", default="both", choices=["both", "gru", "lstm"],
                    help="chỉ dùng với --head rnn; ablation T8.5")
    ap.add_argument("--spatial-dropout", type=float, default=0.2,
                    help="chỉ dùng với --head rnn: tắt cả một kênh trên mọi bước thời gian")
    ap.add_argument("--conv-channels", type=int, default=64,
                    help="chỉ dùng với --head rnn: số kênh Conv1d sau mỗi nhánh RNN. "
                         "Bài Tran–Vo–Luu 2022 dùng 50 (cùng --hidden 100)")
    ap.add_argument("--encoder", default=ENC.DEFAULT_ENCODER, choices=list(ENC.ENCODERS),
                    help="cache của encoder nào — chạy encode.py --encoder cùng tên trước (T8.6)")
    ap.add_argument("--concat-encoder", default=None, choices=list(ENC.ENCODERS),
                    help="chỉ dùng với --head dense: nối thêm vector cache của encoder này "
                         "(đã có sẵn, không nhúng lại) sau vector --encoder; T12.1")
    ap.add_argument("--concat-max-len", type=int, default=512,
                    help="max_len của cache --concat-encoder")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--family", default=None, choices=["masked"],
                    help="masked: category đọc *_masked, chung cache với salary (T23.0)")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="trần thời gian huấn luyện (phút, tính từ epoch 1); 0 = không giới hạn. "
                         "Hết giờ thì dừng và giữ best.pt tới lúc đó — dùng cho phiên Colab có cap")
    ap.add_argument("--last4", action="store_true",
                    help="đọc cache gộp từ 4 tầng cuối (last4)")
    ap.add_argument("--chunked", action="store_true",
                    help="đọc cache chia đoạn thay vì cắt bỏ (encode --chunked)")
    ap.add_argument("--beta-sal", type=float, default=1.0,
                    help="ngưỡng chuyển đổi Huber (Smooth L1) cho bài salary; mặc định 1.0")
    ap.add_argument("--class-weight", action="store_true",
                    help="cân bằng: theo lớp cho category (lệch 27:1), theo mật độ hiệu dụng cho salary")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="label smoothing epsilon cho CE phân lớp (0 = tắt); không đi với focal")
    ap.add_argument("--cw-mode", default="inverse", choices=["inverse", "sqrt", "effective"],
                    help="công thức trọng số lớp khi có --class-weight: nghịch đảo tần suất, "
                         "1/sqrt(N_c), hoặc effective number (1-b)/(1-b^N_c)")
    ap.add_argument("--cw-beta", type=float, default=0.9999,
                    help="beta của effective number; chỉ dùng với --cw-mode effective")
    ap.add_argument("--soft-labels", action="store_true",
                    help="T24: mục tiêu = phân bố nhãn của nhóm cùng ba cột trên train")
    ap.add_argument("--loss", default="ce",
                    choices=["ce", "focal", "quantile", "ahuber", "sce", "gce"],
                    help="phân lớp (ce, focal) hoặc hồi quy lương (quantile, ahuber)")
    ap.add_argument("--focal-gamma", type=float, default=2.0,
                    help="gamma của focal loss; gamma=0 trùng CrossEntropyLoss")
    ap.add_argument("--tau", type=float, default=0.5,
                    help="salary: tau của --loss quantile / ahuber (T2.1)")
    # Mặc định cpu, không phải auto: head dense chỉ 768→256→128→16 nên mps không
    # nhanh hơn (12-16s cả hai), nhưng mps **không tái lập được** — đo 2026-09-20,
    # cùng seed, 8 lần chạy trải 0,6012-0,6041 macro-F1, trong khi cpu cho đúng
    # một số mỗi lần. Đổi mặc định là cái giá rẻ nhất để mua lại tính tái lập.
    ap.add_argument("--device", default="cpu",
                    help="cpu|mps|cuda|auto — mặc định cpu vì tái lập được; "
                         "mps cho số khác nhau giữa các lần chạy")
    ap.add_argument("--eval", default="dev", choices=["dev", "test"])
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--no-log", action="store_true",
                    help="không ghi vào 04-results.md — dành cho lần chạy thử "
                         "tái lập, nhật ký chỉ nhận lần chạy thật")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    # T22 — chỉ head dense
    ap.add_argument("--disclosed-only", action="store_true",
                    help="T22: train và dev chỉ giữ tin có công bố lương (cả bài category)")
    ap.add_argument("--drop-conflict", action="store_true",
                    help="T22: bỏ khỏi train các tin cùng 3 cột đầu vào mà khác category")
    ap.add_argument("--extra", action="store_true",
                    help="T22: nối vector kỹ năng + phúc lợi (len128) và khối cột có cấu trúc")
    ap.add_argument("--extra-set", default="all", choices=list(XF.EXTRA_SETS),
                    help="T22: nhóm cột của --extra (all | exp_hours_skills)")
    ap.add_argument("--oversample", type=int, default=0,
                    help="T22: lặp tin lớp có ít hơn N dòng train lên N; không kèm --class-weight")
    return ap


def main() -> None:
    run(build_parser().parse_args())


def run(args: argparse.Namespace) -> dict:
    """Một lần chạy trọn vẹn. Trả về ``{"run_id", "out_dir", "metrics", "stopped_by"}``.

    Tách khỏi ``main`` để có một test chạy hết đường huấn luyện Dense một epoch —
    thứ đã thiếu khi nhánh Dense gãy ở T8.2 mà 160 test vẫn xanh.
    """
    if args.eval == "test" and not args.confirm_test:
        raise SystemExit("chấm test cần --confirm-test (docs/03-protocol.md, điều 2)")
    if args.pre_hidden and args.head != "dense":
        raise SystemExit("--pre-hidden chỉ dùng với --head dense")
    if args.layers > 1 and args.concat_encoder:
        raise SystemExit("--layers > 1 không dùng kèm --concat-encoder")
    if args.residual and (args.head != "dense" or args.pre_hidden):
        raise SystemExit("--residual chỉ dùng với --head dense, không kèm --pre-hidden")
    if args.concat_encoder and args.head != "dense":
        raise SystemExit("--concat-encoder chỉ dùng với --head dense")
    if args.concat_encoder == args.encoder:
        raise SystemExit("--concat-encoder phải khác --encoder")
    concat = (args.concat_encoder, args.concat_max_len) if args.concat_encoder else None
    if args.label_smoothing and (args.loss != "ce" or args.task == C.TASK_SALARY):
        raise SystemExit("--label-smoothing chỉ dùng với --loss ce của bài phân lớp")
    if (args.soft_labels or args.loss in ("sce", "gce")) and args.task != C.TASK_CATEGORY:
        raise SystemExit("--soft-labels / --loss sce|gce chỉ dùng cho bài category")
    if args.soft_labels and args.loss == "focal":
        raise SystemExit("--soft-labels không đi cùng --loss focal")
    if args.loss == "focal" and args.task == C.TASK_SALARY:
        raise SystemExit("--loss focal chỉ dùng cho phân lớp, salary đã dùng Huber")
    if args.loss in ("quantile", "ahuber") and args.task != C.TASK_SALARY:
        raise SystemExit(f"--loss {args.loss} chỉ dùng cho salary")
    t22 = args.disclosed_only or args.drop_conflict or args.extra or args.oversample
    if t22 and (args.head != "dense" or concat or args.eval == "test"):
        raise SystemExit("cờ T22 chỉ dùng với --head dense, không concat, chấm dev")
    if args.oversample and (args.task != C.TASK_CATEGORY or args.class_weight):
        raise SystemExit("--oversample chỉ cho category và không kèm --class-weight")
    if args.head == "rnn" and args.batch > 64 and args.device != "cuda":
        # 256 × 768 float32 = 786 KB mỗi tin; batch 256 là 200 MB chỉ riêng đầu vào,
        # chưa kể trạng thái RNN — nặng cho CPU/MPS. Trên GPU (16 GB+) 200 MB không
        # đáng lo, và hạ batch chỉ làm chậm do giảm độ song song — không cap ở đó.
        print(f"  --head rnn trên {args.device}: hạ batch {args.batch} → 64 (mỗi tin nặng gấp 256 lần)")
        args.batch = 64

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = ENC.pick_device(args.device)
    is_reg = args.task == C.TASK_SALARY

    if getattr(args, "last4", False):
        args.layers = 4
    Xtr, mtr, ytr, tr_df = load_task("train", args.task, args.max_len, args.head, args.encoder,
                                     concat, args.layers, family=args.family, chunked=args.chunked)
    Xev, mev, yev, ev_df = load_task(args.eval, args.task, args.max_len, args.head, args.encoder,
                                     concat, args.layers, family=args.family, chunked=args.chunked)
    t22_stats = None
    if t22:
        Xtr, ytr, tr_df, Xev, yev, ev_df, t22_stats = t22_prepare(
            args, Xtr, ytr, tr_df, Xev, yev, ev_df)
    is_rnn = args.head == "rnn"
    n_train = len(ytr)

    labels = None
    if not is_reg:
        labels = sorted(set(ytr.tolist()))
        to_id = {lab: i for i, lab in enumerate(labels)}
        ytr_t = torch.tensor([to_id[v] for v in ytr], dtype=torch.long)
        if args.soft_labels:
            ytr_t = torch.from_numpy(XF.group_soft_targets(tr_df, ytr_t.numpy(), len(labels)))
        yev_ids = np.array([to_id.get(v, -1) for v in yev])
        out_dim = len(labels)
    else:
        ytr_t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
        out_dim = 1

    # Vector PhoBERT rất bất đẳng hướng: cosine trung vị giữa hai tin bất kỳ là
    # 0,896 — mọi tin nằm trong một nón hẹp, và các chiều lệch tâm khác nhau.
    # Chuẩn hoá từng chiều theo thống kê của `train` đưa chúng về cùng thang; thiếu
    # bước này vòng huấn luyện phân kỳ (đo được: loss 2,6 → 321 → 1.941 ở run
    # `dl-cat-h256`). Trung bình và độ lệch chuẩn được lưu cùng run vì đường suy
    # luận sau này phải dùng đúng con số đó (quy tắc số 4).
    if is_rnn:
        mu, sigma = token_stats(*Xtr, mtr)
    else:
        mu, sigma = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True)
    if args.no_standardize:
        mu, sigma = np.zeros_like(mu), np.ones_like(sigma)
    sigma = np.clip(sigma, 1e-6, None)

    if is_rnn:
        # Không dựng sẵn tensor: 13,5 GB không nằm trong RAM. `take` đọc đúng các
        # dòng của batch từ memmap, chuẩn hoá rồi mới đẩy lên device.
        def take(X, mask, idx):
            arr, rows = X
            order = idx.numpy() if torch.is_tensor(idx) else idx
            xb, mb = (arr.pad(rows[order]) if mask is None
                      else (arr[rows[order]], mask[order]))
            xb = (np.asarray(xb, dtype=np.float32) - mu) / sigma
            return (torch.from_numpy(xb).to(device),
                    torch.from_numpy(mb.astype(np.uint8)).to(device))
        in_dim = ENC.hidden_of(args.encoder)
    else:
        in_dim = Xtr.shape[1]
        Xtr_t = torch.tensor((Xtr - mu) / sigma, dtype=torch.float32)
        Xev_t = torch.tensor((Xev - mu) / sigma, dtype=torch.float32).to(device)
        # Vòng lặp gọi take(Xtr, ...) chung cho cả hai head, nên ở nhánh này Xtr/Xev
        # phải là tensor đã chuẩn hoá — không phải mảng numpy thô. Thiếu dòng này
        # thì `.to(device)` gãy trên numpy (bắt được bằng smoke run 2026-09-21).
        Xtr, Xev = Xtr_t, Xev_t
        if args.oversample:
            # Sau chuẩn hoá: μ/σ khớp trên tin gốc, không trên bản lặp.
            rep = torch.from_numpy(XF.oversample(ytr_t.numpy(), args.oversample, args.seed))
            Xtr, ytr_t, n_train = Xtr[rep], ytr_t[rep], len(rep)
            t22_stats["n_train_oversampled"] = n_train

        def take(X, mask, idx):
            return X[idx].to(device), None

    if is_rnn:
        model = BiGruLstmCnn(in_dim, args.hidden, out_dim, args.dropout,
                             spatial_dropout=args.spatial_dropout,
                             conv_channels=args.conv_channels,
                             branches=args.branches).to(device)
    elif args.residual:
        model = ResidualDenseHead(in_dim, args.hidden, out_dim, args.dropout).to(device)
    else:
        model = DenseHead(in_dim, args.hidden, out_dim, args.dropout,
                          pre_hidden=args.pre_hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    sample_weights = None
    if is_reg:
        if args.loss == "quantile":
            loss_fn = QuantileLoss(args.tau)
        elif args.loss == "ahuber":
            loss_fn = AsymHuberLoss(args.tau)
        else:
            loss_fn = nn.SmoothL1Loss(beta=args.beta_sal)
        if args.class_weight:
            w_np = compute_salary_bin_weights(ytr)
            sample_weights = torch.tensor(w_np, dtype=torch.float32).unsqueeze(1).to(device)
    else:
        w = None
        if args.class_weight:
            counts = (ytr_t.numpy().sum(0) if ytr_t.dim() == 2
                      else np.bincount(ytr_t.numpy(), minlength=out_dim)).astype(np.float32)
            w = torch.tensor(class_weights(counts, args.cw_mode, args.cw_beta)).to(device)
        if args.loss == "focal":
            loss_fn = FocalLoss(gamma=args.focal_gamma, alpha=w, task_type="multi-class",
                                num_classes=out_dim)
        elif args.loss in ("sce", "gce"):
            loss_fn = NoisyLabelLoss(args.loss, out_dim, w).to(device)
        else:
            loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=args.label_smoothing)

    run_id = args.run_id or (
        f"dl-{'sal' if is_reg else args.task[:3]}-{args.encoder[:3] if args.encoder != ENC.DEFAULT_ENCODER else 'pho'}-{args.head}"
        f"{f'-last{args.layers}' if args.layers > 1 else ''}"
        f"{f'-cw-{args.cw_mode}' if args.class_weight and args.cw_mode != 'inverse' else '-cw' if args.class_weight else ''}"
        f"{f'-ls{args.label_smoothing:g}' if args.label_smoothing else ''}"
        f"{f'-b{args.beta_sal:g}' if is_reg and args.beta_sal != 1.0 else ''}"
        f"{f'-focal-g{args.focal_gamma:g}' if args.loss == 'focal' else ''}"
        f"-{datetime.now().strftime('%m%d-%H%M')}"
    )
    out_dir = C.ARTIFACT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "history.jsonl"
    hist_path.write_text("", encoding="utf-8")

    gen = torch.Generator().manual_seed(args.seed)
    best_score, best_epoch, best_state, waited = -np.inf, -1, None, 0
    stopped_by = "epochs"          # | "patience" | "time" — ghi vào metrics.json
    t0 = time.time()               # tính từ epoch 1, không tính token_stats phía trên

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for idx in batches(n_train, args.batch, True, gen):
            xb, mb = take(Xtr, mtr, idx)
            yb = ytr_t[idx].to(device)
            opt.zero_grad()
            out = model(xb, mb)
            if is_reg and sample_weights is not None:
                wb = sample_weights[idx]
                loss_none = nn.functional.smooth_l1_loss(out, yb, beta=args.beta_sal, reduction="none")
                loss = (loss_none * wb).mean()
            else:
                loss = loss_fn(out, yb)
            loss.backward()
            if args.clip:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            total += loss.detach().item() * len(idx)
            seen += len(idx)

        model.eval()
        with torch.no_grad():
            if is_rnn:
                # Đánh giá cũng theo batch: 3.812 × 256 × 768 float32 là 3 GB.
                logits = torch.cat([model(*take(Xev, mev, idx)).cpu()
                                    for idx in batches(len(yev), args.batch, False, gen)])
            else:
                logits = model(Xev_t, None).cpu()
        if is_reg:
            pred_log = logits.squeeze(1).numpy()
            m = E.regression_metrics(yev, pred_log)
            score = -m["mae_trieu"]          # càng nhỏ càng tốt → đổi dấu
            line = {"val_mae_trieu": m["mae_trieu"], "val_r2_log": m["r2_log"]}
        else:
            proba = torch.softmax(logits, dim=1).numpy()
            pred = np.array(labels)[proba.argmax(1)]
            m = E.classification_metrics(yev, pred, labels)
            score = m["f1_macro"]
            # macro-F1 là độ đo chọn mô hình (lệch lớp 27:1); f1_weighted đi kèm để
            # thấy ngay mô hình có đang bỏ rơi lớp nhỏ không — hai số càng xa nhau
            # thì phần đuôi càng bị bỏ. `f1_macro_no_junk` chỉ lưu ở metrics.json.
            line = {"val_macro_f1": m["f1_macro"], "val_f1_micro": m["f1_micro"],
                    "val_f1_weighted": m["f1_weighted"], "val_accuracy": m["accuracy"]}

        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"epoch": epoch, "train_loss": total / seen,
                                 "seconds": round(time.time() - t0, 1), **line},
                                ensure_ascii=False) + "\n")
        print(f"  epoch {epoch:>3}  loss {total / seen:.4f}  "
              + "  ".join(f"{k} {v:.4f}" for k, v in line.items()), flush=True)

        if score > best_score:
            best_score, best_epoch, waited = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics, best_pred = m, (pred_log if is_reg else pred)
            best_proba = None if is_reg else proba
        else:
            waited += 1
            if waited >= args.patience:
                print(f"  dừng sớm ở epoch {epoch} (tốt nhất: {best_epoch})")
                stopped_by = "patience"
                break
        if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
            # Trần thời gian cho phiên Colab có cap. Best tới lúc này vẫn là best —
            # đúng như patience — nhưng run này CHƯA hội tụ tự nhiên, nên ghi rõ.
            print(f"  dừng vì hết giờ sau epoch {epoch} "
                  f"({args.max_minutes:g} phút; tốt nhất: {best_epoch})")
            stopped_by = "time"
            break

    seconds = time.time() - t0
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best.pt")
    np.savez(out_dir / "scaler.npz", mean=mu, std=sigma)
    if t22_stats is not None:  # đường suy luận phải dựng lại đúng khối này (quy tắc số 4)
        (out_dir / "extra_stats.json").write_text(
            json.dumps(t22_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    pred_frame = {"y_true": yev if not is_reg else np.expm1(yev),
                  "y_pred": best_pred if not is_reg else np.expm1(best_pred),
                  "category": ev_df["category"].to_numpy()}
    if not is_reg:  # xác suất lưu kèm để phân tích sau không phải nạp best.pt
        pred_frame["proba"] = [row.tolist() for row in best_proba.astype(np.float32)]
    pd.DataFrame(pred_frame).to_parquet(out_dir / f"predictions_{args.eval}.parquet")

    env = environment(device, args.encoder)
    arch = (f"phobert-frozen+bigru-lstm-cnn(h={args.hidden},c={args.conv_channels},{args.branches})"
            if is_rnn else f"phobert-frozen+{'resdense' if args.residual else 'dense'}")
    if concat:
        arch = f"{args.encoder}+{args.concat_encoder}-frozen+dense"
    # F1 "chuẩn" 2·P·R/(P+R) chỉ định nghĩa cho MỘT lớp; với 16 lớp là 16 con số,
    # và macro/micro/weighted ở `metrics` chỉ là ba cách gộp chúng lại. Lưu cả 16
    # (kèm precision/recall/support) để báo cáo đọc được từng lớp mà không phải
    # chạy lại — trước 2026-09-21 `per_class_report` có sẵn nhưng không ai gọi.
    per_class = None if is_reg else E.per_class_report(yev, best_pred, labels)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    (out_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps({
        "run_id": run_id, "task": args.task, "model": arch,
        "pooling": ("none (token-level" + (", chunked)" if args.chunked else ")")
                    if is_rnn else "masked_mean"),
        "eval": args.eval, "best_epoch": best_epoch, "epochs_run": epoch,
        "stopped_by": stopped_by,
        "seconds": seconds, "metrics": best_metrics, "per_class": per_class,
        "labels": labels,
        "config": vars(args), "env": env,
        "encoder": args.encoder,
        "columns": T.columns_for(ENC.cache_task(args.task, args.family), segmented=ENC.ENCODERS[args.encoder]["segmented"])
                   + (t22_stats["text_columns"] + t22_stats["structured_columns"] if args.extra else []),
        "t22": t22_stats,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    if is_reg:
        # RMSE và R2raw (thang triệu) là hai số bài báo gốc của bộ dữ liệu công bố
        # (arXiv 2603.05262) — ghi ngay trên dòng để so được mà không mở metrics.json.
        headline = (f"MAE={best_metrics['mae_trieu']:.2f}tr · "
                    f"RMSE={best_metrics['rmse_trieu']:.2f}tr · "
                    f"R2log={best_metrics['r2_log']:.3f} · "
                    f"R2raw={best_metrics['r2_raw']:.3f} · "
                    f"±20%={best_metrics['within_20pct'] * 100:.1f}%")
    else:
        # `F1` = f1_weighted, đúng quy ước sẵn có của dự án (docs/nen-tang/06 §3).
        # microF1 = accuracy = F1 của arXiv:2112.11052 — ghi cả hai tên để so được
        # với bài báo mà không phải tra lại đẳng thức (xem evaluate.py).
        headline = (f"macroF1={best_metrics['f1_macro']:.4f} · "
                    f"F1={best_metrics['f1_weighted']:.4f} · "
                    f"microF1={best_metrics['f1_micro']:.4f} · "
                    f"acc={best_metrics['accuracy']:.4f}")

    if not args.no_log:
        path = C.RESULTS_LOG
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(
                "# Experiment log (append-only)\n\n"
                "Selection uses `val`. `test` is scored once, at the end.\n\n"
                "| RunID | UTC | Task | Model | Scope | Prep | Eval | n | Headline | Time | Commit |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|\n",
                encoding="utf-8")
        with path.open("a", encoding="utf-8") as fh:
            loss_tag = (f",focal(g={args.focal_gamma:g})" if args.loss == "focal"
                        else ",sce(a=0.1,b=1,A=-4)" if args.loss == "sce"
                        else ",gce(q=0.7)" if args.loss == "gce"
                        else f",{args.loss}(tau={args.tau:g})" if args.loss in ("quantile", "ahuber")
                        else f",b={args.beta_sal:g}" if (is_reg and args.beta_sal != 1.0)
                        else "")
            cw_tag = ("" if not args.class_weight else ",cw" if args.cw_mode == "inverse"
                      else f",cw({args.cw_mode}" + (f",b={args.cw_beta:g}" if args.cw_mode == "effective" else "") + ")")
            ls_tag = (f",ls={args.label_smoothing:g}" if args.label_smoothing else "") + (
                ",soft(group3)" if args.soft_labels else "")
            enc_tag = (args.encoder + (f"+{args.concat_encoder}" if concat else "")
                       + (f"[last{args.layers}]" if args.layers > 1 else ""))
            base = (f"{enc_tag}-frozen+bigru-lstm-cnn(h={args.hidden},c={args.conv_channels},{args.branches}"
                    if is_rnn else f"{enc_tag}-frozen+{'resdense' if args.residual else 'dense'}(h={args.hidden}"
                    + (f",pre={args.pre_hidden}" if args.pre_hidden else ""))
            prep = "segment" if ENC.ENCODERS[args.encoder]["segmented"] else "nosegment"
            if concat:
                prep += f"+concat({args.concat_encoder}@{args.concat_max_len})"
            if is_rnn:
                prep += "+token-level"
            if args.disclosed_only:
                prep += "+disclosed"
            if args.drop_conflict:
                prep += "+noconflict"
            if args.oversample:
                prep += f"+oversample{args.oversample}"
            if stopped_by == "time":
                prep += "+time-capped"     # người đọc log biết run này chưa hội tụ tự nhiên
            fh.write(f"| {run_id} | {datetime.now(timezone.utc).strftime('%m-%d %H:%M')} "
                     f"| {args.task} | {base}"
                     f"{cw_tag}{ls_tag}{loss_tag}"
                     f") | title+desc+req{('+skills+benefits+struct' if args.extra_set == 'all' else '+' + args.extra_set) if args.extra else ''} | {prep} "
                     f"| {args.eval} | {best_metrics['n']} | {headline} | {seconds:.1f}s "
                     f"| {env['git_sha'][:8]}{'+dirty' if env['git_dirty'] else ''} |\n")

    print(f"\n[{run_id}] {args.task} · best epoch {best_epoch}/{epoch} · {headline}")
    print(f"  -> artifacts/{run_id}/")
    return {"run_id": run_id, "out_dir": out_dir, "metrics": best_metrics,
            "stopped_by": stopped_by}


if __name__ == "__main__":
    main()
