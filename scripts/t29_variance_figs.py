"""T29 — figures for thesis §4.8.3 (bias and variance), one PNG per plot (Rule 9).

Reads `artifacts/eda/variance-v3.json` (from `t29_variance_v3.py`) and the final model's
`history.jsonl`; writes `docs/figures/bv/`. Everything is scored on dev.

    .venv/bin/python scripts/t29_variance_figs.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
FIG = ROOT / "docs/figures/bv"
FINAL = "dl-mtl-cafebert-rnn-sal17chunk-h256-s42"
TIE = 0.008  # tie threshold of §4.1
INK, ACCENT, MUTED, GRID = "#0E6B5B", "#9E5C22", "#54625E", "#D9DEDC"
ENC = {"phobert": "PhoBERT", "cafebert": "CafeBERT", "xlmr": "XLM-R",
       "visobert": "ViSoBERT", "bamibert": "BamiBERT"}


def vn(nd: int):
    return FuncFormatter(lambda x, _: f"{x:.{nd}f}".replace(".", ","))


def style(ax, xlabel: str, ylabel: str) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print(FIG / name)


def curve(ep, y, key_ep, ylabel, nd, name, note, nd_note) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(ep, y, color=INK, linewidth=1.6)
    ax.axvline(key_ep, color=ACCENT, linewidth=1, linestyle="--")
    yk = y[key_ep - 1]
    late = key_ep > 0.7 * len(ep)  # keep the note inside the plot near the right edge
    ax.plot([key_ep], [yk], "o", color=ACCENT, markersize=6)
    ax.annotate(note.format(e=key_ep, v=f"{yk:.{nd_note}f}".replace(".", ",")), (key_ep, yk),
                xytext=(-10, -6) if late else (8, 8), textcoords="offset points", fontsize=8, color=MUTED,
                ha="right" if late else "left", va="top" if late else "baseline")
    if late:  # room under the curve for the note
        span = max(y) - min(y)
        ax.set_ylim(min(y) - 0.12 * span, max(y) + 0.04 * span)
    ax.yaxis.set_major_formatter(vn(nd))
    ax.set_xlim(1, len(ep))
    style(ax, "Epoch", ylabel)
    save(fig, name)


def label(family: str) -> str:
    task, enc = re.match(r"dl-(cat|mtl|sal)-([a-z]+)-", family).groups()
    kind = {"cat": "phân loại", "mtl": "đa nhiệm", "sal": "lương"}[task]
    extra = re.search(r"-t24(\w+)$", family)
    return f"{ENC[enc]} {kind}" + (f" ({extra.group(1).upper()})" if extra else "")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    h = [json.loads(l) for l in (ART / FINAL / "history.jsonl").open()]
    ep = [r["epoch"] for r in h]
    f1 = [r["val_macro_f1"] for r in h]
    best_cat = f1.index(max(f1)) + 1
    mae = [r["val_mae_trieu"] for r in h]
    best_sal = mae.index(min(mae)) + 1

    curve(ep, [r["train_loss_cat"] for r in h], best_cat, "Mất mát phân loại (train)", 2,
          "bv-01a-mat-mat-train.png", "epoch {e}: {v}", 3)
    curve(ep, f1, best_cat, "Macro-F1 (dev)", 2, "bv-01b-macro-f1-dev.png",
          "tốt nhất, epoch {e}: {v}", 4)
    curve(ep, mae, best_sal, "MAE lương (dev, triệu đồng)", 2, "bv-01c-mae-dev.png",
          "tốt nhất, epoch {e}: {v}", 3)

    v = json.loads((ART / "eda/variance-v3.json").read_text())
    sp = sorted(((label(k), x["sd"]) for k, x in v["seed_spread"].items()
                 if x["metric"] == "f1_macro"), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ys = range(len(sp))
    ax.hlines(ys, 0, [s for _, s in sp], color=GRID, linewidth=1)
    ax.plot([s for _, s in sp], ys, "o", color=INK, markersize=6)
    ax.axvline(TIE, color=ACCENT, linewidth=1, linestyle="--")
    ax.text(TIE, len(sp) - 0.4, " ngưỡng hòa 0,008", color=ACCENT, fontsize=8, va="bottom")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([n for n, _ in sp], fontsize=8)
    ax.set_xlim(0, 0.009)
    ax.set_ylim(-0.6, len(sp) + 0.2)
    ax.xaxis.set_major_formatter(vn(3))
    style(ax, "Độ lệch chuẩn macro-F1 giữa 5 hạt giống (dev)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    save(fig, "bv-02-dao-dong-hat-giong.png")

    drops = v["best_vs_last"]
    groups = [("Đầu Dense", [d["drop"] for k, d in drops.items() if "-dense-" in k]),
              ("Đầu RNN", [d["drop"] for k, d in drops.items() if "-rnn-" in k])]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for i, (name, xs) in enumerate(groups):
        xs = sorted(xs)
        jitter = [((j % 5) - 2) * 0.06 for j in range(len(xs))]
        ax.plot(xs, [i + t for t in jitter], "o", color=INK, alpha=0.55, markersize=5,
                markeredgewidth=0)
        med = xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2
        ax.vlines(med, i - 0.25, i + 0.25, color=ACCENT, linewidth=2)
        ax.text(med, i + 0.3, f"trung vị {med:.4f}".replace(".", ","), color=MUTED,
                fontsize=8, ha="center", va="bottom")
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{n}\n({len(x)} lần chạy)" for n, x in groups], fontsize=8)
    ax.set_ylim(-0.5, 1.7)
    ax.xaxis.set_major_formatter(vn(3))
    style(ax, "Mức giảm macro-F1 từ epoch tốt nhất tới epoch cuối (dev)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    save(fig, "bv-03-giam-sau-epoch-tot-nhat.png")


if __name__ == "__main__":
    main()
