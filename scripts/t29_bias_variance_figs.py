"""T29 — hình độ lệch và phương sai cho mục 4.8.3, mỗi hình một PNG (Rule 9).

Đọc `artifacts/eda/bias-variance-v3.json` (từ `t29_bias_variance.py`); ghi `docs/figures/bv/`.

    .venv/bin/python scripts/t29_bias_variance_figs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/figures/bv"
INK, ACCENT, MUTED, GRID, LIGHT = "#0E6B5B", "#9E5C22", "#54625E", "#D9DEDC", "#8FC1B5"
MODELS = ["Mô hình chốt\n(thân RNN, 4,9 triệu tham số)", "Thân Dense, 5 lần chạy\n(0,33 triệu tham số)"]


def vn(x: float, nd: int) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def style(ax, ylabel: str) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 1)))


def bars(ax, train, dev, sd_train, sd_dev, nd):
    x = [0, 1]
    w = 0.32
    b1 = ax.bar([i - w / 2 for i in x], train, w, color=LIGHT, label="train")
    b2 = ax.bar([i + w / 2 for i in x], dev, w, color=INK, label="dev")
    # chỉ thân Dense có 5 lần chạy: thanh sai số ± độ lệch chuẩn ở cột thứ hai
    ax.errorbar([1 - w / 2, 1 + w / 2], [train[1], dev[1]], yerr=[sd_train[1], sd_dev[1]],
                fmt="none", ecolor=MUTED, elinewidth=0.8, capsize=3)
    for b, v in list(zip(b1, train)) + list(zip(b2, dev)):
        ax.text(b.get_x() + b.get_width() / 2, v / 2, vn(v, nd), ha="center", va="center",
                fontsize=8, color="white" if b in b2 else INK)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=8, color=MUTED)
    return w


def main() -> None:
    d = json.loads((ROOT / "artifacts/eda/bias-variance-v3.json").read_text(encoding="utf-8"))
    f, m = d["final"], d["dense"]["mean_sd"]
    ref = d["reference_f1_train"]

    # (a) ngành: mốc tham chiếu → train (độ lệch) → dev (phương sai)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    tr, dv = [f["f1_train"], m["f1_train"]["mean"]], [f["f1_dev"], m["f1_dev"]["mean"]]
    w = bars(ax, tr, dv, [0, m["f1_train"]["sd"]], [0, m["f1_dev"]["sd"]], 4)
    ax.axhline(ref, color=ACCENT, linestyle="--", linewidth=1)
    ax.text(1.55, ref, f"mốc tham chiếu {vn(ref, 4)}", color=ACCENT, fontsize=8, va="bottom", ha="right")
    for i in (0, 1):
        xb = i - w / 2
        ax.annotate("", (xb, tr[i]), (xb, ref), arrowprops={"arrowstyle": "<->", "color": ACCENT, "lw": 0.9})
        ax.text(xb - 0.03, (tr[i] + ref) / 2, f"độ lệch\n{vn(ref - tr[i], 4)}", fontsize=7.5,
                color=ACCENT, ha="right", va="center")
        xd = i + w / 2
        ax.annotate("", (xd + w / 2 + 0.02, dv[i]), (xd + w / 2 + 0.02, tr[i]),
                    arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.9})
        ax.text(xd + w / 2 + 0.05, (tr[i] + dv[i]) / 2, f"phương sai\n{vn(tr[i] - dv[i], 4)}", fontsize=7.5,
                color=INK, ha="left", va="center")
    ax.set_ylim(0, 0.9)
    ax.set_xlim(-0.75, 1.6)
    style(ax, "macro-F1")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "bv-04a-do-lech-phuong-sai-nganh.png", dpi=200)
    plt.close(fig)

    # (b) lương: MAE train → dev (phương sai)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    tr, dv = [f["mae_train"], m["mae_train"]["mean"]], [f["mae_dev"], m["mae_dev"]["mean"]]
    w = bars(ax, tr, dv, [0, m["mae_train"]["sd"]], [0, m["mae_dev"]["sd"]], 3)
    for i in (0, 1):
        xd = i + w / 2
        ax.annotate("", (xd + w / 2 + 0.02, dv[i]), (xd + w / 2 + 0.02, tr[i]),
                    arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.9})
        ax.text(xd + w / 2 + 0.05, (tr[i] + dv[i]) / 2, f"phương sai\n{vn(dv[i] - tr[i], 3)}", fontsize=7.5,
                color=INK, ha="left", va="center")
    ax.set_xlim(-0.6, 1.6)
    style(ax, "MAE (triệu đồng)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "bv-04b-phuong-sai-luong.png", dpi=200)
    plt.close(fig)
    print(FIG / "bv-04a-do-lech-phuong-sai-nganh.png", FIG / "bv-04b-phuong-sai-luong.png")


if __name__ == "__main__":
    main()
