"""Vẽ Hình 4.1 (đầu Dense: đơn nhiệm bên trái, đa nhiệm bên phải).

Kích thước lấy từ `src/vietjobs/dl/heads.py` (DenseHead, MultiTaskHead) và
`artifacts/dl-*-cafebert-dense-sal17chunk-s42/config.json` (hidden 256, dropout 0,3).
Chạy: .venv/bin/python scripts/ve_so_do_dense.py  ->  docs/figures/08-dense.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]
INK, LINE, FROZEN, SHARED = "#141F1D", "#54625E", "#EFF3F1", "#F7F9F8"

fig, ax = plt.subplots(figsize=(6.5, 4.9))
ax.set_xlim(0, 100)
ax.set_ylim(28, 100)
ax.axis("off")


def box(x, y, w, h, text, fill="#FFFFFF", bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec=LINE, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=INK,
            linespacing=1.3, weight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=10, color=LINE, lw=1.1))


# Phần đầu vào chung cho cả hai cột
box(50, 95, 80, 7, "Vectơ của tin: trung bình vectơ mọi token, mọi đoạn\n"
    "1024 chiều (CafeBERT), 768 chiều (bốn bộ mã hóa còn lại)", fill=FROZEN)
arrow(50, 91.3, 50, 87.5)
box(50, 84.5, 76, 5, "Chuẩn hóa mỗi chiều theo trung bình và độ lệch chuẩn của train")
arrow(42, 81.8, 25, 79)
arrow(58, 81.8, 75, 79)

ax.text(25, 76.5, "(a) Đơn nhiệm", ha="center", fontsize=9.5, weight="bold", color=INK)
ax.text(75, 76.5, "(b) Đa nhiệm", ha="center", fontsize=9.5, weight="bold", color=INK)

# (a) đơn nhiệm
ys = [67, 56, 45, 34]
labels = ["LayerNorm", "Kết nối đầy đủ 256 nút\nGELU, dropout 0,3",
          "Kết nối đầy đủ 128 nút\nGELU, dropout 0,3",
          "Lớp ra: 16 giá trị (ngành)\nhoặc 1 giá trị (log1p lương)"]
for i, (y, t) in enumerate(zip(ys, labels)):
    box(25, y, 40, 7, t)
    if i:
        arrow(25, ys[i - 1] - 3.7, 25, y + 3.7)

# (b) đa nhiệm: phần chung rồi tách hai nhánh
ax.add_patch(FancyBboxPatch((53, 50.5), 44, 22.5, boxstyle="round,pad=0.4,rounding_size=1.5",
                            fc=SHARED, ec="#C3CFCB", lw=1.0, ls="--"))
ax.text(54.5, 72.6, "Phần dùng chung", fontsize=8.5, color=LINE, va="top", style="italic")
box(75, 65, 38, 5, "LayerNorm")
arrow(75, 62.2, 75, 59.3)
box(75, 55.5, 38, 7, "Kết nối đầy đủ 256 nút\nGELU, dropout 0,3")
arrow(70, 51.8, 63.5, 48.7)
arrow(80, 51.8, 86.5, 48.7)
for x, out in ((63.5, "Lớp ra ngành\n16 giá trị"), (86.5, "Lớp ra lương\n1 giá trị")):
    box(x, 44.5, 21, 7, "Kết nối 128 nút\nGELU, dropout 0,3")
    arrow(x, 40.8, x, 37.7)
    box(x, 34, 21, 7, out)

fig.savefig("docs/figures/08-dense.png", dpi=200, bbox_inches="tight", facecolor="white")
