"""Vẽ Hình 4.1 (mô hình chốt: CafeBERT đóng băng, thân RNN chung, hai đầu ra).

Kích thước lấy từ `src/vietjobs/dl/heads.py` (MultiTaskRnn) và
`artifacts/dl-mtl-cafebert-rnn-sal17chunk-h256-s42/config.json`.
Chạy: .venv/bin/python scripts/ve_so_do_mtl.py  ->  docs/figures/07-mtl-rnn.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]
INK, LINE, FROZEN, SHARED = "#141F1D", "#54625E", "#EFF3F1", "#F7F9F8"

fig, ax = plt.subplots(figsize=(6.5, 9.0))
ax.set_xlim(0, 100)
ax.set_ylim(-4, 132)
ax.axis("off")


def box(x, y, w, h, title, body="", fill="#FFFFFF"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec=LINE, lw=1.2))
    text = title if not body else f"{title}\n{body}"
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, color=INK,
            linespacing=1.35)


def arrow(x1, y1, x2, y2, label=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=LINE, lw=1.1))
    if label:
        ax.text((x1 + x2) / 2 + 1.5, (y1 + y2) / 2, label, fontsize=8.5,
                color=LINE, va="center", ha="left", style="italic")


# Đầu vào và bộ mã hóa
box(50, 126, 64, 7, "Tin tuyển dụng", "chuỗi 11 cột đã che lương")
arrow(50, 122.3, 50, 117.7)
box(50, 111, 70, 11, "CafeBERT (đóng băng, không huấn luyện)",
    "chia đoạn 512 token, nối các đoạn theo thứ tự\n"
    "vectơ mỗi token = trung bình bốn lớp ẩn cuối", fill=FROZEN)
arrow(50, 105.3, 50, 100.4, "dãy T token × 1024 chiều")

# Thân RNN dùng chung
ax.add_patch(FancyBboxPatch((4, 36.5), 92, 62.5, boxstyle="round,pad=0.4,rounding_size=1.5",
                            fc=SHARED, ec="#C3CFCB", lw=1.0, ls="--"))
ax.text(6, 97, "Thân RNN dùng chung", fontsize=9.5, color=LINE, weight="bold", va="top")
box(50, 91, 46, 6, "SpatialDropout 0,2")
arrow(43, 87.8, 28, 82.7)
arrow(57, 87.8, 72, 82.7)
for x, name in ((28, "BiGRU"), (72, "BiLSTM")):
    box(x, 79, 36, 6.5, name, "256 nút ẩn mỗi chiều")
    arrow(x, 75.5, x, 71.2)
    box(x, 67.5, 36, 6.5, "Tích chập một chiều", "cửa sổ 3, 64 kênh, GELU")
    arrow(x, 64, x, 59.7)
    box(x, 56, 36, 6.5, "Gộp trung bình và gộp cực đại", "bỏ qua phần đệm → 128 chiều")
arrow(28, 52.5, 45, 44.8)
arrow(72, 52.5, 55, 44.8)
box(50, 41, 40, 6, "Ghép bốn vectơ gộp → 256 chiều")

# Hai đầu ra
arrow(42, 37.8, 27, 31.4)
arrow(58, 37.8, 73, 31.4)
for x, name, out in ((27, "Đầu ngành", "16 giá trị (16 nhóm ngành)"),
                     (73, "Đầu lương", "1 giá trị (log1p của lương)")):
    box(x, 23, 42, 16, name,
        "LayerNorm\nkết nối đầy đủ 256 nút, GELU\ndropout 0,3\n" + out)
arrow(27, 14.6, 27, 9.8)
arrow(73, 14.6, 73, 9.8)
box(27, 6.3, 42, 6, "Cross-entropy", "trọng số lớp, làm mịn nhãn 0,05")
box(73, 6.3, 42, 6, "SmoothL1 (β = 0,1)", "trọng số theo khoảng lương")
ax.text(50, -2.5, "L = CE(ngành) + 5 · SmoothL1(lương)   (công thức 2.1)",
        ha="center", fontsize=9.5, color=INK)

fig.savefig("docs/figures/07-mtl-rnn.png", dpi=200, bbox_inches="tight",
            facecolor="white")
