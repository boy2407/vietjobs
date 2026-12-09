"""Dựng công thức (4.1)–(4.5) của mục 4.1 thành ảnh PNG, kiểu chữ giống Times.

Google Docs API không tạo được đối tượng phương trình, nên mỗi công thức là một ảnh
rộng bằng khổ chữ (6,3 inch): công thức ở giữa, số thứ tự sát lề phải.
Chạy: .venv/bin/python scripts/ve_cong_thuc.py  ->  docs/figures/cong-thuc/4-N.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

FORMULAS = {
    "4-1": r"$P_c=\dfrac{TP_c}{TP_c+FP_c},\qquad R_c=\dfrac{TP_c}{TP_c+FN_c},"
           r"\qquad F1_c=\dfrac{2\,P_c\,R_c}{P_c+R_c}$",
    "4-2": r"$\mathrm{macro\text{-}F1}=\dfrac{1}{K}\;\sum_{c=1}^{K}\,F1_c$",
    "4-3": r"$\mathrm{MAE}=\dfrac{1}{n}\;\sum_{i=1}^{n}\left|\,y_i-\hat{y}_i\,\right|$",
    "4-4": r"$\mathrm{RMSE}=\sqrt{\dfrac{1}{n}\;\sum_{i=1}^{n}\left(y_i-\hat{y}_i\right)^2}$",
    "4-5": r"$R^2=1-\dfrac{\sum_{i=1}^{n}\left(z_i-\hat{z}_i\right)^2}"
           r"{\sum_{i=1}^{n}\left(z_i-\bar{z}\right)^2}$",
}

for name, tex in FORMULAS.items():
    fig = plt.figure(figsize=(6.3, 1.35 if name == "4-5" else 0.8))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=13)
    fig.text(0.995, 0.5, f"({name.replace('-', '.')})", ha="right", va="center", fontsize=13)
    fig.savefig(f"docs/figures/cong-thuc/{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
