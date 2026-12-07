"""Vẽ 6 hình công thức cho mục 2.3 (bản gọn).

Mỗi dòng vẽ thành một ảnh riêng rồi xếp chồng, căn trái, khoảng cách cố định,
để phân số cao không đè lên dòng khác. Cùng cỡ chữ và dpi cho mọi hình.
"""
import io
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["font.family"] = "STIXGeneral"
OUT, FS, DPI, GAP, PAD = sys.argv[1], 16, 300, 50, 15

F = {
    "2-2-cross-entropy": [r"$\ell = -\ln p_{t}$"],
    "2-3-trong-so-lop": [
        r"$u_c = \dfrac{1-\beta}{1-\beta^{\,n_c}}$",
        r"$w_c = \dfrac{u_c}{\bar{u}},\qquad \bar{u} = \dfrac{1}{N}\sum_{j=1}^{K} n_j\,u_j$",
    ],
    "2-4-lam-min-nhan": [r"$q_c = (1-\varepsilon)\,\mathbb{1}(c = t) + \dfrac{\varepsilon}{K}$"],
    "2-5-logarit": [r"$z = \ln(1 + y)$"],
    "2-6-smoothl1": [
        r"$\rho(e) = \dfrac{e^{2}}{2\delta},\qquad\quad |e| < \delta$",
        r"$\rho(e) = |e| - \dfrac{\delta}{2},\qquad |e| \geq \delta$",
        r"$e = \hat{z} - z$",
    ],
    "2-7-trong-so-khoang-luong": [
        r"$v_b = \dfrac{1-\beta}{1-\beta^{\,m_b}}$",
        r"$a_b = \dfrac{v_b}{\bar{v}},\qquad \bar{v} = \dfrac{1}{N}\sum_{k=1}^{7} m_k\,v_k$",
    ],
}


def render(s):
    fig = plt.figure(figsize=(8, 2))
    fig.text(0, 0.5, s, fontsize=FS, va="center")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return Image.open(buf).convert("RGB")


for name, lines in F.items():
    ims = [render(s) for s in lines]
    w = max(i.width for i in ims) + 2 * PAD
    h = sum(i.height for i in ims) + GAP * (len(ims) - 1) + 2 * PAD
    out = Image.new("RGB", (w, h), "white")
    y = PAD
    for i in ims:
        out.paste(i, (PAD, y))
        y += i.height + GAP
    out.save(f"{OUT}/cong-thuc-{name}.png", dpi=(DPI, DPI))
    print(name, out.size)
