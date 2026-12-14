"""Vẽ 5 hình công thức (2.2)–(2.6) cho mục 2.3 bản "bình dân".

Mỗi dòng vẽ thành một ảnh riêng rồi xếp chồng, căn trái; cột điều kiện (với…, khi…) thẳng hàng; để phân số cao không đè
lên dòng khác. Chữ tiếng Việt và số thập phân đặt ngoài $...$ để giữ dấu phẩy thập
phân và dấu tiếng Việt. Chạy: .venv/bin/python ve_cong_thuc.py <thư mục ra>
"""
import io
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["font.family"] = "Times New Roman"  # có đủ dấu tiếng Việt; phần $...$ vẫn dùng STIX
OUT, FS, DPI, GAP, PAD = sys.argv[1], 16, 300, 50, 15

F = {
    "2-2-cross-entropy": [r"$\mathrm{CE} = -\ln p$"],
    "2-3-trong-so-lop": [r"$w \;\propto\; \dfrac{1-\beta}{1-\beta^{\,n}},\qquad \beta = $0,999"],
    "2-4-lam-min-nhan": [
        (r"$q = 1 - \varepsilon + \dfrac{\varepsilon}{16}$", "với ngành ghi trên tin"),
        (r"$q = \dfrac{\varepsilon}{16}$", r"với mỗi ngành khác,   $\varepsilon = $0,05"),
    ],
    "2-5-logarit": [r"$y = \ln(1 + $lương$)$"],
    "2-6-smoothl1": [
        (r"$\mathrm{SmoothL1}(d) = \dfrac{d^{2}}{2\delta}$", r"khi $|d| < \delta$"),
        (r"$\mathrm{SmoothL1}(d) = |d| - \dfrac{\delta}{2}$", r"khi $|d| \geq \delta$,   $\delta = $0,1"),
    ],
}


def render(s):
    fig = plt.figure(figsize=(9, 2))
    fig.text(0, 0.5, s, fontsize=FS, va="center")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return Image.open(buf).convert("RGB")


COL = 60  # khoảng trống giữa vế công thức và cột điều kiện


def row(line, x_cond):
    if isinstance(line, str):
        return render(line)
    left, cond = render(line[0]), render(line[1])
    h = max(left.height, cond.height)
    im = Image.new("RGB", (x_cond + cond.width, h), "white")
    im.paste(left, (0, (h - left.height) // 2))
    im.paste(cond, (x_cond, (h - cond.height) // 2))
    return im


for name, lines in F.items():
    # Dòng có điều kiện: cột điều kiện thẳng hàng, bắt đầu sau vế trái dài nhất.
    x_cond = max((render(l[0]).width for l in lines if isinstance(l, tuple)), default=0) + COL
    ims = [row(l, x_cond) for l in lines]
    w = max(i.width for i in ims) + 2 * PAD
    h = sum(i.height for i in ims) + GAP * (len(ims) - 1) + 2 * PAD
    out = Image.new("RGB", (w, h), "white")
    y = PAD
    for i in ims:
        out.paste(i, (PAD, y))
        y += i.height + GAP
    out.save(f"{OUT}/cong-thuc-{name}.png", dpi=(DPI, DPI))
    print(name, out.size)
