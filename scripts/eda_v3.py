"""Phân tích mô tả trên bộ dữ liệu đã làm sạch (splits-sal17-11c, train+dev+test).

Rule 8 (2026-11-30): số mô tả đo trên hợp ba tập của lược đồ v3, 30.279 tin.
Dùng lại các hàm đo và cách vẽ của ``analyze_data.py``; chỉ đổi nguồn dữ liệu và
thêm ba phép đo cho mục 3.3: lương theo ngành, lương theo kinh nghiệm, từ đặc trưng
của tiêu đề theo ngành. Chỉ đọc; không con số nào ở đây dùng để chọn mô hình.

    .venv/bin/python scripts/eda_v3.py

Ghi ra:
    artifacts/eda/eda-v3.json
    docs/figures/eda/eda-v3-*.png
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_data as A  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/processed/splits-sal17-11c"
OUT_JSON = ROOT / "artifacts/eda/eda-v3.json"
FIG = A.FIG_DIR
# Chuỗi 11 cột mà mô hình chốt đọc (requirements_masked đã nối tám trường phụ).
INPUT = ("job_title_masked", "description_masked", "requirements_masked")
# Nhóm kinh nghiệm theo số tháng yêu cầu; nhãn hiển thị bằng chữ.
EXP_BINS = [(-1, 0, "Không yêu cầu"), (0, 11, "Dưới 1 năm"), (11, 12, "1 năm"),
            (12, 24, "2 năm"), (24, 36, "3 năm"), (36, 1e9, "Trên 3 năm")]
TOP_WORDS = 6
MIN_DOCS = 20


def load() -> pd.DataFrame:
    cols = list(INPUT) + ["job_title_seg", "category", "salary_mid", "experience_months"]
    parts = []
    for split in ("train", "dev", "test"):
        d = pd.read_csv(SPLITS / f"{split}.csv", dtype=str, keep_default_na=False, usecols=cols)
        d["split"] = split
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["salary_mid"] = df["salary_mid"].astype(float)
    df["experience_months"] = pd.to_numeric(df["experience_months"], errors="coerce")
    joined = df[INPUT[0]].str.cat([df[c] for c in INPUT[1:]], sep=" . ")
    df["text_words"] = joined.str.split().map(len)
    return df


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cat, g in df.groupby("category"):
        s = g["salary_mid"]
        rows.append({"category": cat, "n": int(len(g)), "share": len(g) / len(df),
                     "median": float(s.median()), "p25": A.q(s, 0.25), "p75": A.q(s, 0.75),
                     "mean": float(s.mean()), "median_text_words": float(g["text_words"].median())})
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def by_experience(df: pd.DataFrame) -> dict:
    from scipy import stats

    rows = []
    for lo, hi, label in EXP_BINS:
        g = df[(df["experience_months"] > lo) & (df["experience_months"] <= hi)]
        s = g["salary_mid"]
        rows.append({"group": label, "n": int(len(g)), "median": float(s.median()),
                     "p25": A.q(s, 0.25), "p75": A.q(s, 0.75)})
    # eta² của log-lương theo sáu nhóm kinh nghiệm, cùng cách tính với ngành.
    y = np.log1p(df["salary_mid"].to_numpy())
    grp = pd.cut(df["experience_months"], [b[0] for b in EXP_BINS] + [EXP_BINS[-1][1]])
    ss_b = sum(len(g) * (np.log1p(g).mean() - y.mean()) ** 2
               for _, g in df["salary_mid"].groupby(grp, observed=True))
    eta2 = float(ss_b / ((y - y.mean()) ** 2).sum())
    ok = df["experience_months"].notna()
    rho, p = stats.spearmanr(df.loc[ok, "experience_months"], df.loc[ok, "salary_mid"])
    return {"groups": rows, "n_missing": int((~ok).sum()),
            "spearman_rho": float(rho), "spearman_p": float(p),
            "eta_squared_log": eta2}


WORD = re.compile(r"[^\W\d_](?:[^\W\d]|_)*", re.UNICODE)


def title_keywords(df: pd.DataFrame) -> dict:
    """Từ đặc trưng của tiêu đề mỗi ngành.

    Điểm của một từ = tỷ lệ tin trong ngành có từ đó trong tiêu đề, trừ tỷ lệ ấy ở
    các ngành còn lại. Từ phải có trong ít nhất MIN_DOCS tiêu đề của ngành.
    """
    docs = df["job_title_seg"].str.lower().map(lambda t: set(WORD.findall(t)) - {"salary"})
    total = Counter(w for s in docs for w in s)
    out = {}
    for cat in df["category"].unique():
        m = (df["category"] == cat).to_numpy()
        n_in, n_out = int(m.sum()), int((~m).sum())
        inside = Counter(w for s in docs[m] for w in s)
        scored = []
        for w, c in inside.items():
            if c < MIN_DOCS:
                continue
            r_in, r_out = c / n_in, (total[w] - c) / n_out
            scored.append((r_in - r_out, w, r_in, r_out))
        scored.sort(reverse=True)
        out[cat] = [{"word": w, "share_in": r_in, "share_out": r_out}
                    for _, w, r_in, r_out in scored[:TOP_WORDS]]
    return out


# Tên ngành hiển thị trên hình, viết như Bảng 4.12 của báo cáo.
NAME = {
    "công_nghệ_thông_tin_kỹ_thuật_số": "Công nghệ thông tin – kỹ thuật số",
    "du_lịch_nhà_hàng_khách_sạn_dịch_vụ": "Du lịch – nhà hàng – khách sạn",
    "giáo_dục_đào_tạo_nghiên_cứu": "Giáo dục – đào tạo – nghiên cứu",
    "kinh_doanh_bán_hàng_chăm_sóc_khách_hàng": "Kinh doanh – bán hàng – chăm sóc khách hàng",
    "kỹ_thuật_điện_điện_tử_viễn_thông": "Kỹ thuật điện – điện tử – viễn thông",
    "logistics_vận_tải_chuỗi_cung_ứng": "Logistics – vận tải – chuỗi cung ứng",
    "marketing_truyền_thông_quảng_cáo_nội_dung": "Marketing – truyền thông – quảng cáo",
    "ngôn_ngữ_dịch_thuật": "Ngôn ngữ – dịch thuật",
    "nhân_sự_hành_chính_pháp_chế_tư_vấn": "Nhân sự – hành chính – pháp chế",
    "nhóm_nghề_khác": "Nhóm nghề khác",
    "nông_nghiệp_năng_lượng_môi_trường": "Nông nghiệp – năng lượng – môi trường",
    "sản_xuất_lao_động_phổ_thông_cơ_khí": "Sản xuất – lao động phổ thông – cơ khí",
    "thiết_kế_nghệ_thuật_giải_trí_truyền_hình_báo_chí": "Thiết kế – nghệ thuật – giải trí",
    "tài_chính_kế_toán_ngân_hàng_bảo_hiểm": "Tài chính – kế toán – ngân hàng",
    "xây_dựng_kiến_trúc_bất_động_sản": "Xây dựng – kiến trúc – bất động sản",
    "y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học": "Y tế – dược – chăm sóc sức khỏe",
}


def label(cat: str) -> str:
    return NAME[cat]


def figures(df: pd.DataFrame, cats: pd.DataFrame, exp: dict) -> list[str]:
    mpl, plt = A._setup()
    out = []

    # Lệch lớp.
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    c = cats.iloc[::-1]
    ax.barh([label(x) for x in c["category"]], c["n"], color=A.INK)
    for y, v in enumerate(c["n"]):
        ax.text(v + 40, y, f"{v:,}".replace(",", "."), va="center", fontsize=9, color=A.MUTED)
    ax.set_xlabel("Số tin")
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlim(0, c["n"].max() * 1.13)  # chừa chỗ cho số của thanh dài nhất
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    fig.tight_layout()
    p = FIG / "eda-v3-01-lech-lop.png"; fig.savefig(p, dpi=200); plt.close(fig); out.append(str(p))

    # Phân bố lương: thang thô và sau log1p, mỗi hình một tệp (Rule 9).
    s = df["salary_mid"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(s.clip(upper=80), bins=80, color=A.INK)
    ax.set_xlabel("Lương (triệu đồng/tháng, cắt hiển thị ở 80)"); ax.set_ylabel("Số tin")
    fig.tight_layout()
    p = FIG / "eda-v3-02a-luong-thang-tho.png"; fig.savefig(p, dpi=200); plt.close(fig); out.append(str(p))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(np.log1p(s), bins=80, color=A.ACCENT)
    ax.set_xlabel("log1p(lương)"); ax.set_ylabel("Số tin")
    fig.tight_layout()
    p = FIG / "eda-v3-02b-luong-log1p.png"; fig.savefig(p, dpi=200); plt.close(fig); out.append(str(p))

    # Lương theo ngành, xếp theo trung vị.
    order = cats.sort_values("median")["category"].tolist()
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    ax.boxplot([df.loc[df["category"] == k, "salary_mid"] for k in order], orientation="horizontal",
               showfliers=False, widths=0.6, medianprops={"color": A.ACCENT})
    ax.set_yticklabels([label(k) for k in order], fontsize=9)
    ax.set_xlabel("Lương (triệu đồng/tháng)")
    fig.tight_layout()
    p = FIG / "eda-v3-03-luong-theo-nganh.png"; fig.savefig(p, dpi=200); plt.close(fig); out.append(str(p))

    # Lương theo kinh nghiệm.
    groups = [g for g in exp["groups"]]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    data = []
    for lo, hi, lab in EXP_BINS:
        data.append(df.loc[(df["experience_months"] > lo) & (df["experience_months"] <= hi), "salary_mid"])
    ax.boxplot(data, showfliers=False, widths=0.6, medianprops={"color": A.ACCENT})
    ax.set_xticklabels([f"{g['group']}\n({g['n']:,} tin)".replace(",", ".") for g in groups], fontsize=7)
    ax.set_ylabel("Lương (triệu đồng/tháng)")
    fig.tight_layout()
    p = FIG / "eda-v3-04-luong-theo-kinh-nghiem.png"; fig.savefig(p, dpi=200); plt.close(fig); out.append(str(p))
    return out


def main() -> None:
    df = load()
    cats = by_category(df)
    counts = cats["n"].to_numpy()
    var = A.variance_split(df.assign(salary_disclosed=1))
    exp = by_experience(df)
    summary = {
        "scope": "bộ dữ liệu đã làm sạch: train+dev+test của splits-sal17-11c",
        "n_rows": int(len(df)), "n_by_split": df["split"].value_counts().to_dict(),
        "classes": {"imbalance_ratio": float(counts.max() / counts.min()),
                    "top4_share": float(counts[:4].sum() / len(df)),
                    "bottom4_share": float(counts[-4:].sum() / len(df)),
                    "gini": A.gini(counts)},
        "salary": A.describe_salary(df["salary_mid"]),
        "salary_by_category": cats.to_dict("records"),
        "variance": var,
        "salary_by_experience": exp,
        "title_keywords": title_keywords(df),
    }
    summary["figures"] = figures(df, cats, exp)
    OUT_JSON.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {OUT_JSON}")


if __name__ == "__main__":
    main()
