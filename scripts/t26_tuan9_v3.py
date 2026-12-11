"""T26 (Tuần 9 - V3): số và hình cho ba yêu cầu Tuần 9, làm lại trên dữ liệu sạch v3.

1. 1k ext37k vs dev — run MTL RNN chia đoạn CafeBERT (cần `t26_ext37k_1k_v3.py` chạy trước).
2. `nhóm_nghề_khác` trên dev bị dự đoán thành gì.
3. Tin lương ≥ 100 triệu trên toàn bộ dữ liệu sạch (train+dev+test, Rule 8 từ 2026-11-30).
   Chỉ thống kê nhãn, không dự đoán nào trên `test`.

    .venv/bin/python scripts/t26_tuan9_v3.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vietjobs import config as C, evaluate as E  # noqa: E402
from plot_ext37k_1k import cm, short  # noqa: E402

# Mặc định là bản h100 của Tuần 9 – V3; T29 truyền run chốt và thư mục hình mới qua dòng lệnh.
RUN = sys.argv[1] if len(sys.argv) > 1 else "dl-mtl-cafebert-rnn-sal17chunk-s42"
SPLITS = C.ROOT / "data" / "processed" / "splits-sal17-11c"
FIG = C.ROOT / "docs" / "figures" / (sys.argv[2] if len(sys.argv) > 2 else "t26")
OUT = C.ARTIFACT_DIR / RUN / "external_37k" / "sample1k"
BANDS = [0, 10, 20, 30, np.inf]
OTHER = "nhóm_nghề_khác"


def vn(x: float, d: int = 2) -> str:
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def sal_block(y: np.ndarray, p: np.ndarray) -> dict:
    m = E.regression_metrics(np.log1p(y), np.log1p(p))
    m["within_20pct"] = float(np.mean(np.abs(p - y) <= 0.2 * y))
    m["bias_trieu"] = float(np.mean(p - y))
    m["by_band"] = {f"{lo}-{hi}": {"n": int(s.sum()), "mae": float(np.abs(p[s] - y[s]).mean()),
                                   "bias": float((p[s] - y[s]).mean())}
                    for lo, hi in zip(BANDS, BANDS[1:]) if (s := (y >= lo) & (y < hi)).any()}
    return m


def sal_line(y, p, scope, path):
    o = np.argsort(y, kind="stable")
    x = np.arange(len(y))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(x, p[o], s=4, alpha=0.4, color="tab:orange", label="Dự báo của mô hình")
    ax.plot(x, y[o], color="tab:blue", lw=1.5, label="Lương thật của tin")
    ax.set_yscale("log")
    ax.set_xlabel("Tin tuyển dụng (sắp xếp theo lương thật tăng dần)")
    ax.set_ylabel("Lương (triệu đồng/tháng, thang log)")
    ax.set_title(f"Lương thật và dự báo — CafeBERT MTL-RNN, {scope} n={vn(len(y), 0)}, "
                 f"MAE={vn(np.abs(p - y).mean())}", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def band_bars(ext: dict, dev: dict, key: str, ylabel: str, title: str, path):
    names = list(dev["by_band"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 4))
    for off, (lab, r, col) in zip((-0.2, 0.2), (("Ext37K 1k", ext, "tab:orange"), ("dev", dev, "tab:blue"))):
        v = [r["by_band"].get(b, {}).get(key, np.nan) for b in names]
        n = [r["by_band"].get(b, {}).get("n", 0) for b in names]
        bars = ax.bar(x + off, v, 0.4, label=lab, color=col)
        for b, val, k in zip(bars, v, n):
            if not np.isnan(val):
                ax.annotate(f"{vn(val)}\n(n={k})", (b.get_x() + b.get_width() / 2, val), ha="center",
                            va="bottom" if val >= 0 else "top", fontsize=7)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x, [b.replace("-inf", "+").replace("-", "–") + " tr" for b in names])
    ax.set_xlabel("Khoảng lương thật (triệu đồng/tháng)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def part1(labels: list, dev: pd.DataFrame) -> dict:
    ext = pd.read_parquet(OUT / "predictions.parquet")
    d = dev[dev["y_true_sal"].notna()]
    res = {"run_id": RUN, "n_ext": len(ext), "n_dev": len(dev),
           "ext_cat": E.classification_metrics(ext["strict_target"].to_numpy(), ext["y_pred_cat"].to_numpy(), labels),
           "dev_cat": E.classification_metrics(dev["y_true_cat"].to_numpy(), dev["y_pred_cat"].to_numpy(), labels),
           "ext_sal": sal_block(ext["y_true_sal"].to_numpy(), ext["y_pred_sal"].to_numpy()),
           "dev_sal": sal_block(d["y_true_sal"].to_numpy(), d["y_pred_sal"].to_numpy())}
    cm(ext["strict_target"], ext["y_pred_cat"], labels, f"Ext37K mẫu {vn(len(ext), 0)} tin — CafeBERT MTL-RNN (v3)",
       FIG / "1-1-cm-ext37k-1k.png")
    cm(dev["y_true_cat"], dev["y_pred_cat"], labels, f"dev v3 — {vn(len(dev), 0)} tin — CafeBERT MTL-RNN",
       FIG / "1-2-cm-dev.png")
    sal_line(ext["y_true_sal"].to_numpy(), ext["y_pred_sal"].to_numpy(), "Ext37K 1k", FIG / "1-3-sal-line-ext37k-1k.png")
    sal_line(d["y_true_sal"].to_numpy(), d["y_pred_sal"].to_numpy(), "dev v3", FIG / "1-4-sal-line-dev.png")
    band_bars(res["ext_sal"], res["dev_sal"], "mae", "MAE (triệu đồng)", "MAE theo khoảng lương — Ext37K 1k và dev v3",
              FIG / "1-5-mae-theo-khoang.png")
    band_bars(res["ext_sal"], res["dev_sal"], "bias", "Sai lệch TB: dự báo − thật (triệu)",
              "Sai lệch theo khoảng lương (âm = đoán thấp) — Ext37K 1k và dev v3", FIG / "1-6-sai-lech-theo-khoang.png")
    (OUT / "metrics_t26.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return res


def part2(dev: pd.DataFrame, dev_csv: pd.DataFrame) -> pd.DataFrame:
    k = (dev["y_true_cat"] == OTHER).to_numpy()
    t = pd.DataFrame({"job_title": dev_csv.loc[k, "job_title"].to_numpy(),
                      "y_pred_cat": dev.loc[k, "y_pred_cat"].to_numpy(),
                      "p_max": np.stack(dev.loc[k, "proba_cat"].to_numpy()).max(1)})
    t["dung"] = t["y_pred_cat"] == OTHER
    t.to_csv(FIG / "2-nhom-khac-dev.csv", index=False)
    vc = t["y_pred_cat"].map(short).value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(vc.index, vc.to_numpy(), color=["tab:green" if i == short(OTHER) else "tab:red" for i in vc.index])
    for i, v in enumerate(vc.to_numpy()):
        ax.text(v, i, f" {v}", va="center", fontsize=8)
    ax.set_xlabel("Số tin")
    ax.set_title(f"dev v3: {k.sum()} tin nhãn `{OTHER}` được dự đoán thành gì "
                 f"(đúng {t['dung'].sum()}/{k.sum()})", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "2-1-nhom-khac-du-doan.png", dpi=150)
    plt.close(fig)
    return t


def part3() -> dict:
    full = pd.concat([pd.read_csv(SPLITS / f"{s}.csv", usecols=["category", "salary_mid"]) for s in ("train", "dev", "test")])
    h = full[full["salary_mid"] >= 100]
    q = h["salary_mid"].quantile([0.25, 0.5, 0.75])
    res = {"scope": "train+dev+test splits-sal17-11c", "n_all": len(full), "n_ge100": len(h),
           "min": float(h["salary_mid"].min()), "q1": float(q[0.25]), "median": float(q[0.5]),
           "q3": float(q[0.75]), "max": float(h["salary_mid"].max()),
           "by_category": h.groupby("category")["salary_mid"].agg(["count", "median"]).sort_values(
               "count", ascending=False).reset_index().to_dict("records")}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(h["salary_mid"].clip(upper=300), bins=40, color="tab:blue")
    for v, lab in zip(q, ("Q1", "Trung vị", "Q3")):
        ax.axvline(v, color="tab:red", ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.92, f" {lab} {vn(v, 1)}", fontsize=8, color="tab:red")
    ax.set_xlabel("Lương giữa (triệu đồng/tháng, cắt hiển thị ở 300)")
    ax.set_ylabel("Số tin")
    ax.set_title(f"Tin lương ≥ 100 triệu — dữ liệu sạch v3 ({vn(len(h), 0)}/{vn(len(full), 0)} tin)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "3-1-hist-luong-tu-100tr.png", dpi=150)
    plt.close(fig)
    g = pd.DataFrame(res["by_category"]).sort_values("count")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(g["category"].map(short), g["count"], color="tab:blue")
    for i, (c, m) in enumerate(zip(g["count"], g["median"])):
        ax.text(c, i, f" {c} (trung vị {vn(m, 1)})", va="center", fontsize=7)
    ax.set_xlabel("Số tin lương ≥ 100 triệu")
    ax.set_title("Tin lương ≥ 100 triệu theo nhóm nghề — dữ liệu sạch v3", fontsize=9)
    ax.set_xlim(0, g["count"].max() * 1.5)
    fig.tight_layout()
    fig.savefig(FIG / "3-2-tu-100tr-theo-nganh.png", dpi=150)
    plt.close(fig)
    return res


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    dev = pd.read_parquet(C.ARTIFACT_DIR / RUN / "predictions_dev.parquet")
    dev_csv = pd.read_csv(SPLITS / "dev.csv", usecols=["job_title", "category"])
    assert (dev_csv["category"].to_numpy() == dev["y_true_cat"].to_numpy()).all()
    labels = sorted(dev["y_true_cat"].unique())
    out = {"part2_n": int((dev["y_true_cat"] == OTHER).sum())}
    t = part2(dev, dev_csv)
    out["part2_correct"] = int(t["dung"].sum())
    out["part3"] = part3()
    if (OUT / "predictions.parquet").exists():
        out["part1"] = part1(labels, dev)
    (FIG / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    p1 = out.get("part1", {})
    print(json.dumps({"part2": [out["part2_correct"], out["part2_n"]],
                      "part3": {k: v for k, v in out["part3"].items() if k != "by_category"},
                      "part1": {k: {m: v for m, v in r.items() if not isinstance(v, (dict, list))}
                                for k, r in p1.items() if isinstance(r, dict)}}, indent=1, default=float))


if __name__ == "__main__":
    main()
