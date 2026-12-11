"""T29 — hình Tuần 9 – V3 theo kiểu báo cáo: lương thật và lương đoán của mô hình chốt trên dev
(2.422 tin) và trên mẫu 1.000 tin VietJobs-37K, cùng ma trận nhầm lẫn của mẫu 1.000 tin.

Dùng chung kiểu vẽ với `t29_figs_483.py`; lưu PNG 300 dpi và PDF vào `docs/figures/bv/`.
Mẫu 1.000 tin do `t29_sample1k_h256.py` tạo. Không đọc `test`.

    .venv/bin/python scripts/t29_figs_tuan9.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from t29_figs_483 import ART, FINAL, INK, cm_fig, conflict_pairs, fmt, load, plt, save, style, vn

ORANGE = "#E07B24"  # cam đậm, tách rõ khỏi đường xanh của lương thật
EXT = ART / FINAL / "external_37k/sample1k/predictions.parquet"


def sal_line(y: np.ndarray, p: np.ndarray, name: str) -> None:
    o = np.argsort(y, kind="stable")
    x = np.arange(1, len(y) + 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(x, p[o], s=12, alpha=0.7, color=ORANGE, linewidths=0, label="Lương đoán")
    ax.plot(x, y[o], color=INK, linewidth=1.8, label="Lương thật")
    ax.set_yscale("log")
    ticks = [2, 5, 10, 20, 50, 100, 200, 500]
    ax.set_yticks([t for t in ticks if t <= max(y.max(), p.max()) * 1.2])
    ax.yaxis.set_major_formatter(fmt(0))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_major_formatter(fmt(0))
    ax.set_xlim(0, len(y) + 1)
    style(ax, f"Tin tuyển dụng, xếp theo lương thật tăng dần ({vn(len(y), 0)} tin)",
          "Lương (triệu đồng/tháng, thang log)")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    save(fig, name)


def main() -> None:
    dev = pd.read_parquet(ART / FINAL / "predictions_dev.parquet")
    ext = pd.read_parquet(EXT)
    m = load(ART / FINAL / "metrics.json")
    assert len(ext) == 1000 and not ext[["y_true_sal", "y_pred_sal"]].isna().any().any()
    d = dev[dev["y_true_sal"].notna()]
    # cổng: MAE trên dev phải khớp metrics.json của mô hình chốt
    assert abs(np.abs(d.y_pred_sal - d.y_true_sal).mean() - m["metrics_sal"]["mae_trieu"]) < 1e-6
    sal_line(d["y_true_sal"].to_numpy(), d["y_pred_sal"].to_numpy(), "bv-17a-luong-that-du-doan-dev")
    sal_line(ext["y_true_sal"].to_numpy(), ext["y_pred_sal"].to_numpy(), "bv-17b-luong-that-du-doan-ngoai-1k")
    cm_fig(ext["strict_target"], ext["y_pred_cat"], m["labels"], conflict_pairs(),
           "Ngành thật (số tin trong mẫu 1.000 tin)", "bv-18-ma-tran-nham-lan-ngoai-1k")


if __name__ == "__main__":
    main()
