"""T29 — bộ biểu đồ cho mục 4.8.3: đường học, train–dev–test, độ ổn định, ma trận nhầm lẫn,
mức giảm sau epoch tốt nhất, lỗi theo cặp ngành xung đột nhãn.

Mỗi biểu đồ một tệp (Rule 9), lưu PNG 300 dpi và PDF vào `docs/figures/bv/`. Mọi số đọc từ
`artifacts/` và `docs/04-results.md`; không có số nào gõ tay. Chỉ đọc train và dev, cộng
`metrics_test.json` của mô hình chốt (đã chấm một lần ở mục 4.7.2).

    .venv/bin/python scripts/t29_figs_483.py
"""
from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
FIG = ROOT / "docs/figures/bv"
SPLITS = ROOT / "data/processed/splits-sal17-11c"
FINAL = "dl-mtl-cafebert-rnn-sal17chunk-h256-s42"
TIE = 0.008  # ngưỡng hòa của mục 4.1
# Bảng màu dùng chung: mô hình chốt, mốc so sánh, mốc tham chiếu, chữ phụ, lưới.
INK, LIGHT, BASE, ACCENT, MUTED, GRID = "#0E6B5B", "#8FC1B5", "#9AA5A2", "#9E5C22", "#54625E", "#E1E5E3"
SHORT = {
    "công_nghệ_thông_tin_kỹ_thuật_số": "CNTT, kỹ thuật số",
    "du_lịch_nhà_hàng_khách_sạn_dịch_vụ": "Du lịch, nhà hàng, KS",
    "giáo_dục_đào_tạo_nghiên_cứu": "Giáo dục, đào tạo",
    "kinh_doanh_bán_hàng_chăm_sóc_khách_hàng": "Kinh doanh, bán hàng",
    "kỹ_thuật_điện_điện_tử_viễn_thông": "Điện, điện tử, viễn thông",
    "logistics_vận_tải_chuỗi_cung_ứng": "Logistics, vận tải",
    "marketing_truyền_thông_quảng_cáo_nội_dung": "Marketing, truyền thông",
    "ngôn_ngữ_dịch_thuật": "Ngôn ngữ, dịch thuật",
    "nhân_sự_hành_chính_pháp_chế_tư_vấn": "Nhân sự, hành chính",
    "nhóm_nghề_khác": "Nhóm nghề khác",
    "nông_nghiệp_năng_lượng_môi_trường": "Nông nghiệp, năng lượng",
    "sản_xuất_lao_động_phổ_thông_cơ_khí": "Sản xuất, cơ khí",
    "thiết_kế_nghệ_thuật_giải_trí_truyền_hình_báo_chí": "Thiết kế, nghệ thuật",
    "tài_chính_kế_toán_ngân_hàng_bảo_hiểm": "Tài chính, kế toán",
    "xây_dựng_kiến_trúc_bất_động_sản": "Xây dựng, BĐS",
    "y_tế_dược_chăm_sóc_sức_khỏe_công_nghệ_sinh_học": "Y tế, dược",
}
ENC = {"phobert": "PhoBERT", "cafebert": "CafeBERT", "xlmr": "XLM-R", "visobert": "ViSoBERT", "bamibert": "BamiBERT"}


# ---------- tiện ích ----------
def vn(x: float, nd: int) -> str:
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def fmt(nd: int) -> FuncFormatter:
    return FuncFormatter(lambda v, _: vn(v, nd))


def style(ax, xlabel: str, ylabel: str, grid: str = "y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=11, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=11, color=MUTED)


def save(fig, name: str) -> None:
    if not fig.texts:  # hình có chú thích riêng đã tự căn lề
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(FIG / f"{name}.png")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def probe(run_id: str, key: str) -> float:
    """Điểm dò tuyến tính đọc từ dòng của nó trong 04-results.md (dò tuyến tính không lưu metrics.json)."""
    for line in (ROOT / "docs/04-results.md").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"| {run_id} |"):
            return float(re.search(rf"{key}=([\d.]+)", line).group(1))
    raise KeyError(run_id)


def history() -> pd.DataFrame:
    h = pd.read_json(ART / FINAL / "history.jsonl", lines=True)
    assert h["epoch"].is_unique and h["epoch"].is_monotonic_increasing, "history.jsonl có epoch trùng hoặc sai thứ tự"
    assert not h[["train_loss_cat", "val_macro_f1", "val_mae_trieu"]].isna().any().any(), "history.jsonl thiếu số"
    return h


# ---------- Biểu đồ 1: đường học ----------
def curve(h, col, best, ylabel, nd, name, ylim, train_pt=None, lower_better=False) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(h["epoch"], h[col], color=INK, linewidth=2, label="dev" if train_pt else "train")
    ax.axvline(best, color=ACCENT, linewidth=1.2, linestyle="--", label=f"checkpoint chọn (epoch {best})")
    n = int(h["epoch"].iloc[-1])
    for ep, tag in ((best, "tốt nhất"), (n, "cuối")):
        y = float(h.loc[h["epoch"] == ep, col].iloc[0])
        ax.plot([ep], [y], "o", color=ACCENT if tag == "tốt nhất" else MUTED, markersize=7)
        if tag == "cuối":  # nhãn epoch cuối nằm trên đường, nhãn epoch tốt nhất nằm dưới
            off, ha = (0, 14), "right"
        else:
            off, ha = ((12, -24), "left") if best < 0.7 * n else ((-12, -24), "right")
        ax.annotate(f"epoch {ep} ({tag}): {vn(y, nd)}", (ep, y), xytext=off, textcoords="offset points",
                    fontsize=10, color=MUTED, ha=ha)
    if train_pt is not None:
        ax.plot([best], [train_pt], "D", color=LIGHT, markeredgecolor=INK, markersize=8,
                label="train (chỉ chấm tại checkpoint chọn)")
        ax.annotate(f"train: {vn(train_pt, nd)}", (best, train_pt), xytext=(-12, 0) if best >= 0.7 * n else (12, 0),
                    textcoords="offset points", fontsize=10, color=INK, va="center",
                    ha="right" if best >= 0.7 * n else "left")
    ax.set_xlim(1, int(h["epoch"].iloc[-1]))
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(fmt(2))
    style(ax, "Epoch", ylabel)
    ax.legend(frameon=False, fontsize=10, loc="lower right" if not lower_better else "upper right")
    save(fig, name)


def fig1(h, m, tr) -> None:
    best_cat, best_sal = int(m["best_epoch"]), int(m["best_epoch_sal"])
    assert abs(h.loc[h.epoch == best_cat, "val_macro_f1"].iloc[0] - m["metrics_cat"]["f1_macro"]) < 1e-6
    curve(h, "train_loss_cat", best_cat, "Mất mát phân loại trên train", 3, "bv-11a-mat-mat-train",
          (0, float(h["train_loss_cat"].max()) * 1.05))
    curve(h, "val_macro_f1", best_cat, "Macro-F1", 4, "bv-11b-macro-f1-theo-epoch", (0, 0.8),
          train_pt=tr["train"]["metrics_cat"]["f1_macro"])
    curve(h, "val_mae_trieu", best_sal, "MAE (triệu đồng)", 3, "bv-11c-mae-theo-epoch",
          (0, float(h["val_mae_trieu"].max()) * 1.1), train_pt=tr["train"]["metrics_sal"]["mae_trieu"],
          lower_better=True)


# ---------- Biểu đồ 2: train – dev – test ----------
def split_bars(series, ylabel, nd, ylim, name) -> None:
    """series: [(tên, màu, {split: giá trị})]. Ô không có số để trống — không suy ra số không đo."""
    splits = ["Train", "Dev", "Test"]
    w = 0.22
    fig, ax = plt.subplots(figsize=(10, 6))
    seen = set()
    for j, s in enumerate(splits):
        here = [(lab, col, vals[s]) for lab, col, vals in series if s in vals]  # chỉ cột có số, căn giữa nhãn
        for i, (lab, col, v) in enumerate(here):
            x = j + (i - (len(here) - 1) / 2) * w
            ax.bar(x, v, w * 0.92, color=col, label=None if lab in seen else lab)
            seen.add(lab)
            ax.text(x, v, vn(v, nd), ha="center", va="bottom", fontsize=10, color=MUTED)
    ax.set_xticks(range(3))
    ax.set_xticklabels(splits, fontsize=11)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(fmt(1))
    style(ax, "", ylabel)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    save(fig, name)


def fig2(m, tr, te) -> None:
    floors = load(ART / "eda/floors-sal17-11c.json")
    ref = load(ART / "eda/t24-ceiling.json")["segmented"]["oracle_macro_f1"]
    split_bars([
        ("Mô hình chốt", INK, {"Train": tr["train"]["metrics_cat"]["f1_macro"], "Dev": m["metrics_cat"]["f1_macro"],
                              "Test": te["metrics_cat"]["f1_macro"]}),
        ("Mốc tham chiếu (nhãn đa số theo nội dung)", ACCENT, {"Train": ref}),
        ("Dò tuyến tính (CafeBERT)", LIGHT, {"Dev": probe("probe-cafebert-cat-sal17chunk", "macroF1")}),
        ("Luôn đoán lớp đông nhất", BASE, {"Dev": floors["category_majority"]["macro_f1"]}),
    ], "Macro-F1", 4, (0, 1), "bv-12a-macro-f1-train-dev-test")
    split_bars([
        ("Mô hình chốt", INK, {"Train": tr["train"]["metrics_sal"]["mae_trieu"], "Dev": m["metrics_sal"]["mae_trieu"],
                              "Test": te["metrics_sal"]["mae_trieu"]}),
        ("Dò tuyến tính (CafeBERT)", LIGHT, {"Dev": probe("probe-cafebert-sal-sal17chunk", "MAE")}),
        ("Luôn đoán trung vị lương", BASE, {"Dev": floors["salary_global_median"]["mae"]}),
    ], "MAE (triệu đồng)", 3, (0, 6.5), "bv-12b-mae-train-dev-test")


# ---------- Biểu đồ 3: độ ổn định qua 5 lần chạy ----------
def family_runs(metric: str) -> dict:
    out = {}
    for d in sorted(ART.glob("dl-*-dense-sal17chunk*-s4[2-6]")):
        fam = d.name.rsplit("-s", 1)[0]
        if not (d / "metrics.json").exists() or fam.endswith("t24base"):
            continue
        mm = load(d / "metrics.json")
        v = mm.get("metrics_cat", mm.get("metrics", {})).get("f1_macro") if metric == "f1" else None
        if metric == "mae" and "-sal-" in fam:
            v = mm["metrics"]["mae_trieu"]
        if v is not None and ("-sal-" in fam) == (metric == "mae"):
            out.setdefault(fam, []).append(v)
    return {k: v for k, v in out.items() if len(v) == 5}


def fam_label(fam: str) -> str:
    task, enc = re.match(r"dl-(cat|mtl|sal)-([a-z]+)-", fam).groups()
    kind = {"cat": "phân loại", "mtl": "đa nhiệm", "sal": "lương"}[task]
    extra = re.search(r"-t24(\w+)$", fam)
    return f"{ENC[enc]}, {kind}" + (f" ({extra.group(1).upper()})" if extra else "")


def stability(runs: dict, xlabel: str, nd: int, name: str, tie: float | None) -> None:
    v = load(ART / "eda/variance-v3.json")["seed_spread"]
    rows = sorted(runs.items(), key=lambda kv: np.mean(kv[1]))
    fig, ax = plt.subplots(figsize=(10, 6 if len(rows) > 6 else 4))
    for i, (fam, xs) in enumerate(rows):
        mu, sd = float(np.mean(xs)), float(np.std(xs, ddof=1))
        assert abs(sd - v[fam]["sd"]) < 1e-9, f"{fam}: sd lệch variance-v3.json"
        ax.plot(xs, [i] * len(xs), "o", color=LIGHT, markersize=6, markeredgecolor=INK, markeredgewidth=0.5,
                label="từng lần chạy" if i == 0 else None)
        ax.errorbar(mu, i, xerr=sd, fmt="|", color=INK, markersize=14, capsize=4, elinewidth=1.4,
                    label="trung bình ± độ lệch chuẩn" if i == 0 else None)
        ax.text(1.01, i, f"độ lệch chuẩn {vn(sd, 4)}", transform=ax.get_yaxis_transform(),
                fontsize=9, color=ACCENT if tie and sd >= tie else MUTED, va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([fam_label(f) for f, _ in rows], fontsize=10)
    ax.xaxis.set_major_formatter(fmt(nd))
    style(ax, xlabel, "", grid="x")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, name)


def fig3() -> None:
    stability(family_runs("f1"), "Macro-F1 trên dev (5 lần chạy mỗi cấu hình, thân Dense)", 3,
              "bv-13a-on-dinh-macro-f1", TIE)
    stability(family_runs("mae"), "MAE trên dev, triệu đồng (5 lần chạy mỗi cấu hình, thân Dense)", 2,
              "bv-13b-on-dinh-mae", None)


# ---------- Biểu đồ 4 và 6: ma trận nhầm lẫn, lỗi theo cặp ngành ----------
def conflict_pairs() -> set:
    """Cặp ngành có ít nhất một nhóm tin trùng ba cột chính mà mang hai nhãn trong train
    (cùng khóa với scripts/loi_xung_dot_dev.py)."""
    cols = ["job_title_masked", "description_masked", "requirements_masked"]
    tr = pd.read_csv(SPLITS / "train.csv", dtype=str, keep_default_na=False, usecols=cols + ["category"])
    k = tr[cols[0]].str.strip()
    for c in cols[1:]:
        k = k.str.cat(tr[c].str.strip(), sep=" . ")
    tr["k"] = k.str.replace(r"\s+", " ", regex=True).str.strip()
    labs = tr.groupby("k")["category"].agg(frozenset)
    return {ab for s in labs[labs.map(len) > 1] for ab in combinations(sorted(s), 2)}


def cm_fig(y_true, y_pred, labels: list, pairs: set, ylabel: str, name: str) -> None:
    """Ma trận nhầm lẫn chuẩn hóa theo hàng; viền nâu đánh dấu cặp ngành có tin xung đột nhãn trong train."""
    cm = pd.crosstab(pd.Series(list(y_true), name="t"), pd.Series(list(y_pred), name="p")).reindex(
        index=labels, columns=labels, fill_value=0)
    pct = cm.div(cm.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(pct.values, cmap="Greens", vmin=0, vmax=100)
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            v = pct.iat[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 55 else "#1F2A27")
            if i != j and tuple(sorted((a, b))) in pairs:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=ACCENT, linewidth=0.8))
    names = [f"{SHORT[c]} ({cm.loc[c].sum()})" for c in labels]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([SHORT[c] for c in labels], rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Ngành dự đoán", fontsize=11, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=11, color=MUTED)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("% tin của ngành thật", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.02, 0.01, "Viền nâu: cặp ngành có nhóm tin xung đột nhãn trong train. Ô dưới 0,5 % để trống.",
             fontsize=10, color=ACCENT)
    save(fig, name)


def fig4_6(labels: list) -> None:
    p = pd.read_parquet(ART / FINAL / "predictions_dev.parquet", columns=["y_true_cat", "y_pred_cat"])
    assert not p.isna().any().any() and set(p.y_true_cat) <= set(labels) and set(p.y_pred_cat) <= set(labels)
    ref = load(ART / "eda/loi-xung-dot-dev.json")
    pairs = conflict_pairs()
    wrong = p[p.y_true_cat != p.y_pred_cat]
    in_conf = wrong.apply(lambda r: tuple(sorted((r.y_true_cat, r.y_pred_cat))) in pairs, axis=1)
    # cổng: phải khớp số đã ghi ở mục 4.8.1
    assert len(wrong) == ref["dev_errors"] and int(in_conf.sum()) == ref["errors_in_any_conflict_pair"]

    # 4 — ma trận nhầm lẫn chuẩn hóa theo hàng (lớp thật), lớp xếp theo nhãn
    cm_fig(p.y_true_cat, p.y_pred_cat, labels, pairs, "Ngành thật (số tin trên dev)", "bv-14-ma-tran-nham-lan")

    # 6a — 10 cặp ngành nhiều lỗi nhất (cộng hai chiều)
    pair = wrong.apply(lambda r: tuple(sorted((r.y_true_cat, r.y_pred_cat))), axis=1)
    top = pair.value_counts().head(10)[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    cols = [ACCENT if ab in pairs else BASE for ab in top.index]
    ax.barh(range(len(top)), top.values, color=cols)
    for i, v in enumerate(top.values):
        ax.text(v + 1, i, f"{v} ({vn(100 * v / len(wrong), 1)} %)", va="center", fontsize=10, color=MUTED)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{SHORT[a]} ↔ {SHORT[b]}" for a, b in top.index], fontsize=10)
    ax.set_xlim(0, top.max() * 1.2)
    style(ax, f"Số tin dev bị đoán sai giữa hai ngành (cả hai chiều; tổng {len(wrong)} lỗi)", "", grid="x")
    ax.bar(0, 0, color=ACCENT, label="cặp có tin xung đột nhãn trong train")
    ax.bar(0, 0, color=BASE, label="cặp không có")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, "bv-16a-top10-cap-nganh-loi")

    # 6b — tỷ lệ lỗi rơi vào cặp có xung đột nhãn
    n_in, n_out = int(in_conf.sum()), int((~in_conf).sum())
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.barh(0, n_in, color=ACCENT, label="thuộc cặp có tin xung đột nhãn trong train")
    ax.barh(0, n_out, left=n_in, color=BASE, label="không thuộc cặp nào như vậy")
    ax.text(n_in / 2, 0, f"{n_in} lỗi ({vn(100 * n_in / len(wrong), 1)} %)", ha="center", va="center",
            color="white", fontsize=11)
    ax.text(n_in + n_out / 2, 0.55, f"{n_out} ({vn(100 * n_out / len(wrong), 1)} %)", ha="center", fontsize=10,
            color=MUTED)
    ax.set_yticks([])
    ax.set_xlim(0, len(wrong))
    ax.set_ylim(-0.6, 0.9)
    style(ax, f"Số lỗi phân loại trên dev (tổng {len(wrong)} / {vn(len(p), 0)} tin)", "", grid="x")
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=2)
    save(fig, "bv-16b-ty-le-loi-xung-dot")


# ---------- Biểu đồ 5: mức giảm sau epoch tốt nhất, Dense và RNN ----------
def fig5() -> None:
    drops = load(ART / "eda/variance-v3.json")["best_vs_last"]
    groups = [("Thân Dense", [d["drop"] for k, d in drops.items() if "-dense-" in k]),
              ("Thân RNN", [d["drop"] for k, d in drops.items() if "-rnn-" in k])]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot([g for _, g in groups], positions=[0, 1], widths=0.45, showfliers=False,
               medianprops={"color": ACCENT, "linewidth": 2}, boxprops={"color": MUTED},
               whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    rng = np.random.default_rng(0)  # chỉ để rải điểm theo chiều ngang, không đổi số
    for i, (_, xs) in enumerate(groups):
        ax.plot(i + rng.uniform(-0.15, 0.15, len(xs)), xs, "o", color=INK, alpha=0.5, markersize=5,
                markeredgewidth=0)
        med = float(np.median(xs))
        ax.text(i + 0.27, med, f"trung vị {vn(med, 4)}", va="center", fontsize=10, color=ACCENT)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{n}\n({len(x)} lần chạy)" for n, x in groups], fontsize=11)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(fmt(3))
    style(ax, "", "Macro-F1 dev: epoch tốt nhất trừ epoch cuối")
    save(fig, "bv-15-giam-sau-epoch-tot-nhat")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    m = load(ART / FINAL / "metrics.json")
    tr = load(ART / FINAL / "metrics_train.json")
    te = load(ART / FINAL / "metrics_test.json")
    fig1(history(), m, tr)
    fig2(m, tr, te)
    fig3()
    fig4_6(m["labels"])
    fig5()


if __name__ == "__main__":
    main()
