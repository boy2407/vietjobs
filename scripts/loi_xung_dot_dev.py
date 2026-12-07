"""Lỗi phân loại của mô hình chốt trên dev, đối chiếu với nhóm tin mâu thuẫn (khóa 11 cột).

Chỉ đọc; in JSON ra stdout (lưu thành artifacts/eda/loi-xung-dot-dev.json).
    python scripts/loi_xung_dot_dev.py <splits-dir> <predictions_dev.parquet>
"""
import json, sys
from itertools import combinations
import pandas as pd

d, pred = sys.argv[1], sys.argv[2]
COLS = ["job_title_masked", "description_masked", "requirements_masked"]
def key(df):
    j = df[COLS[0]].str.strip()
    for c in COLS[1:]:
        j = j.str.cat(df[c].str.strip(), sep=" . ")
    return j.str.replace(r"\s+", " ", regex=True).str.strip()
tr = pd.read_csv(f"{d}/train.csv", dtype=str, keep_default_na=False, usecols=COLS + ["category"])
dv = pd.read_csv(f"{d}/dev.csv", dtype=str, keep_default_na=False, usecols=COLS + ["category", "salary_mid"])
p = pd.read_parquet(pred)
assert (dv["category"].values == p["y_true_cat"].values).all(), "thứ tự dev và dự đoán lệch"
dv["pred"] = p["y_pred_cat"].values
dv["k"] = key(dv); tr["k"] = key(tr)
wrong = dv["category"] != dv["pred"]
out = {"dev_rows": len(dv), "dev_errors": int(wrong.sum())}

# Cặp ngành có nhóm mâu thuẫn trong train (khóa 11 cột).
g = tr.groupby("k")["category"].agg(lambda s: frozenset(s))
pairs = {}
for labs in g[g.map(len) > 1]:
    for a, b in combinations(sorted(labs), 2):
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
top5 = [ab for ab, _ in sorted(pairs.items(), key=lambda kv: -kv[1])[:5]]
pair_of = dv.apply(lambda r: tuple(sorted((r["category"], r["pred"]))), axis=1)
out["errors_in_top5_pairs"] = int((wrong & pair_of.isin(set(top5))).sum())
out["errors_in_any_conflict_pair"] = int((wrong & pair_of.isin(set(pairs))).sum())
out["n_conflict_pairs_train"] = len(pairs)
out["top5_pairs_dev_errors"] = [{"a": a, "b": b,
    "a_to_b": int(((dv.category == a) & (dv.pred == b)).sum()),
    "b_to_a": int(((dv.category == b) & (dv.pred == a)).sum())} for a, b in top5]
# Các tin dev thuộc hai lớp của năm cặp (để so tỷ lệ).
cls5 = {c for ab in top5 for c in ab}
out["dev_rows_in_top5_classes"] = int(dv.category.isin(cls5).sum())
out["errors_in_top5_classes"] = int((wrong & dv.category.isin(cls5)).sum())
# Trùng khóa giữa dev và train (chia theo nhóm 3 trường nên kỳ vọng 0).
out["dev_rows_key_in_train"] = int(dv["k"].isin(set(tr["k"])).sum())
# Nhóm mâu thuẫn ngay trong dev.
gd = dv.groupby("k")
n = gd["category"].nunique(); m = n[n > 1].index
sub = dv[dv.k.isin(set(m))]
out["dev_conflict_groups"] = int(len(m))
out["dev_rows_in_conflict_groups"] = int(len(sub))
out["dev_correct_in_conflict_groups"] = int((sub.category == sub.pred).sum())
out["dev_max_correct_in_conflict_groups"] = int(sub.groupby("k")["category"].agg(lambda s: s.value_counts().iloc[0]).sum())
print(json.dumps(out, ensure_ascii=False, indent=1))
