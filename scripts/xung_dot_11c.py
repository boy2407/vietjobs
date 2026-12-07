# Đếm nhóm tin mâu thuẫn nhãn trong train, khóa = chuỗi đầu vào 11 cột mà mô hình chốt đọc
# (job_title_masked . description_masked . requirements_masked; requirements_masked đã nối 8 trường phụ).
import json, sys
from itertools import combinations
import pandas as pd
df = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
def key(cols):
    parts=[df[c].str.strip() for c in cols]; j=parts[0]
    for p in parts[1:]: j=j.str.cat(p, sep=" . ")
    return j.str.replace(r"\s+"," ",regex=True).str.strip()
out={"n_rows":len(df)}
for name,cols in {"3_truong_chinh_raw":["job_title","description","requirements_text"],
                  "11_cot_dau_vao":["job_title_masked","description_masked","requirements_masked"]}.items():
    k=key(cols); g=df.groupby(k)["category"]
    nlab=g.nunique(); size=g.size()
    multi=nlab[nlab>1].index
    pairs={}
    for labs in g.agg(lambda s: frozenset(s))[multi]:
        for a,b in combinations(sorted(labs),2): pairs[(a,b)]=pairs.get((a,b),0)+1
    top=sorted(pairs.items(), key=lambda kv:-kv[1])[:5]
    out[name]={"groups_multi_row":int((size>1).sum()),"groups_multi_label":int(len(multi)),
               "rows_in_multi_label_groups":int(size[multi].sum()),
               "top5_pairs":[{"a":a,"b":b,"groups":n} for (a,b),n in top]}
    # Trong mỗi nhóm mâu thuẫn, các tin còn khác nhau ở cột nào (ngoài nhãn).
    other=[c for c in df.columns if c!="category"]
    nu=df[k.isin(set(multi))].groupby(k)[other].nunique()
    out[name]["groups_identical_except_label"]=int((~(nu>1).any(axis=1)).sum())
    out[name]["groups_differing_by_column"]={c:int(v) for c,v in (nu>1).sum().items() if v>0}
print(json.dumps(out,ensure_ascii=False,indent=1))
