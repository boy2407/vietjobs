"""Đếm số tin chịu từng phép sửa nhãn lương của dataset.derive_salary, trên tệp gốc sau xóa trùng khớp.
Chỉ đọc. python scripts/dem_sua_luong.py data/raw/VietJobs.csv > artifacts/eda/sua-nhan-luong.txt
"""
import sys, pandas as pd
df=pd.read_csv(sys.argv[1],dtype=str,keep_default_na=False).drop_duplicates()
print("rows",len(df))
smin=pd.to_numeric(df.salary_min,errors="coerce").fillna(0.0); smax=pd.to_numeric(df.salary_max,errors="coerce").fillna(0.0)
print("min>max (ca hai >0):",int(((smin>smax)&(smax>0)).sum()), "| chi min:",int(((smin>0)&(smax==0)).sum()), "| chi max:",int(((smin==0)&(smax>0)).sum()))
print("ca hai 0:",int(((smin==0)&(smax==0)).sum()), "| min==max>0:",int(((smin==smax)&(smin>0)).sum()), "| min<max:",int(((smin<smax)&(smin>0)).sum()))
print("raw khong phai so:", int(pd.to_numeric(df.salary_min,errors='coerce').isna().sum()), int(pd.to_numeric(df.salary_max,errors='coerce').isna().sum()))
print("gia tri raw thuong gap khi ca hai 0:", df[(smin==0)&(smax==0)][["salary_min","salary_max"]].value_counts().head(5).to_dict())
for name,m in [("swap",(smin>smax)&(smax>0)),("chi max",(smin==0)&(smax>0)),("chi min",(smin>0)&(smax==0))]:
    print("\n==",name); print(df[m][["job_title","salary_min","salary_max"]].head(6).to_string())
