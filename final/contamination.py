import sys
import numpy as np
import pandas as pd

CSV = sys.argv[1]
df = pd.read_csv(CSV, usecols=["id", "stmt_date", "def_date"], low_memory=False)
df["stmt_date"] = pd.to_datetime(df["stmt_date"], errors="coerce")
df["def_date"] = pd.to_datetime(df["def_date"], errors="coerce")

d = df[df.stmt_date != pd.Timestamp("2012-12-31")].copy()
dd = d.groupby("id")["def_date"].transform("min")
py = np.where(dd.dt.month >= 6, dd.dt.year - 1, dd.dt.year - 2)
pred_date = pd.to_datetime(pd.DataFrame({"year": py, "month": 12, "day": 31}), errors="coerce")
pred_date.index = d.index
post = dd.notna() & (d.stmt_date > pred_date)
d["def_flag"] = (dd.notna() & (d.stmt_date == pred_date)).astype(int)
d = d[~post].copy()

firm_def = df.groupby("id")["def_date"].min()
defaulters = firm_def.dropna()
labelled = set(d.loc[d.def_flag == 1, "id"].unique())
lost = defaulters.index.difference(pd.Index(list(labelled)))

last_stmt = df.groupby("id")["stmt_date"].max()
L = defaulters.loc[lost].to_frame("def_date").join(last_stmt.rename("last_stmt"))
L["months_gap"] = ((L.def_date - L.last_stmt).dt.days / 30.44).round(0)

rows_lost = d[d.id.isin(lost)]
print(f"lost defaulting firms          : {len(lost):,}")
print(f"rows they contribute to training: {len(rows_lost):,}  (all labelled 0)")
print(f"share of all training rows      : {100*len(rows_lost)/len(d):.2f}%")
print(f"share of all NEGATIVE labels    : {100*len(rows_lost)/(len(d)-d.def_flag.sum()):.2f}%")

print("\ngap between a lost firm's LAST statement and its default:")
print(L.months_gap.describe(percentiles=[.1, .25, .5, .75, .9]).round(1).to_string())

bins = [-1, 12, 18, 24, 36, 48, 999]
lab = ["<=12 mo", "13-18 mo", "19-24 mo", "25-36 mo", "37-48 mo", ">48 mo"]
print("\ndistribution:")
print(pd.cut(L.months_gap, bins=bins, labels=lab).value_counts().reindex(lab).to_string())

n_st = df.groupby("id").size()
print("\nmean statements filed per firm:")
print(f"  never-defaulting firms : {n_st[~n_st.index.isin(defaulters.index)].mean():.2f}")
print(f"  labelled defaulters    : {n_st[n_st.index.isin(labelled)].mean():.2f}")
print(f"  LOST defaulters        : {n_st[n_st.index.isin(lost)].mean():.2f}")

print("\n--- corrected default rate ---")
n_pos = int(d.def_flag.sum())
for name, extra in [("as submitted", 0),
                    ("+ lost firms with coverage (4,929+102)", 5031),
                    ("+ all 5,527 lost firms", 5527)]:
    print(f"  {name:40s} {100*(n_pos+extra)/len(d):.4f}%")
