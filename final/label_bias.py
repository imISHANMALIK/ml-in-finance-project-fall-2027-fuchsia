import sys
import numpy as np
import pandas as pd

CSV = sys.argv[1]

use = ["id", "stmt_date", "def_date"]
df = pd.read_csv(CSV, usecols=use, low_memory=False)
df["stmt_date"] = pd.to_datetime(df["stmt_date"], errors="coerce")
df["def_date"] = pd.to_datetime(df["def_date"], errors="coerce")

n_rows_all = len(df)
n_firms_all = df["id"].nunique()
print(f"raw rows                : {n_rows_all:,}")
print(f"raw firms               : {n_firms_all:,}")
print(f"stmt_date range         : {df.stmt_date.min().date()} .. {df.stmt_date.max().date()}")
print(f"def_date  range         : {df.def_date.min().date()} .. {df.def_date.max().date()}")

firm_def = df.groupby("id")["def_date"].min()
defaulters = firm_def.dropna()
n_defaulters = len(defaulters)
print(f"\nfirms with a def_date   : {n_defaulters:,}")

d = df[df.stmt_date != pd.Timestamp("2012-12-31")].copy()
n_2012 = n_rows_all - len(d)

dd = d.groupby("id")["def_date"].transform("min")
py = np.where(dd.dt.month >= 6, dd.dt.year - 1, dd.dt.year - 2)
pred_date = pd.to_datetime(pd.DataFrame({"year": py, "month": 12, "day": 31}), errors="coerce")
pred_date.index = d.index

post_default = dd.notna() & (d.stmt_date > pred_date)
d["def_flag"] = (dd.notna() & (d.stmt_date == pred_date)).astype(int)
d = d[~post_default].copy()

n_pos = int(d.def_flag.sum())
print(f"rows dropped (2012)     : {n_2012:,}")
print(f"rows dropped (post-def) : {int(post_default.sum()):,}")
print(f"usable rows             : {len(d):,}")
print(f"positive labels         : {n_pos:,}")
print(f"measured default rate   : {100 * d.def_flag.mean():.4f}%")

labelled = set(d.loc[d.def_flag == 1, "id"].unique())
lost = defaulters.index.difference(pd.Index(list(labelled)))
print(f"\ndefaulting firms labelled : {len(labelled):,}")
print(f"defaulting firms LOST     : {len(lost):,}  ({100*len(lost)/n_defaulters:.1f}% of defaulters)")

L = defaulters.loc[lost].to_frame("def_date")
L["py"] = np.where(L.def_date.dt.month >= 6, L.def_date.dt.year - 1, L.def_date.dt.year - 2)
L["pred_date"] = pd.to_datetime(
    pd.DataFrame({"year": L.py, "month": 12, "day": 31}, index=L.index), errors="coerce")

stmts = df[df.id.isin(lost)].groupby("id")["stmt_date"].agg(["min", "max", "count"])
L = L.join(stmts)

before_data = L.pred_date < L["min"]         
is_2012 = L.pred_date == pd.Timestamp("2012-12-31")    
after_last = (~before_data) & (~is_2012) & (L.pred_date > L["max"])
gap = ~(before_data | is_2012 | after_last)    

print("\nreason the label is lost:")
for name, mask in [("needed statement predates the data (pre-2007)", before_data),
                   ("needed statement is 2012 (dropped, uncensorable)", is_2012),
                   ("needed statement is after the firm's last filing", after_last),
                   ("firm has a filing gap in that year", gap)]:
    print(f"  {name:52s} {int(mask.sum()):>6,}  ({100*mask.mean():.1f}%)")

recoverable = int(gap.sum() + after_last.sum())
print(f"\nif every lost defaulter with data coverage were labelled:")
print(f"  positives {n_pos:,} -> {n_pos + recoverable:,}")
print(f"  rate      {100*n_pos/len(d):.4f}% -> {100*(n_pos+recoverable)/len(d):.4f}%")


d["year"] = d.stmt_date.dt.year
by_year = d.groupby("year")["def_flag"].agg(rows="size", defaults="sum")
by_year["rate_%"] = 100 * by_year.defaults / by_year.rows
print("\ndefault rate by statement year:")
print(by_year.round(4).to_string())
print(f"\nmean of yearly rates      : {by_year['rate_%'].mean():.4f}%")
print(f"pooled rate               : {100*n_pos/len(d):.4f}%")
