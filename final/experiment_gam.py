import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from estimator import create_def_flag, fit_lowess_all, new_gam
from predictor import apply_lowess_all
from preprocessor import (FINAL_VARS, KEYS, WINSOR_ALPHA, compute_winsor_bounds, create_ratios,
                          fin_acc, map_sector, sector_rates_table, sector_risk_walk_forward,
                          walk_forward_impute, winsorize_with_bounds)

CSV = sys.argv[1]
OUT = Path("reports"); OUT.mkdir(exist_ok=True)


def wrong_way_share(gam, X, cols):
    """For each term, the share of the fitted curve that slopes downward."""
    out = {}
    for i, c in enumerate(cols):
        grid = np.linspace(np.percentile(X[:, i], 1), np.percentile(X[:, i], 99), 100)
        pts = np.tile(np.median(X, axis=0), (100, 1))
        pts[:, i] = grid
        f = gam.partial_dependence(term=i, X=pts)
        out[c] = float((np.diff(f) < 0).mean())
    return out


def evaluate(name, cols, Xw, y, tr, te, n_total, **gam_kw):
    meta = fit_lowess_all(Xw[tr], y[tr], n_total)
    meta = {c: meta[c] for c in cols}
    Ftr = apply_lowess_all(Xw[tr], meta, cols=cols)
    Fte = apply_lowess_all(Xw[te], meta, cols=cols)
    gam = new_gam(len(cols), **gam_kw).fit(Ftr, y[tr])
    p = gam.predict_proba(Fte)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ww = wrong_way_share(gam, Ftr, cols)
    row = dict(config=name, n_vars=len(cols),
               auc_2011=roc_auc_score(y[te], p),
               log_loss=log_loss(y[te], p), brier=brier_score_loss(y[te], p),
               mean_pd_pct=100 * p.mean(),
               wrong_way_pct=100 * np.mean(list(ww.values())),
               edof=float(gam.statistics_["edof"]))
    print(f"  {name:38s} AUC {row['auc_2011']:.4f}  logloss {row['log_loss']:.6f}  "
          f"wrong-way {row['wrong_way_pct']:5.1f}%  edof {row['edof']:6.1f}", flush=True)
    del meta, Ftr, Fte, gam
    gc.collect()
    return row, ww


# ------------------------------------------------------------------ data ---
raw = pd.read_csv(CSV, low_memory=False)
raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
raw = fin_acc(raw)

d, _ = create_def_flag(raw)
y = d.def_flag.values
years = d.year
n_total = len(d)

R_all = create_ratios(raw)
sector_rates, sector_glob = sector_rates_table(d["ateco_sector"], y)
R_all["sector_risk"] = map_sector(raw["ateco_sector"], sector_rates, sector_glob)
R = R_all.loc[d.index, FINAL_VARS].astype("float32").copy()
R["sector_risk"] = sector_risk_walk_forward(d["ateco_sector"], y, years).astype("float32")
keys, ids = d[KEYS].copy(), d["id"].copy()
del R_all, raw
gc.collect()

R_imp = walk_forward_impute(R, keys, years, log=lambda *a: None, firm_ids=ids)
R_imp = R_imp.fillna(R_imp.median()).astype("float32")

tr, te = years.values <= 2010, years.values == 2011
Xw = winsorize_with_bounds(R_imp, compute_winsor_bounds(R[tr], WINSOR_ALPHA))
del R, R_imp, ids
gc.collect()
print(f"train {int(tr.sum()):,}   test {int(te.sum()):,}   2011 actual {100*y[te].mean():.4f}%\n")

# -------------------------------------------------------- A: GAM settings ---
print("A. spline settings, current nine variables")
settings = [("current: 20 splines, lam 0.1, free", dict(n_splines=20, lam=0.1, monotone=False)),
            ("20 splines, lam 0.1, monotone", dict(n_splines=20, lam=0.1, monotone=True)),
            ("10 splines, lam 1.0, monotone", dict(n_splines=10, lam=1.0, monotone=True)),
            ("10 splines, lam 5.0, monotone", dict(n_splines=10, lam=5.0, monotone=True)),
            ("6 splines,  lam 1.0, monotone", dict(n_splines=6, lam=1.0, monotone=True))]
rowsA, shapes = [], {}
for name, kw in settings:
    r, ww = evaluate(name, FINAL_VARS, Xw, y, tr, te, n_total, **kw)
    rowsA.append(r); shapes[name] = ww
A = pd.DataFrame(rowsA)
A.to_csv(OUT / "table_gam_settings.csv", index=False)

best = A.loc[A.auc_2011.idxmax(), "config"]
best_kw = dict(settings)[best]
print(f"\nbest on AUC: {best}\n")

# ------------------------------------------------------ B: variable sets ---
print("B. variable sets, using the best settings above")
drop_sets = [("all nine", []),
             ("drop Liabilities/TangibleAssets", ["Liabilities_TangibleAssets_Ratio"]),
             ("drop asset_growth", ["asset_growth"]),
             ("drop both", ["Liabilities_TangibleAssets_Ratio", "asset_growth"])]
rowsB = []
for name, drop in drop_sets:
    cols = [c for c in FINAL_VARS if c not in drop]
    rowsB.append(evaluate(name, cols, Xw, y, tr, te, n_total, **best_kw)[0])
B = pd.DataFrame(rowsB)
B.to_csv(OUT / "table_variable_sets.csv", index=False)

print("\n--- A: spline settings ---")
print(A.round(6).to_string(index=False))
print("\n--- B: variable sets ---")
print(B.round(6).to_string(index=False))

print("\nwrong-way share per variable (current settings vs best):")
cur = "current: 20 splines, lam 0.1, free"
S = pd.DataFrame({"current_%": pd.Series(shapes[cur]) * 100,
                  "best_%": pd.Series(shapes[best]) * 100}).round(1)
print(S.to_string())
S.to_csv(OUT / "table_shape_check.csv")
print(f"\nwrote tables to {OUT}/")
