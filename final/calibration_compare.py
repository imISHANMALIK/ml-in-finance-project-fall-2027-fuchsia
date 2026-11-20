"""Compare calibration options on an honest 2011 test year.

Train on <=2009, calibrate on 2010, test on 2011 -- the same split estimator.py
section 10 uses -- then compare four ways of turning the GAM score into a PD:

  raw            the GAM's own probability, no correction
  step1          LOWESS recalibration fitted on 2010   (what we currently ship)
  step1 + 2.8%   step1 then the prior shift to the borrowed 2.8% world rate
  raw + pi_T     raw then the prior shift to a pi_T derived from our own data

Run from inside mlfin_final/:
    python calibration_compare.py path/to/train-2025.csv [pi_T]
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from estimator import create_def_flag, fit_lowess, fit_lowess_all, new_gam, CALIBRATION_WINDOW
from predictor import apply_lowess_all, calibrate_2, predict_lowess_pd_efficient
from preprocessor import (FINAL_VARS, KEYS, WINSOR_ALPHA, compute_winsor_bounds, create_ratios,
                          fin_acc, map_sector, sector_rates_table, sector_risk_walk_forward,
                          walk_forward_impute, winsorize_with_bounds)

CSV = sys.argv[1]
PI_T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0196   # from label_bias.py
OLD_WORLD_RATE = 0.028
OUT = Path("reports"); OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- data ----
raw = pd.read_csv(CSV, low_memory=False)
raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
raw = fin_acc(raw)

d, _ = create_def_flag(raw)
y = d.def_flag.values
years = d.year
S = float(y.mean())
print(f"rows {len(d):,}   positives {int(y.sum()):,}   sample rate S = {100*S:.4f}%")
print(f"pi_T in use for the new option: {100*PI_T:.4f}%\n", flush=True)

# Only the nine final variables are needed here, and every step below works
# column by column, so we drop the other 29 straight away to keep memory down.
R_all = create_ratios(raw)
sector_rates, sector_glob = sector_rates_table(d["ateco_sector"], y)
R_all["sector_risk"] = map_sector(raw["ateco_sector"], sector_rates, sector_glob)
R = R_all.loc[d.index, FINAL_VARS].astype("float32").copy()
R["sector_risk"] = sector_risk_walk_forward(d["ateco_sector"], y, years).astype("float32")
keys = d[KEYS].copy()
firm_ids = d["id"].copy()
del R_all, raw
gc.collect()

R_imp = walk_forward_impute(R, keys, years, log=lambda *a: None, firm_ids=firm_ids)
R_imp = R_imp.fillna(R_imp.median()).astype("float32")
del firm_ids
gc.collect()

# ------------------------------------------------- honest 3-way split ----
tr = years.values <= 2009
ca = years.values == 2010
te = years.values == 2011

# winsor bounds from the training window only
Xc = winsorize_with_bounds(R_imp, compute_winsor_bounds(R[tr], WINSOR_ALPHA))
del R, R_imp
gc.collect()

meta = fit_lowess_all(Xc[tr], y[tr], len(d))
print("fitted LOWESS transforms", flush=True)
gam = new_gam(len(FINAL_VARS)).fit(apply_lowess_all(Xc[tr], meta), y[tr])
print("fitted GAM on <=2009", flush=True)

p_cal = gam.predict_proba(apply_lowess_all(Xc[ca], meta))
p_raw = gam.predict_proba(apply_lowess_all(Xc[te], meta))
y11 = y[te]

cal_meta = fit_lowess(p_cal, y[ca], CALIBRATION_WINDOW / len(d))
cal_meta["ratio_col"] = "pred_test"
p_step1 = predict_lowess_pd_efficient(p_raw, cal_meta)

options = {
    "raw": p_raw,
    "step1": p_step1,
    "step1 + 2.8%": calibrate_2(p_step1, S, OLD_WORLD_RATE),
    f"raw + {100*PI_T:.2f}%": calibrate_2(p_raw, S, PI_T),
}

# ------------------------------------------------------------ metrics ----
eps = 1e-6
rows = []
for name, p in options.items():
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    rows.append(dict(option=name, mean_pd_pct=100 * p.mean(),
                     log_loss=log_loss(y11, p), brier=brier_score_loss(y11, p),
                     auc=roc_auc_score(y11, p)))
M = pd.DataFrame(rows)
print(f"2011 actual default rate: {100*y11.mean():.4f}%\n")
print(M.round(6).to_string(index=False))
M.to_csv(OUT / "table_calibration_options.csv", index=False)

# ------------------------------------------------------------- deciles ---
dec = pd.qcut(pd.Series(p_raw).rank(method="first"), 10, labels=False) + 1
T = pd.DataFrame({"decile": dec.values, "actual": y11})
for name, p in options.items():
    T[name] = np.asarray(p, float)
tab = T.groupby("decile").mean() * 100
print("\n2011 by predicted-risk decile (%):")
print(tab.round(3).to_string())
tab.to_csv(OUT / "table_calibration_deciles_compare.csv")

# -------------------------------------------------------------- figure ---
fig, ax = plt.subplots(figsize=(6.2, 5.6))
lim = tab.max().max() * 1.05
ax.plot([0, lim], [0, lim], "--", color="0.6", lw=1, label="perfect calibration")
for name in options:
    ax.plot(tab[name], tab["actual"], "o-", lw=1.8, ms=5, label=name)
ax.set_xlabel("Average predicted default rate (%)")
ax.set_ylabel("Actual default rate, 2011 (%)")
ax.set_title("Calibration by risk decile, 2011 test year")
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_calibration_options.png", dpi=160)
print(f"\nwrote {OUT/'fig_calibration_options.png'}")
