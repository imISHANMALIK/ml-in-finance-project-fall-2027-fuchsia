"""
yoy_experiment.py -- EXTENSION (does not touch the core pipeline).

Question: do year-over-year (YoY) change features raise walk-forward AUC of the Logistic GAM?

Usage:  python yoy_experiment.py <train_csv> [output_dir]      (default output: ./results_yoy)

It reuses the core code (estimator / preprocessor / predictor) unchanged to build the same cleaned,
imputed, winsorized ratios, then adds YoY change features and runs the same walk-forward test
(train 2007..Y-1, test Y, Y = 2008..2011) for:
    baseline : the 8 final variables                      (should reproduce the core GAM numbers)
    + YoY    : the 8 final variables + YoY change features
Both LOWESS variants are run: A leak-free (curves from training years only), B full-sample (as in core).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import estimator as E
from predictor import apply_lowess_all
from preprocessor import (FINAL_VARS, KEYS, WINSOR_ALPHA, compute_winsor_bounds, create_ratios, fin_acc,
                          walk_forward_impute, winsorize_with_bounds)

# ratio -> name of its YoY change feature (change vs the same firm's previous-year statement)
YOY_SOURCES = ["Adj_NetIncome_to_Assets", "liab_to_asset", "ocf_ratio", "operating_margin"]
YOY_VARS = ["d_" + c for c in YOY_SOURCES]
YOY_LOWESS_WINDOW = 100000           # same order of magnitude as the core windows (not tuned)


def yoy_changes(raw, R_all):
    """Current ratio minus the same firm's previous-year ratio (NaN if no statement exactly one year earlier).

    Only the *previous* statement is used, so there is no look-ahead.
    """
    k = pd.DataFrame({"id": raw["id"].values, "date": raw["stmt_date"].values}, index=raw.index)
    order = k.sort_values(["id", "date"]).index
    ks = k.loc[order]
    prev_ok = (ks["id"].eq(ks["id"].shift(1)) &
               (ks["date"].dt.year - ks["date"].shift(1).dt.year).eq(1))
    out = pd.DataFrame(index=raw.index)
    Rb = R_all[YOY_SOURCES].replace([np.inf, -np.inf], np.nan)
    for c in YOY_SOURCES:
        v = Rb.loc[order, c]
        out.loc[order, "d_" + c] = np.where(prev_ok, v - v.shift(1), np.nan)
    return out


def lowess_meta(X, y, cols, n_total):
    meta = {}
    for c in cols:
        w = E.LOWESS_WINDOW.get(c, YOY_LOWESS_WINDOW)
        meta[c] = E.fit_lowess(X[c].values, y, w / n_total)
        meta[c]["ratio_col"] = c
    return meta


def run(raw, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
    raw = fin_acc(raw)
    d, _ = E.create_def_flag(raw)
    y, years = d.def_flag.values, d.year.values

    R_all = create_ratios(raw)
    R = R_all.loc[d.index]
    Xw = winsorize_with_bounds(walk_forward_impute(R, d[KEYS], d.year, log=lambda *_: None),
                               compute_winsor_bounds(R_all, WINSOR_ALPHA))

    # --- YoY features: built on raw rows, then restricted to kept rows
    Y_all = yoy_changes(raw, R_all)
    share = Y_all.loc[d.index].notna().mean().round(3)
    E.log(f"share of kept rows with a previous-year statement (YoY available):\n{share.to_string()}")
    Y_kept = Y_all.loc[d.index]
    # missing YoY (no prior-year statement) -> 0 = "no change"; winsorize at the same 0.5%/tail
    ybounds = compute_winsor_bounds(Y_all.fillna(0.0), WINSOR_ALPHA)
    Yw = winsorize_with_bounds(Y_kept.fillna(0.0), ybounds)
    X2 = pd.concat([Xw, Yw], axis=1)

    # --- univariate AUC of the new features
    uni = pd.Series({c: roc_auc_score(y, X2[c]) for c in YOY_VARS})
    uni = np.maximum(uni, 1 - uni)
    E.log("univariate AUC of YoY features:\n" + uni.round(4).to_string())
    uni.to_csv(out_dir / "yoy_univariate_auc.csv", header=["auroc"])

    n_total = len(d)
    sets = {"baseline_8": FINAL_VARS, "plus_yoy": FINAL_VARS + YOY_VARS}
    rows = []
    for variant in ("A_leak_free", "B_full_sample"):
        meta_full = {name: lowess_meta(X2, y, cols, n_total) for name, cols in sets.items()} \
            if variant.startswith("B") else None
        for test_y in range(2008, 2012):
            tr, te = years < test_y, years == test_y
            for name, cols in sets.items():
                meta = meta_full[name] if meta_full else lowess_meta(X2[tr], y[tr], cols, n_total)
                Ftr = apply_lowess_all(X2[tr], meta, cols)
                Fte = apply_lowess_all(X2[te], meta, cols)
                gam = E.new_gam(len(cols)).fit(Ftr, y[tr])
                lr = LogisticRegression(max_iter=2000).fit(Ftr, y[tr])
                rows.append(dict(variant=variant, test_year=test_y, features=name,
                                 AUC_GAM=roc_auc_score(y[te], gam.predict_proba(Fte)),
                                 AUC_Logit=roc_auc_score(y[te], lr.predict_proba(Fte)[:, 1])))
                E.log(f"{variant} {test_y} {name:10s} GAM {rows[-1]['AUC_GAM']:.4f} "
                      f"Logit {rows[-1]['AUC_Logit']:.4f}")

    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "yoy_walk_forward.csv", index=False)
    piv = tab.pivot_table(index=["variant", "test_year"], columns="features", values="AUC_GAM")
    piv["gain"] = piv["plus_yoy"] - piv["baseline_8"]
    avg = piv.groupby("variant").mean()
    print("\nGAM AUC, baseline vs + YoY\n" + piv.round(4).to_string())
    print("\nAverage over 2008-2011\n" + avg.round(4).to_string())
    piv.to_csv(out_dir / "yoy_gam_comparison.csv")
    return tab


if __name__ == "__main__":
    run(pd.read_csv(sys.argv[1], low_memory=False),
        sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results_yoy")
