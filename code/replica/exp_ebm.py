"""
Can an EBM get close to XGBoost? Trains on 2007-2010 and tests on 2011.

Four settings: the EBM we started with, a bigger one, a bigger one with more inputs, and
XGBoost on the same inputs as a ceiling.
"""
import sys, time, warnings
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier

from estimator import create_def_flag, fit_lowess_all, paired_bootstrap, log, section
from preprocessor import (KEYS, apply_group_rates, compute_winsor_bounds, create_ratios, fin_acc,
                          fit_group_rates, walk_forward_impute, winsorize_with_bounds, FINAL_VARS,
                          GROUP_VARS)
from predictor import platt_fit, platt_apply

warnings.filterwarnings("ignore")

WIDE_EXTRA = ["liab_to_asset", "dscr", "asset_coverage", "operating_margin", "ebit_to_assets",
              "log_assets", "neg_equity"]

def main(csv):
    raw = pd.read_csv(csv, low_memory=False)
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
    raw = fin_acc(raw)
    d, _ = create_def_flag(raw)
    y = d.def_flag.values
    years = d.year.values
    ids = d["id"].values
    R = create_ratios(d)
    R["log_assets"] = np.log1p(d["asst_tot"].clip(lower=0))
    R["neg_equity"] = (d["eqty_tot"] < 0).astype(float)
    keys = d[KEYS].copy()
    del raw
    R_imp = walk_forward_impute(R, keys, d.year, log=log).astype("float32")

    tr, te = years <= 2010, years == 2011
    bounds = compute_winsor_bounds(R_imp[tr])
    Xw = winsorize_with_bounds(R_imp, bounds)
    rates = fit_group_rates(keys[tr], y[tr])
    G = apply_group_rates(keys, rates)
    seen = np.isin(ids[te], ids[tr])
    y11 = y[te]

    base_cols = FINAL_VARS + GROUP_VARS
    wide_cols = FINAL_VARS + WIDE_EXTRA + GROUP_VARS

    def design(cols, rows):
        ratio_cols = [c for c in cols if c in Xw.columns]
        return pd.concat([Xw[ratio_cols][rows], G[GROUP_VARS][rows]], axis=1)

    # inner split for Platt: last training year (2010) as calibration proxy would reuse training
    # rows; instead hold out 20% of firms from the fit and Platt on them.
    rng = np.random.default_rng(0)
    firms = np.unique(ids[tr])
    hold = rng.choice(firms, size=len(firms) // 5, replace=False)
    inner_cal = tr & np.isin(ids, hold)
    inner_fit = tr & ~np.isin(ids, hold)
    log(f"train rows {tr.sum():,} (fit {inner_fit.sum():,} / platt {inner_cal.sum():,}), test {te.sum():,}")

    variants = {
        "A_ebm_ship": dict(cols=base_cols, model="ebm", kw=dict(interactions=3, outer_bags=2, inner_bags=0, max_bins=256, n_jobs=1, random_state=0)),
        "B_ebm_big": dict(cols=base_cols, model="ebm", kw=dict(interactions=10, outer_bags=4, inner_bags=0, max_bins=256, n_jobs=1, random_state=0)),
        "C_ebm_wide": dict(cols=wide_cols, model="ebm", kw=dict(interactions=10, outer_bags=4, inner_bags=0, max_bins=256, n_jobs=1, random_state=0)),
        "X_xgb_wide": dict(cols=wide_cols, model="xgb", kw=dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0, eval_metric="logloss")),
    }
    preds, rows_out = {}, []
    for name, v in variants.items():
        cols = v["cols"]
        Xf, Xc, Xt = design(cols, inner_fit), design(cols, inner_cal), design(cols, te)
        t0 = time.time()
        if v["model"] == "ebm":
            m = ExplainableBoostingClassifier(**v["kw"]).fit(Xf, y[inner_fit])
        else:
            m = XGBClassifier(**v["kw"]).fit(Xf.values, y[inner_fit])
            Xc, Xt = Xc.values, Xt.values
        clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
        pc, pt = clip(m.predict_proba(Xc)[:, 1]), clip(m.predict_proba(Xt)[:, 1])
        cal = platt_fit(pc, y[inner_cal])
        pt_cal = platt_apply(pt, cal)
        preds[name] = pt
        rows_out.append(dict(variant=name, n_inputs=len(cols), fit_s=round(time.time() - t0),
                             AUC=roc_auc_score(y11, pt), AUC_seen=roc_auc_score(y11[seen], pt[seen]),
                             AUC_new=roc_auc_score(y11[~seen], pt[~seen]),
                             logloss_cal=log_loss(y11, pt_cal), mean_pd_cal=pt_cal.mean(), actual=y11.mean()))
        log(f"{name}: AUC {rows_out[-1]['AUC']:.4f} (seen {rows_out[-1]['AUC_seen']:.3f} / new {rows_out[-1]['AUC_new']:.3f}) "
            f"logloss_cal {rows_out[-1]['logloss_cal']:.5f}  [{rows_out[-1]['fit_s']}s]")
        import gc; del m; gc.collect()

    tab = pd.DataFrame(rows_out)
    section("RESULTS, test 2011 (train 2007-2010, 80/20 firm-grouped fit/Platt split)")
    print(tab.round(4).to_string(index=False))
    tab.to_csv("results/table_exp_ebm.csv", index=False)
    _, diffs = paired_bootstrap(y11, preds, [("B_ebm_big", "A_ebm_ship"), ("C_ebm_wide", "B_ebm_big"),
                                             ("C_ebm_wide", "A_ebm_ship"), ("X_xgb_wide", "C_ebm_wide")])
    print("\n" + diffs.round(4).to_string(index=False))
    diffs.to_csv("results/table_exp_paired.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
