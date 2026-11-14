"""
Retrains the model we ship on 2007-2010, calibrates on 2011 and saves it.

    python deploy_wide.py ../data/train-2025.csv ebm
    python deploy_wide.py ../data/train-2025.csv xgb
"""
import gc, pickle, sys, warnings
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

import predictor
from estimator import create_def_flag, log, section
from predictor import MODEL_PKL, WORLD_RATE, ebm_design, platt_apply, platt_fit
from preprocessor import (ARTIFACT_DIR, KEYS, WIDE_VARS, apply_group_rates, compute_medians,
                          compute_winsor_bounds, create_ratios, fin_acc, fit_group_rates,
                          walk_forward_impute, winsorize_with_bounds)

warnings.filterwarnings("ignore")

EBM_KW = dict(interactions=10, outer_bags=4, inner_bags=0, max_bins=256, n_jobs=1, random_state=0)
XGB_KW = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              tree_method="hist", n_jobs=2, random_state=0, eval_metric="logloss")


def main(csv, model_type="ebm"):
    raw = pd.read_csv(csv, low_memory=False)
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
    raw = fin_acc(raw)
    d, _ = create_def_flag(raw)
    y, years = d.def_flag.values, d.year.values
    keys = d[KEYS].copy()
    R_imp = walk_forward_impute(create_ratios(d), keys, d.year, log=log).astype("float32")
    del raw
    gc.collect()

    tr, cal = years <= 2010, years == 2011
    bounds = compute_winsor_bounds(R_imp[tr])
    Xw = winsorize_with_bounds(R_imp, bounds)
    rates = fit_group_rates(keys[tr], y[tr])
    G = apply_group_rates(keys, rates)
    Etr, Ecal = ebm_design(Xw[tr], G[tr], WIDE_VARS), ebm_design(Xw[cal], G[cal], WIDE_VARS)

    section(f"TRAIN deployed {model_type.upper()} (wide inputs) on 2007-2010: {tr.sum():,} rows")
    if model_type == "ebm":
        m = ExplainableBoostingClassifier(**EBM_KW).fit(Etr, y[tr])
        p_cal = m.predict_proba(Ecal)[:, 1]
    else:
        m = XGBClassifier(**XGB_KW).fit(Etr.values, y[tr])
        p_cal = m.predict_proba(Ecal.values)[:, 1]
    p_cal = np.clip(p_cal, 1e-6, 1 - 1e-6)
    log(f"AUC on 2011 (calibration year, out of training): {roc_auc_score(y[cal], p_cal):.4f}")
    platt = platt_fit(p_cal, y[cal])
    pc = platt_apply(p_cal, platt)
    log(f"2011 after Platt: mean PD {pc.mean():.4%} vs actual {y[cal].mean():.4%}, "
        f"log-loss {log_loss(y[cal], pc):.5f}")

    art = dict(model_type=model_type, model=m, cols=WIDE_VARS, lowess=None, bounds=bounds,
               group_rates=rates, medians=compute_medians(R_imp, keys), platt=platt,
               use_step2=False, S=float(y[cal].mean()), T=WORLD_RATE,
               trained_on="2007-2010 (wide inputs)", calibrated_on="2011")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(art, f)
    log(f"saved {MODEL_PKL.name} ({model_type}, {len(WIDE_VARS)} ratios + 2 group rates)")

    section("HARNESS CHECK on every row")
    raw = pd.read_csv(csv, low_memory=False)
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    scored = predictor.score(raw)
    bad = int(scored.pd_final.isna().sum() + ((scored.pd_final <= 0) | (scored.pd_final >= 1)).sum())
    log(f"scored {len(scored):,} rows, invalid PDs: {bad}, mean PD {scored.pd_final.mean():.4%}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ebm")
