
import contextlib
import io
import json
import operator
import pickle
import sys
import time
import warnings
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from pygam import LogisticGAM, s
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from statsmodels.nonparametric.smoothers_lowess import lowess

import deck_plots
import predictor
from predictor import WORLD_RATE, apply_lowess_all, calibrate_2, predict_lowess_pd_efficient
from preprocessor import (ALL_VARS, ARTIFACT_DIR, FINAL_VARS, KEYS, MEDIAN_PKL, WINSOR_ALPHA,
                          WINSOR_PKL, compute_medians, compute_winsor_bounds, create_ratios, map_sector,
                          sector_rates_table, sector_risk_walk_forward,
                          fin_acc, walk_forward_impute, winsorize_with_bounds)


warnings.filterwarnings("ignore")

K = 50                                   # equal-count bins (slide 17)
# LOWESS window in number of firm-years (frac = value / N); chosen by inspecting curves (slide 17)
LOWESS_WINDOW = dict(current_ratio=100000, Adj_NetIncome_to_Assets=110000, asset_turnover_ratio=170000,
                     tie=83000, cash_and_equiv=160000, eqty_tot=100000,
                     Liabilities_TangibleAssets_Ratio=120000, ocf_ratio=110000,
                     dscr=110000, asset_coverage=110000, ebit_to_interest=110000, net_margin=110000,
                     AR_to_assets=110000, interest_to_revenue=110000, sector_risk=110000, asset_growth=110000)
CALIBRATION_WINDOW = 120000
VIF_HI, CORR_HI = 5.0, 0.70              # slide 14 selection thresholds
N_BOOT = 200                             # slide 19
XGB_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", n_jobs=4, random_state=0, eval_metric="logloss")   # untuned, our choice

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


# ------------------------------------------------------------------ slide 9
def validate_identities(raw):
    """Check each accounting identity on rows where every variable is present (slide 9)."""
    def check(name, lhs, rhs, tol):
        ok = lhs.notna() & rhs.notna() & np.isfinite(lhs) & np.isfinite(rhs)
        sat = (lhs[ok] - rhs[ok]).abs() <= tol
        r = dict(formula=name, rows_checked=int(ok.sum()), pct_satisfied=round(100 * sat.mean(), 3))
        print(f"  {name:55s} rows={r['rows_checked']:>9,}  satisfied={r['pct_satisfied']:.3f}%")
        return r

    with np.errstate(all="ignore"):
        return [
            check("prof_operations = rev_operating - COGS", raw.prof_operations,
                  raw.rev_operating - raw.COGS, 1.0),
            check("ROA = prof_operations*100/asst_tot", raw.roa, raw.prof_operations * 100 / raw.asst_tot, 0.01),
            check("ROE = profit*100/eqty_tot", raw.roe, raw.profit * 100 / raw.eqty_tot, 0.01),
            check("ROA = profit*100/asst_tot   (slide 36 definition)", raw.roa,
                  raw.profit * 100 / raw.asst_tot, 0.01),
            check("COGS = rev_operating - prof_operations", raw.COGS, raw.rev_operating - raw.prof_operations, 1.0),
            check("wc_net = asst_current - debt_st", raw.wc_net, raw.asst_current - raw.debt_st, 1.0),
        ]


# ------------------------------------------------------------- slides 6-8
def create_def_flag(df):
    """Align each default with the statement that would have been available to predict it.

    * rows with statement date 2012-12-31 are dropped (slide 7)
    * default in Jun-Dec of year Y -> flag the Dec-31 (Y-1) statement; Jan-May -> Dec-31 (Y-2)
      (5-month reporting lag, slides 6 and 8)
    * statements after the flagged one are post-default and removed (slide 7)
    """
    n0 = len(df)
    d = df[df.stmt_date != "2012-12-31"].copy()
    n_2012 = n0 - len(d)
    dd = d.groupby("id").def_date.transform("min")              # firm's default date (NaT if none)
    py = np.where(dd.dt.month >= 6, dd.dt.year - 1, dd.dt.year - 2)
    pred_date = pd.to_datetime(pd.DataFrame({"year": py, "month": 12, "day": 31}), errors="coerce")
    pred_date.index = d.index
    post_default = dd.notna() & (d.stmt_date > pred_date)
    d["def_flag"] = (dd.notna() & (d.stmt_date == pred_date)).astype(int)
    d = d[~post_default].copy()
    d["year"] = d.stmt_date.dt.year
    return d, dict(removed_2012=int(n_2012), removed_post_default=int(post_default.sum()))


# ----------------------------------------------------------- slides 14-16
def select_features(X, y, out_dir):
    """Univariate AUC, VIF split, correlation pruning of high-VIF variables (slides 14-15)."""
    auc_uni = pd.Series({c: roc_auc_score(y, X[c]) for c in X.columns})
    auc_uni = np.maximum(auc_uni, 1 - auc_uni).sort_values(ascending=False)     # orientation-free
    print("Univariate AUROC (all kept firm-years):\n" + auc_uni.round(4).to_string())
    auc_uni.to_csv(out_dir / "table_univariate_auc.csv", header=["auroc"])

    cols = list(X.columns)
    corr = X.corr()
    vif = pd.Series(np.diag(np.linalg.pinv(corr.values)), index=cols)
    print("\nVIF (full set):\n" + vif.sort_values(ascending=False).round(2).to_string())

    low = [c for c in cols if vif[c] < VIF_HI]
    high = [c for c in cols if vif[c] >= VIF_HI]
    removed = []
    while True:
        C = corr.loc[high, high].abs().values.copy()
        np.fill_diagonal(C, 0)
        if C.max() < CORR_HI:
            break
        i, j = np.unravel_index(C.argmax(), C.shape)
        drop = high[i] if auc_uni[high[i]] < auc_uni[high[j]] else high[j]
        removed.append((drop, high[i] if drop == high[j] else high[j], round(C.max(), 3)))
        high.remove(drop)
    pool = low + high
    print(f"\nLow-VIF (<{VIF_HI}) kept: {low}")
    print(f"High-VIF pairs with |corr|>={CORR_HI}: dropped the weaker-AUC member:")
    for dr, kp, cc in removed:
        print(f"   dropped {dr:34s} (kept {kp}, |corr|={cc})")
    print(f"Candidate pool ({len(pool)}): {pool}")
    print(f"\nFinal variables (deck's 8 + 4 added): {FINAL_VARS}")
    print("  of which in automatic pool:", [c for c in FINAL_VARS if c in pool])
    print("  of which NOT in automatic pool:", [c for c in FINAL_VARS if c not in pool])
    return dict(vif=vif.round(3).to_dict(), pool=pool,
                dropped=[dict(dropped=a, kept=b, corr=c) for a, b, c in removed])


# ---------------------------------------------------------------- slide 17
def fit_lowess(x, y, frac, k=K):
    """K equal-count bins -> default rate per bin -> LOWESS (quantile mapping + smoothing)."""
    order = np.argsort(x, kind="stable")
    xs_, ys_ = x[order], y[order]
    edges = np.linspace(0, len(x), k + 1, dtype=int)
    mins = np.array([xs_[edges[i]:edges[i + 1]].min() for i in range(k)])
    maxs = np.array([xs_[edges[i]:edges[i + 1]].max() for i in range(k)])
    pdb = np.array([ys_[edges[i]:edges[i + 1]].mean() for i in range(k)])
    sm = lowess(pdb, np.arange(k) / k, frac=frac, return_sorted=True)
    return dict(ratio_col=None, bin_mins=mins, bin_maxs=maxs, xs=sm[:, 0], ys=sm[:, 1], k=k,
                frac=frac, raw_bin_pd=pdb)


def fit_lowess_all(X, y, n_total):
    meta = {}
    for c in FINAL_VARS:
        meta[c] = fit_lowess(X[c].values, y, LOWESS_WINDOW[c] / n_total)
        meta[c]["ratio_col"] = c
    return meta


def new_gam(n_feat):
    return LogisticGAM(reduce(operator.add, [s(i, n_splines=20, lam=0.1) for i in range(n_feat)]))


# ---------------------------------------------------------------- slide 18
def walk_forward_comparison(R, R_imp, y, years, n_total, out_dir):
    """Train 2007..Y-1, test Y (Y = 2008..2011) for Logit, Decision Tree and Logistic GAM.

    The LOWESS curves AND the winsorization limits are learned on the training window only
    (leak-free: the test year is clipped with limits computed from earlier years). Returns the table plus
    the 2011 objects needed by the bootstrap, ablation and calibration steps.
    """
    print("  windows: train 2007..Y-1 -> test Y.   LOWESS curves are learned on the training window only")
    rows, pred2011, extra = [], {}, {}
    for variant in ("A_leak_free",):
        for test_y in range(2008, 2012):
            tr, te = years < test_y, years == test_y
            Xw = winsorize_with_bounds(R_imp, compute_winsor_bounds(R[tr], WINSOR_ALPHA))   # limits from train only
            meta = fit_lowess_all(Xw[tr], y[tr], n_total)
            Ftr, Fte = apply_lowess_all(Xw[tr], meta), apply_lowess_all(Xw[te], meta)
            ytr, yte = y[tr], y[te]
            gam = new_gam(len(FINAL_VARS)).fit(Ftr, ytr)
            lr = LogisticRegression(max_iter=2000).fit(Ftr, ytr)
            dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=500, random_state=0).fit(Ftr, ytr)
            xg = XGBClassifier(**XGB_PARAMS).fit(Ftr, ytr)               # same transformed features
            xr = XGBClassifier(**XGB_PARAMS).fit(Xw[FINAL_VARS][tr].values, ytr)   # raw winsorized ratios
            p = dict(GAM=gam.predict_proba(Fte), Logit=lr.predict_proba(Fte)[:, 1],
                     DT=dt.predict_proba(Fte)[:, 1], XGB=xg.predict_proba(Fte)[:, 1],
                     XGB_raw=xr.predict_proba(Xw[FINAL_VARS][te].values)[:, 1])
            row = dict(variant=variant, train_window=f"2007-{test_y - 1}", test_year=test_y,
                       n_train=int(tr.sum()), n_test=int(te.sum()),
                       AUC_GAM=roc_auc_score(yte, p["GAM"]), AUC_Logit=roc_auc_score(yte, p["Logit"]),
                       AUC_DT=roc_auc_score(yte, p["DT"]),
                       AUC_XGB=roc_auc_score(yte, p["XGB"]), AUC_XGB_raw=roc_auc_score(yte, p["XGB_raw"]))
            rows.append(row)
            log(f"{variant} {row['train_window']} -> {test_y}: GAM {row['AUC_GAM']:.4f} "
                f"Logit {row['AUC_Logit']:.4f} DT {row['AUC_DT']:.4f} "
                f"XGB {row['AUC_XGB']:.4f} XGB_raw {row['AUC_XGB_raw']:.4f}")
            extra.setdefault("roc", {})[test_y] = (yte, {k: p[k] for k in ("GAM", "Logit", "DT")})
            if test_y == 2011:
                pred2011[variant] = dict(p=p, y=yte)
                extra["meta_2011"], extra["Xw_2011"] = meta, Xw             # curves + clipping from 2007-2010 only
                extra["gam_2007_2010"], extra["F2011"] = gam, Fte           # calibration GAM (slide 26)
    tab = pd.DataFrame(rows)
    print("\n" + tab.round(4).to_string(index=False))
    print("\nDeck (slide 18) GAM/Logit/DT: 2008 .8282/.8078/.8141  2009 .8229/.8015/.8072  "
          "2010 .8166/.7933/.8001  2011 .8316/.8102/.8110")
    tab.to_csv(out_dir / "table_walk_forward.csv", index=False)
    return rows, pred2011, extra


# ---------------------------------------------------------------- slide 19
def bootstrap_auc(pred2011, out_dir, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for variant, dct in pred2011.items():
        y11, n = dct["y"], len(dct["y"])
        idx = [rng.integers(0, n, n) for _ in range(n_boot)]
        for name, p in dct["p"].items():
            a = np.array([roc_auc_score(y11[i], p[i]) for i in idx])
            rows.append(dict(variant=variant, model=name, mean=a.mean(), std=a.std(ddof=1),
                             min=a.min(), max=a.max(), n_boot=n_boot))
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    print("Deck: DT mean .811 / GAM .832 / Logit .810, std .004 each, min .800/.821/.800, max .819/.842/.822")
    tab.to_csv(out_dir / "table_bootstrap_auc.csv", index=False)
    return rows


# ---------------------------------------------------------------- slide 15
def ablation(Xw, y, years, meta):
    """Why cash_and_equiv / asset_turnover_ratio stay although their individual AUC is low."""
    tr, te = years <= 2010, years == 2011
    Ftr, Fte = apply_lowess_all(Xw[tr], meta), apply_lowess_all(Xw[te], meta)
    out = []
    for label, drop in [(f"all {len(FINAL_VARS)}", []), ("without cash_and_equiv", ["cash_and_equiv"]),
                        ("without asset_turnover_ratio", ["asset_turnover_ratio"]),
                        ("without both", ["cash_and_equiv", "asset_turnover_ratio"])]:
        keep = [i for i, c in enumerate(FINAL_VARS) if c not in drop]
        m = LogisticRegression(max_iter=2000).fit(Ftr[:, keep], y[tr])
        a = roc_auc_score(y[te], m.predict_proba(Fte[:, keep])[:, 1])
        out.append(dict(model=label, auc_2011=a))
        print(f"  logistic, {label:32s} AUC 2011 = {a:.4f}")
    return out


# ------------------------------------------------------------ slides 26-27
def calibrate(p_cal, y_cal, pred_test, y11, base_rate, n_total, out_dir):
    """Leak-free calibration. Step 1: the curve is fitted on the CALIBRATION year's predictions
    (p_cal, y_cal = 2010, from a 2007-2009 model) and evaluated on a different, later year
    (pred_test, y11 = 2011, same model). Step 2: Bayesian base-rate adjustment to the 2.8% world rate."""
    auc11 = roc_auc_score(y11, pred_test)
    log(f"calibration GAM (train 2007-2009) test AUC on 2011 = {auc11:.4f}; curve fitted on 2010 only")
    cal_meta = fit_lowess(p_cal, y_cal, CALIBRATION_WINDOW / n_total)
    cal_meta["ratio_col"] = "pred_test"

    p1 = predict_lowess_pd_efficient(pred_test, cal_meta)
    p2 = calibrate_2(p1, base_rate, WORLD_RATE)
    cal = pd.DataFrame(dict(raw=pred_test, step1=p1, step2=p2, y=y11))
    cal["decile"] = pd.qcut(cal.raw.rank(method="first"), 10, labels=False) + 1
    tab = cal.groupby("decile").agg(mean_raw_gam=("raw", "mean"), mean_step1=("step1", "mean"),
                                    mean_step2=("step2", "mean"), actual_default_rate=("y", "mean"))
    print("2011 by predicted-risk decile:\n" + (tab * 100).round(3).to_string() + "   (all in %)")
    print(f"\n2011 overall: actual {y11.mean() * 100:.3f}% | raw GAM {pred_test.mean() * 100:.3f}% | "
          f"after step 1 {p1.mean() * 100:.3f}% | after step 2 {p2.mean() * 100:.3f}%  "
          f"(target world rate {WORLD_RATE * 100:.1f}%)")
    res = dict(auc_2011=auc11, actual=float(y11.mean()), raw_mean=float(pred_test.mean()),
               step1_mean=float(p1.mean()), step2_mean=float(p2.mean()), world_rate=WORLD_RATE,
               sample_base_rate=base_rate,
               brier_raw=brier_score_loss(y11, pred_test), brier_step1=brier_score_loss(y11, p1),
               logloss_raw=log_loss(y11, pred_test), logloss_step1=log_loss(y11, p1))
    print({k: round(float(v), 6) for k, v in res.items()})
    tab.to_csv(out_dir / "table_calibration_deciles.csv")
    deck_plots.plot_calibration(cal_meta, tab, y11, pred_test, auc11, out_dir / "fig_calibration_roc.png")
    deck_plots.plot_calibration_step1(cal_meta, out_dir / "fig_calibration_step1.png")
    deck_plots.plot_calibration_step2(base_rate, WORLD_RATE, out_dir / "fig_calibration_step2.png")
    cal_meta["S"], cal_meta["T"] = base_rate, WORLD_RATE
    return cal_meta, res


# ------------------------------------------------------------------ main
def estimator(raw, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}

    section("0. LOAD")
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
    log(f"rows={len(raw):,} firms={raw['id'].nunique():,} "
        f"stmt_date {raw.stmt_date.min().date()}..{raw.stmt_date.max().date()} "
        f"latest default {raw.def_date.max().date()}")
    res["load"] = dict(rows=len(raw), firms=int(raw["id"].nunique()),
                       max_stmt=str(raw.stmt_date.max().date()), max_default=str(raw.def_date.max().date()))

    section("1. ACCOUNTING-IDENTITY VALIDATION + RECONSTRUCTION  (slide 9)")
    res["identities"] = validate_identities(raw)
    deck_plots.identities_table(res["identities"], out_dir)
    before = raw[["prof_operations", "rev_operating"]].isna().sum()
    raw = fin_acc(raw)
    after = raw[["prof_operations", "rev_operating"]].isna().sum()
    res["reconstruction_filled"] = dict(prof_operations=int(before.prof_operations - after.prof_operations),
                                        rev_operating=int(before.rev_operating - after.rev_operating))
    log(f"reconstruction filled {res['reconstruction_filled']}")

    section("2. ASSUMPTIONS, REMOVALS AND TARGET  (slides 6-8)")
    d, removed = create_def_flag(raw)
    y = d.def_flag.values
    years = d.year
    base_rate = float(y.mean())
    by_year = d.groupby("year").def_flag.agg(rows="size", defaults="sum", rate="mean")
    log(f"removed 2012-12-31 rows: {removed['removed_2012']:,}; removed post-default rows: "
        f"{removed['removed_post_default']:,}; kept {len(d):,} ({d['id'].nunique():,} firms); "
        f"defaults flagged {int(y.sum()):,}; base rate {base_rate:.6f}")
    print(by_year.to_string())
    by_year.to_csv(out_dir / "table_target_by_year.csv")
    res["target"] = dict(**removed, kept_rows=len(d), kept_firms=int(d["id"].nunique()),
                         defaults=int(y.sum()), base_rate=base_rate,
                         by_year=by_year.reset_index().to_dict("records"))

    section("3. RATIOS  (slides 10, 33-37)")
    R_all = create_ratios(raw)                  # every row incl. 2012: needed for winsor bounds + scoring
    log(f"{len(ALL_VARS)} variables built: {ALL_VARS}")
    sector_rates, sector_glob = sector_rates_table(d["ateco_sector"], y)     # final table, stored for scoring
    R_all["sector_risk"] = map_sector(raw["ateco_sector"], sector_rates, sector_glob)
    R = R_all.loc[d.index].copy()
    R["sector_risk"] = sector_risk_walk_forward(d["ateco_sector"], y, years)  # training: earlier years only
    miss = R.apply(lambda c: (c.isna() | np.isinf(c)).mean() * 100).round(2)
    print("  % missing-or-inf in kept rows (top 8):\n" + miss.sort_values(ascending=False).head(8).to_string())

    section("4. WALK-FORWARD IMPUTATION: firm's own past value first, then medians  (slides 11-12)")
    R_imp = walk_forward_impute(R, d[KEYS], years, log=log, firm_ids=d["id"])
    R_imp = R_imp.fillna(R_imp.median())          # first-year sector_risk / first-year asset_growth: no past
    medians = compute_medians(R_imp, d[KEYS])
    medians["sector_rates"], medians["sector_global"] = sector_rates, sector_glob   # "after all nulls are imputed ... store the medians"
    res["imputation_cells_filled"] = int(R.isna().sum().sum())

    section(f"5. WINSORIZATION  (slide 13)  alpha = {WINSOR_ALPHA:.1%} per tail, all observations to 2012")
    bounds = compute_winsor_bounds(R_all, WINSOR_ALPHA)
    Xw = winsorize_with_bounds(R_imp, bounds)
    deck_plots.plot_winsorization(R_imp, "Adj_NetIncome_to_Assets", [0.005, 0.01, 0.025, 0.05],
                                  out_dir / "fig_winsorization.png")
    assert not Xw.isna().any().any()
    btab = pd.DataFrame(bounds).T
    print(btab.round(4).to_string())
    btab.to_csv(out_dir / "table_winsor_bounds.csv")

    section("6. FEATURE SELECTION  (slides 14-16)")
    res["selection"] = select_features(Xw, y, out_dir)
    deck_plots.vif_table(Xw, out_dir)

    section("7. MODEL SELECTION: walk-forward  Logit vs Decision Tree vs Logistic GAM  (slides 17-18)")
    res["walk_forward"], pred2011, extra = walk_forward_comparison(R, R_imp, y, years.values, len(d), out_dir)
    deck_plots.plot_walk_forward_roc(extra["roc"], res["walk_forward"], out_dir / "fig_walk_forward_roc.png")

    section(f"8. BOOTSTRAP AUC, {N_BOOT} resamples of the 2011 test set  (slide 19)")
    res["bootstrap"] = bootstrap_auc(pred2011, out_dir)
    pB = pred2011["A_leak_free"]
    boot = deck_plots.bootstrap_roc_curves(pB["y"], {k: pB["p"][k] for k in ("GAM", "Logit", "DT")}, N_BOOT)
    deck_plots.plot_bootstrap_roc(boot, N_BOOT, out_dir / "fig_bootstrap_roc.png")

    section("8b. ABLATION with simple logistic regression, train<=2010 test 2011  (slide 15)")
    res["ablation"] = ablation(extra["Xw_2011"], y, years.values, extra["meta_2011"])

    section("9. FINAL MODEL: Logistic GAM on all kept firm-years  (slides 20-25)")
    meta = fit_lowess_all(Xw, y, len(d))           # final deployed model: curves on all kept rows
    F_all = apply_lowess_all(Xw, meta)
    final_gam = new_gam(len(FINAL_VARS)).fit(F_all, y)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        final_gam.summary()
    print(buf.getvalue())
    st = final_gam.statistics_
    res["final_gam"] = dict(n=len(y), edof=float(st["edof"]), loglik=float(st["loglikelihood"]),
                            AIC=float(st["AIC"]), AICc=float(st["AICc"]),
                            pseudo_r2_mcfadden=float(st["pseudo_r2"]["McFadden"]))
    print("Deck slide 25: N=835016  EDoF 143.382  LogLik -48467.06  AIC 97220.884  Pseudo R2 0.1922")
    (out_dir / "final_gam_summary.txt").write_text(buf.getvalue())
    deck_plots.plot_lowess_grid(meta, out_dir / "fig_lowess_curves.png")
    deck_plots.plot_partial_dependence(final_gam, out_dir / "fig_partial_dependence.png")
    deck_plots.plot_lowess_single(meta, out_dir)
    deck_plots.plot_pdp_single(final_gam, out_dir)

    section("10. CALIBRATION  (slides 26-27)")
    tr_c, ca_c, te_c = years.values <= 2009, years.values == 2010, years.values == 2011
    Xc = winsorize_with_bounds(R_imp, compute_winsor_bounds(R[tr_c], WINSOR_ALPHA))      # limits from 2007-2009 only
    meta_c = fit_lowess_all(Xc[tr_c], y[tr_c], len(d))                                    # curves from 2007-2009 only
    gam_c = new_gam(len(FINAL_VARS)).fit(apply_lowess_all(Xc[tr_c], meta_c), y[tr_c])
    p_cal = gam_c.predict_proba(apply_lowess_all(Xc[ca_c], meta_c))                       # calibration year 2010
    p_te = gam_c.predict_proba(apply_lowess_all(Xc[te_c], meta_c))                        # untouched test year 2011
    cal_meta, res["calibration"] = calibrate(p_cal, y[ca_c], p_te, y[te_c], base_rate, len(d), out_dir)

    section("11. DEPLOYMENT: save artifacts, score every firm-year with predictor.score  (slide 30)")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    for path, obj in ((ARTIFACT_DIR / "meta_data_for_lowess_final.pkl", meta),
                      (MEDIAN_PKL, medians), (WINSOR_PKL, bounds),
                      (ARTIFACT_DIR / "final_gam_model.pkl", final_gam),
                      (ARTIFACT_DIR / "calibration_metadata.pkl", {"pred_test": cal_meta,
                                                                    "S": base_rate, "T": WORLD_RATE})):
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        log(f"saved {path.name}")

    scored = predictor.score(raw)               # loads the pickles just written
    scored.insert(0, "stmt_date", raw["stmt_date"].dt.date.values)
    scored.insert(0, "id", raw["id"].values)
    scored["def_flag"] = d.def_flag.reindex(scored.index)       # NaN where row was excluded from training
    scored.to_csv(out_dir / "pd_predictions_all_rows.csv", index=False)
    desc = scored.pd_final.describe()
    print(desc.to_string())
    print("\nMean final PD by statement year (%):\n"
          + (scored.groupby(pd.to_datetime(scored.stmt_date).dt.year).pd_final.mean() * 100).round(3).to_string())
    res["deployment"] = dict(rows=len(scored), mean_pd=float(desc["mean"]), median_pd=float(desc["50%"]),
                             min_pd=float(desc["min"]), max_pd=float(desc["max"]),
                             nan=int(scored.pd_final.isna().sum()))
    with open(out_dir / "results.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    log("DONE")
    return res


if __name__ == "__main__":
    estimator(pd.read_csv(sys.argv[1], low_memory=False),
              sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results")
