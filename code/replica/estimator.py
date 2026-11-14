"""
Trains and compares the models, then saves the one we ship.

    python estimator.py <train_csv> [output_dir]

Everything that learns from the data (winsor bounds, sector rates, LOWESS curves) is fitted
inside each walk-forward fold on training years only, so no test year leaks in.
"""
import contextlib
import gc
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
from interpret.glassbox import ExplainableBoostingClassifier
from pygam import LogisticGAM, s
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.nonparametric.smoothers_lowess import lowess
from xgboost import XGBClassifier

import figures
import predictor
from predictor import (MODEL_PKL, WORLD_RATE, calibrate_2, ebm_design, gam_design, platt_apply,
                       platt_fit)
from preprocessor import (ALL_VARS, ARTIFACT_DIR, FINAL_VARS, GROUP_VARS, KEYS, WINSOR_ALPHA,
                          apply_group_rates, compute_medians, compute_winsor_bounds, create_ratios,
                          fin_acc, fit_group_rates, walk_forward_impute, winsorize_with_bounds)

warnings.filterwarnings("ignore")

K = 50                 # bins per variable for the LOWESS curves
LOWESS_FRAC = 0.15     # same smoothing for every variable
VIF_HI, CORR_HI = 5.0, 0.70
N_BOOT = 200
TEST_YEARS = [2008, 2009, 2010, 2011]
XGB_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", n_jobs=2, random_state=0, eval_metric="logloss")
EBM_PARAMS = dict(interactions=3, outer_bags=2, inner_bags=0, max_bins=256, n_jobs=1, random_state=0)
GAM_SPLINES, GAM_LAM = 12, 1.0
MODELS = ["Logit", "DT", "GAM", "XGB", "EBM"]

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


def validate_identities(raw):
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
            check("roa column = prof_operations*100/asst_tot (operating ROA)", raw.roa,
                  raw.prof_operations * 100 / raw.asst_tot, 0.01),
            check("roe column = profit*100/eqty_tot", raw.roe, raw.profit * 100 / raw.eqty_tot, 0.01),
            check("net-profit ROA = profit*100/asst_tot (does NOT describe the roa column)", raw.roa,
                  raw.profit * 100 / raw.asst_tot, 0.01),
        ]


def create_def_flag(df):
    """Label a statement 1 if the firm defaults within a year of the bank seeing it.

    The bank gets the Dec-31 statement around the following June, so a default in Jun-Dec of
    year Y points back to the Y-1 statement, and Jan-May of Y points back to Y-2.
    """
    n0 = len(df)
    d = df[df.stmt_date != "2012-12-31"].copy()
    n_2012 = n0 - len(d)
    dd = d.groupby("id").def_date.transform("min")
    py = np.where(dd.dt.month >= 6, dd.dt.year - 1, dd.dt.year - 2)
    pred_date = pd.to_datetime(pd.DataFrame({"year": py, "month": 12, "day": 31}), errors="coerce")
    pred_date.index = d.index
    post_default = dd.notna() & (d.stmt_date > pred_date)
    d["def_flag"] = (dd.notna() & (d.stmt_date == pred_date)).astype(int)
    d = d[~post_default].copy()
    d["year"] = d.stmt_date.dt.year
    # some defaulters have no matching statement, so they never get labelled
    firm_def = df.groupby("id").def_date.min().dropna()
    labelled = d.loc[d.def_flag == 1, "id"].unique()
    unlabelled = int((~firm_def.index.isin(labelled)).sum())
    return d, dict(removed_2012=int(n_2012), removed_post_default=int(post_default.sum()),
                   defaulting_firms=int(len(firm_def)), defaulting_firms_without_label=unlabelled)


def select_features(X, y, out_dir):
    """Univariate AUC, VIF and correlation pruning, on 2007-2010 only."""
    auc_uni = pd.Series({c: roc_auc_score(y, X[c]) for c in X.columns})
    auc_uni = np.maximum(auc_uni, 1 - auc_uni).sort_values(ascending=False)
    print("Univariate AUROC (2007-2010):\n" + auc_uni.round(4).to_string())
    auc_uni.to_csv(out_dir / "table_univariate_auc.csv", header=["auroc"])
    cols = list(X.columns)
    corr = X.corr()
    vif = pd.Series(np.diag(np.linalg.pinv(corr.values)), index=cols)
    low = [c for c in cols if vif[c] < VIF_HI]
    high = [c for c in cols if vif[c] >= VIF_HI]
    removed = []
    while len(high) > 1:
        C = corr.loc[high, high].abs().values.copy()
        np.fill_diagonal(C, 0)
        if C.max() < CORR_HI:
            break
        i, j = np.unravel_index(C.argmax(), C.shape)
        drop = high[i] if auc_uni[high[i]] < auc_uni[high[j]] else high[j]
        removed.append((drop, high[i] if drop == high[j] else high[j], round(C.max(), 3)))
        high.remove(drop)
    pool = low + high
    print(f"\nCandidate pool after VIF / correlation pruning ({len(pool)}): {pool}")
    for dr, kp, cc in removed:
        print(f"   dropped {dr:28s} (kept {kp}, |corr|={cc})")
    print(f"Model variables: {FINAL_VARS} + {GROUP_VARS}")
    print("  model variables not in the automatic pool:", [c for c in FINAL_VARS if c not in pool])
    return dict(pool=pool, auc=auc_uni.round(4).to_dict(),
                dropped=[dict(dropped=a, kept=b, corr=c) for a, b, c in removed])


def fit_lowess(x, y, frac=LOWESS_FRAC, k=K):
    order = np.argsort(x, kind="stable")
    xs_, ys_ = x[order], y[order]
    edges = np.linspace(0, len(x), k + 1, dtype=int)
    mins = np.array([xs_[edges[i]:edges[i + 1]].min() for i in range(k)])
    maxs = np.array([xs_[edges[i]:edges[i + 1]].max() for i in range(k)])
    pdb = np.array([ys_[edges[i]:edges[i + 1]].mean() for i in range(k)])
    sm = lowess(pdb, np.arange(k) / k, frac=max(frac, 3 / k), return_sorted=True)
    return dict(bin_mins=mins, bin_maxs=maxs, xs=sm[:, 0], ys=np.clip(sm[:, 1], 1e-5, 1), k=k,
                frac=frac, raw_bin_pd=pdb)


def fit_lowess_all(X, y):
    return {c: fit_lowess(X[c].values, y) for c in FINAL_VARS}


def new_gam(n_feat):
    """Curves forced to increase: the inputs are risk scores, so more score cannot mean less risk."""
    return LogisticGAM(reduce(operator.add, [s(i, n_splines=GAM_SPLINES, lam=GAM_LAM,
                                               constraints="monotonic_inc") for i in range(n_feat)]))


def prepare_fold(R_imp, keys, y, tr):
    """Fit the preprocessing on the training rows of this fold."""
    bounds = compute_winsor_bounds(R_imp[tr])
    Xw = winsorize_with_bounds(R_imp, bounds)
    rates = fit_group_rates(keys[tr], y[tr])
    G = apply_group_rates(keys, rates)
    meta = fit_lowess_all(Xw[tr], y[tr])
    return dict(bounds=bounds, Xw=Xw, rates=rates, G=G, meta=meta)


def fit_models(P, y, tr):
    Xw, G, meta = P["Xw"], P["G"], P["meta"]
    Ftr = gam_design(Xw[tr], G[tr], meta)
    Etr = ebm_design(Xw[tr], G[tr])
    m = {}
    m["Logit"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Ftr, y[tr])
    m["DT"] = DecisionTreeClassifier(max_depth=6, min_samples_leaf=500, random_state=0).fit(Ftr, y[tr])
    m["GAM"] = new_gam(Ftr.shape[1]).fit(Ftr, y[tr])
    m["XGB"] = XGBClassifier(**XGB_PARAMS).fit(Etr.values, y[tr])
    t = time.time()
    m["EBM"] = ExplainableBoostingClassifier(**EBM_PARAMS).fit(Etr, y[tr])
    log(f"   EBM fit {time.time() - t:.0f}s")
    return m


def predict_models(m, P, rows):
    Xw, G, meta = P["Xw"], P["G"], P["meta"]
    F = gam_design(Xw[rows], G[rows], meta)
    E = ebm_design(Xw[rows], G[rows])
    clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
    return dict(Logit=clip(m["Logit"].predict_proba(F)[:, 1]), DT=clip(m["DT"].predict_proba(F)[:, 1]),
                GAM=clip(m["GAM"].predict_proba(F)), XGB=clip(m["XGB"].predict_proba(E.values)[:, 1]),
                EBM=clip(m["EBM"].predict_proba(E)[:, 1]))


def paired_bootstrap(y, p, pairs, n_boot=N_BOOT, seed=0):
    """Same resamples for every model, so we can test the AUC difference directly."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    auc = {k: np.array([roc_auc_score(y[i], v[i]) for i in idx]) for k, v in p.items()}
    single = [dict(model=k, mean=a.mean(), sd=a.std(ddof=1)) for k, a in auc.items()]
    diffs = []
    for a, b in pairs:
        d = auc[a] - auc[b]
        diffs.append(dict(comparison=f"{a} - {b}", auc_gain=d.mean(), sd=d.std(ddof=1),
                          z=d.mean() / d.std(ddof=1), ci_low=np.percentile(d, 2.5),
                          ci_high=np.percentile(d, 97.5), share_positive=(d > 0).mean()))
    return pd.DataFrame(single), pd.DataFrame(diffs)


def decile_table(raw, cal, y):
    t = pd.DataFrame(dict(raw=raw, cal=cal, y=y))
    t["decile"] = pd.qcut(t.raw.rank(method="first"), 10, labels=False) + 1
    tab = t.groupby("decile").agg(pred_raw=("raw", "mean"), pred_calibrated=("cal", "mean"),
                                  actual=("y", "mean")) * 100
    tab.loc["Overall"] = [raw.mean() * 100, cal.mean() * 100, y.mean() * 100]
    return tab


def plot_reliability(tabs, path):
    plt = figures._plt()
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    top = max(t.drop("Overall").max().max() for t in tabs.values()) * 1.05
    ax.plot([0, top], [0, top], color=figures.MUTED, lw=0.9, ls=(0, (4, 3)), label="Perfect calibration")
    colors = dict(GAM=figures.BLUE, EBM=figures.AQUA, XGB=figures.ORANGE, Logit=figures.MUTED)
    for name, t in tabs.items():
        t = t.drop("Overall")
        ax.plot(t.pred_calibrated, t.actual, "o-", color=colors.get(name, "k"), lw=1.8, ms=4, label=name)
    ax.set_xlabel("Average calibrated PD (%), 10 risk deciles")
    ax.set_ylabel("Actual default rate 2011 (%)")
    ax.set_title("Out-of-sample calibration: fit on 2010, tested on 2011")
    ax.legend(loc="upper left")
    figures._save(fig, path)


def plot_ebm_shapes(ebm, path):
    plt = figures._plt()
    exp = ebm.explain_global()
    names = exp.data()["names"]
    want = [n for n in names if n in FINAL_VARS + GROUP_VARS]
    fig, axs = plt.subplots(2, 5, figsize=(17, 6.6))
    for ax, nm in zip(axs.ravel(), want):
        d = exp.data(names.index(nm))
        x, sc = np.asarray(d["names"]), np.asarray(d["scores"])
        if x.dtype.kind in "fi" and len(x) == len(sc) + 1:
            ax.step(x[:-1], sc, where="post", color=figures.AQUA, lw=1.8)
            lo, hi = np.percentile(x[:-1], [1, 99])
            ax.set_xlim(lo, hi)
        else:
            ax.plot(range(len(sc)), sc, color=figures.AQUA, lw=1.8)
        ax.axhline(0, color=figures.MUTED, lw=0.8)
        ax.set_title(figures.NICE.get(nm, nm))
        ax.set_ylabel("Effect on log-odds")
    for ax in axs.ravel()[len(want):]:
        ax.axis("off")
    fig.suptitle("What the EBM learned from each variable (above zero = raises default risk)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=figures.DPI)
    plt.close(fig)


def estimator(csv_path, out_dir):
    raw = pd.read_csv(csv_path, low_memory=False)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}

    section("0. LOAD")
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
    log(f"rows={len(raw):,} firms={raw['id'].nunique():,} latest default {raw.def_date.max().date()}")

    section("1. ACCOUNTING-IDENTITY VALIDATION + RECONSTRUCTION")
    res["identities"] = validate_identities(raw)
    figures.identities_table(res["identities"], out_dir)
    raw = fin_acc(raw)

    section("2. TARGET (5-month lag), REMOVALS")
    d, removed = create_def_flag(raw)
    y = d.def_flag.values
    years = d.year.values
    by_year = d.groupby("year").def_flag.agg(rows="size", defaults="sum", rate="mean")
    log(f"{removed} | kept {len(d):,} rows, {d['id'].nunique():,} firms, {int(y.sum()):,} defaults, "
        f"rate {y.mean():.4%}")
    print(by_year.to_string())
    by_year.to_csv(out_dir / "table_target_by_year.csv")
    res["target"] = dict(**removed, kept_rows=len(d), defaults=int(y.sum()), base_rate=float(y.mean()))

    section("3. RATIOS + WALK-FORWARD MEDIAN IMPUTATION (medians from earlier years only)")
    R = create_ratios(d)            # inf stays in, winsorization maps it to the cutoff
    keys = d[KEYS].copy()
    R_imp = walk_forward_impute(R, keys, d.year, log=log).astype("float32")
    ids = d["id"].values
    del R, raw                      # frees memory; raw gets reloaded for the harness check
    d = d[["id", "year", "def_flag"]]
    gc.collect()

    section("4. FEATURE SELECTION TABLES on 2007-2010 only")
    sel = years <= 2010
    b_sel = compute_winsor_bounds(R_imp[sel])
    X_sel = winsorize_with_bounds(R_imp[sel], b_sel)
    res["selection"] = select_features(X_sel, y[sel], out_dir)
    figures.vif_table(X_sel, out_dir)

    section("5. WALK-FORWARD: train 2007..Y-1, test Y")
    rows, store = [], {}
    for ty in TEST_YEARS:
        tr, te = years < ty, years == ty
        P = prepare_fold(R_imp, keys, y, tr)
        m = fit_models(P, y, tr)
        p = predict_models(m, P, te)
        row = dict(test_year=ty, n_train=int(tr.sum()), n_test=int(te.sum()), defaults_test=int(y[te].sum()))
        seen = np.isin(ids[te], ids[tr])
        for k in MODELS:
            row[f"AUC_{k}"] = roc_auc_score(y[te], p[k])
            row[f"LogLoss_{k}"] = log_loss(y[te], p[k])
        for k in ("GAM", "EBM"):
            row[f"AUC_{k}_seen"] = roc_auc_score(y[te][seen], p[k][seen])
            row[f"AUC_{k}_new"] = roc_auc_score(y[te][~seen], p[k][~seen])
        row["share_new_firms"] = float((~seen).mean())
        rows.append(row)
        log("test " + str(ty) + ": " + "  ".join(f"{k} {row['AUC_' + k]:.4f}" for k in MODELS)
            + f"   (new firms {row['share_new_firms']:.1%}: GAM {row['AUC_GAM_new']:.3f}, EBM {row['AUC_EBM_new']:.3f})")
        store[ty] = dict(p=p, te=te, tr=tr)
        if ty == 2010:                                  # reuse these models to score 2011
            store[ty]["p2011"] = predict_models(m, P, years == 2011)
        if ty == TEST_YEARS[-1]:                        # only the last fold is kept
            store[ty].update(P=P, m=m)
        else:
            del P, m
        gc.collect()
    wf = pd.DataFrame(rows)
    avg = wf.mean(numeric_only=True).astype(object)
    avg["test_year"] = "Average"
    wf = pd.concat([wf, avg.to_frame().T], ignore_index=True)
    print("\n" + wf[["test_year"] + [f"AUC_{k}" for k in MODELS]].to_string(index=False))
    wf.to_csv(out_dir / "table_walk_forward.csv", index=False)
    res["walk_forward"] = wf.to_dict("records")
    figures.plot_walk_forward_roc({ty: (y[store[ty]["te"]], store[ty]["p"]) for ty in TEST_YEARS},
                                     rows, out_dir / "fig_walk_forward_roc.png")

    section(f"6. PAIRED BOOTSTRAP on 2011, {N_BOOT} resamples")
    y11 = y[years == 2011]
    p11 = store[2011]["p"]
    single, diffs = paired_bootstrap(y11, p11, [("GAM", "Logit"), ("EBM", "GAM"), ("XGB", "GAM"),
                                                ("XGB", "EBM")])
    print(single.round(4).to_string(index=False))
    print("\n" + diffs.round(4).to_string(index=False))
    single.to_csv(out_dir / "table_bootstrap_auc.csv", index=False)
    diffs.to_csv(out_dir / "table_paired_bootstrap.csv", index=False)
    res["bootstrap"] = dict(single=single.to_dict("records"), paired=diffs.to_dict("records"))

    section("7. ABLATION (standardized logit, train 2007-2010, test 2011)")
    P11 = store[2011]["P"]
    tr, te = store[2011]["tr"], store[2011]["te"]
    Ftr = gam_design(P11["Xw"][tr], P11["G"][tr], P11["meta"])
    Fte = gam_design(P11["Xw"][te], P11["G"][te], P11["meta"])
    names = FINAL_VARS + GROUP_VARS
    abl = []
    for label, drop in [("all", []), ("without cash_to_assets", ["cash_to_assets"]),
                        ("without asset_turnover_ratio", ["asset_turnover_ratio"]),
                        ("without both", ["cash_to_assets", "asset_turnover_ratio"]),
                        ("without sector + legal-form rates", GROUP_VARS)]:
        keep = [i for i, c in enumerate(names) if c not in drop]
        mm = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Ftr[:, keep], y[tr])
        a = roc_auc_score(y[te], mm.predict_proba(Fte[:, keep])[:, 1])
        abl.append(dict(variables=label, auc_2011=a))
        print(f"  {label:36s} AUC 2011 = {a:.4f}")
    pd.DataFrame(abl).to_csv(out_dir / "table_ablation.csv", index=False)
    res["ablation"] = abl

    section("8. CALIBRATION: trained 2007-2009, Platt fitted on 2010, tested on 2011")
    s10 = store[2010]
    y10 = y[years == 2010]
    cal_tabs, cal_rows = {}, []
    for k in ("GAM", "EBM", "XGB", "Logit"):
        c = platt_fit(s10["p"][k], y10)
        raw11 = s10["p2011"][k]
        cal11 = platt_apply(raw11, c)
        cal_tabs[k] = decile_table(raw11, cal11, y11)
        cal_rows.append(dict(model=k, brier_raw=brier_score_loss(y11, raw11), brier_cal=brier_score_loss(y11, cal11),
                             logloss_raw=log_loss(y11, raw11), logloss_cal=log_loss(y11, cal11),
                             mean_pd_cal=cal11.mean(), actual=y11.mean()))
        print(f"\n{k}: 2011 by risk decile (%), calibrated on 2010\n" + cal_tabs[k].round(3).to_string())
    cal_summary = pd.DataFrame(cal_rows)
    print("\n" + cal_summary.round(5).to_string(index=False))
    cal_summary.to_csv(out_dir / "table_calibration_summary.csv", index=False)
    for k, t in cal_tabs.items():
        t.to_csv(out_dir / f"table_calibration_deciles_{k}.csv")
    plot_reliability({k: cal_tabs[k] for k in ("GAM", "EBM", "XGB")}, out_dir / "fig_calibration_2011.png")
    res["calibration_eval"] = cal_summary.to_dict("records")

    section("9. FINAL MODEL: lower calibrated log-loss wins")
    ll = cal_summary.set_index("model").logloss_cal
    final_type = "ebm" if ll["EBM"] < ll["GAM"] else "gam"
    log(f"calibrated log-loss 2011: GAM {ll['GAM']:.5f}  EBM {ll['EBM']:.5f}  (XGB {ll['XGB']:.5f}) "
        f"-> final model: {final_type.upper()}")
    res["final_model"] = final_type

    section("10. DEPLOYED MODEL: trained 2007-2010, calibrated on 2011")
    s11 = store[2011]
    model = s11["m"]["GAM" if final_type == "gam" else "EBM"]
    platt = platt_fit(s11["p"]["GAM" if final_type == "gam" else "EBM"], y11)
    medians = compute_medians(R_imp, keys)
    art = dict(model_type=final_type, model=model, lowess=s11["P"]["meta"], bounds=s11["P"]["bounds"],
               group_rates=s11["P"]["rates"], medians=medians, platt=platt,
               use_step2=False, S=float(y11.mean()), T=WORLD_RATE,
               trained_on="2007-2010", calibrated_on="2011")
    ARTIFACT_DIR.mkdir(exist_ok=True)
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(art, f)
    log(f"saved {MODEL_PKL.name}")

    figures.plot_lowess_grid(s11["P"]["meta"], out_dir / "fig_lowess_curves.png")
    figures.plot_lowess_single(s11["P"]["meta"], out_dir)
    figures.plot_partial_dependence(s11["m"]["GAM"], out_dir / "fig_partial_dependence.png")
    plot_ebm_shapes(s11["m"]["EBM"], out_dir / "fig_ebm_shapes.png")
    imp = pd.Series(s11["m"]["EBM"].term_importances(), index=s11["m"]["EBM"].term_names_)
    imp.sort_values(ascending=False).to_csv(out_dir / "table_ebm_importance.csv", header=["importance"])
    print("EBM term importance:\n" + imp.sort_values(ascending=False).round(4).to_string())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s11["m"]["GAM"].summary()
    (out_dir / "gam_summary.txt").write_text(buf.getvalue())

    section("11. HARNESS CHECK")
    raw = pd.read_csv(csv_path, low_memory=False)
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    scored = predictor.score(raw)
    bad = int(scored.pd_final.isna().sum() + ((scored.pd_final <= 0) | (scored.pd_final >= 1)).sum())
    log(f"scored {len(scored):,} rows, invalid PDs: {bad}, mean PD {scored.pd_final.mean():.4%}")
    scored.insert(0, "stmt_date", raw["stmt_date"].dt.date.values)
    scored.insert(0, "id", raw["id"].values)
    scored.to_csv(out_dir / "pd_predictions_all_rows.csv", index=False)
    res["deployment"] = dict(rows=len(scored), invalid=bad, mean_pd=float(scored.pd_final.mean()))
    with open(out_dir / "results.json", "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("DONE")
    return res


if __name__ == "__main__":
    estimator(sys.argv[1],
              sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results")
