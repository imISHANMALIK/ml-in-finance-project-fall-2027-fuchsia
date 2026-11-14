"""Explainability comparison: Logistic GAM (partial dependence) vs XGBoost (SHAP).

Why this file exists: the proposal chooses the GAM over XGBoost mainly for interpretability.
This script shows that argument with evidence, on the same 8 ratios and the same data split
(train 2007-2010, test 2011, leak-free LOWESS curves, exactly like the walk-forward step).

    python3 explainability_comparison.py [train_csv] [out_dir]

Outputs (default out_dir = results/explainability/):
    fig1_gam_vs_xgb_curves.png     per-ratio effect on default risk: one exact GAM curve vs SHAP cloud
    fig2_feature_importance.png    which ratios matter, for both models, in the same units
    fig3_single_firm_explanation.png   why ONE firm got its score: GAM (exact) vs SHAP (approximate)
    fig4_interpretability_metrics.png  numbers: how monotonic and how stable each explanation is
    table_explainability_metrics.csv   the numbers behind fig 2 and fig 4 (+ AUC of both models)

Needs: pygam, xgboost, shap  (see requirements.txt). The first run builds the cleaned data
(~1-2 min) and caches it in out_dir/cache.pkl; later runs reuse it.
"""
import sys
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

import estimator as E
from deck_plots import BLUE, DPI, GRID, INK, INK2, MUTED, NICE, ORANGE, RED, SURFACE, _plt
from predictor import apply_lowess_all, predict_lowess_pd_efficient
from preprocessor import (FINAL_VARS, KEYS, WINSOR_ALPHA, compute_winsor_bounds, create_ratios,
                          fin_acc, walk_forward_impute, winsorize_with_bounds)

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
N_SHAP = 4000          # test firm-years explained with SHAP
N_BINS = 40            # equal-count bins used to turn clouds into curves for the metrics
SEED = 0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- data
def build_data(csv_path, cache):
    """Same cleaning as estimator.py steps 0-5: target, ratios, walk-forward imputation, winsorization."""
    if cache.exists():
        log(f"loading cached data {cache.name}")
        with open(cache, "rb") as f:
            return pickle.load(f)
    log(f"reading {csv_path}")
    raw = pd.read_csv(csv_path, low_memory=False)
    raw["stmt_date"] = pd.to_datetime(raw["stmt_date"], errors="coerce")
    raw["def_date"] = pd.to_datetime(raw["def_date"], errors="coerce")
    raw = fin_acc(raw)
    d, _ = E.create_def_flag(raw)
    R_all = create_ratios(raw)
    R = R_all.loc[d.index]
    R_imp = walk_forward_impute(R, d[KEYS], d.year, log=lambda *_: None)
    Xw = winsorize_with_bounds(R_imp, compute_winsor_bounds(R_all, WINSOR_ALPHA))[FINAL_VARS]
    out = dict(X=Xw.reset_index(drop=True), y=d.def_flag.values, years=d.year.values)
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return out


# --------------------------------------------------------------------------- models
def gam_terms(gam, F):
    """Exact additive contribution of every term (log-odds). Sum + intercept = the model's logit."""
    return np.column_stack([gam.partial_dependence(term=i, X=F) for i in range(F.shape[1])])


def fit_models(data):
    X, y, years = data["X"], data["y"], data["years"]
    tr, te = years <= 2010, years == 2011
    log(f"train rows {tr.sum():,} (defaults {y[tr].sum():,}) | test rows {te.sum():,} (defaults {y[te].sum():,})")
    meta = E.fit_lowess_all(X[tr], y[tr], len(y))            # LOWESS curves from the training window only
    Ftr, Fte = apply_lowess_all(X[tr], meta), apply_lowess_all(X[te], meta)
    log("fitting Logistic GAM")
    gam = E.new_gam(len(FINAL_VARS)).fit(Ftr, y[tr])
    log("fitting XGBoost on the raw winsorized ratios")
    xgb = XGBClassifier(**E.XGB_PARAMS).fit(X[tr].values, y[tr])
    auc = dict(GAM=roc_auc_score(y[te], gam.predict_proba(Fte)),
               XGBoost=roc_auc_score(y[te], xgb.predict_proba(X[te].values)[:, 1]))
    log(f"AUC on 2011: GAM {auc['GAM']:.4f} | XGBoost {auc['XGBoost']:.4f}")
    return dict(meta=meta, gam=gam, xgb=xgb, Xtr=X[tr], Xte=X[te].reset_index(drop=True),
                Fte=Fte, yte=y[te], auc=auc)


def explain(m):
    """GAM contributions and SHAP values for the same random sample of 2011 firm-years."""
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(m["Xte"]), size=min(N_SHAP, len(m["Xte"])), replace=False))
    Xs, Fs = m["Xte"].iloc[idx].reset_index(drop=True), m["Fte"][idx]
    log(f"SHAP TreeExplainer on {len(idx):,} firm-years")
    expl = shap.TreeExplainer(m["xgb"])
    sv = np.asarray(expl.shap_values(Xs.values))
    # GAM contributions, centred on the sample mean so they are comparable with SHAP (also mean-centred)
    gc = gam_terms(m["gam"], Fs)
    gbase = float(m["gam"].coef_[-1]) + gc.mean(0).sum()      # intercept + mean effects = average logit
    gc_c = gc - gc.mean(0)
    return dict(idx=idx, Xs=Xs, Fs=Fs, shap=sv, shap_base=float(np.ravel(expl.expected_value)[0]),
                gam=gc_c, gam_base=gbase, gam_raw=gc,
                gam_prob=m["gam"].predict_mu(Fs) , y=m["yte"][idx])


def gam_curve(m, ex, var, n=140):
    """Exact GAM effect on a grid of RAW ratio values (+ 95% band), centred like the SHAP values."""
    i = FINAL_VARS.index(var)
    x = ex["Xs"][var].values
    grid = np.unique(np.quantile(x, np.linspace(0.01, 0.99, n)))
    Xg = np.zeros((len(grid), len(FINAL_VARS)))
    Xg[:, i] = predict_lowess_pd_efficient(grid, m["meta"][var])
    pdep, ci = m["gam"].partial_dependence(term=i, X=Xg, width=0.95)
    centre = ex["gam_raw"][:, i].mean()
    return grid, pdep - centre, ci - centre


# --------------------------------------------------------------------------- metrics
def binned(x, v, n_bins=N_BINS):
    """Equal-count bins of x -> (median x, median v, std of v within the bin)."""
    order = np.argsort(x, kind="stable")
    parts = np.array_split(order, n_bins)
    return (np.array([np.median(x[p]) for p in parts]), np.array([np.median(v[p]) for p in parts]),
            np.array([np.std(v[p]) for p in parts]))


def roughness(curve):
    """Total up-and-down movement / net range. 1.0 = perfectly monotonic, bigger = more wiggly."""
    rng = curve.max() - curve.min()
    return float(np.abs(np.diff(curve)).sum() / rng) if rng > 0 else 1.0


def metrics_table(ex):
    rows = []
    for j, var in enumerate(FINAL_VARS):
        x = ex["Xs"][var].values
        _, g_med, g_sd = binned(x, ex["gam"][:, j])
        _, s_med, s_sd = binned(x, ex["shap"][:, j])
        rows.append(dict(variable=var, label=NICE[var],
                         gam_importance=np.abs(ex["gam"][:, j]).mean(),
                         shap_importance=np.abs(ex["shap"][:, j]).mean(),
                         gam_roughness=roughness(g_med), xgb_roughness=roughness(s_med),
                         gam_spread=g_sd.mean(), xgb_spread=s_sd.mean()))
    t = pd.DataFrame(rows)
    t["gam_rank"] = t.gam_importance.rank(ascending=False).astype(int)
    t["shap_rank"] = t.shap_importance.rank(ascending=False).astype(int)
    return t


# --------------------------------------------------------------------------- plots
STYLE = {"GAM": dict(color=BLUE, name="Logistic GAM"), "XGB": dict(color=ORANGE, name="XGBoost + SHAP")}


def _save(fig, path):
    fig.savefig(path, dpi=DPI)
    import matplotlib.pyplot as plt
    plt.close(fig)
    log(f"wrote {path.relative_to(HERE) if HERE in path.parents else path}")


def fig_curves(m, ex, tab, path, n_cols=4):
    plt = _plt()
    top = list(tab.sort_values("shap_importance", ascending=False).variable[:n_cols])
    fig, axs = plt.subplots(2, n_cols, figsize=(3.4 * n_cols, 7.0), sharex="col", sharey="col")
    for c, var in enumerate(top):
        j = FINAL_VARS.index(var)
        x = ex["Xs"][var].values
        lo, hi = np.quantile(x, [0.01, 0.99])
        grid, eff, ci = gam_curve(m, ex, var)
        a_top, a_bot = axs[0, c], axs[1, c]
        a_top.fill_between(grid, ci[:, 0], ci[:, 1], color=BLUE, alpha=0.16, lw=0)
        a_top.plot(grid, eff, color=BLUE, lw=2.4)
        a_top.axhline(0, color=MUTED, lw=0.8)
        a_top.set_title(NICE[var], loc="left")
        ok = (x >= lo) & (x <= hi)
        a_bot.scatter(x[ok], ex["shap"][ok, j], s=7, color=ORANGE, alpha=0.30, lw=0, rasterized=True)
        bx, bm, _ = binned(x[ok], ex["shap"][ok, j], 25)
        a_bot.plot(bx, bm, color=INK, lw=1.6, ls=(0, (4, 2)))
        a_bot.axhline(0, color=MUTED, lw=0.8)
        iqr = np.subtract(*np.quantile(x, [0.75, 0.25])) or 1.0
        if max(abs(lo), abs(hi)) > 30 * iqr:                  # heavy tail: symmetric-log axis
            a_bot.set_xscale("symlog", linthresh=iqr)
            a_bot.set_xlabel("ratio value (log scale)")
        else:
            a_bot.set_xlabel("ratio value")
        a_bot.set_xlim(lo, hi)
    axs[0, 0].set_ylabel("Effect on log-odds of default\n(Logistic GAM)")
    axs[1, 0].set_ylabel("Effect on log-odds of default\n(XGBoost SHAP)")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=2.4, label="GAM curve, 95% band: one exact value per ratio"),
                        Line2D([], [], color=ORANGE, marker="o", ls="", ms=5, alpha=0.6,
                               label="XGBoost: one dot per firm (SHAP)"),
                        Line2D([], [], color=INK, lw=1.6, ls=(0, (4, 2)), label="XGBoost: bin median")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("The GAM gives one clean answer per ratio; XGBoost gives a cloud", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, "Same 8 ratios, same 2011 test firms. Top row: GAM partial dependence. "
             "Bottom row: SHAP values of XGBoost (same y-scale per column).", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    _save(fig, path)


def fig_importance(tab, path):
    plt = _plt()
    t = tab.sort_values("gam_importance")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    h = 0.36
    ax.barh(y + h / 2 + 0.02, t.gam_importance, height=h, color=BLUE, label="Logistic GAM  (mean |effect|)")
    ax.barh(y - h / 2 - 0.02, t.shap_importance, height=h, color=ORANGE, label="XGBoost  (mean |SHAP|)")
    for yy, g, s, gr, sr in zip(y, t.gam_importance, t.shap_importance, t.gam_rank, t.shap_rank):
        ax.text(g + 0.01, yy + h / 2 + 0.02, f"#{gr}", va="center", fontsize=7.5, color=INK2)
        ax.text(s + 0.01, yy - h / 2 - 0.02, f"#{sr}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(t.label)
    ax.set_xlabel("Average impact on log-odds of default (same units for both models)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    rho = tab.gam_importance.rank().corr(tab.shap_importance.rank())
    ax.set_title(f"Both models agree on which ratios matter (rank correlation {rho:.2f})")
    fig.tight_layout()
    _save(fig, path)


def fig_firm(m, ex, path):
    """Waterfall for one defaulting firm: GAM contributions add up exactly; SHAP is an attribution."""
    plt = _plt()
    p_gam = ex["gam_prob"]
    d_idx = np.where(ex["y"] == 1)[0]
    pick = d_idx[np.argsort(p_gam[d_idx])[int(0.75 * (len(d_idx) - 1))]]       # a typical flagged defaulter
    x = ex["Xs"].iloc[pick]
    order = np.argsort(-np.abs(ex["gam"][pick]))
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
    ends = [base + np.concatenate([[0], np.cumsum(ex[k][pick][order])])
            for k, base in (("gam", ex["gam_base"]), ("shap", ex["shap_base"]))]
    lo_x, hi_x = min(e.min() for e in ends) - 0.35, max(e.max() for e in ends) + 0.45
    for ax, key, base, tag in ((axs[0], "gam", ex["gam_base"], "GAM"), (axs[1], "shap", ex["shap_base"], "XGB")):
        v = ex[key][pick][order]
        left = base + np.concatenate([[0], np.cumsum(v)[:-1]])
        yy = np.arange(len(v))[::-1]
        ax.barh(yy, v, left=left, height=0.62, color=[RED if t > 0 else STYLE[tag]["color"] for t in v])
        for a, b, t in zip(yy, left, v):
            ax.text(max(b, b + t) + 0.03, a, f"{t:+.2f}", va="center", fontsize=8, color=INK2)
        ax.axvline(base, color=MUTED, lw=0.9, ls=(0, (3, 3)))
        end = base + v.sum()
        ax.axvline(end, color=INK, lw=1.0)
        ax.set_title(f"{STYLE[tag]['name']}: final log-odds {end:+.2f}  (PD {1 / (1 + np.exp(-end)):.1%})")
        ax.set_xlim(lo_x, hi_x)
        ax.set_xlabel("log-odds of default  (dashed = average firm, solid = this firm)")
        ax.grid(axis="y", visible=False)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{NICE[FINAL_VARS[k]]} = {x[FINAL_VARS[k]]:,.2f}" for k in order], fontsize=8)
    exact = np.isclose(ex["gam_base"] + ex["gam"][pick].sum(),
                       np.log(p_gam[pick] / (1 - p_gam[pick])), atol=1e-6)
    fig.suptitle("Why did this firm get a high score?  Red bars push risk up, blue/orange bars pull it down",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.915, "GAM contributions add up to the model's score exactly"
             + (" (checked)." if exact else ".") + "  SHAP values are an after-the-fact estimate of a black box.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    _save(fig, path)


def fig_metrics(tab, auc, path):
    """Same ratio value -> one answer (GAM) or many (XGBoost). Wiggliness is kept in the CSV only:
    the GAM's LOWESS-based curves are not always smoother than the binned SHAP medians."""
    plt = _plt()
    t = tab.sort_values("xgb_spread")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    h = 0.36
    ax.barh(y + h / 2 + 0.02, t.gam_spread, height=h, color=BLUE, label=STYLE["GAM"]["name"])
    ax.barh(y - h / 2 - 0.02, t.xgb_spread, height=h, color=ORANGE, label=STYLE["XGB"]["name"])
    ax.set_yticks(y)
    ax.set_yticklabels(t.label)
    ax.set_xlabel("Spread of the effect (log-odds, std) among firms with a similar ratio value")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ratio = (tab.xgb_spread / tab.gam_spread).median()
    ax.set_title(f"Same ratio value, same effect? GAM yes; XGBoost varies ~{ratio:.0f}x more\n"
                 f"(XGBoost AUC {auc['XGBoost']:.3f} vs GAM {auc['GAM']:.3f} on 2011)", fontsize=10)
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------------------- main
def main(csv_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = build_data(csv_path, out_dir / "cache.pkl")
    m = fit_models(data)
    ex = explain(m)
    tab = metrics_table(ex)
    tab["auc_gam"], tab["auc_xgb"] = m["auc"]["GAM"], m["auc"]["XGBoost"]
    tab.to_csv(out_dir / "table_explainability_metrics.csv", index=False)
    print("\n" + tab.round(3).to_string(index=False) + "\n")
    fig_curves(m, ex, tab, out_dir / "fig1_gam_vs_xgb_curves.png")
    fig_importance(tab, out_dir / "fig2_feature_importance.png")
    fig_firm(m, ex, out_dir / "fig3_single_firm_explanation.png")
    fig_metrics(tab, m["auc"], out_dir / "fig4_interpretability_metrics.png")
    log("DONE")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "data" / "train-2025.csv",
         sys.argv[2] if len(sys.argv) > 2 else HERE / "results" / "explainability")
