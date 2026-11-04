"""
deck_plots.py -- one figure / table per data visual in the pitch deck, written to results/.

  slide 9   table_accounting_identities.csv
  slide 13  fig_winsorization.png                     (slide 13 distribution comparison)
  slide 14  table_univariate_auc.csv                  (written by estimator.select_features)
  slide 15  table_vif.csv                             (VIF of the 8 final variables)
  slide 17  lowess/lowess_<var>.png                   (raw bucket PD vs LOWESS, one per variable)
  slide 18  fig_walk_forward_roc.png                  (ROC for test years 2008-2011, 3 models)
  slide 19  fig_bootstrap_roc.png                     (bootstrapped ROC bands: DT / GAM / Logit)
  slides 20-24  pdp/pdp_<var>.png                     (GAM spline term with 95 % CI, one per variable)
  slide 25  final_gam_summary.txt                     (written by estimator)
  slide 26  fig_calibration_step1.png                 (raw vs LOWESS PD on the 2011 test set)
  slide 27  fig_calibration_step2.png                 (Bayesian base-rate adjustment curves)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from predictor import calibrate_2
from preprocessor import FINAL_VARS

RED, BLUE, GREY = "#D62728", "#1F77B4", "#6B7280"
MODEL_LABEL = dict(GAM="GAM", Logit="Logit", DT="DT")
MODEL_COLOR = dict(GAM="#1F77B4", Logit="#FF7F0E", DT="#2CA02C")
GRID = np.linspace(0, 1, 201)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ------------------------------------------------------------------ slide 9
def identities_table(rows, out_dir):
    pd.DataFrame(rows).to_csv(out_dir / "table_accounting_identities.csv", index=False)


# ----------------------------------------------------------------- slide 13
def plot_winsorization(R_imp, var, alphas, path):
    """Original distribution plus the distribution after trimming alpha in each tail."""
    plt = _plt()
    v = R_imp[var].replace([np.inf, -np.inf], np.nan).dropna()
    fig, axs = plt.subplots(1, len(alphas) + 1, figsize=(3.2 * (len(alphas) + 1), 3.2))
    axs[0].hist(v, bins=100, color=BLUE)
    axs[0].set_title("Original", fontsize=9)
    for ax, a in zip(axs[1:], alphas):
        lo, hi = v.quantile(a), v.quantile(1 - a)
        ax.hist(v.clip(lo, hi), bins=100, color=BLUE)
        ax.set_title(f"Winsor @{a:.1%}", fontsize=9)
    for ax in axs:
        ax.set_xlabel(var, fontsize=7)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"Distribution Comparison for {var}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------- slide 15
def vif_table(Xw, out_dir):
    corr = Xw[FINAL_VARS].corr()
    vif = pd.Series(np.diag(np.linalg.pinv(corr.values)), index=FINAL_VARS, name="vif")
    vif.sort_values(ascending=False).to_csv(out_dir / "table_vif.csv", header=True, index_label="variable")


# ----------------------------------------------------------------- slide 17
def plot_lowess_single(meta, out_dir):
    plt = _plt()
    d = out_dir / "lowess"
    d.mkdir(exist_ok=True)
    for c in FINAL_VARS:
        m = meta[c]
        k = m["k"]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(np.arange(k) / k, m["raw_bin_pd"], "o-", color=BLUE, ms=3, lw=0.8, alpha=0.7,
                label="Raw PD per Bin (Equal Firms)")
        ax.plot(m["xs"], m["ys"], color=RED, lw=2, label="LOWESS Smoothed PD")
        ax.set_title(f"PD Curve - Raw vs LOWESS Smoothed ({c})", fontsize=9)
        ax.set_xlabel("Scaled Quantile / Bin Position (0 -> 1)", fontsize=8)
        ax.set_ylabel("Default Rate (PD)", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(d / f"lowess_{c}.png", dpi=130)
        plt.close(fig)


# ----------------------------------------------------------------- slide 18
def plot_walk_forward_roc(roc_data, wf_rows, path):
    """roc_data[test_year] = (y, {'GAM': p, 'Logit': p, 'DT': p}); wf_rows: variant-B result rows."""
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    for ax, ty in zip(axs.ravel(), sorted(roc_data)):
        y, p = roc_data[ty]
        for name in ("GAM", "Logit", "DT"):
            fpr, tpr, _ = roc_curve(y, p[name])
            ax.plot(fpr, tpr, color=MODEL_COLOR[name], lw=1.4,
                    label=f"{name} (AUC={roc_auc_score(y, p[name]):.4f})")
        ax.plot([0, 1], [0, 1], color="#9CA3AF", lw=0.8, ls="--")
        ax.set_title(f"ROC Curves - Test Year {ty}\nTrain Window: 2007-{ty - 1}", fontsize=9)
        ax.set_xlabel("False Positive Rate", fontsize=8)
        ax.set_ylabel("True Positive Rate", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------- slide 19
def bootstrap_roc_curves(y, preds, n_boot, seed=0):
    """Bootstrap the test set; return {model: (tpr matrix [n_boot, len(GRID)], aucs)}."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {m: ([], []) for m in preds}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        for m, p in preds.items():
            fpr, tpr, _ = roc_curve(y[i], p[i])
            out[m][0].append(np.interp(GRID, fpr, tpr))
            out[m][1].append(roc_auc_score(y[i], p[i]))
    return {m: (np.array(t), np.array(a)) for m, (t, a) in out.items()}


def plot_bootstrap_roc(boot, n_boot, path):
    plt = _plt()
    order = [("DT", "Decision Tree"), ("GAM", "GAM"), ("Logit", "Logit")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (m, title) in zip(axs, order):
        tprs, aucs = boot[m]
        for t in tprs:
            ax.plot(GRID, t, color="#4B2BD6", lw=0.5, alpha=0.15)
        ax.plot(GRID, tprs.mean(0), color="#FF69B4", lw=1.2, label=f"Mean ROC (AUC = {aucs.mean():.3f})")
        ax.plot([0, 1], [0, 1], color="#9CA3AF", lw=0.8, ls="--")
        txt = (f"Mean AUC: {aucs.mean():.3f}\nStd Dev AUC: {aucs.std(ddof=1):.3f}\n"
               f"Min AUC: {aucs.min():.3f}\nMax AUC: {aucs.max():.3f}\nN Bootstraps: {n_boot}")
        ax.text(0.45, 0.28, txt, fontsize=7, bbox=dict(fc="white", ec="#9CA3AF"))
        ax.set_title(f"Bootstrapped ROC Curves for {title} Model", fontsize=9)
        ax.set_xlabel("False Positive Rate", fontsize=8)
        ax.set_ylabel("True Positive Rate", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# -------------------------------------------------------------- slides 20-24
def plot_pdp_single(gam, out_dir):
    plt = _plt()
    d = out_dir / "pdp"
    d.mkdir(exist_ok=True)
    for i, c in enumerate(FINAL_VARS):
        XX = gam.generate_X_grid(term=i)
        pdep, ci = gam.partial_dependence(term=i, X=XX, width=0.95)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(XX[:, i], pdep, color=BLUE, lw=1.6)
        ax.plot(XX[:, i], ci[:, 0], color=RED, lw=1, ls="--")
        ax.plot(XX[:, i], ci[:, 1], color=RED, lw=1, ls="--")
        ax.set_title(f"Spline term for: transformed_{c}", fontsize=9)
        ax.set_xlabel(f"transformed_{c}", fontsize=8)
        ax.set_ylabel("Partial Dependence (log-odds)", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(d / f"pdp_{c}.png", dpi=130)
        plt.close(fig)


# ----------------------------------------------------------------- slide 26
def plot_calibration_step1(cal_meta, path):
    plt = _plt()
    k = cal_meta["k"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(k) / k, cal_meta["raw_bin_pd"], "o-", color=BLUE, ms=3, lw=0.8, alpha=0.7,
            label="Raw PD per Bin (Equal Firms)")
    ax.plot(cal_meta["xs"], cal_meta["ys"], color=RED, lw=2, label="LOWESS Smoothed PD")
    ax.set_title("PD Curve - Raw vs LOWESS Smoothed (pred_test)", fontsize=10)
    ax.set_xlabel("Scaled Quantile / Bin Position (0 -> 1)", fontsize=8)
    ax.set_ylabel("Default Rate (PD)", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------- slide 27
def plot_calibration_step2(base_rate, world_rate, path):
    """Final PD as a function of the model output for several target base rates (slide 27 family of curves);
    the curve actually used (sample rate -> world rate) is drawn bold."""
    plt = _plt()
    p = np.linspace(0, 1, 401)
    fig, ax = plt.subplots(figsize=(6, 5))
    for T, ls in ((0.5, "-"), (0.3, "--"), (0.1, "-."), (0.02, ":")):
        ax.plot(p, calibrate_2(p, 0.1, T), color="#9CA3AF", lw=1, ls=ls)
    ax.plot(p, p, color="black", lw=2)
    ax.plot(p, calibrate_2(p, base_rate, world_rate), color=RED, lw=2,
            label=f"used: S={base_rate:.3%} -> T={world_rate:.1%}")
    ax.set_xlabel("Model Output Probability")
    ax.set_ylabel("Final PD")
    ax.set_title("Bayesian base-rate adjustment")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
