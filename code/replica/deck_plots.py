"""
deck_plots.py -- every figure / table for the pitch-deck visuals, in one consistent style.

  slide 9   table_accounting_identities.csv
  slide 13  fig_winsorization.png
  slide 15  table_vif.csv
  slide 17  fig_lowess_curves.png + lowess/lowess_<var>.png
  slide 18  fig_walk_forward_roc.png
  slide 19  fig_bootstrap_roc.png
  slides 20-24  fig_partial_dependence.png + pdp/pdp_<var>.png
  slide 26  fig_calibration_step1.png, fig_calibration_roc.png (3 panels)
  slide 27  fig_calibration_step2.png

Style (validated palette, fixed colour per entity):
  blue   = the GAM / the smoothed curve   (the "final model" colour everywhere)
  orange = Logit,  aqua = Decision tree   (also told apart by line style)
  grey   = raw data points, reference lines and axes; text is always dark grey, never a series colour
"""
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.metrics import roc_auc_score, roc_curve

from predictor import calibrate_2
from preprocessor import FINAL_VARS

# ------------------------------------------------------------------ style
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
MODEL = {"GAM": dict(color=BLUE, ls="-", lw=2.2, label="GAM (final)"),
         "Logit": dict(color=ORANGE, ls="--", lw=1.6, label="Logit"),
         "DT": dict(color=AQUA, ls=":", lw=2.0, label="Decision tree")}
NICE = {"current_ratio": "Current ratio", "Adj_NetIncome_to_Assets": "Net income / assets",
        "asset_turnover_ratio": "Asset turnover", "tie": "Times interest earned",
        "cash_and_equiv": "Cash & equivalents", "eqty_tot": "Total equity",
        "Liabilities_TangibleAssets_Ratio": "Liabilities / tangible assets",
        "ocf_ratio": "Operating cash flow ratio"}
GRIDX = np.linspace(0, 1, 201)
DPI = 160


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9, "text.color": INK2,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 8.5, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
    })
    return plt


def _pct(ax, axis="y", decimals=1):
    f = PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    _plt().close(fig)


QUANT_X = "Firms ranked by {} (lowest → highest)"


# ------------------------------------------------------------------ slide 9
def identities_table(rows, out_dir):
    pd.DataFrame(rows).to_csv(out_dir / "table_accounting_identities.csv", index=False)


# ----------------------------------------------------------------- slide 13
def plot_winsorization(R_imp, var, alphas, path):
    plt = _plt()
    v = R_imp[var].replace([np.inf, -np.inf], np.nan).dropna()
    fig, axs = plt.subplots(1, len(alphas) + 1, figsize=(3.3 * (len(alphas) + 1), 3.4))
    panels = [("No capping", v)] + [(f"Capped at {a:.1%} per tail", v.clip(v.quantile(a), v.quantile(1 - a)))
                                    for a in alphas]
    for i, (ax, (title, x)) in enumerate(zip(axs, panels)):
        ax.hist(x, bins=100, color=BLUE, edgecolor="none")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(NICE.get(var, var))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{int(t):,}"))
        if i == 0:
            ax.set_ylabel("Number of firm-years")
            ax.text(0.97, 0.9, "one extreme value\nstretches the axis", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5, color=INK2)
    fig.suptitle(f"Capping outliers: {NICE.get(var, var)}", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=INK)
    _save(fig, path)


# ----------------------------------------------------------------- slide 15
def vif_table(Xw, out_dir):
    corr = Xw[FINAL_VARS].corr()
    vif = pd.Series(np.diag(np.linalg.pinv(corr.values)), index=FINAL_VARS, name="vif")
    vif.sort_values(ascending=False).to_csv(out_dir / "table_vif.csv", header=True, index_label="variable")


# ------------------------------------------------------------ slide 17 / 21-24
def _lowess_panel(ax, m, name, small=False):
    k = m["k"]
    x = np.arange(k) / k
    ax.scatter(x, m["raw_bin_pd"], s=12 if small else 16, color=MUTED, alpha=0.75, linewidths=0,
               label="Actual default rate per bucket", zorder=2)
    ax.plot(m["xs"], m["ys"], color=BLUE, lw=2.2, label="Smoothed (LOWESS)", zorder=3)
    ax.set_title(name)
    ax.set_xlabel(QUANT_X.format(name.lower()) if not small else "Firms ranked low → high")
    ax.set_ylabel("Default rate")
    _pct(ax, decimals=2 if max(np.max(m['raw_bin_pd']), np.max(m['ys'])) < 0.025 else 1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(bottom=0)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["lowest", "median", "highest"])


def plot_lowess_grid(meta, path):
    plt = _plt()
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.6))
    for ax, c in zip(axs.ravel(), FINAL_VARS):
        _lowess_panel(ax, meta[c], NICE[c], small=True)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("Default rate by variable: 50 equal-size firm buckets and the smoothed curve fed to the GAM",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_lowess_single(meta, out_dir):
    plt = _plt()
    d = out_dir / "lowess"
    d.mkdir(exist_ok=True)
    for c in FINAL_VARS:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        _lowess_panel(ax, meta[c], NICE[c])
        ax.legend(loc="upper center", fontsize=7.5)
        _save(fig, d / f"lowess_{c}.png")


# -------------------------------------------------------------- slides 20-24
def _pdp_panel(ax, gam, i, name, small=False):
    XX = gam.generate_X_grid(term=i)
    pdep, ci = gam.partial_dependence(term=i, X=XX, width=0.95)
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.fill_between(XX[:, i], ci[:, 0], ci[:, 1], color=BLUE, alpha=0.16, linewidth=0, label="95% confidence band")
    ax.plot(XX[:, i], pdep, color=BLUE, lw=2.2, label="Effect on default risk")
    ax.set_title(name)
    ax.set_xlabel("Smoothed default rate (higher = riskier firm)" if not small else "Smoothed default rate")
    ax.set_ylabel("Effect on log-odds of default")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))


def plot_partial_dependence(gam, path):
    plt = _plt()
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.6))
    for i, (ax, c) in enumerate(zip(axs.ravel(), FINAL_VARS)):
        _pdp_panel(ax, gam, i, NICE[c], small=True)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle("What the final GAM learned from each variable (above zero = raises default risk)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_pdp_single(gam, out_dir):
    plt = _plt()
    d = out_dir / "pdp"
    d.mkdir(exist_ok=True)
    for i, c in enumerate(FINAL_VARS):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        _pdp_panel(ax, gam, i, NICE[c])
        ax.legend(loc="upper left", fontsize=7.5)
        _save(fig, d / f"pdp_{c}.png")


# ----------------------------------------------------------------- slide 18
def plot_walk_forward_roc(roc_data, wf_rows, path):
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(10, 8.4), sharex=True, sharey=True)
    for ax, ty in zip(axs.ravel(), sorted(roc_data)):
        y, p = roc_data[ty]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=(0, (4, 3)))
        for name in ("Logit", "DT", "GAM"):           # GAM drawn last, on top
            fpr, tpr, _ = roc_curve(y, p[name])
            st = MODEL[name]
            ax.plot(fpr, tpr, color=st["color"], ls=st["ls"], lw=st["lw"],
                    label=f"{st['label']}  (AUC {roc_auc_score(y, p[name]):.3f})")
        ax.set_title(f"Test year {ty}  (trained on 2007–{ty - 1})")
        ax.legend(loc="lower right")
        ax.set_box_aspect(1)
    for ax in axs[1]:
        ax.set_xlabel("False positive rate")
    for ax in axs[:, 0]:
        ax.set_ylabel("True positive rate")
    fig.suptitle("The GAM ranks risky firms best in every test year", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------- slide 19
def bootstrap_roc_curves(y, preds, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {m: ([], []) for m in preds}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        for m, p in preds.items():
            fpr, tpr, _ = roc_curve(y[i], p[i])
            out[m][0].append(np.interp(GRIDX, fpr, tpr))
            out[m][1].append(roc_auc_score(y[i], p[i]))
    return {m: (np.array(t), np.array(a)) for m, (t, a) in out.items()}


def plot_bootstrap_roc(boot, n_boot, path):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 5.6), sharex=True, sharey=True, layout="constrained")
    for ax, m in zip(axs, ("GAM", "Logit", "DT")):
        tprs, aucs = boot[m]
        st = MODEL[m]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=(0, (4, 3)))
        ax.fill_between(GRIDX, np.percentile(tprs, 2.5, axis=0), np.percentile(tprs, 97.5, axis=0),
                        color=st["color"], alpha=0.30, linewidth=0, label="95% of the 200 resamples")
        ax.plot(GRIDX, tprs.mean(0), color=st["color"], lw=2, label="Mean ROC curve")
        ax.set_title(f"{st['label']}:  AUC {aucs.mean():.3f} ± {aucs.std(ddof=1):.3f}")
        ax.text(0.97, 0.06, f"range {aucs.min():.3f} – {aucs.max():.3f}", transform=ax.transAxes,
                ha="right", fontsize=8, color=INK2)
        ax.set_xlabel("False positive rate")
        ax.set_box_aspect(1)
        ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.3))
    axs[0].set_ylabel("True positive rate")
    fig.suptitle(f"Bootstrapped ROC curves on the 2011 test set ({n_boot} resamples)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------- slide 26
def plot_calibration_step1(cal_meta, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    _calib_curve(ax, cal_meta)
    ax.legend(loc="upper left")
    _save(fig, path)


def _calib_curve(ax, cal_meta):
    k = cal_meta["k"]
    ax.scatter(np.arange(k) / k, cal_meta["raw_bin_pd"], s=16, color=MUTED, alpha=0.75, linewidths=0,
               label="Actual default rate per bucket")
    ax.plot(cal_meta["xs"], cal_meta["ys"], color=BLUE, lw=2.2, label="Smoothed (LOWESS)")
    ax.set_title("Calibration step 1: predicted risk → actual default rate")
    ax.set_xlabel("Firms ranked by model score, 2011 (lowest → highest risk)")
    ax.set_ylabel("Actual default rate")
    _pct(ax, decimals=0)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(bottom=0)


def plot_calibration(cal_meta, tab, y11, pred_test, auc11, path):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8))
    _calib_curve(axs[0], cal_meta)
    axs[0].set_title("Step 1: score → actual default rate")
    axs[0].legend(loc="upper left")
    ax = axs[1]
    top = max(tab.mean_raw_gam.max(), tab.actual_default_rate.max()) * 1.05
    ax.plot([0, top], [0, top], color=MUTED, lw=0.9, ls=(0, (4, 3)), label="Perfect calibration")
    ax.plot(tab.mean_raw_gam, tab.actual_default_rate, "o-", color=MUTED, lw=1.4, ms=5, label="Raw GAM")
    ax.plot(tab.mean_step1, tab.actual_default_rate, "o-", color=BLUE, lw=2, ms=5, label="After step 1")
    ax.set_title("Predicted vs actual, 10 risk deciles")
    ax.set_xlabel("Average predicted default rate")
    ax.set_ylabel("Actual default rate (2011)")
    _pct(ax, decimals=0)
    _pct(ax, "x", decimals=0)
    ax.legend(loc="upper left")
    ax = axs[2]
    fpr, tpr, _ = roc_curve(y11, pred_test)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.plot(fpr, tpr, color=BLUE, lw=2.2)
    ax.set_title(f"ROC, trained 2007–2010, tested 2011 (AUC {auc11:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_box_aspect(1)
    _save(fig, path)


# ----------------------------------------------------------------- slide 27
def plot_calibration_step2(base_rate, world_rate, path):
    plt = _plt()
    p = np.linspace(0, 1, 401)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.plot(p, p, color=MUTED, lw=1.2, ls=(0, (4, 3)), label="No adjustment")
    for T in (0.5, 0.3, 0.1, 0.02):
        ax.plot(p, calibrate_2(p, 0.1, T), color=MUTED, lw=0.8, alpha=0.6)
    ax.plot(p, calibrate_2(p, base_rate, world_rate), color=BLUE, lw=2.4,
            label=f"Used: {base_rate:.2%} sample rate → {world_rate:.1%} real-world rate")
    ax.text(0.5, 0.55, "grey curves: other target\nbase rates (illustration)", fontsize=7.5, color=INK2)
    ax.set_xlabel("Model output probability")
    ax.set_ylabel("Final PD")
    ax.set_title("Calibration step 2: Bayesian base-rate adjustment")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    _save(fig, path)
