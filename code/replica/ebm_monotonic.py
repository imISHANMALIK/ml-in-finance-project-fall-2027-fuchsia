"""EBM with monotonic constraints vs the free EBM.

    python3 ebm_monotonic.py [train_csv] [out_dir]

A monotonic constraint tells the model: "if this ratio goes up, risk may only go one way (never zigzag)".
Direction per ratio is taken from the training data (sign of the Spearman correlation with default),
and the curves are smoothed a little too (smoothing_rounds). Additive EBMs only (interactions=0).

Outputs (default out_dir = results/ebm/):
    fig_ebm_monotonic_curves.png   free EBM (grey) vs monotone EBM (green) for all 8 ratios
    table_ebm_monotonic.csv        direction forced per ratio, AUC free vs monotone (2011 test)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import explainability_comparison as X
from deck_plots import GRID, INK, INK2, MUTED, NICE, _plt
from ebm_curves import EBM_GREEN, ebm_curve
from preprocessor import FINAL_VARS

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def directions(Xtr, ytr):
    """+1 = risk may only rise with the ratio, -1 = may only fall (sign of Spearman with default)."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ytr), 200000, replace=False)
    return [int(np.sign(spearmanr(Xtr[c].values[idx], ytr[idx])[0])) or 1 for c in FINAL_VARS]


def fit(Xtr, ytr, mono=None, smooth=None):
    kw = {} if mono is None else dict(monotone_constraints=mono)
    if smooth is not None:
        kw["smoothing_rounds"] = smooth
    return ExplainableBoostingClassifier(feature_names=FINAL_VARS, interactions=0, random_state=0,
                                         n_jobs=4, **kw).fit(Xtr.values, ytr)


def fig_curves(free, mono, Xsample, dirs, auc, path):
    plt = _plt()
    fig, axs = plt.subplots(2, 4, figsize=(15.5, 7.6))
    for ax, var, d in zip(axs.ravel(), FINAL_VARS, dirs):
        x = Xsample[var].values
        lo_x, hi_x = np.quantile(x, [0.01, 0.99])
        for model, color, lw, z in ((free, MUTED, 1.4, 1), (mono, EBM_GREEN, 2.4, 2)):
            edges, s, lo, hi = ebm_curve(model, var)
            e = np.clip(edges, lo_x, hi_x)
            if model is mono:
                ax.fill_between(e, np.append(lo, lo[-1]), np.append(hi, hi[-1]), step="post",
                                color=color, alpha=0.16, lw=0)
            ax.step(e, np.append(s, s[-1]), where="post", color=color, lw=lw, zorder=z)
        ax.axhline(0, color=MUTED, lw=0.8)
        iqr = np.subtract(*np.quantile(x, [0.75, 0.25])) or 1.0
        if max(abs(lo_x), abs(hi_x)) > 30 * iqr:
            ax.set_xscale("symlog", linthresh=iqr)
        ax.set_xlim(lo_x, hi_x)
        ax.set_title(f"{NICE[var]}  ({'risk only rises' if d > 0 else 'risk only falls'})", loc="left", fontsize=9)
    for ax in axs[:, 0]:
        ax.set_ylabel("Effect on log-odds of default")
    fig.legend(handles=[Line2D([], [], color=MUTED, lw=1.4, label=f"Free EBM (can zigzag), AUC {auc['free']:.3f}"),
                        Line2D([], [], color=EBM_GREEN, lw=2.4, label=f"Monotone EBM (one direction only), 95% band, AUC {auc['mono']:.3f}"),
                        Line2D([], [], color="none", label=f"Logistic GAM (reference), AUC {auc['gam']:.3f}")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Monotonic constraints remove the zigzags and keep the economic story clean",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, "Direction of each constraint comes from the training data. "
             f"AUC on 2011 test firms: free EBM {auc['free']:.3f} | monotone EBM {auc['mono']:.3f} | Logistic GAM {auc['gam']:.3f}.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    X._save(fig, path)


def main(csv_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = X.build_data(csv_path, HERE / "results" / "explainability" / "cache.pkl")
    Xall, y, years = data["X"], data["y"], data["years"]
    tr, te = years <= 2010, years == 2011
    dirs = directions(Xall[tr], y[tr])
    X.log("forced directions: " + ", ".join(f"{c}:{'+' if d > 0 else '-'}" for c, d in zip(FINAL_VARS, dirs)))
    X.log("fitting free EBM")
    free = fit(Xall[tr], y[tr])
    X.log("fitting monotone EBM")
    mono = fit(Xall[tr], y[tr], mono=dirs, smooth=500)
    auc = {k: roc_auc_score(y[te], m.predict_proba(Xall[te].values)[:, 1]) for k, m in (("free", free), ("mono", mono))}
    auc["gam"] = X.fit_models(data)["auc"]["GAM"]
    X.log(f"AUC 2011: free EBM {auc['free']:.4f} | monotone EBM {auc['mono']:.4f}")
    pd.DataFrame([dict(variable=c, direction="+" if d > 0 else "-", auc_free_ebm=auc["free"],
                       auc_monotone_ebm=auc["mono"], auc_gam=auc["gam"]) for c, d in zip(FINAL_VARS, dirs)]
                 ).to_csv(out_dir / "table_ebm_monotonic.csv", index=False)
    fig_curves(free, mono, Xall[te].sample(20000, random_state=0), dirs, auc, out_dir / "fig_ebm_monotonic_curves.png")
    X.log("DONE")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "data" / "train-2025.csv",
         sys.argv[2] if len(sys.argv) > 2 else HERE / "results" / "ebm")
