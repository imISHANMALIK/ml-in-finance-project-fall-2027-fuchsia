"""Explainable Boosting Machine (EBM) curves, next to the Logistic GAM.

    python3 ebm_curves.py [train_csv] [out_dir]

An EBM is a GAM trained with boosting: still one curve per ratio, so it stays explainable.
Same data split as explainability_comparison.py (train 2007-2010, test 2011, raw winsorized ratios).

Outputs (default out_dir = results/ebm/):
    fig_ebm_curves.png            the 8 EBM curves (with 95% bands) over the GAM curves
    fig_ebm_vs_gam_vs_xgb_auc.png AUC of GAM, EBM (additive), EBM (+interactions), XGBoost on 2011
    table_ebm_auc.csv             the AUC numbers
Needs: interpret (pip install interpret). Reuses the cached data of explainability_comparison.py.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

import explainability_comparison as X
from deck_plots import BLUE, GRID, INK, INK2, MUTED, NICE, ORANGE, _plt
from preprocessor import FINAL_VARS

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
EBM_GREEN = "#1baf7a"


def fit_ebm(data, interactions):
    X_, y, years = data["X"], data["y"], data["years"]
    tr = years <= 2010
    X.log(f"fitting EBM (interactions={interactions}) on {tr.sum():,} rows")
    return ExplainableBoostingClassifier(feature_names=FINAL_VARS, interactions=interactions,
                                         random_state=0, n_jobs=4).fit(X_[tr].values, y[tr])


def ebm_curve(ebm, var):
    """Step curve (bin edges, score, 95% band) of the EBM term for one ratio."""
    d = ebm.explain_global().data(FINAL_VARS.index(var))
    edges = np.asarray(d["names"], dtype=float)
    s, lo, hi = (np.asarray(d[k], dtype=float) for k in ("scores", "lower_bounds", "upper_bounds"))
    n = min(len(s), len(edges) - 1) if len(edges) > len(s) else len(s)
    edges, s, lo, hi = edges[:n + 1] if len(edges) > n else edges, s[:n], lo[:n], hi[:n]
    if len(edges) == len(s):                      # edges are left edges: close the last bin
        edges = np.append(edges, edges[-1])
    return edges, s, lo, hi


def fig_curves(ebm, m, ex, path):
    plt = _plt()
    fig, axs = plt.subplots(2, 4, figsize=(15.5, 7.6))
    for ax, var in zip(axs.ravel(), FINAL_VARS):
        x = ex["Xs"][var].values
        lo_x, hi_x = np.quantile(x, [0.01, 0.99])
        edges, s, lo, hi = ebm_curve(ebm, var)
        e = np.clip(edges, lo_x, hi_x)
        ax.fill_between(e, np.append(lo, lo[-1]), np.append(hi, hi[-1]), step="post",
                        color=EBM_GREEN, alpha=0.16, lw=0)
        ax.step(e, np.append(s, s[-1]), where="post", color=EBM_GREEN, lw=2.1)
        grid, eff, _ = X.gam_curve(m, ex, var)
        ax.plot(grid, eff, color=BLUE, lw=1.7, alpha=0.9)
        ax.axhline(0, color=MUTED, lw=0.8)
        iqr = np.subtract(*np.quantile(x, [0.75, 0.25])) or 1.0
        if max(abs(lo_x), abs(hi_x)) > 30 * iqr:
            ax.set_xscale("symlog", linthresh=iqr)
        ax.set_xlim(lo_x, hi_x)
        ax.set_title(NICE[var], loc="left")
    for ax in axs[:, 0]:
        ax.set_ylabel("Effect on log-odds of default")
    fig.legend(handles=[Line2D([], [], color=EBM_GREEN, lw=2.1, label="EBM curve, 95% band"),
                        Line2D([], [], color=BLUE, lw=1.7, label="Logistic GAM curve")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("An EBM also gives one curve per ratio, and it follows the GAM closely",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, "EBM trained on the raw winsorized ratios (no interactions), 2007-2010. "
             "Steps are its learned bins; log-scale x-axes where a ratio has a heavy tail.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    X._save(fig, path)


def fig_auc(tab, path):
    plt = _plt()
    t = tab.sort_values("auc")
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    cols = {"Logistic GAM": BLUE, "EBM (additive)": EBM_GREEN, "EBM (+10 interactions)": EBM_GREEN,
            "XGBoost": ORANGE}
    ax.barh(t.model, t.auc, color=[cols[k] for k in t.model], height=0.55)
    for y, a in enumerate(t.auc):
        ax.text(a + 0.001, y, f"{a:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(t.auc.min() - 0.02, t.auc.max() + 0.012)
    ax.set_xlabel("AUC on 2011 test firms (axis does not start at 0)")
    ax.grid(axis="y", visible=False)
    ax.set_title("How much accuracy does each explainable model keep?")
    fig.tight_layout()
    X._save(fig, path)


def main(csv_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = X.build_data(csv_path, HERE / "results" / "explainability" / "cache.pkl")
    m = X.fit_models(data)
    ex = X.explain(m)
    te = data["years"] == 2011
    Xte, yte = data["X"][te].values, data["y"][te]
    ebm0, ebm10 = fit_ebm(data, 0), fit_ebm(data, 10)
    tab = pd.DataFrame([
        dict(model="Logistic GAM", auc=m["auc"]["GAM"]),
        dict(model="EBM (additive)", auc=roc_auc_score(yte, ebm0.predict_proba(Xte)[:, 1])),
        dict(model="EBM (+10 interactions)", auc=roc_auc_score(yte, ebm10.predict_proba(Xte)[:, 1])),
        dict(model="XGBoost", auc=m["auc"]["XGBoost"])])
    tab.to_csv(out_dir / "table_ebm_auc.csv", index=False)
    print("\n" + tab.round(4).to_string(index=False) + "\n")
    fig_curves(ebm0, m, ex, out_dir / "fig_ebm_curves.png")
    fig_auc(tab, out_dir / "fig_ebm_vs_gam_vs_xgb_auc.png")
    X.log("DONE")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "data" / "train-2025.csv",
         sys.argv[2] if len(sys.argv) > 2 else HERE / "results" / "ebm")
