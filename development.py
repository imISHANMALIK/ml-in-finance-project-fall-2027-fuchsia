"""Model development and validation: HOW the model was built and checked (not used by the harness).

    python3 development.py [--reports_dir reports]     (needs the training CSV in this folder; ~6 min)

Regenerates every evidence table and figure in reports/:
  - data quality checks (DQA): duplicates, impossible values, accounting identity checks
  - ratio registry, denominator rules, winsor cutoffs, imputation shares, transform curves
  - walk-forward variable selection: univariate AUC, VIF, forward selection, stability
  - walk-forward validation 2008-2010 vs. 4 benchmarks, seen vs. new firms, paired bootstrap
  - explanation: partial effects, face validity, marginal effects, counterfactuals (3 firms)
  - economic value: profit curves, optimal cutoff, stress test, value of power
The final choices (selected ratios, GAM settings, pi_T) are the settings in preprocess.py.
The one-time 2011 check is recorded in DECISIONS.md (D10.6) and is not re-run here.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimate  # noqa: E402
import predict as pr  # noqa: E402
import preprocess as pp  # noqa: E402

log = logging.getLogger("development")


# ================================================================================================
# DATA QUALITY CHECKS (DQA)
# ================================================================================================
log = logging.getLogger(__name__)

# Components that cannot be negative in economic reality
NON_NEGATIVE_COLS = ["asst_tot", "asst_current", "asst_tang_fixed", "asst_intang_fixed",
                     "asst_fixed_fin", "cash_and_equiv", "AR", "rev_operating", "COGS",
                     "debt_st", "debt_lt"]


def summary_facts(df: pd.DataFrame) -> pd.DataFrame:
    """One-line facts about the dataset that later decisions rely on."""
    defaulters = df.dropna(subset=["def_date"])
    facts = {
        "rows": len(df),
        "firms": df[pp.ID_COL].nunique(),
        "firms_with_def_date": defaulters[pp.ID_COL].nunique(),
        "duplicate_id_fs_year": int(df.duplicated([pp.ID_COL, pp.YEAR_COL]).sum()),
        "firms_with_more_than_one_def_date": int((defaulters.groupby(pp.ID_COL)["def_date"].nunique() > 1).sum()),
        "min_stmt_date": df["stmt_date"].min().date(),
        "max_stmt_date": df["stmt_date"].max().date(),
        "stmt_date_not_31_dec": int((df["stmt_date"].dt.strftime("%m-%d") != "12-31").sum()),
        "fs_year_differs_from_stmt_year": int((df["stmt_date"].dt.year != df[pp.YEAR_COL]).sum()),
        "min_def_date": defaulters["def_date"].min().date(),
        "max_def_date": defaulters["def_date"].max().date(),
        "rows_assets_at_or_below_1.5MM": int((df["asst_tot"] <= pp.MIN_ASSETS_EUR).sum()),
        "rows_assets_missing": int(df["asst_tot"].isna().sum()),
    }
    return pd.DataFrame({"fact": list(facts), "value": list(facts.values())})


def rows_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Rows, firms and firms-with-a-def_date per fs_year."""
    ever = df["def_date"].notna()
    return (df.assign(ever_defaults=ever)
              .groupby(pp.YEAR_COL)
              .agg(rows=(pp.ID_COL, "size"),
                   firms=(pp.ID_COL, "nunique"),
                   rows_of_ever_defaulting_firms=("ever_defaults", "sum"))
              .reset_index())


def def_dates_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Defaulting firms by calendar year of def_date (one count per firm)."""
    firm_def = df.dropna(subset=["def_date"]).groupby(pp.ID_COL)["def_date"].first()
    return (firm_def.dt.year.value_counts().sort_index()
            .rename_axis("def_year").rename("defaulting_firms").reset_index())


def impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Negative / zero counts for items that should be >= 0, with size and risk link."""
    ever = df["def_date"].notna()
    rows = []
    for c in NON_NEGATIVE_COLS:
        if c not in df:
            continue
        neg = df[c] < 0
        rel_size = (df.loc[neg, c].abs() / df.loc[neg, "asst_tot"])
        rows.append({
            "column": c,
            "negative_rows": int(neg.sum()),
            "zero_rows": int((df[c] == 0).sum()),
            "median_abs_negative_as_share_of_assets": rel_size.median() if neg.any() else np.nan,
            "ever_default_share_if_negative": ever[neg].mean() if neg.any() else np.nan,
            "ever_default_share_all_rows": ever.mean(),
        })
    return pd.DataFrame(rows)


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Share missing per column, split by fs_year, legal_struct and ever-default status.

    Long format: one row per (column, split variable, group).
    """
    data = df.assign(ever_defaults=df["def_date"].notna())
    cols = [c for c in df.columns if c not in ("def_date",)]
    out = []
    for split in [pp.YEAR_COL, "legal_struct", "ever_defaults"]:
        shares = data[cols].isna().groupby(data[split].rename("group")).mean()
        long = shares.reset_index().melt(id_vars="group", var_name="column", value_name="share_missing")
        long = long.assign(split_by=split)
        out.append(long)
    overall = df[cols].isna().mean().rename("share_missing").rename_axis("column").reset_index()
    out.append(overall.assign(split_by="all", group="all"))
    res = pd.concat(out, ignore_index=True)[["column", "split_by", "group", "share_missing"]]
    return res[res["share_missing"] > 0]


def _match_rate(file_val, formula, tol_abs, tol_rel=0.01):
    """Share of rows (where both sides exist) where the file value equals our formula
    within max(tol_abs, tol_rel * |formula|)."""
    ok = file_val.notna() & formula.notna() & np.isfinite(formula)
    diff = (file_val[ok] - formula[ok]).abs()
    hit = diff <= np.maximum(tol_abs, tol_rel * formula[ok].abs())
    return int(ok.sum()), float(hit.mean()) if ok.any() else np.nan


def identity_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute derived columns from their components and report the match rate.

    Ratios in the file are in percent with 2 decimals, so they get a 0.011 pp
    absolute tolerance; money amounts get EUR 1 or 1% (whichever is larger).
    Rules with >= 99% match can be used for reconstruction in impute.py.
    """
    A = df["asst_tot"]
    fixed = df["asst_intang_fixed"] + df["asst_tang_fixed"] + df["asst_fixed_fin"]
    checks = [
        # (target column, formula text, formula values, absolute tolerance)
        ("roa", "100 * prof_operations / asst_tot", 100 * df["prof_operations"] / A, 0.011),
        ("roa", "100 * profit / asst_tot  (textbook ROA)", 100 * df["profit"] / A, 0.011),
        ("roe", "100 * profit / eqty_tot", 100 * df["profit"] / df["eqty_tot"], 0.011),
        ("wc_net", "asst_current - debt_st", df["asst_current"] - df["debt_st"], 1.0),
        ("margin_fin", "eqty_tot - (asst_intang_fixed + asst_tang_fixed + asst_fixed_fin)",
         df["eqty_tot"] - fixed, 1.0),
        ("prof_operations", "rev_operating - COGS", df["rev_operating"] - df["COGS"], 1.0),
        ("profit_before_tax", "prof_operations + inc_financing + prof_financing + inc_extraord",
         df["prof_operations"] + df["inc_financing"] + df["prof_financing"] + df["inc_extraord"], 1.0),
        ("prof_financing", "inc_financing - exp_financing",
         df["inc_financing"] - df["exp_financing"], 1.0),
        ("asst_tot", "fixed assets + asst_current", fixed + df["asst_current"], 1.0),
        ("asst_tot", "eqty_tot + debt_st + debt_lt + liab_lt + liab_lt_emp",
         df["eqty_tot"] + df["debt_st"] + df["debt_lt"] + df["liab_lt"] + df["liab_lt_emp"], 1.0),
    ]
    rows = []
    for target, text, formula, tol in checks:
        n, rate = _match_rate(df[target], formula, tol)
        # how many missing target values the formula could fill
        recoverable = int((df[target].isna() & formula.notna()).sum())
        rows.append({"target": target, "formula": text, "rows_compared": n,
                     "match_rate": rate, "tolerance_abs": tol, "tolerance_rel": 0.01,
                     "missing_target_recoverable": recoverable,
                     "usable_for_reconstruction": bool(rate >= 0.99)})
    return pd.DataFrame(rows)


def missing_vs_equity(df: pd.DataFrame) -> pd.DataFrame:
    """Is a blank roe / margin_fin linked to equity <= 0? (Informative missingness.)"""
    ever = df["def_date"].notna()
    eq_nonpos = df["eqty_tot"] <= 0
    rows = []
    for c in ["roe", "margin_fin"]:
        for eq_flag in [False, True]:
            for blank in [False, True]:
                m = (eq_nonpos == eq_flag) & (df[c].isna() == blank)
                rows.append({"column": c, "equity_le_0": eq_flag, "blank": blank,
                             "rows": int(m.sum()),
                             "ever_default_share": ever[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows)


def run_dqa(df: pd.DataFrame, out_dir=None) -> dict:
    """Build every DQA table and write it to reports/tables/dqa_<name>.csv."""
    out_dir = out_dir or None
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "summary": summary_facts(df),
        "rows_by_year": rows_by_year(df),
        "def_dates_by_year": def_dates_by_year(df),
        "impossible_values": impossible_values(df),
        "missingness": missingness(df),
        "identity_checks": identity_checks(df),
        "missing_vs_equity": missing_vs_equity(df),
    }
    for name, t in tables.items():
        path = out_dir / f"dqa_{name}.csv"
        t.to_csv(path, index=False)
        log.info("wrote %s (%d rows)", path.name, len(t))
    return tables


# ================================================================================================
# REPORT HELPERS: ratio registry, transform curves, decile tables
# ================================================================================================
def registry_table(registry=None) -> pd.DataFrame:
    """The ratio registry as a table (reports/tables/ratio_registry.csv)."""
    sign = {-1: "higher -> lower PD", 1: "higher -> higher PD", 0: "unclear / two-sided"}
    return pd.DataFrame([{
        "name": r.name, "label": r.label, "category": r.category, "formula": r.formula,
        "hypothesis": r.hypothesis, "expected_sign": sign[r.expected_sign],
        "denominator": r.den_text or "-",
        "rule_den_zero_num_pos": r.zero_num_pos if r.den else "-",
        "rule_den_zero_num_nonpos": r.zero_num_nonpos if r.den else "-",
        "rule_den_negative": r.negative if r.den else "-",
        "optional_needs_history": r.optional,
    } for r in (registry or pp.REGISTRY)])


def face_validity(tables: dict, registry) -> pd.DataFrame:
    """Compare each curve's observed direction with the hypothesis.

    observed_direction: rank correlation of bucket default rate with bucket position
    (+ = higher ratio -> more defaults). monotone_strength = |that correlation|.
    """
    from scipy.stats import spearmanr
    exp = {r.name: r.expected_sign for r in registry}
    rows = []
    for c, t in tables.items():
        b = pp.bucket_points(t)
        rho = spearmanr(b["u"], b["rate"])[0] if len(b) > 2 else 0.0
        curve = np.asarray(t["curve_rate"])
        turns = int((np.diff(np.sign(np.diff(curve))) != 0).sum())
        e = exp.get(c, 0)
        observed = 1 if rho > 0 else -1
        if e == 0:
            verdict = "no direction assumed (check shape)"
        elif abs(rho) < 0.5:
            verdict = "WEAK / NON-MONOTONE"
        elif observed == e:
            verdict = "matches hypothesis"
        else:
            verdict = "WRONG DIRECTION"
        rows.append({"ratio": c, "expected": {1: "+", -1: "-", 0: "0"}[e],
                     "observed": "+" if observed > 0 else "-", "monotone_strength": abs(rho),
                     "curve_min": curve.min(), "curve_max": curve.max(),
                     "curve_turning_points": turns, "verdict": verdict})
    return pd.DataFrame(rows)


def plot_curve(table: dict, label: str, expected_sign: int, path, n_note: str = ""):
    """One figure per ratio: bucket default rates (dots) and the smoothed curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    b = pp.bucket_points(table)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(b["u"] * 100, b["rate"] * 100, s=14, color="grey", label=f"default rate per bucket (k={table['k']})")
    ax.plot(np.asarray(table["curve_u"]) * 100, np.asarray(table["curve_rate"]) * 100, color="tab:blue",
            lw=2, label=f"LOWESS curve = transformed value (frac={table['frac']})")
    hyp = {-1: "expected: higher value -> fewer defaults", 1: "expected: higher value -> more defaults",
           0: "expected: no fixed direction"}[expected_sign]
    ax.set_title(f"{label}\n{hyp}", fontsize=10)
    ax.set_xlabel(f"Percentile of {label} (%)")
    ax.set_ylabel("Default rate within 12 months (%)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.text(0.01, 0.01, f"n = {table['n']:,} firm-years{n_note}. Model input: RiskCalc-style transform.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def decile_table(p, y, label: str) -> pd.DataFrame:
    """Predicted vs. actual default rate by decile of predicted PD."""
    d = pd.DataFrame({"p": p, "y": y})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10, labels=False) + 1
    t = d.groupby("decile").agg(firms=("y", "size"), predicted_pd=("p", "mean"), actual_rate=("y", "mean"))
    t["actual_over_predicted"] = t["actual_rate"] / t["predicted_pd"]
    return t.reset_index().assign(stage=label)


# ================================================================================================
# WALK-FORWARD WINDOWS
# ================================================================================================
log = logging.getLogger(__name__)

LABELS = [pp.ID_COL, pp.YEAR_COL, "ateco_sector", "legal_struct"]
TEST_YEARS = [2008, 2009, 2010, 2011]     # 2007 has no earlier year to train on


def prepare_window(labelled: pd.DataFrame, values: pd.DataFrame, ends: pd.DataFrame,
                   test_year: int, cols=None) -> dict:
    """Fit preprocessing on years < test_year; return transformed train and test inputs.

    Ratios with no training values in this window (e.g. growth ratios when training is
    fs 2007 only, which has no previous year) are skipped and listed in `skipped`.
    """
    yr = labelled[pp.YEAR_COL]
    tr, te = yr < test_year, yr == test_year
    assert yr[tr].max() < test_year, "training data must come before the test year"
    cols = list(cols or values.columns)
    skipped = [c for c in cols if values.loc[tr, c].notna().sum() == 0]
    cols = [c for c in cols if c not in skipped]

    wins = pp.Winsorizer().fit(values.loc[tr, cols])
    capped = wins.transform(values[cols], ends[cols])
    frame = pd.concat([labelled[LABELS], capped], axis=1)
    imp = pp.MedianImputer().fit(frame[tr], cols)
    filled_tr, _ = imp.transform(frame[tr])
    filled_te, _ = imp.transform(frame[te])
    y = labelled["y"]
    tables = pp.fit_curves(filled_tr[cols], y[tr].to_numpy())
    out = {
        "test_year": test_year, "cols": cols, "skipped": skipped,
        "T_train": pp.apply_curves(filled_tr[cols], tables),
        "T_test": pp.apply_curves(filled_te[cols], tables),
        "X_train": filled_tr[cols], "X_test": filled_te[cols],     # capped + imputed raw ratios
        "y_train": y[tr], "y_test": y[te],
        "id_test": labelled.loc[te, pp.ID_COL],
        "seen_test": labelled.loc[te, pp.ID_COL].isin(set(labelled.loc[tr, pp.ID_COL])),
        "tables": tables, "winsor": wins, "imputer": imp,
    }
    log.info("window %d: train %d rows, test %d rows, %d ratios, skipped %s",
             test_year, int(tr.sum()), int(te.sum()), len(cols), skipped)
    return out


def all_windows(labelled, values, ends, test_years=None, cols=None) -> list:
    return [prepare_window(labelled, values, ends, t, cols) for t in (test_years or TEST_YEARS)]


# ================================================================================================
# VARIABLE SELECTION (univariate AUC, VIF, forward selection)
# ================================================================================================
def univariate_auc(windows: list, registry) -> pd.DataFrame:
    """AUC of each transformed ratio, per test year, plus mean / SD / min across years.

    The transformed value is a default rate, so higher = riskier and AUC needs no sign flip.
    """
    cat = {r.name: r.category for r in registry}
    rows = []
    for w in windows:
        for c in w["cols"]:
            rows.append({"ratio": c, "test_year": w["test_year"],
                         "auc": roc_auc_score(w["y_test"], w["T_test"][f"t_{c}"])})
    long = pd.DataFrame(rows)
    wide = long.pivot(index="ratio", columns="test_year", values="auc")
    wide.columns = [f"auc_{c}" for c in wide.columns]
    stats = long.groupby("ratio")["auc"].agg(auc_mean="mean", auc_sd="std", auc_min="min",
                                             windows="count")
    out = stats.join(wide).reset_index()
    out.insert(1, "category", out["ratio"].map(cat))
    return out.sort_values(["category", "auc_mean"], ascending=[True, False]).reset_index(drop=True)


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each column: diagonal of the inverse correlation matrix."""
    R = np.corrcoef(((X - X.mean()) / X.std()).to_numpy(), rowvar=False)
    return pd.Series(np.diag(np.linalg.inv(np.atleast_2d(R))), index=X.columns)


# --- multivariate: logit on transformed variables, scored walk-forward ----------------
def _logodds(t):
    t = np.clip(t, 1e-6, 1 - 1e-6)
    return np.log(t / (1 - t))


def _design(w, cols):
    """Inputs = log-odds of the transformed values (each transform is a default rate)."""
    Xtr = np.column_stack([_logodds(w["T_train"][f"t_{c}"].to_numpy()) for c in cols])
    Xte = np.column_stack([_logodds(w["T_test"][f"t_{c}"].to_numpy()) for c in cols])
    mu, sd = Xtr.mean(0), Xtr.std(0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def score_set(w, cols):
    """Fit a plain logit on the window's training years, score its test year."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    Xtr, Xte = _design(w, cols)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(Xtr, w["y_train"])
    p = m.predict_proba(Xte)[:, 1]
    return {"auc": roc_auc_score(w["y_test"], p), "logloss": log_loss(w["y_test"], p)}


def forward_select(windows, candidates, max_steps=12):
    """Greedy forward selection; at each step add the candidate that most lowers the
    mean out-of-sample log-loss across the given windows. Returns the full path."""
    chosen, path = [], []
    remaining = list(candidates)
    for _ in range(min(max_steps, len(remaining))):
        trials = []
        for c in remaining:
            s = [score_set(w, chosen + [c]) for w in windows]
            trials.append((np.mean([x["logloss"] for x in s]), np.mean([x["auc"] for x in s]), c))
        ll, auc, best = min(trials)
        chosen.append(best)
        remaining.remove(best)
        path.append({"step": len(chosen), "added": best, "mean_logloss": ll, "mean_auc": auc})
    return pd.DataFrame(path)


def coefficients(windows, cols) -> pd.DataFrame:
    """Logit coefficient of each selected variable per window (positive = agrees with its curve)."""
    from sklearn.linear_model import LogisticRegression
    out = {}
    for w in windows:
        Xtr, _ = _design(w, cols)
        out[w["test_year"]] = LogisticRegression(C=1e6, max_iter=1000).fit(Xtr, w["y_train"]).coef_[0]
    return pd.DataFrame(out, index=cols)


def run_step7(windows, registry, candidates, selected, tables_dir, figures_dir):
    """Write every selection table and the correlation heatmap. Returns the final variable table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reg = {r.name: r for r in registry}
    uni = univariate_auc(windows, registry)
    uni.to_csv(tables_dir / "selection_univariate_auc.csv", index=False)

    path = forward_select(windows, candidates)
    path.to_csv(tables_dir / "selection_forward_path.csv", index=False)
    picks = {w["test_year"]: list(forward_select([w], candidates, max_steps=8)["added"]) for w in windows}
    stab = pd.DataFrame({"ratio": candidates})
    stab["times_picked_in_first_8"] = stab["ratio"].map(lambda c: sum(c in p for p in picks.values()))
    for yr, p in picks.items():
        stab[f"rank_{yr}"] = stab["ratio"].map(lambda c, p=p: p.index(c) + 1 if c in p else None)
    stab.sort_values("times_picked_in_first_8", ascending=False).to_csv(
        tables_dir / "selection_stability.csv", index=False)

    T = windows[-1]["T_train"]
    T = T.rename(columns=lambda c: c[2:])
    vif_all = vif(T[candidates]).rename("vif_candidates")
    vif_sel = vif(T[selected]).rename("vif_selected")
    pd.concat([vif_all, vif_sel], axis=1).to_csv(tables_dir / "selection_vif.csv")

    corr = T[candidates].corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [reg[c].label for c in candidates]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(len(candidates)):
        for j in range(len(candidates)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, ax=ax, label="Correlation of transformed values")
    ax.set_title(f"Correlation of transformed candidate ratios\n"
                 f"n = {len(T):,} firm-years, training years fs 2007-2010", fontsize=10)
    fig.tight_layout()
    fig.savefig(figures_dir / "selection_correlation_heatmap.png", dpi=120)
    plt.close(fig)

    coef = coefficients(windows, selected)
    coef.to_csv(tables_dir / "selection_coefficients_by_window.csv")
    u = uni.set_index("ratio")
    sign = {-1: "higher -> lower PD", 1: "higher -> higher PD", 0: "two-sided"}
    final = pd.DataFrame([{
        "name": c, "label": reg[c].label, "category": reg[c].category, "hypothesis": reg[c].hypothesis,
        "expected_sign": sign[reg[c].expected_sign],
        "observed_in_model": "agrees in all windows" if (coef.loc[c] > 0).all() else "DISAGREES in some window",
        "univariate_auc_mean": u.loc[c, "auc_mean"], "univariate_auc_sd": u.loc[c, "auc_sd"],
        "times_picked_in_first_8": int(stab.set_index("ratio").loc[c, "times_picked_in_first_8"]),
        "vif_in_final_set": vif_sel[c],
    } for c in selected])
    final.to_csv(tables_dir / "selection_final_variables.csv", index=False)
    return final


# ================================================================================================
# BENCHMARK MODELS
# ================================================================================================
def _std(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _logit(Xtr, y):
    # very weak penalty = plain maximum-likelihood logit; standardised inputs keep the solver stable
    return LogisticRegression(C=1e6, max_iter=2000).fit(Xtr, y)


def altman_inputs(X):
    """Altman (1968) ratios available in this data. X2 (retained earnings / assets) has no column.

    X1 working capital / assets, X3 EBIT / assets (= roa), X4 book equity / total liabilities,
    X5 sales / assets. X4 = (1 - L/A) / (L/A), from the capped liabilities/assets ratio.
    """
    lta = np.clip(X["liabilities_to_assets"].to_numpy(), 1e-3, None)
    return np.column_stack([X["wc_to_assets"], X["roa"], (1 - lta) / lta, X["asset_turnover"]])


def run_all(w) -> dict:
    """Fit every model on the window's training rows; return PDs for its test rows."""
    cols = pp.SELECTED
    y = w["y_train"].to_numpy()
    out = {}
    g = pr.fit_gam(w["T_train"], y, cols, pp.GAM_N_SPLINES, pp.GAM_LAM, pp.GAM_SCALE)
    out["GAM"] = pr.predict_gam(g, w["T_test"])

    Ttr, Tte = pr.to_inputs(w["T_train"], cols, "rate"), pr.to_inputs(w["T_test"], cols, "rate")
    a, b = _std(Ttr, Tte)
    out["Logit on transformed ratios"] = _logit(a, y).predict_proba(b)[:, 1]

    a, b = _std(w["X_train"][cols].to_numpy(), w["X_test"][cols].to_numpy())
    out["Logit on raw ratios"] = _logit(a, y).predict_proba(b)[:, 1]

    tree = DecisionTreeClassifier(max_depth=6, min_samples_leaf=1000, random_state=pp.SEED)
    out["Decision tree"] = tree.fit(w["X_train"][cols].to_numpy(), y).predict_proba(
        w["X_test"][cols].to_numpy())[:, 1]

    a, b = _std(altman_inputs(w["X_train"]), altman_inputs(w["X_test"]))
    out["Altman-style logit (4 of 5 ratios)"] = _logit(a, y).predict_proba(b)[:, 1]
    return {k: np.clip(v, *pp.PD_CLIP) for k, v in out.items()}


# ================================================================================================
# PAIRED BOOTSTRAP
# ================================================================================================
def _auc_prep(p, y):
    vals, inv = np.unique(p, return_inverse=True)       # ties share one group
    return inv, len(vals)


def weighted_auc(inv, n_groups, y, w):
    """AUC with row weights; ties count one half."""
    pos = np.bincount(inv, weights=w * y, minlength=n_groups)
    neg = np.bincount(inv, weights=w * (1 - y), minlength=n_groups)
    neg_below = np.cumsum(neg) - neg
    return float((pos * (neg_below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def weighted_loglik(p, y, w):
    """Mean log-likelihood per firm-year (higher = better; = minus log-loss)."""
    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    return float((w * ll).sum() / w.sum())


def paired_bootstrap(preds: dict, y, reference: str, reps: int = 1000, seed: int = 42) -> tuple:
    """Return (per-replication table, summary of reference minus each other model)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    prep = {k: _auc_prep(p, y) for k, p in preds.items()}
    rows = []
    for r in range(reps):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        row = {"rep": r}
        for k, p in preds.items():
            row[f"auc|{k}"] = weighted_auc(*prep[k], y, w)
            row[f"ll|{k}"] = weighted_loglik(p, y, w)
        rows.append(row)
    reps_df = pd.DataFrame(rows)
    summary = []
    for k in preds:
        if k == reference:
            continue
        for metric in ("auc", "ll"):
            diff = reps_df[f"{metric}|{reference}"] - reps_df[f"{metric}|{k}"]
            summary.append({"comparison": f"{reference} minus {k}", "metric": "AUC" if metric == "auc"
                            else "log-likelihood per firm-year",
                            "mean_diff": diff.mean(), "sd": diff.std(),
                            "ci95_low": diff.quantile(0.025), "ci95_high": diff.quantile(0.975),
                            "share_reference_wins": (diff > 0).mean()})
    return reps_df, pd.DataFrame(summary)


# ================================================================================================
# EXPLANATION (partial effects, marginal effects, counterfactuals)
# ================================================================================================
def partial_effects_figure(model, tables, T_train, registry, path, n_note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g, cols = model["gam"], model["cols"]
    reg = {r.name: r for r in registry}
    u = np.linspace(0.01, 0.99, 99)
    med = T_train[[f"t_{c}" for c in cols]].median().to_numpy()
    fig, axes = plt.subplots(2, int(np.ceil(len(cols) / 2)), figsize=(18, 8.5), sharey=True)
    rows = []
    for i, (c, ax) in enumerate(zip(cols, axes.ravel())):
        tab = tables[c]
        XX = np.tile(med, (len(u), 1))
        XX[:, i] = np.interp(u, tab["curve_u"], tab["curve_rate"])
        pdep, ci = g.partial_dependence(term=i, X=XX, width=0.95)
        ax.fill_between(u * 100, ci[:, 0], ci[:, 1], alpha=.2, label="95% CI")
        ax.plot(u * 100, pdep, lw=2, label="GAM effect")
        ax.axhline(0, color="grey", lw=.8)
        sign = reg[c].expected_sign
        ax.set_title(f"{reg[c].label}\nexpected: higher -> {'safer' if sign < 0 else 'riskier'}", fontsize=9)
        ax.set_xlabel("Percentile of ratio (%)")
        ax.grid(alpha=.3)
        want = -1 if sign < 0 else 1
        rows.append({"ratio": c, "label": reg[c].label, "category": reg[c].category,
                     "expected": "higher -> safer" if sign < 0 else "higher -> riskier",
                     "odds_ratio_worst_vs_best_end": float(np.exp(pdep.max() - pdep.min())),
                     "share_of_range_moving_expected_way": float((np.sign(np.diff(pdep)) == want).mean())})
    for ax in axes[:, 0]:
        ax.set_ylabel("Effect on default risk (log-odds)")
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle(f"Final logistic GAM partial effects | {n_note}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return pd.DataFrame(rows)


def marginal_effects(values, ends, labels, params, sd, pd_fn, h=0.1) -> pd.DataFrame:
    """dPD for +h*SD and -h*SD of each ratio, per firm (rows of `values`)."""
    base = np.asarray(pd_fn(values, ends, labels, params))
    out = {"pd": base}
    for c in values.columns:
        up, dn = values.copy(), values.copy()
        up[c] = up[c] + h * sd[c]
        dn[c] = dn[c] - h * sd[c]
        out[f"dPD_+{h}SD_{c}"] = np.asarray(pd_fn(up, ends, labels, params)) - base
        out[f"dPD_-{h}SD_{c}"] = np.asarray(pd_fn(dn, ends, labels, params)) - base
    return pd.DataFrame(out, index=values.index)


def counterfactuals(values, ends, labels, params, medians, decile_edges, pd_fn) -> pd.DataFrame:
    base = np.asarray(pd_fn(values, ends, labels, params))
    rows = []
    for c in values.columns:
        alt, alt_e = values.copy(), ends.copy()
        alt[c] = medians[c]
        alt_e[c] = 0
        p = np.asarray(pd_fn(alt, alt_e, labels, params))
        for i, idx in enumerate(values.index):
            rows.append({"firm": idx, "ratio": c, "value": values.at[idx, c], "median": medians[c],
                         "pd_now": base[i], "pd_if_median": p[i],
                         "decile_now": int(np.searchsorted(decile_edges, base[i]) + 1),
                         "decile_if_median": int(np.searchsorted(decile_edges, p[i]) + 1)})
    return pd.DataFrame(rows)


# ================================================================================================
# ECONOMIC VALUE
# ================================================================================================
MARGIN = 0.02
LGD = 0.45
GRID = np.round(np.arange(0.0, 0.401, 0.01), 2)


def profit_curve(p, y, w=None, margin=MARGIN, lgd=LGD, grid=GRID) -> np.ndarray:
    p, y = np.asarray(p), np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    order = np.argsort(-p, kind="stable")                       # riskiest first
    pay = (margin * (1 - y) - lgd * y)[order] * w[order]
    cum = np.concatenate([[0], np.cumsum(pay)])
    tot, n = cum[-1], w.sum()
    k = np.floor(grid * len(y)).astype(int)                     # number declined
    return 100e6 * (tot - cum[k]) / n


def stress_weights(y, factor):
    """Reweight so the default rate is `factor` x the sample's (same firms, worse environment)."""
    y = np.asarray(y, float)
    r0 = y.mean()
    r1 = min(r0 * factor, 0.99)
    return np.where(y == 1, r1 / r0, (1 - r1) / (1 - r0))


def economics_run(preds: dict, y, reps=500, seed=42):
    """Profit curves, optimal decline share, value of the GAM vs. each benchmark, stress test."""
    rows, curves = [], {}
    for scen, w in [("base", None), ("stress x1.5 default rate", stress_weights(y, 1.5))]:
        for k, p in preds.items():
            c = profit_curve(p, y, w)
            curves[(scen, k)] = c
            j = int(np.argmax(c))
            rows.append({"scenario": scen, "model": k, "optimal_decline_share": GRID[j],
                         "profit_per_100MM_at_optimum": c[j], "profit_per_100MM_lend_to_all": c[0]})
    opt = pd.DataFrame(rows)
    # value of power: GAM minus each benchmark at each model's own optimum; paired bootstrap
    rng = np.random.default_rng(seed)
    n = len(y)
    val = []
    for k in preds:
        if k == "GAM":
            continue
        diffs = []
        for _ in range(reps):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            diffs.append(profit_curve(preds["GAM"], y, w).max() - profit_curve(preds[k], y, w).max())
        diffs = np.array(diffs)
        val.append({"comparison": f"GAM minus {k}", "eur_per_100MM_mean": diffs.mean(),
                    "ci95_low": np.quantile(diffs, .025), "ci95_high": np.quantile(diffs, .975),
                    "share_GAM_better": (diffs > 0).mean()})
    return opt, pd.DataFrame(val), curves


def economics_figure(curves, path, n_note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=False)
    for ax, scen in zip(axes, ["base", "stress x1.5 default rate"]):
        for (s, k), c in curves.items():
            if s == scen:
                ax.plot(GRID * 100, c / 1e6, label=k, lw=2 if k == "GAM" else 1)
        ax.set_title(f"Profit vs. share of applicants declined ({scen})", fontsize=10)
        ax.set_xlabel("Riskiest applicants declined (%)")
        ax.set_ylabel("Profit per EUR 100MM of applications (EUR MM)")
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Cost curves: margin {MARGIN:.0%}, LGD {LGD:.0%} | {n_note}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ================================================================================================
# RUNNERS: write every table / figure
# ================================================================================================
def write_basic_reports(res, T, F):
    run_dqa(res["df"], T)
    res["counts"].to_csv(T / "target_row_counts.csv", index=False)
    estimate.default_rate_by_year(res["labelled"]).to_csv(T / "target_default_rate_by_year.csv", index=False)
    res["rebuilt"].to_csv(T / "impute_reconstruction.csv", index=False)
    registry_table().to_csv(T / "ratio_registry.csv", index=False)
    res["flags"].to_csv(T / "ratio_denominator_rules.csv", index=False)
    res["winsor"].table().to_csv(T / "winsor_cutoffs.csv", index=False)
    s = res["sources"]
    s.assign(share_imputed=s["missing"] / len(res["labelled"])).to_csv(T / "impute_shares.csv", index=False)
    face_validity(res["transforms"], pp.REGISTRY).to_csv(T / "transform_face_validity.csv", index=False)
    (F / "transforms").mkdir(parents=True, exist_ok=True)
    reg = {r.name: r for r in pp.REGISTRY}
    for c, tab in res["transforms"].items():
        plot_curve(tab, reg[c].label, reg[c].expected_sign, F / "transforms" / f"{c}.png", ", fs 2007-2011")
    cal = res["calibration"]
    pd.DataFrame({"pi_S": [cal["pi_s"]], "pi_T": [cal["pi_t"]],
                  "mean_calibrated_pd_sample": [cal["mean_pd_after_on_calibration_sample"]]}).to_csv(
        T / "calibration_parameters.csv", index=False)


def run_explain(res, T, F):
    labelled, values, ends = res["labelled"], res["values"], res["ends"]
    model_inputs, cal, sel = res["model_inputs"], res["calibration"], pp.SELECTED
    pe = partial_effects_figure(res["gam"], res["transforms"], res["transformed"], pp.REGISTRY,
                                F / "gam_partial_effects_final.png",
                                f"fitted on fs 2007-2011, n = {len(labelled):,} firm-years")
    fv = face_validity({c: res["transforms"][c] for c in sel}, pp.REGISTRY).set_index("ratio")
    pe = pe.set_index("ratio").join(fv[["observed", "monotone_strength", "verdict"]].rename(
        columns={"observed": "transform_observed_sign", "verdict": "transform_verdict"}))
    pe.reset_index().to_csv(T / "face_validity_final.csv", index=False)

    model = pr.load_model()
    pcal = pr.apply_calibration(res["p_train"], cal)
    fs11 = labelled.index[labelled[pp.YEAR_COL] == 2011]
    q = pd.Series(pcal[labelled[pp.YEAR_COL].to_numpy() == 2011], index=fs11)
    picks = {"low PD (10th pct)": (q - q.quantile(.10)).abs().idxmin(),
             "middle PD (50th pct)": (q - q.quantile(.50)).abs().idxmin(),
             "high PD (99th pct)": (q - q.quantile(.99)).abs().idxmin()}
    idx = list(picks.values())
    v, e = values.loc[idx, sel], ends.loc[idx, sel]
    lab = labelled.loc[idx, ["ateco_sector", "legal_struct"]]
    me = marginal_effects(v, e, lab, model, model_inputs[sel].std(), pr.ratios_to_pd)
    me.insert(0, "case", list(picks))
    me.to_csv(T / "explain_marginal_effects.csv", index=False)
    edges = np.quantile(pcal, np.linspace(.1, .9, 9))
    cf = counterfactuals(v, e, lab, model, model_inputs[sel].median(), edges, pr.ratios_to_pd)
    cf["case"] = cf["firm"].map({i: k for k, i in picks.items()})
    cf.to_csv(T / "explain_counterfactuals.csv", index=False)


def run_selection(res, T, F):
    windows = all_windows(res["labelled"], res["values"], res["ends"])
    tuning = [w for w in windows if w["test_year"] in pp.TUNING_YEARS]   # 2011 never used for choices
    run_step7(tuning, pp.REGISTRY, pp.SELECTION_CANDIDATES, pp.SELECTED, T, F)


def run_validation(res, T, F):
    labelled, values, ends = res["labelled"], res["values"], res["ends"]
    P, Y, YR, SEEN = {}, [], [], []
    for t in pp.TUNING_YEARS:
        w = prepare_window(labelled, values, ends, t, pp.SELECTED + ["roa", "asset_turnover"])
        for k, p in run_all(w).items():
            P.setdefault(k, []).append(p)
        Y.append(w["y_test"].to_numpy()); YR.append(np.full(len(w["y_test"]), t))
        SEEN.append(w["seen_test"].to_numpy())
    P = {k: np.concatenate(v) for k, v in P.items()}
    y, yr, seen = np.concatenate(Y), np.concatenate(YR), np.concatenate(SEEN).astype(bool)
    rows = []
    for k, p in P.items():
        for grp, msk in [("all", np.ones(len(y), bool)), ("seen firms", seen), ("new firms", ~seen)]:
            for t in pp.TUNING_YEARS + ["pooled"]:
                m = msk & (np.ones(len(y), bool) if t == "pooled" else yr == t)
                rows.append({"model": k, "group": grp, "test_year": t, "n": int(m.sum()), "defaults": int(y[m].sum()),
                             "auc": roc_auc_score(y[m], p[m]), "loglik_per_firm": -log_loss(y[m], p[m]),
                             "predicted_defaults": p[m].sum()})
    pd.DataFrame(rows).to_csv(T / "validation_walkforward_by_year.csv", index=False)
    _, summ = paired_bootstrap(P, y, reference="GAM", reps=1000, seed=pp.SEED)
    summ.to_csv(T / "validation_bootstrap_summary.csv", index=False)
    decile_table(P["GAM"], y, "GAM out-of-sample (uncalibrated)").to_csv(T / "validation_gam_deciles.csv", index=False)
    opt, val, curves = economics_run(P, y)
    opt.to_csv(T / "economics_optimal_cutoffs.csv", index=False)
    val.to_csv(T / "economics_value_of_power.csv", index=False)
    economics_figure(curves, F / "economics_cost_curves.png",
                     f"out-of-sample fs 2008-2010, n = {len(y):,}, defaults = {int(y.sum()):,}")


def main():
    ap = argparse.ArgumentParser(description="Regenerate every development/validation report")
    ap.add_argument("--reports_dir", default=str(Path(__file__).resolve().parent / "reports"))
    ap.add_argument("--train_csv", default=None)
    args = ap.parse_args()
    T, F = Path(args.reports_dir) / "tables", Path(args.reports_dir) / "figures"
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = estimate.fit(args.train_csv)
    for name, fn in [("basic reports", write_basic_reports), ("explanation", run_explain),
                     ("selection", run_selection), ("validation + economics", run_validation)]:
        fn(res, T, F)
        log.info("%s done (%.0fs)", name, time.time() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    main()
