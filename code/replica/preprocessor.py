"""
preprocessor.py -- raw financial statements -> model-ready ratios.

Mirrors the role of preprocessor.py in the Fuchsia repo and implements the deck slides:
  slide 9      accounting-identity reconstruction          fin_acc
  slides 10,33-37  ratio / level-indicator construction    create_ratios
  slides 11-12 median imputation by (ATECO sector, legal structure)
                                                           compute_medians / hierarchical_median_impute /
                                                           walk_forward_impute (training)
  slide 13     winsorization                               compute_winsor_bounds / winsorize_with_bounds

`preprocessor(df)` is the inference entry point: it uses the stored artifacts
(median_imputer_by_legal_struct_ateco_sector.pkl, winsor_bounds.pkl) written by estimator.py.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MEDIAN_PKL = ARTIFACT_DIR / "median_imputer_by_legal_struct_ateco_sector.pkl"
WINSOR_PKL = ARTIFACT_DIR / "winsor_bounds.pkl"

KEYS = ["ateco_sector", "legal_struct"]
WINSOR_ALPHA = 0.005          # fraction trimmed in each tail (slide 13)

# Every variable built from the statements (slides 10, 33-37): 18 ratios + 3 level indicators
ALL_VARS = [
    # liquidity (slide 33)
    "quick_ratio", "cash_ratio", "ocf_ratio", "current_ratio",
    # leverage (slide 34)
    "debt_to_asset", "liab_to_asset", "Liabilities_TangibleAssets_Ratio", "debt_to_networth",
    # coverage (slide 35)
    "dscr", "asset_coverage", "ebit_to_interest", "tie",
    # profitability (slide 36)
    "roa", "roe", "operating_margin", "ebit_to_assets", "Adj_NetIncome_to_Assets", "asset_turnover_ratio",
    # level indicators (slide 37)
    "eqty_tot", "cash_and_equiv", "asst_tot",
]

# Final predictors (slide 16)
FINAL_VARS = ["current_ratio", "Adj_NetIncome_to_Assets", "asset_turnover_ratio", "tie",
              "cash_and_equiv", "eqty_tot", "Liabilities_TangibleAssets_Ratio", "ocf_ratio"]


# --------------------------------------------------------------- slide 9
def fin_acc(df):
    """Reconstruct missing values with the accounting identities (slide 9)."""
    df = df.copy()
    m = df["prof_operations"].isna() & df["rev_operating"].notna() & df["COGS"].notna()
    df.loc[m, "prof_operations"] = df["rev_operating"] - df["COGS"]

    m = df["prof_operations"].isna() & df["roa"].notna() & df["asst_tot"].notna()
    df.loc[m, "prof_operations"] = df["roa"] / 100 * df["asst_tot"]

    m = df["rev_operating"].isna() & df["prof_operations"].notna() & df["COGS"].notna()
    df.loc[m, "rev_operating"] = df["prof_operations"] + df["COGS"]
    return df


# ------------------------------------------------------- slides 10, 33-37
def safe_divide(x, y):
    """x / y with NaN and +-inf left in place (handled later by imputation / winsorization)."""
    with np.errstate(all="ignore"):
        return x.astype(float) / y.astype(float)


def create_ratios(df):
    """Return a DataFrame (same index as df) with the 21 variables in ALL_VARS."""
    debt_total = df["debt_st"] + df["debt_lt"]
    liabilities = df["asst_tot"] - df["eqty_tot"]
    R = pd.DataFrame(index=df.index)
    # liquidity
    R["quick_ratio"] = safe_divide(df["cash_and_equiv"] + df["AR"], df["debt_st"])
    R["cash_ratio"] = safe_divide(df["cash_and_equiv"], df["debt_st"])
    R["ocf_ratio"] = safe_divide(df["cf_operations"], df["debt_st"])
    R["current_ratio"] = safe_divide(df["asst_current"], df["debt_st"])
    # leverage
    R["debt_to_asset"] = safe_divide(debt_total, df["asst_tot"])
    R["liab_to_asset"] = safe_divide(liabilities, df["asst_tot"])
    R["Liabilities_TangibleAssets_Ratio"] = safe_divide(liabilities, df["asst_tang_fixed"])
    R["debt_to_networth"] = safe_divide(debt_total, df["eqty_tot"])
    # coverage
    R["dscr"] = safe_divide(df["prof_operations"], df["debt_st"])
    R["asset_coverage"] = safe_divide(df["asst_tot"] - df["asst_intang_fixed"], liabilities)
    R["ebit_to_interest"] = safe_divide(df["prof_operations"], df["exp_financing"])
    R["tie"] = safe_divide(df["prof_operations"], df["prof_operations"] - df["profit"])
    # profitability
    R["roa"] = df["roa"].astype(float)
    R["roe"] = df["roe"].astype(float)
    R["operating_margin"] = safe_divide(df["prof_operations"], df["rev_operating"])
    R["ebit_to_assets"] = safe_divide(df["prof_operations"], df["asst_tot"])
    R["Adj_NetIncome_to_Assets"] = safe_divide(df["profit"] - df["inc_extraord"], df["asst_tot"])
    R["asset_turnover_ratio"] = safe_divide(df["rev_operating"], df["asst_tot"])
    # level indicators
    R["eqty_tot"] = df["eqty_tot"].astype(float)
    R["cash_and_equiv"] = df["cash_and_equiv"].astype(float)
    R["asst_tot"] = df["asst_tot"].astype(float)
    return R[ALL_VARS]


# ------------------------------------------------------------- slide 13
def compute_winsor_bounds(R, alpha=WINSOR_ALPHA):
    """Per-variable (lower, upper) quantile bounds on finite observed values."""
    bounds = {}
    for c in R.columns:
        v = R[c].replace([np.inf, -np.inf], np.nan).dropna()
        bounds[c] = {"lower_clip_value": float(v.quantile(alpha)),
                     "upper_clip_value": float(v.quantile(1 - alpha))}
    return bounds


def winsorize_with_bounds(R, bounds):
    """Replace +-inf by the bound, then clip to [lower, upper]."""
    out = R.copy()
    for col, p in bounds.items():
        lo, hi = p["lower_clip_value"], p["upper_clip_value"]
        out[col] = out[col].replace(np.inf, hi).replace(-np.inf, lo).clip(lo, hi)
    return out


# --------------------------------------------------------- slides 11-12
def compute_medians(R, keys):
    """Granular (ATECO x legal), ATECO-only, legal-only and global medians (slide 12 flowchart)."""
    Rb = R.replace([np.inf, -np.inf], np.nan)
    D = pd.concat([keys[KEYS], Rb], axis=1)
    cols = list(R.columns)
    return {"granular_medians": D.groupby(KEYS)[cols].median(),
            "ateco_medians": D.groupby("ateco_sector")[cols].median(),
            "legal_medians": D.groupby("legal_struct")[cols].median(),
            "global_medians": D[cols].median()}


def _lookup(keys, med, on):
    m = keys[on].merge(med.reset_index(), how="left", on=on)
    m.index = keys.index
    return m


def hierarchical_median_impute(R, keys, median_metadata):
    """Fill NaN ratios: granular -> ATECO -> legal structure -> global (slide 12)."""
    cols = list(R.columns)
    g = _lookup(keys, median_metadata["granular_medians"], KEYS)
    a = _lookup(keys, median_metadata["ateco_medians"], ["ateco_sector"])
    l = _lookup(keys, median_metadata["legal_medians"], ["legal_struct"])
    out = R.copy()
    for c in cols:
        out[c] = (out[c].fillna(g[c]).fillna(a[c]).fillna(l[c])
                  .fillna(median_metadata["global_medians"][c]))
    return out


def walk_forward_impute(R, keys, years, log=print):
    """Training-time imputation (slide 12): each year is imputed with medians computed only from
    earlier years; the very first year uses its own data. Returns the imputed ratios."""
    out = R.copy()
    first = years.min()
    for y in sorted(years.unique()):
        cur = years == y
        base = (years == y) if y == first else (years < y)
        med = compute_medians(R[base], keys[base])
        out[cur] = hierarchical_median_impute(R[cur], keys[cur], med)
        log(f"year {y}: medians from {'same year' if y == first else 'years < ' + str(y)} "
            f"({int(base.sum()):,} rows) -> filled {int(R[cur].isna().sum().sum()):,} missing ratio cells")
    return out


# ------------------------------------------------------------ inference
def preprocessor(df, median_metadata=None, bounds=None):
    """Raw statements -> imputed + winsorized ratios (DataFrame with ALL_VARS columns).

    Steps (deck slide 30): reconstruct + create ratios, impute with historical medians,
    winsorize. Stored artifacts are loaded from disk unless passed in.
    """
    if median_metadata is None:
        with open(MEDIAN_PKL, "rb") as f:
            median_metadata = pickle.load(f)
    if bounds is None:
        with open(WINSOR_PKL, "rb") as f:
            bounds = pickle.load(f)
    df = fin_acc(df)
    R = create_ratios(df)
    R = hierarchical_median_impute(R, df, median_metadata)
    return winsorize_with_bounds(R, bounds)
