"""Turns raw financial statements into the ratios the model uses."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MEDIAN_PKL = ARTIFACT_DIR / "median_imputer_by_legal_struct_ateco_sector.pkl"
WINSOR_PKL = ARTIFACT_DIR / "winsor_bounds.pkl"

KEYS = ["ateco_sector", "legal_struct"]
WINSOR_ALPHA = 0.005

ALL_VARS = [
    "quick_ratio", "cash_ratio", "ocf_ratio", "current_ratio",
    "debt_to_asset", "liab_to_asset", "Liabilities_TangibleAssets_Ratio", "debt_to_networth",
    "dscr", "asset_coverage", "ebit_to_interest", "tie",
    "roa", "roe", "operating_margin", "ebit_to_assets", "Adj_NetIncome_to_Assets", "asset_turnover_ratio",
    "eqty_tot", "cash_and_equiv", "asst_tot",
    "cash_to_assets", "equity_to_assets", "liab_to_tangible_assets", "log_assets", "neg_equity",
]

FINAL_VARS = ["current_ratio", "Adj_NetIncome_to_Assets", "asset_turnover_ratio", "ebit_to_interest",
              "cash_to_assets", "equity_to_assets", "liab_to_tangible_assets", "ocf_ratio"]

GROUP_VARS = ["sector_def_rate", "legal_def_rate"]
GROUP_PRIOR = 500      # shrinks small groups toward the overall rate

# extra inputs for the boosted models
WIDE_VARS = FINAL_VARS + ["liab_to_asset", "dscr", "asset_coverage", "operating_margin",
                          "ebit_to_assets", "log_assets", "neg_equity"]


def fin_acc(df):
    """Fill gaps using the accounting identities."""
    df = df.copy()
    m = df["prof_operations"].isna() & df["rev_operating"].notna() & df["COGS"].notna()
    df.loc[m, "prof_operations"] = df["rev_operating"] - df["COGS"]

    m = df["prof_operations"].isna() & df["roa"].notna() & df["asst_tot"].notna()
    df.loc[m, "prof_operations"] = df["roa"] / 100 * df["asst_tot"]

    m = df["rev_operating"].isna() & df["prof_operations"].notna() & df["COGS"].notna()
    df.loc[m, "rev_operating"] = df["prof_operations"] + df["COGS"]
    return df


def safe_divide(x, y):
    """NaN and inf are left in; imputation and winsorization deal with them."""
    with np.errstate(all="ignore"):
        return x.astype(float) / y.astype(float)


def create_ratios(df):
    """Build every ratio in ALL_VARS."""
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
    R["cash_to_assets"] = safe_divide(df["cash_and_equiv"], df["asst_tot"])
    R["equity_to_assets"] = safe_divide(df["eqty_tot"], df["asst_tot"])
    R["liab_to_tangible_assets"] = safe_divide(liabilities, df["asst_tot"] - df["asst_intang_fixed"].fillna(0))
    R["log_assets"] = np.log1p(df["asst_tot"].clip(lower=0))
    R["neg_equity"] = (df["eqty_tot"] < 0).astype(float)
    return R[ALL_VARS]


def fit_group_rates(keys, y, prior=GROUP_PRIOR):
    """Default rate per sector and per legal form, from training rows only."""
    base = float(np.mean(y))
    out = {"base": base}
    for col, name in (("ateco_sector", "sector_def_rate"), ("legal_struct", "legal_def_rate")):
        g = pd.DataFrame({"k": keys[col].values, "y": y}).groupby("k").y.agg(["sum", "count"])
        out[name] = {"key": col, "map": ((g["sum"] + prior * base) / (g["count"] + prior)).to_dict()}
    return out


def apply_group_rates(keys, rates):
    """Sectors we have not seen fall back to the overall rate."""
    G = pd.DataFrame(index=keys.index)
    for name in GROUP_VARS:
        m = rates[name]
        G[name] = keys[m["key"]].map(m["map"]).astype(float).fillna(rates["base"])
    return G


def compute_winsor_bounds(R, alpha=WINSOR_ALPHA):
    """Lower and upper cutoffs per variable."""
    bounds = {}
    for c in R.columns:
        v = R[c].replace([np.inf, -np.inf], np.nan).dropna()
        bounds[c] = {"lower_clip_value": float(v.quantile(alpha)),
                     "upper_clip_value": float(v.quantile(1 - alpha))}
    return bounds


def winsorize_with_bounds(R, bounds):
    """inf becomes the cutoff, then everything is clipped."""
    out = R.copy()
    for col, p in bounds.items():
        lo, hi = p["lower_clip_value"], p["upper_clip_value"]
        out[col] = out[col].replace(np.inf, hi).replace(-np.inf, lo).clip(lo, hi)
    return out


def compute_medians(R, keys):
    """Medians at four levels, most specific first."""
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
    """Fill gaps: sector+legal form, then sector, then legal form, then overall."""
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
    """Each year uses medians from earlier years only. 2007 has nothing before it, so it
    uses its own."""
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


def preprocessor(df, median_metadata=None, bounds=None):
    """Scoring path: ratios, then imputation and winsorization with the stored values."""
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
