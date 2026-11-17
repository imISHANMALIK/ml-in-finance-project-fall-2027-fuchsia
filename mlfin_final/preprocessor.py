
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MEDIAN_PKL = ARTIFACT_DIR / "median_imputer_by_legal_struct_ateco_sector.pkl"
WINSOR_PKL = ARTIFACT_DIR / "winsor_bounds.pkl"

KEYS = ["ateco_sector", "legal_struct"]
WINSOR_ALPHA = 0.005          # fraction trimmed in each tail (slide 13)

# Every variable built from the statements (slides 10, 33-37): 18 ratios + 3 level indicators,
# plus EXTRA_VARS (15 additional ratios, not in the deck)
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
EXTRA_VARS = [   # not in the deck
    "ocf_to_debt", "ocf_to_assets", "ebitda_to_assets", "ebitda_margin", "net_margin", "tangible_to_assets",
    "wc_to_assets", "cash_to_assets", "intangible_to_assets", "interest_to_revenue", "gross_margin",
    "payables_to_cogs", "bank_debt_share", "ocf_to_liab", "AR_to_assets",
    # panel / target based (see asset_growth, sector_risk_walk_forward)
    "asset_growth", "sector_risk",
]
ALL_VARS = ALL_VARS + EXTRA_VARS

# Final predictors: the deck's 8 (slide 16) + 8 added (strong univariate AUC, low VIF)
FINAL_VARS = ["current_ratio", "Adj_NetIncome_to_Assets", "asset_turnover_ratio", "tie",
              "cash_and_equiv", "eqty_tot", "Liabilities_TangibleAssets_Ratio", "ocf_ratio",
              "dscr", "asset_coverage", "ebit_to_interest", "net_margin",
              "AR_to_assets", "interest_to_revenue", "sector_risk", "asset_growth"]


# --------------------------------------------------------------- slide 9
def _fill(df, target, value, need, require_nonzero=()):
    """Fill NaN `target` with `value` where all `need` columns are present (and nonzero ones are != 0)."""
    m = df[target].isna()
    for c in need:
        m &= df[c].notna()
    for c in require_nonzero:
        m &= df[c] != 0
    with np.errstate(all="ignore"):
        v = value(df)
    df.loc[m, target] = v[m]


def fin_acc(df):
    """Reconstruct missing values with accounting identities (slide 9 + extra identities).
    Each identity below holds on >= 99.98% of complete rows (see validate_identities)."""
    df = df.copy()
    # prof_operations = rev_operating - COGS ; = ROA * assets
    _fill(df, "prof_operations", lambda d: d["rev_operating"] - d["COGS"], ["rev_operating", "COGS"])
    _fill(df, "prof_operations", lambda d: d["roa"] / 100 * d["asst_tot"], ["roa", "asst_tot"])
    # rev_operating = prof_operations + COGS ; COGS = rev_operating - prof_operations
    _fill(df, "rev_operating", lambda d: d["prof_operations"] + d["COGS"], ["prof_operations", "COGS"])
    _fill(df, "COGS", lambda d: d["rev_operating"] - d["prof_operations"], ["rev_operating", "prof_operations"])
    # ROA = prof_operations*100/asst_tot ; ROE = profit*100/eqty_tot (ROE is the big one: ~73k missing)
    _fill(df, "roa", lambda d: d["prof_operations"] * 100 / d["asst_tot"], ["prof_operations", "asst_tot"],
          require_nonzero=["asst_tot"])
    _fill(df, "roe", lambda d: d["profit"] * 100 / d["eqty_tot"], ["profit", "eqty_tot"],
          require_nonzero=["eqty_tot"])
    # profit = ROE * equity / 100
    _fill(df, "profit", lambda d: d["roe"] / 100 * d["eqty_tot"], ["roe", "eqty_tot"])
    # wc_net = asst_current - debt_st
    _fill(df, "wc_net", lambda d: d["asst_current"] - d["debt_st"], ["asst_current", "debt_st"])
    return df


# ------------------------------------------------------- slides 10, 33-37
def safe_divide(x, y):
    """x / y with NaN and +-inf left in place (handled later by imputation / winsorization)."""
    with np.errstate(all="ignore"):
        return x.astype(float) / y.astype(float)


def create_ratios(df, sector_rates=None, sector_global=None):
    """Return a DataFrame (same index as df) with the 38 variables in ALL_VARS."""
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
    # extra ratios
    R["ocf_to_debt"] = safe_divide(df["cf_operations"], debt_total)
    R["ocf_to_assets"] = safe_divide(df["cf_operations"], df["asst_tot"])
    R["ebitda_to_assets"] = safe_divide(df["ebitda"], df["asst_tot"])
    R["ebitda_margin"] = safe_divide(df["ebitda"], df["rev_operating"])
    R["net_margin"] = safe_divide(df["profit"], df["rev_operating"])
    R["tangible_to_assets"] = safe_divide(df["asst_tang_fixed"], df["asst_tot"])
    R["wc_to_assets"] = safe_divide(df["wc_net"], df["asst_tot"])
    R["cash_to_assets"] = safe_divide(df["cash_and_equiv"], df["asst_tot"])
    R["intangible_to_assets"] = safe_divide(df["asst_intang_fixed"], df["asst_tot"])
    R["interest_to_revenue"] = safe_divide(df["exp_financing"], df["rev_operating"])
    R["gross_margin"] = safe_divide(df["rev_operating"] - df["COGS"], df["rev_operating"])
    R["payables_to_cogs"] = safe_divide(df["AP_st"], df["COGS"])
    R["bank_debt_share"] = safe_divide(df["debt_bank_st"] + df["debt_bank_lt"], debt_total)
    R["ocf_to_liab"] = safe_divide(df["cf_operations"], liabilities)
    R["AR_to_assets"] = safe_divide(df["AR"], df["asst_tot"])
    # panel / target based (NaN when the needed history / table is not available -> imputed later)
    R["asset_growth"] = asset_growth(df) if {"id", "stmt_date"} <= set(df.columns) else np.nan
    R["sector_risk"] = (map_sector(df["ateco_sector"], sector_rates, sector_global)
                        if sector_rates is not None else np.nan)
    return R[ALL_VARS]


# ------------------------------------------- panel / target-based variables
def asset_growth(df):
    """Total assets / the same firm's previous-year total assets - 1 (NaN if no statement for year-1).
    Uses only the past, so it is leak-free. Needs columns id, stmt_date, asst_tot."""
    yr = pd.to_datetime(df["stmt_date"]).dt.year
    order = np.lexsort((yr.values, df["id"].values))
    S = pd.DataFrame({"id": df["id"].values[order], "yr": yr.values[order],
                      "a": df["asst_tot"].astype(float).values[order]})
    g = S.groupby("id")
    prev_a, prev_y = g["a"].shift(1), g["yr"].shift(1)
    with np.errstate(all="ignore"):
        gr = np.where(S["yr"] - prev_y == 1, S["a"] / prev_a - 1, np.nan)
    gr[~np.isfinite(gr)] = np.nan
    return pd.Series(gr, index=df.index[order]).reindex(df.index)


def sector_risk_walk_forward(sector, y, years, strength=100):
    """Smoothed default rate of the firm's ATECO sector using only EARLIER years' labels
    (rate = (defaults + strength*global) / (n + strength)). The first year has no past -> NaN."""
    out = pd.Series(np.nan, index=sector.index)
    d = pd.DataFrame({"s": sector.values, "y": np.asarray(y), "yr": years.values}, index=sector.index)
    for yr in sorted(d.yr.unique())[1:]:
        past, cur = d[d.yr < yr], d.yr == yr
        glob = past.y.mean()
        st = past.groupby("s").y.agg(["sum", "count"])
        rate = (st["sum"] + strength * glob) / (st["count"] + strength)
        out[cur] = d.loc[cur, "s"].map(rate).fillna(glob).values
    return out


def sector_rates_table(sector, y, strength=100):
    """Final per-sector smoothed default rate on ALL training rows (stored for scoring new firms)."""
    d = pd.DataFrame({"s": sector.values, "y": np.asarray(y)})
    glob = float(d.y.mean())
    st = d.groupby("s").y.agg(["sum", "count"])
    return (st["sum"] + strength * glob) / (st["count"] + strength), glob


def map_sector(sector, rates, glob):
    return sector.map(rates).fillna(glob).astype(float)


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


def firm_history_fill(R, ids, years):
    """Fill each NaN ratio with the same firm's most recent earlier non-missing value (forward fill
    within firm, ordered by year, so only the past is used). +-inf cells are left untouched."""
    order = np.lexsort((years.values, ids.values))
    S = R.iloc[order].replace([np.inf, -np.inf], np.nan)
    filled = S.groupby(ids.values[order]).ffill().reindex(R.index)
    return R.where(R.notna(), filled)


def walk_forward_impute(R, keys, years, firm_ids, log=print):
    """Training-time imputation (slide 12): each year is imputed with medians computed only from
    earlier years; the very first year uses its own data. A firm's own earlier
    value is used first (firm_history_fill) and medians only fill what is still missing."""
    Rf = firm_history_fill(R, firm_ids, years)
    log(f"firm history filled {int(R.isna().sum().sum() - Rf.isna().sum().sum()):,} of "
        f"{int(R.isna().sum().sum()):,} missing ratio cells")
    out = Rf.copy()
    first = years.min()
    for y in sorted(years.unique()):
        cur = years == y
        base = (years == y) if y == first else (years < y)
        med = compute_medians(R[base], keys[base])
        out[cur] = hierarchical_median_impute(Rf[cur], keys[cur], med)
        log(f"year {y}: medians from {'same year' if y == first else 'years < ' + str(y)} "
            f"({int(base.sum()):,} rows) -> filled {int(Rf[cur].isna().sum().sum()):,} missing ratio cells")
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
    R = create_ratios(df, median_metadata.get("sector_rates"), median_metadata.get("sector_global"))
    R = hierarchical_median_impute(R, df, median_metadata)
    return winsorize_with_bounds(R, bounds)
