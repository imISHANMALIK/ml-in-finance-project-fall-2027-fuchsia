"""Preprocessing: everything that turns a raw financial statement into model inputs.

Used identically in training (estimate.py) and prediction (predict.py / harness.py):

    1. SETTINGS        all constants (selected ratios, pi_T, GAM settings, seeds, paths)
    2. CLEANING        read as text, fix column names, every missing form -> NaN, text -> numbers
    3. RECONSTRUCTION  rebuild missing values from exact accounting identities
    4. RATIOS          28 candidate ratios with explicit zero/negative-denominator rules
    5. WINSORIZING     cap each ratio at its training 1st / 99th percentile
    6. IMPUTATION      fill missing ratios with sector x legal-form medians (training years only)
    7. TRANSFORM       RiskCalc-style: ratio -> percentile -> smoothed default rate (LOWESS)

Every step works row by row: a firm's result never depends on other rows of the same batch.
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess


# ================================================================================================
# 1. SETTINGS
# ================================================================================================
# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent              # folder of this file
TRAIN_CSV = ROOT / "train-2025 2.csv"               # training data
MODEL_PATH = ROOT / "model.pkl"                      # every fitted parameter the harness loads

# --- Reproducibility -------------------------------------------------------
SEED = 42
RNG = np.random.default_rng(SEED)

# --- Data conventions ------------------------------------------------------
MIN_ASSETS_EUR = 1.5e6          # universe: firms with total assets > EUR 1.5MM
PD_CLIP = (1e-6, 1 - 1e-6)      # final PDs are clipped to this range

# --- Target timing ---------------------------------------------------------
LAG_MONTHS = 5                  # 31 Dec statement assumed available by 31 May t+1
WINDOW_MONTHS = 12              # default window length after availability
# Last date on which a default can be observed in the training data.
# A row is labelable only if its whole window ends on or before this date.
LAST_OBSERVABLE_DEFAULT = "2013-05-31"

# --- Ratio transform (RiskCalc-style + LOWESS) -----------------------------
TRANSFORM_K = 50                # buckets of ~2% of firms each
TRANSFORM_FRAC = 0.25           # LOWESS smoothness (share of the k bucket points)
TRANSFORM_ROBUST_ITERS = 0      # robustness OFF: keep the informative extreme buckets

# --- Which walk-forward windows may be used for choices ----------------------------------
TUNING_YEARS = [2008, 2009, 2010]   # variable selection and GAM tuning use only these
FINAL_CHECK_YEAR = 2011             # scored once at the end; never used to choose anything

# --- Variable selection: candidate ratios and the final selected set ----------------------
SELECTION_CANDIDATES = [
    "liabilities_to_assets", "asset_coverage", "tangible_to_assets", "ebitda_to_assets",
    "current_ratio", "wc_to_assets", "st_liabilities_to_revenue", "ar_to_assets", "days_payable",
    "log_assets", "ocf_ratio", "cashflow_to_liabilities", "net_profit_to_assets",
    "adj_net_income_to_assets", "ebitda_to_interest", "cashflow_to_interest",
]
SELECTED = [
    "net_profit_to_assets", "ebitda_to_assets",            # profitability
    "liabilities_to_assets", "tangible_to_assets",         # leverage
    "cashflow_to_liabilities",                             # debt coverage
    "wc_to_assets",                                        # liquidity
    "ar_to_assets", "st_liabilities_to_revenue",           # activity
]

# --- GAM settings --------------------------------------------------------------------------
GAM_N_SPLINES = 8               # spline pieces per curve
GAM_LAM = 1.0                   # smoothness penalty
GAM_SCALE = "rate"              # inputs = transformed default rates (not log-odds)

# --- Calibration ---------------------------------------------------------------------------
PI_T = 0.020                    # expected default rate, Jun 2013 - May 2014 (team trial value)
PI_T_JUSTIFICATION = (
    "Last complete internal cohort (fs2010: 1.65%) scaled by the change in Bank of Italy's "
    "non-financial-corporation default rate (amount-based, Statistical Bulletin 17 Apr 2013 vintage, "
    "x1.20) known on 31 May 2013 -> ~1.97%; also the smallest worst-case loss in the sensitivity table. "
    "PROVISIONAL team trial.")

# --- Column roles ------------------------------------------------------------
ID_COL = "id"
YEAR_COL = "fs_year"
DATE_COLS = ["stmt_date", "def_date"]
# Label variables: kept as text, never used as numbers
LABEL_COLS = ["id", "HQ_city", "ateco_sector", "legal_struct"]


# ================================================================================================
# 2. CLEANING
# ================================================================================================
log = logging.getLogger(__name__)

# Column alias map: left = names we may receive, right = the name used in code.
# The data dictionary is inconsistent, so we trust the file.
COLUMN_ALIASES = {
    "eqyt_tot": "eqty_tot",
    "rev_operations": "rev_operating",
    "prof_operating": "prof_operations",
    # This column actually holds PROFIT BEFORE TAX, not taxes
    # (it equals prof_operations + inc_financing + prof_financing + inc_extraord
    # in 99.9% of rows). Renamed so nobody uses it as a tax expense.
    "taxes": "profit_before_tax",
}

# Columns dropped on load, with the reason
DROP_COLS = {
    "Unnamed: 0": "saved row index, not data",
    "eqty_corp_family_tot": "100% missing in training data",
}

# Every spelling of "missing" we turn into NaN. The holdout may use forms that
# do not appear in training, so the list is deliberately broad.
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", ".", "?", "#n/a"}


def _to_missing(s: pd.Series) -> pd.Series:
    """Turn every missing-value token (case-insensitive, whitespace-trimmed) into NaN."""
    as_text = s.astype("string").str.strip()
    is_missing = as_text.isna() | as_text.str.lower().isin(MISSING_TOKENS)
    return as_text.mask(is_missing)


def _clean_label(s: pd.Series) -> pd.Series:
    """Label columns stay text. '14.0' and '14' must be the same sector code."""
    s = _to_missing(s)
    return s.str.replace(r"\.0+$", "", regex=True)


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the loading rules to any raw frame (training or holdout).

    1. drop index/empty columns, 2. rename aliases, 3. normalise missing values,
    4. labels -> text, dates -> datetime, everything else -> float (errors -> NaN).
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c in DROP_COLS or c.startswith("Unnamed")])
    df = df.rename(columns=COLUMN_ALIASES)

    for col in df.columns:
        if col in LABEL_COLS:
            df[col] = _clean_label(df[col])
        elif col in DATE_COLS:
            df[col] = pd.to_datetime(_to_missing(df[col]), errors="coerce")
        else:
            df[col] = pd.to_numeric(_to_missing(df[col]), errors="coerce").astype(float)
    # inf can sneak in from text like "inf"; it is never a valid input value
    num = df.select_dtypes("number").columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


def load_raw(path=None) -> pd.DataFrame:
    """Read a CSV as text (so no value is silently reinterpreted), then clean it."""
    path = path or TRAIN_CSV
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    log.info("loaded %s: %d rows x %d cols", path, *raw.shape)
    df = clean_frame(raw)
    log.info("after clean_frame: %d rows x %d cols", *df.shape)
    return df


# ================================================================================================
# 3. RECONSTRUCTION (accounting identities) and 6. IMPUTATION (median imputer)
# ================================================================================================
log = logging.getLogger(__name__)

FIXED = ["asst_intang_fixed", "asst_tang_fixed", "asst_fixed_fin"]

# Identities that hold in >= 99% of complete rows (see dqa_identity_checks.csv).
# Each rule: (column to fill, input columns, formula). Applied only when the target is
# missing and every input is present. `roe` and `margin_fin` are deliberately NOT rebuilt (see below).
IDENTITY_RULES = [
    ("prof_operations", ["rev_operating", "COGS"], lambda d: d.rev_operating - d.COGS),
    ("prof_operations", ["roa", "asst_tot"], lambda d: d.roa / 100 * d.asst_tot),
    ("rev_operating", ["prof_operations", "COGS"], lambda d: d.prof_operations + d.COGS),
    ("COGS", ["rev_operating", "prof_operations"], lambda d: d.rev_operating - d.prof_operations),
    ("debt_st", ["asst_current", "wc_net"], lambda d: d.asst_current - d.wc_net),
    ("asst_current", ["wc_net", "debt_st"], lambda d: d.wc_net + d.debt_st),
    ("eqty_tot", ["margin_fin"] + FIXED, lambda d: d.margin_fin + d[FIXED].sum(axis=1, min_count=3)),
    ("asst_intang_fixed", ["eqty_tot", "margin_fin", "asst_tang_fixed", "asst_fixed_fin"],
     lambda d: d.eqty_tot - d.margin_fin - d.asst_tang_fixed - d.asst_fixed_fin),
    ("asst_tang_fixed", ["eqty_tot", "margin_fin", "asst_intang_fixed", "asst_fixed_fin"],
     lambda d: d.eqty_tot - d.margin_fin - d.asst_intang_fixed - d.asst_fixed_fin),
    ("asst_fixed_fin", ["eqty_tot", "margin_fin", "asst_intang_fixed", "asst_tang_fixed"],
     lambda d: d.eqty_tot - d.margin_fin - d.asst_intang_fixed - d.asst_tang_fixed),
    ("profit_before_tax", ["prof_operations", "inc_financing", "prof_financing", "inc_extraord"],
     lambda d: d.prof_operations + d.inc_financing + d.prof_financing + d.inc_extraord),
    ("prof_financing", ["profit_before_tax", "prof_operations", "inc_financing", "inc_extraord"],
     lambda d: d.profit_before_tax - d.prof_operations - d.inc_financing - d.inc_extraord),
    ("inc_extraord", ["profit_before_tax", "prof_operations", "inc_financing", "prof_financing"],
     lambda d: d.profit_before_tax - d.prof_operations - d.inc_financing - d.prof_financing),
    ("inc_financing", ["profit_before_tax", "prof_operations", "prof_financing", "inc_extraord"],
     lambda d: d.profit_before_tax - d.prof_operations - d.prof_financing - d.inc_extraord),
    # Derived columns recomputed from components
    ("roa", ["prof_operations", "asst_tot"], lambda d: 100 * d.prof_operations / d.asst_tot),
    ("wc_net", ["asst_current", "debt_st"], lambda d: d.asst_current - d.debt_st),
    # margin_fin is NOT rebuilt: its blanks mark equity <= 0 (default rate ~11%), and the
    # rebuilt values spread across the bottom deciles, hiding that signal.
]


def reconstruct(df: pd.DataFrame, max_passes: int = 3):
    """Fill missing raw values from accounting identities.

    Repeats the rule list until nothing changes (a value filled by one rule can
    enable another). Returns (frame, table of values filled per rule).
    """
    d = df.copy()
    filled = {}
    for _ in range(max_passes):
        changed = 0
        for target, inputs, formula in IDENTITY_RULES:
            if target not in d or not all(c in d for c in inputs):
                continue
            can = d[target].isna() & d[inputs].notna().all(axis=1)
            if can.any():
                values = formula(d.loc[can])
                values = values.replace([np.inf, -np.inf], np.nan)
                d.loc[can, target] = values
                n = int(values.notna().sum())
                key = f"{target} <- {' , '.join(inputs)}"
                filled[key] = filled.get(key, 0) + n
                changed += n
        if changed == 0:
            break
    table = pd.DataFrame({"rule": list(filled), "values_filled": list(filled.values())})
    log.info("reconstruct: %d values filled", int(table["values_filled"].sum()) if len(table) else 0)
    return d, table


class MedianImputer:
    """Hierarchical median imputer for ratios.

    Fallback chain (first level with enough data wins):
        1. ateco_sector x legal_struct   2. ateco_sector   3. legal_struct   4. global
    A group median is used only if it is based on >= min_n non-missing values.
    `fit` must only ever see training years; `transform` works row by row.
    """

    LEVELS = [("ateco_sector", "legal_struct"), ("ateco_sector",), ("legal_struct",)]

    def __init__(self, min_n: int = 30):
        self.min_n = min_n
        self.tables = {}   # level name -> {column -> {group key -> median}}
        self.global_ = {}  # column -> median
        self.cols = []

    @staticmethod
    def _key(row_vals):
        return "|".join(str(v) for v in row_vals)

    def fit(self, df: pd.DataFrame, cols):
        self.cols = list(cols)
        for level in self.LEVELS:
            name = " x ".join(level)
            self.tables[name] = {}
            grouped = df.groupby(list(level), dropna=True)
            for c in self.cols:
                stats = grouped[c].agg(["median", "count"])
                stats = stats[stats["count"] >= self.min_n]
                keys = [self._key(k if isinstance(k, tuple) else (k,)) for k in stats.index]
                self.tables[name][c] = dict(zip(keys, stats["median"].astype(float)))
        for c in self.cols:
            med = df[c].median()
            if pd.isna(med):
                raise ValueError(f"column {c} has no data to compute a global median")
            self.global_[c] = float(med)
        return self

    def transform(self, df: pd.DataFrame):
        """Fill missing values in self.cols. Returns (frame, source counts).

        source counts: per column, how many values came from each fallback level.
        """
        d = df.copy()
        sources = []
        for c in self.cols:
            missing = d[c].isna()
            counts = {"column": c, "missing": int(missing.sum())}
            for level in self.LEVELS:
                name = " x ".join(level)
                if not missing.any():
                    counts[name] = 0
                    continue
                labels = d.loc[missing, list(level)]
                keys = labels.astype("string").fillna("").agg("|".join, axis=1)
                vals = keys.map(self.tables[name][c]).astype(float)
                # a missing label (e.g. no sector) must not match anything
                vals[labels.isna().any(axis=1)] = np.nan
                hit = vals.notna()
                d.loc[vals.index[hit], c] = vals[hit]
                counts[name] = int(hit.sum())
                missing = d[c].isna()
            counts["global"] = int(missing.sum())
            d.loc[missing, c] = self.global_[c]
            sources.append(counts)
        return d, pd.DataFrame(sources)

    # --- storage for the harness (params/) ---------------------------------
    def to_dict(self):
        return {"min_n": self.min_n, "cols": self.cols, "tables": self.tables, "global": self.global_}

    @classmethod
    def from_dict(cls, p):
        obj = cls(min_n=p["min_n"])
        obj.cols, obj.tables, obj.global_ = p["cols"], p["tables"], p["global"]
        return obj

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ================================================================================================
# 4. RATIOS
# ================================================================================================
DENOMINATOR_RULES = {"best", "worst", "zero", "missing"}


@dataclass
class Ratio:
    name: str
    label: str                    # plain-English name for figures
    category: str                 # ratio category (profitability, leverage, ...)
    formula: str                  # human-readable formula
    hypothesis: str
    expected_sign: int
    num: Callable                 # numerator (or the whole value if den is None)
    den: Optional[Callable] = None
    den_text: str = ""
    zero_num_pos: str = "missing"     # denominator == 0 and numerator > 0
    zero_num_nonpos: str = "missing"  # denominator == 0 and numerator <= 0
    negative: str = "missing"         # denominator < 0
    optional: bool = False        # growth ratios need a previous-year statement
    inputs: list = field(default_factory=list)

    def end_for(self, rule):
        """+1 (high end) or -1 (low end) for a best/worst rule."""
        if self.expected_sign == 0:
            raise ValueError(f"{self.name}: best/worst rule needs a non-zero expected sign")
        safe_end = -self.expected_sign          # sign -1 (higher = safer) -> safe end is high (+1)
        return safe_end if rule == "best" else -safe_end


# --- shared building blocks ---------------------------------------------------
def liab(d):        # total liabilities = assets - equity (both columns are always filled)
    return d.asst_tot - d.eqty_tot


INTEREST = dict(den_text="exp_financing", zero_num_pos="best", zero_num_nonpos="zero", negative="best")
REVENUE = dict(den_text="rev_operating", zero_num_pos="missing", zero_num_nonpos="missing", negative="worst")
ST_LIAB = dict(den_text="debt_st", zero_num_pos="missing", zero_num_nonpos="missing", negative="missing")
TOT_LIAB = dict(den_text="asst_tot - eqty_tot", zero_num_pos="best", zero_num_nonpos="best", negative="best")
ASSETS = dict(den_text="asst_tot")   # always > 0 in training; "missing" guards the holdout

PROFIT_H = "Firms that keep making losses erode equity and become insolvent."
LEV_H = "Highly leveraged firms are less able to repay their debts."
COV_H = "Firms with more cash flow relative to debt payments are less likely to default."
LIQ_H = "Firms with poor liquidity are less able to repay short-term debts."

REGISTRY = [
    # ---------------- Profitability ----------------
    Ratio("roa", "Operating profit / total assets", "Profitability",
          "prof_operations / asst_tot  (= file roa / 100)", PROFIT_H, -1,
          lambda d: d.prof_operations, lambda d: d.asst_tot, **ASSETS),
    Ratio("net_profit_to_assets", "Net profit / total assets", "Profitability",
          "profit / asst_tot", PROFIT_H, -1,
          lambda d: d.profit, lambda d: d.asst_tot, **ASSETS),
    Ratio("adj_net_income_to_assets", "Net profit excl. extraordinary items / total assets", "Profitability",
          "(profit - inc_extraord) / asst_tot", PROFIT_H + " Extraordinary items are one-offs.", -1,
          lambda d: d.profit - d.inc_extraord, lambda d: d.asst_tot, **ASSETS),
    Ratio("ebitda_to_assets", "EBITDA / total assets", "Profitability",
          "ebitda / asst_tot", PROFIT_H, -1,
          lambda d: d.ebitda, lambda d: d.asst_tot, **ASSETS),
    Ratio("operating_margin", "Operating profit / revenue", "Profitability",
          "prof_operations / rev_operating  (= gross margin here)", PROFIT_H, -1,
          lambda d: d.prof_operations, lambda d: d.rev_operating, **REVENUE),
    # ---------------- Leverage ----------------
    Ratio("liabilities_to_assets", "Total liabilities / total assets", "Leverage",
          "(asst_tot - eqty_tot) / asst_tot; > 1 means negative equity", LEV_H, +1,
          liab, lambda d: d.asst_tot, **ASSETS),
    Ratio("asset_coverage", "Assets excl. intangibles / total liabilities", "Leverage",
          "(asst_tot - asst_intang_fixed) / (asst_tot - eqty_tot)",
          LEV_H + " Tangible asset backing per euro of liabilities.", -1,
          lambda d: d.asst_tot - d.asst_intang_fixed, liab, **TOT_LIAB),
    Ratio("equity_eur", "Total equity (EUR, level)", "Leverage",
          "eqty_tot (level; mapped to default rates by the transform)",
          "Negative or thin equity means losses have consumed the buffer protecting creditors; "
          "larger equity also means a larger firm.", -1,
          lambda d: d.eqty_tot),
    Ratio("tangible_to_assets", "Tangible fixed assets / total assets", "Leverage",
          "asst_tang_fixed / asst_tot",
          "Tangible assets can serve as collateral, so a higher share supports repayment (weaker hypothesis).",
          -1, lambda d: d.asst_tang_fixed, lambda d: d.asst_tot, **ASSETS),
    # ---------------- Debt coverage ----------------
    Ratio("tie", "Times interest earned: operating profit / interest", "Debt coverage",
          "prof_operations / exp_financing", COV_H, -1,
          lambda d: d.prof_operations, lambda d: d.exp_financing, **INTEREST),
    Ratio("ebitda_to_interest", "EBITDA / interest", "Debt coverage",
          "ebitda / exp_financing", COV_H, -1,
          lambda d: d.ebitda, lambda d: d.exp_financing, **INTEREST),
    Ratio("cashflow_to_interest", "Cash flow / interest", "Debt coverage",
          "cf_operations / exp_financing  (CF / interest payments)", COV_H, -1,
          lambda d: d.cf_operations, lambda d: d.exp_financing, **INTEREST),
    Ratio("cashflow_to_liabilities", "Cash flow / total liabilities", "Debt coverage",
          "cf_operations / (asst_tot - eqty_tot)", COV_H, -1,
          lambda d: d.cf_operations, liab, **TOT_LIAB),
    # ---------------- Liquidity ----------------
    Ratio("current_ratio", "Current assets / short-term liabilities", "Liquidity",
          "asst_current / debt_st", LIQ_H, -1,
          lambda d: d.asst_current, lambda d: d.debt_st, **ST_LIAB),
    Ratio("ocf_ratio", "Cash flow / short-term liabilities", "Liquidity",
          "cf_operations / debt_st", LIQ_H, -1,
          lambda d: d.cf_operations, lambda d: d.debt_st, **ST_LIAB),
    Ratio("cash_to_assets", "Cash / total assets", "Liquidity",
          "cash_and_equiv / asst_tot  (cash & securities / assets)", LIQ_H, -1,
          lambda d: d.cash_and_equiv, lambda d: d.asst_tot, **ASSETS),
    Ratio("quick_ratio", "(Cash + receivables) / short-term liabilities", "Liquidity",
          "(cash_and_equiv + AR) / debt_st", LIQ_H, -1,
          lambda d: d.cash_and_equiv + d.AR, lambda d: d.debt_st, **ST_LIAB),
    Ratio("wc_to_assets", "Working capital / total assets", "Liquidity",
          "wc_net / asst_tot", LIQ_H, -1,
          lambda d: d.wc_net, lambda d: d.asst_tot, **ASSETS),
    # ---------------- Activity ----------------
    Ratio("asset_turnover", "Revenue / total assets", "Activity",
          "rev_operating / asst_tot",
          "Activity ratios have different relationships to default; direction not assumed.", 0,
          lambda d: d.rev_operating, lambda d: d.asst_tot, **ASSETS),
    Ratio("days_receivable", "Days receivable: 365 x receivables / revenue", "Activity",
          "365 * AR / rev_operating",
          "Slow collection ties up cash and may signal weak customers.", +1,
          lambda d: 365 * d.AR, lambda d: d.rev_operating, **REVENUE),
    Ratio("days_payable", "Days payable: 365 x payables / costs", "Activity",
          "365 * AP_st / COGS",
          "Paying suppliers late is a sign of cash stress.", +1,
          lambda d: 365 * d.AP_st, lambda d: d.COGS, den_text="COGS"),
    Ratio("st_liabilities_to_revenue", "Short-term liabilities / revenue", "Activity",
          "debt_st / rev_operating  (current liabilities / sales)",
          "Large short-term obligations relative to sales raise default risk.", +1,
          lambda d: d.debt_st, lambda d: d.rev_operating, **REVENUE),
    Ratio("ar_to_assets", "Receivables / total assets", "Activity",
          "AR / asst_tot", "Assets tied up in receivables are exposed to customer non-payment.", +1,
          lambda d: d.AR, lambda d: d.asst_tot, **ASSETS),
    # ---------------- Size ----------------
    Ratio("log_assets", "Log of total assets", "Size",
          "ln(asst_tot)", "Small firms default more often.", -1,
          lambda d: np.log(d.asst_tot.where(d.asst_tot > 0))),
    Ratio("cash_eur", "Cash (EUR, level)", "Size",
          "cash_and_equiv (level; mapped to default rates by the transform)",
          "A larger cash stock is a buffer for repayments and reflects firm size.", -1,
          lambda d: d.cash_and_equiv),
    # ---------------- Growth (optional: need the previous-year statement) ----------------
    Ratio("sales_growth", "Revenue growth vs. previous year", "Growth",
          "rev_operating / rev_prev - 1",
          "Two-sided: both rapid growth and decline raise default risk.", 0,
          lambda d: d.rev_operating - d.rev_prev, lambda d: d.rev_prev, den_text="rev_prev",
          optional=True),
    Ratio("asset_growth", "Total asset growth vs. previous year", "Growth",
          "asst_tot / asst_prev - 1",
          "Two-sided: both rapid expansion and shrinking raise default risk.", 0,
          lambda d: d.asst_tot - d.asst_prev, lambda d: d.asst_prev, den_text="asst_prev",
          optional=True),
    Ratio("roa_change", "Change in operating ROA vs. previous year", "Profitability",
          "prof_operations / asst_tot - prof_prev / asst_prev",
          "Deteriorating profitability erodes equity.", -1,
          lambda d: d.prof_operations / d.asst_tot.where(d.asst_tot > 0)
          - d.prof_prev / d.asst_prev.where(d.asst_prev > 0),
          optional=True),
]

for r in REGISTRY:
    for rule in (r.zero_num_pos, r.zero_num_nonpos, r.negative):
        assert rule in DENOMINATOR_RULES, f"{r.name}: unknown rule {rule}"
        if rule in ("best", "worst"):
            r.end_for(rule)   # raises if the expected sign is 0

HISTORY_COLS = {"rev_operating": "rev_prev", "asst_tot": "asst_prev", "prof_operations": "prof_prev"}


def add_history(d: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    """Attach the same firm's previous-year values (fs_year - 1) from `statements`.

    In estimation `statements` = all loaded statements; in the harness it will be the
    stored training statements (a file in params/). Adds `has_history` (0/1).
    """
    prev = statements[[ID_COL, YEAR_COL] + list(HISTORY_COLS)].copy()
    prev[YEAR_COL] = prev[YEAR_COL] + 1
    prev = prev.rename(columns=HISTORY_COLS).drop_duplicates([ID_COL, YEAR_COL])
    out = d.merge(prev, on=[ID_COL, YEAR_COL], how="left")
    out["has_history"] = out["asst_prev"].notna().astype(int)
    return out


def build_ratios(d: pd.DataFrame, registry=None, include_optional=True):
    """Compute every ratio row by row.

    Returns (values, ends, flags):
      values: one column per ratio (NaN where missing or at a best/worst end)
      ends:   one column per ratio, +1 / -1 where the firm sits at the high / low end, else 0
      flags:  per ratio, how many rows each denominator rule touched
    """
    registry = [r for r in (registry or REGISTRY) if include_optional or not r.optional]
    values, ends, flags = {}, {}, []
    for r in registry:
        if r.optional and "asst_prev" not in d:
            continue
        num = r.num(d).astype(float)
        end = pd.Series(0, index=d.index, dtype="int8")
        if r.den is None:
            val = num.copy()
            counts = {}
        else:
            den = r.den(d).astype(float)
            val = num / den.where(den > 0)
            cases = {
                "zero_num_pos": (den == 0) & (num > 0),
                "zero_num_nonpos": (den == 0) & (num <= 0),
                "negative": den < 0,
            }
            counts = {}
            for case, mask in cases.items():
                rule = getattr(r, case)
                counts[case] = f"{int(mask.sum())} -> {rule}"
                if rule == "zero":
                    val[mask] = 0.0
                elif rule in ("best", "worst"):
                    end[mask] = r.end_for(rule)       # value stays NaN; winsorizing fills the end
                # "missing": value stays NaN -> median imputation
        val = val.replace([np.inf, -np.inf], np.nan)
        values[r.name], ends[r.name] = val, end
        flags.append({"ratio": r.name, "missing_after_rules": int((val.isna() & (end == 0)).sum()),
                      "at_high_end": int((end == 1).sum()), "at_low_end": int((end == -1).sum()),
                      **counts})
    return pd.DataFrame(values, index=d.index), pd.DataFrame(ends, index=d.index), pd.DataFrame(flags)


# ================================================================================================
# 5. WINSORIZING
# ================================================================================================
ALPHA = 0.01                    # cap share in each tail
SKIP = ["log_assets"]           # bounded by design (assets >= EUR 1.5MM); "ignore" strategy


class Winsorizer:
    def __init__(self, alpha: float = ALPHA, skip=None):
        self.alpha = alpha
        self.skip = list(SKIP if skip is None else skip)
        self.cutoffs = {}       # column -> (low, high)

    def fit(self, values: pd.DataFrame):
        """Learn cutoffs from training rows only (NaN ignored)."""
        for c in values.columns:
            if c in self.skip:
                continue
            x = values[c].dropna()
            if x.empty:
                raise ValueError(f"no training values for {c}")
            self.cutoffs[c] = (float(x.quantile(self.alpha)), float(x.quantile(1 - self.alpha)))
        return self

    def transform(self, values: pd.DataFrame, ends: pd.DataFrame = None) -> pd.DataFrame:
        """Clip to the cutoffs; put "best/worst end" rows at the cutoff of their end.

        Row-wise: each value depends only on itself and the stored cutoffs.
        """
        out = values.copy()
        for c, (lo, hi) in self.cutoffs.items():
            if c not in out:
                continue
            out[c] = out[c].clip(lo, hi)
            if ends is not None and c in ends:
                out.loc[ends[c] == 1, c] = hi
                out.loc[ends[c] == -1, c] = lo
        if ends is not None:
            stray = [c for c in self.skip if c in ends and (ends[c] != 0).any()]
            assert not stray, f"end markers on an uncapped ratio: {stray}"
        return out

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{"ratio": c, "alpha": self.alpha, "low_cutoff": lo, "high_cutoff": hi}
                             for c, (lo, hi) in self.cutoffs.items()])

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"alpha": self.alpha, "skip": self.skip, "cutoffs": self.cutoffs}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            p = json.load(f)
        obj = cls(alpha=p["alpha"], skip=p["skip"])
        obj.cutoffs = {c: tuple(v) for c, v in p["cutoffs"].items()}
        return obj


# ================================================================================================
# 7. TRANSFORM (RiskCalc-style + LOWESS)
# ================================================================================================
N_KNOTS = 1001          # resolution of the stored value -> percentile map
FLOOR = 1e-6            # smoothed default rates are kept strictly positive


def _knots(x: np.ndarray):
    """Percentile knots: strictly increasing values with their percentile positions."""
    q = np.linspace(0, 1, N_KNOTS)
    vals = np.quantile(x, q)
    # tied quantile values (e.g. many zeros) collapse to one knot at their mean position
    uniq, inv = np.unique(vals, return_inverse=True)
    pos = np.bincount(inv, weights=q) / np.bincount(inv)
    return uniq, pos


def _to_u(x, knot_values, knot_pos):
    if len(knot_values) == 1:                     # constant column
        return np.full(len(x), 0.5)
    return np.interp(x, knot_values, knot_pos)    # flat beyond the ends


def _merge_small(b: pd.DataFrame, min_n: float) -> pd.DataFrame:
    """Merge buckets with fewer than min_n firms into their smaller neighbour.

    Tied values are kept in one bucket, which can leave a tiny leftover bucket next to
    a large tie (e.g. 6 firms next to 81,000 firms with zero tangible assets). LOWESS
    weights every bucket equally, so a tiny bucket would pull the curve.
    """
    rows = b[["u", "d", "n"]].to_dict("records")
    while len(rows) > 1:
        i = min(range(len(rows)), key=lambda j: rows[j]["n"])
        if rows[i]["n"] >= min_n:
            break
        if i == 0:
            j = 1
        elif i == len(rows) - 1:
            j = i - 1
        else:
            j = i - 1 if rows[i - 1]["n"] <= rows[i + 1]["n"] else i + 1
        a, c = rows[i], rows[j]
        n = a["n"] + c["n"]
        rows[j] = {"u": (a["u"] * a["n"] + c["u"] * c["n"]) / n, "d": a["d"] + c["d"], "n": n}
        del rows[i]
    return pd.DataFrame(rows)


def fit_curve(x, y, k: int = 50, frac: float = 0.25, robust_iters: int = 0) -> dict:
    """Fit the transform for one ratio on training rows. Returns a JSON-able table."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    kv, kp = _knots(x)
    u = _to_u(x, kv, kp)
    bucket = np.minimum((u * k).astype(int), k - 1)          # equal-width in u = equal-count
    b = pd.DataFrame({"u": u, "y": y, "b": bucket}).groupby("b").agg(
        u=("u", "mean"), d=("y", "sum"), n=("y", "size")).reset_index(drop=True)
    b = _merge_small(b, min_n=len(x) / (2 * k))
    b["rate"] = b["d"] / b["n"]
    if len(b) >= 3:
        smooth = lowess(b["rate"], b["u"], frac=frac, it=robust_iters, return_sorted=True)
        cu, cr = smooth[:, 0], smooth[:, 1]
    else:                                                     # too few distinct buckets to smooth
        cu, cr = b["u"].to_numpy(), b["rate"].to_numpy()
    cr = np.clip(cr, FLOOR, 1 - FLOOR)
    return {"k": k, "frac": frac, "robust_iters": robust_iters, "n": int(len(x)),
            "knot_values": kv.tolist(), "knot_pos": kp.tolist(),
            "curve_u": cu.tolist(), "curve_rate": cr.tolist(),
            "bucket_u": b["u"].tolist(), "bucket_rate": b["rate"].tolist(), "bucket_n": b["n"].tolist()}


def apply_curve(x, table: dict) -> np.ndarray:
    """Transform values with a fitted table. Row-wise: each value uses only the table."""
    x = np.asarray(x, dtype=float)
    u = _to_u(x, np.asarray(table["knot_values"]), np.asarray(table["knot_pos"]))
    out = np.interp(u, table["curve_u"], table["curve_rate"])  # flat beyond the ends
    if not np.isfinite(out).all():
        raise ValueError("transform produced a non-finite value")
    return out


def bucket_points(table: dict) -> pd.DataFrame:
    """Bucket default rates (for plots and the face-validity check)."""
    return pd.DataFrame({"u": table["bucket_u"], "rate": table["bucket_rate"], "n": table["bucket_n"]})


# --- all ratios at once ---------------------------------------------------------
def fit_curves(X: pd.DataFrame, y, k=None, frac=None, robust_iters=None) -> dict:
    """Fit one table per column of X (training rows only)."""
    k = TRANSFORM_K if k is None else k
    frac = TRANSFORM_FRAC if frac is None else frac
    it = TRANSFORM_ROBUST_ITERS if robust_iters is None else robust_iters
    return {c: fit_curve(X[c].to_numpy(), y, k=k, frac=frac, robust_iters=it) for c in X.columns}


def apply_curves(X: pd.DataFrame, tables: dict) -> pd.DataFrame:
    """Transform every column that has a table; output columns are named t_<ratio>."""
    return pd.DataFrame({f"t_{c}": apply_curve(X[c].to_numpy(), tables[c]) for c in tables}, index=X.index)


