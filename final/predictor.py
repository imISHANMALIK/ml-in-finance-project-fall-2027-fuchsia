import pickle

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from preprocessor import ARTIFACT_DIR, FINAL_VARS, KEYS, MEDIAN_PKL, preprocessor

RAW_NUMERIC = [
    "AP_st", "AR", "COGS", "asst_current", "asst_intang_fixed", "asst_tang_fixed",
    "asst_tot", "cash_and_equiv", "cf_operations", "debt_bank_lt", "debt_bank_st",
    "debt_lt", "debt_st", "ebitda", "eqty_tot", "exp_financing", "inc_extraord",
    "prof_operations", "profit", "rev_operating", "roa", "roe", "wc_net",
]
NA_STRINGS = {"", " ", ".", "-", "NA", "N/A", "na", "n/a", "NaN", "nan", "NULL", "null", "None"}

LOWESS_PKL = ARTIFACT_DIR / "meta_data_for_lowess_final.pkl"
GAM_PKL = ARTIFACT_DIR / "final_gam_model.pkl"
CALIBRATION_PKL = ARTIFACT_DIR / "calibration_metadata.pkl"

SAMPLE_RATE = 0.013576    
WORLD_RATE = 0.0196       

SHIP = "bayes"

PD_FLOOR, PD_CEIL = 1e-6, 1 - 1e-6

ROW_INDEPENDENT = True


def predict_lowess_pd_efficient(raw_values, metadata):
    raw_values = np.asarray(raw_values, dtype=float)
    bin_mins = np.asarray(metadata["bin_mins"])
    bin_maxs = np.asarray(metadata["bin_maxs"])
    k = metadata["k"]
    smooth_func = interp1d(metadata["xs"], metadata["ys"], fill_value="extrapolate", bounds_error=False)

    bin_idx = np.clip(np.searchsorted(bin_maxs, raw_values, side="right"), 0, k - 1)
    bin_min, bin_max = bin_mins[bin_idx], bin_maxs[bin_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        x_scaled = bin_idx / k + (raw_values - bin_min) / (bin_max - bin_min) * (1 / k)
    x_scaled = np.where(bin_max > bin_min, x_scaled, bin_idx / k)
    return smooth_func(x_scaled)


def apply_lowess_all(R, metadata_dict, cols=FINAL_VARS):
    return np.column_stack([predict_lowess_pd_efficient(R[c].values, metadata_dict[c]) for c in cols])


def calibrate_2(pred, S, T=WORLD_RATE):
    pred = np.asarray(pred, dtype=float)
    return T * pred * (1 - S) / (S * (1 - pred) + pred * T - S * T)


def prepare(df, median_metadata):
    out = df.copy()
    for c in RAW_NUMERIC:
        if c not in out.columns:
            out[c] = np.nan
        if out[c].dtype == object:
            out[c] = out[c].astype(str).str.strip().replace(list(NA_STRINGS), np.nan)
        out[c] = pd.to_numeric(out[c], errors="coerce")

    stored = median_metadata["granular_medians"].index
    for c in KEYS:
        want = stored.get_level_values(c).dtype
        if c not in out.columns:
            out[c] = np.nan
        if pd.api.types.is_numeric_dtype(want):
            out[c] = pd.to_numeric(out[c], errors="coerce")
        else:
            out[c] = out[c].astype(str).str.strip().replace(list(NA_STRINGS), "__unknown__")

    for c in ("id", "stmt_date"):
        if c not in out.columns:
            out[c] = np.nan

    if ROW_INDEPENDENT:
        out = out.drop(columns=["id"])
    return out


def score(df, artifacts=None):
    if artifacts is None:
        artifacts = {}
        for name, path in (("lowess", LOWESS_PKL), ("gam", GAM_PKL), ("calibration", CALIBRATION_PKL)):
            with open(path, "rb") as f:
                artifacts[name] = pickle.load(f)
    medians = artifacts.get("medians")
    if medians is None:
        with open(MEDIAN_PKL, "rb") as f:
            medians = pickle.load(f)
    R = preprocessor(prepare(df, medians), medians, artifacts.get("bounds"))
    X = apply_lowess_all(R, artifacts["lowess"])
    raw_pd = artifacts["gam"].predict_proba(X)
    cal = artifacts["calibration"]
    step1 = predict_lowess_pd_efficient(raw_pd, cal["pred_test"])
    step2 = calibrate_2(step1, cal["S"], cal["T"])
    shifted = calibrate_2(raw_pd, cal["S"], WORLD_RATE)

    bayes = calibrate_2(raw_pd, SAMPLE_RATE, WORLD_RATE)

    final = {"raw": raw_pd, "bayes": bayes, "step1": step1,
             "step2": step2, "shifted": shifted}[SHIP]
    final = np.clip(np.asarray(final, dtype=float), PD_FLOOR, PD_CEIL)
    final = np.nan_to_num(final, nan=cal["S"])

    return pd.DataFrame({"pd_raw_gam": raw_pd, "pd_bayes": bayes, "pd_step1": step1,
                         "pd_step2": step2, "pd_shifted": shifted,
                         "pd_final": final}, index=df.index)


def base_rate():
    with open(CALIBRATION_PKL, "rb") as f:
        return float(pickle.load(f)["S"])


def prediction(input_path, output_path):
    df = pd.read_csv(input_path, low_memory=False)
    fallback = base_rate()
    try:
        pd_final = score(df)["pd_final"].values
    except Exception as exc:
        print(f"batch scoring failed ({type(exc).__name__}: {exc}); scoring row by row")
        pd_final = np.full(len(df), fallback)
        failed = 0
        for i in range(len(df)):
            try:
                pd_final[i] = score(df.iloc[[i]])["pd_final"].values[0]
            except Exception:
                failed += 1
        print(f"{failed:,} of {len(df):,} rows fell back to the base rate {fallback:.6f}")

    pd_final = np.nan_to_num(np.asarray(pd_final, dtype=float), nan=fallback,
                             posinf=PD_CEIL, neginf=PD_FLOOR)
    pd_final = np.clip(pd_final, PD_FLOOR, PD_CEIL)
    assert len(pd_final) == len(df), f"{len(pd_final)} predictions for {len(df)} rows"
    pd.DataFrame({"pd": pd_final}).to_csv(output_path, index=False, header=False)