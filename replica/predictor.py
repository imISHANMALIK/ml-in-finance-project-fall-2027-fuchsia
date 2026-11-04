"""
predictor.py -- inference: raw statements -> calibrated one-year PD (deck slide 30, steps 1-4).

  1. reconstruct + ratios, 2. impute with historical medians, 3. winsorize + LOWESS transform,
  4. Logistic GAM -> calibration (step 1: binning + LOWESS, step 2: Bayesian base-rate, slides 26-27).
"""
import pickle

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from preprocessor import ARTIFACT_DIR, FINAL_VARS, preprocessor

LOWESS_PKL = ARTIFACT_DIR / "meta_data_for_lowess_final.pkl"
GAM_PKL = ARTIFACT_DIR / "final_gam_model.pkl"
CALIBRATION_PKL = ARTIFACT_DIR / "calibration_metadata.pkl"

WORLD_RATE = 0.028            # slide 27: Banca d'Italia, Q1-2013 annualised default rate


def predict_lowess_pd_efficient(raw_values, metadata):
    """Quantile-bucket position of each value -> LOWESS curve (slide 17). Used both for the
    variable transforms and for calibration step 1."""
    raw_values = np.asarray(raw_values, dtype=float)
    bin_mins = np.asarray(metadata["bin_mins"])
    bin_maxs = np.asarray(metadata["bin_maxs"])
    k = metadata["k"]
    smooth_func = interp1d(metadata["xs"], metadata["ys"], fill_value="extrapolate", bounds_error=False)

    bin_idx = np.clip(np.searchsorted(bin_maxs, raw_values, side="right"), 0, k - 1)
    bin_min, bin_max = bin_mins[bin_idx], bin_maxs[bin_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        x_scaled = bin_idx / k + (raw_values - bin_min) / (bin_max - bin_min) * (1 / k)
    x_scaled = np.where(bin_max > bin_min, x_scaled, bin_idx / k)      # zero-width bins
    return smooth_func(x_scaled)


def apply_lowess_all(R, metadata_dict, cols=FINAL_VARS):
    """LOWESS-transform every model variable -> (n, len(cols)) design matrix."""
    return np.column_stack([predict_lowess_pd_efficient(R[c].values, metadata_dict[c]) for c in cols])


def calibrate_2(pred, S, T=WORLD_RATE):
    """Bayesian base-rate adjustment from sample base rate S to world rate T (slide 27)."""
    pred = np.asarray(pred, dtype=float)
    return T * pred * (1 - S) / (S * (1 - pred) + pred * T - S * T)


def score(df, artifacts=None):
    """Score a raw statement frame. Returns raw GAM PD, calibration step 1 and the final PD."""
    if artifacts is None:
        artifacts = {}
        for name, path in (("lowess", LOWESS_PKL), ("gam", GAM_PKL), ("calibration", CALIBRATION_PKL)):
            with open(path, "rb") as f:
                artifacts[name] = pickle.load(f)
    R = preprocessor(df, artifacts.get("medians"), artifacts.get("bounds"))
    X = apply_lowess_all(R, artifacts["lowess"])
    raw_pd = artifacts["gam"].predict_proba(X)
    cal = artifacts["calibration"]
    step1 = predict_lowess_pd_efficient(raw_pd, cal["pred_test"])
    final = calibrate_2(step1, cal["S"], cal["T"])
    return pd.DataFrame({"pd_raw_gam": raw_pd, "pd_step1": step1, "pd_final": final}, index=df.index)


def prediction(input_path, output_path):
    df = pd.read_csv(input_path, low_memory=False)
    scored = score(df)
    scored[["pd_final"]].to_csv(output_path, index=False, header=False)
