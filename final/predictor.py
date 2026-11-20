import pickle

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from preprocessor import ARTIFACT_DIR, FINAL_VARS, preprocessor

LOWESS_PKL = ARTIFACT_DIR / "meta_data_for_lowess_final.pkl"
GAM_PKL = ARTIFACT_DIR / "final_gam_model.pkl"
CALIBRATION_PKL = ARTIFACT_DIR / "calibration_metadata.pkl"

WORLD_RATE = 0.0196

SHIP = "raw"

PD_FLOOR, PD_CEIL = 1e-6, 1 - 1e-6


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


def score(df, artifacts=None):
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
    step2 = calibrate_2(step1, cal["S"], cal["T"])
    shifted = calibrate_2(raw_pd, cal["S"], WORLD_RATE)

    final = {"raw": raw_pd, "step1": step1, "step2": step2, "shifted": shifted}[SHIP]
    final = np.clip(np.asarray(final, dtype=float), PD_FLOOR, PD_CEIL)
    final = np.nan_to_num(final, nan=cal["S"])

    return pd.DataFrame({"pd_raw_gam": raw_pd, "pd_step1": step1, "pd_step2": step2,
                         "pd_shifted": shifted, "pd_final": final}, index=df.index)


def prediction(input_path, output_path):
    df = pd.read_csv(input_path, low_memory=False)
    scored = score(df)
    scored[["pd_final"]].to_csv(output_path, index=False, header=False)