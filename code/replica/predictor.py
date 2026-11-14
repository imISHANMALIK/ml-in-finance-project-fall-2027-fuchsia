"""
Scoring only. Loads the saved model and preprocessing, never fits anything.
"""
import pickle

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from preprocessor import ARTIFACT_DIR, FINAL_VARS, GROUP_VARS, apply_group_rates, preprocessor

MODEL_PKL = ARTIFACT_DIR / "final_model.pkl"

# Banca d'Italia 2012 annual report. Crisis-period and a broader definition than our default
# flag, so step 2 is off by default.
WORLD_RATE = 0.028
EPS = 1e-6


def predict_lowess_pd_efficient(raw_values, metadata):
    """Map a value to its position in the buckets, then read off the curve."""
    raw_values = np.asarray(raw_values, dtype=float)
    bin_mins = np.asarray(metadata["bin_mins"])
    bin_maxs = np.asarray(metadata["bin_maxs"])
    k = metadata["k"]
    smooth_func = interp1d(metadata["xs"], metadata["ys"], fill_value=(metadata["ys"][0], metadata["ys"][-1]),
                           bounds_error=False)
    bin_idx = np.clip(np.searchsorted(bin_maxs, raw_values, side="right"), 0, k - 1)
    bin_min, bin_max = bin_mins[bin_idx], bin_maxs[bin_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        x_scaled = bin_idx / k + (raw_values - bin_min) / (bin_max - bin_min) * (1 / k)
    x_scaled = np.where(bin_max > bin_min, x_scaled, bin_idx / k)   # bucket with no width
    return np.clip(smooth_func(np.clip(x_scaled, 0, 1)), EPS, 1 - EPS)


def apply_lowess_all(R, metadata_dict, cols=FINAL_VARS):
    return np.column_stack([predict_lowess_pd_efficient(R[c].values, metadata_dict[c]) for c in cols])


def gam_design(R, G, lowess_meta):
    """GAM inputs: each ratio's LOWESS score plus the sector and legal-form rates."""
    return np.column_stack([apply_lowess_all(R, lowess_meta), G[GROUP_VARS].values])


def ebm_design(R, G, cols=FINAL_VARS):
    return pd.concat([R[cols], G[GROUP_VARS]], axis=1)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def platt_fit(raw_pd, y):
    """Fit PD = sigmoid(a + b * logit(score)) on a year the model did not train on."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(raw_pd).reshape(-1, 1), y)
    return dict(a=float(m.intercept_[0]), b=float(m.coef_[0, 0]))


def platt_apply(raw_pd, cal):
    z = cal["a"] + cal["b"] * logit(raw_pd)
    return 1 / (1 + np.exp(-z))


def calibrate_2(pred, S, T=WORLD_RATE):
    """Shift the base rate from S to T."""
    pred = np.clip(np.asarray(pred, dtype=float), EPS, 1 - EPS)
    return T * pred * (1 - S) / (S * (1 - pred) + pred * T - S * T)


def raw_score(art, R, G):
    if art["model_type"] == "gam":
        return np.clip(art["model"].predict_proba(gam_design(R, G, art["lowess"])), EPS, 1 - EPS)
    E = ebm_design(R, G, art.get("cols", FINAL_VARS))
    if art["model_type"] == "xgb":
        E = E.values
    return np.clip(art["model"].predict_proba(E)[:, 1], EPS, 1 - EPS)


def score(df, art=None):
    """Raw PD, calibrated PD and (optionally) the step-2 PD for every row."""
    if art is None:
        with open(MODEL_PKL, "rb") as f:
            art = pickle.load(f)
    R = preprocessor(df, art["medians"], art["bounds"])
    G = apply_group_rates(df, art["group_rates"])
    raw = raw_score(art, R, G)
    cal = platt_apply(raw, art["platt"])
    out = pd.DataFrame({"pd_raw": raw, "pd_calibrated": cal}, index=df.index)
    if art.get("use_step2"):
        out["pd_step2"] = calibrate_2(cal, art["S"], art["T"])
    out["pd_final"] = out["pd_step2"] if art.get("use_step2") else out["pd_calibrated"]
    return out


def prediction(input_path, output_path):
    df = pd.read_csv(input_path, low_memory=False)
    scored = score(df)
    scored[["pd_final"]].to_csv(output_path, index=False, header=False)
