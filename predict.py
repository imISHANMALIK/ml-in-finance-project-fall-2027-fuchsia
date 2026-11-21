"""Prediction: logistic GAM -> PD -> level calibration, using the fitted parameters in model.pkl.

    load_model()          read model.pkl (everything estimate.py fitted)
    predict_pd(df, model) raw rows -> one calibrated PD per row (in order, never NaN)

The GAM and calibration functions below are also used by estimate.py when fitting, so training
and prediction share exactly the same code. Nothing is re-estimated here, and every step is row-wise:
a firm's PD never depends on other rows of the input. A row that cannot be scored gets pi_T.
"""
import logging
import operator
import pickle
import sys
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from pygam import LogisticGAM, s

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess as pp  # noqa: E402

log = logging.getLogger("predict")


# ==============================================================================================
# GAM: one smooth curve per selected ratio, added together: GAM(X) = logit(sum_i s_i(x_i)).
# Additive, no interactions, no monotonic constraints.
# ==============================================================================================
def to_inputs(T: pd.DataFrame, cols, scale: str) -> np.ndarray:
    """T holds transformed values t_<ratio> (default rates). scale: 'rate' or 'logodds'."""
    X = T[[f"t_{c}" for c in cols]].to_numpy(dtype=float)
    if scale == "logodds":
        X = np.clip(X, 1e-6, 1 - 1e-6)
        X = np.log(X / (1 - X))
    elif scale != "rate":
        raise ValueError(scale)
    return X


def fit_gam(T: pd.DataFrame, y, cols, n_splines=pp.GAM_N_SPLINES, lam=pp.GAM_LAM, scale=pp.GAM_SCALE) -> dict:
    X = to_inputs(T, cols, scale)
    terms = reduce(operator.add, [s(i, n_splines=n_splines, lam=lam) for i in range(len(cols))])
    g = LogisticGAM(terms).fit(X, np.asarray(y))
    return {"gam": g, "cols": list(cols), "scale": scale, "n_splines": n_splines, "lam": lam}


def predict_gam(model: dict, T: pd.DataFrame) -> np.ndarray:
    """PD before calibration."""
    return model["gam"].predict_proba(to_inputs(T, model["cols"], model["scale"]))


# ==============================================================================================
# CALIBRATION: level only (the mapping step made held-out PDs worse). Precise Bayes formula:
#     p* = pi_T (p - p*pi_S) / (pi_S - p*pi_S + p*pi_T - pi_S*pi_T)
# pi_S = mean model PD on the calibration sample; pi_T = expected default rate for the holdout
# period (2.0%, see DECISIONS.md D10.3). Ranking (AUC) is unchanged.
# ==============================================================================================
def bayes_level(p, pi_s: float, pi_t: float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return pi_t * (p - p * pi_s) / (pi_s - p * pi_s + p * pi_t - pi_s * pi_t)


def fit_calibration(p_calibration_sample, pi_t: float, justification: str) -> dict:
    p = np.asarray(p_calibration_sample, dtype=float)
    pi_s = float(p.mean())
    return {"method": "Bayesian level shift only", "pi_s": pi_s, "pi_t": float(pi_t),
            "n_calibration": int(len(p)), "justification": justification,
            "mean_pd_after_on_calibration_sample": float(bayes_level(p, pi_s, pi_t).mean())}


def apply_calibration(p, cal: dict) -> np.ndarray:
    out = bayes_level(p, cal["pi_s"], cal["pi_t"])
    return np.clip(np.nan_to_num(out, nan=cal["pi_t"]), *pp.PD_CLIP)


# ==============================================================================================
# LOADING AND SCORING
# ==============================================================================================
def load_model(path=None) -> dict:
    """Read model.pkl (next to this file by default) and rebuild the fitted objects."""
    with open(path or pp.MODEL_PATH, "rb") as f:
        m = pickle.load(f)
    winsor = pp.Winsorizer(alpha=m["winsor"]["alpha"], skip=m["winsor"]["skip"])
    winsor.cutoffs = {c: tuple(v) for c, v in m["winsor"]["cutoffs"].items()}
    return {**m, "winsor": winsor, "imputer": pp.MedianImputer.from_dict(m["imputer"])}


def raw_to_ratios(raw: pd.DataFrame, model: dict):
    """Raw rows -> (selected ratio values, end markers, label columns)."""
    d = pp.clean_frame(raw)
    for c in model["input_columns"]:                        # missing columns -> NaN
        if c not in d:
            d[c] = np.nan
    d, _ = pp.reconstruct(d)
    reg = [r for r in pp.REGISTRY if r.name in model["cols"]]
    values, ends, _ = pp.build_ratios(d, registry=reg, include_optional=False)
    return values, ends, d[["ateco_sector", "legal_struct"]]


def ratios_to_pd(values, ends, labels, model, calibrated=True) -> np.ndarray:
    """Selected ratio values -> PD (also used by development.py for explanations)."""
    capped = model["winsor"].transform(values, ends)
    filled, _ = model["imputer"].transform(pd.concat([labels, capped], axis=1))
    T = pp.apply_curves(filled[model["cols"]], model["transforms"])
    p = predict_gam(model["gam"], T)
    return apply_calibration(p, model["calibration"]) if calibrated else p


def _pipeline(raw, model):
    v, e, lab = raw_to_ratios(raw, model)
    return ratios_to_pd(v, e, lab, model)


def predict_pd(df: pd.DataFrame, model: dict) -> list:
    """One calibrated PD per input row, in input order, never NaN, clipped to [1e-6, 1-1e-6]."""
    raw = df.reset_index(drop=True)
    try:
        out = np.asarray(_pipeline(raw, model), dtype=float)
    except Exception:                                       # fall back to row by row
        log.exception("batch prediction failed; scoring rows one at a time")
        out = np.full(len(raw), np.nan)
    for i in np.where(~np.isfinite(out))[0]:
        try:
            out[i] = float(_pipeline(raw.iloc[[i]], model)[0])
        except Exception:
            out[i] = np.nan
    bad = ~np.isfinite(out)
    if bad.any():
        log.warning("%d row(s) could not be scored; assigned base-rate PD %.4f", int(bad.sum()),
                    model["calibration"]["pi_t"])
        out[bad] = model["calibration"]["pi_t"]
    return np.clip(out, *pp.PD_CLIP).tolist()
