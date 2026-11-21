"""Training: build the target, fit every parameter and save them all to model.pkl.

    python3 estimate.py            (needs the training CSV, 'train-2025 2.csv', in this folder; ~1 min)

Steps: load + clean -> default target -> accounting reconstruction -> ratios -> winsor cutoffs ->
median imputer -> RiskCalc transform curves -> logistic GAM -> level calibration -> model.pkl.
The analysis behind every choice (walk-forward selection, validation, bootstrap, ...) is in
development.py; the choices themselves are the settings at the top of preprocess.py.
"""
import logging
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as pr  # noqa: E402
import preprocess as pp  # noqa: E402

log = logging.getLogger("estimate")


# ==============================================================================================
# TARGET: default definition and timing
#
#   stmt_date 31 Dec t --(5-month lag)--> available 31 May t+1 --(12 months)--> 31 May t+2
#                                         |<--- default in (avail, avail+12m] ? y = 1 --->|
# 1. y = 1 if avail < def_date <= avail + 12 months.
# 2. Drop the row if the firm defaulted on or before the availability date (the bank would only
#    get the statement after the default).
# 3. Drop rows whose window ends after the last observable default date (removes fs 2012).
# 4. Defaults more than 12 months after availability -> y = 0.
# ==============================================================================================
def add_window(df: pd.DataFrame, lag_months=None, window_months=None) -> pd.DataFrame:
    lag = pp.LAG_MONTHS if lag_months is None else lag_months
    win = pp.WINDOW_MONTHS if window_months is None else window_months
    out = df.copy()
    out["avail_date"] = out["stmt_date"] + pd.DateOffset(months=lag)
    out["window_end"] = out["avail_date"] + pd.DateOffset(months=win)
    return out


def build_target(df: pd.DataFrame, last_observable=None, lag_months=None, window_months=None):
    """Return (labelled frame without any def_date-derived column, row-count log)."""
    last_obs = pd.Timestamp(last_observable or pp.LAST_OBSERVABLE_DEFAULT)
    d = add_window(df, lag_months, window_months)
    counts = [("loaded", len(d), int(d["def_date"].notna().sum()))]

    def step(name, keep):
        nonlocal d
        d = d[keep]
        counts.append((name, len(d), int(d["def_date"].notna().sum())))
        log.info("%-45s rows=%d", name, len(d))

    step("drop: window ends after last observable default", d["window_end"] <= last_obs)
    step("drop: default on/before statement availability",
         d["def_date"].isna() | (d["def_date"] > d["avail_date"]))
    d = d.assign(y=((d["def_date"] > d["avail_date"]) & (d["def_date"] <= d["window_end"])).astype(int))
    assert (d.groupby(pp.ID_COL)["y"].sum() <= 1).all(), "a firm has more than one y = 1"
    counts_df = pd.DataFrame(counts, columns=["step", "rows", "rows_with_def_date"])
    counts_df.loc[len(counts_df)] = ["final: labelled rows / defaults (y=1)", len(d), int(d["y"].sum())]
    d = d.drop(columns=["def_date", "avail_date", "window_end"])      # nothing about the default leaks
    return d.reset_index(drop=True), counts_df


def default_rate_by_year(d: pd.DataFrame) -> pd.DataFrame:
    t = d.groupby(pp.YEAR_COL)["y"].agg(firm_years="size", defaults="sum").reset_index()
    t["default_rate"] = t["defaults"] / t["firm_years"]
    total = pd.DataFrame([{pp.YEAR_COL: "all", "firm_years": t.firm_years.sum(),
                           "defaults": t.defaults.sum(), "default_rate": t.defaults.sum() / t.firm_years.sum()}])
    return pd.concat([t, total], ignore_index=True)


# ==============================================================================================
# FIT AND SAVE
# ==============================================================================================
def fit(train_csv=None) -> dict:
    """Fit everything on all labelled years (fs 2007-2011). Returns every intermediate result."""
    t0 = time.time()
    df = pp.load_raw(train_csv or pp.TRAIN_CSV)
    labelled, counts = build_target(df)
    labelled, rebuilt = pp.reconstruct(labelled)
    labelled = pp.add_history(labelled, df)
    values, ends, flags = pp.build_ratios(labelled)
    winsor = pp.Winsorizer().fit(values)
    capped = winsor.transform(values, ends)
    frame = pd.concat([labelled[[pp.ID_COL, pp.YEAR_COL, "ateco_sector", "legal_struct", "y"]], capped], axis=1)
    imputer = pp.MedianImputer().fit(frame, list(capped.columns))
    model_inputs, sources = imputer.transform(frame)
    cols = list(capped.columns)
    assert not model_inputs[cols].isna().any().any(), "NaN left after imputation"
    y = labelled["y"].to_numpy()
    transforms = pp.fit_curves(model_inputs[cols], y)
    transformed = pp.apply_curves(model_inputs[cols], transforms)
    gam = pr.fit_gam(transformed, y, pp.SELECTED)
    p_train = pr.predict_gam(gam, transformed)
    cal = pr.fit_calibration(p_train, pp.PI_T, pp.PI_T_JUSTIFICATION)
    log.info("fitted in %.0fs: edof %.1f, pi_S %.4f -> pi_T %.4f (mean calibrated PD %.4f)", time.time() - t0,
             gam["gam"].statistics_["edof"], cal["pi_s"], cal["pi_t"], cal["mean_pd_after_on_calibration_sample"])
    return dict(df=df, labelled=labelled, counts=counts, rebuilt=rebuilt, values=values, ends=ends, flags=flags,
                winsor=winsor, imputer=imputer, sources=sources, model_inputs=model_inputs,
                transforms=transforms, transformed=transformed, gam=gam, p_train=p_train, calibration=cal)


def save_model(res: dict, path=None):
    """Write the parameters the harness needs (selected ratios only) to one file, model.pkl."""
    sel = pp.SELECTED
    st = res["gam"]["gam"].statistics_
    ref = res["labelled"][[pp.ID_COL, pp.YEAR_COL]].assign(
        pd=pr.apply_calibration(res["p_train"], res["calibration"])).sample(2000, random_state=pp.SEED)
    imp = res["imputer"].to_dict()
    imp = {**imp, "cols": sel, "tables": {lvl: {c: t[c] for c in sel} for lvl, t in imp["tables"].items()},
           "global": {c: imp["global"][c] for c in sel}}
    model = {
        "cols": sel,
        "input_columns": [c for c in res["df"].columns if c != "def_date"],
        "winsor": {"alpha": res["winsor"].alpha, "skip": res["winsor"].skip,
                   "cutoffs": {c: res["winsor"].cutoffs[c] for c in sel}},
        "imputer": imp,
        "transforms": {c: res["transforms"][c] for c in sel},
        "gam": res["gam"],
        "calibration": res["calibration"],
        "summary": {"terms": [f"s(t_{c}, n_splines={pp.GAM_N_SPLINES}, lam={pp.GAM_LAM})" for c in sel],
                    "scale": pp.GAM_SCALE, "edof": float(st["edof"]), "AIC": float(st["AIC"]),
                    "intercept": float(res["gam"]["gam"].coef_[-1]), "n": int(len(res["labelled"])),
                    "loglik": float(st["loglikelihood"])},
        "reference_predictions": ref.reset_index(drop=True),
    }
    with open(path or pp.MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    log.info("saved %s", path or pp.MODEL_PATH)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    save_model(fit())
