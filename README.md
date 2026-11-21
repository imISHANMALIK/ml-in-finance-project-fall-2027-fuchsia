This folder (fuchsia.zip) contains the Team Fuchsia probability-of-default (PD) model. The harness loads
the fitted model, applies the same preprocessing used in training, and writes a single-column CSV of
PD estimates.

*Usage*
python3 harness.py --input_csv <input.csv> --output_csv <output.csv>

--input_csv  : path to the input CSV of raw financial statement variables (same columns as the training data)
--output_csv : path where the predictions are written

*Output*
A CSV with one column and no header: one PD in [0, 1] per input row, in the same order. Never empty.

*Installation*
pip install -r requirements.txt   (Python 3.12; pandas 3.x needs Python 3.11 or newer)

*Files included*
- harness.py     — main script (arguments above). Also usable in Python: harness(data) -> list of PDs.
- preprocess.py  — all preprocessing and settings: cleaning, accounting reconstruction, ratios,
                   winsorizing, median imputation, RiskCalc + LOWESS transform.
- predict.py     — loads model.pkl, logistic GAM -> PD -> level calibration (pi_T = 2.0%).
- model.pkl      — every fitted parameter (caps, medians, transform curves, GAM, calibration).
- estimate.py    — training: default definition + fits everything and writes model.pkl
                   (needs the training CSV; not needed to run the harness).
- development.py — how the model was built and validated: data-quality checks, walk-forward
                   variable selection, VIF, benchmarks, paired bootstrap, explanation, economics
                   (writes reports/; not needed to run the harness).
- requirements.txt — library versions.
