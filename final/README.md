# Fuchsia PD model

Tested with Python 3.9.6. Install: `pip install -r requirements.txt`

## Run (scoring)

    python3 harness.py --input_csv <input.csv> --output_csv <output.csv>

Writes one PD per input row, single column, no header. Uses only the files in this folder.

## Files

| File | Role |
|---|---|
| `harness.py` | Entry point. Reads `--input_csv`, writes PDs to `--output_csv`. |
| `predictor.py` | Scoring: preprocess, LOWESS transform, GAM, calibration. |
| `preprocessor.py` | Accounting reconstruction, ratios, imputation, winsorization. |
| `estimator.py` | Training. Rebuilds `artifacts/`: `python3 estimator.py <train.csv> [results_dir]` |
| `deck_plots.py` | Figures and tables written by `estimator.py`. |
| `artifacts/` | Fitted model files loaded by `predictor.py`. |
| `requirements.txt` | Library versions. |
