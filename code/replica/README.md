# Fuchsia — PD model for Banca Massiccia

One-year probability of default for Italian firms, from a single annual financial statement.
The model we ship is an Explainable Boosting Machine (a GAM fitted by boosting, so every
variable still has a curve you can plot).

## Running it

```
pip install -r requirements.txt

python harness.py --input_csv <file> --output_csv <file>
```

The trained model is already in `artifacts/`, so the harness works straight away. It writes one
PD per input row, no header, in the same order as the input.

To retrain:

```
python estimator.py ../data/train-2025.csv results      # compares all five models, ~6 min
python deploy_wide.py ../data/train-2025.csv ebm        # retrains and saves the final model
```

`deploy_wide.py ... xgb` saves XGBoost instead, if we ever want to switch.

## Files

| | |
|---|---|
| `harness.py` | command line entry point |
| `predictor.py` | scoring only, loads the saved model |
| `preprocessor.py` | ratios, imputation, winsorization |
| `estimator.py` | training, walk-forward comparison, bootstrap, calibration |
| `deploy_wide.py` | retrains and saves the model we ship |
| `exp_ebm.py` | the EBM tuning experiment |
| `figures.py` | all plots and tables |

## How it works

**Label.** A statement gets a 1 if the firm defaults within twelve months of the bank seeing it.
Italian filing deadlines put that around five months after year end, so a default in Jun–Dec of
year Y points back to the Y-1 statement and Jan–May points back to Y-2. We drop 2012 statements
(not enough follow-up) and anything filed after a firm had already defaulted.

**Cleaning.** Missing values are rebuilt from accounting identities where possible. What is left
gets the median for that sector and legal form, computed on earlier years only. Ratios are
winsorized at 0.5% per tail using training-year cutoffs.

**Inputs.** Fifteen ratios covering liquidity, leverage, coverage, profitability and size, plus
default rates by ATECO sector and by legal form (shrunk toward the overall rate for small groups).

**Testing.** Walk-forward: train on 2007..Y-1, test on Y, for Y = 2008 to 2011. Everything that
learns from data is fitted inside the fold. We also report performance on firms that never appear
in training, since the holdout will have some.

**Comparing models.** Paired bootstrap on the AUC difference, 200 resamples, same resamples for
every model.

**Calibration.** A Platt map fitted on a year the model never trained on. The deployed model
trains on 2007–2010 and calibrates on 2011.

## Results (test year 2011)

| Model | AUC | Calibrated log-loss |
|---|---|---|
| Logit | 0.824 | 0.0603 |
| Decision tree | 0.814 | — |
| Spline GAM | 0.833 | 0.0596 |
| **EBM (what we ship)** | **0.842** | **0.0583** |
| XGBoost | 0.844 | 0.0588 |

EBM beats the GAM by 0.004 (z = 3.1). XGBoost beats the EBM by 0.006 (z = 5.0); we keep the EBM
because its effects are readable. Calibrated mean PD on 2011 is 1.3915% against an actual 1.3917%.

Sector and legal form are worth about 0.010 AUC on their own (ablation table in `results/`).

## Things still open

- Step 2, rescaling to a 2.8% population default rate, is off. That figure comes from a crisis
  year and covers a broader definition of bad loans than our default flag.
- 5,527 of 16,863 defaulting firms never get a label because no statement lines up with their
  default date, so our sample rate is lower than the true one.
- We picked 0.5% winsorization without testing other levels.
