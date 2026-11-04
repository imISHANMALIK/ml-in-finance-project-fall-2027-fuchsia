# Fuchsia PD Model — deck replication

Re-implementation of the *Fuchsia PD Model for Banca Massiccia* pitch deck
(`knowledge/project_docs/Fuchsia_Pitch_Deck.pdf`), organised exactly like the team's
GitHub repo (`original`): `harness.py` → `predictor.py` →
`preprocessor.py`, with training in `estimator.py` and the fitted pieces stored as `.pkl` files.
It is written from scratch and does not load anything from that repo.

## Structure

```
replica/
├── harness.py        CLI: --input_csv / --output_csv, runs predictor.prediction
├── predictor.py      inference: LOWESS transform -> Logistic GAM -> calibration (steps 1 and 2)
├── preprocessor.py   accounting reconstruction, ratios, median imputation, winsorization
├── estimator.py      training, model selection, validation, calibration, plots, saves the pkls
├── requirements.txt
├── results/          tables, figures, results.json  (+ results_log.txt)
└── *.pkl             written by estimator.py, read by predictor.py / preprocessor.py
    ├── meta_data_for_lowess_final.pkl                    LOWESS bins + curves per variable
    ├── median_imputer_by_legal_struct_ateco_sector.pkl   granular / ATECO / legal / global medians
    ├── winsor_bounds.pkl                                 per-variable winsorization bounds
    ├── final_gam_model.pkl                               final Logistic GAM
    └── calibration_metadata.pkl                          step-1 LOWESS curve, base rate S, world rate T
```

## Usage

```
pip install -r requirements.txt
python3 estimator.py ../data/train-2025.csv results      # train + write pkls and results/ (~4-5 min)
python3 harness.py --input_csv <input> --output_csv <output>   # score new firm-years
```

`harness.py` writes one calibrated one-year PD per input row (no header), like the repo.
`results/pd_predictions_all_rows.csv` additionally carries `id`, `stmt_date`, the raw GAM PD,
the step-1 PD and `def_flag`.

## Slide → code map

| Slides | Content | Where |
|---|---|---|
| 6–8 | 5-month lag, drop 2012-12-31, drop post-default statements, default flag | `estimator.create_def_flag` |
| 9 | Accounting-identity validation and reconstruction | `estimator.validate_identities`, `preprocessor.fin_acc` |
| 10, 33–37 | 18 ratios + 3 level indicators | `preprocessor.create_ratios` |
| 11–12 | Median imputation by (ATECO, legal); walk-forward; store granular + global medians | `preprocessor.walk_forward_impute`, `hierarchical_median_impute` |
| 13 | Winsorization (α = 0.5 % per tail, all observations to 2012) | `preprocessor.compute_winsor_bounds`, `winsorize_with_bounds` |
| 14–16 | Univariate AUC, VIF, correlation pruning; final 8 variables | `estimator.select_features`, `preprocessor.FINAL_VARS` |
| 15 | Ablation of `cash_and_equiv` / `asset_turnover_ratio` | `estimator.ablation` |
| 17 | 50 equal-count bins → default rate → LOWESS | `estimator.fit_lowess`, `predictor.predict_lowess_pd_efficient` |
| 18 | Logit vs Decision Tree vs Logistic GAM, walk-forward | `estimator.walk_forward_comparison` |
| 19 | Bootstrap AUC, 200 resamples | `estimator.bootstrap_auc` |
| 20–25 | LOWESS plots, PDPs with 95 % CI, final GAM summary | `estimator.plot_*`, `results/final_gam_summary.txt` |
| 26 | Calibration step 1: GAM on 2007–2010, score 2011, bin + LOWESS | `estimator.calibrate` |
| 27 | Calibration step 2: Bayesian base-rate adjustment to 2.8 % | `predictor.calibrate_2` |
| 28, 31 | Out-of-scope settings, ethics | documentation only (no code) |
| 30 | Deployment: stored artifacts → calibrated PD | `predictor.score`, `harness.py` |

## Notes

- Walk-forward is run in two variants: **A** learns the LOWESS curves on the training window only;
  **B** learns them once on all kept rows, which is how the repo's estimator works. The deck's slide 18
  numbers correspond to B. Both are reported in `results/table_walk_forward.csv`.
- The winsorization α is not stated on slide 13 (it says it was chosen by inspecting several levels);
  0.5 % per tail is this replication's choice.
- Slide 28 excludes firms with total assets below €1.5MM and non-Italian / financial / insurance firms;
  the deck does not say these filters were applied to the training data, so they are not applied here.
