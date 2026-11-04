# Fuchsia — Probability-of-Default model for Banca Massiccia

Replication of the Fuchsia team's pitch-deck PD model (Logistic GAM on LOWESS-transformed
financial ratios, calibrated to a 2.8 % world default rate).

```
.
├── code/
│   ├── data/
│   │   └── train-2025.csv      raw firm-year training data (not tracked in git; ~300 MB)
│   ├── original/               the team's original repo + Fuchsia_Pitch_Deck.pdf
│   └── replica/                from-scratch replication (see replica/README.md)
│       ├── estimator.py        training, validation, calibration, all plots
│       ├── artifacts/          fitted .pkl models
│       ├── deck_plots.py       one figure/table per data visual in the pitch deck
│       ├── preprocessor.py / predictor.py / harness.py
│       └── results/            tables, figures, results.json
└── writeup/
    └── project_update_replication.{tex,pdf}
```

## Reproduce

```
cd code/replica
pip install -r requirements.txt
python3 estimator.py ../data/train-2025.csv results     # ~5 min
```

See `code/replica/README.md` for the slide-to-code map and the list of deck visuals in `results/`.
