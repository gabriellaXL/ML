# Run Notes

## Goal
baseline_lgbm

## Data / Feature Version
v003_error_features; 260 model features.

## Model
lightgbm; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42, 'fold_strategy': 'StratifiedKFold over binned log1p target'}

## Metrics
Mean Q-error: 5.315939
Median Q-error: 1.243623
P95 Q-error: 8.863719

## What Changed
Conservative first LightGBM baseline on v003_error_features. No Optuna, target encoding, pseudo-labeling, ensemble, Kaggle LB, or submission.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
