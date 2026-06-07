# Run Notes

## Goal
baseline_lgbm_seed3407

## Data / Feature Version
v003_error_features; 260 model features.

## Model
lightgbm; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42, 'fold_strategy': 'StratifiedKFold over binned log1p target'}

## Metrics
Mean Q-error: 5.017825
Median Q-error: 1.245325
P95 Q-error: 8.766149

## What Changed
Conservative LightGBM baseline on v003_error_features with model seed 3407. Same params as the accepted seed-42 baseline; no Optuna, target encoding, pseudo-labeling, ensemble, Kaggle LB, or submission.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
