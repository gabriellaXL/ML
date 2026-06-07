# Run Notes

## Goal
manual_lgbm_regularized

## Data / Feature Version
v003_error_features; 260 model features.

## Model
lightgbm; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42, 'fold_strategy': 'StratifiedKFold over binned log1p target'}

## Metrics
Mean Q-error: 5.427954
Median Q-error: 1.246382
P95 Q-error: 9.000000

## What Changed
Manual conservative LightGBM sweep on v003_error_features. More regularization with reg_lambda=5.0 and min_child_samples=80. Seed 42, same stratified folds as current best. No Optuna, target encoding, XGBoost, new features, ensemble, Kaggle LB, or submission.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
