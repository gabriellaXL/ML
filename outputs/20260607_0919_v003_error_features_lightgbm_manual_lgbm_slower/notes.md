# Run Notes

## Goal
manual_lgbm_slower

## Data / Feature Version
v003_error_features; 260 model features.

## Model
lightgbm; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42, 'fold_strategy': 'StratifiedKFold over binned log1p target'}

## Metrics
Mean Q-error: 5.242549
Median Q-error: 1.241098
P95 Q-error: 8.720930

## What Changed
Manual conservative LightGBM sweep on v003_error_features. Lower learning_rate=0.03 with n_estimators increased proportionally to 1333. Seed 42, same stratified folds as current best. No Optuna, target encoding, XGBoost, new features, ensemble, Kaggle LB, or submission.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
