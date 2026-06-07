# Run Notes

## Goal
manual_lgbm_deeper

## Data / Feature Version
v003_error_features; 260 model features.

## Model
lightgbm; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42, 'fold_strategy': 'StratifiedKFold over binned log1p target'}

## Metrics
Mean Q-error: 4.889826
Median Q-error: 1.209105
P95 Q-error: 8.722631

## What Changed
Manual conservative LightGBM sweep on v003_error_features. Deeper trees with num_leaves=63 and min_child_samples=50. Seed 42, same stratified folds as current best. No Optuna, target encoding, XGBoost, new features, ensemble, Kaggle LB, or submission.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
