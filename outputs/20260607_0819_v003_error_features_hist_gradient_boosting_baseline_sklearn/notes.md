# Run Notes

## Goal
baseline_sklearn

## Data / Feature Version
v003_error_features; 260 model features.

## Model
hist_gradient_boosting; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42, 'fold_strategy': 'StratifiedKFold over binned log1p target'}

## Metrics
Mean Q-error: 17.363785
Median Q-error: 1.572042
P95 Q-error: 13.837261

## What Changed
Same HistGradientBoosting baseline using v003_error_features. No tuning, target encoding, or ensemble.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
