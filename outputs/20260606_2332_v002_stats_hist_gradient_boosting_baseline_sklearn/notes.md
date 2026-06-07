# Run Notes

## Goal
Run the first reproducible sklearn baseline on cached v001_base features.

## Data / Feature Version
v002_stats; 200 model features.

## Model
hist_gradient_boosting; no hyperparameter tuning, target encoding, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42}

## Metrics
Mean Q-error: 18.830738
Median Q-error: 1.558367
P95 Q-error: 14.000000

## What Changed
Same HistGradientBoosting baseline as v001_base, using v002_stats features. No tuning, target encoding, or ensemble.

## Failure Cases
See `oof.csv` sorted by `q_error` for high-error samples.

## Next Step
Inspect OOF failures, then decide whether to add v002_stats features.
