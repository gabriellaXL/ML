# Run Notes

## Goal
Run the first reproducible sklearn baseline on cached v001_base features.

## Data / Feature Version
v001_base; 116 model features.

## Model
hist_gradient_boosting; no hyperparameter tuning, target encoding, or ensemble.

## Validation
{'type': 'stratified', 'n_splits': 5, 'n_bins': 10, 'random_state': 42}

## Metrics
Mean Q-error: 500.173022
Median Q-error: 2.597846
P95 Q-error: 46.336196

## What Changed
First reproducible sklearn baseline on v001_base. No tuning, target encoding, or ensemble.

## Failure Cases
See `oof.csv` sorted by `q_error` for high-error samples.

## Next Step
Inspect OOF failures, then decide whether to add v002_stats features.
