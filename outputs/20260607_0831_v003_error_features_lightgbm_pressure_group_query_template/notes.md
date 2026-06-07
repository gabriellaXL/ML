# Run Notes

## Goal
pressure_group_query_template

## Data / Feature Version
v003_error_features; 260 model features.

## Model
lightgbm; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'group', 'group_by': 'query_template', 'n_splits': 5, 'random_state': 42, 'shuffle_groups': True, 'fold_strategy': 'GroupKFold-style pressure validation', 'n_unique_groups': 5811}

## Metrics
Mean Q-error: 5.802536
Median Q-error: 1.363636
P95 Q-error: 9.357242

## What Changed
Same conservative LightGBM params as baseline_lgbm_v003_error_features.yaml, evaluated with query-template GroupKFold pressure validation. No Optuna, target encoding, pseudo-labeling, ensemble, Kaggle LB, or submission.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
