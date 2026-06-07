# Run Notes

## Goal
pressure_group_query_template

## Data / Feature Version
v003_error_features; 260 model features.

## Model
hist_gradient_boosting; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'group', 'group_by': 'query_template', 'n_splits': 5, 'random_state': 42, 'shuffle_groups': True, 'fold_strategy': 'GroupKFold-style pressure validation', 'n_unique_groups': 5811}

## Metrics
Mean Q-error: 18.492490
Median Q-error: 1.737974
P95 Q-error: 15.000893

## What Changed
Pressure validation for v003_error_features using query_template groups. This is not the main leaderboard proxy.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
