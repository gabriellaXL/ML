# Run Notes

## Goal
manual_lgbm_deeper_pressure_group_query_template

## Data / Feature Version
v003_error_features; 260 model features.

## Model
lightgbm; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{'type': 'group', 'group_by': 'query_template', 'n_splits': 5, 'random_state': 42, 'shuffle_groups': True, 'fold_strategy': 'GroupKFold-style pressure validation', 'n_unique_groups': 5811}

## Metrics
Mean Q-error: 5.447213
Median Q-error: 1.350086
P95 Q-error: 9.750000

## What Changed
Group pressure validation for the manual deeper LightGBM config on v003_error_features. Same model params as baseline_lgbm_v003_error_features_deeper.yaml; only validation changes to query-template groups. No Optuna, target encoding, XGBoost, new features, ensemble, Kaggle LB, or submission.

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
