# Leaderboard Submissions

| date | run_id | submission | public_lb | local_mean_q | group_mean_q | notes |
|---|---|---|---:|---:|---:|---|
| 2026-06-07 | `20260607_0826_v003_error_features_lightgbm_baseline_lgbm` | `outputs/20260607_0826_v003_error_features_lightgbm_baseline_lgbm/submission.csv` | `4.54285` | `5.31594` | `5.80254` | First human-reviewed Kaggle candidate; Public LB is better than local CV, validation appears conservative. |
| 2026-06-07 | `20260607_0849_v003_error_features_lightgbm_baseline_lgbm_seed3407` | `outputs/20260607_0849_v003_error_features_lightgbm_baseline_lgbm_seed3407/submission.csv` | `4.99102` | `5.01780` |  | Strongest local single seed by stratified mean/max, but Public LB is worse than seed42; do not assume seed-only local gains transfer to LB. |
| 2026-06-07 | `20260607_0850_v003_error_features_lightgbm_multiseed_log_average` | `outputs/20260607_0850_v003_error_features_lightgbm_multiseed_log_average/submission.csv` | `4.66291` | `5.19500` |  | Five-seed log average is more stable than seed3407 on Public LB, but still worse than the original seed42 baseline. Keep seed42 as current best. |
| 2026-06-07 | `20260607_0920_v003_error_features_lightgbm_manual_lgbm_deeper_pressure_group_query_template` | `outputs/20260607_0920_v003_error_features_lightgbm_manual_lgbm_deeper_pressure_group_query_template/submission.csv` | `4.35172` | `4.88980` | `5.44720` | New best Public LB. Deeper LightGBM improves local/group mean and max; submitted file came from the group pressure run output. |
