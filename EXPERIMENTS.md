# Experiments

## 20260606_2240_v001_base_hist_gradient_boosting_baseline_sklearn

- `run_id`: `20260606_2240_v001_base_hist_gradient_boosting_baseline_sklearn`
- `feature_version`: `v001_base`
- `model`: `hist_gradient_boosting`
- `validation`: stratified 5-fold over binned `log1p(Cardinality)`, `n_bins=10`, `random_state=42`
- `mean_q_error`: `500.17302156442145`
- `median_q_error`: `2.5978458759513234`
- `p95_q_error`: `46.33619628873897`
- `max_q_error`: `4004242.0`

Interpretation: the baseline is a valid end-to-end run and the median error is usable for a first structural-feature model, but the mean is dominated by a small number of catastrophic high-Q-error samples. This suggests the model needs predicate-value/statistical features before stronger modeling.

Next step: build `v002_stats` by adding safe column-statistic and selectivity features from `column_min_max_vals.csv`, then run the same sklearn harness without tuning.

## 20260606_2332_v002_stats_hist_gradient_boosting_baseline_sklearn

- `run_id`: `20260606_2332_v002_stats_hist_gradient_boosting_baseline_sklearn`
- `feature_version`: `v002_stats`
- `model`: `hist_gradient_boosting`
- `validation`: stratified 5-fold over binned `log1p(Cardinality)`, `n_bins=10`, `random_state=42`
- `mean_q_error`: `18.83073755932276`
- `median_q_error`: `1.558367324213748`
- `p95_q_error`: `14.0`
- `max_q_error`: `190875.0`

Interpretation: reusing the same HistGradientBoosting setup with v002_stats gives a large improvement. Mean Q-error drops from `500.1730` to `18.8307`, median drops from `2.5978` to `1.5584`, and p95 drops from `46.3362` to `14.0`. Column statistics and selectivity-style features are carrying real signal.

Remaining risk: the worst OOF errors are still tiny true-cardinality queries predicted too high, often multi-table queries with `movie_companies`, early/edge `production_year`, and selective type/company predicates.

Next step: inspect v002 high-error samples and consider small, safe feature additions such as richer join/template signatures or value-bucket interactions before moving to stronger model libraries.

## 20260606_2347_v002_stats_hist_gradient_boosting_pressure_group_query_template

- `run_id`: `20260606_2347_v002_stats_hist_gradient_boosting_pressure_group_query_template`
- `feature_version`: `v002_stats`
- `model`: `hist_gradient_boosting`
- `validation`: query-template group pressure validation, 5 folds, `random_state=42`, `n_unique_groups=5811`
- `mean_q_error`: `22.22066971122355`
- `median_q_error`: `1.6727756547103652`
- `p95_q_error`: `14.73224584511059`
- `max_q_error`: `167999.0`

Interpretation: this is a pressure validation, not the main leaderboard proxy. Compared with the v002 stratified baseline, GroupKFold is moderately worse but does not collapse: mean Q-error rises from `18.8307` to `22.2207`, median from `1.5584` to `1.6728`, and p95 from `14.0` to `14.7322`. The model is using more than pure template memorization, but the gap suggests template-out generalization still deserves attention.

Remaining risk: high-error rows are again tiny-cardinality queries predicted too high, especially early `production_year`, `movie_companies`, and selective multi-predicate joins.

Next step: because LightGBM is not installed in the current environment, prefer `v003` error-focused features before spending time on model-library setup or tuning.

## 20260607_0819_v003_error_features_hist_gradient_boosting_baseline_sklearn

- `run_id`: `20260607_0819_v003_error_features_hist_gradient_boosting_baseline_sklearn`
- `feature_version`: `v003_error_features`
- `model`: `hist_gradient_boosting`
- `validation`: stratified 5-fold over binned `log1p(Cardinality)`, `n_bins=10`, `random_state=42`
- `mean_q_error`: `17.3637846766491`
- `median_q_error`: `1.572042427472459`
- `p95_q_error`: `13.83726144141609`
- `p99_q_error`: `69.0`
- `max_q_error`: `185456.0`

Interpretation: v003_error_features is a modest but real improvement over v002_stats on the main stratified validation. Mean Q-error improves from `18.8307` to `17.3638`; p95 improves from `14.0` to `13.8373`; p99 improves from `69.6151` to `69.0`; max improves from `190875.0` to `185456.0`. Median is slightly worse (`1.5584` to `1.5720`), so the gain is mostly in the tail and mean.

Remaining risk: top errors are still tiny-cardinality overpredictions, led again by company/year/type combinations.

Next step: compare pressure validation before deciding whether the extra hand-built features are stable enough.

## 20260607_0819_v003_error_features_hist_gradient_boosting_pressure_group_query_template

- `run_id`: `20260607_0819_v003_error_features_hist_gradient_boosting_pressure_group_query_template`
- `feature_version`: `v003_error_features`
- `model`: `hist_gradient_boosting`
- `validation`: query-template group pressure validation, 5 folds, `random_state=42`, `n_unique_groups=5811`
- `mean_q_error`: `18.492489544559614`
- `median_q_error`: `1.7379739310581552`
- `p95_q_error`: `15.000892857142778`
- `p99_q_error`: `78.57892407218287`
- `max_q_error`: `175471.0`

Interpretation: v003 improves the group pressure mean strongly versus v002 (`22.2207` to `18.4925`) and slightly improves p99 (`79.5134` to `78.5789`). However, median, p95, and max are worse than v002 group, so the extra features help many hard cases but do not uniformly reduce the tail under template-out validation.

Next step: install/run one conservative LightGBM baseline on v003 before another feature pass. The feature set is now informative enough that model capacity and tree-splitting behavior are likely worth testing, without Optuna or ensembling.

## 20260607_0826_v003_error_features_lightgbm_baseline_lgbm

- `run_id`: `20260607_0826_v003_error_features_lightgbm_baseline_lgbm`
- `feature_version`: `v003_error_features`
- `model`: `lightgbm`
- `validation`: stratified 5-fold over binned `log1p(Cardinality)`, `n_bins=10`, `random_state=42`
- `mean_q_error`: `5.315939112483528`
- `median_q_error`: `1.2436233497023665`
- `p95_q_error`: `8.863719048896032`
- `p99_q_error`: `44.5`
- `max_q_error`: `39351.0`

Interpretation: the conservative LightGBM baseline is a major improvement over the v003 sklearn baseline on the main validation. Mean Q-error drops from `17.3638` to `5.3159`, median from `1.5720` to `1.2436`, p95 from `13.8373` to `8.8637`, p99 from `69.0` to `44.5`, and max from `185456.0` to `39351.0`. The model benefits strongly from the v003 numeric/selectivity features without target encoding, Optuna, or ensembling.

Remaining risk: the worst rows are still true-cardinality `1` queries predicted too high, especially `production_year` with `movie_companies`, `cast_info`, or `movie_info` joins. Fold 1 has the largest single outlier, so pressure validation should still be checked before treating this as robust.

Next step: run a LightGBM query-template group pressure validation using the same conservative parameters, then consider a very limited manual LightGBM parameter pass only if the pressure result does not regress badly.

## 20260607_0831_v003_error_features_lightgbm_pressure_group_query_template

- `run_id`: `20260607_0831_v003_error_features_lightgbm_pressure_group_query_template`
- `feature_version`: `v003_error_features`
- `model`: `lightgbm`
- `validation`: query-template group pressure validation, 5 folds, `random_state=42`, `n_unique_groups=5811`
- `mean_q_error`: `5.802536226777466`
- `median_q_error`: `1.3636363636363635`
- `p95_q_error`: `9.357242185044438`
- `p99_q_error`: `45.8229530193452`
- `max_q_error`: `37534.0`

Interpretation: using identical LightGBM parameters under query-template GroupKFold pressure validation remains close to the stratified result. Mean Q-error rises moderately from `5.3159` to `5.8025`, median from `1.2436` to `1.3636`, p95 from `8.8637` to `9.3572`, and p99 from `44.5` to `45.8230`, while max is slightly lower (`39351` to `37534`). This is a healthy stability check: the model is not simply memorizing repeated query templates.

Remaining risk: high-error cases are still dominated by tiny true-cardinality rows predicted too high, so any future tuning should watch max and p99 rather than optimizing only mean.

Next step: treat the v003 LightGBM stratified submission as the first human-reviewed Kaggle candidate after manual artifact review. If improving before submission, prefer one limited manual LightGBM parameter pass or calibrated clipping analysis, still without Optuna, target encoding, or ensembling.

## 20260607_0845-0850_v003_error_features_lightgbm_multiseed

Members:

- `20260607_0845_v003_error_features_lightgbm_baseline_lgbm_seed7`
- `20260607_0846_v003_error_features_lightgbm_baseline_lgbm_seed21`
- `20260607_0847_v003_error_features_lightgbm_baseline_lgbm_seed42`
- `20260607_0848_v003_error_features_lightgbm_baseline_lgbm_seed2026`
- `20260607_0849_v003_error_features_lightgbm_baseline_lgbm_seed3407`

All five runs use `v003_error_features`, stratified 5-fold validation, and identical LightGBM params. Only `model.random_state` changes across seeds. The ensemble run is:

- `run_id`: `20260607_0850_v003_error_features_lightgbm_multiseed_log_average`
- `method`: simple arithmetic average of member `pred_log` values for OOF and test predictions
- `feature_version`: `v003_error_features`
- `model`: `lightgbm_multiseed_log_average`
- `validation`: stratified 5-fold over binned `log1p(Cardinality)`, `n_bins=10`, `random_state=42`

| run | mean_q_error | median_q_error | p95_q_error | p99_q_error | max_q_error |
|---|---:|---:|---:|---:|---:|
| seed 7 | `5.156252868318123` | `1.2446282215131939` | `8.864936440677921` | `44.60110144927559` | `34145.0` |
| seed 21 | `5.245035615125199` | `1.2438995013750387` | `8.76309078544712` | `44.75250000000051` | `35289.0` |
| seed 42 | `5.315939112483528` | `1.2436233497023665` | `8.863719048896032` | `44.5` | `39351.0` |
| seed 2026 | `5.571433455191136` | `1.2421040722528707` | `8.72205958622083` | `45.0006666666668` | `49987.0` |
| seed 3407 | `5.017824587383647` | `1.2453248106944361` | `8.76614865951273` | `44.068000000000275` | `30587.0` |
| 5-seed log average | `5.195036787148996` | `1.234053025563354` | `8.728891279350652` | `44.397022448507386` | `37331.0` |

Interpretation: multi-seed averaging improves over the accepted seed-42 baseline on mean, median, p95, p99, and max Q-error, but it does not beat the best individual seed (`3407`) on mean, p99, or max. The ensemble's main benefit is a smoother median and p95, not a decisive tail reduction.

Submission sanity for the ensemble passed: 5000 rows, `Id` order matches `sample_submission.csv`, `Cardinality` values are finite positive integers.

Group pressure was not rerun for all five seeds because the accepted seed-42 LightGBM group pressure was already close to stratified validation, and the ensemble did not clearly dominate the best single seed on stratified CV. If we need a second submission candidate after the seed-42 submission, compare the seed-3407 submission and the 5-seed log-average submission manually.

Next step: use `seed42` as the first candidate and consider `seed3407` or the 5-seed log average as the second candidate. The ensemble is reasonable, but seed 3407 is the cleaner second candidate if optimizing for mean and max CV Q-error.

## Kaggle submission: 20260607_0826_v003_error_features_lightgbm_baseline_lgbm

- `submission_file`: `outputs/20260607_0826_v003_error_features_lightgbm_baseline_lgbm/submission.csv`
- `public_lb_score`: `4.54285`
- `local_stratified_mean_q_error`: `5.315939112483528`
- `group_pressure_mean_q_error`: `5.802536226777466`

Interpretation: first human-reviewed Kaggle submission is successful. Public LB is better than the main local CV and close enough to confirm that the current validation setup is useful and slightly conservative.

## 20260607_0915-0920_v003_error_features_lightgbm_manual_sweep

Current best Kaggle candidate before this sweep:

- `run_id`: `20260607_0826_v003_error_features_lightgbm_baseline_lgbm`
- `public_lb_score`: `4.54285`
- `local_stratified_mean_q_error`: `5.315939112483528`

Rules followed: no Optuna, no target encoding, no XGBoost, no new features, no Kaggle submission. All configs use `v003_error_features`, seed `42`, and the same stratified folds as the current best. Group pressure was run only for the best stratified config.

Stratified CV:

| config | key change | mean_q_error | median_q_error | p95_q_error | p99_q_error | max_q_error |
|---|---|---:|---:|---:|---:|---:|
| current best seed42 | baseline params | `5.315939112483528` | `1.2436233497023665` | `8.863719048896032` | `44.5` | `39351.0` |
| deeper | `num_leaves=63`, `min_child_samples=50` | `4.8898259871199805` | `1.2091052237882667` | `8.722630851091532` | `46.07207792207805` | `22599.0` |
| regularized | `reg_lambda=5.0`, `min_child_samples=80` | `5.427953542689964` | `1.246382244834324` | `9.0` | `46.62541666666675` | `33378.0` |
| robust_l1 | `objective=regression_l1`, `metric=mae` | `24.80604818390267` | `1.1800630523314006` | `10.528670188332558` | `72.00111111111134` | `174661.0` |
| slower | `learning_rate=0.03`, `n_estimators=1333` | `5.242548604321929` | `1.2410980586730604` | `8.720930232558139` | `44.666666666666664` | `30874.0` |

Group pressure:

| config | mean_q_error | median_q_error | p95_q_error | p99_q_error | max_q_error |
|---|---:|---:|---:|---:|---:|
| current best seed42 group | `5.802536226777466` | `1.3636363636363635` | `9.357242185044438` | `45.8229530193452` | `37534.0` |
| deeper group | `5.4472125817503505` | `1.3500859887991299` | `9.75` | `47.143928571428795` | `30085.0` |

Tail on true `Cardinality <= 10` under stratified CV:

| config | n_tail | mean_q_error | median_q_error | p95_q_error | p99_q_error | max_q_error | overpred_ge100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| current best seed42 | `1972` | `69.13263063846229` | `7.4222222222222225` | `104.14999999999993` | `530.8999999999996` | `39351.0` | `107` |
| deeper | `1972` | `57.91319082230594` | `6.944444444444445` | `110.0` | `487.80999999999676` | `22599.0` | `116` |
| regularized | `1972` | `70.72019120866737` | `7.5777777777777775` | `116.1199999999997` | `562.9049999999947` | `33378.0` | `119` |
| robust_l1 | `1972` | `503.4906649441386` | `8.944444444444445` | `286.1249999999959` | `9274.807499999984` | `174661.0` | `166` |
| slower | `1972` | `67.07878292121444` | `7.0` | `105.29499999999943` | `521.7299999999987` | `30874.0` | `104` |

Top feature-importance shift:

- Baseline top features are led by `stats_normalized_value_mean`, `stats_normalized_value_min`, `stats_normalized_value_sum`, `log_naive_cardinality_after_selectivity`, and `stats_pred_col_mc_company_id_value_mean`.
- Deeper keeps the same normalized-value/statistical features at the top, but raw value aggregates move up: `stats_value_sum`, `stats_value_mean`, and `stats_value_max` enter the top 10.
- `template_frequency` also enters the deeper top 10, suggesting the higher leaf count uses template-frequency signal more aggressively.
- `log_naive_cardinality_after_selectivity` remains important but drops from rank 4 to rank 10 in the deeper run.

Interpretation: `deeper` is the only clearly useful sweep member. It improves stratified mean, median, p95, and max Q-error versus the current seed42 baseline, and it also improves group pressure mean and max. The caution is that stratified p99, group p95/p99, and the count of tiny-cardinality overpredictions above 100x get slightly worse. `slower` is safer-looking in the tiny tail but does not improve enough overall; `regularized` is weaker; `robust_l1` fails badly despite a low median.

Next Kaggle candidate recommendation: at most one, `deeper`. It is worth one human-reviewed Kaggle submission because local mean and max improve materially and group pressure does not collapse. Do not submit `regularized`, `robust_l1`, `slower`, or the seed ensemble before seeing whether `deeper` improves Public LB.
