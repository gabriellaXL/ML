# Project Context: 查询规模估算

## Objective
- Build a reproducible ML pipeline for the Kaggle cardinality estimation assignment.
- Predict positive integer `Cardinality` for each row in `data/test.csv`.
- Optimize Mean Q-error: `max(pred / true, true / pred)`.

## Source Files
- `查询规模估算大作业说明.docx`: assignment specification.
- `plan.md`: implementation roadmap and experiment discipline.
- `data/train.csv`: 50,000 labeled queries with `Id, Tables, Join Conditions, Predicates, Cardinality`.
- `data/test.csv`: 5,000 unlabeled queries with `Id, Tables, Join Conditions, Predicates`.
- `data/sample_submission.csv`: required Kaggle submission shape and order.
- `data/column_min_max_vals.csv`: column statistics with `name, min, max, cardinality, num_unique_values`.
- `data/schematext.sql`: schema reference.

## Data Snapshot
- Target range in train: min `1`, median about `617,547`, max `460,456,073`.
- Query shape: 1 to 3 tables, 0 to 2 join conditions, 0 to 6 predicates.
- Common tables: `title`, `movie_keyword`, `cast_info`, `movie_companies`, `movie_info`, `movie_info_idx`.
- Predicate operators: `<`, `>`, `=`.
- High-value predicate columns include `t.production_year`, `t.kind_id`, `mk.keyword_id`, `ci.person_id`, `mc.company_id`.

## Modeling Strategy
- Predict `log1p(Cardinality)` and transform back with `expm1`.
- Submission cleanup:
  ```python
  pred_log = np.nan_to_num(pred_log, nan=0.0, neginf=0.0, posinf=np.log1p(max_train_cardinality))
  pred = np.expm1(pred_log)
  pred = np.clip(pred, 1, None)
  pred = np.rint(pred).astype(int)
  ```
- Start with sklearn baseline, then use LightGBM/XGBoost if available.
- Keep feature generation separate from experiment running.

## Validation
- Primary validation: `StratifiedKFold` over binned `log1p(Cardinality)`.
- Stress validation: `GroupKFold` over query template or structure signature.
- Local metric must use official Q-error without adding `+1`.

## Feature Versions
- `v001_base`: counts, operator counts, table/join/predicate presence features.
- `v002_stats`: column min/max, NDV, table cardinality, normalized predicate values, simple selectivity estimates.
- Later versions: query template frequency, join graph signature, crude cardinality estimates, safe fold-only target encoding.

## Reproducibility Contract
Each experiment should save:
- `config.yaml`
- `metrics.json`
- `oof.csv`
- `test_pred.csv`
- `submission.csv`
- `feature_importance.csv` when supported
- `feature_columns.json`
- `folds.csv`
- `env.json`
- `notes.md`

## Report Requirements
- Report is at most 10 pages, excluding AI tool usage statement.
- Include task understanding, parsing, features, validation, model/training, results, error analysis.
- AI usage statement should describe code assistance, experiment organization, result checks, and human review.
