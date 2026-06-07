# AGENTS.md

This repository is for a Kaggle-style machine learning assignment on SQL query cardinality estimation.

## Prime Directive
Make progress through small, reproducible experiment increments. Prefer a working end-to-end baseline over isolated clever features.

## Current Phase
Phase 0 is harness construction. Until the first baseline run is complete, do not add Optuna, target encoding, neural models, stacking, pseudo-labeling, or Kaggle API automation.

## Project Rules
- Read `PROJECT_CONTEXT.md` and `plan.md` before making non-trivial changes.
- Do not change raw data files.
- Do not tune from Kaggle Public LB. Use local CV first.
- Predict in log space with `log1p(Cardinality)`.
- Clean submission predictions to finite positive integers.
- Keep train/test feature columns identical.
- Any target encoding must be fit inside CV folds only.
- Save enough artifacts to reproduce each run.
- Treat the roles below as task lenses, not as concurrent autonomous agents.
- Ask for human confirmation before any Kaggle submission or major modeling direction change.

## Recommended Roles

### Context Agent
- Maintains `PROJECT_CONTEXT.md`, schema notes, data snapshots, and report-ready explanations.
- Checks whether new code still matches assignment requirements.

### Parsing Agent
- Owns SQL-structure parsing for `Tables`, `Join Conditions`, and `Predicates`.
- Produces table aliases, join edges, predicate triples, and query templates.
- Adds focused parser tests for empty joins, single-table queries, multi-predicate queries, and three-table joins.

### Feature Agent
- Owns `src/build_features.py` and feature manifests.
- Builds versioned feature folders under `features/`.
- Ensures train/test features are numeric, aligned, finite, and documented.

### Validation Agent
- Owns `src/metrics.py` and `src/validation.py`.
- Implements official Q-error, stratified folds, and group folds.
- Saves fold assignment files for reproducibility.

### Modeling Agent
- Owns `src/run_experiment.py`, configs, and model choices.
- Starts with sklearn baselines, then adds LightGBM/XGBoost if installed.
- Saves OOF predictions, test predictions, metrics, feature importances, and run notes.

### Submission Agent
- Owns `src/make_submission.py` and `submissions/`.
- Verifies `Id` order against `sample_submission.csv`.
- Applies final prediction cleanup and writes `Id,Cardinality` only.

### Report Agent
- Owns `reports/`.
- Converts experiment artifacts into a concise report and AI tool usage section.
- Emphasizes reproducibility and error analysis.

## Default Work Order
1. Create project folders.
2. Implement parser, metric, and validation helpers.
3. Generate `v001_base` features.
4. Run sklearn baseline end to end.
5. Add `v002_stats` features.
6. Run stronger tree models.
7. Tune only stable configs.
8. Ensemble stable log-space predictions.
9. Generate final submission and report notes.

## Definition of Done for a Run
- Command is documented.
- Feature version is recorded.
- CV metric is saved.
- OOF and test predictions are saved.
- Submission file passes shape, order, finite, positive integer checks.
- Notes include what changed and what to try next.

## Phase 0 Acceptance
- `src/parsing.py`, `src/metrics.py`, and `src/validation.py` exist and pass focused checks.
- `features/v001_base/` contains cached train/test feature matrices and a manifest.
- `configs/baseline_sklearn.yaml` can run end to end.
- One baseline run exists under `outputs/`.
- `experiments.md` or `EXPERIMENTS.md` records the baseline result.
