# Experiment Harness

## Target Directory Layout
```text
src/
  parsing.py
  metrics.py
  validation.py
  build_features.py
  run_experiment.py
  make_submission.py
  check_submission.py
configs/
features/
outputs/
submissions/
reports/
docs/
tests/
```

## Minimal Commands
These are the intended commands after implementation.

```powershell
python .\src\build_features.py --version v001_base
python .\src\run_experiment.py --config .\configs\baseline_sklearn.yaml
python .\src\make_submission.py --run-id <run_id>
python .\src\check_submission.py --file .\submissions\<name>.csv
```

## Phase 0 Build Order
```powershell
python .\src\build_features.py --version v001_base
python .\src\run_experiment.py --config .\configs\baseline_sklearn.yaml
python .\src\check_submission.py --file .\outputs\<run_id>\submission.csv
```

## Feature Build Checks
- `features/<version>/train.parquet` exists.
- `features/<version>/test.parquet` exists.
- `feature_manifest.json` exists.
- Train/test feature columns are identical except target columns.
- All model features are numeric.
- No NaN or inf remains in model features.
- Manifest includes input hashes, feature columns, data shapes, and target summary.

## Metric Checks
Official local Q-error:

```python
pred = np.clip(pred, 1, None)
q = np.maximum(pred / true, true / pred)
mean_q = np.mean(q)
```

Do not add `+1` inside the metric.

## Prediction Cleanup
Submission generation must clean log predictions before and after `expm1`:

```python
pred_log = np.nan_to_num(
    pred_log,
    nan=0.0,
    neginf=0.0,
    posinf=np.log1p(max_train_cardinality),
)
pred = np.expm1(pred_log)
pred = np.clip(pred, 1, None)
pred = np.rint(pred).astype(int)
```

## Submission Checks
- Columns exactly: `Id,Cardinality`.
- Row count: 5,000.
- `Id` order equals `data/sample_submission.csv`.
- `Cardinality` is finite, integer, and `>= 1`.
- File path saved under `submissions/`.

## Run Artifact Contract
Each run folder under `outputs/<run_id>/` should contain:

```text
config.yaml
metrics.json
oof.csv
test_pred.csv
submission.csv
feature_columns.json
folds.csv
env.json
notes.md
```

Optional:
```text
feature_importance.csv
error_analysis.csv
```

## Run ID Format
Use a sortable ID:

```text
YYYYMMDD_HHMM_<feature_version>_<model>_<short_note>
```

Example:

```text
20260606_2130_v001_base_histgb_baseline
```

## Experiment Notes Template
```markdown
# Run Notes

## Goal

## Data / Feature Version

## Model

## Validation

## Metrics

## What Changed

## Failure Cases

## Next Step
```
