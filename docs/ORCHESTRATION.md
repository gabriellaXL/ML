# Orchestration

This project uses a deterministic queue instead of free-form agent chatter.

## Purpose

`orchestrator.py` runs small experiment tasks from `experiment_queue.yaml` and updates the queue after each task. It stops at human gates, especially Kaggle submissions.

## Task Kinds

- `experiment`: runs `src/run_experiment.py` through the existing Python harness.
- `average`: runs `src/average_predictions.py` logic to average member predictions in log space.
- `human_gate`: stops the queue and asks for manual review.

## Commands

Preview the next action:

```powershell
python .\orchestrator.py --dry-run --max-tasks 1
```

Run one pending machine task:

```powershell
python .\orchestrator.py --max-tasks 1
```

Run until the next human gate or failure:

```powershell
python .\orchestrator.py
```

## Rules

- Do not put Kaggle submission inside the queue.
- Do not put broad modeling direction changes inside the queue.
- Add only small, reversible experiment tasks.
- A failed task marks itself `failed` and stops the queue.
- A completed task records `run_id`, `run_dir`, `submission_path`, and key metrics.

## Minimal Pending Experiment Example

```yaml
- id: lgbm_v003_seed123
  kind: experiment
  status: pending
  config: configs/baseline_lgbm_v003_error_features_seed123.yaml
```

## Minimal Average Example

```yaml
- id: lgbm_v003_three_seed_average
  kind: average
  status: pending
  member_task_ids:
    - lgbm_v003_seed7
    - lgbm_v003_seed21
    - lgbm_v003_seed123
  output_dir: outputs/lgbm_v003_three_seed_average
```
