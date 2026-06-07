# Codex Workflow

## Operating Loop
1. Restate the immediate goal in one sentence.
2. Read only the files needed for that goal.
3. Make the smallest coherent change.
4. Run a check that proves the change works.
5. Save artifacts or notes.
6. Decide the next experiment from evidence, not vibes.

## Scope Rule
Do not paste long strategic advice back into Codex as a new global prompt. Convert strategy into one small task with files to read, files to edit, success checks, and explicit non-goals.

## Prompt Engineering
Use prompts that pin Codex to the current artifact and success condition.

### Good Prompts
```text
Read PROJECT_CONTEXT.md and plan.md. Implement src/parsing.py only.
It must parse Tables, Join Conditions, and Predicates into typed structures.
Add tiny tests or examples for empty joins, one-table queries, and three-table joins.
Do not train models yet.
```

### Phase 0 Starter Prompt
```text
Read AGENTS.md, PROJECT_CONTEXT.md, docs/HARNESS.md, and plan.md.
We are in Phase 0. Do not train strong models, tune hyperparameters, add target encoding, or ensemble.

Implement only:
1. src/parsing.py
2. src/metrics.py
3. src/validation.py
4. minimal tests or self-check examples for those files

Success checks:
- parser handles empty Join Conditions, empty Predicates, one-table queries, and three-table joins
- official Q-error uses max(pred / true, true / pred) without +1
- prediction cleanup returns finite positive integers
- stratified and group folds are reproducible

Return changed files, check commands, and any parser assumptions.
```

```text
Using the existing parser, implement v001_base in src/build_features.py.
Output features/v001_base/train.parquet, test.parquet, and feature_manifest.json.
Verify train/test columns align and contain no NaN/inf.
```

```text
Run one sklearn baseline using v001_base.
Save metrics, OOF predictions, test predictions, submission, folds, config, and notes.
Report Mean Q-error and the top failure cases.
```

## Context Engineering
Keep high-signal context in files that Codex can read quickly:
- `PROJECT_CONTEXT.md`: assignment, data snapshot, modeling constraints.
- `AGENTS.md`: repo rules and role boundaries.
- `docs/HARNESS.md`: commands, artifacts, checks.
- `outputs/<run_id>/notes.md`: what changed, metrics, next move.

Avoid feeding full CSV rows into prompts unless debugging a concrete parser issue. Prefer compact summaries, schema, headers, and sampled failures.

## Harness Engineering
The harness should make experiments boring:
- one command to build features
- one command to run an experiment
- one command to make a submission
- one command to check a submission

Every command should be repeatable from a clean checkout after installing dependencies.

## Sub-Agent Handoff Format
When handing work to another agent or future Codex session, use this compact template:

```text
Role:
Goal:
Files to read:
Files to edit:
Success checks:
Do not:
Return:
```

## Example Handoffs

```text
Role: Parsing Agent
Goal: Implement robust parsing helpers.
Files to read: PROJECT_CONTEXT.md, data/train.csv header/sample, data/test.csv header/sample.
Files to edit: src/parsing.py, tests/test_parsing.py.
Success checks: parser handles empty Join Conditions and predicate triples; tests pass.
Do not: build features or train models.
Return: changed files, test command, parser assumptions.
```

```text
Role: Modeling Agent
Goal: Run sklearn baseline on v001_base.
Files to read: PROJECT_CONTEXT.md, features/v001_base/feature_manifest.json.
Files to edit: src/run_experiment.py, configs/baseline_sklearn.yaml.
Success checks: metrics.json, oof.csv, test_pred.csv, submission.csv exist.
Do not: use Kaggle LB or target encoding.
Return: Mean Q-error, config path, run folder.
```
