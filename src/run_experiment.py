"""Run reproducible sklearn experiments on cached feature matrices."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor

from metrics import clean_log_predictions, mean_q_error, q_error
from parsing import parse_query
from validation import make_group_folds, make_stratified_folds


ID_COLUMN = "Id"
TARGET_COLUMN = "Cardinality"
DATA_DIR_NAME = "data"


def data_path(project_root: Path, filename: str) -> Path:
    data_file = project_root / DATA_DIR_NAME / filename
    if data_file.exists():
        return data_file
    return project_root / filename


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def dump_yaml(data: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def make_run_id(config: dict[str, Any]) -> str:
    run_name = config.get("run", {}).get("name", "run")
    feature_version = config.get("features", {}).get("version", "features")
    model_name = config.get("model", {}).get("name", "model")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    return f"{stamp}_{feature_version}_{model_name}_{run_name}"


def load_feature_manifest(feature_dir: Path) -> dict[str, Any]:
    manifest_path = feature_dir / "feature_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing feature manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_feature_data(feature_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    train_path = feature_dir / "train.parquet"
    test_path = feature_dir / "test.parquet"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing train features: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test features: {test_path}")

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    manifest = load_feature_manifest(feature_dir)
    return train, test, manifest


def make_model(config: dict[str, Any], random_state: int | None = None):
    model_config = config.get("model", {})
    name = model_config.get("name")
    params = deepcopy(model_config.get("params", {}))
    base_random_state = model_config.get("random_state", random_state)
    if random_state is None:
        random_state = base_random_state

    if name == "hist_gradient_boosting":
        params.setdefault("random_state", random_state)
        return HistGradientBoostingRegressor(**params)
    if name == "ridge":
        return Ridge(**params)
    if name == "dummy_median":
        params.setdefault("strategy", "median")
        return DummyRegressor(**params)
    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError(
                "model.name='lightgbm' requires the lightgbm package to be installed"
            ) from exc

        params.setdefault("random_state", random_state)
        return LGBMRegressor(**params)
    raise ValueError(f"Unsupported model: {name!r}")


def validate_inputs(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
) -> None:
    if ID_COLUMN not in train.columns or ID_COLUMN not in test.columns:
        raise ValueError("Id column is required in train and test features")
    if target_column not in train.columns:
        raise ValueError(f"Missing target column in train features: {target_column}")
    if target_column in feature_columns:
        raise ValueError("target column must not be listed as a model feature")
    missing_train = [col for col in feature_columns if col not in train.columns]
    missing_test = [col for col in feature_columns if col not in test.columns]
    if missing_train or missing_test:
        raise ValueError(
            f"Missing feature columns; train={missing_train[:5]}, test={missing_test[:5]}"
        )

    train_values = train[feature_columns].to_numpy(dtype=float)
    test_values = test[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(train_values).all():
        raise ValueError("train model features contain NaN or inf")
    if not np.isfinite(test_values).all():
        raise ValueError("test model features contain NaN or inf")


def summarize_q_errors(q_values: np.ndarray) -> dict[str, float]:
    return {
        "mean_q_error": float(np.mean(q_values)),
        "median_q_error": float(np.median(q_values)),
        "p90_q_error": float(np.quantile(q_values, 0.90)),
        "p95_q_error": float(np.quantile(q_values, 0.95)),
        "p99_q_error": float(np.quantile(q_values, 0.99)),
        "max_q_error": float(np.max(q_values)),
    }


def query_template_groups(project_root: Path, train: pd.DataFrame) -> np.ndarray:
    raw_train_path = data_path(project_root, "train.csv")
    if not raw_train_path.exists():
        raise FileNotFoundError(f"Missing raw train.csv for query templates: {raw_train_path}")

    raw_train = pd.read_csv(raw_train_path)
    if len(raw_train) != len(train):
        raise ValueError("raw train.csv row count does not match cached train features")
    raw_ids = raw_train[ID_COLUMN].astype(str).to_numpy()
    feature_ids = train[ID_COLUMN].astype(str).to_numpy()
    if not np.array_equal(raw_ids, feature_ids):
        raise ValueError("raw train.csv Id order does not match cached train features")

    return np.asarray(
        [
            parse_query(row["Tables"], row["Join Conditions"], row["Predicates"]).template
            for _, row in raw_train.iterrows()
        ],
        dtype=object,
    )


def make_validation_folds(
    validation_config: dict[str, Any],
    y: np.ndarray,
    train: pd.DataFrame,
    project_root: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    validation_type = validation_config.get("type")
    n_splits = int(validation_config.get("n_splits", 5))
    random_state = int(validation_config.get("random_state", 42))

    if validation_type == "stratified":
        fold_ids = make_stratified_folds(
            y,
            n_splits=n_splits,
            n_bins=int(validation_config.get("n_bins", 10)),
            random_state=random_state,
        )
        return fold_ids, {
            **validation_config,
            "fold_strategy": "StratifiedKFold over binned log1p target",
        }

    if validation_type == "group":
        group_by = validation_config.get("group_by", "query_template")
        if group_by == "query_template":
            groups = query_template_groups(project_root, train)
        elif group_by in train.columns:
            groups = train[group_by].to_numpy()
        else:
            raise ValueError(
                "group validation requires group_by='query_template' or a cached "
                f"feature column; got {group_by!r}"
            )
        fold_ids = make_group_folds(
            groups,
            n_splits=n_splits,
            random_state=random_state,
            shuffle_groups=bool(validation_config.get("shuffle_groups", True)),
        )
        return fold_ids, {
            **validation_config,
            "fold_strategy": "GroupKFold-style pressure validation",
            "n_unique_groups": int(len(np.unique(groups))),
        }

    raise ValueError(f"Unsupported validation.type: {validation_type!r}")


def write_error_analysis(
    run_dir: Path,
    project_root: Path,
    oof_df: pd.DataFrame,
    top_n: int = 200,
) -> None:
    columns = [ID_COLUMN, "Tables", "Join Conditions", "Predicates"]
    error_df = oof_df.sort_values("q_error", ascending=False).head(top_n)[
        [ID_COLUMN, "fold", "true_cardinality", "pred_cardinality", "q_error"]
    ]

    raw_train_path = data_path(project_root, "train.csv")
    if raw_train_path.exists():
        raw_train = pd.read_csv(raw_train_path)
        if all(column in raw_train.columns for column in columns):
            error_df = error_df.merge(raw_train[columns], on=ID_COLUMN, how="left")

    error_df.to_csv(run_dir / "error_analysis.csv", index=False)


def run_experiment(config_path: Path, project_root: Path | None = None) -> dict[str, Any]:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[1]
    project_root = project_root.resolve()
    config_path = config_path.resolve()
    config = load_yaml(config_path)

    feature_dir = (project_root / config["features"]["path"]).resolve()
    train, test, manifest = load_feature_data(feature_dir)
    feature_columns = list(manifest["feature_columns"])
    target_column = config.get("target", {}).get("column", TARGET_COLUMN)
    validate_inputs(train, test, feature_columns, target_column)

    output_root = (project_root / config.get("run", {}).get("output_dir", "outputs")).resolve()
    run_id = config.get("run", {}).get("run_id") or make_run_id(config)
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    X = train[feature_columns].to_numpy(dtype=float)
    X_test = test[feature_columns].to_numpy(dtype=float)
    y = train[target_column].to_numpy(dtype=float)
    y_log = np.log1p(y)
    max_train_cardinality = float(np.max(y))

    validation_config = config.get("validation", {})
    fold_ids, validation_summary = make_validation_folds(
        validation_config=validation_config,
        y=y,
        train=train,
        project_root=project_root,
    )
    n_splits = int(validation_config.get("n_splits", 5))

    oof_log = np.full(len(train), np.nan, dtype=float)
    fold_metrics: list[dict[str, Any]] = []
    model_random_state = int(config.get("model", {}).get("random_state", 42))

    for fold_id in range(n_splits):
        train_idx = np.flatnonzero(fold_ids != fold_id)
        valid_idx = np.flatnonzero(fold_ids == fold_id)
        model = make_model(config, random_state=model_random_state + fold_id)
        model.fit(X[train_idx], y_log[train_idx])
        valid_pred_log = model.predict(X[valid_idx])
        oof_log[valid_idx] = valid_pred_log
        valid_pred = clean_log_predictions(valid_pred_log, max_train_cardinality)
        valid_q = q_error(y[valid_idx], valid_pred)
        fold_metrics.append(
            {
                "fold": fold_id,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                **summarize_q_errors(valid_q),
            }
        )

    if not np.isfinite(oof_log).all():
        raise RuntimeError("OOF log predictions contain missing values")

    oof_pred = clean_log_predictions(oof_log, max_train_cardinality)
    oof_q = q_error(y, oof_pred)

    final_model = make_model(config, random_state=model_random_state)
    final_model.fit(X, y_log)
    test_pred_log = final_model.predict(X_test)
    test_pred = clean_log_predictions(test_pred_log, max_train_cardinality)

    metrics = {
        "run_id": run_id,
        "config_path": str(config_path),
        "feature_version": manifest.get("feature_version"),
        "model": config.get("model", {}).get("name"),
        "target_transform": "log1p",
        "n_features": len(feature_columns),
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "validation": validation_summary,
        "overall": summarize_q_errors(oof_q),
        "mean_q_error_check": mean_q_error(y, oof_pred),
        "folds": fold_metrics,
    }

    folds_df = pd.DataFrame({ID_COLUMN: train[ID_COLUMN], "fold": fold_ids})
    oof_df = pd.DataFrame(
        {
            ID_COLUMN: train[ID_COLUMN],
            "fold": fold_ids,
            "true_cardinality": y.astype(np.int64),
            "pred_log": oof_log,
            "pred_cardinality": oof_pred,
            "q_error": oof_q,
        }
    )
    test_pred_df = pd.DataFrame(
        {
            ID_COLUMN: test[ID_COLUMN],
            "pred_log": test_pred_log,
            "Cardinality": test_pred,
        }
    )
    submission_df = test_pred_df[[ID_COLUMN, "Cardinality"]].copy()

    config_to_save = deepcopy(config)
    config_to_save.setdefault("run", {})["run_id"] = run_id
    config_to_save["resolved_feature_dir"] = str(feature_dir)

    dump_yaml(config_to_save, run_dir / "config.yaml")
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    oof_df.to_csv(run_dir / "oof.csv", index=False)
    test_pred_df.to_csv(run_dir / "test_pred.csv", index=False)
    submission_df.to_csv(run_dir / "submission.csv", index=False)
    folds_df.to_csv(run_dir / "folds.csv", index=False)
    (run_dir / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "lightgbm": package_version("lightgbm"),
    }
    (run_dir / "env.json").write_text(
        json.dumps(env, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_error_analysis(
        run_dir,
        project_root,
        oof_df,
        top_n=int(config.get("error_analysis", {}).get("top_n", 200)),
    )
    write_notes(run_dir, config, metrics)

    if hasattr(final_model, "feature_importances_"):
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": final_model.feature_importances_,
            }
        ).sort_values("importance", ascending=False).to_csv(
            run_dir / "feature_importance.csv", index=False
        )

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "metrics": metrics,
        "submission_path": str(run_dir / "submission.csv"),
    }


def write_notes(run_dir: Path, config: dict[str, Any], metrics: dict[str, Any]) -> None:
    notes = config.get("run", {}).get("notes", "")
    overall = metrics["overall"]
    text = f"""# Run Notes

## Goal
{config.get("run", {}).get("name", "experiment")}

## Data / Feature Version
{metrics["feature_version"]}; {metrics["n_features"]} model features.

## Model
{metrics["model"]}; no Optuna, target encoding, pseudo-labeling, or ensemble.

## Validation
{metrics["validation"]}

## Metrics
Mean Q-error: {overall["mean_q_error"]:.6f}
Median Q-error: {overall["median_q_error"]:.6f}
P95 Q-error: {overall["p95_q_error"]:.6f}

## What Changed
{notes}

## Failure Cases
See `error_analysis.csv` for the top high-Q-error OOF samples.

## Next Step
Use the recorded metrics and error analysis to decide the next small step.
"""
    (run_dir / "notes.md").write_text(text, encoding="utf-8")


def package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a cached-feature experiment.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_experiment(args.config, args.project_root)
    printable = {
        "run_id": result["run_id"],
        "run_dir": result["run_dir"],
        "submission_path": result["submission_path"],
        "mean_q_error": result["metrics"]["overall"]["mean_q_error"],
    }
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
