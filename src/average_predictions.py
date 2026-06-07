"""Average cached experiment predictions in log space."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from metrics import clean_log_predictions, q_error


ID_COLUMN = "Id"
TARGET_COLUMN = "Cardinality"


def summarize_q_errors(q_values: np.ndarray) -> dict[str, float]:
    return {
        "mean_q_error": float(np.mean(q_values)),
        "median_q_error": float(np.median(q_values)),
        "p90_q_error": float(np.quantile(q_values, 0.90)),
        "p95_q_error": float(np.quantile(q_values, 0.95)),
        "p99_q_error": float(np.quantile(q_values, 0.99)),
        "max_q_error": float(np.max(q_values)),
    }


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_same(values: list[Any], label: str) -> Any:
    first = values[0]
    if any(value != first for value in values[1:]):
        raise ValueError(f"Member runs do not share the same {label}: {values}")
    return first


def run_id_from_dir(run_dir: Path) -> str:
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return str(load_json(metrics_path).get("run_id", run_dir.name))
    return run_dir.name


def average_runs(run_dirs: list[Path], output_dir: Path, sample_submission_path: Path) -> dict[str, Any]:
    if len(run_dirs) < 2:
        raise ValueError("At least two run directories are required")

    run_dirs = [run_dir.resolve() for run_dir in run_dirs]
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_list = [load_json(run_dir / "metrics.json") for run_dir in run_dirs]
    feature_version = require_same(
        [metrics.get("feature_version") for metrics in metrics_list],
        "feature_version",
    )
    validation = require_same(
        [metrics.get("validation") for metrics in metrics_list],
        "validation summary",
    )

    oof_frames = [pd.read_csv(run_dir / "oof.csv") for run_dir in run_dirs]
    test_frames = [pd.read_csv(run_dir / "test_pred.csv") for run_dir in run_dirs]

    base_oof = oof_frames[0]
    base_test = test_frames[0]
    for frame in oof_frames[1:]:
        if not base_oof[ID_COLUMN].equals(frame[ID_COLUMN]):
            raise ValueError("OOF Id order mismatch")
        if not base_oof["fold"].equals(frame["fold"]):
            raise ValueError("OOF fold assignment mismatch")
        if not base_oof["true_cardinality"].equals(frame["true_cardinality"]):
            raise ValueError("OOF target mismatch")
    for frame in test_frames[1:]:
        if not base_test[ID_COLUMN].equals(frame[ID_COLUMN]):
            raise ValueError("Test Id order mismatch")

    member_run_ids = [run_id_from_dir(run_dir) for run_dir in run_dirs]
    oof_log_stack = np.vstack([frame["pred_log"].to_numpy(dtype=float) for frame in oof_frames])
    test_log_stack = np.vstack([frame["pred_log"].to_numpy(dtype=float) for frame in test_frames])
    avg_oof_log = np.mean(oof_log_stack, axis=0)
    avg_test_log = np.mean(test_log_stack, axis=0)

    y_true = base_oof["true_cardinality"].to_numpy(dtype=float)
    max_train_cardinality = float(np.max(y_true))
    avg_oof_pred = clean_log_predictions(avg_oof_log, max_train_cardinality)
    avg_test_pred = clean_log_predictions(avg_test_log, max_train_cardinality)
    avg_oof_q = q_error(y_true, avg_oof_pred)

    run_id = output_dir.name
    metrics = {
        "run_id": run_id,
        "method": "log_space_average",
        "member_run_ids": member_run_ids,
        "member_run_dirs": [str(run_dir) for run_dir in run_dirs],
        "feature_version": feature_version,
        "model": "lightgbm_multiseed_log_average",
        "target_transform": "log1p",
        "n_members": len(run_dirs),
        "validation": validation,
        "overall": summarize_q_errors(avg_oof_q),
    }

    oof_df = pd.DataFrame(
        {
            ID_COLUMN: base_oof[ID_COLUMN],
            "fold": base_oof["fold"],
            "true_cardinality": base_oof["true_cardinality"],
            "pred_log": avg_oof_log,
            "pred_cardinality": avg_oof_pred,
            "q_error": avg_oof_q,
        }
    )
    test_pred_df = pd.DataFrame(
        {
            ID_COLUMN: base_test[ID_COLUMN],
            "pred_log": avg_test_log,
            TARGET_COLUMN: avg_test_pred,
        }
    )
    submission_df = test_pred_df[[ID_COLUMN, TARGET_COLUMN]].copy()

    sample_submission = pd.read_csv(sample_submission_path)
    if not submission_df[ID_COLUMN].equals(sample_submission[ID_COLUMN]):
        raise ValueError("Submission Id order does not match sample_submission.csv")

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "members.json").write_text(
        json.dumps(member_run_ids, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    oof_df.to_csv(output_dir / "oof.csv", index=False)
    test_pred_df.to_csv(output_dir / "test_pred.csv", index=False)
    submission_df.to_csv(output_dir / "submission.csv", index=False)
    (output_dir / "notes.md").write_text(
        "\n".join(
            [
                "# Multi-Seed Log-Space Average",
                "",
                f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
                f"Feature version: {feature_version}",
                "Method: simple arithmetic average of member `pred_log` values.",
                "No different feature versions, target encoding, Optuna, XGBoost, or Kaggle submission.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Average experiment predictions in log space.")
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, default=Path("data/sample_submission.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = average_runs(args.run_dirs, args.output_dir, args.sample_submission)
    print(json.dumps({"run_id": metrics["run_id"], "overall": metrics["overall"]}, indent=2))


if __name__ == "__main__":
    main()
