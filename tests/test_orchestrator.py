import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orchestrator import run_queue


def write_tiny_project(tmp_path):
    feature_dir = tmp_path / "features" / "vtest"
    config_dir = tmp_path / "configs"
    feature_dir.mkdir(parents=True)
    config_dir.mkdir()

    feature_columns = ["x1", "x2"]
    train = pd.DataFrame(
        {
            "Id": np.arange(1, 21),
            "x1": np.arange(20),
            "x2": np.arange(20) % 3,
            "Cardinality": np.arange(1, 21) * 10,
        }
    )
    test = pd.DataFrame(
        {
            "Id": np.arange(1, 6),
            "x1": np.arange(5),
            "x2": np.arange(5) % 3,
        }
    )
    train.to_parquet(feature_dir / "train.parquet", index=False)
    test.to_parquet(feature_dir / "test.parquet", index=False)
    (feature_dir / "feature_manifest.json").write_text(
        json.dumps({"feature_version": "vtest", "feature_columns": feature_columns}),
        encoding="utf-8",
    )

    config = {
        "run": {"name": "queue_test", "output_dir": "outputs"},
        "features": {"version": "vtest", "path": "features/vtest"},
        "validation": {
            "type": "stratified",
            "n_splits": 2,
            "n_bins": 2,
            "random_state": 7,
        },
        "target": {"column": "Cardinality", "transform": "log1p"},
        "model": {"name": "ridge", "random_state": 7, "params": {"alpha": 1.0}},
    }
    config_path = config_dir / "queue_test.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_orchestrator_runs_pending_experiment_and_stops_at_human_gate(tmp_path):
    config_path = write_tiny_project(tmp_path)
    queue_path = tmp_path / "experiment_queue.yaml"
    queue = {
        "version": 1,
        "tasks": [
            {
                "id": "tiny_ridge",
                "kind": "experiment",
                "status": "pending",
                "config": str(config_path.relative_to(tmp_path)),
            },
            {
                "id": "review",
                "kind": "human_gate",
                "status": "pending",
                "message": "Manual review.",
            },
        ],
    }
    queue_path.write_text(yaml.safe_dump(queue), encoding="utf-8")

    summary = run_queue(queue_path, project_root=tmp_path)
    updated = yaml.safe_load(queue_path.read_text(encoding="utf-8"))

    assert summary["completed_tasks"] == 1
    assert updated["tasks"][0]["status"] == "done"
    assert "run_dir" in updated["tasks"][0]
    assert (tmp_path / updated["tasks"][0]["submission_path"]).exists()
    assert updated["tasks"][1]["status"] == "blocked"


def test_orchestrator_dry_run_does_not_execute_task(tmp_path):
    config_path = write_tiny_project(tmp_path)
    queue_path = tmp_path / "experiment_queue.yaml"
    queue = {
        "version": 1,
        "tasks": [
            {
                "id": "tiny_ridge",
                "kind": "experiment",
                "status": "pending",
                "config": str(config_path.relative_to(tmp_path)),
            }
        ],
    }
    queue_path.write_text(yaml.safe_dump(queue), encoding="utf-8")

    summary = run_queue(queue_path, project_root=tmp_path, dry_run=True)
    updated = yaml.safe_load(queue_path.read_text(encoding="utf-8"))

    assert summary["completed_tasks"] == 0
    assert updated["tasks"][0]["status"] == "pending"
    assert "run_dir" not in updated["tasks"][0]
    assert "last_dry_run_at" not in updated["tasks"][0]
