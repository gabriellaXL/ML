import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_experiment import run_experiment


def test_run_experiment_writes_required_artifacts(tmp_path):
    feature_dir = tmp_path / "features" / "v001_base"
    feature_dir.mkdir(parents=True)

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
        json.dumps(
            {
                "feature_version": "v001_base",
                "feature_columns": feature_columns,
            }
        ),
        encoding="utf-8",
    )

    config = {
        "run": {"name": "test_baseline", "output_dir": "outputs"},
        "features": {"version": "v001_base", "path": "features/v001_base"},
        "validation": {
            "type": "stratified",
            "n_splits": 2,
            "n_bins": 2,
            "random_state": 7,
        },
        "target": {"column": "Cardinality", "transform": "log1p"},
        "model": {"name": "ridge", "random_state": 7, "params": {"alpha": 1.0}},
    }
    config_path = tmp_path / "baseline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = run_experiment(config_path, project_root=tmp_path)
    run_dir = Path(result["run_dir"])

    for filename in [
        "config.yaml",
        "metrics.json",
        "oof.csv",
        "test_pred.csv",
        "submission.csv",
        "feature_columns.json",
        "folds.csv",
        "env.json",
        "notes.md",
    ]:
        assert (run_dir / filename).exists()

    submission = pd.read_csv(run_dir / "submission.csv")
    assert list(submission.columns) == ["Id", "Cardinality"]
    assert len(submission) == len(test)
    assert np.all(submission["Cardinality"].to_numpy() >= 1)
    assert (run_dir / "error_analysis.csv").exists()


def test_run_experiment_supports_query_template_group_validation(tmp_path):
    feature_dir = tmp_path / "features" / "v001_base"
    feature_dir.mkdir(parents=True)

    feature_columns = ["x1", "x2"]
    n = 24
    train = pd.DataFrame(
        {
            "Id": np.arange(1, n + 1),
            "x1": np.arange(n),
            "x2": np.arange(n) % 4,
            "Cardinality": np.arange(1, n + 1) * 5,
        }
    )
    test = pd.DataFrame({"Id": np.arange(1, 5), "x1": np.arange(4), "x2": np.arange(4)})
    train.to_parquet(feature_dir / "train.parquet", index=False)
    test.to_parquet(feature_dir / "test.parquet", index=False)
    (feature_dir / "feature_manifest.json").write_text(
        json.dumps({"feature_version": "v001_base", "feature_columns": feature_columns}),
        encoding="utf-8",
    )

    templates = [
        ("title t", "", "t.kind_id,=,1"),
        ("title t", "", "t.kind_id,=,2"),
        ("cast_info ci", "", "ci.role_id,=,1"),
        ("movie_keyword mk", "", "mk.keyword_id,<,100"),
    ]
    raw_rows = []
    for idx in range(n):
        tables, joins, predicates = templates[idx % len(templates)]
        raw_rows.append(
            {
                "Id": idx + 1,
                "Tables": tables,
                "Join Conditions": joins,
                "Predicates": predicates,
                "Cardinality": (idx + 1) * 5,
            }
        )
    pd.DataFrame(raw_rows).to_csv(tmp_path / "train.csv", index=False)

    config = {
        "run": {"name": "test_group", "output_dir": "outputs"},
        "features": {"version": "v001_base", "path": "features/v001_base"},
        "validation": {
            "type": "group",
            "group_by": "query_template",
            "n_splits": 2,
            "random_state": 7,
        },
        "target": {"column": "Cardinality", "transform": "log1p"},
        "model": {"name": "ridge", "random_state": 7, "params": {"alpha": 1.0}},
    }
    config_path = tmp_path / "group.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = run_experiment(config_path, project_root=tmp_path)
    run_dir = Path(result["run_dir"])
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    folds = pd.read_csv(run_dir / "folds.csv")

    assert metrics["validation"]["type"] == "group"
    assert metrics["validation"]["group_by"] == "query_template"
    assert metrics["validation"]["n_unique_groups"] == 3
    title_ids = [i + 1 for i in range(n) if i % len(templates) in {0, 1}]
    assert folds[folds["Id"].isin(title_ids)]["fold"].nunique() == 1
    for template_id in [2, 3]:
        ids = [i + 1 for i in range(n) if i % len(templates) == template_id]
        assert folds[folds["Id"].isin(ids)]["fold"].nunique() == 1
