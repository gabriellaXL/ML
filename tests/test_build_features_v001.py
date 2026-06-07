import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_features import (
    ID_COLUMN,
    TARGET_COLUMN,
    build_v001_base,
    build_v002_stats,
    build_v003_error_features,
)


def test_build_v001_base_outputs_align_and_manifest_exists(tmp_path):
    output_dir = tmp_path / "features" / "v001_base"
    result = build_v001_base(ROOT, output_dir=output_dir)

    train_path = Path(result["train_path"])
    test_path = Path(result["test_path"])
    manifest_path = Path(result["manifest_path"])

    assert train_path.exists()
    assert test_path.exists()
    assert manifest_path.exists()

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert len(train) == 50000
    assert len(test) == 5000
    assert manifest["feature_version"] == "v001_base"
    assert manifest["feature_columns"]

    feature_columns = manifest["feature_columns"]
    assert ID_COLUMN in train.columns
    assert ID_COLUMN in test.columns
    assert TARGET_COLUMN in train.columns
    assert TARGET_COLUMN not in test.columns
    assert TARGET_COLUMN not in feature_columns

    assert list(train.drop(columns=[ID_COLUMN, TARGET_COLUMN]).columns) == feature_columns
    assert list(test.drop(columns=[ID_COLUMN]).columns) == feature_columns

    assert np.isfinite(train[feature_columns].to_numpy(dtype=float)).all()
    assert np.isfinite(test[feature_columns].to_numpy(dtype=float)).all()
    assert all(np.issubdtype(dtype, np.number) for dtype in train[feature_columns].dtypes)
    assert all(np.issubdtype(dtype, np.number) for dtype in test[feature_columns].dtypes)

    assert manifest["uses_target_labels"] is False
    assert manifest["target_summary"]["count"] == 50000
    assert manifest["data_shape"]["train"] == list(train.shape)
    assert manifest["data_shape"]["test"] == list(test.shape)


def test_build_v002_stats_outputs_align_and_adds_features(tmp_path):
    v001_dir = tmp_path / "features" / "v001_base"
    v002_dir = tmp_path / "features" / "v002_stats"
    v001 = build_v001_base(ROOT, output_dir=v001_dir)
    v002 = build_v002_stats(ROOT, output_dir=v002_dir)

    train_path = Path(v002["train_path"])
    test_path = Path(v002["test_path"])
    manifest_path = Path(v002["manifest_path"])

    assert train_path.exists()
    assert test_path.exists()
    assert manifest_path.exists()

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_columns = manifest["feature_columns"]

    assert len(train) == 50000
    assert len(test) == 5000
    assert manifest["feature_version"] == "v002_stats"
    assert manifest["target_summary"]["count"] == 50000
    assert len(feature_columns) > v001["feature_count"]
    assert TARGET_COLUMN not in feature_columns
    assert "data/column_min_max_vals.csv" in manifest["input_file_hashes"]

    assert list(train.drop(columns=[ID_COLUMN, TARGET_COLUMN]).columns) == feature_columns
    assert list(test.drop(columns=[ID_COLUMN]).columns) == feature_columns
    assert np.isfinite(train[feature_columns].to_numpy(dtype=float)).all()
    assert np.isfinite(test[feature_columns].to_numpy(dtype=float)).all()


def test_build_v003_error_features_outputs_align_and_adds_features(tmp_path):
    v002_dir = tmp_path / "features" / "v002_stats"
    v003_dir = tmp_path / "features" / "v003_error_features"
    v002 = build_v002_stats(ROOT, output_dir=v002_dir)
    v003 = build_v003_error_features(ROOT, output_dir=v003_dir)

    train_path = Path(v003["train_path"])
    test_path = Path(v003["test_path"])
    manifest_path = Path(v003["manifest_path"])

    assert train_path.exists()
    assert test_path.exists()
    assert manifest_path.exists()

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_columns = manifest["feature_columns"]

    assert len(train) == 50000
    assert len(test) == 5000
    assert manifest["feature_version"] == "v003_error_features"
    assert manifest["target_summary"]["count"] == 50000
    assert len(feature_columns) > v002["feature_count"]
    assert TARGET_COLUMN not in feature_columns
    assert "data/column_min_max_vals.csv" in manifest["input_file_hashes"]
    assert "has_t_production_year_predicate" in feature_columns
    assert "v003_sum_neg_log_selectivity" in feature_columns
    assert "has_movie_companies_and_production_year" in feature_columns

    assert list(train.drop(columns=[ID_COLUMN, TARGET_COLUMN]).columns) == feature_columns
    assert list(test.drop(columns=[ID_COLUMN]).columns) == feature_columns
    assert np.isfinite(train[feature_columns].to_numpy(dtype=float)).all()
    assert np.isfinite(test[feature_columns].to_numpy(dtype=float)).all()
