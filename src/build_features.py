"""Build versioned feature matrices for the cardinality dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
import pandas as pd

from parsing import ParsedQuery, parse_query


DEFAULT_FEATURE_VERSION = "v001_base"
FEATURE_VERSIONS = ("v001_base", "v002_stats", "v003_error_features")
ID_COLUMN = "Id"
TARGET_COLUMN = "Cardinality"
OPERATORS = ("=", "<", ">")
SELECTIVITY_FLOOR = 1e-12
STATS_FEATURE_VERSIONS = {"v002_stats", "v003_error_features"}
DATA_DIR_NAME = "data"


def data_path(project_root: Path, filename: str) -> Path:
    data_file = project_root / DATA_DIR_NAME / filename
    if data_file.exists():
        return data_file
    return project_root / filename


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_feature_name(prefix: str, value: str) -> str:
    clean = re.sub(r"[^0-9A-Za-z]+", "_", value).strip("_").lower()
    return f"{prefix}{clean or 'empty'}"


def parse_frame(df: pd.DataFrame) -> list[ParsedQuery]:
    return [
        parse_query(row["Tables"], row["Join Conditions"], row["Predicates"])
        for _, row in df.iterrows()
    ]


def build_vocabularies(parsed_queries: list[ParsedQuery]) -> dict[str, list[str]]:
    tables: set[str] = set()
    alias_tables: set[str] = set()
    joins: set[str] = set()
    predicate_columns: set[str] = set()
    predicate_column_ops: set[str] = set()

    for query in parsed_queries:
        for table_ref in query.tables:
            tables.add(table_ref.table)
            alias_tables.add(f"{table_ref.alias}:{table_ref.table}")
        for join in query.joins:
            joins.add(join.signature)
        for predicate in query.predicates:
            predicate_columns.add(predicate.column.name)
            predicate_column_ops.add(
                f"{predicate.column.name}:{operator_name(predicate.operator)}"
            )

    return {
        "tables": sorted(tables),
        "alias_tables": sorted(alias_tables),
        "joins": sorted(joins),
        "predicate_columns": sorted(predicate_columns),
        "predicate_column_ops": sorted(predicate_column_ops),
    }


def load_column_stats(project_root: Path) -> dict[str, dict[str, float]]:
    stats_path = data_path(project_root, "column_min_max_vals.csv")
    stats_df = pd.read_csv(stats_path).rename(
        columns={
            "cardinality": "col_total_count",
            "num_unique_values": "ndv",
        }
    )
    required = {"name", "min", "max", "col_total_count", "ndv"}
    missing = required.difference(stats_df.columns)
    if missing:
        raise ValueError(f"column stats file is missing columns: {sorted(missing)}")

    stats: dict[str, dict[str, float]] = {}
    for _, row in stats_df.iterrows():
        col_min = float(row["min"])
        col_max = float(row["max"])
        col_total_count = max(float(row["col_total_count"]), 1.0)
        ndv = max(float(row["ndv"]), 1.0)
        stats[str(row["name"])] = {
            "min": col_min,
            "max": col_max,
            "col_total_count": col_total_count,
            "ndv": ndv,
            "ndv_ratio": ndv / col_total_count,
        }
    return stats


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0 or not np.isfinite(denominator):
        return default
    value = numerator / denominator
    if not np.isfinite(value):
        return default
    return float(value)


def alias_from_column_name(column_name: str) -> str:
    return column_name.split(".", 1)[0] if "." in column_name else ""


def predicate_stats(predicate, column_stats: dict[str, dict[str, float]]) -> dict[str, float]:
    value = predicate.numeric_value
    if value is None:
        value = 0.0
        is_numeric = 0.0
    else:
        value = float(value)
        is_numeric = 1.0

    stats = column_stats.get(predicate.column.name)
    if stats is None:
        return {
            "value": value,
            "is_numeric": is_numeric,
            "has_stats": 0.0,
            "min": 0.0,
            "max": 0.0,
            "col_total_count": 0.0,
            "ndv": 0.0,
            "ndv_ratio": 0.0,
            "normalized_value": 0.0,
            "eq_selectivity": 1.0,
            "range_selectivity": 1.0,
            "selectivity": 1.0,
            "below_min": 0.0,
            "above_max": 0.0,
            "outside_range": 0.0,
        }

    col_min = stats["min"]
    col_max = stats["max"]
    width = col_max - col_min
    raw_norm = safe_divide(value - col_min, width, default=0.0)
    normalized_value = float(np.clip(raw_norm, -1.0, 2.0))
    below_min = float(value < col_min)
    above_max = float(value > col_max)

    eq_selectivity = 1.0 / max(stats["ndv"], 1.0)
    if predicate.operator == "<":
        range_selectivity = float(np.clip(raw_norm, 0.0, 1.0))
        selectivity = range_selectivity
    elif predicate.operator == ">":
        range_selectivity = float(np.clip(1.0 - raw_norm, 0.0, 1.0))
        selectivity = range_selectivity
    else:
        range_selectivity = 1.0
        selectivity = eq_selectivity

    selectivity = float(np.clip(selectivity, SELECTIVITY_FLOOR, 1.0))
    range_selectivity = float(np.clip(range_selectivity, SELECTIVITY_FLOOR, 1.0))
    eq_selectivity = float(np.clip(eq_selectivity, SELECTIVITY_FLOOR, 1.0))

    return {
        "value": value,
        "is_numeric": is_numeric,
        "has_stats": 1.0,
        "min": col_min,
        "max": col_max,
        "col_total_count": stats["col_total_count"],
        "ndv": stats["ndv"],
        "ndv_ratio": stats["ndv_ratio"],
        "normalized_value": normalized_value,
        "eq_selectivity": eq_selectivity,
        "range_selectivity": range_selectivity,
        "selectivity": selectivity,
        "below_min": below_min,
        "above_max": above_max,
        "outside_range": float(below_min or above_max),
    }


def aggregate(values: list[float], prefix: str) -> dict[str, float]:
    if not values:
        return {
            f"{prefix}_sum": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_mean": 0.0,
        }
    arr = np.asarray(values, dtype=float)
    return {
        f"{prefix}_sum": float(np.sum(arr)),
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_max": float(np.max(arr)),
        f"{prefix}_mean": float(np.mean(arr)),
    }


def add_v002_stats_features(
    features: dict[str, int | float],
    query: ParsedQuery,
    vocabularies: dict[str, list[str]],
    column_stats: dict[str, dict[str, float]],
) -> None:
    stats_by_predicate = [
        predicate_stats(predicate, column_stats) for predicate in query.predicates
    ]

    features["stats_numeric_predicate_count"] = int(
        sum(item["is_numeric"] for item in stats_by_predicate)
    )
    features["stats_missing_column_stats_count"] = int(
        sum(1.0 - item["has_stats"] for item in stats_by_predicate)
    )
    features["stats_below_min_count"] = int(
        sum(item["below_min"] for item in stats_by_predicate)
    )
    features["stats_above_max_count"] = int(
        sum(item["above_max"] for item in stats_by_predicate)
    )
    features["stats_outside_range_count"] = int(
        sum(item["outside_range"] for item in stats_by_predicate)
    )

    for key in [
        "value",
        "normalized_value",
        "min",
        "max",
        "col_total_count",
        "ndv",
        "ndv_ratio",
        "eq_selectivity",
        "range_selectivity",
        "selectivity",
    ]:
        features.update(aggregate([item[key] for item in stats_by_predicate], f"stats_{key}"))

    selectivities = [item["selectivity"] for item in stats_by_predicate]
    if selectivities:
        log_selectivity = float(np.sum(np.log(np.clip(selectivities, SELECTIVITY_FLOOR, 1.0))))
        product_selectivity = float(np.exp(log_selectivity))
    else:
        log_selectivity = 0.0
        product_selectivity = 1.0
    features["stats_selectivity_product"] = product_selectivity
    features["stats_log_selectivity_product"] = log_selectivity
    features["stats_log1p_inverse_selectivity_product"] = float(
        np.log1p(1.0 / max(product_selectivity, SELECTIVITY_FLOOR))
    )

    stats_by_column: dict[str, list[dict[str, float]]] = {
        column: [] for column in vocabularies["predicate_columns"]
    }
    for predicate, stats in zip(query.predicates, stats_by_predicate):
        stats_by_column.setdefault(predicate.column.name, []).append(stats)

    for column in vocabularies["predicate_columns"]:
        items = stats_by_column[column]
        col_prefix = safe_feature_name("stats_pred_col_", column)
        features[f"{col_prefix}_value_mean"] = (
            float(np.mean([item["value"] for item in items])) if items else 0.0
        )
        features[f"{col_prefix}_normalized_mean"] = (
            float(np.mean([item["normalized_value"] for item in items])) if items else 0.0
        )
        features[f"{col_prefix}_selectivity_product"] = (
            float(np.prod([item["selectivity"] for item in items])) if items else 1.0
        )
        features[f"{col_prefix}_outside_range_count"] = int(
            sum(item["outside_range"] for item in items)
        )


def add_v003_error_features(
    features: dict[str, int | float],
    query: ParsedQuery,
    vocabularies: dict[str, list[str]],
    column_stats: dict[str, dict[str, float]],
) -> None:
    predicate_items = [
        (predicate, predicate_stats(predicate, column_stats))
        for predicate in query.predicates
    ]
    selectivities = [
        float(stats["selectivity"]) for _, stats in predicate_items
    ]
    clipped_selectivities = np.clip(
        np.asarray(selectivities, dtype=float), SELECTIVITY_FLOOR, 1.0
    )

    if len(clipped_selectivities):
        selectivity_product = float(np.prod(clipped_selectivities))
        sum_neg_log_selectivity = float(-np.sum(np.log(clipped_selectivities)))
        min_selectivity = float(np.min(clipped_selectivities))
        mean_selectivity = float(np.mean(clipped_selectivities))
        max_selectivity = float(np.max(clipped_selectivities))
    else:
        selectivity_product = 1.0
        sum_neg_log_selectivity = 0.0
        min_selectivity = 1.0
        mean_selectivity = 1.0
        max_selectivity = 1.0

    features["v003_selectivity_min"] = min_selectivity
    features["v003_selectivity_mean"] = mean_selectivity
    features["v003_selectivity_max"] = max_selectivity
    features["v003_selectivity_product"] = selectivity_product
    features["v003_sum_neg_log_selectivity"] = sum_neg_log_selectivity
    features["v003_log_naive_selectivity_product"] = float(np.log(selectivity_product))
    features["v003_very_selective_predicate_count"] = int(
        np.sum(clipped_selectivities <= 1e-3)
    )

    table_refs = {table_ref.alias: table_ref.table for table_ref in query.tables}
    table_counts = Counter(table_ref.table for table_ref in query.tables)
    predicate_counts_by_alias = Counter(
        predicate.column.alias for predicate in query.predicates
    )
    equality_count = sum(1 for predicate in query.predicates if predicate.operator == "=")
    range_count = sum(1 for predicate in query.predicates if predicate.operator in {"<", ">"})
    features["v003_equality_count"] = int(equality_count)
    features["v003_range_count"] = int(range_count)
    features["v003_predicates_per_table"] = safe_divide(
        query.predicate_count, max(query.table_count, 1)
    )
    features["v003_max_predicates_on_same_table"] = int(
        max(predicate_counts_by_alias.values()) if predicate_counts_by_alias else 0
    )
    features["v003_multi_predicate_same_table_count"] = int(
        sum(1 for count in predicate_counts_by_alias.values() if count > 1)
    )
    features["v003_has_multi_predicate_same_table"] = int(
        features["v003_multi_predicate_same_table_count"] > 0
    )

    alias_selectivities: dict[str, list[float]] = {alias: [] for alias in table_refs}
    alias_col_total_counts: dict[str, list[float]] = {alias: [] for alias in table_refs}
    for predicate, stats in predicate_items:
        alias = predicate.column.alias
        alias_selectivities.setdefault(alias, []).append(float(stats["selectivity"]))
        if stats["col_total_count"] > 0:
            alias_col_total_counts.setdefault(alias, []).append(float(stats["col_total_count"]))

    alias_min_values: list[float] = []
    alias_product_values: list[float] = []
    for alias_table in vocabularies["alias_tables"]:
        alias, _ = alias_table.split(":", 1)
        values = np.clip(
            np.asarray(alias_selectivities.get(alias, []), dtype=float),
            SELECTIVITY_FLOOR,
            1.0,
        )
        if len(values):
            alias_product = float(np.prod(values))
            alias_min = float(np.min(values))
        else:
            alias_product = 1.0
            alias_min = 1.0
        alias_product_values.append(alias_product)
        alias_min_values.append(alias_min)
        prefix = safe_feature_name("v003_alias_", alias_table)
        features[f"{prefix}_selectivity_product"] = alias_product
        features[f"{prefix}_min_selectivity"] = alias_min
        features[f"{prefix}_predicate_count"] = int(len(values))
    features["v003_min_selectivity_by_table"] = (
        float(min(alias_min_values)) if alias_min_values else 1.0
    )
    features["v003_min_selectivity_product_by_table"] = (
        float(min(alias_product_values)) if alias_product_values else 1.0
    )

    py_predicates = [
        (predicate, stats)
        for predicate, stats in predicate_items
        if predicate.column.name == "t.production_year"
    ]
    has_production_year = bool(py_predicates)
    py_values = [stats["value"] for _, stats in py_predicates]
    py_norms = [stats["normalized_value"] for _, stats in py_predicates]
    production_year_value = float(np.mean(py_values)) if py_values else 0.0
    production_year_norm = float(np.mean(py_norms)) if py_norms else 0.0
    features["has_t_production_year_predicate"] = int(has_production_year)
    features["production_year_value"] = production_year_value
    features["production_year_normalized_value"] = production_year_norm
    features["production_year_predicate_count"] = int(len(py_predicates))
    features["is_very_early_year"] = int(has_production_year and production_year_value < 1930)
    features["is_early_year"] = int(has_production_year and production_year_value < 1960)
    features["is_recent_year"] = int(has_production_year and production_year_value >= 2000)
    features["is_very_recent_year"] = int(has_production_year and production_year_value >= 2010)
    features["production_year_bucket_pre_1930"] = int(
        has_production_year and production_year_value < 1930
    )
    features["production_year_bucket_1930_1959"] = int(
        has_production_year and 1930 <= production_year_value < 1960
    )
    features["production_year_bucket_1960_1979"] = int(
        has_production_year and 1960 <= production_year_value < 1980
    )
    features["production_year_bucket_1980_1999"] = int(
        has_production_year and 1980 <= production_year_value < 2000
    )
    features["production_year_bucket_2000_plus"] = int(
        has_production_year and production_year_value >= 2000
    )
    features["production_year_eq_flag"] = int(
        any(predicate.operator == "=" for predicate, _ in py_predicates)
    )
    features["production_year_lt_flag"] = int(
        any(predicate.operator == "<" for predicate, _ in py_predicates)
    )
    features["production_year_gt_flag"] = int(
        any(predicate.operator == ">" for predicate, _ in py_predicates)
    )

    predicate_columns = {predicate.column.name for predicate in query.predicates}
    has_movie_companies = table_counts["movie_companies"] > 0
    has_company_id_predicate = "mc.company_id" in predicate_columns
    has_company_type_predicate = "mc.company_type_id" in predicate_columns
    has_kind_id = "t.kind_id" in predicate_columns
    features["has_movie_companies"] = int(has_movie_companies)
    features["has_company_id_predicate"] = int(has_company_id_predicate)
    features["has_company_type_predicate"] = int(has_company_type_predicate)
    features["has_movie_companies_and_production_year"] = int(
        has_movie_companies and has_production_year
    )
    features["has_kind_id_and_production_year"] = int(has_kind_id and has_production_year)
    features["has_three_tables_and_production_year"] = int(
        query.table_count >= 3 and has_production_year
    )
    features["has_movie_companies_and_company_predicate"] = int(
        has_movie_companies and (has_company_id_predicate or has_company_type_predicate)
    )
    features["has_movie_companies_company_and_production_year"] = int(
        has_movie_companies
        and has_production_year
        and (has_company_id_predicate or has_company_type_predicate)
    )

    alias_base_counts = []
    for alias in table_refs:
        counts = alias_col_total_counts.get(alias, [])
        if counts:
            alias_base_counts.append(float(max(counts)))
    if not alias_base_counts:
        alias_base_counts = [
            stats["col_total_count"] for _, stats in predicate_items if stats["col_total_count"] > 0
        ]
    single_table_cardinality = max(alias_base_counts) if alias_base_counts else 1.0
    col_total_count_product = float(
        np.exp(np.sum(np.log(np.clip(alias_base_counts, 1.0, None))))
    ) if alias_base_counts else 1.0
    features["log_naive_single_table_cardinality"] = float(
        np.log1p(single_table_cardinality)
    )
    features["log_col_total_count_product"] = float(np.log1p(col_total_count_product))
    features["log_naive_cardinality_after_selectivity"] = float(
        np.log1p(single_table_cardinality * selectivity_product)
    )


def row_features(
    query: ParsedQuery,
    vocabularies: dict[str, list[str]],
    template_counts: Counter[str],
    feature_version: str = "v001_base",
    column_stats: dict[str, dict[str, float]] | None = None,
) -> dict[str, int | float]:
    features: dict[str, int | float] = {
        "table_count": query.table_count,
        "join_count": query.join_count,
        "predicate_count": query.predicate_count,
        "is_single_table": int(query.table_count == 1),
        "is_multi_table": int(query.table_count > 1),
    }

    operator_counts = Counter(predicate.operator for predicate in query.predicates)
    for operator in OPERATORS:
        features[f"op_count_{operator_name(operator)}"] = operator_counts[operator]

    table_counts = Counter(table_ref.table for table_ref in query.tables)
    for table in vocabularies["tables"]:
        count = table_counts[table]
        features[safe_feature_name("table_count_", table)] = count
        features[safe_feature_name("table_present_", table)] = int(count > 0)

    alias_table_counts = Counter(
        f"{table_ref.alias}:{table_ref.table}" for table_ref in query.tables
    )
    for alias_table in vocabularies["alias_tables"]:
        count = alias_table_counts[alias_table]
        features[safe_feature_name("alias_table_count_", alias_table)] = count
        features[safe_feature_name("alias_table_present_", alias_table)] = int(count > 0)

    join_counts = Counter(join.signature for join in query.joins)
    for join_signature in vocabularies["joins"]:
        count = join_counts[join_signature]
        features[safe_feature_name("join_count_", join_signature)] = count
        features[safe_feature_name("join_present_", join_signature)] = int(count > 0)

    predicate_column_counts = Counter(
        predicate.column.name for predicate in query.predicates
    )
    for column in vocabularies["predicate_columns"]:
        count = predicate_column_counts[column]
        features[safe_feature_name("pred_col_count_", column)] = count
        features[safe_feature_name("pred_col_present_", column)] = int(count > 0)

    predicate_column_op_counts = Counter(
        f"{predicate.column.name}:{operator_name(predicate.operator)}"
        for predicate in query.predicates
    )
    for column_op in vocabularies["predicate_column_ops"]:
        count = predicate_column_op_counts[column_op]
        features[safe_feature_name("pred_col_op_count_", column_op)] = count
        features[safe_feature_name("pred_col_op_present_", column_op)] = int(count > 0)

    template_freq = template_counts[query.template]
    features["template_frequency"] = template_freq
    features["template_log1p_frequency"] = float(np.log1p(template_freq))
    if feature_version in STATS_FEATURE_VERSIONS:
        if column_stats is None:
            raise ValueError(f"{feature_version} requires column_stats")
        add_v002_stats_features(features, query, vocabularies, column_stats)
    if feature_version == "v003_error_features":
        if column_stats is None:
            raise ValueError("v003_error_features requires column_stats")
        add_v003_error_features(features, query, vocabularies, column_stats)
    return features


def operator_name(operator: str) -> str:
    return {"=": "eq", "<": "lt", ">": "gt"}[operator]


def build_feature_frame(
    raw_df: pd.DataFrame,
    parsed_queries: list[ParsedQuery],
    vocabularies: dict[str, list[str]],
    template_counts: Counter[str],
    include_target: bool,
    feature_version: str = "v001_base",
    column_stats: dict[str, dict[str, float]] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    rows = [
        row_features(
            query,
            vocabularies,
            template_counts,
            feature_version=feature_version,
            column_stats=column_stats,
        )
        for query in parsed_queries
    ]
    feature_df = pd.DataFrame(rows)
    feature_columns = feature_df.columns.tolist()

    feature_df = feature_df.replace([np.inf, -np.inf], np.nan).fillna(0)
    for column in feature_columns:
        feature_df[column] = pd.to_numeric(feature_df[column], errors="raise")

    output_df = pd.concat(
        [raw_df[[ID_COLUMN]].reset_index(drop=True), feature_df.reset_index(drop=True)],
        axis=1,
    )
    if include_target:
        output_df[TARGET_COLUMN] = raw_df[TARGET_COLUMN].astype(np.int64).to_numpy()
    return output_df, feature_columns


def target_summary(train_df: pd.DataFrame) -> dict[str, int | float]:
    target = train_df[TARGET_COLUMN].astype(float)
    return {
        "count": int(target.count()),
        "min": int(target.min()),
        "max": int(target.max()),
        "mean": float(target.mean()),
        "median": float(target.median()),
    }


def validate_feature_outputs(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    train_model_cols = train_features.drop(columns=[ID_COLUMN, TARGET_COLUMN]).columns
    test_model_cols = test_features.drop(columns=[ID_COLUMN]).columns
    if list(train_model_cols) != list(test_model_cols):
        raise ValueError("train/test feature columns are not aligned")
    if list(train_model_cols) != feature_columns:
        raise ValueError("feature_columns does not match output columns")

    for name, df in [("train", train_features), ("test", test_features)]:
        values = df[feature_columns].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} features contain NaN or inf")


def write_manifest(
    feature_version: str,
    output_dir: Path,
    project_root: Path,
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    feature_columns: list[str],
) -> dict:
    input_hashes = {
        "data/train.csv": file_sha256(data_path(project_root, "train.csv")),
        "data/test.csv": file_sha256(data_path(project_root, "test.csv")),
    }
    if feature_version in STATS_FEATURE_VERSIONS:
        input_hashes["data/column_min_max_vals.csv"] = file_sha256(
            data_path(project_root, "column_min_max_vals.csv")
        )

    manifest = {
        "feature_version": feature_version,
        "input_file_hashes": input_hashes,
        "raw_data_shape": {
            "train": list(train_raw.shape),
            "test": list(test_raw.shape),
        },
        "data_shape": {
            "train": list(train_features.shape),
            "test": list(test_features.shape),
        },
        "feature_columns": feature_columns,
        "id_column": ID_COLUMN,
        "target_column": TARGET_COLUMN,
        "target_summary": target_summary(train_raw),
        "missing_value_policy": "Feature generation uses structural counts/statistical estimates; any non-finite generated value is replaced with 0 before validation.",
        "uses_target_labels": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = output_dir / "feature_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def build_feature_version(
    project_root: Path,
    feature_version: str,
    output_dir: Path | None = None,
) -> dict:
    if feature_version not in FEATURE_VERSIONS:
        raise ValueError(f"Unsupported feature version: {feature_version}")
    project_root = project_root.resolve()
    if output_dir is None:
        output_dir = project_root / "features" / feature_version
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(data_path(project_root, "train.csv"))
    test_raw = pd.read_csv(data_path(project_root, "test.csv"))

    train_parsed = parse_frame(train_raw)
    test_parsed = parse_frame(test_raw)
    combined_parsed = train_parsed + test_parsed

    vocabularies = build_vocabularies(combined_parsed)
    template_counts = Counter(query.template for query in combined_parsed)
    column_stats = load_column_stats(project_root) if feature_version in STATS_FEATURE_VERSIONS else None

    train_features, train_feature_columns = build_feature_frame(
        train_raw,
        train_parsed,
        vocabularies,
        template_counts,
        include_target=True,
        feature_version=feature_version,
        column_stats=column_stats,
    )
    test_features, test_feature_columns = build_feature_frame(
        test_raw,
        test_parsed,
        vocabularies,
        template_counts,
        include_target=False,
        feature_version=feature_version,
        column_stats=column_stats,
    )
    if train_feature_columns != test_feature_columns:
        raise ValueError("train/test feature column construction diverged")

    validate_feature_outputs(train_features, test_features, train_feature_columns)

    train_path = output_dir / "train.parquet"
    test_path = output_dir / "test.parquet"
    train_features.to_parquet(train_path, index=False)
    test_features.to_parquet(test_path, index=False)

    manifest = write_manifest(
        feature_version=feature_version,
        output_dir=output_dir,
        project_root=project_root,
        train_raw=train_raw,
        test_raw=test_raw,
        train_features=train_features,
        test_features=test_features,
        feature_columns=train_feature_columns,
    )
    return {
        "output_dir": str(output_dir),
        "train_path": str(train_path),
        "test_path": str(test_path),
        "manifest_path": str(output_dir / "feature_manifest.json"),
        "feature_count": len(train_feature_columns),
        "manifest": manifest,
    }


def build_v001_base(project_root: Path, output_dir: Path | None = None) -> dict:
    return build_feature_version(project_root, "v001_base", output_dir)


def build_v002_stats(project_root: Path, output_dir: Path | None = None) -> dict:
    return build_feature_version(project_root, "v002_stats", output_dir)


def build_v003_error_features(project_root: Path, output_dir: Path | None = None) -> dict:
    return build_feature_version(project_root, "v003_error_features", output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cached feature matrices.")
    parser.add_argument(
        "--version",
        default=DEFAULT_FEATURE_VERSION,
        choices=FEATURE_VERSIONS,
        help="Feature version to build.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root containing data/train.csv and data/test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to features/v001_base.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_feature_version(args.project_root, args.version, args.output_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "manifest"}, indent=2))


if __name__ == "__main__":
    main()
