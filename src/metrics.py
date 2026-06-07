"""Metric and prediction-cleanup helpers for cardinality estimation."""

from __future__ import annotations

import numpy as np


def clean_log_predictions(
    pred_log,
    max_train_cardinality: int | float,
) -> np.ndarray:
    """Convert log-space predictions into finite positive integer counts."""

    if max_train_cardinality <= 0:
        raise ValueError("max_train_cardinality must be positive")

    pred_log_arr = np.asarray(pred_log, dtype=float)
    pred_log_arr = np.nan_to_num(
        pred_log_arr,
        nan=0.0,
        neginf=0.0,
        posinf=np.log1p(max_train_cardinality),
    )
    pred = np.expm1(pred_log_arr)
    pred = np.clip(pred, 1, None)
    return np.rint(pred).astype(np.int64)


def q_error(y_true, y_pred) -> np.ndarray:
    """Return official Q-error: max(pred / true, true / pred).

    Predictions are clipped to `>= 1` before evaluation. No `+1` smoothing is
    applied inside the metric.
    """

    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true {true.shape}, y_pred {pred.shape}")
    if np.any(~np.isfinite(true)) or np.any(true <= 0):
        raise ValueError("y_true must contain finite positive values")

    pred = np.nan_to_num(pred, nan=1.0, neginf=1.0, posinf=np.finfo(float).max)
    pred = np.clip(pred, 1, None)
    return np.maximum(pred / true, true / pred)


def mean_q_error(y_true, y_pred) -> float:
    """Return mean official Q-error as a Python float."""

    return float(np.mean(q_error(y_true, y_pred)))
