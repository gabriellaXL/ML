"""Reproducible fold builders for local validation."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedKFold


def make_log_stratification_bins(
    y,
    n_bins: int = 10,
    n_splits: int = 5,
) -> np.ndarray:
    """Create bins over `log1p(y)` suitable for `StratifiedKFold`."""

    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if len(y_arr) < n_splits:
        raise ValueError("number of samples must be at least n_splits")
    if np.any(~np.isfinite(y_arr)) or np.any(y_arr <= 0):
        raise ValueError("y must contain finite positive values")

    max_bins = min(int(n_bins), len(y_arr))
    if max_bins < 2:
        return np.zeros(len(y_arr), dtype=int)

    y_log = np.log1p(y_arr)
    for bins in range(max_bins, 1, -1):
        quantiles = np.linspace(0, 1, bins + 1)
        edges = np.unique(np.quantile(y_log, quantiles))
        if len(edges) <= 2:
            continue
        labels = np.digitize(y_log, edges[1:-1], right=True)
        counts = Counter(labels.tolist())
        if min(counts.values()) >= n_splits:
            return labels.astype(int)

    return np.zeros(len(y_arr), dtype=int)


def make_stratified_folds(
    y,
    n_splits: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
) -> np.ndarray:
    """Return reproducible validation fold ids stratified by log target bins."""

    bins = make_log_stratification_bins(y, n_bins=n_bins, n_splits=n_splits)
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    fold_ids = np.full(len(bins), -1, dtype=int)
    for fold_id, (_, valid_idx) in enumerate(splitter.split(np.zeros(len(bins)), bins)):
        fold_ids[valid_idx] = fold_id
    if np.any(fold_ids < 0):
        raise RuntimeError("some samples were not assigned to a fold")
    return fold_ids


def make_group_folds(
    groups,
    n_splits: int = 5,
    random_state: int = 42,
    shuffle_groups: bool = True,
) -> np.ndarray:
    """Return reproducible group folds without splitting a group across folds."""

    groups_arr = np.asarray(groups)
    if groups_arr.ndim != 1:
        raise ValueError("groups must be one-dimensional")
    if len(groups_arr) < n_splits:
        raise ValueError("number of samples must be at least n_splits")

    unique_groups, inverse, counts = np.unique(
        groups_arr,
        return_inverse=True,
        return_counts=True,
    )
    if len(unique_groups) < n_splits:
        raise ValueError("number of unique groups must be at least n_splits")

    order = np.arange(len(unique_groups))
    if shuffle_groups:
        rng = np.random.default_rng(random_state)
        rng.shuffle(order)

    # Assign large groups first, using the shuffled order as a deterministic tie
    # breaker. This keeps folds reasonably balanced while preserving groups.
    group_rank = {group_idx: rank for rank, group_idx in enumerate(order.tolist())}
    ordered_groups = sorted(
        range(len(unique_groups)),
        key=lambda group_idx: (-counts[group_idx], group_rank[group_idx]),
    )

    fold_sizes = np.zeros(n_splits, dtype=int)
    group_to_fold: dict[int, int] = {}
    for group_idx in ordered_groups:
        fold_id = int(np.argmin(fold_sizes))
        group_to_fold[group_idx] = fold_id
        fold_sizes[fold_id] += counts[group_idx]

    fold_ids = np.array([group_to_fold[group_idx] for group_idx in inverse], dtype=int)
    if np.any(fold_ids < 0):
        raise RuntimeError("some samples were not assigned to a fold")
    return fold_ids


def fold_indices(fold_ids: np.ndarray, fold_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(train_idx, valid_idx)` arrays for one fold id."""

    folds = np.asarray(fold_ids)
    valid_idx = np.flatnonzero(folds == fold_id)
    train_idx = np.flatnonzero(folds != fold_id)
    return train_idx, valid_idx
