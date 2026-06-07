import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import clean_log_predictions, mean_q_error, q_error
from parsing import parse_query
from validation import make_group_folds, make_stratified_folds


def test_parser_handles_one_table_empty_join_and_empty_predicates():
    query = parse_query("cast_info ci", "", "")

    assert query.table_count == 1
    assert query.join_count == 0
    assert query.predicate_count == 0
    assert query.alias_to_table == {"ci": "cast_info"}


def test_parser_handles_three_table_join_and_predicates():
    query = parse_query(
        "title t,movie_companies mc,cast_info ci",
        "t.id=mc.movie_id,t.id=ci.movie_id",
        "mc.company_id,=,10269,ci.role_id,=,1",
    )

    assert query.table_count == 3
    assert query.join_count == 2
    assert query.predicate_count == 2
    assert query.joins[0].left.name == "t.id"
    assert query.joins[0].right.name == "mc.movie_id"
    assert query.predicates[0].column.name == "mc.company_id"
    assert query.predicates[0].operator == "="
    assert query.predicates[0].numeric_value == 10269.0
    assert "10269" not in query.template


def test_q_error_uses_official_formula_without_plus_one():
    true = np.array([10, 100])
    pred = np.array([100, 10])

    np.testing.assert_allclose(q_error(true, pred), np.array([10.0, 10.0]))
    assert mean_q_error(true, pred) == 10.0


def test_prediction_cleanup_returns_finite_positive_integers():
    cleaned = clean_log_predictions(
        np.array([np.log1p(10), np.nan, -np.inf, np.inf, np.log1p(0.2)]),
        max_train_cardinality=1000,
    )

    assert np.issubdtype(cleaned.dtype, np.integer)
    assert np.all(np.isfinite(cleaned))
    assert np.all(cleaned >= 1)
    np.testing.assert_array_equal(cleaned[:4], np.array([10, 1, 1, 1000]))


def test_stratified_folds_are_reproducible():
    y = np.arange(1, 101)

    folds_a = make_stratified_folds(y, n_splits=5, n_bins=5, random_state=123)
    folds_b = make_stratified_folds(y, n_splits=5, n_bins=5, random_state=123)

    np.testing.assert_array_equal(folds_a, folds_b)
    assert set(folds_a.tolist()) == {0, 1, 2, 3, 4}


def test_group_folds_are_reproducible_and_keep_groups_together():
    groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"])

    folds_a = make_group_folds(groups, n_splits=5, random_state=321)
    folds_b = make_group_folds(groups, n_splits=5, random_state=321)

    np.testing.assert_array_equal(folds_a, folds_b)
    assert set(folds_a.tolist()) == {0, 1, 2, 3, 4}
    for group in np.unique(groups):
        assert len(set(folds_a[groups == group].tolist())) == 1
