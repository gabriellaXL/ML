"""Parsing helpers for the query cardinality dataset.

The Kaggle files do not contain full SQL strings. They contain three compact
fields: table references, equality join conditions, and predicate triples.
This module keeps the parsing intentionally small and explicit so feature code
can build on typed structures instead of string slicing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TableRef:
    table: str
    alias: str


@dataclass(frozen=True)
class ColumnRef:
    alias: str
    column: str

    @property
    def name(self) -> str:
        return f"{self.alias}.{self.column}"


@dataclass(frozen=True)
class JoinCondition:
    left: ColumnRef
    right: ColumnRef
    raw: str

    @property
    def signature(self) -> str:
        endpoints = sorted([self.left.name, self.right.name])
        return f"{endpoints[0]}={endpoints[1]}"


@dataclass(frozen=True)
class Predicate:
    column: ColumnRef
    operator: str
    value: str
    raw: str

    @property
    def numeric_value(self) -> float | None:
        try:
            return float(self.value)
        except ValueError:
            return None

    @property
    def signature(self) -> str:
        return f"{self.column.name}{self.operator}?"


@dataclass(frozen=True)
class ParsedQuery:
    tables: tuple[TableRef, ...]
    joins: tuple[JoinCondition, ...]
    predicates: tuple[Predicate, ...]

    @property
    def alias_to_table(self) -> dict[str, str]:
        return {table.alias: table.table for table in self.tables}

    @property
    def table_count(self) -> int:
        return len(self.tables)

    @property
    def join_count(self) -> int:
        return len(self.joins)

    @property
    def predicate_count(self) -> int:
        return len(self.predicates)

    @property
    def template(self) -> str:
        table_part = ",".join(f"{t.table} {t.alias}" for t in self.tables)
        join_part = ",".join(join.signature for join in self.joins)
        pred_part = ",".join(pred.signature for pred in self.predicates)
        return f"T[{table_part}]|J[{join_part}]|P[{pred_part}]"


def _split_csvish(value: str | None) -> list[str]:
    if value is None:
        return []
    if value != value:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def parse_column_ref(value: str) -> ColumnRef:
    """Parse an alias-qualified column reference such as `t.id`."""

    value = value.strip()
    if "." not in value:
        raise ValueError(f"Expected alias-qualified column, got {value!r}")
    alias, column = value.split(".", 1)
    if not alias or not column:
        raise ValueError(f"Malformed column reference: {value!r}")
    return ColumnRef(alias=alias, column=column)


def parse_tables(value: str | None) -> tuple[TableRef, ...]:
    """Parse the `Tables` field.

    Expected examples:
    - `cast_info ci`
    - `title t,movie_companies mc,cast_info ci`

    If an entry has no explicit alias, the table name is used as the alias.
    """

    tables: list[TableRef] = []
    for item in _split_csvish(value):
        parts = item.split()
        if len(parts) == 1:
            table = alias = parts[0]
        elif len(parts) == 2:
            table, alias = parts
        else:
            raise ValueError(f"Malformed table reference: {item!r}")
        tables.append(TableRef(table=table, alias=alias))
    return tuple(tables)


def parse_join_conditions(value: str | None) -> tuple[JoinCondition, ...]:
    """Parse comma-separated equality join conditions.

    Empty strings are valid and produce an empty tuple.
    """

    joins: list[JoinCondition] = []
    for item in _split_csvish(value):
        if item.count("=") != 1:
            raise ValueError(f"Expected one equality in join condition: {item!r}")
        left_raw, right_raw = item.split("=", 1)
        joins.append(
            JoinCondition(
                left=parse_column_ref(left_raw),
                right=parse_column_ref(right_raw),
                raw=item,
            )
        )
    return tuple(joins)


def parse_predicates(value: str | None) -> tuple[Predicate, ...]:
    """Parse the `Predicates` field as repeating `(column, operator, value)`.

    Empty strings are valid and produce an empty tuple.
    """

    parts = _split_csvish(value)
    if not parts:
        return ()
    if len(parts) % 3 != 0:
        raise ValueError(
            "Predicates must contain repeating column/operator/value triples; "
            f"got {len(parts)} tokens"
        )

    predicates: list[Predicate] = []
    for idx in range(0, len(parts), 3):
        column_raw, operator, pred_value = parts[idx : idx + 3]
        if operator not in {"=", "<", ">"}:
            raise ValueError(f"Unsupported predicate operator: {operator!r}")
        predicates.append(
            Predicate(
                column=parse_column_ref(column_raw),
                operator=operator,
                value=pred_value,
                raw=",".join(parts[idx : idx + 3]),
            )
        )
    return tuple(predicates)


def parse_query(
    tables: str | None,
    join_conditions: str | None,
    predicates: str | None,
) -> ParsedQuery:
    """Parse one dataset row into a `ParsedQuery`."""

    return ParsedQuery(
        tables=parse_tables(tables),
        joins=parse_join_conditions(join_conditions),
        predicates=parse_predicates(predicates),
    )


def iter_column_names(query: ParsedQuery) -> Iterable[str]:
    """Yield all predicate and join column names in dataset form."""

    for join in query.joins:
        yield join.left.name
        yield join.right.name
    for predicate in query.predicates:
        yield predicate.column.name
