from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "dim_campaigns",
        "dim_customers",
        "fact_marketing_spend",
        "fact_orders",
    }
)

ALLOWED_SCHEMAS: frozenset[str] = frozenset({"", "main"})

ALLOWED_ROOT_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except)

_DISALLOWED_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Create",
    "Alter",
    "Command",
    "Copy",
    "Pragma",
    "Merge",
    "Set",
    "Grant",
    "Revoke",
    "Use",
    "Transaction",
    "Commit",
    "Rollback",
    "Attach",
    "Detach",
    "Export",
    "LoadData",
    "TruncateTable",
)

DISALLOWED_AST_TYPES = tuple(
    getattr(exp, name) for name in _DISALLOWED_NODE_NAMES if hasattr(exp, name)
)

BLOCKED_FUNCTION_EXACT: frozenset[str] = frozenset(
    {
        "glob",
        "getenv",
        "current_setting",
        "http_get",
        "sniff_csv",
        "parquet_scan",
        "csv_scan",
        "sqlite_scan",
        "postgres_scan",
        "iceberg_scan",
        "delta_scan",
        "st_read",
        "query",
        "query_table",
    }
)

BLOCKED_FUNCTION_PREFIXES: tuple[str, ...] = ("read_", "duckdb_", "pragma_")


class SQLValidationError(ValueError):
    """Raised when an LLM-generated SQL query violates read-only safety rules."""


@dataclass(frozen=True)
class ValidatedSQL:
    sql: str
    effective_limit: int
    limit_was_capped: bool


def _is_blocked_function(name: str) -> bool:
    lowered = name.strip().lower()
    if not lowered:
        return False
    return lowered in BLOCKED_FUNCTION_EXACT or lowered.startswith(BLOCKED_FUNCTION_PREFIXES)


def validate_and_rewrite_sql(raw_sql: str, max_rows: int = 100) -> ValidatedSQL:
    """Parse SQL with sqlglot (DuckDB dialect), enforce strict read-only rules, and cap LIMIT."""
    if not raw_sql or not raw_sql.strip():
        raise SQLValidationError("SQL query cannot be empty.")

    try:
        parsed = sqlglot.parse(raw_sql, read="duckdb")
    except ParseError as exc:
        raise SQLValidationError(f"SQL syntax error: {exc}") from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        raise SQLValidationError(
            f"Exactly one SQL statement is allowed; received {len(statements)}."
        )

    tree = statements[0]
    if not isinstance(tree, ALLOWED_ROOT_TYPES):
        raise SQLValidationError(
            f"Only SELECT/UNION read queries are allowed; blocked statement type '{type(tree).__name__}'."
        )

    # 1. Walk the entire AST to block hidden writes, DDL, PRAGMA, COPY, ATTACH, and dangerous functions
    for node in tree.walk():
        if isinstance(node, DISALLOWED_AST_TYPES):
            raise SQLValidationError(
                f"Disallowed SQL operation detected: '{type(node).__name__}'."
            )

        if isinstance(node, exp.Anonymous):
            if _is_blocked_function(node.name):
                raise SQLValidationError(
                    f"Blocked function '{node.name}' is not permitted in analytics queries."
                )
        elif isinstance(node, exp.Func):
            fn_name = node.sql_name() or ""
            if _is_blocked_function(fn_name):
                raise SQLValidationError(
                    f"Blocked function '{fn_name}' is not permitted in analytics queries."
                )

    # 2. Enforce strict table allowlist (exempting CTE names defined in the same query)
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}

    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SQLValidationError(
                f"Direct file or expression table reads are forbidden: {table.sql(dialect='duckdb')}"
            )

        schema_name = (table.db or "").lower()
        catalog_name = (table.catalog or "").lower()
        if catalog_name or schema_name not in ALLOWED_SCHEMAS:
            raise SQLValidationError(
                f"Access to external schema/catalog '{table.sql(dialect='duckdb')}' is forbidden."
            )

        table_name = table.name.lower()
        if table_name not in ALLOWED_TABLES and table_name not in cte_names:
            allowed_list = ", ".join(sorted(ALLOWED_TABLES))
            raise SQLValidationError(
                f"Table '{table_name}' is not in the allowed warehouse schema ({allowed_list})."
            )

    # 3. Enforce LIMIT <= max_rows
    limit_node = tree.args.get("limit")
    limit_was_capped = False
    effective_limit = max_rows

    if limit_node is None:
        tree = tree.limit(max_rows)
        limit_was_capped = True
    else:
        limit_expr = limit_node.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            requested = int(limit_expr.this)
            if requested <= 0:
                raise SQLValidationError("LIMIT must be a positive integer.")
            if requested > max_rows:
                tree = tree.limit(max_rows)
                limit_was_capped = True
            else:
                effective_limit = requested
        else:
            # Non-literal or expression LIMIT -> cap deterministically
            tree = tree.limit(max_rows)
            limit_was_capped = True

    return ValidatedSQL(
        sql=tree.sql(dialect="duckdb"),
        effective_limit=effective_limit,
        limit_was_capped=limit_was_capped,
    )