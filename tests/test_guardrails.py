from pathlib import Path

import pytest

from mcp_analytics_agent.warehouse.db import DuckDBWarehouse
from mcp_analytics_agent.warehouse.guardrails import (
    SQLValidationError,
    validate_and_rewrite_sql,
)
from mcp_analytics_agent.warehouse.seed import seed_warehouse


def test_valid_select_auto_applies_limit() -> None:
    res = validate_and_rewrite_sql("SELECT brand, SUM(net_revenue_usd) FROM fact_orders GROUP BY 1", max_rows=50)
    assert res.effective_limit == 50
    assert res.limit_was_capped is True
    assert "LIMIT 50" in res.sql.upper()


def test_valid_select_preserves_smaller_limit_and_caps_larger_limit() -> None:
    small = validate_and_rewrite_sql("SELECT * FROM dim_campaigns LIMIT 5", max_rows=50)
    assert small.effective_limit == 5
    assert small.limit_was_capped is False

    large = validate_and_rewrite_sql("SELECT * FROM dim_campaigns LIMIT 500", max_rows=50)
    assert large.effective_limit == 50
    assert large.limit_was_capped is True
    assert "LIMIT 50" in large.sql.upper()


def test_valid_cte_and_union_queries_pass() -> None:
    cte_sql = """
        WITH completed AS (
            SELECT campaign_id, SUM(net_revenue_usd) AS rev
            FROM fact_orders
            WHERE order_status = 'completed'
            GROUP BY 1
        )
        SELECT c.campaign_name, completed.rev
        FROM completed
        JOIN dim_campaigns c ON completed.campaign_id = c.campaign_id
        ORDER BY completed.rev DESC
    """
    res = validate_and_rewrite_sql(cte_sql, max_rows=25)
    assert "LIMIT 25" in res.sql.upper()

    union_sql = """
        SELECT brand FROM dim_campaigns
        UNION ALL
        SELECT brand FROM fact_orders
    """
    res_union = validate_and_rewrite_sql(union_sql, max_rows=10)
    assert "LIMIT 10" in res_union.sql.upper()


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "",
        "DROP TABLE fact_orders",
        "DELETE FROM fact_orders WHERE 1 = 1",
        "UPDATE fact_orders SET net_revenue_usd = 0",
        "INSERT INTO dim_campaigns VALUES ('X','Y','Z','B','2026-01-01',1.0)",
        "CREATE TABLE hacked AS SELECT 1",
        "ALTER TABLE fact_orders DROP COLUMN units",
        "COPY fact_orders TO 'leak.csv'",
        "PRAGMA database_list",
        "ATTACH 'evil.duckdb' AS evil",
        "SELECT * FROM dim_campaigns; DROP TABLE fact_orders;",
        "SELECT * FROM read_csv_auto('.env')",
        "SELECT * FROM read_text('.env')",
        "SELECT * FROM '.env'",
        "SELECT * FROM glob('*')",
        "SELECT * FROM duckdb_secrets()",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM non_existent_table",
        "SELECT * FROM dim_campaigns LIMIT 0",
    ],
)
def test_malicious_or_disallowed_sql_is_blocked(malicious_sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_and_rewrite_sql(malicious_sql, max_rows=100)


def test_warehouse_executes_queries_and_detects_planted_anomalies(tmp_path: Path) -> None:
    db_file = tmp_path / "test_analytics.duckdb"
    seed_warehouse(db_path=db_file, seed=42)
    wh = DuckDBWarehouse(db_path=db_file, max_sql_rows=50, sql_timeout_seconds=5.0)

    # 1. Schema inspection
    schema = wh.describe_table("dim_campaigns", sample_limit=2)
    assert schema.row_count == 10
    assert len(schema.sample_rows) == 2

    # 2. Safe read-only query execution
    qr = wh.execute_readonly_sql(
        "SELECT brand, COUNT(*) AS cnt FROM dim_campaigns GROUP BY 1 ORDER BY 1"
    )
    assert qr.row_count == 3
    assert qr.columns == ["brand", "cnt"]

    # 3. Planted Anomaly #1: Paid Search CPC spend spike in Oct 10-24, 2026 (Apex Luxury)
    spend_report = wh.detect_anomalies(
        metric="spend_usd",
        channel="Paid Search",
        brand="Apex Luxury",
        z_threshold=2.2,
    )
    spike_dates = {a.date for a in spend_report.anomalies if a.direction == "spike"}
    assert any("2026-10-1" in d or "2026-10-2" in d for d in spike_dates)

    # 4. Planted Anomaly #2: Display conversion outage in Nov 5-18, 2026 (Metro Home)
    order_report = wh.detect_anomalies(
        metric="orders",
        channel="Display",
        brand="Metro Home",
        z_threshold=2.0,
    )
    drop_dates = {a.date for a in order_report.anomalies if a.direction == "drop"}
    assert any("2026-11-" in d for d in drop_dates)