import math
import threading
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import duckdb

from mcp_analytics_agent.config import settings
from mcp_analytics_agent.schemas import (
    AnomalyPoint,
    AnomalyReport,
    ColumnInfo,
    SQLQueryResult,
    TableSchema,
)
from mcp_analytics_agent.warehouse.guardrails import (
    ALLOWED_TABLES,
    SQLValidationError,
    validate_and_rewrite_sql,
)

AnomalyMetric = Literal["spend_usd", "net_revenue_usd", "orders", "roas"]


def _serialize_value(val: Any) -> Any:
    if isinstance(val, (date, datetime)):
        return val.isoformat()
    if isinstance(val, Decimal):
        return float(val)
    return val


class DuckDBWarehouse:
    def __init__(
        self,
        db_path: Path = settings.duckdb_path,
        max_sql_rows: int = settings.max_sql_rows,
        sql_timeout_seconds: float = settings.sql_timeout_seconds,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_sql_rows = max_sql_rows
        self.sql_timeout_seconds = sql_timeout_seconds

    def _connect_readonly(self) -> duckdb.DuckDBPyConnection:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"DuckDB warehouse not found at {self.db_path}. "
                "Run `uv run python -m mcp_analytics_agent.warehouse.seed` first."
            )
        con = duckdb.connect(str(self.db_path), read_only=True)
        con.execute("SET enable_external_access = false;")
        return con

    def list_tables(self) -> list[str]:
        return sorted(ALLOWED_TABLES)

    def describe_table(self, table_name: str, sample_limit: int = 3) -> TableSchema:
        clean_name = table_name.strip().lower()
        if clean_name not in ALLOWED_TABLES:
            raise SQLValidationError(
                f"Unknown table '{table_name}'. Allowed tables: {', '.join(sorted(ALLOWED_TABLES))}."
            )

        sample_limit = max(0, min(sample_limit, 10))
        con = self._connect_readonly()
        try:
            row_count = int(con.execute(f"SELECT COUNT(*) FROM {clean_name}").fetchone()[0])

            desc_rows = con.execute(f"DESCRIBE {clean_name}").fetchall()
            columns = [
                ColumnInfo(
                    name=str(r[0]),
                    data_type=str(r[1]),
                    nullable=str(r[2]).upper() == "YES",
                )
                for r in desc_rows
            ]

            sample_rows: list[dict[str, Any]] = []
            if sample_limit > 0:
                cur = con.execute(f"SELECT * FROM {clean_name} LIMIT {sample_limit}")
                col_names = [d[0] for d in cur.description]
                for raw_row in cur.fetchall():
                    sample_rows.append(
                        {col: _serialize_value(val) for col, val in zip(col_names, raw_row, strict=True)}
                    )

            return TableSchema(
                table_name=clean_name,
                row_count=row_count,
                columns=columns,
                sample_rows=sample_rows,
            )
        finally:
            con.close()

    def execute_readonly_sql(
        self,
        sql: str,
        max_rows: int | None = None,
    ) -> SQLQueryResult:
        cap = min(max_rows, self.max_sql_rows) if max_rows is not None else self.max_sql_rows
        validated = validate_and_rewrite_sql(sql, max_rows=cap)

        t0 = time.perf_counter()
        con = self._connect_readonly()
        timer = threading.Timer(self.sql_timeout_seconds, con.interrupt)
        timer.start()
        try:
            cur = con.execute(validated.sql)
            col_names = [d[0] for d in (cur.description or [])]
            fetched = cur.fetchall()
        except duckdb.InterruptException as exc:
            raise TimeoutError(
                f"SQL query exceeded timeout of {self.sql_timeout_seconds}s and was interrupted."
            ) from exc
        finally:
            timer.cancel()
            con.close()

        execution_ms = round((time.perf_counter() - t0) * 1000, 2)
        rows = [
            {col: _serialize_value(val) for col, val in zip(col_names, r, strict=True)}
            for r in fetched
        ]
        truncated = validated.limit_was_capped and len(rows) >= validated.effective_limit

        return SQLQueryResult(
            executed_sql=validated.sql,
            columns=col_names,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_ms=execution_ms,
        )

    def detect_anomalies(
        self,
        metric: AnomalyMetric,
        channel: str | None = None,
        brand: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        z_threshold: float = 2.2,
    ) -> AnomalyReport:
        """Compute daily metric series (completed orders only) and flag z-score outliers."""
        con = self._connect_readonly()
        try:
            spend_filters = ["1=1"]
            order_filters = ["o.order_status = 'completed'"]
            spend_params: list[Any] = []
            order_params: list[Any] = []

            if channel:
                spend_filters.append("c.channel = ?")
                spend_params.append(channel)
                order_filters.append("o.channel = ?")
                order_params.append(channel)
            if brand:
                spend_filters.append("c.brand = ?")
                spend_params.append(brand)
                order_filters.append("o.brand = ?")
                order_params.append(brand)
            if start_date:
                spend_filters.append("s.spend_date >= CAST(? AS DATE)")
                spend_params.append(start_date)
                order_filters.append("o.order_date >= CAST(? AS DATE)")
                order_params.append(start_date)
            if end_date:
                spend_filters.append("s.spend_date <= CAST(? AS DATE)")
                spend_params.append(end_date)
                order_filters.append("o.order_date <= CAST(? AS DATE)")
                order_params.append(end_date)

            if metric == "spend_usd":
                query = f"""
                    SELECT s.spend_date AS dt, SUM(s.spend_usd) AS val
                    FROM fact_marketing_spend s
                    JOIN dim_campaigns c ON s.campaign_id = c.campaign_id
                    WHERE {' AND '.join(spend_filters)}
                    GROUP BY 1
                    ORDER BY 1
                """
                raw = con.execute(query, spend_params).fetchall()
            elif metric in ("net_revenue_usd", "orders"):
                agg = "SUM(o.net_revenue_usd)" if metric == "net_revenue_usd" else "COUNT(*)"
                query = f"""
                    SELECT o.order_date AS dt, {agg} AS val
                    FROM fact_orders o
                    WHERE {' AND '.join(order_filters)}
                    GROUP BY 1
                    ORDER BY 1
                """
                raw = con.execute(query, order_params).fetchall()
            elif metric == "roas":
                query = f"""
                    WITH daily_spend AS (
                        SELECT s.spend_date AS dt, SUM(s.spend_usd) AS spend
                        FROM fact_marketing_spend s
                        JOIN dim_campaigns c ON s.campaign_id = c.campaign_id
                        WHERE {' AND '.join(spend_filters)}
                        GROUP BY 1
                    ),
                    daily_rev AS (
                        SELECT o.order_date AS dt, SUM(o.net_revenue_usd) AS rev
                        FROM fact_orders o
                        WHERE {' AND '.join(order_filters)}
                        GROUP BY 1
                    )
                    SELECT ds.dt, CASE WHEN ds.spend > 0 THEN COALESCE(dr.rev, 0) / ds.spend ELSE NULL END AS val
                    FROM daily_spend ds
                    LEFT JOIN daily_rev dr ON ds.dt = dr.dt
                    WHERE ds.spend > 0
                    ORDER BY 1
                """
                raw = con.execute(query, spend_params + order_params).fetchall()
            else:
                raise ValueError(f"Unsupported metric: {metric}")
        finally:
            con.close()

        series = [(str(_serialize_value(dt)), float(val)) for dt, val in raw if val is not None]
        if len(series) < 5:
            return AnomalyReport(
                metric=metric,
                channel=channel,
                brand=brand,
                window_days=len(series),
                anomalies=[],
            )

        values = [v for _, v in series]
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        std = math.sqrt(variance)

        anomalies: list[AnomalyPoint] = []
        if std > 0:
            for dt_str, val in series:
                z = (val - mean) / std
                if abs(z) >= z_threshold:
                    anomalies.append(
                        AnomalyPoint(
                            date=dt_str,
                            metric_value=round(val, 2),
                            baseline_mean=round(mean, 2),
                            z_score=round(z, 2),
                            direction="spike" if z > 0 else "drop",
                        )
                    )

        anomalies.sort(key=lambda a: abs(a.z_score), reverse=True)
        return AnomalyReport(
            metric=metric,
            channel=channel,
            brand=brand,
            window_days=len(series),
            anomalies=anomalies[:20],
        )