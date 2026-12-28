import argparse
import json
import logging
from typing import Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mcp_analytics_agent.schemas import AnomalyReport, SQLQueryResult, TableSchema
from mcp_analytics_agent.warehouse.db import AnomalyMetric, DuckDBWarehouse
from mcp_analytics_agent.warehouse.guardrails import SQLValidationError

logger = logging.getLogger(__name__)

SERVER_INSTRUCTIONS = """Read-only Marketing & E-Commerce Analytics Warehouse (DuckDB).

Workflow rules for callers:
1. Inspect available tables via `list_tables` or `warehouse://tables`, and verify column names with `describe_table` before writing SQL.
2. All revenue, AOV, and ROAS metrics MUST filter `fact_orders.order_status = 'completed'` unless the user explicitly asks about cancellations or returns.
3. Prefer `detect_metric_anomalies` to pinpoint exact spike/drop dates before drilling into root-cause SQL by campaign, brand, or channel.
4. Only single read-only SELECT/UNION statements against the 4 warehouse tables are permitted; results are capped at max_rows.
"""


def create_mcp_server(warehouse: DuckDBWarehouse | None = None) -> MCPServer:
    """Build an MCP v2 server wired to the given read-only DuckDBWarehouse."""
    wh = warehouse or DuckDBWarehouse()

    server = MCPServer(
        "analytics-warehouse",
        instructions=SERVER_INSTRUCTIONS,
        log_level="WARNING",
    )

    @server.resource("warehouse://tables")
    def tables_overview() -> str:
        """Overview of all warehouse tables, schemas, row counts, and core metric rules."""
        tables = []
        for name in wh.list_tables():
            schema = wh.describe_table(name, sample_limit=0)
            tables.append(
                {
                    "table_name": name,
                    "row_count": schema.row_count,
                    "columns": [f"{c.name} ({c.data_type})" for c in schema.columns],
                }
            )

        overview = {
            "tables": tables,
            "business_rules": {
                "completed_revenue": "Filter fact_orders.order_status = 'completed' for net revenue, orders, AOV, and ROAS.",
                "roas_formula": "SUM(completed net_revenue_usd) / SUM(fact_marketing_spend.spend_usd).",
                "anti_fanout_join": (
                    "CRITICAL: NEVER join fact_orders directly to fact_marketing_spend (different grains cause "
                    "many-to-many row multiplication). Always pre-aggregate fact_orders and fact_marketing_spend "
                    "in separate CTEs at the required grain (e.g., campaign_id or date) BEFORE joining them."
                ),
                "date_coverage": "2026-01-01 through 2026-12-15 across Apex Luxury, Metro Home, and Urban Style.",
            },
        }
        return json.dumps(overview, indent=2)

    @server.resource("warehouse://schema/{table_name}")
    def table_schema_resource(table_name: str) -> str:
        """Column schema, row count, and 3 sample rows for a specific warehouse table."""
        schema = wh.describe_table(table_name=table_name, sample_limit=3)
        return schema.model_dump_json(indent=2)

    @server.tool()
    def list_tables() -> list[str]:
        """List all queryable tables in the read-only DuckDB analytics warehouse."""
        return wh.list_tables()

    @server.tool()
    def describe_table(table_name: str, sample_limit: int = 3) -> TableSchema:
        """Return column names, types, row count, and sample rows for a warehouse table."""
        try:
            return wh.describe_table(table_name=table_name, sample_limit=sample_limit)
        except (SQLValidationError, FileNotFoundError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool()
    def run_readonly_sql(sql: str, max_rows: int = 100) -> SQLQueryResult:
        """Execute a validated read-only DuckDB SELECT/UNION query and return structured rows."""
        try:
            return wh.execute_readonly_sql(sql=sql, max_rows=max_rows)
        except (SQLValidationError, TimeoutError, FileNotFoundError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"SQL execution error: {exc}") from exc

    @server.tool()
    def detect_metric_anomalies(
        metric: AnomalyMetric,
        channel: str | None = None,
        brand: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        z_threshold: float = 2.2,
    ) -> AnomalyReport:
        """Detect daily statistical spikes or drops (z-score outliers) for spend_usd, net_revenue_usd, orders, or roas."""
        try:
            return wh.detect_anomalies(
                metric=metric,
                channel=channel,
                brand=brand,
                start_date=start_date,
                end_date=end_date,
                z_threshold=z_threshold,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Anomaly detection failed: {exc}") from exc

    return server


# Default module-level server for `mcp dev`, `mcp run`, and direct CLI execution
mcp = create_mcp_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DuckDB Analytics MCP Server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio for local hosts; streamable-http for networked agents).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http.")
    parser.add_argument("--port", type=int, default=8001, help="Bind port for streamable-http.")
    args = parser.parse_args()

    transport: Literal["stdio", "streamable-http"] = args.transport
    if transport == "streamable-http":
        mcp.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            stateless_http=True,
        )
    else:
        mcp.run()


if __name__ == "__main__":
    main()