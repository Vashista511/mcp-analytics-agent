import json
from pathlib import Path

import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.types import TextContent, TextResourceContents

from mcp_analytics_agent.mcp_server.server import create_mcp_server
from mcp_analytics_agent.warehouse.db import DuckDBWarehouse
from mcp_analytics_agent.warehouse.seed import seed_warehouse


@pytest.fixture(scope="module")
def seeded_warehouse(tmp_path_factory: pytest.TempPathFactory) -> DuckDBWarehouse:
    db_file: Path = tmp_path_factory.mktemp("mcp_wh") / "analytics.duckdb"
    seed_warehouse(db_path=db_file, seed=42)
    return DuckDBWarehouse(db_path=db_file, max_sql_rows=50, sql_timeout_seconds=5.0)


@pytest.fixture
def mcp_server(seeded_warehouse: DuckDBWarehouse) -> MCPServer:
    return create_mcp_server(warehouse=seeded_warehouse)


async def test_mcp_lists_expected_tools_and_resources(mcp_server: MCPServer) -> None:
    async with Client(mcp_server, raise_exceptions=True) as mcp_client:
        tools_res = await mcp_client.list_tools()
        tool_names = {t.name for t in tools_res.tools}
        assert tool_names == {
            "list_tables",
            "describe_table",
            "run_readonly_sql",
            "detect_metric_anomalies",
        }

        sql_tool = next(t for t in tools_res.tools if t.name == "run_readonly_sql")
        assert "sql" in sql_tool.input_schema["properties"]

        resources_res = await mcp_client.list_resources()
        resource_uris = {r.uri for r in resources_res.resources}
        assert "warehouse://tables" in resource_uris

        templates_res = await mcp_client.list_resource_templates()
        template_uris = {t.uri_template for t in templates_res.resource_templates}
        assert "warehouse://schema/{table_name}" in template_uris


async def test_mcp_reads_static_and_templated_resources(mcp_server: MCPServer) -> None:
    async with Client(mcp_server, raise_exceptions=True) as mcp_client:
        tables_res = await mcp_client.read_resource("warehouse://tables")
        first = tables_res.contents[0]
        assert isinstance(first, TextResourceContents)
        payload = json.loads(first.text)
        names = {t["table_name"] for t in payload["tables"]}
        assert names == {"dim_campaigns", "dim_customers", "fact_marketing_spend", "fact_orders"}

        schema_res = await mcp_client.read_resource("warehouse://schema/dim_campaigns")
        schema_block = schema_res.contents[0]
        assert isinstance(schema_block, TextResourceContents)
        schema_data = json.loads(schema_block.text)
        assert schema_data["table_name"] == "dim_campaigns"
        assert schema_data["row_count"] == 10
        assert len(schema_data["sample_rows"]) == 3


async def test_mcp_run_readonly_sql_happy_path_and_injection_block(mcp_server: MCPServer) -> None:
    async with Client(mcp_server, raise_exceptions=True) as mcp_client:
        ok_res = await mcp_client.call_tool(
            "run_readonly_sql",
            {
                "sql": (
                    "SELECT brand, COUNT(*) AS campaigns "
                    "FROM dim_campaigns GROUP BY 1 ORDER BY 1"
                ),
                "max_rows": 10,
            },
        )
        assert ok_res.is_error is False
        assert ok_res.structured_content is not None
        assert ok_res.structured_content["row_count"] == 3
        assert ok_res.structured_content["columns"] == ["brand", "campaigns"]

        # Security check: malicious SQL returns is_error=True with actionable message
        blocked_res = await mcp_client.call_tool(
            "run_readonly_sql",
            {"sql": "SELECT * FROM read_csv_auto('.env')"},
        )
        assert blocked_res.is_error is True
        assert isinstance(blocked_res.content[0], TextContent)
        assert "Blocked function" in blocked_res.content[0].text

        drop_res = await mcp_client.call_tool(
            "run_readonly_sql",
            {"sql": "DROP TABLE fact_orders"},
        )
        assert drop_res.is_error is True
        assert isinstance(drop_res.content[0], TextContent)
        assert "Only SELECT/UNION" in drop_res.content[0].text


async def test_mcp_detect_metric_anomalies_finds_planted_spike(mcp_server: MCPServer) -> None:
    async with Client(mcp_server, raise_exceptions=True) as mcp_client:
        res = await mcp_client.call_tool(
            "detect_metric_anomalies",
            {
                "metric": "spend_usd",
                "channel": "Paid Search",
                "brand": "Apex Luxury",
                "z_threshold": 2.2,
            },
        )
        assert res.is_error is False
        assert res.structured_content is not None
        anomalies = res.structured_content["anomalies"]
        assert len(anomalies) > 0
        assert any(a["direction"] == "spike" and a["date"].startswith("2026-10-") for a in anomalies)