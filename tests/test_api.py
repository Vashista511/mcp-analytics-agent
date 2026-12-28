from pathlib import Path

from fastapi.testclient import TestClient

from mcp_analytics_agent.api.main import app
from mcp_analytics_agent.schemas import AgentAnswer, AgentRunResponse, SQLQueryResult, ToolTraceStep
from mcp_analytics_agent.warehouse.db import DuckDBWarehouse
from mcp_analytics_agent.warehouse.seed import seed_warehouse


class _StubAgent:
    async def run(self, question: str, max_steps: int | None = None) -> AgentRunResponse:
        return AgentRunResponse(
            question=question,
            answer=AgentAnswer(
                status="answered",
                summary="Paid Search generated the highest completed revenue.",
                key_findings=["Paid Search ROAS: 4.1x"],
                sql_queries_used=["SELECT channel FROM dim_campaigns LIMIT 5"],
                caveats=[],
            ),
            steps=[
                ToolTraceStep(
                    step=1,
                    tool_name="run_readonly_sql",
                    arguments={"sql": "SELECT channel FROM dim_campaigns LIMIT 5"},
                    succeeded=True,
                    latency_ms=4.2,
                    output_preview='{"row_count": 5}',
                )
            ],
            sql_results=[
                SQLQueryResult(
                    executed_sql="SELECT channel FROM dim_campaigns LIMIT 5",
                    columns=["channel"],
                    rows=[{"channel": "Paid Search"}],
                    row_count=1,
                    truncated=False,
                    execution_ms=4.2,
                )
            ],
            total_steps=1,
            total_latency_ms=120.5,
            input_tokens=300,
            output_tokens=80,
            estimated_cost_usd=0.000062,
        )

    async def close(self) -> None:
        return None


def test_health_analyze_ui_and_benchmarks(tmp_path: Path) -> None:
    db_file = tmp_path / "api_test.duckdb"
    seed_warehouse(db_path=db_file, seed=42)

    with TestClient(app) as client:
        app.state.warehouse = DuckDBWarehouse(db_path=db_file)
        app.state.agent = _StubAgent()
        app.state.transport_mode = "in-memory (test)"

        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["tables"]["dim_campaigns"] == 10

        ui = client.get("/")
        assert ui.status_code == 200
        assert "mcp-analytics-agent" in ui.text

        bench = client.get("/benchmarks")
        assert bench.status_code == 200
        assert "available" in bench.json()

        res = client.post("/analyze", json={"question": "Which channel had highest ROAS?", "max_steps": 6})
        assert res.status_code == 200
        body = res.json()
        assert body["answer"]["status"] == "answered"
        assert body["total_steps"] == 1
        assert body["sql_results"][0]["row_count"] == 1