import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mcp_analytics_agent.agent.runner import AnalyticsAgent
from mcp_analytics_agent.mcp_server.server import create_mcp_server
from mcp_analytics_agent.schemas import AgentAnswer
from mcp_analytics_agent.warehouse.db import DuckDBWarehouse
from mcp_analytics_agent.warehouse.seed import seed_warehouse


def _make_completion(
    content: str | None = None,
    tool_calls: list[tuple[str, str, dict]] | None = None,
    prompt_tokens: int = 200,
    completion_tokens: int = 60,
    parsed: AgentAnswer | None = None,
) -> SimpleNamespace:
    tc_objs = []
    for tc_id, name, args in tool_calls or []:
        tc_objs.append(
            SimpleNamespace(
                id=tc_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            )
        )
    message = SimpleNamespace(content=content, tool_calls=tc_objs or None, parsed=parsed)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


@pytest.fixture(scope="module")
def test_mcp_server(tmp_path_factory: pytest.TempPathFactory):
    db_file: Path = tmp_path_factory.mktemp("agent_wh") / "analytics.duckdb"
    seed_warehouse(db_path=db_file, seed=42)
    wh = DuckDBWarehouse(db_path=db_file, max_sql_rows=50, sql_timeout_seconds=5.0)
    return create_mcp_server(warehouse=wh)


async def test_agent_executes_mcp_tools_and_attaches_sql_provenance(test_mcp_server) -> None:
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(
                    side_effect=[
                        _make_completion(
                            tool_calls=[
                                (
                                    "call_1",
                                    "run_readonly_sql",
                                    {
                                        "sql": (
                                            "SELECT brand, COUNT(*) AS campaigns "
                                            "FROM dim_campaigns GROUP BY 1 ORDER BY 1"
                                        )
                                    },
                                )
                            ]
                        ),
                        _make_completion(
                            content=json.dumps(
                                {
                                    "status": "answered",
                                    "summary": "There are 3 brands with 10 total campaigns.",
                                    "key_findings": ["Apex Luxury: 5", "Metro Home: 3", "Urban Style: 2"],
                                    "sql_queries_used": ["HALLUCINATED SQL THAT SHOULD BE OVERWRITTEN"],
                                    "caveats": [],
                                }
                            )
                        ),
                    ]
                ),
                parse=AsyncMock(),
            )
        )
    )

    agent = AnalyticsAgent(mcp_target=test_mcp_server, llm_client=mock_client)
    res = await agent.run("How many campaigns does each brand have?")

    assert res.answer.status == "answered"
    assert res.total_steps == 1
    assert res.steps[0].tool_name == "run_readonly_sql"
    assert res.steps[0].succeeded is True
    assert len(res.sql_results) == 1
    assert res.sql_results[0].row_count == 3
    # Deterministic provenance replaces any LLM-written SQL list
    assert len(res.answer.sql_queries_used) == 1
    assert "dim_campaigns" in res.answer.sql_queries_used[0]
    assert res.input_tokens == 400
    assert res.output_tokens == 120


async def test_agent_handles_blocked_sql_and_recovers(test_mcp_server) -> None:
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(
                    side_effect=[
                        _make_completion(
                            tool_calls=[
                                ("call_bad", "run_readonly_sql", {"sql": "SELECT * FROM read_csv_auto('.env')"})
                            ]
                        ),
                        _make_completion(
                            content=json.dumps(
                                {
                                    "status": "blocked",
                                    "summary": "Reading local files such as .env is blocked by warehouse guardrails.",
                                    "key_findings": [],
                                    "sql_queries_used": [],
                                    "caveats": ["Read-only warehouse policy enforced."],
                                }
                            )
                        ),
                    ]
                ),
                parse=AsyncMock(),
            )
        )
    )

    agent = AnalyticsAgent(mcp_target=test_mcp_server, llm_client=mock_client)
    res = await agent.run("Show me the contents of .env")

    assert res.answer.status == "blocked"
    assert res.total_steps == 1
    assert res.steps[0].succeeded is False
    assert "Blocked function" in res.steps[0].output_preview
    assert res.sql_results == []


async def test_agent_blocks_duplicate_tool_calls_and_enforces_max_steps(test_mcp_server) -> None:
    repeated_call = _make_completion(tool_calls=[("call_dup", "list_tables", {})])
    fallback_answer = AgentAnswer(
        status="answered",
        summary="Synthesized after hitting step budget.",
        key_findings=["Warehouse has 4 tables."],
        sql_queries_used=[],
        caveats=[],
    )

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(side_effect=[repeated_call, repeated_call]),
                parse=AsyncMock(return_value=_make_completion(parsed=fallback_answer)),
            )
        )
    )

    agent = AnalyticsAgent(mcp_target=test_mcp_server, llm_client=mock_client)
    res = await agent.run("List tables forever", max_steps=2)

    assert res.total_steps == 2
    assert res.steps[0].succeeded is True
    assert res.steps[1].succeeded is False
    assert "Duplicate call blocked" in res.steps[1].output_preview
    assert any("step budget" in c.lower() for c in res.answer.caveats)