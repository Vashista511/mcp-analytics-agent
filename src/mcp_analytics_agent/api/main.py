import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openai import APIStatusError

from mcp_analytics_agent.agent.runner import AnalyticsAgent
from mcp_analytics_agent.config import settings
from mcp_analytics_agent.mcp_server.server import create_mcp_server
from mcp_analytics_agent.schemas import AgentRunResponse, AnalyzeRequest
from mcp_analytics_agent.warehouse.db import DuckDBWarehouse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
EVALS_DIR = Path("evals")


@asynccontextmanager
async def lifespan(app: FastAPI):
    warehouse = DuckDBWarehouse()
    if settings.mcp_server_url:
        mcp_target = settings.mcp_server_url
        transport_mode = f"streamable-http ({settings.mcp_server_url})"
    else:
        mcp_target = create_mcp_server(warehouse=warehouse)
        transport_mode = "in-memory (MCP SDK v2)"

    agent = AnalyticsAgent(mcp_target=mcp_target)
    app.state.warehouse = warehouse
    app.state.agent = agent
    app.state.transport_mode = transport_mode
    logger.info("API ready | model=%s | mcp=%s", settings.llm_model, transport_mode)
    try:
        yield
    finally:
        await agent.close()


app = FastAPI(
    title="mcp-analytics-agent",
    description="Tool-Calling Marketing Analytics Agent backed by a Custom MCP v2 Server over DuckDB.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict:
    wh: DuckDBWarehouse = app.state.warehouse
    table_counts = {}
    for tbl in wh.list_tables():
        try:
            table_counts[tbl] = wh.describe_table(tbl, sample_limit=0).row_count
        except FileNotFoundError:
            table_counts[tbl] = 0

    return {
        "status": "ok",
        "model": settings.llm_model,
        "mcp_transport": app.state.transport_mode,
        "tables": table_counts,
        "total_rows": sum(table_counts.values()),
    }

def _unwrap_exception(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc

@app.post("/analyze", response_model=AgentRunResponse)
async def analyze(payload: AnalyzeRequest) -> AgentRunResponse:
    agent: AnalyticsAgent = app.state.agent
    try:
        return await agent.run(question=payload.question, max_steps=payload.max_steps)
    except BaseException as exc:
        root = _unwrap_exception(exc)
        if isinstance(root, APIStatusError):
            detail = f"LLM HTTP {root.status_code}: {root.body or root.message}"
            logger.error(detail)
            raise HTTPException(status_code=502, detail=detail) from root
        if isinstance(root, FileNotFoundError):
            raise HTTPException(status_code=500, detail=str(root)) from root
        if isinstance(root, Exception):
            logger.exception("Agent run failed", exc_info=root)
            raise HTTPException(status_code=500, detail=f"Agent error: {root}") from root
        raise


@app.get("/benchmarks")
async def benchmarks() -> dict:
    eval_file = EVALS_DIR / "agent_eval_results.json"
    if not eval_file.exists():
        return {"available": False, "results": None}
    return {"available": True, "results": json.loads(eval_file.read_text(encoding="utf-8"))}