from typing import Any, Literal

from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    data_type: str
    nullable: bool


class TableSchema(BaseModel):
    table_name: str
    row_count: int
    columns: list[ColumnInfo]
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class SQLQueryResult(BaseModel):
    executed_sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool = False
    execution_ms: float


class AnomalyPoint(BaseModel):
    date: str
    metric_value: float
    baseline_mean: float
    z_score: float
    direction: Literal["spike", "drop"]


class AnomalyReport(BaseModel):
    metric: str
    channel: str | None = None
    brand: str | None = None
    window_days: int
    anomalies: list[AnomalyPoint]


class ToolTraceStep(BaseModel):
    step: int
    tool_name: str
    arguments: dict[str, Any]
    succeeded: bool
    latency_ms: float
    output_preview: str


class AgentAnswer(BaseModel):
    status: Literal["answered", "insufficient_data", "blocked"]
    summary: str
    key_findings: list[str] = Field(default_factory=list)
    sql_queries_used: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class AnalyzeRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    max_steps: int = Field(default=8, ge=1, le=12)


class AgentRunResponse(BaseModel):
    question: str
    answer: AgentAnswer
    steps: list[ToolTraceStep]
    sql_results: list[SQLQueryResult] = Field(default_factory=list)
    total_steps: int
    total_latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float