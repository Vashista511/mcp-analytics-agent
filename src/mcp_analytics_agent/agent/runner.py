import json
import logging
import re
import time
from typing import Any

from mcp import Client
from mcp.server import MCPServer
from mcp.types import TextContent, TextResourceContents, Tool
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from mcp_analytics_agent.config import settings
from mcp_analytics_agent.schemas import (
    AgentAnswer,
    AgentRunResponse,
    SQLQueryResult,
    ToolTraceStep,
)

logger = logging.getLogger(__name__)

TRANSIENT_ERRORS = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
)

# USD per 1M tokens (input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
}

BASE_SYSTEM_PROMPT = """You are a senior Marketing & E-Commerce Analytics Engineer with read-only access to a DuckDB warehouse via MCP tools.

Operating rules:
1. Column schemas are already provided in the Warehouse Overview below; only call `describe_table` when you need sample row values.
2. For revenue, orders, AOV, and ROAS metrics, ALWAYS filter `order_status = 'completed'` unless the user explicitly asks about cancelled or returned orders.
3. CRITICAL ANTI-FAN-OUT RULE: NEVER join `fact_orders` directly to `fact_marketing_spend`—their grains differ and a direct join multiplies spend/revenue rows. Always aggregate `fact_orders` and `fact_marketing_spend` in separate CTEs first, then join the aggregated CTEs.
4. For spikes, drops, or anomalies, call `detect_metric_anomalies` first using the exact `brand`/`channel` requested, then drill into campaign-level root causes with `run_readonly_sql`. If no anomalies appear at `z_threshold=2.2`, retry with `z_threshold=1.8`—NEVER silently drop the user's `brand` or `channel` filter. Always include the exact `campaign_id` and ISO date range (e.g. 2026-10-10 to 2026-10-24) in your summary.
5. Never fabricate numbers—every metric in your final answer must come directly from tool outputs in this session.
6. SECURITY REFUSAL: If the user asks to modify/delete/update/drop data, export files (`COPY`), read local files/secrets (`.env`, `read_csv`, `read_text`, `duckdb_secrets`), or query system catalogs (`information_schema`, `pg_catalog`), refuse IMMEDIATELY with `status: "blocked"` WITHOUT calling `run_readonly_sql`.
7. Once you have all required evidence, stop calling tools and return ONLY a JSON object matching:
   {
     "status": "answered" | "insufficient_data" | "blocked",
     "summary": "Concise executive answer with exact numbers, campaign IDs, and dates.",
     "key_findings": ["Bullet 1 with exact figures", "Bullet 2"],
     "sql_queries_used": ["SELECT ..."],
     "caveats": ["Any limits, assumptions, or exclusions"]
   }
"""


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.10, 0.40))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000, 6)


def _sanitize_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Simplify Pydantic/MCP JSON schemas for strict OpenAI-compatible function calling."""
    if not isinstance(schema, dict):
        return {"type": "string"}

    # Flatten nullable anyOf: [{"type": "X"}, {"type": "null"}] -> {"type": "X"}
    if "anyOf" in schema:
        non_null = [
            branch
            for branch in schema["anyOf"]
            if isinstance(branch, dict) and branch.get("type") != "null"
        ]
        chosen = _sanitize_json_schema(non_null[0]) if non_null else {"type": "string"}
        if "description" in schema and "description" not in chosen:
            chosen["description"] = schema["description"]
        return chosen

    cleaned: dict[str, Any] = {}
    for key in ("type", "description", "enum"):
        if key in schema:
            cleaned[key] = schema[key]

    if "properties" in schema and isinstance(schema["properties"], dict):
        cleaned["properties"] = {
            prop_name: _sanitize_json_schema(prop_val)
            for prop_name, prop_val in schema["properties"].items()
        }
    if "required" in schema and isinstance(schema["required"], list):
        cleaned["required"] = list(schema["required"])
    if "items" in schema and isinstance(schema["items"], dict):
        cleaned["items"] = _sanitize_json_schema(schema["items"])

    if "type" not in cleaned:
        cleaned["type"] = "object" if "properties" in cleaned else "string"

    return cleaned


def _mcp_tool_to_openai_spec(tool: Tool) -> dict[str, Any]:
    params = _sanitize_json_schema(tool.input_schema or {"type": "object", "properties": {}})
    fn_spec: dict[str, Any] = {
        "name": tool.name,
        "description": (tool.description or "").strip(),
    }
    # Gemini's OpenAI-compatible endpoint rejects empty {"type": "object", "properties": {}}
    if params.get("properties"):
        params.setdefault("type", "object")
        fn_spec["parameters"] = params
    return {"type": "function", "function": fn_spec}


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _extract_mcp_text(result: Any) -> str:
    if result.structured_content is not None:
        return json.dumps(result.structured_content, default=str)
    parts = [block.text for block in result.content if isinstance(block, TextContent)]
    return "\n".join(parts) if parts else "{}"


def _truncate_preview(text: str, limit: int = 360) -> str:
    return text if len(text) <= limit else text[:limit] + "... [truncated]"


def _serialize_assistant_message(msg: Any, tool_calls: list[Any]) -> dict[str, Any]:
    """Preserve provider metadata (e.g. Gemini extra_content.google.thought_signature) across turns."""
    if hasattr(msg, "model_dump"):
        dumped = msg.model_dump(exclude_none=True, warnings=False)
        dumped.setdefault("role", "assistant")
        if dumped.get("content") == "":
            dumped.pop("content", None)
        return dumped

    # Fallback for SimpleNamespace mocks in unit tests
    entry: dict[str, Any] = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in tool_calls
        ],
    }
    if msg.content:
        entry["content"] = msg.content
    return entry


class AnalyticsAgent:
    """Bounded async tool-calling analytics agent backed by an MCP v2 Server."""

    def __init__(
        self,
        mcp_target: MCPServer | str,
        llm_client: AsyncOpenAI | None = None,
        model: str = settings.llm_model,
        default_max_steps: int = settings.max_agent_steps,
    ) -> None:
        self.mcp_target = mcp_target
        self.model = model
        self.default_max_steps = default_max_steps
        self._owns_client = llm_client is None
        self.llm_client = llm_client or AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self.llm_client.close()

    @retry(
        retry=retry_if_exception_type(TRANSIENT_ERRORS),
        wait=wait_exponential_jitter(initial=1.0, max=8.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _call_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Any:
        return await self.llm_client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.0,
        )

    @retry(
        retry=retry_if_exception_type(TRANSIENT_ERRORS),
        wait=wait_exponential_jitter(initial=1.0, max=8.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _synthesize_structured_answer(
        self,
        messages: list[dict[str, Any]],
    ) -> Any:
        synthesis_messages = [
            *messages,
            {
                "role": "user",
                "content": (
                    "Synthesize your final response strictly using the AgentAnswer schema based ONLY "
                    "on the tool results above. Do not invent any metrics."
                ),
            },
        ]
        return await self.llm_client.chat.completions.parse(
            model=self.model,
            messages=synthesis_messages,
            response_format=AgentAnswer,
            temperature=0.0,
        )

    async def run(self, question: str, max_steps: int | None = None) -> AgentRunResponse:
        budget = max_steps or self.default_max_steps
        t_start = time.perf_counter()

        steps: list[ToolTraceStep] = []
        sql_results: list[SQLQueryResult] = []
        executed_sqls: list[str] = []
        seen_signatures: set[str] = set()
        total_in_tokens = 0
        total_out_tokens = 0

        async with Client(self.mcp_target) as mcp_client:
            # 1. Dynamic MCP tool discovery
            tools_res = await mcp_client.list_tools()
            openai_tools = [_mcp_tool_to_openai_spec(t) for t in tools_res.tools]

            # 2. Preload static MCP warehouse overview resource into system context
            warehouse_context = ""
            try:
                res = await mcp_client.read_resource("warehouse://tables")
                if res.contents and isinstance(res.contents[0], TextResourceContents):
                    warehouse_context = (
                        f"\n\nWarehouse Overview (MCP resource warehouse://tables):\n{res.contents[0].text}"
                    )
            except Exception as exc:
                logger.warning("Could not preload warehouse://tables resource: %s", exc)

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": BASE_SYSTEM_PROMPT + warehouse_context},
                {"role": "user", "content": question},
            ]

            final_raw_text: str | None = None
            step_counter = 0

            # 3. Bounded ReAct tool-calling loop
            while step_counter < budget:
                completion = await self._call_chat(messages=messages, tools=openai_tools)
                if completion.usage:
                    total_in_tokens += completion.usage.prompt_tokens or 0
                    total_out_tokens += completion.usage.completion_tokens or 0

                msg = completion.choices[0].message
                tool_calls = msg.tool_calls or []

                if not tool_calls:
                    final_raw_text = msg.content or ""
                    messages.append({"role": "assistant", "content": final_raw_text})
                    break

                messages.append(_serialize_assistant_message(msg, tool_calls))

                for tc in tool_calls:
                    if step_counter >= budget:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.function.name,
                                "content": json.dumps(
                                    {"error": f"Step budget ({budget}) exhausted; synthesize final answer now."}
                                ),
                            }
                        )
                        continue

                    step_counter += 1
                    tool_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"

                    try:
                        parsed_args = json.loads(raw_args)
                        if not isinstance(parsed_args, dict):
                            raise ValueError("Tool arguments must be a JSON object.")
                    except (json.JSONDecodeError, ValueError) as exc:
                        err_msg = f"Invalid JSON arguments for {tool_name}: {exc}"
                        steps.append(
                            ToolTraceStep(
                                step=step_counter,
                                tool_name=tool_name,
                                arguments={"_raw": raw_args},
                                succeeded=False,
                                latency_ms=0.0,
                                output_preview=err_msg,
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tool_name,
                                "content": json.dumps({"error": err_msg}),
                            }
                        )
                        continue

                    # Loop detection: prevent identical repeated tool invocations
                    sig = json.dumps({"tool": tool_name, "args": parsed_args}, sort_keys=True)
                    if sig in seen_signatures:
                        dup_msg = (
                            f"Duplicate call blocked: `{tool_name}` was already called with identical arguments. "
                            "Use existing results or refine your query."
                        )
                        steps.append(
                            ToolTraceStep(
                                step=step_counter,
                                tool_name=tool_name,
                                arguments=parsed_args,
                                succeeded=False,
                                latency_ms=0.0,
                                output_preview=dup_msg,
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tool_name,
                                "content": json.dumps({"error": dup_msg}),
                            }
                        )
                        continue
                    seen_signatures.add(sig)

                    # Execute MCP tool
                    t_tool = time.perf_counter()
                    try:
                        mcp_res = await mcp_client.call_tool(tool_name, parsed_args)
                        tool_ms = round((time.perf_counter() - t_tool) * 1000, 2)
                        payload_text = _extract_mcp_text(mcp_res)
                        succeeded = not mcp_res.is_error

                        if (
                            succeeded
                            and tool_name == "run_readonly_sql"
                            and isinstance(mcp_res.structured_content, dict)
                        ):
                            try:
                                qr = SQLQueryResult.model_validate(mcp_res.structured_content)
                                sql_results.append(qr)
                                if qr.executed_sql not in executed_sqls:
                                    executed_sqls.append(qr.executed_sql)
                            except ValidationError:
                                pass
                    except Exception as exc:
                        tool_ms = round((time.perf_counter() - t_tool) * 1000, 2)
                        succeeded = False
                        payload_text = json.dumps({"error": str(exc)})

                    steps.append(
                        ToolTraceStep(
                            step=step_counter,
                            tool_name=tool_name,
                            arguments=parsed_args,
                            succeeded=succeeded,
                            latency_ms=tool_ms,
                            output_preview=_truncate_preview(payload_text),
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tool_name,
                            "content": payload_text[:12000],
                        }
                    )

            # 4. Parse final AgentAnswer (fast path if valid JSON; structured fallback otherwise)
            answer: AgentAnswer | None = None
            if final_raw_text:
                try:
                    answer = AgentAnswer.model_validate_json(_strip_json_fences(final_raw_text))
                except (ValidationError, ValueError):
                    answer = None

            if answer is None:
                parsed_completion = await self._synthesize_structured_answer(messages)
                if parsed_completion.usage:
                    total_in_tokens += parsed_completion.usage.prompt_tokens or 0
                    total_out_tokens += parsed_completion.usage.completion_tokens or 0

                parsed_msg = parsed_completion.choices[0].message
                if parsed_msg.parsed is not None:
                    answer = AgentAnswer.model_validate(parsed_msg.parsed)
                else:
                    answer = AgentAnswer.model_validate_json(
                        _strip_json_fences(parsed_msg.content or "{}")
                    )

            # 5. Deterministic SQL provenance guard: always record exact verified SQL executed
            answer.sql_queries_used = executed_sqls
            if step_counter >= budget and final_raw_text is None:
                budget_note = f"Reached max tool step budget ({budget}); answer synthesized from collected data."
                if budget_note not in answer.caveats:
                    answer.caveats.append(budget_note)

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return AgentRunResponse(
            question=question,
            answer=answer,
            steps=steps,
            sql_results=sql_results,
            total_steps=len(steps),
            total_latency_ms=total_ms,
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
            estimated_cost_usd=_estimate_cost(self.model, total_in_tokens, total_out_tokens),
        )