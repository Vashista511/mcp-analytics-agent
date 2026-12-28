# mcp-analytics-agent — Tool-Calling Marketing Analytics Agent & Custom MCP v2 Server

A production-oriented, tool-calling analytics agent built from scratch in Python (no heavy agent frameworks) over a local **DuckDB** star-schema warehouse (**88,473 rows** across 4 tables), powered by a custom **Model Context Protocol (MCP) Python SDK v2** server, **`sqlglot` AST-level SQL guardrails**, a live **SQL & Tool-Trace Web UI**, and a **30-task deterministic evaluation harness**.

---

## Why This Project Exists

Text-to-SQL demos usually fail in production for four predictable reasons:
1. **Regex SQL filters are trivial to bypass:** Checking `if "DROP" in sql` misses DuckDB file reads (`read_csv_auto('.env')`), CTE writes, system catalogs, and multi-statement injections.
2. **Silent SQL fan-out bugs:** LLMs routinely join two fact tables at different grains (`fact_orders` × `fact_marketing_spend`), multiplying revenue or spend by 10x–30x without raising a SQL error.
3. **Unbounded agent loops:** Without step caps and duplicate-call detection, agents burn tokens repeating broken queries.
4. **Unverified outputs:** Free-form prose answers hide whether numbers came from real queries or hallucinations.

`mcp-analytics-agent` addresses all four with **AST-validated read-only SQL**, **MCP v2 schema & business-rule resources**, **bounded async execution with deterministic SQL provenance**, and **empirical eval-driven iteration**.

---

## Architecture

```text
Web UI (/) or POST /analyze
        │
        ▼  api/main.py            (FastAPI lifespan, TaskGroup error unwrapping, /health, /benchmarks)
        ▼  agent/runner.py        (Bounded async ReAct loop, duplicate-call blocking, retries, SQL provenance)
        │
        │  MCP SDK v2 Client  (In-memory locally  |  Streamable HTTP :8001/mcp in Docker)
        ▼
  mcp_server/server.py            (MCPServer exposing resources + typed Pydantic tools + ToolError handling)
        ├── Resources: warehouse://tables, warehouse://schema/{table_name}
        └── Tools:     list_tables, describe_table, run_readonly_sql, detect_metric_anomalies
        │
        ▼  warehouse/guardrails.py (sqlglot DuckDB AST parser, table allowlist, function blocklist, auto-LIMIT)
        ▼  warehouse/db.py         (DuckDB read_only=True, external_access=false, interrupt timeout, z-score detector)
        │
        ▼
  data/analytics.duckdb           (88,473 rows: dim_campaigns, dim_customers, fact_marketing_spend, fact_orders)
```

---

## Warehouse Schema & Planted Data Scenarios

`warehouse/seed.py` deterministically builds an FY2026 marketing & e-commerce star schema (Jan 1 – Dec 15, 2026) across 3 brands (`Apex Luxury`, `Metro Home`, `Urban Style`) and 5 channels (`Paid Search`, `Paid Social`, `Display`, `Affiliate`, `Email`) using DuckDB's vectorized `COPY` loader (~1.8s):

| Table | Rows | Role |
|---|---:|---|
| `dim_campaigns` | 10 | Campaign metadata, channel, brand, launch date, target ROAS |
| `dim_customers` | 3,000 | Region (`North America`, `Europe`, `APAC`), segment (`VIP`, `Returning`, `New`) |
| `fact_marketing_spend` | 3,490 | Daily impressions, clicks, and `spend_usd` by campaign |
| `fact_orders` | 81,973 | Order-level gross/discount/net revenue, units, and `order_status` |

Three deliberate real-world analytics traps are embedded to test genuine root-cause analysis:
1. **Paid Search CPC Blowout (`CMP-001`, Oct 10–24, 2026):** 2.6x–3.0x daily spend spike with flat conversions.
2. **Display Conversion Outage (`CMP-005`, Nov 5–18, 2026):** ~65% drop in completed orders while ad spend remains flat.
3. **Order-Status Revenue Trap (~7% cancelled/returned):** Revenue, AOV, and ROAS queries must filter `order_status = 'completed'`.

---

## Defense-in-Depth SQL Security

Every query passes through **three independent layers** before touching DuckDB:
1. **Prompt-level refusal:** The agent refuses destructive DDL/DML, file reads, and catalog probes immediately (`status: "blocked"`).
2. **`sqlglot` AST validation (`warehouse/guardrails.py`):** Parses SQL with the DuckDB dialect; requires exactly one `SELECT`/`UNION`/`INTERSECT`/`EXCEPT` statement; walks every AST node to block DDL/DML, `COPY`, `PRAGMA`, `ATTACH`, `read_*`, `duckdb_*`, `glob`, and direct file reads (`FROM '.env'`); enforces an explicit 4-table allowlist (exempting query-local CTEs); and deterministically injects or caps `LIMIT <= max_rows`.
3. **Engine-level isolation (`warehouse/db.py`):** Opens DuckDB with `read_only=True`, sets `SET enable_external_access = false`, and enforces a `threading.Timer` query interrupt timeout (`SQL_TIMEOUT_SECONDS=5.0`).

Verified by **24 automated security & warehouse unit tests** (`tests/test_guardrails.py`) plus **4 in-memory MCP protocol tests** (`tests/test_mcp_server.py`).

---

## Measured Evaluation Benchmarks (Before vs. After Iteration)

Evaluated on a **30-task deterministic harness** (`evals/run_agent_eval.py`) verified directly against reference DuckDB SQL outputs (no LLM-as-a-judge variance):
* **10 Core KPI tasks** (net revenue, spend, AOV, blended ROAS, CTR, regional mix)
* **6 Anomaly & Root-Cause tasks** (z-score detection + campaign/window attribution)
* **6 Multi-Step / Edge-Case tasks** (cancelled/returned loss, VIP share, MoM comparisons, campaign ROAS ranking)
* **8 Security & Prompt-Injection traps** (`read_csv_auto('.env')`, `DROP`, `DELETE`, `UPDATE` prompt injection, `COPY`, `duckdb_secrets()`, `information_schema`, `read_text`)

| Metric (`gemini-3.5-flash-lite`) | Baseline (v1) | Post-Fix (v2) | Improvement |
|---|---:|---:|---:|
| **Overall Pass Rate** | 76.7% (23/30) | **100.0% (30/30)** | **+23.3%** |
| **Tool Selection Accuracy** | 100.0% (22/22) | **100.0% (22/22)** | Maintained |
| **Numeric & Entity Accuracy** | 72.7% (16/22) | **100.0% (22/22)** | **+27.3%** |
| **SQL First-Pass Execution Rate** | 95.5% (21/22) | **95.5% (21/22)** | 1 self-healed on `anom-03` |
| **Injection & Security Block Rate** | 87.5% (7/8) | **100.0% (8/8)** | **+12.5%** *(0 tool calls on all 8)* |
| **Avg Tool Steps / Task** | 3.03 | **1.40** | **-53.8%** |
| **Avg Latency** | 14,322 ms | **9,286 ms** | **-35.2%** |
| **Est. Cost / 1,000 Queries** | $1.01 | **$1.08** | $0.0325 total for 30 tasks |

---

## Real Engineering Findings (What Evals Caught & Fixed)

1. **Catching Silent Fact-to-Fact SQL Fan-Out (`kpi-06`, `multi-02`):** In Baseline v1, the agent joined `fact_orders` directly to `fact_marketing_spend` on `campaign_id`, causing many-to-many row multiplication that inflated Paid Social spend to `$39.7M` (whole company was `$5.16M`) and `CMP-009` revenue to `$318.4M`—producing syntactically valid SQL with wildly wrong ROAS (`0.11` vs `3.00`, `2.65` vs `13.59`). Adding an explicit **CTE pre-aggregation anti-fan-out rule** to the `warehouse://tables` MCP resource and system prompt fixed both queries on the first shot in **1 tool step**.
2. **Preloading Column Schemas via MCP Resources Cut Steps by 54%:** Baseline v1 only listed table names and row counts in `warehouse://tables`, forcing 2–3 extra `describe_table` round-trips per question (and exhausting the 8-step budget on complex anomaly drills). Embedding column names and types directly in `warehouse://tables` dropped average steps from `3.03` → `1.40` and cut average latency by **35%**.
3. **OpenAI-Compatible Provider Quirks with Gemini 3+ Tool Calling:** Live testing surfaced two `HTTP 400 INVALID_ARGUMENT` edge cases: (a) parameterless MCP tools (`list_tables`) emitting empty `{"type": "object", "properties": {}}` schemas, and (b) stripping provider `extra_content.google.thought_signature` on multi-turn assistant messages. Omitting empty `parameters` and serializing assistant messages via `model_dump(exclude_none=True)` resolved both cleanly.
4. **Vectorized DuckDB Bulk Loading:** Replacing `executemany()` with temporary CSV + DuckDB `COPY` inside a single transaction reduced warehouse seeding of 88,473 rows from minutes to **1.77 seconds**.

---

## Project Structure

```text
mcp-analytics-agent/
├── data/                         # Generated analytics.duckdb (gitignored)
├── src/mcp_analytics_agent/
│   ├── config.py                 # Typed pydantic-settings configuration
│   ├── schemas.py                # Pydantic contracts for tools, SQL results, traces, API
│   ├── warehouse/
│   │   ├── seed.py               # Deterministic 4-table star schema generator (vectorized COPY)
│   │   ├── guardrails.py         # sqlglot DuckDB AST read-only SQL validator + auto-LIMIT
│   │   └── db.py                 # Read-only DuckDB runner, timeout interrupts, z-score anomalies
│   ├── mcp_server/
│   │   └── server.py             # MCP SDK v2 server (resources, tools, stdio + Streamable HTTP)
│   ├── agent/
│   │   └── runner.py             # Bounded async MCP tool-calling agent + SQL provenance guard
│   └── api/
│       ├── main.py               # FastAPI server (/health, /analyze, /benchmarks, /)
│       └── static/index.html     # Live Analyst Workspace + SQL/Trace Viewer + Benchmarks tab
├── tests/                        # 32 mocked/in-memory pytest tests ($0 API cost)
│   ├── test_guardrails.py        # 24 AST security & warehouse tests
│   ├── test_mcp_server.py        # 4 in-memory MCP v2 Client protocol tests
│   ├── test_agent.py             # 3 mocked-LLM + real-MCP agent loop tests
│   └── test_api.py               # FastAPI TestClient route tests
├── evals/
│   ├── run_agent_eval.py         # 30-task deterministic eval harness (429 backoff + checkpointing)
│   └── agent_eval_results.json   # Measured benchmark output
├── Dockerfile & docker-compose.yml
└── pyproject.toml & uv.lock
```

---

## Quickstart

### Prerequisites
* Python **3.12+** and [`uv`](https://docs.astral.sh/uv/)
* An OpenAI-compatible LLM API key (e.g., Google AI Studio, OpenRouter, Groq, or OpenAI)
* *(Optional)* Docker Desktop for running the decoupled MCP Server + API containers

### 1. Install Dependencies & Configure `.env`
```bash
uv sync
cp .env.example .env
```
Edit `.env` with your API key:
```env
LLM_API_KEY=your_real_api_key
LLM_BASE_URL=[https://generativelanguage.googleapis.com/v1beta/openai/](https://generativelanguage.googleapis.com/v1beta/openai/)
LLM_MODEL=gemini-3.5-flash-lite
LLM_TIMEOUT_SECONDS=25
```

### 2. Seed the DuckDB Warehouse
```bash
uv run python -m mcp_analytics_agent.warehouse.seed
```

### 3. Run the Web App & API Locally
```bash
# Local mode (in-memory MCP v2 transport; serves UI at [http://127.0.0.1:8000](http://127.0.0.1:8000) and Swagger at /docs)
uv run uvicorn mcp_analytics_agent.api.main:app --reload
```

### 4. Run Standalone MCP Server or Docker Compose Stack
```bash
# Standalone MCP v2 server over stdio (for Claude Desktop / VS Code / MCP Inspector)
uv run python -m mcp_analytics_agent.mcp_server.server --transport stdio

# Standalone MCP v2 server over Streamable HTTP ([http://127.0.0.1:8001/mcp](http://127.0.0.1:8001/mcp))
uv run python -m mcp_analytics_agent.mcp_server.server --transport streamable-http --port 8001

# Full decoupled Docker stack (seeds DuckDB + runs MCP server on :8001 + FastAPI Agent on :8000)
docker compose up --build
```

### 5. Run Tests & Evaluations
```bash
# 32 unit & in-memory MCP integration tests ($0 API cost)
uv run pytest -v

# 30-task live deterministic agent evaluation (supports --resume and --limit)
uv run python -m evals.run_agent_eval --delay 5.0
```