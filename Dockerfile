FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install locked production dependencies first for Docker layer caching
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy source and eval results
COPY src ./src
COPY evals ./evals
RUN uv sync --frozen --no-dev

EXPOSE 8000 8001

CMD ["uv", "run", "--no-sync", "uvicorn", "mcp_analytics_agent.api.main:app", "--host", "0.0.0.0", "--port", "8000"]