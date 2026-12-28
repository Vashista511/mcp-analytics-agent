from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str
    llm_base_url: str | None = None
    llm_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = 25.0

    duckdb_path: Path = Path("data/analytics.duckdb")
    mcp_server_url: str | None = None
    max_sql_rows: int = 100
    sql_timeout_seconds: float = 5.0
    max_agent_steps: int = 8


settings = Settings()