"""运行时配置。

所有配置只从环境变量（或本地 .env）读取一次，随后显式向下传递，
因此测试可以直接构造 Settings 对象，而不必修改 os.environ。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="ACA_", extra="ignore", case_sensitive=False
    )

    # --- 大语言模型 --------------------------------------------------------
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    model: str = "claude-sonnet-5"
    planner_model: str = "claude-opus-5"
    max_tokens: int = 4096
    temperature: float = 0.0
    llm_max_retries: int = 4

    # --- 向量嵌入 ----------------------------------------------------------
    embedding_provider: Literal["voyage", "hashing", "tei"] = "tei"
    embedding_base_url: str = "http://localhost:8081/v1"
    embedding_model: str = "bge-large-zh-v1.5"
    embedding_dim: int = Field(default=1024, gt=0)
    voyage_api_key: str = Field(default="", alias="VOYAGE_API_KEY")

    # --- 存储 --------------------------------------------------------------
    database_url: str = "postgresql://aca:aca@localhost:5433/aca"
    memory_backend: Literal["mem0", "pg"] = "mem0"
    mem0_database_url: str = "postgresql://aca:aca@localhost:5433/aca_mem0"
    mem0_collection: str = "memories"

    # --- 预算 --------------------------------------------------------------
    max_iterations: int = 24
    max_replans: int = 3
    step_timeout: int = 120
    task_timeout: int = 900
    max_judgements: int = 6
    no_progress_rounds: int = 4
    oscillation_rounds: int = 3
    usd_budget: float = 1.50

    # --- 沙箱 --------------------------------------------------------------
    workspace_root: Path = Path("./workspaces")
    sandbox: Literal["docker", "local"] = "docker"
    sandbox_image: str = "aca-sandbox:latest"
    allowed_workspace_roots: list[Path] = Field(default_factory=lambda: [Path("./workspaces")])
    api_token: str = ""
    shell_timeout: int = 60
    max_file_bytes: int = 512_000

    # --- 检索 --------------------------------------------------------------
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.25
    chunk_tokens: int = 400
    chunk_overlap: int = 60

    # --- 可观测性 ----------------------------------------------------------
    trace_dir: Path = Path("./traces")
    log_level: str = "INFO"

    @field_validator("temperature")
    @classmethod
    def _sane_temperature(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("temperature must be between 0 and 1")
        return v

    @property
    def has_llm_credentials(self) -> bool:
        return bool(self.anthropic_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
