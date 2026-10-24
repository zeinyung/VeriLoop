"""运行时配置。

所有配置只从环境变量（或本地 .env）读取一次，随后显式向下传递，
因此测试可以直接构造 Settings 对象，而不必修改 os.environ。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="ACA_", extra="ignore", case_sensitive=False
    )

    # --- 大语言模型 --------------------------------------------------------
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    planner_model: str = "deepseek-v4-flash"
    thinking: bool = False
    llm_timeout: int = Field(default=60, gt=0)
    max_tokens: int = Field(default=4096, gt=0)
    temperature: float = 0.0
    llm_max_retries: int = Field(default=4, ge=0)
    # 自定义计费时三个单价必须同时配置，单位为美元/百万 token。
    input_price: float | None = Field(default=None, ge=0)
    output_price: float | None = Field(default=None, ge=0)
    cache_price: float | None = Field(default=None, ge=0)

    # --- 向量嵌入 ----------------------------------------------------------
    embedding_provider: Literal["voyage", "hashing", "tei"] = "tei"
    embedding_base_url: str = "http://localhost:8081/v1"
    embedding_model: str = "bge-large-zh-v1.5"
    embedding_dim: int = Field(default=1024, gt=0)
    voyage_api_key: str = Field(default="", alias="VOYAGE_API_KEY")

    # --- 存储 --------------------------------------------------------------
    database_url: str = "postgresql://aca:aca@localhost:5433/aca"
    memory_backend: Literal["mem0", "pg"] = "mem0"
    memory_project: str = ""
    mem0_database_url: str = "postgresql://aca:aca@localhost:5433/aca_mem0"
    mem0_collection: str = "memories"

    # --- 预算 --------------------------------------------------------------
    max_iterations: int = Field(default=24, gt=0)
    max_replans: int = Field(default=3, ge=0)
    step_timeout: int = 120
    task_timeout: int = 900
    max_judgements: int = 6
    no_progress_rounds: int = 4
    oscillation_rounds: int = 3
    usd_budget: float = Field(default=1.50, ge=0)

    # --- 消融开关（P8-1 的 2×2 因子；默认全开，不影响正常运行） ----------
    evidence_gate: bool = True
    event_replanning: bool = True

    # --- 上下文预算 --------------------------------------------------------
    context_window: int = Field(default=128_000, gt=0)

    # --- 沙箱 --------------------------------------------------------------
    workspace_root: Path = Path("./workspaces")
    sandbox: Literal["docker", "local"] = "docker"
    sandbox_image: str = "aca-sandbox:latest"
    allowed_workspace_roots: list[Path] | None = None
    api_token: str = ""
    shell_timeout: int = 60
    approval_timeout_s: int = Field(default=300, gt=0)
    max_file_bytes: int = 512_000

    # --- 检索 --------------------------------------------------------------
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.25
    retrieval_min_dense: float = 0.50
    retrieval_min_sparse: float = 0.01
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
        return bool(self.deepseek_api_key.strip())

    @property
    def effective_allowed_workspace_roots(self) -> list[Path]:
        """The default follows workspace_root, including when that root is overridden."""
        return self.allowed_workspace_roots or [self.workspace_root]

    @model_validator(mode="after")
    def _complete_prices(self) -> Settings:
        prices = (self.input_price, self.output_price, self.cache_price)
        if any(p is not None for p in prices) and not all(p is not None for p in prices):
            raise ValueError(
                "ACA_INPUT_PRICE, ACA_OUTPUT_PRICE and ACA_CACHE_PRICE must be set together"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
