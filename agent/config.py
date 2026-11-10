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
    # 默认后端是 OpenViking；mem0/pg 只保留为旧数据只读导出与回滚对照，不参与新写入。
    memory_backend: Literal["openviking", "mem0", "pg"] = "openviking"
    memory_project: str = ""
    #: 旧 mem0 库（可选依赖 `.[legacy-mem0]`），仅用于只读导出。
    mem0_database_url: str = "postgresql://aca:aca@localhost:5433/aca_mem0"
    mem0_collection: str = "memories"

    # --- OpenViking 长期记忆 ------------------------------------------------
    openviking_url: str = "http://127.0.0.1:1933"
    openviking_api_key: str = ""
    openviking_account: str = ""
    openviking_user: str = ""
    memory_request_timeout_s: float = Field(default=5.0, gt=0)
    memory_recall_k: int = Field(default=4, gt=0)
    memory_recall_tokens: int = Field(default=800, gt=0)
    #: `find` 命中的最低分；0 表示不设阈值（本机小模型下分数区间重叠，见验收报告）。
    memory_recall_min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    #: 命中必须与查询有至少一个关键词/技术实体交集，避免"无阈值 top-k"误注入。
    memory_recall_lexical_anchor: bool = True
    #: 兜底扫描上限；设计容量边界是单项目 ≤1000 条，超出部分需要语义索引。
    memory_recall_scan_limit: int = Field(default=200, gt=0)
    #: 自动提取触发方式：`run_end` 在运行结束的完成门批量触发；`explicit` 只保留显式通道。
    #: 默认 `explicit`：原生 extraction 关闭的运行时验证（发布门）通过前，不默认开启自动
    #: 候选捕获；部署者确认后再设置 ACA_MEMORY_CAPTURE_MODE=run_end。
    memory_capture_mode: Literal["run_end", "explicit"] = "explicit"
    #: 单次提取窗口的事件上限；超出按相邻范围拆批，不丢最后一个事件。
    memory_max_events: int = Field(default=20, gt=0)
    memory_trace_retention_days: int = Field(default=30, gt=0)
    #: 只放幂等操作结果、墓碑与 scope 映射；绝不放事实正文。
    memory_state_path: Path = Path("./traces/memory-openviking.sqlite3")

    # --- 预算 --------------------------------------------------------------
    max_iterations: int = Field(default=24, gt=0)
    max_replans: int = Field(default=3, ge=0)
    step_timeout: int = 120
    task_timeout: int = 900
    max_judgements: int = 6
    no_progress_rounds: int = 4
    oscillation_rounds: int = 3
    failure_history_limit: int = Field(default=20, gt=0)
    repeated_failure_threshold: int = Field(default=2, gt=0)
    recovery_correction_budget: int = Field(default=2, gt=0)
    recovery_execution_budget: int = Field(default=2, gt=0)
    max_call_attempt_scopes: int = Field(default=100, gt=0)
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
    def effective_memory_state_path(self) -> Path:
        """显式配置优先；否则跟随 trace_dir，避免在仓库根落下相对路径文件。"""
        if "memory_state_path" in self.model_fields_set:
            return Path(self.memory_state_path)
        return Path(self.trace_dir) / "memory-openviking.sqlite3"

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
