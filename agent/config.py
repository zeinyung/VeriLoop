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


def _default_trace_dir() -> Path:
    return Path.home() / ".aca" / "runtime"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="ACA_", extra="ignore", case_sensitive=False
    )

    # --- 大语言模型 --------------------------------------------------------
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY", repr=False)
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
    memory_project: str = ""

    # --- OpenViking 长期记忆 ------------------------------------------------
    openviking_url: str = "http://127.0.0.1:1933"
    openviking_api_key: str = ""
    openviking_account: str = ""
    openviking_user: str = ""
    memory_request_timeout_s: float = Field(default=5.0, gt=0)
    memory_recall_k: int = Field(default=4, gt=0)
    memory_recall_tokens: int = Field(default=800, gt=0)
    #: `find` is vector-only; `search_list` lets OpenViking use its configured reranker.
    memory_retrieval_mode: Literal["find", "search_list"] = "find"
    #: `find` 命中的最低分；0 表示不设阈值（本机小模型下分数区间重叠，见验收报告）。
    memory_recall_min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    #: 命中必须与查询有至少一个关键词/技术实体交集，避免"无阈值 top-k"误注入。
    memory_recall_lexical_anchor: bool = True
    #: Staged migration: native session extraction requires a configured OpenViking VLM
    #: and a validated custom-schema server image before this can be enabled.
    memory_native_sessions: bool = False
    #: 自动提取触发方式：`run_end` 在运行结束的完成门批量触发；`explicit` 只保留显式通道。
    #: 默认 `explicit`：原生 extraction 关闭的运行时验证（发布门）通过前，不默认开启自动
    #: 候选捕获；部署者确认后再设置 ACA_MEMORY_CAPTURE_MODE=run_end。
    memory_capture_mode: Literal["run_end", "explicit"] = "explicit"
    #: 单次提取窗口的事件上限；超出按相邻范围拆批，不丢最后一个事件。
    memory_max_events: int = Field(default=20, gt=0)
    memory_trace_retention_days: int = Field(default=30, gt=0)
    #: 只放幂等操作结果、墓碑与 scope 映射；绝不放事实正文。
    memory_state_path: Path = Field(
        default_factory=lambda: _default_trace_dir() / "memory-openviking.sqlite3"
    )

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

    # --- 消融开关（evidence_gate 仅由评测入口读取；普通 Agent.run 始终开启） ---
    evidence_gate: bool = True
    event_replanning: bool = True

    # --- 上下文预算 --------------------------------------------------------
    context_window: int = Field(default=128_000, gt=0)
    context_counting: Literal["official", "approximate"] = "official"
    context_tokenizer_dir: Path = Field(
        default_factory=lambda: Path.home() / ".aca" / "tokenizers" / "v41"
    )
    context_safety_tokens: int = Field(default=2048, ge=0)
    context_output_threshold: int = Field(default=4000, gt=0)
    context_archive_enabled: bool = True
    context_output_preview_tokens: int = Field(default=1024, gt=0)
    context_archive_file_bytes: int = Field(default=16 * 1024 * 1024, gt=0)
    context_archive_run_bytes: int = Field(default=256 * 1024 * 1024, gt=0)
    context_compaction: bool = False
    context_trigger_ratio: float = Field(default=0.75, gt=0, lt=1)
    context_target_ratio: float = Field(default=0.55, gt=0, lt=1)
    context_summary_max_tokens: int = Field(default=4000, gt=0)
    context_compaction_max_calls: int = Field(default=4, ge=1, le=8)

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
    trace_dir: Path = Field(default_factory=_default_trace_dir)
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

    def assert_trusted_paths_outside_workspace(self, workspace: str | Path) -> None:
        """Reject configurations that let workspace tools reach trusted run state."""
        root = Path(workspace).expanduser().resolve()
        for name, directory in (
            ("ACA_TRACE_DIR", self.trace_dir),
            ("ACA_MEMORY_STATE_PATH", self.effective_memory_state_path.parent),
        ):
            trusted = directory.expanduser().resolve()
            if trusted.is_relative_to(root) or root.is_relative_to(trusted):
                raise ValueError(
                    f"{name} directory {trusted} overlaps workspace {root}; "
                    "configure trusted runtime data outside the workspace"
                )

    @property
    def effective_allowed_workspace_roots(self) -> list[Path]:
        """The default follows workspace_root, including when that root is overridden."""
        return self.allowed_workspace_roots or [self.workspace_root]

    @model_validator(mode="after")
    def _complete_prices(self) -> Settings:
        if self.context_target_ratio >= self.context_trigger_ratio:
            raise ValueError("context target ratio must be below trigger ratio")
        self.trace_dir = self.trace_dir.expanduser().resolve()
        if "memory_state_path" in self.model_fields_set:
            self.memory_state_path = self.memory_state_path.expanduser().resolve()
        prices = (self.input_price, self.output_price, self.cache_price)
        if any(p is not None for p in prices) and not all(p is not None for p in prices):
            raise ValueError(
                "ACA_INPUT_PRICE, ACA_OUTPUT_PRICE and ACA_CACHE_PRICE must be set together"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
