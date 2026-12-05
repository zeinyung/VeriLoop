"""异常层次结构。Agent 主动抛出的所有异常都继承自 AcaError。"""

from agent.types import Recoverability


class AcaError(Exception):
    """Agent 所有异常的基类。"""


class ConfigError(AcaError):
    """配置缺失或相互矛盾。"""


class TokenizerError(ConfigError):
    """Pinned token counting resources or request format are unavailable."""


class BudgetExceeded(AcaError):
    """运行达到迭代、时间或费用上限。"""


class ContextBudgetError(AcaError):
    """模型输入按当前估算口径无法装入配置的上下文窗口。"""

    def __init__(
        self, message: str, *, reason_code: str = "context_limit", required: int | None = None
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.required = required


class ToolError(AcaError):
    """工具以模型可见且可恢复的方式执行失败。"""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "tool_error",
        recoverability: Recoverability = "change_approach",
        source: str = "tool",
        execution_attempted: bool = True,
        counts_toward_streak: bool = True,
        stable_fields: object | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.recoverability = recoverability
        self.source = source
        self.execution_attempted = execution_attempted
        self.counts_toward_streak = counts_toward_streak
        self.stable_fields = stable_fields


class StaleIndexError(ToolError):
    """All matching index entries are stale; callers must not use their content."""


class SandboxViolation(ToolError):
    """工具尝试访问工作区之外的内容。"""


class LLMError(AcaError):
    """模型供应商调用在重试后仍然失败。"""


class ProviderContextOverflow(LLMError):
    """Provider explicitly rejected request capacity; distinct from local refusal."""


class StructuredOutputError(LLMError):
    """模型连续返回不符合约定 Schema 的结构化结果。"""

    def __init__(self, schema_name: str, attempts: int, issues: list[str]) -> None:
        self.schema_name = schema_name
        self.attempts = attempts
        self.issues = issues
        detail = "; ".join(issues) if issues else "unknown validation error"
        super().__init__(
            f"structured output {schema_name!r} remained invalid after "
            f"{attempts} attempts: {detail}"
        )


class StoreError(AcaError):
    """向量存储不可访问，或返回了无法使用的结果。"""
