"""将现有工具注册表适配为 LangChain 工具，不复制文件、命令和记忆实现。"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from agent.tools.registry import ToolContext, ToolRegistry
from agent.types import ToolCall


def build_langchain_tools(
    registry: ToolRegistry, ctx: ToolContext, names: list[str]
) -> list[BaseTool]:
    """运行级闭包注入资源；模型只能看到 Pydantic 定义的业务参数。"""
    tools: list[BaseTool] = []
    for name in names:
        spec = registry.get(name)

        def adapt(tool_name: str):
            def execute(**kwargs: Any) -> tuple[str, dict[str, Any]]:
                result = registry.invoke(ToolCall(name=tool_name, arguments=kwargs), ctx)
                # artifact 保留结构化状态，后续根据真正的 tool_call_id 关联结果。
                return result.truncated(), result.model_dump()

            return execute

        tools.append(
            StructuredTool.from_function(
                func=adapt(name),
                name=spec.name,
                description=spec.description,
                args_schema=spec.args_model,
                response_format="content_and_artifact",
            )
        )
    return tools
