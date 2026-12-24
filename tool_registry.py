"""工具注册、基础 JSON Schema 校验和工具执行。"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable

from .models import ToolCall, ToolResult


class ToolValidationError(ValueError):
    """工具调用与声明的参数结构不匹配时抛出的异常。"""


@dataclass
class Tool:
    """一个可被 Agent 调用的工具定义。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    requires_confirmation: bool = False

    def schema(self) -> dict[str, Any]:
        """生成发送给模型的 OpenAI function tool schema。"""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """维护工具列表，并统一完成校验、确认和执行。"""

    def __init__(self) -> None:
        # 使用工具名作为键，保证同一个名称不会被重复注册。
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """注册一个工具。"""

        if tool.name in self._tools:
            raise ValueError(f"工具已注册: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        """按名称获取工具，找不到时转换为明确的校验错误。"""

        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolValidationError(f"未知工具: {name}") from exc

    def schemas(self) -> list[dict[str, Any]]:
        """返回所有工具的模型可读定义。"""

        return [tool.schema() for tool in self._tools.values()]

    def clone_without(self, *names: str) -> "ToolRegistry":
        """复制工具注册表，并排除指定名称的工具。"""

        # 子代理默认不能再次创建子代理，避免递归扩散占满模型服务。
        excluded = set(names)
        cloned = ToolRegistry()
        for name, tool in self._tools.items():
            if name not in excluded:
                cloned._tools[name] = tool
        return cloned

    async def execute(
        self,
        call: ToolCall,
        *,
        confirm: Callable[[Tool, ToolCall], bool] | None = None,
    ) -> ToolResult:
        """校验并执行一次工具调用。

        对写文件和执行命令等高风险工具，requires_confirmation 会要求
        上层提供 confirm 回调。没有明确批准时，工具调用会被拒绝。
        """

        try:
            tool = self.get(call.name)
            self._validate(tool, call.arguments)
            if tool.requires_confirmation:
                # 没有确认回调时按拒绝处理，避免 Agent 自动执行危险操作。
                approved = bool(confirm and confirm(tool, call))
                if not approved:
                    return ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        content="工具调用被用户拒绝",
                        ok=False,
                    )
            value = tool.handler(**call.arguments)
            if inspect.isawaitable(value):
                # 允许工具实现为 async 函数，保持同步工具和异步工具接口统一。
                value = await value
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False, default=str)
            return ToolResult(call.id, call.name, value, ok=True)
        except Exception as exc:
            return ToolResult(call.id, call.name, f"工具执行失败: {exc}", ok=False)

    def _validate(self, tool: Tool, arguments: dict[str, Any]) -> None:
        """执行当前版本需要的基础 JSON Schema 校验。"""

        schema = tool.parameters or {}
        if schema.get("type") not in (None, "object"):
            raise ToolValidationError(f"工具 {tool.name} 的顶层参数必须是 object")
        if not isinstance(arguments, dict):
            raise ToolValidationError("工具参数必须是 JSON 对象")
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in arguments:
                raise ToolValidationError(f"缺少参数: {name}")
        for name, value in arguments.items():
            expected = properties.get(name, {}).get("type")
            if expected and not self._matches_type(value, expected):
                raise ToolValidationError(f"参数 {name} 应为 {expected}")

    @staticmethod
    def _matches_type(value: Any, expected: str) -> bool:
        """判断 Python 值是否符合工具 schema 中声明的基础类型。"""

        checks = {
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
        }
        return checks.get(expected, lambda _: True)(value)
