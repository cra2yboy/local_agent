"""本地 Agent 运行时共用的数据结构。

集中定义消息、工具调用、工具结果和运行事件，供 CLI 与后续 WebUI 后端共同复用。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
import json


Role = Literal["system", "user", "assistant", "tool"]


def utc_now() -> str:
    """返回 UTC 时间字符串，用于会话和事件记录。"""

    return datetime.now(timezone.utc).isoformat()


@dataclass
class ToolCall:
    """模型请求执行工具时产生的一次工具调用。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    """一条可以发送给模型或保存到会话中的消息。"""

    role: Role
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning_content: str | None = None

    def to_openai(self, *, include_reasoning: bool = False) -> dict[str, Any]:
        """把内部消息转换为 OpenAI 兼容接口所需的字典格式。"""

        payload: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            payload["content"] = self.content
        elif self.tool_calls:
            payload["content"] = ""
        if include_reasoning and self.reasoning_content:
            payload["reasoning_content"] = self.reasoning_content
        if self.name:
            payload["name"] = self.name
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in self.tool_calls
            ]
        return payload

    @classmethod
    def from_openai(cls, payload: dict[str, Any]) -> "Message":
        """把模型 API 返回的消息转换为内部的 Message 对象。"""

        raw_calls = payload.get("tool_calls") or []
        calls: list[ToolCall] = []
        for index, raw_call in enumerate(raw_calls):
            function = raw_call.get("function", raw_call)
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"工具 {function.get('name', '<unknown>')} 的参数不是有效 JSON"
                    ) from exc
            if not isinstance(arguments, dict):
                raise ValueError("工具参数必须是 JSON 对象")
            calls.append(
                ToolCall(
                    id=raw_call.get("id") or f"call_{index}",
                    name=function.get("name", ""),
                    arguments=arguments,
                )
            )
        reasoning = payload.get("reasoning_content")
        if reasoning is None:
            reasoning = payload.get("reasoning")
        return cls(
            role=payload.get("role", "assistant"),
            content=payload.get("content"),
            name=payload.get("name"),
            tool_call_id=payload.get("tool_call_id"),
            tool_calls=calls,
            reasoning_content=reasoning,
        )


@dataclass
class ToolResult:
    """工具执行后的结果，会作为 tool 消息再次发送给模型。"""

    tool_call_id: str
    name: str
    content: str
    ok: bool = True

    def to_message(self) -> Message:
        """把工具结果转换为模型可继续阅读的 tool 消息。"""

        return Message(
            role="tool",
            content=self.content,
            name=self.name,
            tool_call_id=self.tool_call_id,
        )


@dataclass
class AgentResponse:
    """一次模型请求的完整结果。"""

    message: Message
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRunResult:
    """一次 Agent 运行结束后的摘要结果。"""

    session_id: str
    message: Message
    steps: int
    stopped_reason: str


@dataclass
class AgentEvent:
    """用于持久化和调试的 Agent 运行事件。"""

    type: str
    session_id: str
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        """把事件转换为普通字典，便于日志输出或序列化。"""

        return asdict(self)
