"""异步非阻塞的模型调用和工具调用主循环。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from .context_manager import ContextManager
from .llm_client import LlamaClient
from .models import AgentEvent, AgentRunResult, Message, ToolCall
from .session_store import SessionStore
from .tool_registry import Tool, ToolRegistry


class AgentLoop:
    """负责协调 Session、上下文、模型和工具的 Agent 主循环。"""

    SUBAGENT_TOOL_NAME = "delegate_subagents"

    def __init__(
        self,
        llm_client: LlamaClient,
        tool_registry: ToolRegistry,
        session_store: SessionStore,
        context_manager: ContextManager | None = None,
        system_prompt: str | None = None,
        max_steps: int = 8,
        max_tokens: int = 2048,
        allow_subagents: bool = True,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = (
            tool_registry
            if allow_subagents
            else tool_registry.clone_without(self.SUBAGENT_TOOL_NAME)
        )
        self.session_store = session_store
        self.context_manager = context_manager or ContextManager()
        self.system_prompt = system_prompt
        self.max_steps = max(1, max_steps)
        self.max_tokens = max(1, max_tokens)
        self.allow_subagents = allow_subagents

    async def run(
        self,
        session_id: str,
        user_text: str,
        *,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        confirm: Callable[[Tool, ToolCall], bool] | None = None,
    ) -> AgentRunResult:
        """执行一次用户请求，直到模型给出回答或达到最大步骤数。"""

        self.session_store.create_session(session_id)
        user_message = Message(role="user", content=user_text)
        self.session_store.append_message(session_id, user_message)
        self.session_store.append_event(
            AgentEvent("user_message", session_id, {"content": user_text})
        )

        for step in range(1, self.max_steps + 1):
            messages = self.session_store.load_messages(session_id)
            if self.system_prompt and (not messages or messages[0].role != "system"):
                messages.insert(0, Message(role="system", content=self.system_prompt))
            context = self.context_manager.build(messages)
            schemas = self.tool_registry.schemas()

            # 把同步 urllib 请求放到线程池，避免阻塞异步事件循环（适配并发子代理和后续 WebUI）。
            response = await asyncio.to_thread(
                self.llm_client.chat,
                context,
                schemas,
                max_tokens=self.max_tokens,
                stream=True,
                on_token=on_token,
                on_reasoning=on_reasoning,
            )
            self.session_store.append_message(session_id, response.message)
            self.session_store.append_event(
                AgentEvent(
                    "assistant_message",
                    session_id,
                    {
                        "step": step,
                        "finish_reason": response.finish_reason,
                        "usage": response.usage,
                        "has_reasoning": bool(response.message.reasoning_content),
                    },
                )
            )

            if not response.message.tool_calls:
                return AgentRunResult(session_id, response.message, step, "completed")

            for call in response.message.tool_calls:
                self.session_store.append_event(
                    AgentEvent(
                        "tool_call",
                        session_id,
                        {"name": call.name, "arguments": call.arguments},
                    )
                )
                result = await self.tool_registry.execute(call, confirm=confirm)
                self.session_store.append_message(session_id, result.to_message())
                self.session_store.append_event(
                    AgentEvent(
                        "tool_result",
                        session_id,
                        {"name": result.name, "ok": result.ok},
                    )
                )

        message = Message(role="assistant", content="达到 Agent 最大步骤数，任务已停止。")
        return AgentRunResult(session_id, message, self.max_steps, "max_steps")
