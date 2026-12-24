"""受限并发的子代理调度器。

子代理与主代理共享同一个 llama-server 和只读工具集，但使用独立会话 ID。
调度器按事件循环懒初始化信号量，避免跨事件循环复用时的兼容性问题。
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Any

from .context_manager import ContextManager
from .llm_client import LlamaClient
from .session_store import SessionStore
from .tool_registry import Tool, ToolRegistry


@dataclass(frozen=True)
class SubagentTask:
    """描述一个需要交给子代理处理的任务。"""

    task: str
    label: str = ""
    context: str = ""
    max_steps: int = 4


class SubagentManager:
    """创建、并发运行并汇总子代理任务。"""

    TOOL_NAME = "delegate_subagents"

    def __init__(
        self,
        llm_client: LlamaClient,
        base_registry: ToolRegistry,
        session_store: SessionStore,
        *,
        max_concurrency: int = 16,
        subagent_context_tokens: int = 65_536,
        max_tokens: int = 2_048,
    ) -> None:
        self.max_concurrency = min(16, max(1, max_concurrency))
        self.subagent_context_tokens = max(1, subagent_context_tokens)
        self.max_tokens = max(1, max_tokens)
        self.llm_client = llm_client
        self.base_registry = base_registry
        self.session_store = session_store
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._loop = loop
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
        return self._semaphore

    def register_tool(self, registry: ToolRegistry) -> None:
        """向主代理注册子代理调度工具。"""

        registry.register(
            Tool(
                name=self.TOOL_NAME,
                description=(
                    "并发启动多个只负责分析和调查的子代理。"
                    "适合把互相独立的代码检查、文档阅读或方案比较拆开并行处理。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "tasks": {
                            "type": "array",
                            "description": "要并发执行的子任务列表，每项包含 task 和可选 label、context、max_steps。",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "task": {"type": "string"},
                                    "label": {"type": "string"},
                                    "context": {"type": "string"},
                                    "max_steps": {"type": "integer"},
                                },
                                "required": ["task"],
                            },
                        }
                    },
                    "required": ["tasks"],
                },
                handler=self.delegate,
            )
        )

    async def delegate(self, tasks: list[dict[str, Any]]) -> str:
        """并发执行一批子任务，并把结构化摘要返回给主代理。"""

        parsed = [self._parse_task(item) for item in tasks]
        if not parsed:
            return json.dumps({"results": [], "message": "没有收到有效子任务"}, ensure_ascii=False)

        results = await asyncio.gather(*(self._run_one(task) for task in parsed))
        return json.dumps({"results": results}, ensure_ascii=False, default=str)

    async def _run_one(self, task: SubagentTask) -> dict[str, Any]:
        """执行单个子代理，并把异常转换为可读的结果对象。"""

        semaphore = self._get_semaphore()
        async with semaphore:
            session_id = f"subagent-{uuid.uuid4().hex}"
            try:
                from .agent_loop import AgentLoop

                child_registry = self.base_registry.clone_without(self.TOOL_NAME)
                child = AgentLoop(
                    llm_client=self.llm_client,
                    tool_registry=child_registry,
                    session_store=self.session_store,
                    context_manager=ContextManager(
                        max_context_tokens=self.subagent_context_tokens,
                        reserve_output_tokens=min(4_096, self.subagent_context_tokens // 8),
                    ),
                    system_prompt=(
                        "你是主 Agent 的子代理。只完成分配的子任务，"
                        "不要再次创建子代理。需要修改文件或执行命令时，"
                        "先说明风险并交由主代理处理。"
                    ),
                    max_steps=task.max_steps,
                    max_tokens=self.max_tokens,
                    allow_subagents=False,
                )
                prompt = task.task
                if task.context:
                    prompt = f"补充上下文：\n{task.context}\n\n具体任务：\n{task.task}"

                result = await child.run(session_id, prompt, confirm=None)
                return {
                    "label": task.label,
                    "session_id": result.session_id,
                    "status": result.stopped_reason,
                    "steps": result.steps,
                    "content": result.message.content or "",
                }
            except Exception as exc:
                return {
                    "label": task.label,
                    "session_id": session_id,
                    "status": "error",
                    "error": str(exc),
                }

    @staticmethod
    def _parse_task(item: dict[str, Any]) -> SubagentTask:
        """把模型提供的 JSON 参数转换为受约束的任务对象。"""

        if not isinstance(item, dict) or not isinstance(item.get("task"), str):
            raise ValueError("每个子任务都必须包含字符串字段 task")
        raw_steps = item.get("max_steps", 4)
        max_steps = (
            raw_steps
            if isinstance(raw_steps, int) and not isinstance(raw_steps, bool) and raw_steps > 0
            else 4
        )
        return SubagentTask(
            task=item["task"],
            label=item.get("label", "") if isinstance(item.get("label", ""), str) else "",
            context=item.get("context", "") if isinstance(item.get("context", ""), str) else "",
            max_steps=min(max_steps, 16),
        )
