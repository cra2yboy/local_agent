"""本地 Agent 运行时的 CLI 入口（后续 WebUI 后端将复用同套运行时核心）。"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from .agent_loop import AgentLoop
from .context_manager import ContextManager
from .llm_client import (
    DEFAULT_LLAMA_MODEL,
    DEFAULT_LLAMA_SERVER_URL,
    LlamaClient,
    LlamaClientError,
)
from .session_store import SessionStore
from .subagent_manager import SubagentManager
from .tool_registry import Tool, ToolRegistry
from .tools.filesystem import register_filesystem_tools
from .tools.shell import register_shell_tools


def parse_args() -> argparse.Namespace:
    """解析命令行参数和环境变量配置。"""

    parser = argparse.ArgumentParser(description="Local Agent backed by llama-server")
    parser.add_argument("prompt", nargs="?", help="要发送给 Agent 的请求")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--workspace", default=os.getenv("AGENT_WORKSPACE", os.getcwd()))
    parser.add_argument(
        "--llama-url",
        default=os.getenv("LLAMA_SERVER_URL", DEFAULT_LLAMA_SERVER_URL),
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLAMA_MODEL", DEFAULT_LLAMA_MODEL),
    )
    parser.add_argument(
        "--db",
        default=os.getenv("AGENT_SESSION_DB", "logs/local_agent_sessions.sqlite3"),
    )
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=int(os.getenv("AGENT_CONTEXT_TOKENS", "524288")),
    )
    parser.add_argument(
        "--subagent-concurrency",
        type=int,
        default=int(os.getenv("SUBAGENT_CONCURRENCY", "8")),
    )
    parser.add_argument(
        "--subagent-context-tokens",
        type=int,
        default=int(os.getenv("SUBAGENT_CONTEXT_TOKENS", "262144")),
    )
    parser.add_argument("--enable-subagents", action="store_true", help="开启子代理调度工具")
    parser.add_argument("--no-subagents", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--show-reasoning", action="store_true", help="在终端输出模型思考过程")
    return parser.parse_args()


def confirm_tool(tool: Tool, call) -> bool:
    """在执行写文件或 shell 工具前向用户请求确认。"""

    print(f"\n工具请求 {tool.name}: {call.arguments}")
    answer = input("允许执行吗？[y/N] ").strip().lower()
    return answer in {"y", "yes"}


async def run(args: argparse.Namespace) -> int:
    """构建运行时依赖并执行一条用户请求。"""

    prompt = args.prompt or input("You: ").strip()
    if not prompt:
        print("请求为空", file=sys.stderr)
        return 2

    registry = ToolRegistry()
    register_filesystem_tools(registry, args.workspace)
    register_shell_tools(registry, args.workspace)
    session_store = SessionStore(args.db)
    llm_client = LlamaClient(args.llama_url, args.model)

    subagents_enabled = bool(args.enable_subagents and not args.no_subagents)
    if subagents_enabled:
        SubagentManager(
            llm_client=llm_client,
            base_registry=registry,
            session_store=session_store,
            max_concurrency=args.subagent_concurrency,
            subagent_context_tokens=args.subagent_context_tokens,
            max_tokens=args.max_tokens,
        ).register_tool(registry)

    agent = AgentLoop(
        llm_client=llm_client,
        tool_registry=registry,
        session_store=session_store,
        context_manager=ContextManager(max_context_tokens=args.context_tokens),
        system_prompt=(
            "你是一个本地 Agent。使用工具前先确认参数，回答保持清晰。"
            "优先使用只读文件工具排查问题；如已启用 delegate_subagents，可将独立子任务并发分派。"
        ),
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        allow_subagents=subagents_enabled,
    )

    state = {"in_reasoning": False, "started_answer": False}

    def on_reasoning(chunk: str) -> None:
        if not args.show_reasoning:
            return
        if not state["in_reasoning"]:
            print("[Thinking] ", end="", flush=True)
            state["in_reasoning"] = True
        print(chunk, end="", flush=True)

    def on_token(chunk: str) -> None:
        if state["in_reasoning"] and not state["started_answer"]:
            print("\nAssistant: ", end="", flush=True)
            state["started_answer"] = True
        elif not state["started_answer"]:
            print("Assistant: ", end="", flush=True)
            state["started_answer"] = True
        print(chunk, end="", flush=True)

    try:
        result = await agent.run(
            args.session_id or "default",
            prompt,
            on_token=on_token,
            on_reasoning=on_reasoning,
            confirm=confirm_tool,
        )
    except LlamaClientError as exc:
        print(f"\n模型调用失败: {exc}", file=sys.stderr)
        return 1
    if not state["started_answer"] and result.message.content:
        print(f"Assistant: {result.message.content}", end="")
    print(f"\n[session={result.session_id}, steps={result.steps}, status={result.stopped_reason}]")
    return 0


def main() -> None:
    """CLI 程序入口。"""

    raise SystemExit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
