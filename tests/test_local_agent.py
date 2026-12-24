"""local_agent 核心运行时单元测试（不依赖 GPU 或外部模型服务）。"""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path

from local_agent.agent_loop import AgentLoop
from local_agent.context_manager import ContextManager
from local_agent.llm_client import (
    DEFAULT_LLAMA_MODEL,
    DEFAULT_LLAMA_SERVER_URL,
    LlamaClient,
)
from local_agent.models import AgentResponse, Message, ToolCall
from local_agent.session_store import SessionStore
from local_agent.subagent_manager import SubagentManager
from local_agent.tool_registry import ToolRegistry
from local_agent.tools.filesystem import register_filesystem_tools


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ContextManagerTests(unittest.TestCase):
    def test_defaults_and_cjk_estimation(self) -> None:
        cm = ContextManager()
        self.assertEqual(cm.max_context_tokens, 524_288)
        zh_tokens = cm.estimate_tokens([Message(role="user", content="中文测试" * 100)])
        en_tokens = cm.estimate_tokens([Message(role="user", content="abcd" * 100)])
        self.assertGreater(zh_tokens, en_tokens)

    def test_truncation_keeps_tool_call_pairs_atomic(self) -> None:
        cm = ContextManager(max_context_tokens=160, reserve_output_tokens=20)
        messages = [
            Message(role="system", content="sys"),
            Message(role="user", content="很长的旧消息" * 40),
            Message(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"})],
            ),
            Message(role="tool", name="read_file", tool_call_id="c1", content="旧工具结果" * 20),
            Message(role="user", content="最新问题"),
            Message(role="assistant", content="最新回答"),
        ]
        built = cm.build(messages)
        non_sys = [m for m in built if m.role != "system"]
        self.assertNotEqual(non_sys[0].role, "tool")
        self.assertIn("160", built[1].content or "")
        self.assertNotIn("128K", built[1].content or "")


class LlamaClientStreamTests(unittest.TestCase):
    def test_defaults(self) -> None:
        client = LlamaClient()
        self.assertEqual(client.base_url, DEFAULT_LLAMA_SERVER_URL)
        self.assertEqual(client.model, DEFAULT_LLAMA_MODEL)

    def test_parse_stream_reasoning_content_and_chunked_tools(self) -> None:
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "先想一步"}}]},
            {"choices": [{"delta": {"reasoning_content": "再查文件"}}]},
            {"choices": [{"delta": {"content": "好的，"}}]},
            {"choices": [{"delta": {"content": "正在读取"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "read_file", "arguments": '{"pa'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": 'th":"a.txt"}'},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ]
        raw = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        tokens: list[str] = []
        reasonings: list[str] = []
        client = LlamaClient()
        resp = client._parse_stream(
            FakeResponse(raw.encode("utf-8")),
            on_token=tokens.append,
            on_reasoning=reasonings.append,
        )
        self.assertEqual("".join(reasonings), "先想一步再查文件")
        self.assertEqual("".join(tokens), "好的，正在读取")
        self.assertEqual(resp.message.reasoning_content, "先想一步再查文件")
        self.assertEqual(resp.message.content, "好的，正在读取")
        self.assertEqual(len(resp.message.tool_calls), 1)
        self.assertEqual(resp.message.tool_calls[0].name, "read_file")
        self.assertEqual(resp.message.tool_calls[0].arguments, {"path": "a.txt"})


class FilesystemAndRuntimeTests(unittest.TestCase):
    def test_filesystem_tools_and_sandbox(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text("line1\nhello muse\nline3\n", encoding="utf-8")
            reg = ToolRegistry()
            fs = register_filesystem_tools(reg, root)
            self.assertIn("notes.txt", fs.list_dir("."))
            self.assertIn("notes.txt:2: hello muse", fs.search_text("muse"))
            self.assertEqual(fs.read_file("notes.txt", start_line=2, end_line=2), "2: hello muse")
            with self.assertRaises(PermissionError):
                fs.read_file("../etc/passwd")

    def test_agent_loop_and_subagents_with_wal_store(self) -> None:
        class MockClient(LlamaClient):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def chat(self, messages, tools=None, **kwargs) -> AgentResponse:
                self.calls += 1
                last = messages[-1]
                if last.role == "user" and "委派" in (last.content or "") and tools:
                    has_delegate = any(t["function"]["name"] == "delegate_subagents" for t in tools)
                    if has_delegate:
                        return AgentResponse(
                            message=Message(
                                role="assistant",
                                content="",
                                tool_calls=[
                                    ToolCall(
                                        id="sub_1",
                                        name="delegate_subagents",
                                        arguments={
                                            "tasks": [
                                                {"label": "t1", "task": "检查 A"},
                                                {"label": "t2", "task": "检查 B"},
                                            ]
                                        },
                                    )
                                ],
                            ),
                            finish_reason="tool_calls",
                        )
                return AgentResponse(
                    message=Message(
                        role="assistant",
                        content=f"完成:{last.content}",
                        reasoning_content="简要思考",
                    ),
                    finish_reason="stop",
                )

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp) / "sessions.sqlite3")
            reg = ToolRegistry()
            register_filesystem_tools(reg, tmp)
            client = MockClient()
            default_mgr = SubagentManager(client, reg, store)
            self.assertEqual(default_mgr.max_concurrency, 8)
            self.assertEqual(default_mgr.subagent_context_tokens, 262_144)
            self.assertEqual(SubagentManager(client, reg, store, max_concurrency=16).max_concurrency, 8)
            SubagentManager(client, reg, store, max_concurrency=4).register_tool(reg)
            loop = AgentLoop(client, reg, store, allow_subagents=True)
            res = asyncio.run(loop.run("main-1", "请委派两个子任务"))
            self.assertEqual(res.stopped_reason, "completed")
            self.assertEqual(res.steps, 2)
            sessions = store.list_sessions()
            self.assertEqual(len(sessions), 3)
            loaded = store.load_messages("main-1")
            self.assertEqual(loaded[-1].reasoning_content, "简要思考")


if __name__ == "__main__":
    unittest.main()
