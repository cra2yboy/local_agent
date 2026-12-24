"""llama-server 的 OpenAI 兼容客户端。

使用 Python 标准库实现，无额外第三方依赖，支持正文与 reasoning_content 流式回调。
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .models import AgentResponse, Message, ToolCall


DEFAULT_LLAMA_SERVER_URL = "http://127.0.0.1:18080/v1"
DEFAULT_LLAMA_MODEL = "Muse-Glimmer-1.5-30B"


class LlamaClientError(RuntimeError):
    """llama-server 无法完成请求时抛出的异常。"""


class LlamaClient:
    """通过 HTTP 调用 llama-server 的轻量客户端。"""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("LLAMA_SERVER_URL", DEFAULT_LLAMA_SERVER_URL)
        ).rstrip("/")
        self.model = model or os.getenv("LLAMA_MODEL", DEFAULT_LLAMA_MODEL)
        self.timeout = timeout

    def chat(
        self,
        messages: Iterable[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        stream: bool = True,
        on_token: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> AgentResponse:
        """发送一次聊天请求，并返回完整的模型响应。"""

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.to_openai() for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        response = self._request(payload, stream=stream)
        if stream:
            return self._parse_stream(response, on_token=on_token, on_reasoning=on_reasoning)
        return self._parse_json(response)

    def _request(self, payload: dict[str, Any], *, stream: bool):
        """向 llama-server 的 chat completions 接口发送 HTTP 请求。"""

        accept = "text/event-stream" if stream else "application/json"
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": accept},
            method="POST",
        )
        try:
            return urlopen(request, timeout=self.timeout)
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LlamaClientError(f"llama-server HTTP {exc.code}: {body[:1000]}") from exc
        except URLError as exc:
            raise LlamaClientError(f"无法连接 llama-server {self.base_url}: {exc.reason}") from exc
        except (TimeoutError, OSError) as exc:
            raise LlamaClientError(f"请求 llama-server 超时或中断: {exc}") from exc

    def _parse_json(self, response) -> AgentResponse:
        """解析非流式 JSON 响应。"""

        with response:
            payload = json.loads(response.read().decode("utf-8"))
        choice = (payload.get("choices") or [{}])[0]
        try:
            message = Message.from_openai(choice.get("message", {}))
        except ValueError as exc:
            raise LlamaClientError(str(exc)) from exc
        return AgentResponse(
            message=message,
            finish_reason=choice.get("finish_reason"),
            usage=payload.get("usage") or {},
        )

    def _parse_stream(
        self,
        response,
        *,
        on_token: Callable[[str], None] | None,
        on_reasoning: Callable[[str], None] | None,
    ) -> AgentResponse:
        """解析服务器返回的 SSE 流，并合并正文、思考内容和工具调用片段。"""

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_call_state: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}

        with response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if payload.get("usage"):
                    usage = payload["usage"]
                choices = payload.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}

                reasoning = delta.get("reasoning_content")
                if reasoning is None:
                    reasoning = delta.get("reasoning")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    if on_reasoning:
                        on_reasoning(reasoning)

                text = delta.get("content") or ""
                if text:
                    content_parts.append(text)
                    if on_token:
                        on_token(text)

                for raw_call in delta.get("tool_calls") or []:
                    index = int(raw_call.get("index", 0))
                    state = tool_call_state.setdefault(
                        index, {"id": "", "name": "", "arguments": ""}
                    )
                    call_id = raw_call.get("id") or ""
                    if call_id and not state["id"]:
                        state["id"] = call_id
                    function = raw_call.get("function") or {}
                    fn_name = function.get("name") or ""
                    if fn_name and fn_name != state["name"]:
                        state["name"] += fn_name
                    fn_args = function.get("arguments")
                    if isinstance(fn_args, str):
                        state["arguments"] += fn_args
                    elif isinstance(fn_args, dict):
                        state["arguments"] = json.dumps(fn_args, ensure_ascii=False)

        calls: list[ToolCall] = []
        for index in sorted(tool_call_state):
            state = tool_call_state[index]
            arguments = state["arguments"].strip() or "{}"
            try:
                parsed_arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise LlamaClientError(
                    f"模型返回的工具参数不是有效 JSON: {arguments[:500]}"
                ) from exc
            if not isinstance(parsed_arguments, dict):
                raise LlamaClientError("模型返回的工具参数必须是 JSON 对象")
            calls.append(
                ToolCall(
                    id=state["id"] or f"call_{index}",
                    name=state["name"],
                    arguments=parsed_arguments,
                )
            )

        return AgentResponse(
            message=Message(
                role="assistant",
                content="".join(content_parts) or None,
                tool_calls=calls,
                reasoning_content="".join(reasoning_parts) or None,
            ),
            finish_reason=finish_reason,
            usage=usage,
        )
