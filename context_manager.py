"""512K 上下文预算与工具调用原子裁剪。"""

from __future__ import annotations

import json
import math

from .models import Message


class ContextManager:
    """根据上下文上限选择要发送给模型的消息，保证 tool_calls/tool 成对保留。"""

    def __init__(
        self,
        max_context_tokens: int = 524_288,
        reserve_output_tokens: int = 4_096,
        ascii_chars_per_token: float = 4.0,
        non_ascii_tokens_per_char: float = 0.7,
    ) -> None:
        self.max_context_tokens = max(1, max_context_tokens)
        self.reserve_output_tokens = max(0, reserve_output_tokens)
        self.ascii_chars_per_token = ascii_chars_per_token
        self.non_ascii_tokens_per_char = non_ascii_tokens_per_char

    def _estimate_text(self, text: str) -> float:
        if not text:
            return 0.0
        ascii_count = sum(1 for ch in text if ord(ch) < 128)
        non_ascii_count = len(text) - ascii_count
        return (ascii_count / self.ascii_chars_per_token) + (
            non_ascii_count * self.non_ascii_tokens_per_char
        )

    def estimate_tokens(self, messages: list[Message]) -> int:
        """中英文混合近似估算 Token 数，避免中文场景下严重低估。"""

        if not messages:
            return 0
        total = 0.0
        for message in messages:
            total += 4.0
            total += self._estimate_text(message.content or "")
            total += self._estimate_text(message.name or "")
            for call in message.tool_calls:
                total += 6.0
                total += self._estimate_text(call.name)
                total += self._estimate_text(
                    json.dumps(call.arguments, ensure_ascii=False, default=str)
                )
        return max(1, math.ceil(total))

    @staticmethod
    def _group_atomic_blocks(messages: list[Message]) -> list[list[Message]]:
        """把 assistant(tool_calls) 与紧随其后的 tool 结果打包成不可拆分的原子块。"""

        blocks: list[list[Message]] = []
        i = 0
        n = len(messages)
        while i < n:
            msg = messages[i]
            if msg.role == "assistant" and msg.tool_calls:
                block = [msg]
                i += 1
                while i < n and messages[i].role == "tool":
                    block.append(messages[i])
                    i += 1
                blocks.append(block)
            else:
                blocks.append([msg])
                i += 1
        return blocks

    def build(self, messages: list[Message]) -> list[Message]:
        """在预算内保留消息，超出预算时按原子块从最新历史向前裁剪。"""

        if not messages:
            return []

        budget = max(1, self.max_context_tokens - self.reserve_output_tokens)
        if self.estimate_tokens(messages) <= budget:
            return list(messages)

        first_system = messages[0] if messages[0].role == "system" else None
        recent = messages[1:] if first_system else list(messages)
        blocks = self._group_atomic_blocks(recent)

        used = self.estimate_tokens([first_system]) if first_system else 0
        kept_blocks: list[list[Message]] = []
        for block in reversed(blocks):
            cost = self.estimate_tokens(block)
            if kept_blocks and used + cost > budget:
                break
            kept_blocks.append(block)
            used += cost
        kept_blocks.reverse()

        kept = [msg for block in kept_blocks for msg in block]
        # 兜底防线：确保裁剪后的历史不会以孤立的 tool 消息开头。
        while kept and kept[0].role == "tool":
            kept.pop(0)

        dropped_count = len(recent) - len(kept)
        result: list[Message] = []
        if first_system:
            result.append(first_system)
        if dropped_count > 0:
            budget_label = (
                f"{self.max_context_tokens // 1024}K"
                if self.max_context_tokens % 1024 == 0
                else f"{self.max_context_tokens}"
            )
            result.append(
                Message(
                    role="system",
                    content=(
                        f"此前有 {dropped_count} 条消息因 {budget_label} 上下文预算被裁剪。"
                        "请以当前保留的消息为准继续任务。"
                    ),
                )
            )
        result.extend(kept)
        return result
