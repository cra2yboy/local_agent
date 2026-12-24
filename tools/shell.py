"""在工作目录中执行并强制要求人工确认的 shell 工具。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ..tool_registry import Tool, ToolRegistry


class ShellTools:
    """在指定工作目录中执行 shell 命令（高风险操作，调用前必须经上层确认）。"""

    def __init__(self, cwd: str | Path | None = None, default_timeout: int = 60) -> None:
        self.cwd = Path(cwd or os.getenv("AGENT_WORKSPACE", Path.cwd())).expanduser().resolve()
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.default_timeout = default_timeout

    def run_command(self, command: str, timeout: int | None = None) -> str:
        """执行命令并返回退出码、标准输出和标准错误。"""

        seconds = max(1, min(int(timeout or self.default_timeout), 120))
        completed = subprocess.run(
            command,
            cwd=self.cwd,
            shell=True,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=seconds,
            check=False,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        return f"exit_code={completed.returncode}\n{output[-20_000:]}"


def register_shell_tools(registry: ToolRegistry, cwd: str | Path | None = None) -> ShellTools:
    """把 shell 命令工具注册到 ToolRegistry。"""

    tools = ShellTools(cwd)
    registry.register(
        Tool(
            name="run_command",
            description="以工作目录为默认 cwd 执行一条 shell 命令（高风险，强制要求用户批准）",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
            handler=tools.run_command,
            requires_confirmation=True,
        )
    )
    return tools
