"""限制在工作目录内的文件系统工具（读、写、列目录、文本检索）。"""

from __future__ import annotations

import os
from pathlib import Path

from ..tool_registry import Tool, ToolRegistry


SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "models"}


class FileSystemTools:
    """提供工作目录内的只读检索与受控写入能力，严格阻止路径逃逸。"""

    def __init__(self, root: str | Path | None = None, max_read_bytes: int = 2_000_000) -> None:
        self.root = Path(root or os.getenv("AGENT_WORKSPACE", Path.cwd())).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_read_bytes = max_read_bytes

    def _resolve(self, relative_path: str) -> Path:
        """把路径解析为安全的工作目录内路径，禁止越界访问。"""

        candidate = (self.root / relative_path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError("路径必须位于 Agent 工作目录内") from exc
        return candidate

    def list_dir(self, path: str = ".", max_entries: int = 200) -> str:
        """列出工作目录内指定文件夹下的子项。"""

        target = self._resolve(path)
        if not target.is_dir():
            raise NotADirectoryError(path)
        limit = max(1, min(int(max_entries), 500))
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines: list[str] = []
        for entry in entries[:limit]:
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{entry.relative_to(self.root)}{suffix}")
        if len(entries) > limit:
            lines.append(f"... 共 {len(entries)} 项，仅显示前 {limit} 项")
        return "\n".join(lines) if lines else "(空目录)"

    def search_text(self, query: str, path: str = ".", max_matches: int = 50) -> str:
        """在工作目录内的文本文件中搜索关键词（忽略大体积模型和缓存目录）。"""

        if not query:
            raise ValueError("query 不能为空")
        target = self._resolve(path)
        limit = max(1, min(int(max_matches), 200))
        matches: list[str] = []

        def scan_file(file_path: Path) -> None:
            if len(matches) >= limit:
                return
            try:
                if file_path.stat().st_size > self.max_read_bytes:
                    return
                raw = file_path.read_bytes()
                if b"\x00" in raw[:4096]:
                    return
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                return
            rel = file_path.relative_to(self.root)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    matches.append(f"{rel}:{lineno}: {line.strip()[:240]}")
                    if len(matches) >= limit:
                        return

        if target.is_file():
            scan_file(target)
        elif target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
                for filename in sorted(filenames):
                    scan_file(Path(dirpath) / filename)
                    if len(matches) >= limit:
                        break
                if len(matches) >= limit:
                    break
        else:
            raise FileNotFoundError(path)

        return "\n".join(matches) if matches else f"未找到匹配内容: {query}"

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """读取工作目录内的文本文件，支持按行范围切片防止撑爆上下文。"""

        target = self._resolve(path)
        if not target.is_file():
            raise FileNotFoundError(path)
        if target.stat().st_size > self.max_read_bytes:
            raise ValueError(f"文件超过读取上限 {self.max_read_bytes} 字节")
        text = target.read_text(encoding="utf-8", errors="replace")
        if start_line is None and end_line is None:
            return text
        lines = text.splitlines()
        start = max(1, int(start_line or 1))
        end = min(len(lines), int(end_line or len(lines)))
        if start > end:
            return ""
        return "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1))

    def write_file(self, path: str, content: str) -> str:
        """写入工作目录内的 UTF-8 文本文件。"""

        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"已写入 {target.relative_to(self.root)}，共 {len(content.encode('utf-8'))} 字节"


def register_filesystem_tools(
    registry: ToolRegistry,
    root: str | Path | None = None,
) -> FileSystemTools:
    """把文件只读探索与受控写入工具注册到 ToolRegistry。"""

    tools = FileSystemTools(root)
    registry.register(
        Tool(
            name="list_dir",
            description="列出 Agent 工作目录内指定目录的文件和子目录",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_entries": {"type": "integer"},
                },
            },
            handler=tools.list_dir,
        )
    )
    registry.register(
        Tool(
            name="search_text",
            description="在 Agent 工作目录的文本文件中检索关键词，返回文件路径和行号",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string"},
                    "max_matches": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=tools.search_text,
        )
    )
    registry.register(
        Tool(
            name="read_file",
            description="读取 Agent 工作目录内的文本文件，可选 start_line 和 end_line 按行读取",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
            handler=tools.read_file,
        )
    )
    registry.register(
        Tool(
            name="write_file",
            description="写入 Agent 工作目录内的 UTF-8 文本文件（需用户确认）",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=tools.write_file,
            requires_confirmation=True,
        )
    )
    return tools
