"""基于 SQLite (WAL 模式) 的会话、消息和运行事件持久化。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from .models import AgentEvent, Message, ToolCall, utc_now


class SessionStore:
    """保存 Agent 会话消息和运行事件的 SQLite 存储，支持多子代理并发写入。"""

    def __init__(self, path: str | Path = "logs/local_agent_sessions.sqlite3") -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """创建开启 WAL 兼容超时与外键约束的 SQLite 连接，并在退出时显式关闭。"""

        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA busy_timeout = 10000;")
            connection.execute("PRAGMA foreign_keys = ON;")
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        """创建会话、消息和事件表，并兼容旧表结构补齐 reasoning_content 列。"""

        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL;")
            connection.execute("PRAGMA synchronous = NORMAL;")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT,
                    reasoning_content TEXT,
                    name TEXT,
                    tool_call_id TEXT,
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);
                CREATE INDEX IF NOT EXISTS idx_events_session_id ON events(session_id, id);
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "reasoning_content" not in columns:
                connection.execute("ALTER TABLE messages ADD COLUMN reasoning_content TEXT")

    def create_session(self, session_id: str | None = None) -> str:
        """创建会话并返回会话 ID，已有 ID 时保持幂等。"""

        session_id = session_id or uuid.uuid4().hex
        now = utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO sessions(id, created_at, updated_at) VALUES (?, ?, ?)",
                (session_id, now, now),
            )
        return session_id

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """按最近更新时间倒序列出会话，供后续 WebUI 侧边栏展示。"""

        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def append_message(self, session_id: str, message: Message) -> None:
        """保存一条消息，并更新会话最后修改时间。"""

        self.create_session(session_id)
        now = utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages(
                    session_id, role, content, reasoning_content, name, tool_call_id, tool_calls_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    message.role,
                    message.content,
                    message.reasoning_content,
                    message.name,
                    message.tool_call_id,
                    json.dumps(
                        [
                            {"id": call.id, "name": call.name, "arguments": call.arguments}
                            for call in message.tool_calls
                        ],
                        ensure_ascii=False,
                    ),
                    now,
                ),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )

    def load_messages(self, session_id: str) -> list[Message]:
        """按原始顺序读取一个会话中的全部消息。"""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, reasoning_content, name, tool_call_id, tool_calls_json
                FROM messages
                WHERE session_id = ?
                ORDER BY id
                """,
                (session_id,),
            ).fetchall()
        return [
            Message(
                role=row["role"],
                content=row["content"],
                reasoning_content=row["reasoning_content"],
                name=row["name"],
                tool_call_id=row["tool_call_id"],
                tool_calls=[ToolCall(**call) for call in json.loads(row["tool_calls_json"])],
            )
            for row in rows
        ]

    def append_event(self, event: AgentEvent) -> None:
        """保存一个 Agent 运行事件。"""

        self.create_session(event.session_id)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO events(session_id, type, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (
                    event.session_id,
                    event.type,
                    json.dumps(event.payload, ensure_ascii=False, default=str),
                    event.created_at,
                ),
            )

    def load_events(self, session_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """读取一个会话的运行事件，供调试和 WebUI 时间线展示。"""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, session_id, type, payload_json, created_at
                FROM events
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, max(1, limit)),
            ).fetchall()
        items = [
            {
                "id": row["id"],
                "session_id": row["session_id"],
                "type": row["type"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
        items.reverse()
        return items

    def clear_session(self, session_id: str) -> None:
        """删除会话中的消息和事件，保留会话本身。"""

        with self._connect() as connection:
            connection.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            connection.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
