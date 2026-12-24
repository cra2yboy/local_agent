# Local Agent 总体结构

当前实现包含主代理、工具调用（目录浏览/检索/读写/shell）和受限并发的子代理调度能力，作为后续自研 WebUI 的后端运行时基座。

```text
当前入口: DSH 桌面端 / llama-server WebUI (:18080)
演进目标: 自研 local_agent WebUI (:18081)
                    ↓
              Agent Runtime (api.py / 后续 Web 后端)
                    ↓
              Agent Loop (agent_loop.py, async)
               ├─ Session Store (SQLite WAL)
               ├─ Context Manager (256K + 原子裁剪)
               ├─ Tool Registry (filesystem / shell)
               ├─ Subagent Manager (并发信号量)
               └─ Llama Client (OpenAI SSE + reasoning_content)
                       ↓
                 llama-server (127.0.0.1:18080)
                       ↓
                 Muse-Glimmer-1.5-30B (Q4_K_M GGUF + DFlash2)
```

## 关键实现状态

- **模型后端统一**：仅使用 `llama.cpp` 加载 `models/Muse-Glimmer-1.5-30B.gguf`（Q4_K_M）与 `models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`，暴露统一模型别名 `Muse-Glimmer-1.5-30B` 于 `http://127.0.0.1:18080/v1`。
- **异步与并发安全**：`AgentLoop` 将模型请求放到线程池避免阻塞事件循环；`SessionStore` 开启 SQLite WAL 模式并保存 `reasoning_content`；`SubagentManager` 按事件循环懒绑定信号量。
- **上下文保护**：`ContextManager` 默认 256K 预算，按中英文差异估算 Token，并保证 `assistant(tool_calls)` 与对应 `tool` 消息成对裁剪。
- **待 4 号 A100 空闲后验证**：使用 `scripts/benchmark.sh all` 重测单槽位 256K 与双槽位（2 人共用）的显存与吞吐。
