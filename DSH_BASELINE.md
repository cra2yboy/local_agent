# DSH 基线方案与自研 WebUI 演进

当前先以 `llama-server` 自带 WebUI 与 DSH 桌面端作为日常使用入口；同时 `local_agent` 按 DeepSeek Harness（DSH）架构思想持续开发，最终以自研 WebUI 取代自带的 DSH 桌面端。

## 模块对应关系

| DSH 思路 | 当前项目模块 | 说明 |
| --- | --- | --- |
| Agent Runtime | `api.py` 与 `agent_loop.py` | 承载请求、驱动异步主循环（后续接入 WebUI HTTP/SSE 后端） |
| Agent Loop | `agent_loop.py` | 非阻塞模型调用、工具调用、结果回传和停止条件 |
| Tool Registry | `tool_registry.py` | 工具注册、参数校验和高风险人工确认边界 |
| Filesystem / Shell | `tools/filesystem.py`、`tools/shell.py` | 目录浏览、文本搜索、切片读文件、确认写文件与 shell |
| Session | `session_store.py` | SQLite (WAL) 持久化消息、思考链和事件 |
| Context 管理 | `context_manager.py` | 256K 中英文预算估算与工具调用原子裁剪 |
| Spawn 子代理 | `subagent_manager.py` | 独立会话、受限并发（上限 16），只读工具权限 |
| 自研 WebUI（下一阶段） | 待新增 `web/` | 浏览器端流式对话、思考过程折叠、工具审批与子代理面板 |

## 保留的约束

1. 主代理和子代理拥有独立会话 ID。
2. 子代理的工具权限在创建时确定，默认无人工确认回调，不能自行扩大权限或递归派生子代理。
3. 子代理并发数由 Runtime 统一限制（上限 16），实际同时运行槽位需结合 4 号 A100 KV 占用实测确定。
4. 模型推理统一由 `llama-server`（`http://127.0.0.1:18080/v1`，别名 `Muse-Glimmer-1.5-30B`）提供，仅用 Q4_K_M GGUF + DFlash2。
