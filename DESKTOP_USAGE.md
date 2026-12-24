# 桌面使用方式

## 当前阶段：使用自带 WebUI / DSH 桌面端

1. **确认 4 号 A100 空闲**后，在 Mac 上双击或运行 `start_lab_agent_desktop.command`：
   - 自动选择最佳链路（ZeroTier P2P `labserver` 优先，失败自动回退 `myserver` / Tailscale `labserver-ts`）；
   - 检查 4 号 A100 剩余显存，并在服务器后台启动 `llama-server`（日志写入 `logs/llama-server.log`）；
   - 复用 Mac 后台常驻隧道，自动打开浏览器 `http://127.0.0.1:18080`。
2. **服务已在运行时**：直接访问浏览器书签 `http://127.0.0.1:18080`，或双击 `open_lab_agent_desktop.command`。
3. **DSH 桌面端自定义模型配置**：
   - API 地址：`http://127.0.0.1:18080/v1`
   - 模型名：`Muse-Glimmer-1.5-30B`
   - API Key：无需填写（仅本地隧道内两人共用）

## 后续演进：独立 `local_agent` WebUI

Mac 后台常驻隧道已同时预留 `127.0.0.1:18081` 端口映射。待 `local_agent` WebUI 后端开发完成后，可直接监听服务器 `127.0.0.1:18081` 并无缝接管为日常入口，逐步取代自带的 DSH 桌面端。
