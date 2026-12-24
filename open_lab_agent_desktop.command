#!/bin/zsh
# 一键打开实验室 local_agent WebUI（自动复用后台常驻隧道，支持 ZeroTier/Tailscale 故障切换）
# 可通过环境变量切换端口: LAB_PORT=18081 ./open_lab_agent_desktop.command

set -euo pipefail

SERVICE_PORT="${LAB_PORT:-18080}"
LABEL="com.xfh.lab-agent-tunnel"
UID_NUM="$(id -u)"
STATUS_FILE="${HOME}/Library/Logs/lab-agent-tunnel.status"
TUNNEL_SCRIPT="${HOME}/Applications/LabAgent-Mac/lab_agent_tunnel.sh"

port_listening() {
    nc -z 127.0.0.1 "$SERVICE_PORT" >/dev/null 2>&1
}

ensure_tunnel() {
    if port_listening; then
        return 0
    fi

    if launchctl print "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1; then
        echo "正在唤醒后台常驻隧道 (${LABEL})..."
        launchctl kickstart -k "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1 || true
        for _ in {1..15}; do
            if port_listening; then
                return 0
            fi
            sleep 1
        done
    fi

    if [[ -x "$TUNNEL_SCRIPT" ]]; then
        echo "后台守护未就绪，改为前台启动自动重连隧道（关闭此窗口将断开）..."
        "$TUNNEL_SCRIPT" &
        TUNNEL_PID=$!
        trap 'kill "$TUNNEL_PID" 2>/dev/null || true' EXIT INT TERM
        for _ in {1..15}; do
            if port_listening; then
                break
            fi
            sleep 1
        done
        open "http://127.0.0.1:${SERVICE_PORT}"
        wait "$TUNNEL_PID"
        exit 0
    fi

    echo "错误: 无法建立本地端口 ${SERVICE_PORT} 转发，请检查 ZeroTier / Tailscale 状态。" >&2
    exit 1
}

ensure_tunnel

if [[ -f "$STATUS_FILE" ]]; then
    echo "当前隧道状态:"
    cat "$STATUS_FILE"
fi

echo "正在打开 WebUI: http://127.0.0.1:${SERVICE_PORT}"
open "http://127.0.0.1:${SERVICE_PORT}"
