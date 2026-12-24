#!/bin/zsh
# 一键启动实验室 4 号 A100 上的 llama-server (Muse-Glimmer-1.5-30B Q4 + DFlash2) 并打开本地 WebUI
# 自动选路: labserver (ZeroTier P2P) -> myserver (直连/Tailscale子网) -> labserver-ts (Tailscale跳板)

set -euo pipefail

CUDA_DEV="${CUDA_DEVICE:-4}"
SERVICE_PORT="${LAB_PORT:-18080}"
MIN_FREE_MIB="${MIN_FREE_MIB:-24000}"
LABEL="com.xfh.lab-agent-tunnel"
UID_NUM="$(id -u)"
TUNNEL_SCRIPT="${HOME}/Applications/LabAgent-Mac/lab_agent_tunnel.sh"

pick_best_host() {
    local h
    for h in labserver myserver labserver-ts; do
        if ssh -o BatchMode=yes -o ConnectTimeout=6 "$h" true >/dev/null 2>&1; then
            echo "$h"
            return 0
        fi
    done
    return 1
}

HOST="$(pick_best_host || true)"
if [[ -z "$HOST" ]]; then
    echo "错误: 无法连接实验室服务器 (labserver / myserver / labserver-ts 均不可达)。" >&2
    exit 1
fi
echo "已选定最佳链路: ${HOST}"

IS_RUNNING=$(ssh "$HOST" "pgrep -f 'llama-server.*--port ${SERVICE_PORT}' >/dev/null && echo 1 || echo 0")

if [[ "$IS_RUNNING" == "1" ]]; then
    echo "实验室服务器上 llama-server 已在运行 (端口 ${SERVICE_PORT})。"
else
    FREE_MIB=$(ssh "$HOST" "nvidia-smi --id=${CUDA_DEV} --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 0")
    echo "实验室服务器 GPU ${CUDA_DEV} 当前空闲显存: ${FREE_MIB} MiB"
    if [[ "$FREE_MIB" =~ ^[0-9]+$ ]] && (( FREE_MIB < MIN_FREE_MIB )); then
        echo "警告: GPU ${CUDA_DEV} 空闲显存不足 (${FREE_MIB} MiB < 建议 ${MIN_FREE_MIB} MiB)，请确认该卡是否已释放，或通过 CUDA_DEVICE=<卡号> 临时切换。" >&2
        exit 1
    fi

    echo "正在后台启动 llama-server (GPU ${CUDA_DEV}, 端口 ${SERVICE_PORT}, 模型 Muse-Glimmer-1.5-30B)..."
    ssh "$HOST" "mkdir -p /mnt/data/xfh/local_agent/logs && CUDA_DEVICE=${CUDA_DEV} LLAMA_PORT=${SERVICE_PORT} nohup /mnt/data/xfh/local_agent/start_desktop.sh > /mnt/data/xfh/local_agent/logs/llama-server.log 2>&1 </dev/null &"
fi

port_listening() {
    nc -z 127.0.0.1 "$SERVICE_PORT" >/dev/null 2>&1
}

if ! port_listening; then
    if launchctl print "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1; then
        echo "正在拉起后台常驻隧道 (${LABEL})..."
        launchctl kickstart -k "gui/${UID_NUM}/${LABEL}" >/dev/null 2>&1 || true
        for _ in {1..15}; do
            if port_listening; then
                break
            fi
            sleep 1
        done
    fi
fi

if ! port_listening; then
    echo "后台守护未就绪，改为前台建立自动重连隧道（关闭此窗口将断开）..."
    "$TUNNEL_SCRIPT" &
    TUNNEL_PID=$!
    trap 'kill "$TUNNEL_PID" 2>/dev/null || true' EXIT INT TERM
    sleep 3
    open "http://127.0.0.1:${SERVICE_PORT}"
    wait "$TUNNEL_PID"
    exit 0
fi

echo "等待 http://127.0.0.1:${SERVICE_PORT} 就绪..."
for _ in {1..15}; do
    if curl -fsS --max-time 2 "http://127.0.0.1:${SERVICE_PORT}/health" >/dev/null 2>&1; then
        echo "服务已就绪！(模型别名: Muse-Glimmer-1.5-30B)"
        break
    fi
    sleep 2
done

open "http://127.0.0.1:${SERVICE_PORT}"
echo "已打开 WebUI: http://127.0.0.1:${SERVICE_PORT}（DSH 桌面端 API: http://127.0.0.1:${SERVICE_PORT}/v1）"
