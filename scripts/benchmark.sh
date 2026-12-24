#!/usr/bin/env bash
# 统一的 A100 推理吞吐压测脚本（需在目标 GPU 空闲时运行）。
# 用法示例:
#   ./scripts/benchmark.sh baseline        # 无 DFlash 单请求基线
#   ./scripts/benchmark.sh dflash          # DFlash 扫参 (DRAFT_N_MAX=4 6 7 8)
#   ./scripts/benchmark.sh slots           # 对比 1 槽位 vs 2 槽位（供两人共用评估）
#   ./scripts/benchmark.sh all             # 顺序执行以上三项

set -euo pipefail

PROJECT_ROOT="/mnt/data/xfh/local_agent"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

MODE="${1:-dflash}"
GPU_ID="${CUDA_DEVICE:-4}"
PORT="${LLAMA_PORT:-18080}"
MIN_FREE_MIB="${MIN_FREE_MIB:-45000}"
STAMP="$(date '+%Y%m%d-%H%M%S')"
OUT_LOG="$LOG_DIR/bench_${MODE}_${STAMP}.log"

PROMPT='You are a concise assistant. Generate a coherent technical explanation about GPU memory bandwidth, KV cache sizing, and speculative decoding on A100 GPUs.'

check_gpu_idle() {
    local free_mib
    free_mib=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    echo "GPU ${GPU_ID} 当前空闲显存: ${free_mib} MiB"
    if (( free_mib < MIN_FREE_MIB )); then
        echo "中止压测: GPU ${GPU_ID} 空闲显存不足 (${free_mib} MiB < ${MIN_FREE_MIB} MiB)，请等卡完全空出后再跑。" >&2
        exit 1
    fi
}

stop_server() {
    local pids
    pids=$(pgrep -f "llama-server.*--port ${PORT}" || true)
    if [[ -n "$pids" ]]; then
        kill $pids 2>/dev/null || true
        for _ in $(seq 1 30); do
            pgrep -f "llama-server.*--port ${PORT}" >/dev/null || break
            sleep 1
        done
    fi
}

trap stop_server EXIT

start_and_measure() {
    local label="$1"
    local enable_dflash="$2"
    local nmax="$3"
    local parallel="$4"
    local ctx="$5"

    stop_server
    echo "=== ${label} (dflash=${enable_dflash}, n_max=${nmax}, parallel=${parallel}, ctx=${ctx}) ===" | tee -a "$OUT_LOG"

    local srv_log="$LOG_DIR/bench_srv_${label}_${STAMP}.log"
    nohup env \
        CUDA_DEVICE="$GPU_ID" \
        LLAMA_PORT="$PORT" \
        ENABLE_DFLASH="$enable_dflash" \
        DRAFT_N_MAX="$nmax" \
        LLAMA_PARALLEL="$parallel" \
        LLAMA_CONTEXT="$ctx" \
        "$PROJECT_ROOT/start_desktop.sh" >"$srv_log" 2>&1 </dev/null &

    local ready=0
    for _ in $(seq 1 90); do
        if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 1
    done
    if [[ "$ready" != "1" ]]; then
        echo "SERVER_NOT_READY (${label})" | tee -a "$OUT_LOG"
        tail -n 30 "$srv_log" | tee -a "$OUT_LOG"
        return 1
    fi

    for n_predict in 256 512; do
        local resp
        resp=$(curl -sS --max-time 180 "http://127.0.0.1:${PORT}/completion" \
            -H "Content-Type: application/json" \
            -d "{\"prompt\":\"${PROMPT}\",\"n_predict\":${n_predict},\"temperature\":0,\"cache_prompt\":false,\"stream\":false}")
        python3 - "$n_predict" "$resp" <<'PY' | tee -a "$OUT_LOG"
import json, sys
n_pred = sys.argv[1]
data = json.loads(sys.argv[2])
t = data.get("timings", {})
print(
    f"  n_predict={n_pred} | prompt={t.get('prompt_per_second', 0):.1f} t/s "
    f"| gen={t.get('predicted_per_second', 0):.1f} t/s "
    f"| n={t.get('predicted_n', 0)} | draft_n={t.get('draft_n', 0)} "
    f"| draft_acc={t.get('draft_n_accepted', 0)}"
)
PY
    done

    nvidia-smi --id="$GPU_ID" --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader | \
        sed 's/^/  GPU: /' | tee -a "$OUT_LOG"
}

check_gpu_idle

case "$MODE" in
    baseline)
        start_and_measure "baseline_no_dflash" 0 7 1 262144
        ;;
    dflash)
        for n in 4 6 7 8; do
            start_and_measure "dflash_n${n}" 1 "$n" 1 262144
        done
        ;;
    slots)
        start_and_measure "slot1_256k" 1 7 1 262144
        start_and_measure "slot2_128k" 1 7 2 131072
        ;;
    all)
        start_and_measure "baseline_no_dflash" 0 7 1 262144
        for n in 4 6 7 8; do
            start_and_measure "dflash_n${n}" 1 "$n" 1 262144
        done
        start_and_measure "slot2_128k" 1 7 2 131072
        ;;
    *)
        echo "未知模式: $MODE (可选: baseline | dflash | slots | all)" >&2
        exit 2
        ;;
esac

echo "压测结果已写入: $OUT_LOG"
