#!/usr/bin/env bash
# 4 号 A100 完整压测矩阵脚本（仅在目标 GPU 完全空闲且无其他计算进程时运行）。
# 用法:
#   ./scripts/benchmark.sh bare     # 仅跑 llama-bench 裸卡基线对比 (build-cuda124b vs build-cuda124-mmq)
#   ./scripts/benchmark.sh matrix   # 跑完整优化对比矩阵 (MMQ / DFlash n_max / N-gram / KV q8_0 / 双槽位)
#   ./scripts/benchmark.sh all      # 顺序执行 bare + matrix

set -euo pipefail

PROJECT_ROOT="/mnt/data/xfh/local_agent"
LLAMA_ROOT="/mnt/data/xfh/llama.cpp"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

MODE="${1:-all}"
GPU_ID="${CUDA_DEVICE:-4}"
PORT="${LLAMA_PORT:-18080}"
MIN_FREE_MIB="${MIN_FREE_MIB:-65000}"
ALLOW_SHARED_GPU="${ALLOW_SHARED_GPU:-0}"
NUMA_CPUS="${NUMA_CPUS:-28-55}"
STAMP="$(date '+%Y%m%d-%H%M%S')"
OUT_LOG="$LOG_DIR/bench_${MODE}_${STAMP}.log"

BIN_ORIG="$LLAMA_ROOT/build-cuda124b/bin"
BIN_MMQ="$LLAMA_ROOT/build-cuda124-mmq/bin"
MODEL_PATH="$PROJECT_ROOT/models/Muse-Glimmer-1.5-30B.gguf"
DRAFT_PATH="$PROJECT_ROOT/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

PROMPT_TECH='You are a concise assistant. Generate a coherent technical explanation about GPU memory bandwidth, KV cache quantization, and block-diffusion speculative decoding on NVIDIA A100 GPUs.'
PROMPT_CODE='Write a complete, well-structured Python module implementing an async rate-limited HTTP client with exponential backoff, structured logging, unit tests, and type annotations.'

log() {
    printf '%s\n' "$*" | tee -a "$OUT_LOG"
}

check_gpu_strict_idle() {
    local procs free_mib used_mib
    procs=$(nvidia-smi --id="$GPU_ID" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)
    free_mib=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    used_mib=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    log "GPU ${GPU_ID} 状态: used=${used_mib} MiB, free=${free_mib} MiB"
    if [[ -n "$procs" ]]; then
        if [[ "$ALLOW_SHARED_GPU" != "1" ]]; then
            log "中止压测: GPU ${GPU_ID} 上仍有运行中的计算进程:"
            log "$procs"
            exit 1
        fi
        log "[注意] ALLOW_SHARED_GPU=1，GPU ${GPU_ID} 上存在其他进程（不触碰它们，仅作记录）:"
        log "$procs"
    fi
    if (( free_mib < MIN_FREE_MIB )); then
        log "中止压测: GPU ${GPU_ID} 空闲显存不足 (${free_mib} MiB < ${MIN_FREE_MIB} MiB)"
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

run_bare_bench() {
    log "================ Stage 1.1: llama-bench 裸卡基线 ================"
    for pair in "orig:${BIN_ORIG}/llama-bench" "mmq:${BIN_MMQ}/llama-bench"; do
        local tag="${pair%%:*}"
        local bin="${pair#*:}"
        if [[ ! -x "$bin" ]]; then
            log "[跳过] 未找到 $bin"
            continue
        fi
        log "--- llama-bench (${tag}, GPU ${GPU_ID}, CPUs ${NUMA_CPUS}) ---"
        CUDA_VISIBLE_DEVICES="$GPU_ID" taskset -c "$NUMA_CPUS" \
            "$bin" -m "$MODEL_PATH" -p 512 -n 256 -fa 1 -ngl 999 -t 16 -r 3 2>&1 | tee -a "$OUT_LOG"
    done
}

measure_prompt() {
    local name="$1"
    local prompt="$2"
    local n_predict="$3"
    local payload
    payload=$(python3 - "$prompt" "$n_predict" <<'PY'
import json, sys
print(json.dumps({
    "prompt": sys.argv[1],
    "n_predict": int(sys.argv[2]),
    "temperature": 0,
    "cache_prompt": False,
    "stream": False,
}))
PY
)
    local resp
    resp=$(curl -sS --max-time 180 "http://127.0.0.1:${PORT}/completion" \
        -H "Content-Type: application/json" \
        -d "$payload")
    python3 - "$name" "$n_predict" "$resp" <<'PY' | tee -a "$OUT_LOG"
import json, sys
name, n_pred = sys.argv[1], sys.argv[2]
data = json.loads(sys.argv[3])
t = data.get("timings", {})
dn = t.get("draft_n", 0)
da = t.get("draft_n_accepted", 0)
acc = (da / dn * 100.0) if dn else 0.0
print(
    f"  [{name:4s} n={n_pred}] pp={t.get('prompt_per_second', 0):6.1f} t/s"
    f" | tg={t.get('predicted_per_second', 0):6.1f} t/s"
    f" | gen={t.get('predicted_n', 0):3d}"
    f" | draft={da}/{dn} ({acc:4.1f}%)"
)
PY
}

run_server_case() {
    local label="$1"
    local server_bin="$2"
    local spec_type="$3"
    local nmax="$4"
    local parallel="$5"
    local ctx="$6"
    local kv_type="$7"
    local extra_flags="${8:-}"

    if [[ ! -x "$server_bin" ]]; then
        log "[跳过] ${label}: 未找到 ${server_bin}"
        return 0
    fi

    stop_server
    log ""
    log "=== ${label} (bin=$(basename "$(dirname "$(dirname "$server_bin")")"), spec=${spec_type}, n_max=${nmax}, np=${parallel}, ctx=${ctx}, kv=${kv_type}, extra=${extra_flags:-none}) ==="

    local args=(
        --model "$MODEL_PATH"
        --alias "Muse-Glimmer-1.5-30B"
        --host 127.0.0.1
        --port "$PORT"
        --ctx-size "$ctx"
        --parallel "$parallel"
        --kv-unified-per-slot "$ctx"
        --batch-size 2048
        --ubatch-size 512
        --n-gpu-layers 999
        --flash-attn on
        --jinja
        --repack
        --threads 16
        --threads-batch 16
        --threads-draft 16
        -ctk "$kv_type"
        -ctv "$kv_type"
    )
    if [[ "$spec_type" != "none" ]]; then
        args+=(
            --spec-draft-model "$DRAFT_PATH"
            --spec-type "$spec_type"
            --spec-draft-n-max "$nmax"
        )
    fi
    if [[ -n "$extra_flags" ]]; then
        # shellcheck disable=SC2206
        args+=($extra_flags)
    fi

    local srv_log="$LOG_DIR/bench_srv_${label}_${STAMP}.log"
    nohup env CUDA_VISIBLE_DEVICES="$GPU_ID" taskset -c "$NUMA_CPUS" \
        "$server_bin" "${args[@]}" >"$srv_log" 2>&1 </dev/null &

    local ready=0
    for _ in $(seq 1 90); do
        if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 1
    done
    if [[ "$ready" != "1" ]]; then
        log "  SERVER_NOT_READY (${label})"
        tail -n 25 "$srv_log" | tee -a "$OUT_LOG"
        return 1
    fi

    measure_prompt "tech" "$PROMPT_TECH" 256
    measure_prompt "code" "$PROMPT_CODE" 256
    measure_prompt "tech" "$PROMPT_TECH" 512

    local gpu_line
    gpu_line=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.used,memory.free,power.draw,clocks.sm,clocks.mem --format=csv,noheader)
    log "  GPU: ${gpu_line}"
}

run_matrix() {
    log ""
    log "================ Stage 1.2: llama-server 优化矩阵 ================"
    # 1. 原构建 vs MMQ 构建（无 DFlash 基线）
    run_server_case "orig_no_dflash"    "${BIN_ORIG}/llama-server" "none"          7 1 262144 f16
    run_server_case "mmq_no_dflash"     "${BIN_MMQ}/llama-server"  "none"          7 1 262144 f16

    # 2. 原构建 vs MMQ 构建（DFlash-2 n_max=7）
    run_server_case "orig_dflash_n7"    "${BIN_ORIG}/llama-server" "draft-dflash2" 7 1 262144 f16
    run_server_case "mmq_dflash_n7"     "${BIN_MMQ}/llama-server"  "draft-dflash2" 7 1 262144 f16

    # 3. 扫 DFlash n_max、GPU 端草稿采样与 N-gram 级联（使用 MMQ，如不存在则回退 orig）
    local best_bin="${BIN_MMQ}/llama-server"
    [[ -x "$best_bin" ]] || best_bin="${BIN_ORIG}/llama-server"
    run_server_case "dflash_n6"          "$best_bin" "draft-dflash2"                          6 1 262144 f16
    run_server_case "dflash_n8"          "$best_bin" "draft-dflash2"                          8 1 262144 f16
    run_server_case "dflash_n10"         "$best_bin" "draft-dflash2"                         10 1 262144 f16
    run_server_case "dflash_n7_bksamp"   "$best_bin" "draft-dflash2"                          7 1 262144 f16 "--spec-draft-backend-sampling"
    run_server_case "dflash_ngram_n7"    "$best_bin" "draft-dflash2,ngram-mod,ngram-map-k4v"  7 1 262144 f16 "--spec-draft-backend-sampling"

    # 4. KV Cache q8_0 量化与双人共用双槽位对比
    run_server_case "dflash_n7_kvq8"     "$best_bin" "draft-dflash2" 7 1 262144 q8_0 "--spec-draft-backend-sampling"
    run_server_case "slot2_128k_kvq8"    "$best_bin" "draft-dflash2" 7 2 131072 q8_0 "--spec-draft-backend-sampling"
}

check_gpu_strict_idle

case "$MODE" in
    bare)   run_bare_bench ;;
    matrix) run_matrix ;;
    all)    run_bare_bench; run_matrix ;;
    *)      echo "未知模式: $MODE (可选: bare | matrix | all)" >&2; exit 2 ;;
esac

log ""
log "压测全部完成，完整日志: ${OUT_LOG}"
