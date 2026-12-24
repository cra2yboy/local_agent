#!/usr/bin/env bash
# 压测 --parallel 16 (512K Unified KV + 每槽最高 256K) 下 16 路最大 Subagent 并发吞吐，
# 对比开启 vs 关闭 DFlash-2，并在退出时自动恢复线上常驻 start_desktop.sh。

set -euo pipefail

PROJECT_ROOT="/mnt/data/xfh/local_agent"
BIN="/mnt/data/xfh/llama.cpp/build-cuda124-mmq/bin/llama-server"
MODEL="$PROJECT_ROOT/models/Muse-Glimmer-1.5-30B.gguf"
DRAFT="$PROJECT_ROOT/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

stop_my_llama() {
    pkill -u "$USER" -x llama-server 2>/dev/null || true
    for _ in $(seq 1 20); do
        pgrep -u "$USER" -x llama-server >/dev/null 2>&1 || break
        sleep 1
    done
}

restore_prod() {
    echo ""
    echo "=== 恢复线上常驻 llama-server ==="
    stop_my_llama
    setsid "$PROJECT_ROOT/start_desktop.sh" >"$LOG_DIR/llama-server.log" 2>&1 </dev/null &
    for i in $(seq 1 60); do
        if curl -fsS --max-time 2 http://127.0.0.1:18080/health >/dev/null 2>&1; then
            echo "PROD_RESTORED_AFTER_${i}s"
            break
        fi
        sleep 1
    done
    nvidia-smi -i 3 --query-gpu=memory.used,memory.free --format=csv,noheader
    nvidia-smi -i 3 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
}
trap restore_prod EXIT

run_case() {
    local tag="$1"
    shift
    stop_my_llama
    echo ""
    echo "================ 启动测试组: ${tag} ================"
    setsid env CUDA_VISIBLE_DEVICES=3 taskset -c 28-55 "$BIN" \
        --model "$MODEL" \
        --alias "Muse-Glimmer-1.5-30B" \
        --host 127.0.0.1 \
        --port 18080 \
        --ctx-size 524288 \
        --parallel 16 \
        --kv-unified \
        --kv-unified-per-slot 262144 \
        --batch-size 2048 \
        --ubatch-size 512 \
        --n-gpu-layers 999 \
        --flash-attn on \
        -ctk q8_0 \
        -ctv q8_0 \
        --jinja \
        --repack \
        --threads 16 \
        --threads-batch 16 \
        "$@" \
        >"$LOG_DIR/bench_${tag}.log" 2>&1 </dev/null &

    local ok=0
    for _ in $(seq 1 60); do
        if curl -fsS --max-time 2 http://127.0.0.1:18080/health >/dev/null 2>&1; then
            ok=1
            break
        fi
        sleep 1
    done
    if [[ "$ok" != "1" ]]; then
        echo "FAILED_START: ${tag}"
        tail -n 30 "$LOG_DIR/bench_${tag}.log"
        return 1
    fi

    echo "--- GPU 显存 (${tag}) ---"
    nvidia-smi -i 3 --query-gpu=memory.used,memory.free --format=csv,noheader
    nvidia-smi -i 3 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

    python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" \
        --concurrency 16 --n-predict 256 --label "${tag}_unique"
    python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" \
        --concurrency 16 --n-predict 256 --shared-prefix --label "${tag}_shared"

    if [[ "$tag" == "p16_dflash" ]]; then
        echo "--- 单路回归校验 (${tag}, concurrency=1) ---"
        python3 "$PROJECT_ROOT/scripts/bench_ttft_cache.py" \
            --lengths 512 --json-out "$LOG_DIR/p16_solo_check.json"
    fi
}

run_case "p16_dflash" \
    --spec-draft-model "$DRAFT" \
    --spec-type "draft-dflash2,ngram-mod,ngram-map-k4v" \
    --spec-draft-n-max 7 \
    --spec-draft-backend-sampling \
    --threads-draft 16

run_case "p16_nodflash"
echo "ALL_P16_BENCH_DONE"
