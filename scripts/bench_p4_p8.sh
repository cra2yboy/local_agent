#!/usr/bin/env bash
# 同条件对比 4 路与 8 路 Subagent 并发在单槽 (--parallel 1) 与真多槽 (--parallel 4 / 8 + 512K 统一 KV 池) 下的吞吐、首字与单路回归。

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
}
trap restore_prod EXIT

echo "================ 1. 当前线上 --parallel 1 基线 (N=4 & N=8) ================"
python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" --concurrency 4 --n-predict 256 --label p1_n4_unique
python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" --concurrency 4 --n-predict 256 --shared-prefix --label p1_n4_shared
python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" --concurrency 8 --n-predict 256 --label p1_n8_unique
python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" --concurrency 8 --n-predict 256 --shared-prefix --label p1_n8_shared

run_slots_case() {
    local slots="$1"
    local tag="p${slots}_dflash"
    stop_my_llama
    echo ""
    echo "================ 启动测试组: ${tag} (parallel=${slots}, ctx=524288 unified, per-slot=262144) ================"
    setsid env CUDA_VISIBLE_DEVICES=3 taskset -c 28-55 "$BIN" \
        --model "$MODEL" \
        --alias "Muse-Glimmer-1.5-30B" \
        --host 127.0.0.1 \
        --port 18080 \
        --ctx-size 524288 \
        --parallel "$slots" \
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
        --spec-draft-model "$DRAFT" \
        --spec-type "draft-dflash2,ngram-mod,ngram-map-k4v" \
        --spec-draft-n-max 7 \
        --spec-draft-backend-sampling \
        --threads-draft 16 \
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
        --concurrency "$slots" --n-predict 256 --label "${tag}_n${slots}_unique"
    python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" \
        --concurrency "$slots" --n-predict 256 --shared-prefix --label "${tag}_n${slots}_shared"

    if [[ "$slots" == "8" ]]; then
        python3 "$PROJECT_ROOT/scripts/bench_subagent_concurrency.py" \
            --concurrency 4 --n-predict 256 --shared-prefix --label "${tag}_n4_shared"
    fi

    echo "--- 单路回归校验 (${tag}, concurrency=1) ---"
    python3 "$PROJECT_ROOT/scripts/bench_ttft_cache.py" \
        --lengths 512 --json-out "$LOG_DIR/${tag}_solo_check.json"
}

run_slots_case 4
run_slots_case 8
echo "ALL_P4_P8_BENCH_DONE"
