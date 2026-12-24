#!/usr/bin/env bash
# 完整质量与无损性评测矩阵：
#   Stage A: llama-perplexity WikiText-2 PPL + 精确 KLD + Top-1 一致率 (vs orig_f16 基线)
#   Stage B: GSM8K + MMLU-Pro + HumanEval(真实单测) + 32K NIAH 端到端基准跑分与逐题一致率

set -euo pipefail

PROJECT_ROOT="/mnt/data/xfh/local_agent"
LLAMA_ROOT="/mnt/data/xfh/llama.cpp"
MODEL="$PROJECT_ROOT/models/Muse-Glimmer-1.5-30B.gguf"
DRAFT="$PROJECT_ROOT/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DATA_DIR="$PROJECT_ROOT/logs/eval_data"
OUT_DIR="$PROJECT_ROOT/logs/quality_eval"
mkdir -p "$OUT_DIR"

GSM_N="${GSM_N:-50}"
MMLU_N="${MMLU_N:-60}"
HE_N="${HE_N:-50}"
NIAH_N="${NIAH_N:-4}"
PPL_CHUNKS="${PPL_CHUNKS:-12}"
EFFORT="${EFFORT:-low}"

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
    setsid "$PROJECT_ROOT/start_desktop.sh" >"$PROJECT_ROOT/logs/llama-server.log" 2>&1 </dev/null &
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

echo "================ Stage A: llama-perplexity WikiText-2 PPL + KLD + Top-1 ================"
stop_my_llama

PPL_ORIG="$LLAMA_ROOT/build-cuda124b/bin/llama-perplexity"
PPL_MMQ="$LLAMA_ROOT/build-cuda124-mmq/bin/llama-perplexity"
WIKI="$DATA_DIR/wikitext2_test.txt"
BASE_LOGITS="$OUT_DIR/orig_f16.logits"

run_ppl() {
    local tag="$1"
    local bin="$2"
    shift 2
    echo ""
    echo "--- PPL/KLD: ${tag} ---"
    CUDA_VISIBLE_DEVICES=3 taskset -c 28-55 "$bin" \
        -m "$MODEL" -f "$WIKI" --chunks "$PPL_CHUNKS" -c 1024 -b 512 -ngl 999 -t 16 \
        "$@" >"$OUT_DIR/ppl_${tag}.log" 2>&1
    tail -n 16 "$OUT_DIR/ppl_${tag}.log"
}

run_ppl "orig_f16"     "$PPL_ORIG" -fa on  -ctk f16  -ctv f16  --save-all-logits "$BASE_LOGITS"
run_ppl "orig_nofa"    "$PPL_ORIG" -fa off -ctk f16  -ctv f16  --kl-divergence-base "$BASE_LOGITS" --kl-divergence
run_ppl "mmq_f16"      "$PPL_MMQ"  -fa on  -ctk f16  -ctv f16  --kl-divergence-base "$BASE_LOGITS" --kl-divergence
run_ppl "mmq_kv_q8"    "$PPL_MMQ"  -fa on  -ctk q8_0 -ctv q8_0 --kl-divergence-base "$BASE_LOGITS" --kl-divergence
run_ppl "mmq_kv_q4"    "$PPL_MMQ"  -fa on  -ctk q4_0 -ctv q4_0 --kl-divergence-base "$BASE_LOGITS" --kl-divergence
rm -f "$BASE_LOGITS"

echo ""
echo "================ Stage B: 端到端标准基准跑分 (GSM8K=${GSM_N}, MMLU-Pro=${MMLU_N}, HumanEval=${HE_N}, NIAH-32K=8) ================"

run_srv_eval() {
    local tag="$1"
    local bin="$2"
    local parallel="$3"
    local ctx="$4"
    local kv="$5"
    local workers="$6"
    shift 6

    stop_my_llama
    echo ""
    echo ">>> 启动并评测配置: ${tag} (bin=$(basename "$(dirname "$(dirname "$bin")")"), p=${parallel}, ctx=${ctx}, kv=${kv}, workers=${workers}) <<<"

    local kv_slot_args=(--kv-unified-per-slot 262144)
    if (( parallel > 1 )); then
        kv_slot_args=(--kv-unified --kv-unified-per-slot 262144)
    fi

    setsid env CUDA_VISIBLE_DEVICES=3 taskset -c 28-55 "$bin" \
        --model "$MODEL" \
        --alias "Muse-Glimmer-1.5-30B" \
        --host 127.0.0.1 \
        --port 18080 \
        --ctx-size "$ctx" \
        --parallel "$parallel" \
        "${kv_slot_args[@]}" \
        --batch-size 2048 \
        --ubatch-size 512 \
        --n-gpu-layers 999 \
        --flash-attn on \
        -ctk "$kv" \
        -ctv "$kv" \
        --jinja \
        --repack \
        --threads 16 \
        --threads-batch 16 \
        "$@" \
        >"$OUT_DIR/srv_${tag}.log" 2>&1 </dev/null &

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
        tail -n 25 "$OUT_DIR/srv_${tag}.log"
        return 1
    fi

    python3 "$PROJECT_ROOT/scripts/bench_quality.py" \
        --base-url "http://127.0.0.1:18080" \
        --model "Muse-Glimmer-1.5-30B" \
        --data-dir "$DATA_DIR" \
        --label "$tag" \
        --out-json "$OUT_DIR/eval_${tag}.json" \
        --gsm8k-n "$GSM_N" \
        --mmlu-n "$MMLU_N" \
        --humaneval-n "$HE_N" \
        --niah-n "$NIAH_N" \
        --workers "$workers" \
        --effort "$EFFORT"
}

SRV_ORIG="$LLAMA_ROOT/build-cuda124b/bin/llama-server"
SRV_MMQ="$LLAMA_ROOT/build-cuda124-mmq/bin/llama-server"
DFLASH_ARGS=(
    --spec-draft-model "$DRAFT"
    --spec-type "draft-dflash2,ngram-mod,ngram-map-k4v"
    --spec-draft-n-max 7
    --spec-draft-backend-sampling
    --threads-draft 16
)

# 1. 原版无优化基线 (build-cuda124b, 无 DFlash, KV f16, p=1)
run_srv_eval "orig_f16_nodflash" "$SRV_ORIG" 1 262144 f16 1
# 2. 旁路 MMQ 编译 (build-cuda124-mmq, 无 DFlash, KV f16, p=1)
run_srv_eval "mmq_f16_nodflash" "$SRV_MMQ" 1 262144 f16 1
# 3. +DFlash2/N-gram + GPU采样 (KV f16, p=1)
run_srv_eval "mmq_f16_dflash" "$SRV_MMQ" 1 262144 f16 1 "${DFLASH_ARGS[@]}"
# 4. +KV q8_0 (当前线上配置, p=1)
run_srv_eval "mmq_q8_dflash" "$SRV_MMQ" 1 262144 q8_0 1 "${DFLASH_ARGS[@]}"
# 5. +Parallel 16 + 512K 统一 KV 池 (真并发 workers=4 压测精度)
run_srv_eval "mmq_q8_dflash_p16" "$SRV_MMQ" 16 524288 q8_0 4 "${DFLASH_ARGS[@]}"
# 6. 对比参照: +KV q4_0 (量化 KV 边界测试)
run_srv_eval "mmq_q4_dflash" "$SRV_MMQ" 1 262144 q4_0 1 "${DFLASH_ARGS[@]}"

echo ""
echo "================ Stage C: 跨配置汇总与逐题一致率分析 ================"
python3 - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
tags = [
    "orig_f16_nodflash",
    "mmq_f16_nodflash",
    "mmq_f16_dflash",
    "mmq_q8_dflash",
    "mmq_q8_dflash_p16",
    "mmq_q4_dflash",
]
data = {}
for t in tags:
    p = out_dir / f"eval_{t}.json"
    if p.exists():
        data[t] = json.loads(p.read_text(encoding="utf-8"))

base = data.get("orig_f16_nodflash")

def agree(cur_sec, base_sec, key="pred"):
    if not base_sec or not cur_sec:
        return 0.0
    bmap = {x["id"]: x.get(key, x.get("ok")) for x in base_sec["items"]}
    same = sum(1 for x in cur_sec["items"] if x.get(key, x.get("ok")) == bmap.get(x["id"]))
    return same / max(1, len(cur_sec["items"])) * 100.0

print(f"{'Config':<20s} | {'GSM8K':>7s} | {'MMLU-Pro':>8s} | {'HumanEval':>9s} | {'NIAH-32K':>8s} | {'Avg':>6s} | {'Agree(G/M/H)':>17s} | {'Time':>6s}")
print("-" * 102)
for t in tags:
    if t not in data:
        continue
    d = data[t]
    g = d["gsm8k"]["acc_pct"]
    m = d["mmlu_pro"]["acc_pct"]
    h = d["humaneval"]["acc_pct"]
    n = d["niah_32k"]["acc_pct"]
    avg = (g + m + h + n) / 4.0
    if base:
        ag = agree(d["gsm8k"], base["gsm8k"], "pred")
        am = agree(d["mmlu_pro"], base["mmlu_pro"], "pred")
        ah = agree(d["humaneval"], base["humaneval"], "ok")
        ag_s = f"{ag:4.0f}%/{am:4.0f}%/{ah:4.0f}%"
    else:
        ag_s = "-"
    print(f"{t:<20s} | {g:6.2f}% | {m:7.2f}% | {h:8.2f}% | {n:7.2f}% | {avg:5.2f}% | {ag_s:>17s} | {d['elapsed_s']:5.0f}s")
PY
echo "ALL_QUALITY_BENCH_DONE"
