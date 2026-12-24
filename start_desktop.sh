#!/usr/bin/env bash
# 在实验室 A100 上启动 llama-server，供自带 WebUI、DSH 桌面端及后续 local_agent WebUI 后端使用。
# 模型: Muse-Glimmer-1.5-30B (Q4_K_M GGUF) + DFlash2/N-gram 级联投机解码（默认开启）+ FlashAttention + KV q8_0。

set -euo pipefail

PROJECT_ROOT="/mnt/data/xfh/local_agent"
LLAMA_ROOT="/mnt/data/xfh/llama.cpp"
MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/models/Muse-Glimmer-1.5-30B.gguf}"
DRAFT_PATH="${DRAFT_PATH:-$PROJECT_ROOT/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"

# 优先使用实测更快的 MMQ 旁路构建（DFlash 批量验证 +7%~+9%），缺失时自动回退原构建。
DEFAULT_SERVER="$LLAMA_ROOT/build-cuda124-mmq/bin/llama-server"
if [[ ! -x "$DEFAULT_SERVER" ]]; then
    DEFAULT_SERVER="$LLAMA_ROOT/build-cuda124b/bin/llama-server"
fi
LLAMA_SERVER="${LLAMA_SERVER:-$DEFAULT_SERVER}"

# 默认使用物理 3 号 A100（NUMA Node 1: CPUs 28-55），可通过 CUDA_DEVICE / NUMA_CPUS 覆盖。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-3}"
NUMA_CPUS="${NUMA_CPUS:-28-55}"

MODEL_ALIAS="${LLAMA_ALIAS:-Muse-Glimmer-1.5-30B}"
CONTEXT_TOKENS="${LLAMA_CONTEXT:-262144}"
PARALLEL_SLOTS="${LLAMA_PARALLEL:-1}"
PORT="${LLAMA_PORT:-18080}"
KV_TYPE="${LLAMA_KV_TYPE:-q8_0}"

if [[ ! -x "$LLAMA_SERVER" ]]; then
    echo "找不到已编译的 llama-server: $LLAMA_SERVER" >&2
    exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "找不到主模型: $MODEL_PATH" >&2
    exit 1
fi

DRAFT_SPEC_TYPE="${DRAFT_SPEC_TYPE:-draft-dflash2,ngram-mod,ngram-map-k4v}"
DRAFT_N_MAX="${DRAFT_N_MAX:-7}"
DRAFT_BACKEND_SAMPLING="${DRAFT_BACKEND_SAMPLING:-1}"

DRAFT_ARGS=()
if [[ "${ENABLE_DFLASH:-1}" == "1" ]]; then
    if [[ ! -f "$DRAFT_PATH" ]]; then
        echo "找不到 DFlash 草稿模型: $DRAFT_PATH" >&2
        exit 1
    fi
    DRAFT_ARGS=(
        --spec-draft-model "$DRAFT_PATH"
        --spec-type "$DRAFT_SPEC_TYPE"
        --spec-draft-n-max "$DRAFT_N_MAX"
    )
    if [[ "$DRAFT_BACKEND_SAMPLING" == "1" ]]; then
        DRAFT_ARGS+=(--spec-draft-backend-sampling)
    fi
fi

THREAD_ARGS=(
    --threads "${LLAMA_THREADS:-16}"
    --threads-batch "${LLAMA_THREADS_BATCH:-${LLAMA_THREADS:-16}}"
    --threads-draft "${LLAMA_DRAFT_THREADS:-16}"
)

# 默认强制开启 FlashAttention，防止 256K 上下文下显存暴涨到 70+ GB。
FLASH_ATTN="${LLAMA_FLASH_ATTN:-on}"
BATCH_SIZE="${LLAMA_BATCH_SIZE:-2048}"
UBATCH_SIZE="${LLAMA_UBATCH_SIZE:-512}"
REPACK_ARGS=(--repack)
if [[ "${LLAMA_REPACK:-1}" != "1" ]]; then
    REPACK_ARGS=(--no-repack)
fi

cat <<INFO
========================================
llama-server WebUI / OpenAI API 即将启动
  二进制版本: ${LLAMA_SERVER}
  监听地址:   http://127.0.0.1:${PORT}
  OpenAI API: http://127.0.0.1:${PORT}/v1
  模型别名:   ${MODEL_ALIAS}
  物理 GPU:   ${CUDA_VISIBLE_DEVICES} (NUMA CPUs: ${NUMA_CPUS})
  每槽上下文: ${CONTEXT_TOKENS} tokens | KV Cache: ${KV_TYPE} | FlashAttn: ${FLASH_ATTN}
  并发槽位:   ${PARALLEL_SLOTS}
  投机解码:   ${ENABLE_DFLASH:-1} (${DRAFT_SPEC_TYPE}, n_max=${DRAFT_N_MAX}, backend_sampling=${DRAFT_BACKEND_SAMPLING})
========================================
INFO

CMD=(
    "$LLAMA_SERVER"
    --model "$MODEL_PATH"
    --alias "$MODEL_ALIAS"
    --host 127.0.0.1
    --port "$PORT"
    --ctx-size "$CONTEXT_TOKENS"
    --parallel "$PARALLEL_SLOTS"
    --kv-unified-per-slot "$CONTEXT_TOKENS"
    --batch-size "$BATCH_SIZE"
    --ubatch-size "$UBATCH_SIZE"
    --n-gpu-layers 999
    --flash-attn "$FLASH_ATTN"
    -ctk "$KV_TYPE"
    -ctv "$KV_TYPE"
    --jinja
    "${REPACK_ARGS[@]}"
    "${THREAD_ARGS[@]}"
    "${DRAFT_ARGS[@]}"
)

# 仅绑定本机 127.0.0.1，通过 Mac SSH 隧道访问，不暴露到校园网或公网（不设 API key，供两人共用）。
if [[ -n "$NUMA_CPUS" ]] && command -v taskset >/dev/null 2>&1; then
    exec taskset -c "$NUMA_CPUS" "${CMD[@]}"
else
    exec "${CMD[@]}"
fi
