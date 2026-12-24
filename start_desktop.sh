#!/usr/bin/env bash
# 在实验室 A100 上启动 llama-server，供自带 WebUI、DSH 桌面端及后续 local_agent WebUI 后端使用。
# 模型: Muse-Glimmer-1.5-30B (Q4_K_M GGUF) + DFlash2 草稿模型（默认开启）。

set -euo pipefail

PROJECT_ROOT="/mnt/data/xfh/local_agent"
LLAMA_ROOT="/mnt/data/xfh/llama.cpp"
MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/models/Muse-Glimmer-1.5-30B.gguf}"
DRAFT_PATH="${DRAFT_PATH:-$PROJECT_ROOT/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
LLAMA_SERVER="${LLAMA_SERVER:-$LLAMA_ROOT/build-cuda124b/bin/llama-server}"

# 默认使用物理 4 号 A100，可通过 CUDA_DEVICE 覆盖。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-4}"

MODEL_ALIAS="${LLAMA_ALIAS:-Muse-Glimmer-1.5-30B}"
CONTEXT_TOKENS="${LLAMA_CONTEXT:-262144}"
PARALLEL_SLOTS="${LLAMA_PARALLEL:-1}"
PORT="${LLAMA_PORT:-18080}"

if [[ ! -x "$LLAMA_SERVER" ]]; then
    echo "找不到已编译的 llama-server: $LLAMA_SERVER" >&2
    exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "找不到主模型: $MODEL_PATH" >&2
    exit 1
fi

DRAFT_ARGS=()
if [[ "${ENABLE_DFLASH:-1}" == "1" ]]; then
    if [[ ! -f "$DRAFT_PATH" ]]; then
        echo "找不到 DFlash 草稿模型: $DRAFT_PATH" >&2
        exit 1
    fi
    DRAFT_ARGS=(
        --spec-draft-model "$DRAFT_PATH"
        --spec-type draft-dflash2
        --spec-draft-n-max "${DRAFT_N_MAX:-7}"
    )
fi

THREAD_ARGS=(
    --threads "${LLAMA_THREADS:-16}"
    --threads-batch "${LLAMA_THREADS_BATCH:-${LLAMA_THREADS:-16}}"
    --threads-draft "${LLAMA_DRAFT_THREADS:-16}"
)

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
  监听地址: http://127.0.0.1:${PORT}
  OpenAI API: http://127.0.0.1:${PORT}/v1
  模型别名: ${MODEL_ALIAS}
  物理 GPU: ${CUDA_VISIBLE_DEVICES}
  每槽上下文: ${CONTEXT_TOKENS} tokens
  并发槽位: ${PARALLEL_SLOTS}
  DFlash: ${ENABLE_DFLASH:-1} (n_max=${DRAFT_N_MAX:-7})
========================================
INFO

# 仅绑定本机 127.0.0.1，通过 Mac SSH 隧道访问，不暴露到校园网或公网（不设 API key，供两人共用）。
exec "$LLAMA_SERVER" \
    --model "$MODEL_PATH" \
    --alias "$MODEL_ALIAS" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --ctx-size "$CONTEXT_TOKENS" \
    --parallel "$PARALLEL_SLOTS" \
    --kv-unified-per-slot "$CONTEXT_TOKENS" \
    --batch-size "$BATCH_SIZE" \
    --ubatch-size "$UBATCH_SIZE" \
    --n-gpu-layers 999 \
    --flash-attn "$FLASH_ATTN" \
    --jinja \
    "${REPACK_ARGS[@]}" \
    "${THREAD_ARGS[@]}" \
    "${DRAFT_ARGS[@]}"
