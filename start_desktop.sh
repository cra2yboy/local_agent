#!/usr/bin/env bash
# 在实验室 A100 上启动 llama-server，供自带 WebUI、DSH 桌面端及后续 local_agent WebUI 后端使用。
# 模型: Muse-Glimmer-1.5-30B (Q4_K_M GGUF) + MMQ + DFlash2/N-gram 级联投机解码 + FlashAttention + KV q8_0
#       + 8 槽 1M 统一 KV 池（主代理单槽最高 512K，最多 8 路 256K Subagent 动态共享池并发，实测零精度损失）。

set -euo pipefail

PROJECT_ROOT="/mnt/data/xfh/local_agent"
LLAMA_ROOT="/mnt/data/xfh/llama.cpp"
MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/models/Muse-Glimmer-1.5-30B.gguf}"
DRAFT_PATH="${DRAFT_PATH:-$PROJECT_ROOT/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"

# 优先使用实测更快且 100% 无损的 MMQ 旁路构建，缺失时自动回退原构建。
DEFAULT_SERVER="$LLAMA_ROOT/build-cuda124-mmq/bin/llama-server"
if [[ ! -x "$DEFAULT_SERVER" ]]; then
    DEFAULT_SERVER="$LLAMA_ROOT/build-cuda124b/bin/llama-server"
fi
LLAMA_SERVER="${LLAMA_SERVER:-$DEFAULT_SERVER}"

# 默认使用物理 3 号 A100（NUMA Node 1: CPUs 28-55），可通过 CUDA_DEVICE / NUMA_CPUS 覆盖。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-3}"
NUMA_CPUS="${NUMA_CPUS:-28-55}"

MODEL_ALIAS="${LLAMA_ALIAS:-Muse-Glimmer-1.5-30B}"
# 1M (1,048,576) 统一共享 KV 池 + 8 并发槽位 + 单槽上限 512K (524,288)，支撑 512K 主上下文与最高 8 路 256K Subagent。
POOL_CONTEXT_TOKENS="${LLAMA_CONTEXT:-1048576}"
PER_SLOT_CONTEXT_TOKENS="${LLAMA_PER_SLOT_CONTEXT:-524288}"
PARALLEL_SLOTS="${LLAMA_PARALLEL:-8}"
HOST_ADDR="${LLAMA_HOST:-127.0.0.1}"
PORT="${LLAMA_PORT:-18080}"
KV_TYPE="${LLAMA_KV_TYPE:-q8_0}"

# KV 缓存保护与持久化优化：
# - 提高 slot 相似度阈值至 0.35，防止 DSH 后台自动起标题等短请求 (sim~0.14) 误撞并冲掉 100K 主会话热槽位
# - 扩大 RAM 缓存至 32 GiB，并开启 12 GiB 上限的私有硬盘缓存 (chmod 700)，支持跨重启/跨槽位恢复长上下文 KV
# - 细化 SWA 上下文检查点 (64 个 / 步长 2048)，提升重试、编辑与共享 system+tools 前缀的命中率
SLOT_SIMILARITY="${LLAMA_SLOT_SIMILARITY:-0.35}"
CACHE_RAM_MIB="${LLAMA_CACHE_RAM_MIB:-32768}"
CACHE_DISK_DIR="${LLAMA_CACHE_DISK_DIR:-$PROJECT_ROOT/logs/kv_cache}"
CACHE_DISK_MAX_MIB="${LLAMA_CACHE_DISK_MAX_MIB:-12288}"
CACHE_DISK_MIN_TOKENS="${LLAMA_CACHE_DISK_MIN_TOKENS:-2048}"
CTX_CHECKPOINTS="${LLAMA_CTX_CHECKPOINTS:-64}"
CHECKPOINT_MIN_STEP="${LLAMA_CHECKPOINT_MIN_STEP:-2048}"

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

# 默认强制开启 FlashAttention，防止长上下文下显存暴涨到 70+ GB。
FLASH_ATTN="${LLAMA_FLASH_ATTN:-on}"
BATCH_SIZE="${LLAMA_BATCH_SIZE:-2048}"
UBATCH_SIZE="${LLAMA_UBATCH_SIZE:-512}"
REPACK_ARGS=(--repack)
if [[ "${LLAMA_REPACK:-1}" != "1" ]]; then
    REPACK_ARGS=(--no-repack)
fi

KV_POOL_ARGS=(--kv-unified --kv-unified-per-slot "$PER_SLOT_CONTEXT_TOKENS")
if (( PARALLEL_SLOTS <= 1 )); then
    KV_POOL_ARGS=(--kv-unified-per-slot "$PER_SLOT_CONTEXT_TOKENS")
fi

CACHE_ARGS=(
    --slot-prompt-similarity "$SLOT_SIMILARITY"
    --cache-ram "$CACHE_RAM_MIB"
    --ctx-checkpoints "$CTX_CHECKPOINTS"
    --checkpoint-min-step "$CHECKPOINT_MIN_STEP"
)
CACHE_DISK_DESC="关闭"
if [[ "${DISABLE_CACHE_DISK:-0}" != "1" && -n "$CACHE_DISK_DIR" ]]; then
    mkdir -p "$CACHE_DISK_DIR"
    chmod 700 "$CACHE_DISK_DIR"
    CACHE_ARGS+=(
        --cache-disk "$CACHE_DISK_DIR"
        --cache-disk-max-size "$CACHE_DISK_MAX_MIB"
        --cache-disk-min-tokens "$CACHE_DISK_MIN_TOKENS"
    )
    CACHE_DISK_DESC="${CACHE_DISK_DIR} (上限 ${CACHE_DISK_MAX_MIB} MiB, >=${CACHE_DISK_MIN_TOKENS} tok)"
fi

# API Key 鉴权（优先使用 --api-key-file，避免在多用户服务器 ps 命令行暴露密钥）
API_KEY_FILE="${LLAMA_API_KEY_FILE:-$PROJECT_ROOT/.api_keys}"
AUTH_ARGS=()
AUTH_DESC="关闭"
if [[ "${DISABLE_API_KEY:-0}" != "1" ]]; then
    if [[ -n "${LLAMA_API_KEY:-}" ]]; then
        AUTH_ARGS=(--api-key "$LLAMA_API_KEY")
        AUTH_DESC="已开启 (env LLAMA_API_KEY)"
    elif [[ -f "$API_KEY_FILE" ]] && grep -qE '^[[:space:]]*[^#[:space:]]' "$API_KEY_FILE"; then
        KEY_COUNT="$(grep -cE '^[[:space:]]*[^#[:space:]]' "$API_KEY_FILE")"
        AUTH_ARGS=(--api-key-file "$API_KEY_FILE")
        AUTH_DESC="已开启 (${API_KEY_FILE}, 共 ${KEY_COUNT} 个 Key)"
    fi
fi

cat <<INFO
========================================
llama-server WebUI / OpenAI API 即将启动
  二进制版本:   ${LLAMA_SERVER}
  监听地址:     http://${HOST_ADDR}:${PORT}
  OpenAI API:   http://${HOST_ADDR}:${PORT}/v1
  模型别名:     ${MODEL_ALIAS}
  API 鉴权:     ${AUTH_DESC}
  物理 GPU:     ${CUDA_VISIBLE_DEVICES} (NUMA CPUs: ${NUMA_CPUS})
  统一 KV 池:   ${POOL_CONTEXT_TOKENS} tokens | 单槽上限: ${PER_SLOT_CONTEXT_TOKENS} tokens
  并发槽位:     ${PARALLEL_SLOTS} | KV Cache: ${KV_TYPE} | FlashAttn: ${FLASH_ATTN}
  缓存保护:     similarity=${SLOT_SIMILARITY} | RAM=${CACHE_RAM_MIB} MiB | SWA检查点=${CTX_CHECKPOINTS}x${CHECKPOINT_MIN_STEP}
  磁盘缓存:     ${CACHE_DISK_DESC}
  投机解码:     ${ENABLE_DFLASH:-1} (${DRAFT_SPEC_TYPE}, n_max=${DRAFT_N_MAX}, backend_sampling=${DRAFT_BACKEND_SAMPLING})
========================================
INFO

CMD=(
    "$LLAMA_SERVER"
    --model "$MODEL_PATH"
    --alias "$MODEL_ALIAS"
    --host "$HOST_ADDR"
    --port "$PORT"
    "${AUTH_ARGS[@]}"
    --ctx-size "$POOL_CONTEXT_TOKENS"
    --parallel "$PARALLEL_SLOTS"
    "${KV_POOL_ARGS[@]}"
    "${CACHE_ARGS[@]}"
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

# 仅绑定本机 127.0.0.1，通过安全 SSH 隧道 / ZeroTier 转发访问，不直接暴露到校园网或公网。
if [[ -n "$NUMA_CPUS" ]] && command -v taskset >/dev/null 2>&1; then
    exec taskset -c "$NUMA_CPUS" "${CMD[@]}"
else
    exec "${CMD[@]}"
fi
