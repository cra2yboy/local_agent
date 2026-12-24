#!/usr/bin/env python3
"""测量 llama-server 的冷预填充首字延迟 (Cold TTFT)、KV 缓存命中首字延迟 (Warm TTFT)、
预填充速率 (PP)、单 Token 生成间隔 (TPOT/ITL) 与投机解码完整指标。"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid


BASE_PARAGRAPH = (
    "In modern GPU inference systems, sliding window attention and grouped-query attention "
    "dramatically reduce KV cache footprint across long agent sessions, allowing 256K context "
    "windows to coexist with quantized dense 30B weights on a single 80GB A100 PCIe accelerator. "
    "Meanwhile, block-diffusion speculative decoding (DFlash-2) cascaded with N-gram pattern "
    "matchers verifies multiple candidate tokens in parallel, shifting decode toward compute-bound "
    "matrix-matrix quantized (MMQ) tensor core kernels.\n"
)

PROMPT_TECH = (
    "You are a concise assistant. Generate a coherent technical explanation about GPU memory "
    "bandwidth, KV cache quantization, and block-diffusion speculative decoding on NVIDIA A100 GPUs."
)
PROMPT_CODE = (
    "Write a complete, well-structured Python module implementing an async rate-limited HTTP client "
    "with exponential backoff, structured logging, unit tests, and type annotations."
)


def post_json(url: str, payload: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize_len(base_url: str, text: str) -> int:
    data = post_json(f"{base_url}/tokenize", {"content": text})
    return len(data.get("tokens", []))


def build_prefix_of_tokens(base_url: str, target_tokens: int) -> str:
    salt = f"SessionNonce-{uuid.uuid4().hex[:12]}\n"
    sample_block = f"[Block 0000] {BASE_PARAGRAPH}"
    unit_tokens = max(1, tokenize_len(base_url, sample_block))
    repeats = max(1, int((target_tokens - 32) / unit_tokens))
    chunks = [salt] + [f"[Block {idx:05d}] {BASE_PARAGRAPH}" for idx in range(repeats)]
    text = "".join(chunks)
    cur = tokenize_len(base_url, text)
    if cur < target_tokens - 64:
        extra = max(1, int((target_tokens - cur) / unit_tokens))
        base_idx = len(chunks) - 1
        chunks.extend(f"[Block {base_idx + i:05d}] {BASE_PARAGRAPH}" for i in range(extra))
        text = "".join(chunks)
        cur = tokenize_len(base_url, text)
    while cur > target_tokens + 64 and len(chunks) > 2:
        drop = max(1, int((cur - target_tokens) / unit_tokens))
        chunks = chunks[:-drop] if drop < len(chunks) - 1 else chunks[:2]
        text = "".join(chunks)
        cur = tokenize_len(base_url, text)
    return text


def stream_completion(
    base_url: str,
    prompt: str,
    n_predict: int,
    cache_prompt: bool,
    timeout: float = 900.0,
) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": cache_prompt,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    first_token_t: float | None = None
    last_obj: dict = {}
    token_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            obj = json.loads(body)
            content = obj.get("content", "")
            if content and first_token_t is None:
                first_token_t = time.perf_counter()
            if content:
                token_chunks += 1
            last_obj = obj

    t_end = time.perf_counter()
    timings = last_obj.get("timings", {}) or {}
    ttft_ms = (first_token_t - t_start) * 1000.0 if first_token_t is not None else (t_end - t_start) * 1000.0
    total_ms = (t_end - t_start) * 1000.0

    tg_tps = float(timings.get("predicted_per_second", 0.0) or 0.0)
    pp_tps = float(timings.get("prompt_per_second", 0.0) or 0.0)
    prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    predicted_ms = float(timings.get("predicted_ms", 0.0) or 0.0)
    cache_n = int(timings.get("cache_n", last_obj.get("tokens_cached", 0)) or 0)
    prompt_n = int(timings.get("prompt_n", 0) or 0)
    predicted_n = int(timings.get("predicted_n", token_chunks) or 0)
    draft_n = int(timings.get("draft_n", 0) or 0)
    draft_acc = int(timings.get("draft_n_accepted", 0) or 0)
    tpot_ms = (1000.0 / tg_tps) if tg_tps > 0 else 0.0

    return {
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "pp_tps": pp_tps,
        "ttft_ms": ttft_ms,
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "tg_tps": tg_tps,
        "tpot_ms": tpot_ms,
        "total_ms": total_ms,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_acc_pct": (draft_acc / draft_n * 100.0) if draft_n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Cold TTFT, KV Cache-Hit TTFT, PP, TPOT & Decode TPS")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080", help="llama-server base URL")
    parser.add_argument(
        "--lengths",
        default="512,4096,16384,32768",
        help="Comma-separated prompt token lengths for Cold vs Warm Cache-Hit TTFT",
    )
    parser.add_argument("--skip-decode", action="store_true", help="Skip 256/512 decode benchmark")
    parser.add_argument("--json-out", default="", help="Optional path to save raw JSON report")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]

    # Warm up CUDA graphs with a tiny request first so measurements reflect steady state
    _ = stream_completion(base_url, "Warmup: hi", n_predict=8, cache_prompt=False)

    report = {"base_url": base_url, "prefill_cache": [], "decode": []}

    print("=== 1. 冷预填充 TTFT vs KV Cache 命中首字延迟 (stream=true) ===")
    print(
        f"{'场景':<18s} | {'缓存命中':>8s} | {'新算Token':>9s} | {'Server PP':>10s} | "
        f"{'端到端 TTFT':>11s} | {'生成 TPS':>9s} | {'TPOT':>8s}"
    )
    print("-" * 92)

    for target_len in lengths:
        prefix = build_prefix_of_tokens(base_url, target_len)
        cold_prompt = prefix + "\n\nQuestion: Give a one-sentence technical summary.\nAnswer:"
        warm_prompt = (
            prefix
            + "\n\nFollow-up question: List two concrete engineering trade-offs from the text above.\nAnswer:"
        )

        cold = stream_completion(base_url, cold_prompt, n_predict=64, cache_prompt=True)
        warm = stream_completion(base_url, warm_prompt, n_predict=64, cache_prompt=True)

        report["prefill_cache"].append({"target_tokens": target_len, "cold": cold, "warm": warm})

        print(
            f"Cold ~{target_len:<6d}     | {cold['cache_n']:>8d} | {cold['prompt_n']:>9d} | "
            f"{cold['pp_tps']:>7.1f} t/s | {cold['ttft_ms']:>8.1f} ms | "
            f"{cold['tg_tps']:>6.1f} t/s | {cold['tpot_ms']:>5.1f} ms"
        )
        print(
            f"Warm ~{target_len:<6d} Hit | {warm['cache_n']:>8d} | {warm['prompt_n']:>9d} | "
            f"{warm['pp_tps']:>7.1f} t/s | {warm['ttft_ms']:>8.1f} ms | "
            f"{warm['tg_tps']:>6.1f} t/s | {warm['tpot_ms']:>5.1f} ms"
        )

    if not args.skip_decode:
        print("\n=== 2. 线上最终配置生成吞吐与投机解码指标 (MMQ + DFlash2/N-gram + bksamp + KV q8_0) ===")
        for label, prompt, n_pred in (
            ("tech_256", PROMPT_TECH, 256),
            ("code_256", PROMPT_CODE, 256),
            ("tech_512", PROMPT_TECH, 512),
        ):
            res = stream_completion(base_url, prompt, n_predict=n_pred, cache_prompt=False)
            report["decode"].append({"label": label, "n_predict": n_pred, **res})
            print(
                f"  [{label:8s}] TTFT={res['ttft_ms']:6.1f} ms | PP={res['pp_tps']:6.1f} t/s | "
                f"TG={res['tg_tps']:6.1f} t/s | TPOT={res['tpot_ms']:5.1f} ms/tok | "
                f"draft={res['draft_n_accepted']}/{res['draft_n']} ({res['draft_acc_pct']:4.1f}%)"
            )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
