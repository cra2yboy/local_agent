#!/usr/bin/env python3
"""压测 local_agent 最大并发子代理数 (默认 16) 下的并发聚合吞吐、单路 TPS 与首字延迟分布。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import statistics
import time
import urllib.request
import uuid


SHARED_SYSTEM_CONTEXT = (
    "You are a read-only investigation subagent inside local_agent analyzing a production "
    "Python and CUDA inference codebase. Produce concise, structured engineering notes with "
    "clear bullet points covering root causes, bottlenecks, edge cases, and verification steps.\n"
) * 16  # ~650 tokens of realistic shared subagent system/project context


TASKS = [
    "Analyze memory bandwidth vs tensor-core bottlenecks in Q4_K_M matrix-vector and matrix-matrix CUDA kernels.",
    "Review SQLite WAL concurrency hazards when 16 async subagents write session events simultaneously.",
    "Compare FlashAttention sliding-window KV cache growth against full-attention KV cache over 256K tokens.",
    "Evaluate DFlash-2 block diffusion speculative decoding acceptance rates across prose vs structured code.",
    "Audit SSH jump-host failover and local port forwarding recovery edge cases under NAT rebinding.",
    "Design backpressure and bounded semaphore scheduling for multi-agent tool execution in asyncio.",
    "Compare q8_0 vs q4_0 vs f16 KV cache quantization accuracy and memory bandwidth savings on A100.",
    "Analyze context compaction strategies that preserve atomic tool-call / tool-result pairs.",
    "Inspect NUMA locality impact when pinning llama-server CPU threads to the GPU PCIe root complex.",
    "Evaluate continuous batching slot allocation when mixing one long 64K session with short subagents.",
    "Audit sandboxed filesystem tool path traversal protections including symlinks and relative paths.",
    "Analyze HTTP SSE streaming buffering, partial chunk decoding, and timeout cancellation behavior.",
    "Compare single-slot high-TPS serving vs 16-slot parallel batching for fan-out subagent workloads.",
    "Design a health-check and graceful draining protocol for zero-downtime llama-server restarts.",
    "Review CUDA Graph capture limits when batch sizes fluctuate under concurrent speculative decoding.",
    "Evaluate prompt prefix caching hit rates when 16 subagents share a common repository summary.",
]


def run_one_subagent(
    idx: int,
    base_url: str,
    n_predict: int,
    shared_prefix: bool,
    nonce: str,
    timeout: float,
) -> dict:
    task_desc = TASKS[idx % len(TASKS)]
    if shared_prefix:
        prompt = f"[Run={nonce}]\n{SHARED_SYSTEM_CONTEXT}\n[Subagent #{idx+1}] Task: {task_desc}\nAnalysis:\n"
    else:
        prompt = f"[Run={nonce}-Agent={idx+1}]\n{SHARED_SYSTEM_CONTEXT}\n[Subagent #{idx+1}] Task: {task_desc}\nAnalysis:\n"

    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": True,
        "stream": True,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    first_t: float | None = None
    last_obj: dict = {}
    chunks = 0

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
            if content and first_t is None:
                first_t = time.perf_counter()
            if content:
                chunks += 1
            last_obj = obj

    t_end = time.perf_counter()
    timings = last_obj.get("timings", {}) or {}
    pred_n = int(timings.get("predicted_n", chunks) or 0)
    prompt_n = int(timings.get("prompt_n", 0) or 0)
    cache_n = int(timings.get("cache_n", 0) or 0)
    tg_tps = float(timings.get("predicted_per_second", 0.0) or 0.0)
    draft_n = int(timings.get("draft_n", 0) or 0)
    draft_acc = int(timings.get("draft_n_accepted", 0) or 0)
    ttft_ms = ((first_t - t_start) * 1000.0) if first_t is not None else ((t_end - t_start) * 1000.0)
    total_ms = (t_end - t_start) * 1000.0

    return {
        "idx": idx + 1,
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "predicted_n": pred_n,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "server_tg_tps": tg_tps,
        "effective_tps": pred_n / max((t_end - (first_t or t_start)), 1e-6),
        "draft_n": draft_n,
        "draft_acc": draft_acc,
    }


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark concurrent subagent throughput")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--n-predict", type=int, default=256)
    parser.add_argument("--shared-prefix", action="store_true", help="Share system prefix across all subagents")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--label", default="default")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    nonce = uuid.uuid4().hex[:10]

    t_wall_start = time.perf_counter()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                run_one_subagent,
                i,
                base_url,
                args.n_predict,
                args.shared_prefix,
                nonce,
                args.timeout,
            )
            for i in range(args.concurrency)
        ]
        for fut in as_completed(futs):
            results.append(fut.result())
    t_wall_total = time.perf_counter() - t_wall_start

    results.sort(key=lambda r: r["idx"])
    total_gen = sum(r["predicted_n"] for r in results)
    total_prompt = sum(r["prompt_n"] for r in results)
    total_cache = sum(r["cache_n"] for r in results)
    total_draft = sum(r["draft_n"] for r in results)
    total_draft_acc = sum(r["draft_acc"] for r in results)
    ttfts = [r["ttft_ms"] for r in results]
    tgs = [r["server_tg_tps"] for r in results if r["server_tg_tps"] > 0]
    agg_gen_tps = total_gen / max(t_wall_total, 1e-6)
    agg_all_tps = (total_gen + total_prompt) / max(t_wall_total, 1e-6)
    draft_pct = (total_draft_acc / total_draft * 100.0) if total_draft else 0.0

    print(f"=== Subagent Concurrency Benchmark [{args.label}] (N={args.concurrency}, n_predict={args.n_predict}, shared_prefix={args.shared_prefix}) ===")
    print(f"  总耗时 (Wall Clock)    : {t_wall_total:.2f} s")
    print(f"  总生成 / 总新算 / 缓存 : gen={total_gen} tok | prompt={total_prompt} tok | cache={total_cache} tok")
    print(f"  聚合生成吞吐 (Agg TG)  : {agg_gen_tps:.1f} tok/s  (含预填充总吞吐: {agg_all_tps:.1f} tok/s)")
    print(
        f"  单路生成速率 (Per-Req) : avg={statistics.mean(tgs) if tgs else 0:.1f} t/s | "
        f"min={min(tgs) if tgs else 0:.1f} t/s | max={max(tgs) if tgs else 0:.1f} t/s"
    )
    print(
        f"  首字延迟 TTFT 分布     : P50={pct(ttfts, 50):.1f} ms | P95={pct(ttfts, 95):.1f} ms | "
        f"Max={max(ttfts):.1f} ms | Min={min(ttfts):.1f} ms"
    )
    print(f"  草稿接受率 (DFlash)    : {total_draft_acc}/{total_draft} ({draft_pct:.1f}%)")


if __name__ == "__main__":
    main()
