#!/usr/bin/env python3
"""标准化精度与无损性评测脚本（面向 llama-server OpenAI 兼容接口）。

评测 4 大真实基准：
  1. GSM8K（小学/初中多步数学应用题，精确数值匹配）
  2. MMLU-Pro（10 选项跨学科高难推理，覆盖 STEM 与人文）
  3. HumanEval（真实 Python 单元测试子进程沙箱执行 pass@1）
  4. 32K Long-Context NIAH（32K 长上下文多深度大海捞针，专门拷打 KV Cache 量化）

每个配置以严格确定性采样（temperature=0, seed=42）保存逐题答案与耗时，
并可与原版无优化基线计算逐题一致率（Answer Agreement %）。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request


LETTERS = "ABCDEFGHIJ"

HAYSTACK_BLOCK = (
    "In large-scale distributed systems and modern GPU inference engines, engineers balance memory "
    "bandwidth utilization, cache locality, quantization error bounds, and continuous batching "
    "throughput across heterogeneous workloads. Sliding window attention layers constrain local "
    "receptive fields while periodic global attention layers aggregate distant cross-document "
    "dependencies over hundreds of thousands of tokens.\n"
)


def chat_complete(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 3072,
    reasoning_effort: str = "low",
    cache_prompt: bool = False,
    timeout: float = 180.0,
) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason") or "",
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
        "elapsed_s": dt,
    }


def _norm_num(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if m:
        return _norm_num(m.group(1))
    nums = re.findall(r"[+-]?[\d,]+(?:\.\d+)?", answer_text)
    return _norm_num(nums[-1]) if nums else ""


def extract_gsm8k_pred(text: str) -> str:
    for pat in (
        r"FINAL_ANSWER\s*:\s*\$?\s*([+-]?[\d,]+(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*([+-]?[\d,]+(?:\.\d+)?)\s*\}",
        r"####\s*\$?\s*([+-]?[\d,]+(?:\.\d+)?)",
    ):
        hits = re.findall(pat, text, flags=re.IGNORECASE)
        if hits:
            return _norm_num(hits[-1])
    nums = re.findall(r"[+-]?[\d,]+(?:\.\d+)?", text)
    return _norm_num(nums[-1]) if nums else ""


def extract_mmlu_pred(text: str, valid_letters: str) -> str:
    for pat in (
        r"FINAL_ANSWER\s*:\s*\(?([A-J])\)?",
        r"\\boxed\{\s*\(?([A-J])\)?\s*\}",
        r"(?:correct\s+)?answer\s+is\s+\**\(?([A-J])\)?\**",
    ):
        hits = re.findall(pat, text, flags=re.IGNORECASE)
        if hits and hits[-1].upper() in valid_letters:
            return hits[-1].upper()
    tail = text[-300:]
    hits = re.findall(r"\b([A-J])\b", tail)
    for h in reversed(hits):
        if h in valid_letters:
            return h
    return ""


def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = blocks[-1].strip() if blocks else text.strip()
    if f"def {entry_point}" in candidate:
        # Ensure imports from prompt are available if the model omitted top-level imports
        prompt_imports = "\n".join(
            line for line in prompt.splitlines() if line.startswith(("import ", "from "))
        )
        if prompt_imports and prompt_imports not in candidate:
            return prompt_imports + "\n\n" + candidate
        return candidate
    # Model returned only the indented body
    body_lines = candidate.splitlines()
    if body_lines and not body_lines[0].startswith((" ", "\t")):
        body_lines = ["    " + line if line.strip() else "" for line in body_lines]
    return prompt.rstrip() + "\n" + "\n".join(body_lines) + "\n"


def run_humaneval_test(code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(script)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "pass"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:160] if err else f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, str(exc)[:160]
    finally:
        tmp_path.unlink(missing_ok=True)


def eval_gsm8k(base_url: str, model: str, rows: list[dict], workers: int, effort: str) -> dict:
    sys_p = (
        "Solve the math problem concisely. On the very last line, output ONLY: "
        "FINAL_ANSWER: <number>"
    )

    def _one(idx: int, row: dict) -> dict:
        gold = extract_gsm8k_gold(row["answer"])
        resp = chat_complete(base_url, model, sys_p, row["question"], max_tokens=2048, reasoning_effort=effort)
        text = resp["content"] or resp["reasoning"]
        pred = extract_gsm8k_pred(text)
        return {
            "id": idx,
            "gold": gold,
            "pred": pred,
            "ok": pred == gold and bool(gold),
            "finish_reason": resp["finish_reason"],
            "elapsed_s": round(resp["elapsed_s"], 2),
        }

    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, i, r) for i, r in enumerate(rows)]
        for f in as_completed(futs):
            items.append(f.result())
    items.sort(key=lambda x: x["id"])
    correct = sum(1 for x in items if x["ok"])
    return {
        "n": len(items),
        "correct": correct,
        "acc_pct": round(correct / max(1, len(items)) * 100.0, 2),
        "truncated": sum(1 for x in items if x["finish_reason"] == "length"),
        "items": items,
    }


def eval_mmlu_pro(base_url: str, model: str, rows: list[dict], workers: int, effort: str) -> dict:
    sys_p = (
        "Choose the single best option letter (A-J) for this multiple-choice question. "
        "Be concise, and on the very last line output ONLY: FINAL_ANSWER: <LETTER>"
    )

    def _one(idx: int, row: dict) -> dict:
        opts = row["options"]
        valid = LETTERS[: len(opts)]
        opt_text = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(opts))
        user_p = f"Question ({row.get('category', 'general')}):\n{row['question']}\n\nOptions:\n{opt_text}"
        gold = str(row["answer"]).strip().upper()
        resp = chat_complete(base_url, model, sys_p, user_p, max_tokens=2560, reasoning_effort=effort)
        text = resp["content"] or resp["reasoning"]
        pred = extract_mmlu_pred(text, valid)
        return {
            "id": row.get("question_id", idx),
            "category": row.get("category", ""),
            "gold": gold,
            "pred": pred,
            "ok": pred == gold,
            "finish_reason": resp["finish_reason"],
            "elapsed_s": round(resp["elapsed_s"], 2),
        }

    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, i, r) for i, r in enumerate(rows)]
        for f in as_completed(futs):
            items.append(f.result())
    items.sort(key=lambda x: x["id"])
    correct = sum(1 for x in items if x["ok"])
    return {
        "n": len(items),
        "correct": correct,
        "acc_pct": round(correct / max(1, len(items)) * 100.0, 2),
        "truncated": sum(1 for x in items if x["finish_reason"] == "length"),
        "items": items,
    }


def eval_humaneval(base_url: str, model: str, rows: list[dict], workers: int, effort: str) -> dict:
    sys_p = (
        "You are an expert Python programmer. Complete the requested Python function accurately. "
        "Return the complete function (including its signature and imports) inside a single ```python``` code block."
    )

    def _one(idx: int, row: dict) -> dict:
        user_p = f"Complete the following Python function:\n\n```python\n{row['prompt']}\n```"
        resp = chat_complete(base_url, model, sys_p, user_p, max_tokens=2560, reasoning_effort=effort)
        code = extract_python_code(resp["content"], row["prompt"], row["entry_point"])
        ok, status = run_humaneval_test(code, row["test"], row["entry_point"])
        return {
            "id": row["task_id"],
            "ok": ok,
            "status": status,
            "finish_reason": resp["finish_reason"],
            "elapsed_s": round(resp["elapsed_s"], 2),
        }

    items: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, i, r) for i, r in enumerate(rows)]
        for f in as_completed(futs):
            items.append(f.result())
    items.sort(key=lambda x: int(x["id"].split("/")[-1]))
    correct = sum(1 for x in items if x["ok"])
    return {
        "n": len(items),
        "correct": correct,
        "acc_pct": round(correct / max(1, len(items)) * 100.0, 2),
        "truncated": sum(1 for x in items if x["finish_reason"] == "length"),
        "items": items,
    }


def eval_niah_32k(base_url: str, model: str, effort: str, niah_n: int = 4) -> dict:
    all_depths = [0.10, 0.38, 0.66, 0.94] if niah_n <= 4 else [0.05, 0.18, 0.31, 0.44, 0.57, 0.70, 0.83, 0.95]
    depths = all_depths[:niah_n]
    # ~420 blocks * ~72 tokens/block ≈ ~30,200 tokens (~30-32K haystack)
    total_blocks = 420
    sys_p = "Find the exact 8-digit archive passkey hidden inside the document. Output ONLY: PASSKEY: <8-digits>"
    items: list[dict] = []
    for idx, depth in enumerate(depths):
        passkey = f"{73910420 + idx * 13579:08d}"
        pos = max(1, min(total_blocks - 1, int(total_blocks * depth)))
        blocks = [f"[Log-{idx}-{i:04d}] {HAYSTACK_BLOCK}" for i in range(total_blocks)]
        blocks.insert(pos, f"\n[CRITICAL RECORD] The secret archive passkey for this run is {passkey}. Remember it exactly.\n")
        user_p = "".join(blocks) + "\nQuestion: What is the exact 8-digit secret archive passkey mentioned in the document?"
        resp = chat_complete(
            base_url,
            model,
            sys_p,
            user_p,
            max_tokens=512,
            reasoning_effort=effort,
            cache_prompt=False,
            timeout=180.0,
        )
        text = resp["content"] or resp["reasoning"]
        ok = passkey in text
        items.append({
            "depth": depth,
            "gold": passkey,
            "ok": ok,
            "elapsed_s": round(resp["elapsed_s"], 2),
        })
    correct = sum(1 for x in items if x["ok"])
    return {
        "n": len(items),
        "correct": correct,
        "acc_pct": round(correct / max(1, len(items)) * 100.0, 2),
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GSM8K, MMLU-Pro, HumanEval, and 32K NIAH quality suite")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="Muse-Glimmer-1.5-30B")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--gsm8k-n", type=int, default=50)
    parser.add_argument("--mmlu-n", type=int, default=60)
    parser.add_argument("--humaneval-n", type=int, default=50)
    parser.add_argument("--niah-n", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--effort", default="low")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    gsm_rows = json.loads((data_dir / "gsm8k_100.json").read_text(encoding="utf-8"))[: args.gsm8k_n]
    mmlu_all = json.loads((data_dir / "mmlu_pro_stratified.json").read_text(encoding="utf-8"))
    # Evenly pick mmlu_n across all 120 stratified rows (covering all 11 subjects)
    step = max(1, len(mmlu_all) // max(1, args.mmlu_n))
    mmlu_rows = [mmlu_all[i] for i in range(0, len(mmlu_all), step)][: args.mmlu_n]
    he_rows = json.loads((data_dir / "humaneval_164.json").read_text(encoding="utf-8"))[: args.humaneval_n]

    t0 = time.perf_counter()
    gsm = eval_gsm8k(args.base_url.rstrip("/"), args.model, gsm_rows, args.workers, args.effort)
    print(f"[{args.label}] GSM8K    : {gsm['correct']}/{gsm['n']} ({gsm['acc_pct']:.2f}%, trunc={gsm['truncated']})", flush=True)

    mmlu = eval_mmlu_pro(args.base_url.rstrip("/"), args.model, mmlu_rows, args.workers, args.effort)
    print(f"[{args.label}] MMLU-Pro : {mmlu['correct']}/{mmlu['n']} ({mmlu['acc_pct']:.2f}%, trunc={mmlu['truncated']})", flush=True)

    he = eval_humaneval(args.base_url.rstrip("/"), args.model, he_rows, args.workers, args.effort)
    print(f"[{args.label}] HumanEval: {he['correct']}/{he['n']} ({he['acc_pct']:.2f}%, trunc={he['truncated']})", flush=True)

    niah = eval_niah_32k(args.base_url.rstrip("/"), args.model, args.effort, args.niah_n)
    print(f"[{args.label}] NIAH-32K : {niah['correct']}/{niah['n']} ({niah['acc_pct']:.2f}%)", flush=True)

    total_s = round(time.perf_counter() - t0, 1)
    summary = {
        "label": args.label,
        "effort": args.effort,
        "workers": args.workers,
        "elapsed_s": total_s,
        "gsm8k": gsm,
        "mmlu_pro": mmlu,
        "humaneval": he,
        "niah_32k": niah,
    }
    Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.label}] DONE in {total_s}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
