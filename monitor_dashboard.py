#!/usr/bin/env python3
"""
Local Agent Monitor Dashboard — Multi-Client Per-Conversation Telemetry & Cost Panel.

Zero external dependencies (Python 3 stdlib only). Binds to 127.0.0.1:18089 by default.
Aggregates & separates per-conversation metrics across:
  1. WorkBuddy AI (~/.workbuddy-ai/workbuddy.db + ~/.workbuddy-ai/projects/**/*.jsonl)
  2. DeepSeek Harness / DSH (~/.dsh/sessions/**/session.v4.jsonl.zstd + session_projcache)
  3. Live Lab A100 llama-server (http://127.0.0.1:18080/slots,/props + optional SSH log/GPU poll)

Supports per-conversation drill-down, full subagent trees, side-by-side conversation comparison,
cache hit rates, TPS, draft acceptance, and editable API reference cost / local savings.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Default pricing table in USD per 1,000,000 tokens
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "Muse-Glimmer-1.5-30B": {"in": 0.30, "cache_read": 0.04, "cache_write": 0.0, "out": 1.20},
    "meta/muse-glimmer-1.5": {"in": 0.30, "cache_read": 0.04, "cache_write": 0.0, "out": 1.20},
    "hy4std": {"in": 0.834, "cache_read": 0.042, "cache_write": 0.0, "out": 2.501},
    "hy4": {"in": 0.834, "cache_read": 0.042, "cache_write": 0.0, "out": 2.501},
    "hy4flash": {"in": 0.070, "cache_read": 0.003, "cache_write": 0.0, "out": 0.281},
    "hy4.1-flash": {"in": 0.070, "cache_read": 0.003, "cache_write": 0.0, "out": 0.281},
    "deepseek-flash": {"in": 0.14, "cache_read": 0.003, "cache_write": 0.0, "out": 0.56},
    "deepseek-v4-flash": {"in": 0.14, "cache_read": 0.003, "cache_write": 0.0, "out": 0.56},
    "deepseek-v4-pro": {"in": 0.63, "cache_read": 0.021, "cache_write": 0.0, "out": 1.88},
    "_default": {"in": 0.30, "cache_read": 0.04, "cache_write": 0.0, "out": 1.20},
}

HOME = Path.home()
DSH_SESSIONS_DIR = HOME / ".dsh" / "sessions"
DSH_PROJCACHE_DIR = HOME / ".dsh" / "storages" / "session_projcache" / "sessions"
WB_DIR = HOME / ".workbuddy-ai"
WB_DB_PATH = WB_DIR / "workbuddy.db"
WB_PROJECTS_DIR = WB_DIR / "projects"
WB_MODELS_PATH = WB_DIR / "models.json"
DSH_PATCH_PATH = HOME / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml"

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _read_local_api_key() -> str:
    env_key = os.environ.get("LLAMA_API_KEY", "").strip()
    if env_key:
        return env_key
    # Try WorkBuddy models.json
    if WB_MODELS_PATH.exists():
        try:
            arr = json.loads(WB_MODELS_PATH.read_text(encoding="utf-8"))
            if isinstance(arr, list):
                for m in arr:
                    if isinstance(m, dict) and "18080" in str(m.get("url", "")) and m.get("apiKey"):
                        return str(m["apiKey"]).strip()
        except Exception:
            pass
    # Try DSH cordis.patch.yml
    if DSH_PATCH_PATH.exists():
        try:
            txt = DSH_PATCH_PATH.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"Authorization:\s*Bearer\s+([^\s'\"#]+)", txt)
            if m and m.group(1) != "local":
                return m.group(1).strip()
        except Exception:
            pass
    return ""


def _parse_iso_ms(val: Any) -> int:
    if isinstance(val, (int, float)):
        v = int(val)
        return v * 1000 if 0 < v < 10_000_000_000 else v
    if isinstance(val, str) and val.strip():
        s = val.strip()
        if s.isdigit():
            v = int(s)
            return v * 1000 if 0 < v < 10_000_000_000 else v
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return int(datetime.datetime.fromisoformat(s).timestamp() * 1000)
        except Exception:
            return 0
    return 0


def _estimate_cost_usd(
    model: str,
    uncached_in: int,
    cache_read: int,
    cache_write: int,
    output: int,
    pricing: dict[str, dict[str, float]] = DEFAULT_PRICING,
) -> float:
    m_low = (model or "").lower()
    rate = pricing.get(model)
    if rate is None:
        for k, v in pricing.items():
            if k != "_default" and k.lower() in m_low:
                rate = v
                break
    if rate is None:
        if "glimmer" in m_low:
            rate = pricing["Muse-Glimmer-1.5-30B"]
        elif "hy4" in m_low and "flash" in m_low:
            rate = pricing["hy4flash"]
        elif "hy4" in m_low:
            rate = pricing["hy4std"]
        elif "flash" in m_low:
            rate = pricing["deepseek-flash"]
        elif "pro" in m_low:
            rate = pricing["deepseek-v4-pro"]
        else:
            rate = pricing["_default"]
    return (
        uncached_in * rate.get("in", 0.30)
        + cache_read * rate.get("cache_read", 0.04)
        + cache_write * rate.get("cache_write", 0.0)
        + output * rate.get("out", 1.20)
    ) / 1_000_000.0


def _normalize_usage(u: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return (uncached_in, cache_read, cache_write, output) without double counting."""
    if not isinstance(u, dict):
        return 0, 0, 0, 0

    def first_num(keys: list[str]) -> int | None:
        for k in keys:
            v = u.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return max(0, int(v))
        return None

    def all_nums(keys: list[str]) -> list[int]:
        vals: list[int] = []
        for k in keys:
            v = u.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(max(0, int(v)))
        return vals

    def detail_cached(obj: Any) -> int:
        if isinstance(obj, dict):
            v = obj.get("cached_tokens") or obj.get("cachedTokens")
            return max(0, int(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0
        if isinstance(obj, list):
            return sum(detail_cached(x) for x in obj)
        return 0

    cr_candidates = all_nums([
        "cacheReadTokens",
        "cache_read_input_tokens",
        "cached_read_tokens",
        "prompt_cache_hit_tokens",
        "cacheRead",
        "cached_tokens",
    ])
    cr_candidates.append(detail_cached(u.get("prompt_tokens_details")))
    cr_candidates.append(detail_cached(u.get("inputTokensDetails")))
    cache_read = max(cr_candidates) if cr_candidates else 0

    cw_candidates = all_nums([
        "cacheWriteTokens",
        "cache_creation_input_tokens",
        "cached_write_tokens",
        "prompt_cache_write_tokens",
        "cacheWrite",
    ])
    cache_write = max(cw_candidates) if cw_candidates else 0
    output = first_num(["outputTokens", "output_tokens", "completion_tokens", "output"]) or 0

    # OpenAI / Hy4 / WorkBuddy rawUsage puts total prompt (incl. cache) in prompt_tokens;
    # DSH & Anthropic report uncached input in inputTokens / input_tokens / prompt_cache_miss_tokens.
    if "prompt_cache_miss_tokens" in u:
        uncached_in = first_num(["prompt_cache_miss_tokens"]) or 0
    elif "prompt_tokens" in u:
        pt = first_num(["prompt_tokens"]) or 0
        uncached_in = max(0, pt - cache_read - cache_write)
    elif any(k in u for k in ("uncachedInputTokens", "inputTokens", "input_tokens")):
        raw_in = first_num(["uncachedInputTokens", "inputTokens", "input_tokens"]) or 0
        # If inputTokensDetails/prompt_tokens_details is present, inputTokens includes cached tokens (WorkBuddy UsageUtils rule)
        if ("prompt_tokens_details" in u or "inputTokensDetails" in u) and "uncachedInputTokens" not in u:
            uncached_in = max(0, raw_in - cache_read - cache_write)
        else:
            uncached_in = raw_in
    else:
        uncached_in = first_num(["input"]) or 0

    return uncached_in, cache_read, cache_write, output


# ---------------------------------------------------------------------------
# DSH Parser (with mtime cache)
# ---------------------------------------------------------------------------
_DSH_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
_DSH_CACHE_LOCK = threading.Lock()


def _decompress_zstd(path: Path) -> str:
    zstd_bin = shutil.which("zstd") or "/opt/homebrew/bin/zstd"
    if Path(zstd_bin).exists():
        res = subprocess.run([zstd_bin, "-dc", str(path)], capture_output=True, text=True, timeout=15)
        if res.stdout:
            return res.stdout
    try:
        import zstandard  # type: ignore

        with path.open("rb") as fh:
            return zstandard.ZstdDecompressor().stream_reader(fh).read().decode("utf-8", "ignore")
    except Exception:
        return ""


def _parse_dsh_session_file(sf: Path) -> dict[str, Any] | None:
    try:
        st = sf.stat()
    except OSError:
        return None
    cache_key = str(sf)
    sig = (st.st_mtime_ns, st.st_size)
    with _DSH_CACHE_LOCK:
        hit = _DSH_CACHE.get(cache_key)
        if hit and hit[0] == sig:
            return hit[1]

    raw = _decompress_zstd(sf)
    if not raw:
        return None

    sid = sf.parent.name
    parent_id: str | None = None
    cwd = ""
    created_at = 0
    updated_at = int(st.st_mtime * 1000)
    sub_label = ""
    title = ""
    first_prompt = ""
    model = ""
    provider = ""
    reasoning_effort = ""
    preset = "standard"
    team_enabled = False
    tools_count: dict[str, int] = {}
    steps: list[dict[str, Any]] = []
    step_start_ts: dict[tuple[int, int], int] = {}
    step_end_ts: dict[tuple[int, int], int] = {}
    tot_uncached = tot_cr = tot_cw = tot_out = 0

    for ln in raw.splitlines():
        try:
            o = json.loads(ln)
        except Exception:
            continue
        tp = o.get("type", "")
        ts = _parse_iso_ms(o.get("time"))
        if ts > 0:
            if created_at == 0 or ts < created_at:
                created_at = ts
            if ts > updated_at:
                updated_at = ts
        d = o.get("data") if isinstance(o.get("data"), dict) else {}

        if tp == "session":
            sid = o.get("id") or sid
            parent_id = o.get("parentSession") or parent_id
            cwd = o.get("cwd") or cwd
            c_ms = _parse_iso_ms(o.get("createdAt"))
            if c_ms:
                created_at = c_ms
        elif tp == "subagent/descriptor":
            sub_label = d.get("label") or d.get("name") or sub_label
        elif tp == "agent-preset/selected":
            preset = d.get("presetId") or d.get("id") or preset
        elif tp == "team/mode":
            if isinstance(d.get("enabled"), bool):
                team_enabled = d["enabled"]
        elif tp == "session/title":
            t_str = d.get("title") or ""
            if t_str:
                title = str(t_str)
        elif tp == "request/header":
            cfg = (d.get("header") or {}).get("config") or {}
            if cfg.get("model"):
                model = str(cfg["model"])
            if cfg.get("provider"):
                provider = str(cfg["provider"])
            if cfg.get("reasoningEffort"):
                reasoning_effort = str(cfg["reasoningEffort"])
        elif tp == "model/selection":
            if d.get("model") and not model:
                model = str(d["model"])
            if d.get("provider") and not provider:
                provider = str(d["provider"])
            if d.get("reasoningEffort") and not reasoning_effort:
                reasoning_effort = str(d["reasoningEffort"])
        elif tp == "user/message" and not first_prompt:
            c = d.get("content", [])
            txt = ""
            if isinstance(c, list):
                txt = "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
            elif isinstance(c, str):
                txt = c
            txt = txt.strip()
            if txt and not txt.startswith("<system-reminder>"):
                first_prompt = txt[:300]
        elif tp == "agent/inbox/spliced" and not first_prompt:
            ins = d.get("inserted", [])
            if isinstance(ins, list) and ins:
                c = ins[0].get("content", []) if isinstance(ins[0], dict) else []
                if isinstance(c, list):
                    txt = " ".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text").strip()
                    if txt:
                        first_prompt = txt[:300]
        elif tp == "step/start":
            key = (int(d.get("turn", 0) or 0), int(d.get("step", 0) or 0))
            if ts:
                step_start_ts[key] = ts
        elif tp == "step/end":
            key = (int(d.get("turn", 0) or 0), int(d.get("step", 0) or 0))
            if ts:
                step_end_ts[key] = ts
        elif tp == "tool/call":
            nm = str(d.get("name") or "?")
            tools_count[nm] = tools_count.get(nm, 0) + 1
        elif tp == "assistant/message":
            turn_n = int(d.get("turn", 0) or 0)
            step_n = int(d.get("step", 0) or 0)
            u = d.get("usage") or (d.get("message") or {}).get("usage") or {}
            unc, cr, cw, out = _normalize_usage(u)
            tot_uncached += unc
            tot_cr += cr
            tot_cw += cw
            tot_out += out
            msg = d.get("message") or {}
            content = msg.get("content") or []
            calls = [c.get("name") for c in content if isinstance(c, dict) and c.get("type") == "tool-call"]
            st_ms = step_start_ts.get((turn_n, step_n), 0)
            llm_ms = max(0, ts - st_ms) if (ts and st_ms and ts >= st_ms) else 0
            step_tps = round(out / (llm_ms / 1000.0), 1) if (out > 0 and llm_ms > 50) else None
            ctx_len = unc + cr + cw
            hit_pct = round(cr / ctx_len * 100.0, 1) if ctx_len > 0 else 0.0
            steps.append({
                "idx": len(steps) + 1,
                "turn": turn_n,
                "step": step_n,
                "time_ms": ts,
                "uncached_in": unc,
                "cache_read": cr,
                "cache_write": cw,
                "output": out,
                "ctx_tokens": ctx_len,
                "cache_hit_pct": hit_pct,
                "llm_ms": llm_ms,
                "tps": step_tps,
                "tools": calls,
                "server_tps": None,
                "draft_acc": None,
                "ttft_ms": None,
            })

    # Enrich with DSH projcache sessionStats (exact decodeMs, ttftMs, toolMs, llmMs)
    llm_ms_tot = tool_ms_tot = ttft_ms_tot = decode_ms_tot = decode_tok_tot = ttft_steps = 0
    proj_file = DSH_PROJCACHE_DIR / f"{sid}.json"
    if proj_file.exists():
        try:
            pd = json.loads(proj_file.read_text(encoding="utf-8"))
            rows = (pd.get("record") or {}).get("rows") or {}
            ss = (rows.get("sessionStats") or {}).get("val") or {}
            llm_ms_tot = int(ss.get("llmMs", 0) or 0)
            tool_ms_tot = int(ss.get("toolMs", 0) or 0)
            ttft_ms_tot = int(ss.get("ttftMs", 0) or 0)
            ttft_steps = int(ss.get("ttftSteps", 0) or 0)
            decode_ms_tot = int(ss.get("decodeMs", 0) or 0)
            decode_tok_tot = int(ss.get("decodeTokens", 0) or 0)
            t_proj = (rows.get("title") or {}).get("val")
            if isinstance(t_proj, str) and t_proj and not title:
                title = t_proj
            elif isinstance(t_proj, dict) and t_proj.get("title") and not title:
                title = str(t_proj["title"])
        except Exception:
            pass

    if llm_ms_tot == 0:
        llm_ms_tot = sum(s["llm_ms"] for s in steps)
    avg_tps = None
    if decode_tok_tot > 0 and decode_ms_tot > 0:
        avg_tps = round(decode_tok_tot / (decode_ms_tot / 1000.0), 1)
    elif tot_out > 0 and llm_ms_tot > 0:
        avg_tps = round(tot_out / (llm_ms_tot / 1000.0), 1)

    avg_ttft_ms = round(ttft_ms_tot / ttft_steps, 0) if ttft_steps > 0 else None
    tot_in_all = tot_uncached + tot_cr + tot_cw
    cache_hit_pct = round(tot_cr / tot_in_all * 100.0, 2) if tot_in_all > 0 else 0.0
    max_ctx = max((s["ctx_tokens"] for s in steps), default=0)
    display_title = title or sub_label or (first_prompt.splitlines()[0][:64] if first_prompt else sid)
    is_sub = bool(parent_id) or (not sid.startswith("session-"))

    result = {
        "id": sid,
        "client": "dsh",
        "is_subagent": is_sub,
        "parent_id": parent_id,
        "title": display_title,
        "label": sub_label,
        "first_prompt": first_prompt,
        "cwd": cwd,
        "provider": provider or "unknown",
        "model": model or "unknown",
        "reasoning_effort": reasoning_effort,
        "preset": preset,
        "team_enabled": team_enabled,
        "created_at": created_at,
        "updated_at": updated_at,
        "wall_ms": max(0, updated_at - created_at) if (created_at and updated_at >= created_at) else 0,
        "steps_count": len(steps),
        "uncached_in": tot_uncached,
        "cache_read": tot_cr,
        "cache_write": tot_cw,
        "output": tot_out,
        "total_tokens": tot_in_all + tot_out,
        "max_ctx": max_ctx,
        "cache_hit_pct": cache_hit_pct,
        "llm_ms": llm_ms_tot,
        "tool_ms": tool_ms_tot,
        "decode_ms": decode_ms_tot,
        "decode_tokens": decode_tok_tot or tot_out,
        "avg_tps": avg_tps,
        "avg_ttft_ms": avg_ttft_ms,
        "cost_usd": round(_estimate_cost_usd(model, tot_uncached, tot_cr, tot_cw, tot_out), 6),
        "wb_credits": 0.0,
        "tools_count": tools_count,
        "steps": steps,
    }
    with _DSH_CACHE_LOCK:
        _DSH_CACHE[cache_key] = (sig, result)
    return result


def load_dsh_sessions() -> list[dict[str, Any]]:
    if not DSH_SESSIONS_DIR.exists():
        return []
    out = []
    for sf in DSH_SESSIONS_DIR.rglob("session.v4.jsonl.zstd"):
        rec = _parse_dsh_session_file(sf)
        if rec:
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# WorkBuddy AI Parser (workbuddy.db + ~/.workbuddy-ai/projects/**/*.jsonl)
# ---------------------------------------------------------------------------
_WB_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
_WB_CACHE_LOCK = threading.Lock()


def _read_wb_db_meta() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    sessions_meta: dict[str, dict[str, Any]] = {}
    usage_meta: dict[str, dict[str, Any]] = {}
    if not WB_DB_PATH.exists():
        return sessions_meta, usage_meta
    try:
        con = sqlite3.connect(f"file:{WB_DB_PATH}?mode=ro", uri=True, timeout=1.0)
        con.row_factory = sqlite3.Row
        try:
            for r in con.execute(
                "SELECT id, cwd, title, custom_title, status, created_at, updated_at, last_activity_at, mode, model, thought_level, context_window FROM sessions WHERE deleted_at IS NULL"
            ):
                d = dict(r)
                sessions_meta[str(d["id"])] = d
        except Exception:
            pass
        try:
            for r in con.execute("SELECT session_id, used, size, updated_at, credit_json FROM session_usage"):
                d = dict(r)
                usage_meta[str(d["session_id"])] = d
        except Exception:
            pass
        con.close()
    except Exception:
        pass
    return sessions_meta, usage_meta


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                parts.append(str(item.get("text", "")))
        return "\n".join(parts).strip()
    return ""


def _load_wb_team_meta() -> dict[str, dict[str, Any]]:
    """Scan ~/.workbuddy-ai/teams/*/config.json to enrich team subagent labels and parent links."""
    out: dict[str, dict[str, Any]] = {}
    teams_dir = WB_DIR / "teams"
    if not teams_dir.exists():
        return out
    for cf in teams_dir.glob("*/config.json"):
        try:
            data = json.loads(cf.read_text(encoding="utf-8"))
        except Exception:
            continue
        lead_sid = str(data.get("leadSessionId") or "")
        members = data.get("members") or []
        if not isinstance(members, list):
            continue
        for m in members:
            if not isinstance(m, dict):
                continue
            label = str(m.get("name") or m.get("agentType") or "")
            role = str(m.get("role") or m.get("taskDescription") or "")
            full_label = f"{label} · {role}"[:80] if (label and role and role != label) else (label or role)[:80]
            info = {
                "label": full_label,
                "parent_id": lead_sid or None,
                "model": str(m.get("model") or "").removeprefix("custom-local:").removeprefix("custom:"),
            }
            for k in (m.get("agentId"), m.get("resumeSessionId"), m.get("sessionId")):
                if isinstance(k, str) and k:
                    out[k] = info
    return out


def _sum_credit_json(raw: Any) -> float:
    if not raw:
        return 0.0
    try:
        obj = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return 0.0
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, dict):
        tot = 0.0
        for v in obj.values():
            if isinstance(v, (int, float)):
                tot += float(v)
            elif isinstance(v, dict) and isinstance(v.get("amount"), (int, float)):
                tot += float(v["amount"])
        return tot
    return 0.0


def _extract_wb_usage_and_timing(pd: dict[str, Any], fallback_u: Any) -> tuple[dict[str, Any] | None, int, int | None, float]:
    """Extract (normalized_usage_dict, dur_ms, ttft_ms, credit) from WorkBuddy providerData / usage."""
    raw_u = pd.get("rawUsage") if isinstance(pd.get("rawUsage"), dict) else None
    std_u = pd.get("usage") if isinstance(pd.get("usage"), dict) else None
    if not raw_u and not std_u and isinstance(fallback_u, dict):
        std_u = fallback_u

    usage_obj: dict[str, Any] | None = None
    if raw_u and any(k in raw_u for k in (
        "prompt_tokens", "completion_tokens", "input_tokens", "output_tokens",
        "prompt_cache_hit_tokens", "cache_read_input_tokens", "inputTokens", "outputTokens",
    )):
        usage_obj = raw_u
    elif std_u:
        # Merge cache fields from rawUsage onto std_u if present
        if raw_u:
            merged = dict(std_u)
            for k in (
                "prompt_tokens_details", "inputTokensDetails", "prompt_cache_hit_tokens",
                "prompt_cache_miss_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                "cached_read_tokens", "cached_write_tokens",
            ):
                if k in raw_u and k not in merged:
                    merged[k] = raw_u[k]
            usage_obj = merged
        else:
            usage_obj = std_u

    dur_ms = 0
    ttft_ms: int | None = None
    credit = 0.0
    for src in (raw_u, std_u):
        if not isinstance(src, dict):
            continue
        if isinstance(src.get("credit"), (int, float)) and float(src["credit"]) > credit:
            credit = float(src["credit"])
        mc = src.get("model_calls")
        if isinstance(mc, list) and mc:
            # Prefer the last attempt (successful call) for TTFT & decode timing; sum duration across retries
            last = mc[-1] if isinstance(mc[-1], dict) else None
            if last:
                if isinstance(last.get("duration_ms"), (int, float)) and last["duration_ms"] > 0:
                    dur_ms = int(last["duration_ms"])
                if isinstance(last.get("time_to_first_token_ms"), (int, float)) and last["time_to_first_token_ms"] >= 0:
                    ttft_ms = int(last["time_to_first_token_ms"])
            if dur_ms == 0:
                dur_ms = sum(int(x.get("duration_ms") or 0) for x in mc if isinstance(x, dict))

    return usage_obj, dur_ms, ttft_ms, credit


def _parse_wb_jsonl(
    jf: Path,
    db_sessions: dict[str, dict[str, Any]],
    db_usage: dict[str, dict[str, Any]],
    team_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    try:
        st = jf.stat()
    except OSError:
        return None
    cache_key = str(jf)
    sig = (st.st_mtime_ns, st.st_size)
    with _WB_CACHE_LOCK:
        hit = _WB_CACHE.get(cache_key)
        if hit and hit[0] == sig:
            return hit[1]

    try:
        raw_lines = jf.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None

    stem = jf.stem
    # Detect subagent path patterns:
    #   projects/<ws>/<parent_sid>/subagents/<agent_id>.jsonl
    #   projects/<ws>/agent-<id>.jsonl
    is_sub = False
    parent_id: str | None = None
    if jf.parent.name == "subagents" and jf.parent.parent.name:
        is_sub = True
        parent_id = jf.parent.parent.name
    elif stem.startswith("agent-"):
        is_sub = True

    sid = stem
    cwd = ""
    model = ""
    provider = "workbuddy"
    title = ""
    sub_label = ""
    first_prompt = ""
    reasoning_effort = ""
    created_at = 0
    updated_at = int(st.st_mtime * 1000)
    tools_count: dict[str, int] = {}
    steps: list[dict[str, Any]] = []
    step_by_mid: dict[str, dict[str, Any]] = {}
    credit_by_key: dict[str, float] = {}
    last_trigger_ts = 0

    def _upsert_step(
        mid: str,
        ts: int,
        usage_obj: dict[str, Any] | None,
        calls: list[str],
        dur_ms: int,
        ttft_ms: int | None,
        credit: float,
        explicit_tps: float | None = None,
    ) -> None:
        nonlocal last_trigger_ts
        has_usage = isinstance(usage_obj, dict) and bool(usage_obj)
        unc, cr, cw, out = _normalize_usage(usage_obj) if has_usage else (0, 0, 0, 0)
        if credit > 0:
            ck = f"msg:{mid}" if mid else f"step:{len(steps)}:{ts}"
            credit_by_key[ck] = max(credit_by_key.get(ck, 0.0), credit)

        existing = step_by_mid.get(mid) if mid else None
        if existing is not None:
            if has_usage and (unc + cr + cw + out) >= (
                existing["uncached_in"] + existing["cache_read"] + existing["cache_write"] + existing["output"]
            ):
                existing["uncached_in"] = unc
                existing["cache_read"] = cr
                existing["cache_write"] = cw
                existing["output"] = out
                existing["ctx_tokens"] = unc + cr + cw
                existing["cache_hit_pct"] = round(cr / (unc + cr + cw) * 100.0, 1) if (unc + cr + cw) else 0.0
            if dur_ms > existing["llm_ms"]:
                existing["llm_ms"] = dur_ms
            if ttft_ms is not None and existing["ttft_ms"] is None:
                existing["ttft_ms"] = ttft_ms
            # Recompute decode_ms & pure decode TPS
            e_llm = existing["llm_ms"]
            e_ttft = existing["ttft_ms"]
            e_dec = max(1, e_llm - e_ttft) if (isinstance(e_ttft, (int, float)) and e_llm > e_ttft + 20) else e_llm
            existing["decode_ms"] = e_dec
            if explicit_tps and explicit_tps > 0:
                existing["tps"] = round(explicit_tps, 1)
            elif existing["output"] > 0 and e_dec > 50:
                existing["tps"] = round(existing["output"] / (e_dec / 1000.0), 1)
            for c in calls:
                existing["tools"].append(c)
                tools_count[c] = tools_count.get(c, 0) + 1
            return

        if not has_usage and not calls:
            return

        for c in calls:
            tools_count[c] = tools_count.get(c, 0) + 1

        if dur_ms <= 0 and ts and last_trigger_ts and 50 <= (ts - last_trigger_ts) <= 600_000:
            dur_ms = ts - last_trigger_ts
        decode_ms = max(1, dur_ms - ttft_ms) if (isinstance(ttft_ms, (int, float)) and dur_ms > ttft_ms + 20) else dur_ms

        step_tps = None
        if explicit_tps and explicit_tps > 0:
            step_tps = round(explicit_tps, 1)
        elif out > 0 and decode_ms > 50:
            step_tps = round(out / (decode_ms / 1000.0), 1)

        ctx_len = unc + cr + cw
        hit_pct = round(cr / ctx_len * 100.0, 1) if ctx_len > 0 else 0.0
        st_rec = {
            "idx": len(steps) + 1,
            "turn": len(steps) + 1,
            "step": len(steps) + 1,
            "time_ms": ts,
            "uncached_in": unc,
            "cache_read": cr,
            "cache_write": cw,
            "output": out,
            "ctx_tokens": ctx_len,
            "cache_hit_pct": hit_pct,
            "llm_ms": dur_ms,
            "decode_ms": decode_ms,
            "tps": step_tps,
            "tools": list(calls),
            "server_tps": None,
            "draft_acc": None,
            "ttft_ms": ttft_ms,
        }
        steps.append(st_rec)
        if mid:
            step_by_mid[mid] = st_rec

    for ln in raw_lines:
        if not ln.strip():
            continue
        try:
            o = json.loads(ln)
        except Exception:
            continue
        if not isinstance(o, dict):
            continue

        ts = _parse_iso_ms(o.get("timestamp") or o.get("time") or o.get("createdAt"))
        if ts > 0:
            if created_at == 0 or ts < created_at:
                created_at = ts
            if ts > updated_at:
                updated_at = ts

        if o.get("sessionId") and not is_sub:
            sid = str(o["sessionId"])
        if o.get("isSidechain") is True:
            is_sub = True
        if is_sub and o.get("sessionId") and str(o["sessionId"]) != sid and not parent_id:
            parent_id = str(o["sessionId"])
        if o.get("parentSessionId") and not parent_id:
            parent_id = str(o["parentSessionId"])
            is_sub = True
        if o.get("cwd") and not cwd:
            cwd = str(o["cwd"])
        if o.get("agentName") or o.get("subagentType") or o.get("description"):
            sub_label = str(o.get("agentName") or o.get("subagentType") or o.get("description") or sub_label)[:80]

        tp = str(o.get("type") or o.get("role") or "")
        if tp == "ai-title" and o.get("aiTitle") and not title:
            title = str(o["aiTitle"])
            continue
        pd = o.get("providerData") if isinstance(o.get("providerData"), dict) else {}
        if pd.get("model"):
            model = str(pd["model"]).removeprefix("custom-local:").removeprefix("custom:")

        # 1. Native WorkBuddy credit-usage record
        if tp == "credit-usage":
            cr_val = pd.get("credit")
            if isinstance(cr_val, (int, float)) and cr_val > 0:
                req_id = str(pd.get("conversationRequestId") or pd.get("requestId") or "")
                stage_id = str(pd.get("stageId") or o.get("id") or ts)
                ck = f"cu:{req_id}:{stage_id}"
                credit_by_key[ck] = max(credit_by_key.get(ck, 0.0), float(cr_val))
            continue

        # 2. Native WorkBuddy orphan/standalone model-usage record
        if tp == "model-usage":
            mid = str(pd.get("messageId") or o.get("id") or "")
            u_obj, dur_ms, ttft_ms, cr_val = _extract_wb_usage_and_timing(pd, o.get("usage"))
            _upsert_step(mid, ts, u_obj, [], dur_ms, ttft_ms, cr_val)
            continue

        # 3. Native WorkBuddy function_call / tool result
        if tp == "function_call":
            nm = str(o.get("name") or "?")
            mid = str(pd.get("messageId") or "")
            u_obj, dur_ms, ttft_ms, cr_val = _extract_wb_usage_and_timing(pd, o.get("usage"))
            if mid or u_obj:
                _upsert_step(mid, ts, u_obj, [nm], dur_ms, ttft_ms, cr_val)
            else:
                tools_count[nm] = tools_count.get(nm, 0) + 1
                if steps:
                    steps[-1]["tools"].append(nm)
            continue

        if tp == "function_call_result":
            if ts:
                last_trigger_ts = ts
            continue

        # 4. Message records (WorkBuddy type=="message" with role user/assistant, OR Claude-style type=="user"/"assistant")
        msg = o.get("message") if isinstance(o.get("message"), dict) else o
        role = str(o.get("role") or msg.get("role") or tp)

        if role == "user" or tp == "user":
            if ts:
                last_trigger_ts = ts
            if not first_prompt:
                txt = _extract_text_from_content(msg.get("content"))
                if txt and not txt.startswith("<system-reminder>") and not txt.startswith("<local-command"):
                    first_prompt = txt[:300]
            continue

        if role == "assistant" or tp == "assistant":
            mid = str(pd.get("messageId") or msg.get("id") or o.get("requestId") or "")
            m_model = pd.get("model") or msg.get("model") or o.get("model")
            if m_model:
                model = str(m_model).removeprefix("custom-local:").removeprefix("custom:")
            content = msg.get("content")
            calls: list[str] = []
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") in ("tool_use", "tool-call"):
                        calls.append(str(c.get("name") or "?"))
            if isinstance(msg.get("tool_calls"), list):
                for c in msg["tool_calls"]:
                    if isinstance(c, dict):
                        calls.append(str((c.get("function") or {}).get("name") or c.get("name") or "?"))

            u_obj, dur_ms, ttft_ms, cr_val = _extract_wb_usage_and_timing(pd, msg.get("usage") or o.get("usage"))
            if dur_ms <= 0:
                if isinstance(o.get("msToFinish"), (int, float)):
                    dur_ms = int(o["msToFinish"])
                elif isinstance(o.get("durationMs"), (int, float)):
                    dur_ms = int(o["durationMs"])
            if ttft_ms is None and isinstance(o.get("msToFirstChunk"), (int, float)):
                ttft_ms = int(o["msToFirstChunk"])
            explicit_tps = float(o["tokensPerSecond"]) if isinstance(o.get("tokensPerSecond"), (int, float)) else None
            _upsert_step(mid, ts, u_obj, calls, dur_ms, ttft_ms, cr_val, explicit_tps=explicit_tps)

    # Read sibling .meta.json if present
    meta_file = jf.with_suffix(".meta.json")
    if meta_file.exists():
        try:
            md = json.loads(meta_file.read_text(encoding="utf-8"))
            title = title or str(md.get("title") or md.get("customTitle") or "")
            if not sub_label:
                sub_label = str(md.get("description") or md.get("agentType") or md.get("name") or "")[:80]
            if md.get("model") and not model:
                model = str(md["model"]).removeprefix("custom-local:").removeprefix("custom:")
            if md.get("cwd") and not cwd:
                cwd = str(md["cwd"])
        except Exception:
            pass

    # Merge WorkBuddy teams/*/config.json metadata
    if team_meta and sid in team_meta:
        tm = team_meta[sid]
        if tm.get("label") and not sub_label:
            sub_label = tm["label"]
        if tm.get("parent_id") and not parent_id:
            parent_id = tm["parent_id"]
            is_sub = True
        if tm.get("model") and not model:
            model = tm["model"]

    # Merge SQLite workbuddy.db metadata
    db_row = db_sessions.get(sid) or {}
    if db_row:
        title = str(db_row.get("custom_title") or db_row.get("title") or title)
        cwd = str(db_row.get("cwd") or cwd)
        if db_row.get("model") and not model:
            model = str(db_row["model"]).removeprefix("custom-local:").removeprefix("custom:")
        reasoning_effort = str(db_row.get("thought_level") or reasoning_effort)
        c_db = _parse_iso_ms(db_row.get("created_at"))
        u_db = _parse_iso_ms(db_row.get("last_activity_at") or db_row.get("updated_at"))
        if c_db and (created_at == 0 or c_db < created_at):
            created_at = c_db
        if u_db and u_db > updated_at:
            updated_at = u_db

    tot_uncached = sum(s["uncached_in"] for s in steps)
    tot_cr = sum(s["cache_read"] for s in steps)
    tot_cw = sum(s["cache_write"] for s in steps)
    tot_out = sum(s["output"] for s in steps)
    llm_ms_tot = sum(s["llm_ms"] for s in steps)
    decode_ms_tot = sum(s.get("decode_ms", s["llm_ms"]) for s in steps)

    tot_in_all = tot_uncached + tot_cr + tot_cw
    cache_hit_pct = round(tot_cr / tot_in_all * 100.0, 2) if tot_in_all > 0 else 0.0
    max_ctx = max((s["ctx_tokens"] for s in steps), default=0)
    if max_ctx == 0 and sid in db_usage:
        max_ctx = int(db_usage[sid].get("used") or 0)
    avg_tps = round(tot_out / (decode_ms_tot / 1000.0), 1) if (tot_out > 0 and decode_ms_tot > 0) else None
    ttfts = [s["ttft_ms"] for s in steps if isinstance(s.get("ttft_ms"), (int, float))]
    avg_ttft_ms = round(sum(ttfts) / len(ttfts), 0) if ttfts else None

    wb_credits = round(sum(credit_by_key.values()), 3)
    if wb_credits == 0.0 and sid in db_usage:
        wb_credits = round(_sum_credit_json(db_usage[sid].get("credit_json")), 3)

    display_title = title or sub_label or (first_prompt.splitlines()[0][:64] if first_prompt else sid)
    m_low = model.lower()
    if "glimmer" in m_low:
        provider = "lab-glimmer"
    elif "hy4" in m_low:
        provider = "workbuddy-hy4"

    result = {
        "id": sid,
        "client": "workbuddy",
        "is_subagent": is_sub,
        "parent_id": parent_id,
        "title": display_title,
        "label": sub_label,
        "first_prompt": first_prompt,
        "cwd": cwd,
        "provider": provider,
        "model": model or "unknown",
        "reasoning_effort": reasoning_effort,
        "preset": str(db_row.get("mode") or "workbuddy"),
        "team_enabled": False,
        "created_at": created_at,
        "updated_at": updated_at,
        "wall_ms": max(0, updated_at - created_at) if (created_at and updated_at >= created_at) else 0,
        "steps_count": len(steps),
        "uncached_in": tot_uncached,
        "cache_read": tot_cr,
        "cache_write": tot_cw,
        "output": tot_out,
        "total_tokens": tot_in_all + tot_out,
        "max_ctx": max_ctx,
        "cache_hit_pct": cache_hit_pct,
        "llm_ms": llm_ms_tot,
        "tool_ms": max(0, (updated_at - created_at) - llm_ms_tot) if (created_at and updated_at > created_at and llm_ms_tot > 0) else 0,
        "decode_ms": decode_ms_tot,
        "decode_tokens": tot_out,
        "avg_tps": avg_tps,
        "avg_ttft_ms": avg_ttft_ms,
        "cost_usd": round(_estimate_cost_usd(model, tot_uncached, tot_cr, tot_cw, tot_out), 6),
        "wb_credits": wb_credits,
        "tools_count": tools_count,
        "steps": steps,
    }
    with _WB_CACHE_LOCK:
        _WB_CACHE[cache_key] = (sig, result)
    return result


def load_workbuddy_sessions() -> list[dict[str, Any]]:
    db_sessions, db_usage = _read_wb_db_meta()
    team_meta = _load_wb_team_meta()
    found: dict[str, dict[str, Any]] = {}

    for base in (WB_PROJECTS_DIR, WB_DIR / "workspace" / "sessions"):
        if not base.exists():
            continue
        for jf in base.rglob("*.jsonl"):
            if jf.name.endswith(".file-rollback.ndjson"):
                continue
            rec = _parse_wb_jsonl(jf, db_sessions, db_usage, team_meta=team_meta)
            if rec:
                found[rec["id"]] = rec

    # Include DB-only sessions that don't have a JSONL file yet (e.g. newly started session)
    for sid, row in db_sessions.items():
        if sid in found:
            continue
        u_row = db_usage.get(sid) or {}
        used = int(u_row.get("used") or 0)
        wb_cr = round(_sum_credit_json(u_row.get("credit_json")), 3)
        model = str(row.get("model") or "unknown").removeprefix("custom-local:").removeprefix("custom:")
        c_ms = _parse_iso_ms(row.get("created_at"))
        u_ms = _parse_iso_ms(row.get("last_activity_at") or row.get("updated_at"))
        m_low = model.lower()
        found[sid] = {
            "id": sid,
            "client": "workbuddy",
            "is_subagent": False,
            "parent_id": None,
            "title": str(row.get("custom_title") or row.get("title") or sid),
            "label": "",
            "first_prompt": "",
            "cwd": str(row.get("cwd") or ""),
            "provider": "lab-glimmer" if "glimmer" in m_low else ("workbuddy-hy4" if "hy4" in m_low else "workbuddy"),
            "model": model,
            "reasoning_effort": str(row.get("thought_level") or ""),
            "preset": str(row.get("mode") or "workbuddy"),
            "team_enabled": False,
            "created_at": c_ms,
            "updated_at": u_ms,
            "wall_ms": max(0, u_ms - c_ms) if (c_ms and u_ms >= c_ms) else 0,
            "steps_count": 0,
            "uncached_in": used,
            "cache_read": 0,
            "cache_write": 0,
            "output": 0,
            "total_tokens": used,
            "max_ctx": used,
            "cache_hit_pct": 0.0,
            "llm_ms": 0,
            "tool_ms": 0,
            "decode_ms": 0,
            "decode_tokens": 0,
            "avg_tps": None,
            "avg_ttft_ms": None,
            "cost_usd": round(_estimate_cost_usd(model, used, 0, 0, 0), 6),
            "wb_credits": wb_cr,
            "tools_count": {},
            "steps": [],
        }

    return list(found.values())


# ---------------------------------------------------------------------------
# Lab A100 Live Telemetry Poller (Non-blocking Background Thread)
# ---------------------------------------------------------------------------
class LiveLabPoller:
    def __init__(self, llama_url: str = "http://127.0.0.1:18080", ssh_hosts: tuple[str, ...] = ("labserver-ts", "labserver")) -> None:
        self.llama_url = llama_url.rstrip("/")
        self.ssh_hosts = ssh_hosts
        self.lock = threading.Lock()
        self.state: dict[str, Any] = {
            "online": False,
            "modalities": {},
            "model_alias": "",
            "n_ctx_slot": 0,
            "slots": [],
            "busy_slots": 0,
            "gpu": None,
            "recent_requests": [],
            "server_avg_tps": None,
            "server_draft_acc": None,
            "updated_at": 0,
            "ssh_ok": False,
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._last_ssh_poll = 0.0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state))

    def _http_get_json(self, path: str, api_key: str, timeout: float = 2.5) -> Any:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        req = urllib.request.Request(f"{self.llama_url}{path}", headers=headers)
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _poll_local_llama(self) -> None:
        api_key = _read_local_api_key()
        try:
            props = self._http_get_json("/props", api_key)
            slots_raw = self._http_get_json("/slots", api_key)
            slots = []
            busy = 0
            for s in slots_raw if isinstance(slots_raw, list) else []:
                proc = bool(s.get("is_processing"))
                if proc:
                    busy += 1
                nt = s.get("next_token") or [{}]
                n_dec = nt[0].get("n_decoded") if (isinstance(nt, list) and nt and isinstance(nt[0], dict)) else 0
                slots.append({
                    "id": s.get("id"),
                    "is_processing": proc,
                    "id_task": s.get("id_task"),
                    "n_ctx": s.get("n_ctx"),
                    "n_decoded": n_dec,
                })
            with self.lock:
                self.state["online"] = True
                self.state["model_alias"] = props.get("model_alias", "")
                self.state["modalities"] = props.get("modalities") or {}
                self.state["n_ctx_slot"] = (props.get("default_generation_settings") or {}).get("n_ctx", 0)
                self.state["slots"] = slots
                self.state["busy_slots"] = busy
                self.state["updated_at"] = int(time.time() * 1000)
        except Exception:
            with self.lock:
                self.state["online"] = False

    def _poll_lab_ssh(self) -> None:
        remote_py = r'''
import json, re, subprocess
from pathlib import Path

out = {"gpu": None, "recent": [], "server_start_ms": 0}
try:
    g = subprocess.check_output(
        ["nvidia-smi", "--id=3", "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=4
    ).strip().splitlines()[0]
    parts = [x.strip() for x in g.split(",")]
    out["gpu"] = {
        "name": parts[0],
        "util_gpu": int(float(parts[1])),
        "util_mem": int(float(parts[2])),
        "vram_used_mib": int(float(parts[3])),
        "vram_total_mib": int(float(parts[4])),
        "power_w": round(float(parts[5]), 1),
        "temp_c": int(float(parts[6])),
    }
except Exception:
    pass

# Find newest llama-server log file
log_dir = Path("/mnt/data/xfh/local_agent/logs")
candidates = sorted(log_dir.glob("llama-server*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
if candidates:
    lf = candidates[0]
    try:
        # Read tail ~250KB to stay ultra-fast
        sz = lf.stat().st_size
        with lf.open("rb") as fh:
            if sz > 300_000:
                fh.seek(sz - 300_000)
            lines = fh.read().decode("utf-8", "ignore").splitlines()
        # Estimate server start epoch from log mtime and last timestamp
        last_t_sec = 0.0
        for ln in reversed(lines):
            m = re.match(r"^(\d+)\.(\d+)\.(\d+)\.(\d+)\s", ln)
            if m:
                last_t_sec = int(m.group(1))*60 + int(m.group(2)) + int(m.group(3))/1000.0
                break
        base_epoch = lf.stat().st_mtime - last_t_sec
        out["server_start_ms"] = int(base_epoch * 1000)

        cur = {}
        recs = []
        for ln in lines:
            m = re.match(r"^(\d+)\.(\d+)\.(\d+)\.(\d+)\s", ln)
            t_sec = (int(m.group(1))*60 + int(m.group(2)) + int(m.group(3))/1000.0) if m else 0.0
            ms = re.search(r"slot\s+select: id\s+(\d+).*?selected slot by ([^,]+(?:, f_sim_best = [\d.]+)?)", ln)
            if ms:
                cur[int(ms.group(1))] = {"select": ms.group(2), "t_sec": t_sec}
            ml = re.search(r"slot launch_slot_: id\s+(\d+) \| task (\d+)", ln)
            if ml:
                sid = int(ml.group(1))
                cur.setdefault(sid, {"select": "", "t_sec": t_sec})["task"] = int(ml.group(2))
            mp = re.search(r"slot print_timing: id\s+(\d+) \| task (\d+) \| prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", ln)
            if mp and int(mp.group(1)) in cur:
                cur[int(mp.group(1))]["pp_ms"] = round(float(mp.group(3)), 1)
                cur[int(mp.group(1))]["pp_tok"] = int(mp.group(4))
            me = re.search(r"slot print_timing: id\s+(\d+) \| task (\d+) \|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens.*?([\d.]+) tokens per second", ln)
            if me and int(me.group(1)) in cur:
                cur[int(me.group(1))]["tg_ms"] = round(float(me.group(3)), 1)
                cur[int(me.group(1))]["tg_tok"] = int(me.group(4))
                cur[int(me.group(1))]["tg_tps"] = round(float(me.group(5)), 1)
            md = re.search(r"slot print_timing: id\s+(\d+) \| task (\d+) \| draft acceptance =\s+([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s+([\d.]+)", ln)
            if md and int(md.group(1)) in cur:
                cur[int(md.group(1))]["draft_acc"] = round(float(md.group(3))*100.0, 1)
                cur[int(md.group(1))]["draft_accepted"] = int(md.group(4))
                cur[int(md.group(1))]["draft_generated"] = int(md.group(5))
                cur[int(md.group(1))]["mean_len"] = round(float(md.group(6)), 2)
            mr = re.search(r"slot\s+release: id\s+(\d+) \| task (\d+) \| stop processing: n_tokens = (\d+)", ln)
            if mr:
                sid = int(mr.group(1))
                info = cur.pop(sid, None)
                if info and info.get("tg_tok"):
                    ntok = int(mr.group(3))
                    pp_tok = info.get("pp_tok", 0)
                    tg_tok = info.get("tg_tok", 0)
                    prompt_tot = max(0, ntok - tg_tok)
                    cached = max(0, prompt_tot - pp_tok)
                    recs.append({
                        "slot": sid,
                        "task": int(mr.group(2)),
                        "time_ms": int((base_epoch + t_sec) * 1000),
                        "n_tokens": ntok,
                        "prompt_total": prompt_tot,
                        "cached_tokens": cached,
                        "new_pp": pp_tok,
                        "cache_hit_pct": round(cached / prompt_tot * 100.0, 1) if prompt_tot else 0.0,
                        "pp_ms": info.get("pp_ms", 0.0),
                        "tg_ms": info.get("tg_ms", 0.0),
                        "gen_tokens": tg_tok,
                        "tg_tps": info.get("tg_tps", 0.0),
                        "draft_acc": info.get("draft_acc"),
                        "draft_accepted": info.get("draft_accepted", 0),
                        "draft_generated": info.get("draft_generated", 0),
                        "mean_len": info.get("mean_len"),
                        "select": info.get("select", ""),
                    })
        out["recent"] = recs[-80:]
    except Exception:
        pass

print(json.dumps(out))
'''
        for host in self.ssh_hosts:
            try:
                res = subprocess.run(
                    ["ssh", "-o", "ControlPath=none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", host, "python3", "-"],
                    input=remote_py,
                    capture_output=True,
                    text=True,
                    timeout=9,
                )
                if res.returncode == 0 and res.stdout.strip():
                    data = json.loads(res.stdout.strip().splitlines()[-1])
                    recent = data.get("recent") or []
                    tot_gen = sum(r.get("gen_tokens", 0) for r in recent)
                    tot_tg_ms = sum(r.get("tg_ms", 0.0) for r in recent)
                    tot_acc = sum(r.get("draft_accepted", 0) for r in recent)
                    tot_drf = sum(r.get("draft_generated", 0) for r in recent)
                    with self.lock:
                        self.state["gpu"] = data.get("gpu")
                        self.state["recent_requests"] = list(reversed(recent))
                        self.state["server_avg_tps"] = round(tot_gen / (tot_tg_ms / 1000.0), 1) if tot_tg_ms > 0 else None
                        self.state["server_draft_acc"] = round(tot_acc / tot_drf * 100.0, 1) if tot_drf > 0 else None
                        self.state["ssh_ok"] = True
                    return
            except Exception:
                continue
        with self.lock:
            self.state["ssh_ok"] = False

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_local_llama()
            now = time.monotonic()
            if now - self._last_ssh_poll >= 8.0:
                self._last_ssh_poll = now
                self._poll_lab_ssh()
            self._stop.wait(3.0)


# ---------------------------------------------------------------------------
# Unified Conversation Tree Builder
# ---------------------------------------------------------------------------
def build_unified_snapshot(live_poller: LiveLabPoller) -> dict[str, Any]:
    all_raw = load_workbuddy_sessions() + load_dsh_sessions()
    live = live_poller.snapshot()

    # Optional enrichment of recent steps with server-side draft acceptance & exact server TPS
    recent_srv = live.get("recent_requests") or []
    if recent_srv:
        for sess in all_raw:
            for st in sess.get("steps", []):
                if st.get("server_tps") is not None or not st.get("time_ms"):
                    continue
                for r in recent_srv:
                    if abs(r["time_ms"] - st["time_ms"]) <= 12_000 and abs(r["gen_tokens"] - st["output"]) <= max(3, int(st["output"] * 0.05)):
                        st["server_tps"] = r.get("tg_tps")
                        st["draft_acc"] = r.get("draft_acc")
                        st["ttft_ms"] = r.get("pp_ms")
                        break

    by_key: dict[tuple[str, str], dict[str, Any]] = {(s["client"], s["id"]): s for s in all_raw}
    children_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    roots: list[dict[str, Any]] = []

    for s in all_raw:
        pkey = (s["client"], s["parent_id"]) if s.get("parent_id") else None
        if pkey and pkey in by_key:
            children_map.setdefault(pkey, []).append(s)
        elif not s["is_subagent"]:
            roots.append(s)
        else:
            # Orphan subagent (parent deleted or unlinked) -> show as standalone so nothing is hidden
            roots.append(s)

    def summarize_sub(s: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in s.items() if k != "steps"}

    conversations: list[dict[str, Any]] = []
    for r in roots:
        subs = sorted(children_map.get((r["client"], r["id"]), []), key=lambda x: x["created_at"])
        sub_unc = sum(x["uncached_in"] for x in subs)
        sub_cr = sum(x["cache_read"] for x in subs)
        sub_cw = sum(x["cache_write"] for x in subs)
        sub_out = sum(x["output"] for x in subs)
        sub_cost = sum(x["cost_usd"] for x in subs)
        sub_steps = sum(x["steps_count"] for x in subs)
        sub_llm_ms = sum(x["llm_ms"] for x in subs)
        sub_dec_ms = sum(x["decode_ms"] for x in subs)
        sub_dec_tok = sum(x["decode_tokens"] for x in subs)
        sub_credits = sum(float(x.get("wb_credits") or 0.0) for x in subs)
        sub_tools_total = sum(sum((x.get("tools_count") or {}).values()) for x in subs)

        comb_unc = r["uncached_in"] + sub_unc
        comb_cr = r["cache_read"] + sub_cr
        comb_cw = r["cache_write"] + sub_cw
        comb_out = r["output"] + sub_out
        comb_in = comb_unc + comb_cr + comb_cw
        comb_tot = comb_in + comb_out
        comb_hit = round(comb_cr / comb_in * 100.0, 2) if comb_in > 0 else 0.0
        comb_cost = round(r["cost_usd"] + sub_cost, 6)
        comb_credits = round(float(r.get("wb_credits") or 0.0) + sub_credits, 3)
        comb_tools_total = sum((r.get("tools_count") or {}).values()) + sub_tools_total
        comb_dec_ms = r["decode_ms"] + sub_dec_ms
        comb_dec_tok = r["decode_tokens"] + sub_dec_tok
        comb_tps = round(comb_dec_tok / (comb_dec_ms / 1000.0), 1) if (comb_dec_tok > 0 and comb_dec_ms > 0) else r["avg_tps"]
        ttft_vals = [x["avg_ttft_ms"] for x in ([r] + subs) if isinstance(x.get("avg_ttft_ms"), (int, float))]
        comb_ttft = round(sum(ttft_vals) / len(ttft_vals), 0) if ttft_vals else r.get("avg_ttft_ms")
        last_upd = max([r["updated_at"]] + [x["updated_at"] for x in subs])

        entry = {k: v for k, v in r.items() if k != "steps"}
        entry.update({
            "updated_at": last_upd,
            "subagent_count": len(subs),
            "subagents": [summarize_sub(x) for x in subs],
            "combined": {
                "steps_count": r["steps_count"] + sub_steps,
                "uncached_in": comb_unc,
                "cache_read": comb_cr,
                "cache_write": comb_cw,
                "output": comb_out,
                "total_tokens": comb_tot,
                "cache_hit_pct": comb_hit,
                "cost_usd": comb_cost,
                "wb_credits": comb_credits,
                "tools_total": comb_tools_total,
                "avg_tps": comb_tps,
                "avg_ttft_ms": comb_ttft,
                "llm_ms": r["llm_ms"] + sub_llm_ms,
                "sub_total_tokens": sub_unc + sub_cr + sub_cw + sub_out,
                "sub_output": sub_out,
                "sub_cost_usd": round(sub_cost, 6),
                "sub_credits": round(sub_credits, 3),
            },
        })
        conversations.append(entry)

    conversations.sort(key=lambda x: x["updated_at"], reverse=True)

    # Global aggregates
    g_unc = sum(c["combined"]["uncached_in"] for c in conversations)
    g_cr = sum(c["combined"]["cache_read"] for c in conversations)
    g_cw = sum(c["combined"]["cache_write"] for c in conversations)
    g_out = sum(c["combined"]["output"] for c in conversations)
    g_in = g_unc + g_cr + g_cw
    g_cost = round(sum(c["combined"]["cost_usd"] for c in conversations), 6)
    g_subs = sum(c["subagent_count"] for c in conversations)

    # Check WorkBuddy models.json status
    wb_vision = False
    wb_configured = False
    if WB_MODELS_PATH.exists():
        try:
            arr = json.loads(WB_MODELS_PATH.read_text(encoding="utf-8"))
            if isinstance(arr, list):
                for m in arr:
                    if isinstance(m, dict) and "18080" in str(m.get("url", "")):
                        wb_configured = True
                        wb_vision = bool(m.get("supportsImages"))
        except Exception:
            pass

    return {
        "generated_at": int(time.time() * 1000),
        "default_pricing": DEFAULT_PRICING,
        "wb_status": {"configured": wb_configured, "supports_images": wb_vision},
        "summary": {
            "conversations": len(conversations),
            "workbuddy_conversations": sum(1 for c in conversations if c["client"] == "workbuddy"),
            "dsh_conversations": sum(1 for c in conversations if c["client"] == "dsh"),
            "subagents": g_subs,
            "uncached_in": g_unc,
            "cache_read": g_cr,
            "cache_write": g_cw,
            "output": g_out,
            "total_tokens": g_in + g_out,
            "cache_hit_pct": round(g_cr / g_in * 100.0, 2) if g_in > 0 else 0.0,
            "cost_usd": g_cost,
        },
        "conversations": conversations,
        "live": live,
    }


def get_session_detail(client: str, sid: str, live_poller: LiveLabPoller) -> dict[str, Any] | None:
    pool = load_workbuddy_sessions() if client == "workbuddy" else load_dsh_sessions()
    target = next((s for s in pool if s["id"] == sid), None)
    if not target:
        return None
    # Enrich with server log if matched
    live = live_poller.snapshot()
    recent_srv = live.get("recent_requests") or []
    detail = json.loads(json.dumps(target))
    for st in detail.get("steps", []):
        if st.get("server_tps") is None and st.get("time_ms"):
            for r in recent_srv:
                if abs(r["time_ms"] - st["time_ms"]) <= 12_000 and abs(r["gen_tokens"] - st["output"]) <= max(3, int(st["output"] * 0.05)):
                    st["server_tps"] = r.get("tg_tps")
                    st["draft_acc"] = r.get("draft_acc")
                    st["ttft_ms"] = r.get("pp_ms")
                    break
    # Attach child subagents summary if this is a root
    subs = [
        {k: v for k, v in s.items() if k != "steps"}
        for s in pool
        if s.get("parent_id") == sid
    ]
    subs.sort(key=lambda x: x["created_at"])
    detail["subagents"] = subs
    return detail


# ---------------------------------------------------------------------------
# Single-Page Web Dashboard HTML (Zero External Assets)
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lab A100 多端监控面板 — WorkBuddy & DSH</title>
<style>
:root {
  --bg: #0b0f17;
  --panel: #121826;
  --panel-2: #182032;
  --border: #24304a;
  --text: #e6edf7;
  --muted: #8b9bb8;
  --accent: #38bdf8;
  --green: #34d399;
  --amber: #fbbf24;
  --purple: #a78bfa;
  --rose: #fb7185;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif;
  font-size: 13px;
  line-height: 1.5;
  min-height: 100vh;
}
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
header {
  position: sticky; top: 0; z-index: 30;
  background: rgba(11, 15, 23, 0.92);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--border);
  padding: 10px 18px;
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
.dot { width: 9px; height: 9px; border-radius: 50%; background: var(--rose); display: inline-block; }
.dot.on { background: var(--green); box-shadow: 0 0 8px var(--green); }
.pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 9px; border-radius: 999px; font-size: 11px;
  background: var(--panel-2); border: 1px solid var(--border); color: var(--muted);
}
.pill.ok { color: var(--green); border-color: rgba(52,211,153,.35); }
.pill.wb { color: #60a5fa; border-color: rgba(96,165,250,.4); background: rgba(96,165,250,.08); }
.pill.dsh { color: var(--purple); border-color: rgba(167,139,250,.4); background: rgba(167,139,250,.08); }
.pill.vision { color: var(--amber); border-color: rgba(251,191,36,.4); background: rgba(251,191,36,.08); }
.controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
button, select, input {
  background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
  border-radius: 7px; padding: 5px 10px; font-size: 12px; cursor: pointer; outline: none;
}
button:hover, select:hover { border-color: var(--accent); }
button.active { background: rgba(56,189,248,.16); border-color: var(--accent); color: #fff; }
.wrap { max-width: 1560px; margin: 0 auto; padding: 14px 18px 40px; }
.kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(150px, 1fr)); gap: 10px; margin-bottom: 14px; }
@media (max-width: 1200px) { .kpi-grid { grid-template-columns: repeat(3, 1fr); } }
@media (max-width: 760px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
.card {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
}
.kpi-label { color: var(--muted); font-size: 11px; margin-bottom: 4px; }
.kpi-val { font-size: 20px; font-weight: 700; font-family: var(--mono); }
.kpi-sub { color: var(--muted); font-size: 11px; margin-top: 3px; }
.tabs { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; align-items: center; }
.split { display: grid; grid-template-columns: 370px 1fr; gap: 12px; align-items: start; }
@media (max-width: 1000px) { .split { grid-template-columns: 1fr; } }
.conv-list { max-height: calc(100vh - 250px); overflow-y: auto; display: flex; flex-direction: column; gap: 7px; padding-right: 2px; }
.conv-item {
  background: var(--panel); border: 1px solid var(--border); border-radius: 9px;
  padding: 10px 11px; cursor: pointer; transition: border-color .15s, background .15s;
}
.conv-item:hover { border-color: #3b517a; background: #151d2e; }
.conv-item.selected { border-color: var(--accent); background: rgba(56,189,248,.09); }
.conv-title { font-weight: 600; font-size: 13px; margin: 4px 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.conv-meta { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); }
.conv-nums { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-top: 6px; font-size: 11px; font-family: var(--mono); }
.conv-nums span { background: rgba(255,255,255,.03); padding: 2px 5px; border-radius: 5px; text-align: center; }
.section-title { font-weight: 700; font-size: 13px; margin: 14px 0 8px; display: flex; align-items: center; justify-content: space-between; }
.mini-grid { display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 8px; margin-bottom: 10px; }
@media (max-width: 900px) { .mini-grid { grid-template-columns: repeat(2, 1fr); } }
.mini { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
.mini .l { color: var(--muted); font-size: 11px; }
.mini .v { font-size: 15px; font-weight: 700; font-family: var(--mono); margin-top: 2px; }
.table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { padding: 7px 9px; text-align: left; border-bottom: 1px solid rgba(36,48,74,.65); white-space: nowrap; }
th { background: var(--panel-2); color: var(--muted); font-weight: 600; font-size: 11px; position: sticky; top: 0; }
tr:hover td { background: rgba(255,255,255,.025); }
.num { text-align: right; font-family: var(--mono); }
.good { color: var(--green); }
.warn { color: var(--amber); }
.bad { color: var(--rose); }
.slots-row { display: grid; grid-template-columns: repeat(8, 1fr); gap: 7px; margin: 10px 0; }
@media (max-width: 900px) { .slots-row { grid-template-columns: repeat(4, 1fr); } }
.slot-box { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center; font-family: var(--mono); font-size: 11px; }
.slot-box.busy { border-color: var(--green); background: rgba(52,211,153,.12); }
.chart-box { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 10px; }
.cmp-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 900px) { .cmp-grid { grid-template-columns: 1fr; } }
.modal-bg {
  position: fixed; inset: 0; background: rgba(0,0,0,.65); z-index: 50;
  display: none; align-items: center; justify-content: center;
}
.modal-bg.open { display: flex; }
.modal { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; width: 460px; max-width: 92vw; }
.form-row { display: grid; grid-template-columns: 140px 1fr; gap: 8px; align-items: center; margin: 8px 0; }
.empty { text-align: center; color: var(--muted); padding: 36px 16px; }
.breadcrumb { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span id="liveDot" class="dot"></span>
    <span>Lab A100 多端监控面板</span>
    <span id="gpuPill" class="pill mono">GPU 3: 连接中...</span>
    <span id="slotsPill" class="pill mono">槽位: -/8</span>
    <span id="visionPill" class="pill vision" style="display:none">Vision 多模态已开启</span>
  </div>
  <div class="controls">
    <button id="currencyBtn" onclick="toggleCurrency()">币种: USD ($)</button>
    <button onclick="openPricingModal()">单价设置</button>
    <button id="autoBtn" class="active" onclick="toggleAuto()">自动刷新: 3s</button>
    <button onclick="refreshAll()">立即刷新</button>
  </div>
</header>

<div class="wrap">
  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="tabs">
    <button class="active" data-tab="conversations" onclick="switchTab('conversations')">📊 按对话明细（含子代理）</button>
    <button data-tab="compare" onclick="switchTab('compare')">⚖️ 同项目双对话对比</button>
    <button data-tab="live" onclick="switchTab('live')">⚡ A100 实时请求流 & 草稿接受率</button>
    <span style="flex:1"></span>
    <span id="filterGroup" style="display:flex;gap:6px;align-items:center">
      <button class="active" data-client="all" onclick="setClientFilter('all')">全部</button>
      <button data-client="workbuddy" onclick="setClientFilter('workbuddy')">WorkBuddy AI</button>
      <button data-client="dsh" onclick="setClientFilter('dsh')">DSH 桌面端</button>
      <button data-client="hy4" onclick="setClientFilter('hy4')">Hy4</button>
      <button data-client="glimmer" onclick="setClientFilter('glimmer')">Glimmer 1.5</button>
      <input id="searchBox" type="text" placeholder="搜索对话标题 / ID / 模型..." oninput="renderList()" style="width:190px">
    </span>
  </div>

  <!-- TAB 1: Per-Conversation View -->
  <div id="tab-conversations" class="split">
    <div>
      <div id="convList" class="conv-list"></div>
    </div>
    <div class="card" id="detailPane">
      <div class="empty">请在左侧选择一个对话查看详细指标、子代理拆分与逐轮曲线</div>
    </div>
  </div>

  <!-- TAB 2: Side-by-Side Comparison -->
  <div id="tab-compare" style="display:none">
    <div class="card" style="margin-bottom:12px;display:flex;gap:12px;align-items:center;flex-wrap:wrap">
      <span>对话 A（如 Hy4）：</span>
      <select id="cmpA" onchange="renderCompare()" style="max-width:440px"></select>
      <span>对比 对话 B（如 Glimmer 1.5）：</span>
      <select id="cmpB" onchange="renderCompare()" style="max-width:440px"></select>
    </div>
    <div id="cmpBody"></div>
  </div>

  <!-- TAB 3: Live A100 Stream -->
  <div id="tab-live" style="display:none">
    <div class="card" style="margin-bottom:12px">
      <div class="section-title" style="margin-top:0">
        <span>实验室 GPU 3 并发槽位实时状态（8 槽 1M 统一 KV 池）</span>
        <span id="liveSummaryMeta" class="mono" style="color:var(--muted);font-size:12px"></span>
      </div>
      <div class="slots-row" id="slotsRow"></div>
    </div>
    <div class="card">
      <div class="section-title" style="margin-top:0">
        <span>最近推理请求流（服务端实测 TTFT / TPS / 草稿接受率 / 缓存命中）</span>
        <span class="mono" style="color:var(--muted);font-size:11px">数据来源：llama-server-gpu3.log</span>
      </div>
      <div class="table-wrap" style="max-height:560px">
        <table>
          <thead>
            <tr>
              <th>时间</th><th>槽位</th><th>任务</th><th class="num">上下文</th>
              <th class="num">缓存命中</th><th class="num">新增PP</th><th class="num">TTFT</th>
              <th class="num">生成Tok</th><th class="num">生成速度</th><th class="num">草稿接受率</th><th class="num">步长</th>
            </tr>
          </thead>
          <tbody id="liveReqBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<!-- Pricing Modal -->
<div class="modal-bg" id="pricingModal">
  <div class="modal">
    <h3 style="margin-bottom:8px">模型 API 参考单价设置（USD / 百万 Token）</h3>
    <p style="color:var(--muted);font-size:12px;margin-bottom:10px">
      Glimmer 1.5 默认采用 OpenRouter 官方价（$0.30/$0.04/$1.20）；Hy4 (hy4std) 默认采用腾讯云官方参考价（$0.834/$0.042/$2.501，折合 ¥6/¥0.3/¥18）。修改后即时重算。
    </p>
    <div style="font-size:12px;font-weight:600;color:var(--accent);margin-top:6px">Muse-Glimmer-1.5</div>
    <div class="form-row"><label>未命中输入 ($/M)</label><input id="pIn" type="number" step="0.01"></div>
    <div class="form-row"><label>缓存读取 ($/M)</label><input id="pCr" type="number" step="0.005"></div>
    <div class="form-row"><label>输出含推理 ($/M)</label><input id="pOut" type="number" step="0.01"></div>
    <div style="font-size:12px;font-weight:600;color:var(--purple);margin-top:10px">Tencent Hy4 (hy4std)</div>
    <div class="form-row"><label>未命中输入 ($/M)</label><input id="hIn" type="number" step="0.01"></div>
    <div class="form-row"><label>缓存读取 ($/M)</label><input id="hCr" type="number" step="0.005"></div>
    <div class="form-row"><label>输出含推理 ($/M)</label><input id="hOut" type="number" step="0.01"></div>
    <div class="form-row" style="margin-top:10px"><label>USD → CNY 汇率</label><input id="pFx" type="number" step="0.05"></div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:14px">
      <button onclick="resetPricing()">恢复官方默认</button>
      <button onclick="closePricingModal()">取消</button>
      <button class="active" onclick="savePricing()">保存生效</button>
    </div>
  </div>
</div>

<script>
let DATA = null;
let currentTab = 'conversations';
let clientFilter = 'all';
let selectedConv = null;   // {client, id, rootId}
let currency = localStorage.getItem('lam_currency') || 'USD';
let fxRate = parseFloat(localStorage.getItem('lam_fx') || '7.20');
let customGlimmerPrice = JSON.parse(localStorage.getItem('lam_glimmer_price') || 'null') || { in: 0.30, cache_read: 0.04, cache_write: 0, out: 1.20 };
let customHy4Price = JSON.parse(localStorage.getItem('lam_hy4_price') || 'null') || { in: 0.834, cache_read: 0.042, cache_write: 0, out: 2.501 };
let autoRefresh = true;
let timer = null;

function fmtNum(n) {
  if (n == null || isNaN(n)) return '-';
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (Math.abs(n) >= 1e4) return (n / 1e3).toFixed(1) + 'K';
  return Math.round(n).toLocaleString();
}
function fmtExact(n) { return (n == null || isNaN(n)) ? '-' : Math.round(n).toLocaleString(); }
function fmtDur(ms) {
  if (!ms || ms <= 0) return '-';
  if (ms < 1000) return Math.round(ms) + 'ms';
  const s = ms / 1000;
  if (s < 60) return s.toFixed(1) + 's';
  const m = Math.floor(s / 60);
  const r = Math.round(s % 60);
  return m < 60 ? `${m}m${r}s` : `${Math.floor(m/60)}h${m%60}m`;
}
function fmtTime(ms) {
  if (!ms) return '-';
  const d = new Date(ms);
  const pad = x => String(x).padStart(2, '0');
  return `${pad(d.getMonth()+1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}
function calcCostUsd(model, unc, cr, cw, out) {
  const m = (model || '').toLowerCase();
  let r = customGlimmerPrice;
  if (m.includes('hy4') && m.includes('flash')) r = { in: 0.070, cache_read: 0.003, cache_write: 0, out: 0.281 };
  else if (m.includes('hy4')) r = customHy4Price;
  else if (m.includes('flash') && !m.includes('glimmer')) r = { in: 0.14, cache_read: 0.003, cache_write: 0, out: 0.56 };
  else if (m.includes('v4-pro')) r = { in: 0.63, cache_read: 0.021, cache_write: 0, out: 1.88 };
  return (unc * r.in + cr * r.cache_read + (cw || 0) * (r.cache_write || 0) + out * r.out) / 1e6;
}
function fmtCost(usd) {
  if (usd == null || isNaN(usd)) return '-';
  if (currency === 'CNY') return '¥' + (usd * fxRate).toFixed(usd * fxRate >= 10 ? 2 : 3);
  return '$' + usd.toFixed(usd >= 10 ? 2 : 3);
}
function esc(s) { return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function hitClass(p) { return p >= 90 ? 'good' : (p >= 70 ? 'warn' : 'bad'); }

function convCostUsd(c) {
  let tot = calcCostUsd(c.model, c.uncached_in, c.cache_read, c.cache_write, c.output);
  for (const s of (c.subagents || [])) tot += calcCostUsd(s.model, s.uncached_in, s.cache_read, s.cache_write, s.output);
  return tot;
}

function toggleCurrency() {
  currency = currency === 'USD' ? 'CNY' : 'USD';
  localStorage.setItem('lam_currency', currency);
  updateCurrencyBtn();
  renderAll();
}
function updateCurrencyBtn() {
  document.getElementById('currencyBtn').textContent = currency === 'USD' ? '币种: USD ($)' : `币种: CNY (¥, ×${fxRate})`;
}
function toggleAuto() {
  autoRefresh = !autoRefresh;
  const b = document.getElementById('autoBtn');
  b.classList.toggle('active', autoRefresh);
  b.textContent = autoRefresh ? '自动刷新: 3s' : '自动刷新: 关';
}
function switchTab(t) {
  currentTab = t;
  document.querySelectorAll('[data-tab]').forEach(b => b.classList.toggle('active', b.dataset.tab === t));
  ['conversations', 'compare', 'live'].forEach(k => {
    document.getElementById('tab-' + k).style.display = (k === t) ? (k === 'conversations' ? 'grid' : 'block') : 'none';
  });
  document.getElementById('filterGroup').style.display = (t === 'conversations') ? 'flex' : 'none';
  if (t === 'compare') populateCompareSelects();
}
function setClientFilter(f) {
  clientFilter = f;
  document.querySelectorAll('[data-client]').forEach(b => b.classList.toggle('active', b.dataset.client === f));
  renderAll();
}

function openPricingModal() {
  document.getElementById('pIn').value = customGlimmerPrice.in;
  document.getElementById('pCr').value = customGlimmerPrice.cache_read;
  document.getElementById('pOut').value = customGlimmerPrice.out;
  document.getElementById('hIn').value = customHy4Price.in;
  document.getElementById('hCr').value = customHy4Price.cache_read;
  document.getElementById('hOut').value = customHy4Price.out;
  document.getElementById('pFx').value = fxRate;
  document.getElementById('pricingModal').classList.add('open');
}
function closePricingModal() { document.getElementById('pricingModal').classList.remove('open'); }
function savePricing() {
  customGlimmerPrice = {
    in: parseFloat(document.getElementById('pIn').value) || 0.30,
    cache_read: parseFloat(document.getElementById('pCr').value) || 0.04,
    cache_write: 0,
    out: parseFloat(document.getElementById('pOut').value) || 1.20,
  };
  customHy4Price = {
    in: parseFloat(document.getElementById('hIn').value) || 0.834,
    cache_read: parseFloat(document.getElementById('hCr').value) || 0.042,
    cache_write: 0,
    out: parseFloat(document.getElementById('hOut').value) || 2.501,
  };
  fxRate = parseFloat(document.getElementById('pFx').value) || 7.20;
  localStorage.setItem('lam_glimmer_price', JSON.stringify(customGlimmerPrice));
  localStorage.setItem('lam_hy4_price', JSON.stringify(customHy4Price));
  localStorage.setItem('lam_fx', String(fxRate));
  updateCurrencyBtn();
  closePricingModal();
  renderAll();
}
function resetPricing() {
  customGlimmerPrice = { in: 0.30, cache_read: 0.04, cache_write: 0, out: 1.20 };
  customHy4Price = { in: 0.834, cache_read: 0.042, cache_write: 0, out: 2.501 };
  fxRate = 7.20;
  localStorage.removeItem('lam_glimmer_price');
  localStorage.removeItem('lam_hy4_price');
  localStorage.removeItem('lam_fx');
  openPricingModal();
  updateCurrencyBtn();
  renderAll();
}

function filteredConvs() {
  if (!DATA) return [];
  const q = (document.getElementById('searchBox').value || '').trim().toLowerCase();
  return DATA.conversations.filter(c => {
    const ml = (c.model || '').toLowerCase();
    if (clientFilter === 'workbuddy' && c.client !== 'workbuddy') return false;
    if (clientFilter === 'dsh' && c.client !== 'dsh') return false;
    if (clientFilter === 'hy4' && !ml.includes('hy4')) return false;
    if (clientFilter === 'glimmer' && !ml.includes('glimmer')) return false;
    if (q && !(c.title.toLowerCase().includes(q) || c.id.toLowerCase().includes(q) || ml.includes(q))) return false;
    return true;
  });
}

function renderHeaderAndKpi() {
  if (!DATA) return;
  const lv = DATA.live || {};
  document.getElementById('liveDot').classList.toggle('on', !!lv.online);
  const g = lv.gpu;
  const gpuPill = document.getElementById('gpuPill');
  if (g) {
    gpuPill.textContent = `GPU 3: ${g.util_gpu}% | ${(g.vram_used_mib/1024).toFixed(1)}/${(g.vram_total_mib/1024).toFixed(0)}G | ${g.temp_c}°C | ${g.power_w}W`;
    gpuPill.classList.toggle('ok', true);
  } else {
    gpuPill.textContent = lv.online ? 'Lab API 在线 (18080)' : 'Lab API 离线';
    gpuPill.classList.toggle('ok', !!lv.online);
  }
  const sp = document.getElementById('slotsPill');
  sp.textContent = `并发槽位: ${lv.busy_slots || 0}/${(lv.slots || []).length || 8}`;
  sp.classList.toggle('ok', (lv.busy_slots || 0) > 0);
  const vp = document.getElementById('visionPill');
  if (lv.modalities && lv.modalities.vision) {
    vp.style.display = 'inline-flex';
    vp.textContent = DATA.wb_status?.supports_images ? 'Vision 多模态: 服务端+WorkBuddy 已开启' : 'Vision 多模态: 仅服务端已开';
  }

  const list = filteredConvs();
  let unc = 0, cr = 0, cw = 0, out = 0, cost = 0, subs = 0, credits = 0;
  for (const c of list) {
    unc += c.combined.uncached_in; cr += c.combined.cache_read; cw += c.combined.cache_write; out += c.combined.output;
    cost += convCostUsd(c); subs += c.subagent_count; credits += (c.combined.wb_credits || 0);
  }
  const totIn = unc + cr + cw;
  const hit = totIn > 0 ? (cr / totIn * 100).toFixed(1) : '0.0';
  document.getElementById('kpiGrid').innerHTML = `
    <div class="card">
      <div class="kpi-label">会话 / 子代理总数</div>
      <div class="kpi-val">${list.length} <span style="font-size:13px;color:var(--purple)">+${subs} 子</span></div>
      <div class="kpi-sub">WB: ${DATA.summary.workbuddy_conversations} · DSH: ${DATA.summary.dsh_conversations}</div>
    </div>
    <div class="card">
      <div class="kpi-label">新增输入 Token（未命中）</div>
      <div class="kpi-val" style="color:var(--accent)">${fmtNum(unc)}</div>
      <div class="kpi-sub mono">总输入 ${fmtNum(totIn)}</div>
    </div>
    <div class="card">
      <div class="kpi-label">缓存命中 Token（Cache Read）</div>
      <div class="kpi-val ${hitClass(parseFloat(hit))}">${fmtNum(cr)}</div>
      <div class="kpi-sub mono">命中率 <b class="${hitClass(parseFloat(hit))}">${hit}%</b></div>
    </div>
    <div class="card">
      <div class="kpi-label">输出 Token（含推理）</div>
      <div class="kpi-val" style="color:var(--purple)">${fmtNum(out)}</div>
      <div class="kpi-sub mono">全口径总计 ${fmtNum(totIn + out)}</div>
    </div>
    <div class="card">
      <div class="kpi-label">API 参考费用 / Credits</div>
      <div class="kpi-val good">${fmtCost(cost)}</div>
      <div class="kpi-sub mono">${credits > 0 ? 'WB实耗 ' + credits.toFixed(2) + ' Cr' : '本地部署省钱折算'}</div>
    </div>
    <div class="card">
      <div class="kpi-label">A100 均速 / 草稿接受率</div>
      <div class="kpi-val">${lv.server_avg_tps != null ? lv.server_avg_tps + ' t/s' : '-'}</div>
      <div class="kpi-sub mono">草稿接受率: ${lv.server_draft_acc != null ? lv.server_draft_acc + '%' : '-'}</div>
    </div>
  `;
}

function renderList() {
  const list = filteredConvs();
  const el = document.getElementById('convList');
  if (!list.length) {
    el.innerHTML = `<div class="card empty">暂无匹配对话${(clientFilter === 'workbuddy' || clientFilter === 'hy4') ? '<br><br>在 WorkBuddy 中使用 <b>Hy4</b> 或 <b>Muse Glimmer 1.5 30B (Lab A100 Q4)</b> 发起对话后，这里会在 3 秒内自动出现（含子代理、TTFT、纯解码 TPS 与 Credits 消耗）。' : ''}</div>`;
    return;
  }
  el.innerHTML = list.map(c => {
    const sel = selectedConv && (selectedConv.rootId === c.id && selectedConv.client === c.client);
    const badge = c.client === 'workbuddy' ? '<span class="pill wb">WorkBuddy</span>' : '<span class="pill dsh">DSH</span>';
    const subTag = c.subagent_count > 0 ? `<span class="pill" style="color:var(--purple)">+${c.subagent_count} 子代理</span>` : '';
    const crTag = (c.combined.wb_credits || 0) > 0 ? `<span class="pill" style="color:var(--amber)">${c.combined.wb_credits.toFixed(2)} Cr</span>` : '';
    const cost = convCostUsd(c);
    return `
      <div class="conv-item ${sel ? 'selected' : ''}" onclick="selectConversation('${c.client}','${esc(c.id)}','${esc(c.id)}')">
        <div class="conv-meta">
          <span style="display:flex;gap:5px;align-items:center;flex-wrap:wrap">${badge}${subTag}${crTag}</span>
          <span class="mono">${fmtTime(c.updated_at)}</span>
        </div>
        <div class="conv-title" title="${esc(c.title)}">${esc(c.title)}</div>
        <div class="conv-meta">
          <span class="mono">${esc(c.model)}${c.reasoning_effort ? ' · ' + esc(c.reasoning_effort) : ''}</span>
          <span class="mono">${c.combined.steps_count} 步</span>
        </div>
        <div class="conv-meta" style="margin-top:4px;font-family:var(--mono);font-size:10.5px">
          <span style="color:var(--accent)" title="新增未命中输入">新入 ${fmtNum(c.combined.uncached_in)}</span>
          <span class="${hitClass(c.combined.cache_hit_pct)}" title="缓存命中读取">缓存 ${fmtNum(c.combined.cache_read)} (${c.combined.cache_hit_pct.toFixed(1)}%)</span>
          <span style="color:var(--purple)" title="输出含推理">输出 ${fmtNum(c.combined.output)}</span>
        </div>
        <div class="conv-nums">
          <span title="全口径总Token">总 ${fmtNum(c.combined.total_tokens)}</span>
          <span title="平均首字延迟">${c.combined.avg_ttft_ms != null ? Math.round(c.combined.avg_ttft_ms) + 'ms' : '-'}</span>
          <span title="纯解码均速">${c.combined.avg_tps != null ? c.combined.avg_tps + 't/s' : '-'}</span>
          <span class="good" title="等值API费用">${fmtCost(cost)}</span>
        </div>
      </div>
    `;
  }).join('');
}

async function selectConversation(client, id, rootId) {
  selectedConv = { client, id, rootId: rootId || id };
  renderList();
  await loadDetail();
}

function buildSvgChart(steps) {
  if (!steps || steps.length < 2) return '';
  const W = 760, H = 135, padL = 44, padR = 16, padT = 14, padB = 22;
  const maxCtx = Math.max(...steps.map(s => s.ctx_tokens), 1000);
  const tpsVals = steps.map(s => s.server_tps || s.tps || 0);
  const maxTps = Math.max(...tpsVals, 60);
  const iw = W - padL - padR, ih = H - padT - padB;
  const x = i => padL + (i / (steps.length - 1)) * iw;
  const yCtx = v => padT + ih - (v / maxCtx) * ih;
  const yTps = v => padT + ih - (v / maxTps) * ih;
  const ctxPts = steps.map((s, i) => `${x(i).toFixed(1)},${yCtx(s.ctx_tokens).toFixed(1)}`).join(' ');
  const tpsPts = steps.map((s, i) => `${x(i).toFixed(1)},${yTps(tpsVals[i]).toFixed(1)}`).join(' ');
  const bars = steps.map((s, i) => {
    const bw = Math.max(2, Math.min(12, iw / steps.length - 1));
    const bh = (s.cache_hit_pct / 100) * ih * 0.35;
    const col = s.cache_hit_pct >= 90 ? 'rgba(52,211,153,0.28)' : 'rgba(251,191,36,0.38)';
    return `<rect x="${(x(i)-bw/2).toFixed(1)}" y="${(padT+ih-bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${col}"/>`;
  }).join('');
  return `
    <div class="chart-box">
      <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-bottom:4px">
        <span>每步趋势：蓝色=上下文增长 (峰值 ${fmtNum(maxCtx)}) · 紫色=生成速度 TPS (峰值 ${maxTps.toFixed(0)} t/s) · 底柱=缓存命中率</span>
        <span>共 ${steps.length} 步</span>
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:135px;display:block">
        <line x1="${padL}" y1="${padT+ih}" x2="${W-padR}" y2="${padT+ih}" stroke="#24304a"/>
        ${bars}
        <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${ctxPts}"/>
        <polyline fill="none" stroke="#a78bfa" stroke-width="1.6" stroke-dasharray="3,2" points="${tpsPts}"/>
        <text x="4" y="${padT+8}" fill="#38bdf8" font-size="10" font-family="monospace">${fmtNum(maxCtx)}</text>
        <text x="4" y="${padT+ih}" fill="#8b9bb8" font-size="10" font-family="monospace">0</text>
        <text x="${padL}" y="${H-5}" fill="#8b9bb8" font-size="10" font-family="monospace">Step 1</text>
        <text x="${W-padR-48}" y="${H-5}" fill="#8b9bb8" font-size="10" font-family="monospace">Step ${steps.length}</text>
      </svg>
    </div>
  `;
}

async function loadDetail() {
  if (!selectedConv) return;
  const pane = document.getElementById('detailPane');
  try {
    const res = await fetch(`/api/session?client=${encodeURIComponent(selectedConv.client)}&id=${encodeURIComponent(selectedConv.id)}`);
    if (!res.ok) { pane.innerHTML = '<div class="empty">未找到该会话明细</div>'; return; }
    const d = await res.json();
    const isViewingSub = selectedConv.id !== selectedConv.rootId;
    const rootObj = (DATA?.conversations || []).find(c => c.client === selectedConv.client && c.id === selectedConv.rootId);
    const selfCost = calcCostUsd(d.model, d.uncached_in, d.cache_read, d.cache_write, d.output);
    const comb = (!isViewingSub && rootObj) ? rootObj.combined : null;
    const combCost = (!isViewingSub && rootObj) ? convCostUsd(rootObj) : selfCost;

    const crumb = isViewingSub ? `
      <div class="breadcrumb">
        <button onclick="selectConversation('${d.client}','${esc(selectedConv.rootId)}','${esc(selectedConv.rootId)}')">← 返回主对话</button>
        <span class="pill" style="color:var(--purple)">正在查看子代理</span>
        <span class="mono" style="color:var(--muted)">${esc(d.id)}</span>
      </div>
    ` : '';

    const subHtml = (!isViewingSub && d.subagents && d.subagents.length > 0) ? `
      <div class="section-title">
        <span>派生子代理明细（共 ${d.subagents.length} 个，点击可下钻查看逐轮轨迹）</span>
        <span class="mono" style="font-size:11px;color:var(--muted)">子代理总计: ${fmtNum(comb.sub_total_tokens)} tok · 输出 ${fmtNum(comb.sub_output)}</span>
      </div>
      <div class="table-wrap" style="margin-bottom:12px">
        <table>
          <thead>
            <tr>
              <th>子代理任务 / Label</th><th>模型</th><th class="num">步数</th>
              <th class="num">新输入</th><th class="num">缓存命中</th><th class="num">命中率</th>
              <th class="num">输出</th><th class="num">均速</th><th class="num">等值费用</th><th>操作</th>
            </tr>
          </thead>
          <tbody>
            ${d.subagents.map(s => {
              const sc = calcCostUsd(s.model, s.uncached_in, s.cache_read, s.cache_write, s.output);
              return `
                <tr>
                  <td style="max-width:260px;overflow:hidden;text-overflow:ellipsis" title="${esc(s.first_prompt || s.title)}">${esc(s.label || s.title)}</td>
                  <td class="mono">${esc(s.model)}</td>
                  <td class="num">${s.steps_count}</td>
                  <td class="num">${fmtNum(s.uncached_in)}</td>
                  <td class="num">${fmtNum(s.cache_read)}</td>
                  <td class="num ${hitClass(s.cache_hit_pct)}">${s.cache_hit_pct.toFixed(1)}%</td>
                  <td class="num">${fmtNum(s.output)}</td>
                  <td class="num">${s.avg_tps != null ? s.avg_tps + ' t/s' : '-'}</td>
                  <td class="num good">${fmtCost(sc)}</td>
                  <td><button onclick="selectConversation('${s.client}','${esc(s.id)}','${esc(selectedConv.rootId)}')">看轨迹</button></td>
                </tr>
              `;
            }).join('')}
          </tbody>
        </table>
      </div>
    ` : '';

    const toolTags = Object.entries(d.tools_count || {}).sort((a,b) => b[1]-a[1]).slice(0, 12)
      .map(([k, v]) => `<span class="pill mono">${esc(k)} ×${v}</span>`).join(' ');

    pane.innerHTML = `
      ${crumb}
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:10px;flex-wrap:wrap">
        <div>
          <div style="display:flex;gap:6px;align-items:center;margin-bottom:4px">
            <span class="pill ${d.client === 'workbuddy' ? 'wb' : 'dsh'}">${d.client === 'workbuddy' ? 'WorkBuddy AI' : 'DSH'}</span>
            <span class="pill mono">${esc(d.model)}${d.reasoning_effort ? ' · ' + esc(d.reasoning_effort) : ''}</span>
            <span class="pill mono">${esc(d.preset)}</span>
            ${d.team_enabled ? '<span class="pill" style="color:var(--purple)">Team 开启</span>' : ''}
          </div>
          <h2 style="font-size:16px;font-weight:700">${esc(d.title)}</h2>
          <div class="mono" style="color:var(--muted);font-size:11px;margin-top:2px">
            ID: ${esc(d.id)} · ${fmtTime(d.created_at)} → ${fmtTime(d.updated_at)} (总耗时 ${fmtDur(d.wall_ms)})
          </div>
        </div>
      </div>

      <div class="mini-grid">
        <div class="mini">
          <div class="l">新增输入 Token（未命中）</div>
          <div class="v" style="color:var(--accent)">${fmtExact(comb ? comb.uncached_in : d.uncached_in)}</div>
          <div class="kpi-sub mono">${comb && comb.sub_total_tokens > 0 ? ('主 ' + fmtNum(d.uncached_in) + ' / 子 ' + fmtNum(comb.uncached_in - d.uncached_in)) : ('占总输入 ' + (((comb ? comb.uncached_in : d.uncached_in) / Math.max(1, (comb ? (comb.uncached_in + comb.cache_read + comb.cache_write) : (d.uncached_in + d.cache_read + d.cache_write)))) * 100).toFixed(1) + '%')}</div>
        </div>
        <div class="mini">
          <div class="l">缓存命中 Token（Cache Read）</div>
          <div class="v ${hitClass(comb ? comb.cache_hit_pct : d.cache_hit_pct)}">${fmtExact(comb ? comb.cache_read : d.cache_read)}</div>
          <div class="kpi-sub mono">命中率 <b class="${hitClass(comb ? comb.cache_hit_pct : d.cache_hit_pct)}">${(comb ? comb.cache_hit_pct : d.cache_hit_pct).toFixed(2)}%</b>${comb && comb.sub_total_tokens > 0 ? (' · 主 ' + fmtNum(d.cache_read)) : ''}</div>
        </div>
        <div class="mini">
          <div class="l">输出 Token（Output 含推理）</div>
          <div class="v" style="color:var(--purple)">${fmtExact(comb ? comb.output : d.output)}</div>
          <div class="kpi-sub mono">${comb && comb.sub_total_tokens > 0 ? ('主 ' + fmtNum(d.output) + ' / 子 ' + fmtNum(comb.sub_output)) : ('每步均出 ' + (d.steps_count ? Math.round(d.output / d.steps_count) : 0) + ' tok')}</div>
        </div>
        <div class="mini">
          <div class="l">${comb ? '全口径总 Token（主+子）' : '本对话总 Token'}</div>
          <div class="v">${fmtExact(comb ? comb.total_tokens : d.total_tokens)}</div>
          <div class="kpi-sub mono">总输入 ${fmtNum(comb ? (comb.uncached_in + comb.cache_read + comb.cache_write) : (d.uncached_in + d.cache_read + d.cache_write))} · 峰值 ${fmtNum(d.max_ctx)}</div>
        </div>
        <div class="mini">
          <div class="l">纯解码均速 (TPS)</div>
          <div class="v">${(comb ? comb.avg_tps : d.avg_tps) != null ? (comb ? comb.avg_tps : d.avg_tps) + ' t/s' : '-'}</div>
          <div class="kpi-sub mono">主 ${d.avg_tps != null ? d.avg_tps + ' t/s' : '-'} · 模型 ${fmtDur(comb ? comb.llm_ms : d.llm_ms)}</div>
        </div>
        <div class="mini">
          <div class="l">平均首字延迟 (TTFT)</div>
          <div class="v">${(comb ? comb.avg_ttft_ms : d.avg_ttft_ms) != null ? Math.round(comb ? comb.avg_ttft_ms : d.avg_ttft_ms) + ' ms' : '-'}</div>
          <div class="kpi-sub mono">工具耗时 ${fmtDur(d.tool_ms)} · 墙钟 ${fmtDur(d.wall_ms)}</div>
        </div>
        <div class="mini">
          <div class="l">${(comb ? comb.wb_credits : d.wb_credits) > 0 ? 'API 折算 / WorkBuddy Credits' : '等值 API 费用（本地节省）'}</div>
          <div class="v good">${fmtCost(combCost)}</div>
          <div class="kpi-sub mono">${(comb ? comb.wb_credits : d.wb_credits) > 0 ? ((comb ? comb.wb_credits : d.wb_credits).toFixed(2) + ' Credits · 主 ' + fmtCost(selfCost)) : ('主 ' + fmtCost(selfCost) + (comb ? ' / 子 ' + fmtCost(combCost - selfCost) : ''))}</div>
        </div>
        <div class="mini">
          <div class="l">总步数 / 工具调用</div>
          <div class="v">${comb ? comb.steps_count : d.steps_count} 步</div>
          <div class="kpi-sub mono">工具调用 ${comb ? (comb.tools_total ?? 0) : Object.values(d.tools_count || {}).reduce((a,b)=>a+b, 0)} 次${comb && rootObj.subagent_count ? (' · ' + rootObj.subagent_count + ' 子代理') : ''}</div>
        </div>
      </div>

      ${toolTags ? `<div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:10px">${toolTags}</div>` : ''}
      ${subHtml}
      ${buildSvgChart(d.steps)}

      <div class="section-title">
        <span>逐步骤 Token / 缓存 / TPS 明细（共 ${d.steps.length} 步）</span>
        <span class="mono" style="font-size:11px;color:var(--muted)">最新在上方 · 匹配到服务端日志时优先展示实测 TPS & 草稿率</span>
      </div>
      <div class="table-wrap" style="max-height:420px">
        <table>
          <thead>
            <tr>
              <th>#</th><th>时间</th><th class="num">新输入</th><th class="num">缓存读</th>
              <th class="num">命中率</th><th class="num">输出</th><th class="num">TPS</th>
              <th class="num">草稿率</th><th class="num">TTFT</th><th>调用工具</th>
            </tr>
          </thead>
          <tbody>
            ${d.steps.slice().reverse().map(s => {
              const tps = s.server_tps || s.tps;
              return `
                <tr>
                  <td class="mono">${s.idx}</td>
                  <td class="mono">${fmtTime(s.time_ms).slice(6)}</td>
                  <td class="num">${fmtExact(s.uncached_in)}</td>
                  <td class="num">${fmtExact(s.cache_read)}</td>
                  <td class="num ${hitClass(s.cache_hit_pct)}">${s.cache_hit_pct.toFixed(1)}%</td>
                  <td class="num">${fmtExact(s.output)}</td>
                  <td class="num">${tps != null ? tps + ' t/s' : '-'}</td>
                  <td class="num">${s.draft_acc != null ? s.draft_acc + '%' : '-'}</td>
                  <td class="num">${s.ttft_ms != null ? Math.round(s.ttft_ms) + 'ms' : '-'}</td>
                  <td class="mono" style="color:var(--muted)">${esc((s.tools || []).join(', '))}</td>
                </tr>
              `;
            }).join('')}
          </tbody>
        </table>
      </div>
    `;
  } catch (e) {
    pane.innerHTML = `<div class="empty">加载失败: ${esc(e)}</div>`;
  }
}

function populateCompareSelects() {
  if (!DATA) return;
  const opts = DATA.conversations.map(c => {
    const val = `${c.client}::${c.id}`;
    const tag = c.client === 'workbuddy' ? '[WB]' : '[DSH]';
    return `<option value="${esc(val)}">${tag} [${esc(c.model)}] ${esc(c.title.slice(0, 34))} (${fmtNum(c.combined.total_tokens)})</option>`;
  }).join('');
  const a = document.getElementById('cmpA'), b = document.getElementById('cmpB');
  const prevA = a.value, prevB = b.value;
  a.innerHTML = opts; b.innerHTML = opts;
  if (prevA && [...a.options].some(o => o.value === prevA)) a.value = prevA;
  if (prevB && [...b.options].some(o => o.value === prevB)) b.value = prevB;
  else if (b.options.length > 1) b.selectedIndex = 1;
  renderCompare();
}

function renderCompare() {
  if (!DATA || !DATA.conversations.length) return;
  const pick = v => {
    const [cl, id] = (v || '').split('::');
    return DATA.conversations.find(c => c.client === cl && c.id === id);
  };
  const A = pick(document.getElementById('cmpA').value);
  const B = pick(document.getElementById('cmpB').value);
  if (!A || !B) return;
  const cA = convCostUsd(A), cB = convCostUsd(B);
  const fmtCr = c => (c.combined.wb_credits || 0) > 0 ? c.combined.wb_credits.toFixed(2) + ' Credits' : (c.model.toLowerCase().includes('glimmer') ? '0 (本地免费)' : '-');
  const rows = [
    ['客户端 / 模型', `${A.client.toUpperCase()} · ${A.model}`, `${B.client.toUpperCase()} · ${B.model}`],
    ['总步数 / 工具调用总次数', `${A.combined.steps_count} 步 / ${A.combined.tools_total ?? '-'} 次`, `${B.combined.steps_count} 步 / ${B.combined.tools_total ?? '-'} 次`],
    ['派生子代理数', `${A.subagent_count} 个`, `${B.subagent_count} 个`],
    ['总 Token（输入 + 输出）', fmtExact(A.combined.total_tokens), fmtExact(B.combined.total_tokens)],
    ['总输入 Token（新输入 + 缓存命中）', fmtExact(A.combined.uncached_in + A.combined.cache_read + A.combined.cache_write), fmtExact(B.combined.uncached_in + B.combined.cache_read + B.combined.cache_write)],
    ['新增输入 Token（未命中）', fmtExact(A.combined.uncached_in), fmtExact(B.combined.uncached_in)],
    ['缓存命中 Token（Cache Read）', fmtExact(A.combined.cache_read), fmtExact(B.combined.cache_read)],
    ['KV 缓存命中率', A.combined.cache_hit_pct.toFixed(2) + '%', B.combined.cache_hit_pct.toFixed(2) + '%'],
    ['输出 Token（Output 含推理）', fmtExact(A.combined.output), fmtExact(B.combined.output)],
    ['峰值单步上下文', fmtExact(A.max_ctx), fmtExact(B.max_ctx)],
    ['平均首字延迟 (TTFT)', A.combined.avg_ttft_ms != null ? Math.round(A.combined.avg_ttft_ms) + ' ms' : '-', B.combined.avg_ttft_ms != null ? Math.round(B.combined.avg_ttft_ms) + ' ms' : '-'],
    ['纯解码均速 (TPS)', A.combined.avg_tps ? A.combined.avg_tps + ' t/s' : '-', B.combined.avg_tps ? B.combined.avg_tps + ' t/s' : '-'],
    ['总耗时 / 模型耗时', `${fmtDur(A.wall_ms)} / ${fmtDur(A.combined.llm_ms)}`, `${fmtDur(B.wall_ms)} / ${fmtDur(B.combined.llm_ms)}`],
    ['WorkBuddy Credits 实耗', fmtCr(A), fmtCr(B)],
    ['API 参考折算费用（按各自官方价）', fmtCost(cA), fmtCost(cB)],
  ];
  document.getElementById('cmpBody').innerHTML = `
    <div class="card">
      <div class="table-wrap">
        <table>
          <thead><tr><th>对比维度</th><th>对话 A：${esc(A.title.slice(0,48))}</th><th>对话 B：${esc(B.title.slice(0,48))}</th></tr></thead>
          <tbody>
            ${rows.map(([k, va, vb]) => `<tr><td style="color:var(--muted)">${k}</td><td class="mono">${esc(va)}</td><td class="mono">${esc(vb)}</td></tr>`).join('')}
          </tbody>
        </table>
      </div>
    </div>
  `;
}

function renderLive() {
  if (!DATA || !DATA.live) return;
  const lv = DATA.live;
  document.getElementById('liveSummaryMeta').textContent =
    `模型: ${lv.model_alias || '-'} | 单槽上限: ${fmtNum(lv.n_ctx_slot)} | 近期均速: ${lv.server_avg_tps ?? '-'} t/s | 草稿接受率: ${lv.server_draft_acc ?? '-'}%`;
  document.getElementById('slotsRow').innerHTML = (lv.slots || []).map(s => `
    <div class="slot-box ${s.is_processing ? 'busy' : ''}">
      <div style="font-weight:700">Slot ${s.id}</div>
      <div style="color:${s.is_processing ? 'var(--green)' : 'var(--muted)'}">${s.is_processing ? '推理中' : '空闲'}</div>
      <div style="color:var(--muted)">task ${s.id_task ?? '-'}</div>
    </div>
  `).join('');

  const reqs = lv.recent_requests || [];
  document.getElementById('liveReqBody').innerHTML = reqs.length ? reqs.map(r => `
    <tr>
      <td class="mono">${fmtTime(r.time_ms)}</td>
      <td class="mono">Slot ${r.slot}</td>
      <td class="mono">#${r.task}</td>
      <td class="num">${fmtExact(r.n_tokens)}</td>
      <td class="num ${hitClass(r.cache_hit_pct)}">${r.cache_hit_pct.toFixed(1)}%</td>
      <td class="num">${fmtExact(r.new_pp)}</td>
      <td class="num">${Math.round(r.pp_ms)}ms</td>
      <td class="num">${fmtExact(r.gen_tokens)}</td>
      <td class="num good">${r.tg_tps} t/s</td>
      <td class="num">${r.draft_acc != null ? r.draft_acc + '%' : '-'}</td>
      <td class="num">${r.mean_len != null ? r.mean_len : '-'}</td>
    </tr>
  `).join('') : `<tr><td colspan="11" class="empty">等待实验室日志数据（SSH 轮询每 8s 自动更新）</td></tr>`;
}

function renderAll() {
  renderHeaderAndKpi();
  renderList();
  renderLive();
  if (currentTab === 'compare') populateCompareSelects();
}

async function refreshAll() {
  try {
    const res = await fetch('/api/overview');
    DATA = await res.json();
    if (!selectedConv && DATA.conversations.length) {
      const first = DATA.conversations[0];
      selectedConv = { client: first.client, id: first.id, rootId: first.id };
    }
    renderAll();
    if (selectedConv && currentTab === 'conversations') await loadDetail();
  } catch (e) {
    console.error('refresh failed', e);
  }
}

updateCurrencyBtn();
refreshAll();
timer = setInterval(() => { if (autoRefresh) refreshAll(); }, 3000);
</script>
</body>
</html>
"""


def make_handler(poller: LiveLabPoller):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/overview":
                self._send_json(build_unified_snapshot(poller))
            elif parsed.path == "/api/session":
                qs = urllib.parse.parse_qs(parsed.query)
                client = (qs.get("client") or [""])[0]
                sid = (qs.get("id") or [""])[0]
                detail = get_session_detail(client, sid, poller)
                if detail is None:
                    self._send_json({"error": "not_found"}, status=404)
                else:
                    self._send_json(detail)
            elif parsed.path == "/api/live":
                self._send_json(poller.snapshot())
            elif parsed.path == "/health":
                self._send_json({"status": "ok"})
            else:
                self._send_json({"error": "not_found"}, status=404)

    return DashboardHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab A100 Multi-Client Per-Conversation Monitor Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18089)
    parser.add_argument("--llama-url", default="http://127.0.0.1:18080")
    args = parser.parse_args()

    poller = LiveLabPoller(llama_url=args.llama_url)
    poller.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(poller))
    print(f"Monitor Dashboard running at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        poller.stop()
        server.server_close()


if __name__ == "__main__":
    main()
