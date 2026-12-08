#!/usr/bin/env python3
"""Head-to-head A/B comparison: Old C++ frontend (unbiased-strata.exe) vs. New Rust frontend (strata-server.exe)
on BASE (non-looped) Ling-3.0-tiny and Qwen4-35B-A3B fronting the identical strata-poly.exe CUDA engine."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

WT_ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = WT_ROOT.parent
OLD_SERVER = MAIN_ROOT / "build" / "bin" / "unbiased-strata.exe"
NEW_SERVER = WT_ROOT / "rust" / "target" / "release" / "strata-server.exe"
ENGINE_EXE = MAIN_ROOT / "build" / "bin" / "strata-poly.exe"
CLI_EXE = WT_ROOT / "rust" / "target" / "release" / "strata-cli.exe"
CUDA_BIN = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TOKENIZE_CORPUS = [
    "Hello, world! What is 2 + 2?",
    "def is_prime(n: int) -> bool:\n    return n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))",
    "Tokyo 東京 — café naïve 3.14159",
]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mib(pid: int) -> float | None:
    if sys.platform != "win32":
        return None
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
        if not ok:
            return None
        return pmc.WorkingSetSize / (1024 * 1024)
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


@dataclass
class ModelSpec:
    key: str
    alias: str
    model: Path
    draft: Path | None
    chat_template: Path | None
    extra_engine_args: list[str] = field(default_factory=list)


BASE_MODELS: dict[str, ModelSpec] = {
    "ling-base": ModelSpec(
        key="ling-base",
        alias="ling-3.0-tiny",
        model=Path(
            r"C:\Users\Travis\.cache\huggingface\hub\models--bartowski--Ling-3.0-tiny-GGUF"
            r"\snapshots\ea072726af0d2e8ba325b2f90fc0efa762105a91\Ling-3.0-tiny-Q6_K.gguf"
        ),
        draft=Path(r"C:\dev\models\ling-3-tiny-ubtree\dflash-Ling-3.0-tiny-F16.gguf"),
        chat_template=WT_ROOT / "tools" / "bailing_v3.jinja",
        extra_engine_args=["--kv", "q8_0", "--max-context", "32768", "--conversation-cache-mib", "512"],
    ),
    "qwen4-base": ModelSpec(
        key="qwen4-base",
        alias="qwen4-35b-a3b",
        model=Path(
            r"C:\Users\Travis\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF"
            r"\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-IQ4_NL"
            r"\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"
        ),
        draft=Path(r"C:\dev\models\qwen4-35b-a3b\mtp-Qwen4-35B-A3B-Q8_0.gguf"),
        chat_template=None,
        extra_engine_args=[
            "--draft-vocab", "65536",
            "--kv", "q8_0",
            "--max-context", "16384",
            "--prompt-batch", "256",
            "--stage-mib", "384",
            "--vram-reserve-mib", "256",
            "--conversation-cache-mib", "512",
        ],
    ),
}


def get_json(url: str, timeout: float = 15.0) -> tuple[int, dict]:
    with OPENER.open(url, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def post_json(url: str, body: dict, timeout: float = 240.0) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {raw}") from e


def stream_chat(url: str, body: dict, timeout: float = 240.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunks = 0
    done_marker = False
    usage: dict = {}
    timings: dict = {}
    with OPENER.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line == "data: [DONE]":
                done_marker = True
            elif line.startswith("data: {"):
                chunks += 1
                obj = json.loads(line[6:])
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                for ch in obj.get("choices", []):
                    delta = ch.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or ""
                    if (c or r) and ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "chunks": chunks,
        "done_marker": done_marker,
        "ttft_ms": ttft_ms or wall_ms,
        "wall_ms": wall_ms,
        "usage": usage,
        "timings": timings,
    }


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        else:
            proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    time.sleep(2.0)


def run_arm(spec: ModelSpec, arm: str, server_exe: Path, port: int, use_draft: bool) -> dict:
    print(f"\n--- [{spec.key}] {arm.upper()} ({server_exe.name}) on :{port} ---")
    cmd = [
        str(server_exe),
        "--engine", str(ENGINE_EXE),
        "-m", str(spec.model),
        "--alias", spec.alias,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--jinja",
    ]
    if spec.chat_template is not None:
        cmd += ["--chat-template-file", str(spec.chat_template)]

    engine_args = ["--model", str(spec.model)]
    draft_active = use_draft and spec.draft is not None and spec.draft.exists()
    if draft_active:
        engine_args += ["--draft-model", str(spec.draft)]

    filtered_extra = []
    skip_next = False
    for a in spec.extra_engine_args:
        if skip_next:
            skip_next = False
            continue
        if a == "--draft-vocab" and not draft_active:
            skip_next = True
            continue
        filtered_extra.append(a)
    engine_args += filtered_extra
    cmd += ["--"] + engine_args

    env = os.environ.copy()
    if CUDA_BIN.exists():
        env["PATH"] = f"{CUDA_BIN};{env.get('PATH', '')}"

    base_url = f"http://127.0.0.1:{port}"
    t_start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    out: dict = {"arm": arm, "model": spec.key}
    try:
        health = None
        for _ in range(2400):  # up to 240s for cold 31 GB split Qwen4 load
            if proc.poll() is not None:
                logs = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"{arm} server exited early ({proc.returncode}):\n{logs[-3000:]}")
            try:
                code, h = get_json(f"{base_url}/health", timeout=2.0)
                if code == 200 and h.get("status") == "ok":
                    health = h
                    break
            except Exception:
                pass
            time.sleep(0.1)
        if health is None:
            raise TimeoutError(f"Timed out waiting for {arm} /health")

        out["load_s"] = round(time.perf_counter() - t_start, 2)
        out["rss_mib"] = get_rss_mib(proc.pid)
        print(
            f"  ready in {out['load_s']:.2f}s | frontend RSS="
            f"{out['rss_mib']:.1f} MiB | max_ctx={health.get('max_context')}"
        )

        # 1. /tokenize exact IDs
        tok_lists = []
        for s in TOKENIZE_CORPUS:
            _, tr = post_json(f"{base_url}/tokenize", {"content": s})
            tok_lists.append(tr["tokens"])
        out["tokenize"] = tok_lists

        # 2. Non-stream math
        t0 = time.perf_counter()
        _, r_math = post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": spec.alias,
                "messages": [
                    {"role": "user", "content": "What is 17 * 23? Reply with just the number."}
                ],
                "temperature": 0.0,
                "max_tokens": 256,
            },
        )
        math_wall = (time.perf_counter() - t0) * 1000.0
        mmsg = r_math["choices"][0]["message"]
        mt = r_math.get("timings") or {}
        mu = r_math.get("usage") or {}
        out["math"] = {
            "content": mmsg.get("content") or "",
            "reasoning": mmsg.get("reasoning_content") or "",
            "prompt_tokens": mu.get("prompt_tokens"),
            "completion_tokens": mu.get("completion_tokens"),
            "pp_tok_s": mt.get("prompt_per_second"),
            "tg_tok_s": mt.get("predicted_per_second"),
            "wall_ms": math_wall,
        }
        print(
            f"  math: content={out['math']['content']!r} "
            f"p={mu.get('prompt_tokens')} c={mu.get('completion_tokens')} "
            f"pp={mt.get('prompt_per_second', 0):.1f} tg={mt.get('predicted_per_second', 0):.1f} tok/s"
        )

        # 3. Streaming SSE
        sres = stream_chat(
            f"{base_url}/v1/chat/completions",
            {
                "model": spec.alias,
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Write a 5-line Python function is_prime(n)."}
                ],
                "temperature": 0.0,
                "max_tokens": 192,
            },
        )
        out["stream"] = sres
        print(
            f"  stream: chunks={sres['chunks']} done={sres['done_marker']} "
            f"ttft={sres['ttft_ms']:.1f}ms wall={sres['wall_ms']:.1f}ms "
            f"usage={sres['usage']}"
        )

        # 4. Tool calling
        _, r_tool = post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": spec.alias,
                "messages": [
                    {"role": "user", "content": "Use the get_weather tool to check the weather in Tokyo."}
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get the current weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string", "description": "City name"}
                                },
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 256,
            },
        )
        tmsg = r_tool["choices"][0]["message"]
        tcs = tmsg.get("tool_calls") or []
        out["tool"] = {
            "finish_reason": r_tool["choices"][0].get("finish_reason"),
            "tool_calls": tcs,
            "content": tmsg.get("content") or "",
            "reasoning": tmsg.get("reasoning_content") or "",
        }
        print(f"  tool: finish={out['tool']['finish_reason']} calls={tcs}")

        # 5. bench-http (3 prompts streamed)
        bproc = subprocess.run(
            [
                str(CLI_EXE), "bench-http",
                "--url", base_url,
                "--model", spec.alias,
                "--prompts", "3",
                "--concurrency", "1",
                "--max-tokens", "64",
                "--stream",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        bjson = json.loads(bproc.stdout)
        out["bench"] = bjson
        print(
            f"  bench-http (3x64): ttft_p50={bjson.get('ttft_p50_ms') or 0:.1f}ms "
            f"pp={bjson.get('prompt_tok_s') or 0:.1f} tok/s "
            f"tg={bjson.get('decode_tok_s') or 0:.1f} tok/s "
            f"total={bjson.get('total_tok_s') or 0:.1f} tok/s"
        )
    finally:
        kill_tree(proc)

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="ling-base,qwen4-base")
    ap.add_argument("--port-base", type=int, default=18210)
    ap.add_argument("--no-draft", action="store_true")
    args = ap.parse_args()

    keys = [k.strip() for k in args.models.split(",") if k.strip()]

    # Inspect both base models with strata-cli first (verifies 2-shard Qwen4 too)
    for k in keys:
        spec = BASE_MODELS[k]
        print(f"\n=== strata-cli inspect: {k} ===")
        insp = subprocess.run(
            [str(CLI_EXE), "inspect", str(spec.model), "--vram-gb", "16"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(insp.stdout.strip())

    all_results: dict[str, dict[str, dict]] = {}
    port = args.port_base
    for k in keys:
        spec = BASE_MODELS[k]
        old_res = run_arm(spec, "old", OLD_SERVER, port, use_draft=not args.no_draft)
        port += 1
        new_res = run_arm(spec, "new", NEW_SERVER, port, use_draft=not args.no_draft)
        port += 1
        all_results[k] = {"old": old_res, "new": new_res}

    print("\n" + "=" * 80)
    print("A/B COMPARISON SUMMARY: OLD (unbiased-strata.exe) vs NEW (strata-server.exe)")
    print("=" * 80)
    for k, pair in all_results.items():
        o, n = pair["old"], pair["new"]
        tok_match = o["tokenize"] == n["tokenize"]
        math_match = o["math"]["content"].strip() == n["math"]["content"].strip()
        stream_match = (o["stream"]["content"] == n["stream"]["content"]) and (
            o["stream"]["reasoning"] == n["stream"]["reasoning"]
        )
        o_tc = [(c["function"]["name"], c["function"]["arguments"]) for c in o["tool"]["tool_calls"]]
        n_tc = [(c["function"]["name"], c["function"]["arguments"]) for c in n["tool"]["tool_calls"]]
        tool_match = o_tc == n_tc
        print(f"\n[{k}]")
        print(f"  Frontend RSS : OLD {o['rss_mib']:.1f} MiB  vs  NEW {n['rss_mib']:.1f} MiB")
        print(f"  Load time    : OLD {o['load_s']:.2f}s     vs  NEW {n['load_s']:.2f}s")
        print(f"  /tokenize    : {'EXACT MATCH (3/3)' if tok_match else 'DIFF'}")
        if not tok_match:
            for i, (ot, nt) in enumerate(zip(o["tokenize"], n["tokenize"])):
                if ot != nt:
                    print(f"    sample {i}: OLD={ot[:12]} (len={len(ot)}) NEW={nt[:12]} (len={len(nt)})")
        print(
            f"  Math (17*23) : OLD content={o['math']['content']!r} (p={o['math']['prompt_tokens']} c={o['math']['completion_tokens']} tg={o['math']['tg_tok_s'] or 0:.1f}) "
            f"vs NEW content={n['math']['content']!r} (p={n['math']['prompt_tokens']} c={n['math']['completion_tokens']} tg={n['math']['tg_tok_s'] or 0:.1f}) | match={math_match}"
        )
        print(
            f"  Stream SSE   : OLD ttft={o['stream']['ttft_ms']:.1f}ms chunks={o['stream']['chunks']} "
            f"vs NEW ttft={n['stream']['ttft_ms']:.1f}ms chunks={n['stream']['chunks']} | exact_text={stream_match}"
        )
        print(f"  Tool call    : OLD {o_tc} vs NEW {n_tc} | match={tool_match}")
        print(
            f"  bench-http   : OLD ttft={o['bench'].get('ttft_p50_ms') or 0:.1f}ms pp={o['bench'].get('prompt_tok_s') or 0:.1f} tg={o['bench'].get('decode_tok_s') or 0:.1f} tok/s "
            f"vs NEW ttft={n['bench'].get('ttft_p50_ms') or 0:.1f}ms pp={n['bench'].get('prompt_tok_s') or 0:.1f} tg={n['bench'].get('decode_tok_s') or 0:.1f} tok/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
