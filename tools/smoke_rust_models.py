#!/usr/bin/env python3
"""Quick live GPU smoke, tool-calling, and benchmark test for Rust strata-server + strata-cli
fronting strata-poly.exe on Ling (bailingmoe3_loop) and Qwen4 (qwen4exp_loop / En-Sane 35B)."""

from __future__ import annotations

import argparse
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
DEFAULT_SERVER = WT_ROOT / "rust" / "target" / "release" / "strata-server.exe"
DEFAULT_CLI = WT_ROOT / "rust" / "target" / "release" / "strata-cli.exe"
DEFAULT_ENGINE = MAIN_ROOT / "build" / "bin" / "strata-poly.exe"
CUDA_BIN = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class ModelSpec:
    key: str
    alias: str
    model: Path
    draft: Path | None
    chat_template: Path | None
    extra_engine_args: list[str] = field(default_factory=list)


MODELS: dict[str, ModelSpec] = {
    "ling": ModelSpec(
        key="ling",
        alias="lingloop-8b-rust",
        model=Path(r"C:\Users\Travis\.unsloth\models\WebBrain-LingLoop-8B-A1.3B-LoopUD-Q6_v2.gguf"),
        draft=Path(r"C:\dev\models\ling-3-tiny-ubtree\dflash-Ling-3.0-tiny-F16.gguf"),
        chat_template=WT_ROOT / "tools" / "bailing_v3.jinja",
        extra_engine_args=["--kv", "q8_0", "--max-context", "32768", "--conversation-cache-mib", "512"],
    ),
    "qwen4": ModelSpec(
        key="qwen4",
        alias="ensane-35b-rust",
        model=Path(r"C:\dev\models\qwen4-35b-a3b\En-Sane-heal-Small.gguf"),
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


def get_text(url: str, timeout: float = 15.0) -> tuple[int, str]:
    with OPENER.open(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8")


def post_json(url: str, body: dict, timeout: float = 180.0) -> tuple[int, dict]:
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


def stream_chat(url: str, body: dict, timeout: float = 180.0) -> tuple[str, str, list[dict], bool, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunks: list[dict] = []
    done_marker = False
    usage: dict = {}
    with OPENER.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line == "data: [DONE]":
                done_marker = True
            elif line.startswith("data: {"):
                obj = json.loads(line[6:])
                chunks.append(obj)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices", []):
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(delta["reasoning_content"])
    return "".join(content_parts), "".join(reasoning_parts), chunks, done_marker, usage


def trunc(s: str | None, n: int = 120) -> str:
    if not s:
        return ""
    s = s.replace("\r", "").replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + "..."


def run_model(
    spec: ModelSpec,
    port: int,
    server_exe: Path,
    engine_exe: Path,
    cli_exe: Path,
    use_draft: bool,
) -> dict:
    print(f"\n{'=' * 72}")
    print(f"MODEL: {spec.key} ({spec.alias}) | port={port}")
    print(f"  GGUF: {spec.model}")
    print(f"{'=' * 72}")

    result: dict = {
        "model": spec.key,
        "alias": spec.alias,
        "checks": {},
        "prefill_tok_s": None,
        "decode_tok_s": None,
        "tool_calls": None,
    }

    if not spec.model.exists():
        raise FileNotFoundError(f"Model file not accessible: {spec.model}")

    # 1. CLI inspect + gguf-check
    t0 = time.perf_counter()
    insp = subprocess.run(
        [str(cli_exe), "inspect", str(spec.model), "--vram-gb", "16"],
        capture_output=True,
        text=True,
        check=True,
    )
    chk = subprocess.run(
        [str(cli_exe), "gguf-check", str(spec.model)],
        capture_output=True,
        text=True,
        check=True,
    )
    print(insp.stdout.strip())
    print(f"[ok] cli inspect + gguf-check ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    result["checks"]["cli_inspect"] = True

    # 2. Build server + engine command
    cmd = [
        str(server_exe),
        "--engine", str(engine_exe),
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
        print(f"  DRAFT: {spec.draft}")
    elif spec.draft is not None and use_draft:
        print(f"  [warn] draft not found, skipping: {spec.draft}")

    # Skip --draft-vocab if draft is disabled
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

    try:
        # 3. Wait for /health
        health = None
        for _ in range(1800):  # up to 180s
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"strata-server exited early ({proc.returncode}):\n{out[-3000:]}")
            try:
                code, h = get_json(f"{base_url}/health", timeout=2.0)
                if code == 200 and h.get("status") == "ok" and h.get("loaded"):
                    health = h
                    break
            except Exception:
                pass
            time.sleep(0.1)
        if health is None:
            raise TimeoutError(f"Timed out waiting for {base_url}/health")
        load_s = time.perf_counter() - t_start
        assert health.get("service") == "strata", f"unexpected /health: {health}"
        print(f"[ok] /health ready in {load_s:.1f}s: {health}")
        result["checks"]["health"] = True

        # 4. /v1/models, /props, /metrics
        code, models = get_json(f"{base_url}/v1/models")
        assert code == 200 and models["data"][0]["id"] == spec.alias
        code, props = get_json(f"{base_url}/props")
        assert code == 200 and props["model_alias"] == spec.alias
        code, metrics = get_text(f"{base_url}/metrics")
        assert code == 200 and "strata_requests_total" in metrics
        print(f"[ok] /v1/models, /props, /metrics")
        result["checks"]["endpoints"] = True

        # 5. /tokenize + /detokenize round-trip
        sample_text = "Hello, world! What is 2 + 2?"
        _, tok_res = post_json(f"{base_url}/tokenize", {"content": sample_text})
        tokens = tok_res["tokens"]
        assert isinstance(tokens, list) and len(tokens) > 0
        _, detok_res = post_json(f"{base_url}/detokenize", {"tokens": tokens})
        assert detok_res["content"] == sample_text, (
            f"detokenize mismatch: {detok_res['content']!r} != {sample_text!r}"
        )
        print(f"[ok] /tokenize + /detokenize round-trip ({len(tokens)} tokens)")
        result["checks"]["tokenize_roundtrip"] = True

        # 6. Non-streaming math check
        _, r1 = post_json(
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
        msg1 = r1["choices"][0]["message"]
        c1 = msg1.get("content") or ""
        rc1 = msg1.get("reasoning_content") or ""
        timings1 = r1.get("timings") or {}
        usage1 = r1.get("usage") or {}
        has_391 = ("391" in c1) or ("391" in rc1)
        result["prefill_tok_s"] = timings1.get("prompt_per_second")
        result["decode_tok_s"] = timings1.get("predicted_per_second")
        print(
            f"[{'ok' if has_391 else 'FAIL'}] non-stream math: content={trunc(c1, 80)!r} "
            f"reasoning={trunc(rc1, 80)!r} usage={usage1} "
            f"pp={timings1.get('prompt_per_second', 0):.1f} tok/s "
            f"tg={timings1.get('predicted_per_second', 0):.1f} tok/s"
        )
        assert has_391, f"Expected '391' in output, got content={c1!r} reasoning={rc1!r}"
        result["checks"]["non_stream_math"] = True

        # 7. Streaming SSE coding check
        sc, sr, chunks, done_marker, susage = stream_chat(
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
        assert done_marker, "Missing data: [DONE]"
        assert chunks and chunks[-1].get("choices") == [] and chunks[-1].get("usage"), (
            f"Missing trailing usage chunk: {chunks[-1] if chunks else None}"
        )
        assert len(sc) + len(sr) > 10, "Empty streamed output"
        print(
            f"[ok] stream SSE ({len(chunks)} chunks, usage={susage}): "
            f"content={trunc(sc, 80)!r} reasoning={trunc(sr, 60)!r}"
        )
        result["checks"]["stream_sse"] = True

        # 8. Tool-calling test
        _, r3 = post_json(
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
        msg3 = r3["choices"][0]["message"]
        tcs = msg3.get("tool_calls") or []
        result["tool_calls"] = tcs
        tc_ok = any(
            (tc.get("function") or {}).get("name") == "get_weather"
            and "tokyo" in ((tc.get("function") or {}).get("arguments") or "").lower()
            for tc in tcs
        )
        print(
            f"[{'ok' if tc_ok else 'WARN'}] tool-call: finish={r3['choices'][0].get('finish_reason')} "
            f"tool_calls={tcs} content={trunc(msg3.get('content'), 80)!r} "
            f"reasoning={trunc(msg3.get('reasoning_content'), 60)!r}"
        )
        result["checks"]["tool_call"] = tc_ok

        # 9. strata-cli bench-http
        bench = subprocess.run(
            [
                str(cli_exe), "bench-http",
                "--url", base_url,
                "--model", spec.alias,
                "--prompts", "2",
                "--concurrency", "1",
                "--max-tokens", "64",
                "--stream",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        print("[ok] strata-cli bench-http:")
        for line in bench.stdout.strip().splitlines():
            print("    " + line)
        result["checks"]["bench_http"] = True

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        # Give Windows a brief moment to reclaim GPU VRAM from the terminated Job Object
        time.sleep(1.5)

    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="ling,qwen4", help="Comma-separated: ling,qwen4")
    ap.add_argument("--port-base", type=int, default=18190)
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    ap.add_argument("--cli", type=Path, default=DEFAULT_CLI)
    args = ap.parse_args()

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    results = []
    failed = False
    for idx, key in enumerate(selected):
        if key not in MODELS:
            print(f"Unknown model key: {key} (choices: {', '.join(MODELS)})", file=sys.stderr)
            return 2
        try:
            res = run_model(
                MODELS[key],
                args.port_base + idx,
                args.server,
                args.engine,
                args.cli,
                use_draft=not args.no_draft,
            )
            results.append(res)
            if not all(res["checks"].values()):
                failed = True
        except Exception as exc:
            print(f"[FAIL] {key}: {exc}", file=sys.stderr)
            failed = True

    print(f"\n{'=' * 72}")
    print("SUMMARY")
    print(f"{'=' * 72}")
    for r in results:
        passed = sum(1 for v in r["checks"].values() if v)
        total = len(r["checks"])
        pp = f"{r['prefill_tok_s']:.1f}" if r["prefill_tok_s"] else "-"
        tg = f"{r['decode_tok_s']:.1f}" if r["decode_tok_s"] else "-"
        print(
            f"  {r['model']:6s} ({r['alias']:16s}): {passed}/{total} checks passed | "
            f"pp={pp} tok/s | tg={tg} tok/s | tool_call={r['checks'].get('tool_call')}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
