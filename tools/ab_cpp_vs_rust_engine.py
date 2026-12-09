#!/usr/bin/env python3
"""Phase 4.2 Real C++ vs. Rust Engine Interleaved A/B Verification Harness.

Compares C++ `strata-poly.exe` (`engine=cpp`) directly against Rust `strata-poly.exe`
(`engine=rust`) on Base Qwen4-35B-A3B (UD-IQ4_NL, q8_0 KV):

1. Engine Identity Gate: asserts `--version` and stderr report `engine=cpp` vs `engine=rust`.
2. Exact Token Parity Gate (`STRATA_FREEZE_EXPERTS=1`, 128 greedy tokens, `--kv q8_0 --lookup 0 --window 1`):
   - CPU offload (`--no-gpu-experts --no-draft` and `--no-gpu-experts` MTP)
   - Matched-residency GPU (1k & 4k, `--no-draft` and MTP) with identical `cached_experts`
3. Startup Memory Parity Gate: compares `cached_experts`, `total_experts`, and `vram_free_mib`
   (`cached_experts` exact match, `|vram_free_mib delta| <= 64` MiB).
4. Interleaved Performance A/B (`--reps 3 --follow --lookup 0 --kv q8_0 --max-new 256`,
   depths 1k / 4k / 16k, `no_draft` & `mtp`): reports interleaved medians for
   PP tok/s, TTFT (ms), decode tok/s, VRAM hit %, swaps, and MTP acceptance.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import bench_qwen4_real_code as B  # noqa: E402

RE_ENGINE = re.compile(r"strata-poly:\s+engine=(cpp|rust)\b")
RE_STARTUP = re.compile(
    r"strata-poly:\s+startup\s+engine=(cpp|rust)\s+cached_experts=(\d+)\s+total_experts=(\d+)\s+vram_free_mib=(-?\d+)"
)
RE_PROMPT = re.compile(r"prompt\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s")
RE_GEN = re.compile(r"generated\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s")
RE_VRAM = re.compile(r"experts from VRAM\s+([\d.]+)%")
RE_CPU_MS = re.compile(r"CPU experts\s+([\d.]+)\s+ms/token")
RE_ROUTE_MS = re.compile(r"router wait\s+([\d.]+)\s+ms/token")
RE_SWAP = re.compile(r"(\d+)\s+experts swapped")
RE_ACC = re.compile(r"(\d+)\s+of\s+(\d+)\s+guessed")


def parse_stderr(stderr: str) -> dict:
    m_eng = RE_ENGINE.search(stderr)
    m_st = RE_STARTUP.search(stderr)
    m_p = RE_PROMPT.search(stderr)
    m_g = RE_GEN.search(stderr)
    m_v = RE_VRAM.search(stderr)
    m_c = RE_CPU_MS.search(stderr)
    m_r = RE_ROUTE_MS.search(stderr)
    m_s = RE_SWAP.search(stderr)
    m_a = RE_ACC.search(stderr)

    prompt_tokens = int(m_p.group(1)) if m_p else None
    pp_tps = float(m_p.group(2)) if m_p else None
    ttft_ms = (
        round(1000.0 * prompt_tokens / pp_tps, 2)
        if prompt_tokens is not None and pp_tps and pp_tps > 0
        else None
    )
    acc_ok = int(m_a.group(1)) if m_a else None
    acc_tot = int(m_a.group(2)) if m_a else None
    acc_pct = (
        round(100.0 * acc_ok / acc_tot, 2)
        if acc_ok is not None and acc_tot and acc_tot > 0
        else None
    )

    return {
        "engine": m_eng.group(1) if m_eng else None,
        "startup_engine": m_st.group(1) if m_st else None,
        "cached_experts": int(m_st.group(2)) if m_st else None,
        "total_experts": int(m_st.group(3)) if m_st else None,
        "vram_free_mib": int(m_st.group(4)) if m_st else None,
        "prompt_tokens": prompt_tokens,
        "pp_tps": pp_tps,
        "ttft_ms": ttft_ms,
        "gen_tokens": int(m_g.group(1)) if m_g else None,
        "dec_tps": float(m_g.group(2)) if m_g else None,
        "vram_pct": float(m_v.group(1)) if m_v else None,
        "cpu_ms_tok": float(m_c.group(1)) if m_c else None,
        "route_ms_tok": float(m_r.group(1)) if m_r else None,
        "swaps": int(m_s.group(1)) if m_s else None,
        "acc_ok": acc_ok,
        "acc_tot": acc_tot,
        "acc_pct": acc_pct,
    }


def build_child_env(
    env_extra: dict[str, str] | None = None,
    base_env: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build a child process env with engine override vars stripped, then apply explicit overrides."""
    src = os.environ if base_env is None else base_env
    env = {
        k: v
        for k, v in src.items()
        if not (k.upper().startswith("STRATA_") or k.upper() == "LLAMA_LOOP_COUNT")
    }
    overrides = {str(k): str(v) for k, v in (env_extra or {}).items()}
    env.update(overrides)
    return env, overrides


def parse_token_ids(raw: str) -> list[int]:
    """Strictly parse comma-separated non-negative integer token IDs."""
    text = raw.strip()
    if not text:
        return []
    parts = text.split(",")
    tokens: list[int] = []
    for idx, part in enumerate(parts):
        s = part.strip()
        if not s or not re.fullmatch(r"\d+", s):
            raise AssertionError(
                f"Malformed token ID at position {idx}: {part!r} (raw output head: {text[:120]!r})"
            )
        tokens.append(int(s))
    return tokens


def validate_parity_case(
    name: str,
    c_rec: dict,
    c_out: str,
    r_rec: dict,
    r_out: str,
    max_new: int,
    is_gpu: bool,
    is_w8: bool,
    env_overrides: dict[str, str],
) -> tuple[dict, str | None]:
    """Validate one Gate 2 parity case strictly. Returns (entry, error_message_or_None)."""
    c_toks = parse_token_ids(c_out)
    r_toks = parse_token_ids(r_out)
    matched = sum(1 for a, b in zip(c_toks, r_toks) if a == b)
    exact = c_toks == r_toks and len(c_toks) == max_new

    startup_ok = (
        c_rec.get("startup_engine") == "cpp"
        and r_rec.get("startup_engine") == "rust"
        and c_rec.get("cached_experts") is not None
        and r_rec.get("cached_experts") is not None
        and c_rec.get("total_experts") is not None
        and r_rec.get("total_experts") is not None
        and c_rec.get("vram_free_mib") is not None
        and r_rec.get("vram_free_mib") is not None
    )
    totals_ok = (
        startup_ok
        and c_rec["total_experts"] > 0
        and c_rec["total_experts"] == r_rec["total_experts"]
    )
    if not startup_ok:
        residency_ok = False
    elif is_gpu:
        residency_ok = (
            c_rec["cached_experts"] == r_rec["cached_experts"]
            and c_rec["cached_experts"] > 0
            and r_rec["cached_experts"] > 0
        )
    else:
        residency_ok = (
            c_rec["cached_experts"] == 0
            and r_rec["cached_experts"] == 0
        )

    if is_w8:
        c_ok, c_tot = c_rec.get("acc_ok"), c_rec.get("acc_tot")
        r_ok, r_tot = r_rec.get("acc_ok"), r_rec.get("acc_tot")
        drafted_ok = (
            c_ok is not None
            and c_tot is not None
            and r_ok is not None
            and r_tot is not None
            and c_tot > 0
            and r_tot > 0
            and 0 <= c_ok <= c_tot
            and 0 <= r_ok <= r_tot
            and c_ok == r_ok
            and c_tot == r_tot
        )
    else:
        drafted_ok = True

    entry = {
        "name": name,
        "env_overrides": dict(env_overrides),
        "n_tokens": len(c_toks),
        "matched": matched,
        "exact": exact,
        "startup_ok": startup_ok,
        "totals_ok": totals_ok,
        "cpp_startup_engine": c_rec.get("startup_engine"),
        "rust_startup_engine": r_rec.get("startup_engine"),
        "cpp_total_experts": c_rec.get("total_experts"),
        "rust_total_experts": r_rec.get("total_experts"),
        "cpp_cached_experts": c_rec.get("cached_experts"),
        "rust_cached_experts": r_rec.get("cached_experts"),
        "cpp_vram_free_mib": c_rec.get("vram_free_mib"),
        "rust_vram_free_mib": r_rec.get("vram_free_mib"),
        "cpp_acc_ok": c_rec.get("acc_ok"),
        "cpp_acc_tot": c_rec.get("acc_tot"),
        "rust_acc_ok": r_rec.get("acc_ok"),
        "rust_acc_tot": r_rec.get("acc_tot"),
        "residency_ok": residency_ok,
        "drafted_ok": drafted_ok,
    }

    err: str | None = None
    if not startup_ok:
        err = (
            f"Missing or mismatched startup fields in {name}: "
            f"cpp=({c_rec.get('startup_engine')}, cached={c_rec.get('cached_experts')}, total={c_rec.get('total_experts')}, vram={c_rec.get('vram_free_mib')}) "
            f"rust=({r_rec.get('startup_engine')}, cached={r_rec.get('cached_experts')}, total={r_rec.get('total_experts')}, vram={r_rec.get('vram_free_mib')})"
        )
    elif not totals_ok:
        err = (
            f"Total expert count mismatch or invalid in {name}: "
            f"cpp={c_rec.get('total_experts')} vs rust={r_rec.get('total_experts')}"
        )
    elif not residency_ok:
        err = (
            f"Placement/residency check failed in {name} (is_gpu={is_gpu}): "
            f"cpp={c_rec.get('cached_experts')} vs rust={r_rec.get('cached_experts')}"
        )
    elif not drafted_ok:
        err = (
            f"Speculative draft count check failed in {name}: "
            f"rust={r_rec.get('acc_ok')}/{r_rec.get('acc_tot')} vs cpp={c_rec.get('acc_ok')}/{c_rec.get('acc_tot')}"
        )
    elif not exact:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(c_toks, r_toks)) if a != b),
            min(len(c_toks), len(r_toks)),
        )
        err = (
            f"Token parity mismatch in {name} at idx {first_diff} "
            f"(len cpp={len(c_toks)}, rust={len(r_toks)}, expected={max_new}): "
            f"cpp={c_toks[first_diff:first_diff+5]} vs rust={r_toks[first_diff:first_diff+5]}"
        )
    return entry, err


def run_engine(
    bin_path: str,
    expected_engine: str,
    args: list[str],
    env_extra: dict[str, str] | None = None,
) -> tuple[dict, str]:
    env, overrides = build_child_env(env_extra)
    t0 = time.perf_counter()
    proc = subprocess.run([bin_path] + args, capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"{bin_path} exited {proc.returncode}\nARGS: {args}\nSTDERR:\n{proc.stderr[-1200:]}"
        )
    rec = parse_stderr(proc.stderr)
    if rec["engine"] != expected_engine:
        raise AssertionError(
            f"Engine identity mismatch for {bin_path}: expected engine={expected_engine}, got {rec['engine']!r}\n"
            f"STDERR head:\n{proc.stderr[:400]}"
        )
    rec["wall_s"] = round(wall, 3)
    rec["env_overrides"] = overrides
    return rec, proc.stdout.strip()


def verify_version_banner(bin_path: str, expected_engine: str) -> str:
    proc = subprocess.run([bin_path, "--version"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{bin_path} --version failed ({proc.returncode}): {proc.stderr}")
    out = proc.stdout.strip()
    token = f"engine={expected_engine}"
    if token not in out:
        raise AssertionError(
            f"{bin_path} --version expected {token!r}, got {out!r}"
        )
    return out


def summarize(rows: list[dict]) -> dict:
    def med_rng(key: str):
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            return None
        return {
            "median": round(statistics.median(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "values": [round(v, 2) for v in vals],
        }

    return {
        "n": len(rows),
        "pp_tps": med_rng("pp_tps"),
        "ttft_ms": med_rng("ttft_ms"),
        "dec_tps": med_rng("dec_tps"),
        "vram_pct": med_rng("vram_pct"),
        "swaps": med_rng("swaps"),
        "acc_ok": med_rng("acc_ok"),
        "acc_tot": med_rng("acc_tot"),
        "acc_pct": med_rng("acc_pct"),
        "cpu_ms_tok": med_rng("cpu_ms_tok"),
        "route_ms_tok": med_rng("route_ms_tok"),
        "wall_s": med_rng("wall_s"),
        "raw": rows,
    }


def pct_delta(rust_val: float | None, cpp_val: float | None) -> float | None:
    if rust_val is None or cpp_val is None or cpp_val == 0:
        return None
    return round(100.0 * (rust_val - cpp_val) / cpp_val, 2)


def query_gpu_telemetry() -> dict | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.current.graphics,clocks.current.memory,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 5:
            return {"raw": first}
        return {
            "name": parts[0],
            "graphics_mhz": int(float(parts[1])),
            "memory_mhz": int(float(parts[2])),
            "temp_c": int(float(parts[3])),
            "power_w": round(float(parts[4]), 1),
        }
    except Exception:
        return None


def fmt_gpu_telemetry(g: dict | None) -> str:
    if not g:
        return "unavailable"
    if "raw" in g:
        return g["raw"]
    return (
        f"{g['name']} | gfx={g['graphics_mhz']} MHz mem={g['memory_mhz']} MHz "
        f"temp={g['temp_c']} C power={g['power_w']} W"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="C++ vs Rust strata-poly A/B verification gate")
    ap.add_argument("--cpp-bin", default=str(REPO / "build" / "bin" / "strata-poly.exe"))
    ap.add_argument("--rust-bin", default=str(REPO / "rust" / "target" / "release" / "strata-poly.exe"))
    ap.add_argument("--model", default=B.BASE_GGUF)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1, help="Untimed warmup passes per engine before Gate 4 (0 disables)")
    ap.add_argument("--depths", default="1k,4k,16k", help="Comma-separated depths for Gate 4 (subset of 1k,4k,16k)")
    ap.add_argument("--max-new-parity", type=int, default=128)
    ap.add_argument("--max-new-perf", type=int, default=256)
    ap.add_argument("--vram-tol-mib", type=int, default=64)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument("--out-json", default=str(REPO / "runs" / "ab-cpp-vs-rust-phase4.2.json"))
    args = ap.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "cpp_bin": args.cpp_bin,
        "rust_bin": args.rust_bin,
        "model": args.model,
        "reps": args.reps,
        "warmup": args.warmup,
        "depths": [d.strip() for d in args.depths.split(",") if d.strip()],
        "identity": {},
        "parity": [],
        "startup_memory": {},
        "gpu_start": None,
        "gpu_end": None,
        "perf": {},
    }

    # 1. Engine Identity Gate
    print("=== Gate 1: Engine Identity ===", flush=True)
    cpp_ver = verify_version_banner(args.cpp_bin, "cpp")
    rust_ver = verify_version_banner(args.rust_bin, "rust")
    results["identity"] = {"cpp_version": cpp_ver, "rust_version": rust_ver, "pass": True}
    print(f"  PASS  cpp : {cpp_ver}", flush=True)
    print(f"  PASS  rust: {rust_ver}", flush=True)

    tk = B.Tokenizer.from_gguf(args.model)
    td = tempfile.mkdtemp(prefix="ab_cpp_rust_")

    prompts: dict[str, str] = {}
    for label, depth in [("1k", 1024), ("4k", 4096), ("16k", 16384)]:
        pf = os.path.join(td, f"p_{label}.txt")
        B.build_real_prompt(tk, depth, pf)
        prompts[label] = pf

    short_tokens = "151644,872,198,3838,374,220,17,489,17,30,151645,198,151644,77091,198"

    # 2. Exact Token Parity Gate
    if not args.skip_parity:
        print("\n=== Gate 2: Exact Token Parity (STRATA_FREEZE_EXPERTS=1) ===", flush=True)
        parity_cases = [
            (
                "cpu_short_no_draft",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "1024",
                    "--tokens", short_tokens, "--max-new", str(args.max_new_parity),
                    "--lookup", "0", "--window", "1", "--no-gpu-experts", "--no-draft",
                ],
                False,
            ),
            (
                "cpu_short_mtp",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "1024",
                    "--tokens", short_tokens, "--max-new", str(args.max_new_parity),
                    "--lookup", "0", "--window", "1", "--no-gpu-experts",
                ],
                False,
            ),
            (
                "gpu_1k_no_draft",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "2048",
                    "--tokens", f"@{prompts['1k']}", "--max-new", str(args.max_new_parity),
                    "--lookup", "0", "--window", "1", "--no-draft",
                ],
                True,
            ),
            (
                "gpu_1k_mtp",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "2048",
                    "--tokens", f"@{prompts['1k']}", "--max-new", str(args.max_new_parity),
                    "--lookup", "0", "--window", "1",
                ],
                True,
            ),
            (
                "gpu_4k_no_draft",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "6144",
                    "--tokens", f"@{prompts['4k']}", "--max-new", str(args.max_new_parity),
                    "--lookup", "0", "--window", "1", "--no-draft",
                ],
                True,
            ),
            (
                "gpu_4k_mtp",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "6144",
                    "--tokens", f"@{prompts['4k']}", "--max-new", str(args.max_new_parity),
                    "--lookup", "0", "--window", "1",
                ],
                True,
            ),
            (
                "cpu_short_mtp_w8",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "1024",
                    "--tokens", short_tokens, "--max-new", str(args.max_new_parity),
                    "--lookup", "0", "--no-gpu-experts",
                ],
                False,
            ),
            (
                "gpu_1k_mtp_w8",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "2048",
                    "--tokens", f"@{prompts['1k']}", "--max-new", str(args.max_new_parity),
                    "--lookup", "0",
                ],
                True,
            ),
            (
                "gpu_4k_mtp_w8",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", "6144",
                    "--tokens", f"@{prompts['4k']}", "--max-new", str(args.max_new_parity),
                    "--lookup", "0",
                ],
                True,
            ),
        ]

        for name, cmd_args, is_gpu in parity_cases:
            case_env = {"STRATA_FREEZE_EXPERTS": "1"}
            c_rec, c_out = run_engine(args.cpp_bin, "cpp", cmd_args, case_env)
            r_rec, r_out = run_engine(args.rust_bin, "rust", cmd_args, case_env)
            is_w8 = name.endswith("_w8")
            entry, err = validate_parity_case(
                name,
                c_rec,
                c_out,
                r_rec,
                r_out,
                args.max_new_parity,
                is_gpu,
                is_w8,
                case_env,
            )
            results["parity"].append(entry)
            status = "PASS" if err is None else "FAIL"
            guess_str = (
                f" guessed={r_rec['acc_ok']}/{r_rec['acc_tot']} vs {c_rec['acc_ok']}/{c_rec['acc_tot']}"
                if is_w8
                else ""
            )
            print(
                f"  {status}  {name:20s} tokens={entry['matched']}/{entry['n_tokens']} "
                f"cached={r_rec['cached_experts']}/{c_rec['cached_experts']} "
                f"total={r_rec['total_experts']}/{c_rec['total_experts']} "
                f"vram_free={r_rec['vram_free_mib']}/{c_rec['vram_free_mib']} MiB{guess_str}",
                flush=True,
            )
            if err is not None:
                raise AssertionError(err)

            if name == "gpu_4k_no_draft":
                if c_rec["vram_free_mib"] is None or r_rec["vram_free_mib"] is None:
                    raise AssertionError(
                        f"Missing vram_free_mib in Gate 3: cpp={c_rec['vram_free_mib']} rust={r_rec['vram_free_mib']}"
                    )
                vram_delta = r_rec["vram_free_mib"] - c_rec["vram_free_mib"]
                mem_ok = (
                    entry["startup_ok"]
                    and entry["totals_ok"]
                    and entry["residency_ok"]
                    and abs(vram_delta) <= args.vram_tol_mib
                )
                results["startup_memory"] = {
                    "env_overrides": dict(case_env),
                    "cpp_cached_experts": c_rec["cached_experts"],
                    "rust_cached_experts": r_rec["cached_experts"],
                    "cpp_total_experts": c_rec["total_experts"],
                    "rust_total_experts": r_rec["total_experts"],
                    "total_experts": c_rec["total_experts"],
                    "cpp_vram_free_mib": c_rec["vram_free_mib"],
                    "rust_vram_free_mib": r_rec["vram_free_mib"],
                    "vram_delta_mib": vram_delta,
                    "tol_mib": args.vram_tol_mib,
                    "pass": mem_ok,
                }
                print(
                    f"\n=== Gate 3: Startup Memory Parity (4k, q8_0 KV, max_context=6144) ===\n"
                    f"  {'PASS' if mem_ok else 'FAIL'}  cached_experts: rust={r_rec['cached_experts']} vs cpp={c_rec['cached_experts']} (of {c_rec['total_experts']})\n"
                    f"  {'PASS' if mem_ok else 'FAIL'}  vram_free_mib : rust={r_rec['vram_free_mib']} vs cpp={c_rec['vram_free_mib']} (delta={vram_delta:+d} MiB, tol=+/-{args.vram_tol_mib} MiB)",
                    flush=True,
                )
                if not mem_ok:
                    raise AssertionError(
                        f"Startup memory parity failed: {results['startup_memory']}"
                    )

    # 4. Interleaved Performance A/B
    if not args.skip_perf:
        print(f"\n=== Gate 4: Interleaved Performance A/B ({args.reps} reps, warmup={args.warmup}, --follow --lookup 0) ===", flush=True)
        full_plan = [
            ("1k", 2048),
            ("4k", 6144),
            ("16k", 18432),
        ]
        wanted_depths = set(results["depths"])
        plan = [(lbl, mc) for lbl, mc in full_plan if lbl in wanted_depths]
        if not plan:
            raise ValueError(f"No valid depths in --depths={args.depths!r} (expected subset of 1k,4k,16k)")

        if args.warmup > 0:
            w_label, w_mc = plan[0]
            w_pf = prompts[w_label]
            w_args = [
                "--model", args.model, "--kv", "q8_0", "--max-context", str(w_mc),
                "--tokens", f"@{w_pf}", "--max-new", str(args.max_new_perf),
                "--lookup", "0", "--no-draft",
            ]
            for wi in range(args.warmup):
                run_engine(args.cpp_bin, "cpp", w_args)
                run_engine(args.rust_bin, "rust", w_args)
                print(f"  [warmup {wi+1}/{args.warmup} on {w_label} no_draft] done", flush=True)

        results["gpu_start"] = query_gpu_telemetry()
        print(f"  GPU start: {fmt_gpu_telemetry(results['gpu_start'])}", flush=True)

        for label, mc in plan:
            pf = prompts[label]
            ff = os.path.join(td, f"follow_{label}.txt")
            # Generate deterministic follow trace from C++ --no-draft
            _, toks_str = run_engine(
                args.cpp_bin,
                "cpp",
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", str(mc),
                    "--tokens", f"@{pf}", "--max-new", str(args.max_new_perf),
                    "--lookup", "0", "--no-draft",
                ],
            )
            with open(ff, "w", encoding="utf-8") as f:
                f.write(toks_str.strip() + "\n")

            results["perf"][label] = {}
            for mode, extra in [("no_draft", ["--no-draft"]), ("mtp", [])]:
                base_args = [
                    "--model", args.model, "--kv", "q8_0", "--max-context", str(mc),
                    "--tokens", f"@{pf}", "--max-new", str(args.max_new_perf),
                    "--lookup", "0", "--follow", f"@{ff}",
                ] + extra

                cpp_rows, rust_rows = [], []
                for rep in range(args.reps):
                    if rep % 2 == 0:
                        c_rec, _ = run_engine(args.cpp_bin, "cpp", base_args)
                        r_rec, _ = run_engine(args.rust_bin, "rust", base_args)
                    else:
                        r_rec, _ = run_engine(args.rust_bin, "rust", base_args)
                        c_rec, _ = run_engine(args.cpp_bin, "cpp", base_args)
                    cpp_rows.append(c_rec)
                    rust_rows.append(r_rec)
                    print(
                        f"  [{label:3s} {mode:8s} rep {rep+1}/{args.reps}] "
                        f"Rust: dec={r_rec['dec_tps']:.2f} pp={r_rec['pp_tps']:.1f} ttft={r_rec['ttft_ms']:.0f}ms hit={r_rec['vram_pct']:.1f}% sw={r_rec['swaps']} | "
                        f"C++: dec={c_rec['dec_tps']:.2f} pp={c_rec['pp_tps']:.1f} ttft={c_rec['ttft_ms']:.0f}ms hit={c_rec['vram_pct']:.1f}% sw={c_rec['swaps']}",
                        flush=True,
                    )

                cs, rs = summarize(cpp_rows), summarize(rust_rows)
                dec_d = pct_delta(rs["dec_tps"]["median"], cs["dec_tps"]["median"])
                pp_d = pct_delta(rs["pp_tps"]["median"], cs["pp_tps"]["median"])
                results["perf"][label][mode] = {
                    "env_overrides": {},
                    "cpp": cs,
                    "rust": rs,
                    "dec_delta_pct": dec_d,
                    "pp_delta_pct": pp_d,
                }
                acc_str = ""
                if rs["acc_pct"] and cs["acc_pct"]:
                    acc_str = f" | acc {rs['acc_pct']['median']:.1f}% vs {cs['acc_pct']['median']:.1f}%"
                print(
                    f"  ==> {label:3s} {mode:8s} MEDIAN: "
                    f"dec Rust {rs['dec_tps']['median']:.2f} [{rs['dec_tps']['min']:.2f}-{rs['dec_tps']['max']:.2f}] "
                    f"vs C++ {cs['dec_tps']['median']:.2f} [{cs['dec_tps']['min']:.2f}-{cs['dec_tps']['max']:.2f}] ({dec_d:+.2f}%) | "
                    f"pp {rs['pp_tps']['median']:.1f} vs {cs['pp_tps']['median']:.1f} ({pp_d:+.2f}%) | "
                    f"ttft {rs['ttft_ms']['median']:.0f}ms vs {cs['ttft_ms']['median']:.0f}ms{acc_str}",
                    flush=True,
                )

        results["gpu_end"] = query_gpu_telemetry()
        print(f"  GPU end  : {fmt_gpu_telemetry(results['gpu_end'])}", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full A/B report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
