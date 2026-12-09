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


def run_engine(
    bin_path: str,
    expected_engine: str,
    args: list[str],
    env_extra: dict[str, str] | None = None,
) -> tuple[dict, str]:
    env = dict(os.environ)
    for k in (
        "STRATA_FREEZE_EXPERTS",
        "STRATA_POLY_CARD_PICKS",
        "STRATA_POLY_STAGED_TILES",
        "STRATA_POLY_HALVES",
    ):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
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

        for name, cmd_args, check_residency in parity_cases:
            c_rec, c_out = run_engine(args.cpp_bin, "cpp", cmd_args, {"STRATA_FREEZE_EXPERTS": "1"})
            r_rec, r_out = run_engine(args.rust_bin, "rust", cmd_args, {"STRATA_FREEZE_EXPERTS": "1"})
            c_toks = [t for t in c_out.split(",") if t]
            r_toks = [t for t in r_out.split(",") if t]
            matched = sum(1 for a, b in zip(c_toks, r_toks) if a == b)
            exact = c_toks == r_toks and len(c_toks) == args.max_new_parity
            residency_ok = (
                not check_residency or c_rec["cached_experts"] == r_rec["cached_experts"]
            )
            is_w8 = name.endswith("_w8")
            drafted_ok = (not is_w8) or ((c_rec["acc_tot"] or 0) > 0 and (r_rec["acc_tot"] or 0) > 0)
            entry = {
                "name": name,
                "n_tokens": len(c_toks),
                "matched": matched,
                "exact": exact,
                "cpp_cached_experts": c_rec["cached_experts"],
                "rust_cached_experts": r_rec["cached_experts"],
                "cpp_vram_free_mib": c_rec["vram_free_mib"],
                "rust_vram_free_mib": r_rec["vram_free_mib"],
                "cpp_acc_ok": c_rec["acc_ok"],
                "cpp_acc_tot": c_rec["acc_tot"],
                "rust_acc_ok": r_rec["acc_ok"],
                "rust_acc_tot": r_rec["acc_tot"],
                "residency_ok": residency_ok,
                "drafted_ok": drafted_ok,
            }
            results["parity"].append(entry)
            status = "PASS" if (exact and residency_ok and drafted_ok) else "FAIL"
            guess_str = (
                f" guessed={r_rec['acc_ok']}/{r_rec['acc_tot']} vs {c_rec['acc_ok']}/{c_rec['acc_tot']}"
                if is_w8
                else ""
            )
            print(
                f"  {status}  {name:20s} tokens={matched}/{len(c_toks)} "
                f"cached={r_rec['cached_experts']}/{c_rec['cached_experts']} "
                f"vram_free={r_rec['vram_free_mib']}/{c_rec['vram_free_mib']} MiB{guess_str}",
                flush=True,
            )
            if not drafted_ok:
                raise AssertionError(
                    f"Expected speculative drafts in {name}, got rust={r_rec['acc_tot']} cpp={c_rec['acc_tot']}"
                )
            if not exact:
                first_diff = next(
                    (i for i, (a, b) in enumerate(zip(c_toks, r_toks)) if a != b),
                    min(len(c_toks), len(r_toks)),
                )
                raise AssertionError(
                    f"Token parity mismatch in {name} at idx {first_diff}: "
                    f"cpp={c_toks[first_diff:first_diff+5]} vs rust={r_toks[first_diff:first_diff+5]}"
                )
            if not residency_ok:
                raise AssertionError(
                    f"Residency mismatch in {name}: cpp={c_rec['cached_experts']} vs rust={r_rec['cached_experts']}"
                )

            if name == "gpu_4k_no_draft":
                vram_delta = (r_rec["vram_free_mib"] or 0) - (c_rec["vram_free_mib"] or 0)
                mem_ok = (
                    c_rec["cached_experts"] == r_rec["cached_experts"]
                    and abs(vram_delta) <= args.vram_tol_mib
                )
                results["startup_memory"] = {
                    "cpp_cached_experts": c_rec["cached_experts"],
                    "rust_cached_experts": r_rec["cached_experts"],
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
