"""M6: Rusty MTP regression check (10 interleaved reps at 1k/4k/16k MTP).

Compares:
  - rusty_now: main repo rust/target/release/strata-poly.exe (afd6400)
  - rusty_411: wt-r411/build/bin/strata-poly.exe (d0d6d1b)
on the saved bench-5way-20261209 prompts and follow traces.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

MAIN_REPO = Path(r"C:\Users\Travis\bob-tree\projects\InsanelyBiasedRusty_Strata")
PROMPTS_DIR = MAIN_REPO / "runs" / "bench-5way-20261209" / "prompts"
RUSTY_NOW = MAIN_REPO / "rust" / "target" / "release" / "strata-poly.exe"
RUSTY_411 = MAIN_REPO / "wt-r411" / "build" / "bin" / "strata-poly.exe"

BASE_GGUF = (
    r"C:\Users\Travis\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF"
    r"\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-IQ4_NL\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"
)

RE_PROMPT = re.compile(r"prompt\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s")
RE_GEN = re.compile(r"generated\s+(\d+)\s+tokens\s+([\d.]+)\s+tok/s")
RE_VRAM = re.compile(r"experts from VRAM\s+([\d.]+)%")
RE_SWAP = re.compile(r"(\d+)\s+experts swapped")
RE_ACC = re.compile(r"(\d+)\s+of\s+(\d+)\s+guessed")
RE_RT = re.compile(r"router wait\s+([\d.]+)\s+ms/token")

CELLS = [("1k", 2048), ("4k", 6144), ("16k", 18432)]


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("STRATA_") or k == "LLAMA_LOOP_COUNT":
            env.pop(k)
    return env


def gpu_telemetry() -> str:
    q = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=clocks.gr,clocks.mem,temperature.gpu,power.draw,memory.used",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    return q.stdout.strip()


def run_once(bin_path: Path, args: list[str]) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(bin_path)] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=clean_env(),
    )
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{bin_path} failed ({p.returncode}):\n{p.stderr[-1000:]}")
    err = p.stderr
    mp, mg = RE_PROMPT.search(err), RE_GEN.search(err)
    mv, ms, ma, mr = RE_VRAM.search(err), RE_SWAP.search(err), RE_ACC.search(err), RE_RT.search(err)
    rec = {
        "prompt_tokens": int(mp.group(1)) if mp else None,
        "pp_tps": float(mp.group(2)) if mp else None,
        "gen_tokens": int(mg.group(1)) if mg else None,
        "dec_tps": float(mg.group(2)) if mg else None,
        "hit_pct": float(mv.group(1)) if mv else None,
        "swaps": int(ms.group(1)) if ms else None,
        "acc_ok": int(ma.group(1)) if ma else None,
        "acc_tot": int(ma.group(2)) if ma else None,
        "rt_ms_tok": float(mr.group(1)) if mr else None,
        "wall_s": round(wall, 3),
    }
    rec["ttft_ms"] = round(rec["prompt_tokens"] / rec["pp_tps"] * 1000.0, 2) if rec["pp_tps"] else None
    rec["acc_pct"] = round(100.0 * rec["acc_ok"] / rec["acc_tot"], 1) if rec["acc_tot"] else None
    return rec


KEYS = ["pp_tps", "ttft_ms", "dec_tps", "wall_s", "hit_pct", "swaps", "acc_pct", "rt_ms_tok"]


def summarize(rows: list[dict]) -> dict:
    out: dict = {"n": len(rows)}
    for k in KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = (
            {
                "median": round(statistics.median(vals), 2),
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
            }
            if vals
            else None
        )
    out["raw"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument(
        "--out",
        default=str(MAIN_REPO / "runs" / "phase4.4" / "m6-regression-raw.json"),
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for b in (RUSTY_NOW, RUSTY_411):
        if not b.exists():
            raise FileNotFoundError(f"Missing binary: {b}")

    if args.dry_run:
        print(f"DRY RUN OK: {RUSTY_NOW} vs {RUSTY_411}, reps={args.reps}, warmup={args.warmup}")
        return

    engines = [("rusty_411", RUSTY_411), ("rusty_now", RUSTY_NOW)]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "meta": {
            "rusty_411": str(RUSTY_411),
            "rusty_now": str(RUSTY_NOW),
            "model": BASE_GGUF,
            "reps": args.reps,
            "warmup": args.warmup,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "cells": {},
    }

    def save() -> None:
        out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    results["meta"]["gpu_start"] = gpu_telemetry()
    print(f"GPU start: {results['meta']['gpu_start']}", flush=True)

    for depth, mc in CELLS:
        pf = PROMPTS_DIR / f"p_{depth}.txt"
        ff = PROMPTS_DIR / f"follow_{depth}.txt"
        cli_args = [
            "--model",
            BASE_GGUF,
            "--kv",
            "q8_0",
            "--max-context",
            str(mc),
            "--tokens",
            f"@{pf}",
            "--max-new",
            "256",
            "--lookup",
            "0",
            "--follow",
            f"@{ff}",
        ]
        print(f"\n=== {depth} MTP (reps={args.reps}) ===", flush=True)
        for _ in range(args.warmup):
            for name, bin_p in engines:
                rec = run_once(bin_p, cli_args)
                print(f"[warmup {name}] dec={rec['dec_tps']} pp={rec['pp_tps']}", flush=True)

        rows = {name: [] for name, _ in engines}
        for rep in range(args.reps):
            order = engines if rep % 2 == 0 else list(reversed(engines))
            parts = []
            for name, bin_p in order:
                rec = run_once(bin_p, cli_args)
                rows[name].append(rec)
                parts.append(f"{name} dec={rec['dec_tps']:.2f} pp={rec['pp_tps']:.1f} hit={rec['hit_pct']}%")
            print(f"[{depth} rep {rep + 1}/{args.reps}] " + " | ".join(parts), flush=True)
            save()

        s411 = summarize(rows["rusty_411"])
        snow = summarize(rows["rusty_now"])
        d411, dnow = s411["dec_tps"], snow["dec_tps"]
        separated = dnow["max"] < d411["min"] or dnow["min"] > d411["max"]
        pct = (dnow["median"] / d411["median"] - 1.0) * 100.0
        results["cells"][depth] = {
            "rusty_411": s411,
            "rusty_now": snow,
            "dec_delta_pct": round(pct, 2),
            "dec_ranges_separated": separated,
        }
        print(
            f"==> {depth} MTP: rusty_411={d411['median']} [{d411['min']}..{d411['max']}] vs "
            f"rusty_now={dnow['median']} [{dnow['min']}..{dnow['max']}] ({pct:+.2f}%, separated={separated})",
            flush=True,
        )
        save()

    results["meta"]["gpu_end"] = gpu_telemetry()
    results["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\nGPU end: {results['meta']['gpu_end']}", flush=True)
    save()
    print(f"DONE: {out_path}", flush=True)


if __name__ == "__main__":
    main()
