"""M5: Upstream PolyStrata (3649b66) flag ablation benchmark.

Cells: 4k MTP, 16k MTP, 16k no_draft (using saved prompts and follow traces from
runs/bench-5way-20261209/prompts/).
Arms: all defaults, then each flag switched off by itself via exact =0 env vars
verified against PolyStrata commit 94c421f.
Interleaved reps (default 3) with warm-up, recording GPU clock, temperature, and power.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

MAIN_REPO = Path(r"C:\Users\Travis\bob-tree\projects\InsanelyBiasedRusty_Strata")
PROMPTS_DIR = MAIN_REPO / "runs" / "bench-5way-20261209" / "prompts"
POLY_NEW = Path(r"C:\Users\Travis\bob-tree\projects\PolyStrata\wt-latest\engine\build\strata-poly.exe")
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

ARMS: list[tuple[str, dict[str, str]]] = [
    ("defaults", {}),
    ("no_qwen4_bell", {"STRATA_QWEN4_BELL": "0"}),
    ("no_bell_multi", {"STRATA_POLY_BELL_MULTI": "0"}),
    ("no_gr_fused", {"STRATA_POLY_GR_FUSED": "0"}),
    ("no_moe_fused", {"STRATA_POLY_MOE_FUSED": "0"}),
    ("no_fdec_xor", {"STRATA_POLY_FDEC_XOR": "0"}),
    ("no_qsa_v3", {"STRATA_QSA_V3": "0"}),
    ("no_qsa_select_v2", {"STRATA_QSA_SELECT_V2": "0"}),
    ("no_gdn_prompt", {"STRATA_POLY_GDN_PROMPT": "0"}),
    ("no_dense_tc", {"STRATA_POLY_DENSE_TC": "0"}),
    ("no_async_return", {"STRATA_POLY_ASYNC_RETURN": "0"}),
]

CELLS: list[tuple[str, str, int, list[str]]] = [
    ("4k", "mtp", 6144, []),
    ("16k", "mtp", 18432, []),
    ("16k", "no_draft", 18432, ["--no-draft"]),
]


def clean_env(overrides: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("STRATA_") or k == "LLAMA_LOOP_COUNT":
            env.pop(k)
    env.update(overrides)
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


def run_once(bin_path: Path, args: list[str], overrides: dict[str, str]) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(bin_path)] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=clean_env(overrides),
    )
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{bin_path} failed ({p.returncode}) overrides={overrides}:\n{p.stderr[-1000:]}")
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
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument(
        "--out",
        default=str(MAIN_REPO / "runs" / "phase4.4" / "m5-ablation-raw.json"),
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not POLY_NEW.exists():
        raise FileNotFoundError(f"Missing binary: {POLY_NEW}")

    for depth, _, _, _ in CELLS:
        for prefix in ("p", "follow"):
            f = PROMPTS_DIR / f"{prefix}_{depth}.txt"
            if not f.exists():
                raise FileNotFoundError(f"Missing prompt/follow file: {f}")

    if args.dry_run:
        print(f"DRY RUN OK: bin={POLY_NEW}, {len(ARMS)} arms x {len(CELLS)} cells x {args.reps} reps (+{args.warmup} warmup/cell)")
        for name, env in ARMS:
            print(f"  arm {name:18s}: env={env}")
        for depth, mode, mc, extra in CELLS:
            print(f"  cell {depth}_{mode}: max_context={mc}, extra={extra}")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "meta": {
            "binary": str(POLY_NEW),
            "model": BASE_GGUF,
            "reps": args.reps,
            "warmup": args.warmup,
            "arms": {k: v for k, v in ARMS},
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "cells": {},
    }

    def save() -> None:
        out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    results["meta"]["gpu_start"] = gpu_telemetry()
    print(f"GPU start: {results['meta']['gpu_start']}", flush=True)

    for depth, mode, mc, extra in CELLS:
        cell_key = f"{depth}_{mode}"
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
        ] + extra

        print(f"\n=== Cell {cell_key} ===", flush=True)
        for w in range(args.warmup):
            rec = run_once(POLY_NEW, cli_args, {})
            print(f"[warmup {w + 1}/{args.warmup} defaults] dec={rec['dec_tps']} pp={rec['pp_tps']} hit={rec['hit_pct']}%", flush=True)

        rows: dict[str, list[dict]] = {name: [] for name, _ in ARMS}
        for rep in range(args.reps):
            order = ARMS if rep % 2 == 0 else list(reversed(ARMS))
            for name, env in order:
                rec = run_once(POLY_NEW, cli_args, env)
                rows[name].append(rec)
                print(
                    f"[{cell_key} rep {rep + 1}/{args.reps} {name:18s}] "
                    f"dec={rec['dec_tps']:6.2f} pp={rec['pp_tps']:6.1f} hit={rec['hit_pct']}% swp={rec['swaps']}",
                    flush=True,
                )
            save()

        cell_summary = {name: summarize(rows[name]) for name, _ in ARMS}
        results["cells"][cell_key] = cell_summary
        base_dec = cell_summary["defaults"]["dec_tps"]["median"]
        base_pp = cell_summary["defaults"]["pp_tps"]["median"]
        print(f"\n--- {cell_key} Summary (defaults dec={base_dec}, pp={base_pp}) ---", flush=True)
        for name, _ in ARMS:
            d_med = cell_summary[name]["dec_tps"]["median"]
            p_med = cell_summary[name]["pp_tps"]["median"]
            d_pct = (d_med / base_dec - 1.0) * 100.0 if base_dec else 0.0
            p_pct = (p_med / base_pp - 1.0) * 100.0 if base_pp else 0.0
            print(f"  {name:18s}: dec={d_med:6.2f} ({d_pct:+5.1f}%) | pp={p_med:6.1f} ({p_pct:+5.1f}%)", flush=True)
        save()

    results["meta"]["gpu_end"] = gpu_telemetry()
    results["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\nGPU end: {results['meta']['gpu_end']}", flush=True)
    save()
    print(f"DONE: {out_path}", flush=True)


if __name__ == "__main__":
    main()
