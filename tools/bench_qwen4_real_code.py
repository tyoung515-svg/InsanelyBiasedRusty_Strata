"""Clean, non-repeating real-code Qwen4 benchmark (--lookup 0, 256 tok, greedy, q8_0 KV).

Compares Old UnbiasedStrata, Upstream PolyStrata, and InsanelyBiasedRusty_Strata on base Qwen4-35B-A3B
(no-draft and native-head MTP) across 1k, 4k, and optional 16k real Python code prompts with:
  - `--reps N` (default 3, reports median + min..max range)
  - `--follow` fixed-continuation mode (generates one reference continuation and forces identical tokens
    across engines so acceptance & decode speed are never confounded by divergent greedy continuations)
  - per-decoded-token router wait alongside raw printed router wait.
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from strata_tokenizer import Tokenizer

OLD_BIN = r"C:\Users\Travis\bob-tree\projects\UnbiasedStrata\build\bin\strata-poly.exe"
POLY_BIN = r"C:\Users\Travis\bob-tree\projects\PolyStrata\engine\build\strata-poly.exe"
RUSTY_BIN = str(ROOT / "build" / "bin" / "strata-poly.exe")

BASE_GGUF = (
    r"C:\Users\Travis\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF"
    r"\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-IQ4_NL\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"
)
MTP_GGUF = r"C:\dev\models\qwen4-35b-a3b\mtp-Qwen4-35B-A3B-Q8_0.gguf"
SRC_FILES = [
    r"C:\Users\Travis\bob-tree\projects\InsanelyBiased-Strata-Trainer\qwen4_model.py",
    r"C:\Users\Travis\bob-tree\projects\InsanelyBiased-Strata-Trainer\kernels\qwen4.py",
    r"C:\Users\Travis\bob-tree\projects\InsanelyBiased-Strata-Trainer\train.py",
    r"C:\Users\Travis\bob-tree\projects\InsanelyBiasedRusty_Strata\src\poly\qwen4exp.cpp",
]


def build_real_prompt(tk: Tokenizer, target_len: int, out_path: str) -> None:
    chunks = []
    for p in SRC_FILES:
        if os.path.exists(p):
            chunks.append(f"# --- {Path(p).name} ---\n" + Path(p).read_text(encoding="utf-8", errors="ignore"))
    src = "\n\n".join(chunks)
    header = "<|im_start|>user\nReview the following source code, identify performance bottlenecks, and write an optimized implementation:\n\n```python\n"
    footer = "\n```\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
    h_ids = tk.encode(header, parse_special=True)
    f_ids = tk.encode(footer, parse_special=True)
    body_ids = tk.encode(src, parse_special=False)
    need = target_len - len(h_ids) - len(f_ids)
    assert len(body_ids) >= need, f"Not enough real source tokens ({len(body_ids)} < {need})"
    ids = h_ids + body_ids[:need] + f_ids
    Path(out_path).write_text(",".join(map(str, ids)), encoding="utf-8")


def run_once(bin_path: str, args: list[str], prompt_len: int) -> dict:
    t0 = time.perf_counter()
    p = subprocess.run([bin_path] + args, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}\n{p.stderr[-1200:]}")
    toks = [int(x) for x in p.stdout.strip().split(",") if x.strip()]
    s = p.stderr
    m_pp = re.search(r"prompt\s+\d+\s+tokens\s+([\d.]+)\s+tok/s", s)
    m_dec = re.search(r"generated\s+\d+\s+tokens\s+([\d.]+)\s+tok/s", s)
    m_vram = re.search(r"experts from VRAM\s+([\d.]+)%", s)
    m_swp = re.search(r"(\d+)\s+experts swapped into VRAM", s)
    m_rt = re.search(r"router wait\s+([\d.]+)\s+ms/token", s)
    m_acc = re.search(r"(\d+)\s+of\s+(\d+)\s+guessed tokens right", s)
    rt_raw = float(m_rt.group(1)) if m_rt else 0.0
    n_gen = max(1, len(toks))
    rt_per_dec = rt_raw * (prompt_len + n_gen) / n_gen
    return {
        "pp": float(m_pp.group(1)) if m_pp else 0.0,
        "dec": float(m_dec.group(1)) if m_dec else 0.0,
        "wall": wall,
        "vram": float(m_vram.group(1)) if m_vram else 0.0,
        "swaps": int(m_swp.group(1)) if m_swp else 0,
        "rt_dec": rt_per_dec,
        "right": int(m_acc.group(1)) if m_acc else 0,
        "guessed": int(m_acc.group(2)) if m_acc else 0,
        "toks": toks,
    }


def run_series(bin_path: str, label: str, args: list[str], prompt_len: int, reps: int) -> dict:
    runs = [run_once(bin_path, args, prompt_len) for _ in range(reps)]
    med_pp = statistics.median(r["pp"] for r in runs)
    med_dec = statistics.median(r["dec"] for r in runs)
    min_dec = min(r["dec"] for r in runs)
    max_dec = max(r["dec"] for r in runs)
    med_wall = statistics.median(r["wall"] for r in runs)
    med_vram = statistics.median(r["vram"] for r in runs)
    med_swp = int(statistics.median(r["swaps"] for r in runs))
    med_rt = statistics.median(r["rt_dec"] for r in runs)
    acc = f"{runs[0]['right']}/{runs[0]['guessed']}" if runs[0]["guessed"] > 0 else "0/0"
    print(
        f"[{label:30s}] pp={med_pp:6.1f}  dec={med_dec:6.1f} ({min_dec:5.1f}..{max_dec:5.1f}) t/s  "
        f"wall={med_wall:5.2f}s  VRAM={med_vram:4.1f}%  swp={med_swp:4d}  rt/dec={med_rt:4.1f}ms  acc={acc}"
    )
    return {"label": label, "pp": med_pp, "dec": med_dec, "toks": runs[0]["toks"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="1024,4096", help="Comma list of prompt lengths (e.g. 1024,4096,16384)")
    ap.add_argument("--reps", type=int, default=3, help="Repetitions per config (reports median + range)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--follow", action="store_true", help="Force identical continuation across engines via --follow")
    ap.add_argument("--mtp-sidecar", action="store_true", help="Pass --draft-model sidecar (default uses embedded blk.40)")
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    tk = Tokenizer.from_gguf(BASE_GGUF)
    with tempfile.TemporaryDirectory() as td:
        for d in depths:
            pfile = os.path.join(td, f"code_{d}.txt")
            build_real_prompt(tk, d, pfile)
            ctx = d + max(1024, args.max_new * 2)
            base = ["--model", BASE_GGUF, "--kv", "q8_0", "--max-context", str(ctx),
                    "--tokens", f"@{pfile}", "--max-new", str(args.max_new), "--lookup", "0"]
            mtp = ["--draft-model", MTP_GGUF] if args.mtp_sidecar else []

            print(f"\n=== {d} tok Real Code (--lookup 0, {args.max_new} tok, reps={args.reps}, follow={args.follow}) ===")
            ref_follow: list[str] = []
            if args.follow:
                ref = run_once(RUSTY_BIN, base + ["--no-draft"], d)
                ffile = os.path.join(td, f"follow_{d}.txt")
                Path(ffile).write_text(",".join(map(str, ref["toks"])), encoding="utf-8")
                ref_follow = ["--follow", f"@{ffile}"]

            run_series(OLD_BIN,   f"OLD   {d} no-draft", base + ref_follow + ["--no-draft"], d, args.reps)
            run_series(POLY_BIN,  f"POLY  {d} no-draft", base + ref_follow + ["--no-draft"], d, args.reps)
            run_series(RUSTY_BIN, f"RUSTY {d} no-draft", base + ref_follow + ["--no-draft"], d, args.reps)
            run_series(OLD_BIN,   f"OLD   {d} MTP",      base + ref_follow + mtp, d, args.reps)
            run_series(POLY_BIN,  f"POLY  {d} MTP",      base + ref_follow + mtp, d, args.reps)
            run_series(RUSTY_BIN, f"RUSTY {d} MTP",      base + ref_follow + mtp, d, args.reps)


if __name__ == "__main__":
    main()
