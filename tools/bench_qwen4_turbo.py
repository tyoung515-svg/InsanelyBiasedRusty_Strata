#!/usr/bin/env python3
"""3-way head-to-head benchmark on RTX 4070 Ti SUPER:
   1) Old UnbiasedStrata (3604824)
   2) Upstream PolyStrata (latest main)
   3) InsanelyBiasedRusty_Strata (Qwen4 Turbo + --draft-head-q4 + curated draft_vocab.bin)
"""
import os
import re
import subprocess
import sys
import tempfile
import time

OLD_EXE = r"C:\Users\Travis\bob-tree\projects\UnbiasedStrata\build\bin\strata-poly.exe"
POLY_EXE = r"C:\Users\Travis\bob-tree\projects\PolyStrata\engine\build\strata-poly.exe"
RUSTY_EXE = r"C:\Users\Travis\bob-tree\projects\InsanelyBiasedRusty_Strata\build\bin\strata-poly.exe"
DRAFT_VOCAB = r"C:\Users\Travis\bob-tree\projects\PolyStrata\terminal\data\draft_vocab.bin"

BASE_QWEN4 = (
    r"C:\Users\Travis\.cache\huggingface\hub\models--unsloth--Qwen4-35B-A3B-GGUF"
    r"\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-IQ4_NL"
    r"\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"
)
LOOP_QWEN4 = r"C:\dev\models\qwen4-35b-a3b\En-Sane-heal-Small.gguf"
MTP_DRAFT = r"C:\dev\models\qwen4-35b-a3b\mtp-Qwen4-35B-A3B-Q8_0.gguf"


def make_prompt_tokens(n_tokens: int) -> str:
    pattern = [
        755, 198, 2610, 525, 264, 10950, 17847, 13, 198,
        1755, 2865, 320, 412, 11, 293, 982, 198, 262, 220,
        421, 293, 1766, 220, 15, 510, 198, 262, 262, 470,
        220, 15, 198, 262, 470, 293, 2865, 320, 412, 11, 293, 396, 220, 16, 8,
        198, 1755, 2117, 320, 1126, 982, 198, 262, 470, 522, 412, 369, 412, 304, 1126, 421, 412, 1084, 220, 17, 949, 198,
    ]
    ids = []
    while len(ids) < n_tokens:
        ids.extend(pattern)
    return ",".join(str(x) for x in ids[:n_tokens])


def prefix_match(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def run_case(exe: str, label: str, model: str, tokens_file: str, max_new: int, extra_args: list[str], ctx: int, env_extra: dict | None = None):
    cmd = [
        exe,
        "--model", model,
        "--max-context", str(ctx),
        "--kv", "q8_0",
        "--tokens", f"@{tokens_file}",
        "--max-new", str(max_new),
        "--temperature", "0",
    ] + extra_args
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        print(f"FAIL [{label}] rc={p.returncode}\nSTDERR:\n{p.stderr[-2000:]}")
        sys.exit(1)
    out_ids = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line and all(ch.isdigit() or ch in ", " for ch in line):
            out_ids = [int(x) for x in line.split(",") if x.strip()]
    all_rates = re.findall(r"(\d+(?:\.\d+)?)\s*tok/s", p.stderr)
    pp_s = float(all_rates[0]) if len(all_rates) >= 2 else 0.0
    dec_s = float(all_rates[-1]) if all_rates else 0.0
    print(f"[{label:40s}] pp={pp_s:6.1f}  dec={dec_s:6.1f} tok/s  wall={wall:5.2f}s  n={len(out_ids)}")
    for line in p.stderr.splitlines():
        if any(k in line.lower() for k in ("generated", "planar q4_0", "draft head")):
            print("    ", line.strip())
    return out_ids, pp_s, dec_s


def main():
    with tempfile.TemporaryDirectory() as td:
        p1k = os.path.join(td, "p1k.txt")
        p4k = os.path.join(td, "p4k.txt")
        with open(p1k, "w") as f:
            f.write(make_prompt_tokens(1024))
        with open(p4k, "w") as f:
            f.write(make_prompt_tokens(4096))

        print("=== 0. Strict Frozen Greedy Parity (64 tok, --no-gpu-experts --no-draft --window 1) ===")
        fenv = {"STRATA_FREEZE_EXPERTS": "1"}
        fargs = ["--no-draft", "--window", "1", "--expert-swaps", "0", "--no-gpu-experts"]
        o_p, _, _ = run_case(OLD_EXE,   "OLD   frozen parity", BASE_QWEN4, p1k, 64, fargs, 2048, fenv)
        p_p, _, _ = run_case(POLY_EXE,  "POLY  frozen parity", BASE_QWEN4, p1k, 64, fargs, 2048, fenv)
        r_p, _, _ = run_case(RUSTY_EXE, "RUSTY frozen parity", BASE_QWEN4, p1k, 64, fargs, 2048, fenv)
        print(f"  -> OLD vs RUSTY: {prefix_match(o_p, r_p)}/{len(o_p)} exact | POLY vs RUSTY: {prefix_match(p_p, r_p)}/{len(p_p)} exact\n")
        assert o_p == r_p, f"OLD vs RUSTY frozen mismatch at {prefix_match(o_p, r_p)}"

        summary = []

        print("=== 1. Base Qwen4-35B-A3B-UD-IQ4_NL — 1k prompt, 256 tok, no-draft ===")
        _, o_pp, o_nd = run_case(OLD_EXE,   "OLD   1k no-draft", BASE_QWEN4, p1k, 256, ["--no-draft", "--window", "1"], 2048)
        _, p_pp, p_nd = run_case(POLY_EXE,  "POLY  1k no-draft", BASE_QWEN4, p1k, 256, ["--no-draft", "--window", "1"], 2048)
        _, r_pp, r_nd = run_case(RUSTY_EXE, "RUSTY 1k no-draft", BASE_QWEN4, p1k, 256, ["--no-draft", "--window", "1"], 2048)
        summary.append(("Base 1k no-draft", o_nd, p_nd, r_nd))
        print()

        print("=== 2. Base Qwen4-35B-A3B-UD-IQ4_NL — 1k prompt, 256 tok, MTP ===")
        _, _, o_m = run_case(OLD_EXE,   "OLD   1k MTP", BASE_QWEN4, p1k, 256, ["--draft-model", MTP_DRAFT], 2048)
        _, _, p_m = run_case(POLY_EXE,  "POLY  1k MTP", BASE_QWEN4, p1k, 256, ["--draft-model", MTP_DRAFT], 2048)
        _, _, r_m = run_case(RUSTY_EXE, "RUSTY 1k MTP", BASE_QWEN4, p1k, 256, ["--draft-model", MTP_DRAFT], 2048)
        summary.append(("Base 1k MTP", o_m, p_m, r_m))
        print()

        print("=== 3. Base Qwen4-35B-A3B-UD-IQ4_NL — 1k prompt, 256 tok, MTP + --draft-head-q4 ===")
        _, _, p_mq = run_case(POLY_EXE,  "POLY  1k MTP --draft-head-q4", BASE_QWEN4, p1k, 256, ["--draft-model", MTP_DRAFT, "--draft-head-q4"], 2048)
        _, _, r_mq = run_case(RUSTY_EXE, "RUSTY 1k MTP --draft-head-q4", BASE_QWEN4, p1k, 256, ["--draft-model", MTP_DRAFT, "--draft-head-q4"], 2048)
        summary.append(("Base 1k MTP + Q4_0 head", o_m, p_mq, r_mq))
        print()

        print("=== 4. Base Qwen4-35B-A3B-UD-IQ4_NL — 1k prompt, 256 tok, MTP + Q4_0 + curated draft_vocab.bin ===")
        _, _, p_mv = run_case(POLY_EXE,  "POLY  1k MTP Q4_0+vocab", BASE_QWEN4, p1k, 256, ["--draft-model", MTP_DRAFT, "--draft-head-q4", "--draft-vocab-file", DRAFT_VOCAB], 2048)
        _, _, r_mv = run_case(RUSTY_EXE, "RUSTY 1k MTP Q4_0+vocab", BASE_QWEN4, p1k, 256, ["--draft-model", MTP_DRAFT, "--draft-head-q4", "--draft-vocab-file", DRAFT_VOCAB], 2048)
        summary.append(("Base 1k MTP + Q4_0 + vocab", o_m, p_mv, r_mv))
        print()

        print("=== 5. Base Qwen4-35B-A3B-UD-IQ4_NL — 4k prompt, 256 tok, MTP (+ Q4_0) ===")
        _, _, o_4k = run_case(OLD_EXE,   "OLD   4k MTP", BASE_QWEN4, p4k, 256, ["--draft-model", MTP_DRAFT], 6144)
        _, _, p_4k = run_case(POLY_EXE,  "POLY  4k MTP", BASE_QWEN4, p4k, 256, ["--draft-model", MTP_DRAFT], 6144)
        _, _, r_4k = run_case(RUSTY_EXE, "RUSTY 4k MTP", BASE_QWEN4, p4k, 256, ["--draft-model", MTP_DRAFT], 6144)
        _, _, p_4q = run_case(POLY_EXE,  "POLY  4k MTP --draft-head-q4", BASE_QWEN4, p4k, 256, ["--draft-model", MTP_DRAFT, "--draft-head-q4"], 6144)
        _, _, r_4q = run_case(RUSTY_EXE, "RUSTY 4k MTP --draft-head-q4", BASE_QWEN4, p4k, 256, ["--draft-model", MTP_DRAFT, "--draft-head-q4"], 6144)
        summary.append(("Base 4k MTP", o_4k, p_4k, r_4k))
        summary.append(("Base 4k MTP + Q4_0 head", o_4k, p_4q, r_4q))
        print()

        print("=== 6. Looped Qwen4 (En-Sane-heal-Small.gguf, 1k prompt, 128 tok, MTP) ===")
        ol, _, o_lm = run_case(OLD_EXE,   "OLD   LOOP MTP", LOOP_QWEN4, p1k, 128, ["--draft-model", MTP_DRAFT], 2048)
        rl, _, r_lm = run_case(RUSTY_EXE, "RUSTY LOOP MTP", LOOP_QWEN4, p1k, 128, ["--draft-model", MTP_DRAFT], 2048)
        rlq, _, r_lq = run_case(RUSTY_EXE, "RUSTY LOOP MTP --draft-head-q4", LOOP_QWEN4, p1k, 128, ["--draft-model", MTP_DRAFT, "--draft-head-q4"], 2048)
        print(f"  -> LOOP prefix match: OLD vs RUSTY {prefix_match(ol, rl)}/{len(ol)}, Q4_0 {prefix_match(rl, rlq)}/{len(rl)}")
        summary.append(("Looped 1k MTP", o_lm, 0.0, r_lm))
        summary.append(("Looped 1k MTP + Q4_0 head", o_lm, 0.0, r_lq))

        print("\n================ 3-WAY SUMMARY (RTX 4070 Ti SUPER, Windows, q8_0 KV) ================")
        print(f"{'Benchmark':30s} | {'Old Unbiased':>12s} | {'PolyStrata':>12s} | {'Rusty Turbo':>12s} | {'vs Old':>7s} | {'vs Poly':>7s}")
        print("-" * 96)
        for name, o, p, r in summary:
            p_str = f"{p:8.1f} t/s" if p > 0 else "        N/A "
            vo = f"{r/o:6.3f}x" if o > 0 else "    N/A"
            vp = f"{r/p:6.3f}x" if p > 0 else "    N/A"
            print(f"{name:30s} | {o:8.1f} t/s | {p_str:>12s} | {r:8.1f} t/s | {vo:>7s} | {vp:>7s}")
        print("=====================================================================================")


if __name__ == "__main__":
    main()
