#!/usr/bin/env python3
"""Phase 4.4 Real C++ vs. Rust Engine Interleaved A/B Verification Harness.

Compares C++ `strata-poly.exe` (`engine=cpp`) — or a baseline Rust binary via
`--baseline-rust-bin` (E1 mode) — directly against Rust `strata-poly.exe`
(`engine=rust`) on Base Qwen4-35B-A3B (UD-IQ4_NL, q8_0 KV) using **Gate 2 and Gate 5**:

1. Engine Identity Gate: asserts `--version` and stderr report expected engine identities.
2. Exact Token Parity Gate (`STRATA_FREEZE_EXPERTS=1`, 128 greedy tokens, `--kv q8_0 --lookup 0`):
   - CPU offload (`--no-gpu-experts --no-draft`, `--no-gpu-experts` MTP w1, `--no-gpu-experts` MTP w8)
   - Matched-residency GPU (1k & 4k, `--no-draft` & MTP w1/w8) with identical `cached_experts`
3. Startup Memory Parity Gate: compares `cached_experts`, `total_experts`, and `vram_free_mib`
   (`cached_experts` exact match, `|vram_free_mib delta| <= 64` MiB).
4. Interleaved Performance A/B (`--reps 5 --follow --lookup 0 --kv q8_0 --max-new 256`,
   depths 1k / 4k / 16k, `no_draft` & `mtp`): reports interleaved medians/ranges for
   PP tok/s, TTFT (ms), decode tok/s, VRAM hit %, swaps, and MTP acceptance, and saves tokens.
5. Noise-Aware Live Greedy-Match Gate (`--gate5`, on by default; live without `--follow`,
   `--reps 5`, `1k/4k/16k x no_draft/mtp`, 256 tokens): compares within-baseline (10 pairs),
   within-Rust (10 pairs), and cross (25 pairs) common prefix lengths plus MTP acceptance.
   The 1k cells run with `--cpu-share 0` (GATE5_PINNED_ARGS) so the prompt's CPU/GPU split is not timing-driven.
"""

from __future__ import annotations

import argparse
import json
import math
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
RE_TOP_ENTRY = re.compile(r"(\d+):([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")

MARGIN_BUCKETS: list[tuple[str, float, float]] = [
    ("[0, 0.001)", 0.0, 0.001),
    ("[0.001, 0.01)", 0.001, 0.01),
    ("[0.01, 0.05)", 0.01, 0.05),
    ("[0.05, 0.1)", 0.05, 0.1),
    ("[0.1, 0.5)", 0.1, 0.5),
    ("[0.5, inf)", 0.5, float("inf")),
]

DEFAULT_VRAM_CAP_MIB = 15360
DEFAULT_GATE5_NEAR_TIE_NAT = 0.05


def parse_env_kv_args(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --env entry {item!r} (expected KEY=VAL)")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty key in --env entry {item!r}")
        out[k] = v
    return out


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
    expected_base_engine: str = "cpp",
) -> tuple[dict, str | None]:
    """Validate one Gate 2 parity case strictly. Returns (entry, error_message_or_None)."""
    c_toks = parse_token_ids(c_out)
    r_toks = parse_token_ids(r_out)
    matched = sum(1 for a, b in zip(c_toks, r_toks) if a == b)
    exact = c_toks == r_toks and len(c_toks) == max_new

    startup_ok = (
        c_rec.get("startup_engine") == expected_base_engine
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


# Gate 5 rule (Travis, 2026-12-10): the 1k cells run with the CPU expert share pinned.  Below stage_ahead
# (1k prompts), read() sets its CPU/GPU split from live wall-clock timings, so unpinned 1k runs flip near-ties at
# token 2 inside one engine and the cell measures timing, not the port.  Pinned, 1k no_draft is 25/25 exact
# (runs/phase4.4/closeout/diag/GATE5-DIAG.md section 5).  Gate 4 speed cells keep the default share.
GATE5_PINNED_ARGS: dict[str, list[str]] = {"1k": ["--cpu-share", "0"]}

# Extra command-line arguments appended to every engine invocation (set from --engine-arg).  Information
# probes only (for example `--cpu-share 0`); never part of the gate's own definition.
ENGINE_EXTRA_ARGS: list[str] = []


def run_engine_with_stderr(
    bin_path: str,
    expected_engine: str,
    args: list[str],
    env_extra: dict[str, str] | None = None,
) -> tuple[dict, str, str]:
    env, overrides = build_child_env(env_extra)
    t0 = time.perf_counter()
    proc = subprocess.run([bin_path] + args + ENGINE_EXTRA_ARGS, capture_output=True, text=True, env=env)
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
    return rec, proc.stdout.strip(), proc.stderr


def run_engine(
    bin_path: str,
    expected_engine: str,
    args: list[str],
    env_extra: dict[str, str] | None = None,
) -> tuple[dict, str]:
    rec, out, _ = run_engine_with_stderr(bin_path, expected_engine, args, env_extra)
    return rec, out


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


def common_prefix_len(a: list[int], b: list[int]) -> int:
    """Return index of first differing token, or min(len(a), len(b)) if identical up to shorter length."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def pair_prefix_stats(
    seqs_a: list[list[int]],
    seqs_b: list[list[int]] | None = None,
    expected_len: int = 256,
) -> dict:
    """Compute pairwise prefix-match stats for within-engine (seqs_b=None) or cross-engine pairs."""
    pairs: list[tuple[list[int], list[int]]] = []
    if seqs_b is None:
        for i in range(len(seqs_a)):
            for j in range(i + 1, len(seqs_a)):
                pairs.append((seqs_a[i], seqs_a[j]))
    else:
        for sa in seqs_a:
            for sb in seqs_b:
                pairs.append((sa, sb))

    if not pairs:
        return {
            "n_pairs": 0,
            "prefixes": [],
            "median_prefix": None,
            "min_prefix": None,
            "max_prefix": None,
            "exact_count": 0,
            "exact_frac": None,
        }

    prefixes = [common_prefix_len(sa, sb) for sa, sb in pairs]
    exact_count = sum(
        1 for sa, sb in pairs if len(sa) == expected_len and len(sb) == expected_len and sa == sb
    )
    med_raw = statistics.median(prefixes)
    med = int(med_raw) if isinstance(med_raw, int) or float(med_raw).is_integer() else round(float(med_raw), 2)
    return {
        "n_pairs": len(pairs),
        "prefixes": prefixes,
        "median_prefix": med,
        "min_prefix": min(prefixes),
        "max_prefix": max(prefixes),
        "exact_count": exact_count,
        "exact_frac": round(exact_count / len(pairs), 4),
    }


def _summarize_acc_pct(rows: list[dict]) -> dict | None:
    vals = [r["acc_pct"] for r in rows if r.get("acc_pct") is not None]
    if not vals:
        return None
    return {
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
        "values": [round(v, 2) for v in vals],
    }


def evaluate_gate5_cell(
    label: str,
    mode: str,
    base_seqs: list[list[int]],
    rust_seqs: list[list[int]],
    base_rows: list[dict],
    rust_rows: list[dict],
    expected_len: int = 256,
    base_label: str = "cpp",
) -> dict:
    """Evaluate Gate 5 pass rules for one (depth, mode) cell."""
    within_base = pair_prefix_stats(base_seqs, None, expected_len=expected_len)
    within_rust = pair_prefix_stats(rust_seqs, None, expected_len=expected_len)
    cross = pair_prefix_stats(base_seqs, rust_seqs, expected_len=expected_len)

    base_acc = _summarize_acc_pct(base_rows) if mode == "mtp" else None
    rust_acc = _summarize_acc_pct(rust_rows) if mode == "mtp" else None

    reasons: list[str] = []
    if within_base["n_pairs"] == 0 or within_rust["n_pairs"] == 0 or cross["n_pairs"] == 0:
        reasons.append(
            f"insufficient reps for pairwise Gate 5 stats (within_{base_label}={within_base['n_pairs']}, "
            f"within_rust={within_rust['n_pairs']}, cross={cross['n_pairs']})"
        )
        return {
            "label": label,
            "mode": mode,
            "expected_len": expected_len,
            "within_baseline": within_base,
            "within_rust": within_rust,
            "cross": cross,
            "baseline_acc_pct": base_acc,
            "rust_acc_pct": rust_acc,
            "rules": {
                "cross_prefix_ok": False,
                "within_rust_prefix_ok": False,
                "mtp_acc_ok": False if mode == "mtp" else True,
            },
            "pass": False,
            "reasons": reasons,
        }

    wb_med = float(within_base["median_prefix"])
    wr_med = float(within_rust["median_prefix"])
    cr_med = float(cross["median_prefix"])
    tol = 1e-9

    # Rule 1: cross median prefix >= 0.9 * within-baseline median (or both == expected_len)
    rule1 = (cr_med == expected_len and wb_med == expected_len) or (cr_med >= 0.9 * wb_med - tol)
    if not rule1:
        reasons.append(
            f"cross median prefix {cr_med:g} < 0.9 * within_{base_label} median {wb_med:g} ({0.9 * wb_med:.2f})"
        )

    # Rule 2: within-Rust median >= 0.9 * within-baseline median
    rule2 = wr_med >= 0.9 * wb_med - tol
    if not rule2:
        reasons.append(
            f"within_rust median prefix {wr_med:g} < 0.9 * within_{base_label} median {wb_med:g} ({0.9 * wb_med:.2f})"
        )

    # Rule 3: MTP acceptance median within baseline range or within 2 points of baseline median
    if mode == "mtp":
        if base_acc is None or rust_acc is None:
            rule3 = False
            reasons.append(f"missing MTP acceptance stats (base={base_acc}, rust={rust_acc})")
        else:
            in_range = (base_acc["min"] - tol) <= rust_acc["median"] <= (base_acc["max"] + tol)
            within_2pts = abs(rust_acc["median"] - base_acc["median"]) <= 2.0 + tol
            rule3 = in_range or within_2pts
            if not rule3:
                reasons.append(
                    f"rust acc median {rust_acc['median']:.2f}% outside {base_label} range "
                    f"[{base_acc['min']:.2f}%, {base_acc['max']:.2f}%] and >2.0 pts from {base_acc['median']:.2f}%"
                )
    else:
        rule3 = True

    return {
        "label": label,
        "mode": mode,
        "expected_len": expected_len,
        "within_baseline": within_base,
        "within_rust": within_rust,
        "cross": cross,
        "baseline_acc_pct": base_acc,
        "rust_acc_pct": rust_acc,
        "rules": {
            "cross_prefix_ok": rule1,
            "within_rust_prefix_ok": rule2,
            "mtp_acc_ok": rule3,
        },
        "pass": bool(rule1 and rule2 and rule3),
        "reasons": reasons,
    }


def parse_top_probs_lines(stderr: str) -> list[list[tuple[int, float]]]:
    """Parse `top id:prob ...` lines emitted by `--top-probs N` from stderr."""
    steps: list[list[tuple[int, float]]] = []
    for line in stderr.splitlines():
        s = line.strip()
        if not s.startswith("top "):
            continue
        entries = [(int(tid), float(prob)) for tid, prob in RE_TOP_ENTRY.findall(s[4:])]
        if entries:
            steps.append(entries)
    return steps


def logit_margin_from_top2(top_entries: list[tuple[int, float]]) -> float | None:
    """Compute top-2 logit margin ln(p1 / p2) from sorted `--top-probs` entries."""
    if len(top_entries) < 2:
        return None
    p1 = top_entries[0][1]
    p2 = top_entries[1][1]
    if p1 <= 0.0:
        return None
    if p2 <= 0.0:
        return float("inf")
    return round(math.log(p1 / p2), 6)


def build_margin_histogram(margins: list[float]) -> dict[str, int]:
    """Bucket top-2 logit margins into diagnostic ranges."""
    hist = {name: 0 for name, _, _ in MARGIN_BUCKETS}
    for m in margins:
        for name, lo, hi in MARGIN_BUCKETS:
            if (lo <= m < hi) or (math.isinf(hi) and m >= lo):
                hist[name] += 1
                break
    return hist


def apply_near_tie_calibration(
    eval_res: dict,
    probes: list[dict],
    near_tie_nat: float,
    base_label: str = "cpp",
) -> dict:
    """Apply the Gate 5 near-tie rule using baseline `--top-probs 2` probes.

    If a cell fails prefix rules but the baseline engine's top-1 vs top-2 log-prob
    gap at the cross divergence step is strictly below `near_tie_nat`, the cell's
    prefix check counts as a near-tie pass (MTP acceptance Rule 3 remains enforced).
    """
    rules = eval_res.get("rules", {})
    prefix_ok = bool(rules.get("cross_prefix_ok")) and bool(rules.get("within_rust_prefix_ok"))
    if prefix_ok:
        eval_res["near_tie"] = {
            "threshold_nat": near_tie_nat,
            "step": None,
            "gap_nat": None,
            "pass": False,
        }
        return eval_res

    cross = eval_res.get("cross", {})
    cr_med = cross.get("median_prefix")
    expected_len = eval_res.get("expected_len", 256)
    step: int | None = None
    if cr_med is not None:
        step = int(cr_med)
        if step >= expected_len and cross.get("min_prefix") is not None and int(cross["min_prefix"]) < expected_len:
            step = int(cross["min_prefix"])

    base_probes = [
        p for p in probes
        if p.get("engine") == base_label and p.get("logit_margin") is not None
    ]
    matched_probe: dict | None = None
    if step is not None and base_probes:
        exact_matches = [p for p in base_probes if p.get("prefix") == step]
        if exact_matches:
            matched_probe = min(exact_matches, key=lambda p: p["logit_margin"])
        else:
            le_matches = [p for p in base_probes if p.get("prefix") is not None and p["prefix"] <= math.ceil(float(cr_med))]
            if le_matches:
                matched_probe = min(le_matches, key=lambda p: (abs(p["prefix"] - float(cr_med)), p["logit_margin"]))

    gap_nat = matched_probe["logit_margin"] if matched_probe is not None else None
    matched_step = matched_probe["prefix"] if matched_probe is not None else step
    nt_pass = bool(near_tie_nat > 0.0 and gap_nat is not None and gap_nat < near_tie_nat)

    eval_res["near_tie"] = {
        "threshold_nat": near_tie_nat,
        "step": matched_step,
        "gap_nat": gap_nat,
        "pass": nt_pass,
    }
    if nt_pass:
        rules["near_tie_pass"] = True
        eval_res["reasons"] = [
            r for r in eval_res.get("reasons", [])
            if not (r.startswith("cross median prefix") or r.startswith("within_rust median prefix"))
        ]
        eval_res["pass"] = bool(rules.get("mtp_acc_ok", True))
    else:
        rules["near_tie_pass"] = False
    return eval_res


def probe_divergence_margins(
    td: str,
    label: str,
    mode: str,
    prompt_file: str,
    max_context: int,
    extra: list[str],
    model: str,
    base_bin: str,
    base_engine: str,
    base_label: str,
    rust_bin: str,
    base_seqs: list[list[int]],
    rust_seqs: list[list[int]],
    expected_len: int,
    env_extra: dict[str, str] | None = None,
    baseline_only: bool = False,
) -> list[dict]:
    """Probe `--top-probs 2` at each unique first divergence to measure top-2 logit margin."""
    unique_prefixes: dict[tuple[int, ...], int] = {}
    all_groups = [
        ("cross", [(sa, sb) for sa in base_seqs for sb in rust_seqs]),
    ]
    if not baseline_only:
        all_groups.extend([
            ("within_baseline", [(sa, sb) for i, sa in enumerate(base_seqs) for sb in base_seqs[i + 1 :]]),
            ("within_rust", [(sa, sb) for i, sa in enumerate(rust_seqs) for sb in rust_seqs[i + 1 :]]),
        ])
    for _, pairs in all_groups:
        for sa, sb in pairs:
            pref = common_prefix_len(sa, sb)
            if pref < expected_len:
                key = tuple(sa[:pref])
                unique_prefixes[key] = pref

    engines = [(base_label, base_bin, base_engine)]
    if not baseline_only:
        engines.append(("rust", rust_bin, "rust"))

    probes: list[dict] = []
    for idx, (prefix_toks, pref) in enumerate(unique_prefixes.items()):
        cmd = [
            "--model", model, "--kv", "q8_0", "--max-context", str(max_context),
            "--tokens", f"@{prompt_file}", "--max-new", str(pref + 1),
            "--lookup", "0", "--top-probs", "2",
        ] + extra
        if pref > 0:
            pf = os.path.join(td, f"top_pref_{label}_{mode}_{idx}.txt")
            with open(pf, "w", encoding="utf-8") as f:
                f.write(",".join(str(t) for t in prefix_toks) + "\n")
            cmd.extend(["--follow", f"@{pf}"])

        for eng_label, eng_bin, exp_eng in engines:
            _, _, err = run_engine_with_stderr(eng_bin, exp_eng, cmd, env_extra)
            top_steps = parse_top_probs_lines(err)
            if len(top_steps) > pref:
                top2 = top_steps[pref]
                margin = logit_margin_from_top2(top2)
                probes.append({
                    "cell": f"{label}_{mode}",
                    "engine": eng_label,
                    "prefix": pref,
                    "top1_id": top2[0][0],
                    "top1_prob": top2[0][1],
                    "top2_id": top2[1][0] if len(top2) > 1 else None,
                    "top2_prob": top2[1][1] if len(top2) > 1 else None,
                    "logit_margin": margin,
                })
    return probes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C++ vs Rust strata-poly A/B verification gate (Gate 2 and Gate 5)")
    ap.add_argument("--cpp-bin", default=str(REPO / "build" / "bin" / "strata-poly.exe"))
    ap.add_argument("--rust-bin", default=str(REPO / "rust" / "target" / "release" / "strata-poly.exe"))
    ap.add_argument(
        "--baseline-rust-bin",
        default=None,
        help="Optional E1 baseline Rust binary to compare in place of --cpp-bin",
    )
    ap.add_argument("--model", default=B.BASE_GGUF)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1, help="Untimed warmup passes per engine before Gate 4/5 (0 disables)")
    ap.add_argument("--depths", default="1k,4k,16k", help="Comma-separated depths for Gate 4/5 (subset of 1k,4k,16k)")
    ap.add_argument("--max-new-parity", type=int, default=128)
    ap.add_argument("--max-new-perf", type=int, default=256)
    ap.add_argument("--vram-tol-mib", type=int, default=64)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-perf", action="store_true")
    ap.add_argument(
        "--gate5",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Gate 5 noise-aware live greedy-match gate (default: enabled)",
    )
    ap.add_argument("--skip-gate5", action="store_true", help="Alias for --no-gate5")
    ap.add_argument(
        "--gate5-top-probs",
        action="store_true",
        help="Run diagnostic --top-probs 2 probes at each Gate 5 first divergence and report margin histogram",
    )
    ap.add_argument(
        "--gate5-near-tie-nat",
        type=float,
        default=DEFAULT_GATE5_NEAR_TIE_NAT,
        help=f"Baseline top-1 vs top-2 log-prob gap (nats) below which a cross divergence counts as a near-tie pass (0 disables; default: {DEFAULT_GATE5_NEAR_TIE_NAT})",
    )
    ap.add_argument(
        "--vram-cap-mib",
        type=int,
        default=DEFAULT_VRAM_CAP_MIB,
        help=f"Pin STRATA_VRAM_CAP_MIB for Gate 4/5 runs so cached_experts is stable across reps/engines (<=0 disables; default: {DEFAULT_VRAM_CAP_MIB})",
    )
    ap.add_argument(
        "--env",
        action="append",
        default=[],
        help="Explicit KEY=VAL child env override (repeatable; applied after stripping inherited STRATA_*)",
    )
    ap.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        help="Extra token appended to every engine command line (repeatable, e.g. --engine-arg=--cpu-share --engine-arg=0). Information probes only; recorded in the JSON as engine_args.",
    )
    ap.add_argument("--out-json", default=str(REPO / "runs" / "phase4.4" / "ab-cpp-vs-rust-phase4.4.json"))
    args = ap.parse_args(argv)

    extra_env = parse_env_kv_args(args.env)
    ENGINE_EXTRA_ARGS[:] = list(args.engine_arg)
    perf_env = dict(extra_env)
    if args.vram_cap_mib > 0:
        perf_env["STRATA_VRAM_CAP_MIB"] = str(args.vram_cap_mib)

    run_gate5 = bool(args.gate5) and not bool(args.skip_gate5)
    base_bin = args.baseline_rust_bin or args.cpp_bin
    base_engine = "rust" if args.baseline_rust_bin else "cpp"
    base_label = "baseline_rust" if args.baseline_rust_bin else "cpp"

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "cpp_bin": args.cpp_bin,
        "baseline_bin": base_bin,
        "baseline_engine": base_engine,
        "baseline_label": base_label,
        "baseline_rust_bin": args.baseline_rust_bin,
        "rust_bin": args.rust_bin,
        "model": args.model,
        "reps": args.reps,
        "warmup": args.warmup,
        "depths": [d.strip() for d in args.depths.split(",") if d.strip()],
        "vram_cap_mib": args.vram_cap_mib if args.vram_cap_mib > 0 else None,
        "gate5_near_tie_nat": args.gate5_near_tie_nat,
        "env_overrides": dict(extra_env),
        "engine_args": list(args.engine_arg),
        "gate_mode": "Gate 2 and Gate 5",
        "identity": {},
        "parity": [],
        "startup_memory": {},
        "gpu_start": None,
        "gpu_end": None,
        "perf": {},
        "gate5": {"enabled": run_gate5},
    }

    # 1. Engine Identity Gate
    print("=== Gate 1: Engine Identity ===", flush=True)
    base_ver = verify_version_banner(base_bin, base_engine)
    rust_ver = verify_version_banner(args.rust_bin, "rust")
    results["identity"] = {
        "baseline_label": base_label,
        "baseline_engine": base_engine,
        "baseline_version": base_ver,
        "cpp_version": base_ver if base_engine == "cpp" else None,
        "rust_version": rust_ver,
        "pass": True,
    }
    print(f"  PASS  {base_label:13s}: {base_ver}", flush=True)
    print(f"  PASS  {'rust':13s}: {rust_ver}", flush=True)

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
            case_env = dict(extra_env)
            case_env["STRATA_FREEZE_EXPERTS"] = "1"
            c_rec, c_out = run_engine(base_bin, base_engine, cmd_args, case_env)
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
                expected_base_engine=base_engine,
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
                        f"Missing vram_free_mib in Gate 3: {base_label}={c_rec['vram_free_mib']} rust={r_rec['vram_free_mib']}"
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
                    "baseline_label": base_label,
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
                    f"  {'PASS' if mem_ok else 'FAIL'}  cached_experts: rust={r_rec['cached_experts']} vs {base_label}={c_rec['cached_experts']} (of {c_rec['total_experts']})\n"
                    f"  {'PASS' if mem_ok else 'FAIL'}  vram_free_mib : rust={r_rec['vram_free_mib']} vs {base_label}={c_rec['vram_free_mib']} (delta={vram_delta:+d} MiB, tol=+/-{args.vram_tol_mib} MiB)",
                    flush=True,
                )
                if not mem_ok:
                    raise AssertionError(
                        f"Startup memory parity failed: {results['startup_memory']}"
                    )

    full_plan = [
        ("1k", 2048),
        ("4k", 6144),
        ("16k", 18432),
    ]
    wanted_depths = set(results["depths"])
    plan = [(lbl, mc) for lbl, mc in full_plan if lbl in wanted_depths]
    if (not args.skip_perf or run_gate5) and not plan:
        raise ValueError(f"No valid depths in --depths={args.depths!r} (expected subset of 1k,4k,16k)")

    warmed_up = False

    def maybe_warmup() -> None:
        nonlocal warmed_up
        if warmed_up or args.warmup <= 0:
            return
        w_label, w_mc = plan[0]
        w_pf = prompts[w_label]
        w_args = [
            "--model", args.model, "--kv", "q8_0", "--max-context", str(w_mc),
            "--tokens", f"@{w_pf}", "--max-new", str(args.max_new_perf),
            "--lookup", "0", "--no-draft",
        ]
        for wi in range(args.warmup):
            run_engine(base_bin, base_engine, w_args, perf_env)
            run_engine(args.rust_bin, "rust", w_args, perf_env)
            print(f"  [warmup {wi+1}/{args.warmup} on {w_label} no_draft] done", flush=True)
        warmed_up = True

    # 4. Interleaved Performance A/B
    if not args.skip_perf:
        print(f"\n=== Gate 4: Interleaved Performance A/B ({args.reps} reps, warmup={args.warmup}, --follow --lookup 0) ===", flush=True)
        maybe_warmup()

        results["gpu_start"] = query_gpu_telemetry()
        print(f"  GPU start: {fmt_gpu_telemetry(results['gpu_start'])}", flush=True)

        for label, mc in plan:
            pf = prompts[label]
            ff = os.path.join(td, f"follow_{label}.txt")
            # Generate deterministic follow trace from baseline --no-draft
            _, toks_str = run_engine(
                base_bin,
                base_engine,
                [
                    "--model", args.model, "--kv", "q8_0", "--max-context", str(mc),
                    "--tokens", f"@{pf}", "--max-new", str(args.max_new_perf),
                    "--lookup", "0", "--no-draft",
                ],
                perf_env,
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

                base_rows, rust_rows = [], []
                for rep in range(args.reps):
                    if rep % 2 == 0:
                        c_rec, c_out = run_engine(base_bin, base_engine, base_args, perf_env)
                        r_rec, r_out = run_engine(args.rust_bin, "rust", base_args, perf_env)
                    else:
                        r_rec, r_out = run_engine(args.rust_bin, "rust", base_args, perf_env)
                        c_rec, c_out = run_engine(base_bin, base_engine, base_args, perf_env)
                    c_rec["tokens"] = parse_token_ids(c_out)
                    r_rec["tokens"] = parse_token_ids(r_out)
                    base_rows.append(c_rec)
                    rust_rows.append(r_rec)
                    print(
                        f"  [{label:3s} {mode:8s} rep {rep+1}/{args.reps}] "
                        f"Rust: dec={r_rec['dec_tps']:.2f} pp={r_rec['pp_tps']:.1f} ttft={r_rec['ttft_ms']:.0f}ms hit={r_rec['vram_pct']:.1f}% sw={r_rec['swaps']} | "
                        f"{base_label}: dec={c_rec['dec_tps']:.2f} pp={c_rec['pp_tps']:.1f} ttft={c_rec['ttft_ms']:.0f}ms hit={c_rec['vram_pct']:.1f}% sw={c_rec['swaps']}",
                        flush=True,
                    )

                cs, rs = summarize(base_rows), summarize(rust_rows)
                dec_d = pct_delta(rs["dec_tps"]["median"], cs["dec_tps"]["median"])
                pp_d = pct_delta(rs["pp_tps"]["median"], cs["pp_tps"]["median"])
                results["perf"][label][mode] = {
                    "env_overrides": dict(perf_env),
                    "baseline_label": base_label,
                    base_label: cs,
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
                    f"vs {base_label} {cs['dec_tps']['median']:.2f} [{cs['dec_tps']['min']:.2f}-{cs['dec_tps']['max']:.2f}] ({dec_d:+.2f}%) | "
                    f"pp {rs['pp_tps']['median']:.1f} vs {cs['pp_tps']['median']:.1f} ({pp_d:+.2f}%) | "
                    f"ttft {rs['ttft_ms']['median']:.0f}ms vs {cs['ttft_ms']['median']:.0f}ms{acc_str}",
                    flush=True,
                )

        results["gpu_end"] = query_gpu_telemetry()
        print(f"  GPU end  : {fmt_gpu_telemetry(results['gpu_end'])}", flush=True)

    # 5. Noise-Aware Live Greedy-Match Gate (live, without --follow)
    gate5_failed = False
    if run_gate5:
        print(
            f"\n=== Gate 5: Live Greedy Match ({args.reps} reps, live without --follow, {args.max_new_perf} tok) ===",
            flush=True,
        )
        maybe_warmup()

        g5_gpu_start = query_gpu_telemetry()
        print(f"  GPU start: {fmt_gpu_telemetry(g5_gpu_start)}", flush=True)
        if results["gpu_start"] is None:
            results["gpu_start"] = g5_gpu_start

        gate5_cells: dict = {}
        all_probes: list[dict] = []
        all_pass = True

        for label, mc in plan:
            pf = prompts[label]
            gate5_cells[label] = {}
            for mode, extra in [("no_draft", ["--no-draft"]), ("mtp", [])]:
                live_args = [
                    "--model", args.model, "--kv", "q8_0", "--max-context", str(mc),
                    "--tokens", f"@{pf}", "--max-new", str(args.max_new_perf),
                    "--lookup", "0",
                ] + extra + GATE5_PINNED_ARGS.get(label, [])

                base_rows, rust_rows = [], []
                base_seqs, rust_seqs = [], []
                for rep in range(args.reps):
                    if rep % 2 == 0:
                        c_rec, c_out = run_engine(base_bin, base_engine, live_args, perf_env)
                        r_rec, r_out = run_engine(args.rust_bin, "rust", live_args, perf_env)
                    else:
                        r_rec, r_out = run_engine(args.rust_bin, "rust", live_args, perf_env)
                        c_rec, c_out = run_engine(base_bin, base_engine, live_args, perf_env)
                    c_toks = parse_token_ids(c_out)
                    r_toks = parse_token_ids(r_out)
                    c_rec["tokens"] = c_toks
                    r_rec["tokens"] = r_toks
                    base_rows.append(c_rec)
                    rust_rows.append(r_rec)
                    base_seqs.append(c_toks)
                    rust_seqs.append(r_toks)
                    pref = common_prefix_len(c_toks, r_toks)
                    acc_rep = ""
                    if mode == "mtp" and r_rec["acc_pct"] is not None and c_rec["acc_pct"] is not None:
                        acc_rep = f" acc={r_rec['acc_pct']:.1f}%/{c_rec['acc_pct']:.1f}%"
                    print(
                        f"  [Gate5 {label:3s} {mode:8s} rep {rep+1}/{args.reps}] "
                        f"pair_prefix={pref}/{args.max_new_perf} "
                        f"cached={r_rec['cached_experts']}/{c_rec['cached_experts']} "
                        f"Rust dec={r_rec['dec_tps']:.2f} {base_label} dec={c_rec['dec_tps']:.2f}{acc_rep}",
                        flush=True,
                    )

                eval_res = evaluate_gate5_cell(
                    label,
                    mode,
                    base_seqs,
                    rust_seqs,
                    base_rows,
                    rust_rows,
                    expected_len=args.max_new_perf,
                    base_label=base_label,
                )
                eval_res["env_overrides"] = dict(perf_env)
                cs_live, rs_live = summarize(base_rows), summarize(rust_rows)
                eval_res[base_label] = cs_live
                eval_res["rust"] = rs_live

                need_near_tie_probe = (
                    args.gate5_near_tie_nat > 0.0
                    and (not eval_res["rules"]["cross_prefix_ok"] or not eval_res["rules"]["within_rust_prefix_ok"])
                )
                probes: list[dict] = []
                if args.gate5_top_probs or need_near_tie_probe:
                    probes = probe_divergence_margins(
                        td,
                        label,
                        mode,
                        pf,
                        mc,
                        extra,
                        args.model,
                        base_bin,
                        base_engine,
                        base_label,
                        args.rust_bin,
                        base_seqs,
                        rust_seqs,
                        args.max_new_perf,
                        env_extra=perf_env,
                        baseline_only=not args.gate5_top_probs,
                    )
                    eval_res["top_probs"] = probes
                    if args.gate5_top_probs:
                        all_probes.extend(probes)

                apply_near_tie_calibration(
                    eval_res,
                    probes,
                    args.gate5_near_tie_nat,
                    base_label=base_label,
                )

                gate5_cells[label][mode] = eval_res
                if not eval_res["pass"]:
                    all_pass = False

                wb = eval_res["within_baseline"]
                wr = eval_res["within_rust"]
                cr = eval_res["cross"]
                nt = eval_res.get("near_tie", {})
                status = "PASS" if eval_res["pass"] else "FAIL"
                if eval_res["pass"] and nt.get("pass"):
                    status = "PASS*"
                acc_summary = ""
                if mode == "mtp" and eval_res["rust_acc_pct"] and eval_res["baseline_acc_pct"]:
                    ra = eval_res["rust_acc_pct"]
                    ba = eval_res["baseline_acc_pct"]
                    acc_summary = (
                        f" | acc Rust {ra['median']:.2f}% [{ra['min']:.2f}-{ra['max']:.2f}] "
                        f"vs {base_label} {ba['median']:.2f}% [{ba['min']:.2f}-{ba['max']:.2f}]"
                    )
                nt_summary = ""
                if nt.get("step") is not None and nt.get("gap_nat") is not None:
                    nt_summary = f" | near_tie(step={nt['step']}, gap={nt['gap_nat']:.4f} nat, pass={nt['pass']})"
                print(
                    f"  {status:5s} {label:3s} {mode:8s} | "
                    f"within_{base_label}: med={wb['median_prefix']} min={wb['min_prefix']} exact={wb['exact_frac']} | "
                    f"within_rust: med={wr['median_prefix']} min={wr['min_prefix']} exact={wr['exact_frac']} | "
                    f"cross: med={cr['median_prefix']} min={cr['min_prefix']} exact={cr['exact_frac']}"
                    f"{acc_summary}{nt_summary}",
                    flush=True,
                )
                if not eval_res["pass"]:
                    for rsn in eval_res["reasons"]:
                        print(f"    REASON: {rsn}", flush=True)

        g5_gpu_end = query_gpu_telemetry()
        print(f"  GPU end  : {fmt_gpu_telemetry(g5_gpu_end)}", flush=True)
        if results["gpu_end"] is None:
            results["gpu_end"] = g5_gpu_end

        results["gate5"] = {
            "enabled": True,
            "baseline_engine": base_engine,
            "baseline_label": base_label,
            "baseline_bin": base_bin,
            "rust_bin": args.rust_bin,
            "vram_cap_mib": args.vram_cap_mib if args.vram_cap_mib > 0 else None,
            "near_tie_nat": args.gate5_near_tie_nat,
            "pinned_args": {k: list(v) for k, v in GATE5_PINNED_ARGS.items()},
            "env_overrides": dict(perf_env),
            "gpu_start": g5_gpu_start,
            "gpu_end": g5_gpu_end,
            "pass": all_pass,
            "cells": gate5_cells,
        }
        if args.gate5_top_probs:
            margins = [p["logit_margin"] for p in all_probes if p.get("logit_margin") is not None]
            hist = build_margin_histogram(margins)
            results["gate5"]["top_probs_histogram"] = hist
            print(f"  Gate 5 top-2 logit margin histogram ({len(margins)} probes): {hist}", flush=True)
        print(f"  Gate 5 overall: {'PASS' if all_pass else 'FAIL'}", flush=True)
        if not all_pass:
            gate5_failed = True

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full A/B report to {out_path}", flush=True)
    return 1 if gate5_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
