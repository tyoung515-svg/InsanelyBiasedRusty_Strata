"""M1 helper: parse an nsys SQLite export (`nsys export --type sqlite`) for strata-poly decode steps.

Requires `--cuda-graph-trace=node` during `nsys profile` so individual kernels inside
CUDA graphs appear in CUPTI_ACTIVITY_KIND_KERNEL.
"""
from __future__ import annotations

import argparse
import sqlite3
import statistics
from pathlib import Path


def table_exists(con: sqlite3.Connection, name: str) -> bool:
    cur = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return cur.fetchone() is not None


def load_strings(con: sqlite3.Connection) -> dict[int, str]:
    if not table_exists(con, "StringIds"):
        return {}
    return {row[0]: row[1] for row in con.execute("SELECT id, value FROM StringIds")}


def merge_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not iv:
        return []
    iv = sorted(iv)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def interval_overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    ov = 0
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            ov += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return ov


def analyze_sqlite(path: Path) -> None:
    con = sqlite3.connect(str(path))
    strings = load_strings(con)

    print(f"=== {path.name} ===")
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    print("Tables:", ", ".join(tables))

    kernels = con.execute(
        """
        SELECT start, end, streamId, shortName, demangledName, graphId
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        ORDER BY start
        """
    ).fetchall()
    memcpys = (
        con.execute(
            """
            SELECT start, end, streamId, copyKind, bytes
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            ORDER BY start
            """
        ).fetchall()
        if table_exists(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
        else []
    )
    rt_calls = (
        con.execute(
            """
            SELECT start, end, nameId, correlationId
            FROM CUPTI_ACTIVITY_KIND_RUNTIME
            ORDER BY start
            """
        ).fetchall()
        if table_exists(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
        else []
    )

    print(f"Total kernels: {len(kernels)}, memcpys: {len(memcpys)}, runtime calls: {len(rt_calls)}")
    if not kernels:
        return

    by_stream: dict[int, int] = {}
    for _, _, sid, _, _, _ in kernels:
        by_stream[sid] = by_stream.get(sid, 0) + 1
    print("Kernel count by streamId:", sorted(by_stream.items(), key=lambda kv: -kv[1]))
    compute_sid = max(by_stream.items(), key=lambda kv: kv[1])[0]

    mc_by_stream: dict[int, tuple[int, int]] = {}
    for st, en, sid, kind, nbytes in memcpys:
        c, b = mc_by_stream.get(sid, (0, 0))
        mc_by_stream[sid] = (c + 1, b + nbytes)
    print("Memcpy (count, bytes) by streamId:", sorted(mc_by_stream.items(), key=lambda kv: -kv[1][0]))

    rt_by_name: dict[str, list[tuple[int, int]]] = {}
    for st, en, nid, _ in rt_calls:
        name = strings.get(nid, str(nid))
        rt_by_name.setdefault(name, []).append((st, en))

    # Find decode region via large prefill->decode transition or last 35% of kernel timeline.
    # Specifically, locate `likeliest` kernels on compute_sid to identify each decode/draft step!
    likeliest_k = [
        (st, en, strings.get(sn, ""))
        for st, en, sid, sn, _, _ in kernels
        if sid == compute_sid and "likeliest" in strings.get(sn, "").lower()
    ]
    print(f"Found {len(likeliest_k)} likeliest kernel invocations on compute stream")

    # Use steady-state decode window: between 30th and 80th percentile of likeliest kernels (if >= 20),
    # else [65%, 95%] of kernel timeline.
    if len(likeliest_k) >= 20:
        lo_i = int(0.30 * len(likeliest_k))
        hi_i = int(0.85 * len(likeliest_k))
        steady_start = likeliest_k[lo_i][1]
        steady_end = likeliest_k[hi_i][1]
        step_markers = [k[1] for k in likeliest_k[lo_i:hi_i + 1]]
        print(
            f"Using {hi_i - lo_i} likeliest-delimited decode steps "
            f"[{steady_start / 1e9:.3f}s .. {steady_end / 1e9:.3f}s]"
        )
    else:
        t_min, t_max = kernels[0][0], kernels[-1][1]
        steady_start = t_min + int(0.65 * (t_max - t_min))
        steady_end = t_min + int(0.95 * (t_max - t_min))
        step_markers = []

    sk = [k for k in kernels if k[2] == compute_sid and steady_start <= k[0] <= steady_end]
    sm = [m for m in memcpys if m[2] == compute_sid and steady_start <= m[0] <= steady_end]
    if not sk:
        print("No compute kernels in steady window")
        return

    win_ms = (steady_end - steady_start) / 1e6
    k_dur_us = [(k[1] - k[0]) / 1e3 for k in sk]
    # Merge compute GPU activity (kernels + compute-stream memcpys) to compute true GPU idle gaps
    gpu_busy = merge_intervals([(k[0], k[1]) for k in sk] + [(m[0], m[1]) for m in sm])
    gpu_busy_ms = sum(e - s for s, e in gpu_busy) / 1e6
    kernel_only_ms = sum(k_dur_us) / 1e3

    # Inter-kernel gaps (> 0) between consecutive kernels on compute_sid
    raw_gaps_us = [(sk[i + 1][0] - sk[i][1]) / 1e3 for i in range(len(sk) - 1) if sk[i + 1][0] > sk[i][1]]
    small_gaps_us = [g for g in raw_gaps_us if g <= 25.0]
    large_gaps_us = [g for g in raw_gaps_us if g > 25.0]

    print(f"\nSteady Decode Window ({win_ms:.2f} ms):")
    print(f"  Kernels: {len(sk)} (active kernel time={kernel_only_ms:.2f} ms, busy+memcpy={gpu_busy_ms:.2f} ms, idle={win_ms - gpu_busy_ms:.2f} ms)")
    if raw_gaps_us:
        print(
            f"  Inter-kernel gaps (>0): count={len(raw_gaps_us)}, sum={sum(raw_gaps_us) / 1e3:.2f} ms, "
            f"small(<=25us) count={len(small_gaps_us)} sum={sum(small_gaps_us) / 1e3:.2f} ms, "
            f"large(>25us, sync/CPU tail) count={len(large_gaps_us)} sum={sum(large_gaps_us) / 1e3:.2f} ms"
        )

    # Per-step stats if we have step_markers
    if len(step_markers) >= 3:
        per_step_ms = []
        per_step_k = []
        per_step_gap_ms = []
        per_step_ev_sync = []
        per_step_st_sync = []
        per_step_glaunch = []
        ev_spans = [(s, e) for s, e in rt_by_name.get("cudaEventSynchronize", [])]
        st_spans = [(s, e) for s, e in rt_by_name.get("cudaStreamSynchronize", [])]
        gl_spans = [(s, e) for s, e in rt_by_name.get("cudaGraphLaunch", [])]

        for idx in range(len(step_markers) - 1):
            a, b = step_markers[idx], step_markers[idx + 1]
            sub_k = [k for k in sk if a <= k[0] < b]
            if len(sub_k) < 50:
                continue  # skip draft steps if separating out target steps, or track separately
            per_step_ms.append((b - a) / 1e6)
            per_step_k.append(len(sub_k))
            gaps = sum(max(0, sub_k[j + 1][0] - sub_k[j][1]) for j in range(len(sub_k) - 1)) / 1e6
            per_step_gap_ms.append(gaps)
            per_step_ev_sync.append(sum(1 for s, _ in ev_spans if a <= s < b))
            per_step_st_sync.append(sum(1 for s, _ in st_spans if a <= s < b))
            per_step_glaunch.append(sum(1 for s, _ in gl_spans if a <= s < b))

        if per_step_ms:
            print(f"\n  Target Decode/Verify Steps (n={len(per_step_ms)}, >=50 kernels):")
            print(f"    Step wall ms  : med={statistics.median(per_step_ms):.3f} [{min(per_step_ms):.3f}..{max(per_step_ms):.3f}]")
            print(f"    Kernels/step  : med={statistics.median(per_step_k):.0f} [{min(per_step_k)}..{max(per_step_k)}]")
            print(f"    Inter-k gap ms: med={statistics.median(per_step_gap_ms):.3f} [{min(per_step_gap_ms):.3f}..{max(per_step_gap_ms):.3f}]")
            print(f"    cudaEventSync : med={statistics.median(per_step_ev_sync):.0f}/step")
            print(f"    cudaStreamSync: med={statistics.median(per_step_st_sync):.0f}/step")
            print(f"    cudaGraphLnch : med={statistics.median(per_step_glaunch):.0f}/step")

    # CPU-expert critical path estimate from cudaEventSynchronize -> cudaMemcpyAsync(H2D) / next cudaGraphLaunch
    # Note: in a partial MoE layer, CPU blocks at cudaEventSynchronize(ev), runs route + cpu_experts,
    # then calls cudaMemcpyAsync(H2D of h_cpu) + moe_add + tail graph launch.
    rt_steady = [
        (st, en, strings.get(nid, str(nid)))
        for st, en, nid, _ in rt_calls
        if steady_start <= st <= steady_end
    ]
    route_wait_ms = 0.0
    cpu_tail_ms = 0.0
    cpu_tail_samples_us = []
    route_wait_samples_us = []
    for i, (st, en, name) in enumerate(rt_steady):
        if "cudaEventSynchronize" in name:
            route_wait_samples_us.append((en - st) / 1e3)
            route_wait_ms += (en - st) / 1e6
            # Look forward to next cudaMemcpyAsync or cudaGraphLaunch (end of CPU expert work)
            for j in range(i + 1, min(i + 10, len(rt_steady))):
                nst, nen, nname = rt_steady[j]
                if "cudaMemcpyAsync" in nname or "cudaGraphLaunch" in nname or "cudaLaunchKernel" in nname:
                    gap_us = (nst - en) / 1e3
                    if gap_us > 10.0:
                        cpu_tail_samples_us.append(gap_us)
                        cpu_tail_ms += gap_us / 1e3
                    break

    print("\n  CUDA Runtime APIs in Steady Window:")
    for name in (
        "cudaEventSynchronize",
        "cudaStreamSynchronize",
        "cudaEventRecord",
        "cudaGraphLaunch",
        "cudaMemcpyAsync",
        "cudaLaunchKernel",
        "cudaEventQuery",
    ):
        spans = [(s, e) for s, e, nm in rt_steady if name in nm]
        if spans:
            tot_ms = sum(e - s for s, e in spans) / 1e6
            med_us = statistics.median((e - s) / 1e3 for s, e in spans)
            print(f"    {name:24s}: count={len(spans):5d}, total={tot_ms:7.2f} ms, med={med_us:7.2f} us")
    if route_wait_samples_us:
        print(
            f"    -> route_wait (cudaEventSync): count={len(route_wait_samples_us)}, "
            f"total={route_wait_ms:.2f} ms, med={statistics.median(route_wait_samples_us):.2f} us"
        )
    if cpu_tail_samples_us:
        print(
            f"    -> cpu_route+experts gap (EventSync->next launch): count={len(cpu_tail_samples_us)}, "
            f"total={cpu_tail_ms:.2f} ms, med={statistics.median(cpu_tail_samples_us):.2f} us"
        )

    # Swap stream overlap with compute kernels
    swap_sids = [sid for sid, (cnt, _) in mc_by_stream.items() if sid != compute_sid and cnt > 5]
    if swap_sids:
        sw_spans = [(st, en) for st, en, sid, _, _ in memcpys if sid in swap_sids and steady_start <= st <= steady_end]
        sw_bytes = sum(nb for st, _, sid, _, nb in memcpys if sid in swap_sids and steady_start <= st <= steady_end)
        sw_iv = merge_intervals(sw_spans)
        comp_k_iv = merge_intervals([(k[0], k[1]) for k in sk])
        sw_tot = sum(e - s for s, e in sw_iv)
        ov_k = interval_overlap(sw_iv, comp_k_iv)
        print(
            f"\n  Swap stream(s) {swap_sids}: memcpys={len(sw_spans)} ({sw_bytes / 2**20:.1f} MiB), "
            f"active={sw_tot / 1e6:.2f} ms, overlaps_compute_kernels={ov_k / 1e6:.2f} ms "
            f"({100.0 * ov_k / max(1, sw_tot):.1f}%)"
        )
    else:
        print("\n  Swap stream: no non-compute H2D memcpys observed in steady window")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite_files", nargs="+", type=Path)
    args = ap.parse_args()
    for p in args.sqlite_files:
        analyze_sqlite(p)
        print()


if __name__ == "__main__":
    main()
