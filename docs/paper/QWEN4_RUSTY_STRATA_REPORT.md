# InsanelyBiasedRusty_Strata: Porting & Optimizing Qwen4-35B-A3B on a Single 16 GB Windows GPU

**Date:** 2026-12-08  
**Engine Checkpoint:** `InsanelyBiasedRusty_Strata` `main` @ `6a6c545` (tag `checkpoint-qwen4-phase4.1.1-20261208`)  
**Target Model:** `Qwen4-35B-A3B-UD-IQ4_NL` (`q8_0 / q8_0` KV cache, embedded Q5_K `blk.40` MTP drafter)  
**Test Hardware:** Single NVIDIA RTX 4070 Ti SUPER (16 GB VRAM, `sm_89` Ada Lovelace) · Windows 11 · 16C/32T Desktop CPU  

---

## Origin & Acknowledgments

> **Credit to Discord member Eyegor:** This entire port happened because **Eyegor** on Discord suggested someone should try porting and pushing the Qwen4 engine work forward—at a point when I honestly doubted it would be worth the effort. That nudge was the catalyst for building, auditing, and benchmarking `InsanelyBiasedRusty_Strata` head-to-head against both our prior `InsanelyBiasedStrata` (`UnbiasedStrata`) baseline and `PolyStrata`, and the results proved Eyegor right.

This work also stands directly on the shoulders of an active open-source MoE inference community. Rather than reinventing everything in isolation, we studied, benchmarked, adapted, and combined ideas from **Strata**, **InsanelyBiasedStrata (UnbiasedStrata)**, **PolyStrata**, **Basalt**, and **Adamant** (detailed attribution in [Lineage & Credits](#lineage--credits)).

---

## Executive Summary

Across controlled, interleaved multi-rep benchmarks on a single **16 GB RTX 4070 Ti SUPER (Windows)** running `Qwen4-35B-A3B-UD-IQ4_NL` at depths from **1k to 16k tokens**:

- **15–0 non-overlapping decode & wall-clock sweep vs. `PolyStrata` (`4918713`):**
  - **MTP Decode (`--follow`):** **136.4–146.3 tok/s** across 1k–16k (**+5.7% to +12.1%** over `PolyStrata`'s 123.9–136.4 tok/s), including **143.0 vs. 135.3 tok/s (+5.7%)** at 16k with zero min–max range overlap in every depth.
  - **No-Draft Decode (`--follow`):** **100.8–108.3 tok/s** (**+2.7% to +11.7%** over `PolyStrata`'s 94.8–102.0 tok/s).
  - **End-to-End MTP Wall Clock (load + prefill + 256 decode tokens):** **9.52s–13.17s**, beating `PolyStrata` at all 5 depths (**−0.55s to −1.21s** faster end-to-end).
  - **4k Unfollowed Greedy MTP (with GPU argmax `eval_picks()` active):** **149.3 tok/s** 5-rep median (142.4–152.7) vs. **143.7 tok/s** with `STRATA_POLY_CARD_PICKS=0` (**+3.9%**).
- **Massive uplift over `InsanelyBiasedStrata (old)` (`3604824b`):**
  - Up to **1.62× faster MTP decode** (146.3 vs. 90.2 tok/s at 8k; 143.0 vs. 95.7 tok/s at 16k).
  - Up to **2.98× faster prefill (PP)** at 16k (**3,543** vs. **1,190 tok/s**) and **1.77× faster end-to-end wall clock** at 16k (**13.17s** vs. **23.33s**).
- **Honest Prefill (PP) standing:** `InsanelyBiasedRusty_Strata` leads prefill at **1k (+10.3%)** and **2k (+2.3%)**, while `PolyStrata` still leads prefill at **4k (+1.6%)**, **8k (+9.5%)**, and **16k (+9.8%)**.

![Phase 4.1.1 4-panel benchmark chart comparing InsanelyBiasedRusty_Strata, PolyStrata, and InsanelyBiasedStrata (old) across 1k–16k](./qwen4_rusty_vs_poly_phase4_1_1_pp.png)

---

## Lineage & Credits

Every major subsystem in `InsanelyBiasedRusty_Strata` traces cleanly to prior open-source work and community engineering:

| Project / Contributor | Role in This Work | Specific Ideas & Mechanisms Credited |
|---|---|---|
| **Eyegor (Discord)** | **Catalyst** | Sparked the decision to attempt the port when we initially doubted whether it would pay off. |
| **`Niko1221/Strata`** | **Foundational Trunk** | Hybrid GPU/CPU MoE execution architecture, CUDA VMM dynamic expert cache (`shrink_cache` / `grow_cache`), `follow()` dynamic expert swapping, speculative MTP windowing, native quantized MMVQ kernels, and `llama.cpp`/`ggml` integration. |
| **`InsanelyBiasedStrata` (`UnbiasedStrata`, `3604824b`)** | **Starting Fork & Baseline** | Qwen4-35B-A3B (`qwen4exp`) architecture implementation, fused 4-stream hyper-connection kernels (`gr_down`/`gr_up`), `q4_gdn_decode_fused`, `q4_moe_combine_gr_write`, QSA sparse indexer, and the Rust host/server/tokenizer/CLI workspace. |
| **`VecSzn/PolyStrata` (`4918713`)** | **Benchmark Sparring Partner & Port Source** | Explicit `--draft-model` precedence over embedded `blk.40`, Win32 topology-aware CPU worker selection (`cpu_topology.hpp`), VMM read-scoped staging expansion (`--stage-read-mib`), `kChunkBytes = 64 MiB` / `expert_swaps = 64`, `guesses.hpp` verify timing & acceptance hysteresis, VMM prompt-scratch lending (`prompt_map_`, `two_scratch_`), fused multi-matrix projections (`lin_mixed` / `lin_pair` / `gemv_pair`), and chunked Tensor Core GDN prefill (`gdn_mma`). |
| **`jesdga95/basalt`** | **Blackwell (`sm_120`) Strata Fork** | Prompt-buffer lend/reclaim (`PromptBufs`) memory-budgeting patterns and Windows WDDM pinned-memory discipline. |
| **`nixcat-dev/adamant`** | **Ada (`sm_89`) & Ampere (`sm_86`) + Windows Backport of Basalt** | Guided our Ada-specific strategy (explicitly skipping Blackwell-only NVFP4/TMA/PDL): GPU argmax verification to eliminate multi-megabyte D2H logits copies, vectorized QSA `load_v` with strict register/occupancy discipline (`<= 128` regs = 2 blocks/SM on `sm_89`/`sm_86`), non-temporal streaming stores (`stage_copy.hpp`) to keep PCIe staging/swap copies from polluting CPU L2/L3 cache during CPU expert execution, and prefill `mqx_` activation-quantization reuse. |

---

## Test Rig & Controlled Benchmark Methodology

To avoid apples-to-oranges comparisons—which early audits caught when different engines resolved different draft weights (`blk.40` embedded Q5_K vs. external Q8_0 sidecar) or diverged onto different output tokens—all head-to-head runs used strict controls:

- **Hardware:** NVIDIA RTX 4070 Ti SUPER (16 GB GDDR6X, `sm_89`, Windows 11 WDDM), 16C/32T desktop CPU (topology-aware default: 22 worker threads).
- **Model:** `Qwen4-35B-A3B-UD-IQ4_NL` (2-shard GGUF) with embedded Q5_K `blk.40` MTP block.
- **Identical flags for both engines:** `--kv q8_0 --lookup 0 --max-new 256 --follow @<trace>` (unfrozen dynamic expert cache; greedy decoding).
- **Identical token trajectory (`--follow`):** For each depth (`1k, 2k, 4k, 8k, 16k` real Python/code prompts), a deterministic 256-token continuation was generated once by Rusty `--no-draft` and fed via `--follow` to both Rusty and PolyStrata so both engines processed the exact same tokens and routing decisions.
- **Interleaved repetitions:** Alternating `Rusty → Poly` and `Poly → Rusty` on consecutive reps to cancel thermal/background drift:
  - **5 interleaved reps** at `4k` and `16k` (both `--no-draft` and MTP).
  - **3 interleaved reps** at `1k`, `2k`, and `8k` (both `--no-draft` and MTP), plus **3 reps** for `InsanelyBiasedStrata (old)` prefill (PP).
- **Unfollowed GPU argmax test (`eval_picks()`):** Because `--follow` disables GPU argmax picks (the CLI checks full logits under `--follow`), we also ran **5 interleaved unfollowed reps** at `4k` MTP comparing default `eval_picks()` ON vs. `STRATA_POLY_CARD_PICKS=0`.
- **Raw logs & machine-readable data:** `runs/bench-phase4.1.1-20261208.json`.

---

## Full Benchmark Results

### 1. Head-to-Head Across 1k–16k (`--follow --lookup 0 --kv q8_0`, 256 Output Tokens)

All values are **medians** with `(min–max)` ranges for Rusty and PolyStrata:

| Depth (reps) | Rusty No-Draft (tok/s) | Poly No-Draft (tok/s) | Δ No-Draft | Rusty MTP (tok/s) | Poly MTP (tok/s) | Δ MTP | Rusty MTP Wall | Poly MTP Wall | Rusty MTP PP | Poly MTP PP | Old MTP PP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1k** (3r) | **108.1** (107.0–109.8) | 96.8 (95.5–99.5) | **+11.7%** | **141.2** (139.8–153.9) | 126.0 (125.9–131.2) | **+12.1%** | **9.52s** | 10.67s | **1,046** | 948 | 935 |
| **2k** (3r) | **104.2** (103.9–107.1) | 100.4 (97.5–101.6) | **+3.8%** | **141.2** (140.5–149.1) | 133.5 (132.4–135.4) | **+5.8%** | **9.60s** | 10.74s | **1,882** | 1,839 | 1,388 |
| **4k** (5r) | **100.8** (99.7–102.9) | 94.8 (93.3–96.9) | **+6.3%** | **136.4** (132.5–137.5) | 123.9 (123.5–126.5) | **+10.1%** | **10.26s** | 11.47s | 2,626 | **2,668** | 1,263 |
| **8k** (3r) | **102.7** (101.6–104.1) | 100.0 (98.7–100.0) | **+2.7%** | **146.3** (141.3–149.8) | 136.4 (129.3–137.9) | **+7.3%** | **10.86s** | 11.88s | 3,236 | **3,542** | 1,221 |
| **16k** (5r) | **108.3** (107.1–109.0) | 102.0 (101.4–102.2) | **+6.2%** | **143.0** (141.2–145.3) | 135.3 (135.0–137.4) | **+5.7%** | **13.17s** | 13.72s | 3,543 | **3,889** | 1,190 |

*(Note: No-draft prefill at 16k was 3,632 vs. 3,957 tok/s and wall clock was **13.43s** vs. 14.17s; `InsanelyBiasedStrata (old)` 1k–16k medians were `[107.3, 102.7, 91.3, 90.2, 95.7]` MTP decode, `[91.8, 83.6, 81.2, 84.9, 85.2]` no-draft decode, and `[10.10s, 10.63s, 12.80s, 16.23s, 23.33s]` MTP wall clock.)*

**Key observation:** Across all **15 decode & wall-clock cells** (5 depths × MTP decode, no-draft decode, MTP wall clock), Rusty's **worst** rep beats PolyStrata's **best** rep—zero min–max range overlap anywhere.

### 2. Unfollowed 4k Greedy MTP: GPU Argmax Verification (`eval_picks()`)

| Config (5 interleaved reps, 4k prompt, 256 new tokens, no `--follow`) | Decode Median (min–max) | Wall Median |
|---|---:|---:|
| **`eval_picks()` ON (default)** | **149.3 tok/s** (142.4–152.7) | **9.88s** |
| `STRATA_POLY_CARD_PICKS=0` (full 4 MB D2H logits copy) | 143.7 tok/s (141.3–149.3) | 9.86s |

Eliminating the 4 MB D2H logits copy per 4-token verify window adds **+5.6 tok/s (+3.9%)** in real unfollowed greedy generation.

---

## Engineering Progression (Phases 1 → 4.1.1)

### Phase 1 (`003afdc`) — Foundations & Parity Controls
- Fixed `--draft-model` precedence over embedded `blk.40` so explicit draft files are always honored.
- Adopted Win32 topology-aware CPU worker selection (`cpu_topology.hpp`, 22 threads on 16C/32T desktop—lifting 4k decode by ~10 tok/s immediately over 32-thread oversubscription).
- Ported VMM read-scoped staging expansion (`--stage-read-mib`) so multi-batch prefill temporarily widens expert staging up to 2 GiB and returns the VRAM to the expert cache before decode.
- Tuned `kChunkBytes = 64 MiB` and `expert_swaps = 64`.

### Phase 2 (`0156e13`) — Speculative Loop & Prompt-Scratch Lending
- Ported `guesses.hpp` verify timing & acceptance hysteresis.
- Ported VMM prompt-scratch lending (`prompt_map_`, `two_scratch_`): prompt-sized scratch buffers are unmapped during decode (`buf_rows_ = kStageRows - 1`) and lent to the VRAM expert cache, then reclaimed on prompts.
- Reused quantized `xq_` activations inside `draft_step_pick()`.

### Phase 3 (`07b9574`) — Fused Projections & Tensor Core GDN Prefill
- Ported fused multi-matrix projections (`lin_mixed`, `lin_pair`, `gemv_pair`) across Qwen4's Q/K/V/indexer, GDN, PLE, router/shared-gate, and shared-expert gate/up paths.
- Ported chunked Tensor Core GDN prefill (`gdn_mma`) for large prompt batches (`n >= 64`).

### Phase 4 (`4948192`) — Leap-Ahead Beyond PolyStrata
- **GPU Argmax Verify (`eval_picks()` / `likeliest_rows`):** Computes greedy token picks directly on the GPU with a dedicated `tail_picks_` CUDA graph, avoiding the 4 MB D2H vocabulary-logits copy per verify window.
- **Adaptive `halves_` Gating:** On 16 GB cards (~91–93% dynamic VRAM hit rate), splitting a 4-token verify window into two halves doubles host router syncs and breaks contiguous multi-layer CUDA graph fusion for minimal CPU overlap. Gating `halves_` off at low CPU-miss rates keeps whole-window CUDA graphs active while automatically re-enabling `pick_way()` on lower-VRAM GPUs or topic shifts.
- **SSE2 Non-Temporal Streaming Stage Copy (`stage_copy.hpp`):** Uses `_mm_stream_si128` + `_mm_sfence` for staging and background swap copies into pinned memory so PCIe uploads do not evict hot CPU expert weights from L2/L3 cache.

### Phase 4.1 (`f12ed04`) — Prefill & Audit Hardening
- Vectorized 4-wide `int32_t` `load_v` in both split and batch Q8 QSA attention kernels (`qwen4_fused.cu`).
- Staged-expert MMQ tile classes (`STRATA_POLY_STAGED_TILES=16,32,64`).
- Prefill `lin(..., reuse_mqx)` across `lin_pair`, `run_gdn`, `run_qsa`, `qsa_store`, and `run_ple` (eliminating redundant `Mmq::quantize` passes on shared `xn_`).
- Parallel pinned `grow_cache()` uploads using `workers_` + streaming stores, plus `draft()` redundant-sync trim and `--stage-rows < 32` VMM safety guard.

### Phase 4.1.1 (`6a6c545`) — Adversarial Verification Fixes & The MTP Front-Pinning Breakthrough
An independent code & benchmark verification pass (`runs/verify-phase4.1-20261208.md`) surfaced several real bugs and a hidden 16k MTP bottleneck that we fixed and re-verified:

1. **Closed `grow_cache()` vs. `swap_st_` async race (Finding A):** `grow_cache()`'s parallel pinned uploads ran asynchronously on `st_` without syncing before `follow()` could hand a freshly grown slot to the background swap thread (`swap_st_`). Added `cudaStreamSynchronize(st_)` after the upload loop.
2. **MTP Layer 40 Front-Pinning Breakthrough (Finding B):**
   - Before Phase 4.1.1, our 16k MTP lead over PolyStrata was thin and noisy (`141.5 vs. 139.9 tok/s`).
   - Instrumentation (`STRATA_LOG_MTP_FULL=1`) revealed why: without `--profile`, `fill_expert_cache()` distributed slots evenly (`~152/256` per layer) and placed MTP layer 40 (`blk.40`, Q5_K) at the **very tail** of `exp_`. Because `blk.40` has a different `slot_bytes` trade class than `IQ4_NL` main layers, `shrink_cache()` tail cuts during `widen_stage()` and 16k KV growth wiped `blk.40` down to **61/256**, pushing **every single MTP draft step** off `draft_graphs_` onto the CPU sync path.
   - **Fix:** When `arena >= 2 * mtp_bytes` (~0.9 GiB vs. ~10.5 GiB on 16 GB), `fill_expert_cache()` now pins all **256/256** MTP experts and places them at **offset 0** of `exp_` (immune to tail cuts in `shrink_cache()`), `follow()`'s `keep_full` protects `il == n_layer_`, and `grow_cache()` prioritizes restoring `il == n_layer_` first.
   - **Verified impact:** `res=256/256 full_cached=1` (`drops=0`) across full 4k and 16k decode, turning 16k MTP from a noisy tie into a clean **5–0 non-overlapping 143.0 vs. 135.3 tok/s (+5.7%)** win (and lifting unfollowed 16k MTP from `132.0` → `145.8 tok/s`).
3. **Closed `shared_scratch()` OOB overflow:** When `two_scratch_` switched to `scratch_few_` (`buf_rows_ = 31`), `g_` was sized for 31 rows while `moe_card()` with `n = 4` (`rr = n * n_used_ = 32 == kSumRows`) wrote 32 rows. Fixed `ff = std::max(n, (size_t) kSumRows) * ...`.
4. **Batch QSA Register Cap (Finding E):** Splitting `VEC_V` into a compile-time template parameter with `__launch_bounds__(256, 2)` and smem `float4` reads dropped `q4_qsa_attend_batch_kernel<true,8,true,true>` from **162 → 118 registers** (**2 blocks/SM** on both `sm_89` and `sm_86`, `LOCAL:0`, `STACK:0` verified via `cuobjdump`).
5. **Hardened C ABI & Halves Gate (Finding F + §1.5):** Wrapped `strata_poly_logits()` / `strata_poly_logits_of()` in `try/catch`, moved `win_miss_ema_` snapshots to window start (excluding MTP draft GPU counts), and added `< 0.20` / `> 0.30` hysteresis.

---

## Verification Status & Honest Caveats

### Automated & Parity Verification (All Passing at `6a6c545`)
- **`.\build.ps1 gpu-test`:** **PASS** — `poly_route_test`, `poly_norm_q8_test`, `poly_workers_test`, `poly_bailing_test`, **37/37** `poly_qwen4_test` (including both vectorized Q8 QSA kernels `q4_qsa_attend_q8_r3` and `_r20`), and all `test_bailingmoe3_parity.py` checks (`bailingmoe3` and `bailingmoe3_loop`).
- **`.\build.ps1 rust-test`:** **PASS** — all Rust workspace crates (`strata-cli`, `strata-gguf`, `strata-host`, `strata-poly-sys`, `strata-protocol`, `strata-server`, `strata-tokenizer`) + `e2e_win`.
- **Frozen Greedy Parity:** `STRATA_POLY_CARD_PICKS=1` vs. `0` is **bit-identical** at both 1k and 4k; 1k frozen `--no-draft` vs. MTP is **identical**.

### Honest Limitations & Remaining Opportunities
1. **Prefill at 4k–16k:** `PolyStrata` still leads prefill by ~1.6% at 4k, ~9.5% at 8k, and ~9.8% at 16k. Closing this remaining prefill gap (e.g., native BF16 Tensor Core GEMM for `lin()`, async `grow_cache` overlap on `swap_st_`, and staged-expert transfer overlap) is the next logical engine target.
2. **Numeric sensitivity notes (documented transparently):**
   - *Staged tile classes (`STRATA_POLY_STAGED_TILES=16,32,64`):* Splits staged MMQ launches by row-count bucket, which alters stream-k reduction order vs. `0` at 4k (same class as staging-width dependence), accepted for prefill throughput.
   - *Pre-Phase-3 1-ULP tie-flip at 4k:* Frozen 4k MTP vs. `--no-draft` can flip on razor-thin logit ties (bisected to already exist in Phase 2 `0156e13`, prior to Phase 3/4/4.1).
3. **Unfollowed vs. `--follow`:** The main 15–0 sweep uses `--follow` for token-identical fairness, which disables GPU `eval_picks()`. Real-world greedy generation gets an additional ~+3.9% lift from `eval_picks()` (149.3 tok/s at 4k).

---

## Reproducing the Benchmarks

```powershell
# Build engine and run full GPU + Rust verification suites
.\build.ps1 poly
.\build.ps1 gpu-test
.\build.ps1 rust-test

# Run the interleaved 5-depth benchmark suite vs PolyStrata + 4k unfollowed eval_picks A/B
python runs\bench_phase411.py

# Render the 4-panel chart
python tools\plot_bob_style.py
```
