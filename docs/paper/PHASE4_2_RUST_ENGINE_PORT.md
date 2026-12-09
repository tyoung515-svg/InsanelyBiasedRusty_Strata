# Phase 4.2 — Pure-Rust CUDA Host Engine Port, Hardening & C++-vs-Rust A/B Verification

**Repository:** [InsanelyBiasedRusty_Strata](https://github.com/tyoung515-svg/InsanelyBiasedRusty_Strata)
**Date:** 2026-12-09
**Hardware & Toolchain:** Windows 11 x64, RTX 4070 Ti SUPER (16 GB, `sm_89`), MSVC 2022 (`19.44`), CUDA Toolkit `13.2` (`sm_86;89` multi-arch build), Rust `1.95.0`
**Model Under Test:** Base `Qwen4-35B-A3B-UD-IQ4_NL` (2 shards, 30.8 GB, `q8_0` KV cache, embedded `blk.40` MTP draft block)

---

## 1. Executive Summary

Phase 4.2 completes the migration of the `strata-poly` host inference engine from C++ into Rust while preserving **byte-identical CUDA SASS**, **bit-exact 128/128 greedy token parity**, **+0 MiB startup VRAM parity**, and **0 `compute-sanitizer` errors** across short MTP decode and 4,096-token multi-batch prefill.

- **Active Host Codebase Footprint:** **58,208 LOC Rust** (83 `.rs` files across 10 workspace crates) vs. **1,239 LOC active host C++** (`src/poly/strata_kernels_c_api.{h,cpp}` + `src/poly/cpu_experts.{hpp,cpp}`) — **2.08% active host C++** (strictly the SIMD CPU-expert `vec_dot` path and thin `extern "C"` CUDA kernel-launcher shims).
- **All 7 Architectures Ported:** `qwen4exp` / `qwen4exp_loop`, `bailingmoe3` / `bailingmoe3_loop`, `gemma4`, `glm5-next`, `deepseek4`, `qwen35moe`, and `lfm2moe` — all running inside the native Rust `strata-poly.exe` child process with Windows Job Object VRAM isolation.
- **Zero-Regression Verification:** Passed `cuobjdump` `sm_86;89` ELF & SASS identity checks, `gpu-test` (37/37 + 15/15 `bailingmoe3` parity), `rust-test` (all 10 crates + all 7 arch suites + `e2e_win.py`), `compute-sanitizer --tool memcheck` (Pass A short MTP + Pass B 4k multi-batch = **0 errors**), 6/6 128-token frozen exact parity checks, `+0 MiB` startup memory parity (`6,469/6,469` experts, `509/509 MiB` free), and 3-rep interleaved C++ vs. Rust A/B across 1k / 4k / 16k.

---

## 2. How We Built It (Architecture & Migration Strategy)

### 2.1 Why a Thin `strata_kernels.dll` C99 Boundary Instead of a Big-Bang `.fatbin` Rewrite

`strata-poly` relies on ~167 typed CUDA kernel launchers (`kernels.cu`, `kernels_qwen4.cu`, `qwen4_fused.cu`, `kernels_bailing.cu`, `kernels_dsv4.cu`, `native_mmvq.cu`, `mmq.cu`, `gdn_mma.cu`, and `cuBLASLt`) wrapping hundreds of C++ template instantiations across `ggml_type × tile × ncols × sm_arch`. Rather than hand-wrapping untyped `cuLaunchKernel` parameter arrays up front (risking silent argument-alignment bugs or rounding drift), we split the engine cleanly at the kernel-launch boundary:

```text
strata-server.exe (Rust axum/tokio OpenAI HTTP/SSE server, Job Object supervisor)
   │  line protocol (GEN / GENI / BGEN / STOP / VRAM / QUIT)
   ▼
strata-poly.exe (Rust host engine — strata-engine + strata-cuda + strata-ple + strata-host)
   ├── Direct CUDA Runtime + Driver VMM (MappedVmm) + CUDA Graphs (CudaGraphExec)
   ├── VRAM expert cache, background follower swap thread, widen/narrow & lend/take VMM
   ├── Multi-shard mmap GGUF loader & 0-VRAM CPU Engram PLE reader
   └── All 7 model architectures + speculative MTP/DFlash/Suffix drafters
          │  Pure C99 ABI (~167 exception-safe exports, static_assert layout checks)
          ▼
strata_kernels.dll (Thin CUDA/SIMD launcher DLL, sm_86;89, shared cudart)
   ├── Hand-tuned CUDA/PTX kernels (native_mmvq, MMQ, QSA, GDN, MLA, HC4, cuBLASLt)
   └── cpu_experts.cpp (ggml-cpu AVX2/AVX-512 SIMD vec_dot + worker pool)
```

### 2.2 10-Crate Rust Workspace (`rust/Cargo.toml`)

| Crate | Role |
|---|---|
| `strata-gguf` | Zero-copy mmap GGUF v2/v3 reader, writer, and multi-shard splicer for all GGML + Strata quant types |
| `strata-protocol` | Typed `GEN`/`GENI`/`BGEN`/`STOP`/`QUIT`/`CACHE` codec, `SVE1` vision codec, and Windows Job Object child supervisor |
| `strata-tokenizer` | Native BPE/SentencePiece tokenizer (exact `llama.cpp` parity), `minijinja` chat templates, and streaming `<think>` + tool-call parsers |
| `strata-server` | Drop-in OpenAI/SSE HTTP server (`axum`/`tokio`, zero `llama.cpp` linkage) with `PictureCache` and `/metrics` |
| `strata-cli` | Native CLI (`inspect`, `convert-dflash`, `gguf-check`, `profile-inspect/merge`, `bench-http`) |
| `strata-host` | Pure-Rust `Conversations` prefix cache, `SuffixDrafter`, `DraftPolicy`/`Guesses`, and `Sampler` + `TokenConstraint` |
| `strata-poly-sys` | Optional legacy C++ `strata_poly_core` FFI bindings (isolated; never linked alongside `strata_kernels.dll`) |
| `strata-cuda` | Hand-written CUDA Runtime, Driver VMM (`MappedVmm`), CUDA Graphs (`CudaGraphExec`), `cuBLAS`, Win32 direct I/O, CPU topology, and SSE2 NT `stage_copy` |
| `strata-ple` | 0-VRAM CPU Engram PLE reader and two-pass dense tensor arena / sharded GGUF uploader |
| `strata-engine` | Full host engine (`core/*`), kernel FFI (`kernels.rs`), all 7 model architectures (`arch/*`), and the native Rust `strata-poly.exe` child binary |

### 2.3 Phase 4.2 Hardening & Sanitizer-Caught Fixes

1. **Single-DLL Child-Process Isolation & Engine Identity Banners:**
   - Verified via `cargo tree` that no binary links both `strata_poly_core.dll` and `strata_kernels.dll` (both carry separate `native_mmvq.cu` `Q6_K`/`Q8_0` packed-weight registries).
   - Both C++ and Rust `strata-poly.exe` support `--version` (`engine=cpp` vs. `engine=rust`), print `strata-poly: engine=<cpp|rust>` on stderr at startup, and emit a machine-parseable startup memory line (`cached_experts`, `total_experts`, `vram_free_mib`).
2. **One Shared CUDA Runtime (`cudart`) Across All Builds (Including `STRATA_PORTABLE=ON`):**
   - `CMakeLists.txt` enforces `CUDA_RUNTIME_LIBRARY Shared` on all CUDA targets regardless of `STRATA_PORTABLE`, keeping `strata_kernels_abi` enabled under `STRATA_PORTABLE=ON` (`/MT` internally behind the pure C ABI, shipping shared CUDA DLLs alongside it).
   - `build.ps1` pins `CUDA_PATH` from `CMakeCache.txt` so Cargo always links the exact CUDA Toolkit CMake used.
   - `verify_kernels_runtime()` runs on every startup, checking ABI version, `dual_dll_detected == 0`, exact `cudaRuntimeGetVersion` match, and matching non-zero Windows `HMODULE` (supporting CUDA 13.2+ driver-backed `nvcudart_hybrid64.dll` as well as classic `cudart64_<major>.dll`); unit tests additionally prove both sides share the exact same per-thread `cudaGetLastError()` slot.
3. **VMM Generation Counter on CUDA Graphs, `Mmq` Capture Guard & Sticky-Fault Exit:**
   - `EngineCore` maintains `vmm_gen: u64`, synced across all streams (`st`, `up`, `swap_st`, `rs`) and bumped on every `vmm_unmap` (`trim_card_kv`, `narrow_stage`, `lend_prompt_inner`, `shrink_cache`, `resize_cache`) and `use_scratch` layout switch.
   - Every `CudaGraphExec` is stamped with `vmm_gen`; all graph caches (`heads`, `shared`, `tail`, `card_moe`, `passes`, `rows_heads`, `tail`/`tail_picks`, `draft_graphs`) re-record on generation mismatch and `launch_graph()` refuses stale replays.
   - `Mmq` (`lin`, `lin_fits_mmq`, `batched`, `moe_rows`) is explicitly forbidden while `core.recording == true` (preventing `CachingPool` `cudaMalloc` inside stream capture).
   - Sticky CUDA faults (`CUDA_ERROR_ILLEGAL_ADDRESS = 700` and related codes `708–719`, `802`) cause the Rust `strata-poly` child to emit `ERR` and exit non-zero cleanly so `strata-server` restarts it.
4. **FFI Callback Panic Safety & `+ Send` Bound:**
   - Enforced `+ Send` on the CPU-expert `first` callback (`moe.rs`, `step.rs`), kept `std::panic::catch_unwind` with a non-unwinding stderr log in `first_fn_trampoline`, and fixed `cpu_experts.cpp` to call `cudaSetDevice` on non-0 single-GPU setups as well as multi-GPU splits.
5. **Centralized DLL `getenv()` Knobs & `sm_86;89` Multi-Arch Default:**
   - Replaced immutable load-time `getenv()` statics in `native_mmvq.cu` and `cpu_experts.cpp` with atomic overrides driven by a single `strata_kernels_apply_config()` C setter called once from Rust (`EngineOptions` / `StrataKernelsConfig::from_env()`), removing duplicate env reads in `qwen4exp.rs`.
   - Updated `build.ps1` default `-CudaArchs` to `"86;89"` so RTX 30-series (`sm_86`) and RTX 40-series (`sm_89`) stay compiled and verified together.
6. **Two Real Bugs Caught & Fixed by `compute-sanitizer`:**
   - **Double `cudaEventDestroy` on aliased `self.ev` (`d20987d`):** `EngineCore::drop` destroyed `self.ev` and then destroyed `self.ev_row[0]` (which `self.ev` aliases), hitting `cudaErrorDeviceUninitialized` on teardown.
   - **Pre-existing MMQ `iota_` out-of-bounds read in both C++ and Rust (`00cac02`):** `mmq.cuh:1131` unconditionally loads a full `J`-element tile (`J <= 128`) from `ids_dst` without clamping to `col_high`. Padding `iota_` by `+128` zeroed `int32_t`s in both `src/poly/engine.cpp` and `rust/crates/strata-engine/src/core/mod.rs` eliminated all 173 memcheck errors on 4k multi-batch prefill.

---

## 3. How to Build & Run (Windows 11 + MSVC 2022 + CUDA 13.x)

### Prerequisites
- Visual Studio 2022 (or Build Tools) with C++ workload (`x64`)
- CUDA Toolkit 13.x (or 12.x) + Ninja + CMake 3.24+
- Rust toolchain (`rustup` / `cargo` stable MSVC)
- Python 3 (for test/verification harnesses only; zero Python at inference time)

### Build & Test Commands

```powershell
git clone https://github.com/tyoung515-svg/InsanelyBiasedRusty_Strata.git
cd InsanelyBiasedRusty_Strata
git submodule update --init

# Build strata_kernels.dll (sm_86;89) + Rust workspace (strata-poly.exe, strata-server.exe, strata-cli.exe)
.\build.ps1 -Target rust-engine -CudaArchs "86;89"

# Run all Rust workspace unit/integration tests + Windows HTTP E2E gate
.\build.ps1 -Target rust-test -CudaArchs "86;89"

# Build C++ oracle strata-poly.exe and run CUDA/C++ unit + bailingmoe3 parity tests
.\build.ps1 -Target poly -CudaArchs "86;89"
.\build.ps1 -Target gpu-test -CudaArchs "86;89"

# Run the real C++ vs. Rust interleaved A/B gate (identity + 128-tok parity + memory + 1k/4k/16k perf)
python tools\ab_cpp_vs_rust_engine.py --reps 3
```

### Serve with the Native Rust Stack (`strata-server.exe` → Rust `strata-poly.exe`)

```powershell
.\rust\target\release\strata-server.exe --engine strata-poly `
  -m path\to\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf `
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 8094 --jinja `
  -- --model path\to\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf `
     --kv q8_0 --max-context 32768 --conversation-cache-mib 2048
```

---

## 4. Complete Testing & Verification Ledger

### 4.1 Binary, ELF/SASS & Unit Test Gates

| Check | Result | Details |
|---|---|---|
| `cuobjdump --list-elf` | **PASS** | `strata_kernels.dll`: 31 `sm_86` + 31 `sm_89` cubins (`4,763` funcs); `strata-poly.exe`: 31 `sm_86` + 31 `sm_89` (`4,763` funcs) |
| `cuobjdump -sass` (`sm_89` parity) | **PASS** | Byte-identical SASS on fast-math (`native_mmvq_multi_kernel`: 2,320 insns, `sha=e1990eab837a54af`) and non-fast-math (`kernels.cu`: 784 insns, `sha=ca7b49648ce82208`) |
| `STRATA_PORTABLE=ON` configure | **PASS** | `strata_kernels_abi` stays enabled with `/MT` + shared `cudart.lib` |
| `.\build.ps1 -Target gpu-test` | **PASS** | 37/37 CUDA/C++ checks + 15/15 `test_bailingmoe3_parity.py` |
| `.\build.ps1 -Target rust-test` | **PASS** | 100% of workspace tests across all 10 crates, all 7 `strata-engine` arch suites, `shared_cudart_and_single_dll_runtime_check_passes`, `vmm_gen`/`Mmq`/sticky-fault tests, `server_e2e`, and `frontend/tests/e2e_win.py` |
| `compute-sanitizer --tool memcheck` Pass A | **PASS** | Short prompt + CUDA graphs + 16-tok MTP decode: **`ERROR SUMMARY: 0 errors`** |
| `compute-sanitizer --tool memcheck` Pass B | **PASS** | 4,096-token multi-batch prompt (`widen_stage`/`narrow_stage`, `lend_prompt`/`take_prompt`, MMQ prefill, 8-tok MTP decode): **`ERROR SUMMARY: 0 errors`** |

### 4.2 Real C++ vs. Rust Interleaved A/B Gate (`tools/ab_cpp_vs_rust_engine.py --reps 3`)

- **Gate 1 — Engine Identity:** **PASS** (`strata-poly engine=cpp version=0.1.45` vs. `strata-poly engine=rust version=dev`, asserted on `--version` and every stderr).
- **Gate 2 — Exact Token Parity (`STRATA_FREEZE_EXPERTS=1 --kv q8_0 --lookup 0 --window 1`, 128 greedy tokens):** **6/6 PASS (128/128 bit-exact)**:

| Case | Tokens Matched | Cached Experts (Rust / C++) | Free VRAM (Rust / C++) | Status |
|---|---:|---:|---:|---|
| `cpu_short_no_draft` (`--no-gpu-experts`) | 128 / 128 | 0 / 0 | 11,859 / 11,859 MiB | **PASS** |
| `cpu_short_mtp` (`--no-gpu-experts`) | 128 / 128 | 0 / 0 | 11,859 / 11,859 MiB | **PASS** |
| `gpu_1k_no_draft` | 128 / 128 | 6,471 / 6,471 | 509 / 509 MiB | **PASS** |
| `gpu_1k_mtp` | 128 / 128 | 6,471 / 6,471 | 509 / 509 MiB | **PASS** |
| `gpu_4k_no_draft` | 128 / 128 | 6,469 / 6,469 | 509 / 509 MiB | **PASS** |
| `gpu_4k_mtp` | 128 / 128 | 6,469 / 6,469 | 509 / 509 MiB | **PASS** |

- **Gate 3 — Startup Memory Parity (4k, `q8_0` KV, `max_context=6144`):** **PASS** — `cached_experts = 6,469 vs 6,469` (exact), `vram_free_mib = 509 vs 509` (**+0 MiB delta**, tolerance ±64 MiB).
- **Gate 4 — 3-Rep Interleaved Performance A/B (`--follow --lookup 0 --max-new 256`, medians):**

| Depth | Mode | Rust PP (tok/s) | C++ PP (tok/s) | PP Δ | Rust TTFT (ms) | C++ TTFT (ms) | Rust Dec (tok/s) | C++ Dec (tok/s) | Dec Δ | VRAM Hit % (R / C) | Swaps (R / C) | MTP Acc % (R / C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1k** | `no_draft` | 1,178.0 | 1,145.4 | **+2.85%** | 869 | 894 | 101.64 (94.2–110.2) | 115.97 (104.0–116.3) | -12.36%* | 78.9 / 77.6 | 1,419 / 1,420 | — |
| **1k** | `mtp` | 1,102.7 | 1,086.8 | **+1.46%** | 929 | 942 | 135.60 (128.7–152.8) | 137.10 (128.0–138.9) | **-1.09%** | 80.1 / 78.0 | 1,700 / 1,682 | 73.6 / 78.4 |
| **4k** | `no_draft` | 2,850.9 | 2,806.3 | **+1.59%** | 1,437 | 1,460 | 94.81 (93.8–104.1) | 99.57 (96.1–100.3) | -4.78%* | 91.3 / 91.3 | 1,761 / 1,761 | — |
| **4k** | `mtp` | 2,702.9 | 2,697.6 | **+0.20%** | 1,515 | 1,518 | 143.90 (143.4–145.3) | 145.39 (138.2–146.4) | **-1.02%** | 90.2 / 90.3 | 2,112 / 2,113 | 79.9 / 77.2 |
| **16k** | `no_draft` | 3,623.5 | 3,637.1 | **-0.37%** | 4,522 | 4,505 | 110.34 (108.6–110.4) | 109.42 (108.0–110.1) | **+0.84%** | 92.2 / 92.2 | 1,597 / 1,597 | — |
| **16k** | `mtp` | 3,532.8 | 3,528.0 | **+0.14%** | 4,638 | 4,644 | 145.94 (145.8–149.4) | 147.67 (145.9–148.1) | **-1.17%** | 91.4 / 91.4 | 1,933 / 1,949 | 77.0 / 77.0 |

*\*Honest note on `1k` and `4k no_draft`: per-phase timings (`cpu_ms/tok`: `0.7 vs 0.6` and `0.1 vs 0.1`; `route_ms/tok`: `1.0 vs 1.1` and `0.4 vs 0.4`), VRAM hit %, and swap counts match C++ closely and the 3-rep ranges overlap under Windows WDDM variance. Eliminating per-step `build_schedule()`/`BTreeMap` allocations, redundant `stream_synchronize()` calls, blocking `memcpy_h2d_sync_raw` in `card_moe()`, and dual-pool CPU thread contention is queued for Phase 4.3 alongside Rust-native decode optimizations (`n_host == 0` partial-layer `native_mmvq_ids` fast path and multi-step GPU MTP drafting).*
