# InsanelyBiasedRusty_Strata

> **Shoutout to Discord member Eyegor:** This port happened because **Eyegor** suggested someone should try pushing the Qwen4 engine work forward when I initially doubted it would be worth the effort.

## TL;DR — Why Use `InsanelyBiasedRusty_Strata`?

If you want to run **Qwen4-35B-A3B** (or **Ling-3.0-tiny** / looped-depth MoE models) on a **single 16 GB Windows GPU** with **zero Python runtime**, **zero `llama.cpp` server linkage**, and **100% lossless decoding**:

- **15–0 non-overlapping decode & wall-clock sweep vs. `PolyStrata` (`1k–16k`):** **136.4–146.3 tok/s** MTP decode (**+5.7% to +12.1%**), **100.8–108.3 tok/s** no-draft decode (**+2.7% to +11.7%**), and **9.52s–13.17s** end-to-end wall clock (**−0.55s to −1.21s** faster at every depth, including **143.0 vs. 135.3 tok/s** at 16k).
- **149.3 tok/s real-world greedy 4k MTP:** Unfollowed greedy generation enables GPU argmax verification (`eval_picks()`, eliminating the 4 MB D2H logits copy per verify window for an extra **+3.9%** over CPU picks).
- **Up to 3.0× faster prefill & 1.6× faster decode than `InsanelyBiasedStrata (old)`:** 16k prefill jumps from **1,190 → 3,543 tok/s** and 16k wall clock drops from **23.33s → 13.17s** *(honest note: `PolyStrata` still leads prefill at 4k–16k by ~1.6%–9.8%; Rusty leads prefill at 1k–2k)*.
- **Pure-Rust CUDA Host Engine (`2.08%` active host C++) + Hand-Tuned `sm_86;89` CUDA Kernels:** 10-crate Rust workspace (**58,208 LOC Rust** vs. **1,239 LOC active host C++**) owns the OpenAI/SSE HTTP server (`strata-server.exe`), CLI (`strata-cli.exe`), tokenizer, CUDA Runtime/Driver VMM, CUDA Graphs, VRAM cache/swap scheduler, sharded GGUF/PLE loader, and all 7 architectures (`strata-poly.exe`), calling hand-tuned CUDA kernels through a thin `strata_kernels.dll` C99 boundary with **byte-identical SASS**, **128/128 bit-exact frozen parity**, **+0 MiB startup VRAM delta**, and **0 `compute-sanitizer` errors**.
- **Full modern MoE feature set:** `qwen4exp` + `qwen4exp_loop`, `bailingmoe3` + `bailingmoe3_loop`, `gemma4`, `glm5-next`, `deepseek4`, `qwen35moe`, `lfm2moe`, 0-VRAM CPU Engram PLE, native Qwen4 Vision (`--mmproj`), quantized KV (`fp16|q8_0|q4_0|iq4_nl`), and GPU-graphed MTP / DFlash speculative drafting.

![Qwen4-35B-A3B 4-panel benchmark chart (MTP Decode, No-Draft Decode, MTP Prefill PP, MTP Wall Clock)](docs/paper/qwen4_rusty_vs_poly_phase4_1_1_pp.png)

📄 **Reports & Engineering Write-ups:**
- **Phase 4.2 Pure-Rust CUDA Host Engine Port, Build Guide & Verification Ledger:** [docs/paper/PHASE4_2_RUST_ENGINE_PORT.md](docs/paper/PHASE4_2_RUST_ENGINE_PORT.md)
- **Phase 4.1.1 Qwen4 Benchmark & Optimization Report (methodology, ablations, lineage & credits):** [docs/paper/QWEN4_RUSTY_STRATA_REPORT.md](docs/paper/QWEN4_RUSTY_STRATA_REPORT.md)

**Lineage & Credits:** Built on [InsanelyBiasedStrata](https://github.com/tyoung515-svg/InsanelyBiasedStrata) → [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata) → [PolyStrata](https://github.com/VecSzn/PolyStrata) → [Strata](https://github.com/Niko1221/Strata), with Ada/Windows optimization ideas also credited to [Basalt](https://github.com/jesdga95/basalt) and [Adamant](https://github.com/nixcat-dev/adamant).

---

### Rust Workspace (`rust/crates/*`) & Thin `strata_kernels.dll` Boundary

Replaces the C++/`llama.cpp` HTTP server, tokenizer, chat template engine, tool-call parsers, offline Python tooling, and the entire `strata-poly` host CUDA engine with a 10-crate Rust workspace (**58,208 LOC Rust** vs. **1,239 LOC active host C++**) while keeping the hand-tuned CUDA/PTX kernels intact behind `strata_kernels.dll`:
  - `strata-gguf`: Zero-copy mmap GGUF v2/v3 reader, writer, and multi-shard splicer supporting all GGML + Strata quant types (`Q2_0`, `NVFP4`, `MXFP4`, `TQ1_0`/`TQ2_0`, `IQ*`, `K`-quants).
  - `strata-protocol`: Typed `GEN`/`GENI`/`BGEN`/`STOP`/`QUIT`/`CACHE` engine line protocol, `SVE1` vision record codec, and async child process supervisor with Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) VRAM cleanup.
  - `strata-tokenizer`: Native GGUF BPE/SentencePiece tokenizer (exact token-for-token parity with `llama.cpp`), `minijinja` chat templates (`tools/bailing_v3.jinja`, Qwen4, DeepSeek, Gemma 4), and fault-tolerant streaming `<think>` + tool-call parsers (Qwen XML, Bailing/GLM, DeepSeek DSML, Gemma 4).
  - `strata-server`: Drop-in Rust `axum`/`tokio` OpenAI/SSE HTTP server (zero `llama.cpp` linkage) with `PictureCache`, vision worker swap support, and Prometheus `/metrics`.
  - `strata-cli`: Fast native CLI replacing Python offline tooling (`inspect`, `convert-dflash`, `gguf-check`, `profile-inspect/merge`, `bench-http`).
  - `strata-host`: Pure-Rust `Conversations` (prefix cache & LRU host parking), `SuffixDrafter`, `DraftPolicy`/`Guesses`, and `Sampler` + `TokenConstraint` logit masking.
  - `strata-cuda`: Minimal Rust FFI for CUDA Runtime, Driver VMM (`MappedVmm`), VMM-generation-tracked CUDA Graphs (`CudaGraphExec`), `cuBLAS`, Win32 direct file I/O, CPU topology, and SSE2 NT `stage_copy`.
  - `strata-ple`: 0-VRAM CPU Engram PLE reader and two-pass sharded GGUF dense-tensor arena uploader.
  - `strata-engine`: Native Rust `strata-poly.exe` child binary (`engine=rust`), VRAM expert cache & async background swap thread, all 7 model architectures (`qwen4exp`/`qwen4exp_loop`, `bailingmoe3`/`bailingmoe3_loop`, `gemma4`, `glm5-next`, `deepseek4`, `qwen35moe`, `lfm2moe`), startup shared-`cudart` / single-DLL verification, and sticky CUDA fault child exit.
  - `strata-poly-sys`: Optional legacy C++ `strata_poly_core` bindings (kept isolated; never loaded alongside `strata_kernels.dll`).

### Quick Start (Build, Verify & Serve — Windows 11 + MSVC 2022 + CUDA 13.x)

```powershell
git clone https://github.com/tyoung515-svg/InsanelyBiasedRusty_Strata.git
cd InsanelyBiasedRusty_Strata
git submodule update --init

.\build.ps1 -Target rust-engine -CudaArchs "86;89"  # builds strata_kernels.dll + Rust strata-poly.exe, strata-server.exe, strata-cli.exe
.\build.ps1 -Target rust-test   -CudaArchs "86;89"  # runs all 10 Rust crates (all 7 arch suites) + Windows E2E HTTP gate
.\build.ps1 -Target poly        -CudaArchs "86;89"  # builds C++ oracle strata-poly.exe (engine=cpp)
.\build.ps1 -Target gpu-test    -CudaArchs "86;89"  # runs 37 CUDA/C++ kernel tests + 15 bailingmoe3 parity checks
python tools\ab_cpp_vs_rust_engine.py               # real C++ vs. Rust A/B gate (Gate 1 identity, Gate 2 frozen parity, Gate 3 VRAM, Gate 4 perf, Gate 5 live greedy match)
```

Serve **Qwen4-35B-A3B** using the native Rust server + Rust CUDA host engine (`rust\target\release\strata-poly.exe`):

```powershell
.\rust\target\release\strata-server.exe --engine strata-poly `
  -m path\to\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf `
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 8094 --jinja `
  -- --model path\to\Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf `
     --kv q8_0 --max-context 32768 --conversation-cache-mib 2048
```

### Phase 4.2 Real C++ (`engine=cpp`) vs. Rust (`engine=rust`) Verification (`Qwen4-35B-A3B-UD-IQ4_NL`, `q8_0` KV)

- **Multi-Arch & SASS Parity:** `cuobjdump --list-elf` confirms 31 `sm_86` + 31 `sm_89` cubins (`4,763` funcs) in both `strata_kernels.dll` and `strata-poly.exe`; `cuobjdump -sass` (`sm_89`) confirms **byte-identical SASS** on both fast-math and non-fast-math kernels.
- **Memory & VMM Safety (`compute-sanitizer --tool memcheck`):** **0 errors** on short MTP decode and **0 errors** on 4,096-token multi-batch prefill + VMM `lend_prompt`/`take_prompt` + `widen_stage`/`narrow_stage` + MTP decode.
- **Exact Parity & Startup VRAM:** **6/6** frozen `STRATA_FREEZE_EXPERTS=1` cases **128/128 bit-exact** (CPU offload + GPU 1k/4k, `no_draft` & MTP); startup residency **6,469 vs. 6,469** experts and **509 vs. 509 MiB** free VRAM (**+0 MiB delta**).

| Depth | Mode | Rust PP (tok/s) | C++ PP (tok/s) | PP Δ | Rust TTFT (ms) | C++ TTFT (ms) | Rust Dec (tok/s) | C++ Dec (tok/s) | Dec Δ | VRAM Hit % (R / C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1k** | `no_draft` | 1,178.0 | 1,145.4 | **+2.85%** | 869 | 894 | 101.64 | 115.97 | -12.36%* | 78.9 / 77.6 |
| **1k** | `mtp` | 1,102.7 | 1,086.8 | **+1.46%** | 929 | 942 | 135.60 | 137.10 | **-1.09%** | 80.1 / 78.0 |
| **4k** | `no_draft` | 2,850.9 | 2,806.3 | **+1.59%** | 1,437 | 1,460 | 94.81 | 99.57 | -4.78%* | 91.3 / 91.3 |
| **4k** | `mtp` | 2,702.9 | 2,697.6 | **+0.20%** | 1,515 | 1,518 | 143.90 | 145.39 | **-1.02%** | 90.2 / 90.3 |
| **16k** | `no_draft` | 3,623.5 | 3,637.1 | **-0.37%** | 4,522 | 4,505 | 110.34 | 109.42 | **+0.84%** | 92.2 / 92.2 |
| **16k** | `mtp` | 3,532.8 | 3,528.0 | **+0.14%** | 4,638 | 4,644 | 145.94 | 147.67 | **-1.17%** | 91.4 / 91.4 |

*\*3-rep interleaved medians (`--follow --lookup 0 --max-new 256`). Full ranges, swaps, MTP acceptance, and Phase 4.3 decode optimization notes are in [docs/paper/PHASE4_2_RUST_ENGINE_PORT.md](docs/paper/PHASE4_2_RUST_ENGINE_PORT.md).*

### Measured Base-Model Frontend A/B: Old (`unbiased-strata.exe`) vs. New Rust (`strata-server.exe`) on RTX 4070 Ti SUPER 16 GB

| Base Model | Frontend | RSS | `/tokenize` Parity | Math (`17*23`) | Tool Call (`get_weather`) | `bench-http` (3×64 stream) |
|---|---|---:|---|---|---|---|
| **Ling-3.0-tiny-Q6_K** (`bailingmoe3` + DFlash) | OLD (`unbiased-strata.exe`) | 59.3 MiB | 3/3 | `'391'` (`340.7 tok/s`) | `get_weather({"city":"Tokyo"})` | `300.4 tok/s` decode |
| **Ling-3.0-tiny-Q6_K** (`bailingmoe3` + DFlash) | **NEW (`strata-server.exe`)** | **51.6 MiB** | **EXACT (3/3)** | **`'391'` (`351.4 tok/s`)** | **EXACT (`finish=tool_calls`)** | **`320.5 tok/s` decode** |
| **Qwen4-35B-A3B-UD-IQ4_NL** (`qwen4exp`, 2 shards + MTP) | OLD (`unbiased-strata.exe`) | 88.3 MiB | 3/3 | `'391'` (`26.5 tok/s` cold) | `get_weather({"city":"Tokyo"})` | `104.8 tok/s` decode |
| **Qwen4-35B-A3B-UD-IQ4_NL** (`qwen4exp`, 2 shards + MTP) | **NEW (`strata-server.exe`)** | **85.1 MiB** | **EXACT (3/3)** | **`'391'` (`57.5 tok/s`)** | **EXACT (`finish=tool_calls`)** | **`123.2 tok/s` decode** |

Re-run the live A/B or looped-model smoke suites anytime:

```powershell
python tools\ab_old_vs_rust.py --models ling-base,qwen4-base
python tools\smoke_rust_models.py --models ling,qwen4
```

---

## Inherited from InsanelyBiased Strata

A fork of [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata) (which is a fork of [PolyStrata](https://github.com/VecSzn/PolyStrata), which is a fork of [Strata](https://github.com/Niko1221/Strata) — we're four forks deep now), adding:

- **Native Windows (MSVC 2022 + CUDA) port** — Win32 process/pipe frontend (`unbiased-strata.exe`), CUDA engine (`strata-poly.exe`), and one-command PowerShell build (`.\build.ps1`).
- **Qwen4-35B-A3B (`qwen4exp`) + En-Sane 35B Looped-Depth (`qwen4exp_loop`) support in `strata-poly`**:
  - Four-stream low-rank hyper-connections (`hc=4, low_rank=256`), custom head mixer (`output_hc_*`), 3:1 Gated DeltaNet (sigmoid output gate) + QSA sparse-indexer full GQA attention (`top_k=2048, kpool=4` dense-to-sparse transition), and 256-expert top-8 MoE with a sigmoid-gated shared expert.
  - **0-VRAM CPU-resident Engram PLE:** mmaps the 11.5 GB Q4_0 `per_layer_token_embd.weight` table directly from disk/RAM with per-sequence n-gram hashing and dilated causal conv1d.
  - **Looped-depth (`qwen4exp_loop`):** runs core layers `[12, 28)` twice (`T=2`, 56 virtual layers) with isolated per-pass GDN/QSA caches, normalized-summary cross-pass depth attention (`loop_mix`), and rank-64 forget/gain gates.
  - **4-stream MTP speculative drafting (`--draft-model`):** runs `blk.40` (e.g., `mtp-Qwen4-35B-A3B-Q8_0.gguf`) 100% on GPU inside a **single CUDA graph launch**.
  - **Native Qwen4 Vision (`--mmproj`):** supports `qwen3vl_merger` (`mmproj-F16.gguf`) with 3D IMRoPE axes and `<|image_pad|>` PLE handling, encoded on CPU (0 VRAM) with a 64-image row cache.
  - **Quantized KV cache (`--kv fp16|q8_0|q4_0|iq4_nl`):** native dense + QSA sparse + MLA latent + cuBLAS prefill + save/load support for `q8_0` (~1.9× less KV VRAM), `q4_0` (~3.6× less KV VRAM), and Gaussian-optimal `iq4_nl` (~3.6× less KV VRAM) on `qwen4exp`, `qwen4exp_loop`, `qwen35moe`, `bailingmoe3`, and `bailingmoe3_loop`.
- **Per-layer GPU MoE (`moe_card`) + Contiguous Segment CUDA Graphs (`engine.cpp`)**:
  - Removes the all-or-nothing `all_cached()` gate so every layer whose routed experts fit in VRAM runs GPU-only routing + `native_mmvq_ids` with zero host syncs, even when a few prelude layers spill to CPU (`follow()` protects full-VRAM layers from eviction).
  - Fuses any contiguous run of full-VRAM layers (e.g., 54 consecutive virtual layers on En-Sane 35B, including both looped core passes) into **one single `cudaGraphLaunch()`**.
- **InclusionAI Ling-3.0-tiny (`bailingmoe3`) + Looped-Depth (`bailingmoe3_loop`) support in `strata-poly`**:
  - Hybrid 3:1 KDA (Kimi Delta Attention, safe-gate decay) + dense MLA (interleaved RoPE, per-head sigmoid output gate).
  - Leading dense FFN + DeepSeek-V3/BailingMoE3 grouped top-k MoE routing (`expert_group_count` / `expert_group_used_count`) + shared expert, with shared VRAM expert slots across loop passes.
  - Isolated per-pass KDA and MLA caches with FP32 cross-pass depth-attention (`loop_mix`) and rank-*r* forget/gain gates (`loop_cat_rms_norm`, `loop_gate_apply`), plus `--loop-count N` / `STRATA_LOOP_COUNT` / `LLAMA_LOOP_COUNT` ablation override.
  - Whole-model CUDA graph capture for both `n = 1` decode and `--window` speculative n-gram lookup decode.
  - **DFlash Parallel Block-Diffusion Drafter (`--draft-model`):** native support for `inclusionAI/Ling-3.0-tiny-UBTree`'s 5-layer DFlash backbone (converted via `tools/convert_dflash_gguf.py` to a 345 MiB GGUF, quantized to `Q4_0` in VRAM via `kGuessMat`), tapping target residuals `[4, 8, 12, 16, 22]` (Pass 0 on looped models, configurable via `STRATA_DFLASH_PASS=0|1`), batched `lm_head` across all draft slots (`draft_cached`), full `fp16`/`q8_0`/`q4_0`/`iq4_nl` KV + prompt-cache support. Boosts `WebBrain-LingLoop-8B` from `133 tok/s` → **`148–177 tok/s`** (`66–88%` draft acceptance across math/code/prose) and OG `Ling-3.0-tiny` to **`221–230 tok/s`**.
- **Fast Tensor-Core MLA Attention (`kernels_bailing.cu`)**:
  - Prefill: tiled cuBLAS FP16 Tensor-Core GEMMs with FP32 accumulation (`CUBLAS_COMPUTE_32F`), fused online softmax, and on-the-fly tile dequantization for quantized MLA caches (`q8_0`, `q4_0`, `iq4_nl`).
  - Decode / Speculative Window: **`sm_80+` Tensor-Core (`mma.sync.aligned.m16n8k16.f32.f16.f16.f32`) split-KV MLA kernel** (8 warps/block, 128 splits, vectorized 128-bit `uint4` KV staging, shared-memory `IQ4_NL` LUT with zero constant-cache serialization, 1-step 256-thread softmax, empty-split fast exit; portable scalar fallback for `sm_75`). Keeps LingLoop-8B above **103–106 tok/s even at 120K context** (`1.82×–2.09×` faster than scalar MLA).
- **Bailing V3 Tool-Calling Chat Template (`tools/bailing_v3.jinja`)**: fixes post-tool-call thinking when OpenAI-compatible clients omit `reasoning_content` on previous assistant tool turns.

### Quick Start (Windows + CUDA)

```powershell
git clone https://github.com/tyoung515-svg/InsanelyBiasedStrata.git
cd InsanelyBiasedStrata
git submodule update --init

.\build.ps1 build       # builds build\bin\unbiased-strata.exe and build\bin\strata-poly.exe
.\build.ps1 test        # frontend + Win32 engine tests (no GPU needed)
.\build.ps1 gpu-test    # CUDA kernel tests (poly_qwen4_test, poly_bailing_test) + end-to-end parity
```

Serve **En-Sane 35B (`qwen4exp_loop`)** or stock **Qwen4-35B-A3B (`qwen4exp`)** with 4-stream MTP + vision (`--mmproj`):

```powershell
.\build\bin\unbiased-strata.exe --engine strata-poly `
  -m path\to\En-Sane-heal-Small.gguf `
  --mmproj path\to\mmproj-F16.gguf `
  --alias ensane-35b-heal-small --host 127.0.0.1 --port 8094 --jinja `
  -- --model path\to\En-Sane-heal-Small.gguf `
     --draft-model path\to\mtp-Qwen4-35B-A3B-Q8_0.gguf --draft-vocab 65536 `
     --kv q8_0 --max-context 65536 --prompt-batch 256 --stage-mib 384 `
     --vram-reserve-mib 256 --conversation-cache-mib 2048
```

*(For stock split-shard `Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf`, pass shard 1 to both `-m` and `--model` with the same `--mmproj`, `--draft-model`, and `--kv q8_0|q4_0|iq4_nl` flags.)*

Serve a **`bailingmoe3` / `bailingmoe3_loop`** GGUF:

```powershell
.\build\bin\unbiased-strata.exe --engine strata-poly `
  -m path\to\WebBrain-LingLoop-8B-A1.3B-LoopUD-Q6_v2.gguf `
  --alias lingloop-8b-loopud-q6-v2 --host 127.0.0.1 --port 8099 `
  --jinja --chat-template-file tools\bailing_v3.jinja `
  -- --model path\to\WebBrain-LingLoop-8B-A1.3B-LoopUD-Q6_v2.gguf `
     --draft-model path\to\dflash-Ling-3.0-tiny-F16.gguf `
     --kv q8_0 --max-context 131072 --conversation-cache-mib 2048
```

### Measured Throughput (RTX 4070 Ti SUPER 16 GB, 100% lossless / no `--tail-skip`)

#### Qwen4-35B-A3B & En-Sane 35B (`qwen4exp` / `qwen4exp_loop`, with MTP + `--mmproj`)

| Model | Size | VRAM Experts | Prefill (`tok/s`) | Decode (`tok/s`) | Notes |
|---|---:|---:|---:|---:|---|
| **En-Sane-heal-Small** (`qwen4exp_loop`, `T=2` / 56 virtual layers) | 24.8 GB (11.5 GB CPU PLE) | `9,935 / 10,496` (`94.7%`) | 1,043–1,183 (5.3K ctx) | **83–90 tok/s** (up to **104 tok/s** on 10.4K tool turns; **53–60 tok/s** at 13–14K ctx) | 54/56 virtual layers + 100% of MTP in VRAM (`3.0–3.26×` over initial 27.6 tok/s baseline) |
| **Qwen4-35B-A3B-UD-IQ4_NL** (stock `qwen4exp`, 40 layers) | 30.8 GB (2 shards) | `6,639 / 10,496` (`63.3%`) | 238–300+ | **58–77 tok/s** (up to 24.6K ctx w/ cached images) | Verified multi-turn Python + `view_image` agentic runs |

#### KV Cache Quantization (`--kv`, measured on `En-Sane-heal-Small.gguf`, 5.3K sparse QSA NIAH)

| Format | Bytes / 32 elems | KV VRAM vs FP16 | 5.3K Sparse NIAH | 5.3K Prefill | Decode (`fan` 200 tok) | Precision / Use Case |
|---|---:|---:|---|---:|---:|---|
| `fp16` (default) | 64 B | 1.00× | PASS | 1,043 tok/s | 83–90 tok/s | Full precision |
| `q8_0` (`q8`) | 34 B | ~0.53× (~1.9× smaller) | PASS | 966 tok/s | 74.1 tok/s | Near-lossless daily driver |
| `iq4_nl` (`iq4nl`) | 18 B | ~0.28× (~3.6× smaller) | PASS | 1,006 tok/s | 79.8 tok/s | Same 4-bit footprint as `q4_0` with ~14% lower MSE (`0.00642` vs `0.00744`) via Gaussian-optimal centroids |
| `q4_0` (`q4`) | 18 B | ~0.28× (~3.6× smaller) | PASS | 1,025 tok/s | 82.9 tok/s | Maximum KV compression & fastest 4-bit store |

#### `WebBrain-LingLoop-8B-A1.3B-LoopUD-Q6_v2.gguf` (`bailingmoe3_loop`, `T=2` / 40 effective layers, `--max-context 131072 --kv-whole`, pure `--window 1` decode)

| KV Format | 128K VRAM Used (Free) | Short (`50p`) | 32K NIAH (`32.4K`) | 64K NIAH (`64.7K`) | 120K NIAH (`121.3K`) | 32K / 64K / 120K Prefill |
|---|---:|---:|---:|---:|---:|---:|
| **`fp16`** (default) | 8,565 MiB (7,155 MiB) | 132.0 tok/s | **123.2 tok/s** (PASS) | **117.6 tok/s** (PASS) | **103.5 tok/s** (PASS) | 3,176 / 2,058 / 1,246 tok/s |
| **`q8_0`** (`q8`) | 7,902 MiB (**-660 MiB**) | 131.6 tok/s | **122.9 tok/s** (PASS) | **116.8 tok/s** (PASS) | **106.1 tok/s** (PASS) | 3,013 / 1,886 / 1,151 tok/s |
| **`iq4_nl`** (`iq4nl`) | 7,543 MiB (**-1,020 MiB**) | 133.5 tok/s | **122.5 tok/s** (PASS) | **118.6 tok/s** (PASS) | **104.8 tok/s** (PASS) | 3,065 / 1,906 / 1,124 tok/s |
| **`q4_0`** (`q4`) | 7,565 MiB (**-1,020 MiB**) | 131.9 tok/s | **121.8 tok/s** (PASS) | **115.6 tok/s** (PASS) | **104.8 tok/s** (PASS) | 2,900 / 1,834 / 1,133 tok/s |

*(100% of routed experts — 2,944 / 2,944 — stay in VRAM; previous scalar MLA decode was 100.1 / 80.6 / 56.8 tok/s at 32K / 64K / 120K in FP16. With `--draft-model dflash-Ling-3.0-tiny-F16.gguf` + `--kv q8_0` + `--window 8`, `WebBrain-LingLoop-8B` reaches **169–177 tok/s** on math, **158–164 tok/s** on Python coding, and **148–154 tok/s** on prose with **66–88% draft acceptance**, while OG `Ling-3.0-tiny-Q6_K` reaches **221–230 tok/s**.)*

---

## Credits and license

Built on [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata) by robertkarl. The engines are PolyStrata's, by VecSzn and contributors, built on [Strata](https://github.com/Niko1221/Strata) by
Niko1221. The front end is built from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)'s server, common and
mtmd code. Qwen3.8-Flash-Next and Qwen3.6-35B-A3B are by the Qwen team; the IQ3_XXS GSQ-RCO file is
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)'s, the Qwen3.6 files are
[Unsloth](https://huggingface.co/unsloth)'s. Upstream's full credits: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits).
MIT License ([LICENSE](LICENSE)); some parts and every model have their own licenses
([which ones](docs/HOW_IT_WORKS.md#license)).

## Upstream UnbiasedStrata 2 - note from a human.


Issues with Strata / PolyStrata:

* piping instructions from markdown into agent == bad idea
* replacing components at build-time or runtime isn't great
* desired: clone; submodule init; make; situation

UnbiasedStrata aims to be the suckless (dwm) variant of Strata.

It's been vetted in a few ways:
* agents went through and verified kernels to the difference between CPU/GPU within llama.cpp
* full a run of Qwen 3.8 Flash Next over Bob-bench wide test set with a high score.


This wouldn't exist without llama.cpp.

without Niko's Strata.

Without PolyStrata either.

Use at your own risk. Works on my machine.


# AI generate nonsense from here on out



A fork of [PolyStrata](https://github.com/VecSzn/PolyStrata) v0.1.45-poly.1 that keeps its two inference engines
unchanged and replaces everything around them: no installer, no downloads at build or start, no Python between a
request and a token. One `make build` on a Linux box with an NVIDIA card produces the engines and a C++ front end,
`unbiased-strata`, that serves an OpenAI-style chat API from llama.cpp's own server code. The target is one NVIDIA GPU,
Pascal or newer, CUDA 12.x, Linux x86-64, on a machine that may have no network at all. What was changed and why is in
[UPSTREAM.md](UPSTREAM.md); the plan this follows is [PLAN.md](PLAN.md).

```
git clone <this repo> && cd UnbiasedStrata
git submodule update --init          # shallow, third_party/llama.cpp @ robertkarl/llama.cpp UnbiasedStrata (a6de9af3)
make build                           # build/bin/{strata,strata-poly,strata-dsv41,libstrata_kq.so,unbiased-strata}
make test                            # the front end against a fake engine; no GPU, no model
```

## Box setup — CliffsNotes

Guest, both cards:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends git cmake build-essential gcc-13 nvidia-cuda-toolkit linux-headers-amd64
python3 -m venv ~/venv-strata && ~/venv-strata/bin/pip install -r tools/requirements.txt   # offline pack tools only
nvcc --version | tail -1                                        # CUDA 12.4.131
g++-13 --version | head -1                                      # template default is 14.2; nvcc 12.4 accepts <= 13 (#1645)
cmake --version | head -1                                       # 3.31.6, needs >= 3.24
python3 --version; curl --version | head -1                     # make test needs both
nvidia-smi --query-gpu=driver_version --format=csv,noheader     # 550.163.01
ls /lib/modules/$(uname -r)/updates/dkms/ | head -1             # DKMS module must exist for the running kernel
sudo apt-get install -y --no-install-recommends linux-headers-amd64   # before the first reboot after an apt kernel upgrade
df -h /                                                         # toolkit costs ~8 GB
```

Pascal — GTX 1080 Ti, compute 6.1:

```bash
nvcc --list-gpu-arch | grep -q compute_61                       # CUDA 13 has no sm_61; stay on 12.4
nvidia-smi --query-gpu=driver_version --format=csv,noheader     # 550 is below CUDA 13's requirement (>= 580)
git clone https://github.com/robertkarl/UnbiasedStrata && cd UnbiasedStrata
JOBS=4 make test                                                # no GPU, no model
JOBS=4 make build CUDA_ARCHS=61                                 # -DSTRATA_EXPERIMENTAL_SM60=ON, -ccbin /usr/bin/g++-13; 15 min, 398 MB, 53 warnings
```

Ada — RTX 4090, compute 8.9:

```bash
git clone https://github.com/robertkarl/UnbiasedStrata && cd UnbiasedStrata
make test
make build CUDA_ARCHS=89                                        # 6m40 on 16 cores, 557 MB, 0 warnings
```

## Run

```
unbiased-strata --engine <strata|strata-poly|strata-dsv41|strata-ik2|path> -m <model.gguf> [llama-server options] -- <engine options>
```

`-m` names the GGUF the vocabulary and chat template are read from; no tensors are loaded from it by the front end.
`--engine` takes a path, or a bare name looked up beside the program. Everything before `--` is a `llama-server`
option (`--host`, `--port`, `--api-key`, `--alias`, `--temp`, `--top-k`, `--top-p`, `--min-p`,
`--reasoning-format`, `--chat-template-kwargs`, `--sse-ping-interval`, ...); everything after `--` goes to the
engine, which is started as a child process with `--serve` added and spoken to over its line protocol
([docs/BACKENDS.md](docs/BACKENDS.md)). Where the model ends up (GPU cache, pinned RAM, SSD) and the three expert
modes: [docs/MEMORY_LAYOUT.md](docs/MEMORY_LAYOUT.md). The server answers `/v1/chat/completions` (streaming and not), `/v1/models`,
`/health`, `/props`, `/tokenize`, `/detokenize`, as llama.cpp's server does, one request at a time.

```
build/bin/unbiased-strata --engine build/bin/strata-poly \
  -m /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --host 127.0.0.1 --port 18091 --alias qwen3.6-35b-a3b-ud-q3_k_m \
  -- --model /models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 32768 \
     --expert-profile /models/expert-profile-q3km.txt --tail-skip 6
```

With pictures, add `--mmproj /models/mmproj-F16.gguf` (the projector from the same `-MTP` repository) and
`--threads N` for the encoder before the `--`. The front end checks the projector's width against the model's at
start, encodes each picture with llama.cpp's mtmd and hands the rows to the engine over upstream's `GENI`
protocol. A picture is at most 300 rows by default (upstream's installer's CPU setting; `--image-max-tokens`
changes it), which read a 1920x1080 dashboard correctly in 15 s of encoding on a Ryzen 7 1700.
Flash-Next through `strata` takes the same `--mmproj` (its own BF16 projector) and also needs `--vision` after the
`--`, or the engine refuses the rows ("this engine was started without --vision"); checked on the 4090, 2026-10-20.

**Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS** (`strata`; the two GGUF shards, the pack directory made from shard 1, the MTP
draft directory). On the 24 GB card:

```
build/bin/unbiased-strata --engine build/bin/strata \
  -m /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 18090 --alias qwen3.8-flash-next-iq3_xxs --sse-ping-interval 10 \
  -- --pack /models/pack-iq3-xxs \
     --native /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
     --ple-gguf /models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf \
     --expert-profile /models/pack-iq3-xxs/expert-profile.bin \
     --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp /models/mtp \
     --max-context 65536 --kv int8 --ple-io ram --pool-workers 15 --kv-resident 32768
```


**Tencent Hy4-Flash** uses Strata’s native SQ checkpoints and the shared Engram shard.
Build the CUDA or Apple Silicon Metal runner with `make hy4`. The front end reads the vocabulary
and chat template from the text checkpoint. [Build, serving and oracle comparison](docs/HY4.md).

**Inkling 2 Mini** runs with Project Maya’s CUDA engine on Linux x86-64 (Ampere or newer) and Strata’s native Metal engine on Apple Silicon.

On a Mac, put the SQ pack and its matching `tokenizer.json` in the same directory. The pack contains the chat template. The Metal engine can use the pack’s built-in DSpark drafter.

```bash
make inkling
PACK=/models/Inkling-2-Mini-SQ-20.strata
build-frontend/bin/unbiased-strata --engine strata-inkling -m "$PACK" --alias inkling-2-mini --port 8080 \
  -- --native "$PACK" --max-context 32768 --parallel 1 --draft auto
```

[Inkling SQ packs and tokenizer](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/tree/04996a1e2c45009b6a04f2af126cb6bdb2ba3587)

For an RTX 3090 or 3090 Ti (24 GB), build for compute capability 8.6 and point both processes at the same Unsloth GGUF.

```bash
make inkling CUDA_ARCHS=86
MODEL=/models/Inkling-2-Mini-UD-Q4_K_XL.gguf
IK2_KV=fp8 IK2_GATE_BF16=1 IK2_GATE_TILE=64 IK2_Q8_UNROLL=1 IK2_BATCH_PREFILL=1 \
  build/bin/unbiased-strata --engine strata-ik2 -m "$MODEL" --alias inkling-2-mini --port 8080 \
  -- --model "$MODEL" --max-context 32768
```

For image input, add `--mmproj /models/mmproj-BF16.gguf` before the `--` separator and send an
OpenAI `image_url` content part alongside the text in `/v1/chat/completions`. The front end encodes images on the CPU by default. On Apple Silicon, add `--mmproj-gpu` to encode them on Metal.
Set `"reasoning_effort":"none"` for a direct answer or choose a level
such as `"medium"` to receive `reasoning_content`. Streaming and function calls use the same endpoint.
For CUDA speculative decoding, append `--draft /models/mtp.safetensors` after the engine options, using the drafter
from Thinking Machines' Inkling-2-Mini checkpoint.
The drafter needs FP16 or FP8 K/V and every expert in VRAM; `--draft` with `IK2_KV=q4` or `q2` is refused at start.
To check a build on a CUDA card through the HTTP server (each K/V format, `--slots`, the drafter, the refused
combinations), run `python3 frontend/tests/ik2_real_engine.py build/bin/unbiased-strata build/bin/strata-ik2 "$MODEL" --draft /models/mtp.safetensors`.
To check tokenization, streamed responses, and tool-call round trips on a machine without CUDA, run
`make frontend` and `python3 frontend/tests/inkling_chat.py build-frontend/bin/unbiased-strata "$MODEL"`. Add the projector path as the last argument to test image input.
Inkling sampling supports temperature, top-p, min-p and a seed. Top-k defaults to the server setting. A value of zero uses the full candidate buffer (1,000 on CUDA and 128 on Metal). The HTTP API rejects logit bias and ignore-EOS on both backends. Repetition, frequency and presence penalties are available on Metal.

[A6000 and Debra correctness and performance measurements](bench/inkling/README.md) ·
[Engine source and model configuration](https://github.com/alesha-pro/maya-inkling-mini/blob/e819852f822479af783638a467bfdfe2ed6882ec/docs/INKLING2-MINI.md)

**DeepSeek-V4.1-Flash-1017, ISTA-DASLab IQ2_XXS** (`strata-dsv41`, Strata v0.2.4's third engine; the four shards,
the shared Engram file, Unsloth's DSpark drafter and a pack directory made from them): [docs/DEEPSEEK41.md](docs/DEEPSEEK41.md).

```
build/bin/unbiased-strata --engine build/bin/strata-dsv41 \
  -m /models/dsv41/IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00004.gguf \
  --host 127.0.0.1 --port 11434 --alias deepseek-v4.1-flash-1017-ista-iq2_xxs --sse-ping-interval 10 \
  --chat-template-file data/dsv41/chat_template-ista-1017.jinja --temp 1.0 --top-p 1.0 --min-p 0.0 --top-k 64 \
  -- --pack /models/dsv41/IQ2_XXS/maya-ds4 --max-context 131072 --dspark auto --gpus 0
```

### Preparing a Flash-Next pack

`strata-poly` reads a GGUF as it is. `strata` needs a pack directory and an MTP draft directory made once, offline
except for the draft download, with upstream's tools (`tools/requirements.txt`: numpy, regex; `gguf-py` comes from the
submodule). This is what upstream's installer ran. Re-run in this fork on 2026-10-20 on three hosts; the MTP directory
came out byte-identical each time, so it is published, with the commands and hashes, at
https://huggingface.co/robertkarl/UnbiasedStrataPacks: copy it instead of fetching and quantizing.

```
python tools/iq_pack.py --gguf <shard1> --out <pack>             # --compat-bf16 for Unsloth files
STRATA_SOURCE=huggingface python tools/mtp_fetch.py fetch --out <mtp>
python tools/mtp_pack.py --src <mtp> --experts q2_0 --out <mtp>/mtp-q2_0.gguf
python tools/mtp_rt.py --gguf <mtp>/mtp-q2_0.gguf --out <mtp>/rt
cp data/draft_vocab.bin <mtp>/rt/draft_vocab.bin
```

Model files themselves are downloaded on a machine with network access and copied to the inference box; the fork does
not fetch them. The files that have been served, with sizes and SHA-256, are in
[docs/MODEL-FILES.md](docs/MODEL-FILES.md).

## Measured

Each number came from a run directory with the command, the raw client output, the server log and the model files'
checksums; the per-run records were removed from the tree on 2026-10-19 and are in git history at commit 7551f138 (`git checkout 7551f138 -- bench/unbiased bench/results`). What stays in `bench/` is
reusable tooling only: upstream's `bench_vs_llama.py` and its corpus, the kernel probes, and `bench/correctness/`, the
teacher-forced harness of the correctness checks. Tokens per second, median of 3 runs. Upstream is PolyStrata v0.1.45-poly.1 with its Python
server, on the same card, the same files, the same client, back to back.

**Upstream versus this fork, RTX 3090, 2026-10-18** (the step-9 record, in history at 7551f138; the client is
upstream's `tools/strata_bench.py --runs 3 --long` plus a three-document sustained supplement):

| Model | Workload | upstream | fork |
| --- | --- | --- | --- |
| Flash-Next IQ3_XXS, 64K ctx | chat decode | 87.1 | 103.1 |
| | sustained decode, 512 tokens | 105.1 | 119.1 |
| | prefill 4K / 16K / 32K | 1924 / 2342 / 2393 | 2065 / 2531 / 2616 |
| | agent turn decode | 110.6 | 116.8 |
| Qwen3.6 UD-Q3_K_M, 32K ctx | chat decode | 220.8 | 213.5 |
| | sustained decode, 512 tokens | 207.6 | 200.0 |
| | prefill 4K / 16K | 3652 / 3570 | 3822 / 3486 |
| | agent turn decode | 194.0 | 186.9 |

Flash-Next: the fork is ahead on every workload. Qwen3.6: decode is within the run-to-run range; 16K prefill is 2.3 %
slower with non-overlapping ranges and is recorded as an open finding. The two engines were built separately in the
two trees, so an engine-build difference is not excluded.

**pi on a fixed coding task** (pi 0.85.1, Flash-Next on the 3090, three runs a side, `…-step9/row3/`): every run
completed the task. Generated tokens per wall-clock second, the whole run: upstream 72.1, fork 76.6 (medians); the raw
wall times (36.3 vs 44.7 s) follow the length of each sampled trajectory.

**Short-prompt decode through the fork, first end-to-end runs** (`…-step6/`, 2026-10-17; ranges over the smoke
requests, not medians of a benchmark):

| Model | RTX 3090 | RTX A6000 |
| --- | --- | --- |
| Qwen3.6 UD-Q3_K_M | 211 to 227 | 214 to 235 |
| Qwen3.6 UD-IQ4_XS | 205 to 245 | 207 to 215 |

Greedy answers to the same prompt were identical on the two boxes and identical to upstream on the pod for both
Flash-Next and Qwen3.6 (text and token count). Against llama.cpp at the pinned commit (PLAN.md step 12,
harness `bench/correctness/`, record in history at 7551f138, 2026-10-18 on the A6000): teacher-forced on 16 sequences per model, both engines' per-step
distributions are as close to llama.cpp's GPU run as llama.cpp's own CPU run is (mean KL 0.6 to 1.2x that spread on every
set and arm), and the greedy token agrees at every position with a 0.5-nat margin except a handful of near ties per arm
(Qwen3.6: 4 of 2,700; Flash-Next: 0 to 4 of about 2,880 depending on the arm). The findings, each with a ticket, are in
that directory's README: upstream's own `poly_expert_parity` exceeds its bound on one expert; speculation is not bitwise
inert above 4-token windows (it passes the KL gate); `strata`'s bits depend on the free VRAM at start when not every
expert fits the card. Extended 2026-10-19 to DeepSeek V4 Flash UD-IQ2_XXS and GLM 5.3 Flash 3.0bit on a 2x RTX PRO 6000 pod (section 8 of that record): T2 holds on every set and arm, 0.69 to 1.13x llama.cpp's own CPU-vs-GPU spread; a handful of 0.5-nat-margin flips per model where both llama.cpp runs agree (USTRAT-10); on GLM the draft block's VRAM moves 52 experts to the CPU, so its answers are not bitwise the no-draft ones (USTRAT-9); and llama.cpp master's CPU run differs from the pinned commit's by as much as the engine does, so the DeepSeek numbers are against 3cf03257 specifically (USTRAT-11).

**Model acceptance (PLAN.md step 13, 2026-10-19).** A coding agent (pi 0.85.1, in a container with tools, sampled as
the model card asks) completed four work items through the fork's server with every served model: a Markdown
table-of-contents CLI with tests, an HTTP key-value store with persistence, three planted bugs, and a browser
Minesweeper that a headless browser can play; Minesweeper again at temperature 1.0. Flash-Next IQ3_XXS and Qwen3.6
UD-Q3_K_M on an RTX 3090 and Qwen3.6 UD-IQ4_XS on the A6000 pass as is (the IQ4_XS temperature-1.0 page threw a
`ReferenceError` of the agent's own making); DeepSeek V4 Flash UD-IQ2_XXS and GLM 5.3 Flash 3.0bit on a B200 pass
after the two fixes under "Known limits" (argument order; GLM's architecture name in the vocabulary load). The
API-only checks (`frontend/tests/acceptance-real-engine.sh`) hold decode and prompt reading within 15 % of step 9 on
the 3090 (Flash-Next with the installer's `--pool-workers 15`; 24 costs 14 %) and record the first B200 figures
(72 and 74 tok/s decode on one card). Record: the step-13 directory, in history at 7551f138. pi's compaction defaults (reserve 16K, keep the last 20K tokens) assume a window well above 64K: against a server at `--max-context 32768` a long pi session compacts to no effect and then sends `max_tokens: 1` ("Response was truncated before completion"); serve 128K or more to pi, or lower pi's `compaction` settings (USTRAT-8).


