//! Locked `EngineCore` public surface, `PolyEngineImpl`, and core data structures.

#[cfg(test)]
pub(crate) static CUDA_TEST_LOCK: Mutex<()> = Mutex::new(());

pub mod cache;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod cache_trace;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod draft;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod graph;
pub mod moe;
pub mod read;
pub mod route_trace;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod slots;
pub mod state;
pub mod step;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod vmm;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod vmm_sim;
pub use slots::{InFlight, SlotPinBuf, SlotTable};

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::{anyhow, bail, Context, Result};
use strata_cuda::runtime::{
    device_count, free, free_host, get_device, malloc, malloc_host, malloc_host_live, mem_get_info,
    memcpy_d2h_async_raw, memcpy_d2h_sync_raw, memcpy_h2d_async_raw, memcpy_h2d_sync_raw,
    memset_async_raw, set_device, set_device_flags, stream_create_nonblocking, stream_destroy,
    stream_synchronize, CudaEvent, CudaStreamRaw, OnCard, CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC,
};
use strata_cuda::vmm::{vmm_supported, MappedVmm};
use strata_cuda::{
    default_threads, stage_copy_streaming_available, CudaGraphExec, VmmRegion, VmmState,
};
use strata_gguf::{MetaValue, TensorInfo};
use strata_host::engine::HostImage;
use strata_host::{HostError, PolyEngine};
pub use strata_ple::loader::Want;
use strata_ple::{
    shape_of, DenseArena, DevTensor, Shards, StrataKernelsQuant, UploadSink, K_TAIL,
};

use crate::arch::{ArchKind, ArchModel};
pub use crate::kernels::{verify_kernels_runtime, RuntimeVerified};
use crate::kernels::{
    check_bool, check_rc, strata_cpu_expert_types_ok, strata_ggml_to_float,
    strata_native_q8_1_bytes, BlasCtx, MmqCtx, StrataBlasCtx, StrataLikeliest, WorkersCtx,
};

// ---- Constants ----

pub const K_TAIL_BYTES: usize = K_TAIL;
pub const K_STAGE_ROWS: usize = 32;
pub const K_MAX_USED: usize = 32;
pub const K_CPU_ROWS: usize = 8;
pub const K_SUM_ROWS: usize = 32;
pub const K_SLOTS: usize = 8;
pub const K_KV_GROW: i64 = 4096;
pub const K_KV_AHEAD: i64 = 1024;
pub const K_ARENA_PIECE: usize = 64 << 20;
pub const K_READ_BYTES: usize = 512 << 20;
pub const K_CHUNK_BYTES: usize = 64 << 20;
pub const K_SNAP_PLACES: usize = 3;
pub const K_WAY_FIRST: i32 = 3;
pub const K_WAY_AGAIN: i32 = 4;
pub const K_WAY_AGAIN_MOST: i32 = 64;
pub const K_WAY_WEIGHT: f64 = 0.125;
pub const K_WAY_BEHIND: f64 = 0.5;
pub const K_SWAP_HALF: f32 = 128.0;
pub const K_SWAP_MIN: f32 = 2.0;

pub const SWAP_FREE: u8 = 0;
pub const SWAP_ASKED: u8 = 1;
pub const SWAP_SENT: u8 = 2;

// ---- Locked Public Types ----

/// Attention cache storage format: `Fp16` (default) or quantized (`Q8_0`, `Q4_0`, `IQ4_NL`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFmt {
    #[default]
    Fp16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    IQ4Nl = 3,
}

impl KvFmt {
    #[inline]
    pub fn is_quant(self) -> bool {
        self != Self::Fp16
    }

    #[inline]
    pub fn kind(self) -> i32 {
        self as i32
    }

    #[inline]
    pub fn codes_bytes(self, elems: usize) -> usize {
        if self == Self::Q8_0 {
            elems
        } else {
            elems / 2
        }
    }

    pub fn from_i32(v: i32) -> Result<Self> {
        match v {
            0 => Ok(Self::Fp16),
            1 => Ok(Self::Q8_0),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::IQ4Nl),
            _ => bail!("unknown kv format code {v} (expected 0..=3)"),
        }
    }

    pub fn from_str_opt(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" | "0" => Ok(Self::Fp16),
            "q8_0" | "q8" | "1" => Ok(Self::Q8_0),
            "q4_0" | "q4" | "2" => Ok(Self::Q4_0),
            "iq4_nl" | "iq4nl" | "3" => Ok(Self::IQ4Nl),
            _ => bail!("unknown kv format '{s}' (use fp16, q8_0, q4_0, or iq4_nl)"),
        }
    }
}

/// Device tensor in VRAM in its GGUF form (`n_in` is the contiguous axis).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Dev {
    pub p: u64,
    pub dtype: u32,
    pub n_in: i32,
    pub n_out: i32,
}

impl Dev {
    #[inline]
    pub fn is_null(&self) -> bool {
        self.p == 0
    }
}

impl From<DevTensor> for Dev {
    fn from(t: DevTensor) -> Self {
        Self {
            p: t.ptr,
            dtype: t.dtype,
            n_in: t.n_in,
            n_out: t.n_out,
        }
    }
}

impl From<Dev> for DevTensor {
    fn from(d: Dev) -> Self {
        Self {
            ptr: d.p,
            dtype: d.dtype,
            n_in: d.n_in,
            n_out: d.n_out,
        }
    }
}

/// Owned tensor descriptor returned by `EngineCore::tensor()` so callers can inspect shape/dtype
/// and pass into `EngineCore::upload()` without holding an immutable borrow across `&mut self`.
#[derive(Debug, Clone)]
pub struct TensorRef {
    pub is_dg: bool,
    pub info: TensorInfo,
}

impl TensorRef {
    pub fn name(&self) -> &str {
        &self.info.name
    }

    pub fn shape(&self) -> &[u64] {
        &self.info.shape
    }

    pub fn dtype_id(&self) -> u32 {
        self.info.dtype_id
    }

    pub fn elements(&self) -> u64 {
        self.info.elements()
    }
}

/// Phase 4.3/4.4 speculative draft step timing breakdown recorded when `STRATA_PHASE43_TRACE=1`.
#[derive(Clone, Copy, Debug, Default)]
pub struct DraftTimingSample {
    /// Total CUDA stream elapsed time (`ev_draft_t0` -> `ev_draft_t1`) in milliseconds.
    pub stream_elapsed_ms: f32,
    /// Host embedding lookup duration (`core.input(...)`) in milliseconds.
    pub host_embed_ms: f32,
    /// Host-to-device staging transfer time on the CUDA stream in milliseconds.
    pub h2d_ms: f32,
    /// Device compute / graph execution time on the CUDA stream in milliseconds.
    pub kernel_ms: f32,
    /// Wall-clock end-to-end `draft()` call duration in milliseconds.
    pub end_to_end_ms: f32,
    /// True if satisfied by cached speculative lookahead (`draft_cached`).
    pub cached: bool,
}

/// Engine configuration matching `strata::poly::Options` in `src/poly/engine.hpp`.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub model: String,
    pub max_context: i32,
    pub threads: i32,
    pub vram_reserve_mib: i32,
    pub profile: String,
    pub gpu_experts: bool,
    pub dump: bool,
    pub prompt_batch: i32,
    pub stage_mib: i32,
    pub stage_read_mib: i32,
    pub stage_ahead: i32,
    pub cpu_share: f32,
    pub stage_rows: i32,
    pub stage_overlap: bool,
    pub mmq_tab: bool,
    pub expert_swaps: i32,
    pub stay_near: bool,
    pub graphs: bool,
    pub kv_grow: bool,
    pub kv_format: KvFmt,
    pub window: i32,
    pub draft: bool,
    pub draft_vocab: i32,
    pub draft_head_q4: bool,
    pub draft_vocab_file: String,
    pub draft_model: String,
    pub tail_skip: i32,
    pub layer_split: String,
    pub batch: i32,
    pub loop_count: i32,
    pub freeze_experts: bool,
    pub card_picks: i32,
    pub halves: i32,
    pub stream_stage: i32,
    pub vram_cap_mib: i32,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            model: String::new(),
            max_context: 8192,
            threads: 0,
            vram_reserve_mib: -1,
            profile: String::new(),
            gpu_experts: true,
            dump: false,
            prompt_batch: 1024,
            stage_mib: 0,
            stage_read_mib: -1,
            stage_ahead: 1024,
            cpu_share: -1.0,
            stage_rows: 32,
            stage_overlap: false,
            mmq_tab: false,
            expert_swaps: 64,
            stay_near: true,
            graphs: true,
            kv_grow: true,
            kv_format: KvFmt::Fp16,
            window: 0,
            draft: true,
            draft_vocab: -1,
            draft_head_q4: false,
            draft_vocab_file: String::new(),
            draft_model: String::new(),
            tail_skip: 0,
            layer_split: String::new(),
            batch: 0,
            loop_count: 0,
            freeze_experts: false,
            card_picks: -1,
            halves: -1,
            stream_stage: -1,
            vram_cap_mib: -1,
        }
    }
}

impl EngineOptions {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }

    /// Apply a CLI or C-ABI option key/value pair into `self`, matching `apply_option_kv()` in `engine.cpp`.
    pub fn apply_option_kv(&mut self, key: &str, val: &str) -> Result<()> {
        let mut k = key.trim().to_ascii_lowercase();
        if let Some(stripped) = k.strip_prefix("--") {
            k = stripped.to_string();
        }
        k = k.replace('-', "_");

        let parse_int = |v: &str| -> Result<i32> {
            v.trim()
                .parse::<i32>()
                .map_err(|_| anyhow!("invalid integer value '{v}' for option {key}"))
        };
        let parse_bool = |v: &str| -> Result<bool> {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Ok(true),
                "0" | "false" | "no" | "off" => Ok(false),
                _ => bail!("invalid boolean value '{v}' for option {key}"),
            }
        };
        let parse_tristate = |v: &str| -> Result<i32> {
            if let Ok(iv) = v.trim().parse::<i32>() {
                if (-1..=1).contains(&iv) {
                    return Ok(iv);
                }
                bail!("invalid tristate value '{v}' for option {key} (use -1, 0, or 1)");
            }
            Ok(i32::from(parse_bool(v)?))
        };

        match k.as_str() {
            "model" => self.model = val.to_string(),
            "profile" | "expert_profile" => self.profile = val.to_string(),
            "draft_model" => self.draft_model = val.to_string(),
            "draft_vocab_file" => self.draft_vocab_file = val.to_string(),
            "layer_split" => self.layer_split = val.to_string(),
            "max_context" => self.max_context = parse_int(val)?,
            "threads" => self.threads = parse_int(val)?,
            "vram_reserve_mib" => self.vram_reserve_mib = parse_int(val)?,
            "prompt_batch" => self.prompt_batch = parse_int(val)?,
            "stage_mib" => self.stage_mib = parse_int(val)?,
            "stage_read_mib" => self.stage_read_mib = parse_int(val)?,
            "stage_ahead" => self.stage_ahead = parse_int(val)?,
            "stage_rows" => self.stage_rows = parse_int(val)?,
            "expert_swaps" => self.expert_swaps = parse_int(val)?,
            "window" => self.window = parse_int(val)?,
            "draft_vocab" => self.draft_vocab = parse_int(val)?,
            "tail_skip" => self.tail_skip = parse_int(val)?,
            "batch" | "slots" => self.batch = parse_int(val)?,
            "loop_count" => self.loop_count = parse_int(val)?,
            "cpu_share" => {
                let f = val
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| anyhow!("invalid float value '{val}' for option {key}"))?;
                if !f.is_finite() {
                    bail!("invalid float value '{val}' for option {key}");
                }
                self.cpu_share = f;
            }
            "gpu_experts" => self.gpu_experts = parse_bool(val)?,
            "no_gpu_experts" => self.gpu_experts = !parse_bool(val)?,
            "dump" | "dump_layers" => self.dump = parse_bool(val)?,
            "stage_overlap" => self.stage_overlap = parse_bool(val)?,
            "mmq_tab" => self.mmq_tab = parse_bool(val)?,
            "stay_near" => self.stay_near = parse_bool(val)?,
            "any_node" => self.stay_near = !parse_bool(val)?,
            "graphs" => self.graphs = parse_bool(val)?,
            "no_graphs" => self.graphs = !parse_bool(val)?,
            "kv_grow" => self.kv_grow = parse_bool(val)?,
            "kv_whole" => self.kv_grow = !parse_bool(val)?,
            "draft" => self.draft = parse_bool(val)?,
            "no_draft" => self.draft = !parse_bool(val)?,
            "draft_head_q4" => self.draft_head_q4 = parse_bool(val)?,
            "freeze_experts" => self.freeze_experts = parse_bool(val)?,
            "kv" | "kv_format" => self.kv_format = KvFmt::from_str_opt(val)?,
            "card_picks" => self.card_picks = parse_tristate(val)?,
            "halves" => self.halves = parse_tristate(val)?,
            "stream_stage" => self.stream_stage = parse_tristate(val)?,
            "vram_cap_mib" => {
                let cap = parse_int(val)?;
                if cap < -1 {
                    bail!("invalid vram_cap_mib value '{val}' (must be >= -1)");
                }
                self.vram_cap_mib = cap;
            }
            _ => bail!("unknown option: {key}"),
        }
        Ok(())
    }
}

/// Execution telemetry matching `strata::poly::Stats`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub tokens: i64,
    pub gpu_experts: i64,
    pub cpu_experts: i64,
    pub batch_cached: i64,
    pub batch_staged: i64,
    pub staged_experts: i64,
    pub swapped_experts: i64,
    pub tail_experts: i64,
    pub cpu_ms: f64,
    pub route_wait_ms: f64,
}

/// Vision patch grid placed at row `at` of a sequence.
#[derive(Debug, Clone)]
pub struct Image {
    pub at: i64,
    pub n: i32,
    pub nx: i32,
    pub rows: Vec<f32>,
}

/// Per-row sequence and position descriptor during batched `step()`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Row {
    pub seq: usize,
    pub pos: i64,
}

/// Per-layer state shared across all 7 model architectures.
pub struct Layer {
    pub moe: bool,
    pub mmq: bool,
    pub tab: bool,
    pub fixed: bool,
    pub attn_norm: Dev,
    pub ffn_norm: Dev,
    // MoE
    pub gate_inp: Dev,
    pub sh_gate: Dev,
    pub sh_up: Dev,
    pub sh_down: Dev,
    pub exp_gate: *const u8,
    pub exp_up: *const u8,
    pub exp_down: *const u8,
    pub gu_type: u32,
    pub d_type: u32,
    pub gu_bytes: usize,
    pub d_bytes: usize,
    pub gu_stride: usize,
    pub slot: Vec<u64>,
    pub slot_bytes: usize,
    pub ahead: Vec<i32>,
    pub trade: i32,
    pub card: i8,
    pub full_cached: bool,
    // Recorded CUDA graph handles
    pub heads: Vec<Option<CudaGraphExec>>,
    pub shared: Vec<Option<CudaGraphExec>>,
    pub tail: Vec<Option<CudaGraphExec>>,
    pub card_moe: Vec<Option<CudaGraphExec>>,
    pub rows_heads: BTreeMap<Vec<i32>, CudaGraphExec>,
}

// SAFETY: `exp_gate`/`exp_up`/`exp_down` point into immutable memory-mapped GGUF shards owned by `EngineCore`.
unsafe impl Send for Layer {}

impl Default for Layer {
    fn default() -> Self {
        Self {
            moe: false,
            mmq: false,
            tab: false,
            fixed: false,
            attn_norm: Dev::default(),
            ffn_norm: Dev::default(),
            gate_inp: Dev::default(),
            sh_gate: Dev::default(),
            sh_up: Dev::default(),
            sh_down: Dev::default(),
            exp_gate: std::ptr::null(),
            exp_up: std::ptr::null(),
            exp_down: std::ptr::null(),
            gu_type: 0,
            d_type: 0,
            gu_bytes: 0,
            d_bytes: 0,
            gu_stride: 0,
            slot: Vec::new(),
            slot_bytes: 0,
            ahead: Vec::new(),
            trade: -1,
            card: -1,
            full_cached: false,
            heads: Vec::new(),
            shared: Vec::new(),
            tail: Vec::new(),
            card_moe: Vec::new(),
            rows_heads: BTreeMap::new(),
        }
    }
}

/// One expert swap slot shared between the coordinator (`EngineCore`) and the `follower` upload thread.
///
/// Concurrency invariants (Wave 1 Audit):
/// - `at` transitions (`SWAP_FREE (0)` -> `SWAP_ASKED (1)` -> `SWAP_SENT (2)` -> `SWAP_FREE (0)`) MUST use
///   `Ordering::Acquire` on loads and `Ordering::Release` on stores.
/// - Coordinator sets `il`, `e`, `slot` while `at == SWAP_FREE`, then stores `SWAP_ASKED` (`Release`).
/// - Follower exclusively owns `pinned` and `slot` bytes while `at == SWAP_ASKED`, then records `done` on
///   `swap_st` and stores `SWAP_SENT` (`Release`).
/// - If follower encounters any error, it stores the message, sets `swap_error` (`Release`), and exits.
pub struct SwapSlot {
    pub at: AtomicU8,
    pub il: AtomicUsize,
    pub e: AtomicUsize,
    pub slot: AtomicU64,
    pub pinned: *mut u8,
    pub done: CudaEvent,
}

unsafe impl Send for SwapSlot {}
unsafe impl Sync for SwapSlot {}

impl Default for SwapSlot {
    fn default() -> Self {
        Self {
            at: AtomicU8::new(SWAP_FREE),
            il: AtomicUsize::new(0),
            e: AtomicUsize::new(0),
            slot: AtomicU64::new(0),
            pinned: std::ptr::null_mut(),
            done: CudaEvent::empty(),
        }
    }
}

/// VMM-backed KV allocation with per-`per`-row granularity.
pub struct KvMap {
    pub vmm: MappedVmm,
    pub bytes: usize,
    pub per: i32,
}

/// Per-sequence buffer record (used for `kv_alloc`/`seq_alloc` replay on `bind()`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SeqBuf {
    pub p: u64,
    pub bytes: usize,
    pub per: i32,
}

/// Parked state for an inactive sequence (`bind()`).
pub struct Seq {
    pub pos: i64,
    pub kv_rows: i64,
    pub kv_reach: i64,
    pub ahead_pos: i64,
    pub ahead_tok: i32,
    pub state: u64,
    pub kv: Vec<KvMap>,
    pub bufs: Vec<SeqBuf>,
    pub images: Vec<Image>,
    pub heads: Vec<Vec<Option<CudaGraphExec>>>,
    pub passes: BTreeMap<Vec<i32>, CudaGraphExec>,
    pub tail: Option<CudaGraphExec>,
    pub tail_picks: Option<CudaGraphExec>,
}

impl Default for Seq {
    fn default() -> Self {
        Self {
            pos: 0,
            kv_rows: 0,
            kv_reach: 0,
            ahead_pos: -1,
            ahead_tok: 0,
            state: 0,
            kv: Vec::new(),
            bufs: Vec::new(),
            images: Vec::new(),
            heads: Vec::new(),
            passes: BTreeMap::new(),
            tail: None,
            tail_picks: None,
        }
    }
}

/// Cached opt-in flag for Phase 4.3 diagnostic trace counters (`STRATA_POLY_PHASE43_TRACE`).
#[inline]
pub fn phase43_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("STRATA_POLY_PHASE43_TRACE")
            .map(|v| !v.is_empty() && !v.starts_with('0'))
            .unwrap_or(false)
    })
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Way {
    pub ms: f64,
    pub n: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct Call {
    pub at: i32,
    pub m: i32,
    pub mark: i32,
}

impl Default for Call {
    fn default() -> Self {
        Self {
            at: 0,
            m: 0,
            mark: -1,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RunSpan {
    pub c: i32,
    pub j: i32,
    pub m: i32,
    pub most: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct SwapPick {
    pub il: isize,
    pub e: usize,
    pub recent: f32,
    pub prior: i64,
}

impl Default for SwapPick {
    fn default() -> Self {
        Self {
            il: -1,
            e: 0,
            recent: 0.0,
            prior: 0,
        }
    }
}

/// Sticky failure state entered after an unrecoverable CUDA fault (`700`/`719`/`802`, etc.)
/// or partial VMM/slot teardown from which the engine cannot safely resume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Poisoned {
    reason: String,
    code: Option<i32>,
}

impl Poisoned {
    pub fn reason(&self) -> &str {
        &self.reason
    }

    pub fn code(&self) -> Option<i32> {
        self.code
    }
}

impl std::fmt::Display for Poisoned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(code) = self.code {
            write!(f, "engine poisoned (CUDA code {code}): {}", self.reason)
        } else {
            write!(f, "engine poisoned: {}", self.reason)
        }
    }
}

impl std::error::Error for Poisoned {}

/// Extracts a sticky CUDA error code (`700`/`719`/`802`, etc.) from an error chain if present.
pub fn sticky_cuda_code(err: &anyhow::Error) -> Option<i32> {
    for cause in err.chain() {
        if let Some(ce) = cause.downcast_ref::<strata_cuda::CudaError>() {
            if ce.is_sticky() {
                return match ce {
                    strata_cuda::CudaError::Runtime { code, .. }
                    | strata_cuda::CudaError::Driver { code, .. } => Some(*code),
                    _ => Some(700),
                };
            }
        }
        let lower = cause.to_string().to_ascii_lowercase();
        if lower.contains("illegal memory access")
            || lower.contains("illegal address")
            || lower.contains("cuda_error_illegal_address")
            || lower.contains("(code 700)")
        {
            return Some(strata_cuda::runtime::CUDA_ERROR_ILLEGAL_ADDRESS);
        }
        if lower.contains("unspecified launch failure")
            || lower.contains("cuda_error_launch_failure")
            || lower.contains("(code 719)")
        {
            return Some(strata_cuda::runtime::CUDA_ERROR_LAUNCH_FAILURE);
        }
        if lower.contains("system not ready")
            || lower.contains("cuda_error_system_not_ready")
            || lower.contains("(code 802)")
        {
            return Some(strata_cuda::runtime::CUDA_ERROR_SYSTEM_NOT_READY);
        }
        if lower.contains("misaligned address")
            || lower.contains("illegal instruction")
            || lower.contains("device-side assert")
        {
            return Some(strata_cuda::runtime::CUDA_ERROR_ILLEGAL_ADDRESS);
        }
    }
    None
}

// ---- EngineCore ----

pub struct EngineCore {
    pub opt: EngineOptions,
    pub gg: Shards,
    pub dg: Option<Shards>,
    pub block_is_dg: bool,
    pub lo: usize,
    pub hi: usize,
    pub end: isize,
    pub split: bool,
    pub device: i32,
    pub grain: usize,
    pub vmm: bool,

    pub n_embd: usize,
    pub n_layer: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_moe: usize,
    pub rows: usize,
    pub buf_rows: usize,
    pub read_rows: usize,
    pub rms_eps: f32,
    pub gelu: bool,
    pub swiglu_q8: bool,
    pub in_card_moe: bool,
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
    pub layers: Vec<Layer>,
    pub out_norm: Dev,
    pub output: Dev,
    pub draft: bool,
    pub block_layer: bool,
    pub d_proj: Dev,
    pub d_enorm: Dev,
    pub d_hnorm: Dev,
    pub d_head: Dev,

    pub pos: i64,
    pub state: u64,
    pub state_n: usize,
    pub rec_n: usize,
    pub hn: u64,

    pub st: CudaStreamRaw,
    pub blas: *mut StrataBlasCtx,
    pub blas_guard: Option<BlasCtx>,
    pub mmq: Option<MmqCtx>,
    pub at_dev: u64,
    pub h_at: *mut i64,
    pub recording: bool,
    pub recorded: bool,
    pub vmm_gen: u64,
    pub vmm_state: VmmState,
    pub poisoned: Option<Poisoned>,
    sticky_fault: AtomicI32,
    pub phase43_trace: bool,
    pub graph_records_total: u64,
    pub graph_record_ms_total: f64,
    pub graph_records_by_site: [u64; 8],
    pub vmm_gen_bumps_by_site: [u64; 6],
    pub p2_partial_calls: u64,
    pub p2_partial_zero_miss: u64,
    pub p2_partial_call_miss_hist: [u64; 10],
    pub p2_partial_tok_rows: u64,
    pub p2_partial_tok_miss_hist: [u64; 10],
    pub env_halves: i32,
    pub rows_of: Option<Vec<Row>>,

    // Device scratch pointers (byte addresses)
    pub r: u64,
    pub cur: u64,
    pub xn: u64,
    pub ao: u64,
    pub fo: u64,
    pub g: u64,
    pub u: u64,
    pub h: u64,
    pub d: u64,
    pub rl: u64,
    pub xq: u64,
    pub q8: u64,
    pub snap: u64,
    pub snap_places: usize,
    pub snap_at: u64,
    pub snap_bits: u32,

    // Additional engine state used by core/* and arch/*
    pub streams_count: usize,
    pub guess_vocab_cached: usize,
    pub meta_alias_fn: Option<fn(&str) -> Option<&'static [&'static str]>>,
    pub tensor_alias_fn: Option<fn(&str) -> Option<&'static [&'static str]>>,
    pub(crate) loop_meta: (bool, usize, usize, usize),
    pub(crate) route_pool: Option<rayon::ThreadPool>,
    pub(crate) stage_pool: Option<rayon::ThreadPool>,

    pub workers: Option<Arc<WorkersCtx>>,
    pub stagers: Option<Arc<WorkersCtx>>,
    pub next: Option<Box<PolyEngineImpl>>,
    pub node: i32,
    pub node_share: f64,
    pub pass: u64,
    pub pass_at: i64,
    pub h_pass: *mut f32,
    pub h_pass_rows: usize,
    pub read_draft_calls: i64,

    pub mapper: Option<JoinHandle<()>>,
    pub map_quit: Arc<AtomicBool>,

    pub freeze_experts: bool,
    pub freeze_experts_asked: bool,

    pub ev: usize,
    pub ev_row: [CudaEvent; 8],
    pub ev_stage: [CudaEvent; 2],
    pub ev_ahead: CudaEvent,
    pub ev_free: CudaEvent,
    pub ev_in: [CudaEvent; 2],
    pub ev_out: [CudaEvent; 2],
    pub ev_hr: CudaEvent,
    /// Event fence recorded on `st` before `follow()` trades an evicted slot so `swap_st` never overwrites
    /// a slot still being read by kernels on `st` (Wave 1 Audit Condition #2).
    pub follow_fence: CudaEvent,

    pub swap_st: CudaStreamRaw,
    pub up: CudaStreamRaw,
    pub rs: CudaStreamRaw,

    pub dev_allocs: Vec<u64>,
    pub host_allocs: Vec<*mut u8>,
    pub passes: BTreeMap<Vec<i32>, CudaGraphExec>,
    pub tail: Option<CudaGraphExec>,
    pub tail_picks: Option<CudaGraphExec>,

    pub tok_embd: *const u8,
    pub tok_row: usize,
    pub tok_type: u32,

    pub dense_arena: DenseArena,
    pub dense: u64,
    pub dense_bytes: usize,
    pub dense_at: usize,
    pub exp: u64,
    pub exp_at: usize,
    pub arena: MappedVmm,
    pub kv: Vec<KvMap>,
    pub kv_rows: i64,
    pub kv_reach: i64,

    pub seqs: Vec<Seq>,
    pub bound: usize,
    pub bufs: Vec<SeqBuf>,
    pub again: Option<usize>,

    pub budget: usize,
    pub asked_reserve_mib: i32,
    pub reserve_mib: i32,
    pub ram_tight: bool,
    pub minds: i32,
    pub full_cached: usize,
    pub full_bytes: usize,
    pub cached: usize,

    pub scratch: u64,
    pub scratch_at: usize,
    pub h_guess: *mut StrataLikeliest,
    pub win_tok: [i32; 8],
    pub ahead_pos: i64,
    pub ahead_tok: i32,
    pub windowed: bool,
    pub win: usize,
    pub last_window_t: usize,

    pub way: [[Way; 9]; 2],
    pub way_calls: [i32; 9],
    pub way_backoff: [i32; 9],
    pub halves: bool,
    pub win_miss_ema: f64,
    pub halves_gated: bool,

    pub logits_dev: u64,
    pub h_logits: *mut f32,
    pub wlogits: u64,
    pub h_wlogits: *mut f32,
    pub d_picks: *mut StrataLikeliest,
    pub h_picks: *mut StrataLikeliest,
    pub h_picks_len: usize,
    pub eval_picks: bool,
    pub logits_stale: bool,

    pub wf: u64,
    pub bf16_max: usize,
    pub h_r: *mut f32,
    pub h_rl: *mut f32,
    pub h_x: *mut f32,
    pub h_cpu: *mut f32,

    // Batch MoE & staging
    pub gu: u64,
    pub hx: u64,
    pub dx: u64,
    pub mq: u64,
    pub mq2: u64,
    pub mqx: u64,
    pub tab_dev: u64,
    pub h_tab: *mut i32,
    pub iota: u64,
    pub d_ids: u64,
    pub d_wts: u64,
    pub h_ids: *mut i32,
    pub slots: SlotTable,
    pub d_grp: u64,
    pub ev_draft_t0: CudaEvent,
    pub ev_draft_t1: CudaEvent,
    pub ev_draft_h2d_t0: CudaEvent,
    pub ev_draft_h2d_t1: CudaEvent,
    pub ev_draft_kern_t0: CudaEvent,
    pub draft_trace_active: bool,
    pub draft_embed_ms_cur: f32,
    pub draft_has_h2d_split: bool,
    pub draft_has_kern_split: bool,
    pub last_draft_timing: Option<DraftTimingSample>,

    // Doorbell partial-layer routing state (`STRATA_QWEN4_BELL=1` / `STRATA_POLY_BELL_MULTI=1`)
    pub d_zslots: u64,
    pub zero_slot: u64,
    pub h_bell: *mut crate::kernels::StrataExpertBell,
    pub d_bell_seq: u64,
    pub d_use: u64,
    pub h_use: Vec<i32>,
    pub ev_bell: CudaEvent,
    pub bells_model: bool,
    pub bell_early_ring: bool,
    pub bell_multi: bool,
    pub bell: bool,
    pub bell_counts: bool,
    pub bell_pending: bool,
    pub bell_seen: u32,

    pub stage: u64,
    pub stage_map: MappedVmm,
    pub stage_narrow: usize,
    pub stage_wide: usize,
    pub stage_cut: usize,
    pub stage_lent: bool,
    pub prompt_map: MappedVmm,
    pub prompt_bytes: usize,
    pub mq_bytes: usize,
    pub mq2_bytes: usize,
    pub mqx_bytes: usize,
    pub prompt_lends: bool,
    pub prompt_lent: bool,
    pub two_scratch: bool,
    pub prompt_scratch: bool,
    pub scratch_few: u64,
    pub scratch_batch: u64,
    pub h_stage: [*mut u8; 2],
    pub staged_il: isize,
    pub staged: Vec<i32>,
    pub ahead_ms: f64,
    pub route_ms: f64,
    pub shared_ahead: bool,
    pub stage_bytes: usize,
    pub chunk_bytes: usize,
    pub stage_turn: usize,

    pub calls: Vec<Call>,
    pub h_res: *mut f32,
    pub h_res_rows: usize,

    pub ids: Vec<i32>,
    pub count: Vec<i32>,
    pub first: Vec<i32>,
    pub group: Vec<i32>,
    pub round: Vec<i32>,
    pub round_row: Vec<i32>,
    pub route_tmp: Vec<f32>,
    pub runs: Vec<RunSpan>,
    pub tab_warned: bool,
    pub chan: Vec<i32>,
    pub sent: Vec<u8>,
    pub on_cpu: Vec<u8>,
    pub left_out: Vec<u8>,
    pub spare: Vec<i32>,
    pub host_experts: Vec<crate::kernels::StrataCpuExpert>,
    pub share: [f64; 5],

    // Dynamic swap coordinator (Wave 1 Audit Conditions #1–#4)
    pub swap_slots: Arc<Vec<SwapSlot>>,
    pub n_swap: usize,
    pub n_trade: usize,
    pub slot_max: usize,
    pub follower: Option<JoinHandle<()>>,
    pub swap_m: Arc<Mutex<bool>>,
    pub swap_cv: Arc<Condvar>,
    pub swap_quit: Arc<AtomicBool>,
    pub swap_error: Arc<AtomicBool>,
    pub swap_err_msg: Arc<Mutex<Option<String>>>,
    pub recent: Vec<f32>,
    pub coming: Vec<u8>,
    pub swap_in: Vec<SwapPick>,
    pub swap_out: Vec<SwapPick>,
    pub trade_at: Vec<usize>,

    pub tok: *const i32,
    pub images: Vec<Image>,
    pub images_set: u64,
    pub use_counts: Vec<i64>,
    pub prior_counts: Vec<i64>,
    pub stats: Stats,
}

unsafe impl Send for EngineCore {}

impl EngineCore {
    pub fn new(
        gg: Shards,
        dg: Option<Shards>,
        opt: EngineOptions,
        device: i32,
        _verified: RuntimeVerified,
    ) -> Self {
        Self {
            opt,
            gg,
            dg,
            block_is_dg: false,
            lo: 0,
            hi: 0,
            end: -1,
            split: false,
            device,
            grain: 0,
            vmm: false,
            n_embd: 0,
            n_layer: 0,
            n_vocab: 0,
            n_ff: 0,
            n_expert: 0,
            n_used: 0,
            n_ff_exp: 0,
            n_ff_shexp: 0,
            n_moe: 0,
            rows: 1,
            buf_rows: 1,
            read_rows: 1,
            rms_eps: 0.0,
            gelu: false,
            swiglu_q8: false,
            in_card_moe: false,
            clamp_exp: Vec::new(),
            clamp_shexp: Vec::new(),
            layers: Vec::new(),
            out_norm: Dev::default(),
            output: Dev::default(),
            draft: false,
            block_layer: false,
            d_proj: Dev::default(),
            d_enorm: Dev::default(),
            d_hnorm: Dev::default(),
            d_head: Dev::default(),
            pos: 0,
            state: 0,
            state_n: 0,
            rec_n: 0,
            hn: 0,
            st: std::ptr::null_mut(),
            blas: std::ptr::null_mut(),
            blas_guard: None,
            mmq: None,
            at_dev: 0,
            h_at: std::ptr::null_mut(),
            recording: false,
            recorded: false,
            vmm_gen: 1,
            vmm_state: VmmState::default(),
            poisoned: None,
            sticky_fault: AtomicI32::new(0),
            phase43_trace: phase43_trace_enabled(),
            graph_records_total: 0,
            graph_record_ms_total: 0.0,
            graph_records_by_site: [0; 8],
            vmm_gen_bumps_by_site: [0; 6],
            p2_partial_calls: 0,
            p2_partial_zero_miss: 0,
            p2_partial_call_miss_hist: [0; 10],
            p2_partial_tok_rows: 0,
            p2_partial_tok_miss_hist: [0; 10],
            env_halves: match std::env::var("STRATA_POLY_HALVES") {
                Ok(v) if !v.is_empty() => {
                    if v.starts_with('0') {
                        0
                    } else {
                        1
                    }
                }
                _ => -1,
            },
            rows_of: None,
            r: 0,
            cur: 0,
            xn: 0,
            ao: 0,
            fo: 0,
            g: 0,
            u: 0,
            h: 0,
            d: 0,
            rl: 0,
            xq: 0,
            q8: 0,
            snap: 0,
            snap_places: 0,
            snap_at: 0,
            snap_bits: 0,
            streams_count: 1,
            guess_vocab_cached: 0,
            meta_alias_fn: None,
            tensor_alias_fn: None,
            loop_meta: (false, 0, 0, 1),
            route_pool: None,
            stage_pool: None,
            workers: None,
            stagers: None,
            next: None,
            node: -1,
            node_share: 0.0,
            pass: 0,
            pass_at: 0,
            h_pass: std::ptr::null_mut(),
            h_pass_rows: 0,
            read_draft_calls: 0,
            mapper: None,
            map_quit: Arc::new(AtomicBool::new(false)),
            freeze_experts: false,
            freeze_experts_asked: false,
            ev: 0,
            ev_row: std::array::from_fn(|_| CudaEvent::empty()),
            ev_stage: [CudaEvent::empty(), CudaEvent::empty()],
            ev_ahead: CudaEvent::empty(),
            ev_free: CudaEvent::empty(),
            ev_in: [CudaEvent::empty(), CudaEvent::empty()],
            ev_out: [CudaEvent::empty(), CudaEvent::empty()],
            ev_hr: CudaEvent::empty(),
            follow_fence: CudaEvent::empty(),
            swap_st: std::ptr::null_mut(),
            up: std::ptr::null_mut(),
            rs: std::ptr::null_mut(),
            dev_allocs: Vec::new(),
            host_allocs: Vec::new(),
            passes: BTreeMap::new(),
            tail: None,
            tail_picks: None,
            tok_embd: std::ptr::null(),
            tok_row: 0,
            tok_type: 0,
            dense_arena: DenseArena::new(),
            dense: 0,
            dense_bytes: 0,
            dense_at: 0,
            exp: 0,
            exp_at: 0,
            arena: MappedVmm::new(device, 0),
            kv: Vec::new(),
            kv_rows: 0,
            kv_reach: 0,
            seqs: Vec::new(),
            bound: 0,
            bufs: Vec::new(),
            again: None,
            budget: 0,
            asked_reserve_mib: -1,
            reserve_mib: 0,
            ram_tight: false,
            minds: 0,
            full_cached: 0,
            full_bytes: 0,
            cached: 0,
            scratch: 0,
            scratch_at: 0,
            h_guess: std::ptr::null_mut(),
            win_tok: [0; 8],
            ahead_pos: -1,
            ahead_tok: 0,
            windowed: false,
            win: 0,
            last_window_t: 0,
            way: [[Way::default(); 9]; 2],
            way_calls: [0; 9],
            way_backoff: [0; 9],
            halves: false,
            win_miss_ema: -1.0,
            halves_gated: false,
            logits_dev: 0,
            h_logits: std::ptr::null_mut(),
            wlogits: 0,
            h_wlogits: std::ptr::null_mut(),
            d_picks: std::ptr::null_mut(),
            h_picks: std::ptr::null_mut(),
            h_picks_len: 0,
            eval_picks: false,
            logits_stale: false,
            wf: 0,
            bf16_max: 0,
            h_r: std::ptr::null_mut(),
            h_rl: std::ptr::null_mut(),
            h_x: std::ptr::null_mut(),
            h_cpu: std::ptr::null_mut(),
            gu: 0,
            hx: 0,
            dx: 0,
            mq: 0,
            mq2: 0,
            mqx: 0,
            tab_dev: 0,
            h_tab: std::ptr::null_mut(),
            iota: 0,
            d_ids: 0,
            d_wts: 0,
            h_ids: std::ptr::null_mut(),
            slots: SlotTable::new(),
            d_grp: 0,
            ev_draft_t0: CudaEvent::empty(),
            ev_draft_t1: CudaEvent::empty(),
            ev_draft_h2d_t0: CudaEvent::empty(),
            ev_draft_h2d_t1: CudaEvent::empty(),
            ev_draft_kern_t0: CudaEvent::empty(),
            draft_trace_active: false,
            draft_embed_ms_cur: 0.0,
            draft_has_h2d_split: false,
            draft_has_kern_split: false,
            last_draft_timing: None,
            d_zslots: 0,
            zero_slot: 0,
            h_bell: std::ptr::null_mut(),
            d_bell_seq: 0,
            d_use: 0,
            h_use: Vec::new(),
            ev_bell: CudaEvent::empty(),
            bells_model: false,
            bell_early_ring: false,
            bell_multi: false,
            bell: false,
            bell_counts: false,
            bell_pending: false,
            bell_seen: 0,
            stage: 0,
            stage_map: MappedVmm::new(device, 0),
            stage_narrow: 0,
            stage_wide: 0,
            stage_cut: 0,
            stage_lent: false,
            prompt_map: MappedVmm::new(device, 0),
            prompt_bytes: 0,
            mq_bytes: 0,
            mq2_bytes: 0,
            mqx_bytes: 0,
            prompt_lends: false,
            prompt_lent: false,
            two_scratch: false,
            prompt_scratch: false,
            scratch_few: 0,
            scratch_batch: 0,
            h_stage: [std::ptr::null_mut(); 2],
            staged_il: -1,
            staged: Vec::new(),
            ahead_ms: 0.0,
            route_ms: 0.0,
            shared_ahead: false,
            stage_bytes: 0,
            chunk_bytes: 0,
            stage_turn: 0,
            calls: Vec::new(),
            h_res: std::ptr::null_mut(),
            h_res_rows: 0,
            ids: Vec::new(),
            count: Vec::new(),
            first: Vec::new(),
            group: Vec::new(),
            round: Vec::new(),
            round_row: Vec::new(),
            route_tmp: Vec::new(),
            runs: Vec::new(),
            tab_warned: false,
            chan: Vec::new(),
            sent: Vec::new(),
            on_cpu: Vec::new(),
            left_out: Vec::new(),
            spare: Vec::new(),
            host_experts: Vec::new(),
            share: [0.25; 5],
            swap_slots: Arc::new(Vec::new()),
            n_swap: 0,
            n_trade: 0,
            slot_max: 0,
            follower: None,
            swap_m: Arc::new(Mutex::new(false)),
            swap_cv: Arc::new(Condvar::new()),
            swap_quit: Arc::new(AtomicBool::new(false)),
            swap_error: Arc::new(AtomicBool::new(false)),
            swap_err_msg: Arc::new(Mutex::new(None)),
            recent: Vec::new(),
            coming: Vec::new(),
            swap_in: Vec::new(),
            swap_out: Vec::new(),
            trade_at: Vec::new(),
            tok: std::ptr::null(),
            images: Vec::new(),
            images_set: 0,
            use_counts: Vec::new(),
            prior_counts: Vec::new(),
            stats: Stats::default(),
        }
    }

    #[inline]
    pub fn current_ev(&self) -> &CudaEvent {
        &self.ev_row[self.ev]
    }

    #[inline]
    pub fn runs(&self, il: usize) -> bool {
        il >= self.lo && (il < self.hi || self.hi == self.n_layer)
    }

    #[inline]
    pub fn all_cached(&self) -> bool {
        self.cached == self.n_moe * self.n_expert
    }

    #[inline]
    pub fn card_state_bytes(&self, extra_bytes: usize) -> usize {
        self.state_n * std::mem::size_of::<f32>() + extra_bytes
    }

    #[inline]
    pub fn draft_rows(&self) -> usize {
        self.draft_rows_for(self.guess_vocab_cached)
    }

    #[inline]
    pub fn draft_rows_for(&self, guess_vocab: usize) -> usize {
        let v = if self.opt.draft_vocab >= 0 {
            self.opt.draft_vocab as usize
        } else {
            guess_vocab
        };
        if v > 0 {
            v.min(self.n_vocab)
        } else {
            self.n_vocab
        }
    }

    pub fn card_picks_enabled(&self) -> bool {
        if self.opt.card_picks >= 0 {
            return self.opt.card_picks != 0;
        }
        std::env::var("STRATA_POLY_CARD_PICKS")
            .map(|v| v.is_empty() || !v.starts_with('0'))
            .unwrap_or(true)
    }

    pub fn stream_stage_on(&self) -> bool {
        if !stage_copy_streaming_available() {
            return false;
        }
        if self.opt.stream_stage >= 0 {
            return self.opt.stream_stage != 0;
        }
        std::env::var("STRATA_POLY_STREAM_STAGE")
            .map(|v| v.is_empty() || !v.starts_with('0'))
            .unwrap_or(true)
    }

    pub fn meta_u(&self, key: &str, fallback: i64) -> i64 {
        self.gg
            .get(key)
            .and_then(|v| v.as_i64())
            .unwrap_or(fallback)
    }

    pub fn meta_in(&self, use_dg: bool, key: &str) -> Option<&MetaValue> {
        let aliases = self.meta_alias_fn.and_then(|f| f(key));
        self.meta_in_alias(use_dg, key, aliases)
    }

    pub fn meta_in_alias(
        &self,
        use_dg: bool,
        key: &str,
        aliases: Option<&[&str]>,
    ) -> Option<&MetaValue> {
        let g = if use_dg {
            self.dg.as_ref()?
        } else {
            &self.gg
        };
        g.meta_alias(key, aliases)
    }

    pub fn shape_i(&self, key: &str) -> Result<i32> {
        let v = self.meta_in(false, key).ok_or_else(|| {
            let arch = self.gg.architecture().unwrap_or("unknown");
            anyhow!("the GGUF has no {arch}.{key}")
        })?;
        v.as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| anyhow!("GGUF metadata {key} is not an integer"))
    }

    pub fn shape_f(&self, key: &str) -> Result<f32> {
        let v = self.meta_in(false, key).ok_or_else(|| {
            let arch = self.gg.architecture().unwrap_or("unknown");
            anyhow!("the GGUF has no {arch}.{key}")
        })?;
        v.as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| anyhow!("GGUF metadata {key} is not a float"))
    }

    pub fn tensor(
        &self,
        il: Option<usize>,
        name: &str,
        aliases: Option<&[&str]>,
    ) -> Option<TensorRef> {
        let use_dg = self.block_is_dg && il.map_or(false, |i| i >= self.n_layer);
        let eff_aliases = aliases.or_else(|| self.tensor_alias_fn.and_then(|f| f(name)));
        if use_dg {
            return self.dg.as_ref().and_then(|dg| {
                dg.find_alias(il, name, eff_aliases).map(|info| TensorRef {
                    is_dg: true,
                    info: info.clone(),
                })
            });
        }
        self.gg.find_alias(il, name, eff_aliases).map(|info| TensorRef {
            is_dg: false,
            info: info.clone(),
        })
    }

    pub fn tensor_payload(&self, t: &TensorRef) -> Result<usize> {
        let g = if t.is_dg {
            self.dg.as_ref().unwrap_or(&self.gg)
        } else {
            &self.gg
        };
        let info = g
            .find(&t.info.name)
            .ok_or_else(|| anyhow!("tensor {} not found in shards", t.info.name))?;
        Ok(g.payload(info)?)
    }

    pub fn tensor_data(&self, t: &TensorRef) -> Result<&[u8]> {
        let g = if t.is_dg {
            self.dg.as_ref().unwrap_or(&self.gg)
        } else {
            &self.gg
        };
        let info = g
            .find(&t.info.name)
            .ok_or_else(|| anyhow!("tensor {} not found in shards", t.info.name))?;
        Ok(g.tensor_data(info)?)
    }

    pub fn upload(
        &mut self,
        t: Option<TensorRef>,
        name: &str,
        n_in: i64,
        n_out: i64,
        want: Want,
        fix: Option<fn(f32) -> f32>,
    ) -> Result<Dev> {
        let Some(tr) = t else {
            bail!("the GGUF has no tensor {name}");
        };
        let shards = if tr.is_dg {
            self.dg.as_ref().unwrap_or(&self.gg)
        } else {
            &self.gg
        };
        let info = shards
            .find(&tr.info.name)
            .ok_or_else(|| anyhow!("the GGUF has no tensor {name}"))?;
        let mut sink = RawStreamSink(self.st);
        let dev = self.dense_arena.upload(
            shards,
            Some(info),
            name,
            n_in,
            n_out,
            want,
            fix,
            &StrataKernelsQuant,
            &mut sink,
        )?;
        self.dense_at = self.dense_arena.dense_at;
        self.bf16_max = self.dense_arena.bf16_max;
        Ok(dev.into())
    }

    pub fn load_shape(&mut self) -> Result<()> {
        let nextn = self
            .meta_in(false, "nextn_predict_layers")
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32;
        self.n_layer = usize::try_from(self.shape_i("block_count")? - nextn)
            .map_err(|_| anyhow!("unsupported model: negative block_count"))?;
        let probe = format!("blk.{}.nextn.eh_proj.weight", self.n_layer);
        if self.opt.draft && self.opt.window != 1 {
            if self.dg.as_ref().and_then(|d| d.find(&probe)).is_some() {
                self.block_is_dg = true;
            } else if nextn == 1 && self.gg.find(&probe).is_some() {
                self.block_is_dg = false;
            } else if self.dg.is_some() {
                bail!(
                    "{} has no block that guesses ahead for this model: no tensor {probe}",
                    self.opt.draft_model
                );
            }
        }
        let has_probe = if self.block_is_dg {
            self.dg.as_ref().and_then(|d| d.find(&probe)).is_some()
        } else {
            self.opt.draft && self.opt.window != 1 && nextn == 1 && self.gg.find(&probe).is_some()
        };
        self.draft = has_probe
            && self
                .tensor(Some(self.n_layer), "nextn.embed_tokens.weight", None)
                .is_none()
            && self
                .tensor(Some(self.n_layer), "nextn.shared_head_head.weight", None)
                .is_none();
        if !self.draft {
            self.block_is_dg = false;
        }
        self.block_layer = self.draft;
        self.n_embd = usize::try_from(self.shape_i("embedding_length")?)
            .map_err(|_| anyhow!("unsupported model: bad embedding_length"))?;
        let vocab = self
            .meta_in(false, "vocab_size")
            .and_then(|v| v.as_u64());
        let te = self.gg.find("token_embd.weight");
        self.n_vocab = vocab
            .map(|v| v as usize)
            .or_else(|| {
                te.filter(|t| t.shape.len() == 2)
                    .map(|t| t.shape[1] as usize)
            })
            .unwrap_or(0);
        self.rms_eps = self.shape_f("attention.layer_norm_rms_epsilon")?;
        self.n_expert = usize::try_from(self.shape_i("expert_count")?)
            .map_err(|_| anyhow!("unsupported model: bad expert_count"))?;
        self.n_used = usize::try_from(self.shape_i("expert_used_count")?)
            .map_err(|_| anyhow!("unsupported model: bad expert_used_count"))?;
        self.n_ff_exp = usize::try_from(self.shape_i("expert_feed_forward_length")?)
            .map_err(|_| anyhow!("unsupported model: bad expert_feed_forward_length"))?;
        self.n_ff_shexp = self
            .meta_in(false, "expert_shared_feed_forward_length")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(self.n_ff_exp);

        if self.n_layer == 0 || self.n_embd == 0 || self.n_embd % 32 != 0 || self.n_vocab == 0 {
            bail!("unsupported model: bad block_count or embedding_length");
        }
        if self.n_used == 0 || self.n_used > K_MAX_USED || self.n_used > self.n_expert {
            bail!("unsupported model: bad expert_used_count");
        }
        if self.block_is_dg {
            let gate = self.tensor(Some(self.n_layer), "ffn_gate_inp.weight", None);
            let ok = gate
                .as_ref()
                .map(|g| {
                    g.info.shape.len() == 2
                        && g.info.shape[0] as usize == self.n_embd
                        && g.info.shape[1] as usize == self.n_expert
                })
                .unwrap_or(false);
            if !ok {
                let got = gate
                    .as_ref()
                    .map(|g| shape_of(&g.info))
                    .unwrap_or_else(|| "missing".to_string());
                bail!(
                    "{} is not a file of this model: its block's router is {got}, the model's layers have [{}, {}]",
                    self.opt.draft_model,
                    self.n_embd,
                    self.n_expert
                );
            }
        }
        Ok(())
    }

    pub fn load_shape_with(&mut self, model: &dyn ArchModel) -> Result<()> {
        let _ = model;
        self.load_shape()
    }

    pub fn load_moe(&mut self, il: usize, shared: bool) -> Result<()> {
        let n_embd = self.n_embd as i64;
        let n_expert = self.n_expert as i64;
        let n_ff_exp = self.n_ff_exp as i64;
        let n_ff_shexp = self.n_ff_shexp as i64;

        let t_gate = self.tensor(Some(il), "ffn_gate_inp.weight", None);
        let gate_inp = self.upload(
            t_gate,
            &format!("blk.{il}.ffn_gate_inp.weight"),
            n_embd,
            n_expert,
            Want::AnyMat,
            None,
        )?;
        let (sh_gate, sh_up, sh_down) = if shared {
            let sg = self.tensor(Some(il), "ffn_gate_shexp.weight", None);
            let sh_g = self.upload(
                sg,
                &format!("blk.{il}.ffn_gate_shexp.weight"),
                n_embd,
                n_ff_shexp,
                Want::AnyMat,
                None,
            )?;
            let su = self.tensor(Some(il), "ffn_up_shexp.weight", None);
            let sh_u = self.upload(
                su,
                &format!("blk.{il}.ffn_up_shexp.weight"),
                n_embd,
                n_ff_shexp,
                Want::AnyMat,
                None,
            )?;
            let sd = self.tensor(Some(il), "ffn_down_shexp.weight", None);
            let sh_d = self.upload(
                sd,
                &format!("blk.{il}.ffn_down_shexp.weight"),
                n_ff_shexp,
                n_embd,
                Want::AnyMat,
                None,
            )?;
            (sh_g, sh_u, sh_d)
        } else {
            (Dev::default(), Dev::default(), Dev::default())
        };

        let check_exp = |tr: Option<TensorRef>, n: &str, a: i64, b: i64| -> Result<TensorRef> {
            let t = tr.ok_or_else(|| anyhow!("the GGUF has no tensor blk.{il}.{n}"))?;
            if t.info.shape.len() != 3
                || t.info.shape[0] as i64 != a
                || t.info.shape[1] as i64 != b
                || t.info.shape[2] as i64 != n_expert
            {
                bail!(
                    "{} is {}, expected [{a}, {b}, {n_expert}]",
                    t.info.name,
                    shape_of(&t.info)
                );
            }
            Ok(t)
        };

        let td = check_exp(
            self.tensor(Some(il), "ffn_down_exps.weight", None),
            "ffn_down_exps.weight",
            n_ff_exp,
            n_embd,
        )?;
        let d_type = td.info.dtype_id;
        let d_bytes = self.tensor_payload(&td)? / self.n_expert;
        let exp_down = self.tensor_data(&td)?.as_ptr();

        let (gu_type, gu_stride, gu_bytes, exp_gate, exp_up) =
            if let Some(gu_tr) = self.tensor(Some(il), "ffn_gate_up_exps.weight", None) {
                let gu = check_exp(
                    Some(gu_tr),
                    "ffn_gate_up_exps.weight",
                    n_embd,
                    2 * n_ff_exp,
                )?;
                let gu_type = gu.info.dtype_id;
                let gu_stride = self.tensor_payload(&gu)? / self.n_expert;
                let gu_bytes = gu_stride / 2;
                let exp_gate = self.tensor_data(&gu)?.as_ptr();
                let exp_up = unsafe { exp_gate.add(gu_bytes) };
                (gu_type, gu_stride, gu_bytes, exp_gate, exp_up)
            } else {
                let tg = check_exp(
                    self.tensor(Some(il), "ffn_gate_exps.weight", None),
                    "ffn_gate_exps.weight",
                    n_embd,
                    n_ff_exp,
                )?;
                let tu = check_exp(
                    self.tensor(Some(il), "ffn_up_exps.weight", None),
                    "ffn_up_exps.weight",
                    n_embd,
                    n_ff_exp,
                )?;
                if tg.info.dtype_id != tu.info.dtype_id {
                    bail!(
                        "{} and {} have different types, which this engine does not run",
                        tg.info.name,
                        tu.info.name
                    );
                }
                let gu_type = tg.info.dtype_id;
                let gu_bytes = self.tensor_payload(&tg)? / self.n_expert;
                let _ = self.tensor_payload(&tu)?;
                let exp_gate = self.tensor_data(&tg)?.as_ptr();
                let exp_up = self.tensor_data(&tu)?.as_ptr();
                (gu_type, gu_bytes, gu_bytes, exp_gate, exp_up)
            };

        let ok = check_bool(
            unsafe {
                strata_cpu_expert_types_ok(
                    gu_type as i32,
                    d_type as i32,
                    self.n_embd as i32,
                    self.n_ff_exp as i32,
                )
            },
            "strata_cpu_expert_types_ok",
        )?;
        if !ok {
            bail!("blk.{il}.ffn_*_exps.weight: unsupported CPU expert quant types ({gu_type}/{d_type})");
        }

        let l = &mut self.layers[il];
        l.moe = true;
        l.gate_inp = gate_inp;
        l.sh_gate = sh_gate;
        l.sh_up = sh_up;
        l.sh_down = sh_down;
        l.d_type = d_type;
        l.d_bytes = d_bytes;
        l.exp_down = exp_down;
        l.gu_type = gu_type;
        l.gu_stride = gu_stride;
        l.gu_bytes = gu_bytes;
        l.exp_gate = exp_gate;
        l.exp_up = exp_up;
        l.slot = vec![0u64; self.n_expert];
        self.n_moe += 1;
        Ok(())
    }

    pub fn load_moe_with(&mut self, model: &dyn ArchModel, il: usize, shared: bool) -> Result<()> {
        let _ = model;
        self.load_moe(il, shared)
    }

    pub fn end_read(&mut self, model: &mut dyn ArchModel) -> Result<()> {
        vmm::end_read_with(self, model)
    }

    #[inline]
    pub fn card_rows(&self) -> usize {
        let bell_rr = if self.bell_multi && self.bells_model {
            ((self.opt.window.max(0) as usize).min(K_CPU_ROWS) * self.n_used)
                .min(crate::kernels::K_BELL_JOBS)
        } else {
            0
        };
        K_SUM_ROWS.max(bell_rr)
    }

    pub fn shared_scratch(&mut self, streams: usize) {
        self.streams_count = streams.max(1);
        let n = self.buf_rows;
        let e = n * self.n_embd;
        let cr = self.card_rows();
        let ff = n.max(K_SUM_ROWS) * self.n_ff.max(self.n_ff_shexp).max(2 * self.n_ff_exp);
        let card_ff = if self.bell_multi && self.bells_model {
            ff.max(cr * 2 * self.n_ff_exp)
        } else {
            ff
        };
        let r_mult = self.streams_count.max(if self.draft { 3 } else { 1 })
            * if self.buf_rows >= K_STAGE_ROWS && self.read_rows > self.rows {
                2
            } else {
                1
            };
        self.r = self.fbuf(r_mult * n * self.n_embd);
        self.cur = self.fbuf(e);
        self.xn = self.fbuf(e);
        self.ao = self.fbuf(e);
        self.fo = self.fbuf(e);
        self.g = self.fbuf(card_ff);
        self.u = self.fbuf(ff);
        self.h = self.fbuf(card_ff);
        self.d = self.fbuf(cr * self.n_embd);
        self.rl = self.fbuf(n * self.n_expert);
        self.logits_dev = self.fbuf(self.n_vocab);
        self.wf = if self.buf_rows >= K_STAGE_ROWS && self.bf16_max > 0 {
            self.fbuf(self.bf16_max)
        } else {
            0
        };
    }

    pub fn alloc(&mut self, model: &mut dyn ArchModel) -> Result<()> {
        use crate::kernels::{strata_native_q8_1_bytes, strata_q4_draft_head_bytes};
        let _ = strata_q4_draft_head_bytes;
        let streams = model.streams().max(1);
        self.streams_count = streams;
        self.rows = if self.opt.dump {
            1
        } else {
            (self.opt.prompt_batch as usize).min(self.opt.max_context as usize)
        };
        let row_bytes = streams * self.n_embd * std::mem::size_of::<f32>();
        let most = (K_READ_BYTES / row_bytes.max(1)).min(self.opt.max_context as usize);
        self.read_rows = if self.rows < K_STAGE_ROWS {
            self.rows
        } else {
            self.rows.max((most / self.rows) * self.rows)
        };
        self.rec_n = model.recurrent_floats();
        let dh = model.draft_hidden_floats(self);
        self.state_n = self.rec_n + if self.draft { dh } else { 0 };
        let state_floats = self.state_n + if self.draft { self.rows * dh } else { 0 };
        self.state = self.dmalloc(
            state_floats * std::mem::size_of::<f32>(),
            "the recurrent state",
        )?;
        if self.draft {
            self.hn = self.state + (self.rec_n * std::mem::size_of::<f32>()) as u64;
            self.h_guess = self
                .hmalloc(std::mem::size_of::<StrataLikeliest>(), "pinned memory")?
                .cast();
        }
        let win_m1 = (self.opt.window as usize).saturating_sub(1);
        self.snap_places = if model.snaps_spread() {
            win_m1.min(K_SNAP_PLACES)
        } else {
            win_m1
        };
        if self.snap_places > 0 {
            self.snap = self.dmalloc(
                self.snap_places * self.rec_n * std::mem::size_of::<f32>(),
                "the recurrent state",
            )?;
        }
        let logit_rows = (self.opt.window as usize).max(self.opt.batch as usize + 1);
        self.wlogits = self.dmalloc(
            logit_rows * self.n_vocab * std::mem::size_of::<f32>(),
            "scratch",
        )?;
        self.h_wlogits = self
            .hmalloc(
                logit_rows * self.n_vocab * std::mem::size_of::<f32>(),
                "pinned memory",
            )?
            .cast();
        self.d_picks = self
            .dmalloc(logit_rows * std::mem::size_of::<StrataLikeliest>(), "scratch")?
            as *mut StrataLikeliest;
        self.h_picks = self
            .hmalloc(
                logit_rows * std::mem::size_of::<StrataLikeliest>(),
                "pinned memory",
            )?
            .cast();
        self.h_picks_len = logit_rows;

        model.alloc_caches(self)?;
        vmm::cover(self, 1)?;

        let n_seqs = (self.opt.batch as usize) + 1;
        self.seqs = (0..n_seqs).map(|_| Seq::default()).collect();
        for s in 1..n_seqs {
            state::park_bound(self);
            self.bound = s;
            self.pos = 0;
            self.kv_rows = 0;
            self.kv_reach = 0;
            self.ahead_pos = -1;
            self.state = self.dmalloc(
                state_floats * std::mem::size_of::<f32>(),
                "the recurrent state",
            )?;
            unsafe {
                memset_async_raw(
                    self.state,
                    0,
                    self.state_n * std::mem::size_of::<f32>(),
                    self.st,
                )?;
            }
            if self.draft {
                self.hn = self.state + (self.rec_n * std::mem::size_of::<f32>()) as u64;
            }
            model.alloc_caches(self)?;
            vmm::cover(self, 1)?;
        }
        if self.bound != 0 {
            state::park_bound(self);
            state::take_bound(self, model, 0)?;
        }

        let n = self.rows;
        let mut tiles = false;
        let mut one_expert = 0usize;
        for il in 0..self.n_layer {
            let l = &mut self.layers[il];
            if !l.moe {
                continue;
            }
            l.mmq = self.opt.gpu_experts
                && self.rows >= self.opt.stage_rows as usize
                && MmqCtx::fits(l.gu_type as i32, (2 * self.n_ff_exp) as i64, self.n_embd as i64)?
                && MmqCtx::fits(l.d_type as i32, self.n_embd as i64, self.n_ff_exp as i64)?;
            tiles = tiles || l.mmq;
            l.tab = l.mmq
                && self.opt.mmq_tab
                && MmqCtx::tab(l.gu_type as i32)?
                && MmqCtx::tab(l.d_type as i32)?
                && (2 * self.n_ff_exp) % 128 == 0
                && self.n_embd % 128 == 0;
            if l.mmq && self.opt.mmq_tab && !l.tab && !self.tab_warned {
                self.tab_warned = true;
                let msg = if MmqCtx::tab(l.gu_type as i32)? && MmqCtx::tab(l.d_type as i32)? {
                    "the expert width is not a multiple of 128"
                } else {
                    "this build has no pointer-table MMQ for their types (STRATA_POLY_MMQ_TAB)"
                };
                eprintln!(
                    "strata-poly: layer {il}'s cached experts go one launch per run of slots: {msg}"
                );
            }
            one_expert = one_expert.max(2 * l.gu_bytes + l.d_bytes);
        }
        if tiles {
            self.mmq = Some(MmqCtx::new()?);
        }

        self.buf_rows = self.rows;
        self.shared_scratch(streams);
        model.assign_scratch(self);
        let batch_floats = self.scratch_at;
        let most_step = self.opt.batch + 1;
        let lends = self.vmm
            && !self.split
            && self.opt.stage_rows >= K_STAGE_ROWS as i32
            && self.opt.window.max(most_step) < K_STAGE_ROWS as i32;
        self.two_scratch = model.scratch_layouts()
            && self.mmq.is_some()
            && self.rows >= K_STAGE_ROWS
            && lends;
        if self.two_scratch {
            self.buf_rows = K_STAGE_ROWS - 1;
            self.scratch_at = 0;
            self.shared_scratch(streams);
            model.assign_scratch(self);
            self.scratch_few =
                self.dmalloc(self.scratch_at * std::mem::size_of::<f32>(), "scratch")?;
        } else {
            self.buf_rows = self.rows;
            self.scratch = self.dmalloc(batch_floats * std::mem::size_of::<f32>(), "scratch")?;
            self.vmm_state.scratch_ptr = self.scratch;
            self.scratch_at = 0;
            self.shared_scratch(streams);
            model.assign_scratch(self);
        }

        let q_max = self
            .n_embd
            .max(self.n_ff)
            .max(self.n_ff_exp)
            .max(self.n_ff_shexp)
            .max(model.widest())
            .max(256);
        let xq_row = unsafe { strata_native_q8_1_bytes(self.n_embd as i32, 1) };
        let q8_row = unsafe { strata_native_q8_1_bytes(((q_max + 255) / 256 * 256) as i32, 1) };
        self.xq = self.dmalloc(n * xq_row, "scratch")?;
        let mut q8_bytes = n * q8_row;
        if self.bell_multi && self.bells_model {
            let exp_q8_row = unsafe { strata_native_q8_1_bytes(self.n_ff_exp as i32, 1) };
            q8_bytes = q8_bytes.max(self.card_rows() * exp_q8_row);
        }
        self.q8 = self.dmalloc(q8_bytes, "scratch")?;

        self.h_r = self
            .hmalloc(
                n * streams * self.n_embd * std::mem::size_of::<f32>(),
                "pinned memory",
            )?
            .cast();
        let at_rows = (self.opt.window as usize).max(self.opt.batch as usize + 1);
        self.at_dev = self.dmalloc(at_rows * 2 * std::mem::size_of::<i64>(), "scratch")?;
        self.h_at = self
            .hmalloc(at_rows * 2 * std::mem::size_of::<i64>(), "pinned memory")?
            .cast();
        self.h_rl = self
            .hmalloc(
                n * self.n_expert * std::mem::size_of::<f32>(),
                "pinned memory",
            )?
            .cast();
        let live_bell = self.bells_model;
        self.h_x = self
            .hmalloc_live(
                n * self.n_embd * std::mem::size_of::<f32>(),
                "pinned memory",
                live_bell,
            )?
            .cast();
        self.h_cpu = self
            .hmalloc_live(
                n * self.n_embd * std::mem::size_of::<f32>(),
                "pinned memory",
                live_bell,
            )?
            .cast();
        self.h_logits = self
            .hmalloc(self.n_vocab * std::mem::size_of::<f32>(), "pinned memory")?
            .cast();

        if self.mmq.is_some() {
            const K_CLASSES: usize = 3;
            const K_MAX_STAGED_CLASSES: usize = 5;
            let rr = n * self.n_used;
            let sb_row = 2 * self.n_expert + 2;
            let tab = (3 * rr
                + 3 * self.n_expert
                + 3
                + K_CLASSES * (self.n_expert + 1)
                + 2 * K_MAX_STAGED_CLASSES * sb_row)
                * std::mem::size_of::<i32>();
            self.prompt_lends = lends;
            let sizes = [
                rr * 2 * self.n_ff_exp * std::mem::size_of::<f32>(),
                rr * self.n_ff_exp * std::mem::size_of::<f32>(),
                rr * self.n_embd * std::mem::size_of::<f32>(),
                MmqCtx::q8_bytes(rr as i64, self.n_embd as i64),
                MmqCtx::q8_bytes(rr as i64, self.n_ff_exp as i64),
                MmqCtx::q8_bytes(self.rows as i64, q_max as i64),
                if self.two_scratch {
                    batch_floats * std::mem::size_of::<f32>()
                } else {
                    0
                },
            ];
            let mut at = [0usize; 7];
            let mut total = 0usize;
            for i in 0..7 {
                at[i] = total;
                total += (sizes[i] + 255) / 256 * 256;
            }
            let pbase = if self.prompt_lends {
                self.prompt_map = MappedVmm::new(self.device, self.grain);
                vmm::vmm_reserve(&mut self.prompt_map, total)?;
                vmm::vmm_map(&mut self.prompt_map, total, usize::MAX, "a prompt's buffers")?;
                self.prompt_bytes = total;
                self.prompt_map.base
            } else {
                self.dmalloc(total, "scratch")?
            };
            self.gu = pbase + at[0] as u64;
            self.hx = pbase + at[1] as u64;
            self.dx = pbase + at[2] as u64;
            self.mq = pbase + at[3] as u64;
            self.mq2 = pbase + at[4] as u64;
            self.mqx = pbase + at[5] as u64;
            self.mq_bytes = sizes[3];
            self.mq2_bytes = sizes[4];
            self.mqx_bytes = sizes[5];
            if self.mq != 0 && self.mq_bytes > 0 {
                self.zero_vram(self.mq, self.mq_bytes)?;
            }
            if self.mq2 != 0 && self.mq2_bytes > 0 {
                self.zero_vram(self.mq2, self.mq2_bytes)?;
            }
            if self.mqx != 0 && self.mqx_bytes > 0 {
                self.zero_vram(self.mqx, self.mqx_bytes)?;
            }
            if self.two_scratch {
                self.scratch_batch = pbase + at[6] as u64;
                vmm::use_scratch(self, model, false);
            }
            let card_rr = if self.bell_multi && self.bells_model {
                rr.max(self.card_rows())
            } else {
                rr
            };
            self.d_ids = self.dmalloc(card_rr * std::mem::size_of::<i32>(), "scratch")?;
            self.d_wts = self.dmalloc(card_rr * std::mem::size_of::<f32>(), "scratch")?;
            self.h_ids = self
                .hmalloc(card_rr * std::mem::size_of::<i32>(), "pinned memory")?
                .cast();
            self.slots.init_cuda(self.layers.len(), self.n_expert)?;
            let slots_total = self.layers.len() * self.n_expert;
            if slots_total > 0 {
                self.d_use = self.dmalloc(slots_total * std::mem::size_of::<i32>(), "scratch")?;
                self.zero_vram(self.d_use, slots_total * std::mem::size_of::<i32>())?;
            }
            let bell_env_off = std::env::var("STRATA_POLY_BELL")
                .map(|v| v.starts_with('0'))
                .unwrap_or(false);
            let mut bell = self.bells_model && !self.split && !bell_env_off;
            let mut most = 0usize;
            for l in &self.layers {
                if !bell {
                    break;
                }
                if !l.moe {
                    continue;
                }
                // SAFETY: `strata_native_mmvq_ids_supported` only queries compiled dtype support.
                let gu_ok = unsafe { crate::kernels::strata_native_mmvq_ids_supported(l.gu_type as i32) != 0 };
                // SAFETY: `strata_native_mmvq_ids_supported` only queries compiled dtype support.
                let d_ok = unsafe { crate::kernels::strata_native_mmvq_ids_supported(l.d_type as i32) != 0 };
                bell = gu_ok && d_ok;
                most = most.max(2 * l.gu_bytes + l.d_bytes);
            }
            if bell && most > 0 {
                let bell_bytes = std::mem::size_of::<crate::kernels::StrataExpertBell>();
                let bell_ptr = self.hmalloc_live(bell_bytes, "pinned memory", true)?;
                // SAFETY: `bell_ptr` was just allocated with `bell_bytes` writable bytes.
                unsafe { std::ptr::write_bytes(bell_ptr, 0, bell_bytes) };
                self.h_bell = bell_ptr.cast();
                self.d_bell_seq = self.dmalloc(4 * std::mem::size_of::<u32>(), "scratch")?;
                self.zero_vram(self.d_bell_seq, 4 * std::mem::size_of::<u32>())?;
                self.d_zslots =
                    self.dmalloc((slots_total + 1) * std::mem::size_of::<u64>(), "scratch")?;
                let zmost = (most + 4096 + K_TAIL_BYTES) / 256 * 256;
                self.zero_slot = self.dmalloc(zmost, "scratch")?;
                self.zero_vram(self.zero_slot, zmost)?;
                self.ev_bell = CudaEvent::new_disable_timing()?;
            }
            // SAFETY: reads process-global cached `STRATA_POLY_MOE_FUSED` flag.
            if unsafe { crate::kernels::strata_poly_moe_fused_enabled() > 0 } {
                self.d_grp = self.dmalloc(1024, "scratch")?;
            }
            self.tab_dev = self.dmalloc(tab, "scratch")?;
            self.h_tab = self.hmalloc(tab, "pinned memory")?.cast();
            // Padded: mmq.cuh loads full J-element tiles (J <= 128) from ids_dst unconditionally, and the
            // stream-k fixup does so for every tile an expert has up to the widest expert's (ntx = ceil(most / J)),
            // so an expert with few rows late in a call reads up to roundup(most, 128) + 127 ids past its own rows.
            // No expert has more than n rows (a token picks an expert at most once), so n rounded up to 128 plus
            // one more tile covers it.  A padding of 128 alone was read past in a 4k prompt once the staging
            // buffer was narrow enough for a layer to take several rounds.  The extra ids are never written to.
            let iota_n = card_rr + n.div_ceil(128) * 128 + 128;
            self.iota = self.dmalloc(iota_n * std::mem::size_of::<i32>(), "scratch")?;
            let mut ramp: Vec<i32> = (0..card_rr as i32).collect();
            ramp.resize(iota_n, 0);
            unsafe {
                memcpy_h2d_sync_raw(
                    self.iota,
                    ramp.as_ptr().cast(),
                    iota_n * std::mem::size_of::<i32>(),
                )?;
            }

            let widens = self.vmm && !self.split;
            let lend = widens;
            let stage_mib = if self.opt.stage_mib > 0 {
                self.opt.stage_mib
            } else if lend {
                128
            } else {
                2048
            };
            let read_mib = if self.opt.stage_read_mib >= 0 {
                self.opt.stage_read_mib
            } else if self.opt.stage_mib > 0 || !lend {
                0
            } else {
                2048
            };
            self.stage_bytes = ((stage_mib as usize) << 20)
                .min(self.n_expert * one_expert)
                .max(one_expert);
            self.chunk_bytes = K_CHUNK_BYTES.max(one_expert);
            self.stage_narrow = self.stage_bytes;
            self.stage_wide = self.stage_bytes;
            if widens && read_mib > 0 {
                self.stage_wide = self
                    .stage_bytes
                    .max(((read_mib as usize) << 20).min(self.n_expert * one_expert));
            }
            if widens && self.stage_wide > self.stage_narrow {
                self.stage_map = MappedVmm::new(self.device, self.grain);
                vmm::vmm_reserve(&mut self.stage_map, self.stage_wide + 256 + K_TAIL_BYTES)?;
                vmm::vmm_map(
                    &mut self.stage_map,
                    self.stage_narrow + 256 + K_TAIL_BYTES,
                    usize::MAX,
                    "the expert staging buffer",
                )?;
                self.stage = self.stage_map.base;
            } else {
                self.stage = self.dmalloc(
                    self.stage_bytes + 256 + K_TAIL_BYTES,
                    "the expert staging buffer",
                )?;
            }
            for b in 0..2 {
                self.h_stage[b] = self.hmalloc(self.chunk_bytes, "pinned memory")?;
                self.ev_stage[b] = CudaEvent::new_disable_timing()?;
            }
            self.ev_ahead = CudaEvent::new_disable_timing()?;
            self.ev_free = CudaEvent::new_disable_timing()?;
            self.up = stream_create_nonblocking()?;
            self.ids.resize(rr, 0);
            self.first.resize(self.n_expert, 0);

            for b in 0..2 {
                self.ev_in[b] = CudaEvent::new_disable_timing()?;
                self.ev_out[b] = CudaEvent::new_disable_timing()?;
            }
            self.rs = stream_create_nonblocking()?;
        }
        self.use_counts = vec![0; self.layers.len() * self.n_expert];
        Ok(())
    }

    pub fn load(&mut self, model: &mut dyn ArchModel, o: EngineOptions) -> Result<()> {
        use crate::kernels::{strata_ggml_blck_size, strata_ggml_has_to_float};

        self.opt = o;
        self.asked_reserve_mib = self.opt.vram_reserve_mib;
        if self.opt.max_context < 16 {
            bail!("the context must be at least 16 tokens");
        }
        if self.opt.prompt_batch < 1 || self.opt.prompt_batch > 4096 {
            bail!("a prompt batch is 1 to 4096 tokens");
        }
        if self.opt.stage_mib < 0 {
            bail!("the staging buffer cannot be negative");
        }
        if self.opt.stage_read_mib < -1 {
            bail!("--stage-read-mib cannot be less than -1");
        }
        if self.opt.stage_ahead < 0 {
            bail!("the batch size to stage ahead from cannot be negative");
        }
        if self.opt.stage_rows < 1 || self.opt.stage_rows > K_STAGE_ROWS as i32 {
            bail!("--stage-rows takes 1 to {K_STAGE_ROWS}");
        }
        if self.opt.expert_swaps < 0 || self.opt.expert_swaps > 256 {
            bail!("0 to 256 experts can be on their way into the cache at a time");
        }
        if self.opt.window < 0 || self.opt.window > 8 {
            bail!("a window is 1 to 8 tokens, or 0 for the model's own");
        }
        if self.opt.tail_skip < 0 {
            bail!("--tail-skip (STRATA_ROUTE_TAIL_SKIP) cannot be negative");
        }
        if self.opt.dump || self.opt.prompt_batch.min(self.opt.max_context) == 1 {
            self.opt.window = 1;
        }
        if !self.opt.draft_model.is_empty() && self.opt.draft && self.opt.window != 1 {
            self.dg = Some(Shards::open(&self.opt.draft_model)?);
        }
        model.load_geometry(self)?;
        self.loop_meta = (
            model.has_loop(),
            model.loop_start(),
            model.loop_end(),
            model.loop_passes(),
        );
        self.bells_model = model.bells();
        self.bell_early_ring = model.bell_early_ring();
        self.guess_vocab_cached = model.guess_vocab();
        if !self.block_is_dg {
            self.dg = None;
        }
        self.hi = if self.end < 0 {
            self.n_layer
        } else {
            self.end as usize
        };

        let env_freeze = std::env::var_os("STRATA_FREEZE_EXPERTS").is_some();
        self.freeze_experts = self.opt.freeze_experts || env_freeze;
        self.freeze_experts_asked = self.freeze_experts;
        if self.opt.vram_cap_mib < 0 {
            if let Ok(v) = std::env::var("STRATA_VRAM_CAP_MIB") {
                if let Ok(cap) = v.trim().parse::<i32>() {
                    if cap >= 0 {
                        self.opt.vram_cap_mib = cap;
                    }
                }
            }
        }
        if self.freeze_experts {
            eprintln!(
                "strata-poly: the experts' split is frozen for the engine's whole run \
                 (STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, \
                 and the only cache change after load is the serve VRAM resize"
            );
        }

        self.st = stream_create_nonblocking()?;
        for row in &mut self.ev_row {
            *row = CudaEvent::new_disable_timing()?;
        }
        self.ev = 0;
        self.follow_fence = CudaEvent::new_disable_timing()?;
        let blas_ctx = unsafe { BlasCtx::new(self.st) }?;
        self.blas = blas_ctx.as_raw();
        self.blas_guard = Some(blas_ctx);

        self.device = get_device()?;
        if let Ok(Some(grain)) = vmm_supported(self.device) {
            self.vmm = true;
            self.grain = grain;
        }
        self.arena = MappedVmm::new(self.device, self.grain);
        self.stage_map = MappedVmm::new(self.device, self.grain);
        self.prompt_map = MappedVmm::new(self.device, self.grain);

        let (te_dtype, te_payload, te_ptr, te_bad) = {
            if let Some(t) = self.gg.find("token_embd.weight") {
                let blck = unsafe { strata_ggml_blck_size(t.dtype_id as i32) };
                let has_tf = unsafe { strata_ggml_has_to_float(t.dtype_id as i32) != 0 };
                let ok = t.shape.len() == 2
                    && t.shape[0] as usize == self.n_embd
                    && t.shape[1] as usize == self.n_vocab
                    && blck > 0
                    && self.n_embd % (blck as usize) == 0
                    && (t.dtype_id == 0 || has_tf);
                if ok {
                    let payload = self.gg.payload(t)?;
                    let ptr = self.gg.tensor_data(t)?.as_ptr();
                    (t.dtype_id, payload, ptr, None)
                } else {
                    (0, 0, std::ptr::null(), Some(shape_of(t)))
                }
            } else {
                (0, 0, std::ptr::null(), Some("missing".to_string()))
            }
        };
        if let Some(got) = te_bad {
            bail!(
                "token_embd.weight must be [{}, {}] in a type ggml converts to floats, it is {got}",
                self.n_embd,
                self.n_vocab
            );
        }
        self.tok_row = te_payload / self.n_vocab;
        self.tok_type = te_dtype;
        self.tok_embd = te_ptr;

        let n_all = self.n_layer + usize::from(self.block_layer);
        for pass in 0..2 {
            self.layers = (0..n_all).map(|_| Layer::default()).collect();
            self.n_moe = 0;
            self.dense_at = 0;
            self.dense_arena.dense_at = 0;
            model.begin_pass();
            for il in 0..n_all {
                if self.runs(il) {
                    model.load_layer(self, il)?;
                }
            }
            if self.hi == self.n_layer {
                if model.has_output_norm() {
                    let norm_aliases = model.tensor_alias("output_norm.weight");
                    let norm = self.tensor(None, "output_norm.weight", norm_aliases);
                    self.out_norm = self.upload(
                        norm,
                        "output_norm.weight",
                        self.n_embd as i64,
                        1,
                        Want::F32,
                        None,
                    )?;
                }
                model.load_head(self)?;
                let head = self
                    .tensor(None, "output.weight", None)
                    .or_else(|| self.tensor(None, "token_embd.weight", None));
                self.output = self.upload(
                    head,
                    "output.weight",
                    self.n_embd as i64,
                    self.n_vocab as i64,
                    Want::AnyMat,
                    None,
                )?;
            }
            if self.draft {
                model.load_drafter(self)?;
            }
            if pass == 0 {
                self.dense_bytes = self.dense_arena.dense_at;
                self.dense = self.dmalloc(self.dense_bytes + 256, "the dense weights")?;
                let mut sink = RawStreamSink(self.st);
                self.dense_arena.begin_pass1(self.dense, &mut sink)?;
                self.dense_at = 0;
            }
        }
        if self.draft {
            let probe = format!("blk.{}.nextn.eh_proj.weight", self.n_layer);
            let eh_t = if self.block_is_dg {
                self.dg.as_ref().and_then(|d| d.find(&probe))
            } else {
                self.gg.find(&probe)
            };
            let src_name = if self.block_is_dg {
                self.opt.draft_model.as_str()
            } else {
                "embedded GGUF"
            };
            let tname = eh_t
                .map(|t| strata_gguf::ggml_type_name(t.dtype_id))
                .unwrap_or("?");
            eprintln!(
                "strata-poly: draft block from {src_name} (blk.{}.nextn.eh_proj.weight {tname})",
                self.n_layer
            );
        }

        if self.opt.window == 0 {
            self.opt.window = if model.recurrent_floats() == 0 || model.snaps_spread() {
                8
            } else {
                4
            };
        }
        self.opt.window = self
            .opt
            .window
            .min(self.opt.prompt_batch)
            .min(self.opt.max_context);
        self.bell_multi = std::env::var("STRATA_POLY_BELL_MULTI")
            .map(|v| !v.starts_with('0'))
            .unwrap_or(true);
        self.alloc(model)?;

        if !self.opt.profile.is_empty() {
            cache::read_profile(
                &self.opt.profile,
                self.layers.len(),
                self.n_expert,
                &mut self.prior_counts,
            );
        }
        cache::fill_expert_cache(self)?;
        unsafe { stream_synchronize(self.st)? };

        if self.split && self.exp == 0 {
            let (mut free_b, mut total_b) = mem_get_info()?;
            cache::cap_vram_info(self.opt.vram_cap_mib, &mut free_b, &mut total_b);
            let need = cache::default_reserve_mib(total_b, self.ram_tight);
            if free_b <= ((need as usize) << 20) {
                bail!(
                    "layers {} to {} leave {} MiB of VRAM free, less than the {need} MiB the card needs beside them: give it fewer layers (--layer-split), or free VRAM another program holds",
                    self.lo,
                    self.hi.saturating_sub(1),
                    free_b >> 20
                );
            }
        }

        if !self.kv.is_empty() && self.all_cached() {
            let mut more = 0usize;
            for k in &self.kv {
                more += k.vmm.reserved.saturating_sub(k.vmm.mapped);
            }
            for q in &self.seqs {
                for k in &q.kv {
                    more += k.vmm.reserved.saturating_sub(k.vmm.mapped);
                }
            }
            let (mut free_b, mut total_b) = mem_get_info()?;
            cache::cap_vram_info(self.opt.vram_cap_mib, &mut free_b, &mut total_b);
            let vram_free = (free_b >> 20) as i64;
            if (((more + K_ARENA_PIECE) >> 20) as i64) + (self.reserve_mib as i64) <= vram_free {
                for s in (0..self.seqs.len()).rev() {
                    if s != self.bound {
                        state::park_bound(self);
                        state::take_bound(self, model, s)?;
                    }
                    vmm::cover(self, self.opt.max_context as i64)?;
                }
            }
        }

        let threads = if self.opt.threads > 0 {
            self.opt.threads
        } else {
            default_threads(self.opt.stay_near)
        };
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for l in &self.layers {
            if !l.moe {
                continue;
            }
            spans.push((l.exp_gate as usize, self.n_expert * l.gu_stride));
            if l.gu_stride == l.gu_bytes {
                spans.push((l.exp_up as usize, self.n_expert * l.gu_bytes));
            }
            spans.push((l.exp_down as usize, self.n_expert * l.d_bytes));
        }
        if self.workers.is_none() {
            self.workers = Some(Arc::new(WorkersCtx::new(threads)?));
        }
        let n_workers = self.workers.as_ref().map_or(1, |w| w.threads().max(1) as usize);
        self.route_pool = Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_workers)
                .build()?,
        );
        self.stage_pool = Some(rayon::ThreadPoolBuilder::new().num_threads(4).build()?);
        self.route_tmp = vec![0.0; n_workers * 2 * self.n_expert];
        cache::start_swaps(self)?;

        // Reset initial sequence state
        vmm::end_read_with(self, model)?;
        unsafe {
            memset_async_raw(
                self.state,
                0,
                self.state_n * std::mem::size_of::<f32>(),
                self.st,
            )?;
        }
        self.pos = 0;
        self.ahead_pos = -1;
        model.on_reset(self);

        if !self.all_cached() && !spans.is_empty() {
            let quit = Arc::clone(&self.map_quit);
            self.mapper = Some(std::thread::spawn(move || {
                const K_PAGE: usize = 4096;
                const K_LOOK: usize = 1 << 24;
                let mut seen: u8 = 0;
                for (base, len) in spans {
                    let ptr = base as *const u8;
                    let mut at = 0usize;
                    while at < len {
                        if at % K_LOOK == 0 && quit.load(Ordering::Relaxed) {
                            std::hint::black_box(seen);
                            return;
                        }
                        seen = seen.wrapping_add(unsafe { std::ptr::read_volatile(ptr.add(at)) });
                        at += K_PAGE;
                    }
                    if len > 0 {
                        seen = seen.wrapping_add(unsafe { std::ptr::read_volatile(ptr.add(len - 1)) });
                    }
                }
                std::hint::black_box(seen);
            }));
        }
        Ok(())
    }

    pub fn moe_card_with(
        &mut self,
        model: &mut dyn ArchModel,
        il: usize,
        n: usize,
    ) -> Result<bool> {
        moe::moe_card_with(self, model, il, n)
    }

    #[inline]
    pub fn fbuf(&mut self, n: usize) -> u64 {
        let p = if self.scratch != 0 {
            self.scratch + (self.scratch_at * std::mem::size_of::<f32>()) as u64
        } else {
            0
        };
        self.scratch_at += (n + 63) & !63;
        p
    }

    pub fn dmalloc(&mut self, bytes: usize, what: &str) -> Result<u64> {
        let ptr = malloc(bytes).with_context(|| format!("allocating VRAM for {what}"))?;
        self.dev_allocs.push(ptr);
        Ok(ptr)
    }

    pub fn hmalloc_live(&mut self, bytes: usize, what: &str, live: bool) -> Result<*mut u8> {
        let ptr = if live {
            malloc_host_live(bytes)
        } else {
            malloc_host(bytes)
        }
        .with_context(|| format!("allocating pinned memory for {what}"))?;
        self.host_allocs.push(ptr);
        Ok(ptr)
    }

    pub fn hmalloc(&mut self, bytes: usize, what: &str) -> Result<*mut u8> {
        self.hmalloc_live(bytes, what, false)
    }

    pub fn kv_alloc(&mut self, bytes: usize, per: i32) -> Result<u64> {
        vmm::kv_alloc(self, bytes, per)
    }

    pub fn seq_alloc(&mut self, bytes: usize, what: &str) -> Result<u64> {
        vmm::seq_alloc(self, bytes, what)
    }

    pub fn cover(&mut self, end: i64) -> Result<()> {
        vmm::cover(self, end)
    }

    #[inline]
    pub fn seq_state(&self, s: usize, p: u64) -> u64 {
        if p == 0 {
            0
        } else if s == self.bound {
            p
        } else {
            self.seqs[s].state + (p - self.state)
        }
    }

    pub fn seq_buf(&self, s: usize, p: u64) -> u64 {
        if p == 0 || s == self.bound {
            return p;
        }
        let to = &self.seqs[s].bufs;
        for (i, b) in self.bufs.iter().enumerate() {
            let all = if b.per > 0 {
                let per_u = b.per as usize;
                (((self.opt.max_context.max(0) as usize + per_u - 1) / per_u) * b.bytes) as u64
            } else {
                b.bytes as u64
            };
            if p >= b.p && p < b.p.saturating_add(all) {
                return to[i].p + (p - b.p);
            }
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lin(
        &mut self,
        w: &Dev,
        x: u64,
        y: u64,
        n: usize,
        xq: u64,
        rows_per_x: usize,
        reuse_mqx: bool,
    ) -> Result<()> {
        moe::lin(self, w, x, y, n, xq, rows_per_x, reuse_mqx)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lin_pair(
        &mut self,
        w1: &Dev,
        w2: &Dev,
        x: u64,
        y1: u64,
        y2: u64,
        n: usize,
        xq: u64,
    ) -> Result<()> {
        moe::lin_pair(self, w1, w2, x, y1, y2, n, xq)
    }

    pub fn lin_fits_mmq(&self, w: &Dev, n: usize) -> bool {
        moe::lin_fits_mmq(self, w, n)
    }

    pub fn batched(&self, il: usize, n: usize) -> bool {
        moe::batched(self, il, n)
    }

    pub fn moe_with<F>(
        &mut self,
        model: &dyn ArchModel,
        il: usize,
        n: usize,
        first: Option<F>,
    ) -> Result<bool>
    where
        F: FnMut() -> Result<()> + Send,
    {
        moe::moe(self, Some(model), il, n, first)
    }

    pub fn moe_rows_with(
        &mut self,
        model: &mut dyn ArchModel,
        il: usize,
        n: usize,
    ) -> Result<()> {
        moe::moe_rows(self, Some(model), il, n)
    }

    pub fn moe_add(&mut self, n: usize) -> Result<()> {
        moe::moe_add(self, n)
    }

    pub fn record(&mut self, work: impl FnMut(&mut EngineCore) -> Result<()>) -> Result<CudaGraphExec> {
        graph::record(self, work)
    }

    pub fn record_site(
        &mut self,
        site: usize,
        work: impl FnMut(&mut EngineCore) -> Result<()>,
    ) -> Result<CudaGraphExec> {
        graph::record_site(self, site, work)
    }

    pub fn sync_all_streams(&self) -> Result<()> {
        let _card = OnCard::new(self.device, self.split)?;
        unsafe {
            for st in [self.st, self.up, self.swap_st, self.rs] {
                if !st.is_null() {
                    stream_synchronize(st)?;
                }
            }
        }
        Ok(())
    }

    pub fn sync_compute_and_prefetch_streams(&self) -> Result<()> {
        let _card = OnCard::new(self.device, self.split)?;
        unsafe {
            if !self.up.is_null() {
                stream_synchronize(self.up)?;
            }
            if !self.st.is_null() {
                stream_synchronize(self.st)?;
            }
        }
        Ok(())
    }

    pub fn bump_vmm_gen(&mut self) {
        self.vmm_gen = self.vmm_gen.wrapping_add(1);
        self.vmm_state.epoch = self.vmm_state.epoch.wrapping_add(1);
        self.vmm_state.kv_gen = self.vmm_state.kv_gen.wrapping_add(1);
        self.vmm_state.arena_gen = self.vmm_state.arena_gen.wrapping_add(1);
        self.vmm_state.stage_gen = self.vmm_state.stage_gen.wrapping_add(1);
        self.vmm_state.prompt_gen = self.vmm_state.prompt_gen.wrapping_add(1);
    }

    pub fn bump_vmm_gen_site(&mut self, site: usize) {
        self.vmm_gen = self.vmm_gen.wrapping_add(1);
        if self.phase43_trace && site < self.vmm_gen_bumps_by_site.len() {
            self.vmm_gen_bumps_by_site[site] += 1;
        }
        match site {
            0 => self.vmm_state.kv_gen = self.vmm_state.kv_gen.wrapping_add(1),
            1 => self.vmm_state.stage_gen = self.vmm_state.stage_gen.wrapping_add(1),
            2 => self.vmm_state.scratch_ptr = self.scratch,
            3 => self.vmm_state.prompt_gen = self.vmm_state.prompt_gen.wrapping_add(1),
            4 | 5 => self.vmm_state.arena_gen = self.vmm_state.arena_gen.wrapping_add(1),
            _ => {
                self.vmm_state.epoch = self.vmm_state.epoch.wrapping_add(1);
                self.vmm_state.kv_gen = self.vmm_state.kv_gen.wrapping_add(1);
                self.vmm_state.arena_gen = self.vmm_state.arena_gen.wrapping_add(1);
                self.vmm_state.stage_gen = self.vmm_state.stage_gen.wrapping_add(1);
                self.vmm_state.prompt_gen = self.vmm_state.prompt_gen.wrapping_add(1);
            }
        }
    }

    pub fn poison(&mut self, reason: impl Into<String>) {
        if self.poisoned.is_none() {
            self.poisoned = Some(Poisoned {
                reason: reason.into(),
                code: None,
            });
        }
        self.bump_vmm_gen();
    }

    pub fn poison_code(&mut self, code: i32, reason: impl Into<String>) {
        match self.poisoned {
            None => {
                self.poisoned = Some(Poisoned {
                    reason: reason.into(),
                    code: Some(code),
                });
            }
            Some(ref mut p) if p.code.is_none() => {
                p.code = Some(code);
            }
            _ => {}
        }
        self.bump_vmm_gen();
    }

    pub fn poison_if_sticky(&mut self, err: &anyhow::Error) -> bool {
        if let Some(code) = sticky_cuda_code(err) {
            self.poison_code(code, err.to_string());
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn guard_sticky<T>(&mut self, res: Result<T>) -> Result<T> {
        if let Err(ref err) = res {
            self.poison_if_sticky(err);
        }
        res
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_some() || self.sticky_fault.load(Ordering::Acquire) != 0
    }

    #[inline]
    pub fn poisoned_state(&self) -> Option<&Poisoned> {
        self.poisoned.as_ref()
    }

    pub fn check_poisoned(&self) -> Result<()> {
        if let Some(ref p) = self.poisoned {
            return Err(anyhow::Error::new(p.clone()));
        }
        let code = self.sticky_fault.load(Ordering::Acquire);
        if code != 0 {
            return Err(anyhow::Error::new(Poisoned {
                reason: format!("sticky CUDA fault (code {code})"),
                code: Some(code),
            }));
        }
        Ok(())
    }

    #[inline]
    pub fn record_unmap(&mut self, region: VmmRegion, new_mapped: usize) {
        self.vmm_state.record_unmap(region, new_mapped);
    }

    #[inline]
    pub fn graph_valid(&self, g: &CudaGraphExec) -> bool {
        if self.is_poisoned() || !self.slots.deps_valid(g.slot_deps(), &self.layers) {
            return false;
        }
        if g.selective_footprint() {
            let st = g.vmm_stamp();
            st.epoch == self.vmm_state.epoch
                && ((st.deps & strata_cuda::VMM_DEP_SCRATCH) == 0
                    || st.scratch_ptr == self.vmm_state.scratch_ptr)
                && self.vmm_state.footprint_valid(g.footprint())
        } else {
            g.vmm_stamp().matches(&self.vmm_state)
        }
    }

    pub fn trace_draft_begin(&mut self) -> Result<()> {
        if !self.phase43_trace || self.recording {
            self.draft_trace_active = false;
            return Ok(());
        }
        if self.ev_draft_t0.is_empty() {
            self.ev_draft_t0 = CudaEvent::new_timed()?;
        }
        if self.ev_draft_t1.is_empty() {
            self.ev_draft_t1 = CudaEvent::new_timed()?;
        }
        if self.ev_draft_h2d_t0.is_empty() {
            self.ev_draft_h2d_t0 = CudaEvent::new_timed()?;
        }
        if self.ev_draft_h2d_t1.is_empty() {
            self.ev_draft_h2d_t1 = CudaEvent::new_timed()?;
        }
        if self.ev_draft_kern_t0.is_empty() {
            self.ev_draft_kern_t0 = CudaEvent::new_timed()?;
        }
        self.draft_embed_ms_cur = 0.0;
        self.draft_has_h2d_split = false;
        self.draft_has_kern_split = false;
        self.draft_trace_active = true;
        // SAFETY: `self.st` is a live CUDA stream and `ev_draft_t0` is initialized above.
        unsafe { self.ev_draft_t0.record_raw(self.st)? };
        Ok(())
    }

    #[inline]
    pub fn trace_draft_h2d_start(&mut self) -> Result<()> {
        if self.draft_trace_active && !self.recording && !self.draft_has_h2d_split {
            // SAFETY: `self.st` is a live CUDA stream and `ev_draft_h2d_t0` is timed.
            unsafe { self.ev_draft_h2d_t0.record_raw(self.st)? };
        }
        Ok(())
    }

    #[inline]
    pub fn trace_draft_h2d_end(&mut self) -> Result<()> {
        if self.draft_trace_active && !self.recording {
            // SAFETY: `self.st` is a live CUDA stream and `ev_draft_h2d_t1` is timed.
            unsafe { self.ev_draft_h2d_t1.record_raw(self.st)? };
            self.draft_has_h2d_split = true;
        }
        Ok(())
    }

    #[inline]
    pub fn trace_draft_kern_start(&mut self) -> Result<()> {
        if self.draft_trace_active && !self.recording && !self.draft_has_kern_split {
            // SAFETY: `self.st` is a live CUDA stream and `ev_draft_kern_t0` is timed.
            unsafe { self.ev_draft_kern_t0.record_raw(self.st)? };
            self.draft_has_kern_split = true;
        }
        Ok(())
    }

    pub fn launch_graph(&self, g: &CudaGraphExec) -> Result<()> {
        self.check_poisoned()?;
        if !self.graph_valid(g) {
            bail!(
                "refusing to replay stale CUDA graph (stamp={:?} != current={:?})",
                g.vmm_stamp(),
                self.vmm_state
            );
        }
        // SAFETY: `self.st` is a live CUDA stream and `g` passed VMM stamp validation.
        let res = unsafe { g.launch_raw(self.st) }.map_err(Into::into);
        if let Err(ref err) = res {
            if let Some(code) = sticky_cuda_code(err) {
                let _ = self
                    .sticky_fault
                    .compare_exchange(0, code, Ordering::AcqRel, Ordering::Acquire);
            }
        }
        res
    }

    /// # Safety
    /// `dst` must be valid device memory and `src` valid host memory of `bytes` length.
    pub unsafe fn h2d(&mut self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        memcpy_h2d_async_raw(dst, src, bytes, self.st).map_err(Into::into)
    }

    /// # Safety
    /// `dst` must be valid host memory and `src` valid device memory of `bytes` length.
    pub unsafe fn d2h(&mut self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        memcpy_d2h_async_raw(dst, src, bytes, self.st).map_err(Into::into)
    }

    pub fn zero_vram(&mut self, dst: u64, bytes: usize) -> Result<()> {
        unsafe { memset_async_raw(dst, 0, bytes, self.st) }.map_err(Into::into)
    }

    pub fn shift_rows(&mut self, by: isize) {
        let e = self.n_embd as isize;
        let f32_bytes = std::mem::size_of::<f32>() as isize;
        let shift_dev = |ptr: u64, floats: isize| -> u64 {
            ((ptr as i64) + (floats * f32_bytes) as i64) as u64
        };
        self.r = shift_dev(self.r, by * (self.streams_count as isize) * e);
        self.xn = shift_dev(self.xn, by * e);
        self.fo = shift_dev(self.fo, by * e);
        self.rl = shift_dev(self.rl, by * (self.n_expert as isize));
        let xq_stride = unsafe { strata_native_q8_1_bytes(self.n_embd as i32, 1) } as isize;
        self.xq = ((self.xq as i64) + (by * xq_stride) as i64) as u64;
        unsafe {
            if !self.h_rl.is_null() {
                self.h_rl = self.h_rl.offset(by * (self.n_expert as isize));
            }
            if !self.h_x.is_null() {
                self.h_x = self.h_x.offset(by * e);
            }
            if !self.h_cpu.is_null() {
                self.h_cpu = self.h_cpu.offset(by * e);
            }
            if !self.tok.is_null() {
                self.tok = self.tok.offset(by);
            }
        }
        self.at_dev = ((self.at_dev as i64) + (by * 2 * std::mem::size_of::<i64>() as isize) as i64) as u64;
        self.pos += by as i64;
    }

    pub fn dbg(&self, name: &str, il: isize, dev: u64, n: usize) {
        if !self.opt.dump || dev == 0 || n == 0 {
            return;
        }
        let mut h = vec![0.0f32; n];
        unsafe {
            if stream_synchronize(self.st).is_err() {
                return;
            }
            if memcpy_d2h_sync_raw(h.as_mut_ptr().cast(), dev, n * std::mem::size_of::<f32>()).is_err() {
                return;
            }
        }
        let mut sum = 0.0f64;
        let mut abs = 0.0f64;
        for &v in &h {
            sum += v as f64;
            abs += (v as f64).abs();
        }
        let f0 = h.first().copied().unwrap_or(0.0);
        let f1 = h.get(1).copied().unwrap_or(0.0);
        let f2 = h.get(2).copied().unwrap_or(0.0);
        eprintln!(
            "dump pos={} blk={} {:<8} n={} sum={:.6} abs={:.6} first={:.6} {:.6} {:.6}",
            self.pos, il, name, n, sum, abs, f0, f1, f2
        );
    }

    #[inline]
    pub fn room(&self, n: usize) -> usize {
        let cap = (1024i64 << self.room_key(n)).min(self.opt.max_context as i64);
        cap.max(0) as usize
    }

    #[inline]
    pub fn room_key(&self, n: usize) -> usize {
        let mut key = 0usize;
        let mut r = 1024i64;
        let target = self.pos + n as i64;
        while r < target {
            r *= 2;
            key += 1;
        }
        key
    }

    pub fn image_at(&self, row: i64) -> Option<&Image> {
        self.images
            .iter()
            .find(|im| row >= im.at && row < im.at + im.n as i64)
    }

    /// Writes `n_embd` floats for `token` at `row` into `dst`. Returns `true` if `row` is an image patch.
    ///
    /// # Safety
    /// `dst` must point to at least `self.n_embd` writable `f32` elements.
    pub unsafe fn input(&self, token: i32, row: i64, dst: *mut f32) -> Result<bool> {
        if let Some(im) = self.image_at(row) {
            let off = (row - im.at) as usize * self.n_embd;
            std::ptr::copy_nonoverlapping(im.rows.as_ptr().add(off), dst, self.n_embd);
            return Ok(true);
        }
        if token < 0 || (token as usize) >= self.n_vocab {
            bail!("a token id ({token}) is outside the vocabulary");
        }
        self.embed(token, dst)?;
        Ok(false)
    }

    /// # Safety
    /// `dst` must point to at least `self.n_embd` writable `f32` elements.
    pub unsafe fn embed(&self, token: i32, dst: *mut f32) -> Result<()> {
        if self.tok_embd.is_null() {
            bail!("token embedding table not loaded");
        }
        let row = self.tok_embd.add((token as usize) * self.tok_row);
        if self.tok_type == 0 {
            std::ptr::copy_nonoverlapping(row.cast::<f32>(), dst, self.n_embd);
        } else {
            check_rc(
                strata_ggml_to_float(self.tok_type as i32, row.cast(), dst, self.n_embd as i64),
                "strata_ggml_to_float(embed)",
            )?;
        }
        Ok(())
    }

    #[inline]
    pub fn snap_tokens(&self, t: usize) -> u32 {
        let most = t.saturating_sub(1);
        if most <= self.snap_places {
            return (1u32 << most) - 1;
        }
        let mut bits = 0u32;
        for i in 0..self.snap_places {
            bits |= 1u32 << (i * most / self.snap_places);
        }
        bits
    }
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        if self.bell_pending {
            let _card = OnCard::new(self.device, self.split);
            moe::bell_unwind(self);
        }
        // 1. Drop next_ first (recursive multi-GPU teardown).
        self.next.take();

        // 2. Activate this card's device context.
        let _card = OnCard::new(self.device, self.split);

        // 3. Signal mapper thread and join.
        self.map_quit.store(true, Ordering::Release);
        if let Some(h) = self.mapper.take() {
            let _ = h.join();
        }

        // 4. Signal follower thread and join.
        if let Some(h) = self.follower.take() {
            {
                let mut g = self.swap_m.lock().unwrap_or_else(|e| e.into_inner());
                self.swap_quit.store(true, Ordering::Release);
                *g = true;
            }
            self.swap_cv.notify_all();
            let _ = h.join();
        }

        // 5. Synchronize all streams before tearing down resources.
        unsafe {
            for st in [self.swap_st, self.up, self.rs, self.st] {
                if !st.is_null() {
                    let _ = stream_synchronize(st);
                }
            }
        }

        // 6. Destroy CPU workers, MMQ, CUDA graphs, cuBLAS, device/VMM/host allocations, events, streams.
        self.workers.take();
        self.stagers.take();
        self.mmq.take();
        self.passes.clear();
        self.tail.take();
        self.tail_picks.take();
        self.layers.clear();
        self.seqs.clear();
        self.blas_guard.take();
        self.blas = std::ptr::null_mut();

        for p in self.dev_allocs.drain(..) {
            unsafe {
                let _ = free(p);
            }
        }
        self.kv.clear();
        let _ = self.arena.unmap(0);
        let _ = self.stage_map.unmap(0);
        let _ = self.prompt_map.unmap(0);

        for p in self.host_allocs.drain(..) {
            unsafe {
                let _ = free_host(p);
            }
        }

        self.ev = 0;
        self.ev_row = std::array::from_fn(|_| CudaEvent::empty());
        self.ev_stage = [CudaEvent::empty(), CudaEvent::empty()];
        self.ev_ahead = CudaEvent::empty();
        self.ev_free = CudaEvent::empty();
        self.ev_in = [CudaEvent::empty(), CudaEvent::empty()];
        self.ev_out = [CudaEvent::empty(), CudaEvent::empty()];
        self.ev_hr = CudaEvent::empty();
        self.follow_fence = CudaEvent::empty();
        self.slots.clear();
        self.ev_draft_t0 = CudaEvent::empty();
        self.ev_draft_t1 = CudaEvent::empty();
        self.ev_draft_h2d_t0 = CudaEvent::empty();
        self.ev_draft_h2d_t1 = CudaEvent::empty();
        self.ev_draft_kern_t0 = CudaEvent::empty();
        self.ev_bell = CudaEvent::empty();
        self.swap_slots = Arc::new(Vec::new());

        // SAFETY: All streams were synchronized above and are destroyed once on teardown.
        unsafe {
            for st in [self.swap_st, self.up, self.rs, self.st] {
                if !st.is_null() {
                    let _ = stream_destroy(st);
                }
            }
        }
    }
}

struct RawStreamSink(CudaStreamRaw);

impl UploadSink for RawStreamSink {
    fn zero(&mut self, dst_ptr: u64, bytes: usize) -> strata_ple::Result<()> {
        unsafe { memset_async_raw(dst_ptr, 0, bytes, self.0) }
            .map_err(|e| strata_ple::PleError::Cuda(e.to_string()))
    }

    fn h2d(&mut self, dst_ptr: u64, src: &[u8]) -> strata_ple::Result<()> {
        unsafe { memcpy_h2d_async_raw(dst_ptr, src.as_ptr(), src.len(), self.0) }
            .map_err(|e| strata_ple::PleError::Cuda(e.to_string()))
    }
}

// ---- PolyEngineImpl ----

/// Concrete Rust inference engine combining `EngineCore` and a boxed `ArchModel`.
pub struct PolyEngineImpl {
    core: EngineCore,
    model: Box<dyn ArchModel>,
}

impl PolyEngineImpl {
    pub fn new(core: EngineCore, model: Box<dyn ArchModel>) -> Self {
        Self { core, model }
    }

    pub fn open(opts: EngineOptions) -> Result<Self> {
        Self::open_ex(opts, &[])
    }

    pub fn open_ex(mut opts: EngineOptions, kv: &[(&str, &str)]) -> Result<Self> {
        let verified = crate::kernels::verify_kernels_runtime()?;
        let kernel_cfg = crate::kernels::StrataKernelsConfig::from_env();
        crate::kernels::apply_kernels_config(&kernel_cfg)?;
        let b6_env = if kernel_cfg.b6_mmvq_rows >= 0 {
            Some(kernel_cfg.b6_mmvq_rows)
        } else {
            None
        };
        for &(k, v) in kv {
            opts.apply_option_kv(k, v)?;
        }
        let gg = Shards::open(&opts.model)?;
        let arch_name = gg.architecture().unwrap_or("").to_string();
        let kind = ArchKind::from_name(&arch_name)?;
        if opts.kv_format.is_quant()
            && !matches!(
                kind,
                ArchKind::Qwen35 | ArchKind::Qwen4Exp { .. } | ArchKind::BailingMoe3 { .. }
            )
        {
            bail!(
                "--kv quantized formats (q8_0/q4_0/iq4_nl) are only supported for qwen35moe, qwen4exp, qwen4exp_loop, bailingmoe3, and bailingmoe3_loop; this is a '{arch_name}' model"
            );
        }

        let mut cards = 1usize;
        let mut devices = 1i32;
        if !opts.layer_split.is_empty() {
            devices = device_count()?;
            cards = devices.max(1) as usize;
        }
        if let Ok(v) = std::env::var("STRATA_POLY_CARDS") {
            if !opts.layer_split.is_empty() {
                if let Ok(n) = v.trim().parse::<usize>() {
                    cards = n.max(1);
                }
            }
        }

        let mut starts = Vec::new();
        if cards > 1 {
            let blocks = gg
                .get(&format!("{arch_name}.block_count"))
                .and_then(|v| v.as_i64())
                .ok_or_else(|| anyhow!("the GGUF has no {arch_name}.block_count"))?;
            let nextn = gg
                .get(&format!("{arch_name}.nextn_predict_layers"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let was = get_device()?;
            starts = layer_starts(&opts.layer_split, &gg, (blocks - nextn) as usize, cards)?;
            set_device(was)?;
        }

        if let Ok(v) = std::env::var("STRATA_BLOCKING_SYNC") {
            if v.trim().parse::<i32>().unwrap_or(0) != 0 {
                let was = get_device()?;
                for d in 0..devices.max(1) {
                    set_device(d)?;
                    if let Err(e) = set_device_flags(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC) {
                        eprintln!("strata-poly: card {d}: could not set blocking sync ({e})");
                    }
                }
                set_device(was)?;
            }
        }

        if starts.is_empty() {
            let dev = get_device().unwrap_or(0);
            let mut model = crate::arch::create_arch_with_b6(kind, b6_env)?;
            let mut core = EngineCore::new(gg, None, opts.clone(), dev, verified);
            core.load(model.as_mut(), opts)?;
            return Ok(Self { core, model });
        }

        drop(gg);
        let mut built: Vec<PolyEngineImpl> = Vec::with_capacity(starts.len());
        let mut shared_window = 0i32;
        let mut shared_workers: Option<Arc<WorkersCtx>> = None;
        for (k, &start) in starts.iter().enumerate() {
            let last = k + 1 == starts.len();
            let mut so = opts.clone();
            if !last {
                so.draft = false;
                so.draft_model.clear();
            }
            if k > 0 {
                so.window = shared_window;
            }
            let dev = (k as i32) % devices.max(1);
            set_device(dev)?;
            let shard_gg = Shards::open(&so.model)?;
            let mut model = crate::arch::create_arch_with_b6(kind, b6_env)?;
            let mut core = EngineCore::new(shard_gg, None, so.clone(), dev, verified);
            core.lo = start;
            core.end = if last { -1 } else { starts[k + 1] as isize };
            core.split = true;
            if let Some(ref w) = shared_workers {
                core.workers = Some(Arc::clone(w));
            }
            core.load(model.as_mut(), so)
                .with_context(|| format!("card {k}"))?;
            if k == 0 {
                shared_window = core.opt.window;
                shared_workers = core.workers.clone();
            }
            built.push(PolyEngineImpl { core, model });
        }
        set_device(0)?;
        let mut head: Option<Box<PolyEngineImpl>> = None;
        for mut item in built.into_iter().rev() {
            item.core.next = head;
            head = Some(Box::new(item));
        }
        let first = *head.unwrap();
        let mut cur = Some(&first);
        let mut k = 0usize;
        while let Some(e) = cur {
            eprintln!(
                "strata-poly: layers {} to {} on card {}: {} of {} routed experts in VRAM ({:.1} GiB)",
                e.core.lo,
                e.core.hi.saturating_sub(1),
                k,
                e.core.cached,
                e.core.n_moe * e.core.n_expert,
                (e.core.exp_at as f64) / ((1u64 << 30) as f64)
            );
            cur = e.core.next.as_deref();
            k += 1;
        }
        Ok(first)
    }

    pub fn core(&self) -> &EngineCore {
        &self.core
    }

    pub fn core_mut(&mut self) -> &mut EngineCore {
        &mut self.core
    }

    pub fn last_draft_timing(&self) -> Option<DraftTimingSample> {
        self.core
            .last_draft_timing
            .or_else(|| self.core.next.as_ref().and_then(|n| n.last_draft_timing()))
    }

    pub fn model(&self) -> &dyn ArchModel {
        self.model.as_ref()
    }

    pub fn model_mut(&mut self) -> &mut dyn ArchModel {
        self.model.as_mut()
    }

    pub fn bind(&mut self, seq: i32) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = state::bind(&mut self.core, self.model.as_mut(), seq);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    pub fn sequences(&self) -> usize {
        self.core.seqs.len().max(1)
    }

    pub fn bound(&self) -> usize {
        self.core.bound
    }

    pub fn step(&mut self, seqs: &[i32], tokens: &[i32]) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = step::step(&mut self.core, self.model.as_mut(), seqs, tokens);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    pub fn copy_seq(&mut self, from: i32, to: i32) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = state::copy_seq(&mut self.core, self.model.as_mut(), from, to);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    pub fn resize_cache(&mut self, mib: i32) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        self.unfreeze_experts()?;
        let res_card = cache::resize_card_cache(&mut self.core, mib);
        let mut res = self.core.guard_sticky(res_card).map_err(map_host_err);
        if res.is_ok() {
            if let Some(ref mut next) = self.core.next {
                res = next.resize_cache(mib);
            }
        }
        let refreeze = self.refreeze_experts();
        res?;
        refreeze
    }

    pub fn unfreeze_experts(&mut self) -> strata_host::Result<()> {
        if self.core.freeze_experts {
            self.core.freeze_experts = false;
        }
        if let Some(ref mut next) = self.core.next {
            next.unfreeze_experts()?;
        }
        Ok(())
    }

    pub fn refreeze_experts(&mut self) -> strata_host::Result<()> {
        if self.core.freeze_experts_asked {
            self.core.freeze_experts = true;
        }
        if let Some(ref mut next) = self.core.next {
            next.refreeze_experts()?;
        }
        Ok(())
    }

    pub fn save_profile(&self) -> strata_host::Result<()> {
        cache::save_profile(&self.core).map_err(map_host_err)
    }

    pub fn vram_free_mib(&self) -> i64 {
        let _card = OnCard::new(self.core.device, self.core.split);
        match mem_get_info() {
            Ok((mut free, mut total)) => {
                cache::cap_vram_info(self.core.opt.vram_cap_mib, &mut free, &mut total);
                let mut mib = (free >> 20) as i64;
                if let Some(ref next) = self.core.next {
                    mib = mib.min(next.vram_free_mib());
                }
                mib
            }
            Err(_) => -1,
        }
    }

    pub fn cached_experts(&self) -> i32 {
        self.core.cached as i32
            + self
                .core
                .next
                .as_ref()
                .map_or(0, |n| n.cached_experts())
    }

    pub fn total_experts(&self) -> i32 {
        (self.core.n_moe * self.core.n_expert) as i32
            + self
                .core
                .next
                .as_ref()
                .map_or(0, |n| n.total_experts())
    }

    pub fn full_experts(&self) -> i32 {
        self.core.full_cached as i32
            + self
                .core
                .next
                .as_ref()
                .map_or(0, |n| n.full_experts())
    }

    pub fn cached_gib(&self) -> f64 {
        (self.core.exp_at as f64) / ((1u64 << 30) as f64)
            + self.core.next.as_ref().map_or(0.0, |n| n.cached_gib())
    }

    pub fn full_gib(&self) -> f64 {
        (self.core.full_bytes as f64) / ((1u64 << 30) as f64)
            + self.core.next.as_ref().map_or(0.0, |n| n.full_gib())
    }

    pub fn reserve_mib(&self) -> i32 {
        self.core.reserve_mib
    }

    pub fn threads(&self) -> i32 {
        self.core
            .workers
            .as_ref()
            .map_or(0, |w| w.threads())
    }

    pub fn numa_node(&self) -> i32 {
        self.core.node
    }

    pub fn numa_share(&self) -> f64 {
        self.core.node_share
    }

    pub fn stats(&self) -> Stats {
        let mut s = self.core.stats;
        let mut cur = self.core.next.as_deref();
        while let Some(n) = cur {
            let ns = n.core.stats;
            s.gpu_experts += ns.gpu_experts;
            s.cpu_experts += ns.cpu_experts;
            s.staged_experts += ns.staged_experts;
            s.batch_cached += ns.batch_cached;
            s.batch_staged += ns.batch_staged;
            s.swapped_experts += ns.swapped_experts;
            s.tail_experts += ns.tail_experts;
            s.cpu_ms += ns.cpu_ms;
            s.route_wait_ms += ns.route_wait_ms;
            cur = n.core.next.as_deref();
        }
        s
    }

    pub fn meta_u(&self, key: &str, fallback: i64) -> i64 {
        self.core.meta_u(key, fallback)
    }

    pub fn read_draft_calls_for_test(&self) -> i64 {
        if let Some(ref next) = self.core.next {
            next.read_draft_calls_for_test()
        } else {
            self.core.read_draft_calls
        }
    }
}

impl PolyEngine for PolyEngineImpl {
    fn reset(&mut self) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = (|| -> Result<()> {
            let _card = OnCard::new(self.core.device, self.core.split)?;
            vmm::end_read_with(&mut self.core, self.model.as_mut())?;
            if !self.core.st.is_null() && self.core.state != 0 && self.core.state_n > 0 {
                // SAFETY: `self.core.state` and `self.core.st` are valid allocated device/stream handles.
                unsafe {
                    memset_async_raw(
                        self.core.state,
                        0,
                        self.core.state_n * std::mem::size_of::<f32>(),
                        self.core.st,
                    )?;
                }
            }
            Ok(())
        })();
        self.core.guard_sticky(res).map_err(map_host_err)?;
        self.core.pos = 0;
        self.core.ahead_pos = -1;
        self.core.last_window_t = 0;
        self.core.windowed = false;
        self.core.win = 0;
        self.core.eval_picks = false;
        self.core.logits_stale = false;
        self.model.on_reset(&self.core);
        if let Some(ref mut next) = self.core.next {
            next.reset()?;
        }
        Ok(())
    }

    fn n_vocab(&self) -> usize {
        self.core.n_vocab
    }

    fn n_embd(&self) -> usize {
        self.core.n_embd
    }

    fn max_context(&self) -> usize {
        self.core.opt.max_context.max(0) as usize
    }

    fn pos(&self) -> i64 {
        self.core.pos
    }

    fn max_rows(&self) -> usize {
        self.core.rows
    }

    fn eval(&mut self, tokens: &[i32], want_logits: bool) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = step::eval(&mut self.core, self.model.as_mut(), tokens, want_logits);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn logits(&self) -> &[f32] {
        if let Some(ref next) = self.core.next {
            return next.logits();
        }
        if self.core.logits_stale || self.core.h_logits.is_null() || self.core.n_vocab == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.core.h_logits, self.core.n_vocab) }
        }
    }

    fn max_window(&self) -> usize {
        self.core.opt.window.max(0) as usize
    }

    fn window(&mut self, tokens: &[i32]) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = step::window(&mut self.core, self.model.as_mut(), tokens);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn logits_of(&self, i: usize) -> &[f32] {
        if let Some(ref next) = self.core.next {
            return next.logits_of(i);
        }
        if self.core.logits_stale
            || i >= self.core.last_window_t
            || self.core.h_wlogits.is_null()
            || self.core.n_vocab == 0
        {
            &[]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    self.core.h_wlogits.add(i * self.core.n_vocab),
                    self.core.n_vocab,
                )
            }
        }
    }

    fn keep(&mut self, n: usize) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = step::keep(&mut self.core, self.model.as_mut(), n);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn drafts(&self) -> bool {
        if let Some(ref next) = self.core.next {
            next.drafts()
        } else {
            self.core.draft
        }
    }

    fn draft_window(&self) -> usize {
        if let Some(ref next) = self.core.next {
            next.draft_window()
        } else {
            self.model.draft_window()
        }
    }

    fn draft_parallel(&self) -> bool {
        if let Some(ref next) = self.core.next {
            next.draft_parallel()
        } else {
            self.model.draft_parallel()
        }
    }

    fn draft(&mut self, token: i32, i: usize) -> strata_host::Result<(i32, f32)> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = draft::draft(&mut self.core, self.model.as_mut(), token, i);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn took_record(&mut self) -> bool {
        let later = self
            .core
            .next
            .as_mut()
            .map_or(false, |n| n.took_record());
        std::mem::replace(&mut self.core.recorded, false) || later
    }

    fn state_bytes(&self) -> usize {
        let extra = self.model.extra_bytes(&self.core);
        self.core.card_state_bytes(extra)
            + self
                .core
                .next
                .as_ref()
                .map_or(0, |n| n.state_bytes())
    }

    fn row_bytes(&self) -> usize {
        self.model.card_row_bytes(&self.core)
            + self.core.next.as_ref().map_or(0, |n| n.row_bytes())
    }

    fn save_state(&mut self, dst: &mut [u8]) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = state::save_state(&mut self.core, self.model.as_ref(), dst);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn load_state(&mut self, src: &[u8], pos: i64) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = state::load_state(&mut self.core, self.model.as_mut(), src, pos);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn save_rows(&mut self, first: i64, n: i64, dst: &mut [u8]) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = state::save_rows(&mut self.core, self.model.as_mut(), first, n, dst);
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn load_rows(
        &mut self,
        src: &[u8],
        from: i64,
        count: i64,
        first: i64,
        n: i64,
    ) -> strata_host::Result<()> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = state::load_rows(
            &mut self.core,
            self.model.as_mut(),
            src,
            from,
            count,
            first,
            n,
        );
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn trim_kv(&mut self, end: i64) -> strata_host::Result<usize> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = vmm::trim_card_kv(&mut self.core, end);
        let mut freed = self.core.guard_sticky(res).map_err(map_host_err)?;
        if let Some(ref mut next) = self.core.next {
            freed += next.trim_kv(end)?;
        }
        Ok(freed)
    }

    fn mind_vram(&mut self) -> strata_host::Result<bool> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = cache::mind_card_vram(&mut self.core);
        let mut changed = self.core.guard_sticky(res).map_err(map_host_err)?;
        if let Some(ref mut next) = self.core.next {
            if next.mind_vram()? {
                changed = true;
            }
        }
        Ok(changed)
    }

    fn max_read(&self) -> usize {
        self.core.read_rows
    }

    fn read(
        &mut self,
        tokens: &[i32],
        marks: &mut [(i32, &mut [u8])],
        progress: Option<&mut dyn FnMut(i32, i32) -> bool>,
    ) -> strata_host::Result<bool> {
        self.core.check_poisoned().map_err(map_host_err)?;
        let res = read::read(
            &mut self.core,
            self.model.as_mut(),
            tokens,
            marks,
            progress,
        );
        self.core.guard_sticky(res).map_err(map_host_err)
    }

    fn eval_picks(&mut self) -> strata_host::Result<()> {
        let mut cur = self;
        while let Some(ref mut next) = cur.core.next {
            cur = next.as_mut();
        }
        cur.core.eval_picks = true;
        Ok(())
    }

    fn picked(&self, i: usize) -> Option<i32> {
        if let Some(ref next) = self.core.next {
            return next.picked(i);
        }
        if self.core.h_picks.is_null()
            || i >= self.core.last_window_t
            || i >= self.core.h_picks_len
        {
            None
        } else {
            let tok = unsafe { (*self.core.h_picks.add(i)).token };
            if tok < 0 {
                None
            } else {
                Some(tok)
            }
        }
    }

    fn sees(&self) -> bool {
        self.model.sees()
    }

    fn whole(&self, at: i64, m: i64) -> i64 {
        self.model.whole(&self.core, at, m)
    }

    fn images(&mut self, images: &[HostImage<'_>]) -> strata_host::Result<()> {
        let mut owned = Vec::with_capacity(images.len());
        let mut prev_end = 0i64;
        for (idx, im) in images.iter().enumerate() {
            if im.n < 1
                || im.nx < 1
                || im.n % im.nx != 0
                || im.rows.len() < (im.n as usize).saturating_mul(self.core.n_embd)
                || im.at < if idx == 0 { 0 } else { prev_end }
            {
                return Err(HostError::InvalidArgument(
                    "images: a picture's rows are not a grid, or the pictures are out of order"
                        .into(),
                ));
            }
            prev_end = im.at + im.n as i64;
            owned.push(Image {
                at: im.at,
                n: im.n,
                nx: im.nx,
                rows: im.rows.to_vec(),
            });
        }
        if let Some(ref mut next) = self.core.next {
            next.images(images)?;
        }
        self.core.images = owned;
        self.core.images_set += 1;
        Ok(())
    }
}

#[inline]
fn map_host_err(err: anyhow::Error) -> HostError {
    HostError::Engine(err.to_string())
}

fn layer_starts(split: &str, file: &Shards, n_layer: usize, cards: usize) -> Result<Vec<usize>> {
    if split.is_empty() || cards < 2 {
        return Ok(Vec::new());
    }
    let mut starts = vec![0usize];
    if split != "auto" {
        for s in split.split(',') {
            let v: usize = s.trim().parse().map_err(|_| {
                anyhow!(
                    "--layer-split {split}: the first layer of each later card, rising, between 1 and {} (\"auto\" shares them out by each card's free VRAM)",
                    n_layer.saturating_sub(2)
                )
            })?;
            if v <= *starts.last().unwrap() || v + 2 > n_layer {
                bail!(
                    "--layer-split {split}: the first layer of each later card, rising, between 1 and {} (\"auto\" shares them out by each card's free VRAM)",
                    n_layer.saturating_sub(2)
                );
            }
            starts.push(v);
        }
        if starts.len() > cards {
            bail!(
                "--layer-split {split} is for {} cards; this process sees {cards}",
                starts.len()
            );
        }
        return Ok(starts);
    }
    if n_layer < 2 * cards {
        bail!("the model has too few layers to split them on {cards} cards");
    }
    let mut before = vec![0.0f64; n_layer + 1];
    let mut head = 0.0f64;
    file.each(|t| {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some((num_str, _)) = rest.split_once('.') {
                if let Ok(il) = num_str.parse::<usize>() {
                    if let Ok(p) = file.payload(t) {
                        if il < n_layer {
                            before[il + 1] += p as f64;
                        } else {
                            head += p as f64;
                        }
                    }
                }
            }
        } else if t.name == "output.weight" {
            if let Ok(p) = file.payload(t) {
                head += p as f64;
            }
        }
    });
    if file.find("output.weight").is_none() {
        if let Some(te) = file.find("token_embd.weight") {
            if let Ok(p) = file.payload(te) {
                head += p as f64;
            }
        }
    }
    for il in 0..n_layer {
        before[il + 1] += before[il];
    }
    let beside = 1.5 * ((1u64 << 30) as f64);
    let mut room = vec![0.0f64; cards];
    let mut all_room = 0.0f64;
    for d in 0..cards {
        set_device(d as i32)?;
        let (free_b, _) = mem_get_info()?;
        let r = ((free_b as f64) - beside - if d == cards - 1 { head } else { 0.0 })
            .max((1u64 << 28) as f64);
        room[d] = r;
        all_room += r;
    }
    let mut share = 0.0f64;
    for d in 1..cards {
        share += room[d - 1] / all_room;
        let mut il = starts.last().unwrap() + 1;
        while il < n_layer - 2 * (cards - d) && before[il] < share * before[n_layer] {
            il += 1;
        }
        starts.push(il);
    }
    Ok(starts)
}

// Keep unused C char type import quiet when compiling on platforms where FFI strings are wrapped elsewhere.
#[allow(dead_code)]
type _UnusedChar = c_char;
#[allow(dead_code)]
type _UnusedVoid = c_void;

#[cfg(test)]
pub(crate) fn test_unique_temp_path(tag: &str, ext: &str) -> std::path::PathBuf {
    static TEST_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TEST_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{tag}_{}_{seq}.{ext}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_ple::Shards;

    #[test]
    fn kv_fmt_round_trip() {
        for (raw, code, q) in [
            ("fp16", 0, false),
            ("f16", 0, false),
            ("q8_0", 1, true),
            ("q4_0", 2, true),
            ("iq4_nl", 3, true),
        ] {
            let fmt = KvFmt::from_str_opt(raw).unwrap();
            assert_eq!(fmt.kind(), code);
            assert_eq!(fmt.is_quant(), q);
            assert_eq!(KvFmt::from_i32(code).unwrap(), fmt);
        }
        assert!(KvFmt::from_str_opt("fp8").is_err());
        assert!(KvFmt::from_i32(4).is_err());
    }

    #[test]
    fn options_apply_kv_parity() {
        let mut o = EngineOptions::default();
        o.apply_option_kv("--model", "test.gguf").unwrap();
        o.apply_option_kv("--max-context", "16384").unwrap();
        o.apply_option_kv("--kv", "iq4_nl").unwrap();
        o.apply_option_kv("--no-gpu-experts", "1").unwrap();
        o.apply_option_kv("--kv-whole", "1").unwrap();
        o.apply_option_kv("--halves", "0").unwrap();
        o.apply_option_kv("--card-picks", "1").unwrap();
        o.apply_option_kv("--stream-stage", "-1").unwrap();
        assert_eq!(o.model, "test.gguf");
        assert_eq!(o.max_context, 16384);
        assert_eq!(o.kv_format, KvFmt::IQ4Nl);
        assert!(!o.gpu_experts);
        assert!(!o.kv_grow);
        assert_eq!(o.halves, 0);
        assert_eq!(o.card_picks, 1);
        assert_eq!(o.stream_stage, -1);
        assert!(o.apply_option_kv("--vram-cap-mib", "-2").is_err());
    }

    #[test]
    fn snap_tokens_and_room_calculations() {
        let p = test_unique_temp_path("strata_mod_empty", "gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &buf).unwrap();
        let shards = Shards::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);

        let mut core = EngineCore::new(
            shards,
            None,
            EngineOptions::default(),
            0,
            verify_kernels_runtime().unwrap(),
        );
        core.snap_places = 3;
        assert_eq!(core.snap_tokens(1), 0);
        assert_eq!(core.snap_tokens(4), 0b111);
        assert_eq!(core.snap_tokens(8), (1 << 0) | (1 << 2) | (1 << 4));

        core.opt.max_context = 8192;
        core.pos = 0;
        assert_eq!(core.room_key(1), 0);
        assert_eq!(core.room(1), 1024);
        core.pos = 1024;
        assert_eq!(core.room_key(1), 1);
        assert_eq!(core.room(1), 2048);
        core.pos = 8192;
        assert_eq!(core.room(1), 8192);
    }

    #[test]
    fn seq_state_and_seq_buf_bound_and_parked() {
        let p = test_unique_temp_path("strata_seq_empty", "gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &buf).unwrap();
        let shards = Shards::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);

        let mut core = EngineCore::new(
            shards,
            None,
            EngineOptions::default(),
            0,
            verify_kernels_runtime().unwrap(),
        );
        core.opt.max_context = 100;
        core.bound = 0;
        core.state = 0x1000;
        core.bufs.push(SeqBuf {
            p: 0x2000,
            bytes: 64,
            per: 1,
        });
        core.bufs.push(SeqBuf {
            p: 0x10_0000,
            bytes: 512,
            per: 0,
        });
        let mut s0 = Seq::default();
        s0.state = 0; // bound slot has empty bufs
        let mut s1 = Seq::default();
        s1.state = 0x5000;
        s1.bufs.push(SeqBuf {
            p: 0x6000,
            bytes: 64,
            per: 1,
        });
        s1.bufs.push(SeqBuf {
            p: 0x20_0000,
            bytes: 512,
            per: 0,
        });
        core.seqs = vec![s0, s1];

        assert_eq!(core.seq_state(0, 0), 0);
        assert_eq!(core.seq_buf(0, 0), 0);
        assert_eq!(core.seq_state(0, 0x1100), 0x1100);
        assert_eq!(core.seq_buf(0, 0x2000), 0x2000);
        assert_eq!(core.seq_buf(0, 0x10_0120), 0x10_0120);
        assert_eq!(core.seq_state(1, 0x1100), 0x5100);
        assert_eq!(core.seq_buf(1, 0x2000), 0x6000);
        assert_eq!(core.seq_buf(1, 0x2000 + 320), 0x6000 + 320); // interior kv_alloc offset
        assert_eq!(core.seq_buf(1, 0x10_0180), 0x20_0180); // interior seq_alloc offset
        assert_eq!(core.seq_buf(1, 0x10_0000 + 512), 0); // past end of seq_alloc
        assert_eq!(core.seq_buf(1, 0x9999), 0);
    }

    #[test]
    fn picked_respects_last_window_t_and_h_picks_len() {
        struct DummyArch;
        impl ArchModel for DummyArch {
            fn load_geometry(&mut self, _core: &mut EngineCore) -> Result<()> {
                Ok(())
            }
            fn load_layer(&mut self, _core: &mut EngineCore, _il: usize) -> Result<()> {
                Ok(())
            }
            fn recurrent_floats(&self) -> usize {
                0
            }
            fn alloc_caches(&mut self, _core: &mut EngineCore) -> Result<()> {
                Ok(())
            }
            fn card_row_bytes(&self, _core: &EngineCore) -> usize {
                0
            }
            fn save_card_rows(
                &mut self,
                _core: &mut EngineCore,
                _first: i64,
                _n: i64,
                _dst: &mut [u8],
            ) -> Result<()> {
                Ok(())
            }
            fn load_card_rows(
                &mut self,
                _core: &mut EngineCore,
                _src: &[u8],
                _from: i64,
                _count: i64,
                _first: i64,
                _n: i64,
            ) -> Result<()> {
                Ok(())
            }
            fn save_layer(
                &self,
                _core: &mut EngineCore,
                _il: usize,
                _pos: i64,
                _dst: &mut [u8],
            ) -> Result<()> {
                Ok(())
            }
            fn assign_scratch(&mut self, _core: &mut EngineCore) {}
            fn widest(&self) -> usize {
                0
            }
            fn shift_rows(&mut self, _core: &mut EngineCore, _by: isize) {}
            fn layer_head(&mut self, _core: &mut EngineCore, _il: usize, _n: usize) -> Result<()> {
                Ok(())
            }
            fn layer_tail(&mut self, _core: &mut EngineCore, _il: usize, _n: usize) -> Result<()> {
                Ok(())
            }
            fn output_rows(
                &mut self,
                _core: &mut EngineCore,
                _first: usize,
                _rows: usize,
                _h: u64,
            ) -> Result<()> {
                Ok(())
            }
            fn route(
                &self,
                _core: &EngineCore,
                _il: usize,
                _logits: &[f32],
                _token: i32,
                _ids: &mut [i32],
                _w: &mut [f32],
                _tmp: &mut [f32],
            ) {
            }
            fn moe_shared(&mut self, _core: &mut EngineCore, _il: usize, _n: usize) -> Result<()> {
                Ok(())
            }
        }

        let p = test_unique_temp_path("strata_picks_empty", "gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &buf).unwrap();
        let shards = Shards::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);

        let mut picks_buf = [
            StrataLikeliest {
                token: 42,
                prob: 1.0,
            },
            StrataLikeliest {
                token: 99,
                prob: 0.5,
            },
        ];
        let mut core = EngineCore::new(
            shards,
            None,
            EngineOptions::default(),
            0,
            verify_kernels_runtime().unwrap(),
        );
        core.h_picks = picks_buf.as_mut_ptr();
        core.h_picks_len = 1; // e.g. --window 1 --batch 0
        core.last_window_t = 2; // even if larger, capped by h_picks_len
        let eng = PolyEngineImpl::new(core, Box::new(DummyArch));
        assert_eq!(eng.picked(0), Some(42));
        assert_eq!(eng.picked(1), None);

        let mut core2 = eng.core;
        core2.h_picks_len = 2;
        core2.last_window_t = 0;
        let eng2 = PolyEngineImpl::new(core2, Box::new(DummyArch));
        assert_eq!(eng2.picked(0), None);
    }

    #[test]
    fn swap_pick_and_call_sentinels_default_minus_one() {
        let pick = SwapPick::default();
        assert_eq!(pick.il, -1);
        assert_eq!(pick.e, 0);
        assert_eq!(pick.recent, 0.0);
        assert_eq!(pick.prior, 0);

        let call = Call::default();
        assert_eq!(call.mark, -1);

        let layer = Layer::default();
        assert_eq!(layer.trade, -1);
        assert_eq!(layer.card, -1);

        let seq = Seq::default();
        assert_eq!(seq.ahead_pos, -1);
    }

    #[test]
    fn freeze_experts_option_and_unfreeze_refreeze_roundtrip() {
        let p = test_unique_temp_path("strata_freeze_opt", "gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &buf).unwrap();
        let shards = Shards::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);

        let mut opts = EngineOptions::default();
        opts.freeze_experts = true;
        let mut core = EngineCore::new(
            shards,
            None,
            opts,
            0,
            verify_kernels_runtime().unwrap(),
        );
        core.freeze_experts = core.opt.freeze_experts;
        core.freeze_experts_asked = core.freeze_experts;
        let mut eng = PolyEngineImpl::new(
            core,
            Box::new(crate::arch::qwen4exp::Qwen4Exp::new(false)),
        );

        assert!(eng.core().freeze_experts);
        eng.unfreeze_experts().unwrap();
        assert!(!eng.core().freeze_experts);
        eng.refreeze_experts().unwrap();
        assert!(eng.core().freeze_experts);
    }

    #[test]
    fn sticky_cuda_fault_poisons_engine_and_blocks_subsequent_calls() {
        let p = test_unique_temp_path("strata_sticky_poison", "gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &buf).unwrap();
        let shards = Shards::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);

        for code in [700, 719, 802] {
            let p_iter = test_unique_temp_path(&format!("strata_sticky_poison_{code}"), "gguf");
            std::fs::write(&p_iter, &buf).unwrap();
            let iter_shards = Shards::open(&p_iter).unwrap();
            let _ = std::fs::remove_file(&p_iter);
            let mut core = EngineCore::new(
                iter_shards,
                None,
                EngineOptions::default(),
                0,
                verify_kernels_runtime().unwrap(),
            );
            // Non-sticky error must not poison.
            let non_sticky: anyhow::Error = strata_cuda::CudaError::Runtime {
                what: "eventQuery".to_string(),
                code: 600,
                message: "not ready".to_string(),
            }
            .into();
            assert!(!core.poison_if_sticky(&non_sticky));
            assert!(!core.is_poisoned());

            // Sticky fault (700/719/802) must transition to Poisoned and block further ops.
            let sticky: anyhow::Error = strata_cuda::CudaError::Runtime {
                what: "launch".to_string(),
                code,
                message: format!("fault {code}"),
            }
            .into();
            let err = core.guard_sticky::<()>(Err(sticky)).unwrap_err();
            assert!(err.to_string().contains("fault"));
            assert!(core.is_poisoned());
            assert_eq!(core.poisoned_state().unwrap().code(), Some(code));
            let mut eng = PolyEngineImpl::new(
                core,
                Box::new(crate::arch::qwen4exp::Qwen4Exp::new(false)),
            );
            assert!(eng.eval(&[1], false).unwrap_err().to_string().contains("engine poisoned"));
            assert!(eng.reset().unwrap_err().to_string().contains("engine poisoned"));
        }
        drop(shards);
    }
}
