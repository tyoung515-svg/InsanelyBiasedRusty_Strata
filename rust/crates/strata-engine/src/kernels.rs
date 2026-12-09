//! Complete FFI bindings and safe RAII wrappers for `strata_kernels.dll` (`src/poly/strata_kernels_c_api.h`).

use std::ffi::{c_char, c_void, CStr};
use std::marker::{PhantomData, PhantomPinned};
use std::mem::{offset_of, size_of};
use std::ptr::NonNull;

pub const STRATA_KERNELS_ABI_VERSION: i32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    #[error("{op}: {message}")]
    Call { op: String, message: String },
    #[error("strata_kernels ABI mismatch: expected {expected}, got {actual}")]
    AbiMismatch { expected: i32, actual: i32 },
}

pub type KernelResult<T> = std::result::Result<T, KernelError>;

// ---- Opaque Handles ----

#[repr(C)]
pub struct StrataBlasCtx {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
pub struct StrataMmqCtx {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

#[repr(C)]
pub struct StrataWorkers {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// ---- Flat C-ABI Structs ----

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StrataKernelsRuntimeInfo {
    pub abi_version: i32,
    pub cudart_version: i32,
    pub cudart_module_handle: u64,
    pub dual_dll_detected: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataKernelsConfig {
    pub b6_mmvq_rows: i32,
    pub multi_exact: i32,
    pub wave_off: i32,
    pub tsum: i32,
    pub no_mmvq_rows2: i32,
    pub q8_packed: i32,
    pub q6_packed: i32,
    pub q2_warp: i32,
    pub mmvq_il_rows: i32,
    pub worker_spins: i32,
}

impl Default for StrataKernelsConfig {
    fn default() -> Self {
        Self {
            b6_mmvq_rows: -1,
            multi_exact: -1,
            wave_off: -1,
            tsum: -1,
            no_mmvq_rows2: -1,
            q8_packed: -1,
            q6_packed: -1,
            q2_warp: -2,
            mmvq_il_rows: -1,
            worker_spins: -1,
        }
    }
}

impl StrataKernelsConfig {
    /// Reads all DLL-side kernel environment knobs once from the Rust process environment.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("STRATA_B6_MMVQ_ROWS") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.b6_mmvq_rows = trimmed.parse::<i32>().unwrap_or(0).max(0);
            }
        }
        if let Ok(v) = std::env::var("STRATA_MMVQ_WAVE") {
            cfg.wave_off = if v.trim() == "0" { 1 } else { 0 };
        }
        if let Ok(v) = std::env::var("STRATA_TSUM") {
            cfg.tsum = if v.starts_with('1') { 1 } else { 0 };
        }
        if let Ok(v) = std::env::var("STRATA_NO_MMVQ_ROWS2") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.no_mmvq_rows2 = if trimmed.starts_with('0') { 0 } else { 1 };
            }
        }
        if let Ok(v) = std::env::var("STRATA_Q8_PACKED") {
            cfg.q8_packed = if v == "1" { 1 } else { 0 };
        }
        if let Ok(v) = std::env::var("STRATA_Q6_PACKED") {
            cfg.q6_packed = if v == "1" { 1 } else { 0 };
        }
        if let Ok(v) = std::env::var("STRATA_Q2_WARP") {
            if !v.is_empty() {
                cfg.q2_warp = if v.starts_with('0') { 0 } else { 1 };
            }
        }
        if let Ok(v) = std::env::var("STRATA_WORKER_SPINS") {
            if let Ok(n) = v.trim().parse::<i32>() {
                if n >= 0 {
                    cfg.worker_spins = n;
                }
            }
        }
        cfg
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataKvq8 {
    pub codes: *const i8,
    pub scales: *const u16,
    pub kind: i32,
    pub _pad: i32,
}

impl Default for StrataKvq8 {
    fn default() -> Self {
        Self {
            codes: std::ptr::null(),
            scales: std::ptr::null(),
            kind: 0,
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StrataLikeliest {
    pub token: i32,
    pub prob: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataScaledRows {
    pub x: [*const f32; 32],
    pub acc: [*mut f32; 32],
    pub w: [f32; 32],
}

impl Default for StrataScaledRows {
    fn default() -> Self {
        Self {
            x: [std::ptr::null(); 32],
            acc: [std::ptr::null_mut(); 32],
            w: [0.0; 32],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StrataRope {
    pub theta_scale: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub corr0: f32,
    pub corr1: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataMmvqSlots {
    pub w: [*const c_void; 8],
    pub x: [*const c_void; 8],
    pub y: [*mut f32; 8],
}

impl Default for StrataMmvqSlots {
    fn default() -> Self {
        Self {
            w: [std::ptr::null(); 8],
            x: [std::ptr::null(); 8],
            y: [std::ptr::null_mut(); 8],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataMmvqIds {
    pub table: *const *const c_void,
    pub ids: *const i32,
    pub offset: usize,
    pub x: *const c_void,
    pub x_stride: usize,
    pub x_every: i32,
    pub _pad: i32,
    pub y: *mut f32,
    pub y_stride: usize,
}

impl Default for StrataMmvqIds {
    fn default() -> Self {
        Self {
            table: std::ptr::null(),
            ids: std::ptr::null(),
            offset: 0,
            x: std::ptr::null(),
            x_stride: 0,
            x_every: 0,
            _pad: 0,
            y: std::ptr::null_mut(),
            y_stride: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataMmvqMany {
    pub w: [*const c_void; 8],
    pub x_q8_1: [*const c_void; 8],
    pub y: [*mut f32; 8],
    pub n_out: [i32; 8],
    pub count: i32,
    pub _pad: i32,
}

impl Default for StrataMmvqMany {
    fn default() -> Self {
        Self {
            w: [std::ptr::null(); 8],
            x_q8_1: [std::ptr::null(); 8],
            y: [std::ptr::null_mut(); 8],
            n_out: [0; 8],
            count: 0,
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataCpuExpert {
    pub gate: *const u8,
    pub up: *const u8,
    pub down: *const u8,
    pub weight: f32,
    pub row: i32,
}

impl Default for StrataCpuExpert {
    fn default() -> Self {
        Self {
            gate: std::ptr::null(),
            up: std::ptr::null(),
            down: std::ptr::null(),
            weight: 0.0,
            row: 0,
        }
    }
}

pub const K_BELL_JOBS: usize = 128;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataBellDeferSlot {
    pub layer: i32,
    pub n_imm: i32,
    pub n_def: i32,
    pub rows: i32,
    pub e: [i32; K_BELL_JOBS],
    pub row: [i32; K_BELL_JOBS],
    pub w: [f32; K_BELL_JOBS],
}

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct StrataExpertBell {
    pub ring: u32,
    pub pad0: [u32; 15],
    pub ack: u32,
    pub pad1: [u32; 15],
    pub abort: u32,
    pub pad2: [u32; 15],
    pub layer: i32,
    pub n: i32,
    pub rows: i32,
    pub e: [i32; K_BELL_JOBS],
    pub row: [i32; K_BELL_JOBS],
    pub w: [f32; K_BELL_JOBS],
    pub _pad_def: [u32; 13],
    pub ack_def: u32,
    pub pad3: [u32; 15],
    pub dslot: [StrataBellDeferSlot; 2],
    pub _pad_tail: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataPolyMoeFusedArgs {
    pub table: *const *const c_void,
    pub ids: *const i32,
    pub up_off: usize,
    pub down_off: usize,
    pub xq: *const c_void,
    pub hq: *mut c_void,
    pub out: *mut f32,
    pub grp_buf: *mut c_void,
    pub gate_scale: *const f32,
    pub up_scale: *const f32,
    pub clamp_limit: f32,
    pub n_tok: i32,
    pub n_used: i32,
    pub n_embd: i32,
    pub n_ff: i32,
    pub _pad: i32,
}

impl Default for StrataPolyMoeFusedArgs {
    fn default() -> Self {
        Self {
            table: std::ptr::null(),
            ids: std::ptr::null(),
            up_off: 0,
            down_off: 0,
            xq: std::ptr::null(),
            hq: std::ptr::null_mut(),
            out: std::ptr::null_mut(),
            grp_buf: std::ptr::null_mut(),
            gate_scale: std::ptr::null(),
            up_scale: std::ptr::null(),
            clamp_limit: 0.0,
            n_tok: 0,
            n_used: 0,
            n_embd: 0,
            n_ff: 0,
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StrataGpuCachedBatch {
    pub device: i32,
    pub split: i32,
    pub gu_type: i32,
    pub d_type: i32,
    pub n_embd: i32,
    pub n_ff_exp: i32,
    pub per: i32,
    pub n_cached: i32,
    pub limit: f32,
    pub gelu: i32,
    pub _pad: i32,
    pub _pad1: i32,
    pub gu_bytes: usize,
    pub xq_row: usize,
    pub slots: *const *const u8,
    pub weights: *const f32,
    pub rows: *const i32,
    pub xq: *const c_void,
    pub g: *mut f32,
    pub h: *mut f32,
    pub q8: *mut c_void,
    pub d: *mut f32,
    pub fo: *mut f32,
    pub stream: *mut c_void,
}

impl Default for StrataGpuCachedBatch {
    fn default() -> Self {
        Self {
            device: 0,
            split: 0,
            gu_type: 0,
            d_type: 0,
            n_embd: 0,
            n_ff_exp: 0,
            per: 0,
            n_cached: 0,
            limit: 0.0,
            gelu: 0,
            _pad: 0,
            _pad1: 0,
            gu_bytes: 0,
            xq_row: 0,
            slots: std::ptr::null(),
            weights: std::ptr::null(),
            rows: std::ptr::null(),
            xq: std::ptr::null(),
            g: std::ptr::null_mut(),
            h: std::ptr::null_mut(),
            q8: std::ptr::null_mut(),
            d: std::ptr::null_mut(),
            fo: std::ptr::null_mut(),
            stream: std::ptr::null_mut(),
        }
    }
}

pub type StrataNoexceptFn = Option<unsafe extern "C" fn(ctx: *mut c_void) -> i32>;

// Compile-time ABI layout checks matching `src/poly/strata_kernels_c_api.cpp`.
const _: () = {
    assert!(size_of::<StrataBlasCtx>() == 0);
    assert!(size_of::<StrataMmqCtx>() == 0);
    assert!(size_of::<StrataWorkers>() == 0);

    assert!(size_of::<StrataLikeliest>() == 8);
    assert!(offset_of!(StrataLikeliest, token) == 0);
    assert!(offset_of!(StrataLikeliest, prob) == 4);

    assert!(size_of::<StrataRope>() == 24);
    assert!(offset_of!(StrataRope, theta_scale) == 0);
    assert!(offset_of!(StrataRope, corr1) == 20);
};

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<StrataKvq8>() == 24);
    assert!(offset_of!(StrataKvq8, scales) == 8);
    assert!(offset_of!(StrataKvq8, kind) == 16);

    assert!(size_of::<StrataScaledRows>() == 640);
    assert!(offset_of!(StrataScaledRows, acc) == 256);
    assert!(offset_of!(StrataScaledRows, w) == 512);

    assert!(size_of::<StrataMmvqSlots>() == 192);
    assert!(offset_of!(StrataMmvqSlots, x) == 64);
    assert!(offset_of!(StrataMmvqSlots, y) == 128);

    assert!(size_of::<StrataMmvqIds>() == 64);
    assert!(offset_of!(StrataMmvqIds, offset) == 16);
    assert!(offset_of!(StrataMmvqIds, x_every) == 40);
    assert!(offset_of!(StrataMmvqIds, y) == 48);
    assert!(offset_of!(StrataMmvqIds, y_stride) == 56);

    assert!(size_of::<StrataMmvqMany>() == 232);
    assert!(offset_of!(StrataMmvqMany, n_out) == 192);
    assert!(offset_of!(StrataMmvqMany, count) == 224);

    assert!(size_of::<StrataCpuExpert>() == 32);
    assert!(offset_of!(StrataCpuExpert, weight) == 24);
    assert!(offset_of!(StrataCpuExpert, row) == 28);

    assert!(size_of::<StrataGpuCachedBatch>() == 144);
    assert!(offset_of!(StrataGpuCachedBatch, gu_bytes) == 48);
    assert!(offset_of!(StrataGpuCachedBatch, xq_row) == 56);
    assert!(offset_of!(StrataGpuCachedBatch, slots) == 64);
    assert!(offset_of!(StrataGpuCachedBatch, stream) == 136);

    assert!(size_of::<StrataKernelsRuntimeInfo>() == 24);
    assert!(offset_of!(StrataKernelsRuntimeInfo, cudart_module_handle) == 8);
    assert!(offset_of!(StrataKernelsRuntimeInfo, dual_dll_detected) == 16);

    assert!(size_of::<StrataKernelsConfig>() == 40);
};

// ---- Raw `extern "C"` Bindings ----

extern "C" {
    // 1. Error, Version & Runtime Identity (5)
    pub fn strata_kernels_abi_version() -> i32;
    pub fn strata_kernels_last_error() -> *const c_char;
    pub fn strata_kernels_runtime_info(out: *mut StrataKernelsRuntimeInfo) -> i32;
    pub fn strata_kernels_get_last_error() -> i32;
    pub fn strata_kernels_apply_config(cfg: *const StrataKernelsConfig) -> i32;

    // 2. CPU Workers & Experts (5)
    pub fn strata_workers_create(threads: i32) -> *mut StrataWorkers;
    pub fn strata_workers_destroy(workers: *mut StrataWorkers);
    pub fn strata_workers_threads(workers: *const StrataWorkers) -> i32;
    pub fn strata_cpu_expert_types_ok(
        gu_type: i32,
        d_type: i32,
        n_embd: i32,
        n_ff: i32,
    ) -> i32;
    pub fn strata_cpu_experts_run(
        workers: *mut StrataWorkers,
        experts: *const StrataCpuExpert,
        n_host: i32,
        rows: i32,
        gu_type: i32,
        d_type: i32,
        n_embd: i32,
        n_ff: i32,
        x: *const f32,
        limit: f32,
        gelu: i32,
        out: *mut f32,
        gpu_batch: *const StrataGpuCachedBatch,
        first_fn: StrataNoexceptFn,
        first_ctx: *mut c_void,
    ) -> i32;

    // 3. cuBLAS / Dense Float (18)
    pub fn strata_blas_create(stream: *mut c_void) -> *mut StrataBlasCtx;
    pub fn strata_blas_destroy(blas: *mut StrataBlasCtx);
    pub fn strata_sum_threads(n: i32) -> i32;
    pub fn strata_gemv_f32(
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        n_in: i32,
        n_out: i32,
        rows_per_x: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_gemv_bf16(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: i32,
        n_out: i32,
        rows_per_x: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_gemv_pair(
        dtype: i32,
        w1: *const c_void,
        w2: *const c_void,
        x: *const f32,
        y1: *mut f32,
        y2: *mut f32,
        n_in: i32,
        n_out1: i32,
        n_out2: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_gemm_f32(
        blas: *mut StrataBlasCtx,
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        n_in: i32,
        n_out: i32,
        rows_per_x: i32,
        rows: i32,
    ) -> i32;
    pub fn strata_bf16_to_f32(
        w: *const u16,
        out: *mut f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_rms_norm(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
        y_stride: i32,
    ) -> i32;
    pub fn strata_layer_norm(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        y: *mut f32,
        n: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_axpy(
        x: *const f32,
        a: f32,
        acc: *mut f32,
        n: i32,
        add: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_copy2(
        x0: *const c_void,
        y0: *mut c_void,
        n0: i32,
        x1: *const c_void,
        y1: *mut c_void,
        n1: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_add_scaled(
        rows: *const StrataScaledRows,
        count: i32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_add_bias(
        b: *const f32,
        acc: *mut f32,
        n: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_softcap(x: *mut f32, n: usize, cap: f32, stream: *mut c_void) -> i32;
    pub fn strata_likeliest(
        logits: *const f32,
        n: i32,
        out: *mut StrataLikeliest,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_likeliest_rows(
        logits: *const f32,
        n: i32,
        rows: i32,
        out: *mut StrataLikeliest,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_mul_sigmoid(
        acc: *mut f32,
        g: *const f32,
        n: i32,
        rows: i32,
        g_stride: i32,
        one_gate: i32,
        stream: *mut c_void,
    ) -> i32;

    // 4. Hyper-Connections & Activations (12)
    pub fn strata_hc_pre(
        r: *const f32,
        fn_w: *const f32,
        scale: *const f32,
        base: *const f32,
        mix: *mut f32,
        hcw: *mut f32,
        cur: *mut f32,
        n_embd: i32,
        rows: i32,
        norm_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_hc_post(
        x: *const f32,
        hcw: *const f32,
        r: *mut f32,
        n_embd: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_hc_mean(
        r: *const f32,
        y: *mut f32,
        n_embd: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_hc_head(
        r: *const f32,
        fn_w: *const f32,
        scale: *const f32,
        base: *const f32,
        mix: *mut f32,
        y: *mut f32,
        n_embd: i32,
        rows: i32,
        norm_eps: f32,
        hc_eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_swiglu_clamp(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        limit: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_swiglu_clamp_rows(
        gate_up: *const f32,
        out: *mut f32,
        n: i32,
        rows: i32,
        limit: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_swiglu_clamp_q8_rows(
        gate_up: *const f32,
        q8: *mut c_void,
        n: i32,
        rows: i32,
        limit: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_geglu(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_geglu_rows(
        gate_up: *const f32,
        out: *mut f32,
        n: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_route_rows(
        logits: *const f32,
        n_expert: i32,
        n_used: i32,
        rows: i32,
        gate: i32,
        in_scale: f32,
        bias: *const f32,
        escale: *const f32,
        norm: i32,
        w_scale: f32,
        ids: *mut i32,
        w: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_moe_sum(
        x: *const f32,
        w: *const f32,
        acc: *mut f32,
        n: i32,
        n_used: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_permute_groups(
        x: *const f32,
        y: *mut f32,
        n: i32,
        groups: i32,
        rows: i32,
        back: i32,
        stream: *mut c_void,
    ) -> i32;

    // 5. KDA / GDN / ShortConv (8)
    pub fn strata_kda_conv(
        proj: *const f32,
        state: *mut f32,
        wq: *const f32,
        wk: *const f32,
        wv: *const f32,
        out: *mut f32,
        d_inner: i32,
        rows: i32,
        stream: *mut c_void,
        snap: *mut f32,
        stride: usize,
        n_snap: i32,
    ) -> i32;
    pub fn strata_kda_step(
        qkv: *mut f32,
        g1: *mut f32,
        a: *const f32,
        beta: *const f32,
        s: *mut f32,
        g2: *const f32,
        o_norm: *const f32,
        out: *mut f32,
        head_dim: i32,
        n_head: i32,
        rows: i32,
        gate_lower_bound: f32,
        norm_eps: f32,
        stream: *mut c_void,
        snap: *mut f32,
        stride: usize,
        n_snap: i32,
    ) -> i32;
    pub fn strata_conv4_silu(
        x: *const f32,
        state: *mut f32,
        w: *const f32,
        out: *mut f32,
        channels: i32,
        rows: i32,
        stream: *mut c_void,
        snap: *mut f32,
        stride: usize,
        snaps: u32,
    ) -> i32;
    pub fn strata_shortconv(
        bcx: *const f32,
        state: *mut f32,
        w: *const f32,
        out: *mut f32,
        channels: i32,
        rows: i32,
        stream: *mut c_void,
        snap: *mut f32,
        stride: usize,
        snaps: u32,
    ) -> i32;
    pub fn strata_gdn_step(
        qkv: *mut f32,
        alpha: *mut f32,
        beta: *mut f32,
        dt: *const f32,
        a: *const f32,
        s: *mut f32,
        z: *const f32,
        o_norm: *const f32,
        out: *mut f32,
        dim: i32,
        n_head: i32,
        k_heads: i32,
        rows: i32,
        norm_eps: f32,
        stream: *mut c_void,
        snap: *mut f32,
        stride: usize,
        snaps: u32,
        sigmoid_gate: i32,
    ) -> i32;
    pub fn strata_gdn_mma_available(dim: i32, heads: i32, key_heads: i32) -> i32;
    pub fn strata_gdn_mma_step(
        qkv: *mut f32,
        alpha: *mut f32,
        beta: *mut f32,
        dt: *const f32,
        a: *const f32,
        state: *mut f32,
        z: *const f32,
        norm: *const f32,
        out: *mut f32,
        dim: i32,
        heads: i32,
        key_heads: i32,
        rows: i32,
        norm_eps: f32,
        stream: *mut c_void,
        snapshots: i32,
    ) -> i32;
    pub fn strata_gdn_mma_step_sigmoid(
        qkv: *mut f32,
        alpha: *mut f32,
        beta: *mut f32,
        dt: *const f32,
        a: *const f32,
        state: *mut f32,
        z: *const f32,
        norm: *const f32,
        out: *mut f32,
        dim: i32,
        heads: i32,
        key_heads: i32,
        rows: i32,
        norm_eps: f32,
        stream: *mut c_void,
        snapshots: i32,
    ) -> i32;

    // 6. KV Store & Attention (10)
    pub fn strata_store_f16(
        x: *const f32,
        cache: *mut u16,
        n: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_store_f16_at(
        x: *const f32,
        cache: *mut u16,
        n: i32,
        at: *const i64,
        rows: i32,
        ring: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_store_q8(
        x: *const f32,
        codes: *mut i8,
        scales: *mut u16,
        n: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_store_q8_at(
        x: *const f32,
        codes: *mut i8,
        scales: *mut u16,
        n: i32,
        at: *const i64,
        rows: i32,
        ring: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_store_kv_q(
        x: *const f32,
        codes: *mut i8,
        scales: *mut u16,
        n: i32,
        pos: i64,
        rows: i32,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_store_kv_q_at(
        x: *const f32,
        codes: *mut i8,
        scales: *mut u16,
        n: i32,
        at: *const i64,
        rows: i32,
        ring: i32,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_head_norm_rope(
        x: *const f32,
        x_stride: i32,
        w: *const f32,
        y: *mut f32,
        dim: i32,
        heads: i32,
        n_rot: i32,
        theta_scale: f32,
        pos: i64,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
        freq: *const f32,
        axes: *const i32,
        sections: i32,
        at: *const i64,
    ) -> i32;
    pub fn strata_attend(
        q: *const f32,
        kcache: *const u16,
        vcache: *const u16,
        pos: i64,
        rows: i32,
        score: *mut f32,
        chunk: i32,
        out: *mut f32,
        dim: i32,
        n_head: i32,
        kv_heads: i32,
        scale: f32,
        stream: *mut c_void,
        window: i32,
        ring: i32,
        whole: i32,
        at: *const i64,
        room: i32,
        score_floats: usize,
        kq8: *const StrataKvq8,
        vq8: *const StrataKvq8,
    ) -> i32;
    pub fn strata_attend_split_floats(
        chunk: i32,
        n_head: i32,
        max_rows: i32,
        dim: i32,
    ) -> usize;
    pub fn strata_attend_batch(
        blas: *mut StrataBlasCtx,
        q: *const f32,
        kcache: *const u16,
        vcache: *const u16,
        pos: i64,
        rows: i32,
        score: *mut f32,
        score_floats: usize,
        work: *mut f32,
        out: *mut f32,
        dim: i32,
        n_head: i32,
        kv_heads: i32,
        scale: f32,
        stream: *mut c_void,
        window: i32,
        ring: i32,
        whole: i32,
        kq8: *const StrataKvq8,
        vq8: *const StrataKvq8,
        kwork: *mut u16,
        vwork: *mut u16,
        work_halves: usize,
    ) -> i32;

    // 7. DSA & Indexer (6)
    pub fn strata_dsa_attend(
        blas: *mut StrataBlasCtx,
        q: *const f32,
        cache: *const u16,
        sel: *const i32,
        sel_stride: i32,
        top_rows: i32,
        kpool: i32,
        pos: i64,
        rows: i32,
        dense_rows: i32,
        keys: *mut f32,
        score: *mut f32,
        chunk: i32,
        out: *mut f32,
        rank: i32,
        n_head: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_idx_store(
        key: *const f32,
        gate: *const f32,
        ring: *mut f32,
        ring_rows: i32,
        dim: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_idx_pool(
        ring: *const f32,
        ring_rows: i32,
        pool: *mut f32,
        ape: *const f32,
        dim: i32,
        kpool: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_idx_score(
        q: *const f32,
        w: *const f32,
        pool: *const f32,
        score: *mut f32,
        score_stride: i32,
        dim: i32,
        n_head: i32,
        kpool: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_idx_score_batch(
        blas: *mut StrataBlasCtx,
        q: *const f32,
        w: *const f32,
        pool: *const f32,
        score: *mut f32,
        score_stride: i32,
        dim: i32,
        n_head: i32,
        kpool: i32,
        pos: i64,
        rows: i32,
        work: *mut f32,
        work_floats: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_idx_select(
        score: *const f32,
        score_stride: i32,
        sel: *mut i32,
        sel_stride: i32,
        n_top: i32,
        kpool: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;

    // 8. DeepSeek V4 (6)
    pub fn strata_dsv4_rope(
        x: *const f32,
        y: *mut f32,
        dim: i32,
        heads: i32,
        off: i32,
        n_rot: i32,
        r: *const StrataRope,
        pos: i64,
        step: i32,
        rows: i32,
        norm: i32,
        eps: f32,
        back: i32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_dsv4_state(
        kv: *const f32,
        score: *const f32,
        ape: *const f32,
        ring_kv: *mut f32,
        ring_score: *mut f32,
        ring: i32,
        width: i32,
        ratio: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_dsv4_squeeze(
        ring_kv: *const f32,
        ring_score: *const f32,
        ring: i32,
        dim: i32,
        ratio: i32,
        overlap: i32,
        norm: *const f32,
        eps: f32,
        r: *const StrataRope,
        n_rot: i32,
        pos: i64,
        rows: i32,
        cache: *mut u16,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_dsv4_idx_score(
        q: *const f32,
        w: *const f32,
        keys: *const u16,
        score: *mut f32,
        score_stride: i32,
        dim: i32,
        n_head: i32,
        ratio: i32,
        pos: i64,
        rows: i32,
        scale: f32,
        stream: *mut c_void,
        at: *const i64,
        room: i32,
    ) -> i32;
    pub fn strata_dsv4_select(
        score: *const f32,
        score_stride: i32,
        sel: *mut i32,
        sel_stride: i32,
        n_top: i32,
        ratio: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_dsv4_attend(
        q: *const f32,
        raw: *const u16,
        ring: i32,
        window: i32,
        comp: *const u16,
        ratio: i32,
        sel: *const i32,
        sel_stride: i32,
        top: i32,
        sinks: *const f32,
        out: *mut f32,
        dim: i32,
        n_head: i32,
        scale: f32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
        room: i32,
    ) -> i32;

    // 9. BailingMoE3 & Loop & DFlash (11)
    pub fn strata_bailing_split_nope(
        q_all: *const f32,
        q_nope: *mut f32,
        head_dim: i32,
        nope_dim: i32,
        n_heads_total: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_bailing_concat_q(
        q_abs: *const f32,
        q_all: *const f32,
        q_mla: *mut f32,
        kv_rank: i32,
        nope_dim: i32,
        rope_dim: i32,
        n_heads_total: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_bailing_norm_kv_prefix(
        kv_all: *const f32,
        norm_w: *const f32,
        kv_mla: *mut f32,
        kv_rank: i32,
        rope_dim: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_mla_work_floats(
        splits: i32,
        split_max_rows: i32,
        n_head: i32,
        k_dim: i32,
        v_dim: i32,
    ) -> usize;
    pub fn strata_mla_attend(
        q: *const f32,
        lat: *const u16,
        pos: i64,
        rows: i32,
        tmp: *mut f32,
        splits: i32,
        split_max_rows: i32,
        out: *mut f32,
        k_dim: i32,
        v_dim: i32,
        n_head: i32,
        scale: f32,
        stream: *mut c_void,
        at: *const i64,
        blas: *mut StrataBlasCtx,
        lat_q: *const StrataKvq8,
    ) -> i32;
    pub fn strata_loop_store_state(
        r: *const f32,
        raw_stack: *mut f32,
        key_stack: *mut f32,
        n_core: i32,
        core_idx: i32,
        n_embd: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_loop_mix(
        key_stack: *const f32,
        raw_stack: *const f32,
        msg_query: *const f32,
        m_attn: *mut f32,
        m_ffn: *mut f32,
        n_core: i32,
        n_embd: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_loop_cat_rms_norm(
        cur: *const f32,
        msg: *const f32,
        cat_out: *mut f32,
        n_embd: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_loop_gate_apply(
        cur: *const f32,
        msg: *const f32,
        forget: *const f32,
        gain: *const f32,
        out: *mut f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_bailing_route_grouped(
        logits: *const f32,
        n_expert: i32,
        n_used: i32,
        n_groups: i32,
        n_group_used: i32,
        rows: i32,
        gate: i32,
        bias: *const f32,
        norm: i32,
        w_scale: f32,
        ids: *mut i32,
        w: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_dflash_scatter_aux(
        src: *const f32,
        dst: *mut f32,
        n_embd: i32,
        n_taps: i32,
        tap_idx: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;

    // 10. Qwen4Exp & Fused & Draft Head Q4 (38)
    pub fn strata_qwen4_grouped_rms_norm(
        x: *const f32,
        w: *const f32,
        y: *mut f32,
        n_embd: i32,
        hc: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_qwen4_hc_scale_silu_split(
        src: *const f32,
        lo: *mut f32,
        inject: *mut f32,
        hc_lr: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_qwen4_hc_mix(
        xn: *const f32,
        gate: *const f32,
        mixed: *mut f32,
        n_embd: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_qwen4_hc_combine(
        r: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        n_embd: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_qwen4_split_2(
        src: *const f32,
        a: *mut f32,
        b: *mut f32,
        na: i32,
        nb: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_qwen4_ple_gate_value(
        key: *const f32,
        query: *const f32,
        value: *const f32,
        gated: *mut f32,
        n_embd: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_qwen4_ple_dilated_conv_silu_add(
        x: *const f32,
        state: *mut f32,
        w: *const f32,
        gated: *const f32,
        r: *mut f32,
        channels: i32,
        kern: i32,
        dil: i32,
        rows: i32,
        stream: *mut c_void,
        snap: *mut f32,
        stride: usize,
        snaps: u32,
    ) -> i32;
    pub fn strata_qwen4_idx_store_raw(
        k_raw: *const f32,
        ring: *mut f32,
        ring_rows: i32,
        dim: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_qwen4_idx_pool(
        ring: *const f32,
        ring_rows: i32,
        pool: *mut f32,
        k_norm: *const f32,
        dim: i32,
        n_rot: i32,
        theta_scale: f32,
        kpool: i32,
        pos: i64,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_qwen4_idx_score(
        q: *const f32,
        pool: *const f32,
        score: *mut f32,
        score_stride: i32,
        dim: i32,
        n_head: i32,
        kpool: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
        room: i32,
    ) -> i32;
    pub fn strata_qwen4_sparse_work_floats(n_head: i32, dim: i32) -> usize;
    pub fn strata_qwen4_attend_sparse(
        q: *const f32,
        kcache: *const u16,
        vcache: *const u16,
        sel: *const i32,
        sel_stride: i32,
        n_top: i32,
        kpool: i32,
        pos: i64,
        rows: i32,
        out: *mut f32,
        dim: i32,
        n_head: i32,
        kv_heads: i32,
        scale: f32,
        stream: *mut c_void,
        tmp: *mut f32,
        at: *const i64,
        kq: *const StrataKvq8,
        vq: *const StrataKvq8,
    ) -> i32;
    pub fn strata_qwen4_loop_store_summary(
        r: *const f32,
        dst_stack: *mut f32,
        n_embd: i32,
        hc: i32,
        n_core: i32,
        core_idx: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_qwen4_mtp_concat(
        e_norm: *const f32,
        h_norm: *const f32,
        out: *mut f32,
        n_embd: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn strata_q4_gr_norm_quant(
        r: *const f32,
        w_norm: *const f32,
        xn: *mut f32,
        xq: *mut c_void,
        n_embd: i32,
        hc: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gr_write(
        r: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        n_embd: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gr_write_norm_quant(
        r: *mut f32,
        block_out: *const f32,
        prev_inject: *const f32,
        w_norm: *const f32,
        xn: *mut f32,
        xq: *mut c_void,
        n_embd: i32,
        hc: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gr_split_silu_quant(
        lo_inj: *const f32,
        lo: *mut f32,
        lo_xq: *mut c_void,
        inject: *mut f32,
        hc_lr: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gr_silu_quant(
        lo: *mut f32,
        lo_xq: *mut c_void,
        hc_lr: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gr_gate_mean_quant(
        xn: *const f32,
        gate: *const f32,
        mixed: *mut f32,
        mixed_xq: *mut c_void,
        n_embd: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gr_down_silu_quant(
        w_type: i32,
        w: *const c_void,
        xn_xq: *const c_void,
        xn_f32: *const f32,
        lo: *mut f32,
        lo_xq: *mut c_void,
        inject: *mut f32,
        q8_cnt: *mut u32,
        hc_dim: i32,
        hc_lr: i32,
        hc: i32,
        has_inject: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gr_up_gate_mean_quant(
        w_type: i32,
        w_up: *const c_void,
        lo_xq: *const c_void,
        lo_f32: *const f32,
        xn: *const f32,
        mixed: *mut f32,
        mixed_xq: *mut c_void,
        q8_cnt: *mut u32,
        n_embd: i32,
        hc: i32,
        hc_lr: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_gdn_decode_fused(
        qkv_gate: *const f32,
        beta_alpha: *const f32,
        conv_w: *const f32,
        past: *mut f32,
        qkv_tmp: *mut f32,
        alpha_tmp: *mut f32,
        beta_tmp: *mut f32,
        dt: *const f32,
        a: *const f32,
        state: *mut f32,
        o_norm: *const f32,
        out: *mut f32,
        out_xq: *mut c_void,
        s_dim: i32,
        v_heads: i32,
        k_heads: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
        snap_past: *mut f32,
        snap_state: *mut f32,
        stride: usize,
        snaps: u32,
    ) -> i32;
    pub fn strata_q4_swiglu_clamp_q8_1(
        gate: *const f32,
        up: *const f32,
        q8: *mut c_void,
        n: i32,
        rows: i32,
        limit: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_moe_combine_gr_write(
        r: *mut f32,
        fo: *const f32,
        sg: *const f32,
        d: *const f32,
        w: *const f32,
        down_scale: *const f32,
        ids: *const i32,
        inject: *const f32,
        tap_out: *mut f32,
        tap_stride: i64,
        n_embd: i32,
        n_used: i32,
        hc: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_mul_sigmoid_q8_1(
        att: *const f32,
        qg: *const f32,
        q8: *mut c_void,
        head_dim: i32,
        n_head: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_qsa_score(
        idx_q: *const f32,
        idx_pool: *const f32,
        score: *mut f32,
        score_stride: i32,
        max_blocks: i32,
        idx_heads: i32,
        idx_dim: i32,
        idx_block: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_q4_qsa_topk(
        score: *const f32,
        score_stride: i32,
        sel_ids: *mut i32,
        sel_cap: i32,
        sel_count: *mut i32,
        top_blocks: i32,
        idx_block: i32,
        pos: i64,
        rows: i32,
        stream: *mut c_void,
        at: *const i64,
    ) -> i32;
    pub fn strata_q4_qsa_attend_part_floats(
        max_rows: i32,
        n_head: i32,
        sel_cap: i32,
        dim: i32,
    ) -> usize;
    pub fn strata_q4_qsa_attend(
        q: *const f32,
        keys: *const u16,
        vals: *const u16,
        kq8: *const StrataKvq8,
        vq8: *const StrataKvq8,
        sel_ids: *const i32,
        sel_cap: i32,
        sel_count: *const i32,
        out: *mut f32,
        part_buf: *mut f32,
        part_floats: usize,
        dim: i32,
        n_head: i32,
        n_kv: i32,
        rows: i32,
        scale: f32,
        ring: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn strata_q4_draft_head_type_supported(gguf_type: u32) -> i32;
    pub fn strata_q4_draft_head_type_align(gguf_type: u32) -> i32;
    pub fn strata_q4_draft_head_bytes(n_in: i32, n_rows: i64) -> usize;
    pub fn strata_q4_draft_head_act_bytes(n_in: i32, max_cols: i32) -> usize;
    pub fn strata_q4_draft_head_pack(
        head_src: *const c_void,
        src_type: u32,
        n_in: i32,
        src_rows: i64,
        vocab_dev: *const i32,
        out_rows: i64,
        dst_q4: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_draft_head_gemv(
        q4_head: *const c_void,
        x: *const f32,
        act_buf: *mut c_void,
        y: *mut f32,
        n_in: i32,
        n_rows: i64,
        ncols: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_draft_head_gather_rows(
        src: *const c_void,
        row_bytes: i64,
        vocab_dev: *const i32,
        out_rows: i64,
        dst: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_q4_likeliest_remap(
        logits: *const f32,
        n: i32,
        vocab_dev: *const i32,
        out: *mut StrataLikeliest,
        stream: *mut c_void,
    ) -> i32;

    pub fn strata_q4_gr_fused_enabled() -> i32;
    pub fn strata_q4_gr_fused_scratch_size(
        n_embd: i32,
        hc: i32,
        hc_lr: i32,
        max_rows: i32,
        part_floats: *mut usize,
        ssg_floats: *mut usize,
    );
    pub fn strata_q4_gr_fused_read(
        w_down_type: i32,
        w_down: *const c_void,
        w_inj_type: i32,
        w_inj: *const c_void,
        has_inject: i32,
        w_up_type: i32,
        w_up: *const c_void,
        r_io: *mut f32,
        block_out: *const f32,
        prev_inject: *const f32,
        w_norm: *const f32,
        out_mixed: *mut f32,
        out_xq: *mut c_void,
        out_inj: *mut f32,
        part_buf: *mut f32,
        ssg_buf: *mut f32,
        q8_cnt: *mut u32,
        n_embd: i32,
        hc: i32,
        hc_lr: i32,
        rows: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub fn strata_poly_moe_fused_enabled() -> i32;
    pub fn strata_poly_moe_fused_supported(
        gu_type: i32,
        d_type: i32,
        n_embd: i32,
        n_ff: i32,
    ) -> i32;
    pub fn strata_poly_moe_fused_run(
        gu_type: i32,
        d_type: i32,
        args: *const StrataPolyMoeFusedArgs,
        stream: *mut c_void,
    ) -> i32;

    pub fn strata_q4_qsa_v3_enabled() -> i32;
    pub fn strata_q4_qsa_attend_v3(
        q: *const f32,
        keys: *const u16,
        vals: *const u16,
        kq8: *const StrataKvq8,
        vq8: *const StrataKvq8,
        k_nvfp4: *const u8,
        v_nvfp4: *const u8,
        sel_ids: *const i32,
        sel_cap: i32,
        sel_count: *const i32,
        out: *mut f32,
        part_buf: *mut f32,
        part_floats: usize,
        dim: i32,
        n_head: i32,
        n_kv: i32,
        rows: i32,
        scale: f32,
        ring: i32,
        stream: *mut c_void,
        qg: *const f32,
        q8_out: *mut c_void,
    ) -> i32;

    pub fn strata_q4_gdn_prompt_enabled() -> i32;
    pub fn strata_q4_gdn_prompt_fused(
        qkv_in: *const f32,
        qkv_stride: i32,
        z_in: *const f32,
        z_stride: i32,
        alpha_in: *const f32,
        beta_in: *const f32,
        ab_stride: i32,
        conv_w: *const f32,
        hist: *mut f32,
        dt: *const f32,
        ssm_a: *const f32,
        state: *mut f32,
        o_norm: *const f32,
        out: *mut f32,
        gate_tmp: *mut f32,
        beta_tmp: *mut f32,
        work: *mut c_void,
        work_bytes: usize,
        s_dim: i32,
        v_heads: i32,
        k_heads: i32,
        rows: i32,
        eps: f32,
        sigmoid_gate: i32,
        stream: *mut c_void,
    ) -> i32;

    pub fn strata_count_picks(
        ids: *const i32,
        rr: i32,
        n_expert: i32,
        uses: *mut i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_bell_ring(
        slots: *const *const c_void,
        ids: *const i32,
        w: *const f32,
        n_expert: i32,
        n_used: i32,
        skip_from: i32,
        layer: i32,
        x: *const f32,
        hx: *mut f32,
        n: i32,
        bell: *mut StrataExpertBell,
        seq: *mut u32,
        stream: *mut c_void,
        rows: i32,
    ) -> i32;
    pub fn strata_bell_add(
        bell: *const StrataExpertBell,
        seq: *const u32,
        hy: *const f32,
        acc: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_bell_ack(bell: *mut StrataExpertBell, seq: u32, stream: *mut c_void) -> i32;

    // 11. Native MMVQ (36)
    pub fn strata_native_q8_1_bytes(n_in: i32, ncols: i32) -> usize;
    pub fn strata_native_mmvq_set_multi_exact(exact: i32) -> i32;
    pub fn strata_native_mmvq_multi_exact() -> i32;
    pub fn strata_native_mmvq_set_b6_rows(mode: i32) -> i32;
    pub fn strata_native_mmvq_b6_rows() -> i32;
    pub fn strata_native_quantize_q8_1(
        x: *const f32,
        x_q8_1: *mut c_void,
        n_in: i32,
        ncols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_add_rms_norm_q8_1(
        x: *mut f32,
        add: *const f32,
        w: *const f32,
        y: *mut f32,
        y_q8_1: *mut c_void,
        n: i32,
        rows: i32,
        eps: f32,
        threads: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_swiglu_quantize_q8_1(
        gate: *const f32,
        up: *const f32,
        x_q8_1: *mut c_void,
        n_in: i32,
        ncols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_supported(ggml_type: i32) -> i32;
    pub fn strata_native_mmvq_weight_bytes(ggml_type: i32, n_in: i32, n_out: i32) -> usize;
    pub fn strata_native_mmvq(
        ggml_type: i32,
        weights: *const c_void,
        x_q8_1: *const c_void,
        y: *mut f32,
        n_in: i32,
        n_out: i32,
        ncols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_pair(
        ggml_type: i32,
        w1: *const c_void,
        w2: *const c_void,
        x_q8_1: *const c_void,
        y1: *mut f32,
        y2: *mut f32,
        n_in: i32,
        n_out: i32,
        ncols: i32,
        stream: *mut c_void,
        n_out2: i32,
    ) -> i32;
    pub fn strata_native_mmvq_slots(
        ggml_type: i32,
        slots: *const StrataMmvqSlots,
        count: i32,
        n_in: i32,
        n_out: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_ids_supported(ggml_type: i32) -> i32;
    pub fn strata_native_mmvq_ids(
        ggml_type: i32,
        ids: *const StrataMmvqIds,
        count: i32,
        n_in: i32,
        n_out: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_many_fits(
        ggml_type: i32,
        m: *const StrataMmvqMany,
        n_in: i32,
    ) -> i32;
    pub fn strata_native_mmvq_many(
        ggml_type: i32,
        m: *const StrataMmvqMany,
        n_in: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_mixed_fits(
        types: *const i32,
        m: *const StrataMmvqMany,
        n_in: i32,
    ) -> i32;
    pub fn strata_native_mmvq_mixed(
        types: *const i32,
        m: *const StrataMmvqMany,
        n_in: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_mixed_rows_fits(
        types: *const i32,
        m: *const StrataMmvqMany,
        n_in: i32,
        ncols: i32,
    ) -> i32;
    pub fn strata_native_mmvq_mixed_rows(
        types: *const i32,
        m: *const StrataMmvqMany,
        n_in: i32,
        ncols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_q8_1_il_bytes(n_in: i32, ncols: i32) -> usize;
    pub fn strata_native_quantize_q8_1_il(
        x: *const f32,
        x_q8_1: *mut c_void,
        x_il: *mut c_void,
        n_in: i32,
        ncols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_q8_1_interleave(
        x_q8_1: *const c_void,
        x_il: *mut c_void,
        n_in: i32,
        ncols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_il_supported(ggml_type: i32, ncols: i32, n_out: i32) -> i32;
    pub fn strata_native_mmvq_il(
        ggml_type: i32,
        weights: *const c_void,
        x_q8_1: *const c_void,
        x_il: *const c_void,
        y: *mut f32,
        n_in: i32,
        n_out: i32,
        ncols: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_native_mmvq_il_rows_for(
        cc: i32,
        ggml_type: i32,
        ncols: i32,
        n_out: i32,
    ) -> i32;
    pub fn strata_native_mmvq_il_tune(rows: i32) -> i32;
    pub fn strata_native_q8_0_packed_enabled() -> i32;
    pub fn strata_native_q8_0_packed_eligible(n_in: i32, n_out: i32) -> i32;
    pub fn strata_native_q8_0_pack_host(
        gguf_blocks: *const c_void,
        out: *mut c_void,
        n_in: i32,
        n_out: i32,
    ) -> i32;
    pub fn strata_native_q8_0_packed_register(
        gguf_weights: *const c_void,
        packed: *const c_void,
        n_in: i32,
        n_out: i32,
    ) -> i32;
    pub fn strata_native_q8_0_packed_unregister(gguf_weights: *const c_void) -> i32;
    pub fn strata_native_q6_k_packed_enabled() -> i32;
    pub fn strata_native_q6_k_pack(
        weights: *const c_void,
        n_in: i32,
        n_out: i32,
        what: *const c_char,
    ) -> i32;
    pub fn strata_native_q6_k_unpack(weights: *const c_void) -> i32;

    // 12. MMQ (8)
    pub fn strata_mmq_create() -> *mut StrataMmqCtx;
    pub fn strata_mmq_destroy(ctx: *mut StrataMmqCtx);
    pub fn strata_mmq_fits(ggml_type: i32, w_rows: i64, w_cols: i64) -> i32;
    pub fn strata_mmq_q8_bytes(rows: i64, cols: i64) -> usize;
    pub fn strata_mmq_quantize(
        x: *const f32,
        ids: *const i32,
        xq: *mut c_void,
        ggml_type: i32,
        cols: i64,
        ld: i64,
        rows: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_mmq_mul(
        ctx: *mut StrataMmqCtx,
        w: *const c_void,
        ggml_type: i32,
        w_rows: i64,
        w_cols: i64,
        stride: usize,
        n: i32,
        xq: *const c_void,
        bounds: *const i32,
        ids: *const i32,
        total_rows: i64,
        max_rows: i64,
        dst: *mut f32,
        ld_dst: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn strata_mmq_tab(ggml_type: i32) -> i32;
    pub fn strata_mmq_mul_tab(
        ctx: *mut StrataMmqCtx,
        w: *const *const c_void,
        ggml_type: i32,
        w_rows: i64,
        w_cols: i64,
        n: i32,
        xq: *const c_void,
        bounds: *const i32,
        ids: *const i32,
        total_rows: i64,
        max_rows: i64,
        dst: *mut f32,
        ld_dst: i64,
        stream: *mut c_void,
    ) -> i32;

    // 13. GGML Quant / Dequant Helpers (7)
    pub fn strata_ggml_type_size(ggml_type: i32) -> usize;
    pub fn strata_ggml_blck_size(ggml_type: i32) -> i64;
    pub fn strata_ggml_row_size(ggml_type: i32, ne: i64) -> usize;
    pub fn strata_ggml_has_to_float(ggml_type: i32) -> i32;
    pub fn strata_ggml_to_float(
        ggml_type: i32,
        src: *const c_void,
        dst: *mut f32,
        count: i64,
    ) -> i32;
    pub fn strata_ggml_quantize_q4_0_rows(
        src: *const f32,
        dst: *mut c_void,
        nrows: i64,
        n_per_row: i64,
    ) -> usize;
    pub fn strata_ggml_fp32_to_bf16_row(src: *const f32, dst: *mut u16, n: i64) -> i32;
}

// ---- Safe Error & RAII Wrappers ----

pub fn last_error() -> String {
    let p = unsafe { strata_kernels_last_error() };
    if p.is_null() {
        "unknown strata_kernels error".to_string()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

pub fn check_abi_version() -> KernelResult<()> {
    let actual = unsafe { strata_kernels_abi_version() };
    if actual == STRATA_KERNELS_ABI_VERSION {
        Ok(())
    } else {
        Err(KernelError::AbiMismatch {
            expected: STRATA_KERNELS_ABI_VERSION,
            actual,
        })
    }
}

/// Zero-sized-equivalent capability token returned by [`verify_kernels_runtime`] proving
/// ABI parity and shared `cudart` identity between Rust and `strata_kernels.dll`.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeVerified {
    info: StrataKernelsRuntimeInfo,
}

impl RuntimeVerified {
    pub fn info(&self) -> &StrataKernelsRuntimeInfo {
        &self.info
    }
}

/// Verifies at startup that:
/// 1. `strata_kernels.dll` ABI version matches `STRATA_KERNELS_ABI_VERSION`.
/// 2. `strata_poly_core.dll` is NOT also loaded in this process (child-process-only fallback).
/// 3. Rust and `strata_kernels.dll` dynamically share the exact same `cudart` runtime version
///    and module handle (`HMODULE` on Windows).
pub fn verify_kernels_runtime() -> anyhow::Result<RuntimeVerified> {
    static VERIFY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = VERIFY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    check_abi_version()?;
    let rust_ver = strata_cuda::runtime::runtime_version()?;
    let mut info = StrataKernelsRuntimeInfo::default();
    check_rc(
        unsafe { strata_kernels_runtime_info(&mut info) },
        "strata_kernels_runtime_info",
    )?;
    if info.abi_version != STRATA_KERNELS_ABI_VERSION {
        anyhow::bail!(
            "strata_kernels runtime ABI mismatch: expected {}, got {}",
            STRATA_KERNELS_ABI_VERSION,
            info.abi_version
        );
    }
    if info.dual_dll_detected != 0 {
        anyhow::bail!(
            "strata_poly_core.dll and strata_kernels.dll are both loaded in the same process; use child-process fallback"
        );
    }
    if info.cudart_version != rust_ver {
        anyhow::bail!(
            "CUDA runtime version mismatch between Rust ({rust_ver}) and strata_kernels.dll ({})",
            info.cudart_version
        );
    }
    #[cfg(windows)]
    {
        let rust_hmod = strata_cuda::runtime::cudart_module_handle();
        if rust_hmod == 0 {
            anyhow::bail!(
                "Rust binary is not dynamically linked against cudart64_*.dll (cudart_module_handle == 0)"
            );
        }
        if info.cudart_module_handle == 0 {
            anyhow::bail!(
                "strata_kernels.dll is not dynamically linked against cudart64_*.dll (cudart_module_handle == 0)"
            );
        }
        if info.cudart_module_handle != rust_hmod {
            anyhow::bail!(
                "Rust (0x{rust_hmod:x}) and strata_kernels.dll (0x{:x}) loaded different cudart instances",
                info.cudart_module_handle
            );
        }
    }
    Ok(RuntimeVerified { info })
}

pub fn apply_kernels_config(cfg: &StrataKernelsConfig) -> KernelResult<()> {
    check_rc(
        unsafe { strata_kernels_apply_config(cfg) },
        "strata_kernels_apply_config",
    )
}

#[inline]
pub fn check_rc(rc: i32, op: &str) -> KernelResult<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(KernelError::Call {
            op: op.to_string(),
            message: last_error(),
        })
    }
}

#[inline]
pub fn check_bool(rc: i32, op: &str) -> KernelResult<bool> {
    if rc < 0 {
        Err(KernelError::Call {
            op: op.to_string(),
            message: last_error(),
        })
    } else {
        Ok(rc != 0)
    }
}

/// RAII wrapper around `strata_blas_ctx_t*`.
pub struct BlasCtx {
    raw: NonNull<StrataBlasCtx>,
}

unsafe impl Send for BlasCtx {}

impl BlasCtx {
    /// # Safety
    /// `stream` must be a valid CUDA stream handle on the current device.
    pub unsafe fn new(stream: *mut c_void) -> KernelResult<Self> {
        let p = strata_blas_create(stream);
        NonNull::new(p)
            .map(|raw| Self { raw })
            .ok_or_else(|| KernelError::Call {
                op: "strata_blas_create".to_string(),
                message: last_error(),
            })
    }

    pub fn as_raw(&self) -> *mut StrataBlasCtx {
        self.raw.as_ptr()
    }
}

impl Drop for BlasCtx {
    fn drop(&mut self) {
        unsafe {
            strata_blas_destroy(self.raw.as_ptr());
        }
    }
}

/// RAII wrapper around `strata_mmq_ctx_t*`.
pub struct MmqCtx {
    raw: NonNull<StrataMmqCtx>,
}

unsafe impl Send for MmqCtx {}

impl MmqCtx {
    pub const K_TAB: usize = 16;

    pub fn new() -> KernelResult<Self> {
        let p = unsafe { strata_mmq_create() };
        NonNull::new(p)
            .map(|raw| Self { raw })
            .ok_or_else(|| KernelError::Call {
                op: "strata_mmq_create".to_string(),
                message: last_error(),
            })
    }

    pub fn as_raw(&self) -> *mut StrataMmqCtx {
        self.raw.as_ptr()
    }

    pub fn fits(ggml_type: i32, w_rows: i64, w_cols: i64) -> KernelResult<bool> {
        check_bool(
            unsafe { strata_mmq_fits(ggml_type, w_rows, w_cols) },
            "strata_mmq_fits",
        )
    }

    pub fn q8_bytes(rows: i64, cols: i64) -> usize {
        unsafe { strata_mmq_q8_bytes(rows, cols) }
    }

    pub fn tab(ggml_type: i32) -> KernelResult<bool> {
        check_bool(unsafe { strata_mmq_tab(ggml_type) }, "strata_mmq_tab")
    }

    /// # Safety
    /// Device pointers (`x`, `ids`, `xq`) and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quantize(
        x: *const f32,
        ids: *const i32,
        xq: *mut c_void,
        ggml_type: i32,
        cols: i64,
        ld: i64,
        rows: i64,
        stream: *mut c_void,
    ) -> KernelResult<()> {
        check_rc(
            strata_mmq_quantize(x, ids, xq, ggml_type, cols, ld, rows, stream),
            "strata_mmq_quantize",
        )
    }

    /// # Safety
    /// Device pointers (`w`, `xq`, `bounds`, `ids`, `dst`) and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mul(
        &mut self,
        w: *const c_void,
        ggml_type: i32,
        w_rows: i64,
        w_cols: i64,
        stride: usize,
        n: i32,
        xq: *const c_void,
        bounds: *const i32,
        ids: *const i32,
        total_rows: i64,
        max_rows: i64,
        dst: *mut f32,
        ld_dst: i64,
        stream: *mut c_void,
    ) -> KernelResult<()> {
        check_rc(
            strata_mmq_mul(
                self.raw.as_ptr(),
                w,
                ggml_type,
                w_rows,
                w_cols,
                stride,
                n,
                xq,
                bounds,
                ids,
                total_rows,
                max_rows,
                dst,
                ld_dst,
                stream,
            ),
            "strata_mmq_mul",
        )
    }

    /// # Safety
    /// Device pointers (`w`, `xq`, `bounds`, `ids`, `dst`) and `stream` must be valid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mul_tab(
        &mut self,
        w: *const *const c_void,
        ggml_type: i32,
        w_rows: i64,
        w_cols: i64,
        n: i32,
        xq: *const c_void,
        bounds: *const i32,
        ids: *const i32,
        total_rows: i64,
        max_rows: i64,
        dst: *mut f32,
        ld_dst: i64,
        stream: *mut c_void,
    ) -> KernelResult<bool> {
        check_bool(
            strata_mmq_mul_tab(
                self.raw.as_ptr(),
                w,
                ggml_type,
                w_rows,
                w_cols,
                n,
                xq,
                bounds,
                ids,
                total_rows,
                max_rows,
                dst,
                ld_dst,
                stream,
            ),
            "strata_mmq_mul_tab",
        )
    }
}

impl Drop for MmqCtx {
    fn drop(&mut self) {
        unsafe {
            strata_mmq_destroy(self.raw.as_ptr());
        }
    }
}

/// RAII wrapper around `strata_workers_t*`.
pub struct WorkersCtx {
    raw: NonNull<StrataWorkers>,
}

unsafe impl Send for WorkersCtx {}
unsafe impl Sync for WorkersCtx {}

impl WorkersCtx {
    pub fn new(threads: i32) -> KernelResult<Self> {
        let p = unsafe { strata_workers_create(threads) };
        NonNull::new(p)
            .map(|raw| Self { raw })
            .ok_or_else(|| KernelError::Call {
                op: "strata_workers_create".to_string(),
                message: last_error(),
            })
    }

    pub fn as_raw(&self) -> *mut StrataWorkers {
        self.raw.as_ptr()
    }

    pub fn threads(&self) -> i32 {
        unsafe { strata_workers_threads(self.raw.as_ptr()) }
    }
}

impl Drop for WorkersCtx {
    fn drop(&mut self) {
        unsafe {
            strata_workers_destroy(self.raw.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_and_struct_layouts_match_c_header() {
        check_abi_version().expect("strata_kernels.dll ABI version must match 1");
        assert_eq!(size_of::<StrataLikeliest>(), 8);
        assert_eq!(size_of::<StrataRope>(), 24);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<StrataKvq8>(), 24);
            assert_eq!(size_of::<StrataScaledRows>(), 640);
            assert_eq!(size_of::<StrataMmvqSlots>(), 192);
            assert_eq!(size_of::<StrataMmvqIds>(), 64);
            assert_eq!(size_of::<StrataMmvqMany>(), 232);
            assert_eq!(size_of::<StrataCpuExpert>(), 32);
            assert_eq!(size_of::<StrataGpuCachedBatch>(), 144);
            assert_eq!(offset_of!(StrataGpuCachedBatch, gu_bytes), 48);
            assert_eq!(size_of::<StrataKernelsRuntimeInfo>(), 24);
            assert_eq!(offset_of!(StrataKernelsRuntimeInfo, cudart_module_handle), 8);
            assert_eq!(offset_of!(StrataKernelsRuntimeInfo, dual_dll_detected), 16);
            assert_eq!(size_of::<StrataPolyMoeFusedArgs>(), 104);
            assert_eq!(offset_of!(StrataPolyMoeFusedArgs, clamp_limit), 80);
            assert_eq!(size_of::<StrataExpertBell>(), 4992);
            assert_eq!(offset_of!(StrataExpertBell, ack), 64);
            assert_eq!(offset_of!(StrataExpertBell, abort), 128);
            assert_eq!(offset_of!(StrataExpertBell, layer), 192);
            assert_eq!(offset_of!(StrataExpertBell, ack_def), 1792);
            assert_eq!(offset_of!(StrataExpertBell, dslot), 1856);
        }
    }

    #[test]
    fn shared_cudart_and_single_dll_runtime_check_passes() {
        let _cuda_guard = crate::core::CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let verified = verify_kernels_runtime()
            .expect("Rust and strata_kernels.dll must share one cudart and never load strata_poly_core.dll");
        let info = verified.info();
        assert_eq!(info.abi_version, STRATA_KERNELS_ABI_VERSION);
        assert_eq!(info.dual_dll_detected, 0);
        assert!(info.cudart_version >= 11000);
        assert_ne!(info.cudart_module_handle, 0);

        // Behavioral proof in test: trigger a benign non-sticky cudaErrorInvalidDevice on this
        // thread and verify strata_kernels.dll observes and clears the exact same cudart slot.
        let _ = strata_cuda::runtime::raw_get_last_error();
        let probe_err = strata_cuda::runtime::probe_invalid_device_error();
        let dll_err = unsafe { strata_kernels_get_last_error() };
        let after_err = strata_cuda::runtime::raw_get_last_error();
        assert_ne!(probe_err, 0);
        assert_eq!(dll_err, probe_err);
        assert_eq!(after_err, 0);
    }
}
