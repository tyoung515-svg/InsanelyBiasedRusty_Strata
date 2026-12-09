//! Qwen4-35B-A3B (`"qwen4exp"`) and looped-depth (`"qwen4exp_loop"`) architecture implementation.
//!
//! 4-stream low-rank Hyper-Connections (`hc = 4`, `hc_lr = 256`), 3:1 hybrid Gated DeltaNet
//! (sigmoid output gate) + QSA sparse-indexer full GQA attention (gated Q, 3-axis IMRoPE,
//! 4-to-1 pooled indexer keys, top-2048), CPU-resident Engram Per-Layer Embeddings (PLE) with
//! dilated causal depthwise conv1d in the prelude, 256-expert top-8 MoE with sigmoid-gated
//! shared expert, and embedded MTP draft block (optional planar Q4_0 draft head + curated vocab).
//! For `"qwen4exp_loop"`, core layers `[core_start, core_end)` run `n_passes_run` times with
//! isolated per-pass GDN/QSA state and FP32 cross-pass depth-attention + rank-r forget/gain gates.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use strata_cuda::runtime::{
    ck, event_create_disable_timing, event_record, event_synchronize, free_host,
    memcpy_d2d_async_raw, memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, stream_synchronize,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use strata_cuda::CudaGraphExec;
use strata_gguf::MetaValue;

use crate::arch::ArchModel;
use crate::core::{Dev, EngineCore, KvFmt, K_STAGE_ROWS};
use crate::kernels::{
    check_bool, check_rc, strata_attend, strata_attend_batch, strata_conv4_silu, strata_copy2,
    strata_gdn_mma_step_sigmoid, strata_gdn_step, strata_ggml_blck_size, strata_ggml_has_to_float,
    strata_ggml_to_float, strata_head_norm_rope, strata_likeliest, strata_loop_cat_rms_norm,
    strata_loop_gate_apply, strata_loop_mix, strata_mul_sigmoid, strata_native_mmvq_b6_rows,
    strata_native_mmvq_ids, strata_native_mmvq_ids_supported, strata_native_mmvq_many,
    strata_native_mmvq_many_fits, strata_native_mmvq_mixed, strata_native_mmvq_mixed_fits,
    strata_native_mmvq_mixed_rows, strata_native_mmvq_mixed_rows_fits, strata_native_mmvq_pair,
    strata_native_mmvq_set_b6_rows, strata_native_q8_1_bytes, strata_native_quantize_q8_1,
    strata_poly_moe_fused_enabled, strata_poly_moe_fused_run, strata_poly_moe_fused_supported,
    strata_q4_draft_head_act_bytes, strata_q4_draft_head_bytes, strata_q4_draft_head_gemv,
    strata_q4_draft_head_pack, strata_q4_draft_head_type_align,
    strata_q4_draft_head_type_supported, strata_q4_gdn_decode_fused, strata_q4_gdn_prompt_enabled,
    strata_q4_gdn_prompt_fused, strata_q4_gr_down_silu_quant,
    strata_q4_gr_fused_enabled, strata_q4_gr_fused_read, strata_q4_gr_fused_scratch_size,
    strata_q4_gr_gate_mean_quant, strata_q4_gr_norm_quant, strata_q4_gr_silu_quant,
    strata_q4_gr_split_silu_quant, strata_q4_gr_up_gate_mean_quant, strata_q4_gr_write,
    strata_q4_gr_write_norm_quant, strata_q4_likeliest_remap, strata_q4_moe_combine_gr_write,
    strata_q4_mul_sigmoid_q8_1, strata_q4_qsa_attend, strata_q4_qsa_attend_part_floats,
    strata_q4_qsa_attend_v3, strata_q4_qsa_score, strata_q4_qsa_topk, strata_q4_swiglu_clamp_q8_1,
    strata_qwen4_attend_sparse,
    strata_qwen4_grouped_rms_norm, strata_qwen4_idx_pool, strata_qwen4_idx_store_raw,
    strata_qwen4_loop_store_summary, strata_qwen4_mtp_concat, strata_qwen4_ple_dilated_conv_silu_add,
    strata_qwen4_ple_gate_value, strata_qwen4_sparse_work_floats, strata_qwen4_split_2,
    strata_rms_norm, strata_route_rows, strata_store_f16, strata_store_f16_at, strata_store_kv_q,
    strata_store_kv_q_at, strata_swiglu_clamp, strata_swiglu_clamp_q8_rows,
    strata_swiglu_clamp_rows, StrataKvq8, StrataMmvqIds, StrataMmvqMany,
};
use strata_ple::{Want, K_TYPE_BF16, K_TYPE_F32};

const K_HC: usize = 4;
const K_CONV: usize = 4;
const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;
const K_LOOP_NORM_EPS: f32 = 1e-6;
const K_ATTN_SCORE_FLOATS: usize = 16usize << 20;
const K_IDX_SCORE_BYTES: usize = 16usize << 20;
const K_TYPE_F16: u32 = 1;

extern "C" {
    fn cudaMemcpy2D(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
    ) -> i32;
}

#[inline]
fn is_quant_mat(t: u32) -> bool {
    t != K_TYPE_F32 && t != K_TYPE_F16 && t != K_TYPE_BF16
}

#[inline]
fn off_f32(addr: u64, floats: usize) -> u64 {
    if addr == 0 {
        0
    } else {
        addr + (floats * std::mem::size_of::<f32>()) as u64
    }
}

#[inline]
fn shift_f32(addr: u64, floats: isize) -> u64 {
    if addr == 0 {
        0
    } else {
        ((addr as i64) + (floats as i64) * (std::mem::size_of::<f32>() as i64)) as u64
    }
}

#[inline]
fn meta_as_i64(v: &MetaValue) -> Option<i64> {
    match v {
        MetaValue::Bool(b) => Some(i64::from(*b)),
        _ => v.as_i64(),
    }
}

#[inline]
fn meta_as_u64(v: &MetaValue) -> Option<u64> {
    match v {
        MetaValue::Bool(b) => Some(u64::from(*b)),
        _ => v.as_u64(),
    }
}

fn atoi_prefix(s: &str) -> i32 {
    let s = s.trim_start();
    let mut chars = s.chars().peekable();
    let mut sign = 1i64;
    if let Some(&c) = chars.peek() {
        if c == '-' {
            sign = -1;
            chars.next();
        } else if c == '+' {
            chars.next();
        }
    }
    let mut val = 0i64;
    let mut any = false;
    for c in chars {
        if let Some(d) = c.to_digit(10) {
            any = true;
            val = val.saturating_mul(10).saturating_add(d as i64);
        } else {
            break;
        }
    }
    if any {
        (sign * val).clamp(i32::MIN as i64, i32::MAX as i64) as i32
    } else {
        0
    }
}

fn gdn_mma_enabled() -> bool {
    static GDN_MMA_ON: OnceLock<bool> = OnceLock::new();
    *GDN_MMA_ON.get_or_init(|| {
        std::env::var("STRATA_GDN_MMA")
            .map(|v| !v.starts_with('0'))
            .unwrap_or(true)
    })
}

unsafe fn gather_ple_row_raw(
    ple_table: *const u8,
    ple_table_row: usize,
    ple_table_type: u32,
    ple_head_dim: usize,
    ple_table_scale: f32,
    row_idx: i64,
    dst: *mut f32,
) -> Result<()> {
    let src = ple_table.add((row_idx as usize) * ple_table_row);
    if ple_table_type == K_TYPE_F32 {
        std::ptr::copy_nonoverlapping(src.cast::<f32>(), dst, ple_head_dim);
    } else {
        check_rc(
            strata_ggml_to_float(
                ple_table_type as i32,
                src.cast(),
                dst,
                ple_head_dim as i64,
            ),
            "strata_ggml_to_float(ple)",
        )?;
    }
    if ple_table_scale != 1.0 {
        for i in 0..ple_head_dim {
            *dst.add(i) *= ple_table_scale;
        }
    }
    Ok(())
}

/// Loads and strictly validates a raw little-endian `i32` draft vocabulary file.
pub fn load_draft_vocab_file(path: &Path, n_vocab: usize) -> Result<Vec<i32>> {
    if path.as_os_str().is_empty() {
        bail!("draft vocab file path is empty");
    }
    if n_vocab == 0 {
        bail!("invalid model vocabulary size {n_vocab}");
    }
    let mut f = File::open(path)
        .with_context(|| format!("cannot open draft vocabulary file '{}'", path.display()))?;
    let sz = f
        .metadata()
        .with_context(|| format!("cannot stat draft vocabulary file '{}'", path.display()))?
        .len();
    if sz == 0 {
        bail!("draft vocabulary file '{}' is empty", path.display());
    }
    if sz % 4 != 0 {
        bail!(
            "draft vocabulary file '{}' has size {} bytes (must be a non-empty multiple of 4)",
            path.display(),
            sz
        );
    }
    let count = (sz / 4) as usize;
    if count > n_vocab {
        bail!(
            "draft vocabulary file '{}' has {} entries, exceeding model vocabulary size {}",
            path.display(),
            count,
            n_vocab
        );
    }
    let mut raw = vec![0u8; sz as usize];
    f.read_exact(&mut raw)
        .with_context(|| format!("failed reading draft vocabulary file '{}'", path.display()))?;

    let mut ids = Vec::with_capacity(count);
    let mut seen = vec![0u8; n_vocab];
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        let id = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if id < 0 || (id as usize) >= n_vocab {
            bail!(
                "draft vocabulary file '{}' contains out-of-range token id {} at index {} (vocab size {})",
                path.display(),
                id,
                i,
                n_vocab
            );
        }
        let u = id as usize;
        if seen[u] != 0 {
            bail!(
                "draft vocabulary file '{}' contains duplicate token id {} at index {}",
                path.display(),
                id,
                i
            );
        }
        seen[u] = 1;
        ids.push(id);
    }
    Ok(ids)
}

#[derive(Default)]
struct Block {
    gdn: bool,
    is_ple: bool,
    has_idx: bool,
    n_slots: usize,

    // Low-rank 4-stream hyper-connections (attn & ffn)
    hc_attn_norm: Dev,
    hc_attn_up: Dev,
    hc_attn_down_inject: Dev,
    hc_attn_down: Dev,
    hc_attn_inject: Dev,
    hc_ffn_norm: Dev,
    hc_ffn_up: Dev,
    hc_ffn_down_inject: Dev,
    hc_ffn_down: Dev,
    hc_ffn_inject: Dev,

    // Engram PLE (prelude layer only, always 1 slot)
    ple_key: Dev,
    ple_value: Dev,
    ple_norm_key: Dev,
    ple_norm_query: Dev,
    ple_norm_conv: Dev,
    ple_conv1d: Dev,
    ple_past: u64,

    // Gated DeltaNet (GDN)
    wqkv_z: Dev,
    wqkv: Dev,
    wz: Dev,
    beta_alpha: Dev,
    alpha: Dev,
    beta: Dev,
    conv: Dev,
    dt: Dev,
    a: Dev,
    o_norm: Dev,
    wo: Dev,
    past: Vec<u64>,
    s: Vec<u64>,

    // QSA sparse-indexer full GQA attention
    wq: Dev,
    wk: Dev,
    wv: Dev,
    q_norm: Dev,
    k_norm: Dev,
    idx_q: Dev,
    idx_k: Dev,
    idx_q_norm: Dev,
    idx_k_norm: Dev,
    keys: Vec<u64>,
    vals: Vec<u64>,
    k_codes: Vec<u64>,
    k_scales: Vec<u64>,
    v_codes: Vec<u64>,
    v_scales: Vec<u64>,
    idx_pool: Vec<u64>,
    idx_ring: Vec<u64>,

    // Shared expert gate
    sh_gate_inp: Dev,

    // Cross-pass loop adapter (FP32, core layers only)
    has_loop_ctrl: bool,
    loop_msg_query: Dev,
    loop_attn_down: Dev,
    loop_attn_gain: Dev,
    loop_attn_forget: Dev,
    loop_ffn_down: Dev,
    loop_ffn_gain: Dev,
    loop_ffn_forget: Dev,
}

/// Qwen4-35B-A3B (`"qwen4exp"`) and looped-depth (`"qwen4exp_loop"`) architecture state.
pub struct Qwen4Exp {
    looped: bool,
    prev_b6: i32,
    blocks: Vec<Block>,

    // Final hyper-connection head mixer (replaces output_norm.weight)
    hc_head_norm: Dev,
    hc_head_down: Dev,
    hc_head_up: Dev,
    // MTP draft block head mixer (blk.n_layer.nextn.hc_head_*)
    d_hc_head_norm: Dev,
    d_hc_head_down: Dev,
    d_hc_head_up: Dev,

    // Architecture geometry
    n_embd: usize,
    hc: usize,
    hc_lr: usize,
    hc_dim: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_rot: usize,
    sections: usize,
    theta_scale: f32,
    axes: u64,
    h_axes: Vec<i32>,
    axes_pos: i64,
    axes_n: usize,
    axes_set: u64,
    s_dim: usize,
    k_heads: usize,
    v_heads: usize,
    d_inner: usize,
    conv_dim: usize,
    idx_heads: usize,
    idx_dim: usize,
    idx_top_k: usize,
    kpool: usize,
    is_recr: Vec<u8>,
    compress_ratios: Vec<usize>,
    is_ple: Vec<u8>,

    // PLE (Engram) configuration & CPU-resident table
    ple_ngram: usize,
    ple_heads_per_ngram: usize,
    ple_n_heads: usize,
    ple_head_dim: usize,
    ple_conv_k: usize,
    ple_hist: usize,
    ple_eos: i32,
    ple_image_tok: i32,
    ple_mult: Vec<u64>,
    ple_head_off: Vec<u64>,
    ple_head_vocab: Vec<u64>,
    ple_table: *const u8,
    ple_table_row: usize,
    ple_table_type: u32,
    ple_table_rows: i64,
    ple_table_scale: f32,
    h_ple_emb: *mut f32,
    d_ple_emb: u64,
    seq_toks: Vec<Vec<i32>>,

    // Loop geometry
    core_start: usize,
    core_end: usize,
    n_passes_file: usize,
    n_passes_run: usize,
    gate_rank: usize,
    active_pass: usize,
    stack_prev: usize,
    stack_cur: usize,

    // Slot totals across runs(il)
    n_gdn_slots: usize,
    n_qsa_slots: usize,
    n_ple_layers: usize,
    ring: usize,
    dense_max_kv: usize,
    chunk: usize,
    idx_score_stride: usize,
    idx_score_rows: usize,
    sel_stride: usize,

    // Device scratch (HC)
    hc_xn: u64,
    hc_lo_inj: u64,
    hc_lo: u64,
    hc_gate: u64,
    inj_attn: u64,
    inj_ffn: u64,
    hc_xq: u64,
    hc_lo_xq: u64,
    attn_q8: u64,
    sh_q8: u64,
    q8_cnt: u64,
    gr_fused_part: u64,
    gr_fused_ssg: u64,

    // Opt-in doorbell routing (`STRATA_QWEN4_BELL=1`, default OFF)
    bells_on: bool,

    // Opt-in planar Q4_0 draft LM head & curated draft vocabulary
    draft_head_init: bool,
    draft_head_q4: u64,
    draft_head_act: u64,
    draft_vocab_dev: u64,
    draft_q4_rows: usize,

    // Device scratch (PLE)
    ple_k: u64,
    ple_v: u64,
    ple_kn: u64,
    ple_qn: u64,
    ple_gated: u64,
    ple_normed: u64,

    // Device scratch (GDN)
    qkvz: u64,
    proj: u64,
    qkv: u64,
    z: u64,
    ba: u64,
    alpha: u64,
    beta: u64,
    gated: u64,

    // Device scratch (QSA)
    qg: u64,
    q: u64,
    kraw: u64,
    k: u64,
    v: u64,
    att: u64,
    attn_score: u64,
    awork: u64,
    q8w: u64,
    work_halves: usize,
    ikr: u64,
    iqr: u64,
    iq: u64,
    idx_score: u64,
    sparse_tmp: u64,
    sparse_tmp_floats: usize,
    sel: u64,
    sel_count: u64,
    sg: u64,

    // Device scratch (Loop cross-pass)
    r_prelude: u64,
    key_stack: [u64; 2],
    m_attn: u64,
    m_ffn: u64,
    loop_cat: u64,
    loop_r: u64,
    loop_f: u64,
    loop_g: u64,

    // Device scratch (MTP draft block)
    mtp_en: u64,
    mtp_hn: u64,
    mtp_cat: u64,
    mtp_r: u64,
    draft_graphs: BTreeMap<i32, CudaGraphExec>,
}

// SAFETY: `ple_table` points into immutable memory-mapped GGUF shards owned by `EngineCore`,
// and `h_ple_emb` is a CUDA pinned host buffer allocated via `EngineCore::hmalloc` and freed
// either on `Drop` or by `EngineCore::drop`.
unsafe impl Send for Qwen4Exp {}

impl Drop for Qwen4Exp {
    fn drop(&mut self) {
        unsafe {
            let _ = strata_native_mmvq_set_b6_rows(self.prev_b6);
        }
        // `h_ple_emb` is registered in `EngineCore::host_allocs` when allocated via `core.hmalloc`,
        // so `EngineCore::drop` frees it.
        let _ = free_host;
    }
}

impl Qwen4Exp {
    pub fn new(looped: bool) -> Self {
        Self::new_with_b6(looped, None)
    }

    /// Creates a `Qwen4Exp` instance using the centrally parsed `STRATA_B6_MMVQ_ROWS` override
    /// (`None` = unset -> enable B6 mode 2; `Some(0)` = explicitly disabled).
    pub fn new_with_b6(looped: bool, b6_env: Option<i32>) -> Self {
        let prev_b6 = unsafe { strata_native_mmvq_b6_rows() };
        if prev_b6 == 0 {
            let env_zero = b6_env == Some(0);
            if !env_zero {
                unsafe {
                    let _ = strata_native_mmvq_set_b6_rows(2);
                }
            }
        }
        Self {
            looped,
            prev_b6,
            blocks: Vec::new(),
            hc_head_norm: Dev::default(),
            hc_head_down: Dev::default(),
            hc_head_up: Dev::default(),
            d_hc_head_norm: Dev::default(),
            d_hc_head_down: Dev::default(),
            d_hc_head_up: Dev::default(),
            n_embd: 0,
            hc: K_HC,
            hc_lr: 256,
            hc_dim: 0,
            n_head: 0,
            n_kv: 0,
            head_dim: 0,
            n_rot: 0,
            sections: 1,
            theta_scale: 0.0,
            axes: 0,
            h_axes: Vec::new(),
            axes_pos: -1,
            axes_n: 0,
            axes_set: 0,
            s_dim: 0,
            k_heads: 0,
            v_heads: 0,
            d_inner: 0,
            conv_dim: 0,
            idx_heads: 0,
            idx_dim: 0,
            idx_top_k: 0,
            kpool: 0,
            is_recr: Vec::new(),
            compress_ratios: Vec::new(),
            is_ple: Vec::new(),
            ple_ngram: 0,
            ple_heads_per_ngram: 0,
            ple_n_heads: 0,
            ple_head_dim: 0,
            ple_conv_k: 0,
            ple_hist: 0,
            ple_eos: 0,
            ple_image_tok: 0,
            ple_mult: Vec::new(),
            ple_head_off: Vec::new(),
            ple_head_vocab: Vec::new(),
            ple_table: std::ptr::null(),
            ple_table_row: 0,
            ple_table_type: 0,
            ple_table_rows: 0,
            ple_table_scale: 1.0,
            h_ple_emb: std::ptr::null_mut(),
            d_ple_emb: 0,
            seq_toks: Vec::new(),
            core_start: 0,
            core_end: 0,
            n_passes_file: 1,
            n_passes_run: 1,
            gate_rank: 0,
            active_pass: 0,
            stack_prev: 0,
            stack_cur: 0,
            n_gdn_slots: 0,
            n_qsa_slots: 0,
            n_ple_layers: 0,
            ring: 0,
            dense_max_kv: 0,
            chunk: 1,
            idx_score_stride: 0,
            idx_score_rows: 1,
            sel_stride: 0,
            hc_xn: 0,
            hc_lo_inj: 0,
            hc_lo: 0,
            hc_gate: 0,
            inj_attn: 0,
            inj_ffn: 0,
            hc_xq: 0,
            hc_lo_xq: 0,
            attn_q8: 0,
            sh_q8: 0,
            q8_cnt: 0,
            gr_fused_part: 0,
            gr_fused_ssg: 0,
            bells_on: std::env::var("STRATA_QWEN4_BELL")
                .map(|v| !v.is_empty() && !v.starts_with('0'))
                .unwrap_or(false),
            draft_head_init: false,
            draft_head_q4: 0,
            draft_head_act: 0,
            draft_vocab_dev: 0,
            draft_q4_rows: 0,
            ple_k: 0,
            ple_v: 0,
            ple_kn: 0,
            ple_qn: 0,
            ple_gated: 0,
            ple_normed: 0,
            qkvz: 0,
            proj: 0,
            qkv: 0,
            z: 0,
            ba: 0,
            alpha: 0,
            beta: 0,
            gated: 0,
            qg: 0,
            q: 0,
            kraw: 0,
            k: 0,
            v: 0,
            att: 0,
            attn_score: 0,
            awork: 0,
            q8w: 0,
            work_halves: 0,
            ikr: 0,
            iqr: 0,
            iq: 0,
            idx_score: 0,
            sparse_tmp: 0,
            sparse_tmp_floats: 0,
            sel: 0,
            sel_count: 0,
            sg: 0,
            r_prelude: 0,
            key_stack: [0, 0],
            m_attn: 0,
            m_ffn: 0,
            loop_cat: 0,
            loop_r: 0,
            loop_f: 0,
            loop_g: 0,
            mtp_en: 0,
            mtp_hn: 0,
            mtp_cat: 0,
            mtp_r: 0,
            draft_graphs: BTreeMap::new(),
        }
    }

    pub fn is_looped(&self) -> bool {
        self.looped
    }

    pub fn is_recr(&self) -> &[u8] {
        &self.is_recr
    }

    pub fn compress_ratios(&self) -> &[usize] {
        &self.compress_ratios
    }

    pub fn is_ple(&self) -> &[u8] {
        &self.is_ple
    }

    pub fn ple_n_heads(&self) -> usize {
        self.ple_n_heads
    }

    pub fn ple_head_dim(&self) -> usize {
        self.ple_head_dim
    }

    pub fn ple_ngram(&self) -> usize {
        self.ple_ngram
    }

    pub fn ple_conv_k(&self) -> usize {
        self.ple_conv_k
    }

    pub fn ple_hist(&self) -> usize {
        self.ple_hist
    }

    pub fn hc(&self) -> usize {
        self.hc
    }

    pub fn hc_lr(&self) -> usize {
        self.hc_lr
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_dim
    }

    pub fn kpool(&self) -> usize {
        self.kpool
    }

    pub fn idx_dim(&self) -> usize {
        self.idx_dim
    }

    pub fn n_passes_file(&self) -> usize {
        self.n_passes_file
    }

    pub fn n_passes_run(&self) -> usize {
        self.n_passes_run
    }

    pub fn active_pass(&self) -> usize {
        self.active_pass
    }

    pub fn stack_cur(&self) -> usize {
        self.stack_cur
    }

    pub fn stack_prev(&self) -> usize {
        self.stack_prev
    }

    #[doc(hidden)]
    pub fn init_cpu_blocks_for_test(&mut self, core: &EngineCore) {
        let n_all = core.n_layer + usize::from(core.block_layer);
        self.blocks.clear();
        self.blocks.resize_with(n_all, Block::default);
        self.n_gdn_slots = 0;
        self.n_qsa_slots = 0;
        self.n_ple_layers = 0;
        for il in 0..n_all {
            let in_core = self.looped && il >= self.core_start && il < self.core_end;
            let n_slots = if in_core && self.n_passes_run > 1 {
                self.n_passes_run
            } else {
                1
            };
            let is_ple = self.is_ple[il] != 0;
            let gdn = self.is_recr[il] != 0;
            let has_idx = !gdn
                && self.compress_ratios[il] > 0
                && core.tensor(Some(il), "indexer.q_proj.weight", None).is_some();
            if core.runs(il) {
                if is_ple {
                    self.n_ple_layers += 1;
                }
                if gdn {
                    self.n_gdn_slots += n_slots;
                } else {
                    self.n_qsa_slots += n_slots;
                }
            }
            let b = &mut self.blocks[il];
            b.gdn = gdn;
            b.is_ple = is_ple;
            b.has_idx = has_idx;
            b.n_slots = n_slots;
        }
    }

    /// Computes 3-axis IMRoPE `(t, h, w)` coordinates for sequence row `row`.
    pub fn turn_of(&self, core: &EngineCore, row: i64) -> [i32; 3] {
        let mut skipped = 0i64;
        for im in &core.images {
            if row < im.at {
                break;
            }
            let im_n = im.n as i64;
            let im_nx = im.nx as i64;
            if row < im.at + im_n {
                let p = im.at - skipped;
                let j = row - im.at;
                return [
                    p as i32,
                    (p + j / im_nx) as i32,
                    (p + j % im_nx) as i32,
                ];
            }
            skipped += im_n - im_nx.max(im_n / im_nx);
        }
        let v = (row - skipped) as i32;
        [v, v, v]
    }

    /// Computes PLE n-gram hashed embedding rows into `dst` (host slice of `tokens.len() * n_embd` floats),
    /// updating `seq_toks[core.bound]` if initialized. Pure CPU helper matching `on_run_tokens`.
    pub fn compute_ple_rows_host(
        &mut self,
        core: &EngineCore,
        tokens: &[i32],
        pos: i64,
        dst: &mut [f32],
    ) -> Result<()> {
        if self.ple_n_heads == 0 || tokens.is_empty() {
            return Ok(());
        }
        let n = tokens.len();
        if dst.len() < n * core.n_embd {
            bail!("compute_ple_rows_host: dst too small");
        }
        if self.seq_toks.is_empty() {
            let n_seq = (core.opt.batch + 1).max(1) as usize;
            self.seq_toks = vec![vec![-1i32; core.opt.max_context.max(0) as usize]; n_seq];
        }
        let hist = &mut self.seq_toks[core.bound];
        let img_tok = if self.ple_image_tok != 0 {
            self.ple_image_tok
        } else {
            self.ple_eos
        };

        for (i, &t) in tokens.iter().enumerate() {
            let p = pos + i as i64;
            let tok = if core.image_at(p).is_some() {
                img_tok
            } else {
                t
            };
            hist[p as usize] = tok;
        }

        let mut ctx = [0i64; 8];
        let ple_table = self.ple_table;
        let ple_table_row = self.ple_table_row;
        let ple_table_type = self.ple_table_type;
        let ple_head_dim = self.ple_head_dim;
        let ple_table_scale = self.ple_table_scale;
        let ple_ngram = self.ple_ngram;
        let ple_eos = self.ple_eos;
        let ple_heads_per_ngram = self.ple_heads_per_ngram;
        let ple_mult = &self.ple_mult;
        let ple_head_vocab = &self.ple_head_vocab;
        let ple_head_off = &self.ple_head_off;

        for i in 0..n {
            let p = pos + i as i64;
            ctx[0] = hist[p as usize] as i64;
            let mut cut = false;
            for s in 1..ple_ngram {
                let t = if !cut && p - (s as i64) >= 0 {
                    hist[(p - s as i64) as usize]
                } else {
                    -1
                };
                cut = cut || t < 0 || t == ple_eos;
                ctx[s] = if cut { ple_eos as i64 } else { t as i64 };
            }
            let row_out = unsafe { dst.as_mut_ptr().add(i * core.n_embd) };
            for ng in 2..=ple_ngram {
                let mut mixed = (ctx[0] as u64).wrapping_mul(ple_mult[0]);
                for j in 1..ng {
                    mixed ^= (ctx[j] as u64).wrapping_mul(ple_mult[j]);
                }
                let base = (ng - 2) * ple_heads_per_ngram;
                for g in 0..ple_heads_per_ngram {
                    let h_i = base + g;
                    let tbl_row = (mixed % ple_head_vocab[h_i] + ple_head_off[h_i]) as i64;
                    unsafe {
                        gather_ple_row_raw(
                            ple_table,
                            ple_table_row,
                            ple_table_type,
                            ple_head_dim,
                            ple_table_scale,
                            tbl_row,
                            row_out.add(h_i * ple_head_dim),
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn setup_draft_head_q4(&mut self, core: &mut EngineCore) -> Result<()> {
        self.draft_head_init = true;
        let mut vocab_path = core.opt.draft_vocab_file.clone();
        if vocab_path.is_empty() {
            if let Ok(env) = std::env::var("STRATA_QWEN4_DRAFT_VOCAB_FILE") {
                if !env.is_empty() {
                    vocab_path = env;
                }
            }
        }
        let mut use_q4 = core.opt.draft_head_q4;
        if !use_q4 {
            if let Ok(env) = std::env::var("STRATA_QWEN4_DRAFT_HEAD_Q4") {
                if atoi_prefix(&env) != 0 {
                    use_q4 = true;
                }
            }
        }

        let mut vocab_ids: Vec<i32> = Vec::new();
        if !vocab_path.is_empty() {
            vocab_ids = load_draft_vocab_file(Path::new(&vocab_path), core.n_vocab)
                .map_err(|e| anyhow!("qwen4exp: {e}"))?;
            let bytes = vocab_ids.len() * std::mem::size_of::<i32>();
            let dev = core.dmalloc(bytes, "Q4 draft vocab")?;
            unsafe {
                core.h2d(dev, vocab_ids.as_ptr().cast(), bytes)?;
            }
            self.draft_vocab_dev = dev;
        }

        if !use_q4 {
            if self.draft_vocab_dev != 0 {
                let supported = unsafe {
                    strata_q4_draft_head_type_supported(core.output.dtype) > 0
                        && (core.n_embd as i32)
                            % strata_q4_draft_head_type_align(core.output.dtype).max(1)
                            == 0
                };
                use_q4 = supported;
            }
            if !use_q4 {
                return Ok(());
            }
        }

        let supported = unsafe { strata_q4_draft_head_type_supported(core.output.dtype) > 0 };
        let align = unsafe { strata_q4_draft_head_type_align(core.output.dtype) };
        if !supported || align <= 0 || (core.n_embd as i32) % align != 0 {
            eprintln!(
                "strata-poly: --draft-head-q4 skipped (unsupported output.weight type {} or n_embd {})",
                core.output.dtype, core.n_embd
            );
            return Ok(());
        }

        self.draft_q4_rows = if self.draft_vocab_dev != 0 {
            vocab_ids.len()
        } else {
            core.draft_rows()
        };
        let q4_bytes =
            unsafe { strata_q4_draft_head_bytes(core.n_embd as i32, self.draft_q4_rows as i64) };
        let act_bytes = unsafe { strata_q4_draft_head_act_bytes(core.n_embd as i32, 1) };
        self.draft_head_q4 = core.dmalloc(q4_bytes, "Q4 draft head")?;
        self.draft_head_act = core.dmalloc(act_bytes, "Q4 draft head act")?;
        check_rc(
            unsafe {
                strata_q4_draft_head_pack(
                    core.output.p as *const c_void,
                    core.output.dtype,
                    core.n_embd as i32,
                    core.n_vocab as i64,
                    self.draft_vocab_dev as *const i32,
                    self.draft_q4_rows as i64,
                    self.draft_head_q4 as *mut c_void,
                    core.st,
                )
            },
            "strata_q4_draft_head_pack",
        )?;
        unsafe { stream_synchronize(core.st)? };
        eprintln!(
            "strata-poly: qwen4exp: planar Q4_0 draft head active ({} rows, {:.1} MiB{})",
            self.draft_q4_rows,
            (q4_bytes as f64) / ((1u64 << 20) as f64),
            if self.draft_vocab_dev != 0 {
                ", curated vocab"
            } else {
                ""
            }
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_gr_fused(
        &self,
        core: &EngineCore,
        w_norm: &Dev,
        w_down_inj: &Dev,
        w_down: &Dev,
        w_up: &Dev,
        w_inj: &Dev,
        r_io: u64,
        block_out: u64,
        prev_inj: u64,
        out_mixed: u64,
        out_xq: u64,
        out_inj: u64,
        n: usize,
    ) -> Result<bool> {
        if !(1..=2).contains(&n) || self.gr_fused_part == 0 || self.gr_fused_ssg == 0 {
            return Ok(false);
        }
        if w_norm.p == 0 || w_up.p == 0 {
            return Ok(false);
        }
        let has_merged = w_down_inj.p != 0;
        let wd = if has_merged { w_down_inj } else { w_down };
        if wd.p == 0 {
            return Ok(false);
        }
        let has_inj = has_merged || w_inj.p != 0;
        let w_inj_type = if !has_merged && w_inj.p != 0 {
            w_inj.dtype as i32
        } else {
            0
        };
        let w_inj_ptr = if !has_merged && w_inj.p != 0 {
            w_inj.p as *const c_void
        } else {
            std::ptr::null()
        };
        Ok(check_bool(
            unsafe {
                strata_q4_gr_fused_read(
                    wd.dtype as i32,
                    wd.p as *const c_void,
                    w_inj_type,
                    w_inj_ptr,
                    i32::from(has_inj),
                    w_up.dtype as i32,
                    w_up.p as *const c_void,
                    r_io as *mut f32,
                    block_out as *const f32,
                    prev_inj as *const f32,
                    w_norm.p as *const f32,
                    out_mixed as *mut f32,
                    out_xq as *mut c_void,
                    out_inj as *mut f32,
                    self.gr_fused_part as *mut f32,
                    self.gr_fused_ssg as *mut f32,
                    self.q8_cnt as *mut u32,
                    core.n_embd as i32,
                    self.hc as i32,
                    self.hc_lr as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                )
            },
            "strata_q4_gr_fused_read",
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        core: &mut EngineCore,
        r: u64,
        w_norm: &Dev,
        w_down_inj: &Dev,
        w_down: &Dev,
        w_up: &Dev,
        w_inj: &Dev,
        mixed_out: u64,
        inj_out: u64,
        n: usize,
        mixed_xq: u64,
        r_write: u64,
        prev_bo: u64,
        prev_inj: u64,
    ) -> Result<()> {
        if (1..=2).contains(&n)
            && self.gr_fused_part != 0
            && self.gr_fused_ssg != 0
            && (r_write == 0 || r_write == r)
            && unsafe { strata_q4_gr_fused_enabled() > 0 }
        {
            let apply = r_write != 0 && prev_bo != 0 && prev_inj != 0;
            let r_io = if apply { r_write } else { r };
            let bo = if apply { prev_bo } else { 0 };
            let pinj = if apply { prev_inj } else { 0 };
            if self.try_gr_fused(
                core, w_norm, w_down_inj, w_down, w_up, w_inj, r_io, bo, pinj, mixed_out,
                mixed_xq, inj_out, n,
            )? {
                return Ok(());
            }
        }
        let small = (1..=8).contains(&n);
        let down = if w_down_inj.p != 0 {
            *w_down_inj
        } else {
            *w_down
        };
        let has_inj = w_down_inj.p != 0;
        let need_xn_xq = small
            && (core.n_embd % 32 == 0)
            && (is_quant_mat(down.dtype)
                || (!has_inj && w_inj.p != 0 && is_quant_mat(w_inj.dtype)));
        let need_lo_xq = small && (self.hc_lr % 32 == 0) && is_quant_mat(w_up.dtype);

        let xn_xq = if need_xn_xq { self.hc_xq } else { 0 };
        let lo_xq = if need_lo_xq { self.hc_lo_xq } else { 0 };

        if r_write != 0 && prev_bo != 0 && prev_inj != 0 {
            check_rc(
                unsafe {
                    strata_q4_gr_write_norm_quant(
                        r_write as *mut f32,
                        prev_bo as *const f32,
                        prev_inj as *const f32,
                        w_norm.p as *const f32,
                        self.hc_xn as *mut f32,
                        xn_xq as *mut c_void,
                        core.n_embd as i32,
                        self.hc as i32,
                        n as i32,
                        core.rms_eps,
                        core.st,
                    )
                },
                "strata_q4_gr_write_norm_quant",
            )?;
        } else {
            check_rc(
                unsafe {
                    strata_q4_gr_norm_quant(
                        r as *const f32,
                        w_norm.p as *const f32,
                        self.hc_xn as *mut f32,
                        xn_xq as *mut c_void,
                        core.n_embd as i32,
                        self.hc as i32,
                        n as i32,
                        core.rms_eps,
                        core.st,
                    )
                },
                "strata_q4_gr_norm_quant",
            )?;
        }

        let down_fused = small
            && check_bool(
                unsafe {
                    strata_q4_gr_down_silu_quant(
                        down.dtype as i32,
                        down.p as *const c_void,
                        xn_xq as *const c_void,
                        self.hc_xn as *const f32,
                        self.hc_lo as *mut f32,
                        lo_xq as *mut c_void,
                        if has_inj { inj_out } else { 0 } as *mut f32,
                        self.q8_cnt as *mut u32,
                        self.hc_dim as i32,
                        self.hc_lr as i32,
                        self.hc as i32,
                        i32::from(has_inj),
                        n as i32,
                        core.st,
                    )
                },
                "strata_q4_gr_down_silu_quant",
            )?;
        if !down_fused {
            if has_inj {
                core.lin(w_down_inj, self.hc_xn, self.hc_lo_inj, n, xn_xq, 0, false)?;
                check_rc(
                    unsafe {
                        strata_q4_gr_split_silu_quant(
                            self.hc_lo_inj as *const f32,
                            self.hc_lo as *mut f32,
                            lo_xq as *mut c_void,
                            inj_out as *mut f32,
                            self.hc_lr as i32,
                            self.hc as i32,
                            n as i32,
                            core.st,
                        )
                    },
                    "strata_q4_gr_split_silu_quant",
                )?;
            } else {
                core.lin(w_down, self.hc_xn, self.hc_lo, n, xn_xq, 0, false)?;
                check_rc(
                    unsafe {
                        strata_q4_gr_silu_quant(
                            self.hc_lo as *mut f32,
                            lo_xq as *mut c_void,
                            self.hc_lr as i32,
                            self.hc as i32,
                            n as i32,
                            core.st,
                        )
                    },
                    "strata_q4_gr_silu_quant",
                )?;
            }
        }
        if !has_inj && w_inj.p != 0 && inj_out != 0 {
            core.lin(w_inj, self.hc_xn, inj_out, n, xn_xq, 0, false)?;
        }

        let up_fused = small
            && check_bool(
                unsafe {
                    strata_q4_gr_up_gate_mean_quant(
                        w_up.dtype as i32,
                        w_up.p as *const c_void,
                        lo_xq as *const c_void,
                        self.hc_lo as *const f32,
                        self.hc_xn as *const f32,
                        mixed_out as *mut f32,
                        mixed_xq as *mut c_void,
                        self.q8_cnt as *mut u32,
                        core.n_embd as i32,
                        self.hc as i32,
                        self.hc_lr as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_q4_gr_up_gate_mean_quant",
            )?;
        if !up_fused {
            core.lin(w_up, self.hc_lo, self.hc_gate, n, lo_xq, 0, false)?;
            check_rc(
                unsafe {
                    strata_q4_gr_gate_mean_quant(
                        self.hc_xn as *const f32,
                        self.hc_gate as *const f32,
                        mixed_out as *mut f32,
                        mixed_xq as *mut c_void,
                        core.n_embd as i32,
                        self.hc as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_q4_gr_gate_mean_quant",
            )?;
        }
        Ok(())
    }

    fn run_ple(&self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let b = &self.blocks[il];
        let ple_key = b.ple_key;
        let ple_value = b.ple_value;
        let ple_norm_key = b.ple_norm_key;
        let ple_norm_query = b.ple_norm_query;
        let ple_norm_conv = b.ple_norm_conv;
        let ple_conv1d = b.ple_conv1d;
        let ple_past = b.ple_past;

        core.lin_pair(&ple_key, &ple_value, self.d_ple_emb, self.ple_k, self.ple_v, n, 0)?;
        check_rc(
            unsafe {
                strata_qwen4_grouped_rms_norm(
                    self.ple_k as *const f32,
                    ple_norm_key.p as *const f32,
                    self.ple_kn as *mut f32,
                    core.n_embd as i32,
                    self.hc as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                )
            },
            "strata_qwen4_grouped_rms_norm(ple_k)",
        )?;
        check_rc(
            unsafe {
                strata_qwen4_grouped_rms_norm(
                    core.r as *const f32,
                    ple_norm_query.p as *const f32,
                    self.ple_qn as *mut f32,
                    core.n_embd as i32,
                    self.hc as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                )
            },
            "strata_qwen4_grouped_rms_norm(ple_q)",
        )?;
        check_rc(
            unsafe {
                strata_qwen4_ple_gate_value(
                    self.ple_kn as *const f32,
                    self.ple_qn as *const f32,
                    self.ple_v as *const f32,
                    self.ple_gated as *mut f32,
                    core.n_embd as i32,
                    self.hc as i32,
                    n as i32,
                    core.st,
                )
            },
            "strata_qwen4_ple_gate_value",
        )?;
        check_rc(
            unsafe {
                strata_qwen4_grouped_rms_norm(
                    self.ple_gated as *const f32,
                    ple_norm_conv.p as *const f32,
                    self.ple_normed as *mut f32,
                    core.n_embd as i32,
                    self.hc as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                )
            },
            "strata_qwen4_grouped_rms_norm(ple_conv)",
        )?;
        let snap_ptr = if core.snap_bits != 0 {
            let elem_off = ((ple_past - core.state) / 4) as usize;
            off_f32(core.snap_at, elem_off) as *mut f32
        } else {
            std::ptr::null_mut()
        };
        check_rc(
            unsafe {
                strata_qwen4_ple_dilated_conv_silu_add(
                    self.ple_normed as *const f32,
                    ple_past as *mut f32,
                    ple_conv1d.p as *const f32,
                    self.ple_gated as *const f32,
                    core.r as *mut f32,
                    self.hc_dim as i32,
                    self.ple_conv_k as i32,
                    self.ple_ngram as i32,
                    n as i32,
                    core.st,
                    snap_ptr,
                    core.rec_n,
                    core.snap_bits,
                )
            },
            "strata_qwen4_ple_dilated_conv_silu_add",
        )?;
        Ok(())
    }

    fn lin_mixed(&self, core: &EngineCore, ws: &[&Dev], ys: &[u64], n: usize) -> Result<bool> {
        let count = ws.len();
        if core.xq == 0 || !(1..=8).contains(&n) || !(2..=8).contains(&count) {
            return Ok(false);
        }
        let n_in = ws[0].n_in;
        let mut m = StrataMmvqMany::default();
        let mut types = [0i32; 8];
        let mut same_type = true;
        let b6 = unsafe { strata_native_mmvq_b6_rows() };
        let mut has_large_b6 = false;
        for i in 0..count {
            let w = ws[i];
            if w.p == 0 || w.dtype == K_TYPE_F32 || w.dtype == K_TYPE_BF16 || w.n_in != n_in {
                return Ok(false);
            }
            let tp = w.dtype as i32;
            if b6 > 0 && n >= 2 && w.n_out >= 1024 && matches!(tp, 12 | 13 | 14 | 23) {
                has_large_b6 = true;
            }
            m.w[i] = w.p as *const c_void;
            m.x_q8_1[i] = core.xq as *const c_void;
            m.y[i] = ys[i] as *mut f32;
            m.n_out[i] = w.n_out;
            types[i] = tp;
            same_type = same_type && (tp == types[0]);
        }
        m.count = count as i32;
        if n == 1 {
            if same_type
                && check_bool(
                    unsafe { strata_native_mmvq_many_fits(types[0], &m, n_in) },
                    "strata_native_mmvq_many_fits",
                )?
            {
                check_rc(
                    unsafe { strata_native_mmvq_many(types[0], &m, n_in, core.st) },
                    "strata_native_mmvq_many",
                )?;
                return Ok(true);
            }
            if check_bool(
                unsafe { strata_native_mmvq_mixed_fits(types.as_ptr(), &m, n_in) },
                "strata_native_mmvq_mixed_fits",
            )? {
                return Ok(check_bool(
                    unsafe { strata_native_mmvq_mixed(types.as_ptr(), &m, n_in, core.st) },
                    "strata_native_mmvq_mixed",
                )?);
            }
            return Ok(false);
        }
        if count == 2
            && same_type
            && check_bool(
                unsafe {
                    strata_native_mmvq_pair(
                        types[0],
                        m.w[0],
                        m.w[1],
                        core.xq as *const c_void,
                        m.y[0],
                        m.y[1],
                        n_in,
                        m.n_out[0],
                        n as i32,
                        core.st,
                        m.n_out[1],
                    )
                },
                "strata_native_mmvq_pair",
            )?
        {
            return Ok(true);
        }
        if !has_large_b6
            && check_bool(
                unsafe { strata_native_mmvq_mixed_rows_fits(types.as_ptr(), &m, n_in, n as i32) },
                "strata_native_mmvq_mixed_rows_fits",
            )?
        {
            return Ok(check_bool(
                unsafe {
                    strata_native_mmvq_mixed_rows(types.as_ptr(), &m, n_in, n as i32, core.st)
                },
                "strata_native_mmvq_mixed_rows",
            )?);
        }
        Ok(false)
    }

    fn run_gdn(&self, core: &mut EngineCore, il: usize, slot: usize, n: usize) -> Result<()> {
        let b = &self.blocks[il];
        let past = b.past[slot];
        let s = b.s[slot];
        let wqkv_z = b.wqkv_z;
        let wqkv = b.wqkv;
        let wz = b.wz;
        let beta_alpha = b.beta_alpha;
        let beta = b.beta;
        let alpha = b.alpha;
        let conv = b.conv;
        let dt = b.dt;
        let a = b.a;
        let o_norm = b.o_norm;
        let wo = b.wo;

        let snap_past = if core.snap_bits != 0 {
            off_f32(core.snap_at, ((past - core.state) / 4) as usize) as *mut f32
        } else {
            std::ptr::null_mut()
        };
        let snap_state = if core.snap_bits != 0 {
            off_f32(core.snap_at, ((s - core.state) / 4) as usize) as *mut f32
        } else {
            std::ptr::null_mut()
        };

        if n < K_STAGE_ROWS && wqkv_z.p != 0 && beta_alpha.p != 0 && self.s_dim == 128 {
            if !self.lin_mixed(core, &[&wqkv_z, &beta_alpha], &[self.qkvz, self.ba], n)? {
                core.lin(&wqkv_z, core.xn, self.qkvz, n, core.xq, 0, false)?;
                core.lin(&beta_alpha, core.xn, self.ba, n, core.xq, 0, false)?;
            }
            let q8_wo = (self.d_inner % 32 == 0) && is_quant_mat(wo.dtype);
            check_rc(
                unsafe {
                    strata_q4_gdn_decode_fused(
                        self.qkvz as *const f32,
                        self.ba as *const f32,
                        conv.p as *const f32,
                        past as *mut f32,
                        self.qkv as *mut f32,
                        self.alpha as *mut f32,
                        self.beta as *mut f32,
                        dt.p as *const f32,
                        a.p as *const f32,
                        s as *mut f32,
                        o_norm.p as *const f32,
                        self.gated as *mut f32,
                        if q8_wo { self.attn_q8 } else { 0 } as *mut c_void,
                        self.s_dim as i32,
                        self.v_heads as i32,
                        self.k_heads as i32,
                        n as i32,
                        core.rms_eps,
                        core.st,
                        snap_past,
                        snap_state,
                        core.rec_n,
                        core.snap_bits,
                    )
                },
                "strata_q4_gdn_decode_fused",
            )?;
            core.lin(
                &wo,
                self.gated,
                core.ao,
                n,
                if q8_wo { self.attn_q8 } else { 0 },
                0,
                false,
            )?;
            return Ok(());
        }

        let mut mqx_type = K_TYPE_F32;
        if wqkv_z.p != 0 {
            core.lin(&wqkv_z, core.xn, self.qkvz, n, core.xq, 0, false)?;
            if core.lin_fits_mmq(&wqkv_z, n) {
                mqx_type = wqkv_z.dtype;
            }
        } else {
            core.lin_pair(&wqkv, &wz, core.xn, self.proj, self.z, n, core.xq)?;
            if core.lin_fits_mmq(&wz, n) {
                mqx_type = wz.dtype;
            }
        }
        if beta_alpha.p != 0 {
            let reuse = mqx_type != K_TYPE_F32
                && beta_alpha.dtype == mqx_type
                && core.lin_fits_mmq(&beta_alpha, n);
            core.lin(&beta_alpha, core.xn, self.ba, n, core.xq, 0, reuse)?;
        } else {
            core.lin_pair(&beta, &alpha, core.xn, self.beta, self.alpha, n, core.xq)?;
        }
        if !core.recording
            && core.snap_bits == 0
            && n >= 16
            && unsafe { strata_q4_gdn_prompt_enabled() > 0 }
        {
            let (qkv_src, qkv_str, z_src, z_str) = if wqkv_z.p != 0 {
                (
                    self.qkvz as *const f32,
                    (self.conv_dim + self.d_inner) as i32,
                    off_f32(self.qkvz, self.conv_dim) as *const f32,
                    (self.conv_dim + self.d_inner) as i32,
                )
            } else {
                (
                    self.proj as *const f32,
                    self.conv_dim as i32,
                    self.z as *const f32,
                    self.d_inner as i32,
                )
            };
            let (a_src, b_src, ab_str) = if beta_alpha.p != 0 {
                (
                    off_f32(self.ba, self.v_heads) as *const f32,
                    self.ba as *const f32,
                    (2 * self.v_heads) as i32,
                )
            } else {
                (
                    self.alpha as *const f32,
                    self.beta as *const f32,
                    self.v_heads as i32,
                )
            };
            let work_bytes = core.buf_rows * self.conv_dim * std::mem::size_of::<f32>();
            if check_bool(
                unsafe {
                    strata_q4_gdn_prompt_fused(
                        qkv_src,
                        qkv_str,
                        z_src,
                        z_str,
                        a_src,
                        b_src,
                        ab_str,
                        conv.p as *const f32,
                        past as *mut f32,
                        dt.p as *const f32,
                        a.p as *const f32,
                        s as *mut f32,
                        o_norm.p as *const f32,
                        self.gated as *mut f32,
                        self.alpha as *mut f32,
                        self.beta as *mut f32,
                        self.qkv as *mut c_void,
                        work_bytes,
                        self.s_dim as i32,
                        self.v_heads as i32,
                        self.k_heads as i32,
                        n as i32,
                        core.rms_eps,
                        1,
                        core.st,
                    )
                },
                "strata_q4_gdn_prompt_fused",
            )? {
                core.lin(&wo, self.gated, core.ao, n, 0, 0, false)?;
                return Ok(());
            }
        }
        if wqkv_z.p != 0 {
            check_rc(
                unsafe {
                    strata_qwen4_split_2(
                        self.qkvz as *const f32,
                        self.proj as *mut f32,
                        self.z as *mut f32,
                        self.conv_dim as i32,
                        self.d_inner as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_qwen4_split_2(qkvz)",
            )?;
        }
        if beta_alpha.p != 0 {
            check_rc(
                unsafe {
                    strata_qwen4_split_2(
                        self.ba as *const f32,
                        self.beta as *mut f32,
                        self.alpha as *mut f32,
                        self.v_heads as i32,
                        self.v_heads as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_qwen4_split_2(ba)",
            )?;
        }
        check_rc(
            unsafe {
                strata_conv4_silu(
                    self.proj as *const f32,
                    past as *mut f32,
                    conv.p as *const f32,
                    self.qkv as *mut f32,
                    self.conv_dim as i32,
                    n as i32,
                    core.st,
                    snap_past,
                    core.rec_n,
                    core.snap_bits,
                )
            },
            "strata_conv4_silu",
        )?;

        let used_mma = gdn_mma_enabled()
            && !core.recording
            && core.snap_bits == 0
            && n >= 64
            && check_bool(
                unsafe {
                    strata_gdn_mma_step_sigmoid(
                        self.qkv as *mut f32,
                        self.alpha as *mut f32,
                        self.beta as *mut f32,
                        dt.p as *const f32,
                        a.p as *const f32,
                        s as *mut f32,
                        self.z as *const f32,
                        o_norm.p as *const f32,
                        self.gated as *mut f32,
                        self.s_dim as i32,
                        self.v_heads as i32,
                        self.k_heads as i32,
                        n as i32,
                        core.rms_eps,
                        core.st,
                        0,
                    )
                },
                "strata_gdn_mma_step_sigmoid",
            )?;
        if !used_mma {
            check_rc(
                unsafe {
                    strata_gdn_step(
                        self.qkv as *mut f32,
                        self.alpha as *mut f32,
                        self.beta as *mut f32,
                        dt.p as *const f32,
                        a.p as *const f32,
                        s as *mut f32,
                        self.z as *const f32,
                        o_norm.p as *const f32,
                        self.gated as *mut f32,
                        self.s_dim as i32,
                        self.v_heads as i32,
                        self.k_heads as i32,
                        n as i32,
                        core.rms_eps,
                        core.st,
                        snap_state,
                        core.rec_n,
                        core.snap_bits,
                        1,
                    )
                },
                "strata_gdn_step",
            )?;
        }
        core.lin(&wo, self.gated, core.ao, n, 0, 0, false)?;
        Ok(())
    }

    fn turns(&mut self, core: &EngineCore, pos: i64, n: usize) -> Result<(i64, *const i32)> {
        let thw0 = self.turn_of(core, pos);
        let first = thw0[0] as i64;
        let pictures = core
            .images
            .iter()
            .any(|im| im.at < pos + n as i64 && im.at + (im.n as i64) > pos);
        if !pictures {
            return Ok((first, std::ptr::null()));
        }
        if self.axes_pos != pos || self.axes_n != n || self.axes_set != core.images_set {
            for t in 0..n {
                let thw = self.turn_of(core, pos + t as i64);
                self.h_axes[t * 3] = thw[0];
                self.h_axes[t * 3 + 1] = thw[1];
                self.h_axes[t * 3 + 2] = thw[2];
            }
            unsafe {
                stream_synchronize(core.st)?;
                memcpy_h2d_sync_raw(
                    self.axes,
                    self.h_axes.as_ptr().cast(),
                    n * 3 * std::mem::size_of::<i32>(),
                )?;
            }
            self.axes_pos = pos;
            self.axes_n = n;
            self.axes_set = core.images_set;
        }
        Ok((first, self.axes as *const i32))
    }

    #[allow(clippy::too_many_arguments)]
    fn qsa_store(
        &mut self,
        core: &mut EngineCore,
        il: usize,
        slot: usize,
        pos: i64,
        n: usize,
        kv_proj_done: bool,
        idx_k_done: bool,
        wq_mqx_ready: bool,
    ) -> Result<()> {
        let b = &self.blocks[il];
        let wq = b.wq;
        let wk = b.wk;
        let wv = b.wv;
        let k_norm = b.k_norm;
        let idx_k = b.idx_k;
        let idx_k_norm = b.idx_k_norm;
        let has_idx = b.has_idx;
        let qkv = core.opt.kv_format.is_quant();
        let kkind = core.opt.kv_format.kind();

        let (k_codes, k_scales, v_codes, v_scales, keys, vals) = if qkv {
            (
                b.k_codes[slot],
                b.k_scales[slot],
                b.v_codes[slot],
                b.v_scales[slot],
                0u64,
                0u64,
            )
        } else {
            (0u64, 0u64, 0u64, 0u64, b.keys[slot], b.vals[slot])
        };
        let idx_ring = if has_idx { b.idx_ring[slot] } else { 0 };
        let idx_pool = if has_idx { b.idx_pool[slot] } else { 0 };

        let (first, axes) = self.turns(core, pos, n)?;
        let at: *const i64 = if core.recording {
            core.at_dev as *const i64
        } else {
            std::ptr::null()
        };
        let at_rot: *const i64 = if !at.is_null() {
            unsafe { at.add(1) }
        } else {
            std::ptr::null()
        };

        if !kv_proj_done {
            if !self.lin_mixed(core, &[&wk, &wv], &[self.kraw, self.v], n)? {
                let wk_reuse = wq_mqx_ready && wk.dtype == wq.dtype && core.lin_fits_mmq(&wk, n);
                core.lin(&wk, core.xn, self.kraw, n, core.xq, 0, wk_reuse)?;
                let wv_reuse = wv.dtype == wk.dtype
                    && core.lin_fits_mmq(&wk, n)
                    && core.lin_fits_mmq(&wv, n);
                core.lin(&wv, core.xn, self.v, n, core.xq, 0, wv_reuse)?;
            }
        }
        check_rc(
            unsafe {
                strata_head_norm_rope(
                    self.kraw as *const f32,
                    self.head_dim as i32,
                    k_norm.p as *const f32,
                    self.k as *mut f32,
                    self.head_dim as i32,
                    self.n_kv as i32,
                    self.n_rot as i32,
                    self.theta_scale,
                    first,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    std::ptr::null(),
                    axes,
                    self.sections as i32,
                    at_rot,
                )
            },
            "strata_head_norm_rope(k)",
        )?;

        let n_kv_elems = (self.n_kv * self.head_dim) as i32;
        if qkv {
            if !at.is_null() {
                check_rc(
                    unsafe {
                        strata_store_kv_q_at(
                            self.k as *const f32,
                            k_codes as *mut i8,
                            k_scales as *mut u16,
                            n_kv_elems,
                            at,
                            n as i32,
                            0,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q_at(k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_kv_q_at(
                            self.v as *const f32,
                            v_codes as *mut i8,
                            v_scales as *mut u16,
                            n_kv_elems,
                            at,
                            n as i32,
                            0,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q_at(v)",
                )?;
            } else {
                check_rc(
                    unsafe {
                        strata_store_kv_q(
                            self.k as *const f32,
                            k_codes as *mut i8,
                            k_scales as *mut u16,
                            n_kv_elems,
                            pos,
                            n as i32,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q(k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_kv_q(
                            self.v as *const f32,
                            v_codes as *mut i8,
                            v_scales as *mut u16,
                            n_kv_elems,
                            pos,
                            n as i32,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q(v)",
                )?;
            }
        } else if !at.is_null() {
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        self.k as *const f32,
                        keys as *mut u16,
                        n_kv_elems,
                        at,
                        n as i32,
                        0,
                        core.st,
                    )
                },
                "strata_store_f16_at(k)",
            )?;
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        self.v as *const f32,
                        vals as *mut u16,
                        n_kv_elems,
                        at,
                        n as i32,
                        0,
                        core.st,
                    )
                },
                "strata_store_f16_at(v)",
            )?;
        } else {
            check_rc(
                unsafe {
                    strata_store_f16(
                        self.k as *const f32,
                        keys as *mut u16,
                        n_kv_elems,
                        pos,
                        n as i32,
                        core.st,
                    )
                },
                "strata_store_f16(k)",
            )?;
            check_rc(
                unsafe {
                    strata_store_f16(
                        self.v as *const f32,
                        vals as *mut u16,
                        n_kv_elems,
                        pos,
                        n as i32,
                        core.st,
                    )
                },
                "strata_store_f16(v)",
            )?;
        }

        if has_idx {
            if !idx_k_done {
                let ik_reuse = !kv_proj_done
                    && idx_k.dtype == wv.dtype
                    && core.lin_fits_mmq(&wv, n)
                    && core.lin_fits_mmq(&idx_k, n);
                core.lin(&idx_k, core.xn, self.ikr, n, core.xq, 0, ik_reuse)?;
            }
            check_rc(
                unsafe {
                    strata_qwen4_idx_store_raw(
                        self.ikr as *const f32,
                        idx_ring as *mut f32,
                        self.ring as i32,
                        self.idx_dim as i32,
                        pos,
                        n as i32,
                        core.st,
                        at,
                    )
                },
                "strata_qwen4_idx_store_raw",
            )?;
            check_rc(
                unsafe {
                    strata_qwen4_idx_pool(
                        idx_ring as *const f32,
                        self.ring as i32,
                        idx_pool as *mut f32,
                        idx_k_norm.p as *const f32,
                        self.idx_dim as i32,
                        self.n_rot as i32,
                        self.theta_scale,
                        self.kpool as i32,
                        pos,
                        n as i32,
                        core.rms_eps,
                        core.st,
                        at,
                    )
                },
                "strata_qwen4_idx_pool",
            )?;
        }
        Ok(())
    }

    fn run_qsa(&mut self, core: &mut EngineCore, il: usize, slot: usize, pos: i64, n: usize) -> Result<()> {
        let b = &self.blocks[il];
        let wq = b.wq;
        let wk = b.wk;
        let wv = b.wv;
        let q_norm = b.q_norm;
        let wo = b.wo;
        let idx_q = b.idx_q;
        let idx_k = b.idx_k;
        let idx_q_norm = b.idx_q_norm;
        let has_idx = b.has_idx;

        let qkv = core.opt.kv_format.is_quant();
        let kkind = core.opt.kv_format.kind();
        let (keys, vals, kq, vq) = if qkv {
            (
                0u64,
                0u64,
                StrataKvq8 {
                    codes: b.k_codes[slot] as *const i8,
                    scales: b.k_scales[slot] as *const u16,
                    kind: kkind,
                    _pad: 0,
                },
                StrataKvq8 {
                    codes: b.v_codes[slot] as *const i8,
                    scales: b.v_scales[slot] as *const u16,
                    kind: kkind,
                    _pad: 0,
                },
            )
        } else {
            (
                b.keys[slot],
                b.vals[slot],
                StrataKvq8::default(),
                StrataKvq8::default(),
            )
        };
        let idx_pool = if has_idx { b.idx_pool[slot] } else { 0 };

        let (first_rot, axes) = self.turns(core, pos, n)?;
        let at: *const i64 = if core.recording {
            core.at_dev as *const i64
        } else {
            std::ptr::null()
        };
        let at_rot: *const i64 = if !at.is_null() {
            unsafe { at.add(1) }
        } else {
            std::ptr::null()
        };

        let dense_rows = if has_idx {
            ((self.idx_top_k + self.kpool - 1) as i64 - pos).clamp(0, n as i64) as usize
        } else {
            n
        };

        let mut qkv_done = false;
        let mut idx_k_done = false;
        let mut idx_q_done = false;
        if has_idx && dense_rows == 0 {
            if self.lin_mixed(
                core,
                &[&wq, &wk, &wv, &idx_q, &idx_k],
                &[self.qg, self.kraw, self.v, self.iqr, self.ikr],
                n,
            )? {
                qkv_done = true;
                idx_k_done = true;
                idx_q_done = true;
            }
        } else if has_idx {
            if self.lin_mixed(
                core,
                &[&wq, &wk, &wv, &idx_k],
                &[self.qg, self.kraw, self.v, self.ikr],
                n,
            )? {
                qkv_done = true;
                idx_k_done = true;
            }
        }
        if !qkv_done {
            qkv_done = self.lin_mixed(
                core,
                &[&wq, &wk, &wv],
                &[self.qg, self.kraw, self.v],
                n,
            )?;
        }
        if !qkv_done {
            core.lin(&wq, core.xn, self.qg, n, core.xq, 0, false)?;
        }

        check_rc(
            unsafe {
                strata_head_norm_rope(
                    self.qg as *const f32,
                    (2 * self.head_dim) as i32,
                    q_norm.p as *const f32,
                    self.q as *mut f32,
                    self.head_dim as i32,
                    self.n_head as i32,
                    self.n_rot as i32,
                    self.theta_scale,
                    first_rot,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    std::ptr::null(),
                    axes,
                    self.sections as i32,
                    at_rot,
                )
            },
            "strata_head_norm_rope(q)",
        )?;
        let wq_mqx_ready = !qkv_done && core.lin_fits_mmq(&wq, n);
        self.qsa_store(core, il, slot, pos, n, qkv_done, idx_k_done, wq_mqx_ready)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        if dense_rows > 0 {
            if dense_rows >= K_STAGE_ROWS {
                let kw = if qkv {
                    self.q8w as *mut u16
                } else {
                    std::ptr::null_mut()
                };
                let vw = if qkv {
                    unsafe { kw.add(self.work_halves) }
                } else {
                    std::ptr::null_mut()
                };
                check_rc(
                    unsafe {
                        strata_attend_batch(
                            core.blas,
                            self.q as *const f32,
                            keys as *const u16,
                            vals as *const u16,
                            pos,
                            dense_rows as i32,
                            self.attn_score as *mut f32,
                            self.chunk * self.n_head * self.dense_max_kv,
                            self.awork as *mut f32,
                            self.att as *mut f32,
                            self.head_dim as i32,
                            self.n_head as i32,
                            self.n_kv as i32,
                            scale,
                            core.st,
                            0,
                            0,
                            0,
                            &kq,
                            &vq,
                            kw,
                            vw,
                            if qkv { self.work_halves } else { 0 },
                        )
                    },
                    "strata_attend_batch",
                )?;
            } else {
                let room = if !at.is_null() {
                    core.room(dense_rows).min(self.dense_max_kv) as i32
                } else {
                    0
                };
                check_rc(
                    unsafe {
                        strata_attend(
                            self.q as *const f32,
                            keys as *const u16,
                            vals as *const u16,
                            pos,
                            dense_rows as i32,
                            self.attn_score as *mut f32,
                            self.chunk as i32,
                            self.att as *mut f32,
                            self.head_dim as i32,
                            self.n_head as i32,
                            self.n_kv as i32,
                            scale,
                            core.st,
                            0,
                            0,
                            0,
                            at,
                            room,
                            0,
                            &kq,
                            &vq,
                        )
                    },
                    "strata_attend",
                )?;
            }
        }

        let mut v3_gated_done = false;
        let q_wo =
            n < K_STAGE_ROWS && (self.n_head * self.head_dim) % 32 == 0 && is_quant_mat(wo.dtype);
        if dense_rows < n {
            let first = dense_rows;
            let m = n - first;
            let n_top = self.idx_top_k / self.kpool;
            let at_tail: *const i64 = if !at.is_null() {
                unsafe { at.add(2 * first) }
            } else {
                std::ptr::null()
            };
            let at_tail_rot: *const i64 = if !at_tail.is_null() {
                unsafe { at_tail.add(1) }
            } else {
                std::ptr::null()
            };
            let q8_row = unsafe { strata_native_q8_1_bytes(core.n_embd as i32, 1) };
            if !idx_q_done {
                core.lin(
                    &idx_q,
                    off_f32(core.xn, first * core.n_embd),
                    self.iqr,
                    m,
                    core.xq + (first * q8_row) as u64,
                    0,
                    false,
                )?;
            }
            let (idx_first, idx_axes) = self.turns(core, pos + first as i64, m)?;
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        self.iqr as *const f32,
                        self.idx_dim as i32,
                        idx_q_norm.p as *const f32,
                        self.iq as *mut f32,
                        self.idx_dim as i32,
                        self.idx_heads as i32,
                        self.n_rot as i32,
                        self.theta_scale,
                        idx_first,
                        m as i32,
                        core.rms_eps,
                        core.st,
                        std::ptr::null(),
                        idx_axes,
                        self.sections as i32,
                        at_tail_rot,
                    )
                },
                "strata_head_norm_rope(idx_q)",
            )?;

            let mut t = 0usize;
            while t < m {
                let c = self.idx_score_rows.min(m - t);
                let qt = off_f32(self.iq, t * self.idx_heads * self.idx_dim);
                let at_c: *const i64 = if !at_tail.is_null() {
                    unsafe { at_tail.add(2 * t) }
                } else {
                    std::ptr::null()
                };
                let end_pos = if !at_c.is_null() {
                    core.room(n) as i64
                } else {
                    pos + (first + t + c) as i64
                };
                let max_blocks = self
                    .idx_score_stride
                    .min(((end_pos + self.kpool as i64 - 1) / self.kpool as i64) as usize);
                check_rc(
                    unsafe {
                        strata_q4_qsa_score(
                            qt as *const f32,
                            idx_pool as *const f32,
                            self.idx_score as *mut f32,
                            self.idx_score_stride as i32,
                            max_blocks as i32,
                            self.idx_heads as i32,
                            self.idx_dim as i32,
                            self.kpool as i32,
                            pos + (first + t) as i64,
                            c as i32,
                            core.st,
                            at_c,
                        )
                    },
                    "strata_q4_qsa_score",
                )?;
                let sel_t = self.sel + (t * self.sel_stride * std::mem::size_of::<i32>()) as u64;
                let sel_cnt_t = self.sel_count + (t * std::mem::size_of::<i32>()) as u64;
                check_rc(
                    unsafe {
                        strata_q4_qsa_topk(
                            self.idx_score as *const f32,
                            self.idx_score_stride as i32,
                            sel_t as *mut i32,
                            self.sel_stride as i32,
                            sel_cnt_t as *mut i32,
                            n_top as i32,
                            self.kpool as i32,
                            pos + (first + t) as i64,
                            c as i32,
                            core.st,
                            at_c,
                        )
                    },
                    "strata_q4_qsa_topk",
                )?;
                t += c;
            }

            let q_off = first * self.n_head * self.head_dim;
            let q_tail = off_f32(self.q, q_off);
            let att_tail = off_f32(self.att, q_off);
            if matches!(core.opt.kv_format, KvFmt::Fp16 | KvFmt::Q8_0) {
                let fuse_gate = first == 0;
                let qg_sub = if fuse_gate {
                    self.qg as *const f32
                } else {
                    std::ptr::null()
                };
                let q8_sub = if fuse_gate && q_wo {
                    self.attn_q8 as *mut c_void
                } else {
                    std::ptr::null_mut()
                };
                let out_sub = if fuse_gate && q_wo {
                    std::ptr::null_mut()
                } else {
                    att_tail as *mut f32
                };
                let used_v3 = check_bool(
                    unsafe {
                        strata_q4_qsa_attend_v3(
                            q_tail as *const f32,
                            keys as *const u16,
                            vals as *const u16,
                            &kq,
                            &vq,
                            std::ptr::null(),
                            std::ptr::null(),
                            self.sel as *const i32,
                            self.sel_stride as i32,
                            self.sel_count as *const i32,
                            out_sub,
                            self.sparse_tmp as *mut f32,
                            self.sparse_tmp_floats,
                            self.head_dim as i32,
                            self.n_head as i32,
                            self.n_kv as i32,
                            m as i32,
                            scale,
                            0,
                            core.st,
                            qg_sub,
                            q8_sub,
                        )
                    },
                    "strata_q4_qsa_attend_v3",
                )?;
                if used_v3 {
                    v3_gated_done = fuse_gate;
                } else {
                    check_rc(
                        unsafe {
                            strata_q4_qsa_attend(
                                q_tail as *const f32,
                                keys as *const u16,
                                vals as *const u16,
                                &kq,
                                &vq,
                                self.sel as *const i32,
                                self.sel_stride as i32,
                                self.sel_count as *const i32,
                                att_tail as *mut f32,
                                self.sparse_tmp as *mut f32,
                                self.sparse_tmp_floats,
                                self.head_dim as i32,
                                self.n_head as i32,
                                self.n_kv as i32,
                                m as i32,
                                scale,
                                0,
                                core.st,
                            )
                        },
                        "strata_q4_qsa_attend",
                    )?;
                }
            } else {
                check_rc(
                    unsafe {
                        strata_qwen4_attend_sparse(
                            q_tail as *const f32,
                            keys as *const u16,
                            vals as *const u16,
                            self.sel as *const i32,
                            self.sel_stride as i32,
                            n_top as i32,
                            self.kpool as i32,
                            pos + first as i64,
                            m as i32,
                            att_tail as *mut f32,
                            self.head_dim as i32,
                            self.n_head as i32,
                            self.n_kv as i32,
                            scale,
                            core.st,
                            self.sparse_tmp as *mut f32,
                            at_tail,
                            &kq,
                            &vq,
                        )
                    },
                    "strata_qwen4_attend_sparse",
                )?;
            }
        }

        if v3_gated_done {
            core.lin(
                &wo,
                self.att,
                core.ao,
                n,
                if q_wo { self.attn_q8 } else { 0 },
                0,
                false,
            )?;
        } else if q_wo {
            check_rc(
                unsafe {
                    strata_q4_mul_sigmoid_q8_1(
                        self.att as *const f32,
                        self.qg as *const f32,
                        self.attn_q8 as *mut c_void,
                        self.head_dim as i32,
                        self.n_head as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_q4_mul_sigmoid_q8_1",
            )?;
            core.lin(&wo, self.att, core.ao, n, self.attn_q8, 0, false)?;
        } else {
            check_rc(
                unsafe {
                    strata_mul_sigmoid(
                        self.att as *mut f32,
                        off_f32(self.qg, self.head_dim) as *const f32,
                        self.head_dim as i32,
                        (n * self.n_head) as i32,
                        (2 * self.head_dim) as i32,
                        0,
                        core.st,
                    )
                },
                "strata_mul_sigmoid",
            )?;
            core.lin(&wo, self.att, core.ao, n, 0, 0, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_loop_ctrl(
        &self,
        core: &mut EngineCore,
        down: &Dev,
        forget: &Dev,
        gain: &Dev,
        cur: u64,
        msg: u64,
        out: u64,
        n: usize,
    ) -> Result<()> {
        check_rc(
            unsafe {
                strata_loop_cat_rms_norm(
                    cur as *const f32,
                    msg as *const f32,
                    self.loop_cat as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    K_LOOP_NORM_EPS,
                    core.st,
                )
            },
            "strata_loop_cat_rms_norm",
        )?;
        core.lin(down, self.loop_cat, self.loop_r, n, 0, 0, false)?;
        core.lin(forget, self.loop_r, self.loop_f, n, 0, 0, false)?;
        core.lin(gain, self.loop_r, self.loop_g, n, 0, 0, false)?;
        check_rc(
            unsafe {
                strata_loop_gate_apply(
                    cur as *const f32,
                    msg as *const f32,
                    self.loop_f as *const f32,
                    self.loop_g as *const f32,
                    out as *mut f32,
                    n * core.n_embd,
                    core.st,
                )
            },
            "strata_loop_gate_apply",
        )?;
        Ok(())
    }

    fn defer_moe_combine(&self, core: &EngineCore, n: usize) -> bool {
        core.in_card_moe && !core.bell && n < K_STAGE_ROWS
    }

    fn fuse_sh_gate(&self, core: &EngineCore, il: usize, n: usize) -> bool {
        if n >= K_STAGE_ROWS || il >= self.blocks.len() {
            return false;
        }
        let g = core.layers[il].gate_inp;
        let s = self.blocks[il].sh_gate_inp;
        g.p != 0
            && s.p != 0
            && g.dtype == s.dtype
            && (g.dtype == K_TYPE_F32 || g.dtype == K_TYPE_BF16)
            && g.n_in == s.n_in
    }

    fn mtp_project(
        &self,
        core: &mut EngineCore,
        tokens: &[i32],
        pos: i64,
        h_in: u64,
        m: usize,
    ) -> Result<()> {
        if core.ev_hr.is_null() {
            core.ev_hr = event_create_disable_timing()?;
        } else {
            unsafe { event_synchronize(core.ev_hr)? };
        }
        for (t, &tok) in tokens.iter().take(m).enumerate() {
            unsafe {
                core.input(tok, pos + t as i64, core.h_r.add(t * core.n_embd))?;
            }
        }
        if m < K_STAGE_ROWS {
            check_rc(
                unsafe {
                    strata_copy2(
                        core.h_r.cast(),
                        core.cur as *mut c_void,
                        (m * core.n_embd) as i32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        core.st,
                    )
                },
                "strata_copy2(mtp_project)",
            )?;
        } else {
            unsafe {
                core.h2d(
                    core.cur,
                    core.h_r.cast(),
                    m * core.n_embd * std::mem::size_of::<f32>(),
                )?;
            }
        }
        unsafe { event_record(core.ev_hr, core.st)? };
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.cur as *const f32,
                    core.d_enorm.p as *const f32,
                    self.mtp_en as *mut f32,
                    core.n_embd as i32,
                    m as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(mtp_en)",
        )?;
        check_rc(
            unsafe {
                strata_qwen4_grouped_rms_norm(
                    h_in as *const f32,
                    core.d_hnorm.p as *const f32,
                    self.mtp_hn as *mut f32,
                    core.n_embd as i32,
                    self.hc as i32,
                    m as i32,
                    core.rms_eps,
                    core.st,
                )
            },
            "strata_qwen4_grouped_rms_norm(mtp_hn)",
        )?;
        check_rc(
            unsafe {
                strata_qwen4_mtp_concat(
                    self.mtp_en as *const f32,
                    self.mtp_hn as *const f32,
                    self.mtp_cat as *mut f32,
                    core.n_embd as i32,
                    self.hc as i32,
                    m as i32,
                    core.st,
                )
            },
            "strata_qwen4_mtp_concat",
        )?;
        let d_proj = core.d_proj;
        core.lin(&d_proj, self.mtp_cat, self.mtp_r, m * self.hc, 0, 0, false)?;
        Ok(())
    }

    fn ensure_card_moe_1(&self, core: &mut EngineCore) -> Result<bool> {
        crate::core::moe::card_moe(core, 1)
    }

    fn draft_moe_card(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<bool> {
        let (full_cached, card, gu_type, d_type, gu_bytes) = {
            let l = &core.layers[il];
            (l.full_cached, l.card, l.gu_type, l.d_type, l.gu_bytes)
        };
        if !full_cached || card == 0 {
            return Ok(false);
        }
        debug_assert!(
            core.h_slots.len() >= (il + 1) * core.n_expert
                && core.h_slots[il * core.n_expert..(il + 1) * core.n_expert]
                    == core.layers[il].slot[..core.n_expert],
            "draft_moe_card(il={il}): d_slots row was not uploaded after last slot change"
        );
        let gu_ok = unsafe { strata_native_mmvq_ids_supported(gu_type as i32) > 0 };
        let d_ok = unsafe { strata_native_mmvq_ids_supported(d_type as i32) > 0 };
        if !gu_ok || !d_ok || !self.route_card(core, il, n, core.d_ids, core.d_wts)? {
            core.layers[il].card = 0;
            return Ok(false);
        }
        core.layers[il].card = 1;
        let rr = (n * core.n_used) as i32;
        let table = (core.d_slots + (il * core.n_expert * std::mem::size_of::<u64>()) as u64)
            as *const *const c_void;
        let mut fused_done = false;
        if !core.gelu
            && unsafe { strata_poly_moe_fused_enabled() > 0 }
            && unsafe {
                strata_poly_moe_fused_supported(
                    gu_type as i32,
                    d_type as i32,
                    core.n_embd as i32,
                    core.n_ff_exp as i32,
                ) > 0
            }
        {
            let fa = crate::kernels::StrataPolyMoeFusedArgs {
                table,
                ids: core.d_ids as *const i32,
                up_off: gu_bytes,
                down_off: 2 * gu_bytes,
                xq: core.xq as *const c_void,
                hq: core.q8 as *mut c_void,
                out: core.d as *mut f32,
                grp_buf: core.d_grp as *mut c_void,
                gate_scale: std::ptr::null(),
                up_scale: std::ptr::null(),
                clamp_limit: core.clamp_exp[il],
                n_tok: n as i32,
                n_used: core.n_used as i32,
                n_embd: core.n_embd as i32,
                n_ff: core.n_ff_exp as i32,
                _pad: 0,
            };
            fused_done = check_bool(
                unsafe { strata_poly_moe_fused_run(gu_type as i32, d_type as i32, &fa, core.st) },
                "strata_poly_moe_fused_run",
            )?;
        }
        if !fused_done {
            let gate_up = StrataMmvqIds {
                table,
                ids: core.d_ids as *const i32,
                offset: 0,
                x: core.xq as *const c_void,
                x_stride: unsafe { strata_native_q8_1_bytes(core.n_embd as i32, 1) },
                x_every: core.n_used as i32,
                _pad: 0,
                y: core.g as *mut f32,
                y_stride: 2 * core.n_ff_exp,
            };
            check_bool(
                unsafe {
                    strata_native_mmvq_ids(
                        gu_type as i32,
                        &gate_up,
                        rr,
                        core.n_embd as i32,
                        (2 * core.n_ff_exp) as i32,
                        core.st,
                    )
                },
                "strata_native_mmvq_ids(gate_up)",
            )?;
            let fused_swiglu_q8 = core.swiglu_q8 && !core.gelu && (core.n_ff_exp % 32 == 0);
            if core.gelu {
                check_rc(
                    unsafe {
                        crate::kernels::strata_geglu_rows(
                            core.g as *const f32,
                            core.h as *mut f32,
                            core.n_ff_exp as i32,
                            rr,
                            core.st,
                        )
                    },
                    "strata_geglu_rows",
                )?;
            } else if fused_swiglu_q8 {
                check_rc(
                    unsafe {
                        strata_swiglu_clamp_q8_rows(
                            core.g as *const f32,
                            core.q8 as *mut c_void,
                            core.n_ff_exp as i32,
                            rr,
                            core.clamp_exp[il],
                            core.st,
                        )
                    },
                    "strata_swiglu_clamp_q8_rows",
                )?;
            } else {
                check_rc(
                    unsafe {
                        strata_swiglu_clamp_rows(
                            core.g as *const f32,
                            core.h as *mut f32,
                            core.n_ff_exp as i32,
                            rr,
                            core.clamp_exp[il],
                            core.st,
                        )
                    },
                    "strata_swiglu_clamp_rows",
                )?;
            }
            if !fused_swiglu_q8 {
                check_rc(
                    unsafe {
                        strata_native_quantize_q8_1(
                            core.h as *const f32,
                            core.q8 as *mut c_void,
                            (core.n_ff_exp * rr as usize) as i32,
                            1,
                            core.st,
                        )
                    },
                    "strata_native_quantize_q8_1(draft_moe_card)",
                )?;
            }
            let down = StrataMmvqIds {
                table,
                ids: core.d_ids as *const i32,
                offset: 2 * gu_bytes,
                x: core.q8 as *const c_void,
                x_stride: unsafe { strata_native_q8_1_bytes(core.n_ff_exp as i32, 1) },
                x_every: 1,
                _pad: 0,
                y: core.d as *mut f32,
                y_stride: core.n_embd,
            };
            check_bool(
                unsafe {
                    strata_native_mmvq_ids(
                        d_type as i32,
                        &down,
                        rr,
                        core.n_ff_exp as i32,
                        core.n_embd as i32,
                        core.st,
                    )
                },
                "strata_native_mmvq_ids(down)",
            )?;
        }
        Ok(true)
    }

    fn run_draft_head_and_pick(&mut self, core: &mut EngineCore) -> Result<()> {
        let own = off_f32(core.hn, self.hc_dim);
        check_rc(
            unsafe {
                strata_copy2(
                    self.mtp_r as *const c_void,
                    own as *mut c_void,
                    self.hc_dim as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    core.st,
                )
            },
            "strata_copy2(draft_head)",
        )?;
        let d_norm = self.d_hc_head_norm;
        let d_down = self.d_hc_head_down;
        let d_up = self.d_hc_head_up;
        if self.draft_head_q4 != 0 {
            self.hc_mix(
                core,
                self.mtp_r,
                &d_norm,
                &Dev::default(),
                &d_down,
                &d_up,
                &Dev::default(),
                core.xn,
                0,
                1,
                0,
                0,
                0,
                0,
            )?;
            check_rc(
                unsafe {
                    strata_q4_draft_head_gemv(
                        self.draft_head_q4 as *const c_void,
                        core.xn as *const f32,
                        self.draft_head_act as *mut c_void,
                        core.logits_dev as *mut f32,
                        core.n_embd as i32,
                        self.draft_q4_rows as i64,
                        1,
                        1.0,
                        core.st,
                    )
                },
                "strata_q4_draft_head_gemv",
            )?;
            self.finish_logits(core, core.logits_dev, 1)?;
            check_rc(
                unsafe {
                    strata_q4_likeliest_remap(
                        core.logits_dev as *const f32,
                        self.draft_q4_rows as i32,
                        self.draft_vocab_dev as *const i32,
                        core.h_guess,
                        core.st,
                    )
                },
                "strata_q4_likeliest_remap",
            )?;
        } else {
            self.hc_mix(
                core,
                self.mtp_r,
                &d_norm,
                &Dev::default(),
                &d_down,
                &d_up,
                &Dev::default(),
                core.xn,
                0,
                1,
                core.xq,
                0,
                0,
                0,
            )?;
            let mut head = core.output;
            head.n_out = core.draft_rows() as i32;
            core.lin(&head, core.xn, core.logits_dev, 1, core.xq, 0, false)?;
            self.finish_logits(core, core.logits_dev, 1)?;
            check_rc(
                unsafe {
                    strata_likeliest(
                        core.logits_dev as *const f32,
                        head.n_out,
                        core.h_guess,
                        core.st,
                    )
                },
                "strata_likeliest(draft)",
            )?;
        }
        Ok(())
    }
}

impl ArchModel for Qwen4Exp {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()> {
        core.load_shape()?;
        core.swiglu_q8 = true;
        core.guess_vocab_cached = self.guess_vocab();
        self.n_embd = core.n_embd;

        // Stock qwen4exp block_count excludes nextn (unlike qwen35moe where nextn_predict_layers is counted in block_count).
        let bc = core.shape_i("block_count")? as usize;
        if core.n_layer < bc
            && core.tensor(Some(core.n_layer), "hc_attn_norm.weight", None).is_some()
            && core.tensor(Some(core.n_layer), "nextn.eh_proj.weight", None).is_none()
        {
            core.n_layer = bc;
            if core.opt.draft && core.opt.window != 1 {
                let probe = format!("blk.{}.nextn.eh_proj.weight", core.n_layer);
                if core.dg.as_ref().and_then(|d| d.find(&probe)).is_some() {
                    core.block_is_dg = true;
                    core.draft = true;
                } else if core.gg.find(&probe).is_some() {
                    core.block_is_dg = false;
                    core.draft = true;
                } else {
                    core.block_is_dg = false;
                    core.draft = false;
                }
                core.block_layer = core.draft;
            }
        }

        self.hc = core.shape_i("hyper_connection.count")? as usize;
        self.hc_lr = core.shape_i("hyper_connection.low_rank")? as usize;
        self.hc_dim = self.hc * core.n_embd;
        core.streams_count = self.hc;
        if self.hc != K_HC {
            bail!("unsupported model: hyper_connection.count is not 4");
        }
        if self.hc_lr == 0 || self.hc_lr % 32 != 0 {
            bail!("unsupported model: bad hyper_connection.low_rank");
        }

        self.n_head = core.shape_i("attention.head_count")? as usize;
        self.n_kv = core.shape_i("attention.head_count_kv")? as usize;
        self.head_dim = core.shape_i("attention.key_length")? as usize;
        let val_len = core.shape_i("attention.value_length")? as usize;
        if self.n_kv == 0 || self.n_head % self.n_kv != 0 || self.n_head > 256 {
            bail!("unsupported model: bad attention.head_count");
        }
        if self.head_dim == 0
            || self.head_dim > 256
            || self.head_dim % 32 != 0
            || val_len != self.head_dim
        {
            bail!("unsupported model: bad attention key/value length");
        }

        self.n_rot = core
            .meta_in(false, "rope.dimension_count")
            .and_then(meta_as_i64)
            .map(|v| v as usize)
            .unwrap_or(self.head_dim);
        if self.n_rot == 0 || self.n_rot % 2 != 0 || self.n_rot > self.head_dim {
            bail!("unsupported model: bad rope.dimension_count");
        }

        if let Some(MetaValue::Array(items)) = core.meta_in(false, "rope.dimension_sections") {
            if items.len() >= 3 {
                let mut covered = 0i64;
                for it in items.iter().take(4) {
                    covered += meta_as_i64(it).unwrap_or(0);
                }
                if covered <= 0 {
                    bail!("unsupported model: empty rope.dimension_sections");
                }
                self.sections = covered as usize;
            } else {
                self.sections = 1;
            }
        } else {
            self.sections = 1;
        }
        self.theta_scale = core
            .shape_f("rope.freq_base")?
            .powf(-2.0f32 / (self.n_rot as f32));

        // Gated DeltaNet geometry
        self.s_dim = core.shape_i("ssm.state_size")? as usize;
        self.k_heads = core.shape_i("ssm.group_count")? as usize;
        self.v_heads = core.shape_i("ssm.time_step_rank")? as usize;
        self.d_inner = core.shape_i("ssm.inner_size")? as usize;
        self.conv_dim = 2 * self.k_heads * self.s_dim + self.d_inner;
        if core.shape_i("ssm.conv_kernel")? != K_CONV as i32 {
            bail!("unsupported model: ssm.conv_kernel is not 4");
        }
        if self.s_dim == 0 || self.s_dim % 32 != 0 || self.s_dim > 256 {
            bail!("unsupported model: ssm.state_size is not a multiple of 32 up to 256");
        }
        if self.k_heads == 0
            || self.v_heads % self.k_heads != 0
            || self.d_inner != self.v_heads * self.s_dim
        {
            bail!("unsupported model: bad ssm head counts");
        }

        // Recurrent vs full attention layer schedule (+1 slot for optional MTP QSA draft block)
        self.is_recr = vec![0u8; core.n_layer + 1];
        if let Some(MetaValue::Array(items)) = core.meta_in(false, "attention.recurrent_layers") {
            if items.len() < core.n_layer {
                bail!("unsupported model: attention.recurrent_layers too short");
            }
            for il in 0..core.n_layer {
                self.is_recr[il] = u8::from(meta_as_i64(&items[il]).unwrap_or(0) != 0);
            }
        } else {
            let interval = core
                .meta_in(false, "full_attention_interval")
                .and_then(meta_as_i64)
                .unwrap_or(4);
            if interval <= 0 {
                bail!("unsupported model: bad full_attention_interval");
            }
            let interval = interval as usize;
            for il in 0..core.n_layer {
                self.is_recr[il] = u8::from((il + 1) % interval != 0);
            }
        }

        // QSA sparse indexer geometry
        self.idx_heads = core
            .meta_in(false, "attention.indexer.head_count")
            .and_then(meta_as_i64)
            .unwrap_or(0) as usize;
        self.idx_dim = core
            .meta_in(false, "attention.indexer.key_length")
            .and_then(meta_as_i64)
            .unwrap_or(0) as usize;
        self.idx_top_k = core
            .meta_in(false, "attention.indexer.top_k")
            .and_then(meta_as_i64)
            .unwrap_or(0) as usize;

        self.compress_ratios = vec![0usize; core.n_layer + 1];
        self.kpool = 0;
        if let Some(MetaValue::Array(items)) = core.meta_in(false, "attention.compress_ratios") {
            for il in 0..core.n_layer.min(items.len()) {
                let r = meta_as_i64(&items[il]).unwrap_or(0) as usize;
                self.compress_ratios[il] = r;
                if r > 0 {
                    if self.kpool == 0 {
                        self.kpool = r;
                    }
                    if self.kpool != r {
                        bail!(
                            "unsupported model: qwen4exp: varying attention.compress_ratios across layers is not supported"
                        );
                    }
                }
            }
        }
        self.compress_ratios[core.n_layer] = self.kpool;
        if self.kpool > 0 {
            if self.idx_heads == 0
                || self.idx_dim == 0
                || self.idx_dim > 256
                || self.idx_dim % 32 != 0
            {
                bail!("unsupported model: bad QSA indexer geometry");
            }
            if self.n_rot > self.idx_dim {
                bail!("unsupported model: rope.dimension_count exceeds indexer.key_length");
            }
            if self.idx_top_k == 0 || self.idx_top_k % self.kpool != 0 {
                bail!("unsupported model: indexer.top_k is not a multiple of kpool");
            }
        }

        // PLE (Engram) geometry
        self.is_ple = vec![0u8; core.n_layer + 1];
        if let Some(MetaValue::Array(items)) = core.meta_in(false, "ple.layers") {
            if !items.is_empty() {
                for itv in items {
                    let il = meta_as_i64(itv)
                        .ok_or_else(|| anyhow!("unsupported model: ple.layers"))?;
                    if il < 0 || (il as usize) >= core.n_layer {
                        bail!("unsupported model: ple.layers out of range");
                    }
                    let ilu = il as usize;
                    if self.is_recr[ilu] == 0 {
                        bail!("unsupported model: PLE layer must be a recurrent layer");
                    }
                    self.is_ple[ilu] = 1;
                }
                self.ple_ngram = core.shape_i("ple.ngram_size")? as usize;
                self.ple_heads_per_ngram = core.shape_i("ple.heads_per_ngram")? as usize;
                self.ple_n_heads = self.ple_ngram.saturating_sub(1) * self.ple_heads_per_ngram;
                self.ple_head_dim = core.shape_i("embedding_length_per_layer_input")? as usize;
                self.ple_conv_k = core.shape_i("ple.conv_kernel")? as usize;
                self.ple_hist = self.ple_conv_k.saturating_sub(1) * self.ple_ngram;
                self.ple_eos = core.shape_i("ple.eos_token_id")?;
                self.ple_image_tok = core
                    .meta_in(false, "ple.image_token_id")
                    .and_then(meta_as_i64)
                    .map(|v| v as i32)
                    .unwrap_or(self.ple_eos);

                if self.ple_ngram < 2 || self.ple_ngram > 8 {
                    bail!("unsupported model: ple.ngram_size out of range");
                }
                if self.ple_n_heads == 0 || self.ple_head_dim * self.ple_n_heads != core.n_embd {
                    bail!(
                        "unsupported model: ple_head_dim * ple_n_heads must equal embedding_length"
                    );
                }
                if self.ple_conv_k < 2 || self.ple_hist > 24 {
                    bail!("unsupported model: ple.conv_kernel / ngram_size history too large");
                }

                let read_u64_arr = |key: &str, want: usize| -> Result<Vec<u64>> {
                    let mv = core
                        .meta_in(false, key)
                        .ok_or_else(|| anyhow!("unsupported model: {key}"))?;
                    let MetaValue::Array(arr) = mv else {
                        bail!("unsupported model: {key}");
                    };
                    if arr.len() != want {
                        bail!("unsupported model: {key}");
                    }
                    arr.iter()
                        .map(|item| {
                            meta_as_u64(item).ok_or_else(|| anyhow!("unsupported model: {key}"))
                        })
                        .collect()
                };
                self.ple_mult = read_u64_arr("ple.layer_multipliers", self.ple_ngram)?;
                self.ple_head_off = read_u64_arr("ple.head_offsets", self.ple_n_heads)?;
                self.ple_head_vocab = read_u64_arr("ple.head_vocab_sizes", self.ple_n_heads)?;

                let pt = core
                    .tensor(None, "per_layer_token_embd.weight", None)
                    .ok_or_else(|| {
                        anyhow!("unsupported model: per_layer_token_embd.weight missing or bad shape")
                    })?;
                if pt.info.shape.len() != 2 || pt.info.shape[0] as usize != self.ple_head_dim {
                    bail!("unsupported model: per_layer_token_embd.weight missing or bad shape");
                }
                self.ple_table_rows = pt.info.shape[1] as i64;
                for h in 0..self.ple_n_heads {
                    if self.ple_head_vocab[h] == 0
                        || (self.ple_head_off[h] + self.ple_head_vocab[h]) as i64
                            > self.ple_table_rows
                    {
                        bail!(
                            "unsupported model: PLE head range exceeds per_layer_token_embd rows"
                        );
                    }
                }
                let blck = unsafe { strata_ggml_blck_size(pt.info.dtype_id as i32) };
                let has_to_float =
                    unsafe { strata_ggml_has_to_float(pt.info.dtype_id as i32) != 0 };
                if blck <= 0
                    || (self.ple_head_dim as i64) % blck != 0
                    || (pt.info.dtype_id != K_TYPE_F32 && !has_to_float)
                {
                    bail!("unsupported model: per_layer_token_embd.weight type unsupported");
                }
                self.ple_table_type = pt.info.dtype_id;
                let payload = core.tensor_payload(&pt)?;
                self.ple_table_row = payload / (self.ple_table_rows as usize);
                let data = core.tensor_data(&pt)?;
                self.ple_table = data.as_ptr();

                if let Some(ps) = core.tensor(None, "per_layer_token_embd.scale", None) {
                    if ps.info.dtype_id != K_TYPE_F32 || ps.elements() != 1 {
                        bail!("unsupported model: per_layer_token_embd.scale must be F32[1]");
                    }
                    let sdata = core.tensor_data(&ps)?;
                    self.ple_table_scale = f32::from_le_bytes(sdata[..4].try_into().unwrap());
                }
            }
        }

        // SwiGLU clamps (unbounded on Qwen4Exp)
        core.clamp_exp = vec![f32::INFINITY; core.n_layer + 1];
        core.clamp_shexp = core.clamp_exp.clone();

        if self.looped {
            self.core_start = core.shape_i("loop.start")? as usize;
            self.core_end = core.shape_i("loop.end")? as usize;
            self.n_passes_file = core.shape_i("loop.count")? as usize;
            self.gate_rank = core.shape_i("loop.gate_rank")? as usize;
            if self.n_passes_file < 1
                || self.gate_rank == 0
                || self.core_start >= self.core_end
                || self.core_end > core.n_layer
            {
                bail!("unsupported model: invalid loop.{{start,end,count,gate_rank}}");
            }
            for il in self.core_start..core.n_layer {
                if self.is_ple[il] != 0 {
                    bail!("unsupported model: qwen4exp_loop: PLE layer must sit before the loop core");
                }
            }
            self.n_passes_run = self.n_passes_file;
            let mut req = core.opt.loop_count;
            if req <= 0 {
                if let Ok(env) = std::env::var("STRATA_LOOP_COUNT") {
                    req = atoi_prefix(&env);
                } else if let Ok(env2) = std::env::var("LLAMA_LOOP_COUNT") {
                    req = atoi_prefix(&env2);
                }
            }
            if req > 0 {
                let requ = req as usize;
                if requ <= self.n_passes_file {
                    self.n_passes_run = requ;
                    if self.n_passes_run != self.n_passes_file {
                        eprintln!(
                            "strata-poly: qwen4exp_loop: loop count override {} (file has {})",
                            self.n_passes_run, self.n_passes_file
                        );
                    }
                } else {
                    eprintln!(
                        "strata-poly: qwen4exp_loop: ignoring loop_count={} > file loop.count={}",
                        req, self.n_passes_file
                    );
                }
            }
        }
        Ok(())
    }

    fn begin_pass(&mut self) {
        self.blocks.clear();
        self.n_gdn_slots = 0;
        self.n_qsa_slots = 0;
        self.n_ple_layers = 0;
        self.active_pass = 0;
    }

    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()> {
        if self.blocks.len() < core.layers.len() {
            self.blocks.resize_with(core.layers.len(), Block::default);
        }

        let upload = |core: &mut EngineCore, n: &str, a: usize, b: usize, w: Want| -> Result<Dev> {
            let t = core.tensor(Some(il), n, None);
            core.upload(t, &format!("blk.{il}.{n}"), a as i64, b as i64, w, None)
        };
        let has = |core: &EngineCore, n: &str| -> bool {
            core.tensor(Some(il), n, None).is_some()
        };

        let in_core = self.looped && il >= self.core_start && il < self.core_end;
        let n_slots = if in_core && self.n_passes_run > 1 {
            self.n_passes_run
        } else {
            1
        };

        let n_embd = core.n_embd;
        let hc = self.hc;
        let hc_lr = self.hc_lr;
        let hc_dim = self.hc_dim;

        // Low-rank 4-stream HC modules (replaces attn_norm / ffn_norm)
        let hc_attn_norm = upload(core, "hc_attn_norm.weight", hc_dim, 1, Want::F32)?;
        let hc_attn_up = upload(core, "hc_attn_up.weight", hc_lr, hc_dim, Want::AnyMat)?;
        let (hc_attn_down_inject, hc_attn_down, hc_attn_inject) =
            if has(core, "hc_attn_down_inject.weight") {
                (
                    upload(core, "hc_attn_down_inject.weight", hc_dim, hc_lr + hc, Want::AnyMat)?,
                    Dev::default(),
                    Dev::default(),
                )
            } else {
                (
                    Dev::default(),
                    upload(core, "hc_attn_down.weight", hc_dim, hc_lr, Want::AnyMat)?,
                    upload(core, "hc_attn_inject.weight", hc_dim, hc, Want::AnyMat)?,
                )
            };

        let hc_ffn_norm = upload(core, "hc_ffn_norm.weight", hc_dim, 1, Want::F32)?;
        let hc_ffn_up = upload(core, "hc_ffn_up.weight", hc_lr, hc_dim, Want::AnyMat)?;
        let (hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject) =
            if has(core, "hc_ffn_down_inject.weight") {
                (
                    upload(core, "hc_ffn_down_inject.weight", hc_dim, hc_lr + hc, Want::AnyMat)?,
                    Dev::default(),
                    Dev::default(),
                )
            } else {
                (
                    Dev::default(),
                    upload(core, "hc_ffn_down.weight", hc_dim, hc_lr, Want::AnyMat)?,
                    upload(core, "hc_ffn_inject.weight", hc_dim, hc, Want::AnyMat)?,
                )
            };

        let is_ple = self.is_ple[il] != 0;
        let (ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d) =
            if is_ple {
                let pk = upload(core, "ple_key.weight", n_embd, hc_dim, Want::AnyMat)?;
                let pv = upload(core, "ple_value.weight", n_embd, n_embd, Want::AnyMat)?;
                let pnk = upload(core, "ple_norm_key.weight", hc_dim, 1, Want::F32)?;
                let pnq = upload(core, "ple_norm_query.weight", hc_dim, 1, Want::F32)?;
                let pnc = upload(core, "ple_norm_conv.weight", hc_dim, 1, Want::F32)?;
                let pc = upload(core, "ple_conv1d.weight", self.ple_conv_k, hc_dim, Want::F32)?;
                if core.runs(il) {
                    self.n_ple_layers += 1;
                }
                (pk, pv, pnk, pnq, pnc, pc)
            } else {
                Default::default()
            };

        let gdn = self.is_recr[il] != 0;
        // Both GDN and QSA layers read positions via at_dev when recording, so all layers support CUDA graphs.
        core.layers[il].fixed = true;

        if gdn {
            let (wqkv_z, wqkv, wz) = if has(core, "attn_qkv_gate.weight") {
                (
                    upload(
                        core,
                        "attn_qkv_gate.weight",
                        n_embd,
                        self.conv_dim + self.d_inner,
                        Want::AnyMat,
                    )?,
                    Dev::default(),
                    Dev::default(),
                )
            } else {
                (
                    Dev::default(),
                    upload(core, "attn_qkv.weight", n_embd, self.conv_dim, Want::AnyMat)?,
                    upload(core, "attn_gate.weight", n_embd, self.d_inner, Want::AnyMat)?,
                )
            };
            let conv = upload(core, "ssm_conv1d.weight", K_CONV, self.conv_dim, Want::F32)?;
            let dt = upload(core, "ssm_dt.bias", self.v_heads, 1, Want::F32)?;
            let a = upload(core, "ssm_a", self.v_heads, 1, Want::F32)?;
            let (beta_alpha, beta, alpha) = if has(core, "ssm_beta_alpha.weight") {
                (
                    upload(core, "ssm_beta_alpha.weight", n_embd, 2 * self.v_heads, Want::AnyMat)?,
                    Dev::default(),
                    Dev::default(),
                )
            } else {
                (
                    Dev::default(),
                    upload(core, "ssm_beta.weight", n_embd, self.v_heads, Want::AnyMat)?,
                    upload(core, "ssm_alpha.weight", n_embd, self.v_heads, Want::AnyMat)?,
                )
            };
            let o_norm = upload(core, "ssm_norm.weight", self.s_dim, 1, Want::F32)?;
            let wo = upload(core, "ssm_out.weight", self.d_inner, n_embd, Want::AnyMat)?;
            if core.runs(il) {
                self.n_gdn_slots += n_slots;
            }
            let b = &mut self.blocks[il];
            b.wqkv_z = wqkv_z;
            b.wqkv = wqkv;
            b.wz = wz;
            b.conv = conv;
            b.dt = dt;
            b.a = a;
            b.beta_alpha = beta_alpha;
            b.beta = beta;
            b.alpha = alpha;
            b.o_norm = o_norm;
            b.wo = wo;
        } else {
            let wq = upload(
                core,
                "attn_q.weight",
                n_embd,
                2 * self.n_head * self.head_dim,
                Want::AnyMat,
            )?;
            let wk = upload(core, "attn_k.weight", n_embd, self.n_kv * self.head_dim, Want::AnyMat)?;
            let wv = upload(core, "attn_v.weight", n_embd, self.n_kv * self.head_dim, Want::AnyMat)?;
            let q_norm = upload(core, "attn_q_norm.weight", self.head_dim, 1, Want::F32)?;
            let k_norm = upload(core, "attn_k_norm.weight", self.head_dim, 1, Want::F32)?;
            let wo = upload(
                core,
                "attn_output.weight",
                self.n_head * self.head_dim,
                n_embd,
                Want::AnyMat,
            )?;
            let has_idx = self.compress_ratios[il] > 0 && has(core, "indexer.q_proj.weight");
            let (idx_q, idx_k, idx_q_norm, idx_k_norm) = if has_idx {
                (
                    upload(
                        core,
                        "indexer.q_proj.weight",
                        n_embd,
                        self.idx_heads * self.idx_dim,
                        Want::AnyMat,
                    )?,
                    upload(core, "indexer.k_proj.weight", n_embd, self.idx_dim, Want::AnyMat)?,
                    upload(core, "indexer.q_norm.weight", self.idx_dim, 1, Want::F32)?,
                    upload(core, "indexer.k_norm.weight", self.idx_dim, 1, Want::F32)?,
                )
            } else {
                Default::default()
            };
            if core.runs(il) {
                self.n_qsa_slots += n_slots;
            }
            let b = &mut self.blocks[il];
            b.wq = wq;
            b.wk = wk;
            b.wv = wv;
            b.q_norm = q_norm;
            b.k_norm = k_norm;
            b.wo = wo;
            b.has_idx = has_idx;
            b.idx_q = idx_q;
            b.idx_k = idx_k;
            b.idx_q_norm = idx_q_norm;
            b.idx_k_norm = idx_k_norm;
        }

        if in_core && self.n_passes_run > 1 {
            let lmq = upload(core, "loop_msg_query.weight", n_embd, 2, Want::F32)?;
            let lad = upload(
                core,
                "loop_attn_ctrl_down.weight",
                2 * n_embd,
                self.gate_rank,
                Want::F32,
            )?;
            let lag = upload(
                core,
                "loop_attn_ctrl_gain.weight",
                self.gate_rank,
                n_embd,
                Want::F32,
            )?;
            let laf = upload(
                core,
                "loop_attn_ctrl_forget.weight",
                self.gate_rank,
                n_embd,
                Want::F32,
            )?;
            let lfd = upload(
                core,
                "loop_ffn_ctrl_down.weight",
                2 * n_embd,
                self.gate_rank,
                Want::F32,
            )?;
            let lfg = upload(
                core,
                "loop_ffn_ctrl_gain.weight",
                self.gate_rank,
                n_embd,
                Want::F32,
            )?;
            let lff = upload(
                core,
                "loop_ffn_ctrl_forget.weight",
                self.gate_rank,
                n_embd,
                Want::F32,
            )?;
            let b = &mut self.blocks[il];
            b.has_loop_ctrl = true;
            b.loop_msg_query = lmq;
            b.loop_attn_down = lad;
            b.loop_attn_gain = lag;
            b.loop_attn_forget = laf;
            b.loop_ffn_down = lfd;
            b.loop_ffn_gain = lfg;
            b.loop_ffn_forget = lff;
        }

        core.load_moe(il, true)?;
        let sh_gate_inp = upload(core, "ffn_gate_inp_shexp.weight", n_embd, 1, Want::F32)?;

        let b = &mut self.blocks[il];
        b.gdn = gdn;
        b.is_ple = is_ple;
        b.n_slots = n_slots;
        b.hc_attn_norm = hc_attn_norm;
        b.hc_attn_up = hc_attn_up;
        b.hc_attn_down_inject = hc_attn_down_inject;
        b.hc_attn_down = hc_attn_down;
        b.hc_attn_inject = hc_attn_inject;
        b.hc_ffn_norm = hc_ffn_norm;
        b.hc_ffn_up = hc_ffn_up;
        b.hc_ffn_down_inject = hc_ffn_down_inject;
        b.hc_ffn_down = hc_ffn_down;
        b.hc_ffn_inject = hc_ffn_inject;
        b.ple_key = ple_key;
        b.ple_value = ple_value;
        b.ple_norm_key = ple_norm_key;
        b.ple_norm_query = ple_norm_query;
        b.ple_norm_conv = ple_norm_conv;
        b.ple_conv1d = ple_conv1d;
        b.sh_gate_inp = sh_gate_inp;

        Ok(())
    }

    fn has_output_norm(&self) -> bool {
        false
    }

    fn load_head(&mut self, core: &mut EngineCore) -> Result<()> {
        let norm_t = core.tensor(None, "output_hc_norm.weight", None);
        self.hc_head_norm = core.upload(
            norm_t,
            "output_hc_norm.weight",
            self.hc_dim as i64,
            1,
            Want::F32,
            None,
        )?;
        let down_t = core.tensor(None, "output_hc_down.weight", None);
        self.hc_head_down = core.upload(
            down_t,
            "output_hc_down.weight",
            self.hc_dim as i64,
            self.hc_lr as i64,
            Want::AnyMat,
            None,
        )?;
        let up_t = core.tensor(None, "output_hc_up.weight", None);
        self.hc_head_up = core.upload(
            up_t,
            "output_hc_up.weight",
            self.hc_lr as i64,
            self.hc_dim as i64,
            Want::AnyMat,
            None,
        )?;
        Ok(())
    }

    fn check_draft_block(&self, core: &EngineCore) -> Result<()> {
        if self.blocks.get(core.n_layer).map_or(false, |b| b.gdn) {
            bail!("qwen4exp: MTP draft block must be a QSA full-attention layer");
        }
        Ok(())
    }

    fn load_drafter(&mut self, core: &mut EngineCore) -> Result<()> {
        self.check_draft_block(core)?;
        let nl = core.n_layer;
        let part = |core: &mut EngineCore, n: &str, a: usize, b: usize, w: Want| -> Result<Dev> {
            let t = core.tensor(Some(nl), n, None);
            core.upload(t, &format!("blk.{nl}.{n}"), a as i64, b as i64, w, None)
        };
        core.d_proj = part(
            core,
            "nextn.eh_proj.weight",
            2 * core.n_embd,
            core.n_embd,
            Want::AnyMat,
        )?;
        core.d_enorm = part(core, "nextn.enorm.weight", core.n_embd, 1, Want::F32)?;
        core.d_hnorm = part(core, "nextn.hnorm.weight", self.hc_dim, 1, Want::F32)?;
        self.d_hc_head_norm = part(core, "nextn.hc_head_norm.weight", self.hc_dim, 1, Want::F32)?;
        self.d_hc_head_down = part(
            core,
            "nextn.hc_head_down.weight",
            self.hc_dim,
            self.hc_lr,
            Want::AnyMat,
        )?;
        self.d_hc_head_up = part(
            core,
            "nextn.hc_head_up.weight",
            self.hc_lr,
            self.hc_dim,
            Want::AnyMat,
        )?;
        Ok(())
    }

    fn draft_hidden_floats(&self, _core: &EngineCore) -> usize {
        self.hc_dim
    }

    fn draft_step(&mut self, core: &mut EngineCore, token: i32, i: usize) -> Result<()> {
        let _ = self.draft_step_pick(core, token, i)?;
        Ok(())
    }

    fn draft_step_pick(&mut self, core: &mut EngineCore, token: i32, i: usize) -> Result<bool> {
        let n_layer = core.n_layer;
        let own = off_f32(core.hn, self.hc_dim);
        let row = core.pos + i as i64;

        let card_ok = self.ensure_card_moe_1(core)?;
        let l_full = core.layers[n_layer].full_cached;
        let l_card = core.layers[n_layer].card;
        let gu_type = core.layers[n_layer].gu_type;
        let d_type = core.layers[n_layer].d_type;
        let use_card = card_ok
            && l_full
            && l_card != 0
            && unsafe {
                strata_native_mmvq_ids_supported(gu_type as i32) > 0
                    && strata_native_mmvq_ids_supported(d_type as i32) > 0
            };
        let replay = core.opt.graphs && !core.opt.dump && use_card && l_card == 1;

        if replay {
            if core.ev_hr.is_null() {
                core.ev_hr = event_create_disable_timing()?;
            } else {
                unsafe { event_synchronize(core.ev_hr)? };
            }
            unsafe {
                core.input(token, row, core.h_r)?;
            }
            check_rc(
                unsafe {
                    strata_copy2(
                        core.h_r.cast(),
                        core.cur as *mut c_void,
                        core.n_embd as i32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        core.st,
                    )
                },
                "strata_copy2(draft_replay_embed)",
            )?;
            unsafe {
                event_record(core.ev_hr, core.st)?;
                *core.h_at = row;
                *core.h_at.add(1) = self.turn(core, row);
            }
            check_rc(
                unsafe {
                    strata_copy2(
                        core.h_at.cast(),
                        core.at_dev as *mut c_void,
                        2 * (std::mem::size_of::<i64>() / 4) as i32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        core.st,
                    )
                },
                "strata_copy2(draft_replay_at)",
            )?;

            let saved_pos = core.pos;
            core.pos = row;
            let hk = self.head_key(core, n_layer, 1);
            let gkey = (core.bound as i32) * 256 + if i == 0 { 0 } else { 128 } + hk as i32;
            let res: Result<()> = (|| {
                if !self
                    .draft_graphs
                    .get(&gkey)
                    .is_some_and(|g| core.graph_valid(g))
                {
                    let h_in = if i == 0 { core.hn } else { own };
                    let g = core.record_site(0, |core| {
                        check_rc(
                            unsafe {
                                strata_rms_norm(
                                    core.cur as *const f32,
                                    core.d_enorm.p as *const f32,
                                    self.mtp_en as *mut f32,
                                    core.n_embd as i32,
                                    1,
                                    core.rms_eps,
                                    core.st,
                                    0,
                                )
                            },
                            "strata_rms_norm(mtp_en)",
                        )?;
                        check_rc(
                            unsafe {
                                strata_qwen4_grouped_rms_norm(
                                    h_in as *const f32,
                                    core.d_hnorm.p as *const f32,
                                    self.mtp_hn as *mut f32,
                                    core.n_embd as i32,
                                    self.hc as i32,
                                    1,
                                    core.rms_eps,
                                    core.st,
                                )
                            },
                            "strata_qwen4_grouped_rms_norm(mtp_hn)",
                        )?;
                        check_rc(
                            unsafe {
                                strata_qwen4_mtp_concat(
                                    self.mtp_en as *const f32,
                                    self.mtp_hn as *const f32,
                                    self.mtp_cat as *mut f32,
                                    core.n_embd as i32,
                                    self.hc as i32,
                                    1,
                                    core.st,
                                )
                            },
                            "strata_qwen4_mtp_concat",
                        )?;
                        let d_proj = core.d_proj;
                        core.lin(
                            &d_proj,
                            self.mtp_cat,
                            self.mtp_r,
                            self.hc,
                            0,
                            0,
                            false,
                        )?;

                        let (
                            attn_norm,
                            attn_down_inj,
                            attn_down,
                            attn_up,
                            attn_inj,
                            ffn_norm,
                            ffn_down_inj,
                            ffn_down,
                            ffn_up,
                            ffn_inj,
                        ) = {
                            let b = &self.blocks[n_layer];
                            (
                                b.hc_attn_norm,
                                b.hc_attn_down_inject,
                                b.hc_attn_down,
                                b.hc_attn_up,
                                b.hc_attn_inject,
                                b.hc_ffn_norm,
                                b.hc_ffn_down_inject,
                                b.hc_ffn_down,
                                b.hc_ffn_up,
                                b.hc_ffn_inject,
                            )
                        };
                        self.hc_mix(
                            core,
                            self.mtp_r,
                            &attn_norm,
                            &attn_down_inj,
                            &attn_down,
                            &attn_up,
                            &attn_inj,
                            core.xn,
                            self.inj_attn,
                            1,
                            core.xq,
                            0,
                            0,
                            0,
                        )?;
                        self.run_qsa(core, n_layer, 0, row, 1)?;

                        self.hc_mix(
                            core,
                            self.mtp_r,
                            &ffn_norm,
                            &ffn_down_inj,
                            &ffn_down,
                            &ffn_up,
                            &ffn_inj,
                            core.xn,
                            self.inj_ffn,
                            1,
                            core.xq,
                            self.mtp_r,
                            core.ao,
                            self.inj_attn,
                        )?;
                        self.router_scores(core, n_layer, 1)?;
                        core.in_card_moe = true;
                        let moe_res: Result<()> = (|| {
                            self.moe_shared(core, n_layer, 1)?;
                            let ok = self.draft_moe_card(core, n_layer, 1)?;
                            if !ok {
                                bail!("draft_step_pick: draft_moe_card unexpectedly declined during graph capture");
                            }
                            check_rc(
                                unsafe {
                                    strata_q4_moe_combine_gr_write(
                                        self.mtp_r as *mut f32,
                                        core.fo as *const f32,
                                        self.sg as *const f32,
                                        core.d as *const f32,
                                        core.d_wts as *const f32,
                                        std::ptr::null(),
                                        core.d_ids as *const i32,
                                        self.inj_ffn as *const f32,
                                        std::ptr::null_mut(),
                                        0,
                                        core.n_embd as i32,
                                        core.n_used as i32,
                                        self.hc as i32,
                                        1,
                                        core.st,
                                    )
                                },
                                "strata_q4_moe_combine_gr_write",
                            )?;
                            Ok(())
                        })();
                        core.in_card_moe = false;
                        moe_res?;

                        self.run_draft_head_and_pick(core)
                    })?;
                    self.draft_graphs.insert(gkey, g);
                }
                Ok(())
            })();
            core.pos = saved_pos;
            res?;

            core.launch_graph(&self.draft_graphs[&gkey])?;
            core.stats.gpu_experts += core.n_used as i64;
            return Ok(true);
        }

        let h_in = if i == 0 { core.hn } else { own };
        self.mtp_project(core, &[token], row, h_in, 1)?;

        let (
            attn_norm,
            attn_down_inj,
            attn_down,
            attn_up,
            attn_inj,
            ffn_norm,
            ffn_down_inj,
            ffn_down,
            ffn_up,
            ffn_inj,
        ) = {
            let b = &self.blocks[n_layer];
            (
                b.hc_attn_norm,
                b.hc_attn_down_inject,
                b.hc_attn_down,
                b.hc_attn_up,
                b.hc_attn_inject,
                b.hc_ffn_norm,
                b.hc_ffn_down_inject,
                b.hc_ffn_down,
                b.hc_ffn_up,
                b.hc_ffn_inject,
            )
        };
        self.hc_mix(
            core,
            self.mtp_r,
            &attn_norm,
            &attn_down_inj,
            &attn_down,
            &attn_up,
            &attn_inj,
            core.xn,
            self.inj_attn,
            1,
            core.xq,
            0,
            0,
            0,
        )?;
        self.run_qsa(core, n_layer, 0, row, 1)?;

        self.hc_mix(
            core,
            self.mtp_r,
            &ffn_norm,
            &ffn_down_inj,
            &ffn_down,
            &ffn_up,
            &ffn_inj,
            core.xn,
            self.inj_ffn,
            1,
            core.xq,
            self.mtp_r,
            core.ao,
            self.inj_attn,
        )?;
        self.router_scores(core, n_layer, 1)?;
        check_rc(
            unsafe {
                strata_copy2(
                    core.rl as *const c_void,
                    core.h_rl.cast(),
                    core.n_expert as i32,
                    core.xn as *const c_void,
                    core.h_x.cast(),
                    core.n_embd as i32,
                    core.st,
                )
            },
            "strata_copy2(draft_moe_router)",
        )?;
        unsafe { event_record(core.ev, core.st)? };
        core.in_card_moe = use_card;
        self.moe_shared(core, n_layer, 1)?;
        core.tok = std::ptr::null();
        if use_card && self.draft_moe_card(core, n_layer, 1)? {
            core.stats.gpu_experts += core.n_used as i64;
            check_rc(
                unsafe {
                    strata_q4_moe_combine_gr_write(
                        self.mtp_r as *mut f32,
                        core.fo as *const f32,
                        self.sg as *const f32,
                        core.d as *const f32,
                        core.d_wts as *const f32,
                        std::ptr::null(),
                        core.d_ids as *const i32,
                        self.inj_ffn as *const f32,
                        std::ptr::null_mut(),
                        0,
                        core.n_embd as i32,
                        core.n_used as i32,
                        self.hc as i32,
                        1,
                        core.st,
                    )
                },
                "strata_q4_moe_combine_gr_write",
            )?;
            core.in_card_moe = false;
        } else {
            core.in_card_moe = false;
            if core.moe_with(self, n_layer, 1, None)? {
                core.moe_add(1)?;
            }
            check_rc(
                unsafe {
                    strata_q4_gr_write(
                        self.mtp_r as *mut f32,
                        core.fo as *const f32,
                        self.inj_ffn as *const f32,
                        core.n_embd as i32,
                        self.hc as i32,
                        1,
                        core.st,
                    )
                },
                "strata_q4_gr_write(draft)",
            )?;
        }

        self.run_draft_head_and_pick(core)?;
        Ok(true)
    }

    fn draft_rows(
        &mut self,
        core: &mut EngineCore,
        tokens: &[i32],
        first: usize,
        n: usize,
    ) -> Result<()> {
        if core.block_layer && first < n {
            let max_m = (core.buf_rows / self.hc).max(1);
            let mut off = first;
            while off < n {
                let m = max_m.min(n - off);
                let h_in = off_f32(core.hn, off * self.hc_dim);
                self.mtp_project(core, &tokens[off..off + m], core.pos + off as i64, h_in, m)?;
                let (w_norm, w_down_inj, w_down, w_up, w_inj) = {
                    let b = &self.blocks[core.n_layer];
                    (
                        b.hc_attn_norm,
                        b.hc_attn_down_inject,
                        b.hc_attn_down,
                        b.hc_attn_up,
                        b.hc_attn_inject,
                    )
                };
                self.hc_mix(
                    core,
                    self.mtp_r,
                    &w_norm,
                    &w_down_inj,
                    &w_down,
                    &w_up,
                    &w_inj,
                    core.xn,
                    self.inj_attn,
                    m,
                    0,
                    0,
                    0,
                    0,
                )?;
                if m < K_STAGE_ROWS {
                    check_rc(
                        unsafe {
                            strata_native_quantize_q8_1(
                                core.xn as *const f32,
                                core.xq as *mut c_void,
                                (core.n_embd * m) as i32,
                                1,
                                core.st,
                            )
                        },
                        "strata_native_quantize_q8_1(draft_rows)",
                    )?;
                }
                self.qsa_store(core, core.n_layer, 0, core.pos + off as i64, m, false, false, false)?;
                off += max_m;
            }
        }
        check_rc(
            unsafe {
                strata_copy2(
                    off_f32(core.hn, n * self.hc_dim) as *const c_void,
                    core.hn as *mut c_void,
                    self.hc_dim as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    core.st,
                )
            },
            "strata_copy2(draft_rows)",
        )?;
        core.ahead_pos = -1;
        Ok(())
    }

    fn sees(&self) -> bool {
        true
    }

    fn turn(&self, core: &EngineCore, row: i64) -> i64 {
        self.turn_of(core, row)[0] as i64
    }

    fn snaps_spread(&self) -> bool {
        true
    }

    fn guess_vocab(&self) -> usize {
        131_072
    }

    fn recurrent_floats(&self) -> usize {
        let gdn_n = self.n_gdn_slots
            * (3 * self.conv_dim + self.v_heads * self.s_dim * self.s_dim);
        let ple_n = self.n_ple_layers * self.ple_hist * self.hc_dim;
        gdn_n + ple_n
    }

    fn extra_bytes(&self, core: &EngineCore) -> usize {
        let mut idx_b = 0usize;
        if self.kpool > 0 {
            let mut n_idx_slots = 0usize;
            for il in 0..self.blocks.len() {
                if core.runs(il) && self.blocks[il].has_idx {
                    n_idx_slots += self.blocks[il].n_slots;
                }
            }
            idx_b = n_idx_slots
                * (self.kpool - 1)
                * self.idx_dim
                * std::mem::size_of::<f32>();
        }
        let ple_b = if self.ple_n_heads > 0 {
            (self.ple_ngram - 1) * std::mem::size_of::<i32>()
        } else {
            0
        };
        idx_b + ple_b
    }

    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()> {
        let past_n = 3 * self.conv_dim;
        let s_n = self.v_heads * self.s_dim * self.s_dim;
        let ple_n = self.ple_hist * self.hc_dim;
        let kv_row = self.n_kv * self.head_dim * std::mem::size_of::<u16>();

        self.ring = if self.kpool > 0 {
            core.rows + self.kpool
        } else {
            0
        };
        let mut n_idx_slots = 0usize;
        for il in 0..self.blocks.len() {
            if core.runs(il) && self.blocks[il].has_idx {
                n_idx_slots += self.blocks[il].n_slots;
            }
        }
        let ring_n = self.ring * self.idx_dim;
        let mut ring_ptr = if n_idx_slots > 0 && ring_n > 0 {
            core.seq_alloc(
                n_idx_slots * ring_n * std::mem::size_of::<f32>(),
                "QSA indexer ring",
            )?
        } else {
            0
        };

        let mut st = core.state;
        let qkv = core.opt.kv_format.is_quant();
        let kv_elems = self.n_kv * self.head_dim;
        let codes_row = core.opt.kv_format.codes_bytes(kv_elems);
        let scales_row = (kv_elems / 32) * std::mem::size_of::<u16>();

        for il in 0..self.blocks.len() {
            if !core.runs(il) {
                continue;
            }
            let b = &mut self.blocks[il];
            if b.is_ple {
                b.ple_past = st;
                st += (ple_n * std::mem::size_of::<f32>()) as u64;
            }
            if b.gdn {
                b.past = vec![0u64; b.n_slots];
                b.s = vec![0u64; b.n_slots];
                for p in 0..b.n_slots {
                    b.past[p] = st;
                    st += (past_n * std::mem::size_of::<f32>()) as u64;
                    b.s[p] = st;
                    st += (s_n * std::mem::size_of::<f32>()) as u64;
                }
            } else {
                if qkv {
                    b.k_codes = vec![0u64; b.n_slots];
                    b.k_scales = vec![0u64; b.n_slots];
                    b.v_codes = vec![0u64; b.n_slots];
                    b.v_scales = vec![0u64; b.n_slots];
                } else {
                    b.keys = vec![0u64; b.n_slots];
                    b.vals = vec![0u64; b.n_slots];
                }
                if b.has_idx {
                    b.idx_pool = vec![0u64; b.n_slots];
                    b.idx_ring = vec![0u64; b.n_slots];
                }
                for p in 0..b.n_slots {
                    if qkv {
                        b.k_codes[p] = core.kv_alloc(codes_row, 1)?;
                        b.k_scales[p] = core.kv_alloc(scales_row, 1)?;
                        b.v_codes[p] = core.kv_alloc(codes_row, 1)?;
                        b.v_scales[p] = core.kv_alloc(scales_row, 1)?;
                    } else {
                        b.keys[p] = core.kv_alloc(kv_row, 1)?;
                        b.vals[p] = core.kv_alloc(kv_row, 1)?;
                    }
                    if b.has_idx {
                        b.idx_pool[p] = core.kv_alloc(
                            self.idx_dim * std::mem::size_of::<f32>(),
                            self.kpool as i32,
                        )?;
                        b.idx_ring[p] = ring_ptr;
                        ring_ptr += (ring_n * std::mem::size_of::<f32>()) as u64;
                    }
                }
            }
        }

        let mut any_dense_only = false;
        for il in 0..self.blocks.len() {
            if core.runs(il) && !self.blocks[il].gdn && !self.blocks[il].has_idx {
                any_dense_only = true;
            }
        }
        let max_ctx = core.opt.max_context.max(0) as usize;
        self.dense_max_kv = if self.kpool > 0 && !any_dense_only {
            max_ctx.min(self.idx_top_k + self.kpool)
        } else {
            max_ctx
        };
        self.chunk = (K_ATTN_SCORE_FLOATS / (self.n_head * self.dense_max_kv).max(1))
            .clamp(1, core.rows.max(1));

        if self.kpool > 0 {
            self.idx_score_stride = max_ctx / self.kpool + 1;
            self.idx_score_rows = (K_IDX_SCORE_BYTES
                / (self.idx_score_stride * std::mem::size_of::<f32>()).max(1))
                .clamp(1, core.rows.max(1));
            self.sel_stride = self.idx_top_k + self.kpool;
            if self.sel == 0 {
                self.sel = core.dmalloc(
                    core.rows * self.sel_stride * std::mem::size_of::<i32>(),
                    "QSA sel",
                )?;
            }
            if self.sel_count == 0 {
                self.sel_count =
                    core.dmalloc(core.rows * std::mem::size_of::<i32>(), "QSA sel_count")?;
            }
        }

        if self.ple_n_heads > 0 {
            if self.h_ple_emb.is_null() {
                self.h_ple_emb = core
                    .hmalloc(
                        core.rows * core.n_embd * std::mem::size_of::<f32>(),
                        "PLE host emb",
                    )?
                    .cast();
            }
            if self.seq_toks.is_empty() {
                let n_seq = (core.opt.batch + 1).max(1) as usize;
                self.seq_toks = vec![vec![-1i32; max_ctx]; n_seq];
            }
        }

        if self.q8_cnt == 0 {
            let n_cnt = (self.hc_lr.div_ceil(32) + 1)
                .max(core.n_embd / 32)
                .max(16);
            let bytes = n_cnt * std::mem::size_of::<u32>();
            self.q8_cnt = core.dmalloc(bytes, "Q4 q8_cnt")?;
            core.zero_vram(self.q8_cnt, bytes)?;
        }
        if self.gr_fused_part == 0 && unsafe { strata_q4_gr_fused_enabled() > 0 } {
            let mut part_floats: usize = 0;
            let mut ssg_floats: usize = 0;
            unsafe {
                strata_q4_gr_fused_scratch_size(
                    core.n_embd as i32,
                    self.hc as i32,
                    self.hc_lr as i32,
                    8,
                    &mut part_floats,
                    &mut ssg_floats,
                );
            }
            if part_floats > 0 && ssg_floats > 0 {
                self.gr_fused_part = core.dmalloc(
                    part_floats * std::mem::size_of::<f32>(),
                    "GR fused part",
                )?;
                self.gr_fused_ssg =
                    core.dmalloc(ssg_floats * std::mem::size_of::<f32>(), "GR fused ssg")?;
            }
        }

        if core.draft && core.output.p != 0 && !self.draft_head_init {
            self.setup_draft_head_q4(core)?;
        }
        Ok(())
    }

    fn card_row_bytes(&self, core: &EngineCore) -> usize {
        let kv_elems = self.n_kv * self.head_dim;
        let kv_b = if core.opt.kv_format.is_quant() {
            2 * (core.opt.kv_format.codes_bytes(kv_elems)
                + (kv_elems / 32) * std::mem::size_of::<u16>())
        } else {
            2 * kv_elems * std::mem::size_of::<u16>()
        };
        let idx_b = self.idx_dim * std::mem::size_of::<f32>();
        let mut total = 0usize;
        for il in 0..self.blocks.len() {
            let b = &self.blocks[il];
            if !core.runs(il) || b.gdn {
                continue;
            }
            total += b.n_slots * (kv_b + if b.has_idx { idx_b } else { 0 });
        }
        total
    }

    fn save_card_rows(
        &mut self,
        core: &mut EngineCore,
        first: i64,
        n: i64,
        dst: &mut [u8],
    ) -> Result<()> {
        if first < 0 || n < 0 || first + n > core.opt.max_context as i64 {
            bail!("save_rows: the rows are outside the context");
        }
        unsafe { stream_synchronize(core.st)? };
        if n == 0 {
            return Ok(());
        }
        let need = (n as usize) * self.card_row_bytes(core);
        if dst.len() < need {
            bail!("save_rows: dst buffer too small ({} < {})", dst.len(), need);
        }
        let qkv = core.opt.kv_format.is_quant();
        let kv_elems = self.n_kv * self.head_dim;
        let row = kv_elems * std::mem::size_of::<u16>();
        let at = (first as usize) * row;
        let bytes = (n as usize) * row;
        let crow = core.opt.kv_format.codes_bytes(kv_elems);
        let srow = (kv_elems / 32) * std::mem::size_of::<u16>();
        let at_c = (first as usize) * crow;
        let n_c = (n as usize) * crow;
        let at_s = (first as usize) * srow;
        let n_s = (n as usize) * srow;
        let key = self.idx_dim * std::mem::size_of::<f32>();
        let kp = self.kpool as i64;
        let p0 = if kp > 0 { first / kp } else { 0 };
        let p1 = if kp > 0 { (first + n) / kp } else { 0 };

        let mut dst_ptr = dst.as_mut_ptr();
        for il in 0..self.blocks.len() {
            let b = &self.blocks[il];
            if !core.runs(il) || b.gdn {
                continue;
            }
            for si in 0..b.n_slots {
                if qkv {
                    unsafe {
                        memcpy_d2h_sync_raw(dst_ptr, b.k_codes[si] + at_c as u64, n_c)?;
                        dst_ptr = dst_ptr.add(n_c);
                        memcpy_d2h_sync_raw(dst_ptr, b.k_scales[si] + at_s as u64, n_s)?;
                        dst_ptr = dst_ptr.add(n_s);
                        memcpy_d2h_sync_raw(dst_ptr, b.v_codes[si] + at_c as u64, n_c)?;
                        dst_ptr = dst_ptr.add(n_c);
                        memcpy_d2h_sync_raw(dst_ptr, b.v_scales[si] + at_s as u64, n_s)?;
                        dst_ptr = dst_ptr.add(n_s);
                    }
                } else {
                    unsafe {
                        memcpy_d2h_sync_raw(dst_ptr, b.keys[si] + at as u64, bytes)?;
                        dst_ptr = dst_ptr.add(bytes);
                        memcpy_d2h_sync_raw(dst_ptr, b.vals[si] + at as u64, bytes)?;
                        dst_ptr = dst_ptr.add(bytes);
                    }
                }
                if b.has_idx {
                    let idx_bytes = (n as usize) * key;
                    unsafe {
                        std::ptr::write_bytes(dst_ptr, 0, idx_bytes);
                        if p1 > p0 {
                            let off_rows = (p0 * kp + kp - 1 - first) as usize;
                            ck(
                                cudaMemcpy2D(
                                    dst_ptr.add(off_rows * key).cast(),
                                    self.kpool * key,
                                    (b.idx_pool[si] + ((p0 as usize) * self.idx_dim * 4) as u64)
                                        as *const c_void,
                                    key,
                                    key,
                                    (p1 - p0) as usize,
                                    CUDA_MEMCPY_DEVICE_TO_HOST,
                                ),
                                "save rows",
                            )?;
                        }
                        dst_ptr = dst_ptr.add(idx_bytes);
                    }
                }
            }
        }
        Ok(())
    }

    fn load_card_rows(
        &mut self,
        core: &mut EngineCore,
        src: &[u8],
        from: i64,
        count: i64,
        first: i64,
        n: i64,
    ) -> Result<()> {
        if from < 0
            || first < from
            || n < 0
            || first + n > from + count
            || first + n > core.opt.max_context as i64
        {
            bail!("load_rows: the rows are outside what was saved");
        }
        core.cover(first + n)?;
        unsafe { stream_synchronize(core.st)? };
        if n == 0 {
            return Ok(());
        }
        let need = (count as usize) * self.card_row_bytes(core);
        if src.len() < need {
            bail!("load_rows: src buffer too small ({} < {})", src.len(), need);
        }
        let qkv = core.opt.kv_format.is_quant();
        let kv_elems = self.n_kv * self.head_dim;
        let row = kv_elems * std::mem::size_of::<u16>();
        let at = (first as usize) * row;
        let bytes = (n as usize) * row;
        let skip = ((first - from) as usize) * row;
        let all = (count as usize) * row;
        let crow = core.opt.kv_format.codes_bytes(kv_elems);
        let srow = (kv_elems / 32) * std::mem::size_of::<u16>();
        let at_c = (first as usize) * crow;
        let n_c = (n as usize) * crow;
        let sk_c = ((first - from) as usize) * crow;
        let all_c = (count as usize) * crow;
        let at_s = (first as usize) * srow;
        let n_s = (n as usize) * srow;
        let sk_s = ((first - from) as usize) * srow;
        let all_s = (count as usize) * srow;
        let key = self.idx_dim * std::mem::size_of::<f32>();
        let kp = self.kpool as i64;
        let p0 = if kp > 0 { first / kp } else { 0 };
        let p1 = if kp > 0 { (first + n) / kp } else { 0 };

        let mut src_ptr = src.as_ptr();
        for il in 0..self.blocks.len() {
            let b = &self.blocks[il];
            if !core.runs(il) || b.gdn {
                continue;
            }
            for si in 0..b.n_slots {
                if qkv {
                    unsafe {
                        memcpy_h2d_sync_raw(b.k_codes[si] + at_c as u64, src_ptr.add(sk_c), n_c)?;
                        src_ptr = src_ptr.add(all_c);
                        memcpy_h2d_sync_raw(b.k_scales[si] + at_s as u64, src_ptr.add(sk_s), n_s)?;
                        src_ptr = src_ptr.add(all_s);
                        memcpy_h2d_sync_raw(b.v_codes[si] + at_c as u64, src_ptr.add(sk_c), n_c)?;
                        src_ptr = src_ptr.add(all_c);
                        memcpy_h2d_sync_raw(b.v_scales[si] + at_s as u64, src_ptr.add(sk_s), n_s)?;
                        src_ptr = src_ptr.add(all_s);
                    }
                } else {
                    unsafe {
                        memcpy_h2d_sync_raw(b.keys[si] + at as u64, src_ptr.add(skip), bytes)?;
                        src_ptr = src_ptr.add(all);
                        memcpy_h2d_sync_raw(b.vals[si] + at as u64, src_ptr.add(skip), bytes)?;
                        src_ptr = src_ptr.add(all);
                    }
                }
                if b.has_idx {
                    unsafe {
                        if p1 > p0 {
                            let off_rows = (p0 * kp + kp - 1 - from) as usize;
                            ck(
                                cudaMemcpy2D(
                                    (b.idx_pool[si] + ((p0 as usize) * self.idx_dim * 4) as u64)
                                        as *mut c_void,
                                    key,
                                    src_ptr.add(off_rows * key).cast(),
                                    self.kpool * key,
                                    key,
                                    (p1 - p0) as usize,
                                    CUDA_MEMCPY_HOST_TO_DEVICE,
                                ),
                                "load rows",
                            )?;
                        }
                        src_ptr = src_ptr.add((count as usize) * key);
                    }
                }
            }
        }
        Ok(())
    }

    fn save_layer(&self, core: &mut EngineCore, il: usize, pos: i64, dst: &mut [u8]) -> Result<()> {
        let b = &self.blocks[il];
        if b.is_ple && b.ple_past != 0 {
            let n = self.ple_hist * self.hc_dim;
            let off = (b.ple_past - core.state) as usize;
            unsafe {
                memcpy_d2h_sync_raw(
                    dst.as_mut_ptr().add(off),
                    b.ple_past,
                    n * std::mem::size_of::<f32>(),
                )?;
            }
            let mut idx_off = core.state_n * std::mem::size_of::<f32>();
            if self.kpool > 0 {
                let mut n_idx_slots = 0usize;
                for j in 0..self.blocks.len() {
                    if core.runs(j) && self.blocks[j].has_idx {
                        n_idx_slots += self.blocks[j].n_slots;
                    }
                }
                idx_off += n_idx_slots
                    * (self.kpool - 1)
                    * self.idx_dim
                    * std::mem::size_of::<f32>();
            }
            let hist = &self.seq_toks[core.bound];
            let n_prev = self.ple_ngram - 1;
            for s in 0..n_prev {
                let at = pos - n_prev as i64 + s as i64;
                let tok = if at >= 0 && at < core.opt.max_context as i64 {
                    hist[at as usize]
                } else {
                    -1
                };
                let dst_off = idx_off + s * std::mem::size_of::<i32>();
                dst[dst_off..dst_off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
        if b.gdn {
            let slot_n = 3 * self.conv_dim + self.v_heads * self.s_dim * self.s_dim;
            for p in 0..b.n_slots {
                let past_p = b.past[p];
                if past_p == 0 {
                    continue;
                }
                let off = (past_p - core.state) as usize;
                unsafe {
                    memcpy_d2h_sync_raw(
                        dst.as_mut_ptr().add(off),
                        past_p,
                        slot_n * std::mem::size_of::<f32>(),
                    )?;
                }
            }
        } else if b.has_idx && self.kpool > 0 {
            let row_b = self.idx_dim * std::mem::size_of::<f32>();
            let part = (self.kpool - 1) * row_b;
            let mut off = core.state_n * std::mem::size_of::<f32>();
            for j in 0..il {
                if core.runs(j) && self.blocks[j].has_idx {
                    off += self.blocks[j].n_slots * part;
                }
            }
            let kp = self.kpool as i64;
            for p in 0..b.n_slots {
                let slot_off = off + p * part;
                dst[slot_off..slot_off + part].fill(0);
                for k in (pos - pos % kp)..pos {
                    let dst_k = slot_off + ((k % kp) as usize) * row_b;
                    let src_k =
                        b.idx_ring[p] + (((k % self.ring as i64) as usize) * row_b) as u64;
                    unsafe {
                        memcpy_d2h_sync_raw(dst.as_mut_ptr().add(dst_k), src_k, row_b)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn load_extra(&mut self, core: &mut EngineCore, src: &[u8], pos: i64) -> Result<()> {
        let mut src_off = 0usize;
        if self.kpool > 0 {
            let row_b = self.idx_dim * std::mem::size_of::<f32>();
            let kp = self.kpool as i64;
            for b in &self.blocks {
                if !b.has_idx {
                    continue;
                }
                for p in 0..b.n_slots {
                    for k in (pos - pos % kp)..pos {
                        let dst_k =
                            b.idx_ring[p] + (((k % self.ring as i64) as usize) * row_b) as u64;
                        let src_k = src_off + ((k % kp) as usize) * row_b;
                        unsafe {
                            memcpy_h2d_sync_raw(dst_k, src.as_ptr().add(src_k), row_b)?;
                        }
                    }
                    src_off += (self.kpool - 1) * row_b;
                }
            }
        }
        if self.ple_n_heads > 0 {
            let hist = &mut self.seq_toks[core.bound];
            let n_prev = self.ple_ngram - 1;
            for s in 0..n_prev {
                let off = src_off + s * std::mem::size_of::<i32>();
                let tok = i32::from_le_bytes(src[off..off + 4].try_into().unwrap());
                let at = pos - n_prev as i64 + s as i64;
                if at >= 0 && at < core.opt.max_context as i64 {
                    hist[at as usize] = tok;
                }
            }
        }
        Ok(())
    }

    fn scratch_layouts(&self) -> bool {
        true
    }

    fn assign_scratch(&mut self, core: &mut EngineCore) {
        let n = core.buf_rows;
        self.chunk = (K_ATTN_SCORE_FLOATS / (self.n_head * self.dense_max_kv).max(1)).clamp(1, n);
        if self.kpool > 0 {
            self.idx_score_rows = (K_IDX_SCORE_BYTES
                / (self.idx_score_stride * std::mem::size_of::<f32>()).max(1))
            .clamp(1, n);
        }
        let heads = n * self.n_head * self.head_dim;
        let kv = n * self.n_kv * self.head_dim;

        // HC scratch
        self.hc_xn = core.fbuf(n * self.hc_dim);
        self.hc_lo_inj = core.fbuf(n * (self.hc_lr + self.hc));
        self.hc_lo = core.fbuf(n * self.hc_lr);
        self.hc_gate = core.fbuf(n * self.hc_dim);
        self.inj_attn = core.fbuf(n * self.hc);
        self.inj_ffn = core.fbuf(n * self.hc);
        self.hc_xq = core.fbuf((n * unsafe { strata_native_q8_1_bytes(self.hc_dim as i32, 1) } + 3) / 4);
        self.hc_lo_xq =
            core.fbuf((n * unsafe { strata_native_q8_1_bytes(self.hc_lr as i32, 1) } + 3) / 4);
        self.attn_q8 = core.fbuf(
            (n * unsafe {
                strata_native_q8_1_bytes(self.d_inner.max(self.n_head * self.head_dim) as i32, 1)
            } + 3)
                / 4,
        );
        self.sh_q8 = core.fbuf(
            (n * unsafe { strata_native_q8_1_bytes(core.n_ff_shexp.max(32) as i32, 1) } + 3) / 4,
        );

        // PLE scratch
        if self.ple_n_heads > 0 {
            self.d_ple_emb = core.fbuf(n * core.n_embd);
            self.ple_k = core.fbuf(n * self.hc_dim);
            self.ple_v = core.fbuf(n * core.n_embd);
            self.ple_kn = core.fbuf(n * self.hc_dim);
            self.ple_qn = core.fbuf(n * self.hc_dim);
            self.ple_gated = core.fbuf(n * self.hc_dim);
            self.ple_normed = core.fbuf(n * self.hc_dim);
        }

        // GDN scratch
        self.qkvz = core.fbuf(n * (self.conv_dim + self.d_inner));
        self.proj = core.fbuf(n * self.conv_dim);
        self.qkv = core.fbuf(n * self.conv_dim);
        self.z = core.fbuf(n * self.d_inner);
        self.ba = core.fbuf(n * 2 * self.v_heads);
        self.alpha = core.fbuf(n * self.v_heads);
        self.beta = core.fbuf(n * self.v_heads);
        self.gated = core.fbuf(n * self.d_inner);

        // QSA scratch
        self.qg = core.fbuf(2 * heads);
        self.q = core.fbuf(heads);
        self.kraw = core.fbuf(kv);
        self.k = core.fbuf(kv);
        self.v = core.fbuf(kv);
        self.att = core.fbuf(heads);
        self.attn_score = core.fbuf(self.chunk * self.n_head * self.dense_max_kv);
        if core.buf_rows >= K_STAGE_ROWS {
            self.awork = core.fbuf(heads + heads / 2 + 1 + 3 * n * self.n_head);
        } else {
            self.awork = 0;
        }
        if core.buf_rows >= K_STAGE_ROWS && core.opt.kv_format.is_quant() {
            self.work_halves = self.dense_max_kv.min(1024) * self.n_kv * self.head_dim;
            self.q8w = core.fbuf((2 * self.work_halves + 1) / 2);
        } else {
            self.q8w = 0;
        }
        if self.kpool > 0 {
            self.ikr = core.fbuf(n * self.idx_dim);
            self.iqr = core.fbuf(n * self.idx_heads * self.idx_dim);
            self.iq = core.fbuf(n * self.idx_heads * self.idx_dim);
            self.idx_score = core.fbuf(self.idx_score_rows * self.idx_score_stride);
            self.sparse_tmp_floats = unsafe {
                strata_qwen4_sparse_work_floats(self.n_head as i32, self.head_dim as i32).max(
                    strata_q4_qsa_attend_part_floats(
                        16,
                        self.n_head as i32,
                        self.sel_stride as i32,
                        self.head_dim as i32,
                    ),
                )
            };
            self.sparse_tmp = core.fbuf(self.sparse_tmp_floats);
        }
        self.sg = core.fbuf(n);
        self.axes = core.fbuf(n * 3);
        if core.scratch != 0 && self.h_axes.len() < n * 3 {
            self.h_axes.resize(n * 3, 0);
        }

        // Loop cross-pass scratch
        if self.looped && self.n_passes_run > 1 {
            let n_core = self.core_end - self.core_start;
            self.r_prelude = core.fbuf(n * self.hc_dim);
            self.key_stack[0] = core.fbuf(n * n_core * core.n_embd);
            self.key_stack[1] = core.fbuf(n * n_core * core.n_embd);
            self.m_attn = core.fbuf(n * core.n_embd);
            self.m_ffn = core.fbuf(n * core.n_embd);
            self.loop_cat = core.fbuf(n * 2 * core.n_embd);
            self.loop_r = core.fbuf(n * self.gate_rank);
            self.loop_f = core.fbuf(n * core.n_embd);
            self.loop_g = core.fbuf(n * core.n_embd);
        }

        // MTP draft block scratch
        if core.draft {
            let chunk_m = (n / self.hc).max(1);
            self.mtp_en = core.fbuf(chunk_m * core.n_embd);
            self.mtp_hn = core.fbuf(chunk_m * self.hc_dim);
            self.mtp_cat = core.fbuf(chunk_m * self.hc * 2 * core.n_embd);
            self.mtp_r = core.fbuf(chunk_m * self.hc_dim);
        }
    }

    fn widest(&self) -> usize {
        self.hc_dim
            .max(self.d_inner)
            .max(self.n_head * self.head_dim)
            .max(2 * self.n_embd)
    }

    fn streams(&self) -> usize {
        self.hc
    }

    fn shift_rows(&mut self, core: &mut EngineCore, by: isize) {
        core.shift_rows(by);
        self.inj_ffn = shift_f32(self.inj_ffn, by * (self.hc as isize));
        self.d_ple_emb = shift_f32(self.d_ple_emb, by * (core.n_embd as isize));
        if self.has_loop() {
            let core_stride = ((self.core_end - self.core_start) * core.n_embd) as isize;
            self.r_prelude = shift_f32(self.r_prelude, by * (self.hc_dim as isize));
            self.key_stack[0] = shift_f32(self.key_stack[0], by * core_stride);
            self.key_stack[1] = shift_f32(self.key_stack[1], by * core_stride);
            self.m_attn = shift_f32(self.m_attn, by * (core.n_embd as isize));
            self.m_ffn = shift_f32(self.m_ffn, by * (core.n_embd as isize));
        }
    }

    fn layer_head(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (
            is_ple,
            n_slots,
            has_loop_ctrl,
            gdn,
            loop_msg_query,
            hc_attn_norm,
            hc_attn_down_inject,
            hc_attn_down,
            hc_attn_up,
            hc_attn_inject,
            loop_attn_down,
            loop_attn_forget,
            loop_attn_gain,
            hc_ffn_norm,
            hc_ffn_down_inject,
            hc_ffn_down,
            hc_ffn_up,
            hc_ffn_inject,
            loop_ffn_down,
            loop_ffn_forget,
            loop_ffn_gain,
        ) = {
            let b = &self.blocks[il];
            (
                b.is_ple,
                b.n_slots,
                b.has_loop_ctrl,
                b.gdn,
                b.loop_msg_query,
                b.hc_attn_norm,
                b.hc_attn_down_inject,
                b.hc_attn_down,
                b.hc_attn_up,
                b.hc_attn_inject,
                b.loop_attn_down,
                b.loop_attn_forget,
                b.loop_attn_gain,
                b.hc_ffn_norm,
                b.hc_ffn_down_inject,
                b.hc_ffn_down,
                b.hc_ffn_up,
                b.hc_ffn_inject,
                b.loop_ffn_down,
                b.loop_ffn_forget,
                b.loop_ffn_gain,
            )
        };

        let slot = if n_slots > 1 { self.active_pass } else { 0 };
        let use_loop = self.active_pass > 0 && has_loop_ctrl;

        if is_ple {
            self.run_ple(core, il, n)?;
        }

        if use_loop {
            let n_core = self.core_end - self.core_start;
            let ks = self.key_stack[self.stack_prev];
            check_rc(
                unsafe {
                    strata_loop_mix(
                        ks as *const f32,
                        ks as *const f32,
                        loop_msg_query.p as *const f32,
                        self.m_attn as *mut f32,
                        self.m_ffn as *mut f32,
                        n_core as i32,
                        core.n_embd as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_loop_mix",
            )?;
        }

        // 1. Attention HC mix (+ optional cross-pass loop gate)
        let fused_xq = if !use_loop && n < K_STAGE_ROWS && (core.n_embd % 32 == 0) {
            core.xq
        } else {
            0
        };
        self.hc_mix(
            core,
            core.r,
            &hc_attn_norm,
            &hc_attn_down_inject,
            &hc_attn_down,
            &hc_attn_up,
            &hc_attn_inject,
            core.xn,
            self.inj_attn,
            n,
            fused_xq,
            0,
            0,
            0,
        )?;
        if use_loop {
            self.apply_loop_ctrl(
                core,
                &loop_attn_down,
                &loop_attn_forget,
                &loop_attn_gain,
                core.xn,
                self.m_attn,
                core.xn,
                n,
            )?;
            if n < K_STAGE_ROWS {
                check_rc(
                    unsafe {
                        strata_native_quantize_q8_1(
                            core.xn as *const f32,
                            core.xq as *mut c_void,
                            (core.n_embd * n) as i32,
                            1,
                            core.st,
                        )
                    },
                    "strata_native_quantize_q8_1(loop_attn)",
                )?;
            }
        } else if n < K_STAGE_ROWS && fused_xq == 0 {
            check_rc(
                unsafe {
                    strata_native_quantize_q8_1(
                        core.xn as *const f32,
                        core.xq as *mut c_void,
                        (core.n_embd * n) as i32,
                        1,
                        core.st,
                    )
                },
                "strata_native_quantize_q8_1(attn)",
            )?;
        }

        if gdn {
            self.run_gdn(core, il, slot, n)?;
        } else {
            let pos = core.pos;
            self.run_qsa(core, il, slot, pos, n)?;
        }
        core.dbg("attn", il as isize, core.ao, core.n_embd);

        // 2. Fused attention residual scatter + FFN HC mix (+ optional cross-pass loop gate)
        self.hc_mix(
            core,
            core.r,
            &hc_ffn_norm,
            &hc_ffn_down_inject,
            &hc_ffn_down,
            &hc_ffn_up,
            &hc_ffn_inject,
            core.xn,
            self.inj_ffn,
            n,
            fused_xq,
            core.r,
            core.ao,
            self.inj_attn,
        )?;
        if use_loop {
            self.apply_loop_ctrl(
                core,
                &loop_ffn_down,
                &loop_ffn_forget,
                &loop_ffn_gain,
                core.xn,
                self.m_ffn,
                core.xn,
                n,
            )?;
            if n < K_STAGE_ROWS {
                check_rc(
                    unsafe {
                        strata_native_quantize_q8_1(
                            core.xn as *const f32,
                            core.xq as *mut c_void,
                            (core.n_embd * n) as i32,
                            1,
                            core.st,
                        )
                    },
                    "strata_native_quantize_q8_1(loop_ffn)",
                )?;
            }
        } else if n < K_STAGE_ROWS && fused_xq == 0 {
            check_rc(
                unsafe {
                    strata_native_quantize_q8_1(
                        core.xn as *const f32,
                        core.xq as *mut c_void,
                        (core.n_embd * n) as i32,
                        1,
                        core.st,
                    )
                },
                "strata_native_quantize_q8_1(ffn)",
            )?;
        }
        if !core.batched(il, n) {
            self.router_scores(core, il, n)?;
            check_rc(
                unsafe {
                    strata_copy2(
                        core.rl as *const c_void,
                        core.h_rl.cast(),
                        (n * core.n_expert) as i32,
                        core.xn as *const c_void,
                        core.h_x.cast(),
                        (n * core.n_embd) as i32,
                        core.st,
                    )
                },
                "strata_copy2(moe_router)",
            )?;
        }
        Ok(())
    }

    fn layer_tail(&mut self, core: &mut EngineCore, _il: usize, n: usize) -> Result<()> {
        if self.defer_moe_combine(core, n) {
            check_rc(
                unsafe {
                    strata_q4_moe_combine_gr_write(
                        core.r as *mut f32,
                        core.fo as *const f32,
                        self.sg as *const f32,
                        core.d as *const f32,
                        core.d_wts as *const f32,
                        std::ptr::null(),
                        core.d_ids as *const i32,
                        self.inj_ffn as *const f32,
                        std::ptr::null_mut(),
                        0,
                        core.n_embd as i32,
                        core.n_used as i32,
                        self.hc as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_q4_moe_combine_gr_write",
            )?;
        } else {
            check_rc(
                unsafe {
                    strata_q4_gr_write(
                        core.r as *mut f32,
                        core.fo as *const f32,
                        self.inj_ffn as *const f32,
                        core.n_embd as i32,
                        self.hc as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_q4_gr_write",
            )?;
        }
        Ok(())
    }

    fn output_rows(
        &mut self,
        core: &mut EngineCore,
        first: usize,
        rows: usize,
        h: u64,
    ) -> Result<()> {
        let r_src = off_f32(core.r, first * self.hc_dim);
        if core.draft {
            check_rc(
                unsafe {
                    strata_copy2(
                        r_src as *const c_void,
                        off_f32(core.hn, self.hc_dim) as *mut c_void,
                        (rows * self.hc_dim) as i32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        core.st,
                    )
                },
                "strata_copy2(output_rows)",
            )?;
        }
        if h != 0 {
            let norm = self.hc_head_norm;
            let down = self.hc_head_down;
            let up = self.hc_head_up;
            self.hc_mix(
                core,
                r_src,
                &norm,
                &Dev::default(),
                &down,
                &up,
                &Dev::default(),
                h,
                0,
                rows,
                0,
                0,
                0,
                0,
            )?;
        }
        Ok(())
    }

    fn route(
        &self,
        core: &EngineCore,
        _il: usize,
        logits: &[f32],
        _token: i32,
        ids: &mut [i32],
        w: &mut [f32],
        tmp: &mut [f32],
    ) {
        let n_expert = core.n_expert;
        let n_used = core.n_used;
        let mut mx = logits[0];
        for &v in &logits[1..n_expert] {
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0.0f32;
        for i in 0..n_expert {
            let e = (logits[i] - mx).exp();
            tmp[i] = e;
            sum += e;
        }
        let inv = 1.0f32 / sum;
        for v in &mut tmp[..n_expert] {
            *v *= inv;
        }

        // `tmp` has `2 * n_expert` floats; second half holds `n_expert` `i32` indices.
        let (probs, ord_f) = tmp.split_at_mut(n_expert);
        let ord: &mut [i32] =
            unsafe { std::slice::from_raw_parts_mut(ord_f.as_mut_ptr().cast::<i32>(), n_expert) };
        for i in 0..n_expert {
            ord[i] = i as i32;
        }
        let cmp = |&a: &i32, &b: &i32| -> Ordering {
            let pa = probs[a as usize];
            let pb = probs[b as usize];
            if pa != pb {
                if pa > pb {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            } else {
                a.cmp(&b)
            }
        };
        if n_used > 0 && n_used <= n_expert {
            ord.select_nth_unstable_by(n_used - 1, cmp);
            ord[..n_used].sort_unstable_by(cmp);
        }

        let mut wsum = 0.0f32;
        for k in 0..n_used {
            let id = ord[k];
            ids[k] = id;
            let p = probs[id as usize];
            w[k] = p;
            wsum += p;
        }
        let norm = 1.0f32 / wsum.max(K_MIN_WEIGHT_SUM);
        for v in &mut w[..n_used] {
            *v *= norm;
        }
    }

    fn route_card(
        &mut self,
        core: &mut EngineCore,
        _il: usize,
        n: usize,
        ids: u64,
        w: u64,
    ) -> Result<bool> {
        check_rc(
            unsafe {
                strata_route_rows(
                    core.rl as *const f32,
                    core.n_expert as i32,
                    core.n_used as i32,
                    n as i32,
                    0,
                    1.0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    0.0,
                    ids as *mut i32,
                    w as *mut f32,
                    core.st,
                )
            },
            "strata_route_rows",
        )?;
        Ok(true)
    }

    fn moe_shared(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (sh_gate, sh_up, sh_down) = {
            let l = &core.layers[il];
            (l.sh_gate, l.sh_up, l.sh_down)
        };
        let sh_gate_inp = self.blocks[il].sh_gate_inp;
        let xq = if n < K_STAGE_ROWS { core.xq } else { 0 };
        if !self.lin_mixed(core, &[&sh_gate, &sh_up], &[core.g, core.u], n)? {
            core.lin_pair(&sh_gate, &sh_up, core.xn, core.g, core.u, n, xq)?;
        }
        if n < K_STAGE_ROWS && (core.n_ff_shexp % 32 == 0) && is_quant_mat(sh_down.dtype) {
            check_rc(
                unsafe {
                    strata_q4_swiglu_clamp_q8_1(
                        core.g as *const f32,
                        core.u as *const f32,
                        self.sh_q8 as *mut c_void,
                        core.n_ff_shexp as i32,
                        n as i32,
                        core.clamp_shexp[il],
                        core.st,
                    )
                },
                "strata_q4_swiglu_clamp_q8_1",
            )?;
            core.lin(&sh_down, core.h, core.fo, n, self.sh_q8, 0, false)?;
        } else {
            check_rc(
                unsafe {
                    strata_swiglu_clamp(
                        core.g as *const f32,
                        core.u as *const f32,
                        core.h as *mut f32,
                        (n * core.n_ff_shexp) as i32,
                        core.clamp_shexp[il],
                        core.st,
                    )
                },
                "strata_swiglu_clamp",
            )?;
            core.lin(&sh_down, core.h, core.fo, n, 0, 0, false)?;
        }
        if !self.fuse_sh_gate(core, il, n) {
            core.lin(&sh_gate_inp, core.xn, self.sg, n, 0, 0, false)?;
        }
        if !self.defer_moe_combine(core, n) {
            check_rc(
                unsafe {
                    strata_mul_sigmoid(
                        core.fo as *mut f32,
                        self.sg as *const f32,
                        core.n_embd as i32,
                        n as i32,
                        1,
                        1,
                        core.st,
                    )
                },
                "strata_mul_sigmoid(moe_shared)",
            )?;
        }
        Ok(())
    }

    fn moe_sum_later(&self, core: &EngineCore, _il: usize, n: usize) -> bool {
        self.defer_moe_combine(core, n)
    }

    fn router_scores(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        if self.fuse_sh_gate(core, il, n) {
            let gate_inp = core.layers[il].gate_inp;
            let sh_gate_inp = self.blocks[il].sh_gate_inp;
            return core.lin_pair(&gate_inp, &sh_gate_inp, core.xn, core.rl, self.sg, n, core.xq);
        }
        crate::arch::default_router_scores(core, il, n)
    }

    fn head_key(&self, core: &EngineCore, il: usize, n: usize) -> usize {
        let b = &self.blocks[il];
        if b.gdn {
            return 0;
        }
        if !b.has_idx {
            return core.room_key(n);
        }
        let thresh = (self.idx_top_k + self.kpool - 1) as i64;
        if core.pos + n as i64 <= thresh {
            return core.room_key(n);
        }
        if core.pos >= thresh {
            return 32 + core.room_key(n);
        }
        64 + (thresh - core.pos) as usize
    }

    fn batch_heads(&self) -> bool {
        false
    }

    fn has_loop(&self) -> bool {
        self.looped && self.n_passes_run > 1
    }

    fn loop_start(&self) -> usize {
        self.core_start
    }

    fn loop_end(&self) -> usize {
        self.core_end
    }

    fn loop_passes(&self) -> usize {
        self.n_passes_run
    }

    fn set_loop_pass(&mut self, pass: usize) {
        self.active_pass = pass;
        self.stack_cur = pass & 1;
        self.stack_prev = pass.wrapping_sub(1) & 1;
    }

    fn on_loop_pass(&mut self, core: &mut EngineCore, pass: usize, n: usize) -> Result<()> {
        let bytes = n * self.hc_dim * std::mem::size_of::<f32>();
        self.stack_cur = pass & 1;
        self.stack_prev = pass.wrapping_sub(1) & 1;
        if pass == 0 {
            unsafe { memcpy_d2d_async_raw(self.r_prelude, core.r, bytes, core.st)? };
        } else {
            unsafe { memcpy_d2d_async_raw(core.r, self.r_prelude, bytes, core.st)? };
        }
        Ok(())
    }

    fn on_loop_layer_done(
        &mut self,
        core: &mut EngineCore,
        il: usize,
        pass: usize,
        n: usize,
    ) -> Result<()> {
        if pass + 1 >= self.n_passes_run {
            return Ok(());
        }
        let n_core = self.core_end - self.core_start;
        let core_idx = il - self.core_start;
        check_rc(
            unsafe {
                strata_qwen4_loop_store_summary(
                    core.r as *const f32,
                    self.key_stack[self.stack_cur] as *mut f32,
                    core.n_embd as i32,
                    self.hc as i32,
                    n_core as i32,
                    core_idx as i32,
                    n as i32,
                    K_LOOP_NORM_EPS,
                    core.st,
                )
            },
            "strata_qwen4_loop_store_summary",
        )?;
        Ok(())
    }

    fn bells(&self) -> bool {
        self.bells_on
    }

    fn bell_early_ring(&self) -> bool {
        true
    }

    fn has_ple(&self) -> bool {
        self.ple_n_heads > 0
    }

    fn on_run_tokens(&mut self, core: &mut EngineCore, tokens: &[i32], pos: i64) -> Result<()> {
        if self.ple_n_heads == 0 || tokens.is_empty() {
            return Ok(());
        }
        let n = tokens.len();
        if n >= K_STAGE_ROWS {
            unsafe { stream_synchronize(core.st)? };
        }
        let h_slice =
            unsafe { std::slice::from_raw_parts_mut(self.h_ple_emb, n * core.n_embd) };
        self.compute_ple_rows_host(core, tokens, pos, h_slice)?;

        let total_f = n * core.n_embd;
        if n < K_STAGE_ROWS {
            check_rc(
                unsafe {
                    strata_copy2(
                        self.h_ple_emb.cast(),
                        self.d_ple_emb as *mut c_void,
                        total_f as i32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        core.st,
                    )
                },
                "strata_copy2(ple_emb)",
            )?;
        } else {
            unsafe {
                core.h2d(
                    self.d_ple_emb,
                    self.h_ple_emb.cast(),
                    total_f * std::mem::size_of::<f32>(),
                )?;
            }
        }
        Ok(())
    }

    fn on_read_layer_call(
        &mut self,
        core: &mut EngineCore,
        il: usize,
        tokens: &[i32],
        pos: i64,
    ) -> Result<()> {
        if self.blocks[il].is_ple {
            self.on_run_tokens(core, tokens, pos)?;
        }
        Ok(())
    }

    fn on_reset(&mut self, core: &EngineCore) {
        if !self.seq_toks.is_empty() {
            self.seq_toks[core.bound].fill(-1);
        }
    }

    fn on_copy_seq(&mut self, _core: &mut EngineCore, from: usize, to: usize) {
        if !self.seq_toks.is_empty() && from != to {
            self.seq_toks[to] = self.seq_toks[from].clone();
        }
    }
}
