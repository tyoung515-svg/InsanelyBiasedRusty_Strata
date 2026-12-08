//! DeepSeek V4 Flash (`"deepseek4"`).
//!
//! Four residual streams joined by 4-way Hyper-Connections (`hc_pre`, `hc_post`, `hc_head`).
//! Each layer's attention has a single 512-dim key/value head reading a sliding-window `raw`
//! ring (`fp16`) plus optional 4:1 (indexer-selected top-k) or 128:1 compressed KV rows
//! (`dsv4_state`, `dsv4_squeeze`, `dsv4_idx_score`, `dsv4_select`, `dsv4_attend` with `sinks`,
//! and YaRN `Rope`). Every layer's FFN runs routed MoE (`sqrt(softplus)` gate) alongside one
//! shared expert; leading hash layers route deterministically by token ID (`by_token`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use anyhow::{anyhow, bail, Result};
use strata_cuda::runtime::{
    ck, memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, stream_synchronize, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use strata_gguf::MetaValue;
use strata_ple::{clamp_limits, shape_of, Want, K_TYPE_F32};

use crate::arch::ArchModel;
use crate::core::{Dev, EngineCore};
use crate::kernels::{
    check_bool, check_rc, strata_copy2, strata_dsv4_attend, strata_dsv4_idx_score,
    strata_dsv4_rope, strata_dsv4_select, strata_dsv4_squeeze, strata_dsv4_state,
    strata_ggml_row_size, strata_hc_head, strata_hc_post, strata_hc_pre, strata_native_mmvq_slots,
    strata_native_mmvq_supported, strata_native_q8_1_bytes, strata_native_quantize_q8_1,
    strata_permute_groups, strata_rms_norm, strata_route_rows, strata_store_f16,
    strata_store_f16_at, strata_swiglu_clamp, StrataMmvqSlots, StrataRope,
};

const K_HC: usize = 4;
const K_SCORE_BYTES: usize = 128 << 20;
const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;
const K_TYPE_I32: u32 = 26;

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
fn default_rope() -> StrataRope {
    StrataRope {
        theta_scale: 1.0,
        freq_scale: 1.0,
        ext_factor: 0.0,
        attn_factor: 1.0,
        corr0: 0.0,
        corr1: 0.0,
    }
}

#[inline]
fn meta_f64(v: &MetaValue) -> Option<f64> {
    v.as_f64().or_else(|| v.as_i64().map(|x| x as f64))
}

#[inline]
fn meta_f32(v: &MetaValue) -> Option<f32> {
    meta_f64(v).map(|x| x as f32)
}

#[inline]
fn shape_bool(core: &EngineCore, key: &str) -> Result<bool> {
    let v = core.meta_in(false, key).ok_or_else(|| {
        let arch = core.gg.architecture().unwrap_or("unknown");
        anyhow!("the GGUF has no {arch}.{key}")
    })?;
    if let Some(b) = v.as_bool() {
        return Ok(b);
    }
    if let Some(i) = v.as_i64() {
        return Ok(i != 0);
    }
    bail!("GGUF metadata {key} is not a boolean or integer")
}

#[inline]
fn shift_dev_ptr(ptr: u64, floats: isize) -> u64 {
    if ptr == 0 {
        0
    } else {
        ((ptr as i64) + (floats as i64) * (size_of::<f32>() as i64)) as u64
    }
}

#[inline]
fn resolve_seq_buf(core: &EngineCore, s: usize, p: u64) -> u64 {
    if p == 0 || s == core.bound {
        p
    } else {
        core.seq_buf(s, p)
    }
}

/// Computes `StrataRope` parameters matching `make_rope()` in `src/poly/deepseek4.cpp`.
fn make_rope(
    base: f32,
    n_rot: i32,
    freq_scale: f32,
    ext_factor: f32,
    n_ctx_orig: i32,
    beta_fast: f32,
    beta_slow: f32,
) -> StrataRope {
    let corr = |rot: f32| -> f32 {
        (n_rot as f32) * ((n_ctx_orig as f32) / (rot * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * base.ln())
    };
    let c0 = corr(beta_fast).floor();
    let c1 = corr(beta_slow).ceil();
    StrataRope {
        theta_scale: base.powf(-2.0 / (n_rot as f32)),
        freq_scale,
        ext_factor,
        attn_factor: if ext_factor == 0.0 {
            1.0
        } else {
            1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
        },
        // Preserve C++ `std::max(0.0f, floorf(...))` / `std::min(..., ceilf(...))` behavior when NaN.
        corr0: if c0.is_nan() { 0.0 } else { c0.max(0.0) },
        corr1: if c1.is_nan() {
            (n_rot - 1) as f32
        } else {
            c1.min((n_rot - 1) as f32)
        },
    }
}

/// Visits `[pos - keep, pos)` as contiguous `(slot, ring_at, count)` runs in a ring of size `ring`.
fn ring_runs(
    pos: i64,
    keep: i32,
    ring: i32,
    mut f: impl FnMut(usize, usize, usize) -> Result<()>,
) -> Result<()> {
    if keep <= 0 || ring <= 0 {
        return Ok(());
    }
    let keep64 = keep as i64;
    let ring64 = ring as i64;
    let mut p = (pos - keep64).max(0);
    while p < pos {
        let at = p % ring64;
        let m = (pos - p).min(ring64 - at);
        f((p - (pos - keep64)) as usize, at as usize, m as usize)?;
        p += m;
    }
    Ok(())
}

/// Compressor state and weights for one compressor (attention or indexer).
#[derive(Default, Clone, Copy)]
struct Squeeze {
    wkv: Dev,
    wgate: Dev,
    ape: Dev,
    norm: Dev,
    kv: u64,
    score: u64,
    dim: i32,
    width: i32,
}

/// Per-layer weights, KV/compressor caches, and routing tables.
#[derive(Default, Clone)]
struct Block {
    ratio: i32, // 0 (none), 4, or 128
    hc_attn_fn: Dev,
    hc_attn_scale: Dev,
    hc_attn_base: Dev,
    hc_ffn_fn: Dev,
    hc_ffn_scale: Dev,
    hc_ffn_base: Dev,
    q_a: Dev,
    q_a_norm: Dev,
    q_b: Dev,
    wkv: Dev,
    kv_norm: Dev,
    wo_a: Dev,
    wo_b: Dev,
    sinks: Dev,
    comp: Squeeze,
    idx: Squeeze,
    idx_q_b: Dev,
    idx_proj: Dev,
    raw: u64,  // raw_ring rows of head_dim fp16
    rows: u64, // compressed rows of head_dim fp16
    keys: u64, // indexer keys of idx_dim fp16 (ratio == 4)
    ring: i32,
    rope: StrataRope,
    probs_b: Vec<f32>,
    probs_b_dev: Dev,
    by_token: Vec<i32>,
}

/// Lightweight `Copy` view of a layer's attention state used during batched `step()` to avoid clones.
#[derive(Clone, Copy)]
struct BlockAttn {
    ratio: i32,
    q_a: Dev,
    q_a_norm: Dev,
    q_b: Dev,
    wkv: Dev,
    kv_norm: Dev,
    wo_a: Dev,
    wo_b: Dev,
    sinks: Dev,
    comp: Squeeze,
    idx: Squeeze,
    idx_q_b: Dev,
    idx_proj: Dev,
    raw: u64,
    rows: u64,
    keys: u64,
    ring: i32,
    rope: StrataRope,
}

impl From<&Block> for BlockAttn {
    fn from(b: &Block) -> Self {
        Self {
            ratio: b.ratio,
            q_a: b.q_a,
            q_a_norm: b.q_a_norm,
            q_b: b.q_b,
            wkv: b.wkv,
            kv_norm: b.kv_norm,
            wo_a: b.wo_a,
            wo_b: b.wo_b,
            sinks: b.sinks,
            comp: b.comp,
            idx: b.idx,
            idx_q_b: b.idx_q_b,
            idx_proj: b.idx_proj,
            raw: b.raw,
            rows: b.rows,
            keys: b.keys,
            ring: b.ring,
            rope: b.rope,
        }
    }
}

pub struct DeepSeek4 {
    n_layers_total: usize,
    blocks: Vec<Block>,
    ratio: Vec<i32>,

    n_head: i32,
    head_dim: i32,
    n_rot: i32,
    window: i32,
    q_rank: i32,
    o_groups: i32,
    o_rank: i32,
    idx_heads: i32,
    idx_dim: i32,
    idx_top_k: i32,
    sinkhorn: i32,
    hash_layers: i32,
    raw_ring: i32,
    hc_eps: f32,
    w_scale: f32,
    w_norm: bool,
    rope_raw: StrataRope,
    rope_comp: StrataRope,
    score_stride: i32,
    score_rows: i32,
    hc_head_fn: Dev,
    hc_head_scale: Dev,
    hc_head_base: Dev,

    // Device scratch
    mix: u64,
    hcw: u64,
    t1: u64,
    qr: u64,
    q: u64,
    kv: u64,
    att: u64,
    oa: u64,
    ob: u64,
    ckv: u64,
    cscore: u64,
    iq: u64,
    iw: u64,
    score: u64,
    sel: u64,
}

impl Default for DeepSeek4 {
    fn default() -> Self {
        Self {
            n_layers_total: 0,
            blocks: Vec::new(),
            ratio: Vec::new(),
            n_head: 0,
            head_dim: 0,
            n_rot: 0,
            window: 0,
            q_rank: 0,
            o_groups: 0,
            o_rank: 0,
            idx_heads: 0,
            idx_dim: 0,
            idx_top_k: 0,
            sinkhorn: 0,
            hash_layers: 0,
            raw_ring: 0,
            hc_eps: 0.0,
            w_scale: 1.0,
            w_norm: false,
            rope_raw: default_rope(),
            rope_comp: default_rope(),
            score_stride: 0,
            score_rows: 0,
            hc_head_fn: Dev::default(),
            hc_head_scale: Dev::default(),
            hc_head_base: Dev::default(),
            mix: 0,
            hcw: 0,
            t1: 0,
            qr: 0,
            q: 0,
            kv: 0,
            att: 0,
            oa: 0,
            ob: 0,
            ckv: 0,
            cscore: 0,
            iq: 0,
            iw: 0,
            score: 0,
            sel: 0,
        }
    }
}

impl DeepSeek4 {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn n_head(&self) -> i32 {
        self.n_head
    }

    pub fn head_dim(&self) -> i32 {
        self.head_dim
    }

    pub fn n_rot(&self) -> i32 {
        self.n_rot
    }

    pub fn window(&self) -> i32 {
        self.window
    }

    pub fn q_rank(&self) -> i32 {
        self.q_rank
    }

    pub fn o_groups(&self) -> i32 {
        self.o_groups
    }

    pub fn o_rank(&self) -> i32 {
        self.o_rank
    }

    pub fn idx_heads(&self) -> i32 {
        self.idx_heads
    }

    pub fn idx_dim(&self) -> i32 {
        self.idx_dim
    }

    pub fn idx_top_k(&self) -> i32 {
        self.idx_top_k
    }

    pub fn sinkhorn(&self) -> i32 {
        self.sinkhorn
    }

    pub fn hash_layers(&self) -> i32 {
        self.hash_layers
    }

    pub fn hc_eps(&self) -> f32 {
        self.hc_eps
    }

    pub fn w_scale(&self) -> f32 {
        self.w_scale
    }

    pub fn w_norm(&self) -> bool {
        self.w_norm
    }

    pub fn ratios(&self) -> &[i32] {
        &self.ratio
    }

    pub fn rope_raw(&self) -> StrataRope {
        self.rope_raw
    }

    pub fn rope_comp(&self) -> StrataRope {
        self.rope_comp
    }

    pub fn set_probs_bias_for_test(&mut self, il: usize, bias: Vec<f32>) {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        self.blocks[il].probs_b = bias;
    }

    pub fn set_by_token_for_test(&mut self, il: usize, by_token: Vec<i32>) {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        self.blocks[il].by_token = by_token;
    }

    /// Populates `blocks` with synthetic non-zero handles for CPU unit testing of `extra_bytes()`
    /// and `card_row_bytes()` without allocating CUDA memory.
    pub fn configure_blocks_for_test(&mut self, active_mask: &[bool]) {
        self.blocks = vec![Block::default(); self.ratio.len()];
        for (il, &r) in self.ratio.iter().enumerate() {
            let active = active_mask.get(il).copied().unwrap_or(true);
            if !active {
                continue;
            }
            let b = &mut self.blocks[il];
            b.ratio = r;
            b.raw = 1;
            if r != 0 {
                b.comp.dim = self.head_dim;
                b.comp.width = if r == 4 { 2 * self.head_dim } else { self.head_dim };
                b.rows = 1;
            }
            if r == 4 {
                b.idx.dim = self.idx_dim;
                b.idx.width = 2 * self.idx_dim;
                b.keys = 1;
            }
        }
    }

    #[inline]
    fn keep_rows(ratio: i32) -> i32 {
        if ratio == 4 {
            2 * ratio - 1
        } else {
            (ratio - 1).max(0)
        }
    }

    fn layer_extra(&self, b: &Block) -> usize {
        if b.raw == 0 {
            return 0;
        }
        let mut bytes = (self.window as usize) * (self.head_dim as usize) * size_of::<u16>();
        let keep = Self::keep_rows(b.ratio) as usize;
        for s in [&b.comp, &b.idx] {
            if s.dim != 0 {
                bytes += keep * (s.width as usize) * 2 * size_of::<f32>();
            }
        }
        bytes
    }

    fn pair(
        &mut self,
        core: &mut EngineCore,
        a: &Dev,
        b: &Dev,
        ya: u64,
        yb: u64,
        n: usize,
    ) -> Result<()> {
        if n == 1
            && a.dtype == b.dtype
            && a.n_in == b.n_in
            && a.n_out == b.n_out
            && unsafe { strata_native_mmvq_supported(a.dtype as i32) != 0 }
        {
            let mut slots = StrataMmvqSlots::default();
            slots.w[0] = a.p as *const c_void;
            slots.w[1] = b.p as *const c_void;
            slots.x[0] = core.xq as *const c_void;
            slots.x[1] = core.xq as *const c_void;
            slots.y[0] = ya as *mut f32;
            slots.y[1] = yb as *mut f32;
            let did = check_bool(
                unsafe {
                    strata_native_mmvq_slots(a.dtype as i32, &slots, 2, a.n_in, a.n_out, core.st)
                },
                "strata_native_mmvq_slots(pair)",
            )?;
            if did {
                return Ok(());
            }
        }
        core.lin(a, core.xn, ya, n, core.xq, 0, false)?;
        core.lin(b, core.xn, yb, n, core.xq, 0, false)?;
        Ok(())
    }

    fn squeeze(
        &mut self,
        core: &mut EngineCore,
        b: &BlockAttn,
        s: &Squeeze,
        cache: u64,
        pos: i64,
        n: usize,
    ) -> Result<()> {
        let at: *const i64 = if core.recording {
            core.at_dev as *const i64
        } else {
            ptr::null()
        };
        self.pair(core, &s.wkv, &s.wgate, self.ckv, self.cscore, n)?;
        check_rc(
            unsafe {
                strata_dsv4_state(
                    self.ckv as *const f32,
                    self.cscore as *const f32,
                    s.ape.p as *const f32,
                    s.kv as *mut f32,
                    s.score as *mut f32,
                    b.ring,
                    s.width,
                    b.ratio,
                    pos,
                    n as i32,
                    core.st,
                    at,
                )
            },
            "strata_dsv4_state",
        )?;
        check_rc(
            unsafe {
                strata_dsv4_squeeze(
                    s.kv as *const f32,
                    s.score as *const f32,
                    b.ring,
                    s.dim,
                    b.ratio,
                    i32::from(s.width != s.dim),
                    s.norm.p as *const f32,
                    core.rms_eps,
                    &self.rope_comp,
                    self.n_rot,
                    pos,
                    n as i32,
                    cache as *mut u16,
                    core.st,
                    at,
                )
            },
            "strata_dsv4_squeeze",
        )?;
        Ok(())
    }

    fn out_proj(&mut self, core: &mut EngineCore, b: &BlockAttn, n: usize) -> Result<()> {
        let inp = self.n_head * self.head_dim / self.o_groups;
        let row = unsafe { strata_ggml_row_size(b.wo_a.dtype as i32, inp as i64) };
        if n == 1
            && self.o_groups <= 8
            && unsafe { strata_native_mmvq_supported(b.wo_a.dtype as i32) != 0 }
        {
            check_rc(
                unsafe {
                    strata_native_quantize_q8_1(
                        self.att as *const f32,
                        core.q8 as *mut c_void,
                        self.n_head * self.head_dim,
                        1,
                        core.st,
                    )
                },
                "strata_native_quantize_q8_1(out_proj)",
            )?;
            let mut slots = StrataMmvqSlots::default();
            let xrow = unsafe { strata_native_q8_1_bytes(inp, 1) };
            for g in 0..(self.o_groups as usize) {
                slots.w[g] =
                    (b.wo_a.p + (g * (self.o_rank as usize) * row) as u64) as *const c_void;
                slots.x[g] = (core.q8 + (g * xrow) as u64) as *const c_void;
                slots.y[g] = (self.oa + (g * (self.o_rank as usize) * size_of::<f32>()) as u64)
                    as *mut f32;
            }
            let did = check_bool(
                unsafe {
                    strata_native_mmvq_slots(
                        b.wo_a.dtype as i32,
                        &slots,
                        self.o_groups,
                        inp,
                        self.o_rank,
                        core.st,
                    )
                },
                "strata_native_mmvq_slots(out_proj)",
            )?;
            if did {
                return core.lin(&b.wo_b, self.oa, core.ao, 1, 0, 0, false);
            }
        }

        let mut x = self.att;
        if n > 1 {
            check_rc(
                unsafe {
                    strata_permute_groups(
                        self.att as *const f32,
                        self.q as *mut f32,
                        inp,
                        self.o_groups,
                        n as i32,
                        0,
                        core.st,
                    )
                },
                "strata_permute_groups(fwd)",
            )?;
            x = self.q;
        }
        for g in 0..(self.o_groups as usize) {
            let mut w = b.wo_a;
            w.p = b.wo_a.p + (g * (self.o_rank as usize) * row) as u64;
            w.n_out = self.o_rank;
            let xg = x + (g * n * (inp as usize) * size_of::<f32>()) as u64;
            let yg = self.oa + (g * n * (self.o_rank as usize) * size_of::<f32>()) as u64;
            core.lin(&w, xg, yg, n, 0, 0, false)?;
        }
        let mut y = self.oa;
        if n > 1 {
            check_rc(
                unsafe {
                    strata_permute_groups(
                        self.oa as *const f32,
                        self.ob as *mut f32,
                        self.o_rank,
                        self.o_groups,
                        n as i32,
                        1,
                        core.st,
                    )
                },
                "strata_permute_groups(back)",
            )?;
            y = self.ob;
        }
        core.lin(&b.wo_b, y, core.ao, n, 0, 0, false)
    }

    fn attention(&mut self, core: &mut EngineCore, il: usize, pos: i64, n: usize) -> Result<()> {
        let base_attn = BlockAttn::from(&self.blocks[il]);
        if let Some(rows) = core.rows_of.take() {
            let keep_xn = core.xn;
            let keep_xq = core.xq;
            let keep_ao = core.ao;
            let keep_at = core.at_dev;
            let keep_pos = core.pos;
            let q8 = unsafe { strata_native_q8_1_bytes(core.n_embd as i32, 1) };

            let mut res = Ok(());
            for (i, row) in rows.iter().enumerate().take(n) {
                let s = row.seq;
                let mut one = base_attn;
                one.raw = resolve_seq_buf(core, s, base_attn.raw);
                if one.rows != 0 {
                    one.rows = resolve_seq_buf(core, s, base_attn.rows);
                }
                if one.keys != 0 {
                    one.keys = resolve_seq_buf(core, s, base_attn.keys);
                }
                if one.comp.dim != 0 {
                    one.comp.kv = resolve_seq_buf(core, s, base_attn.comp.kv);
                    one.comp.score = resolve_seq_buf(core, s, base_attn.comp.score);
                }
                if one.idx.dim != 0 {
                    one.idx.kv = resolve_seq_buf(core, s, base_attn.idx.kv);
                    one.idx.score = resolve_seq_buf(core, s, base_attn.idx.score);
                }
                core.xn = keep_xn + (i * core.n_embd * size_of::<f32>()) as u64;
                core.xq = keep_xq + (i * q8) as u64;
                core.ao = keep_ao + (i * core.n_embd * size_of::<f32>()) as u64;
                core.at_dev = keep_at + (2 * i * size_of::<i64>()) as u64;
                core.pos = row.pos;
                if let Err(e) = self.attention_inner(core, &one, row.pos, 1) {
                    res = Err(e);
                    break;
                }
            }

            core.xn = keep_xn;
            core.xq = keep_xq;
            core.ao = keep_ao;
            core.at_dev = keep_at;
            core.pos = keep_pos;
            core.rows_of = Some(rows);
            return res;
        }
        self.attention_inner(core, &base_attn, pos, n)
    }

    fn attention_inner(
        &mut self,
        core: &mut EngineCore,
        b: &BlockAttn,
        pos: i64,
        n: usize,
    ) -> Result<()> {
        let dim = self.head_dim;
        let off = dim - self.n_rot;
        let at: *const i64 = if core.recording {
            core.at_dev as *const i64
        } else {
            ptr::null()
        };
        let sized = if !at.is_null() {
            core.room(n) as i32
        } else {
            0
        };

        core.lin(&b.q_a, core.xn, self.t1, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    self.t1 as *const f32,
                    b.q_a_norm.p as *const f32,
                    self.qr as *mut f32,
                    self.q_rank,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(q_a)",
        )?;
        core.lin(&b.q_b, self.qr, self.q, n, 0, 0, false)?;
        check_rc(
            unsafe {
                strata_dsv4_rope(
                    self.q as *const f32,
                    self.q as *mut f32,
                    dim,
                    self.n_head,
                    off,
                    self.n_rot,
                    &b.rope,
                    pos,
                    1,
                    n as i32,
                    1,
                    core.rms_eps,
                    0,
                    core.st,
                    at,
                )
            },
            "strata_dsv4_rope(q)",
        )?;

        core.lin(&b.wkv, core.xn, self.kv, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    self.kv as *const f32,
                    b.kv_norm.p as *const f32,
                    self.kv as *mut f32,
                    dim,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(kv)",
        )?;
        check_rc(
            unsafe {
                strata_dsv4_rope(
                    self.kv as *const f32,
                    self.kv as *mut f32,
                    dim,
                    1,
                    off,
                    self.n_rot,
                    &b.rope,
                    pos,
                    1,
                    n as i32,
                    0,
                    0.0,
                    0,
                    core.st,
                    at,
                )
            },
            "strata_dsv4_rope(k)",
        )?;

        if !at.is_null() {
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        self.kv as *const f32,
                        b.raw as *mut u16,
                        dim,
                        at,
                        n as i32,
                        self.raw_ring,
                        core.st,
                    )
                },
                "strata_store_f16_at",
            )?;
        } else {
            let row = (pos % (self.raw_ring as i64)) as i32;
            let head = (n as i32).min(self.raw_ring - row);
            check_rc(
                unsafe {
                    strata_store_f16(
                        self.kv as *const f32,
                        b.raw as *mut u16,
                        dim,
                        row as i64,
                        head,
                        core.st,
                    )
                },
                "strata_store_f16(head)",
            )?;
            if head < n as i32 {
                let kv_off =
                    self.kv + ((head as usize) * (dim as usize) * size_of::<f32>()) as u64;
                check_rc(
                    unsafe {
                        strata_store_f16(
                            kv_off as *const f32,
                            b.raw as *mut u16,
                            dim,
                            0,
                            (n as i32) - head,
                            core.st,
                        )
                    },
                    "strata_store_f16(wrap)",
                )?;
            }
        }

        if b.ratio != 0 {
            self.squeeze(core, b, &b.comp, b.rows, pos, n)?;
        }

        let scale = 1.0 / (dim as f32).sqrt();
        if b.ratio == 4 {
            self.squeeze(core, b, &b.idx, b.keys, pos, n)?;
            core.lin(&b.idx_q_b, self.qr, self.iq, n, 0, 0, false)?;
            check_rc(
                unsafe {
                    strata_dsv4_rope(
                        self.iq as *const f32,
                        self.iq as *mut f32,
                        self.idx_dim,
                        self.idx_heads,
                        self.idx_dim - self.n_rot,
                        self.n_rot,
                        &self.rope_comp,
                        pos,
                        1,
                        n as i32,
                        0,
                        0.0,
                        0,
                        core.st,
                        at,
                    )
                },
                "strata_dsv4_rope(idx_q)",
            )?;
            core.lin(&b.idx_proj, core.xn, self.iw, n, 0, 0, false)?;
            let iscale = 1.0 / ((self.idx_dim * self.idx_heads) as f32).sqrt();
            let mut t = 0usize;
            while t < n {
                let c = (self.score_rows as usize).min(n - t);
                let at_t = if !at.is_null() {
                    unsafe { at.add(2 * t) }
                } else {
                    ptr::null()
                };
                if !at.is_null() || (pos + (t as i64) + (c as i64)) / 4 > self.idx_top_k as i64 {
                    let iq_t = self.iq
                        + (t * (self.idx_heads as usize)
                            * (self.idx_dim as usize)
                            * size_of::<f32>()) as u64;
                    let iw_t =
                        self.iw + (t * (self.idx_heads as usize) * size_of::<f32>()) as u64;
                    check_rc(
                        unsafe {
                            strata_dsv4_idx_score(
                                iq_t as *const f32,
                                iw_t as *const f32,
                                b.keys as *const u16,
                                self.score as *mut f32,
                                self.score_stride,
                                self.idx_dim,
                                self.idx_heads,
                                4,
                                pos + t as i64,
                                c as i32,
                                iscale,
                                core.st,
                                at_t,
                                sized,
                            )
                        },
                        "strata_dsv4_idx_score",
                    )?;
                }
                let sel_t = self.sel + (t * (self.idx_top_k as usize) * size_of::<i32>()) as u64;
                check_rc(
                    unsafe {
                        strata_dsv4_select(
                            self.score as *const f32,
                            self.score_stride,
                            sel_t as *mut i32,
                            self.idx_top_k,
                            self.idx_top_k,
                            4,
                            pos + t as i64,
                            c as i32,
                            core.st,
                            at_t,
                        )
                    },
                    "strata_dsv4_select",
                )?;
                t += c;
            }
            check_rc(
                unsafe {
                    strata_dsv4_attend(
                        self.q as *const f32,
                        b.raw as *const u16,
                        self.raw_ring,
                        self.window,
                        b.rows as *const u16,
                        4,
                        self.sel as *const i32,
                        self.idx_top_k,
                        self.idx_top_k,
                        b.sinks.p as *const f32,
                        self.att as *mut f32,
                        dim,
                        self.n_head,
                        scale,
                        pos,
                        n as i32,
                        core.st,
                        at,
                        sized,
                    )
                },
                "strata_dsv4_attend(4)",
            )?;
        } else {
            check_rc(
                unsafe {
                    strata_dsv4_attend(
                        self.q as *const f32,
                        b.raw as *const u16,
                        self.raw_ring,
                        self.window,
                        if b.ratio != 0 {
                            b.rows as *const u16
                        } else {
                            ptr::null()
                        },
                        b.ratio.max(1),
                        ptr::null(),
                        0,
                        0,
                        b.sinks.p as *const f32,
                        self.att as *mut f32,
                        dim,
                        self.n_head,
                        scale,
                        pos,
                        n as i32,
                        core.st,
                        at,
                        sized,
                    )
                },
                "strata_dsv4_attend",
            )?;
        }

        check_rc(
            unsafe {
                strata_dsv4_rope(
                    self.att as *const f32,
                    self.att as *mut f32,
                    dim,
                    self.n_head,
                    off,
                    self.n_rot,
                    &b.rope,
                    pos,
                    1,
                    n as i32,
                    0,
                    0.0,
                    1,
                    core.st,
                    at,
                )
            },
            "strata_dsv4_rope(out)",
        )?;
        self.out_proj(core, b, n)
    }
}

impl ArchModel for DeepSeek4 {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()> {
        core.load_shape()?;
        self.n_layers_total = core.n_layer + usize::from(core.block_layer);

        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("unsupported model: {what}");
            }
            Ok(())
        };

        self.n_head = core.shape_i("attention.head_count")?;
        self.head_dim = core.shape_i("attention.key_length")?;
        self.n_rot = core.shape_i("rope.dimension_count")?;
        self.window = core.shape_i("attention.sliding_window")?;
        self.q_rank = core.shape_i("attention.q_lora_rank")?;
        self.o_groups = core.shape_i("attention.output_group_count")?;
        self.o_rank = core.shape_i("attention.output_lora_rank")?;
        self.idx_heads = core.shape_i("attention.indexer.head_count")?;
        self.idx_dim = core.shape_i("attention.indexer.key_length")?;
        self.idx_top_k = core.shape_i("attention.indexer.top_k")?;
        self.sinkhorn = core.shape_i("hyper_connection.sinkhorn_iterations")?;
        self.hc_eps = core.shape_f("hyper_connection.epsilon")?;
        self.hash_layers = core.shape_i("hash_layer_count")?;
        self.w_scale = core.shape_f("expert_weights_scale")?;
        self.w_norm = shape_bool(core, "expert_weights_norm")?;

        need(
            core.shape_i("hyper_connection.count")? == K_HC as i32,
            "hyper_connection.count is not 4",
        )?;
        need(
            core.shape_i("attention.head_count_kv")? == 1,
            "more than one key head",
        )?;
        need(
            core.shape_i("attention.value_length")? == self.head_dim,
            "the values are not as long as the keys",
        )?;
        need(
            core.shape_i("expert_gating_func")? == 4,
            "the expert gate is not sqrt(softplus)",
        )?;
        need(
            core.shape_i("expert_shared_count")? == 1,
            "expert_shared_count is not 1",
        )?;
        need(
            self.head_dim > 0
                && self.head_dim % 2 == 0
                && self.head_dim <= 2048
                && self.n_rot > 0
                && self.n_rot % 2 == 0
                && self.n_rot <= self.head_dim
                && self.n_rot <= self.idx_dim,
            "bad attention.key_length or rope.dimension_count",
        )?;
        need(
            self.idx_dim == 128 && self.idx_heads > 0 && self.idx_top_k > 0,
            "the indexer's keys are not 128 values",
        )?;
        need(
            self.o_groups > 0 && self.n_head % self.o_groups == 0 && self.window > 0,
            "bad attention.output_group_count or window",
        )?;

        let ratios = core
            .meta_in(false, "attention.compress_ratios")
            .and_then(|v| v.as_array())
            .filter(|items| items.len() >= core.n_layer)
            .ok_or_else(|| {
                anyhow!("unsupported model: attention.compress_ratios has no value for every layer")
            })?;
        self.ratio.clear();
        self.ratio.reserve(core.n_layer);
        for item in &ratios[..core.n_layer] {
            let r = item
                .as_i64()
                .and_then(|x| i32::try_from(x).ok())
                .ok_or_else(|| anyhow!("unsupported model: a compress ratio other than 0, 4 and 128"))?;
            need(
                r == 0 || r == 4 || r == 128,
                "a compress ratio other than 0, 4 and 128",
            )?;
            self.ratio.push(r);
        }

        // Window layers turn by rope.freq_base alone; compressed layers, their compressed rows,
        // and the indexer turn by attention.compress_rope_freq_base with YaRN scaling.
        self.rope_raw = make_rope(
            core.shape_f("rope.freq_base")?,
            self.n_rot,
            1.0,
            0.0,
            0,
            0.0,
            0.0,
        );
        let kind = core
            .meta_in(false, "rope.scaling.type")
            .and_then(|v| v.as_str());
        let factor = core
            .meta_in(false, "rope.scaling.factor")
            .and_then(meta_f64);
        let orig = core
            .meta_in(false, "rope.scaling.original_context_length")
            .and_then(|v| v.as_i64())
            .map(|u| u as i32)
            .unwrap_or(0);
        let fast = core
            .meta_in(false, "rope.scaling.yarn_beta_fast")
            .and_then(meta_f32)
            .unwrap_or(32.0);
        let slow = core
            .meta_in(false, "rope.scaling.yarn_beta_slow")
            .and_then(meta_f32)
            .unwrap_or(1.0);
        let yarn_on = kind == Some("yarn");
        let freq_scale = match factor {
            Some(f) if f > 0.0 => (1.0 / f) as f32,
            _ => 1.0,
        };
        self.rope_comp = make_rope(
            core.shape_f("attention.compress_rope_freq_base")?,
            self.n_rot,
            freq_scale,
            if yarn_on { 1.0 } else { 0.0 },
            orig,
            fast,
            slow,
        );

        core.clamp_exp = clamp_limits(core.meta_in(false, "swiglu_clamp_exp"), core.n_layer)?;
        core.clamp_shexp = if let Some(v) = core.meta_in(false, "swiglu_clamp_shexp") {
            clamp_limits(Some(v), core.n_layer)?
        } else {
            core.clamp_exp.clone()
        };
        Ok(())
    }

    fn begin_pass(&mut self) {
        self.blocks = vec![Block::default(); self.n_layers_total];
        self.hc_head_fn = Dev::default();
        self.hc_head_scale = Dev::default();
        self.hc_head_base = Dev::default();
    }

    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()> {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        let n_embd = core.n_embd as i64;
        let n_mix = (K_HC * (2 + K_HC)) as i64;
        let ratio = self.ratio[il];

        let f32_t = |core: &mut EngineCore, name: &str, a: i64, b: i64| -> Result<Dev> {
            core.upload(
                core.tensor(Some(il), name, None),
                &format!("blk.{il}.{name}"),
                a,
                b,
                Want::F32,
                None,
            )
        };
        let mat_t = |core: &mut EngineCore, name: &str, a: i64, b: i64| -> Result<Dev> {
            core.upload(
                core.tensor(Some(il), name, None),
                &format!("blk.{il}.{name}"),
                a,
                b,
                Want::AnyMat,
                None,
            )
        };

        let mut blk = Block::default();
        blk.ratio = ratio;
        blk.rope = if ratio != 0 {
            self.rope_comp
        } else {
            self.rope_raw
        };

        core.layers[il].fixed = true;
        core.layers[il].attn_norm = f32_t(core, "attn_norm.weight", n_embd, 1)?;
        core.layers[il].ffn_norm = f32_t(core, "ffn_norm.weight", n_embd, 1)?;

        blk.hc_attn_fn = f32_t(core, "hc_attn_fn.weight", (K_HC as i64) * n_embd, n_mix)?;
        blk.hc_attn_scale = f32_t(core, "hc_attn_scale.weight", 3, 1)?;
        blk.hc_attn_base = f32_t(core, "hc_attn_base.weight", n_mix, 1)?;
        blk.hc_ffn_fn = f32_t(core, "hc_ffn_fn.weight", (K_HC as i64) * n_embd, n_mix)?;
        blk.hc_ffn_scale = f32_t(core, "hc_ffn_scale.weight", 3, 1)?;
        blk.hc_ffn_base = f32_t(core, "hc_ffn_base.weight", n_mix, 1)?;

        blk.q_a = mat_t(core, "attn_q_a.weight", n_embd, self.q_rank as i64)?;
        blk.q_a_norm = f32_t(core, "attn_q_a_norm.weight", self.q_rank as i64, 1)?;
        blk.q_b = mat_t(
            core,
            "attn_q_b.weight",
            self.q_rank as i64,
            (self.n_head as i64) * (self.head_dim as i64),
        )?;
        blk.wkv = mat_t(core, "attn_kv.weight", n_embd, self.head_dim as i64)?;
        blk.kv_norm = f32_t(core, "attn_kv_a_norm.weight", self.head_dim as i64, 1)?;
        blk.wo_a = mat_t(
            core,
            "attn_output_a.weight",
            (self.n_head as i64) * (self.head_dim as i64) / (self.o_groups as i64),
            (self.o_groups as i64) * (self.o_rank as i64),
        )?;
        blk.wo_b = mat_t(
            core,
            "attn_output_b.weight",
            (self.o_groups as i64) * (self.o_rank as i64),
            n_embd,
        )?;
        blk.sinks = f32_t(core, "attn_sinks.weight", self.n_head as i64, 1)?;

        let squeeze_of = |core: &mut EngineCore,
                          kv: &str,
                          gate: &str,
                          ape: &str,
                          norm: &str,
                          dim: i32|
         -> Result<Squeeze> {
            let width = if ratio == 4 { 2 * dim } else { dim };
            Ok(Squeeze {
                dim,
                width,
                wkv: mat_t(core, kv, n_embd, width as i64)?,
                wgate: mat_t(core, gate, n_embd, width as i64)?,
                ape: f32_t(core, ape, width as i64, ratio as i64)?,
                norm: f32_t(core, norm, dim as i64, 1)?,
                kv: 0,
                score: 0,
            })
        };

        if ratio != 0 {
            blk.comp = squeeze_of(
                core,
                "attn_compressor_kv.weight",
                "attn_compressor_gate.weight",
                "attn_compressor_ape.weight",
                "attn_compressor_norm.weight",
                self.head_dim,
            )?;
        }
        if ratio == 4 {
            blk.idx = squeeze_of(
                core,
                "indexer_compressor_kv.weight",
                "indexer_compressor_gate.weight",
                "indexer_compressor_ape.weight",
                "indexer_compressor_norm.weight",
                self.idx_dim,
            )?;
            blk.idx_q_b = mat_t(
                core,
                "indexer.attn_q_b.weight",
                self.q_rank as i64,
                (self.idx_heads as i64) * (self.idx_dim as i64),
            )?;
            blk.idx_proj = mat_t(core, "indexer.proj.weight", n_embd, self.idx_heads as i64)?;
        }

        core.load_moe(il, true)?;

        blk.probs_b = vec![0.0; core.n_expert];
        if let Some(bias_tr) = core.tensor(Some(il), "exp_probs_b.bias", None) {
            if bias_tr.dtype_id() != K_TYPE_F32 || bias_tr.elements() as usize != core.n_expert {
                bail!(
                    "{} is {}, expected F32 [{}]",
                    bias_tr.name(),
                    shape_of(&bias_tr.info),
                    core.n_expert
                );
            }
            let raw = core.tensor_data(&bias_tr)?;
            for (dst, chunk) in blk.probs_b.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            blk.probs_b_dev = core.upload(
                Some(bias_tr),
                &format!("blk.{il}.exp_probs_b.bias"),
                core.n_expert as i64,
                1,
                Want::F32,
                None,
            )?;
        }

        if (il as i32) < self.hash_layers {
            let t = core
                .tensor(Some(il), "ffn_gate_tid2eid.weight", None)
                .ok_or_else(|| {
                    anyhow!(
                        "blk.{il}.ffn_gate_tid2eid.weight is missing, expected I32 [{}, {}]",
                        core.n_used,
                        core.n_vocab
                    )
                })?;
            if t.dtype_id() != K_TYPE_I32
                || t.shape().len() != 2
                || t.shape()[0] as usize != core.n_used
                || (t.shape()[1] as usize) < core.n_vocab
            {
                bail!(
                    "blk.{il}.ffn_gate_tid2eid.weight is {}, expected I32 [{}, {}]",
                    shape_of(&t.info),
                    core.n_used,
                    core.n_vocab
                );
            }
            let raw = core.tensor_data(&t)?;
            let need_len = core.n_used * core.n_vocab;
            blk.by_token.resize(need_len, 0);
            for (dst, chunk) in blk
                .by_token
                .iter_mut()
                .zip(raw[..need_len * size_of::<i32>()].chunks_exact(4))
            {
                let e = i32::from_le_bytes(chunk.try_into().unwrap());
                if e < 0 || e >= core.n_expert as i32 {
                    bail!("{} names an expert the layer has not", t.name());
                }
                *dst = e;
            }
        }

        if il == core.n_layer - 1 {
            let top = |core: &mut EngineCore, name: &str, a: i64, b: i64| -> Result<Dev> {
                core.upload(core.tensor(None, name, None), name, a, b, Want::F32, None)
            };
            self.hc_head_fn = top(core, "output_hc_fn.weight", (K_HC as i64) * n_embd, K_HC as i64)?;
            self.hc_head_scale = top(core, "output_hc_scale.weight", 1, 1)?;
            self.hc_head_base = top(core, "output_hc_base.weight", K_HC as i64, 1)?;
        }

        self.blocks[il] = blk;
        Ok(())
    }

    fn recurrent_floats(&self) -> usize {
        0
    }

    fn extra_bytes(&self, _core: &EngineCore) -> usize {
        self.blocks.iter().map(|b| self.layer_extra(b)).sum()
    }

    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()> {
        self.raw_ring = core.opt.max_context.min(self.window + core.rows as i32);
        let head_dim = self.head_dim as usize;
        let idx_dim = self.idx_dim as usize;
        for il in 0..self.blocks.len() {
            if !core.runs(il) {
                continue;
            }
            let ratio = self.blocks[il].ratio;
            self.blocks[il].raw = core.seq_alloc(
                (self.raw_ring as usize) * head_dim * size_of::<u16>(),
                "the attention cache",
            )?;
            if ratio == 0 {
                continue;
            }
            let ring = (core.rows as i32) + (if ratio == 4 { 2 } else { 1 }) * ratio;
            self.blocks[il].ring = ring;
            if self.blocks[il].comp.dim != 0 {
                let bytes = (ring as usize)
                    * (self.blocks[il].comp.width as usize)
                    * size_of::<f32>();
                self.blocks[il].comp.kv = core.seq_alloc(bytes, "the compressor's rows")?;
                self.blocks[il].comp.score = core.seq_alloc(bytes, "the compressor's rows")?;
            }
            if self.blocks[il].idx.dim != 0 {
                let bytes =
                    (ring as usize) * (self.blocks[il].idx.width as usize) * size_of::<f32>();
                self.blocks[il].idx.kv = core.seq_alloc(bytes, "the compressor's rows")?;
                self.blocks[il].idx.score = core.seq_alloc(bytes, "the compressor's rows")?;
            }
            self.blocks[il].rows = core.kv_alloc(head_dim * size_of::<u16>(), ratio)?;
            if ratio == 4 {
                self.blocks[il].keys = core.kv_alloc(idx_dim * size_of::<u16>(), 4)?;
            }
        }
        self.score_stride = core.opt.max_context / 4 + 1;
        self.score_rows = (K_SCORE_BYTES / ((self.score_stride as usize) * size_of::<f32>()))
            .clamp(1, core.rows) as i32;
        if self.sel == 0 {
            self.sel = core.dmalloc(
                core.rows * (self.idx_top_k as usize) * size_of::<i32>(),
                "scratch",
            )?;
        }
        Ok(())
    }

    fn card_row_bytes(&self, _core: &EngineCore) -> usize {
        let mut bytes = 0usize;
        for b in &self.blocks {
            if b.raw == 0 || b.ratio == 0 {
                continue;
            }
            bytes += (self.head_dim as usize) * size_of::<u16>();
            if b.ratio == 4 {
                bytes += (self.idx_dim as usize) * size_of::<u16>();
            }
        }
        bytes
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
        let need = (n as usize) * self.card_row_bytes(core);
        if dst.len() < need {
            bail!(
                "save_rows: dst buffer too small ({} < {})",
                dst.len(),
                need
            );
        }
        unsafe { stream_synchronize(core.st)? };
        let mut dst_off = 0usize;
        for b in &self.blocks {
            if b.raw == 0 || b.ratio == 0 || n == 0 {
                continue;
            }
            let r = b.ratio as i64;
            let b0 = (first + r) / r - 1;
            let b1 = (first + n) / r;
            for (cache, width) in [(b.rows, self.head_dim), (b.keys, self.idx_dim)] {
                if cache == 0 {
                    continue;
                }
                let key = (width as usize) * size_of::<u16>();
                let span = (n as usize) * key;
                dst[dst_off..dst_off + span].fill(0);
                if b1 > b0 {
                    let off_rows = (b0 * r + r - 1 - first) as usize;
                    unsafe {
                        ck(
                            cudaMemcpy2D(
                                dst.as_mut_ptr().add(dst_off + off_rows * key).cast(),
                                (r as usize) * key,
                                (cache + ((b0 as usize) * key) as u64) as *const c_void,
                                key,
                                key,
                                (b1 - b0) as usize,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                            ),
                            "save rows",
                        )?;
                    }
                }
                dst_off += span;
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
        let need = (count as usize) * self.card_row_bytes(core);
        if src.len() < need {
            bail!(
                "load_rows: src buffer too small ({} < {})",
                src.len(),
                need
            );
        }
        core.cover(first + n)?;
        unsafe { stream_synchronize(core.st)? };
        let mut src_off = 0usize;
        for b in &self.blocks {
            if b.raw == 0 || b.ratio == 0 {
                continue;
            }
            let r = b.ratio as i64;
            let b0 = (first + r) / r - 1;
            let b1 = (first + n) / r;
            for (cache, width) in [(b.rows, self.head_dim), (b.keys, self.idx_dim)] {
                if cache == 0 {
                    continue;
                }
                let key = (width as usize) * size_of::<u16>();
                if b1 > b0 {
                    let off_rows = (b0 * r + r - 1 - from) as usize;
                    unsafe {
                        ck(
                            cudaMemcpy2D(
                                (cache + ((b0 as usize) * key) as u64) as *mut c_void,
                                key,
                                src.as_ptr().add(src_off + off_rows * key).cast(),
                                (r as usize) * key,
                                key,
                                (b1 - b0) as usize,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                            ),
                            "load rows",
                        )?;
                    }
                }
                src_off += (count as usize) * key;
            }
        }
        Ok(())
    }

    fn save_layer(
        &self,
        core: &mut EngineCore,
        il: usize,
        pos: i64,
        dst: &mut [u8],
    ) -> Result<()> {
        let mut off = core.state_n * size_of::<f32>();
        for j in 0..il {
            off += self.layer_extra(&self.blocks[j]);
        }
        let b = &self.blocks[il];
        if b.raw == 0 {
            return Ok(());
        }
        let extra = self.layer_extra(b);
        if off + extra > dst.len() {
            bail!(
                "save_state: destination buffer too small ({} < {})",
                dst.len(),
                off + extra
            );
        }
        let dst_layer = &mut dst[off..off + extra];
        dst_layer.fill(0);

        let raw_row = (self.head_dim as usize) * size_of::<u16>();
        let mut at_off = 0usize;
        ring_runs(pos, self.window, self.raw_ring, |slot, at, m| {
            unsafe {
                memcpy_d2h_sync_raw(
                    dst_layer.as_mut_ptr().add(at_off + slot * raw_row),
                    b.raw + (at * raw_row) as u64,
                    m * raw_row,
                )?;
            }
            Ok(())
        })?;
        at_off += (self.window as usize) * raw_row;

        let keep = Self::keep_rows(b.ratio);
        for s in [&b.comp, &b.idx] {
            if s.dim == 0 {
                continue;
            }
            let row = (s.width as usize) * size_of::<f32>();
            for ring in [s.kv, s.score] {
                ring_runs(pos, keep, b.ring, |slot, at, m| {
                    unsafe {
                        memcpy_d2h_sync_raw(
                            dst_layer.as_mut_ptr().add(at_off + slot * row),
                            ring + (at * row) as u64,
                            m * row,
                        )?;
                    }
                    Ok(())
                })?;
                at_off += (keep as usize) * row;
            }
        }
        Ok(())
    }

    fn load_extra(&mut self, core: &mut EngineCore, src: &[u8], pos: i64) -> Result<()> {
        let need = self.extra_bytes(core);
        if src.len() < need {
            bail!(
                "load_state: source buffer too small ({} < {})",
                src.len(),
                need
            );
        }
        let raw_row = (self.head_dim as usize) * size_of::<u16>();
        let mut src_off = 0usize;
        for b in &self.blocks {
            if b.raw == 0 {
                continue;
            }
            ring_runs(pos, self.window, self.raw_ring, |slot, at, m| {
                unsafe {
                    memcpy_h2d_sync_raw(
                        b.raw + (at * raw_row) as u64,
                        src.as_ptr().add(src_off + slot * raw_row),
                        m * raw_row,
                    )?;
                }
                Ok(())
            })?;
            src_off += (self.window as usize) * raw_row;

            let keep = Self::keep_rows(b.ratio);
            for s in [&b.comp, &b.idx] {
                if s.dim == 0 {
                    continue;
                }
                let row = (s.width as usize) * size_of::<f32>();
                for ring in [s.kv, s.score] {
                    ring_runs(pos, keep, b.ring, |slot, at, m| {
                        unsafe {
                            memcpy_h2d_sync_raw(
                                ring + (at * row) as u64,
                                src.as_ptr().add(src_off + slot * row),
                                m * row,
                            )?;
                        }
                        Ok(())
                    })?;
                    src_off += (keep as usize) * row;
                }
            }
        }
        Ok(())
    }

    fn assign_scratch(&mut self, core: &mut EngineCore) {
        let n = core.rows;
        let heads = n * (self.n_head as usize) * (self.head_dim as usize);
        self.mix = core.fbuf(n * (K_HC * (2 + K_HC) + 1));
        self.hcw = core.fbuf(n * (K_HC + K_HC * K_HC));
        self.t1 = core.fbuf(n * (self.q_rank as usize));
        self.qr = core.fbuf(n * (self.q_rank as usize));
        self.q = core.fbuf(heads);
        self.kv = core.fbuf(n * (self.head_dim as usize));
        self.att = core.fbuf(heads);
        self.oa = core.fbuf(n * (self.o_groups as usize) * (self.o_rank as usize));
        self.ob = core.fbuf(n * (self.o_groups as usize) * (self.o_rank as usize));
        self.ckv = core.fbuf(n * 2 * (self.head_dim as usize));
        self.cscore = core.fbuf(n * 2 * (self.head_dim as usize));
        self.iq = core.fbuf(n * (self.idx_heads as usize) * (self.idx_dim as usize));
        self.iw = core.fbuf(n * (self.idx_heads as usize));
        self.score = core.fbuf((self.score_rows as usize) * (self.score_stride as usize));
    }

    fn widest(&self) -> usize {
        [
            self.q_rank,
            self.o_groups * self.o_rank,
            self.n_head * self.head_dim / self.o_groups.max(1),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
        .max(0) as usize
    }

    fn streams(&self) -> usize {
        K_HC
    }

    fn shift_rows(&mut self, core: &mut EngineCore, by: isize) {
        core.shift_rows(by);
        self.hcw = shift_dev_ptr(self.hcw, by * ((K_HC + K_HC * K_HC) as isize));
    }

    fn layer_head(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (
            hc_attn_fn,
            hc_attn_scale,
            hc_attn_base,
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
        ) = {
            let b = &self.blocks[il];
            (
                b.hc_attn_fn,
                b.hc_attn_scale,
                b.hc_attn_base,
                b.hc_ffn_fn,
                b.hc_ffn_scale,
                b.hc_ffn_base,
            )
        };
        let attn_norm_p = core.layers[il].attn_norm.p;
        let ffn_norm_p = core.layers[il].ffn_norm.p;

        check_rc(
            unsafe {
                strata_hc_pre(
                    core.r as *const f32,
                    hc_attn_fn.p as *const f32,
                    hc_attn_scale.p as *const f32,
                    hc_attn_base.p as *const f32,
                    self.mix as *mut f32,
                    self.hcw as *mut f32,
                    core.cur as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    self.hc_eps,
                    self.sinkhorn,
                    core.st,
                )
            },
            "strata_hc_pre(attn)",
        )?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.cur as *const f32,
                    attn_norm_p as *const f32,
                    core.xn as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(attn_in)",
        )?;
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
            "strata_native_quantize_q8_1(attn_in)",
        )?;
        core.dbg("attn_in", il as isize, core.xn, core.n_embd);
        self.attention(core, il, core.pos, n)?;
        core.dbg("attn", il as isize, core.ao, core.n_embd);
        check_rc(
            unsafe {
                strata_hc_post(
                    core.ao as *const f32,
                    self.hcw as *const f32,
                    core.r as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.st,
                )
            },
            "strata_hc_post(attn)",
        )?;

        check_rc(
            unsafe {
                strata_hc_pre(
                    core.r as *const f32,
                    hc_ffn_fn.p as *const f32,
                    hc_ffn_scale.p as *const f32,
                    hc_ffn_base.p as *const f32,
                    self.mix as *mut f32,
                    self.hcw as *mut f32,
                    core.cur as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    self.hc_eps,
                    self.sinkhorn,
                    core.st,
                )
            },
            "strata_hc_pre(ffn)",
        )?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.cur as *const f32,
                    ffn_norm_p as *const f32,
                    core.xn as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(ffn_in)",
        )?;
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
            "strata_native_quantize_q8_1(ffn_in)",
        )?;
        core.dbg("ffn_in", il as isize, core.xn, core.n_embd);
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
        check_rc(
            unsafe {
                strata_hc_post(
                    core.fo as *const f32,
                    self.hcw as *const f32,
                    core.r as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.st,
                )
            },
            "strata_hc_post(layer_tail)",
        )?;
        Ok(())
    }

    fn output_rows(
        &mut self,
        core: &mut EngineCore,
        first: usize,
        rows: usize,
        h: u64,
    ) -> Result<()> {
        let r_ptr = shift_dev_ptr(core.r, (first * K_HC * core.n_embd) as isize);
        check_rc(
            unsafe {
                strata_hc_head(
                    r_ptr as *const f32,
                    self.hc_head_fn.p as *const f32,
                    self.hc_head_scale.p as *const f32,
                    self.hc_head_base.p as *const f32,
                    self.mix as *mut f32,
                    core.cur as *mut f32,
                    core.n_embd as i32,
                    rows as i32,
                    core.rms_eps,
                    self.hc_eps,
                    core.st,
                )
            },
            "strata_hc_head",
        )?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.cur as *const f32,
                    core.out_norm.p as *const f32,
                    h as *mut f32,
                    core.n_embd as i32,
                    rows as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(output_rows)",
        )?;
        Ok(())
    }

    fn route(
        &self,
        core: &EngineCore,
        il: usize,
        logits: &[f32],
        token: i32,
        ids: &mut [i32],
        w: &mut [f32],
        tmp: &mut [f32],
    ) {
        let b = &self.blocks[il];
        let n_expert = core.n_expert;
        let n_used = core.n_used;
        let (probs, pick) = tmp.split_at_mut(n_expert);
        for e in 0..n_expert {
            let x = logits[e];
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            probs[e] = sp.sqrt();
        }
        let mut sum = 0.0f32;
        if !b.by_token.is_empty() && token >= 0 && (token as usize) < core.n_vocab {
            let base = (token as usize) * n_used;
            for k in 0..n_used {
                let eid = b.by_token[base + k];
                ids[k] = eid;
                w[k] = probs[eid as usize];
                sum += w[k];
            }
        } else {
            for e in 0..n_expert {
                pick[e] = probs[e] + b.probs_b[e];
            }
            for k in 0..n_used {
                let mut best = 0usize;
                for e in 1..n_expert {
                    if pick[e] > pick[best] {
                        best = e;
                    }
                }
                pick[best] = f32::NEG_INFINITY;
                ids[k] = best as i32;
                w[k] = probs[best];
                sum += w[k];
            }
        }
        let denom = if self.w_norm {
            sum.max(K_MIN_WEIGHT_SUM)
        } else {
            1.0
        };
        for k in 0..n_used {
            w[k] /= denom;
            if self.w_scale != 0.0 {
                w[k] *= self.w_scale;
            }
        }
    }

    fn route_card(
        &mut self,
        core: &mut EngineCore,
        il: usize,
        n: usize,
        ids: u64,
        w: u64,
    ) -> Result<bool> {
        let b = &self.blocks[il];
        if !b.by_token.is_empty() {
            return Ok(false);
        }
        check_rc(
            unsafe {
                strata_route_rows(
                    core.rl as *const f32,
                    core.n_expert as i32,
                    core.n_used as i32,
                    n as i32,
                    2,
                    1.0,
                    b.probs_b_dev.p as *const f32,
                    ptr::null(),
                    i32::from(self.w_norm),
                    self.w_scale,
                    ids as *mut i32,
                    w as *mut f32,
                    core.st,
                )
            },
            "strata_route_rows(deepseek4)",
        )?;
        Ok(true)
    }

    fn moe_shared(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (sh_gate, sh_up, sh_down) = {
            let l = &core.layers[il];
            (l.sh_gate, l.sh_up, l.sh_down)
        };
        core.lin(&sh_gate, core.xn, core.g, n, core.xq, 0, false)?;
        core.lin(&sh_up, core.xn, core.u, n, core.xq, 0, false)?;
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
            "strata_swiglu_clamp(moe_shared)",
        )?;
        core.lin(&sh_down, core.h, core.fo, n, 0, 0, false)
    }

    fn head_key(&self, core: &EngineCore, il: usize, n: usize) -> usize {
        if self.blocks[il].ratio != 0 {
            core.room_key(n)
        } else {
            0
        }
    }

    fn batch_heads(&self) -> bool {
        true
    }
}
