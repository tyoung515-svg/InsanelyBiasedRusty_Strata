//! Qwen3.5 and Qwen3.6 MoE (`"qwen35moe"`) architecture implementation.
//!
//! Single residual stream. Three layers in four use Gated DeltaNet (GDN) recurrent attention
//! (`conv4_silu` + `gdn_step` with SiLU output gate); the fourth uses full GQA attention over the
//! KV cache with per-head RMS norm, 3-axis IMRoPE (`sees() == true`), and a sigmoid output gate.
//! Every layer's FFN uses routed experts with a sigmoid-gated shared expert. Supports all 4 KV
//! formats (`Fp16`, `Q8_0`, `Q4_0`, `IQ4_NL`) and an optional embedded MTP attention draft block.

use std::ffi::c_void;
use std::mem::size_of;

use anyhow::{anyhow, bail, Result};
use strata_cuda::runtime::{memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, stream_synchronize};
use strata_gguf::MetaValue;
use strata_ple::Want;

use crate::arch::ArchModel;
use crate::core::{Dev, EngineCore, KvFmt, K_STAGE_ROWS};
use crate::kernels::{
    check_rc, strata_attend, strata_attend_batch, strata_axpy, strata_conv4_silu, strata_copy2,
    strata_gdn_step, strata_head_norm_rope, strata_mul_sigmoid, strata_native_quantize_q8_1,
    strata_rms_norm, strata_route_rows, strata_store_f16, strata_store_f16_at, strata_store_kv_q,
    strata_store_kv_q_at, strata_swiglu_clamp, StrataKvq8,
};

const K_CONV: usize = 4;
const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;
const K_SCORE_FLOATS: usize = 16usize << 20;
const K_Q8_WORK_ROWS: usize = 2048;

#[inline]
fn off_f32(addr: u64, floats: usize) -> u64 {
    if addr == 0 {
        0
    } else {
        addr + (floats * size_of::<f32>()) as u64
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
fn seq_state_safe(core: &EngineCore, s: usize, p: u64) -> u64 {
    if p == 0 || s == core.bound {
        p
    } else {
        core.seq_state(s, p)
    }
}

#[inline]
fn seq_buf_safe(core: &EngineCore, s: usize, p: u64) -> u64 {
    if p == 0 || s == core.bound {
        p
    } else {
        core.seq_buf(s, p)
    }
}

#[derive(Default)]
struct Block {
    gdn: bool,
    wo: Dev,

    // Gated DeltaNet
    wqkv: Dev,
    wz: Dev,
    conv: Dev,
    dt: Dev,
    a: Dev,
    alpha: Dev,
    beta: Dev,
    o_norm: Dev,
    past: u64, // 3 * conv_dim floats in core.state
    s: u64,    // v_heads * s_dim * s_dim floats in core.state

    // Full GQA attention
    wq: Dev,
    wk: Dev,
    wv: Dev,
    q_norm: Dev,
    k_norm: Dev,
    keys: u64,     // max_context * n_kv * head_dim, fp16
    vals: u64,     // max_context * n_kv * head_dim, fp16
    k_codes: u64,  // quantized KV cache codes
    k_scales: u64, // quantized KV cache fp16 scales
    v_codes: u64,
    v_scales: u64,

    // Shared expert gate
    sh_gate_inp: Dev,
}

/// Qwen3.5 / Qwen3.6 MoE (`"qwen35moe"`) architecture state.
pub struct Qwen35 {
    blocks: Vec<Block>,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_rot: usize,
    theta_scale: f32,
    sections: usize,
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
    n_gdn: usize,
    n_attn: usize,
    chunk: usize,

    // Device scratch
    proj: u64,
    qkv: u64,
    z: u64,
    alpha: u64,
    beta: u64,
    gated: u64,
    qg: u64,
    q: u64,
    kraw: u64,
    k: u64,
    v: u64,
    att: u64,
    score: u64,
    sg: u64,
    awork: u64,
    q8w: u64,
    work_halves: usize,
}

impl Default for Qwen35 {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen35 {
    pub fn new() -> Self {
        Self {
            blocks: Vec::new(),
            n_head: 0,
            n_kv: 0,
            head_dim: 0,
            n_rot: 0,
            theta_scale: 0.0,
            sections: 1,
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
            n_gdn: 0,
            n_attn: 0,
            chunk: 1,
            proj: 0,
            qkv: 0,
            z: 0,
            alpha: 0,
            beta: 0,
            gated: 0,
            qg: 0,
            q: 0,
            kraw: 0,
            k: 0,
            v: 0,
            att: 0,
            score: 0,
            sg: 0,
            awork: 0,
            q8w: 0,
            work_halves: 0,
        }
    }

    pub fn n_head(&self) -> usize {
        self.n_head
    }

    pub fn n_kv(&self) -> usize {
        self.n_kv
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn n_rot(&self) -> usize {
        self.n_rot
    }

    pub fn sections(&self) -> usize {
        self.sections
    }

    pub fn theta_scale(&self) -> f32 {
        self.theta_scale
    }

    pub fn s_dim(&self) -> usize {
        self.s_dim
    }

    pub fn k_heads(&self) -> usize {
        self.k_heads
    }

    pub fn v_heads(&self) -> usize {
        self.v_heads
    }

    pub fn d_inner(&self) -> usize {
        self.d_inner
    }

    pub fn conv_dim(&self) -> usize {
        self.conv_dim
    }

    pub fn n_gdn(&self) -> usize {
        self.n_gdn
    }

    pub fn n_attn(&self) -> usize {
        self.n_attn
    }

    pub fn is_gdn(&self, il: usize) -> bool {
        self.blocks.get(il).map_or(false, |b| b.gdn)
    }

    #[doc(hidden)]
    pub fn init_cpu_blocks_for_test(&mut self, core: &EngineCore) {
        let n_all = core.n_layer + usize::from(core.block_layer);
        self.blocks.clear();
        self.blocks.resize_with(n_all, Block::default);
        self.n_gdn = 0;
        self.n_attn = 0;
        for il in 0..n_all {
            if !core.runs(il) {
                continue;
            }
            let gdn = core.tensor(Some(il), "attn_qkv.weight", None).is_some();
            self.blocks[il].gdn = gdn;
            if gdn {
                self.n_gdn += 1;
            } else {
                self.n_attn += 1;
            }
        }
    }

    /// Computes 3-axis IMRoPE `(t, h, w)` coordinates for sequence row `row`, matching
    /// `llama.cpp`'s `mtmd` counting.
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
            if self.h_axes.len() < n * 3 {
                self.h_axes.resize(n * 3, 0);
            }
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
                    n * 3 * size_of::<i32>(),
                )?;
            }
            self.axes_pos = pos;
            self.axes_n = n;
            self.axes_set = core.images_set;
        }
        Ok((first, self.axes as *const i32))
    }

    fn gdn(&self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (wqkv, wz, alpha, beta, conv, dt, a, o_norm, wo, past, s) = {
            let b = &self.blocks[il];
            (
                b.wqkv, b.wz, b.alpha, b.beta, b.conv, b.dt, b.a, b.o_norm, b.wo, b.past, b.s,
            )
        };

        core.lin(&wqkv, core.xn, self.proj, n, core.xq, 0, false)?;
        core.lin(&wz, core.xn, self.z, n, core.xq, 0, false)?;
        core.lin(&alpha, core.xn, self.alpha, n, core.xq, 0, false)?;
        core.lin(&beta, core.xn, self.beta, n, core.xq, 0, false)?;

        if let Some(rows_of) = core.rows_of.as_deref() {
            for (i, r) in rows_of.iter().take(n).enumerate() {
                let c = i * self.conv_dim;
                let h = i * self.v_heads;
                let d = i * self.d_inner;
                let seq_past = seq_state_safe(core, r.seq, past);
                let seq_s = seq_state_safe(core, r.seq, s);
                check_rc(
                    unsafe {
                        strata_conv4_silu(
                            off_f32(self.proj, c) as *const f32,
                            seq_past as *mut f32,
                            conv.p as *const f32,
                            off_f32(self.qkv, c) as *mut f32,
                            self.conv_dim as i32,
                            1,
                            core.st,
                            std::ptr::null_mut(),
                            0,
                            0,
                        )
                    },
                    "strata_conv4_silu(qwen35_step)",
                )?;
                check_rc(
                    unsafe {
                        strata_gdn_step(
                            off_f32(self.qkv, c) as *mut f32,
                            off_f32(self.alpha, h) as *mut f32,
                            off_f32(self.beta, h) as *mut f32,
                            dt.p as *const f32,
                            a.p as *const f32,
                            seq_s as *mut f32,
                            off_f32(self.z, d) as *const f32,
                            o_norm.p as *const f32,
                            off_f32(self.gated, d) as *mut f32,
                            self.s_dim as i32,
                            self.v_heads as i32,
                            self.k_heads as i32,
                            1,
                            core.rms_eps,
                            core.st,
                            std::ptr::null_mut(),
                            0,
                            0,
                            0,
                        )
                    },
                    "strata_gdn_step(qwen35_step)",
                )?;
            }
        } else {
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
                "strata_conv4_silu(qwen35)",
            )?;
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
                        0,
                    )
                },
                "strata_gdn_step(qwen35)",
            )?;
        }
        core.lin(&wo, self.gated, core.ao, n, 0, 0, false)
    }

    fn attn_store(&mut self, core: &mut EngineCore, il: usize, pos: i64, n: usize) -> Result<()> {
        let (wk, wv, k_norm, keys, vals, k_codes, k_scales, v_codes, v_scales) = {
            let b = &self.blocks[il];
            (
                b.wk, b.wv, b.k_norm, b.keys, b.vals, b.k_codes, b.k_scales, b.v_codes, b.v_scales,
            )
        };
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

        core.lin(&wk, core.xn, self.kraw, n, core.xq, 0, false)?;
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
            "strata_head_norm_rope(qwen35_k)",
        )?;
        core.lin(&wv, core.xn, self.v, n, core.xq, 0, false)?;

        let n_kv_elems = (self.n_kv * self.head_dim) as i32;
        if core.opt.kv_format.is_quant() {
            let kkind = core.opt.kv_format.kind();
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
                    "strata_store_kv_q_at(qwen35_k)",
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
                    "strata_store_kv_q_at(qwen35_v)",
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
                    "strata_store_kv_q(qwen35_k)",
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
                    "strata_store_kv_q(qwen35_v)",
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
                "strata_store_f16_at(qwen35_k)",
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
                "strata_store_f16_at(qwen35_v)",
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
                "strata_store_f16(qwen35_k)",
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
                "strata_store_f16(qwen35_v)",
            )?;
        }
        Ok(())
    }

    fn attn(&mut self, core: &mut EngineCore, il: usize, pos: i64, n: usize) -> Result<()> {
        if core.rows_of.is_some() {
            return self.attn_rows(core, il, n);
        }
        let (wq, q_norm, wo, keys, vals, k_codes, k_scales, v_codes, v_scales) = {
            let b = &self.blocks[il];
            (
                b.wq, b.q_norm, b.wo, b.keys, b.vals, b.k_codes, b.k_scales, b.v_codes, b.v_scales,
            )
        };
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

        core.lin(&wq, core.xn, self.qg, n, core.xq, 0, false)?;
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
            "strata_head_norm_rope(qwen35_q)",
        )?;
        self.attn_store(core, il, pos, n)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let qkv = core.opt.kv_format.is_quant();
        let kkind = core.opt.kv_format.kind();
        let kq = if qkv {
            StrataKvq8 {
                codes: k_codes as *const i8,
                scales: k_scales as *const u16,
                kind: kkind,
                _pad: 0,
            }
        } else {
            StrataKvq8::default()
        };
        let vq = if qkv {
            StrataKvq8 {
                codes: v_codes as *const i8,
                scales: v_scales as *const u16,
                kind: kkind,
                _pad: 0,
            }
        } else {
            StrataKvq8::default()
        };
        let kc = if qkv {
            std::ptr::null()
        } else {
            keys as *const u16
        };
        let vc = if qkv {
            std::ptr::null()
        } else {
            vals as *const u16
        };

        if n >= K_STAGE_ROWS {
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
            let max_ctx = core.opt.max_context.max(0) as usize;
            check_rc(
                unsafe {
                    strata_attend_batch(
                        core.blas,
                        self.q as *const f32,
                        kc,
                        vc,
                        pos,
                        n as i32,
                        self.score as *mut f32,
                        self.chunk * self.n_head * max_ctx,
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
                "strata_attend_batch(qwen35)",
            )?;
        } else {
            let room = if !at.is_null() {
                core.room(n) as i32
            } else {
                0
            };
            check_rc(
                unsafe {
                    strata_attend(
                        self.q as *const f32,
                        kc,
                        vc,
                        pos,
                        n as i32,
                        self.score as *mut f32,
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
                "strata_attend(qwen35)",
            )?;
        }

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
            "strata_mul_sigmoid(qwen35_attn)",
        )?;
        core.lin(&wo, self.att, core.ao, n, 0, 0, false)
    }

    fn attn_rows(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (wq, wk, wv, q_norm, k_norm, wo, keys, vals, k_codes, k_scales, v_codes, v_scales) = {
            let b = &self.blocks[il];
            (
                b.wq, b.wk, b.wv, b.q_norm, b.k_norm, b.wo, b.keys, b.vals, b.k_codes, b.k_scales,
                b.v_codes, b.v_scales,
            )
        };
        let rows_of = core
            .rows_of
            .clone()
            .ok_or_else(|| anyhow!("qwen35::attn_rows called without rows_of"))?;
        let at = core.at_dev as *const i64;

        core.lin(&wq, core.xn, self.qg, n, core.xq, 0, false)?;
        core.lin(&wk, core.xn, self.kraw, n, core.xq, 0, false)?;
        core.lin(&wv, core.xn, self.v, n, core.xq, 0, false)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let qkv = core.opt.kv_format.is_quant();
        let kkind = core.opt.kv_format.kind();
        let kv = self.n_kv * self.head_dim;
        let hq = self.n_head * self.head_dim;

        for (i, r) in rows_of.iter().take(n).enumerate() {
            let ai = unsafe { at.add(2 * i) };
            let ai_rot = unsafe { ai.add(1) };
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        off_f32(self.qg, 2 * i * hq) as *const f32,
                        (2 * self.head_dim) as i32,
                        q_norm.p as *const f32,
                        off_f32(self.q, i * hq) as *mut f32,
                        self.head_dim as i32,
                        self.n_head as i32,
                        self.n_rot as i32,
                        self.theta_scale,
                        0,
                        1,
                        core.rms_eps,
                        core.st,
                        std::ptr::null(),
                        std::ptr::null(),
                        self.sections as i32,
                        ai_rot,
                    )
                },
                "strata_head_norm_rope(qwen35_rows_q)",
            )?;
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        off_f32(self.kraw, i * kv) as *const f32,
                        self.head_dim as i32,
                        k_norm.p as *const f32,
                        off_f32(self.k, i * kv) as *mut f32,
                        self.head_dim as i32,
                        self.n_kv as i32,
                        self.n_rot as i32,
                        self.theta_scale,
                        0,
                        1,
                        core.rms_eps,
                        core.st,
                        std::ptr::null(),
                        std::ptr::null(),
                        self.sections as i32,
                        ai_rot,
                    )
                },
                "strata_head_norm_rope(qwen35_rows_k)",
            )?;

            let mut kq = StrataKvq8::default();
            let mut vq = StrataKvq8::default();
            let mut kc: *const u16 = std::ptr::null();
            let mut vc: *const u16 = std::ptr::null();
            if qkv {
                let kc_seq = seq_buf_safe(core, r.seq, k_codes);
                let ks_seq = seq_buf_safe(core, r.seq, k_scales);
                let vc_seq = seq_buf_safe(core, r.seq, v_codes);
                let vs_seq = seq_buf_safe(core, r.seq, v_scales);
                kq = StrataKvq8 {
                    codes: kc_seq as *const i8,
                    scales: ks_seq as *const u16,
                    kind: kkind,
                    _pad: 0,
                };
                vq = StrataKvq8 {
                    codes: vc_seq as *const i8,
                    scales: vs_seq as *const u16,
                    kind: kkind,
                    _pad: 0,
                };
                check_rc(
                    unsafe {
                        strata_store_kv_q_at(
                            off_f32(self.k, i * kv) as *const f32,
                            kc_seq as *mut i8,
                            ks_seq as *mut u16,
                            kv as i32,
                            ai,
                            1,
                            0,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q_at(qwen35_rows_k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_kv_q_at(
                            off_f32(self.v, i * kv) as *const f32,
                            vc_seq as *mut i8,
                            vs_seq as *mut u16,
                            kv as i32,
                            ai,
                            1,
                            0,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q_at(qwen35_rows_v)",
                )?;
            } else {
                let k_seq = seq_buf_safe(core, r.seq, keys);
                let v_seq = seq_buf_safe(core, r.seq, vals);
                kc = k_seq as *const u16;
                vc = v_seq as *const u16;
                check_rc(
                    unsafe {
                        strata_store_f16_at(
                            off_f32(self.k, i * kv) as *const f32,
                            k_seq as *mut u16,
                            kv as i32,
                            ai,
                            1,
                            0,
                            core.st,
                        )
                    },
                    "strata_store_f16_at(qwen35_rows_k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_f16_at(
                            off_f32(self.v, i * kv) as *const f32,
                            v_seq as *mut u16,
                            kv as i32,
                            ai,
                            1,
                            0,
                            core.st,
                        )
                    },
                    "strata_store_f16_at(qwen35_rows_v)",
                )?;
            }

            let keep = core.pos;
            core.pos = r.pos;
            let sized = core.room(1);
            core.pos = keep;

            check_rc(
                unsafe {
                    strata_attend(
                        off_f32(self.q, i * hq) as *const f32,
                        kc,
                        vc,
                        r.pos,
                        1,
                        self.score as *mut f32,
                        self.chunk as i32,
                        off_f32(self.att, i * hq) as *mut f32,
                        self.head_dim as i32,
                        self.n_head as i32,
                        self.n_kv as i32,
                        scale,
                        core.st,
                        0,
                        0,
                        0,
                        ai,
                        sized as i32,
                        0,
                        &kq,
                        &vq,
                    )
                },
                "strata_attend(qwen35_rows)",
            )?;
        }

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
            "strata_mul_sigmoid(qwen35_rows)",
        )?;
        core.lin(&wo, self.att, core.ao, n, 0, 0, false)
    }
}

impl ArchModel for Qwen35 {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()> {
        core.load_shape()?;
        core.guess_vocab_cached = self.guess_vocab();

        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("unsupported model: {what}");
            }
            Ok(())
        };

        let n_head = core.shape_i("attention.head_count")?;
        let n_kv = core.shape_i("attention.head_count_kv")?;
        let head_dim = core.shape_i("attention.key_length")?;
        let kv_elems_i64 = (n_kv as i64) * (head_dim as i64);
        if core.opt.kv_format.is_quant() && kv_elems_i64 % 32 != 0 {
            bail!(
                "--kv quantized formats need n_kv*head_dim to be a multiple of 32; this model has {kv_elems_i64}"
            );
        }
        let n_rot = core
            .meta_in(false, "rope.dimension_count")
            .and_then(meta_as_i64)
            .unwrap_or(head_dim as i64);

        let s_dim = core.shape_i("ssm.state_size")? as i64;
        let k_heads = core.shape_i("ssm.group_count")? as i64;
        let v_heads = core.shape_i("ssm.time_step_rank")? as i64;
        let d_inner = core.shape_i("ssm.inner_size")? as i64;
        let conv_dim = 2 * k_heads * s_dim + d_inner;

        need(
            n_kv > 0 && n_head > 0 && n_head % n_kv == 0 && n_head <= 256,
            "bad attention.head_count",
        )?;
        need(
            head_dim > 0 && core.shape_i("attention.value_length")? == head_dim,
            "the attention's keys and values differ in length",
        )?;
        need(
            n_rot > 0 && n_rot % 2 == 0 && n_rot <= head_dim as i64,
            "bad rope.dimension_count",
        )?;
        need(
            core.shape_i("ssm.conv_kernel")? == K_CONV as i32,
            "ssm.conv_kernel is not 4",
        )?;
        need(
            s_dim > 0 && s_dim % 32 == 0 && s_dim <= 256,
            "ssm.state_size is not a multiple of 32 up to 256",
        )?;
        need(
            k_heads > 0 && v_heads > 0 && v_heads % k_heads == 0 && d_inner == v_heads * s_dim,
            "bad ssm head counts",
        )?;

        let sec = core.meta_in(false, "rope.dimension_sections");
        let Some(MetaValue::Array(items)) = sec else {
            bail!("unsupported model: no rope.dimension_sections");
        };
        need(items.len() >= 3, "no rope.dimension_sections")?;
        let mut sections = [0i64; 4];
        let mut covered = 0i64;
        for (i, item) in items.iter().take(4).enumerate() {
            let v = meta_as_i64(item)
                .ok_or_else(|| anyhow!("unsupported model: bad rope.dimension_sections"))?;
            sections[i] = v;
            covered += v;
        }
        need(covered > 0, "empty rope.dimension_sections")?;
        for pair in 0..(n_rot / 2) {
            let s = pair % covered;
            need(
                s < 3 * sections[(s % 3) as usize],
                "the rotary embedding leaves pairs to an axis text has no position on",
            )?;
        }

        self.n_head = n_head as usize;
        self.n_kv = n_kv as usize;
        self.head_dim = head_dim as usize;
        self.n_rot = n_rot as usize;
        self.s_dim = s_dim as usize;
        self.k_heads = k_heads as usize;
        self.v_heads = v_heads as usize;
        self.d_inner = d_inner as usize;
        self.conv_dim = conv_dim as usize;
        self.sections = covered as usize;
        self.theta_scale = core
            .shape_f("rope.freq_base")?
            .powf(-2.0f32 / (self.n_rot as f32));

        // This architecture puts no limit on a SwiGLU's inputs.
        core.clamp_exp = vec![f32::INFINITY; core.n_layer + 1];
        core.clamp_shexp = core.clamp_exp.clone();
        Ok(())
    }

    fn begin_pass(&mut self) {
        self.blocks.clear();
        self.n_gdn = 0;
        self.n_attn = 0;
    }

    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()> {
        if self.blocks.len() < core.layers.len() {
            self.blocks.resize_with(core.layers.len(), Block::default);
        }

        let f32_t = |core: &mut EngineCore, name: &str, a: usize, b: usize| -> Result<Dev> {
            let t = core.tensor(Some(il), name, None);
            core.upload(t, &format!("blk.{il}.{name}"), a as i64, b as i64, Want::F32, None)
        };
        let mat_t = |core: &mut EngineCore, name: &str, a: usize, b: usize| -> Result<Dev> {
            let t = core.tensor(Some(il), name, None);
            core.upload(
                t,
                &format!("blk.{il}.{name}"),
                a as i64,
                b as i64,
                Want::AnyMat,
                None,
            )
        };

        let n_embd = core.n_embd;
        core.layers[il].attn_norm = f32_t(core, "attn_norm.weight", n_embd, 1)?;
        core.layers[il].ffn_norm = f32_t(core, "post_attention_norm.weight", n_embd, 1)?;
        core.layers[il].fixed = true;

        let gdn = core.tensor(Some(il), "attn_qkv.weight", None).is_some();
        if gdn {
            let wqkv = mat_t(core, "attn_qkv.weight", n_embd, self.conv_dim)?;
            let wz = mat_t(core, "attn_gate.weight", n_embd, self.d_inner)?;
            let conv = f32_t(core, "ssm_conv1d.weight", K_CONV, self.conv_dim)?;
            let dt = f32_t(core, "ssm_dt.bias", self.v_heads, 1)?;
            let a = f32_t(core, "ssm_a", self.v_heads, 1)?;
            let alpha = mat_t(core, "ssm_alpha.weight", n_embd, self.v_heads)?;
            let beta = mat_t(core, "ssm_beta.weight", n_embd, self.v_heads)?;
            let o_norm = f32_t(core, "ssm_norm.weight", self.s_dim, 1)?;
            let wo = mat_t(core, "ssm_out.weight", self.d_inner, n_embd)?;
            if core.runs(il) {
                self.n_gdn += 1;
            }
            let b = &mut self.blocks[il];
            b.gdn = true;
            b.wqkv = wqkv;
            b.wz = wz;
            b.conv = conv;
            b.dt = dt;
            b.a = a;
            b.alpha = alpha;
            b.beta = beta;
            b.o_norm = o_norm;
            b.wo = wo;
        } else {
            let wq = mat_t(core, "attn_q.weight", n_embd, 2 * self.n_head * self.head_dim)?;
            let wk = mat_t(core, "attn_k.weight", n_embd, self.n_kv * self.head_dim)?;
            let wv = mat_t(core, "attn_v.weight", n_embd, self.n_kv * self.head_dim)?;
            let q_norm = f32_t(core, "attn_q_norm.weight", self.head_dim, 1)?;
            let k_norm = f32_t(core, "attn_k_norm.weight", self.head_dim, 1)?;
            let wo = mat_t(core, "attn_output.weight", self.n_head * self.head_dim, n_embd)?;
            if core.runs(il) {
                self.n_attn += 1;
            }
            let b = &mut self.blocks[il];
            b.gdn = false;
            b.wq = wq;
            b.wk = wk;
            b.wv = wv;
            b.q_norm = q_norm;
            b.k_norm = k_norm;
            b.wo = wo;
        }

        core.load_moe(il, true)?;
        let sh_gate_inp = f32_t(core, "ffn_gate_inp_shexp.weight", n_embd, 1)?;
        self.blocks[il].sh_gate_inp = sh_gate_inp;
        Ok(())
    }

    fn check_draft_block(&self, core: &EngineCore) -> Result<()> {
        if self.blocks.get(core.n_layer).map_or(false, |b| b.gdn) {
            bail!(
                "the block that guesses ahead is not one this engine runs; --no-draft loads the model without it"
            );
        }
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
        self.n_gdn * (3 * self.conv_dim + self.v_heads * self.s_dim * self.s_dim)
    }

    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()> {
        let kv_elems = self.n_kv * self.head_dim;
        let scales_row = (kv_elems / 32) * size_of::<u16>();
        if core.opt.kv_format == KvFmt::Q8_0 && self.axes == 0 {
            let row_bytes = kv_elems + scales_row;
            eprintln!("strata-poly: q8_0 KV cache: {row_bytes} bytes a row");
        }
        let past_n = 3 * self.conv_dim;
        let s_n = self.v_heads * self.s_dim * self.s_dim;
        let row = kv_elems * size_of::<u16>();
        let qkv = core.opt.kv_format.is_quant();
        let codes_row = core.opt.kv_format.codes_bytes(kv_elems);

        let mut st = core.state;
        for il in 0..self.blocks.len() {
            if !core.runs(il) {
                continue;
            }
            let b = &mut self.blocks[il];
            if b.gdn {
                b.past = st;
                st += (past_n * size_of::<f32>()) as u64;
                b.s = st;
                st += (s_n * size_of::<f32>()) as u64;
            } else if qkv {
                b.k_codes = core.kv_alloc(codes_row, 1)?;
                b.k_scales = core.kv_alloc(scales_row, 1)?;
                b.v_codes = core.kv_alloc(codes_row, 1)?;
                b.v_scales = core.kv_alloc(scales_row, 1)?;
            } else {
                b.keys = core.kv_alloc(row, 1)?;
                b.vals = core.kv_alloc(row, 1)?;
            }
        }

        let max_ctx = core.opt.max_context.max(1) as usize;
        self.chunk = (K_SCORE_FLOATS / (self.n_head * max_ctx).max(1)).clamp(1, core.rows.max(1));
        if self.axes != 0 {
            return Ok(());
        }
        self.axes = core.dmalloc(core.rows * 3 * size_of::<i32>(), "a call's rotary positions")?;
        self.h_axes.resize(core.rows * 3, 0);
        Ok(())
    }

    fn card_row_bytes(&self, core: &EngineCore) -> usize {
        let kv_elems = self.n_kv * self.head_dim;
        if core.opt.kv_format.is_quant() {
            self.n_attn
                * 2
                * (core.opt.kv_format.codes_bytes(kv_elems) + (kv_elems / 32) * size_of::<u16>())
        } else {
            self.n_attn * 2 * kv_elems * size_of::<u16>()
        }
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
        let kv_elems = self.n_kv * self.head_dim;
        let mut dst_ptr = dst.as_mut_ptr();
        if core.opt.kv_format.is_quant() {
            let crow = core.opt.kv_format.codes_bytes(kv_elems);
            let srow = (kv_elems / 32) * size_of::<u16>();
            let at_c = (first as usize) * crow;
            let at_s = (first as usize) * srow;
            let n_c = (n as usize) * crow;
            let n_s = (n as usize) * srow;
            for (il, b) in self.blocks.iter().enumerate() {
                if !core.runs(il) || b.k_codes == 0 {
                    continue;
                }
                unsafe {
                    memcpy_d2h_sync_raw(dst_ptr, b.k_codes + at_c as u64, n_c)?;
                    dst_ptr = dst_ptr.add(n_c);
                    memcpy_d2h_sync_raw(dst_ptr, b.k_scales + at_s as u64, n_s)?;
                    dst_ptr = dst_ptr.add(n_s);
                    memcpy_d2h_sync_raw(dst_ptr, b.v_codes + at_c as u64, n_c)?;
                    dst_ptr = dst_ptr.add(n_c);
                    memcpy_d2h_sync_raw(dst_ptr, b.v_scales + at_s as u64, n_s)?;
                    dst_ptr = dst_ptr.add(n_s);
                }
            }
            return Ok(());
        }

        let row = kv_elems * size_of::<u16>();
        let at = (first as usize) * row;
        let bytes = (n as usize) * row;
        for (il, b) in self.blocks.iter().enumerate() {
            if !core.runs(il) || b.keys == 0 || bytes == 0 {
                continue;
            }
            unsafe {
                memcpy_d2h_sync_raw(dst_ptr, b.keys + at as u64, bytes)?;
                dst_ptr = dst_ptr.add(bytes);
                memcpy_d2h_sync_raw(dst_ptr, b.vals + at as u64, bytes)?;
                dst_ptr = dst_ptr.add(bytes);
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
        let kv_elems = self.n_kv * self.head_dim;
        let mut src_ptr = src.as_ptr();
        if core.opt.kv_format.is_quant() {
            let crow = core.opt.kv_format.codes_bytes(kv_elems);
            let srow = (kv_elems / 32) * size_of::<u16>();
            let at_c = (first as usize) * crow;
            let at_s = (first as usize) * srow;
            let n_c = (n as usize) * crow;
            let n_s = (n as usize) * srow;
            let sk_c = ((first - from) as usize) * crow;
            let sk_s = ((first - from) as usize) * srow;
            let all_c = (count as usize) * crow;
            let all_s = (count as usize) * srow;
            for (il, b) in self.blocks.iter().enumerate() {
                if !core.runs(il) || b.k_codes == 0 {
                    continue;
                }
                unsafe {
                    memcpy_h2d_sync_raw(b.k_codes + at_c as u64, src_ptr.add(sk_c), n_c)?;
                    src_ptr = src_ptr.add(all_c);
                    memcpy_h2d_sync_raw(b.k_scales + at_s as u64, src_ptr.add(sk_s), n_s)?;
                    src_ptr = src_ptr.add(all_s);
                    memcpy_h2d_sync_raw(b.v_codes + at_c as u64, src_ptr.add(sk_c), n_c)?;
                    src_ptr = src_ptr.add(all_c);
                    memcpy_h2d_sync_raw(b.v_scales + at_s as u64, src_ptr.add(sk_s), n_s)?;
                    src_ptr = src_ptr.add(all_s);
                }
            }
            return Ok(());
        }

        let row = kv_elems * size_of::<u16>();
        let at = (first as usize) * row;
        let bytes = (n as usize) * row;
        let skip = ((first - from) as usize) * row;
        let all = (count as usize) * row;
        for (il, b) in self.blocks.iter().enumerate() {
            if !core.runs(il) || b.keys == 0 || bytes == 0 {
                continue;
            }
            unsafe {
                memcpy_h2d_sync_raw(b.keys + at as u64, src_ptr.add(skip), bytes)?;
                src_ptr = src_ptr.add(all);
                memcpy_h2d_sync_raw(b.vals + at as u64, src_ptr.add(skip), bytes)?;
                src_ptr = src_ptr.add(all);
            }
        }
        Ok(())
    }

    fn save_layer(&self, core: &mut EngineCore, il: usize, _pos: i64, dst: &mut [u8]) -> Result<()> {
        let Some(b) = self.blocks.get(il) else {
            return Ok(());
        };
        if b.past == 0 {
            return Ok(());
        }
        let n = 3 * self.conv_dim + self.v_heads * self.s_dim * self.s_dim;
        let bytes = n * size_of::<f32>();
        let off = (b.past - core.state) as usize;
        if off + bytes > dst.len() {
            bail!(
                "save_state: destination buffer too small ({} < {})",
                dst.len(),
                off + bytes
            );
        }
        unsafe {
            memcpy_d2h_sync_raw(dst.as_mut_ptr().add(off), b.past, bytes)?;
        }
        Ok(())
    }

    fn assign_scratch(&mut self, core: &mut EngineCore) {
        let n = core.buf_rows;
        let heads = n * self.n_head * self.head_dim;
        let kv = n * self.n_kv * self.head_dim;

        self.proj = core.fbuf(n * self.conv_dim);
        self.qkv = core.fbuf(n * self.conv_dim);
        self.z = core.fbuf(n * self.d_inner);
        self.alpha = core.fbuf(n * self.v_heads);
        self.beta = core.fbuf(n * self.v_heads);
        self.gated = core.fbuf(n * self.d_inner);

        self.qg = core.fbuf(2 * heads);
        self.q = core.fbuf(heads);
        self.kraw = core.fbuf(kv);
        self.k = core.fbuf(kv);
        self.v = core.fbuf(kv);
        self.att = core.fbuf(heads);
        self.score = core.fbuf(self.chunk * self.n_head * (core.opt.max_context.max(0) as usize));
        self.sg = core.fbuf(n);
        if n >= K_STAGE_ROWS {
            self.awork = core.fbuf(heads + heads / 2 + 1 + 3 * n * self.n_head);
        } else {
            self.awork = 0;
        }
        if n >= K_STAGE_ROWS && core.opt.kv_format.is_quant() {
            self.work_halves = K_Q8_WORK_ROWS * self.n_kv * self.head_dim;
            self.q8w = core.fbuf((2 * self.work_halves + 1) / 2);
        } else {
            self.work_halves = 0;
            self.q8w = 0;
        }
    }

    fn widest(&self) -> usize {
        self.d_inner.max(self.n_head * self.head_dim)
    }

    fn streams(&self) -> usize {
        1
    }

    fn shift_rows(&mut self, core: &mut EngineCore, by: isize) {
        core.shift_rows(by);
    }

    fn layer_head(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (attn_norm, ffn_norm) = {
            let l = &core.layers[il];
            (l.attn_norm, l.ffn_norm)
        };
        let gdn = self.blocks[il].gdn;

        check_rc(
            unsafe {
                strata_rms_norm(
                    core.r as *const f32,
                    attn_norm.p as *const f32,
                    core.xn as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(qwen35_attn)",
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
            "strata_native_quantize_q8_1(qwen35_attn)",
        )?;
        core.dbg("attn_in", il as isize, core.xn, core.n_embd);

        if gdn {
            self.gdn(core, il, n)?;
        } else {
            let pos = core.pos;
            self.attn(core, il, pos, n)?;
        }
        core.dbg("attn", il as isize, core.ao, core.n_embd);

        check_rc(
            unsafe {
                strata_axpy(
                    core.ao as *const f32,
                    1.0,
                    core.r as *mut f32,
                    (n * core.n_embd) as i32,
                    1,
                    core.st,
                )
            },
            "strata_axpy(qwen35_attn)",
        )?;

        check_rc(
            unsafe {
                strata_rms_norm(
                    core.r as *const f32,
                    ffn_norm.p as *const f32,
                    core.xn as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(qwen35_ffn)",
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
            "strata_native_quantize_q8_1(qwen35_ffn)",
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
                "strata_copy2(qwen35_moe_router)",
            )?;
        }
        Ok(())
    }

    fn layer_tail(&mut self, core: &mut EngineCore, _il: usize, n: usize) -> Result<()> {
        check_rc(
            unsafe {
                strata_axpy(
                    core.fo as *const f32,
                    1.0,
                    core.r as *mut f32,
                    (n * core.n_embd) as i32,
                    1,
                    core.st,
                )
            },
            "strata_axpy(qwen35_tail)",
        )
        .map_err(Into::into)
    }

    fn output_rows(
        &mut self,
        core: &mut EngineCore,
        first: usize,
        rows: usize,
        h: u64,
    ) -> Result<()> {
        check_rc(
            unsafe {
                strata_rms_norm(
                    off_f32(core.r, first * core.n_embd) as *const f32,
                    core.out_norm.p as *const f32,
                    h as *mut f32,
                    core.n_embd as i32,
                    rows as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(qwen35_out)",
        )
        .map_err(Into::into)
    }

    fn route(
        &self,
        core: &EngineCore,
        _il: usize,
        logits: &[f32],
        _token: i32,
        ids: &mut [i32],
        w: &mut [f32],
        probs: &mut [f32],
    ) {
        let n_expert = core.n_expert;
        let n_used = core.n_used;
        let mut mx = logits[0];
        for &v in &logits[1..n_expert] {
            if v > mx {
                mx = v;
            }
        }
        let mut all = 0.0f64;
        for e in 0..n_expert {
            let p = (logits[e] - mx).exp();
            probs[e] = p;
            all += p as f64;
        }
        let inv = (1.0f64 / all) as f32;
        let mut sum = 0.0f32;
        for k in 0..n_used {
            let mut best = 0usize;
            for e in 1..n_expert {
                if probs[e] > probs[best] {
                    best = e;
                }
            }
            ids[k] = best as i32;
            w[k] = probs[best] * inv;
            sum += w[k];
            probs[best] = -1.0;
        }
        let denom = sum.max(K_MIN_WEIGHT_SUM);
        for k in 0..n_used {
            w[k] /= denom;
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
            "strata_route_rows(qwen35)",
        )?;
        Ok(true)
    }

    fn moe_shared(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (sh_gate, sh_up, sh_down) = {
            let l = &core.layers[il];
            (l.sh_gate, l.sh_up, l.sh_down)
        };
        let sh_gate_inp = self.blocks[il].sh_gate_inp;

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
            "strata_swiglu_clamp(qwen35_shared)",
        )?;
        core.lin(&sh_down, core.h, core.fo, n, 0, 0, false)?;
        core.lin(&sh_gate_inp, core.xn, self.sg, n, 0, 0, false)?;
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
            "strata_mul_sigmoid(qwen35_shared)",
        )
        .map_err(Into::into)
    }

    fn block_attend(&mut self, core: &mut EngineCore, pos: i64, n: usize) -> Result<()> {
        self.attn(core, core.n_layer, pos, n)
    }

    fn block_rows(&mut self, core: &mut EngineCore, pos: i64, n: usize) -> Result<()> {
        self.attn_store(core, core.n_layer, pos, n)
    }

    fn head_key(&self, core: &EngineCore, il: usize, n: usize) -> usize {
        if self.blocks[il].gdn {
            0
        } else {
            core.room_key(n)
        }
    }

    fn batch_heads(&self) -> bool {
        true
    }
}
