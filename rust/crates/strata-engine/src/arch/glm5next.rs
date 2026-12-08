//! GLM 5.3 Flash (`"glm5-next"` / `"glm5next"`).
//!
//! 45 layers with four residual streams joined by hyper-connections (Sinkhorn-projected mixing).
//! Attention alternates between recurrent Kimi Delta Attention (KDA) and sparse latent attention
//! with a 4-to-1 pooled indexer (DSA); FFN is dense in leading layers and routed MoE with a
//! shared expert in later layers. Supports an embedded MTP draft block (`blk.{n_layer}.nextn.*`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use anyhow::{anyhow, bail, Result};
use strata_cuda::runtime::{
    ck, memcpy_d2d_async_raw, memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, stream_synchronize,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use strata_gguf::MetaValue;
use strata_ple::{shape_of, Want, K_TYPE_F32};

use crate::arch::ArchModel;
use crate::core::{Dev, EngineCore, K_STAGE_ROWS};
use crate::kernels::{
    check_rc, strata_add_bias, strata_copy2, strata_dsa_attend, strata_hc_mean, strata_hc_post,
    strata_hc_pre, strata_idx_pool, strata_idx_score, strata_idx_score_batch, strata_idx_select,
    strata_idx_store, strata_kda_conv, strata_kda_step, strata_layer_norm,
    strata_native_q8_1_bytes, strata_native_quantize_q8_1, strata_rms_norm, strata_route_rows,
    strata_store_f16, strata_swiglu_clamp,
};

const K_HC: usize = 4;
const K_CONV: usize = 4;
const K_ATTN_ROWS: usize = 32;
const K_SCORE_BYTES: usize = 128usize << 20;
const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;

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

fn glm5next_tensor_alias(name: &str) -> Option<&'static [&'static str]> {
    match name {
        "hc_attn_fn.weight" => Some(&["hc_attn_fn"]),
        "hc_attn_scale.weight" => Some(&["hc_attn_scale"]),
        "hc_attn_base.weight" => Some(&["hc_attn_base"]),
        "hc_ffn_fn.weight" => Some(&["hc_ffn_fn"]),
        "hc_ffn_scale.weight" => Some(&["hc_ffn_scale"]),
        "hc_ffn_base.weight" => Some(&["hc_ffn_base"]),
        "indexer_compressor_gate.weight" => {
            Some(&["indexer.kpool_gate", "indexer.pool_gate.weight"])
        }
        "indexer_compressor_ape.weight" => {
            Some(&["indexer.kpool_ape", "indexer.pool_ape.weight"])
        }
        "attn_q.weight" => Some(&["kda_q.weight"]),
        "attn_k.weight" => Some(&["kda_k.weight"]),
        "attn_v.weight" => Some(&["kda_v.weight"]),
        "attn_output.weight" => Some(&["kda_output.weight"]),
        "ssm_conv1d_q.weight" => Some(&["kda_q_conv.weight"]),
        "ssm_conv1d_k.weight" => Some(&["kda_k_conv.weight"]),
        "ssm_conv1d_v.weight" => Some(&["kda_v_conv.weight"]),
        "ssm_f_a.weight" => Some(&["kda_f_a.weight"]),
        "ssm_f_b.weight" => Some(&["kda_f_b.weight"]),
        "ssm_g_a.weight" => Some(&["kda_g_a.weight"]),
        "ssm_g_b.weight" => Some(&["kda_g_b.weight"]),
        "ssm_dt.bias" => Some(&["kda_dt_bias.weight"]),
        "ssm_beta.weight" => Some(&["kda_beta.weight"]),
        "ssm_a" => Some(&["kda_a_log.weight"]),
        "ssm_norm.weight" => Some(&["kda_o_norm.weight"]),
        _ => None,
    }
}

fn glm5next_meta_alias(key: &str) -> Option<&'static [&'static str]> {
    match key {
        "kda.gate_lower_bound" => {
            Some(&["ssm.gate_lower_bound", "linear_attention.gate_lower_bound"])
        }
        "kda.head_dim" => Some(&["linear_attention.head_dimension"]),
        "ssm.conv_kernel" => Some(&["linear_attention.conv_kernel"]),
        "attention.key_length_mla" => Some(&["attention.key_length"]),
        "attention.value_length_mla" => Some(&["attention.value_length"]),
        "attention.indexer.kpool" => Some(&["attention.indexer.pool_size"]),
        "hyper_connection.count" => Some(&["attention.hc.mult"]),
        "hyper_connection.sinkhorn_iterations" => Some(&["attention.hc.sinkhorn_iters"]),
        "hyper_connection.epsilon" => Some(&["attention.hc.eps"]),
        "swiglu_clamp_exp" => Some(&["swiglu_limit"]),
        "swiglu_clamp_shexp" => Some(&["swiglu_limit"]),
        _ => None,
    }
}

#[inline]
fn meta_f32(v: &MetaValue) -> Option<f32> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .map(|f| f as f32)
}

#[inline]
fn meta_i32(v: &MetaValue) -> Option<i32> {
    v.as_i64()
        .and_then(|x| i32::try_from(x).ok())
        .or_else(|| v.as_bool().map(i32::from))
}

#[inline]
fn shift_dev_ptr(ptr: u64, floats: isize) -> u64 {
    if ptr == 0 {
        0
    } else {
        ((ptr as i64) + (floats as i64) * (size_of::<f32>() as i64)) as u64
    }
}

fn req_i(core: &EngineCore, key: &str) -> Result<i32> {
    let v = core.meta_in(false, key).ok_or_else(|| {
        let arch = core.gg.architecture().unwrap_or("unknown");
        anyhow!("the GGUF has no {arch}.{key}")
    })?;
    meta_i32(v).ok_or_else(|| anyhow!("GGUF metadata {key} is not an integer"))
}

fn req_f(core: &EngineCore, key: &str) -> Result<f32> {
    let v = core.meta_in(false, key).ok_or_else(|| {
        let arch = core.gg.architecture().unwrap_or("unknown");
        anyhow!("the GGUF has no {arch}.{key}")
    })?;
    meta_f32(v).ok_or_else(|| anyhow!("GGUF metadata {key} is not a float"))
}

#[derive(Default)]
struct Block {
    dsa: bool,
    hc_attn_fn: Dev,
    hc_attn_scale: Dev,
    hc_attn_base: Dev,
    hc_ffn_fn: Dev,
    hc_ffn_scale: Dev,
    hc_ffn_base: Dev,
    wo: Dev,

    // KDA
    wq: Dev,
    wk: Dev,
    wv: Dev,
    conv_q: Dev,
    conv_k: Dev,
    conv_v: Dev,
    f_a: Dev,
    f_b: Dev,
    dt_b: Dev,
    beta: Dev,
    a: Dev,
    g_a: Dev,
    g_b: Dev,
    o_norm: Dev,
    conv: u64,
    s: u64,

    // DSA
    q_a: Dev,
    q_a_norm: Dev,
    q_b: Dev,
    kv_a: Dev,
    kv_a_norm: Dev,
    k_b: Dev,
    v_b: Dev,
    idx_k: Dev,
    idx_k_norm: Dev,
    idx_k_norm_b: Dev,
    idx_q_b: Dev,
    idx_proj: Dev,
    idx_gate: Dev,
    idx_ape: Dev,
    lat: u64,
    pool: u64,
    ring: u64,

    // Dense FFN / MoE bias
    ffn_gate: Dev,
    ffn_up: Dev,
    ffn_down: Dev,
    probs_b: Vec<f32>,
    probs_b_dev: Dev,
}

pub struct Glm5Next {
    n_layers_total: usize,
    blocks: Vec<Block>,

    n_head: i32,
    kda_dim: i32,
    d_inner: i32,
    n_kda: usize,
    n_dsa: usize,
    q_rank: i32,
    kv_rank: i32,
    mla_k: i32,
    mla_v: i32,
    idx_heads: i32,
    idx_dim: i32,
    idx_top_k: i32,
    kpool: i32,
    sinkhorn: i32,
    score_stride: i32,
    sel_stride: i32,
    score_rows: i32,
    ring: i32,
    gate_rank: i64,
    hc_eps: f32,
    norm_eps: f32,
    kda_lb: f32,
    w_scale: f32,
    w_norm: bool,

    // Device scratch
    mix: u64,
    hcw: u64,
    proj: u64,
    qkv: u64,
    fa: u64,
    g1: u64,
    ga: u64,
    g2: u64,
    beta: u64,
    gated: u64,
    t1: u64,
    qr: u64,
    q: u64,
    t2: u64,
    kv: u64,
    qabs: u64,
    kqv: u64,
    vout: u64,
    ikr: u64,
    ik: u64,
    ig: u64,
    iq: u64,
    iw: u64,
    score: u64,
    akeys: u64,
    ascore: u64,
    akeys_n: usize,
    sel: u64,
}

impl Default for Glm5Next {
    fn default() -> Self {
        Self::new()
    }
}

impl Glm5Next {
    pub fn new() -> Self {
        Self {
            n_layers_total: 0,
            blocks: Vec::new(),
            n_head: 0,
            kda_dim: 0,
            d_inner: 0,
            n_kda: 0,
            n_dsa: 0,
            q_rank: 0,
            kv_rank: 0,
            mla_k: 0,
            mla_v: 0,
            idx_heads: 0,
            idx_dim: 0,
            idx_top_k: 0,
            kpool: 0,
            sinkhorn: 0,
            score_stride: 0,
            sel_stride: 0,
            score_rows: 0,
            ring: 0,
            gate_rank: 0,
            hc_eps: 0.0,
            norm_eps: 0.0,
            kda_lb: 0.0,
            w_scale: 1.0,
            w_norm: false,
            mix: 0,
            hcw: 0,
            proj: 0,
            qkv: 0,
            fa: 0,
            g1: 0,
            ga: 0,
            g2: 0,
            beta: 0,
            gated: 0,
            t1: 0,
            qr: 0,
            q: 0,
            t2: 0,
            kv: 0,
            qabs: 0,
            kqv: 0,
            vout: 0,
            ikr: 0,
            ik: 0,
            ig: 0,
            iq: 0,
            iw: 0,
            score: 0,
            akeys: 0,
            ascore: 0,
            akeys_n: 0,
            sel: 0,
        }
    }

    pub fn n_head(&self) -> i32 {
        self.n_head
    }

    pub fn kda_dim(&self) -> i32 {
        self.kda_dim
    }

    pub fn d_inner(&self) -> i32 {
        self.d_inner
    }

    pub fn n_kda(&self) -> usize {
        self.n_kda
    }

    pub fn n_dsa(&self) -> usize {
        self.n_dsa
    }

    pub fn q_rank(&self) -> i32 {
        self.q_rank
    }

    pub fn kv_rank(&self) -> i32 {
        self.kv_rank
    }

    pub fn mla_k(&self) -> i32 {
        self.mla_k
    }

    pub fn mla_v(&self) -> i32 {
        self.mla_v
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

    pub fn kpool(&self) -> i32 {
        self.kpool
    }

    pub fn sinkhorn(&self) -> i32 {
        self.sinkhorn
    }

    pub fn hc_eps(&self) -> f32 {
        self.hc_eps
    }

    pub fn norm_eps(&self) -> f32 {
        self.norm_eps
    }

    pub fn kda_lb(&self) -> f32 {
        self.kda_lb
    }

    pub fn w_scale(&self) -> f32 {
        self.w_scale
    }

    pub fn w_norm(&self) -> bool {
        self.w_norm
    }

    pub fn set_layer_counts(&mut self, n_kda: usize, n_dsa: usize) {
        self.n_kda = n_kda;
        self.n_dsa = n_dsa;
    }

    pub fn set_block_dsa(&mut self, il: usize, dsa: bool) {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        self.blocks[il].dsa = dsa;
    }

    pub fn set_probs_bias(&mut self, il: usize, bias: Vec<f32>) {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        self.blocks[il].probs_b = bias;
    }

    fn kda(&self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (
            wq,
            wk,
            wv,
            wo,
            conv_q,
            conv_k,
            conv_v,
            f_a,
            f_b,
            dt_b,
            beta,
            a,
            g_a,
            g_b,
            o_norm,
            conv_st,
            s_st,
        ) = {
            let b = &self.blocks[il];
            (
                b.wq, b.wk, b.wv, b.wo, b.conv_q, b.conv_k, b.conv_v, b.f_a, b.f_b, b.dt_b, b.beta,
                b.a, b.g_a, b.g_b, b.o_norm, b.conv, b.s,
            )
        };

        let d_floats = n * (self.d_inner as usize);
        let d_bytes = (d_floats * size_of::<f32>()) as u64;
        core.lin(&wq, core.xn, self.proj, n, core.xq, 0, false)?;
        core.lin(&wk, core.xn, self.proj + d_bytes, n, core.xq, 0, false)?;
        core.lin(&wv, core.xn, self.proj + 2 * d_bytes, n, core.xq, 0, false)?;

        if let Some(rows_of) = core.rows_of.clone() {
            core.lin(&f_a, core.xn, self.fa, n, core.xq, 0, false)?;
            core.lin(&f_b, self.fa, self.g1, n, 0, 0, false)?;
            check_rc(
                unsafe {
                    strata_add_bias(
                        dt_b.p as *const f32,
                        self.g1 as *mut f32,
                        self.d_inner,
                        n as i32,
                        core.st,
                    )
                },
                "strata_add_bias(kda)",
            )?;
            core.lin(&beta, core.xn, self.beta, n, core.xq, 0, false)?;
            core.lin(&g_a, core.xn, self.ga, n, core.xq, 0, false)?;
            core.lin(&g_b, self.ga, self.g2, n, 0, 0, false)?;

            let one = self.proj + 3 * d_bytes;
            let row = self.d_inner as usize;
            let row_bytes = row * size_of::<f32>();
            for (i, r_info) in rows_of.iter().enumerate() {
                let s = r_info.seq;
                for p in 0..3 {
                    let src = self.proj + ((p * d_floats + i * row) * size_of::<f32>()) as u64;
                    let dst = one + (p * row_bytes) as u64;
                    unsafe {
                        memcpy_d2d_async_raw(dst, src, row_bytes, core.st)?;
                    }
                }
                let out = self.qkv + (3 * i * row_bytes) as u64;
                check_rc(
                    unsafe {
                        strata_kda_conv(
                            one as *const f32,
                            core.seq_state(s, conv_st) as *mut f32,
                            conv_q.p as *const f32,
                            conv_k.p as *const f32,
                            conv_v.p as *const f32,
                            out as *mut f32,
                            self.d_inner,
                            1,
                            core.st,
                            ptr::null_mut(),
                            0,
                            0,
                        )
                    },
                    "strata_kda_conv(step)",
                )?;
                check_rc(
                    unsafe {
                        strata_kda_step(
                            out as *mut f32,
                            (self.g1 + (i * row_bytes) as u64) as *mut f32,
                            a.p as *const f32,
                            (self.beta + (i * (self.n_head as usize) * size_of::<f32>()) as u64)
                                as *const f32,
                            core.seq_state(s, s_st) as *mut f32,
                            (self.g2 + (i * row_bytes) as u64) as *const f32,
                            o_norm.p as *const f32,
                            (self.gated + (i * row_bytes) as u64) as *mut f32,
                            self.kda_dim,
                            self.n_head,
                            1,
                            self.kda_lb,
                            core.rms_eps,
                            core.st,
                            ptr::null_mut(),
                            0,
                            0,
                        )
                    },
                    "strata_kda_step(step)",
                )?;
            }
            return core.lin(&wo, self.gated, core.ao, n, 0, 0, false);
        }

        let n_snap = core.snap_bits.count_ones() as i32;
        let conv_snap = if core.snap_bits != 0 {
            (core.snap_at + (conv_st - core.state)) as *mut f32
        } else {
            ptr::null_mut()
        };
        check_rc(
            unsafe {
                strata_kda_conv(
                    self.proj as *const f32,
                    conv_st as *mut f32,
                    conv_q.p as *const f32,
                    conv_k.p as *const f32,
                    conv_v.p as *const f32,
                    self.qkv as *mut f32,
                    self.d_inner,
                    n as i32,
                    core.st,
                    conv_snap,
                    core.rec_n,
                    n_snap,
                )
            },
            "strata_kda_conv",
        )?;

        core.lin(&f_a, core.xn, self.fa, n, core.xq, 0, false)?;
        core.lin(&f_b, self.fa, self.g1, n, 0, 0, false)?;
        check_rc(
            unsafe {
                strata_add_bias(
                    dt_b.p as *const f32,
                    self.g1 as *mut f32,
                    self.d_inner,
                    n as i32,
                    core.st,
                )
            },
            "strata_add_bias(kda)",
        )?;
        core.lin(&beta, core.xn, self.beta, n, core.xq, 0, false)?;
        core.lin(&g_a, core.xn, self.ga, n, core.xq, 0, false)?;
        core.lin(&g_b, self.ga, self.g2, n, 0, 0, false)?;
        let s_snap = if core.snap_bits != 0 {
            (core.snap_at + (s_st - core.state)) as *mut f32
        } else {
            ptr::null_mut()
        };
        check_rc(
            unsafe {
                strata_kda_step(
                    self.qkv as *mut f32,
                    self.g1 as *mut f32,
                    a.p as *const f32,
                    self.beta as *const f32,
                    s_st as *mut f32,
                    self.g2 as *const f32,
                    o_norm.p as *const f32,
                    self.gated as *mut f32,
                    self.kda_dim,
                    self.n_head,
                    n as i32,
                    self.kda_lb,
                    core.rms_eps,
                    core.st,
                    s_snap,
                    core.rec_n,
                    n_snap,
                )
            },
            "strata_kda_step",
        )?;
        core.lin(&wo, self.gated, core.ao, n, 0, 0, false)
    }

    fn dsa_select(
        &self,
        core: &mut EngineCore,
        idx_q_b: &Dev,
        idx_proj: &Dev,
        pool: u64,
        at: i64,
        first: usize,
        n: usize,
    ) -> Result<()> {
        let pos = at + first as i64;
        let n_top = self.idx_top_k / self.kpool;
        let qr_off = self.qr + (first * (self.q_rank as usize) * size_of::<f32>()) as u64;
        core.lin(idx_q_b, qr_off, self.iq, n, 0, 0, false)?;
        let xq_stride = unsafe { strata_native_q8_1_bytes(core.n_embd as i32, 1) };
        let xn_off = core.xn + (first * core.n_embd * size_of::<f32>()) as u64;
        let xq_off = core.xq + (first * xq_stride) as u64;
        core.lin(idx_proj, xn_off, self.iw, n, xq_off, 0, false)?;

        let mut t = 0usize;
        while t < n {
            let c = (self.score_rows as usize).min(n - t);
            let q_ptr = self.iq
                + (t * (self.idx_heads as usize) * (self.idx_dim as usize) * size_of::<f32>())
                    as u64;
            let w_ptr = self.iw + (t * (self.idx_heads as usize) * size_of::<f32>()) as u64;
            if n >= K_STAGE_ROWS {
                check_rc(
                    unsafe {
                        strata_idx_score_batch(
                            core.blas,
                            q_ptr as *const f32,
                            w_ptr as *const f32,
                            pool as *const f32,
                            self.score as *mut f32,
                            self.score_stride,
                            self.idx_dim,
                            self.idx_heads,
                            self.kpool,
                            pos + t as i64,
                            c as i32,
                            self.akeys as *mut f32,
                            self.akeys_n,
                            core.st,
                        )
                    },
                    "strata_idx_score_batch",
                )?;
            } else {
                check_rc(
                    unsafe {
                        strata_idx_score(
                            q_ptr as *const f32,
                            w_ptr as *const f32,
                            pool as *const f32,
                            self.score as *mut f32,
                            self.score_stride,
                            self.idx_dim,
                            self.idx_heads,
                            self.kpool,
                            pos + t as i64,
                            c as i32,
                            core.st,
                        )
                    },
                    "strata_idx_score",
                )?;
            }
            let sel_ptr = self.sel + (t * (self.sel_stride as usize) * size_of::<i32>()) as u64;
            check_rc(
                unsafe {
                    strata_idx_select(
                        self.score as *const f32,
                        self.score_stride,
                        sel_ptr as *mut i32,
                        self.sel_stride,
                        n_top,
                        self.kpool,
                        pos + t as i64,
                        c as i32,
                        core.st,
                        ptr::null(),
                    )
                },
                "strata_idx_select",
            )?;
            t += c;
        }
        Ok(())
    }

    fn dsa_store_with_caches(
        &self,
        core: &mut EngineCore,
        il: usize,
        lat: u64,
        pool: u64,
        ring: u64,
        pos: i64,
        n: usize,
    ) -> Result<()> {
        let (kv_a, kv_a_norm, idx_k, idx_k_norm, idx_k_norm_b, idx_gate, idx_ape) = {
            let b = &self.blocks[il];
            (
                b.kv_a,
                b.kv_a_norm,
                b.idx_k,
                b.idx_k_norm,
                b.idx_k_norm_b,
                b.idx_gate,
                b.idx_ape,
            )
        };
        core.lin(&kv_a, core.xn, self.t2, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    self.t2 as *const f32,
                    kv_a_norm.p as *const f32,
                    self.kv as *mut f32,
                    self.kv_rank,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(kv_a)",
        )?;
        check_rc(
            unsafe {
                strata_store_f16(
                    self.kv as *const f32,
                    lat as *mut u16,
                    self.kv_rank,
                    pos,
                    n as i32,
                    core.st,
                )
            },
            "strata_store_f16(lat)",
        )?;

        core.lin(&idx_k, core.xn, self.ikr, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_layer_norm(
                    self.ikr as *const f32,
                    idx_k_norm.p as *const f32,
                    idx_k_norm_b.p as *const f32,
                    self.ik as *mut f32,
                    self.idx_dim,
                    n as i32,
                    self.norm_eps,
                    core.st,
                )
            },
            "strata_layer_norm(idx_k)",
        )?;
        core.lin(&idx_gate, core.xn, self.ig, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_idx_store(
                    self.ik as *const f32,
                    self.ig as *const f32,
                    ring as *mut f32,
                    self.ring,
                    self.idx_dim,
                    pos,
                    n as i32,
                    core.st,
                )
            },
            "strata_idx_store",
        )?;
        check_rc(
            unsafe {
                strata_idx_pool(
                    ring as *const f32,
                    self.ring,
                    pool as *mut f32,
                    idx_ape.p as *const f32,
                    self.idx_dim,
                    self.kpool,
                    pos,
                    n as i32,
                    core.st,
                )
            },
            "strata_idx_pool",
        )?;
        Ok(())
    }

    fn dsa_store(&self, core: &mut EngineCore, il: usize, pos: i64, n: usize) -> Result<()> {
        let (lat, pool, ring) = {
            let b = &self.blocks[il];
            (b.lat, b.pool, b.ring)
        };
        self.dsa_store_with_caches(core, il, lat, pool, ring, pos, n)
    }

    fn dsa_with_caches(
        &self,
        core: &mut EngineCore,
        il: usize,
        lat: u64,
        pool: u64,
        ring: u64,
        pos: i64,
        n: usize,
    ) -> Result<()> {
        let (q_a, q_a_norm, q_b, k_b, v_b, wo, idx_q_b, idx_proj) = {
            let b = &self.blocks[il];
            (
                b.q_a,
                b.q_a_norm,
                b.q_b,
                b.k_b,
                b.v_b,
                b.wo,
                b.idx_q_b,
                b.idx_proj,
            )
        };

        core.lin(&q_a, core.xn, self.t1, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    self.t1 as *const f32,
                    q_a_norm.p as *const f32,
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
        core.lin(&q_b, self.qr, self.q, n, 0, 0, false)?;
        core.lin(&k_b, self.q, self.qabs, n, 0, self.kv_rank as usize, false)?;

        self.dsa_store_with_caches(core, il, lat, pool, ring, pos, n)?;

        let last_dense = (self.idx_top_k as i64) + (self.kpool as i64) - 2;
        let dense = (last_dense - pos + 1).clamp(0, n as i64) as usize;
        if dense < n {
            self.dsa_select(core, &idx_q_b, &idx_proj, pool, pos, dense, n - dense)?;
        }

        let together = if n < K_STAGE_ROWS {
            1
        } else {
            core.rows.min(K_ATTN_ROWS)
        } as i32;
        let scale = 1.0f32 / (self.mla_k as f32).sqrt();
        check_rc(
            unsafe {
                strata_dsa_attend(
                    core.blas,
                    self.qabs as *const f32,
                    lat as *const u16,
                    self.sel as *const i32,
                    self.sel_stride,
                    self.idx_top_k,
                    self.kpool,
                    pos,
                    n as i32,
                    dense as i32,
                    self.akeys as *mut f32,
                    self.ascore as *mut f32,
                    together,
                    self.kqv as *mut f32,
                    self.kv_rank,
                    self.n_head,
                    scale,
                    core.st,
                )
            },
            "strata_dsa_attend",
        )?;
        core.lin(&v_b, self.kqv, self.vout, n, 0, self.mla_v as usize, false)?;
        core.lin(&wo, self.vout, core.ao, n, 0, 0, false)
    }

    fn dsa(&self, core: &mut EngineCore, il: usize, pos: i64, n: usize) -> Result<()> {
        let (b_lat, b_pool, b_ring) = {
            let b = &self.blocks[il];
            (b.lat, b.pool, b.ring)
        };
        if let Some(rows) = core.rows_of.take() {
            let xn = core.xn;
            let xq = core.xq;
            let ao = core.ao;
            let q8 = unsafe { strata_native_q8_1_bytes(core.n_embd as i32, 1) };
            let res = (|| -> Result<()> {
                for (i, r_info) in rows.iter().enumerate() {
                    let s = r_info.seq;
                    let one_lat = core.seq_buf(s, b_lat);
                    let one_pool = core.seq_buf(s, b_pool);
                    let one_ring = core.seq_buf(s, b_ring);
                    core.xn = xn + (i * core.n_embd * size_of::<f32>()) as u64;
                    core.xq = xq + (i * q8) as u64;
                    core.ao = ao + (i * core.n_embd * size_of::<f32>()) as u64;
                    self.dsa_with_caches(core, il, one_lat, one_pool, one_ring, r_info.pos, 1)?;
                }
                Ok(())
            })();
            core.xn = xn;
            core.xq = xq;
            core.ao = ao;
            core.rows_of = Some(rows);
            return res;
        }
        self.dsa_with_caches(core, il, b_lat, b_pool, b_ring, pos, n)
    }

    fn dense_ffn(&self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (fg, fu, fd) = {
            let b = &self.blocks[il];
            (b.ffn_gate, b.ffn_up, b.ffn_down)
        };
        core.lin(&fg, core.xn, core.g, n, core.xq, 0, false)?;
        core.lin(&fu, core.xn, core.u, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_swiglu_clamp(
                    core.g as *const f32,
                    core.u as *const f32,
                    core.h as *mut f32,
                    (n * core.n_ff) as i32,
                    core.clamp_shexp[il],
                    core.st,
                )
            },
            "strata_swiglu_clamp(dense_ffn)",
        )?;
        core.lin(&fd, core.h, core.fo, n, 0, 0, false)
    }
}

impl ArchModel for Glm5Next {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()> {
        core.meta_alias_fn = Some(glm5next_meta_alias);
        core.tensor_alias_fn = Some(glm5next_tensor_alias);
        core.load_shape()?;
        self.n_layers_total = core.n_layer + usize::from(core.block_layer);

        core.n_ff = usize::try_from(req_i(core, "feed_forward_length")?)
            .map_err(|_| anyhow!("unsupported model: bad feed_forward_length"))?;
        self.n_head = req_i(core, "attention.head_count")?;
        self.norm_eps = core
            .meta_in(false, "attention.layer_norm_epsilon")
            .and_then(meta_f32)
            .unwrap_or(1e-6);
        self.w_scale = req_f(core, "expert_weights_scale")?;
        self.w_norm = req_i(core, "expert_weights_norm")? != 0;
        self.kda_dim = req_i(core, "kda.head_dim")?;
        self.kda_lb = req_f(core, "kda.gate_lower_bound")?;
        self.q_rank = req_i(core, "attention.q_lora_rank")?;
        self.kv_rank = req_i(core, "attention.kv_lora_rank")?;
        self.mla_k = req_i(core, "attention.key_length_mla")?;
        self.mla_v = req_i(core, "attention.value_length_mla")?;
        self.idx_heads = req_i(core, "attention.indexer.head_count")?;
        self.idx_dim = req_i(core, "attention.indexer.key_length")?;
        self.idx_top_k = req_i(core, "attention.indexer.top_k")?;

        self.kpool = 0;
        if let Some(kp) = core
            .meta_in(false, "attention.indexer.kpool")
            .and_then(|v| v.as_i64())
        {
            self.kpool = kp as i32;
        }
        for il in 0..core.n_layer {
            if self.kpool != 0 {
                break;
            }
            if let Some(ape) = core.tensor(Some(il), "indexer_compressor_ape.weight", None) {
                self.kpool = if ape.shape().len() == 2 {
                    ape.shape()[1] as i32
                } else {
                    0
                };
            }
        }

        self.sinkhorn = req_i(core, "hyper_connection.sinkhorn_iterations")?;
        self.hc_eps = req_f(core, "hyper_connection.epsilon")?;
        self.d_inner = self.n_head * self.kda_dim;

        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("unsupported model: {what}");
            }
            Ok(())
        };
        need(
            req_i(core, "hyper_connection.count")? == K_HC as i32,
            "hyper_connection.count is not 4",
        )?;
        need(
            req_i(core, "ssm.conv_kernel")? == K_CONV as i32,
            "ssm.conv_kernel is not 4",
        )?;
        let gating = core.meta_in(false, "expert_gating_func");
        need(
            gating.map_or(true, |v| v.as_i64() == Some(2)),
            "the expert gate is not a sigmoid",
        )?;
        need(
            req_i(core, "expert_shared_count")? == 1,
            "expert_shared_count is not 1",
        )?;
        need(
            self.kda_dim > 0 && self.kda_dim % 32 == 0 && self.kda_dim <= 256,
            "kda.head_dim is not a multiple of 32 up to 256",
        )?;
        need(
            self.idx_dim > 0 && self.idx_dim <= 256,
            "the indexer key is longer than 256",
        )?;
        need(
            self.kpool > 1 && self.idx_top_k > 0 && self.idx_top_k % self.kpool == 0,
            "indexer.top_k is not whole pools",
        )?;

        core.clamp_exp =
            strata_ple::clamp_limits(core.meta_in(false, "swiglu_clamp_exp"), core.n_layer)?;
        core.clamp_shexp = if let Some(v) = core.meta_in(false, "swiglu_clamp_shexp") {
            strata_ple::clamp_limits(Some(v), core.n_layer)?
        } else {
            core.clamp_exp.clone()
        };
        if core.draft {
            let routed = core
                .meta_in(core.block_is_dg, "swiglu_clamp_exp")
                .cloned();
            let shared = core
                .meta_in(core.block_is_dg, "swiglu_clamp_shexp")
                .cloned();
            let r_back = strata_ple::clamp_limits(routed.as_ref(), core.n_layer + 1)?
                .pop()
                .unwrap_or(f32::INFINITY);
            core.clamp_exp.push(r_back);
            let s_back = if let Some(ref sh) = shared {
                strata_ple::clamp_limits(Some(sh), core.n_layer + 1)?
                    .pop()
                    .unwrap_or(f32::INFINITY)
            } else {
                r_back
            };
            core.clamp_shexp.push(s_back);
        }

        Ok(())
    }

    fn begin_pass(&mut self) {
        self.blocks = (0..self.n_layers_total)
            .map(|_| Block::default())
            .collect();
        self.n_dsa = 0;
        self.n_kda = 0;
        self.gate_rank = 0;
    }

    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()> {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        let n_embd = core.n_embd as i64;
        let n_mix = (K_HC * (2 + K_HC)) as i64;

        let f32_upload = |core: &mut EngineCore, name: &str, a: i64, b: i64| -> Result<Dev> {
            let tr = core.tensor(Some(il), name, None);
            core.upload(tr, &format!("blk.{il}.{name}"), a, b, Want::F32, None)
        };
        let mat_upload =
            |core: &mut EngineCore, name: &str, a: i64, b: i64, w: Want| -> Result<Dev> {
                let tr = core.tensor(Some(il), name, None);
                core.upload(tr, &format!("blk.{il}.{name}"), a, b, w, None)
            };

        core.layers[il].attn_norm = f32_upload(core, "attn_norm.weight", n_embd, 1)?;
        core.layers[il].ffn_norm = f32_upload(core, "ffn_norm.weight", n_embd, 1)?;

        let mut b = Block::default();
        if il < core.n_layer {
            b.hc_attn_fn = f32_upload(core, "hc_attn_fn.weight", (K_HC as i64) * n_embd, n_mix)?;
            b.hc_attn_scale = f32_upload(core, "hc_attn_scale.weight", 3, 1)?;
            b.hc_attn_base = f32_upload(core, "hc_attn_base.weight", n_mix, 1)?;
            b.hc_ffn_fn = f32_upload(core, "hc_ffn_fn.weight", (K_HC as i64) * n_embd, n_mix)?;
            b.hc_ffn_scale = f32_upload(core, "hc_ffn_scale.weight", 3, 1)?;
            b.hc_ffn_base = f32_upload(core, "hc_ffn_base.weight", n_mix, 1)?;
        }

        b.dsa = core.tensor(Some(il), "attn_q_a.weight", None).is_some();
        core.layers[il].fixed = !b.dsa;

        if b.dsa {
            b.q_a = mat_upload(
                core,
                "attn_q_a.weight",
                n_embd,
                self.q_rank as i64,
                Want::AnyMat,
            )?;
            b.q_a_norm = f32_upload(core, "attn_q_a_norm.weight", self.q_rank as i64, 1)?;
            b.q_b = mat_upload(
                core,
                "attn_q_b.weight",
                self.q_rank as i64,
                (self.n_head as i64) * (self.mla_k as i64),
                Want::AnyMat,
            )?;
            b.kv_a = mat_upload(
                core,
                "attn_kv_a_mqa.weight",
                n_embd,
                self.kv_rank as i64,
                Want::AnyMat,
            )?;
            b.kv_a_norm = f32_upload(core, "attn_kv_a_norm.weight", self.kv_rank as i64, 1)?;
            b.k_b = mat_upload(
                core,
                "attn_k_b.weight",
                self.mla_k as i64,
                (self.kv_rank as i64) * (self.n_head as i64),
                Want::FloatMat,
            )?;
            b.v_b = mat_upload(
                core,
                "attn_v_b.weight",
                self.kv_rank as i64,
                (self.mla_v as i64) * (self.n_head as i64),
                Want::FloatMat,
            )?;
            b.wo = mat_upload(
                core,
                "attn_output.weight",
                (self.n_head as i64) * (self.mla_v as i64),
                n_embd,
                Want::AnyMat,
            )?;
            b.idx_k = mat_upload(
                core,
                "indexer.attn_k.weight",
                n_embd,
                self.idx_dim as i64,
                Want::AnyMat,
            )?;
            b.idx_k_norm = f32_upload(core, "indexer.k_norm.weight", self.idx_dim as i64, 1)?;
            b.idx_k_norm_b = f32_upload(core, "indexer.k_norm.bias", self.idx_dim as i64, 1)?;
            b.idx_q_b = mat_upload(
                core,
                "indexer.attn_q_b.weight",
                self.q_rank as i64,
                (self.idx_dim as i64) * (self.idx_heads as i64),
                Want::AnyMat,
            )?;
            b.idx_proj = mat_upload(
                core,
                "indexer.proj.weight",
                n_embd,
                self.idx_heads as i64,
                Want::AnyMat,
            )?;
            b.idx_gate = mat_upload(
                core,
                "indexer_compressor_gate.weight",
                n_embd,
                self.idx_dim as i64,
                Want::AnyMat,
            )?;
            b.idx_ape = f32_upload(
                core,
                "indexer_compressor_ape.weight",
                self.idx_dim as i64,
                self.kpool as i64,
            )?;
            self.n_dsa += 1;
        } else {
            let rank = |name: &str| -> Result<i64> {
                let t = core
                    .tensor(Some(il), name, None)
                    .ok_or_else(|| anyhow!("the GGUF has no matrix blk.{il}.{name}"))?;
                if t.shape().len() < 2 {
                    bail!("the GGUF has no matrix blk.{il}.{name}");
                }
                Ok(t.shape()[1] as i64)
            };
            let fr = rank("ssm_f_a.weight")?;
            let gr = rank("ssm_g_a.weight")?;
            self.gate_rank = self.gate_rank.max(fr).max(gr);
            let d_in = self.d_inner as i64;

            b.wq = mat_upload(core, "attn_q.weight", n_embd, d_in, Want::AnyMat)?;
            b.wk = mat_upload(core, "attn_k.weight", n_embd, d_in, Want::AnyMat)?;
            b.wv = mat_upload(core, "attn_v.weight", n_embd, d_in, Want::AnyMat)?;
            b.wo = mat_upload(core, "attn_output.weight", d_in, n_embd, Want::AnyMat)?;
            b.conv_q = f32_upload(core, "ssm_conv1d_q.weight", K_CONV as i64, d_in)?;
            b.conv_k = f32_upload(core, "ssm_conv1d_k.weight", K_CONV as i64, d_in)?;
            b.conv_v = f32_upload(core, "ssm_conv1d_v.weight", K_CONV as i64, d_in)?;
            b.f_a = mat_upload(core, "ssm_f_a.weight", n_embd, fr, Want::AnyMat)?;
            b.f_b = mat_upload(core, "ssm_f_b.weight", fr, d_in, Want::AnyMat)?;
            b.dt_b = f32_upload(core, "ssm_dt.bias", d_in, 1)?;
            b.beta = mat_upload(
                core,
                "ssm_beta.weight",
                n_embd,
                self.n_head as i64,
                Want::AnyMat,
            )?;

            let a_tr = core.tensor(Some(il), "ssm_a", None);
            let mut first = -1.0f32;
            if let Some(ref a) = a_tr {
                if a.dtype_id() == K_TYPE_F32
                    && core.tensor_payload(a).unwrap_or(0) >= size_of::<f32>()
                {
                    if let Ok(raw) = core.tensor_data(a) {
                        if raw.len() >= 4 {
                            first = f32::from_le_bytes(raw[..4].try_into().unwrap());
                        }
                    }
                }
            }
            let fix: Option<fn(f32) -> f32> =
                if a_tr.as_ref().map_or(false, |a| a.name().contains("a_log")) {
                    Some(|v: f32| -v.exp())
                } else if first > 0.0 {
                    Some(|v: f32| -v)
                } else {
                    None
                };
            b.a = core.upload(
                a_tr,
                &format!("blk.{il}.ssm_a"),
                self.n_head as i64,
                1,
                Want::F32,
                fix,
            )?;
            b.g_a = mat_upload(core, "ssm_g_a.weight", n_embd, gr, Want::AnyMat)?;
            b.g_b = mat_upload(core, "ssm_g_b.weight", gr, d_in, Want::AnyMat)?;
            b.o_norm = f32_upload(core, "ssm_norm.weight", self.kda_dim as i64, 1)?;
            self.n_kda += 1;
        }

        if core.tensor(Some(il), "ffn_gate_inp.weight", None).is_none() {
            let n_ff = core.n_ff as i64;
            b.ffn_gate = mat_upload(core, "ffn_gate.weight", n_embd, n_ff, Want::AnyMat)?;
            b.ffn_up = mat_upload(core, "ffn_up.weight", n_embd, n_ff, Want::AnyMat)?;
            b.ffn_down = mat_upload(core, "ffn_down.weight", n_ff, n_embd, Want::AnyMat)?;
            self.blocks[il] = b;
            return Ok(());
        }

        core.load_moe(il, true)?;
        b.probs_b = vec![0.0; core.n_expert];
        if let Some(bias_tr) = core.tensor(Some(il), "exp_probs_b.bias", None) {
            if bias_tr.dtype_id() != K_TYPE_F32 || bias_tr.elements() as usize != core.n_expert {
                bail!(
                    "{} is {}, expected F32 [{}]",
                    bias_tr.name(),
                    shape_of(&bias_tr.info),
                    core.n_expert
                );
            }
            b.probs_b_dev = core.upload(
                Some(bias_tr.clone()),
                &format!("blk.{il}.exp_probs_b.bias"),
                core.n_expert as i64,
                1,
                Want::F32,
                None,
            )?;
            let raw = core.tensor_data(&bias_tr)?;
            for (dst, chunk) in b.probs_b.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }

        self.blocks[il] = b;
        Ok(())
    }

    fn check_draft_block(&self, core: &EngineCore) -> Result<()> {
        let il = core.n_layer;
        let dsa = self.blocks.get(il).map_or(false, |b| b.dsa);
        let moe = core.layers.get(il).map_or(false, |l| l.moe);
        if !dsa || !moe {
            bail!(
                "the block that guesses ahead is not one this engine runs; --no-draft loads the model without it"
            );
        }
        Ok(())
    }

    fn recurrent_floats(&self) -> usize {
        self.n_kda
            * (3 * (self.d_inner as usize) * (K_CONV - 1)
                + (self.n_head as usize) * (self.kda_dim as usize) * (self.kda_dim as usize))
    }

    fn extra_bytes(&self, _core: &EngineCore) -> usize {
        self.n_dsa
            * ((self.kpool - 1).max(0) as usize)
            * 2
            * (self.idx_dim as usize)
            * size_of::<f32>()
    }

    fn load_extra(&mut self, core: &mut EngineCore, src: &[u8], pos: i64) -> Result<()> {
        let need = self.extra_bytes(core);
        if src.len() < need {
            bail!(
                "load_extra: source buffer too small ({} < {need})",
                src.len()
            );
        }
        let row = 2 * (self.idx_dim as usize) * size_of::<f32>();
        let kpool = self.kpool as i64;
        let ring = self.ring as i64;
        let mut src_off = 0usize;
        for b in &self.blocks {
            if !b.dsa {
                continue;
            }
            let start = pos - pos % kpool;
            for p in start..pos {
                let dst_ptr = b.ring + (((p % ring) as usize) * row) as u64;
                let s_off = src_off + ((p % kpool) as usize) * row;
                unsafe {
                    memcpy_h2d_sync_raw(dst_ptr, src.as_ptr().add(s_off), row)?;
                }
            }
            src_off += ((self.kpool as usize) - 1) * row;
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
        let b = &self.blocks[il];
        if b.dsa {
            let row = 2 * (self.idx_dim as usize) * size_of::<f32>();
            let part = ((self.kpool as usize) - 1) * row;
            let mut off = core.state_n * size_of::<f32>();
            for j in 0..il {
                if self.blocks[j].dsa {
                    off += part;
                }
            }
            if off + part > dst.len() {
                bail!(
                    "save_layer: destination buffer too small ({} < {})",
                    dst.len(),
                    off + part
                );
            }
            dst[off..off + part].fill(0);
            let kpool = self.kpool as i64;
            let ring = self.ring as i64;
            let start = pos - pos % kpool;
            for p in start..pos {
                let d_off = off + ((p % kpool) as usize) * row;
                let s_ptr = b.ring + (((p % ring) as usize) * row) as u64;
                unsafe {
                    memcpy_d2h_sync_raw(dst.as_mut_ptr().add(d_off), s_ptr, row)?;
                }
            }
            return Ok(());
        }
        let n = 3 * (self.d_inner as usize) * (K_CONV - 1)
            + (self.n_head as usize) * (self.kda_dim as usize) * (self.kda_dim as usize);
        let off = (b.conv - core.state) as usize;
        let bytes = n * size_of::<f32>();
        if off + bytes > dst.len() {
            bail!(
                "save_layer: destination buffer too small ({} < {})",
                dst.len(),
                off + bytes
            );
        }
        unsafe {
            memcpy_d2h_sync_raw(dst.as_mut_ptr().add(off), b.conv, bytes)?;
        }
        Ok(())
    }

    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()> {
        let conv_n = 3 * (self.d_inner as usize) * (K_CONV - 1);
        let s_n = (self.n_head as usize) * (self.kda_dim as usize) * (self.kda_dim as usize);
        self.ring = (core.rows as i32) + self.kpool;
        let ring_n = (self.ring as usize) * 2 * (self.idx_dim as usize);
        let mut ring = core.seq_alloc(self.n_dsa * ring_n * size_of::<f32>(), "the indexer cache")?;
        let mut st = core.state;
        let f32_sz = size_of::<f32>() as u64;

        for il in 0..self.blocks.len() {
            if !core.runs(il) {
                continue;
            }
            let b = &mut self.blocks[il];
            if b.dsa {
                b.lat = core.kv_alloc((self.kv_rank as usize) * size_of::<u16>(), 1)?;
                b.pool = core.kv_alloc((self.idx_dim as usize) * size_of::<f32>(), self.kpool)?;
                b.ring = ring;
                ring += (ring_n as u64) * f32_sz;
            } else {
                b.conv = st;
                st += (conv_n as u64) * f32_sz;
                b.s = st;
                st += (s_n as u64) * f32_sz;
            }
        }

        self.score_stride = core.opt.max_context / self.kpool + 1;
        self.score_rows = (K_SCORE_BYTES / ((self.score_stride as usize) * size_of::<f32>()))
            .clamp(1, core.rows.max(1)) as i32;
        self.sel_stride = self.idx_top_k + self.kpool;
        if self.sel == 0 {
            self.sel = core.dmalloc(
                core.rows * (self.sel_stride as usize) * size_of::<i32>(),
                "scratch",
            )?;
        }
        Ok(())
    }

    fn card_row_bytes(&self, _core: &EngineCore) -> usize {
        self.n_dsa
            * ((self.kv_rank as usize) * size_of::<u16>()
                + (self.idx_dim as usize) * size_of::<f32>())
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
        let rows = n as usize;
        let need = rows * self.card_row_bytes(core);
        if dst.len() < need {
            bail!(
                "save_rows: destination buffer too small ({} < {need})",
                dst.len()
            );
        }
        unsafe { stream_synchronize(core.st)? };
        let lat = (self.kv_rank as usize) * size_of::<u16>();
        let key = (self.idx_dim as usize) * size_of::<f32>();
        let at = first as usize;
        let kpool = self.kpool as i64;
        let p0 = first / kpool;
        let p1 = (first + n) / kpool;
        let mut out = dst;

        for b in &self.blocks {
            if !b.dsa || rows == 0 {
                continue;
            }
            unsafe {
                memcpy_d2h_sync_raw(out.as_mut_ptr(), b.lat + (at * lat) as u64, rows * lat)?;
            }
            out = &mut out[rows * lat..];
            out[..rows * key].fill(0);
            if p1 > p0 {
                let dst_off = ((p0 * kpool + kpool - 1 - first) as usize) * key;
                let src_ptr =
                    b.pool + ((p0 as usize) * (self.idx_dim as usize) * size_of::<f32>()) as u64;
                ck(
                    unsafe {
                        cudaMemcpy2D(
                            out.as_mut_ptr().add(dst_off).cast(),
                            (self.kpool as usize) * key,
                            src_ptr as *const c_void,
                            key,
                            key,
                            (p1 - p0) as usize,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                        )
                    },
                    "save rows",
                )?;
            }
            out = &mut out[rows * key..];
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
            bail!("load_rows: source buffer too small ({} < {need})", src.len());
        }
        core.cover(first + n)?;
        unsafe { stream_synchronize(core.st)? };
        let lat = (self.kv_rank as usize) * size_of::<u16>();
        let key = (self.idx_dim as usize) * size_of::<f32>();
        let at = first as usize;
        let rows = n as usize;
        let skip = (first - from) as usize;
        let all = count as usize;
        let kpool = self.kpool as i64;
        let p0 = first / kpool;
        let p1 = (first + n) / kpool;
        let mut inp = src;

        for b in &self.blocks {
            if !b.dsa || rows == 0 {
                continue;
            }
            unsafe {
                memcpy_h2d_sync_raw(
                    b.lat + (at * lat) as u64,
                    inp.as_ptr().add(skip * lat),
                    rows * lat,
                )?;
            }
            inp = &inp[all * lat..];
            if p1 > p0 {
                let dst_ptr =
                    b.pool + ((p0 as usize) * (self.idx_dim as usize) * size_of::<f32>()) as u64;
                let src_off = ((p0 * kpool + kpool - 1 - from) as usize) * key;
                ck(
                    unsafe {
                        cudaMemcpy2D(
                            dst_ptr as *mut c_void,
                            key,
                            inp.as_ptr().add(src_off).cast(),
                            (self.kpool as usize) * key,
                            key,
                            (p1 - p0) as usize,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                        )
                    },
                    "load rows",
                )?;
            }
            inp = &inp[all * key..];
        }
        Ok(())
    }

    fn assign_scratch(&mut self, core: &mut EngineCore) {
        let n = core.rows;
        let d = n * (self.d_inner as usize);
        self.mix = core.fbuf(n * (K_HC * (2 + K_HC) + 1));
        self.hcw = core.fbuf(n * (K_HC + K_HC * K_HC));

        self.proj = core.fbuf(3 * d);
        self.qkv = core.fbuf(3 * d);
        self.fa = core.fbuf(n * (self.gate_rank as usize));
        self.ga = core.fbuf(n * (self.gate_rank as usize));
        self.g1 = core.fbuf(d);
        self.g2 = core.fbuf(d);
        self.beta = core.fbuf(n * (self.n_head as usize));
        self.gated = core.fbuf(d);

        self.t1 = core.fbuf(n * (self.q_rank as usize));
        self.qr = core.fbuf(n * (self.q_rank as usize));
        self.q = core.fbuf(n * (self.n_head as usize) * (self.mla_k as usize));
        self.t2 = core.fbuf(n * (self.kv_rank as usize));
        self.kv = core.fbuf(n * (self.kv_rank as usize));
        self.qabs = core.fbuf(n * (self.n_head as usize) * (self.kv_rank as usize));
        self.kqv = core.fbuf(n * (self.n_head as usize) * (self.kv_rank as usize));
        self.vout = core.fbuf(n * (self.n_head as usize) * (self.mla_v as usize));
        self.ikr = core.fbuf(n * (self.idx_dim as usize));
        self.ik = core.fbuf(n * (self.idx_dim as usize));
        self.ig = core.fbuf(n * (self.idx_dim as usize));
        self.iq = core.fbuf(n * (self.idx_heads as usize) * (self.idx_dim as usize));
        self.iw = core.fbuf(n * (self.idx_heads as usize));
        self.score = core.fbuf((self.score_rows as usize) * (self.score_stride as usize));
        let keys =
            (core.opt.max_context as usize).min((self.idx_top_k + self.kpool - 1).max(0) as usize);
        self.akeys_n = n.min(K_ATTN_ROWS) * keys * (self.kv_rank as usize);
        self.akeys = core.fbuf(self.akeys_n);
        self.ascore = core.fbuf(n.min(K_ATTN_ROWS) * keys * (self.n_head as usize));
    }

    fn widest(&self) -> usize {
        [
            self.d_inner,
            self.n_head * self.mla_v,
            self.n_head * self.mla_k,
            self.q_rank,
            self.kv_rank,
            self.gate_rank as i32,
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
            dsa,
            hc_attn_fn,
            hc_attn_scale,
            hc_attn_base,
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
        ) = {
            let b = &self.blocks[il];
            (
                b.dsa,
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

        if dsa {
            self.dsa(core, il, core.pos, n)?;
        } else {
            self.kda(core, il, n)?;
        }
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

        if !core.layers[il].moe {
            self.dense_ffn(core, il, n)?;
            core.dbg("ffn", il as isize, core.fo, core.n_embd);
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
                "strata_hc_post(dense_ffn)",
            )?;
        } else if !core.batched(il, n) {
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
            "strata_hc_post(tail)",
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
        let src = core.r + (first * K_HC * core.n_embd * size_of::<f32>()) as u64;
        check_rc(
            unsafe {
                strata_hc_mean(
                    src as *const f32,
                    core.cur as *mut f32,
                    core.n_embd as i32,
                    rows as i32,
                    core.st,
                )
            },
            "strata_hc_mean",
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
        _token: i32,
        ids: &mut [i32],
        w: &mut [f32],
        tmp: &mut [f32],
    ) {
        let n_expert = core.n_expert;
        let n_used = core.n_used;
        let bias = self.blocks.get(il).map(|b| b.probs_b.as_slice()).unwrap_or(&[]);
        let (probs, pick) = tmp.split_at_mut(n_expert);
        let probs = &mut probs[..n_expert];
        let pick = &mut pick[..n_expert];

        for e in 0..n_expert {
            probs[e] = 1.0 / (1.0 + (-logits[e]).exp());
            pick[e] = probs[e] + bias.get(e).copied().unwrap_or(0.0);
        }
        let mut sum = 0.0f32;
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
        let probs_b_dev = self.blocks[il].probs_b_dev;
        check_rc(
            unsafe {
                strata_route_rows(
                    core.rl as *const f32,
                    core.n_expert as i32,
                    core.n_used as i32,
                    n as i32,
                    1,
                    1.0,
                    probs_b_dev.p as *const f32,
                    ptr::null(),
                    i32::from(self.w_norm),
                    self.w_scale,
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
        let sh_gate = core.layers[il].sh_gate;
        let sh_up = core.layers[il].sh_up;
        let sh_down = core.layers[il].sh_down;
        core.lin(&sh_gate, core.xn, core.g, n, core.xq, 0, false)?;
        core.lin(&sh_up, core.xn, core.u, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_swiglu_clamp(
                    core.g as *const f32,
                    core.u as *const f32,
                    core.h as *mut f32,
                    (n * core.n_ff_exp) as i32,
                    core.clamp_shexp[il],
                    core.st,
                )
            },
            "strata_swiglu_clamp(moe_shared)",
        )?;
        core.lin(&sh_down, core.h, core.fo, n, 0, 0, false)
    }

    fn block_attend(&mut self, core: &mut EngineCore, pos: i64, n: usize) -> Result<()> {
        self.dsa(core, core.n_layer, pos, n)
    }

    fn block_rows(&mut self, core: &mut EngineCore, pos: i64, n: usize) -> Result<()> {
        self.dsa_store(core, core.n_layer, pos, n)
    }

    fn batch_heads(&self) -> bool {
        true
    }

    fn tensor_alias(&self, name: &str) -> Option<&'static [&'static str]> {
        glm5next_tensor_alias(name)
    }

    fn meta_alias(&self, key: &str) -> Option<&'static [&'static str]> {
        glm5next_meta_alias(key)
    }
}
