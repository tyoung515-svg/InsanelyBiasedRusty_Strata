//! Liquid AI LFM2 MoE (`"lfm2moe"`, e.g. LFM2.5-24B-A2B) architecture implementation.
//!
//! Single residual stream. Most layers mix tokens with a gated 3-tap causal short convolution;
//! attention layers use GQA with per-head Q/K RMSNorm and RoPE over FP16 KV caches.
//! Leading `leading_dense_block_count` layers use a dense SwiGLU FFN; remaining layers use
//! sigmoid-gated routed experts with selection bias (`exp_probs_b.bias`) and no shared expert.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use anyhow::{anyhow, bail, Result};
use strata_cuda::runtime::{memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, stream_synchronize};
use strata_gguf::MetaValue;
use strata_ple::{shape_of, Want, K_TYPE_F32};

use crate::arch::ArchModel;
use crate::core::{Dev, EngineCore, K_STAGE_ROWS};
use crate::kernels::{
    check_rc, strata_attend, strata_attend_batch, strata_attend_split_floats, strata_axpy,
    strata_copy2, strata_head_norm_rope, strata_native_add_rms_norm_q8_1, strata_rms_norm,
    strata_route_rows, strata_shortconv, strata_store_f16, strata_store_f16_at, strata_sum_threads,
    strata_swiglu_clamp,
};

const K_TAPS: usize = 3;
const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;
const K_SCORE_FLOATS: usize = 16usize << 20;

#[inline]
fn meta_bool(v: &MetaValue) -> Option<bool> {
    v.as_bool().or_else(|| v.as_i64().map(|x| x != 0))
}

#[inline]
fn meta_f32(v: &MetaValue) -> Option<f32> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .or_else(|| v.as_u64().map(|x| x as f64))
        .map(|f| f as f32)
}

#[derive(Default)]
struct Block {
    attn: bool,
    wo: Dev,
    // short convolution
    in_proj: Dev,
    conv: Dev,
    past: u64,
    // attention
    wq: Dev,
    wk: Dev,
    wv: Dev,
    q_norm: Dev,
    k_norm: Dev,
    keys: u64,
    vals: u64,
    // dense layer's FFN
    ffn_gate: Dev,
    ffn_up: Dev,
    ffn_down: Dev,
    // routed experts: bias added to the sigmoid gates for top-k selection
    probs_b: Vec<f32>,
    probs_b_dev: Dev,
}

pub struct Lfm2Moe {
    n_layers_total: usize,
    n_embd: usize,
    blocks: Vec<Block>,
    kv_heads: Vec<i32>,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_rot: usize,
    n_dense: usize,
    theta_scale: f32,
    w_norm: bool,
    w_scale: f32,
    n_conv: usize,
    n_attn: usize,
    chunk: usize,

    // device scratch
    proj: u64,
    cv: u64,
    qraw: u64,
    q: u64,
    kraw: u64,
    k: u64,
    v: u64,
    att: u64,
    score: u64,
    awork: u64,
    score_n: usize,
}

impl Default for Lfm2Moe {
    fn default() -> Self {
        Self::new()
    }
}

impl Lfm2Moe {
    pub fn new() -> Self {
        Self {
            n_layers_total: 0,
            n_embd: 0,
            blocks: Vec::new(),
            kv_heads: Vec::new(),
            n_head: 0,
            n_kv: 0,
            head_dim: 0,
            n_rot: 0,
            n_dense: 0,
            theta_scale: 0.0,
            w_norm: true,
            w_scale: 0.0,
            n_conv: 0,
            n_attn: 0,
            chunk: 1,
            proj: 0,
            cv: 0,
            qraw: 0,
            q: 0,
            kraw: 0,
            k: 0,
            v: 0,
            att: 0,
            score: 0,
            awork: 0,
            score_n: 0,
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

    pub fn n_dense(&self) -> usize {
        self.n_dense
    }

    pub fn theta_scale(&self) -> f32 {
        self.theta_scale
    }

    pub fn w_norm(&self) -> bool {
        self.w_norm
    }

    pub fn w_scale(&self) -> f32 {
        self.w_scale
    }

    pub fn kv_heads(&self) -> &[i32] {
        &self.kv_heads
    }

    pub fn n_conv(&self) -> usize {
        self.n_conv
    }

    pub fn n_attn(&self) -> usize {
        self.n_attn
    }

    pub fn configure_layer_counts(&mut self, n_conv: usize, n_attn: usize) {
        self.n_conv = n_conv;
        self.n_attn = n_attn;
    }

    pub fn set_probs_bias(&mut self, il: usize, bias: Vec<f32>) {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        self.blocks[il].probs_b = bias;
    }

    fn conv(&self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (in_proj, conv_w, wo, past) = {
            let b = &self.blocks[il];
            (b.in_proj, b.conv, b.wo, b.past)
        };
        core.lin(&in_proj, core.xn, self.proj, n, core.xq, 0, false)?;
        if let Some(rows_len) = core.rows_of.as_ref().map(|v| v.len()) {
            let count = n.min(rows_len);
            for i in 0..count {
                let seq = core.rows_of.as_ref().unwrap()[i].seq;
                let st_ptr = core.seq_state(seq, past);
                let bcx = self.proj + (i * 3 * self.n_embd * size_of::<f32>()) as u64;
                let out = self.cv + (i * self.n_embd * size_of::<f32>()) as u64;
                check_rc(
                    unsafe {
                        strata_shortconv(
                            bcx as *const f32,
                            st_ptr as *mut f32,
                            conv_w.p as *const f32,
                            out as *mut f32,
                            self.n_embd as i32,
                            1,
                            core.st,
                            ptr::null_mut(),
                            0,
                            0,
                        )
                    },
                    "strata_shortconv(rows)",
                )?;
            }
        } else {
            let snap = if core.snap_bits != 0 {
                (core.snap_at + (past - core.state)) as *mut f32
            } else {
                ptr::null_mut()
            };
            check_rc(
                unsafe {
                    strata_shortconv(
                        self.proj as *const f32,
                        past as *mut f32,
                        conv_w.p as *const f32,
                        self.cv as *mut f32,
                        self.n_embd as i32,
                        n as i32,
                        core.st,
                        snap,
                        core.rec_n,
                        core.snap_bits,
                    )
                },
                "strata_shortconv",
            )?;
        }
        core.lin(&wo, self.cv, core.ao, n, 0, 0, false)
    }

    fn attn(&self, core: &mut EngineCore, il: usize, pos: i64, n: usize) -> Result<()> {
        if core.rows_of.is_some() {
            return self.attn_rows(core, il, n);
        }
        let (wq, wk, wv, q_norm, k_norm, wo, keys, vals) = {
            let b = &self.blocks[il];
            (b.wq, b.wk, b.wv, b.q_norm, b.k_norm, b.wo, b.keys, b.vals)
        };
        let at: *const i64 = if core.recording {
            core.at_dev as *const i64
        } else {
            ptr::null()
        };
        let at_rot: *const i64 = if at.is_null() {
            ptr::null()
        } else {
            unsafe { at.add(1) }
        };

        core.lin(&wq, core.xn, self.qraw, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_head_norm_rope(
                    self.qraw as *const f32,
                    self.head_dim as i32,
                    q_norm.p as *const f32,
                    self.q as *mut f32,
                    self.head_dim as i32,
                    self.n_head as i32,
                    self.n_rot as i32,
                    self.theta_scale,
                    pos,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    ptr::null(),
                    ptr::null(),
                    1,
                    at_rot,
                )
            },
            "strata_head_norm_rope(q)",
        )?;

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
                    pos,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    ptr::null(),
                    ptr::null(),
                    1,
                    at_rot,
                )
            },
            "strata_head_norm_rope(k)",
        )?;

        core.lin(&wv, core.xn, self.v, n, core.xq, 0, false)?;
        let kv_elems = (self.n_kv * self.head_dim) as i32;
        if !at.is_null() {
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        self.k as *const f32,
                        keys as *mut u16,
                        kv_elems,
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
                        kv_elems,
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
                        kv_elems,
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
                        kv_elems,
                        pos,
                        n as i32,
                        core.st,
                    )
                },
                "strata_store_f16(v)",
            )?;
        }

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        if n >= K_STAGE_ROWS {
            let sf = self.chunk * self.n_head * (core.opt.max_context.max(0) as usize);
            check_rc(
                unsafe {
                    strata_attend_batch(
                        core.blas,
                        self.q as *const f32,
                        keys as *const u16,
                        vals as *const u16,
                        pos,
                        n as i32,
                        self.score as *mut f32,
                        sf,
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
                        ptr::null(),
                        ptr::null(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        0,
                    )
                },
                "strata_attend_batch",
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
                        keys as *const u16,
                        vals as *const u16,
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
                        self.score_n,
                        ptr::null(),
                        ptr::null(),
                    )
                },
                "strata_attend",
            )?;
        }
        core.lin(&wo, self.att, core.ao, n, 0, 0, false)
    }

    fn attn_rows(&self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (wq, wk, wv, q_norm, k_norm, wo, keys, vals) = {
            let b = &self.blocks[il];
            (b.wq, b.wk, b.wv, b.q_norm, b.k_norm, b.wo, b.keys, b.vals)
        };
        core.lin(&wq, core.xn, self.qraw, n, core.xq, 0, false)?;
        core.lin(&wk, core.xn, self.kraw, n, core.xq, 0, false)?;
        core.lin(&wv, core.xn, self.v, n, core.xq, 0, false)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let kv = self.n_kv * self.head_dim;
        let hq = self.n_head * self.head_dim;

        for i in 0..n {
            let r = core.rows_of.as_ref().unwrap()[i];
            let ai = (core.at_dev + (2 * i * size_of::<i64>()) as u64) as *const i64;
            let ai_rot = unsafe { ai.add(1) };
            let qraw_i = self.qraw + (i * hq * size_of::<f32>()) as u64;
            let q_i = self.q + (i * hq * size_of::<f32>()) as u64;
            let kraw_i = self.kraw + (i * kv * size_of::<f32>()) as u64;
            let k_i = self.k + (i * kv * size_of::<f32>()) as u64;
            let v_i = self.v + (i * kv * size_of::<f32>()) as u64;
            let att_i = self.att + (i * hq * size_of::<f32>()) as u64;

            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        qraw_i as *const f32,
                        self.head_dim as i32,
                        q_norm.p as *const f32,
                        q_i as *mut f32,
                        self.head_dim as i32,
                        self.n_head as i32,
                        self.n_rot as i32,
                        self.theta_scale,
                        0,
                        1,
                        core.rms_eps,
                        core.st,
                        ptr::null(),
                        ptr::null(),
                        1,
                        ai_rot,
                    )
                },
                "strata_head_norm_rope(rows q)",
            )?;
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        kraw_i as *const f32,
                        self.head_dim as i32,
                        k_norm.p as *const f32,
                        k_i as *mut f32,
                        self.head_dim as i32,
                        self.n_kv as i32,
                        self.n_rot as i32,
                        self.theta_scale,
                        0,
                        1,
                        core.rms_eps,
                        core.st,
                        ptr::null(),
                        ptr::null(),
                        1,
                        ai_rot,
                    )
                },
                "strata_head_norm_rope(rows k)",
            )?;

            let kc = core.seq_buf(r.seq, keys);
            let vc = core.seq_buf(r.seq, vals);
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        k_i as *const f32,
                        kc as *mut u16,
                        kv as i32,
                        ai,
                        1,
                        0,
                        core.st,
                    )
                },
                "strata_store_f16_at(rows k)",
            )?;
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        v_i as *const f32,
                        vc as *mut u16,
                        kv as i32,
                        ai,
                        1,
                        0,
                        core.st,
                    )
                },
                "strata_store_f16_at(rows v)",
            )?;

            let keep = core.pos;
            core.pos = r.pos;
            let sized = core.room(1) as i32;
            core.pos = keep;

            check_rc(
                unsafe {
                    strata_attend(
                        q_i as *const f32,
                        kc as *const u16,
                        vc as *const u16,
                        r.pos,
                        1,
                        self.score as *mut f32,
                        self.chunk as i32,
                        att_i as *mut f32,
                        self.head_dim as i32,
                        self.n_head as i32,
                        self.n_kv as i32,
                        scale,
                        core.st,
                        0,
                        0,
                        0,
                        ai,
                        sized,
                        self.score_n,
                        ptr::null(),
                        ptr::null(),
                    )
                },
                "strata_attend(rows)",
            )?;
        }
        core.lin(&wo, self.att, core.ao, n, 0, 0, false)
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

impl ArchModel for Lfm2Moe {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()> {
        core.load_shape()?;
        self.n_layers_total = core.n_layer + usize::from(core.block_layer);
        self.n_embd = core.n_embd;

        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("unsupported model: {what}");
            }
            Ok(())
        };

        let n_head = core.shape_i("attention.head_count")?;
        need(
            n_head > 0 && (self.n_embd as i32) % n_head == 0 && n_head <= 256,
            "bad attention.head_count",
        )?;
        self.n_head = n_head as usize;
        self.head_dim = self.n_embd / self.n_head;
        self.n_rot = self.head_dim;

        let kv = core
            .meta_in(false, "attention.head_count_kv")
            .and_then(|v| v.as_array())
            .filter(|items| items.len() >= core.n_layer)
            .ok_or_else(|| {
                anyhow!("unsupported model: attention.head_count_kv has no value for every layer")
            })?;
        self.n_kv = 0;
        self.kv_heads = vec![0i32; core.n_layer];
        for il in 0..core.n_layer {
            let h = kv[il]
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| anyhow!("unsupported model: bad attention.head_count_kv entry"))?;
            need(
                h == 0 || (h > 0 && n_head % h == 0),
                "a layer's key heads do not divide its query heads",
            )?;
            need(
                h == 0 || self.n_kv == 0 || (h as usize) == self.n_kv,
                "the attention layers have different key heads",
            )?;
            if h > 0 {
                self.n_kv = h as usize;
            }
            self.kv_heads[il] = h;
        }
        need(self.n_kv > 0, "no attention layer")?;
        need(self.head_dim % 2 == 0 && self.head_dim <= 256, "bad head size")?;
        need(
            core.shape_i("shortconv.l_cache")? == K_TAPS as i32,
            "shortconv.l_cache is not 3",
        )?;
        need(
            core.shape_i("expert_gating_func")? == 2,
            "the expert gate is not a sigmoid",
        )?;

        let dense = core
            .meta_in(false, "leading_dense_block_count")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        need(
            dense >= 0 && (dense as usize) < core.n_layer,
            "bad leading_dense_block_count",
        )?;
        self.n_dense = dense as usize;
        core.n_ff = if self.n_dense > 0 {
            usize::try_from(core.shape_i("feed_forward_length")?)
                .map_err(|_| anyhow!("unsupported model: bad feed_forward_length"))?
        } else {
            0
        };

        self.w_norm = core
            .meta_in(false, "expert_weights_norm")
            .and_then(meta_bool)
            .unwrap_or(true);
        self.w_scale = core
            .meta_in(false, "expert_weights_scale")
            .and_then(meta_f32)
            .unwrap_or(0.0);
        self.theta_scale = core
            .shape_f("rope.freq_base")?
            .powf(-2.0f32 / (self.n_rot as f32));

        // This architecture puts no limit on SwiGLU's inputs.
        core.clamp_exp = vec![f32::INFINITY; core.n_layer + 1];
        core.clamp_shexp = core.clamp_exp.clone();

        self.blocks = (0..self.n_layers_total).map(|_| Block::default()).collect();
        self.n_conv = 0;
        self.n_attn = 0;
        Ok(())
    }

    fn begin_pass(&mut self) {
        self.blocks = (0..self.n_layers_total).map(|_| Block::default()).collect();
        self.n_conv = 0;
        self.n_attn = 0;
    }

    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()> {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        let n_embd = self.n_embd as i64;
        let attn_norm = core.upload(
            core.tensor(Some(il), "attn_norm.weight", None),
            &format!("blk.{il}.attn_norm.weight"),
            n_embd,
            1,
            Want::F32,
            None,
        )?;
        let ffn_norm = core.upload(
            core.tensor(Some(il), "ffn_norm.weight", None),
            &format!("blk.{il}.ffn_norm.weight"),
            n_embd,
            1,
            Want::F32,
            None,
        )?;
        core.layers[il].attn_norm = attn_norm;
        core.layers[il].ffn_norm = ffn_norm;
        core.layers[il].fixed = true;

        let mut b = Block::default();
        b.attn = self.kv_heads.get(il).copied().unwrap_or(0) > 0;
        if b.attn {
            b.wq = core.upload(
                core.tensor(Some(il), "attn_q.weight", None),
                &format!("blk.{il}.attn_q.weight"),
                n_embd,
                (self.n_head * self.head_dim) as i64,
                Want::AnyMat,
                None,
            )?;
            b.wk = core.upload(
                core.tensor(Some(il), "attn_k.weight", None),
                &format!("blk.{il}.attn_k.weight"),
                n_embd,
                (self.n_kv * self.head_dim) as i64,
                Want::AnyMat,
                None,
            )?;
            b.wv = core.upload(
                core.tensor(Some(il), "attn_v.weight", None),
                &format!("blk.{il}.attn_v.weight"),
                n_embd,
                (self.n_kv * self.head_dim) as i64,
                Want::AnyMat,
                None,
            )?;
            b.q_norm = core.upload(
                core.tensor(Some(il), "attn_q_norm.weight", None),
                &format!("blk.{il}.attn_q_norm.weight"),
                self.head_dim as i64,
                1,
                Want::F32,
                None,
            )?;
            b.k_norm = core.upload(
                core.tensor(Some(il), "attn_k_norm.weight", None),
                &format!("blk.{il}.attn_k_norm.weight"),
                self.head_dim as i64,
                1,
                Want::F32,
                None,
            )?;
            b.wo = core.upload(
                core.tensor(Some(il), "attn_output.weight", None),
                &format!("blk.{il}.attn_output.weight"),
                (self.n_head * self.head_dim) as i64,
                n_embd,
                Want::AnyMat,
                None,
            )?;
            self.n_attn += 1;
        } else {
            b.in_proj = core.upload(
                core.tensor(Some(il), "shortconv.in_proj.weight", None),
                &format!("blk.{il}.shortconv.in_proj.weight"),
                n_embd,
                3 * n_embd,
                Want::AnyMat,
                None,
            )?;
            b.conv = core.upload(
                core.tensor(Some(il), "shortconv.conv.weight", None),
                &format!("blk.{il}.shortconv.conv.weight"),
                K_TAPS as i64,
                n_embd,
                Want::F32,
                None,
            )?;
            b.wo = core.upload(
                core.tensor(Some(il), "shortconv.out_proj.weight", None),
                &format!("blk.{il}.shortconv.out_proj.weight"),
                n_embd,
                n_embd,
                Want::AnyMat,
                None,
            )?;
            self.n_conv += 1;
        }

        if il < self.n_dense {
            let n_ff = core.n_ff as i64;
            b.ffn_gate = core.upload(
                core.tensor(Some(il), "ffn_gate.weight", None),
                &format!("blk.{il}.ffn_gate.weight"),
                n_embd,
                n_ff,
                Want::AnyMat,
                None,
            )?;
            b.ffn_up = core.upload(
                core.tensor(Some(il), "ffn_up.weight", None),
                &format!("blk.{il}.ffn_up.weight"),
                n_embd,
                n_ff,
                Want::AnyMat,
                None,
            )?;
            b.ffn_down = core.upload(
                core.tensor(Some(il), "ffn_down.weight", None),
                &format!("blk.{il}.ffn_down.weight"),
                n_ff,
                n_embd,
                Want::AnyMat,
                None,
            )?;
            self.blocks[il] = b;
            return Ok(());
        }

        core.load_moe(il, false)?;
        let bias_tr = core.tensor(Some(il), "exp_probs_b.bias", None);
        let Some(bias_tr) = bias_tr else {
            bail!(
                "blk.{il}.exp_probs_b.bias is missing, expected F32 [{}]",
                core.n_expert
            );
        };
        if bias_tr.dtype_id() != K_TYPE_F32 || bias_tr.elements() as usize != core.n_expert {
            bail!(
                "blk.{il}.exp_probs_b.bias is {}, expected F32 [{}]",
                shape_of(&bias_tr.info),
                core.n_expert
            );
        }
        let _ = core.tensor_payload(&bias_tr)?;
        b.probs_b = vec![0.0; core.n_expert];
        {
            let raw = core.tensor_data(&bias_tr)?;
            for (dst, chunk) in b.probs_b.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        b.probs_b_dev = core.upload(
            Some(bias_tr),
            &format!("blk.{il}.exp_probs_b.bias"),
            core.n_expert as i64,
            1,
            Want::F32,
            None,
        )?;
        self.blocks[il] = b;
        Ok(())
    }

    fn snaps_spread(&self) -> bool {
        true
    }

    fn recurrent_floats(&self) -> usize {
        self.n_conv * 2 * self.n_embd
    }

    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()> {
        let row = self.n_kv * self.head_dim * size_of::<u16>();
        let mut st = core.state;
        let past_bytes = (2 * self.n_embd * size_of::<f32>()) as u64;
        for il in 0..self.blocks.len() {
            if !core.runs(il) {
                continue;
            }
            let b = &mut self.blocks[il];
            if b.attn {
                b.keys = core.kv_alloc(row, 1)?;
                b.vals = core.kv_alloc(row, 1)?;
            } else {
                b.past = st;
                st += past_bytes;
            }
        }
        let denom = self.n_head * (core.opt.max_context.max(1) as usize);
        self.chunk = (K_SCORE_FLOATS / denom).clamp(1, core.rows.max(1));
        Ok(())
    }

    fn card_row_bytes(&self, _core: &EngineCore) -> usize {
        self.n_attn * 2 * self.n_kv * self.head_dim * size_of::<u16>()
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
        let row = self.n_kv * self.head_dim * size_of::<u16>();
        let at = (first as usize) * row;
        let bytes = (n as usize) * row;
        let mut out = dst;
        for b in &self.blocks {
            if b.keys == 0 || bytes == 0 {
                continue;
            }
            for cache in [b.keys, b.vals] {
                if out.len() < bytes {
                    bail!("save_rows: destination buffer too small");
                }
                unsafe {
                    memcpy_d2h_sync_raw(out.as_mut_ptr(), cache + at as u64, bytes)?;
                }
                out = &mut out[bytes..];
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
        let row = self.n_kv * self.head_dim * size_of::<u16>();
        let at = (first as usize) * row;
        let bytes = (n as usize) * row;
        let skip = ((first - from) as usize) * row;
        let all = (count as usize) * row;
        let mut inp = src;
        for b in &self.blocks {
            if b.keys == 0 || bytes == 0 {
                continue;
            }
            for cache in [b.keys, b.vals] {
                if inp.len() < skip + bytes || inp.len() < all {
                    bail!("load_rows: source buffer too small");
                }
                unsafe {
                    memcpy_h2d_sync_raw(cache + at as u64, inp.as_ptr().add(skip), bytes)?;
                }
                inp = &inp[all..];
            }
        }
        Ok(())
    }

    fn save_layer(
        &self,
        core: &mut EngineCore,
        il: usize,
        _pos: i64,
        dst: &mut [u8],
    ) -> Result<()> {
        let b = &self.blocks[il];
        if b.past == 0 {
            return Ok(());
        }
        let off = (b.past - core.state) as usize;
        let bytes = 2 * self.n_embd * size_of::<f32>();
        if off + bytes > dst.len() {
            bail!(
                "save_layer: destination buffer too small ({} < {})",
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
        let n = core.rows;
        let heads = n * self.n_head * self.head_dim;
        let kv = n * self.n_kv * self.head_dim;
        self.proj = core.fbuf(n * 3 * self.n_embd);
        self.cv = core.fbuf(n * self.n_embd);
        self.qraw = core.fbuf(heads);
        self.q = core.fbuf(heads);
        self.kraw = core.fbuf(kv);
        self.k = core.fbuf(kv);
        self.v = core.fbuf(kv);
        self.att = core.fbuf(heads);
        let split_floats = unsafe {
            strata_attend_split_floats(
                self.chunk as i32,
                self.n_head as i32,
                core.opt.max_context,
                self.head_dim as i32,
            )
        };
        self.score_n =
            (self.chunk * self.n_head * (core.opt.max_context.max(0) as usize)).max(split_floats);
        self.score = core.fbuf(self.score_n);
        if n >= K_STAGE_ROWS {
            self.awork = core.fbuf(heads + heads / 2 + 1 + 3 * n * self.n_head);
        } else {
            self.awork = 0;
        }
    }

    fn widest(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn streams(&self) -> usize {
        1
    }

    fn shift_rows(&mut self, core: &mut EngineCore, by: isize) {
        core.shift_rows(by);
    }

    fn layer_head(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let is_attn = self.blocks[il].attn;
        let attn_norm_p = core.layers[il].attn_norm.p;
        let ffn_norm_p = core.layers[il].ffn_norm.p;
        let threads = unsafe { strata_sum_threads(core.n_embd as i32) };

        check_rc(
            unsafe {
                strata_native_add_rms_norm_q8_1(
                    core.r as *mut f32,
                    ptr::null(),
                    attn_norm_p as *const f32,
                    core.xn as *mut f32,
                    core.xq as *mut c_void,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    threads,
                    core.st,
                )
            },
            "strata_native_add_rms_norm_q8_1(attn_in)",
        )?;
        core.dbg("attn_in", il as isize, core.xn, core.n_embd);

        if is_attn {
            self.attn(core, il, core.pos, n)?;
        } else {
            self.conv(core, il, n)?;
        }
        core.dbg("attn", il as isize, core.ao, core.n_embd);

        check_rc(
            unsafe {
                strata_native_add_rms_norm_q8_1(
                    core.r as *mut f32,
                    core.ao as *const f32,
                    ffn_norm_p as *const f32,
                    core.xn as *mut f32,
                    core.xq as *mut c_void,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    threads,
                    core.st,
                )
            },
            "strata_native_add_rms_norm_q8_1(ffn_in)",
        )?;
        core.dbg("ffn_in", il as isize, core.xn, core.n_embd);

        if !core.layers[il].moe {
            self.dense_ffn(core, il, n)?;
            core.dbg("ffn", il as isize, core.fo, core.n_embd);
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
                "strata_axpy(dense_ffn)",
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
                strata_axpy(
                    core.fo as *const f32,
                    1.0,
                    core.r as *mut f32,
                    (n * core.n_embd) as i32,
                    1,
                    core.st,
                )
            },
            "strata_axpy(layer_tail)",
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
        let src = core.r + (first * core.n_embd * size_of::<f32>()) as u64;
        check_rc(
            unsafe {
                strata_rms_norm(
                    src as *const f32,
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

    fn moe_shared(&mut self, core: &mut EngineCore, _il: usize, n: usize) -> Result<()> {
        core.zero_vram(core.fo, n * self.n_embd * size_of::<f32>())
    }

    fn head_key(&self, core: &EngineCore, il: usize, n: usize) -> usize {
        if self.blocks[il].attn {
            core.room_key(n)
        } else {
            0
        }
    }

    fn batch_heads(&self) -> bool {
        true
    }

    fn tensor_alias(&self, name: &str) -> Option<&'static [&'static str]> {
        match name {
            "output_norm.weight" => Some(&["token_embd_norm.weight"]),
            _ => None,
        }
    }
}
