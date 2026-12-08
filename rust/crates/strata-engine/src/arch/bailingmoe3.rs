//! InclusionAI Ling-3.0-tiny / BailingMoE3 (`"bailingmoe3"` and `"bailingmoe3_loop"`).
//!
//! Single residual stream, 3:1 hybrid KDA (Kimi Delta Attention) + dense MLA (Multi-Head Latent
//! Attention with interleaved RoPE and per-head sigmoid output gate), leading dense FFN layers
//! followed by routed MoE + shared expert. For `"bailingmoe3_loop"`, physical core layers
//! `[core_start, core_end)` run `loop.count` times with isolated per-pass KDA/MLA states and
//! FP32 cross-pass depth-attention + rank-r forget/gain gates. Optional DFlash parallel
//! block-diffusion drafter (`--draft-model dflash-*.gguf`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use anyhow::{anyhow, bail, Result};
use strata_cuda::runtime::{
    memcpy_d2d_async_raw, memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, stream_synchronize,
};
use strata_gguf::MetaValue;
use strata_ple::{shape_of, K_TYPE_F32};

use crate::arch::ArchModel;
use crate::core::{Dev, EngineCore, TensorRef, Want, K_STAGE_ROWS};
use crate::kernels::{
    check_rc, strata_add_bias, strata_attend, strata_axpy, strata_bailing_concat_q,
    strata_bailing_norm_kv_prefix, strata_bailing_route_grouped, strata_bailing_split_nope,
    strata_copy2, strata_dflash_scatter_aux, strata_dsv4_rope, strata_head_norm_rope,
    strata_kda_conv, strata_kda_step, strata_likeliest, strata_loop_cat_rms_norm,
    strata_loop_gate_apply, strata_loop_mix, strata_loop_store_state, strata_mla_attend,
    strata_mla_work_floats, strata_mul_sigmoid, strata_native_quantize_q8_1, strata_rms_norm,
    strata_route_rows, strata_store_f16, strata_store_f16_at, strata_store_kv_q,
    strata_store_kv_q_at, strata_swiglu_clamp, StrataKvq8, StrataLikeliest, StrataRope,
};

const K_CONV: usize = 4;
const K_MLA_SPLITS: i32 = 128;
const K_MLA_SPLIT_MAX_ROWS: i32 = 8;
const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;
const K_LOOP_NORM_EPS: f32 = 1e-6;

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
fn meta_bool(v: &MetaValue) -> Option<bool> {
    v.as_bool().or_else(|| v.as_i64().map(|x| x != 0))
}

#[inline]
fn meta_f32(v: &MetaValue) -> Option<f32> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .map(|f| f as f32)
}

#[inline]
fn shift_dev_ptr(ptr: u64, floats: isize) -> u64 {
    if ptr == 0 {
        0
    } else {
        ((ptr as i64) + (floats as i64) * (size_of::<f32>() as i64)) as u64
    }
}

#[derive(Default)]
struct Block {
    mla: bool,
    n_slots: usize, // 1 for prelude/coda, n_passes_run for core layers
    wo: Dev,

    // KDA (recurrent)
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
    has_f_b: bool,
    has_g_b: bool,
    conv: Vec<u64>, // per-pass slot: 3 * d_inner * (K_CONV - 1) f32s
    s: Vec<u64>,    // per-pass slot: n_head * kda_dim * kda_dim f32s

    // MLA (dense latent attention with interleaved RoPE + per-head output gate)
    q_a: Dev,
    q_a_norm: Dev,
    q_b: Dev,
    wq_direct: Dev,
    kv_a: Dev,
    kv_a_norm: Dev,
    k_b: Dev,
    v_b: Dev,
    attn_gate: Dev,
    lat: Vec<u64>,        // per-pass slot: max_context * (kv_rank + qk_rope), fp16
    lat_codes: Vec<u64>,  // per-pass slot: quantized latent codes (Q8_0 / Q4_0 / IQ4_NL)
    lat_scales: Vec<u64>, // per-pass slot: fp16 scales per 32-element block

    // Leading dense FFN
    ffn_gate: Dev,
    ffn_up: Dev,
    ffn_down: Dev,

    // MoE bias
    probs_b: Vec<f32>,
    probs_b_dev: Dev,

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

#[derive(Default)]
struct DFlashBlock {
    attn_norm: Dev,
    wq: Dev,
    wk: Dev,
    wv: Dev,
    q_norm: Dev,
    k_norm: Dev,
    wo: Dev,
    ffn_norm: Dev,
    ffn_gate: Dev,
    ffn_up: Dev,
    ffn_down: Dev,
    k: u64,
    v: u64,
    k_codes: u64,
    v_codes: u64,
    k_scales: u64,
    v_scales: u64,
}

pub struct BailingMoe3 {
    looped: bool,
    n_layers_total: usize,
    blocks: Vec<Block>,

    // Architecture geometry
    n_embd: i32,
    n_head: i32,
    kda_dim: i32,
    d_inner: i32,
    q_rank: i32,
    kv_rank: i32,
    mla_k: i32,
    mla_v: i32,
    qk_rope: i32,
    qk_nope: i32,
    mla_k_cache: i32,
    n_dense_lead: i32,
    gating_func: i32, // 1 = softmax, 2 = sigmoid
    n_expert_groups: i32,
    n_group_used: i32,
    kda_lb: f32,
    w_scale: f32,
    w_norm: bool,
    rope: StrataRope,

    // Loop geometry
    core_start: i32,
    core_end: i32,
    n_passes_file: i32,
    n_passes_run: i32,
    gate_rank: i32,
    active_pass: usize,
    stack_prev: usize,
    stack_cur: usize,

    // Slot totals across runs(il)
    n_kda_slots: usize,
    n_mla_slots: usize,
    gate_rank_kda: i64,

    // Device scratch (KDA)
    proj: u64,
    qkv: u64,
    fa: u64,
    ga: u64,
    g1: u64,
    g2: u64,
    beta: u64,
    gated: u64,

    // Device scratch (MLA)
    q_t1: u64,
    q_qr: u64,
    q_all: u64,
    q_nope: u64,
    q_abs: u64,
    q_mla: u64,
    kv_all: u64,
    kv_mla: u64,
    mla_tmp: u64,
    kqv: u64,
    vout: u64,
    attn_gate: u64,

    // Device scratch (Loop cross-pass)
    h_prelude: u64,
    raw_stack: [u64; 2],
    key_stack: [u64; 2],
    m_attn: u64,
    m_ffn: u64,
    loop_cat: u64,
    loop_r: u64,
    loop_f: u64,
    loop_g: u64,

    // Optional DFlash parallel block-diffusion drafter (--draft-model dflash-*.gguf)
    dflash: bool,
    d_n_layer: usize,
    d_ff: i32,
    d_n_head: i32,
    d_n_kv: i32,
    d_head_dim: i32,
    d_block_size: i32,
    d_block_valid: i32,
    d_mask_tok: i32,
    d_n_taps: i32,
    d_tap_pass: usize,
    d_score_chunk: i32,
    d_cached_n: usize,
    d_eps: f32,
    d_rope_scale: f32,
    d_tap_layers: Vec<i32>,
    d_tap_idx: Vec<i32>,
    dblocks: Vec<DFlashBlock>,
    d_fc: Dev,
    d_hnorm: Dev,
    d_norm: Dev,
    d_h_guesses: *mut StrataLikeliest, // pinned host array of up to 32 batched Likeliest results
    d_aux: u64,
    d_aux_win: u64,
    d_ctx: u64,
    d_h: u64,
    d_out: u64,
    d_xn: u64,
    d_cur: u64,
    d_q: u64,
    d_k: u64,
    d_v: u64,
    d_ao: u64,
    d_g: u64,
    d_u: u64,
    d_f: u64,
    d_score: u64,
}

// SAFETY: `d_h_guesses` is pinned host memory owned via `EngineCore::host_allocs` and only mutated
// on the coordinator thread while `BailingMoe3` is bound to `EngineCore`.
unsafe impl Send for BailingMoe3 {}

impl BailingMoe3 {
    pub fn new(looped: bool) -> Self {
        Self {
            looped,
            n_layers_total: 0,
            blocks: Vec::new(),
            n_embd: 0,
            n_head: 0,
            kda_dim: 0,
            d_inner: 0,
            q_rank: 0,
            kv_rank: 0,
            mla_k: 0,
            mla_v: 0,
            qk_rope: 0,
            qk_nope: 0,
            mla_k_cache: 0,
            n_dense_lead: 0,
            gating_func: 2,
            n_expert_groups: 1,
            n_group_used: 1,
            kda_lb: -1.0,
            w_scale: 1.0,
            w_norm: false,
            rope: default_rope(),
            core_start: 0,
            core_end: 0,
            n_passes_file: 1,
            n_passes_run: 1,
            gate_rank: 0,
            active_pass: 0,
            stack_prev: 0,
            stack_cur: 0,
            n_kda_slots: 0,
            n_mla_slots: 0,
            gate_rank_kda: 0,
            proj: 0,
            qkv: 0,
            fa: 0,
            ga: 0,
            g1: 0,
            g2: 0,
            beta: 0,
            gated: 0,
            q_t1: 0,
            q_qr: 0,
            q_all: 0,
            q_nope: 0,
            q_abs: 0,
            q_mla: 0,
            kv_all: 0,
            kv_mla: 0,
            mla_tmp: 0,
            kqv: 0,
            vout: 0,
            attn_gate: 0,
            h_prelude: 0,
            raw_stack: [0, 0],
            key_stack: [0, 0],
            m_attn: 0,
            m_ffn: 0,
            loop_cat: 0,
            loop_r: 0,
            loop_f: 0,
            loop_g: 0,
            dflash: false,
            d_n_layer: 0,
            d_ff: 0,
            d_n_head: 0,
            d_n_kv: 0,
            d_head_dim: 0,
            d_block_size: 16,
            d_block_valid: 0,
            d_mask_tok: 0,
            d_n_taps: 0,
            d_tap_pass: 0,
            d_score_chunk: 4,
            d_cached_n: 0,
            d_eps: 1e-6,
            d_rope_scale: 1.0,
            d_tap_layers: Vec::new(),
            d_tap_idx: Vec::new(),
            dblocks: Vec::new(),
            d_fc: Dev::default(),
            d_hnorm: Dev::default(),
            d_norm: Dev::default(),
            d_h_guesses: ptr::null_mut(),
            d_aux: 0,
            d_aux_win: 0,
            d_ctx: 0,
            d_h: 0,
            d_out: 0,
            d_xn: 0,
            d_cur: 0,
            d_q: 0,
            d_k: 0,
            d_v: 0,
            d_ao: 0,
            d_g: 0,
            d_u: 0,
            d_f: 0,
            d_score: 0,
        }
    }

    pub fn is_looped(&self) -> bool {
        self.looped
    }

    pub fn dflash_enabled(&self) -> bool {
        self.dflash
    }

    pub fn kda_slots(&self) -> usize {
        self.n_kda_slots
    }

    pub fn mla_slots(&self) -> usize {
        self.n_mla_slots
    }

    pub fn mla_k_cache(&self) -> i32 {
        self.mla_k_cache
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

    pub fn n_dense_lead(&self) -> i32 {
        self.n_dense_lead
    }

    pub fn gating_func(&self) -> i32 {
        self.gating_func
    }

    pub fn n_expert_groups(&self) -> i32 {
        self.n_expert_groups
    }

    pub fn n_group_used(&self) -> i32 {
        self.n_group_used
    }

    pub fn w_scale(&self) -> f32 {
        self.w_scale
    }

    pub fn w_norm(&self) -> bool {
        self.w_norm
    }

    pub fn d_n_layer(&self) -> usize {
        self.d_n_layer
    }

    pub fn d_n_taps(&self) -> i32 {
        self.d_n_taps
    }

    pub fn d_tap_pass(&self) -> usize {
        self.d_tap_pass
    }

    pub fn set_probs_bias(&mut self, il: usize, bias: Vec<f32>) {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        self.blocks[il].probs_b = bias;
    }

    pub fn configure_slots(&mut self, n_kda_slots: usize, n_mla_slots: usize) {
        self.n_kda_slots = n_kda_slots;
        self.n_mla_slots = n_mla_slots;
    }

    fn load_dflash_shape(&mut self, core: &EngineCore) -> Result<()> {
        let g = core
            .dg
            .as_ref()
            .ok_or_else(|| anyhow!("missing DFlash draft model shards"))?;
        let file = &core.opt.draft_model;
        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("{file} is not a valid DFlash draft model for bailingmoe3: {what}");
            }
            Ok(())
        };
        let req_i = |k: &str| -> Result<i32> {
            let v = g
                .get(k)
                .and_then(|m| m.as_i64())
                .ok_or_else(|| anyhow!("{file} is not a valid DFlash draft model for bailingmoe3: missing {k}"))?;
            Ok(v as i32)
        };
        let req_f = |k: &str| -> Result<f32> {
            let v = g
                .get(k)
                .and_then(meta_f32)
                .ok_or_else(|| anyhow!("{file} is not a valid DFlash draft model for bailingmoe3: missing {k}"))?;
            Ok(v)
        };

        let arch = g.get("general.architecture").and_then(|v| v.as_str());
        need(arch == Some("dflash"), "general.architecture is not 'dflash'")?;

        self.d_n_layer = usize::try_from(req_i("dflash.block_count")?)
            .map_err(|_| anyhow!("{file} is not a valid DFlash draft model for bailingmoe3: invalid attention/FFN geometry"))?;
        let d_embd = req_i("dflash.embedding_length")?;
        self.d_ff = req_i("dflash.feed_forward_length")?;
        self.d_n_head = req_i("dflash.attention.head_count")?;
        self.d_n_kv = req_i("dflash.attention.head_count_kv")?;
        self.d_head_dim = req_i("dflash.attention.key_length")?;
        self.d_eps = req_f("dflash.attention.layer_norm_rms_epsilon")?;
        let rope_base = req_f("dflash.rope.freq_base")?;
        self.d_rope_scale = rope_base.powf(-2.0 / (self.d_head_dim as f32));
        self.d_block_size = req_i("dflash.block_size")?;
        self.d_mask_tok = req_i("dflash.mask_token_id")?;

        let taps = g
            .get("dflash.target_layer_ids")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                anyhow!(
                    "{file} is not a valid DFlash draft model for bailingmoe3: missing dflash.target_layer_ids"
                )
            })?;
        self.d_tap_layers.clear();
        for it in taps {
            let id = it.as_i64().ok_or_else(|| {
                anyhow!("{file} is not a valid DFlash draft model for bailingmoe3: invalid dflash.target_layer_ids element")
            })?;
            self.d_tap_layers.push(id as i32);
        }
        self.d_n_taps = self.d_tap_layers.len() as i32;

        need(
            d_embd == core.n_embd as i32,
            &format!("embedding_length mismatch ({d_embd} vs {})", core.n_embd),
        )?;
        need(
            self.d_n_layer > 0
                && self.d_ff > 0
                && self.d_n_head > 0
                && self.d_n_kv > 0
                && self.d_n_head % self.d_n_kv == 0
                && self.d_head_dim > 0,
            "invalid attention/FFN geometry",
        )?;
        need(
            !core.opt.kv_format.is_quant() || ((self.d_n_kv * self.d_head_dim) % 32 == 0),
            "quantized KV requires dflash kv_heads * head_dim to be a multiple of 32",
        )?;
        need(
            (2..=32).contains(&self.d_block_size),
            "dflash.block_size must be in [2, 32]",
        )?;
        need(
            self.d_mask_tok >= 0 && (self.d_mask_tok as usize) < core.n_vocab,
            "dflash.mask_token_id out of vocab range",
        )?;

        self.d_tap_idx = vec![-1; core.n_layer];
        for (t, &il) in self.d_tap_layers.iter().enumerate() {
            need(
                il >= 0 && (il as usize) < core.n_layer && self.d_tap_idx[il as usize] < 0,
                "invalid or duplicate layer id in dflash.target_layer_ids",
            )?;
            self.d_tap_idx[il as usize] = t as i32;
        }

        // Default to Pass 0 on looped models: core layers stay closest to un-looped model.
        self.d_tap_pass = 0;
        if self.has_loop() {
            if let Ok(env) = std::env::var("STRATA_DFLASH_PASS") {
                if let Ok(p) = env.trim().parse::<i32>() {
                    self.d_tap_pass = p.clamp(0, self.n_passes_run - 1) as usize;
                }
            }
        }
        // Cap DFlash block to the verification window (default 8) so each draft GEMM runs in 1 batched launch.
        let win_b = if core.opt.window > 0 {
            core.opt.window
        } else {
            8
        };
        let file_b = self.d_block_size;
        self.d_block_size = file_b.min(win_b.max(2));
        if let Ok(env) = std::env::var("STRATA_DFLASH_BLOCK") {
            if let Ok(req_b) = env.trim().parse::<i32>() {
                if req_b >= 2 && req_b <= file_b {
                    self.d_block_size = req_b;
                }
            }
        }
        eprintln!(
            "strata-poly: bailingmoe3 DFlash drafter: {} layers, block={}, mask={}, taps={}, tap_pass={}",
            self.d_n_layer, self.d_block_size, self.d_mask_tok, self.d_n_taps, self.d_tap_pass
        );
        Ok(())
    }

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

    fn kda(&self, core: &mut EngineCore, il: usize, slot: usize, n: usize) -> Result<()> {
        let d = (n * (self.d_inner as usize) * size_of::<f32>()) as u64;
        let (wq, wk, wv, wo, conv_q, conv_k, conv_v, f_a, f_b, has_f_b, dt_b, beta, a, g_a, g_b, has_g_b, o_norm, conv_st, s_st) = {
            let b = &self.blocks[il];
            (
                b.wq,
                b.wk,
                b.wv,
                b.wo,
                b.conv_q,
                b.conv_k,
                b.conv_v,
                b.f_a,
                b.f_b,
                b.has_f_b,
                b.dt_b,
                b.beta,
                b.a,
                b.g_a,
                b.g_b,
                b.has_g_b,
                b.o_norm,
                b.conv[slot],
                b.s[slot],
            )
        };

        core.lin(&wq, core.xn, self.proj, n, core.xq, 0, false)?;
        core.lin(&wk, core.xn, self.proj + d, n, core.xq, 0, false)?;
        core.lin(&wv, core.xn, self.proj + 2 * d, n, core.xq, 0, false)?;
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

        if has_f_b {
            core.lin(&f_a, core.xn, self.fa, n, core.xq, 0, false)?;
            core.lin(&f_b, self.fa, self.g1, n, 0, 0, false)?;
        } else {
            core.lin(&f_a, core.xn, self.g1, n, core.xq, 0, false)?;
        }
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
            "strata_add_bias",
        )?;
        core.lin(&beta, core.xn, self.beta, n, core.xq, 0, false)?;
        if has_g_b {
            core.lin(&g_a, core.xn, self.ga, n, core.xq, 0, false)?;
            core.lin(&g_b, self.ga, self.g2, n, 0, 0, false)?;
        } else {
            core.lin(&g_a, core.xn, self.g2, n, core.xq, 0, false)?;
        }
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

    fn mla(&self, core: &mut EngineCore, il: usize, slot: usize, pos: i64, n: usize) -> Result<()> {
        let at: *const i64 = if core.recording {
            core.at_dev as *const i64
        } else {
            ptr::null()
        };
        let qkv = core.opt.kv_format.is_quant();
        let kkind = core.opt.kv_format.kind();

        let (
            q_a,
            q_a_norm,
            q_b,
            wq_direct,
            kv_a,
            kv_a_norm,
            k_b,
            v_b,
            attn_gate_w,
            wo,
            lat,
            lat_codes,
            lat_scales,
        ) = {
            let b = &self.blocks[il];
            (
                b.q_a,
                b.q_a_norm,
                b.q_b,
                b.wq_direct,
                b.kv_a,
                b.kv_a_norm,
                b.k_b,
                b.v_b,
                b.attn_gate,
                b.wo,
                if qkv { 0 } else { b.lat[slot] },
                if qkv { b.lat_codes[slot] } else { 0 },
                if qkv { b.lat_scales[slot] } else { 0 },
            )
        };
        let lat_q = if qkv {
            StrataKvq8 {
                codes: lat_codes as *const i8,
                scales: lat_scales as *const u16,
                kind: kkind,
                _pad: 0,
            }
        } else {
            StrataKvq8::default()
        };

        if self.q_rank > 0 {
            core.lin(&q_a, core.xn, self.q_t1, n, core.xq, 0, false)?;
            check_rc(
                unsafe {
                    strata_rms_norm(
                        self.q_t1 as *const f32,
                        q_a_norm.p as *const f32,
                        self.q_qr as *mut f32,
                        self.q_rank,
                        n as i32,
                        core.rms_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(q_a)",
            )?;
            core.lin(&q_b, self.q_qr, self.q_all, n, 0, 0, false)?;
        } else {
            core.lin(&wq_direct, core.xn, self.q_all, n, core.xq, 0, false)?;
        }

        // Rotate q_pe in place (interleaved pairs)
        check_rc(
            unsafe {
                strata_dsv4_rope(
                    self.q_all as *const f32,
                    self.q_all as *mut f32,
                    self.mla_k,
                    self.n_head,
                    self.qk_nope,
                    self.qk_rope,
                    &self.rope,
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
            "strata_dsv4_rope(q)",
        )?;
        let n_heads_total = self.n_head * (n as i32);
        check_rc(
            unsafe {
                strata_bailing_split_nope(
                    self.q_all as *const f32,
                    self.q_nope as *mut f32,
                    self.mla_k,
                    self.qk_nope,
                    n_heads_total,
                    core.st,
                )
            },
            "strata_bailing_split_nope",
        )?;
        core.lin(
            &k_b,
            self.q_nope,
            self.q_abs,
            n,
            0,
            self.kv_rank as usize,
            false,
        )?;
        check_rc(
            unsafe {
                strata_bailing_concat_q(
                    self.q_abs as *const f32,
                    self.q_all as *const f32,
                    self.q_mla as *mut f32,
                    self.kv_rank,
                    self.qk_nope,
                    self.qk_rope,
                    n_heads_total,
                    core.st,
                )
            },
            "strata_bailing_concat_q",
        )?;

        core.lin(&kv_a, core.xn, self.kv_all, n, core.xq, 0, false)?;
        // Rotate k_pe in place (interleaved pairs), RMSNorm kv prefix, store [kv, k_pe] to fp16 or quantized cache
        check_rc(
            unsafe {
                strata_dsv4_rope(
                    self.kv_all as *const f32,
                    self.kv_all as *mut f32,
                    self.mla_k_cache,
                    1,
                    self.kv_rank,
                    self.qk_rope,
                    &self.rope,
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
        check_rc(
            unsafe {
                strata_bailing_norm_kv_prefix(
                    self.kv_all as *const f32,
                    kv_a_norm.p as *const f32,
                    self.kv_mla as *mut f32,
                    self.kv_rank,
                    self.qk_rope,
                    n as i32,
                    core.rms_eps,
                    core.st,
                )
            },
            "strata_bailing_norm_kv_prefix",
        )?;
        if qkv {
            if !at.is_null() {
                check_rc(
                    unsafe {
                        strata_store_kv_q_at(
                            self.kv_mla as *const f32,
                            lat_codes as *mut i8,
                            lat_scales as *mut u16,
                            self.mla_k_cache,
                            at,
                            n as i32,
                            0,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q_at",
                )?;
            } else {
                check_rc(
                    unsafe {
                        strata_store_kv_q(
                            self.kv_mla as *const f32,
                            lat_codes as *mut i8,
                            lat_scales as *mut u16,
                            self.mla_k_cache,
                            pos,
                            n as i32,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q",
                )?;
            }
        } else if !at.is_null() {
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        self.kv_mla as *const f32,
                        lat as *mut u16,
                        self.mla_k_cache,
                        at,
                        n as i32,
                        0,
                        core.st,
                    )
                },
                "strata_store_f16_at",
            )?;
        } else {
            check_rc(
                unsafe {
                    strata_store_f16(
                        self.kv_mla as *const f32,
                        lat as *mut u16,
                        self.mla_k_cache,
                        pos,
                        n as i32,
                        core.st,
                    )
                },
                "strata_store_f16",
            )?;
        }

        let kq_scale = 1.0 / (self.mla_k as f32).sqrt();
        check_rc(
            unsafe {
                strata_mla_attend(
                    self.q_mla as *const f32,
                    lat as *const u16,
                    pos,
                    n as i32,
                    self.mla_tmp as *mut f32,
                    K_MLA_SPLITS,
                    K_MLA_SPLIT_MAX_ROWS,
                    self.kqv as *mut f32,
                    self.mla_k_cache,
                    self.kv_rank,
                    self.n_head,
                    kq_scale,
                    core.st,
                    at,
                    core.blas,
                    &lat_q,
                )
            },
            "strata_mla_attend",
        )?;

        core.lin(
            &v_b,
            self.kqv,
            self.vout,
            n,
            0,
            self.mla_v as usize,
            false,
        )?;
        if !attn_gate_w.is_null() {
            core.lin(&attn_gate_w, core.xn, self.attn_gate, n, core.xq, 0, false)?;
            check_rc(
                unsafe {
                    strata_mul_sigmoid(
                        self.vout as *mut f32,
                        self.attn_gate as *const f32,
                        self.mla_v,
                        (n as i32) * self.n_head,
                        1,
                        1,
                        core.st,
                    )
                },
                "strata_mul_sigmoid",
            )?;
        }
        core.lin(&wo, self.vout, core.ao, n, 0, 0, false)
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

    fn maybe_tap_dflash(&self, core: &EngineCore, il: usize, n: usize) -> Result<()> {
        if !self.dflash || core.next.is_some() || il >= self.d_tap_idx.len() {
            return Ok(());
        }
        let tap = self.d_tap_idx[il];
        if tap < 0 {
            return Ok(());
        }
        let in_core =
            self.has_loop() && (il as i32) >= self.core_start && (il as i32) < self.core_end;
        if in_core && self.active_pass != self.d_tap_pass {
            return Ok(());
        }
        let dst = if core.windowed {
            self.d_aux_win
        } else {
            self.d_aux
        };
        check_rc(
            unsafe {
                strata_dflash_scatter_aux(
                    core.r as *const f32,
                    dst as *mut f32,
                    core.n_embd as i32,
                    self.d_n_taps,
                    tap,
                    n as i32,
                    core.st,
                )
            },
            "strata_dflash_scatter_aux",
        )?;
        Ok(())
    }
}

impl ArchModel for BailingMoe3 {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()> {
        // Stash external --draft-model before load_shape() so EngineCore does not require a blk.N.nextn.* tensor inside it.
        let other = core.dg.take();
        core.load_shape()?;

        // Disable built-in MTP block on bailingmoe3; external DFlash drafter is loaded below if provided.
        if core.draft {
            core.draft = false;
            core.block_layer = false;
            core.block_is_dg = false;
        }

        self.n_layers_total = core.n_layer;
        self.n_embd = core.n_embd as i32;
        core.n_ff = usize::try_from(core.shape_i("feed_forward_length")?)
            .map_err(|_| anyhow!("unsupported model: bad feed_forward_length"))?;
        self.n_head = core.shape_i("attention.head_count")?;
        self.kda_dim = core.shape_i("kda.head_dim")?;
        self.kda_lb = core.shape_f("kda.gate_lower_bound")?;
        self.d_inner = self.n_head * self.kda_dim;

        self.mla_k = core.shape_i("attention.key_length_mla")?;
        self.mla_v = core.shape_i("attention.value_length_mla")?;
        self.kv_rank = core.shape_i("attention.kv_lora_rank")?;
        self.q_rank = core
            .meta_in(false, "attention.q_lora_rank")
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32;
        self.qk_rope = core.shape_i("rope.dimension_count")?;
        self.qk_nope = self.mla_k - self.qk_rope;
        self.mla_k_cache = self.kv_rank + self.qk_rope;

        self.n_dense_lead = core
            .meta_in(false, "leading_dense_block_count")
            .and_then(|v| v.as_i64())
            .unwrap_or(0) as i32;
        self.w_scale = core
            .meta_in(false, "expert_weights_scale")
            .and_then(meta_f32)
            .unwrap_or(1.0);
        self.w_norm = core
            .meta_in(false, "expert_weights_norm")
            .and_then(meta_bool)
            .unwrap_or(false);
        self.gating_func = core
            .meta_in(false, "expert_gating_func")
            .and_then(|v| v.as_i64())
            .unwrap_or(2) as i32;
        self.n_expert_groups = core
            .meta_in(false, "expert_group_count")
            .and_then(|v| v.as_i64())
            .map(|x| (x as i32).max(1))
            .unwrap_or(1);
        self.n_group_used = core
            .meta_in(false, "expert_group_used_count")
            .and_then(|v| v.as_i64())
            .map(|x| (x as i32).max(1))
            .unwrap_or(self.n_expert_groups);
        let n_sh = core
            .meta_in(false, "expert_shared_count")
            .and_then(|v| v.as_i64())
            .unwrap_or(1) as i32;
        if core
            .meta_in(false, "expert_shared_feed_forward_length")
            .is_none()
        {
            core.n_ff_shexp = core.n_ff_exp * (n_sh.max(1) as usize);
        }

        // RoPE (LLAMA_ROPE_TYPE_NORM, interleaved pairs)
        let freq_base = core
            .meta_in(false, "rope.freq_base")
            .and_then(meta_f32)
            .unwrap_or(10000.0);
        self.rope = default_rope();
        self.rope.theta_scale = freq_base.powf(-2.0 / (self.qk_rope as f32));
        if let Some(rf) = core.meta_in(false, "rope.scaling.factor").and_then(meta_f32) {
            if rf > 0.0 {
                self.rope.freq_scale = 1.0 / rf;
            }
        }

        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("unsupported model: {what}");
            }
            Ok(())
        };

        need(
            core.shape_i("ssm.conv_kernel")? == K_CONV as i32,
            "ssm.conv_kernel is not 4",
        )?;
        need(
            self.kda_dim > 0 && self.kda_dim % 32 == 0 && self.kda_dim <= 256,
            "kda.head_dim is not a multiple of 32 up to 256",
        )?;
        need(self.kda_lb < 0.0, "kda.gate_lower_bound must be negative")?;
        need(
            self.qk_rope > 0 && self.qk_rope % 2 == 0 && self.qk_nope > 0,
            "bad MLA rope/nope dimensions",
        )?;
        need(
            self.mla_k_cache <= 1024,
            "MLA kv_lora_rank + rope_dim exceeds 1024",
        )?;
        need(
            !core.opt.kv_format.is_quant() || (self.mla_k_cache % 32 == 0),
            "quantized MLA KV requires (kv_lora_rank + rope_dim) to be a multiple of 32",
        )?;
        need(
            self.gating_func == 1 || self.gating_func == 2,
            "expert_gating_func must be softmax (1) or sigmoid (2)",
        )?;
        need(
            self.n_expert_groups >= 1
                && self.n_expert_groups <= 64
                && (core.n_expert == 0 || core.n_expert % (self.n_expert_groups as usize) == 0)
                && self.n_group_used >= 1
                && self.n_group_used <= self.n_expert_groups,
            "invalid expert_group_count / expert_group_used_count",
        )?;

        core.clamp_exp = strata_ple::clamp_limits(core.meta_in(false, "swiglu_clamp_exp"), core.n_layer)?;
        core.clamp_shexp = if let Some(v) = core.meta_in(false, "swiglu_clamp_shexp") {
            strata_ple::clamp_limits(Some(v), core.n_layer)?
        } else {
            core.clamp_exp.clone()
        };

        if self.looped {
            self.core_start = core.shape_i("loop.start")?;
            self.core_end = core.shape_i("loop.end")?;
            self.n_passes_file = core.shape_i("loop.count")?;
            self.gate_rank = core.shape_i("loop.gate_rank")?;
            need(
                self.n_passes_file >= 1
                    && self.gate_rank > 0
                    && self.core_start >= 0
                    && self.core_start < self.core_end
                    && (self.core_end as usize) <= core.n_layer,
                "invalid loop.{start,end,count,gate_rank}",
            )?;
            self.n_passes_run = self.n_passes_file;
            let mut req = core.opt.loop_count;
            if req <= 0 {
                if let Ok(env) = std::env::var("STRATA_LOOP_COUNT") {
                    req = env.trim().parse::<i32>().unwrap_or(0);
                } else if let Ok(env2) = std::env::var("LLAMA_LOOP_COUNT") {
                    req = env2.trim().parse::<i32>().unwrap_or(0);
                }
            }
            if req > 0 {
                if req <= self.n_passes_file {
                    self.n_passes_run = req;
                    if self.n_passes_run != self.n_passes_file {
                        eprintln!(
                            "strata-poly: bailingmoe3_loop: loop count override {} (file has {})",
                            self.n_passes_run, self.n_passes_file
                        );
                    }
                } else {
                    eprintln!(
                        "strata-poly: bailingmoe3_loop: ignoring loop_count={} > file loop.count={}",
                        req, self.n_passes_file
                    );
                }
            }
        }

        if let Some(dg) = other {
            core.dg = Some(dg);
            self.load_dflash_shape(core)?;
            core.block_is_dg = true;
            core.block_layer = false;
            self.dflash = true;
            core.draft = true;
        }

        Ok(())
    }

    fn begin_pass(&mut self) {
        self.blocks = (0..self.n_layers_total).map(|_| Block::default()).collect();
        self.dblocks = (0..self.d_n_layer).map(|_| DFlashBlock::default()).collect();
        self.n_kda_slots = 0;
        self.n_mla_slots = 0;
        self.gate_rank_kda = 0;
        self.active_pass = 0;
    }

    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()> {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::default);
        }
        let n_embd = core.n_embd as i64;
        let in_core = self.looped && (il as i32) >= self.core_start && (il as i32) < self.core_end;
        let n_slots = if in_core && self.n_passes_run > 1 {
            self.n_passes_run as usize
        } else {
            1
        };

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
        core.layers[il].fixed = true; // both KDA and MLA support CUDA graph capture via at_dev

        let mut b = Block::default();
        b.n_slots = n_slots;
        b.mla = core.tensor(Some(il), "attn_kv_a_mqa.weight", None).is_some();

        if b.mla {
            if self.q_rank > 0 {
                let qr = self.q_rank as i64;
                b.q_a = core.upload(
                    core.tensor(Some(il), "attn_q_a.weight", None),
                    &format!("blk.{il}.attn_q_a.weight"),
                    n_embd,
                    qr,
                    Want::AnyMat,
                    None,
                )?;
                b.q_a_norm = core.upload(
                    core.tensor(Some(il), "attn_q_a_norm.weight", None),
                    &format!("blk.{il}.attn_q_a_norm.weight"),
                    qr,
                    1,
                    Want::F32,
                    None,
                )?;
                b.q_b = core.upload(
                    core.tensor(Some(il), "attn_q_b.weight", None),
                    &format!("blk.{il}.attn_q_b.weight"),
                    qr,
                    (self.n_head as i64) * (self.mla_k as i64),
                    Want::AnyMat,
                    None,
                )?;
            } else {
                b.wq_direct = core.upload(
                    core.tensor(Some(il), "attn_q.weight", None),
                    &format!("blk.{il}.attn_q.weight"),
                    n_embd,
                    (self.n_head as i64) * (self.mla_k as i64),
                    Want::AnyMat,
                    None,
                )?;
            }
            b.kv_a = core.upload(
                core.tensor(Some(il), "attn_kv_a_mqa.weight", None),
                &format!("blk.{il}.attn_kv_a_mqa.weight"),
                n_embd,
                self.mla_k_cache as i64,
                Want::AnyMat,
                None,
            )?;
            b.kv_a_norm = core.upload(
                core.tensor(Some(il), "attn_kv_a_norm.weight", None),
                &format!("blk.{il}.attn_kv_a_norm.weight"),
                self.kv_rank as i64,
                1,
                Want::F32,
                None,
            )?;
            b.k_b = core.upload(
                core.tensor(Some(il), "attn_k_b.weight", None),
                &format!("blk.{il}.attn_k_b.weight"),
                self.qk_nope as i64,
                (self.kv_rank as i64) * (self.n_head as i64),
                Want::FloatMat,
                None,
            )?;
            b.v_b = core.upload(
                core.tensor(Some(il), "attn_v_b.weight", None),
                &format!("blk.{il}.attn_v_b.weight"),
                self.kv_rank as i64,
                (self.mla_v as i64) * (self.n_head as i64),
                Want::FloatMat,
                None,
            )?;
            if let Some(gt) = core.tensor(Some(il), "attn_gate.weight", None) {
                b.attn_gate = core.upload(
                    Some(gt),
                    &format!("blk.{il}.attn_gate.weight"),
                    n_embd,
                    self.n_head as i64,
                    Want::AnyMat,
                    None,
                )?;
            }
            b.wo = core.upload(
                core.tensor(Some(il), "attn_output.weight", None),
                &format!("blk.{il}.attn_output.weight"),
                (self.n_head as i64) * (self.mla_v as i64),
                n_embd,
                Want::AnyMat,
                None,
            )?;
            if core.runs(il) {
                self.n_mla_slots += b.n_slots;
            }
        } else {
            let d_in = self.d_inner as i64;
            b.wq = core.upload(
                core.tensor(Some(il), "attn_q.weight", None),
                &format!("blk.{il}.attn_q.weight"),
                n_embd,
                d_in,
                Want::AnyMat,
                None,
            )?;
            b.wk = core.upload(
                core.tensor(Some(il), "attn_k.weight", None),
                &format!("blk.{il}.attn_k.weight"),
                n_embd,
                d_in,
                Want::AnyMat,
                None,
            )?;
            b.wv = core.upload(
                core.tensor(Some(il), "attn_v.weight", None),
                &format!("blk.{il}.attn_v.weight"),
                n_embd,
                d_in,
                Want::AnyMat,
                None,
            )?;
            b.wo = core.upload(
                core.tensor(Some(il), "attn_output.weight", None),
                &format!("blk.{il}.attn_output.weight"),
                d_in,
                n_embd,
                Want::AnyMat,
                None,
            )?;
            b.conv_q = core.upload(
                core.tensor(Some(il), "ssm_conv1d_q.weight", None),
                &format!("blk.{il}.ssm_conv1d_q.weight"),
                K_CONV as i64,
                d_in,
                Want::F32,
                None,
            )?;
            b.conv_k = core.upload(
                core.tensor(Some(il), "ssm_conv1d_k.weight", None),
                &format!("blk.{il}.ssm_conv1d_k.weight"),
                K_CONV as i64,
                d_in,
                Want::F32,
                None,
            )?;
            b.conv_v = core.upload(
                core.tensor(Some(il), "ssm_conv1d_v.weight", None),
                &format!("blk.{il}.ssm_conv1d_v.weight"),
                K_CONV as i64,
                d_in,
                Want::F32,
                None,
            )?;

            fn tensor_rank(core: &EngineCore, il: usize, name: &str) -> Result<i64> {
                let t = core
                    .tensor(Some(il), name, None)
                    .ok_or_else(|| anyhow!("the GGUF has no matrix blk.{il}.{name}"))?;
                if t.shape().len() < 2 {
                    bail!("the GGUF has no matrix blk.{il}.{name}");
                }
                Ok(t.shape()[1] as i64)
            }

            b.has_f_b = core.tensor(Some(il), "ssm_f_b.weight", None).is_some();
            if b.has_f_b {
                let fr = tensor_rank(core, il, "ssm_f_a.weight")?;
                self.gate_rank_kda = self.gate_rank_kda.max(fr);
                let t = core.tensor(Some(il), "ssm_f_a.weight", None);
                b.f_a = core.upload(
                    t,
                    &format!("blk.{il}.ssm_f_a.weight"),
                    n_embd,
                    fr,
                    Want::AnyMat,
                    None,
                )?;
                let t = core.tensor(Some(il), "ssm_f_b.weight", None);
                b.f_b = core.upload(
                    t,
                    &format!("blk.{il}.ssm_f_b.weight"),
                    fr,
                    d_in,
                    Want::AnyMat,
                    None,
                )?;
            } else {
                let t = core.tensor(Some(il), "ssm_f_a.weight", None);
                b.f_a = core.upload(
                    t,
                    &format!("blk.{il}.ssm_f_a.weight"),
                    n_embd,
                    d_in,
                    Want::AnyMat,
                    None,
                )?;
            }

            let t = core.tensor(Some(il), "ssm_dt.bias", None);
            b.dt_b = core.upload(
                t,
                &format!("blk.{il}.ssm_dt.bias"),
                d_in,
                1,
                Want::F32,
                None,
            )?;
            let t = core.tensor(Some(il), "ssm_beta.weight", None);
            b.beta = core.upload(
                t,
                &format!("blk.{il}.ssm_beta.weight"),
                n_embd,
                self.n_head as i64,
                Want::AnyMat,
                None,
            )?;

            // Negate ssm_a on upload so kda_step_kernel's exp(lower_bound * sigmoid(-(g1 * a_dev)))
            // computes exp(lower_bound * sigmoid(g1 * ssm_a)) regardless of ssm_a's stored sign.
            let a_t = core
                .tensor(Some(il), "ssm_a", None)
                .ok_or_else(|| anyhow!("blk.{il}.ssm_a missing or wrong size"))?;
            if a_t.elements() as i32 != self.n_head {
                bail!("blk.{il}.ssm_a missing or wrong size");
            }
            let a0 = a_t.shape().first().copied().unwrap_or(0) as i64;
            let a1 = (a_t.elements() / a_t.shape().first().copied().unwrap_or(0).max(1)) as i64;
            b.a = core.upload(
                Some(a_t),
                &format!("blk.{il}.ssm_a"),
                a0,
                a1,
                Want::F32,
                Some(|v| -v),
            )?;

            b.has_g_b = core.tensor(Some(il), "ssm_g_b.weight", None).is_some();
            if b.has_g_b {
                let gr = tensor_rank(core, il, "ssm_g_a.weight")?;
                self.gate_rank_kda = self.gate_rank_kda.max(gr);
                let t = core.tensor(Some(il), "ssm_g_a.weight", None);
                b.g_a = core.upload(
                    t,
                    &format!("blk.{il}.ssm_g_a.weight"),
                    n_embd,
                    gr,
                    Want::AnyMat,
                    None,
                )?;
                let t = core.tensor(Some(il), "ssm_g_b.weight", None);
                b.g_b = core.upload(
                    t,
                    &format!("blk.{il}.ssm_g_b.weight"),
                    gr,
                    d_in,
                    Want::AnyMat,
                    None,
                )?;
            } else {
                let t = core.tensor(Some(il), "ssm_g_a.weight", None);
                b.g_a = core.upload(
                    t,
                    &format!("blk.{il}.ssm_g_a.weight"),
                    n_embd,
                    d_in,
                    Want::AnyMat,
                    None,
                )?;
            }
            b.o_norm = core.upload(
                core.tensor(Some(il), "ssm_norm.weight", None),
                &format!("blk.{il}.ssm_norm.weight"),
                self.kda_dim as i64,
                1,
                Want::F32,
                None,
            )?;
            if core.runs(il) {
                self.n_kda_slots += b.n_slots;
            }
        }

        if in_core && self.n_passes_run > 1 {
            let gr = self.gate_rank as i64;
            b.has_loop_ctrl = true;
            b.loop_msg_query = core.upload(
                core.tensor(Some(il), "loop_msg_query.weight", None),
                &format!("blk.{il}.loop_msg_query.weight"),
                n_embd,
                2,
                Want::F32,
                None,
            )?;
            b.loop_attn_down = core.upload(
                core.tensor(Some(il), "loop_attn_ctrl_down.weight", None),
                &format!("blk.{il}.loop_attn_ctrl_down.weight"),
                2 * n_embd,
                gr,
                Want::F32,
                None,
            )?;
            b.loop_attn_gain = core.upload(
                core.tensor(Some(il), "loop_attn_ctrl_gain.weight", None),
                &format!("blk.{il}.loop_attn_ctrl_gain.weight"),
                gr,
                n_embd,
                Want::F32,
                None,
            )?;
            b.loop_attn_forget = core.upload(
                core.tensor(Some(il), "loop_attn_ctrl_forget.weight", None),
                &format!("blk.{il}.loop_attn_ctrl_forget.weight"),
                gr,
                n_embd,
                Want::F32,
                None,
            )?;
            b.loop_ffn_down = core.upload(
                core.tensor(Some(il), "loop_ffn_ctrl_down.weight", None),
                &format!("blk.{il}.loop_ffn_ctrl_down.weight"),
                2 * n_embd,
                gr,
                Want::F32,
                None,
            )?;
            b.loop_ffn_gain = core.upload(
                core.tensor(Some(il), "loop_ffn_ctrl_gain.weight", None),
                &format!("blk.{il}.loop_ffn_ctrl_gain.weight"),
                gr,
                n_embd,
                Want::F32,
                None,
            )?;
            b.loop_ffn_forget = core.upload(
                core.tensor(Some(il), "loop_ffn_ctrl_forget.weight", None),
                &format!("blk.{il}.loop_ffn_ctrl_forget.weight"),
                gr,
                n_embd,
                Want::F32,
                None,
            )?;
        }

        if (il as i32) < self.n_dense_lead
            || core.tensor(Some(il), "ffn_gate_inp.weight", None).is_none()
        {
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

    fn load_drafter(&mut self, core: &mut EngineCore) -> Result<()> {
        if !self.dflash {
            return Ok(());
        }
        fn find_dg(dg: &Option<strata_ple::Shards>, name: &str) -> Option<TensorRef> {
            dg.as_ref().and_then(|g| g.find(name)).map(|info| TensorRef {
                is_dg: true,
                info: info.clone(),
            })
        }
        let n_embd = core.n_embd as i64;
        let t = find_dg(&core.dg, "dflash.fc.weight");
        self.d_fc = core.upload(
            t,
            "dflash.fc.weight",
            (self.d_n_taps as i64) * n_embd,
            n_embd,
            Want::GuessMat,
            None,
        )?;
        let t = find_dg(&core.dg, "dflash.hidden_norm.weight");
        self.d_hnorm = core.upload(
            t,
            "dflash.hidden_norm.weight",
            n_embd,
            1,
            Want::F32,
            None,
        )?;
        let t = find_dg(&core.dg, "dflash.output_norm.weight");
        self.d_norm = core.upload(
            t,
            "dflash.output_norm.weight",
            n_embd,
            1,
            Want::F32,
            None,
        )?;
        for l in 0..self.d_n_layer {
            let p = format!("dflash.blk.{l}.");
            let mut db = DFlashBlock::default();
            let t = find_dg(&core.dg, &format!("{p}attn_norm.weight"));
            db.attn_norm = core.upload(
                t,
                &format!("{p}attn_norm.weight"),
                n_embd,
                1,
                Want::F32,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}attn_q.weight"));
            db.wq = core.upload(
                t,
                &format!("{p}attn_q.weight"),
                n_embd,
                (self.d_n_head as i64) * (self.d_head_dim as i64),
                Want::GuessMat,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}attn_k.weight"));
            db.wk = core.upload(
                t,
                &format!("{p}attn_k.weight"),
                n_embd,
                (self.d_n_kv as i64) * (self.d_head_dim as i64),
                Want::GuessMat,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}attn_v.weight"));
            db.wv = core.upload(
                t,
                &format!("{p}attn_v.weight"),
                n_embd,
                (self.d_n_kv as i64) * (self.d_head_dim as i64),
                Want::GuessMat,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}attn_q_norm.weight"));
            db.q_norm = core.upload(
                t,
                &format!("{p}attn_q_norm.weight"),
                self.d_head_dim as i64,
                1,
                Want::F32,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}attn_k_norm.weight"));
            db.k_norm = core.upload(
                t,
                &format!("{p}attn_k_norm.weight"),
                self.d_head_dim as i64,
                1,
                Want::F32,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}attn_output.weight"));
            db.wo = core.upload(
                t,
                &format!("{p}attn_output.weight"),
                (self.d_n_head as i64) * (self.d_head_dim as i64),
                n_embd,
                Want::GuessMat,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}ffn_norm.weight"));
            db.ffn_norm = core.upload(
                t,
                &format!("{p}ffn_norm.weight"),
                n_embd,
                1,
                Want::F32,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}ffn_gate.weight"));
            db.ffn_gate = core.upload(
                t,
                &format!("{p}ffn_gate.weight"),
                n_embd,
                self.d_ff as i64,
                Want::GuessMat,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}ffn_up.weight"));
            db.ffn_up = core.upload(
                t,
                &format!("{p}ffn_up.weight"),
                n_embd,
                self.d_ff as i64,
                Want::GuessMat,
                None,
            )?;
            let t = find_dg(&core.dg, &format!("{p}ffn_down.weight"));
            db.ffn_down = core.upload(
                t,
                &format!("{p}ffn_down.weight"),
                self.d_ff as i64,
                n_embd,
                Want::GuessMat,
                None,
            )?;
            self.dblocks[l] = db;
        }
        Ok(())
    }

    fn draft_window(&self) -> usize {
        if self.dflash {
            self.d_block_size as usize
        } else {
            4
        }
    }

    fn draft_parallel(&self) -> bool {
        self.dflash
    }

    fn draft_rows(
        &mut self,
        core: &mut EngineCore,
        _tokens: &[i32],
        _first: usize,
        n: usize,
    ) -> Result<()> {
        core.ahead_pos = -1;
        if !self.dflash || core.next.is_some() || n == 0 {
            return Ok(());
        }
        let aux_src = if core.win > 0 {
            self.d_aux_win
        } else {
            self.d_aux
        };
        let qkv = core.opt.kv_format.is_quant();
        let kkind = core.opt.kv_format.kind();
        let kv_width = self.d_n_kv * self.d_head_dim;

        let d_fc = self.d_fc;
        let d_hnorm = self.d_hnorm;
        core.lin(&d_fc, aux_src, self.d_ctx, n, 0, 0, false)?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    self.d_ctx as *const f32,
                    d_hnorm.p as *const f32,
                    self.d_ctx as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    self.d_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(dflash_ctx)",
        )?;
        let ctx_q = if n < K_STAGE_ROWS {
            check_rc(
                unsafe {
                    strata_native_quantize_q8_1(
                        self.d_ctx as *const f32,
                        core.xq as *mut c_void,
                        (core.n_embd * n) as i32,
                        1,
                        core.st,
                    )
                },
                "strata_native_quantize_q8_1(dflash_ctx)",
            )?;
            core.xq
        } else {
            0
        };
        for l in 0..self.d_n_layer {
            let (wk, wv, k_norm, k_ptr, v_ptr, k_codes, k_scales, v_codes, v_scales) = {
                let db = &self.dblocks[l];
                (
                    db.wk,
                    db.wv,
                    db.k_norm,
                    db.k,
                    db.v,
                    db.k_codes,
                    db.k_scales,
                    db.v_codes,
                    db.v_scales,
                )
            };
            core.lin(&wk, self.d_ctx, self.d_k, n, ctx_q, 0, false)?;
            core.lin(&wv, self.d_ctx, self.d_v, n, ctx_q, 0, false)?;
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        self.d_k as *const f32,
                        self.d_head_dim,
                        k_norm.p as *const f32,
                        self.d_k as *mut f32,
                        self.d_head_dim,
                        self.d_n_kv,
                        self.d_head_dim,
                        self.d_rope_scale,
                        core.pos,
                        n as i32,
                        self.d_eps,
                        core.st,
                        ptr::null(),
                        ptr::null(),
                        1,
                        ptr::null(),
                    )
                },
                "strata_head_norm_rope(dflash_ctx_k)",
            )?;
            if qkv {
                check_rc(
                    unsafe {
                        strata_store_kv_q(
                            self.d_k as *const f32,
                            k_codes as *mut i8,
                            k_scales as *mut u16,
                            kv_width,
                            core.pos,
                            n as i32,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q(dflash_ctx_k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_kv_q(
                            self.d_v as *const f32,
                            v_codes as *mut i8,
                            v_scales as *mut u16,
                            kv_width,
                            core.pos,
                            n as i32,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q(dflash_ctx_v)",
                )?;
            } else {
                check_rc(
                    unsafe {
                        strata_store_f16(
                            self.d_k as *const f32,
                            k_ptr as *mut u16,
                            kv_width,
                            core.pos,
                            n as i32,
                            core.st,
                        )
                    },
                    "strata_store_f16(dflash_ctx_k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_f16(
                            self.d_v as *const f32,
                            v_ptr as *mut u16,
                            kv_width,
                            core.pos,
                            n as i32,
                            core.st,
                        )
                    },
                    "strata_store_f16(dflash_ctx_v)",
                )?;
            }
        }
        Ok(())
    }

    fn draft_step(&mut self, core: &mut EngineCore, token: i32, i: usize) -> Result<()> {
        let _ = self.draft_cached(core, token, i)?;
        Ok(())
    }

    fn draft_cached(
        &mut self,
        core: &mut EngineCore,
        token: i32,
        i: usize,
    ) -> Result<Option<(i32, f32)>> {
        if !self.dflash || core.next.is_some() {
            return Ok(None);
        }
        if i > 0 && i < self.d_cached_n {
            let g = unsafe { *self.d_h_guesses.add(i) };
            return Ok(Some((g.token, g.prob)));
        }
        unsafe { stream_synchronize(core.st) }?;
        let b_len = (self.d_block_size as i64).min((core.opt.max_context as i64) - core.pos) as usize;
        self.d_block_valid = b_len as i32;
        let n_pred = b_len
            .saturating_sub(1)
            .min(core.opt.window.saturating_sub(1).max(0) as usize)
            .min(32);
        self.d_cached_n = n_pred;
        if n_pred == 0 {
            return Ok(Some((0, 0.0)));
        }
        core.cover(core.pos + b_len as i64)?;
        // Embed anchor token at slot 0 and mask_token_id at slots 1..B-1 using the target embedding table.
        for off in (0..b_len).step_by(core.rows) {
            let m = core.rows.min(b_len - off);
            if off > 0 {
                unsafe { stream_synchronize(core.st) }?;
            }
            for b in 0..m {
                let tok = if off + b == 0 { token } else { self.d_mask_tok };
                unsafe {
                    core.input(tok, core.pos + (off + b) as i64, core.h_r.add(b * core.n_embd))?;
                }
            }
            check_rc(
                unsafe {
                    strata_copy2(
                        core.h_r.cast(),
                        (self.d_h + (off * core.n_embd * size_of::<f32>()) as u64) as *mut c_void,
                        (m * core.n_embd) as i32,
                        ptr::null(),
                        ptr::null_mut(),
                        0,
                        core.st,
                    )
                },
                "strata_copy2(dflash_embed)",
            )?;
        }

        let qkv = core.opt.kv_format.is_quant();
        let kkind = core.opt.kv_format.kind();
        let kv_width = self.d_n_kv * self.d_head_dim;
        let scale = 1.0 / (self.d_head_dim as f32).sqrt();

        for l in 0..self.d_n_layer {
            let (
                attn_norm,
                wq,
                wk,
                wv,
                q_norm,
                k_norm,
                wo,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                k_ptr,
                v_ptr,
                k_codes,
                k_scales,
                v_codes,
                v_scales,
            ) = {
                let db = &self.dblocks[l];
                (
                    db.attn_norm,
                    db.wq,
                    db.wk,
                    db.wv,
                    db.q_norm,
                    db.k_norm,
                    db.wo,
                    db.ffn_norm,
                    db.ffn_gate,
                    db.ffn_up,
                    db.ffn_down,
                    db.k,
                    db.v,
                    db.k_codes,
                    db.k_scales,
                    db.v_codes,
                    db.v_scales,
                )
            };

            check_rc(
                unsafe {
                    strata_rms_norm(
                        self.d_h as *const f32,
                        attn_norm.p as *const f32,
                        self.d_xn as *mut f32,
                        core.n_embd as i32,
                        b_len as i32,
                        self.d_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(dflash_attn)",
            )?;
            check_rc(
                unsafe {
                    strata_native_quantize_q8_1(
                        self.d_xn as *const f32,
                        core.xq as *mut c_void,
                        (core.n_embd * b_len) as i32,
                        1,
                        core.st,
                    )
                },
                "strata_native_quantize_q8_1(dflash_attn)",
            )?;
            core.lin(&wq, self.d_xn, self.d_q, b_len, core.xq, 0, false)?;
            core.lin(&wk, self.d_xn, self.d_k, b_len, core.xq, 0, false)?;
            core.lin(&wv, self.d_xn, self.d_v, b_len, core.xq, 0, false)?;
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        self.d_q as *const f32,
                        self.d_head_dim,
                        q_norm.p as *const f32,
                        self.d_q as *mut f32,
                        self.d_head_dim,
                        self.d_n_head,
                        self.d_head_dim,
                        self.d_rope_scale,
                        core.pos,
                        b_len as i32,
                        self.d_eps,
                        core.st,
                        ptr::null(),
                        ptr::null(),
                        1,
                        ptr::null(),
                    )
                },
                "strata_head_norm_rope(dflash_q)",
            )?;
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        self.d_k as *const f32,
                        self.d_head_dim,
                        k_norm.p as *const f32,
                        self.d_k as *mut f32,
                        self.d_head_dim,
                        self.d_n_kv,
                        self.d_head_dim,
                        self.d_rope_scale,
                        core.pos,
                        b_len as i32,
                        self.d_eps,
                        core.st,
                        ptr::null(),
                        ptr::null(),
                        1,
                        ptr::null(),
                    )
                },
                "strata_head_norm_rope(dflash_k)",
            )?;
            if qkv {
                check_rc(
                    unsafe {
                        strata_store_kv_q(
                            self.d_k as *const f32,
                            k_codes as *mut i8,
                            k_scales as *mut u16,
                            kv_width,
                            core.pos,
                            b_len as i32,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q(dflash_k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_kv_q(
                            self.d_v as *const f32,
                            v_codes as *mut i8,
                            v_scales as *mut u16,
                            kv_width,
                            core.pos,
                            b_len as i32,
                            kkind,
                            core.st,
                        )
                    },
                    "strata_store_kv_q(dflash_v)",
                )?;
            } else {
                check_rc(
                    unsafe {
                        strata_store_f16(
                            self.d_k as *const f32,
                            k_ptr as *mut u16,
                            kv_width,
                            core.pos,
                            b_len as i32,
                            core.st,
                        )
                    },
                    "strata_store_f16(dflash_k)",
                )?;
                check_rc(
                    unsafe {
                        strata_store_f16(
                            self.d_v as *const f32,
                            v_ptr as *mut u16,
                            kv_width,
                            core.pos,
                            b_len as i32,
                            core.st,
                        )
                    },
                    "strata_store_f16(dflash_v)",
                )?;
            }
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
            check_rc(
                unsafe {
                    strata_attend(
                        self.d_q as *const f32,
                        if qkv { ptr::null() } else { k_ptr as *const u16 },
                        if qkv { ptr::null() } else { v_ptr as *const u16 },
                        core.pos,
                        b_len as i32,
                        self.d_score as *mut f32,
                        self.d_score_chunk,
                        self.d_ao as *mut f32,
                        self.d_head_dim,
                        self.d_n_head,
                        self.d_n_kv,
                        scale,
                        core.st,
                        0,
                        0,
                        1,
                        ptr::null(),
                        0,
                        0,
                        &kq,
                        &vq,
                    )
                },
                "strata_attend(dflash)",
            )?;
            core.lin(&wo, self.d_ao, self.d_cur, b_len, 0, 0, false)?;
            check_rc(
                unsafe {
                    strata_axpy(
                        self.d_cur as *const f32,
                        1.0,
                        self.d_h as *mut f32,
                        (b_len * core.n_embd) as i32,
                        1,
                        core.st,
                    )
                },
                "strata_axpy(dflash_attn)",
            )?;

            check_rc(
                unsafe {
                    strata_rms_norm(
                        self.d_h as *const f32,
                        ffn_norm.p as *const f32,
                        self.d_xn as *mut f32,
                        core.n_embd as i32,
                        b_len as i32,
                        self.d_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(dflash_ffn)",
            )?;
            check_rc(
                unsafe {
                    strata_native_quantize_q8_1(
                        self.d_xn as *const f32,
                        core.xq as *mut c_void,
                        (core.n_embd * b_len) as i32,
                        1,
                        core.st,
                    )
                },
                "strata_native_quantize_q8_1(dflash_ffn)",
            )?;
            core.lin(&ffn_gate, self.d_xn, self.d_g, b_len, core.xq, 0, false)?;
            core.lin(&ffn_up, self.d_xn, self.d_u, b_len, core.xq, 0, false)?;
            check_rc(
                unsafe {
                    strata_swiglu_clamp(
                        self.d_g as *const f32,
                        self.d_u as *const f32,
                        self.d_f as *mut f32,
                        b_len as i32 * self.d_ff,
                        f32::INFINITY,
                        core.st,
                    )
                },
                "strata_swiglu_clamp(dflash)",
            )?;
            core.lin(&ffn_down, self.d_f, self.d_cur, b_len, 0, 0, false)?;
            check_rc(
                unsafe {
                    strata_axpy(
                        self.d_cur as *const f32,
                        1.0,
                        self.d_h as *mut f32,
                        (b_len * core.n_embd) as i32,
                        1,
                        core.st,
                    )
                },
                "strata_axpy(dflash_ffn)",
            )?;
        }

        let d_norm = self.d_norm;
        check_rc(
            unsafe {
                strata_rms_norm(
                    self.d_h as *const f32,
                    d_norm.p as *const f32,
                    self.d_out as *mut f32,
                    core.n_embd as i32,
                    b_len as i32,
                    self.d_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(dflash_out)",
        )?;

        // Batched lm_head across all n_pred draft slots in one weight pass.
        let mut head = core.output;
        let d_rows = core.draft_rows() as i32;
        head.n_out = d_rows;
        core.lin(
            &head,
            self.d_out + (core.n_embd * size_of::<f32>()) as u64,
            core.wlogits,
            n_pred,
            0,
            0,
            false,
        )?;
        for k in 0..n_pred {
            check_rc(
                unsafe {
                    strata_likeliest(
                        (core.wlogits + ((k * (d_rows as usize) * size_of::<f32>()) as u64))
                            as *const f32,
                        d_rows,
                        self.d_h_guesses.add(k),
                        core.st,
                    )
                },
                "strata_likeliest(dflash)",
            )?;
        }
        unsafe { stream_synchronize(core.st) }?;
        let g0 = unsafe { *self.d_h_guesses };
        Ok(Some((g0.token, g0.prob)))
    }

    fn recurrent_floats(&self) -> usize {
        self.n_kda_slots
            * (3 * (self.d_inner as usize) * (K_CONV - 1)
                + (self.n_head as usize) * (self.kda_dim as usize) * (self.kda_dim as usize))
    }

    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()> {
        let conv_n = 3 * (self.d_inner as usize) * (K_CONV - 1);
        let s_n = (self.n_head as usize) * (self.kda_dim as usize) * (self.kda_dim as usize);
        let qkv = core.opt.kv_format.is_quant();
        let lat_row = (self.mla_k_cache as usize) * size_of::<u16>();
        let lat_crow = core.opt.kv_format.codes_bytes(self.mla_k_cache as usize);
        let lat_srow = ((self.mla_k_cache as usize) / 32) * size_of::<u16>();
        let mut st = core.state;
        let f32_sz = size_of::<f32>() as u64;

        for il in 0..self.blocks.len() {
            if !core.runs(il) {
                continue;
            }
            let b = &mut self.blocks[il];
            if b.mla {
                if qkv {
                    b.lat_codes = Vec::with_capacity(b.n_slots);
                    b.lat_scales = Vec::with_capacity(b.n_slots);
                    for _ in 0..b.n_slots {
                        b.lat_codes.push(core.kv_alloc(lat_crow, 1)?);
                        b.lat_scales.push(core.kv_alloc(lat_srow, 1)?);
                    }
                } else {
                    b.lat = Vec::with_capacity(b.n_slots);
                    for _ in 0..b.n_slots {
                        b.lat.push(core.kv_alloc(lat_row, 1)?);
                    }
                }
            } else {
                b.conv = Vec::with_capacity(b.n_slots);
                b.s = Vec::with_capacity(b.n_slots);
                for _ in 0..b.n_slots {
                    b.conv.push(st);
                    st += (conv_n as u64) * f32_sz;
                    b.s.push(st);
                    st += (s_n as u64) * f32_sz;
                }
            }
        }
        if self.dflash && core.next.is_none() {
            let d_elems = (self.d_n_kv as usize) * (self.d_head_dim as usize);
            let d_row = d_elems * size_of::<u16>();
            let d_crow = core.opt.kv_format.codes_bytes(d_elems);
            let d_srow = (d_elems / 32) * size_of::<u16>();
            for db in &mut self.dblocks {
                if qkv {
                    db.k_codes = core.kv_alloc(d_crow, 1)?;
                    db.k_scales = core.kv_alloc(d_srow, 1)?;
                    db.v_codes = core.kv_alloc(d_crow, 1)?;
                    db.v_scales = core.kv_alloc(d_srow, 1)?;
                } else {
                    db.k = core.kv_alloc(d_row, 1)?;
                    db.v = core.kv_alloc(d_row, 1)?;
                }
            }
            if self.d_h_guesses.is_null() {
                self.d_h_guesses = core
                    .hmalloc(32 * size_of::<StrataLikeliest>(), "dflash pinned guesses")?
                    .cast::<StrataLikeliest>();
            }
        }
        Ok(())
    }

    fn card_row_bytes(&self, core: &EngineCore) -> usize {
        let per_slot = if core.opt.kv_format.is_quant() {
            core.opt.kv_format.codes_bytes(self.mla_k_cache as usize)
                + ((self.mla_k_cache as usize) / 32) * size_of::<u16>()
        } else {
            (self.mla_k_cache as usize) * size_of::<u16>()
        };
        let mut total = self.n_mla_slots * per_slot;
        if self.dflash && core.next.is_none() {
            let d_elems = (self.d_n_kv as usize) * (self.d_head_dim as usize);
            let d_per = if core.opt.kv_format.is_quant() {
                2 * (core.opt.kv_format.codes_bytes(d_elems) + (d_elems / 32) * size_of::<u16>())
            } else {
                2 * d_elems * size_of::<u16>()
            };
            total += self.d_n_layer * d_per;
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
        unsafe { stream_synchronize(core.st) }?;
        let qkv = core.opt.kv_format.is_quant();
        let row = (self.mla_k_cache as usize) * size_of::<u16>();
        let crow = core.opt.kv_format.codes_bytes(self.mla_k_cache as usize);
        let srow = ((self.mla_k_cache as usize) / 32) * size_of::<u16>();
        let at = first as usize;
        let rows = n as usize;
        let mut out = dst;

        for (il, b) in self.blocks.iter().enumerate() {
            if !core.runs(il) || !b.mla || rows == 0 {
                continue;
            }
            for p in 0..b.n_slots {
                if qkv {
                    let cbytes = rows * crow;
                    unsafe {
                        memcpy_d2h_sync_raw(
                            out.as_mut_ptr(),
                            b.lat_codes[p] + (at * crow) as u64,
                            cbytes,
                        )?;
                    }
                    out = &mut out[cbytes..];
                    let sbytes = rows * srow;
                    unsafe {
                        memcpy_d2h_sync_raw(
                            out.as_mut_ptr(),
                            b.lat_scales[p] + (at * srow) as u64,
                            sbytes,
                        )?;
                    }
                    out = &mut out[sbytes..];
                } else {
                    let rbytes = rows * row;
                    unsafe {
                        memcpy_d2h_sync_raw(
                            out.as_mut_ptr(),
                            b.lat[p] + (at * row) as u64,
                            rbytes,
                        )?;
                    }
                    out = &mut out[rbytes..];
                }
            }
        }
        if self.dflash && core.next.is_none() && rows > 0 {
            let d_elems = (self.d_n_kv as usize) * (self.d_head_dim as usize);
            let drow = d_elems * size_of::<u16>();
            let dcrow = core.opt.kv_format.codes_bytes(d_elems);
            let dsrow = (d_elems / 32) * size_of::<u16>();
            for db in &self.dblocks {
                if qkv {
                    let cbytes = rows * dcrow;
                    let sbytes = rows * dsrow;
                    unsafe {
                        memcpy_d2h_sync_raw(
                            out.as_mut_ptr(),
                            db.k_codes + (at * dcrow) as u64,
                            cbytes,
                        )?;
                        out = &mut out[cbytes..];
                        memcpy_d2h_sync_raw(
                            out.as_mut_ptr(),
                            db.k_scales + (at * dsrow) as u64,
                            sbytes,
                        )?;
                        out = &mut out[sbytes..];
                        memcpy_d2h_sync_raw(
                            out.as_mut_ptr(),
                            db.v_codes + (at * dcrow) as u64,
                            cbytes,
                        )?;
                        out = &mut out[cbytes..];
                        memcpy_d2h_sync_raw(
                            out.as_mut_ptr(),
                            db.v_scales + (at * dsrow) as u64,
                            sbytes,
                        )?;
                        out = &mut out[sbytes..];
                    }
                } else {
                    let rbytes = rows * drow;
                    unsafe {
                        memcpy_d2h_sync_raw(out.as_mut_ptr(), db.k + (at * drow) as u64, rbytes)?;
                        out = &mut out[rbytes..];
                        memcpy_d2h_sync_raw(out.as_mut_ptr(), db.v + (at * drow) as u64, rbytes)?;
                        out = &mut out[rbytes..];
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
        unsafe { stream_synchronize(core.st) }?;
        let qkv = core.opt.kv_format.is_quant();
        let row = (self.mla_k_cache as usize) * size_of::<u16>();
        let crow = core.opt.kv_format.codes_bytes(self.mla_k_cache as usize);
        let srow = ((self.mla_k_cache as usize) / 32) * size_of::<u16>();
        let at = first as usize;
        let rows = n as usize;
        let skip = (first - from) as usize;
        let all = count as usize;
        let mut inp = src;

        for (il, b) in self.blocks.iter().enumerate() {
            if !core.runs(il) || !b.mla || rows == 0 {
                continue;
            }
            for p in 0..b.n_slots {
                if qkv {
                    unsafe {
                        memcpy_h2d_sync_raw(
                            b.lat_codes[p] + (at * crow) as u64,
                            inp.as_ptr().add(skip * crow),
                            rows * crow,
                        )?;
                    }
                    inp = &inp[all * crow..];
                    unsafe {
                        memcpy_h2d_sync_raw(
                            b.lat_scales[p] + (at * srow) as u64,
                            inp.as_ptr().add(skip * srow),
                            rows * srow,
                        )?;
                    }
                    inp = &inp[all * srow..];
                } else {
                    unsafe {
                        memcpy_h2d_sync_raw(
                            b.lat[p] + (at * row) as u64,
                            inp.as_ptr().add(skip * row),
                            rows * row,
                        )?;
                    }
                    inp = &inp[all * row..];
                }
            }
        }
        if self.dflash && core.next.is_none() && rows > 0 {
            let d_elems = (self.d_n_kv as usize) * (self.d_head_dim as usize);
            let drow = d_elems * size_of::<u16>();
            let dcrow = core.opt.kv_format.codes_bytes(d_elems);
            let dsrow = (d_elems / 32) * size_of::<u16>();
            for db in &self.dblocks {
                if qkv {
                    unsafe {
                        memcpy_h2d_sync_raw(
                            db.k_codes + (at * dcrow) as u64,
                            inp.as_ptr().add(skip * dcrow),
                            rows * dcrow,
                        )?;
                        inp = &inp[all * dcrow..];
                        memcpy_h2d_sync_raw(
                            db.k_scales + (at * dsrow) as u64,
                            inp.as_ptr().add(skip * dsrow),
                            rows * dsrow,
                        )?;
                        inp = &inp[all * dsrow..];
                        memcpy_h2d_sync_raw(
                            db.v_codes + (at * dcrow) as u64,
                            inp.as_ptr().add(skip * dcrow),
                            rows * dcrow,
                        )?;
                        inp = &inp[all * dcrow..];
                        memcpy_h2d_sync_raw(
                            db.v_scales + (at * dsrow) as u64,
                            inp.as_ptr().add(skip * dsrow),
                            rows * dsrow,
                        )?;
                        inp = &inp[all * dsrow..];
                    }
                } else {
                    unsafe {
                        memcpy_h2d_sync_raw(
                            db.k + (at * drow) as u64,
                            inp.as_ptr().add(skip * drow),
                            rows * drow,
                        )?;
                        inp = &inp[all * drow..];
                        memcpy_h2d_sync_raw(
                            db.v + (at * drow) as u64,
                            inp.as_ptr().add(skip * drow),
                            rows * drow,
                        )?;
                        inp = &inp[all * drow..];
                    }
                }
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
        if b.mla {
            return Ok(());
        }
        let slot_n = 3 * (self.d_inner as usize) * (K_CONV - 1)
            + (self.n_head as usize) * (self.kda_dim as usize) * (self.kda_dim as usize);
        let slot_bytes = slot_n * size_of::<f32>();
        for p in 0..b.n_slots {
            let off = (b.conv[p] - core.state) as usize;
            unsafe {
                memcpy_d2h_sync_raw(dst.as_mut_ptr().add(off), b.conv[p], slot_bytes)?;
            }
        }
        Ok(())
    }

    fn assign_scratch(&mut self, core: &mut EngineCore) {
        let n = core.rows;
        let d = n * (self.d_inner as usize);

        // KDA scratch
        self.proj = core.fbuf(3 * d);
        self.qkv = core.fbuf(3 * d);
        if self.gate_rank_kda > 0 {
            self.fa = core.fbuf(n * (self.gate_rank_kda as usize));
            self.ga = core.fbuf(n * (self.gate_rank_kda as usize));
        } else {
            self.fa = 0;
            self.ga = 0;
        }
        self.g1 = core.fbuf(d);
        self.g2 = core.fbuf(d);
        self.beta = core.fbuf(n * (self.n_head as usize));
        self.gated = core.fbuf(d);

        // MLA scratch
        if self.q_rank > 0 {
            self.q_t1 = core.fbuf(n * (self.q_rank as usize));
            self.q_qr = core.fbuf(n * (self.q_rank as usize));
        } else {
            self.q_t1 = 0;
            self.q_qr = 0;
        }
        self.q_all = core.fbuf(n * (self.n_head as usize) * (self.mla_k as usize));
        self.q_nope = core.fbuf(n * (self.n_head as usize) * (self.qk_nope as usize));
        self.q_abs = core.fbuf(n * (self.n_head as usize) * (self.kv_rank as usize));
        self.q_mla = core.fbuf(n * (self.n_head as usize) * (self.mla_k_cache as usize));
        self.kv_all = core.fbuf(n * (self.mla_k_cache as usize));
        self.kv_mla = core.fbuf(n * (self.mla_k_cache as usize));
        let mla_floats = unsafe {
            strata_mla_work_floats(
                K_MLA_SPLITS,
                K_MLA_SPLIT_MAX_ROWS,
                self.n_head,
                self.mla_k_cache,
                self.kv_rank,
            )
        };
        self.mla_tmp = core.fbuf(mla_floats);
        self.kqv = core.fbuf(n * (self.n_head as usize) * (self.kv_rank as usize));
        self.vout = core.fbuf(n * (self.n_head as usize) * (self.mla_v as usize));
        self.attn_gate = core.fbuf(n * (self.n_head as usize));

        // Loop scratch
        self.raw_stack = [0, 0];
        self.key_stack = [0, 0];
        if self.has_loop() {
            let n_core = (self.core_end - self.core_start) as usize;
            self.h_prelude = core.fbuf(n * core.n_embd);
            let n_bufs = if self.n_passes_run > 2 { 2 } else { 1 };
            for b in 0..n_bufs {
                self.raw_stack[b] = core.fbuf(n * n_core * core.n_embd);
                self.key_stack[b] = core.fbuf(n * n_core * core.n_embd);
            }
            self.m_attn = core.fbuf(n * core.n_embd);
            self.m_ffn = core.fbuf(n * core.n_embd);
            self.loop_cat = core.fbuf(n * 2 * core.n_embd);
            self.loop_r = core.fbuf(n * (self.gate_rank as usize));
            self.loop_f = core.fbuf(n * core.n_embd);
            self.loop_g = core.fbuf(n * core.n_embd);
        } else {
            self.h_prelude = 0;
            self.m_attn = 0;
            self.m_ffn = 0;
            self.loop_cat = 0;
            self.loop_r = 0;
            self.loop_f = 0;
            self.loop_g = 0;
        }

        // DFlash scratch
        if self.dflash && core.next.is_none() {
            let b = self.d_block_size as usize;
            let nw = core.opt.window.max(1) as usize;
            let kv_rows = n.max(b);
            self.d_aux = core.fbuf(n * (self.d_n_taps as usize) * core.n_embd);
            self.d_aux_win = core.fbuf(nw * (self.d_n_taps as usize) * core.n_embd);
            self.d_ctx = core.fbuf(n * core.n_embd);
            self.d_h = core.fbuf(b * core.n_embd);
            self.d_out = core.fbuf(b * core.n_embd);
            self.d_xn = core.fbuf(b * core.n_embd);
            self.d_cur = core.fbuf(b * core.n_embd);
            self.d_q = core.fbuf(b * (self.d_n_head as usize) * (self.d_head_dim as usize));
            self.d_k = core.fbuf(kv_rows * (self.d_n_kv as usize) * (self.d_head_dim as usize));
            self.d_v = core.fbuf(kv_rows * (self.d_n_kv as usize) * (self.d_head_dim as usize));
            self.d_ao = core.fbuf(b * (self.d_n_head as usize) * (self.d_head_dim as usize));
            self.d_g = core.fbuf(b * (self.d_ff as usize));
            self.d_u = core.fbuf(b * (self.d_ff as usize));
            self.d_f = core.fbuf(b * (self.d_ff as usize));
            self.d_score_chunk = 4.min(self.d_block_size);
            self.d_score = core.fbuf(
                (self.d_score_chunk as usize)
                    * (self.d_n_head as usize)
                    * (core.opt.max_context.max(0) as usize),
            );
            if self.d_h_guesses.is_null() {
                self.d_h_guesses = core
                    .hmalloc(32 * size_of::<StrataLikeliest>(), "dflash pinned guesses")
                    .expect("dflash pinned guesses")
                    .cast::<StrataLikeliest>();
            }
        }
    }

    fn widest(&self) -> usize {
        let d_wide = if self.dflash {
            (self.d_n_taps * self.n_embd)
                .max(self.d_n_head * self.d_head_dim)
                .max(self.d_ff)
        } else {
            0
        };
        [
            self.d_inner,
            self.n_head * self.mla_k,
            self.n_head * self.mla_v,
            self.q_rank,
            self.mla_k_cache,
            self.gate_rank_kda as i32,
            if self.looped {
                2 * self.n_embd
            } else {
                self.n_embd
            },
            d_wide,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
        .max(0) as usize
    }

    fn streams(&self) -> usize {
        1
    }

    fn shift_rows(&mut self, core: &mut EngineCore, by: isize) {
        core.shift_rows(by);
        if self.has_loop() {
            let core_stride = ((self.core_end - self.core_start) as isize) * (core.n_embd as isize);
            self.h_prelude = shift_dev_ptr(self.h_prelude, by * (core.n_embd as isize));
            for b in 0..2 {
                self.raw_stack[b] = shift_dev_ptr(self.raw_stack[b], by * core_stride);
                self.key_stack[b] = shift_dev_ptr(self.key_stack[b], by * core_stride);
            }
        }
        if self.dflash && core.next.is_none() {
            let aux_stride = (self.d_n_taps as isize) * (core.n_embd as isize);
            self.d_aux = shift_dev_ptr(self.d_aux, by * aux_stride);
            self.d_aux_win = shift_dev_ptr(self.d_aux_win, by * aux_stride);
        }
    }

    fn layer_head(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (
            mla,
            n_slots,
            has_loop_ctrl,
            loop_msg_query,
            loop_attn_down,
            loop_attn_forget,
            loop_attn_gain,
            loop_ffn_down,
            loop_ffn_forget,
            loop_ffn_gain,
        ) = {
            let b = &self.blocks[il];
            (
                b.mla,
                b.n_slots,
                b.has_loop_ctrl,
                b.loop_msg_query,
                b.loop_attn_down,
                b.loop_attn_forget,
                b.loop_attn_gain,
                b.loop_ffn_down,
                b.loop_ffn_forget,
                b.loop_ffn_gain,
            )
        };
        let slot = if n_slots > 1 { self.active_pass } else { 0 };
        let use_loop = has_loop_ctrl && self.active_pass > 0;
        let attn_norm_p = core.layers[il].attn_norm.p;
        let ffn_norm_p = core.layers[il].ffn_norm.p;

        if use_loop {
            check_rc(
                unsafe {
                    strata_loop_mix(
                        self.key_stack[self.stack_prev] as *const f32,
                        self.raw_stack[self.stack_prev] as *const f32,
                        loop_msg_query.p as *const f32,
                        self.m_attn as *mut f32,
                        self.m_ffn as *mut f32,
                        self.core_end - self.core_start,
                        core.n_embd as i32,
                        n as i32,
                        core.st,
                    )
                },
                "strata_loop_mix",
            )?;
            self.apply_loop_ctrl(
                core,
                &loop_attn_down,
                &loop_attn_forget,
                &loop_attn_gain,
                core.r,
                self.m_attn,
                core.cur,
                n,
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
        } else {
            check_rc(
                unsafe {
                    strata_rms_norm(
                        core.r as *const f32,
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
        }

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
        if mla {
            self.mla(core, il, slot, core.pos, n)?;
        } else {
            self.kda(core, il, slot, n)?;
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
            "strata_axpy(attn)",
        )?;

        if use_loop {
            self.apply_loop_ctrl(
                core,
                &loop_ffn_down,
                &loop_ffn_forget,
                &loop_ffn_gain,
                core.r,
                self.m_ffn,
                core.cur,
                n,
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
        } else {
            check_rc(
                unsafe {
                    strata_rms_norm(
                        core.r as *const f32,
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
        }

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
            self.maybe_tap_dflash(core, il, n)?;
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

    fn layer_tail(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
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
        self.maybe_tap_dflash(core, il, n)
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

        if self.gating_func == 2 {
            for e in 0..n_expert {
                probs[e] = 1.0 / (1.0 + (-logits[e]).exp());
                pick[e] = probs[e] + bias.get(e).copied().unwrap_or(0.0);
            }
        } else {
            let mut mx = logits[0];
            for &v in &logits[1..n_expert] {
                mx = mx.max(v);
            }
            let mut s = 0.0f32;
            for e in 0..n_expert {
                let ex = (logits[e] - mx).exp();
                probs[e] = ex;
                s += ex;
            }
            for e in 0..n_expert {
                probs[e] /= s;
                pick[e] = probs[e] + bias.get(e).copied().unwrap_or(0.0);
            }
        }

        if self.n_expert_groups > 1 && self.n_group_used < self.n_expert_groups {
            let n_groups = self.n_expert_groups as usize;
            let n_group_used = self.n_group_used as usize;
            let per_grp = n_expert / n_groups;
            let mut gscore = [0.0f32; 64];
            for g in 0..n_groups {
                let base = g * per_grp;
                let mut m1 = f32::NEG_INFINITY;
                let mut m2 = f32::NEG_INFINITY;
                for i in 0..per_grp {
                    let v = pick[base + i];
                    if v > m1 {
                        m2 = m1;
                        m1 = v;
                    } else if v > m2 {
                        m2 = v;
                    }
                }
                gscore[g] = if per_grp > 1 { m1 + m2 } else { m1 };
            }
            let mut keep_mask = 0u64;
            for _ in 0..n_group_used {
                let mut best = 0usize;
                for g in 1..n_groups {
                    if gscore[g] > gscore[best] {
                        best = g;
                    }
                }
                gscore[best] = f32::NEG_INFINITY;
                keep_mask |= 1u64 << best;
            }
            for e in 0..n_expert {
                if ((keep_mask >> (e / per_grp)) & 1) == 0 {
                    pick[e] = f32::NEG_INFINITY;
                }
            }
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
        let gate = if self.gating_func == 2 { 1 } else { 0 };
        if self.n_expert_groups > 1 && self.n_group_used < self.n_expert_groups {
            check_rc(
                unsafe {
                    strata_bailing_route_grouped(
                        core.rl as *const f32,
                        core.n_expert as i32,
                        core.n_used as i32,
                        self.n_expert_groups,
                        self.n_group_used,
                        n as i32,
                        gate,
                        probs_b_dev.p as *const f32,
                        i32::from(self.w_norm),
                        self.w_scale,
                        ids as *mut i32,
                        w as *mut f32,
                        core.st,
                    )
                },
                "strata_bailing_route_grouped",
            )?;
        } else {
            check_rc(
                unsafe {
                    strata_route_rows(
                        core.rl as *const f32,
                        core.n_expert as i32,
                        core.n_used as i32,
                        n as i32,
                        gate,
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
        }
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
                    (n * core.n_ff_shexp) as i32,
                    core.clamp_shexp[il],
                    core.st,
                )
            },
            "strata_swiglu_clamp(moe_shared)",
        )?;
        core.lin(&sh_down, core.h, core.fo, n, 0, 0, false)
    }

    fn head_key(&self, _core: &EngineCore, _il: usize, _n: usize) -> usize {
        0
    }

    fn batch_heads(&self) -> bool {
        false
    }

    fn has_loop(&self) -> bool {
        self.looped && self.n_passes_run > 1
    }

    fn loop_start(&self) -> usize {
        self.core_start as usize
    }

    fn loop_end(&self) -> usize {
        self.core_end as usize
    }

    fn loop_passes(&self) -> usize {
        self.n_passes_run as usize
    }

    fn set_loop_pass(&mut self, pass: usize) {
        self.active_pass = pass;
    }

    fn on_loop_pass(&mut self, core: &mut EngineCore, pass: usize, n: usize) -> Result<()> {
        let bytes = n * core.n_embd * size_of::<f32>();
        if pass == 0 {
            unsafe { memcpy_d2d_async_raw(self.h_prelude, core.r, bytes, core.st) }?;
            self.stack_prev = 0;
            self.stack_cur = 0;
        } else {
            unsafe { memcpy_d2d_async_raw(core.r, self.h_prelude, bytes, core.st) }?;
            let mask = if self.n_passes_run > 2 { 1 } else { 0 };
            self.stack_prev = (pass - 1) & mask;
            self.stack_cur = pass & mask;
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
        if pass + 1 >= self.n_passes_run as usize {
            return Ok(());
        }
        check_rc(
            unsafe {
                strata_loop_store_state(
                    core.r as *const f32,
                    self.raw_stack[self.stack_cur] as *mut f32,
                    self.key_stack[self.stack_cur] as *mut f32,
                    self.core_end - self.core_start,
                    (il as i32) - self.core_start,
                    core.n_embd as i32,
                    n as i32,
                    K_LOOP_NORM_EPS,
                    core.st,
                )
            },
            "strata_loop_store_state",
        )?;
        Ok(())
    }
}
