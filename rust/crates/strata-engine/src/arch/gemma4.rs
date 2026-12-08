//! Gemma 4 with routed experts (`"gemma4"`, e.g. Gemma 4 26B-A4B) and external
//! `"gemma4-assistant"` multi-layer draft model.
//!
//! Single residual stream with attention in every layer: 5:1 sliding-window layers
//! (keeping K/V in a per-sequence ring buffer) to full GQA layers (wider heads,
//! rotary frequency scaling via `rope_freqs.weight`, optional `attn_v.weight` falling
//! back to `kraw`). Each MoE layer runs a dense GELU MLP and routed GELU experts
//! side by side (normed separately before adding), with the router reading the
//! layer's residual normed by `rscale` (`ffn_gate_inp.scale`) and each expert
//! scaled by `escale` (`ffn_down_exps.scale`). Logits are softcapped by tanh.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use anyhow::{anyhow, bail, Result};
use strata_cuda::runtime::{
    memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, memset_async_raw, stream_synchronize,
};
use strata_gguf::MetaValue;
use strata_ple::{shape_of, K_TYPE_F32};

use crate::arch::ArchModel;
use crate::core::{Dev, EngineCore, TensorRef, Want, K_STAGE_ROWS};
use crate::kernels::{
    check_rc, strata_attend, strata_attend_batch, strata_axpy, strata_copy2, strata_geglu,
    strata_head_norm_rope, strata_native_quantize_q8_1, strata_rms_norm, strata_route_rows,
    strata_softcap, strata_store_f16, strata_store_f16_at,
};

const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;
const K_SCORE_FLOATS: usize = 16usize << 20;

#[inline]
fn meta_as_i64(v: &MetaValue) -> Option<i64> {
    match v {
        MetaValue::Bool(b) => Some(i64::from(*b)),
        _ => v.as_i64(),
    }
}

#[inline]
fn meta_as_f32(v: &MetaValue) -> Option<f32> {
    v.as_f64()
        .or_else(|| v.as_i64().map(|x| x as f64))
        .map(|f| f as f32)
}

#[inline]
fn of_layer(v: &MetaValue, il: usize) -> Result<i64> {
    match v {
        MetaValue::Array(items) => {
            let item = items
                .get(il)
                .ok_or_else(|| anyhow!("a per-layer value of the GGUF ends before its layers"))?;
            meta_as_i64(item)
                .ok_or_else(|| anyhow!("a per-layer value of the GGUF is not an integer"))
        }
        _ => meta_as_i64(v)
            .ok_or_else(|| anyhow!("a per-layer value of the GGUF is not an integer")),
    }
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
fn dg_tensor(core: &EngineCore, name: &str) -> Option<TensorRef> {
    core.dg.as_ref().and_then(|g| g.find(name)).map(|info| TensorRef {
        is_dg: true,
        info: info.clone(),
    })
}

#[derive(Default)]
struct Block {
    swa: bool,
    dim: i32,
    n_kv: i32,
    n_rot: i32,
    theta_scale: f32,
    wq: Dev,
    wk: Dev,
    wv: Dev,
    wo: Dev,
    q_norm: Dev,
    k_norm: Dev,
    post_attn: Dev,
    keys: u64,
    vals: u64,
    ffn_gate: Dev,
    ffn_up: Dev,
    ffn_down: Dev,
    post_mlp: Dev,
    pre_moe: Dev,
    post_moe: Dev,
    post_ffn: Dev,
    rscale: Dev,
    escale: Vec<f32>,
    escale_dev: Dev,
    out_scale: f32,
}

impl Block {
    fn new() -> Self {
        Self {
            out_scale: 1.0,
            ..Default::default()
        }
    }
}

#[derive(Clone, Copy)]
struct Guess {
    of: usize,
    dim: i32,
    n_rot: i32,
    swa: bool,
    theta_scale: f32,
    out_scale: f32,
    attn_norm: Dev,
    wq: Dev,
    wo: Dev,
    q_norm: Dev,
    post_attn: Dev,
    ffn_norm: Dev,
    ffn_gate: Dev,
    ffn_up: Dev,
    ffn_down: Dev,
    post_ffn: Dev,
}

impl Default for Guess {
    fn default() -> Self {
        Self {
            of: 0,
            dim: 0,
            n_rot: 0,
            swa: false,
            theta_scale: 0.0,
            out_scale: 1.0,
            attn_norm: Dev::default(),
            wq: Dev::default(),
            wo: Dev::default(),
            q_norm: Dev::default(),
            post_attn: Dev::default(),
            ffn_norm: Dev::default(),
            ffn_gate: Dev::default(),
            ffn_up: Dev::default(),
            ffn_down: Dev::default(),
            post_ffn: Dev::default(),
        }
    }
}

/// Gemma 4 with routed experts (`"gemma4"`) and optional `"gemma4-assistant"` drafter.
pub struct Gemma4 {
    n_layers_total: usize,
    n_embd: usize,
    blocks: Vec<Block>,
    swa: Vec<u8>,
    kv: Vec<i32>,
    n_head: i32,
    dim_full: i32,
    dim_swa: i32,
    rot_full: i32,
    rot_swa: i32,
    base_full: f32,
    base_swa: f32,
    window: i32,
    ring: i32,
    keep: i32,
    softcap: f32,
    freq: Dev,
    chunk: i32,

    // Device scratch
    qraw: u64,
    q: u64,
    kraw: u64,
    k: u64,
    vraw: u64,
    v: u64,
    att: u64,
    score: u64,
    mlp: u64,
    rin: u64,
    awork: u64,

    // External draft model ("gemma4-assistant")
    d_embd: i32,
    d_ff: i32,
    d_eps: f32,
    guess: Vec<Guess>,
    d_pre: Dev,
    d_post: Dev,
    d_out_norm: Dev,
    d_table: Dev,
    d_freq: Dev,
    dxh: u64,
    dg_gate: u64,
    dg_up: u64,
    dg_h: u64,
}

impl Default for Gemma4 {
    fn default() -> Self {
        Self::new()
    }
}

impl Gemma4 {
    pub fn new() -> Self {
        Self {
            n_layers_total: 0,
            n_embd: 0,
            blocks: Vec::new(),
            swa: Vec::new(),
            kv: Vec::new(),
            n_head: 0,
            dim_full: 0,
            dim_swa: 0,
            rot_full: 0,
            rot_swa: 0,
            base_full: 0.0,
            base_swa: 0.0,
            window: 0,
            ring: 0,
            keep: 0,
            softcap: 0.0,
            freq: Dev::default(),
            chunk: 1,
            qraw: 0,
            q: 0,
            kraw: 0,
            k: 0,
            vraw: 0,
            v: 0,
            att: 0,
            score: 0,
            mlp: 0,
            rin: 0,
            awork: 0,
            d_embd: 0,
            d_ff: 0,
            d_eps: 0.0,
            guess: Vec::new(),
            d_pre: Dev::default(),
            d_post: Dev::default(),
            d_out_norm: Dev::default(),
            d_table: Dev::default(),
            d_freq: Dev::default(),
            dxh: 0,
            dg_gate: 0,
            dg_up: 0,
            dg_h: 0,
        }
    }

    pub fn swa(&self) -> &[u8] {
        &self.swa
    }

    pub fn kv(&self) -> &[i32] {
        &self.kv
    }

    pub fn n_head(&self) -> i32 {
        self.n_head
    }

    pub fn dim_full(&self) -> i32 {
        self.dim_full
    }

    pub fn dim_swa(&self) -> i32 {
        self.dim_swa
    }

    pub fn rot_full(&self) -> i32 {
        self.rot_full
    }

    pub fn rot_swa(&self) -> i32 {
        self.rot_swa
    }

    pub fn base_full(&self) -> f32 {
        self.base_full
    }

    pub fn base_swa(&self) -> f32 {
        self.base_swa
    }

    pub fn window(&self) -> i32 {
        self.window
    }

    pub fn ring(&self) -> i32 {
        self.ring
    }

    pub fn keep(&self) -> i32 {
        self.keep
    }

    pub fn softcap(&self) -> f32 {
        self.softcap
    }

    pub fn d_embd(&self) -> i32 {
        self.d_embd
    }

    pub fn d_ff(&self) -> i32 {
        self.d_ff
    }

    pub fn d_eps(&self) -> f32 {
        self.d_eps
    }

    pub fn n_guess(&self) -> usize {
        self.guess.len()
    }

    pub fn guess_info(&self, il: usize) -> Option<(usize, i32, i32, bool, f32)> {
        self.guess
            .get(il)
            .map(|g| (g.of, g.dim, g.n_rot, g.swa, g.theta_scale))
    }

    #[doc(hidden)]
    pub fn init_cpu_blocks_for_test(&mut self, core: &EngineCore) {
        self.ring = core.opt.max_context.min(self.window + core.rows as i32);
        self.keep = self.window.min(self.ring);
        self.blocks.clear();
        self.blocks.resize_with(core.n_layer, Block::new);
        for il in 0..core.n_layer {
            if !core.runs(il) {
                continue;
            }
            let swa = self.swa[il] != 0;
            let b = &mut self.blocks[il];
            b.swa = swa;
            b.dim = if swa { self.dim_swa } else { self.dim_full };
            b.n_kv = self.kv[il];
            b.n_rot = if swa { self.rot_swa } else { self.rot_full };
            b.theta_scale = (if swa { self.base_swa } else { self.base_full })
                .powf(-2.0 / (b.n_rot as f32));
            b.escale = vec![1.0; core.n_expert];
        }
    }

    #[doc(hidden)]
    pub fn set_escale_for_test(&mut self, il: usize, escale: Vec<f32>) {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::new);
        }
        self.blocks[il].escale = escale;
    }

    fn load_draft_shape(&mut self, core: &EngineCore) -> Result<()> {
        let g = core
            .dg
            .as_ref()
            .ok_or_else(|| anyhow!("missing gemma4-assistant draft shards"))?;
        let file = &core.opt.draft_model;
        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("{file} is not a draft model for this model: {what}");
            }
            Ok(())
        };
        let arch = g.get("general.architecture").and_then(|v| v.as_str());
        need(
            arch == Some("gemma4-assistant"),
            &format!(
                "its architecture is {}, not 'gemma4-assistant'",
                arch.map(|s| format!("'{s}'")).unwrap_or_else(|| "missing".to_string())
            ),
        )?;
        let must = |key: &str| -> Result<&MetaValue> {
            core.meta_in(true, key)
                .ok_or_else(|| anyhow!("{file} is not a draft model for this model: no gemma4-assistant.{key}"))
        };
        let must_i = |key: &str| -> Result<i64> {
            meta_as_i64(must(key)?)
                .ok_or_else(|| anyhow!("{file} is not a draft model for this model: bad gemma4-assistant.{key}"))
        };
        let must_f = |key: &str| -> Result<f32> {
            meta_as_f32(must(key)?)
                .ok_or_else(|| anyhow!("{file} is not a draft model for this model: bad gemma4-assistant.{key}"))
        };

        self.d_embd = must_i("embedding_length")? as i32;
        self.d_ff = must_i("feed_forward_length")? as i32;
        self.d_eps = must_f("attention.layer_norm_rms_epsilon")?;
        let n = must_i("block_count")? as i32;
        need(
            must_i("embedding_length_out")? == core.n_embd as i64,
            "it is made for a model of another width",
        )?;
        need(
            self.d_embd > 0
                && self.d_embd % 32 == 0
                && self.d_embd <= core.n_embd as i32
                && self.d_ff > 0
                && self.d_ff % 32 == 0
                && n > 0
                && n <= 64,
            "bad embedding_length, feed_forward_length or block_count",
        )?;
        need(
            must_i("attention.sliding_window")? as i32 == self.window,
            "its window is not the model's",
        )?;
        let pattern = must("attention.sliding_window_pattern")?;
        let heads = must("attention.head_count")?;
        let kv = must("attention.head_count_kv")?;
        let dim_full = must_i("attention.key_length")? as i32;
        let dim_swa = must_i("attention.key_length_swa")? as i32;
        let rot = core.meta_in(true, "rope.dimension_count").and_then(meta_as_i64);
        let rot_swa = core.meta_in(true, "rope.dimension_count_swa").and_then(meta_as_i64);
        let base_full = must_f("rope.freq_base")?;
        let base_swa = core.meta_in(true, "rope.freq_base_swa").and_then(meta_as_f32);
        need(
            core.n_layer >= 2
                && self.swa[core.n_layer - 2] != 0
                && self.swa[core.n_layer - 1] == 0,
            "the model does not end on a window layer and a full layer",
        )?;

        self.guess = vec![Guess::default(); n as usize];
        for il in 0..(n as usize) {
            let swa = of_layer(pattern, il)? != 0;
            let of = if swa {
                core.n_layer - 2
            } else {
                core.n_layer - 1
            };
            let dim = if swa { dim_swa } else { dim_full };
            let n_rot = if swa {
                rot_swa.map(|v| v as i32).unwrap_or(dim_swa)
            } else {
                rot.map(|v| v as i32).unwrap_or(dim_full)
            };
            need(
                n_rot > 0 && n_rot % 2 == 0 && n_rot <= dim,
                "bad rope.dimension_count",
            )?;
            let base = if swa { base_swa.unwrap_or(base_full) } else { base_full };
            let theta_scale = base.powf(-2.0 / (n_rot as f32));
            let h_il = of_layer(heads, il)? as i32;
            let kv_il = of_layer(kv, il)? as i32;
            need(
                h_il == self.n_head
                    && dim == if swa { self.dim_swa } else { self.dim_full }
                    && kv_il == self.kv[of],
                &format!("layer {il}'s heads are not those of the model's layer {of}"),
            )?;
            let g_blk = &mut self.guess[il];
            g_blk.swa = swa;
            g_blk.of = of;
            g_blk.dim = dim;
            g_blk.n_rot = n_rot;
            g_blk.theta_scale = theta_scale;
        }
        Ok(())
    }

    fn window_runs<F>(&self, pos: i64, mut f: F) -> Result<()>
    where
        F: FnMut(usize, usize, usize) -> Result<()>,
    {
        let keep = self.keep as i64;
        let ring = self.ring as i64;
        if keep <= 0 || ring <= 0 {
            return Ok(());
        }
        let mut p = (pos - keep).max(0);
        while p < pos {
            let at = p % ring;
            let m = (pos - p).min(ring - at);
            f((p - (pos - keep)) as usize, at as usize, m as usize)?;
            p += m;
        }
        Ok(())
    }

    fn store(
        &self,
        core: &EngineCore,
        x: u64,
        cache: u64,
        swa: bool,
        n_kv: i32,
        dim: i32,
        pos: i64,
        n: usize,
    ) -> Result<()> {
        let width = n_kv * dim;
        if core.recording {
            return check_rc(
                unsafe {
                    strata_store_f16_at(
                        x as *const f32,
                        cache as *mut u16,
                        width,
                        core.at_dev as *const i64,
                        n as i32,
                        if swa { self.ring } else { 0 },
                        core.st,
                    )
                },
                "strata_store_f16_at",
            )
            .map_err(Into::into);
        }
        if !swa {
            return check_rc(
                unsafe {
                    strata_store_f16(
                        x as *const f32,
                        cache as *mut u16,
                        width,
                        pos,
                        n as i32,
                        core.st,
                    )
                },
                "strata_store_f16",
            )
            .map_err(Into::into);
        }
        let ring = self.ring as i64;
        let at = (pos % ring) as i32;
        let head = (n as i32).min(self.ring - at);
        check_rc(
            unsafe {
                strata_store_f16(
                    x as *const f32,
                    cache as *mut u16,
                    width,
                    at as i64,
                    head,
                    core.st,
                )
            },
            "strata_store_f16(ring head)",
        )?;
        if head < n as i32 {
            let tail_x = x + ((head as usize) * (width as usize) * size_of::<f32>()) as u64;
            check_rc(
                unsafe {
                    strata_store_f16(
                        tail_x as *const f32,
                        cache as *mut u16,
                        width,
                        0,
                        (n as i32) - head,
                        core.st,
                    )
                },
                "strata_store_f16(ring wrap)",
            )?;
        }
        Ok(())
    }

    fn attn(&self, core: &mut EngineCore, il: usize, pos: i64, n: usize) -> Result<()> {
        if core.rows_of.is_some() {
            return self.attn_rows(core, il, n);
        }
        let im = core.image_at(pos);
        for o in &core.images {
            let same_im = im.map_or(false, |cur| std::ptr::eq(cur, o));
            if o.at < pos + (n as i64)
                && o.at + (o.n as i64) > pos
                && (!same_im || o.at != pos || o.n != n as i32)
            {
                bail!("a picture's rows in a call with other rows");
            }
        }
        let (swa, dim, n_kv, n_rot, theta_scale, wq, wk, wv, wo, q_norm, k_norm, keys, vals) = {
            let b = &self.blocks[il];
            (
                b.swa,
                b.dim,
                b.n_kv,
                b.n_rot,
                b.theta_scale,
                b.wq,
                b.wk,
                b.wv,
                b.wo,
                b.q_norm,
                b.k_norm,
                b.keys,
                b.vals,
            )
        };
        let sees_all = swa && im.is_some();
        let freq = if swa {
            ptr::null()
        } else {
            self.freq.p as *const f32
        };
        let at = if core.recording {
            core.at_dev as *const i64
        } else {
            ptr::null()
        };

        core.lin(&wq, core.xn, self.qraw, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_head_norm_rope(
                    self.qraw as *const f32,
                    dim,
                    q_norm.p as *const f32,
                    self.q as *mut f32,
                    dim,
                    self.n_head,
                    n_rot,
                    theta_scale,
                    pos,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    freq,
                    ptr::null(),
                    1,
                    at,
                )
            },
            "strata_head_norm_rope(q)",
        )?;

        core.lin(&wk, core.xn, self.kraw, n, core.xq, 0, false)?;
        check_rc(
            unsafe {
                strata_head_norm_rope(
                    self.kraw as *const f32,
                    dim,
                    k_norm.p as *const f32,
                    self.k as *mut f32,
                    dim,
                    n_kv,
                    n_rot,
                    theta_scale,
                    pos,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    freq,
                    ptr::null(),
                    1,
                    at,
                )
            },
            "strata_head_norm_rope(k)",
        )?;

        let values = if wv.p != 0 {
            core.lin(&wv, core.xn, self.vraw, n, core.xq, 0, false)?;
            self.vraw
        } else {
            self.kraw
        };
        check_rc(
            unsafe {
                strata_head_norm_rope(
                    values as *const f32,
                    dim,
                    ptr::null(),
                    self.v as *mut f32,
                    dim,
                    n_kv,
                    0,
                    1.0,
                    pos,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    ptr::null(),
                    ptr::null(),
                    1,
                    ptr::null(),
                )
            },
            "strata_head_norm_rope(v)",
        )?;

        self.store(core, self.k, keys, swa, n_kv, dim, pos, n)?;
        self.store(core, self.v, vals, swa, n_kv, dim, pos, n)?;

        let window = if swa { self.window } else { 0 };
        let ring = if swa { self.ring } else { 0 };
        if n >= K_STAGE_ROWS {
            let score_floats =
                (self.chunk as usize) * (self.n_head as usize) * (core.opt.max_context as usize);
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
                        score_floats,
                        self.awork as *mut f32,
                        self.att as *mut f32,
                        dim,
                        self.n_head,
                        n_kv,
                        1.0,
                        core.st,
                        window,
                        ring,
                        i32::from(sees_all),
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
            let room = if at.is_null() {
                0
            } else if swa {
                (self.window + n as i32 - 1).min(core.opt.max_context)
            } else {
                core.room(n) as i32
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
                        self.chunk,
                        self.att as *mut f32,
                        dim,
                        self.n_head,
                        n_kv,
                        1.0,
                        core.st,
                        window,
                        ring,
                        i32::from(sees_all),
                        at,
                        room,
                        0,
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
        let (swa, dim, n_kv, n_rot, theta_scale, wq, wk, wv, wo, q_norm, k_norm, keys, vals) = {
            let b = &self.blocks[il];
            (
                b.swa,
                b.dim,
                b.n_kv,
                b.n_rot,
                b.theta_scale,
                b.wq,
                b.wk,
                b.wv,
                b.wo,
                b.q_norm,
                b.k_norm,
                b.keys,
                b.vals,
            )
        };
        let freq = if swa {
            ptr::null()
        } else {
            self.freq.p as *const f32
        };

        core.lin(&wq, core.xn, self.qraw, n, core.xq, 0, false)?;
        core.lin(&wk, core.xn, self.kraw, n, core.xq, 0, false)?;
        let values = if wv.p != 0 {
            core.lin(&wv, core.xn, self.vraw, n, core.xq, 0, false)?;
            self.vraw
        } else {
            self.kraw
        };
        check_rc(
            unsafe {
                strata_head_norm_rope(
                    values as *const f32,
                    dim,
                    ptr::null(),
                    self.v as *mut f32,
                    dim,
                    n_kv,
                    0,
                    1.0,
                    0,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    ptr::null(),
                    ptr::null(),
                    1,
                    ptr::null(),
                )
            },
            "strata_head_norm_rope(v rows)",
        )?;

        let hq_bytes = ((self.n_head as usize) * (dim as usize) * size_of::<f32>()) as u64;
        let kv_elems = (n_kv as usize) * (dim as usize);
        let kv_bytes = (kv_elems * size_of::<f32>()) as u64;
        let window = if swa { self.window } else { 0 };
        let ring = if swa { self.ring } else { 0 };
        let rows_of = core
            .rows_of
            .clone()
            .ok_or_else(|| anyhow!("attn_rows called without rows_of"))?;

        for (i, r) in rows_of.iter().take(n).enumerate() {
            let iu = i as u64;
            let ai = (core.at_dev as *const i64).wrapping_add(2 * i);
            let qraw_i = self.qraw + iu * hq_bytes;
            let q_i = self.q + iu * hq_bytes;
            let kraw_i = self.kraw + iu * kv_bytes;
            let k_i = self.k + iu * kv_bytes;
            let v_i = self.v + iu * kv_bytes;
            let att_i = self.att + iu * hq_bytes;

            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        qraw_i as *const f32,
                        dim,
                        q_norm.p as *const f32,
                        q_i as *mut f32,
                        dim,
                        self.n_head,
                        n_rot,
                        theta_scale,
                        0,
                        1,
                        core.rms_eps,
                        core.st,
                        freq,
                        ptr::null(),
                        1,
                        ai,
                    )
                },
                "strata_head_norm_rope(q row)",
            )?;
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        kraw_i as *const f32,
                        dim,
                        k_norm.p as *const f32,
                        k_i as *mut f32,
                        dim,
                        n_kv,
                        n_rot,
                        theta_scale,
                        0,
                        1,
                        core.rms_eps,
                        core.st,
                        freq,
                        ptr::null(),
                        1,
                        ai,
                    )
                },
                "strata_head_norm_rope(k row)",
            )?;

            let kc = core.seq_buf(r.seq, keys);
            let vc = core.seq_buf(r.seq, vals);
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        k_i as *const f32,
                        kc as *mut u16,
                        kv_elems as i32,
                        ai,
                        1,
                        ring,
                        core.st,
                    )
                },
                "strata_store_f16_at(k row)",
            )?;
            check_rc(
                unsafe {
                    strata_store_f16_at(
                        v_i as *const f32,
                        vc as *mut u16,
                        kv_elems as i32,
                        ai,
                        1,
                        ring,
                        core.st,
                    )
                },
                "strata_store_f16_at(v row)",
            )?;

            let keep_pos = core.pos;
            core.pos = r.pos;
            let sized = if swa {
                self.window.min(core.opt.max_context)
            } else {
                core.room(1) as i32
            };
            core.pos = keep_pos;

            check_rc(
                unsafe {
                    strata_attend(
                        q_i as *const f32,
                        kc as *const u16,
                        vc as *const u16,
                        r.pos,
                        1,
                        self.score as *mut f32,
                        self.chunk,
                        att_i as *mut f32,
                        dim,
                        self.n_head,
                        n_kv,
                        1.0,
                        core.st,
                        window,
                        ring,
                        0,
                        ai,
                        sized,
                        0,
                        ptr::null(),
                        ptr::null(),
                    )
                },
                "strata_attend(row)",
            )?;
        }
        core.lin(&wo, self.att, core.ao, n, 0, 0, false)
    }

    fn mlp(&self, core: &mut EngineCore, il: usize, n: usize, out: u64) -> Result<()> {
        let ffn_norm = core.layers[il].ffn_norm;
        let (ffn_gate, ffn_up, ffn_down) = {
            let b = &self.blocks[il];
            (b.ffn_gate, b.ffn_up, b.ffn_down)
        };
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.r as *const f32,
                    ffn_norm.p as *const f32,
                    core.cur as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(mlp)",
        )?;
        core.lin(&ffn_gate, core.cur, core.g, n, 0, 0, false)?;
        core.lin(&ffn_up, core.cur, core.u, n, 0, 0, false)?;
        check_rc(
            unsafe {
                strata_geglu(
                    core.g as *const f32,
                    core.u as *const f32,
                    core.h as *mut f32,
                    (n * core.n_ff) as i32,
                    core.st,
                )
            },
            "strata_geglu(mlp)",
        )?;
        core.lin(&ffn_down, core.h, out, n, 0, 0, false)
    }
}

impl ArchModel for Gemma4 {
    fn load_geometry(&mut self, core: &mut EngineCore) -> Result<()> {
        let other = core.dg.take();
        core.load_shape()?;
        self.n_layers_total = core.n_layer;
        self.n_embd = core.n_embd;

        let need = |ok: bool, what: &str| -> Result<()> {
            if !ok {
                bail!("unsupported model: {what}");
            }
            Ok(())
        };
        fn must<'a>(core: &'a EngineCore, key: &str) -> Result<&'a MetaValue> {
            core.meta_in(false, key)
                .ok_or_else(|| anyhow!("unsupported model: {key}"))
        }

        core.gelu = true;
        self.window = core.shape_i("attention.sliding_window")?;
        self.dim_full = core.shape_i("attention.key_length")?;
        self.dim_swa = core.shape_i("attention.key_length_swa")?;
        self.rot_full = core
            .meta_in(false, "rope.dimension_count")
            .and_then(meta_as_i64)
            .map(|v| v as i32)
            .unwrap_or(self.dim_full);
        self.rot_swa = core
            .meta_in(false, "rope.dimension_count_swa")
            .and_then(meta_as_i64)
            .map(|v| v as i32)
            .unwrap_or(self.dim_swa);
        self.base_full = core.shape_f("rope.freq_base")?;
        self.base_swa = core
            .meta_in(false, "rope.freq_base_swa")
            .and_then(meta_as_f32)
            .unwrap_or(self.base_full);
        self.softcap = core
            .meta_in(false, "final_logit_softcapping")
            .and_then(meta_as_f32)
            .unwrap_or(0.0);

        let pattern = must(core, "attention.sliding_window_pattern")?.clone();
        let heads = must(core, "attention.head_count")?.clone();
        let kv = must(core, "attention.head_count_kv")?.clone();
        self.swa.resize(core.n_layer, 0);
        self.kv.resize(core.n_layer, 0);
        self.n_head = of_layer(&heads, 0)? as i32;
        for il in 0..core.n_layer {
            self.swa[il] = u8::from(of_layer(&pattern, il)? != 0);
            self.kv[il] = of_layer(&kv, il)? as i32;
            need(
                of_layer(&heads, il)? as i32 == self.n_head,
                "layers with different numbers of heads",
            )?;
            need(
                self.kv[il] > 0 && self.n_head % self.kv[il] == 0,
                "bad attention.head_count_kv",
            )?;
        }
        need(
            self.n_head > 0 && self.n_head <= 256,
            "bad attention.head_count",
        )?;
        need(
            self.window > 0 && self.dim_full > 0 && self.dim_swa > 0,
            "bad attention.sliding_window or key lengths",
        )?;
        need(
            core.shape_i("attention.value_length")? == self.dim_full
                && core.shape_i("attention.value_length_swa")? == self.dim_swa,
            "the attention's keys and values differ in length",
        )?;
        need(
            self.rot_full > 0
                && self.rot_full % 2 == 0
                && self.rot_full <= self.dim_full
                && self.rot_swa > 0
                && self.rot_swa % 2 == 0
                && self.rot_swa <= self.dim_swa,
            "bad rope.dimension_count",
        )?;
        if let Some(shared) = core.meta_in(false, "attention.shared_kv_layers") {
            need(
                meta_as_i64(shared).unwrap_or(0) == 0,
                "layers that read another layer's keys and values",
            )?;
        }
        if let Some(per_layer) = core.meta_in(false, "embedding_length_per_layer_input") {
            need(
                meta_as_i64(per_layer).unwrap_or(0) == 0,
                "token embeddings of a layer's own",
            )?;
        }

        let gate = core.tensor(Some(0), "ffn_gate.weight", None);
        need(
            gate.as_ref().map_or(false, |g| g.shape().len() == 2),
            "no blk.0.ffn_gate.weight",
        )?;
        core.n_ff = gate.unwrap().shape()[1] as usize;

        core.clamp_exp = vec![f32::INFINITY; core.n_layer];
        core.clamp_shexp = core.clamp_exp.clone();

        if let Some(dg) = other {
            core.dg = Some(dg);
            self.load_draft_shape(core)?;
            core.block_is_dg = true;
            core.block_layer = false;
            core.draft = true;
        }
        Ok(())
    }

    fn begin_pass(&mut self) {
        self.blocks.clear();
        self.blocks.resize_with(self.n_layers_total, Block::new);
        self.freq = Dev::default();
    }

    fn load_layer(&mut self, core: &mut EngineCore, il: usize) -> Result<()> {
        if il >= self.blocks.len() {
            self.blocks.resize_with(il + 1, Block::new);
        }
        let n_embd = core.n_embd as i64;
        let f32_t = |core: &mut EngineCore, name: &str, a: i64| -> Result<Dev> {
            let t = core.tensor(Some(il), name, None);
            core.upload(t, &format!("blk.{il}.{name}"), a, 1, Want::F32, None)
        };
        let mat_t = |core: &mut EngineCore, name: &str, a: i64, b: i64| -> Result<Dev> {
            let t = core.tensor(Some(il), name, None);
            core.upload(t, &format!("blk.{il}.{name}"), a, b, Want::AnyMat, None)
        };

        let mut b = Block::new();
        b.swa = self.swa[il] != 0;
        b.dim = if b.swa { self.dim_swa } else { self.dim_full };
        b.n_kv = self.kv[il];
        b.n_rot = if b.swa { self.rot_swa } else { self.rot_full };
        b.theta_scale = (if b.swa { self.base_swa } else { self.base_full })
            .powf(-2.0 / (b.n_rot as f32));
        core.layers[il].fixed = true;

        core.layers[il].attn_norm = f32_t(core, "attn_norm.weight", n_embd)?;
        b.wq = mat_t(core, "attn_q.weight", n_embd, (self.n_head as i64) * (b.dim as i64))?;
        b.wk = mat_t(core, "attn_k.weight", n_embd, (b.n_kv as i64) * (b.dim as i64))?;
        if core.tensor(Some(il), "attn_v.weight", None).is_some() {
            b.wv = mat_t(core, "attn_v.weight", n_embd, (b.n_kv as i64) * (b.dim as i64))?;
        }
        b.wo = mat_t(core, "attn_output.weight", (self.n_head as i64) * (b.dim as i64), n_embd)?;
        b.q_norm = f32_t(core, "attn_q_norm.weight", b.dim as i64)?;
        b.k_norm = f32_t(core, "attn_k_norm.weight", b.dim as i64)?;
        b.post_attn = f32_t(core, "post_attention_norm.weight", n_embd)?;
        if !b.swa && self.freq.is_null() {
            let rf = core.tensor(None, "rope_freqs.weight", None);
            self.freq = core.upload(
                rf,
                "rope_freqs.weight",
                (b.n_rot / 2) as i64,
                1,
                Want::F32,
                None,
            )?;
        }

        core.layers[il].ffn_norm = f32_t(core, "ffn_norm.weight", n_embd)?;
        let n_ff = core.n_ff as i64;
        b.ffn_gate = mat_t(core, "ffn_gate.weight", n_embd, n_ff)?;
        b.ffn_up = mat_t(core, "ffn_up.weight", n_embd, n_ff)?;
        b.ffn_down = mat_t(core, "ffn_down.weight", n_ff, n_embd)?;
        b.post_ffn = f32_t(core, "post_ffw_norm.weight", n_embd)?;
        if let Some(s) = core.tensor(Some(il), "layer_output_scale.weight", None) {
            if s.dtype_id() != K_TYPE_F32
                || s.elements() != 1
                || core.tensor_payload(&s)? != size_of::<f32>()
            {
                bail!("{} is {}, expected F32 [1]", s.name(), shape_of(&s.info));
            }
            let raw = core.tensor_data(&s)?;
            b.out_scale = f32::from_le_bytes(raw[..4].try_into().unwrap());
        }

        if core.tensor(Some(il), "ffn_gate_inp.weight", None).is_none() {
            self.blocks[il] = b;
            return Ok(());
        }

        b.rscale = f32_t(core, "ffn_gate_inp.scale", n_embd)?;
        b.post_mlp = f32_t(core, "post_ffw_norm_1.weight", n_embd)?;
        b.pre_moe = f32_t(core, "pre_ffw_norm_2.weight", n_embd)?;
        b.post_moe = f32_t(core, "post_ffw_norm_2.weight", n_embd)?;
        core.load_moe(il, false)?;

        b.escale = vec![1.0; core.n_expert];
        if let Some(s) = core.tensor(Some(il), "ffn_down_exps.scale", None) {
            if s.dtype_id() != K_TYPE_F32
                || (s.elements() as usize) != core.n_expert
                || core.tensor_payload(&s)? != core.n_expert * size_of::<f32>()
            {
                bail!(
                    "{} is {}, expected F32 [{}]",
                    s.name(),
                    shape_of(&s.info),
                    core.n_expert
                );
            }
            b.escale_dev = core.upload(
                Some(s.clone()),
                &format!("blk.{il}.ffn_down_exps.scale"),
                core.n_expert as i64,
                1,
                Want::F32,
                None,
            )?;
            let raw = core.tensor_data(&s)?;
            for (dst, chunk) in b.escale.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        for other in [
            "ffn_gate_exps.scale",
            "ffn_up_exps.scale",
            "ffn_gate_up_exps.scale",
        ] {
            if core.tensor(Some(il), other, None).is_some() {
                bail!("blk.{il}.{other}: a scale this engine does not apply");
            }
        }

        self.blocks[il] = b;
        Ok(())
    }

    fn load_drafter(&mut self, core: &mut EngineCore) -> Result<()> {
        if self.guess.is_empty() {
            return Ok(());
        }
        let n_embd = core.n_embd as i64;
        let n_vocab = core.n_vocab as i64;
        let d_embd = self.d_embd as i64;
        let d_ff = self.d_ff as i64;

        self.d_pre = core.upload(
            dg_tensor(core, "nextn.pre_projection.weight"),
            "nextn.pre_projection.weight",
            2 * n_embd,
            d_embd,
            Want::AnyMat,
            None,
        )?;
        self.d_post = core.upload(
            dg_tensor(core, "nextn.post_projection.weight"),
            "nextn.post_projection.weight",
            d_embd,
            n_embd,
            Want::AnyMat,
            None,
        )?;
        self.d_out_norm = core.upload(
            dg_tensor(core, "output_norm.weight"),
            "output_norm.weight",
            d_embd,
            1,
            Want::F32,
            None,
        )?;
        self.d_table = core.upload(
            dg_tensor(core, "token_embd.weight"),
            "token_embd.weight",
            d_embd,
            n_vocab,
            Want::GuessMat,
            None,
        )?;
        self.d_freq = Dev::default();

        for il in 0..self.guess.len() {
            let (dim, n_rot, swa) = {
                let g = &self.guess[il];
                (g.dim, g.n_rot, g.swa)
            };
            let f32_t = |core: &mut EngineCore, n: &str, a: i64| -> Result<Dev> {
                let name = format!("blk.{il}.{n}");
                let t = dg_tensor(core, &name);
                core.upload(t, &name, a, 1, Want::F32, None)
            };
            let mat_t = |core: &mut EngineCore, n: &str, a: i64, b: i64| -> Result<Dev> {
                let name = format!("blk.{il}.{n}");
                let t = dg_tensor(core, &name);
                core.upload(t, &name, a, b, Want::AnyMat, None)
            };

            let attn_norm = f32_t(core, "attn_norm.weight", d_embd)?;
            let wq = mat_t(core, "attn_q.weight", d_embd, (self.n_head as i64) * (dim as i64))?;
            let wo = mat_t(core, "attn_output.weight", (self.n_head as i64) * (dim as i64), d_embd)?;
            let q_norm = f32_t(core, "attn_q_norm.weight", dim as i64)?;
            let post_attn = f32_t(core, "post_attention_norm.weight", d_embd)?;
            let ffn_norm = f32_t(core, "ffn_norm.weight", d_embd)?;
            let ffn_gate = mat_t(core, "ffn_gate.weight", d_embd, d_ff)?;
            let ffn_up = mat_t(core, "ffn_up.weight", d_embd, d_ff)?;
            let ffn_down = mat_t(core, "ffn_down.weight", d_ff, d_embd)?;
            let post_ffn = f32_t(core, "post_ffw_norm.weight", d_embd)?;
            if !swa && self.d_freq.is_null() {
                self.d_freq = core.upload(
                    dg_tensor(core, "rope_freqs.weight"),
                    "rope_freqs.weight",
                    (n_rot / 2) as i64,
                    1,
                    Want::F32,
                    None,
                )?;
            }
            let mut out_scale = 1.0f32;
            if let Some(s) = dg_tensor(core, &format!("blk.{il}.layer_output_scale.weight")) {
                if s.dtype_id() != K_TYPE_F32
                    || s.elements() != 1
                    || core.tensor_payload(&s)? != size_of::<f32>()
                {
                    bail!("{} is {}, expected F32 [1]", s.name(), shape_of(&s.info));
                }
                let raw = core.tensor_data(&s)?;
                out_scale = f32::from_le_bytes(raw[..4].try_into().unwrap());
            }

            let g = &mut self.guess[il];
            g.attn_norm = attn_norm;
            g.wq = wq;
            g.wo = wo;
            g.q_norm = q_norm;
            g.post_attn = post_attn;
            g.ffn_norm = ffn_norm;
            g.ffn_gate = ffn_gate;
            g.ffn_up = ffn_up;
            g.ffn_down = ffn_down;
            g.post_ffn = post_ffn;
            g.out_scale = out_scale;
        }
        Ok(())
    }

    fn draft_step(&mut self, core: &mut EngineCore, token: i32, i: usize) -> Result<()> {
        if core.pos < 1 {
            bail!("draft: the sequence has no token yet");
        }
        let e = core.n_embd;
        let a = self.d_embd;
        let own = core.hn + (e * size_of::<f32>()) as u64;
        unsafe {
            core.embed(token, core.h_r)?;
            let scale = self.embed_scale();
            for k in 0..e {
                *core.h_r.add(k) *= scale;
            }
        }
        let src_h = if i == 0 { core.hn } else { own };
        check_rc(
            unsafe {
                strata_copy2(
                    core.h_r.cast::<c_void>(),
                    self.dxh as *mut c_void,
                    e as i32,
                    src_h as *const c_void,
                    (self.dxh + (e * size_of::<f32>()) as u64) as *mut c_void,
                    e as i32,
                    core.st,
                )
            },
            "strata_copy2(gemma4 draft)",
        )?;

        let x = core.r;
        let d_pre = self.d_pre;
        core.lin(&d_pre, self.dxh, x, 1, 0, 0, false)?;

        for idx in 0..self.guess.len() {
            let g = self.guess[idx];
            let (n_kv, keys, vals) = {
                let b = &self.blocks[g.of];
                (b.n_kv, b.keys, b.vals)
            };
            check_rc(
                unsafe {
                    strata_rms_norm(
                        x as *const f32,
                        g.attn_norm.p as *const f32,
                        core.xn as *mut f32,
                        a,
                        1,
                        self.d_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(draft attn_norm)",
            )?;
            core.lin(&g.wq, core.xn, self.qraw, 1, 0, 0, false)?;
            let freq = if g.swa {
                ptr::null()
            } else {
                self.d_freq.p as *const f32
            };
            check_rc(
                unsafe {
                    strata_head_norm_rope(
                        self.qraw as *const f32,
                        g.dim,
                        g.q_norm.p as *const f32,
                        self.q as *mut f32,
                        g.dim,
                        self.n_head,
                        g.n_rot,
                        g.theta_scale,
                        core.pos,
                        1,
                        self.d_eps,
                        core.st,
                        freq,
                        ptr::null(),
                        1,
                        ptr::null(),
                    )
                },
                "strata_head_norm_rope(draft q)",
            )?;
            check_rc(
                unsafe {
                    strata_attend(
                        self.q as *const f32,
                        keys as *const u16,
                        vals as *const u16,
                        core.pos - 1,
                        1,
                        self.score as *mut f32,
                        self.chunk,
                        self.att as *mut f32,
                        g.dim,
                        self.n_head,
                        n_kv,
                        1.0,
                        core.st,
                        if g.swa { self.window - 1 } else { 0 },
                        if g.swa { self.ring } else { 0 },
                        0,
                        ptr::null(),
                        0,
                        0,
                        ptr::null(),
                        ptr::null(),
                    )
                },
                "strata_attend(draft)",
            )?;
            core.lin(&g.wo, self.att, core.ao, 1, 0, 0, false)?;
            check_rc(
                unsafe {
                    strata_rms_norm(
                        core.ao as *const f32,
                        g.post_attn.p as *const f32,
                        core.cur as *mut f32,
                        a,
                        1,
                        self.d_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(draft post_attn)",
            )?;
            check_rc(
                unsafe {
                    strata_axpy(
                        core.cur as *const f32,
                        1.0,
                        x as *mut f32,
                        a,
                        1,
                        core.st,
                    )
                },
                "strata_axpy(draft attn)",
            )?;

            check_rc(
                unsafe {
                    strata_rms_norm(
                        x as *const f32,
                        g.ffn_norm.p as *const f32,
                        core.xn as *mut f32,
                        a,
                        1,
                        self.d_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(draft ffn_norm)",
            )?;
            core.lin(&g.ffn_gate, core.xn, self.dg_gate, 1, 0, 0, false)?;
            core.lin(&g.ffn_up, core.xn, self.dg_up, 1, 0, 0, false)?;
            check_rc(
                unsafe {
                    strata_geglu(
                        self.dg_gate as *const f32,
                        self.dg_up as *const f32,
                        self.dg_h as *mut f32,
                        self.d_ff,
                        core.st,
                    )
                },
                "strata_geglu(draft)",
            )?;
            core.lin(&g.ffn_down, self.dg_h, core.cur, 1, 0, 0, false)?;
            check_rc(
                unsafe {
                    strata_rms_norm(
                        core.cur as *const f32,
                        g.post_ffn.p as *const f32,
                        core.fo as *mut f32,
                        a,
                        1,
                        self.d_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(draft post_ffn)",
            )?;
            check_rc(
                unsafe {
                    strata_axpy(
                        core.fo as *const f32,
                        1.0,
                        x as *mut f32,
                        a,
                        1,
                        core.st,
                    )
                },
                "strata_axpy(draft ffn)",
            )?;
            if g.out_scale != 1.0 {
                check_rc(
                    unsafe {
                        strata_axpy(
                            x as *const f32,
                            g.out_scale,
                            x as *mut f32,
                            a,
                            0,
                            core.st,
                        )
                    },
                    "strata_axpy(draft out_scale)",
                )?;
            }
        }

        let d_out_norm = self.d_out_norm;
        check_rc(
            unsafe {
                strata_rms_norm(
                    x as *const f32,
                    d_out_norm.p as *const f32,
                    core.xn as *mut f32,
                    a,
                    1,
                    self.d_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(draft out_norm)",
        )?;
        let mut table = self.d_table;
        table.n_out = core.draft_rows() as i32;
        let logits = core.logits_dev;
        core.lin(&table, core.xn, logits, 1, 0, 0, false)?;
        let d_post = self.d_post;
        core.lin(&d_post, core.xn, own, 1, 0, 0, false)
    }

    fn sees(&self) -> bool {
        true
    }

    fn whole(&self, core: &EngineCore, at: i64, m: i64) -> i64 {
        for im in &core.images {
            if at >= im.at + (im.n as i64) {
                continue;
            }
            if at < im.at {
                return m.min(im.at - at);
            }
            if at != im.at {
                panic!("a sequence cannot go on from the middle of a picture");
            }
            if (im.n as usize) > core.rows {
                panic!(
                    "a picture of {} rows is more than a prompt batch ({}): raise --prompt-batch or lower the picture's tokens",
                    im.n, core.rows
                );
            }
            return im.n as i64;
        }
        m
    }

    fn embed_scale(&self) -> f32 {
        (self.n_embd as f32).sqrt()
    }

    fn finish_logits(&mut self, core: &mut EngineCore, logits: u64, rows: usize) -> Result<()> {
        if self.softcap > 0.0 {
            check_rc(
                unsafe {
                    strata_softcap(
                        logits as *mut f32,
                        rows * core.n_vocab,
                        self.softcap,
                        core.st,
                    )
                },
                "strata_softcap",
            )?;
        }
        Ok(())
    }

    fn recurrent_floats(&self) -> usize {
        0
    }

    fn extra_bytes(&self, core: &EngineCore) -> usize {
        let mut b = 0usize;
        for (il, blk) in self.blocks.iter().enumerate() {
            if core.runs(il) && blk.swa {
                b += 2 * (self.keep as usize) * (blk.n_kv as usize) * (blk.dim as usize) * size_of::<u16>();
            }
        }
        b
    }

    fn alloc_caches(&mut self, core: &mut EngineCore) -> Result<()> {
        self.ring = core.opt.max_context.min(self.window + core.rows as i32);
        self.keep = self.window.min(self.ring);
        let mut rings = 0usize;
        for (il, b) in self.blocks.iter().enumerate() {
            if core.runs(il) && b.swa {
                rings += 2 * (self.ring as usize) * (b.n_kv as usize) * (b.dim as usize);
            }
        }
        let mut kv = if rings > 0 {
            core.seq_alloc(rings * size_of::<u16>(), "the attention cache")?
        } else {
            0
        };
        for il in 0..self.blocks.len() {
            if !core.runs(il) {
                continue;
            }
            let b = &mut self.blocks[il];
            let row = (b.n_kv as usize) * (b.dim as usize);
            if b.swa {
                let ring_bytes = ((self.ring as usize) * row * size_of::<u16>()) as u64;
                b.keys = kv;
                kv += ring_bytes;
                b.vals = kv;
                kv += ring_bytes;
            } else {
                let row_bytes = row * size_of::<u16>();
                b.keys = core.kv_alloc(row_bytes, 1)?;
                b.vals = core.kv_alloc(row_bytes, 1)?;
            }
        }
        let denom = (self.n_head.max(1) as usize) * (core.opt.max_context.max(1) as usize);
        self.chunk = (K_SCORE_FLOATS / denom).clamp(1, core.rows.max(1)) as i32;
        Ok(())
    }

    fn card_row_bytes(&self, core: &EngineCore) -> usize {
        let mut b = 0usize;
        for (il, blk) in self.blocks.iter().enumerate() {
            if core.runs(il) && !blk.swa {
                b += 2 * (blk.n_kv as usize) * (blk.dim as usize) * size_of::<u16>();
            }
        }
        b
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
        let mut off = 0usize;
        for (il, b) in self.blocks.iter().enumerate() {
            if !core.runs(il) || b.swa {
                continue;
            }
            let row = (b.n_kv as usize) * (b.dim as usize) * size_of::<u16>();
            let bytes = (n as usize) * row;
            if bytes == 0 {
                continue;
            }
            for cache in [b.keys, b.vals] {
                unsafe {
                    memcpy_d2h_sync_raw(
                        dst[off..].as_mut_ptr(),
                        cache + ((first as usize) * row) as u64,
                        bytes,
                    )?;
                }
                off += bytes;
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
        let mut off = 0usize;
        for (il, b) in self.blocks.iter().enumerate() {
            if !core.runs(il) || b.swa {
                continue;
            }
            let row = (b.n_kv as usize) * (b.dim as usize) * size_of::<u16>();
            let bytes = (n as usize) * row;
            if bytes == 0 {
                continue;
            }
            let skip = ((first - from) as usize) * row;
            let stride = (count as usize) * row;
            for cache in [b.keys, b.vals] {
                unsafe {
                    memcpy_h2d_sync_raw(
                        cache + ((first as usize) * row) as u64,
                        src[off + skip..].as_ptr(),
                        bytes,
                    )?;
                }
                off += stride;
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
        if !self.blocks[il].swa {
            return Ok(());
        }
        let mut off = core.state_n * size_of::<f32>();
        for j in 0..il {
            let b = &self.blocks[j];
            if core.runs(j) && b.swa {
                off += 2 * (self.keep as usize) * (b.n_kv as usize) * (b.dim as usize) * size_of::<u16>();
            }
        }
        let b = &self.blocks[il];
        let row = (b.n_kv as usize) * (b.dim as usize) * size_of::<u16>();
        let keep_bytes = (self.keep as usize) * row;
        for cache in [b.keys, b.vals] {
            dst[off..off + keep_bytes].fill(0);
            self.window_runs(pos, |slot, at, m| {
                unsafe {
                    memcpy_d2h_sync_raw(
                        dst[off + slot * row..].as_mut_ptr(),
                        cache + (at * row) as u64,
                        m * row,
                    )?;
                }
                Ok(())
            })?;
            off += keep_bytes;
        }
        Ok(())
    }

    fn load_extra(&mut self, core: &mut EngineCore, src: &[u8], pos: i64) -> Result<()> {
        let mut off = 0usize;
        for (il, b) in self.blocks.iter().enumerate() {
            if !core.runs(il) || !b.swa {
                continue;
            }
            let row = (b.n_kv as usize) * (b.dim as usize) * size_of::<u16>();
            let keep_bytes = (self.keep as usize) * row;
            for cache in [b.keys, b.vals] {
                self.window_runs(pos, |slot, at, m| {
                    unsafe {
                        memcpy_h2d_sync_raw(
                            cache + (at * row) as u64,
                            src[off + slot * row..].as_ptr(),
                            m * row,
                        )?;
                    }
                    Ok(())
                })?;
                off += keep_bytes;
            }
        }
        Ok(())
    }

    fn assign_scratch(&mut self, core: &mut EngineCore) {
        let n = core.rows;
        let heads = n * self.widest();
        let mut kv = 0usize;
        for b in &self.blocks {
            kv = kv.max(n * (b.n_kv as usize) * (b.dim as usize));
        }
        self.qraw = core.fbuf(heads);
        self.q = core.fbuf(heads);
        self.kraw = core.fbuf(kv);
        self.k = core.fbuf(kv);
        self.vraw = core.fbuf(kv);
        self.v = core.fbuf(kv);
        self.att = core.fbuf(heads);
        self.score = core.fbuf(
            (self.chunk as usize)
                * (self.n_head as usize)
                * (core.opt.max_context.max(0) as usize),
        );
        self.mlp = core.fbuf(n * core.n_embd);
        self.rin = core.fbuf(n * core.n_embd);
        if !self.guess.is_empty() {
            self.dxh = core.fbuf(2 * core.n_embd);
            self.dg_gate = core.fbuf(self.d_ff as usize);
            self.dg_up = core.fbuf(self.d_ff as usize);
            self.dg_h = core.fbuf(self.d_ff as usize);
        } else {
            self.dxh = 0;
            self.dg_gate = 0;
            self.dg_up = 0;
            self.dg_h = 0;
        }
        if core.rows >= K_STAGE_ROWS {
            self.awork = core.fbuf(heads + heads / 2 + 1 + 3 * n * (self.n_head as usize));
        } else {
            self.awork = 0;
        }
    }

    fn widest(&self) -> usize {
        let attn_w = self.n_head * self.dim_full.max(self.dim_swa);
        let draft_in = if self.guess.is_empty() {
            0
        } else {
            2 * (self.n_embd as i32)
        };
        attn_w.max(draft_in).max(self.d_ff).max(0) as usize
    }

    fn streams(&self) -> usize {
        1
    }

    fn shift_rows(&mut self, core: &mut EngineCore, by: isize) {
        core.shift_rows(by);
        self.mlp = shift_dev_ptr(self.mlp, by * (core.n_embd as isize));
    }

    fn layer_head(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (post_attn, post_ffn, rscale, pre_moe, out_scale) = {
            let b = &self.blocks[il];
            (b.post_attn, b.post_ffn, b.rscale, b.pre_moe, b.out_scale)
        };
        let attn_norm = core.layers[il].attn_norm;
        let is_moe = core.layers[il].moe;
        let all = n * core.n_embd;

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
            "strata_rms_norm(attn_in)",
        )?;
        check_rc(
            unsafe {
                strata_native_quantize_q8_1(
                    core.xn as *const f32,
                    core.xq as *mut c_void,
                    all as i32,
                    1,
                    core.st,
                )
            },
            "strata_native_quantize_q8_1(attn_in)",
        )?;
        core.dbg("attn_in", il as isize, core.xn, core.n_embd);
        self.attn(core, il, core.pos, n)?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.ao as *const f32,
                    post_attn.p as *const f32,
                    core.cur as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(post_attn)",
        )?;
        core.dbg("attn", il as isize, core.cur, core.n_embd);
        check_rc(
            unsafe {
                strata_axpy(
                    core.cur as *const f32,
                    1.0,
                    core.r as *mut f32,
                    all as i32,
                    1,
                    core.st,
                )
            },
            "strata_axpy(attn)",
        )?;

        if !is_moe {
            self.mlp(core, il, n, core.fo)?;
            check_rc(
                unsafe {
                    strata_rms_norm(
                        core.fo as *const f32,
                        post_ffn.p as *const f32,
                        core.cur as *mut f32,
                        core.n_embd as i32,
                        n as i32,
                        core.rms_eps,
                        core.st,
                        0,
                    )
                },
                "strata_rms_norm(post_ffn)",
            )?;
            core.dbg("ffn", il as isize, core.cur, core.n_embd);
            check_rc(
                unsafe {
                    strata_axpy(
                        core.cur as *const f32,
                        1.0,
                        core.r as *mut f32,
                        all as i32,
                        1,
                        core.st,
                    )
                },
                "strata_axpy(ffn)",
            )?;
            if out_scale != 1.0 {
                check_rc(
                    unsafe {
                        strata_axpy(
                            core.r as *const f32,
                            out_scale,
                            core.r as *mut f32,
                            all as i32,
                            0,
                            core.st,
                        )
                    },
                    "strata_axpy(out_scale)",
                )?;
            }
            return Ok(());
        }

        check_rc(
            unsafe {
                strata_rms_norm(
                    core.r as *const f32,
                    rscale.p as *const f32,
                    self.rin as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(rscale)",
        )?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.r as *const f32,
                    pre_moe.p as *const f32,
                    core.xn as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(pre_moe)",
        )?;
        check_rc(
            unsafe {
                strata_native_quantize_q8_1(
                    core.xn as *const f32,
                    core.xq as *mut c_void,
                    all as i32,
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
                        all as i32,
                        core.st,
                    )
                },
                "strata_copy2(moe_router)",
            )?;
        }
        Ok(())
    }

    fn layer_tail(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let (post_moe, post_ffn, out_scale) = {
            let b = &self.blocks[il];
            (b.post_moe, b.post_ffn, b.out_scale)
        };
        let all = n * core.n_embd;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.fo as *const f32,
                    post_moe.p as *const f32,
                    core.cur as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(post_moe)",
        )?;
        check_rc(
            unsafe {
                strata_axpy(
                    self.mlp as *const f32,
                    1.0,
                    core.cur as *mut f32,
                    all as i32,
                    1,
                    core.st,
                )
            },
            "strata_axpy(mlp)",
        )?;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.cur as *const f32,
                    post_ffn.p as *const f32,
                    core.fo as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(post_ffn)",
        )?;
        check_rc(
            unsafe {
                strata_axpy(
                    core.fo as *const f32,
                    1.0,
                    core.r as *mut f32,
                    all as i32,
                    1,
                    core.st,
                )
            },
            "strata_axpy(layer_tail)",
        )?;
        if out_scale != 1.0 {
            check_rc(
                unsafe {
                    strata_axpy(
                        core.r as *const f32,
                        out_scale,
                        core.r as *mut f32,
                        all as i32,
                        0,
                        core.st,
                    )
                },
                "strata_axpy(out_scale)",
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
        probs: &mut [f32],
    ) {
        let escale = self
            .blocks
            .get(il)
            .map(|b| b.escale.as_slice())
            .unwrap_or(&[]);
        let n_expert = core.n_expert;
        let n_used = core.n_used;
        let s = 1.0f32 / (core.n_embd as f32).sqrt();
        let mut mx = logits[0] * s;
        for &v in &logits[1..n_expert] {
            mx = mx.max(v * s);
        }
        let mut all = 0.0f64;
        for e in 0..n_expert {
            let p = (logits[e] * s - mx).exp();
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
            let es = escale.get(ids[k] as usize).copied().unwrap_or(1.0);
            w[k] = w[k] / denom * es;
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
        let escale_dev = self.blocks[il].escale_dev;
        check_rc(
            unsafe {
                strata_route_rows(
                    core.rl as *const f32,
                    core.n_expert as i32,
                    core.n_used as i32,
                    n as i32,
                    0,
                    1.0 / (core.n_embd as f32).sqrt(),
                    ptr::null(),
                    escale_dev.p as *const f32,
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
        unsafe {
            memset_async_raw(
                core.fo,
                0,
                n * core.n_embd * size_of::<f32>(),
                core.st,
            )?;
        }
        self.mlp(core, il, n, core.cur)?;
        let post_mlp = self.blocks[il].post_mlp;
        check_rc(
            unsafe {
                strata_rms_norm(
                    core.cur as *const f32,
                    post_mlp.p as *const f32,
                    self.mlp as *mut f32,
                    core.n_embd as i32,
                    n as i32,
                    core.rms_eps,
                    core.st,
                    0,
                )
            },
            "strata_rms_norm(post_mlp)",
        )?;
        core.dbg("mlp", il as isize, self.mlp, core.n_embd);
        Ok(())
    }

    fn router_scores(&mut self, core: &mut EngineCore, il: usize, n: usize) -> Result<()> {
        let gate_inp = core.layers[il].gate_inp;
        core.lin(&gate_inp, self.rin, core.rl, n, 0, 0, false)
    }

    fn head_key(&self, core: &EngineCore, il: usize, n: usize) -> usize {
        if self.swa.get(il).copied().unwrap_or(0) != 0 {
            0
        } else {
            core.room_key(n)
        }
    }

    fn batch_heads(&self) -> bool {
        true
    }
}
