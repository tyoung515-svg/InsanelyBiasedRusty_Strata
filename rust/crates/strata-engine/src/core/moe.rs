//! MoE routing, CPU+GPU hybrid execution, MMQ batched experts, and linear projections (M2.1b).

use std::ffi::c_void;
use std::mem::size_of;
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{bail, Result};
use rayon::prelude::*;
use strata_cuda::runtime::{
    memcpy_h2d_async_raw, memcpy_h2d_sync_raw, memset_async_raw, set_device, stream_synchronize,
    CudaEvent, CudaStreamRaw,
};
use strata_cuda::stage_copy_streaming;

use crate::arch::ArchModel;
use crate::kernels::{
    check_bool, check_rc, strata_axpy, strata_bell_add, strata_bell_ring, strata_bf16_to_f32,
    strata_copy2, strata_count_picks, strata_cpu_experts_run, strata_geglu_rows, strata_gemm_f32,
    strata_gemv_bf16, strata_gemv_f32, strata_gemv_pair, strata_moe_sum, strata_native_mmvq,
    strata_native_mmvq_ids, strata_native_mmvq_ids_supported, strata_native_mmvq_pair,
    strata_native_q8_1_bytes, strata_native_quantize_q8_1, strata_poly_moe_fused_enabled,
    strata_poly_moe_fused_run, strata_poly_moe_fused_supported, strata_swiglu_clamp_q8_rows,
    strata_swiglu_clamp_rows, MmqCtx, StrataCpuExpert, StrataGpuCachedBatch, StrataMmvqIds,
    StrataNoexceptFn, StrataPolyMoeFusedArgs, K_BELL_JOBS,
};

use super::{
    Dev, EngineCore, InFlight, RunSpan, SlotPinBuf, K_CPU_ROWS, K_MAX_USED, K_SLOTS, K_STAGE_ROWS,
    K_TAIL_BYTES,
};

#[inline]
const fn pad_256(n: usize) -> usize {
    (n + 255) & !255
}

const K_TYPE_F32: u32 = 0;
const K_TYPE_BF16: u32 = 30;
const K_TILE: [i32; 2] = [32, 128];
const K_CLASSES: usize = 3;
const K_MAX_STAGED_CLASSES: usize = 5;
const K_MIN_WEIGHT_SUM: f32 = 6.103515625e-5;

/// Pure-slice/scalar per-layer MoE routing parameters whose `Send + Sync` follow from fields.
#[derive(Clone, Copy)]
pub enum RouteModel<'a> {
    Bailing {
        gating_func: i32,
        n_expert_groups: i32,
        n_group_used: i32,
        w_norm: bool,
        w_scale: f32,
        probs_b: &'a [f32],
    },
    DeepSeek {
        n_vocab: usize,
        w_norm: bool,
        w_scale: f32,
        probs_b: &'a [f32],
        by_token: &'a [i32],
    },
    Gemma {
        n_embd: usize,
        escale: &'a [f32],
    },
    Qwen35,
    Qwen4Exp,
}

impl<'a> RouteModel<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn eval_row(
        &self,
        n_expert: usize,
        n_used: usize,
        logits: &[f32],
        token: i32,
        ids: &mut [i32],
        w: &mut [f32],
        tmp: &mut [f32],
    ) {
        match *self {
            Self::Bailing {
                gating_func,
                n_expert_groups,
                n_group_used,
                w_norm,
                w_scale,
                probs_b,
            } => {
                let (probs, pick) = tmp.split_at_mut(n_expert);
                let probs = &mut probs[..n_expert];
                let pick = &mut pick[..n_expert];

                if gating_func == 2 {
                    for e in 0..n_expert {
                        probs[e] = 1.0 / (1.0 + (-logits[e]).exp());
                        pick[e] = probs[e] + probs_b.get(e).copied().unwrap_or(0.0);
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
                        pick[e] = probs[e] + probs_b.get(e).copied().unwrap_or(0.0);
                    }
                }

                if n_expert_groups > 1 && n_group_used < n_expert_groups {
                    let n_groups = n_expert_groups as usize;
                    let n_group_used = n_group_used as usize;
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
                let denom = if w_norm {
                    sum.max(K_MIN_WEIGHT_SUM)
                } else {
                    1.0
                };
                for k in 0..n_used {
                    w[k] /= denom;
                    if w_scale != 0.0 {
                        w[k] *= w_scale;
                    }
                }
            }
            Self::DeepSeek {
                n_vocab,
                w_norm,
                w_scale,
                probs_b,
                by_token,
            } => {
                let (probs, pick) = tmp.split_at_mut(n_expert);
                for e in 0..n_expert {
                    let x = logits[e];
                    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                    probs[e] = sp.sqrt();
                }
                let mut sum = 0.0f32;
                if !by_token.is_empty() && token >= 0 && (token as usize) < n_vocab {
                    let base = (token as usize) * n_used;
                    for k in 0..n_used {
                        let eid = by_token[base + k];
                        ids[k] = eid;
                        w[k] = probs[eid as usize];
                        sum += w[k];
                    }
                } else {
                    for e in 0..n_expert {
                        pick[e] = probs[e] + probs_b[e];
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
                let denom = if w_norm {
                    sum.max(K_MIN_WEIGHT_SUM)
                } else {
                    1.0
                };
                for k in 0..n_used {
                    w[k] /= denom;
                    if w_scale != 0.0 {
                        w[k] *= w_scale;
                    }
                }
            }
            Self::Gemma { n_embd, escale } => {
                let s = 1.0f32 / (n_embd as f32).sqrt();
                let mut mx = logits[0] * s;
                for &v in &logits[1..n_expert] {
                    mx = mx.max(v * s);
                }
                let mut all = 0.0f64;
                for e in 0..n_expert {
                    let p = (logits[e] * s - mx).exp();
                    tmp[e] = p;
                    all += p as f64;
                }
                let inv = (1.0f64 / all) as f32;
                let mut sum = 0.0f32;
                for k in 0..n_used {
                    let mut best = 0usize;
                    for e in 1..n_expert {
                        if tmp[e] > tmp[best] {
                            best = e;
                        }
                    }
                    ids[k] = best as i32;
                    w[k] = tmp[best] * inv;
                    sum += w[k];
                    tmp[best] = -1.0;
                }
                let denom = sum.max(K_MIN_WEIGHT_SUM);
                for k in 0..n_used {
                    let es = escale.get(ids[k] as usize).copied().unwrap_or(1.0);
                    w[k] = w[k] / denom * es;
                }
            }
            Self::Qwen35 => {
                let mut mx = logits[0];
                for &v in &logits[1..n_expert] {
                    if v > mx {
                        mx = v;
                    }
                }
                let mut all = 0.0f64;
                for e in 0..n_expert {
                    let p = (logits[e] - mx).exp();
                    tmp[e] = p;
                    all += p as f64;
                }
                let inv = (1.0f64 / all) as f32;
                let mut sum = 0.0f32;
                for k in 0..n_used {
                    let mut best = 0usize;
                    for e in 1..n_expert {
                        if tmp[e] > tmp[best] {
                            best = e;
                        }
                    }
                    ids[k] = best as i32;
                    w[k] = tmp[best] * inv;
                    sum += w[k];
                    tmp[best] = -1.0;
                }
                let denom = sum.max(K_MIN_WEIGHT_SUM);
                for k in 0..n_used {
                    w[k] /= denom;
                }
            }
            Self::Qwen4Exp => {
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
                let (probs, ord_f) = tmp.split_at_mut(n_expert);
                // SAFETY: `ord_f` has `n_expert` `f32` elements (4-byte aligned, 4 bytes each), reinterpreted as `i32` scratch.
                let ord: &mut [i32] = unsafe {
                    std::slice::from_raw_parts_mut(ord_f.as_mut_ptr().cast::<i32>(), n_expert)
                };
                for i in 0..n_expert {
                    ord[i] = i as i32;
                }
                let cmp = |&a: &i32, &b: &i32| -> std::cmp::Ordering {
                    let pa = probs[a as usize];
                    let pb = probs[b as usize];
                    if pa != pb {
                        if pa > pb {
                            std::cmp::Ordering::Less
                        } else {
                            std::cmp::Ordering::Greater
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
        }
    }
}

/// Read-only view of plain slices needed by parallel MoE routing (`Send + Sync` follow from fields).
#[derive(Clone, Copy)]
pub struct RouteView<'a> {
    pub n_expert: usize,
    pub n_used: usize,
    pub h_rl: &'a [f32],
    pub tok: Option<&'a [i32]>,
    pub model: RouteModel<'a>,
}

impl<'a> RouteView<'a> {
    #[inline]
    pub fn route_row(&self, t: usize, out_ids: &mut [i32], out_w: &mut [f32], tmp: &mut [f32]) {
        let logits = &self.h_rl[t * self.n_expert..(t + 1) * self.n_expert];
        let token = self.tok.map_or(-1, |ts| ts[t]);
        self.model
            .eval_row(self.n_expert, self.n_used, logits, token, out_ids, out_w, tmp);
    }
}

fn staged_tile_bounds() -> &'static [i32] {
    static BOUNDS: OnceLock<Vec<i32>> = OnceLock::new();
    BOUNDS.get_or_init(|| {
        let Ok(v) = std::env::var("STRATA_POLY_STAGED_TILES") else {
            return vec![16, 32, 64];
        };
        if v.is_empty() {
            return vec![16, 32, 64];
        }
        if v == "0" {
            return Vec::new();
        }
        let mut t: Vec<i32> = Vec::new();
        for part in v.split(',') {
            let Ok(x) = part.trim().parse::<i32>() else {
                break;
            };
            if x <= 0
                || t.last().map_or(false, |&prev| x <= prev)
                || t.len() >= K_MAX_STAGED_CLASSES - 1
            {
                break;
            }
            t.push(x);
        }
        t
    })
}

#[inline]
fn staged_tile_class(rows: i32, bounds: &[i32]) -> usize {
    let mut c = 0usize;
    while c < bounds.len() && rows > bounds[c] {
        c += 1;
    }
    c
}

#[inline]
fn tile_class(rows: i32) -> usize {
    let mut c = 0usize;
    while c < K_CLASSES - 1 && rows > K_TILE[c] {
        c += 1;
    }
    c
}

#[inline]
fn bit_width(x: u32) -> i32 {
    (32 - x.leading_zeros()) as i32
}

pub fn lin(
    core: &mut EngineCore,
    w: &Dev,
    x: u64,
    y: u64,
    n: usize,
    xq: u64,
    rows_per_x: usize,
    reuse_mqx: bool,
) -> Result<()> {
    if w.dtype == K_TYPE_F32 || w.dtype == K_TYPE_BF16 {
        let per = if rows_per_x != 0 {
            rows_per_x as i32
        } else {
            w.n_out
        };
        let count = (w.n_in as usize) * (w.n_out as usize);
        if n >= K_STAGE_ROWS && (w.dtype == K_TYPE_F32 || (core.wf != 0 && count <= core.bf16_max))
        {
            let wf = if w.dtype == K_TYPE_BF16 {
                check_rc(
                    unsafe { strata_bf16_to_f32(w.p as *const u16, core.wf as *mut f32, count, core.st) },
                    "strata_bf16_to_f32",
                )?;
                core.wf
            } else {
                w.p
            };
            return check_rc(
                unsafe {
                    strata_gemm_f32(
                        core.blas,
                        wf as *const f32,
                        x as *const f32,
                        y as *mut f32,
                        w.n_in,
                        w.n_out,
                        per,
                        n as i32,
                    )
                },
                "strata_gemm_f32",
            )
            .map_err(Into::into);
        }
        if w.dtype == K_TYPE_F32 {
            return check_rc(
                unsafe {
                    strata_gemv_f32(
                        w.p as *const f32,
                        x as *const f32,
                        y as *mut f32,
                        w.n_in,
                        w.n_out,
                        per,
                        n as i32,
                        core.st,
                    )
                },
                "strata_gemv_f32",
            )
            .map_err(Into::into);
        }
        return check_rc(
            unsafe {
                strata_gemv_bf16(
                    w.p as *const u16,
                    x as *const f32,
                    y as *mut f32,
                    w.n_in,
                    w.n_out,
                    per,
                    n as i32,
                    core.st,
                )
            },
            "strata_gemv_bf16",
        )
        .map_err(Into::into);
    }

    if core.mmq.is_some()
        && !core.recording
        && n >= K_STAGE_ROWS
        && MmqCtx::fits(w.dtype as i32, w.n_out as i64, w.n_in as i64)?
    {
        if !reuse_mqx {
            unsafe {
                MmqCtx::quantize(
                    x as *const f32,
                    std::ptr::null(),
                    core.mqx as *mut c_void,
                    w.dtype as i32,
                    w.n_in as i64,
                    w.n_in as i64,
                    n as i64,
                    core.st,
                )?;
            }
        }
        let mmq = core.mmq.as_mut().unwrap();
        unsafe {
            mmq.mul(
                w.p as *const c_void,
                w.dtype as i32,
                w.n_out as i64,
                w.n_in as i64,
                0,
                1,
                core.mqx as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                n as i64,
                n as i64,
                y as *mut f32,
                w.n_out as i64,
                core.st,
            )?;
        }
        return Ok(());
    }

    let mut use_xq = xq;
    if use_xq == 0 {
        check_rc(
            unsafe {
                strata_native_quantize_q8_1(
                    x as *const f32,
                    core.q8 as *mut c_void,
                    w.n_in * (n as i32),
                    1,
                    core.st,
                )
            },
            "strata_native_quantize_q8_1",
        )?;
        use_xq = core.q8;
    }

    let token_bytes = unsafe { strata_native_q8_1_bytes(w.n_in, 1) };
    for at in (0..n).step_by(8) {
        let ncols = 8.min(n - at) as i32;
        check_rc(
            unsafe {
                strata_native_mmvq(
                    w.dtype as i32,
                    w.p as *const c_void,
                    (use_xq + (at * token_bytes) as u64) as *const c_void,
                    (y + (at * (w.n_out as usize) * size_of::<f32>()) as u64) as *mut f32,
                    w.n_in,
                    w.n_out,
                    ncols,
                    core.st,
                )
            },
            "strata_native_mmvq",
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn lin_pair(
    core: &mut EngineCore,
    w1: &Dev,
    w2: &Dev,
    x: u64,
    y1: u64,
    y2: u64,
    n: usize,
    xq: u64,
) -> Result<()> {
    if w1.dtype == w2.dtype
        && (w1.dtype == K_TYPE_F32 || w1.dtype == K_TYPE_BF16)
        && w1.n_in == w2.n_in
        && n < K_STAGE_ROWS
    {
        return check_rc(
            unsafe {
                strata_gemv_pair(
                    if w1.dtype == K_TYPE_BF16 { 1 } else { 0 },
                    w1.p as *const c_void,
                    w2.p as *const c_void,
                    x as *const f32,
                    y1 as *mut f32,
                    y2 as *mut f32,
                    w1.n_in,
                    w1.n_out,
                    w2.n_out,
                    n as i32,
                    core.st,
                )
            },
            "strata_gemv_pair",
        )
        .map_err(Into::into);
    }
    let pair = xq != 0
        && (2..=8).contains(&n)
        && w1.dtype == w2.dtype
        && w1.n_in == w2.n_in
        && !(core.mmq.is_some() && n >= K_STAGE_ROWS);
    if pair {
        let did = check_bool(
            unsafe {
                strata_native_mmvq_pair(
                    w1.dtype as i32,
                    w1.p as *const c_void,
                    w2.p as *const c_void,
                    xq as *const c_void,
                    y1 as *mut f32,
                    y2 as *mut f32,
                    w1.n_in,
                    w1.n_out,
                    n as i32,
                    core.st,
                    w2.n_out,
                )
            },
            "strata_native_mmvq_pair",
        )?;
        if did {
            return Ok(());
        }
    }
    let reuse = w1.dtype == w2.dtype
        && w1.n_in == w2.n_in
        && lin_fits_mmq(core, w1, n)
        && lin_fits_mmq(core, w2, n);
    lin(core, w1, x, y1, n, xq, 0, false)?;
    lin(core, w2, x, y2, n, xq, 0, reuse)?;
    Ok(())
}

pub fn lin_fits_mmq(core: &EngineCore, w: &Dev, n: usize) -> bool {
    core.mmq.is_some()
        && !core.recording
        && n >= K_STAGE_ROWS
        && w.dtype != K_TYPE_F32
        && w.dtype != K_TYPE_BF16
        && MmqCtx::fits(w.dtype as i32, w.n_out as i64, w.n_in as i64).unwrap_or(false)
}

pub fn batched(core: &EngineCore, il: usize, n: usize) -> bool {
    core.mmq.is_some()
        && !core.recording
        && core.layers[il].mmq
        && n >= core.opt.stage_rows as usize
}

struct FirstFnCtx<F> {
    cb: F,
    err: Option<anyhow::Error>,
    panic_payload: Option<Box<dyn std::any::Any + Send>>,
}

unsafe extern "C" fn first_fn_trampoline<F>(ctx: *mut c_void) -> i32
where
    F: FnMut() -> Result<()> + Send,
{
    if ctx.is_null() {
        return -1;
    }
    // SAFETY: `ctx` points to a valid `FirstFnCtx<F>` owned on the caller's stack for the duration of `strata_cpu_experts_run`.
    let state = unsafe { &mut *ctx.cast::<FirstFnCtx<F>>() };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (state.cb)())) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            state.err = Some(e);
            -1
        }
        Err(payload) => {
            state.panic_payload = Some(payload);
            let _ = std::panic::catch_unwind(|| {
                eprintln!("strata-poly: panic caught at FFI boundary in first_fn_trampoline");
            });
            -1
        }
    }
}

pub fn moe<F>(
    core: &mut EngineCore,
    model: Option<&dyn ArchModel>,
    il: usize,
    n: usize,
    first: Option<F>,
) -> Result<bool>
where
    F: FnMut() -> Result<()> + Send,
{
    let Some(model) = model else {
        bail!("moe() called without ArchModel (use moe_with)");
    };
    moe_with_model(core, model, il, n, first)
}

pub(crate) fn moe_with_model<M: ArchModel + ?Sized, F>(
    core: &mut EngineCore,
    model: &M,
    il: usize,
    n: usize,
    mut first: Option<F>,
) -> Result<bool>
where
    F: FnMut() -> Result<()> + Send,
{
    let e_row = core.n_embd;
    let t0 = Instant::now();
    core.current_ev().synchronize()?;
    core.stats.route_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;

    let limit = core.clamp_exp[il];
    let xq_row = unsafe { strata_native_q8_1_bytes(core.n_embd as i32, 1) };
    let (gu_type, d_type, gu_bytes, d_bytes, gu_stride, exp_gate, exp_up, exp_down) = {
        let l = &core.layers[il];
        (
            l.gu_type,
            l.d_type,
            l.gu_bytes,
            l.d_bytes,
            l.gu_stride,
            l.exp_gate,
            l.exp_up,
            l.exp_down,
        )
    };
    let mut any_host = false;
    let trace_partial = core.phase43_trace && !core.layers[il].full_cached;

    for at in (0..n).step_by(K_CPU_ROWS) {
        let m = K_CPU_ROWS.min(n - at);
        let mut host: [std::mem::MaybeUninit<StrataCpuExpert>; K_CPU_ROWS * K_MAX_USED] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut cached_slots: [std::mem::MaybeUninit<*const u8>; K_CPU_ROWS * K_MAX_USED] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut cached_weights: [std::mem::MaybeUninit<f32>; K_CPU_ROWS * K_MAX_USED] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut cached_rows: [std::mem::MaybeUninit<i32>; K_CPU_ROWS * K_MAX_USED] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut host_e: [std::mem::MaybeUninit<i32>; K_CPU_ROWS * K_MAX_USED] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut host_k: [std::mem::MaybeUninit<i32>; K_CPU_ROWS * K_MAX_USED] =
            unsafe { std::mem::MaybeUninit::uninit().assume_init() };
        let mut n_host = 0usize;
        let mut n_cached = 0usize;

        for t in 0..m {
            let mut row_miss = 0usize;
            let mut ids = [0i32; K_MAX_USED];
            let mut w = [0.0f32; K_MAX_USED];
            let logits_slice = unsafe {
                std::slice::from_raw_parts(core.h_rl.add((at + t) * core.n_expert), core.n_expert)
            };
            let token = if core.tok.is_null() {
                -1
            } else {
                unsafe { *core.tok.add(at + t) }
            };
            let mut route_tmp = std::mem::take(&mut core.route_tmp);
            model.route(
                core,
                il,
                logits_slice,
                token,
                &mut ids[..core.n_used],
                &mut w[..core.n_used],
                &mut route_tmp,
            );
            core.route_tmp = route_tmp;
            for k in 0..core.n_used {
                let e = ids[k] as usize;
                let idx = il * core.n_expert + e;
                core.use_counts[idx] += 1;
                if core.n_swap > 0 {
                    core.recent[idx] += 1.0;
                }
                let s = core.layers[il].slot[e];
                if s != 0 {
                    cached_slots[n_cached].write(s as *const u8);
                    cached_weights[n_cached].write(w[k]);
                    cached_rows[n_cached].write((at + t) as i32);
                    n_cached += 1;
                    continue;
                }
                host_e[n_host].write(e as i32);
                host_k[n_host].write(k as i32);
                host[n_host].write(StrataCpuExpert {
                    gate: unsafe { exp_gate.add(e * gu_stride) },
                    up: unsafe { exp_up.add(e * gu_stride) },
                    down: unsafe { exp_down.add(e * d_bytes) },
                    weight: w[k],
                    row: t as i32,
                });
                if trace_partial {
                    row_miss += 1;
                }
                n_host += 1;
            }
            if trace_partial {
                core.p2_partial_tok_rows += 1;
                core.p2_partial_tok_miss_hist[row_miss.min(9)] += 1;
            }
            if super::route_trace::enabled() {
                super::route_trace::log_moe_token(
                    core,
                    model,
                    il,
                    at + t,
                    &ids[..core.n_used],
                    &w[..core.n_used],
                    token,
                );
            }
            if super::cache_trace::enabled() {
                super::cache_trace::log_host_moe(
                    core,
                    core.pos + (at + t) as i64,
                    il,
                    &ids[..core.n_used],
                );
            }
        }

        if core.opt.tail_skip > 0 {
            let mut kept = 0usize;
            for i in 0..n_host {
                let mut low = true;
                let ei = unsafe { host_e[i].assume_init() };
                for j in 0..n_host {
                    if unsafe { host_e[j].assume_init() } == ei
                        && unsafe { host_k[j].assume_init() } < core.opt.tail_skip
                    {
                        low = false;
                        break;
                    }
                }
                if low {
                    core.stats.tail_experts += 1;
                } else {
                    let item = unsafe { host[i].assume_init() };
                    host[kept].write(item);
                    kept += 1;
                }
            }
            n_host = kept;
        }

        core.stats.gpu_experts += n_cached as i64;
        core.stats.cpu_experts += n_host as i64;
        if trace_partial {
            core.p2_partial_calls += 1;
            if n_host == 0 {
                core.p2_partial_zero_miss += 1;
            }
            core.p2_partial_call_miss_hist[n_host.min(9)] += 1;
        }

        let want_first = at == 0 && first.is_some();
        let gpu_batch = StrataGpuCachedBatch {
            device: core.device,
            split: i32::from(core.split),
            gu_type: gu_type as i32,
            d_type: d_type as i32,
            n_embd: core.n_embd as i32,
            n_ff_exp: core.n_ff_exp as i32,
            per: if core.rows >= K_SLOTS {
                K_SLOTS as i32
            } else {
                1
            },
            n_cached: n_cached as i32,
            limit,
            gelu: i32::from(core.gelu),
            _pad: 0,
            _pad1: 0,
            gu_bytes,
            xq_row,
            slots: cached_slots.as_ptr().cast(),
            weights: cached_weights.as_ptr().cast(),
            rows: cached_rows.as_ptr().cast(),
            xq: core.xq as *const c_void,
            g: core.g as *mut f32,
            h: core.h as *mut f32,
            q8: core.q8 as *mut c_void,
            d: core.d as *mut f32,
            fo: core.fo as *mut f32,
            stream: core.st,
        };

        let workers_ptr = core
            .workers
            .as_ref()
            .map_or(std::ptr::null_mut(), |w| w.as_raw());
        let batch_ptr = if n_cached > 0 || want_first {
            &gpu_batch as *const StrataGpuCachedBatch
        } else {
            std::ptr::null()
        };

        let cpu_t0 = Instant::now();
        if n_host > 0 {
            any_host = true;
        }
        let mut first_ctx_storage = if want_first {
            first.take().map(|cb| FirstFnCtx {
                cb,
                err: None,
                panic_payload: None,
            })
        } else {
            None
        };
        let (first_fn, first_ctx_ptr): (StrataNoexceptFn, *mut c_void) =
            if let Some(ref mut ctx) = first_ctx_storage {
                (
                    Some(first_fn_trampoline::<F>),
                    (ctx as *mut FirstFnCtx<F>).cast(),
                )
            } else {
                (None, std::ptr::null_mut())
            };

        let rc = unsafe {
            strata_cpu_experts_run(
                workers_ptr,
                host.as_ptr().cast(),
                n_host as i32,
                m as i32,
                gu_type as i32,
                d_type as i32,
                core.n_embd as i32,
                core.n_ff_exp as i32,
                core.h_x.add(at * e_row),
                limit,
                i32::from(core.gelu),
                core.h_cpu.add(at * e_row),
                batch_ptr,
                first_fn,
                first_ctx_ptr,
            )
        };
        if let Some(mut ctx) = first_ctx_storage {
            if let Some(payload) = ctx.panic_payload.take() {
                std::panic::resume_unwind(payload);
            }
            if let Some(e) = ctx.err.take() {
                return Err(e);
            }
        }
        check_rc(rc, "strata_cpu_experts_run")?;
        if n_host > 0 {
            core.stats.cpu_ms += cpu_t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    Ok(any_host)
}

fn upload_slots_async_with<FReclaim, FCopy, FRec, FDrain>(
    core: &mut EngineCore,
    ne: usize,
    reclaim_fn: FReclaim,
    copy_fn: FCopy,
    rec_fn: FRec,
    drain_fn: FDrain,
) -> Result<()>
where
    FReclaim: FnMut(InFlight<SlotPinBuf>) -> Result<(SlotPinBuf, CudaEvent)>,
    FCopy: FnMut(u64, *const u8, usize, *mut c_void) -> Result<()>,
    FRec: FnMut(&CudaEvent, *mut c_void) -> Result<()>,
    FDrain: FnMut(*mut c_void) -> Result<()>,
{
    let n_all = core.layers.len();
    let mut dirty = Vec::new();
    for il in 0..n_all {
        let l = &core.layers[il];
        if !l.moe || (!l.full_cached && core.d_zslots == 0) || l.slot.is_empty() {
            continue;
        }
        if core
            .slots
            .layer_needs_upload(il, l.full_cached || core.d_zslots != 0, &l.slot, ne)
        {
            dirty.push(il);
        }
    }
    if dirty.is_empty() {
        return Ok(());
    }
    match core.slots.upload_dirty_async_with(
        &dirty,
        &core.layers,
        ne,
        core.st,
        reclaim_fn,
        copy_fn,
        rec_fn,
        drain_fn,
    ) {
        Ok(()) => Ok(()),
        Err((err, should_poison)) => {
            if should_poison {
                let msg = err.to_string();
                core.poison(msg.clone());
                return Err(anyhow::anyhow!("engine poisoned: {msg}"));
            }
            Err(err)
        }
    }
}

fn upload_slots_sync_with<FSync>(core: &mut EngineCore, ne: usize, sync_fn: FSync) -> Result<()>
where
    FSync: FnMut(u64, *const u8, usize) -> Result<()>,
{
    core.slots
        .upload_sync_with_opts(&core.layers, ne, core.d_zslots != 0, sync_fn)
}

pub fn bell_on(core: &EngineCore, n: usize) -> bool {
    let multi_ok = core.bell_multi && n >= 1 && n <= K_CPU_ROWS;
    (n == 1 || multi_ok)
        && n * core.n_used <= K_BELL_JOBS
        && !core.h_bell.is_null()
        && !core.all_cached()
        && !core.split
        && !core.opt.dump
}

pub fn bell_unwind(core: &mut EngineCore) {
    if core.h_bell.is_null() {
        core.bell_pending = false;
        return;
    }
    unsafe {
        std::ptr::write_volatile(&mut (*core.h_bell).abort, 1);
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    if !core.st.is_null() {
        let _ = unsafe { stream_synchronize(core.st) };
    }
    if core.d_bell_seq != 0 {
        if !core.st.is_null() {
            let _ = unsafe {
                memset_async_raw(core.d_bell_seq + 4, 0, 3 * size_of::<u32>(), core.st)
            };
            let _ = unsafe { stream_synchronize(core.st) };
        } else {
            let _ = core.zero_vram(core.d_bell_seq + 4, 3 * size_of::<u32>());
        }
    }
    unsafe {
        std::ptr::write_volatile(&mut (*core.h_bell).abort, 0);
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    let ring = unsafe { std::ptr::read_volatile(&(*core.h_bell).ring) };
    core.bell_seen = ring;
    unsafe {
        std::ptr::write_volatile(&mut (*core.h_bell).ack, ring);
    }
    core.bell_pending = false;
}

fn bell_job(core: &mut EngineCore, _seq: u32) -> Result<()> {
    let (il, n_raw, rows_raw) = unsafe {
        (
            std::ptr::read_volatile(&(*core.h_bell).layer),
            std::ptr::read_volatile(&(*core.h_bell).n),
            std::ptr::read_volatile(&(*core.h_bell).rows),
        )
    };
    let n = (n_raw as isize).clamp(0, K_BELL_JOBS as isize) as usize;
    let rows = (rows_raw as isize).clamp(1, core.rows as isize) as usize;
    if il < 0 || (il as usize) >= core.layers.len() {
        unsafe {
            std::ptr::write_bytes(core.h_cpu, 0, rows * core.n_embd);
        }
        return Ok(());
    }
    let il_u = il as usize;
    let mut host = [StrataCpuExpert {
        gate: std::ptr::null(),
        up: std::ptr::null(),
        down: std::ptr::null(),
        weight: 0.0,
        row: 0,
    }; K_BELL_JOBS];
    let mut n_host = 0usize;
    let mut bell_trace_entries: Vec<(usize, i32, f32)> = Vec::new();
    let trace_on = super::cache_trace::enabled();
    {
        let l = &core.layers[il_u];
        for j in 0..n {
            let id = unsafe { std::ptr::read_volatile(&(*core.h_bell).e[j]) };
            let row = unsafe { std::ptr::read_volatile(&(*core.h_bell).row[j]) };
            if id < 0 || (id as usize) >= core.n_expert || row < 0 || (row as usize) >= rows {
                continue;
            }
            let e = id as usize;
            let w = unsafe { std::ptr::read_volatile(&(*core.h_bell).w[j]) };
            if trace_on {
                bell_trace_entries.push((e, row, w));
            }
            host[n_host] = StrataCpuExpert {
                gate: unsafe { l.exp_gate.add(e * l.gu_stride) },
                up: unsafe { l.exp_up.add(e * l.gu_stride) },
                down: unsafe { l.exp_down.add(e * l.d_bytes) },
                weight: w,
                row,
            };
            n_host += 1;
        }
    }
    if trace_on {
        super::cache_trace::log_bell_job(core.pos, il_u, &bell_trace_entries);
    }
    if n_host > 0 {
        let t0 = Instant::now();
        let workers_ptr = core
            .workers
            .as_ref()
            .map_or(std::ptr::null_mut(), |w| w.as_raw());
        let l = &core.layers[il_u];
        let rc = unsafe {
            strata_cpu_experts_run(
                workers_ptr,
                host.as_ptr().cast(),
                n_host as i32,
                rows as i32,
                l.gu_type as i32,
                l.d_type as i32,
                core.n_embd as i32,
                core.n_ff_exp as i32,
                core.h_x,
                core.clamp_exp[il_u],
                i32::from(core.gelu),
                core.h_cpu,
                std::ptr::null(),
                None,
                std::ptr::null_mut(),
            )
        };
        check_rc(rc, "strata_cpu_experts_run(bell)")?;
        core.stats.cpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
        core.stats.cpu_experts += n_host as i64;
        core.stats.gpu_experts -= n_host as i64;
    } else {
        unsafe {
            std::ptr::write_bytes(core.h_cpu, 0, rows * core.n_embd);
        }
    }
    Ok(())
}

pub fn bell_serve(core: &mut EngineCore) -> Result<()> {
    // SAFETY: `core.ev_bell` is initialized when doorbell is enabled and `core.st` is a live stream.
    unsafe { core.ev_bell.record_raw(core.st)? };
    let mut moved = Instant::now();
    let mut spins: u32 = 0;
    loop {
        // SAFETY: `core.h_bell` points to live mapped pinned memory while `core` is alive.
        let r = unsafe { std::ptr::read_volatile(&(*core.h_bell).ring) };
        if r != core.bell_seen {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            core.bell_seen = r;
            if let Err(e) = bell_job(core, r) {
                bell_unwind(core);
                return Err(e);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            // SAFETY: `core.h_bell` points to live mapped pinned memory while `core` is alive.
            unsafe {
                std::ptr::write_volatile(&mut (*core.h_bell).ack, r);
            }
            moved = Instant::now();
            spins = spins.wrapping_add(1);
            continue;
        }
        match core.ev_bell.query() {
            Ok(true) => {
                core.bell_pending = false;
                return Ok(());
            }
            Ok(false) => {}
            Err(e) => {
                core.bell_pending = false;
                return Err(e.into());
            }
        }
        if spins.is_multiple_of(4096) && moved.elapsed().as_secs() > 60 {
            bell_unwind(core);
            bail!("the doorbell: no ring and no end from the card in 60 s");
        }
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
    }
}

pub fn sync_st(core: &mut EngineCore) -> Result<()> {
    if core.bell_pending {
        bell_serve(core)?;
    }
    if !core.st.is_null() {
        unsafe { stream_synchronize(core.st)? };
    }
    Ok(())
}

pub fn card_moe(core: &mut EngineCore, n: usize) -> Result<bool> {
    core.check_poisoned()?;
    if core.slots.d_slots() == 0 || n * core.n_used > core.card_rows() || core.opt.dump {
        return Ok(false);
    }
    debug_assert!(!core.recording);
    let bell = bell_on(core, n);
    let check_all = core.d_zslots != 0;
    let n_all = core.layers.len();
    let ne = core.n_expert;
    let total = n_all * ne;
    let mut any_full = false;
    let mut any_dirty = false;
    for il in 0..n_all {
        let l = &mut core.layers[il];
        if !l.moe || l.slot.is_empty() {
            l.full_cached = false;
            core.slots.invalidate_layer(il);
            continue;
        }
        let mut full = true;
        for e in 0..ne {
            if l.slot[e] == 0 {
                full = false;
                break;
            }
        }
        l.full_cached = full;
        if full {
            any_full = true;
        }
        if full || check_all {
            if core.slots.layer_needs_upload(il, full || check_all, &l.slot, ne) {
                any_dirty = true;
            }
        } else {
            core.slots.invalidate_layer(il);
        }
    }
    if !any_full && !bell {
        return Ok(false);
    }
    if any_dirty {
        let use_async_pin = core.slots.has_async_pins(total) && !core.st.is_null();
        if use_async_pin {
            upload_slots_async_with(
                core,
                ne,
                |inf| inf.reclaim_with_event(),
                |dst, src, bytes, st| unsafe {
                    memcpy_h2d_async_raw(dst, src, bytes, st).map_err(Into::into)
                },
                // SAFETY: `st` is a live CUDA stream and `ev` is an initialized `CudaEvent`.
                |ev, st| unsafe { ev.record_raw(st).map_err(Into::into) },
                |st| unsafe { stream_synchronize(st).map_err(Into::into) },
            )?;
        } else {
            upload_slots_sync_with(core, ne, |dst, src, bytes| unsafe {
                memcpy_h2d_sync_raw(dst, src, bytes).map_err(Into::into)
            })?;
        }
        if core.d_zslots != 0 {
            let mut z = Vec::with_capacity(total + 1);
            for &p in core.slots.h_slots() {
                z.push(if p != 0 { p } else { core.zero_slot });
            }
            z.push(core.zero_slot);
            // SAFETY: `core.d_zslots` was allocated for `total + 1` pointers and `z` has `total + 1` elements.
            unsafe {
                memcpy_h2d_sync_raw(
                    core.d_zslots,
                    z.as_ptr().cast(),
                    z.len() * size_of::<u64>(),
                )?;
            }
        }
    }
    Ok(true)
}

pub fn moe_card_ring(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    il: usize,
    n: usize,
) -> Result<bool> {
    if !core.bell || n < 1 || core.layers[il].card == 0 {
        return Ok(false);
    }
    let (full_cached, gu_type, d_type) = {
        let l = &core.layers[il];
        (l.full_cached, l.gu_type, l.d_type)
    };
    let table = core
        .slots
        .verify_layer_committed(il, full_cached || core.bell, &core.layers[il].slot)?
        as *const *const c_void;
    let gu_ok = check_bool(
        // SAFETY: pure FFI dtype support query.
        unsafe { strata_native_mmvq_ids_supported(gu_type as i32) },
        "strata_native_mmvq_ids_supported",
    )?;
    let d_ok = check_bool(
        // SAFETY: pure FFI dtype support query.
        unsafe { strata_native_mmvq_ids_supported(d_type as i32) },
        "strata_native_mmvq_ids_supported",
    )?;
    if !gu_ok || !d_ok || !model.route_card(core, il, n, core.d_ids, core.d_wts)? {
        core.layers[il].card = 0;
        return Ok(false);
    }
    core.layers[il].card = 1;
    let rr = (n * core.n_used) as i32;
    if core.d_use != 0 {
        let use_ptr = (core.d_use + (il * core.n_expert * size_of::<i32>()) as u64) as *mut i32;
        check_rc(
            // SAFETY: `core.d_ids` and `use_ptr` are valid device allocations on `core.st`.
            unsafe {
                strata_count_picks(
                    core.d_ids as *const i32,
                    rr,
                    core.n_expert as i32,
                    use_ptr,
                    core.st,
                )
            },
            "strata_count_picks",
        )?;
    }
    let skip_from = if core.opt.tail_skip > 0 {
        core.opt.tail_skip
    } else {
        core.n_used as i32
    };
    check_rc(
        unsafe {
            strata_bell_ring(
                table,
                core.d_ids as *const i32,
                core.d_wts as *const f32,
                core.n_expert as i32,
                core.n_used as i32,
                skip_from,
                il as i32,
                core.xn as *const f32,
                core.h_x,
                core.n_embd as i32,
                core.h_bell,
                core.d_bell_seq as *mut u32,
                core.st,
                n as i32,
            )
        },
        "strata_bell_ring",
    )?;
    if !core.recording {
        core.bell_pending = true;
    }
    Ok(true)
}

pub fn moe_card_with(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    il: usize,
    n: usize,
) -> Result<bool> {
    moe_card_with_rung(core, model, il, n, false)
}

pub fn moe_card_with_rung(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    il: usize,
    n: usize,
    pre_rung: bool,
) -> Result<bool> {
    let rings = core.bell && n >= 1;
    let (full_cached, card, gu_type, d_type, gu_bytes) = {
        let l = &core.layers[il];
        (l.full_cached, l.card, l.gu_type, l.d_type, l.gu_bytes)
    };
    if !pre_rung {
        if (!full_cached && !rings) || card == 0 {
            return Ok(false);
        }
        let _ = core
            .slots
            .verify_layer_committed(il, full_cached || rings, &core.layers[il].slot)?;
        let gu_ok = check_bool(
            // SAFETY: pure FFI dtype support query.
            unsafe { strata_native_mmvq_ids_supported(gu_type as i32) },
            "strata_native_mmvq_ids_supported",
        )?;
        let d_ok = check_bool(
            // SAFETY: pure FFI dtype support query.
            unsafe { strata_native_mmvq_ids_supported(d_type as i32) },
            "strata_native_mmvq_ids_supported",
        )?;
        if !gu_ok || !d_ok || !model.route_card(core, il, n, core.d_ids, core.d_wts)? {
            core.layers[il].card = 0;
            return Ok(false);
        }
        core.layers[il].card = 1;
    }
    let rr = (n * core.n_used) as i32;
    let mut table = core
        .slots
        .verify_layer_committed(il, full_cached || rings, &core.layers[il].slot)?
        as *const *const c_void;
    if rings {
        if !pre_rung {
            if core.d_use != 0 {
                let use_ptr =
                    (core.d_use + (il * core.n_expert * size_of::<i32>()) as u64) as *mut i32;
                check_rc(
                    unsafe {
                        strata_count_picks(
                            core.d_ids as *const i32,
                            rr,
                            core.n_expert as i32,
                            use_ptr,
                            core.st,
                        )
                    },
                    "strata_count_picks",
                )?;
            }
            let skip_from = if core.opt.tail_skip > 0 {
                core.opt.tail_skip
            } else {
                core.n_used as i32
            };
            check_rc(
                unsafe {
                    strata_bell_ring(
                        table,
                        core.d_ids as *const i32,
                        core.d_wts as *const f32,
                        core.n_expert as i32,
                        core.n_used as i32,
                        skip_from,
                        il as i32,
                        core.xn as *const f32,
                        core.h_x,
                        core.n_embd as i32,
                        core.h_bell,
                        core.d_bell_seq as *mut u32,
                        core.st,
                        n as i32,
                    )
                },
                "strata_bell_ring",
            )?;
            if !core.recording {
                core.bell_pending = true;
            }
        }
        table = (core.d_zslots + (il * core.n_expert * size_of::<u64>()) as u64)
            as *const *const c_void;
    } else if super::cache_trace::enabled() && core.d_use != 0 && il < core.n_layer {
        let use_ptr = (core.d_use + (il * core.n_expert * size_of::<i32>()) as u64) as *mut i32;
        check_rc(
            unsafe {
                strata_count_picks(
                    core.d_ids as *const i32,
                    rr,
                    core.n_expert as i32,
                    use_ptr,
                    core.st,
                )
            },
            "strata_count_picks(trace)",
        )?;
    }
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
        let fa = StrataPolyMoeFusedArgs {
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
        if !check_bool(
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
        )? {
            bail!("strata_native_mmvq_ids(gate_up) returned false");
        }
        let fused_swiglu_q8 = core.swiglu_q8 && !core.gelu && (core.n_ff_exp % 32 == 0);
        if core.gelu {
            check_rc(
                unsafe {
                    strata_geglu_rows(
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
                        (core.n_ff_exp as i32) * rr,
                        1,
                        core.st,
                    )
                },
                "strata_native_quantize_q8_1",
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
        if !check_bool(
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
        )? {
            bail!("strata_native_mmvq_ids(down) returned false");
        }
    }
    if !model.moe_sum_later(core, il, n) {
        check_rc(
            unsafe {
                strata_moe_sum(
                    core.d as *const f32,
                    core.d_wts as *const f32,
                    core.fo as *mut f32,
                    core.n_embd as i32,
                    core.n_used as i32,
                    n as i32,
                    core.st,
                )
            },
            "strata_moe_sum",
        )?;
    }
    if rings {
        check_rc(
            unsafe {
                strata_bell_add(
                    core.h_bell,
                    core.d_bell_seq as *const u32,
                    core.h_cpu,
                    core.fo as *mut f32,
                    (n * core.n_embd) as i32,
                    core.st,
                )
            },
            "strata_bell_add",
        )?;
    }
    Ok(true)
}

fn plan_ahead(core: &mut EngineCore, il: usize) {
    let mut ahead = Vec::new();
    let l = &core.layers[il];
    for e in 0..core.n_expert {
        if l.slot[e] == 0 {
            ahead.push(e as i32);
        }
    }
    if !core.prior_counts.is_empty() {
        let off = il * core.n_expert;
        let used = &core.prior_counts[off..off + core.n_expert];
        ahead.sort_by(|&a, &b| used[b as usize].cmp(&used[a as usize]));
    }
    let cap = core.stage_bytes / (2 * l.gu_bytes + l.d_bytes).max(1);
    ahead.truncate(cap);
    core.layers[il].ahead = ahead;
}

#[allow(clippy::too_many_arguments)]
unsafe fn stage_experts(
    stage_ptr: u64,
    chunk_bytes: usize,
    stage_turn: &mut usize,
    h_stage: [*mut u8; 2],
    ev_stage: [&CudaEvent; 2],
    stream_stage: bool,
    pool: Option<&rayon::ThreadPool>,
    exp_gate: *const u8,
    exp_up: *const u8,
    exp_down: *const u8,
    gu_stride: usize,
    gu_bytes: usize,
    d_bytes: usize,
    experts: &[i32],
    stream: CudaStreamRaw,
) -> Result<()> {
    let m = experts.len();
    let gu2 = 2 * gu_bytes;
    let down_at = pad_256(m * gu2);
    let per = (chunk_bytes / (gu2 + d_bytes)).max(1);
    let mut j0 = 0usize;
    while j0 < m {
        let c = per.min(m - j0);
        *stage_turn ^= 1;
        let h = h_stage[*stage_turn];
        let left = ev_stage[*stage_turn];
        left.synchronize()?;

        #[derive(Clone, Copy)]
        struct Job {
            dst: usize,
            src: usize,
            bytes: usize,
        }
        let mut jobs = Vec::with_capacity(3 * c);
        for j in 0..c {
            let e = experts[j0 + j] as usize;
            jobs.push(Job {
                dst: (h as usize) + j * gu2,
                src: (exp_gate as usize) + e * gu_stride,
                bytes: gu_bytes,
            });
            jobs.push(Job {
                dst: (h as usize) + j * gu2 + gu_bytes,
                src: (exp_up as usize) + e * gu_stride,
                bytes: gu_bytes,
            });
            jobs.push(Job {
                dst: (h as usize) + c * gu2 + j * d_bytes,
                src: (exp_down as usize) + e * d_bytes,
                bytes: d_bytes,
            });
        }
        let run_jobs = || {
            jobs.par_iter().for_each(|jb| {
                if stream_stage {
                    stage_copy_streaming(jb.dst as *mut u8, jb.src as *const u8, jb.bytes);
                } else {
                    std::ptr::copy_nonoverlapping(jb.src as *const u8, jb.dst as *mut u8, jb.bytes);
                }
            });
        };
        if let Some(p) = pool {
            p.install(run_jobs);
        } else {
            run_jobs();
        }
        memcpy_h2d_async_raw(stage_ptr + (j0 * gu2) as u64, h, c * gu2, stream)?;
        memcpy_h2d_async_raw(
            stage_ptr + (down_at + j0 * d_bytes) as u64,
            h.add(c * gu2),
            c * d_bytes,
            stream,
        )?;
        left.record_raw(stream)?;
        j0 += c;
    }
    memset_async_raw(
        stage_ptr + (down_at + m * d_bytes) as u64,
        0,
        K_TAIL_BYTES,
        stream,
    )?;
    Ok(())
}

pub fn moe_rows(
    core: &mut EngineCore,
    model: Option<&mut dyn ArchModel>,
    il: usize,
    n: usize,
) -> Result<()> {
    if core.recording {
        bail!("Mmq (moe_rows) must never execute during CUDA graph capture");
    }
    let Some(model) = model else {
        bail!("moe_rows() called without ArchModel (use moe_rows_with)");
    };
    let rr = n * core.n_used;
    let cap = core.rows * core.n_used;
    let ahead = core.opt.stage_ahead > 0 && (n >= core.opt.stage_ahead as usize || core.shared_ahead);
    let spare = !ahead && core.opt.cpu_share != 0.0 && !core.all_cached();

    let h_tok = core.h_tab;
    let h_place = unsafe { h_tok.add(cap) };
    let h_bounds = unsafe { h_place.add(cap) };
    let h_rel = unsafe { h_bounds.add(core.n_expert + 1) };
    let h_w = unsafe { h_rel.add(2 * core.n_expert + 2).cast::<f32>() };
    let h_cb = unsafe { h_w.add(cap).cast::<i32>() };
    let sb_row = 2 * core.n_expert + 2;
    let h_sb_tab = unsafe { h_cb.add(K_CLASSES * (core.n_expert + 1)) };

    model.router_scores(core, il, n)?;
    let on_card = model.route_card(core, il, n, core.d_ids, core.d_wts)?;
    if on_card {
        check_rc(
            unsafe {
                strata_copy2(
                    core.d_ids as *const c_void,
                    core.h_ids.cast(),
                    rr as i32,
                    core.d_wts as *const c_void,
                    h_w.cast(),
                    rr as i32,
                    core.st,
                )
            },
            "strata_copy2(on_card)",
        )?;
        if spare {
            check_rc(
                unsafe {
                    strata_copy2(
                        core.xn as *const c_void,
                        core.h_x.cast(),
                        (n * core.n_embd) as i32,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        core.st,
                    )
                },
                "strata_copy2(spare)",
            )?;
        }
    } else if spare {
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
            "strata_copy2(rl+x)",
        )?;
    } else {
        unsafe {
            strata_cuda::runtime::memcpy_d2h_async_raw(
                core.h_rl.cast(),
                core.rl,
                n * core.n_expert * size_of::<f32>(),
                core.st,
            )?;
        }
    }
    // SAFETY: `core.st` is a live CUDA stream and `core.current_ev()` is initialized in `load()`.
    unsafe { core.current_ev().record_raw(core.st)? };

    model.moe_shared(core, il, n)?;

    if ahead {
        plan_ahead(core, il);
    }
    let n_ahead = if ahead { core.layers[il].ahead.len() } else { 0 };
    let mine = ahead
        && core.staged_il == il as isize
        && (core.staged == core.layers[il].ahead
            || if core.freeze_experts {
                true
            } else {
                2.0 * core.route_ms < core.ahead_ms
            });
    let early = n_ahead > 0 && !mine;
    let stream_stage = core.stream_stage_on();

    if early {
        let t = Instant::now();
        // SAFETY: `core.up` is a live CUDA stream and `core.ev_free` is initialized in `alloc()`.
        unsafe {
            core.ev_free.wait_on_raw(core.up)?;
        }
        unsafe {
            let l = &core.layers[il];
            stage_experts(
                core.stage,
                core.chunk_bytes,
                &mut core.stage_turn,
                core.h_stage,
                [&core.ev_stage[0], &core.ev_stage[1]],
                stream_stage,
                core.route_pool.as_ref(),
                l.exp_gate,
                l.exp_up,
                l.exp_down,
                l.gu_stride,
                l.gu_bytes,
                l.d_bytes,
                &l.ahead,
                core.up,
            )?;
            core.staged_il = -1;
            core.ev_ahead.record_raw(core.up)?;
        }
        if !core.freeze_experts {
            core.ahead_ms = t.elapsed().as_secs_f64() * 1000.0;
            core.route_ms = if core.current_ev().query()? {
                0.0
            } else {
                core.ahead_ms
            };
        }
    }

    let t0 = Instant::now();
    core.current_ev().synchronize()?;
    if ahead && !early && !core.freeze_experts {
        core.route_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }
    core.stats.route_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;

    let cb_row = core.n_expert + 1;
    let d_tok = core.tab_dev;
    let d_place = d_tok + (cap * size_of::<i32>()) as u64;
    let d_bounds = d_place + (cap * size_of::<i32>()) as u64;
    let d_rel = d_bounds + ((core.n_expert + 1) * size_of::<i32>()) as u64;
    let d_w = d_rel + ((2 * core.n_expert + 2) * size_of::<i32>()) as u64;
    let d_cb = d_w + (cap * size_of::<f32>()) as u64;
    let d_sb_tab = d_cb + (K_CLASSES * cb_row * size_of::<i32>()) as u64;

    if on_card {
        let h_ids_slice = unsafe { std::slice::from_raw_parts(core.h_ids, rr) };
        core.ids[..rr].copy_from_slice(h_ids_slice);
    } else {
        let n_expert = core.n_expert;
        let n_used = core.n_used;
        // SAFETY: `core.h_rl` is pinned host memory of at least `n * n_expert` floats and `ev` was synchronized above.
        let h_rl_slice = unsafe { std::slice::from_raw_parts(core.h_rl, n * n_expert) };
        // SAFETY: When non-null, `core.tok` points to `n` valid `i32` token IDs for this batch.
        let tok_slice = if core.tok.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(core.tok, n) })
        };
        if let Some(rm) = model.route_model(core, il) {
            let n_threads = core
                .route_pool
                .as_ref()
                .map_or(1, |p| p.current_num_threads().max(1));
            let parts = n_threads.min((n + K_STAGE_ROWS - 1) / K_STAGE_ROWS).max(1);
            let view = RouteView {
                n_expert,
                n_used,
                h_rl: h_rl_slice,
                tok: tok_slice,
                model: rm,
            };
            // SAFETY: `h_w` points into pinned `core.h_tab` with capacity for at least `rr` floats, disjoint from `core.ids`/`core.route_tmp`.
            let h_w_slice = unsafe { std::slice::from_raw_parts_mut(h_w, rr) };
            let mut ids_rest = &mut core.ids[..rr];
            let mut w_rest = h_w_slice;
            let mut tmp_rest = &mut core.route_tmp[..parts * 2 * n_expert];
            let mut work_slices = Vec::with_capacity(parts);
            for p in 0..parts {
                let start = n * p / parts;
                let end = n * (p + 1) / parts;
                let count = end - start;
                let (ids_p, ir) = ids_rest.split_at_mut(count * n_used);
                let (w_p, wr) = w_rest.split_at_mut(count * n_used);
                let (tmp_p, tr) = tmp_rest.split_at_mut(2 * n_expert);
                ids_rest = ir;
                w_rest = wr;
                tmp_rest = tr;
                work_slices.push((start, ids_p, w_p, tmp_p));
            }
            let run_route = || {
                work_slices
                    .into_par_iter()
                    .for_each(|(start, out_ids, out_w, tmp)| {
                        let count = out_ids.len() / n_used;
                        for dt in 0..count {
                            view.route_row(
                                start + dt,
                                &mut out_ids[dt * n_used..(dt + 1) * n_used],
                                &mut out_w[dt * n_used..(dt + 1) * n_used],
                                tmp,
                            );
                        }
                    });
            };
            if let Some(ref pool) = core.route_pool {
                pool.install(run_route);
            } else {
                run_route();
            }
        } else {
            // SAFETY: `h_w` points into pinned `core.h_tab` with capacity for at least `rr` floats.
            let h_w_slice = unsafe { std::slice::from_raw_parts_mut(h_w, rr) };
            let mut ids = std::mem::take(&mut core.ids);
            let mut route_tmp = std::mem::take(&mut core.route_tmp);
            for t in 0..n {
                let logits = &h_rl_slice[t * n_expert..(t + 1) * n_expert];
                let token = tok_slice.map_or(-1, |ts| ts[t]);
                model.route(
                    core,
                    il,
                    logits,
                    token,
                    &mut ids[t * n_used..(t + 1) * n_used],
                    &mut h_w_slice[t * n_used..(t + 1) * n_used],
                    &mut route_tmp[..2 * n_expert],
                );
            }
            core.ids = ids;
            core.route_tmp = route_tmp;
        }
    }

    if super::route_trace::enabled() {
        super::route_trace::log_moe_prefill(core, il, n, &core.ids[..rr], h_w);
    }

    core.count.clear();
    core.count.resize(core.n_expert, 0);
    let answer = n < K_STAGE_ROWS;
    for i in 0..rr {
        let e = core.ids[i] as usize;
        core.count[e] += 1;
        let idx = il * core.n_expert + e;
        core.use_counts[idx] += 1;
        if answer && core.n_swap > 0 && !core.freeze_experts {
            core.recent[idx] += 1.0;
        }
    }

    let mut n_tail = 0i32;
    core.left_out.clear();
    core.left_out.resize(core.n_expert, 0);
    if answer && core.opt.tail_skip > 0 {
        for i in 0..rr {
            if (i % core.n_used) < core.opt.tail_skip as usize {
                core.left_out[core.ids[i] as usize] = 2;
            }
        }
        for e in 0..core.n_expert {
            let out = core.count[e] > 0 && core.layers[il].slot[e] == 0 && core.left_out[e] != 2;
            core.left_out[e] = u8::from(out);
            if out {
                core.stats.tail_experts += core.count[e] as i64;
                n_tail += core.count[e];
                core.count[e] = 0;
            }
        }
    }

    let mut n_spare = 0usize;
    let mut n_cpu = 0usize;
    let size_idx = (bit_width(n as u32) - 6).clamp(0, 4) as usize;
    core.on_cpu.clear();
    core.on_cpu.resize(core.n_expert, 0);
    if spare {
        core.spare.clear();
        for e in 0..core.n_expert {
            if core.count[e] > 0 && core.layers[il].slot[e] == 0 {
                core.spare.push(e as i32);
            }
        }
        core.spare
            .sort_by(|&a, &b| core.count[a as usize].cmp(&core.count[b as usize]));
        n_spare = core.spare.len();
        let s = if core.opt.cpu_share > 0.0 {
            core.opt.cpu_share.min(1.0) as f64
        } else {
            core.share[size_idx]
        };
        n_cpu = (s * n_spare as f64).round() as usize;
        for j in 0..n_cpu {
            core.on_cpu[core.spare[j] as usize] = 1;
        }
    }

    core.chan.clear();
    for e in 0..core.n_expert {
        if core.layers[il].slot[e] != 0 {
            core.chan.push(e as i32);
        }
    }
    core.chan
        .sort_unstable_by_key(|&e| core.layers[il].slot[e as usize]);
    let n_chan = core.chan.len();

    core.group.clear();
    for c in 0..K_CLASSES {
        for &e in &core.chan {
            let cnt = core.count[e as usize];
            if cnt > 0 && tile_class(cnt) == c {
                core.group.push(e);
            }
        }
    }
    let n_cached = core.group.len();
    for j in 0..n_ahead {
        core.group.push(core.layers[il].ahead[j]);
    }
    core.sent.clear();
    core.sent.resize(core.n_expert, 0);
    for j in 0..n_ahead {
        core.sent[core.layers[il].ahead[j] as usize] = 1;
    }
    for e in 0..core.n_expert {
        if core.count[e] > 0
            && core.layers[il].slot[e] == 0
            && core.sent[e] == 0
            && core.on_cpu[e] == 0
        {
            core.group.push(e as i32);
        }
    }
    let n_group = core.group.len();
    let gu2 = 2 * core.layers[il].gu_bytes;
    let d_bytes = core.layers[il].d_bytes;
    let per_round = (core.stage_bytes / (gu2 + d_bytes).max(1)).max(1);
    core.round.clear();
    core.round.push(n_cached as i32);
    if n_ahead > 0 {
        core.round.push((n_cached + n_ahead) as i32);
    }
    while (*core.round.last().unwrap() as usize) < n_group {
        let next_g = (*core.round.last().unwrap() as usize + per_round).min(n_group) as i32;
        core.round.push(next_g);
    }
    let n_round = core.round.len() - 1;
    let st_bounds = staged_tile_bounds();
    let n_st = st_bounds.len() + 1;
    core.round_row.resize(n_round + 1, 0);

    let mut at = 0i32;
    for g in 0..n_cached {
        unsafe { *h_bounds.add(g) = at };
        let ge = core.group[g] as usize;
        core.first[ge] = at;
        at += core.count[ge];
    }
    unsafe { *h_bounds.add(n_cached) = at };

    for r in 0..n_round {
        let g0 = core.round[r] as usize;
        let g1 = core.round[r + 1] as usize;
        let m = g1 - g0;
        let r0 = at;
        core.round_row[r] = r0;
        if n_st == 1 {
            for g in g0..g1 {
                unsafe { *h_bounds.add(g) = at };
                let ge = core.group[g] as usize;
                core.first[ge] = at;
                at += core.count[ge];
            }
            unsafe { *h_bounds.add(g1) = at };
            for g in g0..=g1 {
                unsafe { *h_rel.add(g - n_cached + r) = *h_bounds.add(g) - r0 };
            }
        } else {
            let roff = g0 - n_cached + r;
            for tc in 0..n_st {
                let bg = unsafe { h_sb_tab.add(tc * sb_row + roff) };
                let br = unsafe { h_sb_tab.add((n_st + tc) * sb_row + roff) };
                for j in 0..m {
                    let g = g0 + j;
                    let ge = core.group[g] as usize;
                    let cnt = core.count[ge];
                    unsafe {
                        *bg.add(j) = at;
                        *br.add(j) = at - r0;
                    }
                    if cnt > 0 && staged_tile_class(cnt, st_bounds) == tc {
                        core.first[ge] = at;
                        at += cnt;
                    }
                }
                unsafe {
                    *bg.add(m) = at;
                    *br.add(m) = at - r0;
                }
            }
        }
    }
    core.round_row[n_round] = at;
    unsafe { *h_bounds.add(n_group) = at };
    let rg = at;

    core.host_experts.clear();
    let l_exp_gate = core.layers[il].exp_gate;
    let l_exp_up = core.layers[il].exp_up;
    let l_exp_down = core.layers[il].exp_down;
    let l_gu_stride = core.layers[il].gu_stride;
    for i in 0..rr {
        let e = core.ids[i] as usize;
        if core.left_out[e] != 0 {
            unsafe { *h_w.add(i) = 0.0 };
            continue;
        }
        if core.on_cpu[e] != 0 {
            core.host_experts.push(StrataCpuExpert {
                gate: unsafe { l_exp_gate.add(e * l_gu_stride) },
                up: unsafe { l_exp_up.add(e * l_gu_stride) },
                down: unsafe { l_exp_down.add(e * d_bytes) },
                weight: unsafe { *h_w.add(i) },
                row: (i / core.n_used) as i32,
            });
            unsafe { *h_w.add(i) = 0.0 };
            continue;
        }
        let row = core.first[e];
        core.first[e] += 1;
        unsafe {
            *h_tok.add(row as usize) = (i / core.n_used) as i32;
            *h_place.add(row as usize) = i as i32;
        }
    }

    let mut cat = 0i32;
    for c in 0..K_CLASSES {
        let b = unsafe { h_cb.add(c * cb_row) };
        for j in 0..n_chan {
            unsafe { *b.add(j) = cat };
            let rows = core.count[core.chan[j] as usize];
            if rows > 0 && tile_class(rows) == c {
                cat += rows;
            }
        }
        unsafe { *b.add(n_chan) = cat };
    }

    let tab_ints = 3 * cap
        + 3 * core.n_expert
        + 3
        + K_CLASSES * cb_row
        + if n_st > 1 { 2 * n_st * sb_row } else { 0 };
    unsafe {
        memcpy_h2d_async_raw(
            core.tab_dev,
            core.h_tab.cast(),
            tab_ints * size_of::<i32>(),
            core.st,
        )?;
    }

    let rc = unsafe { *h_bounds.add(n_cached) };
    if answer {
        core.stats.gpu_experts += rc as i64;
        core.stats.staged_experts += (rg - rc) as i64;
    } else {
        core.stats.batch_cached += rc as i64;
        core.stats.batch_staged += (rg - rc) as i64;
    }
    if super::cache_trace::enabled() {
        let ne = core.n_expert;
        let ulh = super::cache_trace::hash_i64(&core.use_counts[il * ne..(il + 1) * ne]);
        super::cache_trace::log_line(&format!(
            "PREFILL_MOE pos={} il={il} n={n} cached_rows={rc} staged_rows={} n_cpu={n_cpu} use_layer_hash={ulh:016x}",
            core.pos,
            rg - rc
        ));
    }

    let limit = core.clamp_exp[il];
    let gt = core.layers[il].gu_type as i32;
    let dt = core.layers[il].d_type as i32;
    let ff = core.n_ff_exp as i64;
    let ff2 = 2 * ff;
    let slot_bytes = core.layers[il].slot_bytes;
    let l_tab = core.layers[il].tab;
    let holds: isize;

    // Precompute cached expert runs & tab flags before running card work (potentially on a scoped thread).
    core.runs.clear();
    {
        let l = &core.layers[il];
        let mut j = 0usize;
        while j < n_chan {
            let mut m = 1usize;
            let mut most = [0i32; K_CLASSES];
            while j + m < n_chan
                && l.slot[core.chan[j + m] as usize]
                    == l.slot[core.chan[j + m - 1] as usize] + slot_bytes as u64
            {
                m += 1;
            }
            for i in j..(j + m) {
                let rows = core.count[core.chan[i] as usize];
                if rows > 0 {
                    let c = tile_class(rows);
                    most[c] = most[c].max(rows);
                }
            }
            for c in 0..K_CLASSES {
                if most[c] > 0 {
                    core.runs.push(RunSpan {
                        c: c as i32,
                        j: j as i32,
                        m: m as i32,
                        most: most[c],
                    });
                }
            }
            j += m;
        }
    }
    let mut n_run = [0usize; K_CLASSES];
    let mut c0 = [0usize; K_CLASSES + 1];
    for r in &core.runs {
        n_run[r.c as usize] += 1;
    }
    {
        let mut g = 0usize;
        for c in 0..K_CLASSES {
            c0[c] = g;
            while g < n_cached && tile_class(core.count[core.group[g] as usize]) == c {
                g += 1;
            }
        }
        c0[K_CLASSES] = n_cached;
    }
    let mut by_tab = [false; K_CLASSES];
    for c in 0..K_CLASSES {
        by_tab[c] = l_tab
            && c0[c + 1] > c0[c]
            && (c0[c + 1] - c0[c] + MmqCtx::K_TAB - 1) / MmqCtx::K_TAB < n_run[c];
    }

    // Determine kept round when `mine`.
    let mut kept: isize = -1;
    if mine {
        for r in 0..n_round {
            let g0 = core.round[r] as usize;
            let g1 = core.round[r + 1] as usize;
            if &core.group[g0..g1] == core.staged.as_slice() {
                kept = r as isize;
                break;
            }
        }
    }

    #[derive(Clone, Copy)]
    struct CardPtrs<'a> {
        st: strata_cuda::CudaStreamRaw,
        up: strata_cuda::CudaStreamRaw,
        ev_ahead: &'a CudaEvent,
        ev_free: &'a CudaEvent,
        h_stage: [*mut u8; 2],
        ev_stage: [&'a CudaEvent; 2],
        mmq_ptr: *mut MmqCtx,
        stage_turn_ptr: *mut usize,
        l_exp_gate: *const u8,
        l_exp_up: *const u8,
        l_exp_down: *const u8,
    }
    unsafe impl Send for CardPtrs<'_> {}
    unsafe impl Sync for CardPtrs<'_> {}

    impl<'a> CardPtrs<'a> {
        #[inline]
        fn unpack(
            self,
        ) -> (
            strata_cuda::CudaStreamRaw,
            strata_cuda::CudaStreamRaw,
            &'a CudaEvent,
            &'a CudaEvent,
            [*mut u8; 2],
            [&'a CudaEvent; 2],
            *mut MmqCtx,
            *mut usize,
            *const u8,
            *const u8,
            *const u8,
        ) {
            (
                self.st,
                self.up,
                self.ev_ahead,
                self.ev_free,
                self.h_stage,
                self.ev_stage,
                self.mmq_ptr,
                self.stage_turn_ptr,
                self.l_exp_gate,
                self.l_exp_up,
                self.l_exp_down,
            )
        }
    }

    let c_ptrs = CardPtrs {
        st: core.st,
        up: core.up,
        ev_ahead: &core.ev_ahead,
        ev_free: &core.ev_free,
        h_stage: core.h_stage,
        ev_stage: [&core.ev_stage[0], &core.ev_stage[1]],
        mmq_ptr: core
            .mmq
            .as_mut()
            .map(|m| m as *mut MmqCtx)
            .unwrap_or(std::ptr::null_mut()),
        stage_turn_ptr: &mut core.stage_turn as *mut usize,
        l_exp_gate,
        l_exp_up,
        l_exp_down,
    };
    let dx = core.dx;
    let xn = core.xn;
    let mq = core.mq;
    let gu = core.gu;
    let hx = core.hx;
    let mq2 = core.mq2;
    let stage = core.stage;
    let chunk_bytes = core.chunk_bytes;
    let stage_overlap = core.opt.stage_overlap;
    let gelu = core.gelu;
    let n_embd_u = core.n_embd;
    let n_embd = core.n_embd as i64;
    let n_ff_exp = core.n_ff_exp as i32;
    let iota = core.iota;
    let device = core.device;
    let split = core.split;

    // Extract immutable/independent slices needed by card closure so `host_experts`/`h_x`/`h_cpu` stay free for main thread.
    let runs_slice = &core.runs;
    let chan_slice = &core.chan;
    let group_slice = &core.group;
    let count_slice = &core.count;
    let round_slice = &core.round;
    let round_row_slice = &core.round_row;
    let l_slot_slice = &core.layers[il].slot;
    let stage_pool_ref = core.stage_pool.as_ref();
    let worker_pool_ref = core.route_pool.as_ref();

    let run_card = move || -> Result<(isize, Option<Instant>)> {
        let (
            st,
            up,
            ev_ahead,
            ev_free,
            h_stage,
            ev_stage,
            mmq_ptr,
            stage_turn_ptr,
            l_exp_gate,
            l_exp_up,
            l_exp_down,
        ) = c_ptrs.unpack();
        if n_cpu > 0 && split {
            set_device(device)?;
        }
        let mmq = unsafe { &mut *mmq_ptr };
        let stage_turn = unsafe { &mut *stage_turn_ptr };
        if n_cpu > 0 || n_tail > 0 {
            unsafe {
                memset_async_raw(dx, 0, rr * n_embd_u * size_of::<f32>(), st)?;
            }
        }
        if rg > 0 {
            unsafe {
                MmqCtx::quantize(
                    xn as *const f32,
                    d_tok as *const i32,
                    mq as *mut c_void,
                    gt,
                    n_embd,
                    n_embd,
                    rg as i64,
                    st,
                )?;
            }
        }

        let launch_cached = |mmq: &mut MmqCtx, down: bool| -> Result<()> {
            for r in runs_slice {
                if by_tab[r.c as usize] {
                    continue;
                }
                let b = (d_cb
                    + (((r.c as usize) * cb_row + (r.j as usize)) * size_of::<i32>()) as u64)
                    as *const i32;
                let base_slot = l_slot_slice[chan_slice[r.j as usize] as usize];
                if down {
                    unsafe {
                        mmq.mul(
                            (base_slot + gu2 as u64) as *const c_void,
                            dt,
                            n_embd,
                            ff,
                            slot_bytes,
                            r.m,
                            mq2 as *const c_void,
                            b,
                            d_place as *const i32,
                            rc as i64,
                            r.most as i64,
                            dx as *mut f32,
                            n_embd,
                            st,
                        )?;
                    }
                } else {
                    unsafe {
                        mmq.mul(
                            base_slot as *const c_void,
                            gt,
                            ff2,
                            n_embd,
                            slot_bytes,
                            r.m,
                            mq as *const c_void,
                            b,
                            iota as *const i32,
                            rg as i64,
                            r.most as i64,
                            gu as *mut f32,
                            ff2,
                            st,
                        )?;
                    }
                }
            }
            for c in 0..K_CLASSES {
                if !by_tab[c] {
                    continue;
                }
                let mut g0 = c0[c];
                while g0 < c0[c + 1] {
                    let m = MmqCtx::K_TAB.min(c0[c + 1] - g0);
                    let mut tab = [std::ptr::null::<c_void>(); MmqCtx::K_TAB];
                    let mut most = 0i32;
                    for k in 0..m {
                        let slot = l_slot_slice[group_slice[g0 + k] as usize];
                        tab[k] = (slot + if down { gu2 as u64 } else { 0 }) as *const c_void;
                        most = most.max(count_slice[group_slice[g0 + k] as usize]);
                    }
                    let bounds_p = (d_bounds + (g0 * size_of::<i32>()) as u64) as *const i32;
                    let launched = unsafe {
                        if down {
                            mmq.mul_tab(
                                tab.as_ptr(),
                                dt,
                                n_embd,
                                ff,
                                m as i32,
                                mq2 as *const c_void,
                                bounds_p,
                                d_place as *const i32,
                                rc as i64,
                                most as i64,
                                dx as *mut f32,
                                n_embd,
                                st,
                            )?
                        } else {
                            mmq.mul_tab(
                                tab.as_ptr(),
                                gt,
                                ff2,
                                n_embd,
                                m as i32,
                                mq as *const c_void,
                                bounds_p,
                                iota as *const i32,
                                rg as i64,
                                most as i64,
                                gu as *mut f32,
                                ff2,
                                st,
                            )?
                        }
                    };
                    if !launched {
                        bail!("mmq: no pointer-table launch for the cached experts");
                    }
                    g0 += m;
                }
            }
            Ok(())
        };

        launch_cached(mmq, false)?;
        if rc > 0 {
            if gelu {
                check_rc(
                    unsafe { strata_geglu_rows(gu as *const f32, hx as *mut f32, n_ff_exp, rc, st) },
                    "strata_geglu_rows",
                )?;
            } else {
                check_rc(
                    unsafe {
                        strata_swiglu_clamp_rows(
                            gu as *const f32,
                            hx as *mut f32,
                            n_ff_exp,
                            rc,
                            limit,
                            st,
                        )
                    },
                    "strata_swiglu_clamp_rows",
                )?;
            }
            unsafe {
                MmqCtx::quantize(
                    hx as *const f32,
                    std::ptr::null(),
                    mq2 as *mut c_void,
                    dt,
                    ff,
                    ff,
                    rc as i64,
                    st,
                )?;
            }
        }
        launch_cached(mmq, true)?;

        let from = if mine && kept < 0 { 1 } else { 0 };
        let mut holds_out: isize = if early { 0 } else { kept };
        for turn in 0..n_round {
            let r = if kept < 0 {
                (turn + from) % n_round
            } else if turn == 0 {
                kept as usize
            } else {
                turn - usize::from(turn <= kept as usize)
            };
            let g0 = round_slice[r] as usize;
            let m = (round_slice[r + 1] as usize) - g0;
            let down_at = pad_256(m * gu2);
            let r0 = round_row_slice[r];
            let rows = round_row_slice[r + 1] - r0;
            if r as isize == kept {
                // Already in buffer.
            } else if r == 0 && early {
                // SAFETY: `st` is a live CUDA stream and `ev_ahead` was recorded on `up`.
                unsafe { ev_ahead.wait_on_raw(st)? };
            } else if rows > 0 {
                let pool = if n_cpu > 0 || answer {
                    stage_pool_ref
                } else {
                    worker_pool_ref
                };
                if n_round == 1 && stage_overlap {
                    // SAFETY: `up` and `st` are live CUDA streams and `ev_free`/`ev_ahead` are initialized.
                    unsafe {
                        ev_free.wait_on_raw(up)?;
                        stage_experts(
                            stage,
                            chunk_bytes,
                            stage_turn,
                            h_stage,
                            ev_stage,
                            stream_stage,
                            pool,
                            l_exp_gate,
                            l_exp_up,
                            l_exp_down,
                            l_gu_stride,
                            gu2 / 2,
                            d_bytes,
                            &group_slice[g0..g0 + m],
                            up,
                        )?;
                        ev_ahead.record_raw(up)?;
                        ev_ahead.wait_on_raw(st)?;
                    }
                } else {
                    unsafe {
                        stage_experts(
                            stage,
                            chunk_bytes,
                            stage_turn,
                            h_stage,
                            ev_stage,
                            stream_stage,
                            pool,
                            l_exp_gate,
                            l_exp_up,
                            l_exp_down,
                            l_gu_stride,
                            gu2 / 2,
                            d_bytes,
                            &group_slice[g0..g0 + m],
                            st,
                        )?;
                    }
                }
                holds_out = r as isize;
            }
            if rows == 0 {
                continue;
            }
            if n_st == 1 {
                let mut most = 0i32;
                for g in g0..g0 + m {
                    most = most.max(count_slice[group_slice[g] as usize]);
                }
                unsafe {
                    mmq.mul(
                        stage as *const c_void,
                        gt,
                        ff2,
                        n_embd,
                        gu2,
                        m as i32,
                        mq as *const c_void,
                        (d_bounds + (g0 * size_of::<i32>()) as u64) as *const i32,
                        iota as *const i32,
                        rg as i64,
                        most as i64,
                        gu as *mut f32,
                        ff2,
                        st,
                    )?;
                }
            } else {
                let roff = g0 - n_cached + r;
                for tc in 0..n_st {
                    let mut top = 0i32;
                    for g in g0..g0 + m {
                        let cnt = count_slice[group_slice[g] as usize];
                        if cnt > 0 && staged_tile_class(cnt, st_bounds) == tc {
                            top = top.max(cnt);
                        }
                    }
                    if top > 0 {
                        let b_ptr = (d_sb_tab
                            + ((tc * sb_row + roff) * size_of::<i32>()) as u64)
                            as *const i32;
                        unsafe {
                            mmq.mul(
                                stage as *const c_void,
                                gt,
                                ff2,
                                n_embd,
                                gu2,
                                m as i32,
                                mq as *const c_void,
                                b_ptr,
                                iota as *const i32,
                                rg as i64,
                                top as i64,
                                gu as *mut f32,
                                ff2,
                                st,
                            )?;
                        }
                    }
                }
            }

            let gu_r0 = (gu + (r0 as usize * (ff2 as usize) * size_of::<f32>()) as u64) as *const f32;
            let hx_r0 = (hx + (r0 as usize * (ff as usize) * size_of::<f32>()) as u64) as *mut f32;
            if gelu {
                check_rc(
                    unsafe { strata_geglu_rows(gu_r0, hx_r0, n_ff_exp, rows, st) },
                    "strata_geglu_rows",
                )?;
            } else {
                check_rc(
                    unsafe { strata_swiglu_clamp_rows(gu_r0, hx_r0, n_ff_exp, rows, limit, st) },
                    "strata_swiglu_clamp_rows",
                )?;
            }
            unsafe {
                MmqCtx::quantize(
                    hx_r0,
                    std::ptr::null(),
                    mq2 as *mut c_void,
                    dt,
                    ff,
                    ff,
                    rows as i64,
                    st,
                )?;
            }
            let d_place_r0 = (d_place + (r0 as usize * size_of::<i32>()) as u64) as *const i32;
            if n_st == 1 {
                let mut most = 0i32;
                for g in g0..g0 + m {
                    most = most.max(count_slice[group_slice[g] as usize]);
                }
                unsafe {
                    mmq.mul(
                        (stage + down_at as u64) as *const c_void,
                        dt,
                        n_embd,
                        ff,
                        d_bytes,
                        m as i32,
                        mq2 as *const c_void,
                        (d_rel + ((g0 - n_cached + r) * size_of::<i32>()) as u64) as *const i32,
                        d_place_r0,
                        rows as i64,
                        most as i64,
                        dx as *mut f32,
                        n_embd,
                        st,
                    )?;
                }
            } else {
                let roff = g0 - n_cached + r;
                for tc in 0..n_st {
                    let mut top = 0i32;
                    for g in g0..g0 + m {
                        let cnt = count_slice[group_slice[g] as usize];
                        if cnt > 0 && staged_tile_class(cnt, st_bounds) == tc {
                            top = top.max(cnt);
                        }
                    }
                    if top > 0 {
                        let b_ptr = (d_sb_tab
                            + (((n_st + tc) * sb_row + roff) * size_of::<i32>()) as u64)
                            as *const i32;
                        unsafe {
                            mmq.mul(
                                (stage + down_at as u64) as *const c_void,
                                dt,
                                n_embd,
                                ff,
                                d_bytes,
                                m as i32,
                                mq2 as *const c_void,
                                b_ptr,
                                d_place_r0,
                                rows as i64,
                                top as i64,
                                dx as *mut f32,
                                n_embd,
                                st,
                            )?;
                        }
                    }
                }
            }
        }
        // SAFETY: `st` is a live CUDA stream and `ev_free` is initialized.
        unsafe { ev_free.record_raw(st)? };
        if n_cpu > 0 {
            unsafe { stream_synchronize(st)? };
            Ok((holds_out, Some(Instant::now())))
        } else {
            Ok((holds_out, None))
        }
    };

    if n_cpu == 0 {
        (holds, _) = run_card()?;
    } else {
        let start = Instant::now();
        let workers_ptr = core
            .workers
            .as_ref()
            .map_or(std::ptr::null_mut(), |w| w.as_raw());
        let host_ptr = core.host_experts.as_ptr();
        let host_len = core.host_experts.len() as i32;
        let h_x = core.h_x;
        let h_cpu = core.h_cpu;
        let n_embd_i = core.n_embd as i32;
        let (card_res, cpu_ms) = std::thread::scope(|scope| {
            let h = scope.spawn(run_card);
            let cpu_rc = unsafe {
                strata_cpu_experts_run(
                    workers_ptr,
                    host_ptr,
                    host_len,
                    n as i32,
                    gt,
                    dt,
                    n_embd_i,
                    n_ff_exp,
                    h_x,
                    limit,
                    i32::from(gelu),
                    h_cpu,
                    std::ptr::null(),
                    None,
                    std::ptr::null_mut(),
                )
            };
            let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;
            let card_res = match h.join() {
                Ok(r) => r,
                Err(_) => Err(anyhow::anyhow!("panic in moe_rows card thread")),
            };
            let res = card_res.and_then(|v| {
                check_rc(cpu_rc, "strata_cpu_experts_run")?;
                Ok(v)
            });
            (res, cpu_ms)
        });
        let (h_out, done_opt) = card_res?;
        holds = h_out;
        let gpu_ms = done_opt
            .map(|d| d.duration_since(start).as_secs_f64() * 1000.0)
            .unwrap_or(cpu_ms);
        core.stats.cpu_ms += cpu_ms;
        core.stats.cpu_experts += host_len as i64;
        if core.opt.cpu_share < 0.0 && n_cpu < n_spare && !core.freeze_experts {
            let s = (n_cpu as f64) / (n_spare as f64);
            let c = cpu_ms / s;
            let g = gpu_ms / (1.0 - s);
            if c + g > 0.0 {
                core.share[size_idx] = (0.5 * core.share[size_idx] + 0.5 * g / (c + g)).clamp(0.05, 0.95);
            }
        }
    }

    check_rc(
        unsafe {
            strata_moe_sum(
                dx as *const f32,
                d_w as *const f32,
                core.fo as *mut f32,
                core.n_embd as i32,
                core.n_used as i32,
                n as i32,
                core.st,
            )
        },
        "strata_moe_sum",
    )?;
    if n_cpu > 0 {
        moe_add(core, n)?;
    }
    if ahead && holds >= 0 {
        let r = holds as usize;
        let g0 = core.round[r] as usize;
        let g1 = core.round[r + 1] as usize;
        core.staged = core.group[g0..g1].to_vec();
        core.staged_il = il as isize;
    }
    Ok(())
}

pub fn moe_add(core: &mut EngineCore, n: usize) -> Result<()> {
    check_rc(
        unsafe {
            strata_axpy(
                core.h_cpu,
                1.0,
                core.fo as *mut f32,
                (n * core.n_embd) as i32,
                1,
                core.st,
            )
        },
        "strata_axpy(moe_add)",
    )
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;

    #[test]
    fn first_fn_trampoline_handles_ok_err_and_panic() {
        fn run_trampoline<F: FnMut() -> Result<()> + Send>(cb: F) -> (i32, Option<anyhow::Error>, bool) {
            let mut ctx = FirstFnCtx {
                cb,
                err: None,
                panic_payload: None,
            };
            let fn_ptr = first_fn_trampoline::<F>;
            // SAFETY: `ctx` is stack-allocated and matches `F` for `fn_ptr`.
            let rc = unsafe { fn_ptr((&mut ctx as *mut FirstFnCtx<F>).cast::<c_void>()) };
            (rc, ctx.err, ctx.panic_payload.is_some())
        }

        let mut ok_called = false;
        let (rc_ok, err_ok, pan_ok) = run_trampoline(|| -> Result<()> {
            ok_called = true;
            Ok(())
        });
        assert_eq!(rc_ok, 0);
        assert!(err_ok.is_none());
        assert!(!pan_ok);
        assert!(ok_called);

        let (rc_err, err_err, pan_err) = run_trampoline(|| -> Result<()> { anyhow::bail!("boom") });
        assert_eq!(rc_err, -1);
        assert!(err_err.is_some());
        assert!(!pan_err);

        let (rc_panic, err_panic, pan_panic) =
            run_trampoline(|| -> Result<()> { panic!("unexpected panic") });
        assert_eq!(rc_panic, -1);
        assert!(err_panic.is_none());
        assert!(pan_panic);

        // SAFETY: passing null context must return `-1` without dereferencing.
        assert_eq!(
            unsafe { first_fn_trampoline::<fn() -> Result<()>>(std::ptr::null_mut::<c_void>()) },
            -1
        );
    }

    fn make_slot_test_core(tag: &str) -> EngineCore {
        use crate::core::{EngineOptions, Layer};
        use strata_ple::Shards;

        let p = crate::core::test_unique_temp_path(&format!("strata_moe_slots_{tag}"), "gguf");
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
            crate::kernels::verify_kernels_runtime().unwrap(),
        );
        core.n_expert = 2;
        core.layers = vec![
            Layer {
                moe: true,
                full_cached: true,
                slot: vec![0x1100, 0x1200],
                ..Layer::default()
            },
            Layer {
                moe: true,
                full_cached: true,
                slot: vec![0x2100, 0x2200],
                ..Layer::default()
            },
        ];
        core.slots
            .init_synthetic(2, 2, 0x1000, vec![0u64; 4], vec![0u64; 4]);
        core
    }

    #[test]
    fn slot_upload_async_second_row_failure_drains_and_retries() {
        let mut core = make_slot_test_core("row2");
        let mut copies = 0usize;
        let mut drained = false;
        let err = upload_slots_async_with(
            &mut core,
            2,
            |inf| inf.reclaim_with_event(),
            |_, _, _, _| {
                copies += 1;
                if copies == 2 {
                    anyhow::bail!("simulated 2nd row copy failure")
                } else {
                    Ok(())
                }
            },
            |_, _| Ok(()),
            |_| {
                drained = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("2nd row copy failure"));
        assert!(drained, "submitting stream must be drained on partial failure");
        assert!(core.slots.h_slots().is_empty(), "shadow must be invalidated on failure");
        assert_eq!(core.slots.uploaded_gen(0), 0);
        assert_eq!(core.slots.uploaded_gen(1), 0);
        assert!(!core.slots.is_slot_in_flight(0));
        assert_eq!(core.slots.cur_buf(), 0);
        assert!(core.poisoned.is_none());

        // Retry after failure must upload both rows, publish shadow, and bump per-layer uploaded_gen.
        let mut retry_copies = 0usize;
        upload_slots_async_with(
            &mut core,
            2,
            |inf| inf.reclaim_with_event(),
            |_, _, _, _| {
                retry_copies += 1;
                Ok(())
            },
            |_, _| Ok(()),
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(retry_copies, 2);
        assert_eq!(core.slots.h_slots(), &[0x1100, 0x1200, 0x2100, 0x2200]);
        assert!(core.slots.uploaded_gen(0) > 0);
        assert!(core.slots.uploaded_gen(1) > 0);
        assert!(core.slots.is_slot_in_flight(0));
        assert_eq!(core.slots.cur_buf(), 1);
        assert!(core.slots.verify_layer_committed(0, true, &core.layers[0].slot).is_ok());
    }

    #[test]
    fn slot_upload_async_event_record_failure_drains_and_retries() {
        let mut core = make_slot_test_core("evrec");
        let mut drained = false;
        let err = upload_slots_async_with(
            &mut core,
            2,
            |inf| inf.reclaim_with_event(),
            |_, _, _, _| Ok(()),
            |_, _| anyhow::bail!("simulated event_record failure"),
            |_| {
                drained = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("event_record failure"));
        assert!(drained);
        assert!(core.slots.h_slots().is_empty());
        assert_eq!(core.slots.uploaded_gen(0), 0);
        assert!(!core.slots.is_slot_in_flight(0));
        assert!(core.poisoned.is_none());

        upload_slots_async_with(
            &mut core,
            2,
            |inf| inf.reclaim_with_event(),
            |_, _, _, _| Ok(()),
            |_, _| Ok(()),
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(core.slots.h_slots(), &[0x1100, 0x1200, 0x2100, 0x2200]);
        assert!(core.slots.uploaded_gen(0) > 0);
        assert!(core.slots.is_slot_in_flight(0));
        assert_eq!(core.slots.cur_buf(), 1);
    }

    #[test]
    fn slot_upload_async_drain_failure_poisons_engine() {
        let mut core = make_slot_test_core("drainfail");
        let err = upload_slots_async_with(
            &mut core,
            2,
            |inf| inf.reclaim_with_event(),
            |_, _, _, _| anyhow::bail!("copy boom"),
            |_, _| Ok(()),
            |_| anyhow::bail!("drain boom"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("engine poisoned"));
        assert!(core.poisoned.is_some());
        assert!(core.check_poisoned().is_err());
        assert!(card_moe(&mut core, 1).unwrap_err().to_string().contains("engine poisoned"));
    }

    #[test]
    fn slot_upload_sync_failure_invalidates_shadow_and_retries() {
        let mut core = make_slot_test_core("sync");
        let err = upload_slots_sync_with(&mut core, 2, |_, _, _| {
            anyhow::bail!("simulated sync h2d failure")
        })
        .unwrap_err();
        assert!(err.to_string().contains("sync h2d failure"));
        assert!(core.slots.h_slots().is_empty());
        assert_eq!(core.slots.uploaded_gen(0), 0);

        upload_slots_sync_with(&mut core, 2, |_, _, bytes| {
            assert_eq!(bytes, 4 * size_of::<u64>());
            Ok(())
        })
        .unwrap();
        assert_eq!(core.slots.h_slots(), &[0x1100, 0x1200, 0x2100, 0x2200]);
        assert!(core.slots.uploaded_gen(0) > 0);
        assert!(core.slots.uploaded_gen(1) > 0);
    }

    #[test]
    fn inflight_reclaim_returns_owned_buffer_and_uploaded_gen_guards_replay() {
        let buf = SlotPinBuf::Host(vec![0xAA, 0xBB]);
        let inf = InFlight::new(buf, CudaEvent::empty());
        // Calling reclaim on empty CudaEvent fails cleanly without panicking;
        // check InFlight::new + SlotTable uploaded_gen graph invalidation.
        assert!(inf.reclaim().is_err());

        let mut core = make_slot_test_core("gen_replay");
        upload_slots_sync_with(&mut core, 2, |_, _, _| Ok(())).unwrap();
        let gen0 = core.slots.uploaded_gen(0);
        assert!(gen0 > 0);
        assert!(core.slots.deps_valid(&[(0, gen0)], &core.layers));

        // Mutating layer 0's slot invalidates deps_valid even before re-upload.
        core.layers[0].slot[0] = 0x9999;
        assert!(!core.slots.deps_valid(&[(0, gen0)], &core.layers));

        // Re-uploading bumps layer 0's uploaded_gen, rejecting stale `gen0` graph deps.
        upload_slots_sync_with(&mut core, 2, |_, _, _| Ok(())).unwrap();
        let gen1 = core.slots.uploaded_gen(0);
        assert!(gen1 > gen0);
        assert!(!core.slots.deps_valid(&[(0, gen0)], &core.layers));
        assert!(core.slots.deps_valid(&[(0, gen1)], &core.layers));
    }

    #[test]
    fn route_view_is_send_and_sync_and_routes_rows() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RouteView<'_>>();
        assert_send_sync::<RouteModel<'_>>();

        let logits = [0.2f32, 1.5, -0.4, 0.8, 0.1, 2.0, -1.0, 0.3];
        let view = RouteView {
            n_expert: 4,
            n_used: 2,
            h_rl: &logits,
            tok: None,
            model: RouteModel::Qwen4Exp,
        };
        let mut ids = [0i32; 4];
        let mut w = [0.0f32; 4];
        let mut tmp = [0.0f32; 8];
        for t in 0..2 {
            view.route_row(t, &mut ids[t * 2..(t + 1) * 2], &mut w[t * 2..(t + 1) * 2], &mut tmp);
        }
        assert_eq!(&ids[0..2], &[1, 3]);
        assert_eq!(&ids[2..4], &[1, 3]);
        assert!((w[0] + w[1] - 1.0).abs() < 1e-6);
        assert!((w[2] + w[3] - 1.0).abs() < 1e-6);
    }
}
