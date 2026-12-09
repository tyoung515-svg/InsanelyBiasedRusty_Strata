use std::ffi::c_void;

use anyhow::{bail, Result};
use strata_cuda::runtime::{memcpy_h2d_async_raw, stream_synchronize, CudaEvent, OnCard};
use strata_host::PolyEngine;

use super::{EngineCore, K_STAGE_ROWS, Want};
use crate::arch::ArchModel;
use crate::kernels::{
    check_rc, strata_axpy, strata_copy2, strata_likeliest, strata_native_quantize_q8_1,
    strata_rms_norm,
};

#[inline]
fn fp_ptr(d: &super::Dev) -> *const f32 {
    d.p as *const f32
}

fn load_drafter_part(
    core: &mut EngineCore,
    n_layer: usize,
    name: &str,
    a: i64,
    b: i64,
    want: Want,
) -> Result<super::Dev> {
    let tr = core.tensor(Some(n_layer), name, None);
    core.upload(tr, &format!("blk.{n_layer}.{name}"), a, b, want, None)
}

/// Default `ArchModel::load_drafter` implementation (`Engine::load_drafter` in `src/poly/engine.cpp`).
pub fn default_load_drafter<M: ArchModel + ?Sized>(
    model: &mut M,
    core: &mut EngineCore,
) -> Result<()> {
    model.check_draft_block(core)?;
    let n_layer = core.n_layer;
    let n_embd = core.n_embd as i64;

    core.d_proj = load_drafter_part(core, n_layer, "nextn.eh_proj.weight", 2 * n_embd, n_embd, Want::AnyMat)?;
    core.d_enorm = load_drafter_part(core, n_layer, "nextn.enorm.weight", n_embd, 1, Want::F32)?;
    core.d_hnorm = load_drafter_part(core, n_layer, "nextn.hnorm.weight", n_embd, 1, Want::F32)?;
    core.d_head = if core
        .tensor(Some(n_layer), "nextn.shared_head_norm.weight", None)
        .is_some()
    {
        load_drafter_part(core, n_layer, "nextn.shared_head_norm.weight", n_embd, 1, Want::F32)?
    } else {
        core.out_norm
    };
    Ok(())
}

/// Prepare normalized, projected, and quantized draft-block inputs for `n` tokens
/// starting at `row`, combining token embeddings (or image patches) with hidden states `h`.
///
/// Mirrors `Engine::draft_input` in `src/poly/engine.cpp`.
pub fn draft_input(
    core: &mut EngineCore,
    tokens: &[i32],
    row: i64,
    h: u64,
    n: usize,
) -> Result<u64> {
    let e = core.n_embd;
    if core.ev_hr.is_empty() {
        core.ev_hr = CudaEvent::new_disable_timing()?;
    } else {
        core.ev_hr.synchronize()?;
    }

    let emb_t0 = core.draft_trace_active.then(std::time::Instant::now);
    for (t, &tok) in tokens.iter().take(n).enumerate() {
        // SAFETY: `core.h_r` has capacity for `n * e` floats (`t < n`).
        let dst = unsafe { core.h_r.add(t * e) };
        // SAFETY: `dst` points to `e` writable floats in `core.h_r`.
        unsafe {
            core.input(tok, row + t as i64, dst)?;
        }
    }
    if let Some(t) = emb_t0 {
        core.draft_embed_ms_cur += t.elapsed().as_secs_f32() * 1000.0;
    }

    core.trace_draft_h2d_start()?;
    if n < K_STAGE_ROWS {
        check_rc(
            // SAFETY: `core.h_r` holds `n * e` floats, `core.cur` has matching device scratch capacity, and `core.st` is live.
            unsafe {
                strata_copy2(
                    core.h_r.cast::<c_void>(),
                    core.cur as *mut c_void,
                    (n * e) as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    core.st.cast(),
                )
            },
            "strata_copy2(draft_input)",
        )?;
    } else {
        // SAFETY: `core.cur` and `core.h_r` each hold at least `n * e` floats for async H2D on `core.st`.
        unsafe {
            memcpy_h2d_async_raw(
                core.cur,
                core.h_r.cast::<u8>(),
                n * e * std::mem::size_of::<f32>(),
                core.st,
            )?;
        }
    }
    // SAFETY: `core.st` is a live CUDA stream and `core.ev_hr` was initialized above.
    unsafe { core.ev_hr.record_raw(core.st)? };
    core.trace_draft_h2d_end()?;
    core.trace_draft_kern_start()?;

    check_rc(
        // SAFETY: `core.cur`, `d_enorm`, and `core.r` hold valid device buffers for `n` rows of size `e`.
        unsafe {
            strata_rms_norm(
                core.cur as *const f32,
                fp_ptr(&core.d_enorm),
                core.r as *mut f32,
                e as i32,
                n as i32,
                core.rms_eps,
                core.st.cast(),
                (2 * e) as i32,
            )
        },
        "strata_rms_norm(d_enorm)",
    )?;
    check_rc(
        // SAFETY: `h`, `d_hnorm`, and `core.r + e*4` hold valid device buffers for `n` rows of size `e`.
        unsafe {
            strata_rms_norm(
                h as *const f32,
                fp_ptr(&core.d_hnorm),
                (core.r + (e * std::mem::size_of::<f32>()) as u64) as *mut f32,
                e as i32,
                n as i32,
                core.rms_eps,
                core.st.cast(),
                (2 * e) as i32,
            )
        },
        "strata_rms_norm(d_hnorm)",
    )?;

    let x = core.r + (2 * n * e * std::mem::size_of::<f32>()) as u64;
    let d_proj = core.d_proj;
    core.lin(&d_proj, core.r, x, n, 0, 0, false)?;

    let attn_norm = core.layers[core.n_layer].attn_norm;
    check_rc(
        // SAFETY: `x`, `attn_norm`, and `core.xn` hold valid device buffers for `n` rows of size `e`.
        unsafe {
            strata_rms_norm(
                x as *const f32,
                fp_ptr(&attn_norm),
                core.xn as *mut f32,
                e as i32,
                n as i32,
                core.rms_eps,
                core.st.cast(),
                0,
            )
        },
        "strata_rms_norm(draft attn_norm)",
    )?;
    check_rc(
        // SAFETY: `core.xn` and `core.xq` hold valid device buffers for `e * n` elements.
        unsafe {
            strata_native_quantize_q8_1(
                core.xn as *const f32,
                core.xq as *mut c_void,
                (e * n) as i32,
                1,
                core.st.cast(),
            )
        },
        "strata_native_quantize_q8_1(draft_input)",
    )?;
    Ok(x)
}

/// Default `ArchModel::draft_rows` implementation (`Engine::draft_rows` in `src/poly/engine.cpp`).
pub fn default_draft_rows<M: ArchModel + ?Sized>(
    model: &mut M,
    core: &mut EngineCore,
    tokens: &[i32],
    first: usize,
    n: usize,
) -> Result<()> {
    let e = core.n_embd;
    if core.block_layer && first < n {
        let pos = core.pos + first as i64;
        let hn_off = core.hn + (first * e * std::mem::size_of::<f32>()) as u64;
        draft_input(core, &tokens[first..n], pos, hn_off, n - first)?;
        model.block_rows(core, pos, n - first)?;
    }
    let hn_last = core.hn + (n * e * std::mem::size_of::<f32>()) as u64;
    check_rc(
        // SAFETY: `hn_last` and `core.hn` are disjoint `e`-float slices inside `core.hn` on `core.st`.
        unsafe {
            strata_copy2(
                hn_last as *const c_void,
                core.hn as *mut c_void,
                e as i32,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                core.st.cast(),
            )
        },
        "strata_copy2(draft_rows)",
    )?;
    core.ahead_pos = -1;
    Ok(())
}

/// Default `ArchModel::draft_step` implementation (`Engine::draft_step` in `src/poly/engine.cpp`).
pub fn default_draft_step<M: ArchModel + ?Sized>(
    model: &mut M,
    core: &mut EngineCore,
    token: i32,
    i: usize,
) -> Result<()> {
    let n_layer = core.n_layer;
    let e = core.n_embd;
    let own = core.hn + (e * std::mem::size_of::<f32>()) as u64;
    let h_in = if i == 0 { core.hn } else { own };
    let pos = core.pos + i as i64;

    let x = draft_input(core, &[token], pos, h_in, 1)?;
    model.block_attend(core, pos, 1)?;

    check_rc(
        // SAFETY: `core.ao` and `x` are valid device vectors of `e` floats.
        unsafe { strata_axpy(core.ao as *const f32, 1.0, x as *mut f32, e as i32, 1, core.st.cast()) },
        "strata_axpy(draft ao)",
    )?;
    let ffn_norm = core.layers[n_layer].ffn_norm;
    check_rc(
        // SAFETY: `x`, `ffn_norm`, and `core.xn` hold valid `e`-float buffers.
        unsafe {
            strata_rms_norm(
                x as *const f32,
                fp_ptr(&ffn_norm),
                core.xn as *mut f32,
                e as i32,
                1,
                core.rms_eps,
                core.st.cast(),
                0,
            )
        },
        "strata_rms_norm(draft ffn_norm)",
    )?;
    check_rc(
        // SAFETY: `core.xn` and `core.xq` hold valid `e`-element buffers.
        unsafe {
            strata_native_quantize_q8_1(
                core.xn as *const f32,
                core.xq as *mut c_void,
                e as i32,
                1,
                core.st.cast(),
            )
        },
        "strata_native_quantize_q8_1(draft_step)",
    )?;

    model.router_scores(core, n_layer, 1)?;
    check_rc(
        // SAFETY: `core.rl`/`core.h_rl` (`n_expert` floats) and `core.xn`/`core.h_x` (`e` floats) have matching sizes.
        unsafe {
            strata_copy2(
                core.rl as *const c_void,
                core.h_rl.cast::<c_void>(),
                core.n_expert as i32,
                core.xn as *const c_void,
                core.h_x.cast::<c_void>(),
                e as i32,
                core.st.cast(),
            )
        },
        "strata_copy2(draft moe_router)",
    )?;
    // SAFETY: `core.st` is a live CUDA stream and `core.current_ev()` is initialized in `load()`.
    unsafe { core.current_ev().record_raw(core.st)? };

    model.moe_shared(core, n_layer, 1)?;
    core.tok = std::ptr::null();
    if super::moe::moe_with_model(core, model, n_layer, 1, None::<fn() -> Result<()>>)? {
        core.moe_add(1)?;
    }

    check_rc(
        // SAFETY: `core.fo` and `x` are valid `e`-float device vectors.
        unsafe { strata_axpy(core.fo as *const f32, 1.0, x as *mut f32, e as i32, 1, core.st.cast()) },
        "strata_axpy(draft fo)",
    )?;
    let d_head = core.d_head;
    check_rc(
        // SAFETY: `x`, `d_head`, and `own` are valid `e`-float device buffers.
        unsafe {
            strata_rms_norm(
                x as *const f32,
                fp_ptr(&d_head),
                own as *mut f32,
                e as i32,
                1,
                core.rms_eps,
                core.st.cast(),
                0,
            )
        },
        "strata_rms_norm(d_head)",
    )?;

    let mut head = core.output;
    head.n_out = core.draft_rows() as i32;
    let logits = core.logits_dev;
    core.lin(&head, own, logits, 1, 0, 0, false)?;
    model.finish_logits(core, logits, 1)?;
    Ok(())
}

/// Generate one speculative draft token at offset `i` from `core.pos`.
///
/// Mirrors `Engine::draft` in `src/poly/engine.cpp`.
pub fn draft(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    token: i32,
    i: usize,
) -> Result<(i32, f32)> {
    if let Some(ref mut next) = core.next {
        let out = next.draft(token, i).map_err(|e| anyhow::anyhow!("{e}"));
        core.last_draft_timing = next.last_draft_timing();
        return out;
    }
    let _card = OnCard::new(core.device, core.split)?;
    if !core.draft {
        bail!("draft: this model has no block that guesses ahead");
    }
    if token < 0 || (token as usize) >= core.n_vocab {
        bail!("a token id is outside the vocabulary");
    }
    if core.pos + (i as i64) >= core.opt.max_context as i64 {
        bail!("draft: the position is outside the context");
    }
    let trace_gpu = core.phase43_trace;
    let draft_t0 = trace_gpu.then(std::time::Instant::now);
    core.last_draft_timing = None;

    super::vmm::end_read_with(core, model)?;
    super::vmm::cover(core, core.pos + (i as i64) + 1)?;

    if let Some((cached_tok, cached_prob)) = model.draft_cached(core, token, i)? {
        if i == 0 {
            core.ahead_pos = core.pos;
            core.ahead_tok = token;
        }
        if let Some(t0) = draft_t0 {
            core.last_draft_timing = Some(super::DraftTimingSample {
                stream_elapsed_ms: 0.0,
                host_embed_ms: 0.0,
                h2d_ms: 0.0,
                kernel_ms: 0.0,
                end_to_end_ms: t0.elapsed().as_secs_f32() * 1000.0,
                cached: true,
            });
        }
        return Ok((cached_tok, cached_prob));
    }

    if i == 0 {
        // SAFETY: `core.st` is a live CUDA stream owned by `core`.
        unsafe { stream_synchronize(core.st)? };
    }
    core.trace_draft_begin()?;
    let run_res: Result<()> = (|| {
        if !model.draft_step_pick(core, token, i)? {
            model.draft_step(core, token, i)?;
            let dv = core.draft_rows() as i32;
            check_rc(
                // SAFETY: `core.logits_dev` has `dv` logits and `core.h_guess` is host-mapped output storage.
                unsafe {
                    strata_likeliest(
                        core.logits_dev as *const f32,
                        dv,
                        core.h_guess,
                        core.st.cast(),
                    )
                },
                "strata_likeliest(draft)",
            )?;
        }
        Ok(())
    })();
    let trace_was_active = core.draft_trace_active;
    core.draft_trace_active = false;
    run_res?;

    if trace_was_active {
        // SAFETY: `core.st` is a live CUDA stream and `core.ev_draft_t1` was initialized in `trace_draft_begin`.
        unsafe { core.ev_draft_t1.record_raw(core.st)? };
    }
    // SAFETY: `core.st` is a live CUDA stream; synchronizing completes `core.h_guess` before reading it.
    unsafe { stream_synchronize(core.st)? };
    if trace_was_active {
        let stream_elapsed_ms = core.ev_draft_t0.elapsed_time(&core.ev_draft_t1)?;
        let h2d_ms = if core.draft_has_h2d_split {
            core.ev_draft_h2d_t0.elapsed_time(&core.ev_draft_h2d_t1)?
        } else {
            0.0
        };
        let kernel_ms = if core.draft_has_kern_split {
            core.ev_draft_kern_t0.elapsed_time(&core.ev_draft_t1)?
        } else {
            stream_elapsed_ms
        };
        let end_to_end_ms = draft_t0.map_or(0.0, |t| t.elapsed().as_secs_f32() * 1000.0);
        core.last_draft_timing = Some(super::DraftTimingSample {
            stream_elapsed_ms,
            host_embed_ms: core.draft_embed_ms_cur,
            h2d_ms,
            kernel_ms,
            end_to_end_ms,
            cached: false,
        });
    }
    if i == 0 {
        core.ahead_pos = core.pos;
        core.ahead_tok = token;
    }
    // SAFETY: `core.st` was synchronized above so `core.h_guess` is fully written and non-aliasing.
    let guess = unsafe { *core.h_guess };
    if super::route_trace::enabled() {
        super::route_trace::log_draft_step(
            core,
            model,
            i,
            core.pos + (i as i64) + 1,
            guess.token,
        );
    }
    Ok((guess.token, guess.prob))
}
