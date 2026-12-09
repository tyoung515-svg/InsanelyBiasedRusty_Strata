use anyhow::{bail, Result};
use strata_cuda::runtime::{
    free_host, memcpy_d2h_async_raw, memcpy_h2d_async_raw, stream_synchronize, CudaEvent, OnCard,
};
use strata_host::PolyEngine;

use super::{state, step, vmm, Call, EngineCore};
use crate::arch::ArchModel;

/// Prompt prefill with optional intermediate state marks, progress callback, and layer-major
/// ping-pong staging when the prompt spans multiple calls.
///
/// Mirrors `Engine::read` in `src/poly/engine.cpp`.
pub fn read(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    tokens: &[i32],
    marks: &mut [(i32, &mut [u8])],
    mut progress: Option<&mut dyn FnMut(i32, i32) -> bool>,
) -> Result<bool> {
    let n = tokens.len();
    core.last_window_t = 0;
    if n < 1 || n > core.read_rows {
        bail!("read takes 1 to max_read() tokens");
    }
    for im in &core.images {
        if im.at < core.pos + n as i64 && im.at + im.n as i64 > core.pos {
            bail!("read takes no rows of a picture: eval() does, a picture a call");
        }
    }
    for k in 0..marks.len() {
        let prev = if k > 0 { marks[k - 1].0 } else { 0 };
        if marks[k].0 <= prev || marks[k].0 >= n as i32 {
            bail!("read: the marks rise, above 0 and below the tokens read");
        }
    }

    core.calls.clear();
    {
        let mut at = 0usize;
        let mut k = 0usize;
        while at < n {
            let limit = if k < marks.len() {
                marks[k].0 as usize
            } else {
                n
            };
            let m = core.rows.min(limit - at);
            let ends = k < marks.len() && at + m == marks[k].0 as usize;
            core.calls.push(Call {
                at: at as i32,
                m: m as i32,
                mark: if ends { k as i32 } else { -1 },
            });
            at += m;
            if ends {
                k += 1;
            }
        }
    }

    let n_calls = core.calls.len();
    let _card = OnCard::new(core.device, core.split)?;
    vmm::cover(core, core.pos + n as i64)?;

    let lo = core.lo as i32;
    let hi = core.hi as i32;
    let n_layer = core.n_layer as i32;
    let report_turn = |prog: &mut Option<&mut dyn FnMut(i32, i32) -> bool>,
                       to: i32,
                       done: usize,
                       of: usize|
     -> bool {
        let Some(ref mut cb) = *prog else {
            return true;
        };
        if lo == 0 && to == n_layer {
            cb(done as i32, of as i32)
        } else {
            let d = lo * (of as i32) + (done as i32) * (to - lo);
            let tot = n_layer * (of as i32);
            cb(d, tot)
        }
    };

    if n_calls == 1
        || core.mmq.is_none()
        || core.all_cached()
        || (n as i32) < core.opt.stage_ahead
        || model.has_loop()
    {
        let calls = core.calls.clone();
        for (c, call) in calls.iter().enumerate() {
            let at = call.at as usize;
            let m = call.m as usize;
            let slice = &tokens[at..at + m];
            if core.next.is_some() {
                let mut next_box = core.next.take();
                let run_res = step::run(core, model, slice);
                core.next = next_box.take();
                run_res?;

                let pos = core.pos;
                let h = step::pass_rows(core, m)?;
                step::hand_on(core, pos, m, h)?;
                if let Some(ref mut next) = core.next {
                    next.eval(slice, false).map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                core.pos += m as i64;
                core.stats.tokens += m as i64;
            } else {
                step::eval(core, model, slice, false)?;
            }

            if call.mark >= 0 {
                let state_buf = &mut marks[call.mark as usize].1;
                if !state_buf.is_empty() {
                    state::save_state(core, model, state_buf)?;
                }
            }
            if c + 1 < n_calls && !report_turn(&mut progress, n_layer, c + 1, n_calls) {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    vmm::take_prompt_with(core, model)?;
    vmm::widen_stage(core)?;
    if core.pos + (n as i64) > core.opt.max_context as i64 {
        vmm::end_read_with(core, model)?;
        bail!("the context is full ({} tokens)", core.opt.max_context);
    }

    unsafe { stream_synchronize(core.st)? };
    if core.n_swap > 0 {
        super::cache::follow(core, 0)?;
    }

    let e_row = core.n_embd;
    let streams = model.streams().max(1);
    core.streams_count = streams;
    let r_row = streams * e_row;
    let r_bytes = r_row * std::mem::size_of::<f32>();
    let part = streams.max(if core.draft { 3 } else { 1 }) * core.rows * e_row;
    let scale = model.embed_scale();
    let r0 = core.r;
    let pos0 = core.pos;
    let host = n_calls > 2;

    if host && core.h_res_rows < n {
        if !core.h_res.is_null() {
            let raw = core.h_res.cast::<u8>();
            if let Some(pos) = core.host_allocs.iter().position(|&p| p == raw) {
                core.host_allocs.remove(pos);
            }
            unsafe { free_host(raw)? };
            core.h_res = std::ptr::null_mut();
        }
        core.h_res_rows = core.read_rows.min((n + 4095) / 4096 * 4096);
        core.h_res = core.hmalloc(core.h_res_rows * r_bytes, "pinned memory")?.cast();
    }

    let calls = core.calls.clone();
    let h_res_ptr = core.h_res;
    let rs_st = core.rs;
    let home = |c: usize| -> *mut f32 { unsafe { h_res_ptr.add(calls[c].at as usize * r_row) } };
    let half = |c: usize| -> u64 {
        let slot = if host { c % 2 } else { c };
        r0 + (slot * part * std::mem::size_of::<f32>()) as u64
    };
    let fetch = |c: usize, ev_in: &CudaEvent| -> Result<()> {
        let dst = half(c);
        let src = home(c);
        let bytes = calls[c].m as usize * r_bytes;
        // SAFETY: `dst` is within `core.r`, `src` is within pinned `h_res`, and `rs_st` is live.
        unsafe {
            memcpy_h2d_async_raw(dst, src.cast(), bytes, rs_st)?;
        }
        // SAFETY: `rs_st` is a live CUDA stream and `ev_in` is an initialized `CudaEvent`.
        unsafe {
            ev_in.record_raw(rs_st)?;
        }
        Ok(())
    };

    for (c, call) in calls.iter().enumerate() {
        let rows: *mut f32 = if host { home(c) } else { core.h_r };
        let m = call.m as usize;
        let at = call.at as usize;
        if core.pass != 0 {
            let src_base = core.pass as *const f32;
            let off = ((pos0 + at as i64) - core.pass_at) as usize * r_row;
            unsafe {
                std::ptr::copy_nonoverlapping(src_base.add(off), rows, m * r_row);
            }
        } else {
            for t in 0..m {
                unsafe {
                    let r = rows.add(t * r_row);
                    let is_img = core.input(tokens[at + t], pos0 + (at + t) as i64, r)?;
                    if !is_img && scale != 1.0 {
                        for i in 0..e_row {
                            *r.add(i) *= scale;
                        }
                    }
                    for h in 1..streams {
                        std::ptr::copy_nonoverlapping(r, r.add(h * e_row), e_row);
                    }
                }
            }
        }
        if !host {
            unsafe {
                memcpy_h2d_async_raw(half(c), core.h_r.cast(), m * r_bytes, core.st)?;
                stream_synchronize(core.st)?;
            }
        }
    }
    let turns = (core.hi - core.lo) + if core.draft { 1 } else { 0 };
    core.shared_ahead = true;

    let loop_res: Result<bool> = (|| {
        if host {
            fetch(0, &core.ev_in[0])?;
            fetch(1, &core.ev_in[1])?;
        }
        for k in 0..turns {
            let il = core.lo + k;
            if k > 0 && !report_turn(&mut progress, hi, k, turns) {
                if host {
                    unsafe { stream_synchronize(core.rs)? };
                }
                unsafe { stream_synchronize(core.st)? };
                return Ok(false);
            }
            for (c, call) in calls.iter().enumerate() {
                let at = call.at as usize;
                let m = call.m as usize;
                core.r = half(c);
                core.pos = pos0 + at as i64;
                core.tok = unsafe { tokens.as_ptr().add(at) };
                if host {
                    // SAFETY: `core.st` is a live CUDA stream and `ev_in` was recorded on `rs_st`.
                    unsafe { core.ev_in[c % 2].wait_on_raw(core.st)? };
                }
                if il < core.n_layer {
                    model.on_read_layer_call(core, il, &tokens[at..at + m], pos0 + at as i64)?;
                    step::layer(core, model, il, m)?;
                } else {
                    let wide_dh = model.draft_hidden_floats(core) > core.n_embd;
                    let h = if wide_dh {
                        0
                    } else {
                        core.hn + (core.n_embd * std::mem::size_of::<f32>()) as u64
                    };
                    model.output_rows(core, 0, m, h)?;
                    let first = if core.ahead_pos == core.pos && tokens[at] == core.ahead_tok {
                        1
                    } else {
                        0
                    };
                    model.draft_rows(core, &tokens[at..at + m], first, m)?;
                    core.read_draft_calls += 1;
                }
                if call.mark >= 0 {
                    let state_buf = &mut marks[call.mark as usize].1;
                    if !state_buf.is_empty() {
                        unsafe { stream_synchronize(core.st)? };
                        let pos = core.pos + m as i64;
                        if il < core.n_layer {
                            model.save_layer(core, il, pos, state_buf)?;
                        }
                        if k == turns - 1 {
                            for j in core.n_layer..core.layers.len() {
                                model.save_layer(core, j, pos, state_buf)?;
                            }
                            state::save_last(core, model, state_buf)?;
                        }
                    }
                }
                let last = k == turns - 1;
                let out = last && core.next.is_some();
                if !host || (last && c + 2 >= n_calls && !out) {
                    continue;
                }
                // SAFETY: `core.st` and `core.rs` are live CUDA streams and `ev_out` is initialized.
                unsafe {
                    core.ev_out[c % 2].record_raw(core.st)?;
                    core.ev_out[c % 2].wait_on_raw(core.rs)?;
                }
                if !last || out {
                    unsafe {
                        memcpy_d2h_async_raw(home(c).cast(), half(c), m * r_bytes, core.rs)?;
                    }
                }
                if !last || c + 2 < n_calls {
                    let next_c = if c + 2 < n_calls { c + 2 } else { c % 2 };
                    fetch(next_c, &core.ev_in[next_c % 2])?;
                }
            }
        }
        if host {
            unsafe { stream_synchronize(core.rs)? };
        }
        if core.next.is_some() && !host {
            let h = step::pass_rows(core, n)?;
            for (c, call) in calls.iter().enumerate() {
                unsafe {
                    memcpy_d2h_async_raw(
                        h.add(call.at as usize * r_row).cast(),
                        half(c),
                        call.m as usize * r_bytes,
                        core.st,
                    )?;
                }
            }
            unsafe { stream_synchronize(core.st)? };
        }
        Ok(true)
    })();

    core.shared_ahead = false;
    core.r = r0;
    core.pos = pos0;

    match loop_res {
        Err(e) => {
            if host {
                unsafe {
                    let _ = stream_synchronize(core.rs);
                }
            }
            let _ = vmm::end_read_with(core, model);
            return Err(e);
        }
        Ok(false) => {
            vmm::end_read_with(core, model)?;
            return Ok(false);
        }
        Ok(true) => {}
    }

    if core.next.is_some() {
        let card_bytes = core.card_state_bytes(model.extra_bytes(core));
        let pass_ptr = if host { core.h_res } else { core.h_pass } as u64;
        let mut next_marks: Vec<(i32, &mut [u8])> = marks
            .iter_mut()
            .map(|(at, buf)| {
                if buf.is_empty() {
                    (*at, &mut buf[..])
                } else {
                    (*at, &mut buf[card_bytes..])
                }
            })
            .collect();
        let next = core.next.as_mut().unwrap();
        next.core.pass = pass_ptr;
        next.core.pass_at = pos0;
        let cont = next
            .read(tokens, &mut next_marks, progress)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if !cont {
            return Ok(false);
        }
    }

    core.pos = pos0 + n as i64;
    core.stats.tokens += n as i64;
    if core.n_swap > 0 && !core.freeze_experts && !core.all_cached() {
        super::cache::follow(core, 1)?;
    }
    Ok(true)
}
