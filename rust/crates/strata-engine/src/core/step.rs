use std::ffi::c_void;
use std::time::Instant;

use anyhow::{bail, Result};
use strata_cuda::runtime::{
    memcpy_d2d_async_raw, memcpy_d2h_async_raw, set_device, stream_synchronize, OnCard,
};
use strata_cuda::CudaGraphExec;
use strata_host::PolyEngine;

use super::{
    state, vmm, EngineCore, Row, K_STAGE_ROWS, K_WAY_AGAIN, K_WAY_AGAIN_MOST, K_WAY_BEHIND,
    K_WAY_FIRST, K_WAY_WEIGHT,
};
use crate::arch::ArchModel;
use crate::kernels::{check_rc, strata_copy2, strata_likeliest_rows, StrataLikeliest};

#[derive(Clone, Copy)]
enum GraphVecKind {
    Heads,
    Shared,
    Tail,
    CardMoe,
}

#[inline]
fn moe_graph_key(rec: usize, in_card_moe: bool, bell: bool, total_recs: usize) -> usize {
    let base = (rec << 1) | usize::from(in_card_moe);
    if bell {
        2 * total_recs + base
    } else {
        base
    }
}

fn launch_replayed_vec(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    il: usize,
    kind: GraphVecKind,
    key: usize,
    mut work: impl FnMut(&mut EngineCore, &mut dyn ArchModel) -> Result<()>,
) -> Result<()> {
    {
        let l = &mut core.layers[il];
        let v = match kind {
            GraphVecKind::Heads => &mut l.heads,
            GraphVecKind::Shared => &mut l.shared,
            GraphVecKind::Tail => &mut l.tail,
            GraphVecKind::CardMoe => &mut l.card_moe,
        };
        if v.len() <= key {
            v.resize_with(key + 1, || None);
        }
    }
    let missing = {
        let l = &core.layers[il];
        let v = match kind {
            GraphVecKind::Heads => &l.heads,
            GraphVecKind::Shared => &l.shared,
            GraphVecKind::Tail => &l.tail,
            GraphVecKind::CardMoe => &l.card_moe,
        };
        v[key].as_ref().map_or(true, |g| !core.graph_valid(g) || core.is_poisoned())
    };
    if missing {
        let site = match kind {
            GraphVecKind::Heads => 1,
            GraphVecKind::Shared => 2,
            GraphVecKind::Tail => 3,
            GraphVecKind::CardMoe => 4,
        };
        let mut g = super::graph::record_site(core, site, |c| work(c, model))?;
        if matches!(kind, GraphVecKind::CardMoe) {
            g.set_slot_deps(vec![(il, core.slots.uploaded_gen(il))]);
        }
        let l = &mut core.layers[il];
        let v = match kind {
            GraphVecKind::Heads => &mut l.heads,
            GraphVecKind::Shared => &mut l.shared,
            GraphVecKind::Tail => &mut l.tail,
            GraphVecKind::CardMoe => &mut l.card_moe,
        };
        v[key] = Some(g);
    }
    let l = &core.layers[il];
    let v = match kind {
        GraphVecKind::Heads => &l.heads,
        GraphVecKind::Shared => &l.shared,
        GraphVecKind::Tail => &l.tail,
        GraphVecKind::CardMoe => &l.card_moe,
    };
    if let Some(ref g) = v[key] {
        core.launch_graph(g)?;
    }
    Ok(())
}

/// Allocate or reuse pinned memory for `n` residual rows passed to the next card.
///
/// Mirrors `Engine::pass_rows` in `src/poly/engine.cpp`.
pub(crate) fn pass_rows(core: &mut EngineCore, n: usize) -> Result<*mut f32> {
    if core.h_pass_rows < n {
        if !core.h_pass.is_null() {
            let raw = core.h_pass.cast::<u8>();
            if let Some(pos) = core.host_allocs.iter().position(|&p| p == raw) {
                core.host_allocs.remove(pos);
            }
            unsafe {
                strata_cuda::runtime::free_host(raw)?;
            }
            core.h_pass = std::ptr::null_mut();
        }
        core.h_pass_rows = n.max(core.rows);
        let bytes = core.h_pass_rows * core.streams_count * core.n_embd * std::mem::size_of::<f32>();
        core.h_pass = core.hmalloc(bytes, "pinned memory")?.cast();
    }
    Ok(core.h_pass)
}

/// Copy `n` residual rows from `core.r` to pinned `h` and hand them to `core.next`.
///
/// Mirrors `Engine::hand_on` in `src/poly/engine.cpp`.
pub(crate) fn hand_on(core: &mut EngineCore, pos: i64, n: usize, h: *mut f32) -> Result<()> {
    let bytes = n * core.streams_count * core.n_embd * std::mem::size_of::<f32>();
    unsafe {
        memcpy_d2h_async_raw(h.cast(), core.r, bytes, core.st)?;
        stream_synchronize(core.st)?;
    }
    if let Some(ref mut next) = core.next {
        next.core.pass = h as u64;
        next.core.pass_at = pos;
    }
    Ok(())
}

/// Execute one transformer layer `il` for `n` tokens without graph replay or debug dumps.
///
/// Mirrors `Engine::layer` in `src/poly/engine.cpp`.
pub(crate) fn layer(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    il: usize,
    n: usize,
) -> Result<()> {
    model.layer_head(core, il, n)?;
    if !core.layers[il].moe {
        return Ok(());
    }
    if core.batched(il, n) {
        super::moe::moe_rows(core, Some(model), il, n)?;
    } else {
        // SAFETY: `core.st` is a live CUDA stream and `core.current_ev()` is initialized in `load()`.
        unsafe { core.current_ev().record_raw(core.st)? };
        model.moe_shared(core, il, n)?;
        if super::moe::moe(core, Some(model), il, n, None::<fn() -> Result<()>>)? {
            core.moe_add(n)?;
        }
    }
    model.layer_tail(core, il, n)
}

fn pick_way(core: &mut EngineCore, t: usize) -> bool {
    let whole = core.way[0][t];
    let split = core.way[1][t];
    if split.n < K_WAY_FIRST || whole.n < K_WAY_FIRST {
        return split.n < whole.n;
    }
    let halves = split.ms < whole.ms;
    core.way_calls[t] += 1;
    let limit = (K_WAY_AGAIN << core.way_backoff[t].min(20)).min(K_WAY_AGAIN_MOST);
    if core.way_calls[t] < limit {
        return halves;
    }
    core.way_calls[t] = 0;
    if (K_WAY_AGAIN << core.way_backoff[t].min(20)) < K_WAY_AGAIN_MOST {
        core.way_backoff[t] += 1;
    }
    !halves
}

fn took_way(core: &mut EngineCore, t: usize, ms: f64) {
    let idx = if core.halves { 1 } else { 0 };
    let other_idx = 1 - idx;
    let other = core.way[other_idx][t];
    let w = &mut core.way[idx][t];
    let behind = other.n >= K_WAY_FIRST && w.ms > other.ms;
    w.ms = if w.n < K_WAY_FIRST {
        (w.ms * w.n as f64 + ms) / (w.n as f64 + 1.0)
    } else {
        let alpha = if behind { K_WAY_BEHIND } else { K_WAY_WEIGHT };
        w.ms + alpha * (ms - w.ms)
    };
    w.n += 1;
    if behind && w.ms < other.ms {
        core.way_calls[t] = 0;
        core.way_backoff[t] = 0;
    }
}

#[derive(Clone, Copy)]
struct ExecStep {
    il: usize,
    pass: usize,
    pass_start: bool,
    layer_done: bool,
}

fn build_schedule(core: &EngineCore, model: &dyn ArchModel) -> Vec<ExecStep> {
    if !model.has_loop() {
        (core.lo..core.hi)
            .map(|il| ExecStep {
                il,
                pass: 0,
                pass_start: false,
                layer_done: false,
            })
            .collect()
    } else {
        let cs = model.loop_start();
        let ce = model.loop_end();
        let np = model.loop_passes();
        let mut sched =
            Vec::with_capacity((core.hi - core.lo) + np.saturating_sub(1) * ce.saturating_sub(cs));
        for il in core.lo..cs {
            sched.push(ExecStep {
                il,
                pass: 0,
                pass_start: false,
                layer_done: false,
            });
        }
        for p in 0..np {
            for il in cs..ce {
                sched.push(ExecStep {
                    il,
                    pass: p,
                    pass_start: il == cs,
                    layer_done: true,
                });
            }
        }
        for il in ce..core.hi {
            sched.push(ExecStep {
                il,
                pass: 0,
                pass_start: false,
                layer_done: false,
            });
        }
        sched
    }
}

// SendPtrs removed; step.rs uses two separate raw pointer copies without Send bounds.

/// Run `tokens` from `core.pos` through `[core.lo, core.hi)` without advancing `core.pos`.
///
/// Mirrors `Engine::run` in `src/poly/engine.cpp`.
pub(crate) fn run(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    tokens: &[i32],
) -> Result<()> {
    let n = tokens.len();
    if n < 1 || n > core.rows {
        bail!("eval takes 1 to max_rows() tokens");
    }
    if core.pos + (n as i64) > core.opt.max_context as i64 {
        bail!("the context is full ({} tokens)", core.opt.max_context);
    }
    if n >= K_STAGE_ROWS {
        vmm::take_prompt_with(core, model)?;
    }
    vmm::cover(core, core.pos + n as i64)?;

    super::moe::sync_st(core)?;
    if core.n_swap > 0 {
        super::cache::settle_swaps(core)?;
        super::cache::follow_ex(core, if n < K_STAGE_ROWS { n as i32 } else { 0 }, true)?;
    }

    core.tok = tokens.as_ptr();
    let e_row = core.n_embd;
    let streams = model.streams().max(1);
    core.streams_count = streams;
    let r_row = streams * e_row;
    let scale = model.embed_scale();

    if core.pass != 0 {
        let src_base = core.pass as *const f32;
        let off = (core.pos - core.pass_at) as usize * r_row;
        unsafe {
            std::ptr::copy_nonoverlapping(src_base.add(off), core.h_r, n * r_row);
        }
    } else {
        for (t, &tok) in tokens.iter().enumerate() {
            unsafe {
                let r = core.h_r.add(t * r_row);
                let is_img = core.input(tok, core.pos + t as i64, r)?;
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

    if n < K_STAGE_ROWS {
        check_rc(
            unsafe {
                strata_copy2(
                    core.h_r.cast::<c_void>(),
                    core.r as *mut c_void,
                    (n * r_row) as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    core.st.cast(),
                )
            },
            "strata_copy2(embed)",
        )?;
    } else {
        unsafe {
            strata_cuda::runtime::memcpy_h2d_async_raw(
                core.r,
                core.h_r.cast(),
                n * r_row * std::mem::size_of::<f32>(),
                core.st,
            )?;
        }
    }
    model.on_run_tokens(core, tokens, core.pos)?;

    let mut replay = core.opt.graphs
        && n <= core.opt.window.max(0) as usize
        && (core.windowed || n == 1)
        && !core.opt.dump;
    if replay {
        for t in 0..n {
            if core.image_at(core.pos + t as i64).is_some() {
                replay = false;
                break;
            }
        }
    }
    if replay {
        for t in 0..n {
            let p = core.pos + t as i64;
            let tr = model.turn(core, p);
            unsafe {
                *core.h_at.add(2 * t) = p;
                *core.h_at.add(2 * t + 1) = tr;
            }
        }
        check_rc(
            unsafe {
                strata_copy2(
                    core.h_at.cast::<c_void>(),
                    core.at_dev as *mut c_void,
                    (n * 2 * (std::mem::size_of::<i64>() / 4)) as i32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    core.st.cast(),
                )
            },
            "strata_copy2(at)",
        )?;
    }

    let wn = core.opt.window.max(0) as usize;
    let base_recs = 3 * wn + core.opt.batch.max(0) as usize + 1;
    let total_recs = base_recs * if model.has_loop() { model.loop_passes() } else { 1 };
    let sched = build_schedule(core, model);

    let up = |core: &mut EngineCore, model: &mut dyn ArchModel, il: usize, m: usize, rec: usize| -> Result<()> {
        let fixed = core.layers[il].fixed;
        if replay && fixed {
            let hk = model.head_key(core, il, m);
            let head = hk * total_recs + rec;
            launch_replayed_vec(core, model, il, GraphVecKind::Heads, head, |c, m_dyn| {
                m_dyn.layer_head(c, il, m)
            })?;
        } else {
            model.layer_head(core, il, m)?;
        }
        if !core.layers[il].moe || core.batched(il, m) {
            return Ok(());
        }
        // SAFETY: `core.st` is a live CUDA stream and `core.current_ev()` is initialized in `load()`.
        unsafe { core.current_ev().record_raw(core.st)? };
        if replay {
            let key = moe_graph_key(rec, core.in_card_moe, core.bell, total_recs);
            launch_replayed_vec(core, model, il, GraphVecKind::Shared, key, |c, m_dyn| {
                m_dyn.moe_shared(c, il, m)
            })?;
        } else {
            model.moe_shared(core, il, m)?;
        }
        Ok(())
    };

    let tail = |core: &mut EngineCore, model: &mut dyn ArchModel, il: usize, m: usize, rec: usize| -> Result<()> {
        core.dbg("ffn", il as isize, core.fo, core.n_embd);
        let fixed = core.layers[il].fixed;
        if replay && fixed {
            let key = moe_graph_key(rec, core.in_card_moe, core.bell, total_recs);
            launch_replayed_vec(core, model, il, GraphVecKind::Tail, key, |c, m_dyn| {
                m_dyn.layer_tail(c, il, m)
            })
        } else {
            model.layer_tail(core, il, m)
        }
    };

    let streamed =
        core.mmq.is_some() && n >= core.opt.stage_rows as usize && (core.opt.stage_rows as usize) < K_STAGE_ROWS;
    if n > 1 && core.windowed && !core.all_cached() && !super::moe::bell_on(core, n) && core.halves && !streamed {
        let first = [0usize, (n + 1) / 2, n];
        let bits = core.snap_bits;
        let mut at: isize = 0;

        let half = |core: &mut EngineCore,
                    model: &mut dyn ArchModel,
                    at: &mut isize,
                    k: usize|
         -> usize {
            let target = first[k] as isize;
            if target != *at {
                model.shift_rows(core, target - *at);
                *at = target;
            }
            let m = first[k + 1] - first[k];
            let mask = if m >= 32 { u32::MAX } else { (1u32 << m) - 1 };
            core.snap_bits = (bits >> first[k]) & mask;
            let low_mask = if first[k] == 0 {
                0
            } else if first[k] >= 32 {
                u32::MAX
            } else {
                (1u32 << first[k]) - 1
            };
            let snap_off = (bits & low_mask).count_ones() as usize * core.rec_n;
            core.snap_at = core.snap + (snap_off * std::mem::size_of::<f32>()) as u64;
            core.ev = k;
            if super::route_trace::enabled() {
                super::route_trace::set_row_base(first[k]);
            }
            m
        };

        let go_on = |core: &mut EngineCore,
                     model: &mut dyn ArchModel,
                     at: &mut isize,
                     k: usize,
                     si: isize,
                     add: bool|
         -> Result<()> {
            let m = half(core, model, at, k);
            let base = wn + 2 * (n - 1) + k;
            if si >= 0 {
                let st = sched[si as usize];
                model.set_loop_pass(st.pass);
                if add {
                    core.moe_add(m)?;
                }
                tail(core, model, st.il, m, st.pass * base_recs + base)?;
                if st.layer_done {
                    model.on_loop_layer_done(core, st.il, st.pass, m)?;
                }
            }
            for st in &sched[(si + 1) as usize..] {
                if st.pass_start {
                    model.on_loop_pass(core, st.pass, m)?;
                }
                model.set_loop_pass(st.pass);
                up(core, model, st.il, m, st.pass * base_recs + base)?;
                if core.layers[st.il].moe {
                    break;
                }
                if st.layer_done {
                    model.on_loop_layer_done(core, st.il, st.pass, m)?;
                }
            }
            Ok(())
        };

        let back = |core: &mut EngineCore, model: &mut dyn ArchModel, at: isize| {
            if at != 0 {
                model.shift_rows(core, -at);
            }
            core.ev = 0;
            core.snap_bits = bits;
            core.snap_at = core.snap;
            model.set_loop_pass(0);
            if super::route_trace::enabled() {
                super::route_trace::set_row_base(0);
            }
        };

        let mut late_k: isize = -1;
        let mut late_si: isize = -1;
        let mut late_add = false;

        let res: Result<()> = (|| {
            for k in 0..2 {
                go_on(core, model, &mut at, k, -1, false)?;
            }
            for (si, st) in sched.iter().enumerate() {
                if !core.layers[st.il].moe {
                    continue;
                }
                for k in 0..2 {
                    let m = half(core, model, &mut at, k);
                    let add = if late_k >= 0 {
                        struct SendPtr<T: ?Sized>(*mut T);
                        impl<T: ?Sized> SendPtr<T> {
                            #[inline]
                            fn as_ptr(&self) -> *mut T {
                                self.0
                            }
                        }
                        // SAFETY: Task 0 runs mutually exclusively with the caller's read-only
                        // MoE dispatch metadata while `cpu_experts_run` joins all workers before
                        // returning; the pointers remain valid for the duration of `moe()`.
                        unsafe impl<T: ?Sized> Send for SendPtr<T> {}
                        unsafe impl<T: ?Sized> Sync for SendPtr<T> {}
                        let core_ptr1 = SendPtr(core as *mut EngineCore);
                        let core_ptr2: *mut EngineCore = core;
                        let model_ptr1 = SendPtr(model as *mut (dyn ArchModel + '_));
                        let model_ptr2: *mut (dyn ArchModel + '_) = model;
                        let lk = late_k as usize;
                        let lsi = late_si;
                        let ladd = late_add;
                        let at_ptr = SendPtr(&mut at as *mut isize);
                        let mut cb_err: Option<anyhow::Error> = None;
                        let mut other = || -> Result<()> {
                            let c_ref = unsafe { &mut *core_ptr1.as_ptr() };
                            let m_ref = unsafe { &mut *model_ptr1.as_ptr() };
                            let a_ref = unsafe { &mut *at_ptr.as_ptr() };
                            if c_ref.split || c_ref.device != 0 {
                                set_device(c_ref.device)?;
                            }
                            if let Err(e) = go_on(c_ref, m_ref, a_ref, lk, lsi, ladd) {
                                cb_err = Some(e);
                                return Err(anyhow::anyhow!("halves overlap step failed"));
                            }
                            half(c_ref, m_ref, a_ref, k);
                            Ok(())
                        };
                        let c_ref = unsafe { &mut *core_ptr2 };
                        let m_ref = unsafe { &*model_ptr2 };
                        let moe_res = super::moe::moe(c_ref, Some(m_ref), st.il, m, Some(&mut other));
                        if let Some(e) = cb_err {
                            return Err(e);
                        }
                        moe_res?
                    } else {
                        super::moe::moe(core, Some(model), st.il, m, None::<fn() -> Result<()>>)?
                    };
                    late_k = k as isize;
                    late_si = si as isize;
                    late_add = add;
                }
            }
            if late_k >= 0 {
                go_on(core, model, &mut at, late_k as usize, late_si, late_add)?;
            }
            Ok(())
        })();

        back(core, model, at);
        return res;
    }

    let card = n < K_STAGE_ROWS && super::moe::card_moe(core, n)?;
    core.bell = card && super::moe::bell_on(core, n);
    core.bell_counts |= core.bell;
    let run_res: Result<()> = (|| -> Result<()> {
        let fuse_ok = |core: &EngineCore, st: &ExecStep| -> bool {
            let l = &core.layers[st.il];
            l.fixed && (!l.moe || ((core.bell || l.full_cached) && l.card == 1))
        };

        let mut si = 0usize;
        while si < sched.len() {
            if card && replay && fuse_ok(core, &sched[si]) {
                let mut sj = si + 1;
                while sj < sched.len() && fuse_ok(core, &sched[sj]) {
                    sj += 1;
                }
                if sj - si >= 2 {
                    let mut key = Vec::with_capacity(6 + (sj - si));
                    key.push(n as i32);
                    key.push(si as i32);
                    key.push(sj as i32);
                    key.push(if core.windowed { 1 } else { 0 });
                    key.push(core.snap_bits as i32);
                    key.push(i32::from(core.bell));
                    for k in si..sj {
                        key.push(model.head_key(core, sched[k].il, n) as i32);
                    }
                    if !core.passes.get(&key).is_some_and(|g| core.graph_valid(g)) {
                        let mut g: CudaGraphExec = super::graph::record_site(core, 5, |c| {
                            for k in si..sj {
                                let st = sched[k];
                                if st.pass_start {
                                    model.on_loop_pass(c, st.pass, n)?;
                                }
                                model.set_loop_pass(st.pass);
                                model.layer_head(c, st.il, n)?;
                                if c.layers[st.il].moe {
                                    c.in_card_moe = true;
                                    let early_ring = c.bell
                                        && c.bell_early_ring
                                        && super::moe::moe_card_ring(c, model, st.il, n)?;
                                    model.moe_shared(c, st.il, n)?;
                                    let _ = super::moe::moe_card_with_rung(
                                        c, model, st.il, n, early_ring,
                                    )?;
                                    model.layer_tail(c, st.il, n)?;
                                    c.in_card_moe = false;
                                }
                                if st.layer_done {
                                    model.on_loop_layer_done(c, st.il, st.pass, n)?;
                                }
                            }
                            Ok(())
                        })?;
                        let slot_deps: Vec<(usize, u64)> = (si..sj)
                            .filter(|&k| {
                                let l = &core.layers[sched[k].il];
                                l.moe && l.full_cached && l.card == 1
                            })
                            .map(|k| (sched[k].il, core.slots.uploaded_gen(sched[k].il)))
                            .collect();
                        g.set_slot_deps(slot_deps);
                        core.passes.insert(key.clone(), g);
                    }
                    if let Some(g) = core.passes.get(&key) {
                        core.launch_graph(g)?;
                        if core.bell {
                            core.bell_pending = true;
                            super::moe::bell_serve(core)?;
                        }
                    }
                    for k in si..sj {
                        if core.layers[sched[k].il].moe {
                            core.stats.gpu_experts += (n * core.n_used) as i64;
                        }
                    }
                    si = sj;
                    continue;
                }
            }

            let st = sched[si];
            if st.pass_start {
                model.on_loop_pass(core, st.pass, n)?;
            }
            model.set_loop_pass(st.pass);
            let rec = st.pass * base_recs + (n - 1);
            up(core, model, st.il, n, rec)?;
            if core.layers[st.il].moe {
                if core.batched(st.il, n) {
                    super::moe::moe_rows(core, Some(model), st.il, n)?;
                } else {
                    let did_card = if card && (core.layers[st.il].full_cached || core.bell) {
                        if replay && core.layers[st.il].card == 1 {
                            let key = moe_graph_key(rec, core.in_card_moe, core.bell, total_recs);
                            launch_replayed_vec(core, model, st.il, GraphVecKind::CardMoe, key, |c, m_dyn| {
                                let _ = super::moe::moe_card_with(c, m_dyn, st.il, n)?;
                                Ok(())
                            })?;
                            if core.bell {
                                core.bell_pending = true;
                                super::moe::bell_serve(core)?;
                            }
                            core.stats.gpu_experts += (n * core.n_used) as i64;
                            true
                        } else if super::moe::moe_card_with(core, model, st.il, n)? {
                            if core.bell {
                                super::moe::bell_serve(core)?;
                            }
                            core.stats.gpu_experts += (n * core.n_used) as i64;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !did_card && super::moe::moe(core, Some(model), st.il, n, None::<fn() -> Result<()>>)? {
                        core.moe_add(n)?;
                    }
                }
                tail(core, model, st.il, n, rec)?;
            }
            if st.layer_done {
                model.on_loop_layer_done(core, st.il, st.pass, n)?;
            }
            si += 1;
        }
        model.set_loop_pass(0);
        Ok(())
    })();
    core.bell = false;
    if run_res.is_err() && core.bell_pending {
        super::moe::bell_unwind(core);
    }
    run_res
}

fn clear_eval_picks_chain(mut next: Option<&mut Box<super::PolyEngineImpl>>) {
    while let Some(n) = next {
        n.core.eval_picks = false;
        next = n.core.next.as_mut();
    }
}

/// Evaluate `tokens` from `core.pos`, optionally computing final-token logits or argmax pick.
///
/// Mirrors `Engine::eval` in `src/poly/engine.cpp`.
pub fn eval(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    tokens: &[i32],
    want_logits: bool,
) -> Result<()> {
    let n = tokens.len();
    let picks = core.next.is_none()
        && std::mem::replace(&mut core.eval_picks, false)
        && want_logits
        && n == 1
        && !core.d_picks.is_null();
    if core.next.is_some() && (!want_logits || n != 1) {
        clear_eval_picks_chain(core.next.as_mut());
    }
    let _card = OnCard::new(core.device, core.split)?;
    if n < K_STAGE_ROWS {
        vmm::end_read_with(core, model)?;
    }
    if super::route_trace::enabled() {
        let phase = if n >= K_STAGE_ROWS {
            super::route_trace::PHASE_PREFILL
        } else {
            super::route_trace::PHASE_DECODE
        };
        super::route_trace::set_step(phase, 0);
    }
    run(core, model, tokens)?;
    if n >= K_STAGE_ROWS && core.n_swap > 0 && !core.freeze_experts && !core.all_cached() {
        super::cache::follow(core, 1)?;
    }
    if core.next.is_some() {
        let pos = core.pos;
        let h = pass_rows(core, n)?;
        hand_on(core, pos, n, h)?;
        if let Some(ref mut next) = core.next {
            next.eval(tokens, want_logits)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        core.pos += n as i64;
        core.stats.tokens += n as i64;
        return Ok(());
    }

    if want_logits || core.draft {
        let replay = core.opt.graphs && n == 1 && want_logits && !core.opt.dump;
        let m = if core.draft { n } else { 1 };
        let wide_dh = core.draft && model.draft_hidden_floats(core) != core.n_embd;
        let h = if core.draft && !wide_dh {
            core.hn + (core.n_embd * std::mem::size_of::<f32>()) as u64
        } else {
            core.xn
        };

        let tail_work = |c: &mut EngineCore, m_dyn: &mut dyn ArchModel| -> Result<()> {
            m_dyn.output_rows(c, n - m, m, h)?;
            c.dbg("out_norm", c.n_layer as isize, h, c.n_embd);
            if !want_logits {
                return Ok(());
            }
            let out = c.output;
            let logits = c.logits_dev;
            let h_last = h + ((m - 1) * c.n_embd * std::mem::size_of::<f32>()) as u64;
            c.lin(&out, h_last, logits, 1, 0, 0, false)?;
            m_dyn.finish_logits(c, logits, 1)?;
            if picks {
                check_rc(
                    unsafe {
                        strata_likeliest_rows(
                            logits as *const f32,
                            c.n_vocab as i32,
                            1,
                            c.d_picks,
                            c.st.cast(),
                        )
                    },
                    "strata_likeliest_rows(eval)",
                )?;
                unsafe {
                    memcpy_d2h_async_raw(
                        c.h_picks.cast(),
                        c.d_picks as u64,
                        std::mem::size_of::<StrataLikeliest>(),
                        c.st,
                    )?;
                }
            } else {
                unsafe {
                    memcpy_d2h_async_raw(
                        c.h_logits.cast(),
                        logits,
                        c.n_vocab * std::mem::size_of::<f32>(),
                        c.st,
                    )?;
                }
            }
            Ok(())
        };

        if replay {
            let need = if picks {
                !core.tail_picks.as_ref().is_some_and(|g| core.graph_valid(g))
            } else {
                !core.tail.as_ref().is_some_and(|g| core.graph_valid(g))
            };
            if need {
                let g = super::graph::record_site(core, 6, |c| tail_work(c, model))?;
                if picks {
                    core.tail_picks = Some(g);
                } else {
                    core.tail = Some(g);
                }
            }
            if picks {
                if let Some(ref g) = core.tail_picks {
                    core.launch_graph(g)?;
                }
            } else if let Some(ref g) = core.tail {
                core.launch_graph(g)?;
            }
        } else {
            tail_work(core, model)?;
        }

        if want_logits {
            super::moe::sync_st(core)?;
            core.logits_stale = picks;
            core.last_window_t = 1;
            if super::cache_trace::enabled() {
                super::cache_trace::log_eval_step_and_card_moe(core, n, true);
            }
        } else {
            core.last_window_t = 0;
        }
    } else {
        core.last_window_t = 0;
    }

    if core.draft {
        let first = if core.ahead_pos == core.pos && tokens[0] == core.ahead_tok {
            1
        } else {
            0
        };
        model.draft_rows(core, tokens, first, n)?;
    }
    core.pos += n as i64;
    core.stats.tokens += n as i64;
    if super::route_trace::enabled() {
        super::route_trace::flush();
    }
    Ok(())
}

/// Speculatively evaluate a verification window of `1..=max_window()` tokens.
///
/// Mirrors `Engine::window` in `src/poly/engine.cpp`, including Phase 4.1.1 Fix #4
/// adaptive halves-gate hysteresis (`< 0.20` / `> 0.30`) and `win_gpu0`/`win_cpu0` snapshots.
pub fn window(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    tokens: &[i32],
) -> Result<()> {
    let t = tokens.len();
    let picks =
        core.next.is_none() && std::mem::replace(&mut core.eval_picks, false) && !core.d_picks.is_null();
    if t < 1 || t > core.opt.window.max(0) as usize {
        clear_eval_picks_chain(core.next.as_mut());
        bail!("a window takes 1 to max_window() tokens");
    }
    let _card = OnCard::new(core.device, core.split)?;
    vmm::end_read_with(core, model)?;

    let mut timed = t > 1 && !core.all_cached() && !super::moe::bell_on(core, t);
    let recorded = std::mem::replace(&mut core.recorded, false);
    if timed && !core.freeze_experts {
        let force_halves = if core.opt.halves >= 0 {
            core.opt.halves
        } else {
            core.env_halves
        };
        if force_halves >= 0 {
            core.halves = force_halves != 0;
            timed = false;
        } else {
            if core.win_miss_ema < 0.0 {
                let total_ex = ((core.n_moe * core.n_expert) as i64).max(1);
                core.halves_gated = (core.cached as i64) * 2 >= total_ex;
                core.win_miss_ema = if core.halves_gated { 0.10 } else { 0.50 };
            }
            if core.win_miss_ema < 0.20 {
                core.halves_gated = true;
            } else if core.win_miss_ema > 0.30 {
                core.halves_gated = false;
            }
            if core.halves_gated {
                core.halves = false;
                timed = false;
            } else {
                core.halves = pick_way(core, t);
            }
        }
    }

    let win_gpu0 = core.stats.gpu_experts;
    let win_cpu0 = core.stats.cpu_experts;
    let t0 = Instant::now();
    core.windowed = true;
    core.snap_bits = core.snap_tokens(t);
    core.snap_at = core.snap;
    if super::route_trace::enabled() {
        super::route_trace::set_step(super::route_trace::PHASE_WINDOW, 0);
    }
    let run_res = run(core, model, tokens);
    core.windowed = false;
    core.snap_bits = 0;
    if let Err(err) = run_res {
        clear_eval_picks_chain(core.next.as_mut());
        core.recorded = core.recorded || recorded;
        return Err(err);
    }

    if core.win_miss_ema >= 0.0 {
        let dg = core.stats.gpu_experts - win_gpu0;
        let dc = core.stats.cpu_experts - win_cpu0;
        if dg + dc > 0 {
            core.win_miss_ema = 0.75 * core.win_miss_ema + 0.25 * (dc as f64 / (dg + dc) as f64);
        }
    }
    core.win_tok[..t].copy_from_slice(&tokens[..t]);

    if core.next.is_some() {
        let pos = core.pos;
        let h = pass_rows(core, t)?;
        hand_on(core, pos, t, h)?;
        if timed && !core.recorded && !core.freeze_experts {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            took_way(core, t, ms);
        }
        core.recorded = core.recorded || recorded;
        core.win = t;
        if let Some(ref mut next) = core.next {
            next.window(tokens).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        return Ok(());
    }

    let wide_dh = core.draft && model.draft_hidden_floats(core) != core.n_embd;
    let h = if core.draft && !wide_dh {
        core.hn + (core.n_embd * std::mem::size_of::<f32>()) as u64
    } else {
        core.xn
    };
    model.output_rows(core, 0, t, h)?;
    let out = core.output;
    let wlogits = core.wlogits;
    core.lin(&out, h, wlogits, t, 0, 0, false)?;
    model.finish_logits(core, wlogits, t)?;

    if picks {
        check_rc(
            unsafe {
                strata_likeliest_rows(
                    wlogits as *const f32,
                    core.n_vocab as i32,
                    t as i32,
                    core.d_picks,
                    core.st.cast(),
                )
            },
            "strata_likeliest_rows(window)",
        )?;
        unsafe {
            memcpy_d2h_async_raw(
                core.h_picks.cast(),
                core.d_picks as u64,
                t * std::mem::size_of::<StrataLikeliest>(),
                core.st,
            )?;
        }
    } else {
        unsafe {
            memcpy_d2h_async_raw(
                core.h_wlogits.cast(),
                wlogits,
                t * core.n_vocab * std::mem::size_of::<f32>(),
                core.st,
            )?;
        }
    }
    super::moe::sync_st(core)?;
    core.logits_stale = picks;
    core.last_window_t = t;
    if timed && !core.recorded && !core.freeze_experts {
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        took_way(core, t, ms);
    }
    core.recorded = core.recorded || recorded;
    core.win = t;
    if super::route_trace::enabled() {
        super::route_trace::flush();
    }
    Ok(())
}

/// Commit `n` (`1..=win`) accepted tokens from the most recent `window()` call.
///
/// Mirrors `Engine::keep` in `src/poly/engine.cpp`.
pub fn keep(core: &mut EngineCore, model: &mut dyn ArchModel, n: usize) -> Result<()> {
    if n < 1 || n > core.win {
        bail!("keep takes 1 to the window's tokens");
    }
    let _card = OnCard::new(core.device, core.split)?;
    if n < core.win {
        let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        let left = core.snap_tokens(core.win) & mask;
        let from = (32 - left.leading_zeros()) as usize;
        if left != 0 && core.rec_n > 0 {
            let snap_idx = (left.count_ones() as usize) - 1;
            let src = core.snap + (snap_idx * core.rec_n * std::mem::size_of::<f32>()) as u64;
            unsafe {
                memcpy_d2d_async_raw(
                    core.state,
                    src,
                    core.rec_n * std::mem::size_of::<f32>(),
                    core.st,
                )?;
            }
        }
        if from < n {
            let wt = core.win_tok;
            core.pos += from as i64;
            let r = run(core, model, &wt[from..n]);
            core.pos -= from as i64;
            r?;
        }
    }
    if core.draft {
        let wt = core.win_tok;
        let first = if core.ahead_pos == core.pos && wt[0] == core.ahead_tok {
            1
        } else {
            0
        };
        model.draft_rows(core, &wt[..n], first, n)?;
    }
    if let Some(ref mut next) = core.next {
        next.keep(n).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    core.pos += n as i64;
    core.stats.tokens += n as i64;
    core.win = 0;
    Ok(())
}

/// Advance one token per sequence across `seqs.len()` sequences (`Engine::step`).
pub fn step(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    seqs: &[i32],
    tokens: &[i32],
) -> Result<()> {
    let n = tokens.len();
    let n_seqs = core.seqs.len();
    if n < 1 || n > core.rows.min(n_seqs) || seqs.len() != n {
        bail!("step takes 1 to sequences() tokens");
    }
    let _card = OnCard::new(core.device, core.split)?;
    vmm::end_read_with(core, model)?;
    let home = core.bound;
    let mut at = vec![0i64; n];
    for i in 0..n {
        if seqs[i] < 0 || (seqs[i] as usize) >= n_seqs || seqs[..i].contains(&seqs[i]) {
            bail!("step: no such sequence, or one twice");
        }
        state::hold(core, model, seqs[i] as usize)?;
        if core.pos + 1 > core.opt.max_context as i64 {
            bail!("the context is full ({} tokens)", core.opt.max_context);
        }
        vmm::cover(core, core.pos + 1)?;
        at[i] = core.pos;
    }

    super::moe::sync_st(core)?;
    if core.n_swap > 0 {
        super::cache::follow_ex(core, n as i32, true)?;
    }
    core.tok = tokens.as_ptr();
    core.windowed = false;
    core.snap_bits = 0;

    let e_row = core.n_embd;
    let streams = model.streams().max(1);
    core.streams_count = streams;
    let r_row = streams * e_row;
    let scale = model.embed_scale();

    if core.pass != 0 {
        let src = core.pass as *const f32;
        unsafe {
            std::ptr::copy_nonoverlapping(src, core.h_r, n * r_row);
        }
    }
    for i in 0..n {
        state::hold(core, model, seqs[i] as usize)?;
        unsafe {
            if core.pass == 0 {
                let r = core.h_r.add(i * r_row);
                let is_img = core.input(tokens[i], at[i], r)?;
                if !is_img && scale != 1.0 {
                    for k in 0..e_row {
                        *r.add(k) *= scale;
                    }
                }
                for h in 1..streams {
                    std::ptr::copy_nonoverlapping(r, r.add(h * e_row), e_row);
                }
            }
            *core.h_at.add(2 * i) = at[i];
            *core.h_at.add(2 * i + 1) = model.turn(core, at[i]);
        }
    }
    check_rc(
        unsafe {
            strata_copy2(
                core.h_r.cast::<c_void>(),
                core.r as *mut c_void,
                (n * r_row) as i32,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                core.st.cast(),
            )
        },
        "strata_copy2(step r)",
    )?;
    check_rc(
        unsafe {
            strata_copy2(
                core.h_at.cast::<c_void>(),
                core.at_dev as *mut c_void,
                (n * 2 * (std::mem::size_of::<i64>() / 4)) as i32,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                core.st.cast(),
            )
        },
        "strata_copy2(step at)",
    )?;

    let wn = core.opt.window.max(0) as usize;
    let recs = 3 * wn + core.opt.batch.max(0) as usize + 1;
    let rec = n - 1;
    let replay = core.opt.graphs && !core.opt.dump;
    let card = n < K_STAGE_ROWS && super::moe::card_moe(core, n)?;
    core.bell = card && super::moe::bell_on(core, n);
    core.bell_counts |= core.bell;
    let batch_heads = model.batch_heads();
    let rows_vec: Option<Vec<Row>> = if batch_heads {
        Some(
            (0..n)
                .map(|i| Row {
                    seq: seqs[i] as usize,
                    pos: at[i],
                })
                .collect(),
        )
    } else {
        None
    };

    let step_replay = replay && !model.has_loop();

    let step_layer = |core: &mut EngineCore, model: &mut dyn ArchModel, il: usize| -> Result<()> {
        if batch_heads {
            let keep_pos = core.pos;
            let mut key = Vec::with_capacity(1 + 2 * n);
            key.push(n as i32);
            for i in 0..n {
                core.pos = at[i];
                key.push(seqs[i]);
                key.push(model.head_key(core, il, 1) as i32);
            }
            core.pos = keep_pos;
            core.rows_of = rows_vec.clone();
            let res: Result<()> = if step_replay && core.layers[il].fixed {
                if !core.layers[il]
                    .rows_heads
                    .get(&key)
                    .is_some_and(|g| core.graph_valid(g))
                {
                    let g = super::graph::record_site(core, 7, |c| model.layer_head(c, il, n))?;
                    core.layers[il].rows_heads.insert(key.clone(), g);
                }
                if let Some(g) = core.layers[il].rows_heads.get(&key) {
                    core.launch_graph(g)
                } else {
                    Ok(())
                }
            } else {
                model.layer_head(core, il, n)
            };
            core.rows_of = None;
            res?;
        } else {
            for i in 0..n {
                state::hold(core, model, seqs[i] as usize)?;
                model.shift_rows(core, i as isize);
                core.pos = at[i];
                let head = model.head_key(core, il, 1) * recs + 3 * wn + i;
                let fixed = core.layers[il].fixed;
                let res = if step_replay && fixed {
                    launch_replayed_vec(core, model, il, GraphVecKind::Heads, head, |c, m_dyn| {
                        m_dyn.layer_head(c, il, 1)
                    })
                } else {
                    model.layer_head(core, il, 1)
                };
                model.shift_rows(core, -(i as isize));
                core.pos = at[i];
                res?;
            }
        }

        if !core.layers[il].moe {
            return Ok(());
        }
        if core.batched(il, n) {
            core.in_card_moe = false;
            super::moe::moe_rows(core, Some(model), il, n)?;
        } else {
            // SAFETY: `core.st` is a live CUDA stream and `core.current_ev()` is initialized in `load()`.
        unsafe { core.current_ev().record_raw(core.st)? };
            let l = &core.layers[il];
            let will_card = unsafe {
                card && (l.full_cached || core.bell)
                    && l.card != 0
                    && crate::kernels::strata_native_mmvq_ids_supported(l.gu_type as i32) != 0
                    && crate::kernels::strata_native_mmvq_ids_supported(l.d_type as i32) != 0
            };
            core.in_card_moe = will_card;
            if step_replay {
                let key = moe_graph_key(rec, core.in_card_moe, core.bell, recs);
                launch_replayed_vec(core, model, il, GraphVecKind::Shared, key, |c, m_dyn| {
                    m_dyn.moe_shared(c, il, n)
                })?;
            } else {
                model.moe_shared(core, il, n)?;
            }
            if card && (core.layers[il].full_cached || core.bell) && core.layers[il].card == 1 && step_replay {
                let key = moe_graph_key(rec, core.in_card_moe, core.bell, recs);
                launch_replayed_vec(core, model, il, GraphVecKind::CardMoe, key, |c, m_dyn| {
                    let _ = super::moe::moe_card_with(c, m_dyn, il, n)?;
                    Ok(())
                })?;
                if core.bell {
                    core.bell_pending = true;
                    super::moe::bell_serve(core)?;
                }
                core.stats.gpu_experts += (n * core.n_used) as i64;
            } else if card
                && (core.layers[il].full_cached || core.bell)
                && super::moe::moe_card_with(core, model, il, n)?
            {
                if core.bell {
                    super::moe::bell_serve(core)?;
                }
                core.stats.gpu_experts += (n * core.n_used) as i64;
            } else {
                core.in_card_moe = false;
                if super::moe::moe(core, Some(model), il, n, None::<fn() -> Result<()>>)? {
                    core.moe_add(n)?;
                }
            }
        }
        let fixed = core.layers[il].fixed;
        let tail_res = if step_replay && fixed {
            let key = moe_graph_key(rec, core.in_card_moe, core.bell, recs);
            launch_replayed_vec(core, model, il, GraphVecKind::Tail, key, |c, m_dyn| {
                m_dyn.layer_tail(c, il, n)
            })
        } else {
            model.layer_tail(core, il, n)
        };
        core.in_card_moe = false;
        tail_res
    };

    let step_res: Result<()> = (|| -> Result<()> {
        if !model.has_loop() {
            for il in core.lo..core.hi {
                step_layer(core, model, il)?;
            }
        } else {
            let cs = model.loop_start();
            let ce = model.loop_end();
            let np = model.loop_passes();
            model.set_loop_pass(0);
            for il in core.lo..cs {
                step_layer(core, model, il)?;
            }
            for p in 0..np {
                model.on_loop_pass(core, p, n)?;
                model.set_loop_pass(p);
                for il in cs..ce {
                    step_layer(core, model, il)?;
                    model.on_loop_layer_done(core, il, p, n)?;
                }
            }
            model.set_loop_pass(0);
            for il in ce..core.hi {
                step_layer(core, model, il)?;
            }
        }
        Ok(())
    })();
    core.bell = false;
    if step_res.is_err() && core.bell_pending {
        super::moe::bell_unwind(core);
    }
    step_res?;

    if core.next.is_some() {
        let h = pass_rows(core, n)?;
        unsafe {
            memcpy_d2h_async_raw(
                h.cast(),
                core.r,
                n * r_row * std::mem::size_of::<f32>(),
                core.st,
            )?;
        }
        super::moe::sync_st(core)?;
        if let Some(ref mut next) = core.next {
            next.core.pass = h as u64;
            next.step(seqs, tokens).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
    } else {
        model.output_rows(core, 0, n, core.xn)?;
        let out = core.output;
        let xn = core.xn;
        let wlogits = core.wlogits;
        core.lin(&out, xn, wlogits, n, 0, 0, false)?;
        model.finish_logits(core, wlogits, n)?;
        unsafe {
            memcpy_d2h_async_raw(
                core.h_wlogits.cast(),
                wlogits,
                n * core.n_vocab * std::mem::size_of::<f32>(),
                core.st,
            )?;
        }
        super::moe::sync_st(core)?;
        core.logits_stale = false;
        core.last_window_t = n;
    }

    for i in 0..n {
        state::hold(core, model, seqs[i] as usize)?;
        core.pos = at[i] + 1;
        core.ahead_pos = -1;
    }
    state::hold(core, model, home)?;
    core.stats.tokens += n as i64;
    Ok(())
}
