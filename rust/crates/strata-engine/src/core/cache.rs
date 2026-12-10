//! Expert cache allocation, dynamic swap follower thread, grow/shrink, and VRAM minding (M2.1b).

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use strata_cuda::runtime::{
    free, mem_get_info, memcpy_d2d_async_raw, memcpy_d2h_async_raw, memcpy_h2d_async_raw,
    memset_async_raw, set_device, stream_create_nonblocking, stream_synchronize, CudaEvent,
    CudaStreamRaw, OnCard,
};
use strata_cuda::{ram_available, stage_copy_streaming};

use crate::kernels::strata_ggml_type_size;

use super::{
    vmm, EngineCore, SwapPick, SwapSlot, K_ARENA_PIECE, K_SWAP_HALF, K_SWAP_MIN, K_TAIL_BYTES,
    SWAP_ASKED, SWAP_FREE, SWAP_SENT,
};

#[inline]
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

#[inline]
fn lcm(a: usize, b: usize) -> usize {
    (a / gcd(a, b)) * b
}

pub fn cap_vram_info(vram_cap_mib: i32, free_b: &mut usize, total_b: &mut usize) {
    if vram_cap_mib < 0 {
        return;
    }
    let cap_b = (vram_cap_mib as usize) << 20;
    let used_b = total_b.saturating_sub(*free_b);
    *total_b = (*total_b).min(cap_b);
    *free_b = (*free_b).min(cap_b.saturating_sub(used_b));
}

pub fn default_reserve_mib(total_b: usize, ram_tight: bool) -> i32 {
    if ram_tight {
        (total_b >> 24).clamp(512, 1024) as i32
    } else {
        (total_b >> 25).clamp(256, 768) as i32
    }
}

pub fn read_profile(path: &str, n_layer: usize, n_expert: usize, out: &mut Vec<i64>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    *out = vec![0; n_layer * n_expert];
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        if let (Ok(il), Ok(e), Ok(n)) = (a.parse::<usize>(), b.parse::<usize>(), c.parse::<i64>())
        {
            if il < n_layer && e < n_expert && n > 0 {
                out[il * n_expert + e] = n;
            }
        }
    }
}

fn check_swap_error(core: &EngineCore) -> Result<()> {
    if core.swap_error.load(Ordering::Acquire) {
        let msg = core
            .swap_err_msg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| "unknown follower thread error".to_string());
        bail!("expert upload: {msg}");
    }
    Ok(())
}

pub fn fill_expert_cache(core: &mut EngineCore) -> Result<()> {
    if !core.opt.gpu_experts || core.n_moe == 0 {
        return Ok(());
    }
    let (mut free_b, mut total_b) = mem_get_info()?;
    cap_vram_info(core.opt.vram_cap_mib, &mut free_b, &mut total_b);
    let ram = ram_available() as usize;
    let files = (core.gg.total_bytes() + core.dg.as_ref().map_or(0, |d| d.total_bytes())) as usize;
    core.ram_tight = ram > 0 && files + (4usize << 30) > ram;
    core.reserve_mib = if core.opt.vram_reserve_mib >= 0 {
        core.opt.vram_reserve_mib.max(256)
    } else {
        default_reserve_mib(total_b, core.ram_tight)
    };
    let reserve = (core.reserve_mib as usize) << 20;
    if free_b <= reserve {
        return Ok(());
    }

    #[derive(Clone, Copy)]
    struct Cand {
        il: usize,
        e: usize,
        bytes: usize,
        value: f64,
    }

    let (has_loop, loop_start, loop_end, loop_passes) = core.loop_meta;
    let mut cands: Vec<Cand> = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut all = 0usize;
    let mut mtp_bytes = 0usize;

    for il in 0..core.layers.len() {
        let l = &mut core.layers[il];
        if !l.moe
            || unsafe { crate::kernels::strata_native_mmvq_supported(l.gu_type as i32) == 0 }
            || unsafe { crate::kernels::strata_native_mmvq_supported(l.d_type as i32) == 0 }
        {
            continue;
        }
        let gu_sz = unsafe { strata_ggml_type_size(l.gu_type as i32) }.max(1);
        let d_sz = unsafe { strata_ggml_type_size(l.d_type as i32) }.max(1);
        let unit = lcm(lcm(gu_sz, d_sz), 8);
        let bytes = (2 * l.gu_bytes + l.d_bytes + K_TAIL_BYTES + unit - 1) / unit * unit;
        l.slot_bytes = bytes;
        if core.draft && il == core.n_layer {
            mtp_bytes = core.n_expert * bytes;
        }
        let trade = if let Some(pos) = sizes.iter().position(|&s| s == bytes) {
            pos
        } else {
            sizes.push(bytes);
            sizes.len() - 1
        };
        l.trade = trade as i32;
        core.slot_max = core.slot_max.max(bytes);
        let loop_w = if has_loop && il >= loop_start && il < loop_end {
            loop_passes as f64
        } else {
            1.0
        };
        for e in 0..core.n_expert {
            let i = il * core.n_expert + e;
            let prior = core.prior_counts.get(i).copied().unwrap_or(0);
            let used = (prior + core.use_counts[i]) as f64;
            let cold = if has_loop { loop_w } else { 0.0 };
            let eff = if used > 0.0 { used } else { cold };
            cands.push(Cand {
                il,
                e,
                bytes,
                value: eff / (bytes as f64),
            });
            all += bytes;
        }
    }

    cands.sort_by(|a, b| {
        if a.value != b.value {
            b.value.total_cmp(&a.value)
        } else {
            a.e.cmp(&b.e)
        }
    });

    core.n_trade = sizes.len();
    let most = if core.vmm {
        all.min(total_b)
    } else if core.full_bytes > 0 {
        core.full_bytes
    } else {
        all
    };
    let cap_bound = if core.arena.base != 0 {
        core.arena.reserved.saturating_sub(256)
    } else {
        most
    };
    let mut arena = all.min(free_b - reserve).min(cap_bound);
    if arena == 0 {
        return Ok(());
    }
    if core.vmm {
        if core.arena.base == 0 {
            vmm::vmm_reserve(&mut core.arena, most + 256)?;
        }
        if vmm::vmm_map(&mut core.arena, arena + 256, K_ARENA_PIECE, "the expert cache").is_err() {
            arena = core.arena.mapped.saturating_sub(256);
            if arena == 0 {
                return Ok(());
            }
        }
        core.exp = core.arena.base;
        core.budget = free_b - reserve + vmm::other_rows(core);
        for k in &core.kv {
            core.budget += k.vmm.mapped;
        }
    } else {
        core.exp = core.dmalloc(arena + 256, "the expert cache")?;
    }
    core.zero_vram(core.exp, arena + 256)?;

    // Phase 4.1.1 Fix #2: Pin MTP draft layer at offset 0 of `exp_` when arena >= 2 * mtp_bytes.
    let mut taken: Vec<Cand> = Vec::new();
    let mut room = arena;
    let pin_mtp = core.draft && mtp_bytes > 0 && arena >= 2 * mtp_bytes;
    if pin_mtp {
        for &c in &cands {
            if c.il != core.n_layer || c.bytes > room {
                continue;
            }
            room -= c.bytes;
            taken.push(c);
        }
    }
    for &c in &cands {
        if pin_mtp && c.il == core.n_layer {
            continue;
        }
        if c.bytes > room {
            continue;
        }
        room -= c.bytes;
        taken.push(c);
    }

    let draft = core.draft;
    let n_layer = core.n_layer;
    taken.sort_unstable_by(|a, b| {
        let am = draft && a.il == n_layer;
        let bm = draft && b.il == n_layer;
        if am != bm {
            return bm.cmp(&am);
        }
        a.il.cmp(&b.il).then_with(|| a.e.cmp(&b.e))
    });

    core.slots.invalidate_all();
    for c in taken {
        let s = core.exp + core.exp_at as u64;
        core.exp_at += c.bytes;
        let e = c.e;
        let (exp_gate, exp_up, exp_down, gu_stride, gu_bytes, d_bytes) = {
            let l = &core.layers[c.il];
            (
                l.exp_gate,
                l.exp_up,
                l.exp_down,
                l.gu_stride,
                l.gu_bytes,
                l.d_bytes,
            )
        };
        unsafe {
            core.h2d(s, exp_gate.add(e * gu_stride), gu_bytes)?;
            core.h2d(s + gu_bytes as u64, exp_up.add(e * gu_stride), gu_bytes)?;
            core.h2d(s + (2 * gu_bytes) as u64, exp_down.add(e * d_bytes), d_bytes)?;
        }
        core.layers[c.il].slot[e] = s;
        core.cached += 1;
    }

    if core.full_bytes == 0 {
        core.full_bytes = arena;
        core.full_cached = core.cached;
    }
    super::cache_trace::log_fill(core, free_b, reserve);
    Ok(())
}

#[derive(Clone, Copy)]
struct FollowerLayer {
    exp_gate: usize,
    exp_up: usize,
    exp_down: usize,
    gu_bytes: usize,
    d_bytes: usize,
    gu_stride: usize,
}

struct FollowerCtx {
    device: i32,
    swap_st: usize,
    stream_stage: bool,
    layers: Vec<FollowerLayer>,
    slots: Arc<Vec<SwapSlot>>,
    swap_m: Arc<Mutex<bool>>,
    swap_cv: Arc<Condvar>,
    swap_quit: Arc<AtomicBool>,
    swap_error: Arc<AtomicBool>,
    swap_err_msg: Arc<Mutex<Option<String>>>,
}

struct FollowerPanicGuard {
    clean: bool,
    swap_error: Arc<AtomicBool>,
    swap_err_msg: Arc<Mutex<Option<String>>>,
}

impl Drop for FollowerPanicGuard {
    fn drop(&mut self) {
        if !self.clean {
            let mut msg = self.swap_err_msg.lock().unwrap_or_else(|e| e.into_inner());
            if msg.is_none() {
                *msg = Some("follower thread exited unexpectedly".to_string());
            }
            self.swap_error.store(true, Ordering::Release);
        }
    }
}

fn find_asked_slot(slots: &[SwapSlot]) -> Option<&SwapSlot> {
    slots
        .iter()
        .find(|s| s.at.load(Ordering::Acquire) == SWAP_ASKED)
}

fn follow_loop(ctx: FollowerCtx) {
    let mut guard = FollowerPanicGuard {
        clean: false,
        swap_error: Arc::clone(&ctx.swap_error),
        swap_err_msg: Arc::clone(&ctx.swap_err_msg),
    };

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        set_device(ctx.device)?;
        let swap_st = ctx.swap_st as CudaStreamRaw;
        let mut lk = ctx.swap_m.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            while !ctx.swap_quit.load(Ordering::Acquire) && find_asked_slot(&ctx.slots).is_none() {
                lk = ctx.swap_cv.wait(lk).unwrap_or_else(|e| e.into_inner());
            }
            if ctx.swap_quit.load(Ordering::Acquire) {
                return Ok(());
            }
            let Some(s) = find_asked_slot(&ctx.slots) else {
                continue;
            };
            let il = s.il.load(Ordering::Relaxed);
            let e = s.e.load(Ordering::Relaxed);
            let dst_slot = s.slot.load(Ordering::Relaxed);
            let pinned = s.pinned;
            let done = &s.done;
            drop(lk);

            let l = ctx.layers[il];
            let gu = l.gu_bytes;
            // SAFETY: `g_src`/`u_src`/`d_src` point into immutable GGUF mmap and `pinned` is exclusively owned while `at == SWAP_ASKED`.
            unsafe {
                let g_src = (l.exp_gate as *const u8).add(e * l.gu_stride);
                let u_src = (l.exp_up as *const u8).add(e * l.gu_stride);
                let d_src = (l.exp_down as *const u8).add(e * l.d_bytes);
                if ctx.stream_stage {
                    stage_copy_streaming(pinned, g_src, gu);
                    stage_copy_streaming(pinned.add(gu), u_src, gu);
                    stage_copy_streaming(pinned.add(2 * gu), d_src, l.d_bytes);
                } else {
                    std::ptr::copy_nonoverlapping(g_src, pinned, gu);
                    std::ptr::copy_nonoverlapping(u_src, pinned.add(gu), gu);
                    std::ptr::copy_nonoverlapping(d_src, pinned.add(2 * gu), l.d_bytes);
                }
                memcpy_h2d_async_raw(dst_slot, pinned, 2 * gu + l.d_bytes, swap_st)?;
            }
            // SAFETY: `swap_st` is a live CUDA stream owned by the coordinator until follower joins.
            unsafe { done.record_raw(swap_st)? };
            s.at.store(SWAP_SENT, Ordering::Release);
            lk = ctx.swap_m.lock().unwrap_or_else(|e| e.into_inner());
        }
    }));

    match res {
        Ok(Ok(())) => {
            guard.clean = true;
        }
        Ok(Err(e)) => {
            let mut msg = ctx.swap_err_msg.lock().unwrap_or_else(|e| e.into_inner());
            *msg = Some(e.to_string());
            ctx.swap_error.store(true, Ordering::Release);
            guard.clean = true;
        }
        Err(_) => {
            let mut msg = ctx.swap_err_msg.lock().unwrap_or_else(|e| e.into_inner());
            *msg = Some("panic in follower thread".to_string());
            ctx.swap_error.store(true, Ordering::Release);
            guard.clean = true;
        }
    }
}

pub fn start_swaps(core: &mut EngineCore) -> Result<()> {
    if !core.swap_slots.is_empty() || core.cached == 0 || core.opt.expert_swaps <= 0 {
        return Ok(());
    }
    let up = stream_create_nonblocking()?;
    core.swap_st = up;
    let count = core.opt.expert_swaps as usize;
    let mut slots = Vec::with_capacity(count);
    for _ in 0..count {
        let s = SwapSlot::default();
        let pinned = core.hmalloc(core.slot_max, "pinned memory")?;
        let done = CudaEvent::new_disable_timing()?;
        slots.push(SwapSlot {
            pinned,
            done,
            ..s
        });
    }
    let slots = Arc::new(slots);
    core.n_swap = count;
    core.swap_slots = Arc::clone(&slots);
    core.recent = vec![0.0; core.use_counts.len()];
    core.coming = vec![0; core.use_counts.len()];
    core.swap_quit.store(false, Ordering::Release);
    core.swap_error.store(false, Ordering::Release);
    *core
        .swap_err_msg
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;

    let flayers: Vec<FollowerLayer> = core
        .layers
        .iter()
        .map(|l| FollowerLayer {
            exp_gate: l.exp_gate as usize,
            exp_up: l.exp_up as usize,
            exp_down: l.exp_down as usize,
            gu_bytes: l.gu_bytes,
            d_bytes: l.d_bytes,
            gu_stride: l.gu_stride,
        })
        .collect();
    let ctx = FollowerCtx {
        device: core.device,
        swap_st: up as usize,
        stream_stage: core.stream_stage_on(),
        layers: flayers,
        slots,
        swap_m: Arc::clone(&core.swap_m),
        swap_cv: Arc::clone(&core.swap_cv),
        swap_quit: Arc::clone(&core.swap_quit),
        swap_error: Arc::clone(&core.swap_error),
        swap_err_msg: Arc::clone(&core.swap_err_msg),
    };
    core.follower = Some(std::thread::spawn(move || follow_loop(ctx)));
    Ok(())
}

pub fn settle_swaps(core: &mut EngineCore) -> Result<()> {
    if core.n_swap == 0 {
        return Ok(());
    }
    for j in 0..core.n_swap {
        while core.swap_slots[j].at.load(Ordering::Acquire) == SWAP_ASKED {
            check_swap_error(core)?;
            std::thread::yield_now();
        }
    }
    check_swap_error(core)?;
    if !core.swap_st.is_null() {
        unsafe { stream_synchronize(core.swap_st)? };
    }
    follow(core, 0)
}

pub fn follow(core: &mut EngineCore, written: i32) -> Result<()> {
    follow_ex(core, written, false)
}

pub fn follow_ex(core: &mut EngineCore, written: i32, st_idle: bool) -> Result<()> {
    check_swap_error(core)?;
    if core.freeze_experts {
        return Ok(());
    }
    let ne = core.n_expert;
    if core.bell_counts && core.d_use != 0 {
        core.bell_counts = false;
        let count = core.layers.len() * ne;
        core.h_use.resize(count, 0);
        unsafe {
            memcpy_d2h_async_raw(
                core.h_use.as_mut_ptr().cast(),
                core.d_use,
                count * std::mem::size_of::<i32>(),
                core.st,
            )?;
        }
        super::moe::sync_st(core)?;
        unsafe {
            memset_async_raw(
                core.d_use,
                0,
                count * std::mem::size_of::<i32>(),
                core.st,
            )?;
        }
        let mut nz = 0usize;
        for i in 0..count {
            let u = core.h_use[i];
            if u == 0 {
                continue;
            }
            nz += 1;
            if i < core.use_counts.len() {
                core.use_counts[i] += u as i64;
            }
            if core.n_swap > 0 && i < core.recent.len() {
                core.recent[i] += u as f32;
            }
        }
        if super::cache_trace::enabled() {
            let hh = super::cache_trace::hash_i32(&core.h_use[..count]);
            super::cache_trace::log_line(&format!(
                "BELL_DRAIN pos={} written={written} nz={nz} h_use_hash={hh:016x}",
                core.pos
            ));
        }
    }
    let mut n_free = 0usize;
    for j in 0..core.n_swap {
        let s = &core.swap_slots[j];
        if s.at.load(Ordering::Acquire) == SWAP_SENT {
            let arrived = s.done.query()?;
            if !arrived {
                continue;
            }
            let il = s.il.load(Ordering::Relaxed);
            let e = s.e.load(Ordering::Relaxed);
            let slot = s.slot.load(Ordering::Relaxed);
            core.layers[il].slot[e] = slot;
            core.slots.invalidate_layer(il);
            core.coming[il * ne + e] = 0;
            s.at.store(SWAP_FREE, Ordering::Release);
            core.stats.swapped_experts += 1;
            core.staged_il = -1;
            if super::cache_trace::enabled() {
                super::cache_trace::log_line(&format!(
                    "SWAP_ARRIVE pos={} written={written} slot_j={j} in={il}:{e} off={}",
                    core.pos,
                    slot - core.exp
                ));
            }
        }
        if s.at.load(Ordering::Acquire) == SWAP_FREE {
            n_free += 1;
        }
    }
    if written <= 0 {
        return Ok(());
    }
    let keep = (-(written as f32) / K_SWAP_HALF).exp2();
    for r in &mut core.recent {
        *r *= keep;
    }
    if super::cache_trace::enabled() {
        let uh = super::cache_trace::hash_i64(&core.use_counts);
        let rh = super::cache_trace::hash_f32(&core.recent);
        let sh = super::cache_trace::hash_slots(&core.layers, core.n_expert, core.exp);
        super::cache_trace::log_line(&format!(
            "FOLLOW_STATE pos={} written={written} n_free={n_free} cached={} swapped={} use_hash={uh:016x} recent_hash={rh:016x} slots_hash={sh:016x}",
            core.pos, core.cached, core.stats.swapped_experts
        ));
    }
    if n_free == 0 {
        return Ok(());
    }

    let most = n_free;
    core.in_resize_picks();
    let total_picks = core.n_trade * most;
    core.swap_in.clear();
    core.swap_in.resize(total_picks, SwapPick::default());
    core.swap_out.clear();
    core.swap_out.resize(total_picks, SwapPick::default());

    let more = |a: &SwapPick, b: &SwapPick| -> bool {
        if a.recent != b.recent {
            a.recent > b.recent
        } else {
            a.prior > b.prior
        }
    };
    let less = |a: &SwapPick, b: &SwapPick| -> bool {
        if a.recent != b.recent {
            a.recent < b.recent
        } else {
            a.prior < b.prior
        }
    };

    fn put(
        list: &mut [SwapPick],
        most: usize,
        p: SwapPick,
        before: fn(&SwapPick, &SwapPick) -> bool,
    ) {
        if list[most - 1].il >= 0 && !before(&p, &list[most - 1]) {
            return;
        }
        let mut at = most - 1;
        while at > 0 && (list[at - 1].il < 0 || before(&p, &list[at - 1])) {
            list[at] = list[at - 1];
            at -= 1;
        }
        list[at] = p;
    }

    for il in 0..core.layers.len() {
        let l = &core.layers[il];
        if l.trade < 0 {
            continue;
        }
        let trade = l.trade as usize;
        // Phase 4.1.1 Fix #2: keep_full protects fully-cached GPU-routable layers (including il == n_layer_).
        let keep_full = l.moe
            && l.card != 0
            && !l.slot.is_empty()
            && l.slot.iter().all(|&p| p != 0);
        for e in 0..ne {
            let i = il * ne + e;
            let r = core.recent[i];
            let p = core.prior_counts.get(i).copied().unwrap_or(0);
            if l.slot[e] != 0 {
                if !keep_full {
                    put(
                        &mut core.swap_out[trade * most..(trade + 1) * most],
                        most,
                        SwapPick {
                            il: il as isize,
                            e,
                            recent: r,
                            prior: p,
                        },
                        less,
                    );
                }
            } else if r >= K_SWAP_MIN && core.coming[i] == 0 {
                put(
                    &mut core.swap_in[trade * most..(trade + 1) * most],
                    most,
                    SwapPick {
                        il: il as isize,
                        e,
                        recent: r,
                        prior: p,
                    },
                    more,
                );
            }
        }
    }

    core.trade_at.clear();
    core.trade_at.resize(core.n_trade, 0);
    let mut asked = false;
    let mut synced_st = st_idle;
    while n_free > 0 {
        let mut best: isize = -1;
        let mut gain = 0.0f32;
        for c in 0..core.n_trade {
            if core.trade_at[c] >= most {
                continue;
            }
            let k = c * most + core.trade_at[c];
            let pin = core.swap_in[k];
            let pout = core.swap_out[k];
            if pin.il < 0 || pout.il < 0 || pin.recent < 2.0 * pout.recent + K_SWAP_MIN {
                continue;
            }
            if best < 0 || pin.recent - pout.recent > gain {
                best = c as isize;
                gain = pin.recent - pout.recent;
            }
        }
        if best < 0 {
            break;
        }
        // Wave 1 Audit Condition #3: synchronize st_ before handing any evicted slot to swap_st_.
        if !synced_st && !core.st.is_null() {
            unsafe { stream_synchronize(core.st)? };
            synced_st = true;
        }

        let b = best as usize;
        let k = b * most + core.trade_at[b];
        core.trade_at[b] += 1;
        let pin = core.swap_in[k];
        let pout = core.swap_out[k];
        let mut slot_idx = None;
        for j in 0..core.n_swap {
            if core.swap_slots[j].at.load(Ordering::Acquire) == SWAP_FREE {
                slot_idx = Some(j);
                break;
            }
        }
        let Some(sj) = slot_idx else {
            break;
        };
        let given = core.layers[pout.il as usize].slot[pout.e];
        core.layers[pout.il as usize].slot[pout.e] = 0;
        core.slots.invalidate_layer(pout.il as usize);
        core.staged_il = -1;
        core.coming[pin.il as usize * ne + pin.e] = 1;

        let s = &core.swap_slots[sj];
        s.il.store(pin.il as usize, Ordering::Relaxed);
        s.e.store(pin.e, Ordering::Relaxed);
        s.slot.store(given, Ordering::Relaxed);
        s.at.store(SWAP_ASKED, Ordering::Release);
        if super::cache_trace::enabled() {
            super::cache_trace::log_line(&format!(
                "SWAP_ASK pos={} written={written} slot_j={sj} in={}:{}:{:08x}:{} out={}:{}:{:08x}:{} off={}",
                core.pos,
                pin.il,
                pin.e,
                pin.recent.to_bits(),
                pin.prior,
                pout.il,
                pout.e,
                pout.recent.to_bits(),
                pout.prior,
                given - core.exp
            ));
        }
        asked = true;
        n_free -= 1;
    }

    if asked {
        // Wave 1 Audit Condition #2: lock/unlock swap_m_ before notify_one() to prevent lost wakeups.
        {
            let mut g = core.swap_m.lock().unwrap_or_else(|e| e.into_inner());
            *g = true;
        }
        core.swap_cv.notify_one();
    }
    Ok(())
}

impl EngineCore {
    #[inline]
    fn in_resize_picks(&mut self) {}
}

fn msvc_insertion_sort<T: Copy, F: Fn(&T, &T) -> bool>(s: &mut [T], lt: &F) {
    if s.len() <= 1 {
        return;
    }
    for mid in 1..s.len() {
        let val = s[mid];
        if lt(&val, &s[0]) {
            s.copy_within(0..mid, 1);
            s[0] = val;
        } else {
            let mut hole = mid;
            while lt(&val, &s[hole - 1]) {
                s[hole] = s[hole - 1];
                hole -= 1;
            }
            s[hole] = val;
        }
    }
}

#[inline]
fn msvc_med3<T, F: Fn(&T, &T) -> bool>(s: &mut [T], a: usize, b: usize, c: usize, lt: &F) {
    if lt(&s[b], &s[a]) {
        s.swap(b, a);
    }
    if lt(&s[c], &s[b]) {
        s.swap(c, b);
        if lt(&s[b], &s[a]) {
            s.swap(b, a);
        }
    }
}

fn msvc_guess_median<T, F: Fn(&T, &T) -> bool>(
    s: &mut [T],
    first: usize,
    mid: usize,
    last_incl: usize,
    lt: &F,
) {
    let count = last_incl - first;
    if count > 40 {
        let step = (count + 1) >> 3;
        let two_step = step << 1;
        msvc_med3(s, first, first + step, first + two_step, lt);
        msvc_med3(s, mid - step, mid, mid + step, lt);
        msvc_med3(s, last_incl - two_step, last_incl - step, last_incl, lt);
        msvc_med3(s, first + step, mid, last_incl - step, lt);
    } else {
        msvc_med3(s, first, mid, last_incl, lt);
    }
}

fn msvc_partition<T, F: Fn(&T, &T) -> bool>(
    s: &mut [T],
    first: usize,
    last: usize,
    lt: &F,
) -> (usize, usize) {
    let mid = first + ((last - first) >> 1);
    msvc_guess_median(s, first, mid, last - 1, lt);
    let mut pfirst = mid;
    let mut plast = pfirst + 1;

    while first < pfirst && !lt(&s[pfirst - 1], &s[pfirst]) && !lt(&s[pfirst], &s[pfirst - 1]) {
        pfirst -= 1;
    }
    while plast < last && !lt(&s[plast], &s[pfirst]) && !lt(&s[pfirst], &s[plast]) {
        plast += 1;
    }

    let mut gfirst = plast;
    let mut glast = pfirst;

    loop {
        while gfirst < last {
            if lt(&s[pfirst], &s[gfirst]) {
                gfirst += 1;
                continue;
            } else if lt(&s[gfirst], &s[pfirst]) {
                break;
            } else if plast != gfirst {
                s.swap(plast, gfirst);
                plast += 1;
                gfirst += 1;
            } else {
                plast += 1;
                gfirst += 1;
            }
        }

        while first < glast {
            let glast_prev = glast - 1;
            if lt(&s[glast_prev], &s[pfirst]) {
                glast -= 1;
                continue;
            } else if lt(&s[pfirst], &s[glast_prev]) {
                break;
            } else {
                pfirst -= 1;
                if pfirst != glast_prev {
                    s.swap(pfirst, glast_prev);
                }
                glast -= 1;
            }
        }

        if glast == first && gfirst == last {
            return (pfirst, plast);
        }

        if glast == first {
            if plast != gfirst {
                s.swap(pfirst, plast);
            }
            plast += 1;
            s.swap(pfirst, gfirst);
            pfirst += 1;
            gfirst += 1;
        } else if gfirst == last {
            glast -= 1;
            pfirst -= 1;
            if glast != pfirst {
                s.swap(glast, pfirst);
            }
            plast -= 1;
            s.swap(pfirst, plast);
        } else {
            glast -= 1;
            s.swap(gfirst, glast);
            gfirst += 1;
        }
    }
}

fn msvc_push_heap_by_index<T: Copy, F: Fn(&T, &T) -> bool>(
    s: &mut [T],
    mut hole: usize,
    top: usize,
    val: T,
    lt: &F,
) {
    while top < hole {
        let idx = (hole - 1) >> 1;
        if !lt(&s[idx], &val) {
            break;
        }
        s[hole] = s[idx];
        hole = idx;
    }
    s[hole] = val;
}

fn msvc_pop_heap_hole_by_index<T: Copy, F: Fn(&T, &T) -> bool>(
    s: &mut [T],
    mut hole: usize,
    bottom: usize,
    val: T,
    lt: &F,
) {
    let top = hole;
    let mut idx = hole;
    let max_non_leaf = (bottom - 1) >> 1;
    while idx < max_non_leaf {
        idx = 2 * idx + 2;
        if lt(&s[idx], &s[idx - 1]) {
            idx -= 1;
        }
        s[hole] = s[idx];
        hole = idx;
    }
    if idx == max_non_leaf && bottom.is_multiple_of(2) {
        s[hole] = s[bottom - 1];
        hole = bottom - 1;
    }
    msvc_push_heap_by_index(s, hole, top, val, lt);
}

fn msvc_heap_sort<T: Copy, F: Fn(&T, &T) -> bool>(s: &mut [T], lt: &F) {
    let bottom = s.len();
    for hole in (0..(bottom >> 1)).rev() {
        let val = s[hole];
        msvc_pop_heap_hole_by_index(s, hole, bottom, val, lt);
    }
    for end in (2..=bottom).rev() {
        let val = s[end - 1];
        s[end - 1] = s[0];
        msvc_pop_heap_hole_by_index(s, 0, end - 1, val, lt);
    }
}

fn msvc_sort_range<T: Copy, F: Fn(&T, &T) -> bool>(
    s: &mut [T],
    mut first: usize,
    mut last: usize,
    mut ideal: usize,
    lt: &F,
) {
    const ISORT_MAX: usize = 32;
    loop {
        if last - first <= ISORT_MAX {
            msvc_insertion_sort(&mut s[first..last], lt);
            return;
        }
        if ideal == 0 {
            msvc_heap_sort(&mut s[first..last], lt);
            return;
        }
        let (mid_first, mid_second) = msvc_partition(s, first, last, lt);
        ideal = (ideal >> 1) + (ideal >> 2);
        if mid_first - first < last - mid_second {
            msvc_sort_range(s, first, mid_first, ideal, lt);
            first = mid_second;
        } else {
            msvc_sort_range(s, mid_second, last, ideal, lt);
            last = mid_first;
        }
    }
}

/// Exact replica of MSVC STL `std::sort` (`_Sort_unchecked`) used by `Engine::shrink_cache`
/// (`src/poly/engine.cpp:998-999`), where `Held` ties on `(keep_full, recent, prior)` rely on
/// C++ `std::sort` partition order rather than `std::stable_sort`.
fn cpp_std_sort_by<T: Copy, F: Fn(&T, &T) -> bool>(s: &mut [T], lt: F) {
    if s.len() > 1 {
        let len = s.len();
        msvc_sort_range(s, 0, len, len, &lt);
    }
}

pub fn shrink_cache(core: &mut EngineCore, bytes: usize) -> Result<()> {
    if core.freeze_experts {
        return Ok(());
    }
    let mut cut = core.arena.mapped;
    for &(_, piece_bytes) in core.arena.pieces.iter().rev() {
        if core.arena.mapped - cut >= bytes {
            break;
        }
        cut -= piece_bytes;
    }
    settle_swaps(core)?;
    if !core.st.is_null() {
        unsafe { stream_synchronize(core.st)? };
    }
    let ne = core.n_expert;
    let end = cut.saturating_sub(K_TAIL_BYTES);

    #[derive(Clone, Copy)]
    struct Held {
        keep_full: bool,
        recent: f32,
        prior: i64,
        il: usize,
        e: usize,
    }

    let held = |core: &EngineCore, il: usize, e: usize, kf: bool| -> Held {
        let i = il * ne + e;
        let mut p = core.prior_counts.get(i).copied().unwrap_or(0) + core.use_counts[i];
        if core.draft && il == core.n_layer && p < 1 {
            p = 1;
        }
        let r = core.recent.get(i).copied().unwrap_or(0.0);
        Held {
            keep_full: kf,
            recent: r,
            prior: p,
            il,
            e,
        }
    };
    let more_lt = |a: &Held, b: &Held| -> bool {
        if a.keep_full != b.keep_full {
            return a.keep_full;
        }
        if a.recent != b.recent {
            a.recent > b.recent
        } else {
            a.prior > b.prior
        }
    };

    let mut past: Vec<Held> = Vec::new();
    let mut low: Vec<Vec<Held>> = vec![Vec::new(); core.n_trade];
    for il in 0..core.layers.len() {
        let l = &core.layers[il];
        if l.trade < 0 {
            continue;
        }
        let kf = l.moe
            && l.card != 0
            && !l.slot.is_empty()
            && l.slot.iter().all(|&p| p != 0);
        for e in 0..ne {
            let s = l.slot[e];
            if s == 0 {
                continue;
            }
            if ((s - core.exp) as usize) + l.slot_bytes > end {
                past.push(held(core, il, e, kf));
            } else {
                low[l.trade as usize].push(held(core, il, e, kf));
            }
        }
    }

    cpp_std_sort_by(&mut past, more_lt);
    for l in &mut low {
        cpp_std_sort_by(l, |a, b| more_lt(b, a));
    }
    if super::cache_trace::enabled() {
        super::cache_trace::log_line(&format!(
            "SHRINK_BEGIN pos={} ask={bytes} cut={cut} mapped={} end={end} cached={} past={}",
            core.pos,
            core.arena.mapped,
            core.cached,
            past.len()
        ));
    }
    let mut next = vec![0usize; core.n_trade];
    for x in past {
        let trade = core.layers[x.il].trade as usize;
        let slot_bytes = core.layers[x.il].slot_bytes;
        let from = core.layers[x.il].slot[x.e];
        let l = &low[trade];
        let k = &mut next[trade];
        if *k < l.len() && more_lt(&x, &l[*k]) {
            let dst_cand = l[*k];
            let to = core.layers[dst_cand.il].slot[dst_cand.e];
            unsafe {
                memcpy_d2d_async_raw(to, from, slot_bytes, core.st)?;
            }
            core.layers[x.il].slot[x.e] = to;
            core.layers[dst_cand.il].slot[dst_cand.e] = 0;
            core.slots.invalidate_layer(x.il);
            core.slots.invalidate_layer(dst_cand.il);
            if super::cache_trace::enabled() {
                super::cache_trace::log_line(&format!(
                    "SHRINK_MOVE pos={} keep={}:{} evict={}:{} off={}",
                    core.pos,
                    x.il,
                    x.e,
                    dst_cand.il,
                    dst_cand.e,
                    to - core.exp
                ));
            }
            *k += 1;
        } else {
            core.layers[x.il].slot[x.e] = 0;
            core.slots.invalidate_layer(x.il);
            if super::cache_trace::enabled() {
                super::cache_trace::log_line(&format!(
                    "SHRINK_DROP pos={} drop={}:{} off={}",
                    core.pos,
                    x.il,
                    x.e,
                    from - core.exp
                ));
            }
        }
        core.cached -= 1;
    }

    core.sync_all_streams()?;
    if core.arena.would_unmap(cut) {
        core.bump_vmm_gen_site(4);
    }
    let before = core.arena.mapped;
    if let Err(e) = vmm::vmm_unmap(&mut core.arena, cut) {
        if core.arena.mapped < before {
            core.poison(format!("partial arena VMM shrink failed: {e}"));
        }
        return Err(e);
    }
    if core.arena.mapped < before {
        core.record_unmap(strata_cuda::VmmRegion::Arena, core.arena.mapped);
    }
    if cut > K_TAIL_BYTES {
        core.zero_vram(core.exp + end as u64, K_TAIL_BYTES)?;
    }
    core.exp_at = core.exp_at.min(end);
    core.staged_il = -1;
    if super::cache_trace::enabled() {
        let sh = super::cache_trace::hash_slots(&core.layers, core.n_expert, core.exp);
        super::cache_trace::log_line(&format!(
            "SHRINK_END pos={} mapped={} exp_at={} cached={} slots_hash={sh:016x}",
            core.pos, core.arena.mapped, core.exp_at, core.cached
        ));
    }
    Ok(())
}

/// Grows the expert cache by `bytes` via VMM, using streaming copy when enabled or `memcpy` fallback,
/// and synchronizes `st_` at the end of both upload paths before returning (Phase 4.1.1 Fix #1).
pub fn grow_cache(core: &mut EngineCore, bytes: usize) -> Result<usize> {
    if !core.vmm || core.exp == 0 || core.freeze_experts {
        return Ok(0);
    }
    settle_swaps(core)?;
    if !core.st.is_null() {
        unsafe { stream_synchronize(core.st)? };
    }
    if !core.swap_st.is_null() {
        unsafe { stream_synchronize(core.swap_st)? };
    }

    #[derive(Clone, Copy)]
    struct Cand {
        il: usize,
        e: usize,
        pri: bool,
        value: f64,
    }

    let mut cands: Vec<Cand> = Vec::new();
    for il in 0..core.layers.len() {
        let l = &core.layers[il];
        if l.trade < 0 {
            continue;
        }
        for e in 0..core.n_expert {
            let i = il * core.n_expert + e;
            let coming = core.coming.get(i).copied().unwrap_or(0) != 0;
            if l.slot[e] != 0 || coming {
                continue;
            }
            let prior = core.prior_counts.get(i).copied().unwrap_or(0);
            let mut used = (prior + core.use_counts[i]) as f64;
            if core.draft && il == core.n_layer && used < 1.0 {
                used = 1.0;
            }
            cands.push(Cand {
                il,
                e,
                pri: false,
                value: used / (l.slot_bytes as f64),
            });
        }
    }
    if cands.is_empty() {
        return Ok(0);
    }
    let map_target = (core.arena.mapped + bytes).min(core.arena.reserved);
    let _ = vmm::vmm_map(
        &mut core.arena,
        map_target,
        K_ARENA_PIECE,
        "the expert cache",
    );
    if core.arena.mapped < core.exp_at + K_TAIL_BYTES {
        return Ok(0);
    }
    core.zero_vram(core.exp + core.exp_at as u64, core.arena.mapped - core.exp_at)?;

    if core.draft
        && core.n_layer < core.layers.len()
        && core.layers[core.n_layer].trade >= 0
        && core.arena.mapped >= 2 * core.n_expert * core.layers[core.n_layer].slot_bytes
    {
        for c in &mut cands {
            if c.il == core.n_layer {
                c.pri = true;
            }
        }
    }

    cands.sort_by(|a, b| {
        if a.pri != b.pri {
            return b.pri.cmp(&a.pri);
        }
        if a.value != b.value {
            b.value.total_cmp(&a.value)
        } else {
            a.e.cmp(&b.e)
        }
    });

    let mut taken: Vec<Cand> = Vec::new();
    let mut room = core.arena.mapped - K_TAIL_BYTES - core.exp_at;
    for c in cands {
        let n = core.layers[c.il].slot_bytes;
        if n > room {
            continue;
        }
        room -= n;
        taken.push(c);
    }
    taken.sort_unstable_by(|a, b| a.il.cmp(&b.il).then_with(|| a.e.cmp(&b.e)));

    if !core.h_stage[0].is_null()
        && !core.h_stage[1].is_null()
        && !core.ev_stage[0].is_empty()
        && !core.ev_stage[1].is_empty()
        && core.chunk_bytes >= core.slot_max
    {
        let stream_stage = core.stream_stage_on();
        let mut ti = 0usize;
        while ti < taken.len() {
            let mut batch_bytes = 0usize;
            let mut tj = ti;
            while tj < taken.len() {
                let l = &core.layers[taken[tj].il];
                let eb = 2 * l.gu_bytes + l.d_bytes;
                if tj > ti && batch_bytes + eb > core.chunk_bytes {
                    break;
                }
                batch_bytes += eb;
                tj += 1;
            }
            let cnt = tj - ti;
            core.stage_turn ^= 1;
            let h = core.h_stage[core.stage_turn];
            core.ev_stage[core.stage_turn].synchronize()?;

            let mut off = Vec::with_capacity(cnt);
            let mut cur_off = 0usize;
            for k in 0..cnt {
                off.push(cur_off);
                let l = &core.layers[taken[ti + k].il];
                cur_off += 2 * l.gu_bytes + l.d_bytes;
            }

            #[derive(Clone, Copy)]
            struct CopyJob {
                dst: usize,
                src: usize,
                bytes: usize,
            }
            let mut jobs = Vec::with_capacity(3 * cnt);
            for k in 0..cnt {
                let c = taken[ti + k];
                let l = &core.layers[c.il];
                let dst = (h as usize) + off[k];
                jobs.push(CopyJob {
                    dst,
                    src: (l.exp_gate as usize) + c.e * l.gu_stride,
                    bytes: l.gu_bytes,
                });
                jobs.push(CopyJob {
                    dst: dst + l.gu_bytes,
                    src: (l.exp_up as usize) + c.e * l.gu_stride,
                    bytes: l.gu_bytes,
                });
                jobs.push(CopyJob {
                    dst: dst + 2 * l.gu_bytes,
                    src: (l.exp_down as usize) + c.e * l.d_bytes,
                    bytes: l.d_bytes,
                });
            }
            let run_copy = || {
                jobs.par_iter().for_each(|j| unsafe {
                    if stream_stage {
                        stage_copy_streaming(j.dst as *mut u8, j.src as *const u8, j.bytes);
                    } else {
                        std::ptr::copy_nonoverlapping(j.src as *const u8, j.dst as *mut u8, j.bytes);
                    }
                });
            };
            if let Some(ref pool) = core.route_pool {
                pool.install(run_copy);
            } else {
                run_copy();
            }

            for k in 0..cnt {
                let c = taken[ti + k];
                let l = &mut core.layers[c.il];
                let s = core.exp + core.exp_at as u64;
                core.exp_at += l.slot_bytes;
                let eb = 2 * l.gu_bytes + l.d_bytes;
                unsafe {
                    memcpy_h2d_async_raw(s, h.add(off[k]), eb, core.st)?;
                }
                l.slot[c.e] = s;
                core.slots.invalidate_layer(c.il);
                core.cached += 1;
            }
            // SAFETY: `core.st` is a live CUDA stream and `ev_stage` is initialized in `alloc()`.
            unsafe { core.ev_stage[core.stage_turn].record_raw(core.st)? };
            ti = tj;
        }
        // Phase 4.1.1 Fix #1: synchronize st_ on parallel pinned upload path.
        if !core.st.is_null() {
            unsafe { stream_synchronize(core.st)? };
        }
    } else {
        for &c in &taken {
            let s = core.exp + core.exp_at as u64;
            let (slot_bytes, exp_gate, exp_up, exp_down, gu_stride, gu_bytes, d_bytes) = {
                let l = &core.layers[c.il];
                (
                    l.slot_bytes,
                    l.exp_gate,
                    l.exp_up,
                    l.exp_down,
                    l.gu_stride,
                    l.gu_bytes,
                    l.d_bytes,
                )
            };
            core.exp_at += slot_bytes;
            unsafe {
                core.h2d(s, exp_gate.add(c.e * gu_stride), gu_bytes)?;
                core.h2d(s + gu_bytes as u64, exp_up.add(c.e * gu_stride), gu_bytes)?;
                core.h2d(s + (2 * gu_bytes) as u64, exp_down.add(c.e * d_bytes), d_bytes)?;
            }
            core.layers[c.il].slot[c.e] = s;
            core.slots.invalidate_layer(c.il);
            core.cached += 1;
        }
        // Phase 4.1.1 Fix #1: synchronize st_ on synchronous fallback h2d() loop too.
        if !core.st.is_null() {
            unsafe { stream_synchronize(core.st)? };
        }
    }
    core.staged_il = -1;
    held_is_budget(core);
    if super::cache_trace::enabled() {
        let sh = super::cache_trace::hash_slots(&core.layers, core.n_expert, core.exp);
        let mut added = String::new();
        for (idx, c) in taken.iter().enumerate() {
            if idx > 0 {
                added.push(',');
            }
            let off = core.layers[c.il].slot[c.e] - core.exp;
            added.push_str(&format!("{}:{}@{off}", c.il, c.e));
        }
        super::cache_trace::log_line(&format!(
            "GROW_END pos={} ask={bytes} mapped={} exp_at={} cached={} took={} slots_hash={sh:016x} added={added}",
            core.pos,
            core.arena.mapped,
            core.exp_at,
            core.cached,
            taken.len()
        ));
    }
    Ok(taken.len())
}

pub fn resize_card_cache(core: &mut EngineCore, mib: i32) -> Result<()> {
    if !core.opt.gpu_experts || core.n_moe == 0 || core.freeze_experts {
        return Ok(());
    }
    let _card = OnCard::new(core.device, core.split)?;
    if !core.st.is_null() {
        unsafe { stream_synchronize(core.st)? };
    }
    for j in 0..core.n_swap {
        while core.swap_slots[j].at.load(Ordering::Acquire) == SWAP_ASKED {
            check_swap_error(core)?;
            std::thread::yield_now();
        }
    }
    check_swap_error(core)?;
    if !core.swap_st.is_null() {
        unsafe { stream_synchronize(core.swap_st)? };
    }
    for j in 0..core.n_swap {
        core.swap_slots[j].at.store(SWAP_FREE, Ordering::Release);
    }
    core.coming.fill(0);
    for l in &mut core.layers {
        l.slot.fill(0);
    }
    core.slots.invalidate_all();
    core.staged_il = -1;
    core.cached = 0;
    core.exp_at = 0;
    if core.exp != 0 && core.vmm {
        core.sync_all_streams()?;
        if core.arena.would_unmap(0) {
            core.bump_vmm_gen_site(5);
        }
        let before = core.arena.mapped;
        if let Err(e) = vmm::vmm_unmap(&mut core.arena, 0) {
            if core.arena.mapped < before {
                core.poison(format!("partial arena VMM resize unmap failed: {e}"));
            }
            return Err(e);
        }
        if core.arena.mapped < before {
            core.record_unmap(strata_cuda::VmmRegion::Arena, core.arena.mapped);
        }
        core.exp = 0;
    } else if core.exp != 0 {
        let exp = core.exp;
        if let Some(pos) = core.dev_allocs.iter().position(|&p| p == exp) {
            core.dev_allocs.remove(pos);
        }
        unsafe { free(exp)? };
        core.exp = 0;
    }
    core.opt.vram_reserve_mib = if mib < 0 {
        core.asked_reserve_mib
    } else {
        mib
    };
    fill_expert_cache(core)?;
    if !core.st.is_null() {
        unsafe { stream_synchronize(core.st)? };
    }
    start_swaps(core)?;
    Ok(())
}

pub fn mind_card_vram(core: &mut EngineCore) -> Result<bool> {
    if core.exp == 0 || core.reserve_mib <= 0 || core.freeze_experts {
        return Ok(false);
    }
    if core.prompt_lends && !core.all_cached() && !core.prompt_lent {
        return Ok(false);
    }
    let _card = OnCard::new(core.device, core.split)?;
    let (mut free_b, mut total_b) = mem_get_info()?;
    cap_vram_info(core.opt.vram_cap_mib, &mut free_b, &mut total_b);
    let free = (free_b >> 20) as i64;
    if !core.vmm {
        if free >= (core.reserve_mib / 4) as i64 {
            return Ok(false);
        }
        resize_card_cache(core, core.opt.vram_reserve_mib)?;
        return Ok(true);
    }
    let m = core.minds;
    core.minds += 1;
    if m == 0 {
        return Ok(false);
    }
    let keep = if core.opt.vram_reserve_mib >= 0 || core.ram_tight {
        core.reserve_mib as i64
    } else {
        ((core.reserve_mib / 2) as i64).max(128)
    };
    if free < keep / 2 {
        shrink_cache(core, ((keep - free) as usize) << 20)?;
        held_is_budget(core);
        return Ok(true);
    }
    if free >= keep + ((K_ARENA_PIECE >> 20) as i64) {
        return Ok(grow_cache(core, ((free - keep) as usize) << 20)? > 0);
    }
    Ok(false)
}

#[inline]
pub fn held_is_budget(core: &mut EngineCore) {
    core.budget = core.arena.mapped + vmm::other_rows(core);
    for k in &core.kv {
        core.budget += k.vmm.mapped;
    }
}

pub fn save_profile(core: &EngineCore) -> Result<()> {
    if core.opt.profile.is_empty() {
        return Ok(());
    }
    let tmp = format!("{}.tmp", core.opt.profile);
    let mut last = core;
    while let Some(ref next) = last.next {
        last = next.core();
    }
    let mut all = last.prior_counts.clone();
    let mut cur = Some(core);
    while let Some(e) = cur {
        if all.len() < e.use_counts.len() {
            all.resize(e.use_counts.len(), 0);
        }
        for (i, &u) in e.use_counts.iter().enumerate() {
            all[i] += u;
        }
        cur = e.next.as_ref().map(|n| n.core());
    }
    let mut f = std::fs::File::create(&tmp)
        .map_err(|e| anyhow!("cannot write {}: {e}", core.opt.profile))?;
    let ne = core.n_expert.max(1);
    for (i, &n) in all.iter().enumerate() {
        if n > 0 {
            writeln!(f, "{} {} {n}", i / ne, i % ne)?;
        }
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, &core.opt.profile)
        .map_err(|e| anyhow!("cannot write {}: {e}", core.opt.profile))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_vram_info_and_default_reserve() {
        let mut free = 20usize << 30;
        let mut total = 32usize << 30;
        cap_vram_info(-1, &mut free, &mut total);
        assert_eq!(free, 20usize << 30);
        assert_eq!(total, 32usize << 30);

        cap_vram_info(16384, &mut free, &mut total);
        assert_eq!(total, 16usize << 30);
        assert_eq!(free, 4usize << 30);

        assert_eq!(default_reserve_mib(32usize << 30, false), 768);
        assert_eq!(default_reserve_mib(32usize << 30, true), 1024);
        assert_eq!(default_reserve_mib(4usize << 30, false), 256);
        assert_eq!(default_reserve_mib(4usize << 30, true), 512);
    }

    #[test]
    fn read_profile_parses_valid_and_ignores_invalid() {
        let path = crate::core::test_unique_temp_path("strata_prof", "txt");
        std::fs::write(&path, "0 3 15\n1 2 42\n99 0 10\nbad line\n0 -1 5\n").unwrap();
        let mut prior = Vec::new();
        read_profile(path.to_str().unwrap(), 2, 4, &mut prior);
        let _ = std::fs::remove_file(&path);
        assert_eq!(prior, vec![0, 0, 0, 15, 0, 0, 42, 0]);
    }

    #[test]
    fn cpp_std_sort_by_orders_and_handles_ties_and_heap_fallback() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Item {
            pri: i64,
            id: usize,
        }

        // Small (<= 32 insertion sort), medium (33..=40 med3), and large (> 40 Tukey ninther) with heavy ties
        for n in [0usize, 1, 17, 32, 37, 200] {
            let mut items: Vec<Item> = (0..n)
                .map(|i| Item {
                    pri: if i % 3 == 0 { 0 } else { ((i * 7) % 11) as i64 },
                    id: i,
                })
                .collect();
            cpp_std_sort_by(&mut items, |a, b| a.pri < b.pri);
            assert_eq!(items.len(), n);
            for w in items.windows(2) {
                assert!(w[0].pri <= w[1].pri);
            }
        }

        // Verify explicit heap-fallback helper (`ideal == 0`) orders strictly and preserves elements
        let mut heap_items: Vec<Item> = (0..95)
            .map(|i| Item {
                pri: ((i * 31 + 17) % 19) as i64,
                id: i,
            })
            .collect();
        let n_heap = heap_items.len();
        msvc_sort_range(&mut heap_items, 0, n_heap, 0, &|a, b| a.pri < b.pri);
        for w in heap_items.windows(2) {
            assert!(w[0].pri <= w[1].pri);
        }
        let mut ids: Vec<usize> = heap_items.iter().map(|x| x.id).collect();
        ids.sort_unstable();
        assert_eq!(ids, (0..95).collect::<Vec<_>>());
    }
}
