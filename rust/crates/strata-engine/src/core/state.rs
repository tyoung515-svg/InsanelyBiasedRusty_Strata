use anyhow::{bail, Result};
use strata_cuda::runtime::{
    memcpy_d2d_async_raw, memcpy_d2h_sync_raw, memcpy_h2d_sync_raw, stream_synchronize, OnCard,
};
use strata_host::PolyEngine;

use super::EngineCore;
use crate::arch::ArchModel;

/// Park the currently bound sequence's state and recorded CUDA graphs into `core.seqs[core.bound]`.
///
/// Mirrors `Engine::park_bound` in `src/poly/engine.cpp`.
pub(crate) fn park_bound(core: &mut EngineCore) {
    let b = core.bound;
    let n_layers = core.layers.len();
    let kv = std::mem::take(&mut core.kv);
    let bufs = std::mem::take(&mut core.bufs);
    let images = std::mem::take(&mut core.images);
    let passes = std::mem::take(&mut core.passes);
    let tail = core.tail.take();
    let tail_picks = core.tail_picks.take();

    let mut heads = Vec::with_capacity(n_layers);
    for l in &mut core.layers {
        heads.push(std::mem::take(&mut l.heads));
    }

    let q = &mut core.seqs[b];
    q.pos = core.pos;
    q.kv_rows = core.kv_rows;
    q.kv_reach = core.kv_reach;
    q.ahead_pos = core.ahead_pos;
    q.ahead_tok = core.ahead_tok;
    q.state = core.state;
    q.kv = kv;
    q.bufs = bufs;
    q.images = images;
    q.heads = heads;
    q.passes = passes;
    q.tail = tail;
    q.tail_picks = tail_picks;
}

/// Bind sequence `s` by swapping its parked state into `core` and replaying `alloc_caches`.
///
/// Mirrors `Engine::take_bound` in `src/poly/engine.cpp`.
pub(crate) fn take_bound(core: &mut EngineCore, model: &mut dyn ArchModel, s: usize) -> Result<()> {
    let q = &mut core.seqs[s];
    let pos = q.pos;
    let kv_rows = q.kv_rows;
    let kv_reach = q.kv_reach;
    let ahead_pos = q.ahead_pos;
    let ahead_tok = q.ahead_tok;
    let state = q.state;
    let kv = std::mem::take(&mut q.kv);
    let bufs = std::mem::take(&mut q.bufs);
    let images = std::mem::take(&mut q.images);
    let heads = std::mem::take(&mut q.heads);
    let passes = std::mem::take(&mut q.passes);
    let tail = q.tail.take();
    let tail_picks = q.tail_picks.take();

    core.pos = pos;
    core.kv_rows = kv_rows;
    core.kv_reach = kv_reach;
    core.ahead_pos = ahead_pos;
    core.ahead_tok = ahead_tok;
    core.state = state;
    if core.draft {
        core.hn = core.state + (core.rec_n * std::mem::size_of::<f32>()) as u64;
    }
    core.kv = kv;
    core.bufs = bufs;
    core.images = images;
    core.images_set += 1;
    for (l, h) in core.layers.iter_mut().zip(heads.into_iter()) {
        l.heads = h;
    }
    core.passes = passes;
    core.tail = tail;
    core.tail_picks = tail_picks;
    core.bound = s;

    core.again = Some(0);
    let res = model.alloc_caches(core);
    core.again = None;
    res
}

/// Switch active sequence on this card alone.
pub(crate) fn hold(core: &mut EngineCore, model: &mut dyn ArchModel, s: usize) -> Result<()> {
    if s == core.bound {
        return Ok(());
    }
    park_bound(core);
    take_bound(core, model, s)
}

/// Switch active sequence across all cards (`Engine::bind`).
pub fn bind(core: &mut EngineCore, model: &mut dyn ArchModel, seq: i32) -> Result<()> {
    if seq < 0 || (seq as usize) >= core.seqs.len() {
        bail!("bind: no such sequence");
    }
    if core.win > 0 {
        bail!("bind: a window's tokens are not kept yet");
    }
    hold(core, model, seq as usize)?;
    if let Some(ref mut next) = core.next {
        next.bind(seq).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(())
}

/// Copy one sequence's full KV, recurrent state, and images to another (`Engine::copy_seq`).
pub fn copy_seq(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    from: i32,
    to: i32,
) -> Result<()> {
    let n_seq = core.seqs.len() as i32;
    if from < 0 || from >= n_seq || to < 0 || to >= n_seq {
        bail!("copy_seq: no such sequence");
    }
    if core.win > 0 {
        bail!("copy_seq: a window's tokens are not kept yet");
    }
    if from != to {
        let _card = OnCard::new(core.device, core.split)?;
        let home = core.bound;
        hold(core, model, from as usize)?;
        let pos = core.pos;
        let src_bufs = core.bufs.clone();
        let src_state = core.state;
        let images = core.images.clone();

        hold(core, model, to as usize)?;
        if pos > 0 {
            super::vmm::cover(core, pos)?;
        }
        for (i, b) in src_bufs.iter().enumerate() {
            let bytes = if b.per > 0 {
                (((pos + b.per as i64 - 1) / b.per as i64).max(0) as usize) * b.bytes
            } else {
                b.bytes
            };
            if bytes > 0 {
                unsafe {
                    memcpy_d2d_async_raw(core.bufs[i].p, b.p, bytes, core.st)?;
                }
            }
        }
        unsafe {
            memcpy_d2d_async_raw(
                core.state,
                src_state,
                core.state_n * std::mem::size_of::<f32>(),
                core.st,
            )?;
            stream_synchronize(core.st)?;
        }
        core.pos = pos;
        core.images = images;
        core.images_set += 1;
        core.ahead_pos = -1;
        model.on_copy_seq(core, from as usize, to as usize);
        hold(core, model, home)?;
    }
    if let Some(ref mut next) = core.next {
        next.copy_seq(from, to).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(())
}

/// Save the model's last hidden output row for the draft block into `dst` (`Engine::save_last`).
pub fn save_last(core: &EngineCore, model: &dyn ArchModel, dst: &mut [u8]) -> Result<()> {
    if !core.draft {
        return Ok(());
    }
    let off = core.rec_n * std::mem::size_of::<f32>();
    let bytes = model.draft_hidden_floats(core) * std::mem::size_of::<f32>();
    if off + bytes > dst.len() {
        bail!(
            "save_last: destination buffer too small ({} < {})",
            dst.len(),
            off + bytes
        );
    }
    unsafe {
        memcpy_d2h_sync_raw(dst.as_mut_ptr().add(off), core.hn, bytes)?;
    }
    Ok(())
}

/// Save recurrent state + layer extras across all cards (`Engine::save_state`).
pub fn save_state(core: &mut EngineCore, model: &dyn ArchModel, dst: &mut [u8]) -> Result<()> {
    {
        let _card = OnCard::new(core.device, core.split)?;
        unsafe { stream_synchronize(core.st)? };
        let n_layers = core.layers.len();
        let pos = core.pos;
        for il in 0..n_layers {
            if core.runs(il) {
                model.save_layer(core, il, pos, dst)?;
            }
        }
        save_last(core, model, dst)?;
    }
    let card_bytes = core.card_state_bytes(model.extra_bytes(core));
    if let Some(ref mut next) = core.next {
        next.save_state(&mut dst[card_bytes..])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(())
}

/// Restore recurrent state + layer extras across all cards (`Engine::load_state`).
pub fn load_state(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    src: &[u8],
    pos: i64,
) -> Result<()> {
    if pos < 0 || pos > core.opt.max_context as i64 {
        bail!("load_state: the position is outside the context");
    }
    let card_bytes = core.card_state_bytes(model.extra_bytes(core));
    {
        let _card = OnCard::new(core.device, core.split)?;
        unsafe { stream_synchronize(core.st)? };
        let state_bytes = core.state_n * std::mem::size_of::<f32>();
        if src.len() < state_bytes {
            bail!(
                "load_state: source buffer too small ({} < {})",
                src.len(),
                state_bytes
            );
        }
        unsafe {
            memcpy_h2d_sync_raw(core.state, src.as_ptr(), state_bytes)?;
        }
        model.load_extra(core, &src[state_bytes..], pos)?;
        core.pos = pos;
        core.ahead_pos = -1;
    }
    if let Some(ref mut next) = core.next {
        next.load_state(&src[card_bytes..], pos)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(())
}

/// Save `n` KV rows starting at `first` across all cards (`Engine::save_rows`).
pub fn save_rows(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    first: i64,
    n: i64,
    dst: &mut [u8],
) -> Result<()> {
    let crb = model.card_row_bytes(core);
    {
        let _card = OnCard::new(core.device, core.split)?;
        model.save_card_rows(core, first, n, dst)?;
    }
    if let Some(ref mut next) = core.next {
        let off = (n.max(0) as usize) * crb;
        next.save_rows(first, n, &mut dst[off..])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(())
}

/// Load `n` KV rows into `[first, first+n)` from `(from, count)` in `src` across all cards.
pub fn load_rows(
    core: &mut EngineCore,
    model: &mut dyn ArchModel,
    src: &[u8],
    from: i64,
    count: i64,
    first: i64,
    n: i64,
) -> Result<()> {
    let crb = model.card_row_bytes(core);
    {
        let _card = OnCard::new(core.device, core.split)?;
        model.load_card_rows(core, src, from, count, first, n)?;
    }
    if let Some(ref mut next) = core.next {
        let off = (count.max(0) as usize) * crb;
        next.load_rows(&src[off..], from, count, first, n)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(())
}
