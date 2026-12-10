//! VMM address reservation, mapping/unmapping, KV cover/trim, and prompt-lending (M2.1b).

use anyhow::{bail, Result};
use strata_cuda::runtime::{device_synchronize, mem_get_info, OnCard};
use strata_cuda::vmm::MappedVmm;

use crate::arch::ArchModel;

use super::{
    cache, EngineCore, KvMap, SeqBuf, K_KV_AHEAD, K_KV_GROW, K_STAGE_ROWS, K_TAIL_BYTES,
};

#[inline]
pub fn up_to(n: usize, grain: usize) -> usize {
    if grain == 0 {
        return n;
    }
    (n + grain - 1) / grain * grain
}

pub fn vmm_reserve(m: &mut MappedVmm, bytes: usize) -> Result<u64> {
    m.reserve(bytes).map_err(Into::into)
}

pub fn vmm_map(m: &mut MappedVmm, bytes: usize, piece: usize, what: &str) -> Result<()> {
    m.map(bytes, piece, what).map_err(Into::into)
}

pub fn vmm_unmap(m: &mut MappedVmm, bytes: usize) -> Result<()> {
    m.unmap(bytes).map_err(Into::into)
}

pub fn kv_alloc(core: &mut EngineCore, bytes: usize, per: i32) -> Result<u64> {
    if let Some(idx) = core.again {
        let b = core
            .bufs
            .get(idx)
            .ok_or_else(|| anyhow::anyhow!("kv_alloc replay index {idx} out of bounds"))?;
        core.again = Some(idx + 1);
        return Ok(b.p);
    }
    if per <= 0 {
        bail!("kv_alloc: per must be positive (got {per})");
    }
    let per_u = per as usize;
    let all = ((core.opt.max_context as usize + per_u - 1) / per_u) * bytes;
    let p = if !core.vmm || !core.opt.kv_grow {
        core.dmalloc(all, "the attention cache")?
    } else {
        let mut k = KvMap {
            vmm: MappedVmm::new(core.device, core.grain),
            bytes,
            per,
        };
        vmm_reserve(&mut k.vmm, all)?;
        let base = k.vmm.base;
        core.kv.push(k);
        base
    };
    core.bufs.push(SeqBuf { p, bytes, per });
    Ok(p)
}

pub fn seq_alloc(core: &mut EngineCore, bytes: usize, what: &str) -> Result<u64> {
    if let Some(idx) = core.again {
        let b = core
            .bufs
            .get(idx)
            .ok_or_else(|| anyhow::anyhow!("seq_alloc replay index {idx} out of bounds"))?;
        core.again = Some(idx + 1);
        return Ok(b.p);
    }
    let p = core.dmalloc(bytes, what)?;
    core.bufs.push(SeqBuf { p, bytes, per: 0 });
    Ok(p)
}

#[inline]
pub fn kv_rows_for(core: &EngineCore, end: i64) -> i64 {
    ((end + K_KV_AHEAD + K_KV_GROW - 1) / K_KV_GROW * K_KV_GROW).min(core.opt.max_context as i64)
}

pub fn other_rows(core: &EngineCore) -> usize {
    core.seqs
        .iter()
        .flat_map(|q| q.kv.iter())
        .map(|k| k.vmm.mapped)
        .sum()
}

pub fn cover(core: &mut EngineCore, end: i64) -> Result<()> {
    core.kv_reach = core.kv_reach.max(end);
    if core.kv.is_empty() || end <= core.kv_rows {
        return Ok(());
    }
    let rows = kv_rows_for(core, end);
    let size_of = |k: &KvMap| -> usize {
        let per = k.per.max(1) as usize;
        ((rows as usize + per - 1) / per) * k.bytes
    };
    let mut more = 0usize;
    let mut held = core.arena.mapped + other_rows(core);
    for k in &core.kv {
        let want = up_to(size_of(k), core.grain).min(k.vmm.reserved);
        if want > k.vmm.mapped {
            more += want - k.vmm.mapped;
        }
        held += k.vmm.mapped;
    }
    if core.exp != 0 {
        let (free_b, _) = mem_get_info()?;
        let quarter = ((core.reserve_mib.max(0) as usize) << 20) / 4;
        let mut cut = held.saturating_add(more).saturating_sub(core.budget);
        if free_b < more + quarter {
            cut = cut.max(more + quarter - free_b);
        }
        if cut > 0 {
            super::cache_trace::log_cover(
                core.pos,
                end,
                rows,
                held,
                more,
                core.budget,
                free_b,
                cut,
            );
            cache::shrink_cache(core, cut)?;
        } else if super::cache_trace::enabled() {
            super::cache_trace::log_cover(
                core.pos,
                end,
                rows,
                held,
                more,
                core.budget,
                free_b,
                0,
            );
        }
    }
    for k in &mut core.kv {
        let per = k.per.max(1) as usize;
        let target = ((rows as usize + per - 1) / per) * k.bytes;
        let piece = ((K_KV_GROW as usize + per - 1) / per) * k.bytes;
        vmm_map(&mut k.vmm, target, piece, "the attention cache")?;
    }
    core.kv_rows = rows;
    Ok(())
}

pub fn trim_card_kv(core: &mut EngineCore, end: i64) -> Result<usize> {
    let before = core.kv_reach;
    core.kv_reach = end;
    if core.kv.is_empty() || core.exp == 0 || core.all_cached() {
        return Ok(0);
    }
    let rows = kv_rows_for(core, end.max(before));
    if rows >= core.kv_rows {
        return Ok(0);
    }
    let _card = OnCard::new(core.device, core.split)?;
    device_synchronize()?;
    let will_unmap = core.kv.iter().any(|k| {
        let per = k.per.max(1) as usize;
        let target = ((rows as usize + per - 1) / per) * k.bytes;
        k.vmm.would_unmap(target)
    });
    if will_unmap {
        core.bump_vmm_gen_site(0);
    }
    let mut freed = 0usize;
    let mut any_changed = false;
    for k in &mut core.kv {
        let had = k.vmm.mapped;
        let per = k.per.max(1) as usize;
        let target = ((rows as usize + per - 1) / per) * k.bytes;
        let res = vmm_unmap(&mut k.vmm, target);
        let delta = had.saturating_sub(k.vmm.mapped);
        freed += delta;
        if delta > 0 {
            any_changed = true;
            core.vmm_state.record_unmap(strata_cuda::VmmRegion::Kv, k.vmm.mapped);
        }
        if let Err(e) = res {
            if any_changed {
                core.poison(format!("partial KV VMM trim failed: {e}"));
            }
            return Err(e);
        }
    }
    core.kv_rows = rows;
    Ok(freed)
}

pub fn widen_stage(core: &mut EngineCore) -> Result<()> {
    if core.freeze_experts
        || core.stage_lent
        || core.stage_wide <= core.stage_narrow
        || core.stage_map.base == 0
    {
        return Ok(());
    }
    core.sync_compute_and_prefetch_streams()?;
    let want = up_to(core.stage_wide + 256 + K_TAIL_BYTES, core.grain)
        .saturating_sub(core.stage_map.mapped);
    let (free_b, _) = mem_get_info()?;
    let quarter = ((core.reserve_mib.max(0) as usize) << 20) / 4;
    let widen_cut = if core.exp != 0 && free_b < want + quarter {
        want + quarter - free_b
    } else {
        0
    };
    super::cache_trace::log_widen_stage(core.pos, want, quarter, free_b, widen_cut);
    if widen_cut > 0 {
        let had = core.arena.mapped;
        cache::shrink_cache(core, widen_cut)?;
        cache::held_is_budget(core);
        core.stage_cut += had.saturating_sub(core.arena.mapped);
    }
    core.stage_lent = true;
    if vmm_map(
        &mut core.stage_map,
        core.stage_wide + 256 + K_TAIL_BYTES,
        usize::MAX,
        "the expert staging buffer",
    )
    .is_err()
    {
        narrow_stage(core)?;
        return Ok(());
    }
    core.stage_bytes = core.stage_wide;
    core.staged_il = -1;
    Ok(())
}

pub fn narrow_stage(core: &mut EngineCore) -> Result<()> {
    if !core.stage_lent && core.stage_cut == 0 {
        return Ok(());
    }
    if core.stage_lent {
        core.sync_compute_and_prefetch_streams()?;
        let target = core.stage_narrow + 256 + K_TAIL_BYTES;
        if core.stage_map.would_unmap(target) {
            core.bump_vmm_gen_site(1);
        }
        let before = core.stage_map.mapped;
        if let Err(e) = vmm_unmap(&mut core.stage_map, target) {
            if core.stage_map.mapped < before {
                core.poison(format!("partial stage VMM unmap failed: {e}"));
            }
            return Err(e);
        }
        if core.stage_map.mapped < before {
            core.record_unmap(strata_cuda::VmmRegion::Stage, core.stage_map.mapped);
        }
        core.stage_bytes = core.stage_narrow;
        core.staged_il = -1;
        core.stage_lent = false;
    }
    if core.exp != 0 && core.stage_cut > 0 {
        let cut = core.stage_cut;
        let _ = cache::grow_cache(core, cut)?;
    }
    core.stage_cut = 0;
    Ok(())
}

pub fn use_scratch(core: &mut EngineCore, model: &mut dyn ArchModel, batch: bool) {
    let changed = core.prompt_scratch != batch;
    core.scratch = if batch {
        core.scratch_batch
    } else {
        core.scratch_few
    };
    core.vmm_state.scratch_ptr = core.scratch;
    core.buf_rows = if batch {
        core.rows
    } else {
        K_STAGE_ROWS - 1
    };
    core.scratch_at = 0;
    let streams = model.streams().max(1);
    core.shared_scratch(streams);
    model.assign_scratch(core);
    core.prompt_scratch = batch;
    if changed {
        core.bump_vmm_gen_site(2);
    }
}

pub fn take_prompt(core: &mut EngineCore) -> Result<()> {
    take_prompt_inner(core, None)
}

pub fn take_prompt_with(core: &mut EngineCore, model: &mut dyn ArchModel) -> Result<()> {
    take_prompt_inner(core, Some(model))
}

fn take_prompt_inner(core: &mut EngineCore, model: Option<&mut dyn ArchModel>) -> Result<()> {
    if !core.prompt_lent {
        if core.two_scratch && !core.prompt_scratch {
            if let Some(m) = model {
                use_scratch(core, m, true);
            }
        }
        return Ok(());
    }
    core.sync_compute_and_prefetch_streams()?;
    let want = up_to(core.prompt_bytes, core.grain);
    let (free_b, _) = mem_get_info()?;
    let quarter = ((core.reserve_mib.max(0) as usize) << 20) / 4;
    if core.exp != 0 && free_b < want + quarter {
        cache::shrink_cache(core, want + quarter - free_b)?;
        cache::held_is_budget(core);
    } else {
        core.budget = core.budget.saturating_sub(want);
    }
    vmm_map(
        &mut core.prompt_map,
        core.prompt_bytes,
        usize::MAX,
        "a prompt's buffers",
    )?;
    if core.mq != 0 && core.mq_bytes > 0 {
        core.zero_vram(core.mq, core.mq_bytes)?;
    }
    if core.mq2 != 0 && core.mq2_bytes > 0 {
        core.zero_vram(core.mq2, core.mq2_bytes)?;
    }
    if core.mqx != 0 && core.mqx_bytes > 0 {
        core.zero_vram(core.mqx, core.mqx_bytes)?;
    }
    core.prompt_lent = false;
    if core.two_scratch {
        if let Some(m) = model {
            use_scratch(core, m, true);
        }
    }
    Ok(())
}

pub fn lend_prompt(core: &mut EngineCore) -> Result<()> {
    lend_prompt_inner(core, None)
}

pub fn lend_prompt_with(core: &mut EngineCore, model: &mut dyn ArchModel) -> Result<()> {
    lend_prompt_inner(core, Some(model))
}

fn lend_prompt_inner(core: &mut EngineCore, model: Option<&mut dyn ArchModel>) -> Result<()> {
    if core.two_scratch && core.prompt_scratch {
        let Some(m) = model else {
            anyhow::bail!(
                "lend_prompt requires an ArchModel while batch scratch is mapped on prompt storage"
            );
        };
        use_scratch(core, m, false);
    }
    if core.prompt_lent
        || !core.prompt_lends
        || core.freeze_experts
        || core.exp == 0
        || core.all_cached()
    {
        return Ok(());
    }
    core.sync_all_streams()?;
    if core.prompt_map.would_unmap(0) {
        core.bump_vmm_gen_site(3);
    }
    let before = core.prompt_map.mapped;
    if let Err(e) = vmm_unmap(&mut core.prompt_map, 0) {
        if core.prompt_map.mapped < before {
            core.poison(format!("partial prompt VMM unmap failed: {e}"));
        }
        return Err(e);
    }
    if core.prompt_map.mapped < before {
        core.record_unmap(strata_cuda::VmmRegion::Prompt, core.prompt_map.mapped);
    }
    core.prompt_lent = true;
    core.budget += up_to(core.prompt_bytes, core.grain);
    let _ = cache::grow_cache(core, core.prompt_bytes)?;
    Ok(())
}

pub fn end_read_with(core: &mut EngineCore, model: &mut dyn ArchModel) -> Result<()> {
    let _card = OnCard::new(core.device, core.split)?;
    if core.stage_lent || core.stage_cut > 0 {
        narrow_stage(core)?;
    }
    if core.prompt_lends {
        lend_prompt_with(core, model)?;
    }
    if let Some(ref mut next) = core.next {
        let (nc, nm) = (next.core_mut() as *mut EngineCore, next.model_mut() as *mut dyn ArchModel);
        // SAFETY: `next.core` and `next.model` are disjoint fields inside `PolyEngineImpl`.
        let next_core = unsafe { &mut *nc };
        // SAFETY: `next.model` is disjoint from `next.core` inside `PolyEngineImpl`.
        let next_model = unsafe { &mut *nm };
        end_read_with(next_core, next_model)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::EngineOptions;
    use strata_ple::Shards;

    #[test]
    fn kv_rows_for_whole_and_growing() {
        let p = crate::core::test_unique_temp_path("strata_vmm_empty", "gguf");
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
        core.opt.max_context = 8192;
        core.exp = 1;
        assert_eq!(kv_rows_for(&core, 1), 4096);
        assert_eq!(kv_rows_for(&core, 3072), 4096);
        assert_eq!(kv_rows_for(&core, 3073), 8192);
        assert_eq!(kv_rows_for(&core, 9000), 8192);
    }

    #[test]
    fn poison_invalidates_vmm_state_and_rejects_check() {
        let p = crate::core::test_unique_temp_path("strata_vmm_poison", "gguf");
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
        let gen0 = core.vmm_gen;
        let kv0 = core.vmm_state.kv_gen;
        let arena0 = core.vmm_state.arena_gen;
        assert!(core.check_poisoned().is_ok());

        core.poison("partial KV VMM trim failed");
        assert!(core.vmm_gen > gen0);
        assert!(core.vmm_state.kv_gen > kv0);
        assert!(core.vmm_state.arena_gen > arena0);
        assert!(core
            .check_poisoned()
            .unwrap_err()
            .to_string()
            .contains("engine poisoned"));
    }

    #[test]
    fn lend_prompt_without_model_rejects_active_prompt_scratch() {
        let p = crate::core::test_unique_temp_path("strata_vmm_lend_guard", "gguf");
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
        core.two_scratch = true;
        core.prompt_scratch = true;
        core.prompt_lends = true;
        core.exp = 1;

        let err = lend_prompt(&mut core).unwrap_err();
        assert!(err.to_string().contains("requires an ArchModel"));
        assert!(!core.prompt_lent);
    }
}
