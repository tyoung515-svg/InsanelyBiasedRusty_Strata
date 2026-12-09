use std::time::Instant;

use anyhow::Result;
use strata_cuda::runtime::{memset_async_raw, CudaStreamRaw};
use strata_cuda::{
    CudaGraphExec, FootprintEntry, VmmRegion, VmmStamp, VMM_DEP_ALL, VMM_DEP_ARENA, VMM_DEP_KV,
    VMM_DEP_SCRATCH,
};
#[cfg(test)]
use strata_cuda::VMM_DEP_PROMPT;

use super::EngineCore;

/// Named graph capture sites matching `EngineCore::graph_records_by_site` (`0..8`)
/// plus `Generic = 8` for unattributed captures requiring all VMM dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum CaptureSite {
    Draft = 0,
    Heads = 1,
    Shared = 2,
    Tail = 3,
    CardMoe = 4,
    Passes = 5,
    EvalTail = 6,
    RowsHeads = 7,
    Generic = 8,
}

/// Region dependency mask for each graph capture site:
/// - `0=draft`: KV + arena (draft_moe_card) + scratch
/// - `1=heads`, `7=rows_heads`: KV + scratch
/// - `2=shared`, `3=tail`, `6=eval_tail`: scratch only
/// - `4=card_moe`: arena + scratch
/// - `5=passes`: KV + arena + scratch
/// - `Generic` / unknown: `VMM_DEP_ALL` (all regions + stage + prompt + scratch)
#[inline]
pub fn site_vmm_deps(site: usize) -> u8 {
    match site {
        0 => VMM_DEP_KV | VMM_DEP_ARENA | VMM_DEP_SCRATCH,
        1 | 7 => VMM_DEP_KV | VMM_DEP_SCRATCH,
        2 | 3 | 6 => VMM_DEP_SCRATCH,
        4 => VMM_DEP_ARENA | VMM_DEP_SCRATCH,
        5 => VMM_DEP_KV | VMM_DEP_ARENA | VMM_DEP_SCRATCH,
        _ => VMM_DEP_ALL,
    }
}

/// Record CUDA work on `core.st` into an instantiated executable graph with conservative
/// dependencies (`VMM_DEP_ALL`, `CaptureSite::Generic`).
///
/// Mirrors `Engine::record` in `src/poly/engine.cpp`. Always resets
/// `core.recording` back to `false` on error or panic.
pub fn record(
    core: &mut EngineCore,
    work: impl FnMut(&mut EngineCore) -> Result<()>,
) -> Result<CudaGraphExec> {
    record_site(core, CaptureSite::Generic as usize, work)
}

/// Record CUDA work and attribute the graph capture to `site`:
/// `0=draft, 1=heads, 2=shared, 3=tail, 4=card_moe, 5=passes, 6=eval_tail, 7=rows_heads`.
pub fn record_site(
    core: &mut EngineCore,
    site: usize,
    work: impl FnMut(&mut EngineCore) -> Result<()>,
) -> Result<CudaGraphExec> {
    record_with_deps(core, site, site_vmm_deps(site), work)
}

/// Record CUDA work with an explicit VMM region dependency bitmask.
pub fn record_with_deps(
    core: &mut EngineCore,
    site: usize,
    deps: u8,
    mut work: impl FnMut(&mut EngineCore) -> Result<()>,
) -> Result<CudaGraphExec> {
    let t0 = core.phase43_trace.then(Instant::now);
    core.recording = true;
    let stream = core.st;
    let mut work_err: Option<anyhow::Error> = None;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `stream` is `core.st`, a valid non-null CUDA stream owned by `core`.
        unsafe {
            strata_cuda::capture_and_instantiate_raw(stream, || {
                if let Err(e) = work(core) {
                    work_err = Some(e);
                    return Err(strata_cuda::CudaError::Message(
                        "graph capture aborted".to_string(),
                    ));
                }
                Ok(())
            })
        }
    }));
    core.recording = false;

    match outcome {
        Ok(Ok(mut exec)) => {
            exec.set_vmm_gen(core.vmm_gen);
            exec.set_vmm_stamp(VmmStamp::capture(deps, &core.vmm_state));
            core.recorded = true;
            if let Some(t0) = t0 {
                core.graph_records_total += 1;
                core.graph_record_ms_total += t0.elapsed().as_secs_f64() * 1000.0;
                if site < core.graph_records_by_site.len() {
                    core.graph_records_by_site[site] += 1;
                }
            }
            Ok(exec)
        }
        Ok(Err(err)) => Err(work_err.unwrap_or_else(|| err.into())),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Capture-scoped token passed into `record_capturing` / `record_site_capturing` callbacks.
///
/// Exposes only capture-legal accessors & stream operations (no unmap, narrow, lend, stream-sync,
/// or CPU-expert re-entrancy) and accumulates `(region, epoch, max_offset)` from every device-pointer
/// accessor so graph invalidation only fires when an unmap crosses a captured graph's footprint.
pub struct Capturing<'a> {
    core: &'a mut EngineCore,
    footprint: Vec<FootprintEntry>,
    used_scratch: bool,
}

impl<'a> Capturing<'a> {
    #[inline]
    pub fn stream(&self) -> CudaStreamRaw {
        self.core.st
    }

    #[inline]
    pub fn n_embd(&self) -> usize {
        self.core.n_embd
    }

    #[inline]
    pub fn footprint(&self) -> &[FootprintEntry] {
        &self.footprint
    }

    pub fn record_region_access(&mut self, region: VmmRegion, offset: usize, len: usize) {
        if region == VmmRegion::Scratch {
            self.used_scratch = true;
            return;
        }
        let epoch = self.core.vmm_state.region_epoch(region);
        let max_offset = offset.saturating_add(len).max(1);
        if let Some(existing) = self.footprint.iter_mut().find(|e| e.region == region) {
            existing.max_offset = existing.max_offset.max(max_offset);
        } else {
            self.footprint.push(FootprintEntry {
                region,
                epoch,
                max_offset,
            });
        }
    }

    /// Returns the active scratch base pointer and records scratch dependency.
    pub fn scratch_ptr(&mut self, len: usize) -> anyhow::Result<u64> {
        if self.core.scratch == 0 {
            anyhow::bail!("scratch buffer is not allocated");
        }
        self.record_region_access(VmmRegion::Scratch, 0, len);
        Ok(self.core.scratch)
    }

    /// Returns device pointer at `[offset, offset + len)` within `kv[il]` and records its footprint.
    pub fn kv_ptr(&mut self, il: usize, offset: usize, len: usize) -> anyhow::Result<u64> {
        let Some(k) = self.core.kv.get(il) else {
            anyhow::bail!("kv layer {il} out of range");
        };
        if k.vmm.base == 0 {
            anyhow::bail!("kv layer {il} pointer is null");
        }
        if self.core.vmm && offset.saturating_add(len) > k.vmm.mapped {
            anyhow::bail!(
                "kv[{il}] access [{}..{}) exceeds mapped length {}",
                offset,
                offset.saturating_add(len),
                k.vmm.mapped
            );
        }
        let base = k.vmm.base;
        self.record_region_access(VmmRegion::Kv, offset, len);
        Ok(base + offset as u64)
    }

    /// Returns device pointer at `[offset, offset + len)` within the expert arena and records its footprint.
    pub fn arena_ptr(&mut self, offset: usize, len: usize) -> anyhow::Result<u64> {
        if self.core.exp == 0 {
            anyhow::bail!("expert arena is not allocated");
        }
        if self.core.vmm && self.core.arena.base != 0 && offset.saturating_add(len) > self.core.arena.mapped {
            anyhow::bail!("arena access exceeds mapped length");
        }
        self.record_region_access(VmmRegion::Arena, offset, len);
        Ok(self.core.exp + offset as u64)
    }

    /// Returns device pointer at `[offset, offset + len)` within staging VMM and records its footprint.
    pub fn stage_ptr(&mut self, offset: usize, len: usize) -> anyhow::Result<u64> {
        if self.core.stage == 0 {
            anyhow::bail!("stage buffer is not allocated");
        }
        if self.core.vmm
            && self.core.stage_map.base != 0
            && offset.saturating_add(len) > self.core.stage_map.mapped
        {
            anyhow::bail!("stage access exceeds mapped length");
        }
        self.record_region_access(VmmRegion::Stage, offset, len);
        Ok(self.core.stage + offset as u64)
    }

    /// Returns device pointer at `[offset, offset + len)` within prompt VMM and records its footprint.
    pub fn prompt_ptr(&mut self, offset: usize, len: usize) -> anyhow::Result<u64> {
        if self.core.prompt_map.base == 0 {
            anyhow::bail!("prompt VMM region is not reserved");
        }
        if offset.saturating_add(len) > self.core.prompt_map.mapped {
            anyhow::bail!("prompt access exceeds mapped length");
        }
        self.record_region_access(VmmRegion::Prompt, offset, len);
        Ok(self.core.prompt_map.base + offset as u64)
    }

    /// Capture-legal `cudaMemsetAsync` over a region-tracked pointer.
    ///
    /// # Safety
    /// Caller must supply a valid device address `addr` with at least `bytes` writable bytes on `self.stream()`.
    pub unsafe fn memset_async(&mut self, addr: u64, value: i32, bytes: usize) -> Result<()> {
        if self.core.arena.base != 0
            && addr >= self.core.arena.base
            && addr < self.core.arena.base + self.core.arena.reserved as u64
        {
            self.record_region_access(VmmRegion::Arena, (addr - self.core.arena.base) as usize, bytes);
        } else if self.core.stage_map.base != 0
            && addr >= self.core.stage_map.base
            && addr < self.core.stage_map.base + self.core.stage_map.reserved as u64
        {
            self.record_region_access(VmmRegion::Stage, (addr - self.core.stage_map.base) as usize, bytes);
        } else if self.core.prompt_map.base != 0
            && addr >= self.core.prompt_map.base
            && addr < self.core.prompt_map.base + self.core.prompt_map.reserved as u64
        {
            self.record_region_access(VmmRegion::Prompt, (addr - self.core.prompt_map.base) as usize, bytes);
        } else if self.core.scratch != 0 && addr == self.core.scratch {
            self.record_region_access(VmmRegion::Scratch, 0, bytes);
        }
        // SAFETY: Caller guarantees `addr` has at least `bytes` valid device bytes and `self.core.st` is capturing.
        unsafe { memset_async_raw(addr, value, bytes, self.core.st) }.map_err(Into::into)
    }
}

/// Record CUDA work inside a [`Capturing`] token, collecting `(region, epoch, max_offset)`
/// from every device-pointer accessor so only unmaps crossing the footprint invalidate the graph.
pub fn record_capturing(
    core: &mut EngineCore,
    site: usize,
    mut work: impl FnMut(&mut Capturing<'_>) -> Result<()>,
) -> Result<CudaGraphExec> {
    let t0 = core.phase43_trace.then(Instant::now);
    core.recording = true;
    let stream = core.st;
    let mut work_err: Option<anyhow::Error> = None;
    let mut collected_footprint: Vec<FootprintEntry> = Vec::new();
    let mut used_scratch = false;

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `stream` is `core.st`, a valid non-null CUDA stream owned by `core`.
        unsafe {
            strata_cuda::capture_and_instantiate_raw(stream, || {
                let mut cap = Capturing {
                    core,
                    footprint: Vec::new(),
                    used_scratch: false,
                };
                if let Err(e) = work(&mut cap) {
                    work_err = Some(e);
                    return Err(strata_cuda::CudaError::Message(
                        "graph capture aborted".to_string(),
                    ));
                }
                collected_footprint = cap.footprint;
                used_scratch = cap.used_scratch;
                Ok(())
            })
        }
    }));
    core.recording = false;

    match outcome {
        Ok(Ok(mut exec)) => {
            exec.set_vmm_gen(core.vmm_gen);
            let deps = if used_scratch { VMM_DEP_SCRATCH } else { 0 };
            exec.set_vmm_stamp(VmmStamp::capture(deps, &core.vmm_state));
            exec.set_footprint(collected_footprint, true);
            core.recorded = true;
            if let Some(t0) = t0 {
                core.graph_records_total += 1;
                core.graph_record_ms_total += t0.elapsed().as_secs_f64() * 1000.0;
                if site < core.graph_records_by_site.len() {
                    core.graph_records_by_site[site] += 1;
                }
            }
            Ok(exec)
        }
        Ok(Err(err)) => Err(work_err.unwrap_or_else(|| err.into())),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Dev, EngineOptions, K_STAGE_ROWS};
    use strata_cuda::runtime::{is_sticky_cuda_error, CUDA_ERROR_ILLEGAL_ADDRESS, CUDA_SUCCESS};
    use strata_ple::Shards;

    fn dummy_core() -> EngineCore {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "strata_graph_test_{}_{}.gguf",
            std::process::id(),
            id
        ));
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &buf).unwrap();
        let shards = Shards::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        EngineCore::new(
            shards,
            None,
            EngineOptions::default(),
            0,
            crate::kernels::verify_kernels_runtime().unwrap(),
        )
    }

    #[test]
    fn sticky_cuda_error_classification() {
        assert!(is_sticky_cuda_error(CUDA_ERROR_ILLEGAL_ADDRESS));
        assert!(is_sticky_cuda_error(716)); // misaligned address
        assert!(is_sticky_cuda_error(719)); // launch failure
        assert!(!is_sticky_cuda_error(CUDA_SUCCESS));
        assert!(!is_sticky_cuda_error(600)); // cudaErrorNotReady
    }

    #[test]
    fn vmm_gen_bumps_and_mmq_blocked_during_recording() {
        let mut core = dummy_core();
        assert_eq!(core.vmm_gen, 1);
        core.bump_vmm_gen();
        assert_eq!(core.vmm_gen, 2);

        let w = Dev {
            p: 0,
            n_in: 256,
            n_out: 256,
            dtype: 8, // Q8_0
        };
        core.recording = true;
        assert!(!super::super::moe::lin_fits_mmq(&core, &w, K_STAGE_ROWS));
        let err = super::super::moe::moe_rows(&mut core, None, 0, K_STAGE_ROWS).unwrap_err();
        assert!(err.to_string().contains("CUDA graph capture"));
    }

    #[test]
    fn vmm_unmap_refuses_stale_and_remap_replays_cleanly() {
        let _cuda_guard = super::super::CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use strata_cuda::runtime::{
            device_count, memset_async_raw, set_device, stream_create_nonblocking,
            stream_synchronize,
        };
        use strata_cuda::vmm::{vmm_supported, MappedVmm};
        assert!(
            device_count().expect("cudaGetDeviceCount failed") > 0,
            "vmm_unmap_refuses_stale_and_remap_replays_cleanly requires a CUDA device"
        );
        set_device(0).unwrap();
        let grain = vmm_supported(0)
            .expect("cuMemGetAllocationGranularity failed")
            .expect("device 0 does not support CUDA VMM");
        assert!(grain > 0, "CUDA VMM granularity must be > 0");
        let mut core = dummy_core();
        core.device = 0;
        core.vmm = true;
        core.grain = grain;
        core.st = stream_create_nonblocking().unwrap();

        let fixed_buf = core.dmalloc(4096, "test fixed").unwrap();
        core.scratch = fixed_buf;
        core.vmm_state.scratch_ptr = fixed_buf;

        let mut region = MappedVmm::new(0, grain);
        super::super::vmm::vmm_reserve(&mut region, grain).unwrap();
        super::super::vmm::vmm_map(&mut region, grain, grain, "test prompt").unwrap();
        let region_base = region.base;

        // Record a graph touching the VMM prompt region and a non-dependent scratch graph.
        let g_prompt = record_with_deps(&mut core, 3, VMM_DEP_PROMPT | VMM_DEP_SCRATCH, |c| {
            // SAFETY: `region_base` is mapped with `grain >= 4096` bytes during capture.
            unsafe { memset_async_raw(region_base, 0x5A, 4096, c.st)? };
            Ok(())
        })
        .unwrap();
        let g_scratch = record_with_deps(&mut core, 2, VMM_DEP_SCRATCH, |c| {
            // SAFETY: `fixed_buf` is a live 4096-byte device allocation.
            unsafe { memset_async_raw(fixed_buf, 0x3C, 4096, c.st)? };
            Ok(())
        })
        .unwrap();

        core.launch_graph(&g_prompt).unwrap();
        core.launch_graph(&g_scratch).unwrap();
        // SAFETY: `core.st` is a live CUDA stream owned by `core`.
        unsafe { stream_synchronize(core.st).unwrap() };

        // Unmap the VMM region and bump prompt_gen (site 3).
        super::super::vmm::vmm_unmap(&mut region, 0).unwrap();
        core.bump_vmm_gen_site(3);

        // Stale graph touching the unmapped region MUST be refused; non-dependent graph MUST survive.
        let err = core.launch_graph(&g_prompt).unwrap_err();
        assert!(err.to_string().contains("stale CUDA graph"));
        core.launch_graph(&g_scratch).unwrap();
        // SAFETY: `core.st` is a live CUDA stream owned by `core`.
        unsafe { stream_synchronize(core.st).unwrap() };

        // Remap the VMM region to the same virtual base, re-record, and replay cleanly.
        super::super::vmm::vmm_map(&mut region, grain, grain, "test prompt").unwrap();
        assert_eq!(region.base, region_base);
        let g_prompt2 = record_with_deps(&mut core, 3, VMM_DEP_PROMPT | VMM_DEP_SCRATCH, |c| {
            // SAFETY: `region_base` was remapped with `grain >= 4096` bytes above.
            unsafe { memset_async_raw(region_base, 0xA5, 4096, c.st)? };
            Ok(())
        })
        .unwrap();
        core.launch_graph(&g_prompt2).unwrap();
        core.launch_graph(&g_scratch).unwrap();
        // SAFETY: `core.st` is a live CUDA stream owned by `core`.
        unsafe { stream_synchronize(core.st).unwrap() };

        drop(region);
    }

    #[test]
    fn trace_flag_gates_diagnostic_vmm_bump_counters_only() {
        let mut core = dummy_core();
        core.phase43_trace = false;
        let kv0 = core.vmm_state.kv_gen;
        core.bump_vmm_gen_site(0);
        assert_eq!(core.vmm_state.kv_gen, kv0 + 1);
        assert_eq!(core.vmm_gen_bumps_by_site[0], 0);

        core.phase43_trace = true;
        core.bump_vmm_gen_site(0);
        assert_eq!(core.vmm_state.kv_gen, kv0 + 2);
        assert_eq!(core.vmm_gen_bumps_by_site[0], 1);
    }

    #[test]
    fn conservative_deps_and_epoch_invalidation() {
        let mut core = dummy_core();
        assert_eq!(site_vmm_deps(CaptureSite::Generic as usize), VMM_DEP_ALL);
        assert_eq!(site_vmm_deps(999), VMM_DEP_ALL);
        assert_ne!(VMM_DEP_ALL & strata_cuda::VMM_DEP_STAGE, 0);

        let scratch_stamp = VmmStamp::capture(VMM_DEP_SCRATCH, &core.vmm_state);
        assert!(scratch_stamp.matches(&core.vmm_state));

        // General bump_vmm_gen() advances `epoch`, so even scratch-only stamps invalidate.
        core.bump_vmm_gen();
        assert!(!scratch_stamp.matches(&core.vmm_state));

        // Unknown site fallback advances `epoch` too.
        let scratch_stamp2 = VmmStamp::capture(VMM_DEP_SCRATCH, &core.vmm_state);
        assert!(scratch_stamp2.matches(&core.vmm_state));
        core.bump_vmm_gen_site(99);
        assert!(!scratch_stamp2.matches(&core.vmm_state));
    }

    #[test]
    fn capturing_token_collects_footprint_and_invalidates_selectively() {
        use strata_cuda::runtime::{device_count, set_device, stream_create_nonblocking, stream_synchronize};
        use strata_cuda::vmm::{vmm_supported, MappedVmm};

        let _cuda_guard = super::super::CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert!(
            device_count().expect("cudaGetDeviceCount failed") > 0,
            "vmm_selective_footprint_invalidation requires a CUDA device"
        );
        set_device(0).unwrap();
        let grain = vmm_supported(0)
            .expect("cuMemGetAllocationGranularity failed")
            .expect("device 0 does not support CUDA VMM");
        assert!(grain >= 4096);

        let mut core = dummy_core();
        core.device = 0;
        core.vmm = true;
        core.grain = grain;
        core.st = stream_create_nonblocking().unwrap();

        let mut region = MappedVmm::new(0, grain);
        super::super::vmm::vmm_reserve(&mut region, 2 * grain).unwrap();
        super::super::vmm::vmm_map(&mut region, 2 * grain, grain, "selective footprint")
            .unwrap();
        assert_eq!(region.mapped, 2 * grain);
        core.prompt_map = region;

        // Capture a low-offset graph ([0..4096)) and a high-offset graph ([grain..grain+4096)).
        let g_low = record_capturing(&mut core, CaptureSite::Generic as usize, |cap| {
            let p = cap.prompt_ptr(0, 4096)?;
            // SAFETY: `p` covers `[0..4096)` inside the mapped prompt region.
            unsafe { cap.memset_async(p, 0x11, 4096) }
        })
        .unwrap();
        let g_high = record_capturing(&mut core, CaptureSite::Generic as usize, |cap| {
            let p = cap.prompt_ptr(grain, 4096)?;
            // SAFETY: `p` covers `[grain..grain+4096)` inside the mapped prompt region.
            unsafe { cap.memset_async(p, 0x22, 4096) }
        })
        .unwrap();

        assert_eq!(
            g_low.footprint(),
            &[FootprintEntry {
                region: VmmRegion::Prompt,
                epoch: 0,
                max_offset: 4096
            }]
        );
        assert_eq!(
            g_high.footprint(),
            &[FootprintEntry {
                region: VmmRegion::Prompt,
                epoch: 0,
                max_offset: grain + 4096
            }]
        );

        core.launch_graph(&g_low).unwrap();
        core.launch_graph(&g_high).unwrap();
        // SAFETY: `core.st` is a live CUDA stream owned by `core`.
        unsafe { stream_synchronize(core.st).unwrap() };

        // Unmap only the second piece (`[grain..2*grain)`), leaving `[0..grain)` mapped.
        super::super::vmm::vmm_unmap(&mut core.prompt_map, grain).unwrap();
        assert_eq!(core.prompt_map.mapped, grain);
        core.record_unmap(VmmRegion::Prompt, core.prompt_map.mapped);

        // `g_high` crossed the unmap boundary -> MUST be refused!
        assert!(core.launch_graph(&g_high).is_err());
        // `g_low` lies completely below `grain` -> MUST remain valid and replay cleanly!
        core.launch_graph(&g_low).unwrap();
        // SAFETY: `core.st` is a live CUDA stream owned by `core`.
        unsafe { stream_synchronize(core.st).unwrap() };

        // Even after remapping back to `2 * grain`, `g_high` remains permanently invalidated
        // because the unmap crossed its captured `[0..grain+4096)` footprint.
        super::super::vmm::vmm_map(
            &mut core.prompt_map,
            2 * grain,
            grain,
            "selective remap",
        )
        .unwrap();
        assert!(core.launch_graph(&g_high).is_err());

        // Now unmap down to `0` -> `g_low` MUST also be refused!
        super::super::vmm::vmm_unmap(&mut core.prompt_map, 0).unwrap();
        core.record_unmap(VmmRegion::Prompt, core.prompt_map.mapped);
        assert!(core.launch_graph(&g_low).is_err());
    }

    #[test]
    fn selective_footprint_ring_buffer_and_overflow_invalidation() {
        use strata_cuda::VmmState;

        let mut st = VmmState::default();
        let e_low = [FootprintEntry {
            region: VmmRegion::Kv,
            epoch: st.region_epoch(VmmRegion::Kv),
            max_offset: 4096,
        }];
        let e_high = [FootprintEntry {
            region: VmmRegion::Kv,
            epoch: st.region_epoch(VmmRegion::Kv),
            max_offset: 65536,
        }];
        assert!(st.footprint_valid(&e_low));
        assert!(st.footprint_valid(&e_high));

        // Unmap down to 16384 -> invalidates e_high (65536 > 16384), preserves e_low (4096 <= 16384).
        st.record_unmap(VmmRegion::Kv, 16384);
        assert!(st.footprint_valid(&e_low));
        assert!(!st.footprint_valid(&e_high));

        // Up to 16 unmaps above 4096 keep e_low valid; > 16 unmaps overflows the bounded ring
        // and conservatively invalidates e_low.
        for _ in 0..15 {
            st.record_unmap(VmmRegion::Kv, 8192);
        }
        assert!(st.footprint_valid(&e_low));
        st.record_unmap(VmmRegion::Kv, 8192);
        assert!(!st.footprint_valid(&e_low));
    }
}
