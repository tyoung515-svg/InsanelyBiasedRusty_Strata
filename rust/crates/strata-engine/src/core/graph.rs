use std::time::Instant;

use anyhow::Result;
use strata_cuda::{
    CudaGraphExec, VmmStamp, VMM_DEP_ALL, VMM_DEP_ARENA, VMM_DEP_KV, VMM_DEP_SCRATCH,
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
}
