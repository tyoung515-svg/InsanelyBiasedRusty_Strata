use std::time::Instant;

use anyhow::Result;
use strata_cuda::CudaGraphExec;

use super::EngineCore;

/// Record CUDA work on `core.st` into an instantiated executable graph.
///
/// Mirrors `Engine::record` in `src/poly/engine.cpp`. Always resets
/// `core.recording` back to `false` on error or panic.
pub fn record(
    core: &mut EngineCore,
    work: impl FnMut(&mut EngineCore) -> Result<()>,
) -> Result<CudaGraphExec> {
    record_site(core, 0, work)
}

/// Record CUDA work and attribute the graph capture to `site`:
/// `0=draft, 1=heads, 2=shared, 3=tail, 4=card_moe, 5=passes, 6=eval_tail, 7=rows_heads`.
pub fn record_site(
    core: &mut EngineCore,
    site: usize,
    mut work: impl FnMut(&mut EngineCore) -> Result<()>,
) -> Result<CudaGraphExec> {
    let t0 = Instant::now();
    core.recording = true;
    let stream = core.st;
    let mut work_err: Option<anyhow::Error> = None;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        strata_cuda::capture_and_instantiate_raw(stream, || {
            if let Err(e) = work(core) {
                work_err = Some(e);
                return Err(strata_cuda::CudaError::Message(
                    "graph capture aborted".to_string(),
                ));
            }
            Ok(())
        })
    }));
    core.recording = false;

    match outcome {
        Ok(Ok(mut exec)) => {
            exec.set_vmm_gen(core.vmm_gen);
            core.recorded = true;
            core.graph_records_total += 1;
            core.graph_record_ms_total += t0.elapsed().as_secs_f64() * 1000.0;
            if site < core.graph_records_by_site.len() {
                core.graph_records_by_site[site] += 1;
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
        let p = std::env::temp_dir().join(format!("strata_graph_test_{}.gguf", std::process::id()));
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&p, &buf).unwrap();
        let shards = Shards::open(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        EngineCore::new(shards, None, EngineOptions::default(), 0)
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
}
