use anyhow::Result;
use strata_cuda::CudaGraphExec;

use super::EngineCore;

/// Record CUDA work on `core.st` into an instantiated executable graph.
///
/// Mirrors `Engine::record` in `src/poly/engine.cpp`. Always resets
/// `core.recording` back to `false` on error or panic.
pub fn record(
    core: &mut EngineCore,
    mut work: impl FnMut(&mut EngineCore) -> Result<()>,
) -> Result<CudaGraphExec> {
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
        Ok(Ok(exec)) => {
            core.recorded = true;
            Ok(exec)
        }
        Ok(Err(err)) => Err(work_err.unwrap_or_else(|| err.into())),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}
