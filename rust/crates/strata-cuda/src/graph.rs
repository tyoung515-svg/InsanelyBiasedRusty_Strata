//! CUDA Graph capture, instantiation, and launch wrappers.

use std::ffi::{c_int, c_ulonglong, c_void};

use crate::runtime::{
    ck, clear_last_error, get_device, CudaStream, CudaStreamRaw, OnCard, Result,
    CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL, CUDA_SUCCESS,
};

extern "C" {
    fn cudaStreamBeginCapture(stream: CudaStreamRaw, mode: c_int) -> c_int;
    fn cudaStreamEndCapture(stream: CudaStreamRaw, p_graph: *mut *mut c_void) -> c_int;
    fn cudaGraphInstantiateWithFlags(
        p_graph_exec: *mut *mut c_void,
        graph: *mut c_void,
        flags: c_ulonglong,
    ) -> c_int;
    fn cudaGraphDestroy(graph: *mut c_void) -> c_int;
    fn cudaGraphExecDestroy(graph_exec: *mut c_void) -> c_int;
    fn cudaGraphLaunch(graph_exec: *mut c_void, stream: CudaStreamRaw) -> c_int;
}

/// RAII wrapper for an instantiated `cudaGraphExec_t`.
pub struct CudaGraphExec {
    raw: *mut c_void,
    device: i32,
    vmm_gen: u64,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn vmm_gen(&self) -> u64 {
        self.vmm_gen
    }

    pub fn set_vmm_gen(&mut self, gen: u64) {
        self.vmm_gen = gen;
    }

    pub fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        unsafe { self.launch_raw(stream.as_raw()) }
    }

    /// # Safety
    /// `stream` must be a valid CUDA stream handle.
    pub unsafe fn launch_raw(&self, stream: CudaStreamRaw) -> Result<()> {
        ck(cudaGraphLaunch(self.raw, stream), "cudaGraphLaunch")
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _guard = OnCard::new(self.device, true);
            unsafe {
                let _ = cudaGraphExecDestroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

struct CaptureGuard {
    stream: CudaStreamRaw,
    active: bool,
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        if self.active {
            let mut g: *mut c_void = std::ptr::null_mut();
            unsafe {
                if cudaStreamEndCapture(self.stream, &mut g) == CUDA_SUCCESS && !g.is_null() {
                    let _ = cudaGraphDestroy(g);
                }
            }
            clear_last_error();
        }
    }
}

/// Captures work enqueued on `stream` with `cudaStreamCaptureModeThreadLocal` and instantiates
/// an executable CUDA Graph. On error or panic inside `f`, ends capture, destroys any partial
/// graph, and clears `cudaGetLastError()`.
pub fn capture_and_instantiate<F>(stream: &CudaStream, f: F) -> Result<CudaGraphExec>
where
    F: FnOnce() -> Result<()>,
{
    unsafe { capture_and_instantiate_raw(stream.as_raw(), f) }
}

/// Raw-stream variant of [`capture_and_instantiate`].
///
/// # Safety
/// `stream` must be a valid non-null CUDA stream handle.
pub unsafe fn capture_and_instantiate_raw<F>(stream: CudaStreamRaw, f: F) -> Result<CudaGraphExec>
where
    F: FnOnce() -> Result<()>,
{
    let device = get_device()?;
    ck(
        cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL),
        "cudaStreamBeginCapture",
    )?;
    let mut guard = CaptureGuard {
        stream,
        active: true,
    };
    f()?;
    guard.active = false;

    let mut g: *mut c_void = std::ptr::null_mut();
    ck(cudaStreamEndCapture(stream, &mut g), "cudaStreamEndCapture")?;

    let mut exec: *mut c_void = std::ptr::null_mut();
    let made = cudaGraphInstantiateWithFlags(&mut exec, g, 0);
    if !g.is_null() {
        let _ = cudaGraphDestroy(g);
    }
    ck(made, "cudaGraphInstantiateWithFlags")?;
    Ok(CudaGraphExec {
        raw: exec,
        device,
        vmm_gen: 0,
    })
}
