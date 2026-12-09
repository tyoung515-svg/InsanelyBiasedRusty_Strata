//! Minimal cuBLAS handle wrapper.

use std::ffi::{c_int, c_void};

use crate::runtime::{get_device, CudaError, CudaStream, CudaStreamRaw, OnCard, Result};

const CUBLAS_STATUS_SUCCESS: c_int = 0;

extern "C" {
    fn cublasCreate_v2(handle: *mut *mut c_void) -> c_int;
    fn cublasDestroy_v2(handle: *mut c_void) -> c_int;
    fn cublasSetStream_v2(handle: *mut c_void, stream_id: CudaStreamRaw) -> c_int;
}

fn blas_ck(status: c_int, what: &str) -> Result<()> {
    if status == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(CudaError::Cublas {
            what: what.to_string(),
            status,
        })
    }
}

/// RAII wrapper around `cublasHandle_t`.
pub struct CublasHandle {
    raw: *mut c_void,
    device: i32,
}

// SAFETY: `cublasHandle_t` synchronization is serialized by caller/`OnCard` context on CUDA runtime thread-safe handles.
unsafe impl Send for CublasHandle {}
// SAFETY: `CublasHandle` methods only call thread-safe CUDA/cuBLAS stream APIs on its handle.
unsafe impl Sync for CublasHandle {}

impl CublasHandle {
    pub fn new(stream: &CudaStream) -> Result<Self> {
        // SAFETY: `stream` is a live `CudaStream` whose raw handle remains valid during handle creation.
        unsafe { Self::from_raw_stream(stream.as_raw()) }
    }

    /// Creates a cuBLAS handle bound to `stream`.
    ///
    /// # Safety
    /// `stream` must be a valid CUDA stream handle (or null for default stream).
    pub unsafe fn from_raw_stream(stream: CudaStreamRaw) -> Result<Self> {
        let device = get_device()?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        blas_ck(cublasCreate_v2(&mut raw), "cublasCreate_v2")?;
        let s = cublasSetStream_v2(raw, stream);
        if s != CUBLAS_STATUS_SUCCESS {
            let _ = cublasDestroy_v2(raw);
            blas_ck(s, "cublasSetStream_v2")?;
        }
        Ok(Self { raw, device })
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn set_stream(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: `stream` is a live `CudaStream` whose raw handle is valid for this call.
        unsafe { self.set_stream_raw(stream.as_raw()) }
    }

    /// # Safety
    /// `stream` must be a valid CUDA stream handle.
    pub unsafe fn set_stream_raw(&self, stream: CudaStreamRaw) -> Result<()> {
        blas_ck(cublasSetStream_v2(self.raw, stream), "cublasSetStream_v2")
    }

    pub fn as_raw(&self) -> *mut c_void {
        self.raw
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _guard = OnCard::new(self.device, true);
            // SAFETY: `self.raw` is non-null, owned solely by `self`, and destroyed once here.
            unsafe {
                let _ = cublasDestroy_v2(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}
