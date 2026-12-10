//! Minimal CUDA Runtime FFI and RAII wrappers.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::time::Duration;

pub type CudaStreamRaw = *mut c_void;
pub type CudaEventRaw = *mut c_void;

pub const CUDA_SUCCESS: i32 = 0;
pub const CUDA_ERROR_NOT_READY: i32 = 600;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: i32 = 700;
pub const CUDA_ERROR_DEVICE_UNINITIALIZED: i32 = 708;
pub const CUDA_ERROR_ASSERT: i32 = 710;
pub const CUDA_ERROR_HARDWARE_STACK_ERROR: i32 = 714;
pub const CUDA_ERROR_ILLEGAL_INSTRUCTION: i32 = 715;
pub const CUDA_ERROR_MISALIGNED_ADDRESS: i32 = 716;
pub const CUDA_ERROR_INVALID_ADDRESS_SPACE: i32 = 717;
pub const CUDA_ERROR_INVALID_PC: i32 = 718;
pub const CUDA_ERROR_LAUNCH_FAILURE: i32 = 719;
pub const CUDA_ERROR_SYSTEM_NOT_READY: i32 = 802;

/// Returns `true` if the CUDA runtime/driver error code represents a sticky context-corrupting
/// fault (e.g., `CUDA_ERROR_ILLEGAL_ADDRESS = 700`) from which the child process cannot recover.
pub fn is_sticky_cuda_error(code: i32) -> bool {
    matches!(
        code,
        CUDA_ERROR_ILLEGAL_ADDRESS
            | CUDA_ERROR_DEVICE_UNINITIALIZED
            | CUDA_ERROR_ASSERT
            | CUDA_ERROR_HARDWARE_STACK_ERROR
            | CUDA_ERROR_ILLEGAL_INSTRUCTION
            | CUDA_ERROR_MISALIGNED_ADDRESS
            | CUDA_ERROR_INVALID_ADDRESS_SPACE
            | CUDA_ERROR_INVALID_PC
            | CUDA_ERROR_LAUNCH_FAILURE
            | CUDA_ERROR_SYSTEM_NOT_READY
    )
}
pub const CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC: u32 = 0x04;
pub const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
pub const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum CudaError {
    #[error("{what}: {message} (code {code})")]
    Runtime {
        what: String,
        code: i32,
        message: String,
    },
    #[error("{what}: {message} (CUresult {code})")]
    Driver {
        what: String,
        code: i32,
        message: String,
    },
    #[error("{what}: cuBLAS status {status}")]
    Cublas { what: String, status: i32 },
    #[error("{0}")]
    Message(String),
}

impl CudaError {
    pub fn is_sticky(&self) -> bool {
        match self {
            CudaError::Runtime { code, .. } | CudaError::Driver { code, .. } => {
                is_sticky_cuda_error(*code)
            }
            _ => false,
        }
    }
}

pub type Result<T> = std::result::Result<T, CudaError>;

extern "C" {
    fn cudaGetLastError() -> c_int;
    fn cudaGetErrorString(error: c_int) -> *const c_char;
    fn cudaRuntimeGetVersion(runtime_version: *mut c_int) -> c_int;
    fn cudaGetDevice(device: *mut c_int) -> c_int;
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaGetDeviceCount(count: *mut c_int) -> c_int;
    fn cudaSetDeviceFlags(flags: c_uint) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaFree(dev_ptr: *mut c_void) -> c_int;
    fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> c_int;
    fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> c_int;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: CudaStreamRaw,
    ) -> c_int;
    fn cudaMemset(dev_ptr: *mut c_void, value: c_int, count: usize) -> c_int;
    fn cudaMemsetAsync(
        dev_ptr: *mut c_void,
        value: c_int,
        count: usize,
        stream: CudaStreamRaw,
    ) -> c_int;
    fn cudaDeviceSynchronize() -> c_int;
    fn cudaStreamCreateWithFlags(p_stream: *mut CudaStreamRaw, flags: c_uint) -> c_int;
    fn cudaStreamDestroy(stream: CudaStreamRaw) -> c_int;
    fn cudaStreamSynchronize(stream: CudaStreamRaw) -> c_int;
    fn cudaStreamWaitEvent(stream: CudaStreamRaw, event: CudaEventRaw, flags: c_uint) -> c_int;
    fn cudaEventCreateWithFlags(event: *mut CudaEventRaw, flags: c_uint) -> c_int;
    fn cudaEventDestroy(event: CudaEventRaw) -> c_int;
    fn cudaEventRecord(event: CudaEventRaw, stream: CudaStreamRaw) -> c_int;
    fn cudaEventSynchronize(event: CudaEventRaw) -> c_int;
    fn cudaEventQuery(event: CudaEventRaw) -> c_int;
    fn cudaEventElapsedTime(ms: *mut f32, start: CudaEventRaw, end: CudaEventRaw) -> c_int;
}

pub fn error_string(err: i32) -> String {
    // SAFETY: `cudaGetErrorString` accepts any integer error code and returns null or a static C string.
    let ptr = unsafe { cudaGetErrorString(err) };
    if ptr.is_null() {
        format!("CUDA error {err}")
    } else {
        // SAFETY: `ptr` is non-null and CUDA guarantees `cudaGetErrorString` returns static NUL-terminated text.
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    }
}

/// Clears any sticky CUDA runtime error from the calling thread.
pub fn clear_last_error() {
    // SAFETY: `cudaGetLastError` takes no arguments and clears/returns the thread's error state.
    unsafe {
        let _ = cudaGetLastError();
    }
}

/// Checks a CUDA runtime return code; on failure clears sticky error via `cudaGetLastError()`.
pub fn ck(err: i32, what: &str) -> Result<()> {
    if err == CUDA_SUCCESS {
        return Ok(());
    }
    clear_last_error();
    Err(CudaError::Runtime {
        what: what.to_string(),
        code: err,
        message: error_string(err),
    })
}

#[inline]
fn ensure_runtime_init() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let _ = crate::vmm::cu_init();
        let mut ver: c_int = 0;
        // SAFETY: `&mut ver` is a valid out-pointer for `cudaRuntimeGetVersion`.
        let _ = unsafe { cudaRuntimeGetVersion(&mut ver) };
        clear_last_error();
    });
}

pub fn runtime_version() -> Result<i32> {
    ensure_runtime_init();
    let mut ver: c_int = 0;
    // SAFETY: `&mut ver` is a valid out-pointer for `cudaRuntimeGetVersion`.
    let rc = unsafe { cudaRuntimeGetVersion(&mut ver) };
    ck(rc, "cudaRuntimeGetVersion")?;
    Ok(ver)
}

/// Returns the Windows `HMODULE` of the loaded shared CUDA runtime DLL (`nvcudart_hybrid64.dll`
/// on CUDA 13.2+ or `cudart64_<major>.dll` on classic toolkits), or `1` on non-Windows targets.
pub fn cudart_module_handle() -> u64 {
    #[cfg(windows)]
    {
        use std::ffi::CString;
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleA;
        let Ok(ver) = runtime_version() else {
            return 0;
        };
        let major = ver / 1000;
        let mut candidates = vec![
            "nvcudart_hybrid64.dll".to_string(),
            "cudart_hybrid64.dll".to_string(),
        ];
        if major > 0 {
            candidates.push(format!("cudart64_{major}.dll"));
            candidates.push(format!("cudart64_{major}0.dll"));
        }
        for name in candidates {
            if let Ok(cstr) = CString::new(name) {
                // SAFETY: `cstr` is a valid NUL-terminated string passed to Win32 `GetModuleHandleA`.
                let h = unsafe { GetModuleHandleA(cstr.as_ptr().cast()) };
                if !h.is_null() {
                    return h as usize as u64;
                }
            }
        }
        0
    }
    #[cfg(not(windows))]
    {
        1
    }
}

/// Calls `cudaGetLastError()` and returns the raw CUDA error code.
pub fn raw_get_last_error() -> i32 {
    // SAFETY: `cudaGetLastError` takes no arguments and queries the calling thread's error slot.
    unsafe { cudaGetLastError() }
}

/// Triggers a benign, non-sticky `cudaErrorInvalidDevice` (`101`) on the calling thread's
/// `cudart` error slot without touching any GPU context, returning the error code.
pub fn probe_invalid_device_error() -> i32 {
    // SAFETY: `cudaSetDevice(-1)` safely returns `cudaErrorInvalidDevice` without mutating context state.
    unsafe { cudaSetDevice(-1) }
}

pub fn get_device() -> Result<i32> {
    ensure_runtime_init();
    let mut dev: c_int = 0;
    // SAFETY: `&mut dev` is a valid out-pointer for `cudaGetDevice`.
    ck(unsafe { cudaGetDevice(&mut dev) }, "cudaGetDevice")?;
    Ok(dev)
}

pub fn set_device(device: i32) -> Result<()> {
    ensure_runtime_init();
    // SAFETY: `cudaSetDevice` validates `device` and returns an error code if invalid.
    ck(unsafe { cudaSetDevice(device) }, "cudaSetDevice")
}

pub fn device_count() -> Result<i32> {
    ensure_runtime_init();
    let mut count: c_int = 0;
    // SAFETY: `&mut count` is a valid out-pointer for `cudaGetDeviceCount`.
    ck(unsafe { cudaGetDeviceCount(&mut count) }, "cudaGetDeviceCount")?;
    Ok(count)
}

pub fn set_device_flags(flags: u32) -> Result<()> {
    // SAFETY: `cudaSetDeviceFlags` takes plain integer flags for the active device.
    ck(unsafe { cudaSetDeviceFlags(flags) }, "cudaSetDeviceFlags")
}

pub fn mem_get_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    // SAFETY: `&mut free` and `&mut total` are valid out-pointers for `cudaMemGetInfo`.
    ck(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free, total))
}

pub fn malloc(bytes: usize) -> Result<u64> {
    let alloc_bytes = bytes.max(256);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `&mut ptr` is a valid out-pointer for `cudaMalloc`.
    ck(unsafe { cudaMalloc(&mut ptr, alloc_bytes) }, "cudaMalloc")?;
    Ok(ptr as u64)
}

/// # Safety
/// `ptr` must have been allocated by `malloc` (or `0` for a no-op).
pub unsafe fn free(ptr: u64) -> Result<()> {
    if ptr == 0 {
        return Ok(());
    }
    ck(cudaFree(ptr as *mut c_void), "cudaFree")
}

/// Allocates page-locked host memory with a 4x 250 ms retry loop on transient OOM.
pub fn malloc_host(bytes: usize) -> Result<*mut u8> {
    let alloc_bytes = bytes.max(256);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let mut err = CUDA_SUCCESS;
    for attempt in 0..4 {
        // SAFETY: `&mut ptr` is a valid out-pointer for `cudaMallocHost`.
        err = unsafe { cudaMallocHost(&mut ptr, alloc_bytes) };
        if err == CUDA_SUCCESS {
            return Ok(ptr.cast());
        }
        clear_last_error();
        eprintln!(
            "strata-poly: pinned memory ({} bytes): {}, trying again ({}/4)",
            alloc_bytes,
            error_string(err),
            attempt + 1
        );
        std::thread::sleep(Duration::from_millis(250));
    }
    ck(err, "cudaMallocHost")?;
    Ok(ptr.cast())
}

/// Allocates portable, device-mapped pinned host memory (`cudaHostAllocPortable | cudaHostAllocMapped`)
/// for live host/device doorbell communication.
pub fn malloc_host_live(bytes: usize) -> Result<*mut u8> {
    const CUDA_HOST_ALLOC_PORTABLE: c_uint = 0x01;
    const CUDA_HOST_ALLOC_MAPPED: c_uint = 0x02;
    let alloc_bytes = bytes.max(256);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let mut err = CUDA_SUCCESS;
    for attempt in 0..4 {
        err = unsafe {
            cudaHostAlloc(
                &mut ptr,
                alloc_bytes,
                CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED,
            )
        };
        if err == CUDA_SUCCESS {
            return Ok(ptr.cast());
        }
        clear_last_error();
        eprintln!(
            "strata-poly: pinned live memory ({} bytes): {}, trying again ({}/4)",
            alloc_bytes,
            error_string(err),
            attempt + 1
        );
        std::thread::sleep(Duration::from_millis(250));
    }
    ck(err, "cudaHostAlloc")?;
    Ok(ptr.cast())
}

/// # Safety
/// `ptr` must have been allocated by `malloc_host` or `malloc_host_live` (or null for a no-op).
pub unsafe fn free_host(ptr: *mut u8) -> Result<()> {
    if ptr.is_null() {
        return Ok(());
    }
    ck(cudaFreeHost(ptr.cast()), "cudaFreeHost")
}

/// # Safety
/// `dst` must be a valid device address of at least `bytes` bytes, and `src` a valid host pointer.
pub unsafe fn memcpy_h2d_async_raw(
    dst: u64,
    src: *const u8,
    bytes: usize,
    stream: CudaStreamRaw,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    ck(
        cudaMemcpyAsync(
            dst as *mut c_void,
            src.cast(),
            bytes,
            CUDA_MEMCPY_HOST_TO_DEVICE,
            stream,
        ),
        "cudaMemcpyAsync(H2D)",
    )
}

pub fn memcpy_h2d_async(dst: u64, src: &[u8], stream: &CudaStream) -> Result<()> {
    // SAFETY: Caller supplies a valid `dst` device buffer of at least `src.len()` bytes; `src` and `stream` are live.
    unsafe { memcpy_h2d_async_raw(dst, src.as_ptr(), src.len(), stream.as_raw()) }
}

/// # Safety
/// `dst` must be a valid host pointer of at least `bytes` bytes, and `src` a valid device address.
pub unsafe fn memcpy_d2h_async_raw(
    dst: *mut u8,
    src: u64,
    bytes: usize,
    stream: CudaStreamRaw,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    ck(
        cudaMemcpyAsync(
            dst.cast(),
            src as *const c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_HOST,
            stream,
        ),
        "cudaMemcpyAsync(D2H)",
    )
}

pub fn memcpy_d2h_async(dst: &mut [u8], src: u64, stream: &CudaStream) -> Result<()> {
    // SAFETY: Caller supplies a valid `src` device buffer of at least `dst.len()` bytes; `dst` and `stream` are live.
    unsafe { memcpy_d2h_async_raw(dst.as_mut_ptr(), src, dst.len(), stream.as_raw()) }
}

/// # Safety
/// Both `dst` and `src` must be valid device addresses of at least `bytes` bytes.
pub unsafe fn memcpy_d2d_async_raw(
    dst: u64,
    src: u64,
    bytes: usize,
    stream: CudaStreamRaw,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    ck(
        cudaMemcpyAsync(
            dst as *mut c_void,
            src as *const c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_DEVICE,
            stream,
        ),
        "cudaMemcpyAsync(D2D)",
    )
}

pub fn memcpy_d2d_async(dst: u64, src: u64, bytes: usize, stream: &CudaStream) -> Result<()> {
    // SAFETY: Caller guarantees valid device allocations at `dst` and `src` of at least `bytes` bytes on `stream`.
    unsafe { memcpy_d2d_async_raw(dst, src, bytes, stream.as_raw()) }
}

/// # Safety
/// `dst` must be a valid device address of at least `bytes` bytes, and `src` a valid host pointer.
pub unsafe fn memcpy_h2d_sync_raw(dst: u64, src: *const u8, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    ck(
        cudaMemcpy(
            dst as *mut c_void,
            src.cast(),
            bytes,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        ),
        "cudaMemcpy(H2D)",
    )
}

pub fn memcpy_h2d_sync(dst: u64, src: &[u8]) -> Result<()> {
    // SAFETY: Caller guarantees `dst` holds a valid device allocation of at least `src.len()` bytes.
    unsafe { memcpy_h2d_sync_raw(dst, src.as_ptr(), src.len()) }
}

/// # Safety
/// `dst` must be a valid host pointer of at least `bytes` bytes, and `src` a valid device address.
pub unsafe fn memcpy_d2h_sync_raw(dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    ck(
        cudaMemcpy(
            dst.cast(),
            src as *const c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        ),
        "cudaMemcpy(D2H)",
    )
}

pub fn memcpy_d2h_sync(dst: &mut [u8], src: u64) -> Result<()> {
    // SAFETY: Caller guarantees `src` holds a valid device allocation of at least `dst.len()` bytes.
    unsafe { memcpy_d2h_sync_raw(dst.as_mut_ptr(), src, dst.len()) }
}

/// # Safety
/// `dst` must be a valid device address of at least `bytes` bytes.
pub unsafe fn memset_async_raw(
    dst: u64,
    value: i32,
    bytes: usize,
    stream: CudaStreamRaw,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    ck(
        cudaMemsetAsync(dst as *mut c_void, value, bytes, stream),
        "cudaMemsetAsync",
    )
}

pub fn memset_async(dst: u64, value: i32, bytes: usize, stream: &CudaStream) -> Result<()> {
    // SAFETY: Caller guarantees `dst` holds a valid device allocation of at least `bytes` bytes; `stream` is live.
    unsafe { memset_async_raw(dst, value, bytes, stream.as_raw()) }
}

/// # Safety
/// `dst` must be a valid device address of at least `bytes` bytes.
pub unsafe fn memset_sync(dst: u64, value: i32, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    ck(cudaMemset(dst as *mut c_void, value, bytes), "cudaMemset")
}

pub fn device_synchronize() -> Result<()> {
    // SAFETY: `cudaDeviceSynchronize` takes no pointers and waits for work on the current device.
    ck(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")
}

pub fn stream_create_nonblocking() -> Result<CudaStreamRaw> {
    let mut s: CudaStreamRaw = std::ptr::null_mut();
    // SAFETY: `&mut s` is a valid out-pointer for `cudaStreamCreateWithFlags`.
    let rc = unsafe { cudaStreamCreateWithFlags(&mut s, CUDA_STREAM_NON_BLOCKING) };
    ck(rc, "cudaStreamCreateWithFlags")?;
    Ok(s)
}

/// # Safety
/// `stream` must be a valid CUDA stream handle created by CUDA Runtime.
pub unsafe fn stream_destroy(stream: CudaStreamRaw) -> Result<()> {
    if stream.is_null() {
        return Ok(());
    }
    ck(cudaStreamDestroy(stream), "cudaStreamDestroy")
}

/// # Safety
/// `stream` must be a valid CUDA stream handle.
pub unsafe fn stream_synchronize(stream: CudaStreamRaw) -> Result<()> {
    ck(cudaStreamSynchronize(stream), "cudaStreamSynchronize")
}

/// # Safety
/// `stream` and `event` must be valid CUDA handles.
pub unsafe fn stream_wait_event(stream: CudaStreamRaw, event: CudaEventRaw) -> Result<()> {
    ck(cudaStreamWaitEvent(stream, event, 0), "cudaStreamWaitEvent")
}

pub fn event_create_disable_timing() -> Result<CudaEventRaw> {
    let mut ev: CudaEventRaw = std::ptr::null_mut();
    // SAFETY: `&mut ev` is a valid out-pointer for `cudaEventCreateWithFlags`.
    let rc = unsafe { cudaEventCreateWithFlags(&mut ev, CUDA_EVENT_DISABLE_TIMING) };
    ck(rc, "cudaEventCreateWithFlags")?;
    Ok(ev)
}

pub fn event_create_timed() -> Result<CudaEventRaw> {
    let mut ev: CudaEventRaw = std::ptr::null_mut();
    // SAFETY: `&mut ev` is a valid out-pointer for `cudaEventCreateWithFlags`.
    let rc = unsafe { cudaEventCreateWithFlags(&mut ev, 0) };
    ck(rc, "cudaEventCreateWithFlags(timed)")?;
    Ok(ev)
}

/// # Safety
/// `start` and `end` must be valid timed CUDA event handles that have completed.
pub unsafe fn event_elapsed_time(start: CudaEventRaw, end: CudaEventRaw) -> Result<f32> {
    let mut ms = 0.0f32;
    ck(
        cudaEventElapsedTime(&mut ms, start, end),
        "cudaEventElapsedTime",
    )?;
    Ok(ms)
}

/// # Safety
/// `event` must be a valid CUDA event handle.
pub unsafe fn event_destroy(event: CudaEventRaw) -> Result<()> {
    if event.is_null() {
        return Ok(());
    }
    ck(cudaEventDestroy(event), "cudaEventDestroy")
}

/// # Safety
/// `event` and `stream` must be valid CUDA handles.
pub unsafe fn event_record(event: CudaEventRaw, stream: CudaStreamRaw) -> Result<()> {
    ck(cudaEventRecord(event, stream), "cudaEventRecord")
}

/// # Safety
/// `event` must be a valid CUDA event handle.
pub unsafe fn event_synchronize(event: CudaEventRaw) -> Result<()> {
    ck(cudaEventSynchronize(event), "cudaEventSynchronize")
}

/// Returns `Ok(true)` if the event has completed, `Ok(false)` on `cudaErrorNotReady`, or `Err`.
///
/// # Safety
/// `event` must be a valid CUDA event handle.
pub unsafe fn event_query(event: CudaEventRaw) -> Result<bool> {
    let rc = cudaEventQuery(event);
    if rc == CUDA_SUCCESS {
        Ok(true)
    } else if rc == CUDA_ERROR_NOT_READY {
        Ok(false)
    } else {
        ck(rc, "cudaEventQuery")?;
        unreachable!()
    }
}

/// RAII wrapper for a `cudaStreamNonBlocking` CUDA stream.
pub struct CudaStream {
    raw: CudaStreamRaw,
    device: i32,
}

// SAFETY: `cudaStream_t` is an opaque CUDA handle safe to move and share for stream-ordered CUDA calls.
unsafe impl Send for CudaStream {}
// SAFETY: Concurrent CUDA runtime stream APIs are thread-safe per CUDA specification.
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new_nonblocking() -> Result<Self> {
        let device = get_device()?;
        Ok(Self {
            raw: stream_create_nonblocking()?,
            device,
        })
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn as_raw(&self) -> CudaStreamRaw {
        self.raw
    }

    pub fn synchronize(&self) -> Result<()> {
        let _guard = OnCard::new(self.device, true)?;
        // SAFETY: `self.raw` is a live CUDA stream owned by `self`.
        unsafe { stream_synchronize(self.raw) }
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        let _guard = OnCard::new(self.device, true)?;
        // SAFETY: `self.raw` is a live `CudaStream` and `event.as_raw()` is a live `CudaEvent`.
        unsafe { stream_wait_event(self.raw, event.as_raw()) }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _guard = OnCard::new(self.device, true);
            // SAFETY: `self.raw` is owned exclusively by `self` and destroyed once here.
            unsafe {
                let _ = cudaStreamDestroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// RAII wrapper for a CUDA event (`cudaEventDisableTiming` or timed).
pub struct CudaEvent {
    raw: CudaEventRaw,
    device: i32,
}

// SAFETY: CUDA event handles are thread-safe to send across threads and query/record on streams.
unsafe impl Send for CudaEvent {}
// SAFETY: CUDA event handles may be queried or waited on from any thread once created.
unsafe impl Sync for CudaEvent {}

impl Default for CudaEvent {
    fn default() -> Self {
        Self::empty()
    }
}

impl CudaEvent {
    /// Creates an empty (uninitialized) `CudaEvent` placeholder without calling into CUDA.
    pub const fn empty() -> Self {
        Self {
            raw: std::ptr::null_mut(),
            device: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_null()
    }

    pub fn new_disable_timing() -> Result<Self> {
        let device = get_device()?;
        Ok(Self {
            raw: event_create_disable_timing()?,
            device,
        })
    }

    pub fn new_timed() -> Result<Self> {
        let device = get_device()?;
        Ok(Self {
            raw: event_create_timed()?,
            device,
        })
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub(crate) fn as_raw(&self) -> CudaEventRaw {
        self.raw
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        if self.raw.is_null() {
            return Err(CudaError::Message("CudaEvent is uninitialized".to_string()));
        }
        // SAFETY: `self.raw` is a live CUDA event and `stream.as_raw()` is a live `CudaStream`.
        unsafe { event_record(self.raw, stream.as_raw()) }
    }

    /// # Safety
    /// `stream` must be a valid CUDA stream handle.
    pub unsafe fn record_raw(&self, stream: CudaStreamRaw) -> Result<()> {
        if self.raw.is_null() {
            return Err(CudaError::Message("CudaEvent is uninitialized".to_string()));
        }
        event_record(self.raw, stream)
    }

    /// Enqueues a wait on this event onto a raw CUDA stream handle.
    ///
    /// # Safety
    /// `stream` must be a valid CUDA stream handle.
    pub unsafe fn wait_on_raw(&self, stream: CudaStreamRaw) -> Result<()> {
        if self.raw.is_null() {
            return Err(CudaError::Message("CudaEvent is uninitialized".to_string()));
        }
        stream_wait_event(stream, self.raw)
    }

    pub fn synchronize(&self) -> Result<()> {
        if self.raw.is_null() {
            return Err(CudaError::Message("CudaEvent is uninitialized".to_string()));
        }
        let _guard = OnCard::new(self.device, true)?;
        // SAFETY: `self.raw` is a live CUDA event on `self.device`.
        unsafe { event_synchronize(self.raw) }
    }

    pub fn query(&self) -> Result<bool> {
        if self.raw.is_null() {
            return Err(CudaError::Message("CudaEvent is uninitialized".to_string()));
        }
        let _guard = OnCard::new(self.device, true)?;
        // SAFETY: `self.raw` is a live CUDA event on `self.device`.
        unsafe { event_query(self.raw) }
    }

    pub fn elapsed_time(&self, end: &CudaEvent) -> Result<f32> {
        if self.raw.is_null() || end.raw.is_null() {
            return Err(CudaError::Message("CudaEvent is uninitialized".to_string()));
        }
        // SAFETY: Both `self.raw` and `end.raw` are live CUDA events; CUDA validates timing/completion.
        unsafe { event_elapsed_time(self.raw, end.raw) }
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _guard = OnCard::new(self.device, true);
            // SAFETY: `self.raw` is owned exclusively by `self` and destroyed once here.
            unsafe {
                let _ = cudaEventDestroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// RAII wrapper for a `cudaMalloc` device allocation.
pub struct DeviceBuffer {
    ptr: u64,
    len: usize,
    device: i32,
}

// SAFETY: `DeviceBuffer` exclusively owns an opaque CUDA device pointer safe to transfer across threads.
unsafe impl Send for DeviceBuffer {}
// SAFETY: Immutable metadata/address queries on `DeviceBuffer` do not race on host memory.
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let device = get_device()?;
        let ptr = malloc(bytes)?;
        Ok(Self {
            ptr,
            len: bytes,
            device,
        })
    }

    pub fn device(&self) -> i32 {
        self.device
    }

    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _guard = OnCard::new(self.device, true);
            // SAFETY: `self.ptr` was allocated via `cudaMalloc`, is non-zero, and freed once here.
            unsafe {
                let _ = cudaFree(self.ptr as *mut c_void);
            }
            self.ptr = 0;
        }
    }
}

/// RAII wrapper for a `cudaMallocHost` page-locked host allocation.
pub struct PinnedBuffer {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `PinnedBuffer` exclusively owns a page-locked host allocation safe to transfer across threads.
unsafe impl Send for PinnedBuffer {}
// SAFETY: `&PinnedBuffer` only exposes shared slice access (`&[u8]`) synchronized by Rust borrowing rules.
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let ptr = malloc_host(bytes)?;
        Ok(Self { ptr, len: bytes })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` points to a valid `self.len`-byte allocation alive for `&self`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.ptr` points to an exclusively borrowed `self.len`-byte allocation alive for `&mut self`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated via `cudaMallocHost`, is non-null, and freed once here.
            unsafe {
                let _ = cudaFreeHost(self.ptr.cast());
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// RAII guard that temporarily sets the CUDA device when `split` is true and restores the
/// caller's previous device on drop.
pub struct OnCard {
    split: bool,
    was: i32,
}

impl OnCard {
    pub fn new(device: i32, split: bool) -> Result<Self> {
        if !split {
            return Ok(Self {
                split: false,
                was: 0,
            });
        }
        let was = get_device()?;
        set_device(device)?;
        Ok(Self { split: true, was })
    }
}

impl Drop for OnCard {
    fn drop(&mut self) {
        if self.split {
            // SAFETY: `self.was` is the valid CUDA device ordinal captured in `OnCard::new`.
            unsafe {
                let _ = cudaSetDevice(self.was);
            }
        }
    }
}
