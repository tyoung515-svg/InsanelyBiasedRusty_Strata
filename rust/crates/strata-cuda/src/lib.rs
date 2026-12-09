//! Minimal Rust FFI for CUDA Runtime, CUDA Driver VMM, CUDA Graphs, cuBLAS,
//! and Windows/host platform primitives (`cpu_topology`, `direct_file`, `memory`, `stage_copy`).

#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod blas;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod graph;
pub mod platform;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod runtime;
#[deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]
pub mod vmm;

pub use blas::CublasHandle;
pub use graph::{
    capture_and_instantiate, capture_and_instantiate_raw, CudaGraphExec, FootprintEntry,
    VmmRegion, VmmStamp, VmmState, VMM_DEP_ALL, VMM_DEP_ARENA, VMM_DEP_KV, VMM_DEP_PROMPT,
    VMM_DEP_SCRATCH, VMM_DEP_STAGE,
};
pub use platform::cpu_topology::{
    default_threads, detect_win32_cpu_topology, lower_background_thread_priority,
    no_power_throttling, parse_linux_cpulist, parse_win32_processor_info_ex,
    recommend_linux_default_threads, recommend_poly_threads, summarize_cpu_topology, CpuCoreDesc,
    CpuTopologySummary,
};
pub use platform::direct_file::{now_us, AlignedBuf, Completion, DirectFile, ALIGNMENT, WAKE_TAG};
pub use platform::memory::{
    advise_willneed_fd, advise_willneed_ptr, file_cache_keeps, gpu_shared_memory_budget,
    lock_resident, lock_resident_ranges, proc_io_sample, ram_available, read_ahead_enabled,
    total_physical_memory, unlock_resident, LockResult, ProcIo,
};
pub use platform::stage_copy::{stage_copy_streaming, stage_copy_streaming_available};
pub use runtime::{
    ck, clear_last_error, device_count, device_synchronize, error_string,
    event_create_disable_timing, event_create_timed, event_destroy, event_elapsed_time,
    event_query, event_record, event_synchronize,
    free, free_host, get_device, malloc, malloc_host, mem_get_info, memcpy_d2d_async,
    memcpy_d2d_async_raw, memcpy_d2h_async, memcpy_d2h_async_raw, memcpy_d2h_sync,
    memcpy_d2h_sync_raw, memcpy_h2d_async, memcpy_h2d_async_raw, memcpy_h2d_sync,
    memcpy_h2d_sync_raw, memset_async, memset_async_raw, memset_sync, set_device, set_device_flags,
    stream_create_nonblocking, stream_destroy, stream_synchronize, stream_wait_event, CudaError,
    CudaEvent, CudaEventRaw, CudaStream, CudaStreamRaw, DeviceBuffer, OnCard, PinnedBuffer, Result,
    CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC, CUDA_ERROR_NOT_READY, CUDA_EVENT_DISABLE_TIMING,
    CUDA_MEMCPY_DEVICE_TO_DEVICE, CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
    CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL, CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS,
};
pub use vmm::{cu_ck, cu_device_get, cu_init, vmm_supported, MappedVmm};
