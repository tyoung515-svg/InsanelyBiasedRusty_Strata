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

pub const VMM_DEP_KV: u8 = 1 << 0;
pub const VMM_DEP_ARENA: u8 = 1 << 1;
pub const VMM_DEP_STAGE: u8 = 1 << 2;
pub const VMM_DEP_PROMPT: u8 = 1 << 3;
pub const VMM_DEP_SCRATCH: u8 = 1 << 4;
pub const VMM_DEP_ALL: u8 =
    VMM_DEP_KV | VMM_DEP_ARENA | VMM_DEP_STAGE | VMM_DEP_PROMPT | VMM_DEP_SCRATCH;

/// Logical VMM-backed memory region tracked by [`Capturing`] footprint stamps.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VmmRegion {
    Kv = 0,
    Arena = 1,
    Stage = 2,
    Prompt = 3,
    Scratch = 4,
}

impl VmmRegion {
    pub const COUNT: usize = 5;

    #[inline]
    pub const fn dep_bit(self) -> u8 {
        match self {
            Self::Kv => VMM_DEP_KV,
            Self::Arena => VMM_DEP_ARENA,
            Self::Stage => VMM_DEP_STAGE,
            Self::Prompt => VMM_DEP_PROMPT,
            Self::Scratch => VMM_DEP_SCRATCH,
        }
    }
}

/// Captured VMM footprint entry `(region, epoch, max_offset)` collected from device-pointer accessors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FootprintEntry {
    pub region: VmmRegion,
    pub epoch: u64,
    pub max_offset: usize,
}

const UNMAP_RING_CAP: usize = 16;

/// Per-region VMM generation counters, active scratch pointer identity, global epoch,
/// and bounded per-region unmap watermarks for selective footprint invalidation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmmState {
    pub kv_gen: u64,
    pub arena_gen: u64,
    pub stage_gen: u64,
    pub prompt_gen: u64,
    pub scratch_ptr: u64,
    pub epoch: u64,
    pub region_unmap_gen: [u64; VmmRegion::COUNT],
    pub region_unmaps: [[(u64, usize); UNMAP_RING_CAP]; VmmRegion::COUNT],
}

impl Default for VmmState {
    fn default() -> Self {
        Self {
            kv_gen: 1,
            arena_gen: 1,
            stage_gen: 1,
            prompt_gen: 1,
            scratch_ptr: 0,
            epoch: 1,
            region_unmap_gen: [0; VmmRegion::COUNT],
            region_unmaps: [[(0, usize::MAX); UNMAP_RING_CAP]; VmmRegion::COUNT],
        }
    }
}

impl VmmState {
    /// Records an unmap shrinking `region` to `new_mapped` bytes in the bounded watermark ring.
    pub fn record_unmap(&mut self, region: VmmRegion, new_mapped: usize) {
        let idx = region as usize;
        let g = self.region_unmap_gen[idx].wrapping_add(1);
        self.region_unmap_gen[idx] = g;
        let slot = (g as usize) % UNMAP_RING_CAP;
        self.region_unmaps[idx][slot] = (g, new_mapped);
    }

    #[inline]
    pub fn region_epoch(&self, region: VmmRegion) -> u64 {
        self.region_unmap_gen[region as usize]
    }

    /// Returns `true` iff no unmap since each entry's captured `epoch` crossed `[0..max_offset)`.
    pub fn footprint_valid(&self, entries: &[FootprintEntry]) -> bool {
        for &e in entries {
            let idx = e.region as usize;
            let cur_g = self.region_unmap_gen[idx];
            if cur_g == e.epoch {
                continue;
            }
            let diff = cur_g.wrapping_sub(e.epoch);
            if diff > UNMAP_RING_CAP as u64 {
                return false;
            }
            for step in 1..=diff {
                let target_g = e.epoch.wrapping_add(step);
                let slot = (target_g as usize) % UNMAP_RING_CAP;
                let (rec_g, new_mapped) = self.region_unmaps[idx][slot];
                if rec_g != target_g || new_mapped < e.max_offset {
                    return false;
                }
            }
        }
        true
    }
}

/// Captured per-region VMM dependency stamp attached to a `CudaGraphExec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct VmmStamp {
    pub deps: u8,
    pub kv_gen: u64,
    pub arena_gen: u64,
    pub stage_gen: u64,
    pub prompt_gen: u64,
    pub scratch_ptr: u64,
    pub epoch: u64,
}

impl VmmStamp {
    #[inline]
    pub fn capture(deps: u8, state: &VmmState) -> Self {
        Self {
            deps,
            kv_gen: state.kv_gen,
            arena_gen: state.arena_gen,
            stage_gen: state.stage_gen,
            prompt_gen: state.prompt_gen,
            scratch_ptr: state.scratch_ptr,
            epoch: state.epoch,
        }
    }

    #[inline]
    pub fn matches(&self, cur: &VmmState) -> bool {
        if self.deps == 0 || self.epoch != cur.epoch {
            return false;
        }
        if (self.deps & VMM_DEP_KV) != 0 && self.kv_gen != cur.kv_gen {
            return false;
        }
        if (self.deps & VMM_DEP_ARENA) != 0 && self.arena_gen != cur.arena_gen {
            return false;
        }
        if (self.deps & VMM_DEP_STAGE) != 0 && self.stage_gen != cur.stage_gen {
            return false;
        }
        if (self.deps & VMM_DEP_PROMPT) != 0 && self.prompt_gen != cur.prompt_gen {
            return false;
        }
        if (self.deps & VMM_DEP_SCRATCH) != 0 && self.scratch_ptr != cur.scratch_ptr {
            return false;
        }
        true
    }
}

/// RAII wrapper for an instantiated `cudaGraphExec_t`.
pub struct CudaGraphExec {
    raw: *mut c_void,
    device: i32,
    vmm_gen: u64,
    vmm_stamp: VmmStamp,
    slot_deps: Vec<(usize, u64)>,
    footprint: Vec<FootprintEntry>,
    selective_footprint: bool,
}

// SAFETY: `cudaGraphExec_t` is an opaque CUDA runtime handle safe to transfer across threads.
unsafe impl Send for CudaGraphExec {}
// SAFETY: `cudaGraphLaunch` executes on a caller-provided stream without unsynchronized Rust aliasing.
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

    pub fn vmm_stamp(&self) -> VmmStamp {
        self.vmm_stamp
    }

    pub fn set_vmm_stamp(&mut self, stamp: VmmStamp) {
        self.vmm_stamp = stamp;
    }

    pub fn slot_deps(&self) -> &[(usize, u64)] {
        &self.slot_deps
    }

    pub fn set_slot_deps(&mut self, deps: Vec<(usize, u64)>) {
        self.slot_deps = deps;
    }

    pub fn footprint(&self) -> &[FootprintEntry] {
        &self.footprint
    }

    pub fn selective_footprint(&self) -> bool {
        self.selective_footprint
    }

    pub fn set_footprint(&mut self, footprint: Vec<FootprintEntry>, selective: bool) {
        self.footprint = footprint;
        self.selective_footprint = selective;
    }

    pub fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn launch(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: `stream` is a live `CudaStream` belonging to this executable's device context.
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
            // SAFETY: `self.raw` is owned exclusively by `self` and destroyed once on drop.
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
            // SAFETY: `self.stream` is actively capturing; `g` receives any partial graph to clean up.
            let rc = unsafe { cudaStreamEndCapture(self.stream, &mut g) };
            if rc == CUDA_SUCCESS && !g.is_null() {
                // SAFETY: `g` was just returned by `cudaStreamEndCapture` and is uniquely owned here.
                unsafe {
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
    // SAFETY: `stream` is a live `CudaStream` whose raw handle stays valid for the duration of capture.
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
        vmm_stamp: VmmStamp::default(),
        slot_deps: Vec::new(),
        footprint: Vec::new(),
        selective_footprint: false,
    })
}
