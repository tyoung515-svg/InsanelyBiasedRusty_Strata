//! CUDA Driver Virtual Memory Management (VMM) FFI and `MappedVmm` RAII wrapper.

use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr};

use crate::runtime::{clear_last_error, CudaError, OnCard, Result};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = c_ulonglong;
pub type CuMemGenericAllocationHandle = c_ulonglong;

pub const CU_SUCCESS: CuResult = 0;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
pub const CU_MEM_ALLOCATION_TYPE_PINNED: u32 = 0x1;
pub const CU_MEM_HANDLE_TYPE_NONE: u32 = 0x0;
pub const CU_MEM_LOCATION_TYPE_DEVICE: u32 = 0x1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: u32 = 0x3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: u32 = 0x0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemLocation {
    pub r#type: u32,
    pub id: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemAllocFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CuMemAllocationProp {
    pub r#type: u32,
    pub requested_handle_types: u32,
    pub location: CuMemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: CuMemAllocFlags,
}

impl Default for CuMemAllocationProp {
    fn default() -> Self {
        Self {
            r#type: 0,
            requested_handle_types: 0,
            location: CuMemLocation::default(),
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: CuMemAllocFlags::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CuMemAccessDesc {
    pub location: CuMemLocation,
    pub flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<CuMemLocation>() == 8);
    assert!(std::mem::size_of::<CuMemAllocationProp>() == 32);
    assert!(std::mem::size_of::<CuMemAccessDesc>() == 12);
};

extern "C" {
    fn cuInit(flags: c_uint) -> CuResult;
    fn cuDeviceGet(device: *mut CuDevice, ordinal: c_int) -> CuResult;
    fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: CuDevice) -> CuResult;
    fn cuGetErrorString(error: CuResult, p_str: *mut *const c_char) -> CuResult;
    fn cuMemGetAllocationGranularity(
        granularity: *mut usize,
        prop: *const CuMemAllocationProp,
        option: u32,
    ) -> CuResult;
    fn cuMemAddressReserve(
        ptr: *mut CuDevicePtr,
        size: usize,
        alignment: usize,
        addr: CuDevicePtr,
        flags: c_ulonglong,
    ) -> CuResult;
    fn cuMemAddressFree(ptr: CuDevicePtr, size: usize) -> CuResult;
    fn cuMemCreate(
        handle: *mut CuMemGenericAllocationHandle,
        size: usize,
        prop: *const CuMemAllocationProp,
        flags: c_ulonglong,
    ) -> CuResult;
    fn cuMemRelease(handle: CuMemGenericAllocationHandle) -> CuResult;
    fn cuMemMap(
        ptr: CuDevicePtr,
        size: usize,
        offset: usize,
        handle: CuMemGenericAllocationHandle,
        flags: c_ulonglong,
    ) -> CuResult;
    fn cuMemUnmap(ptr: CuDevicePtr, size: usize) -> CuResult;
    fn cuMemSetAccess(
        ptr: CuDevicePtr,
        size: usize,
        desc: *const CuMemAccessDesc,
        count: usize,
    ) -> CuResult;
}

pub fn cu_error_string(code: CuResult) -> String {
    let mut ptr: *const c_char = std::ptr::null();
    // SAFETY: `&mut ptr` is a valid out-pointer for `cuGetErrorString`.
    let rc = unsafe { cuGetErrorString(code, &mut ptr) };
    if rc == CU_SUCCESS && !ptr.is_null() {
        // SAFETY: CUDA guarantees the string returned by `cuGetErrorString` is static NUL-terminated text.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    } else {
        "a CUDA driver error".to_string()
    }
}

pub fn cu_ck(r: CuResult, what: &str) -> Result<()> {
    if r == CU_SUCCESS {
        return Ok(());
    }
    Err(CudaError::Driver {
        what: what.to_string(),
        code: r,
        message: cu_error_string(r),
    })
}

pub fn cu_init() -> Result<()> {
    // SAFETY: `cuInit(0)` is safe to invoke any number of times per CUDA Driver API.
    cu_ck(unsafe { cuInit(0) }, "cuInit")
}

pub fn cu_device_get(ordinal: i32) -> Result<i32> {
    let mut dev: CuDevice = 0;
    // SAFETY: `&mut dev` is a valid out-pointer for `cuDeviceGet`.
    cu_ck(unsafe { cuDeviceGet(&mut dev, ordinal) }, "cuDeviceGet")?;
    Ok(dev)
}

/// Checks if CUDA Driver VMM is supported on `device` (ordinal) and returns the minimum
/// allocation granularity in bytes if supported.
pub fn vmm_supported(device: i32) -> Result<Option<usize>> {
    cu_init()?;
    let mut cu_dev: CuDevice = 0;
    // SAFETY: `&mut cu_dev` is a valid out-pointer for `cuDeviceGet`.
    if unsafe { cuDeviceGet(&mut cu_dev, device) } != CU_SUCCESS {
        return Ok(None);
    }
    let mut supported: c_int = 0;
    // SAFETY: `&mut supported` is a valid out-pointer for `cuDeviceGetAttribute`.
    if unsafe {
        cuDeviceGetAttribute(
            &mut supported,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            cu_dev,
        )
    } != CU_SUCCESS
        || supported == 0
    {
        return Ok(None);
    }
    let prop = CuMemAllocationProp {
        r#type: CU_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
        location: CuMemLocation {
            r#type: CU_MEM_LOCATION_TYPE_DEVICE,
            id: device,
        },
        win32_handle_meta_data: std::ptr::null_mut(),
        alloc_flags: CuMemAllocFlags::default(),
    };
    let mut grain: usize = 0;
    // SAFETY: `&mut grain` and `&prop` point to initialized locals for `cuMemGetAllocationGranularity`.
    if unsafe { cuMemGetAllocationGranularity(&mut grain, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) }
        == CU_SUCCESS
        && grain > 0
    {
        Ok(Some(grain))
    } else {
        Ok(None)
    }
}

#[inline]
fn up_to(n: usize, grain: usize) -> usize {
    if grain == 0 {
        return n;
    }
    let rem = n % grain;
    if rem == 0 {
        n
    } else {
        n + (grain - rem)
    }
}

/// Virtual-address-stable CUDA VMM allocation that can grow (`map`) and shrink (`unmap`)
/// in `grain`-aligned physical pieces while keeping `base` constant.
pub struct MappedVmm {
    pub base: u64,
    pub reserved: usize,
    pub mapped: usize,
    pub grain: usize,
    pub device: i32,
    pub pieces: Vec<(u64, usize)>,
}

impl MappedVmm {
    pub fn new(device: i32, grain: usize) -> Self {
        Self {
            base: 0,
            reserved: 0,
            mapped: 0,
            grain,
            device,
            pieces: Vec::new(),
        }
    }

    pub fn reserve(&mut self, bytes: usize) -> Result<u64> {
        if self.base != 0 {
            return Err(CudaError::Message(
                "MappedVmm::reserve called while already reserved".to_string(),
            ));
        }
        if self.grain == 0 {
            return Err(CudaError::Message(
                "MappedVmm::reserve called with grain == 0".to_string(),
            ));
        }
        let _guard = OnCard::new(self.device, true)?;
        let reserved = up_to(bytes.max(1), self.grain);
        let mut p: CuDevicePtr = 0;
        // SAFETY: `&mut p` is a valid out-pointer and `reserved` is grain-aligned non-zero.
        let rc = unsafe { cuMemAddressReserve(&mut p, reserved, 0, 0, 0) };
        cu_ck(rc, "reserving addresses for VRAM")?;
        self.base = p;
        self.reserved = reserved;
        Ok(p)
    }

    /// Maps physical VRAM for `[0, bytes)` rounded up to `grain`, clamped to `reserved`,
    /// in chunks of at most `piece` bytes. Leaves `self` unchanged if `cuMemSetAccess` fails.
    pub fn map(&mut self, bytes: usize, piece: usize, what: &str) -> Result<()> {
        if self.base == 0 || self.grain == 0 {
            return Err(CudaError::Message(format!(
                "MappedVmm::map({what}) called before reserve"
            )));
        }
        let _guard = OnCard::new(self.device, true)?;
        let target = up_to(bytes, self.grain).min(self.reserved);
        let prop = CuMemAllocationProp {
            r#type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
            location: CuMemLocation {
                r#type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.device,
            },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: CuMemAllocFlags::default(),
        };
        let access = CuMemAccessDesc {
            location: prop.location,
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        let chunk_piece = self.grain.max((piece / self.grain) * self.grain);
        while self.mapped < target {
            let n = (target - self.mapped).min(chunk_piece);
            let mut h: CuMemGenericAllocationHandle = 0;
            // SAFETY: `&mut h` and `&prop` are valid stack locals and `n` is grain-aligned.
            if unsafe { cuMemCreate(&mut h, n, &prop, 0) } != CU_SUCCESS {
                return Err(CudaError::Message(format!(
                    "no VRAM for {what} ({} MiB more)",
                    n >> 20
                )));
            }
            let at = self.base + self.mapped as u64;
            // SAFETY: `[at, at + n)` lies inside `self.reserved` and `h` is a freshly created `n`-byte handle.
            let mapped = unsafe { cuMemMap(at, n, 0, h, 0) };
            if mapped != CU_SUCCESS {
                // SAFETY: `h` was not mapped into VA space and is released once on error.
                unsafe {
                    cuMemRelease(h);
                }
                return Err(CudaError::Driver {
                    what: "mapping VRAM".to_string(),
                    code: mapped,
                    message: cu_error_string(mapped),
                });
            }
            // SAFETY: `[at, at + n)` was just mapped above and `&access` points to 1 valid `CuMemAccessDesc`.
            let acc = unsafe { cuMemSetAccess(at, n, &access, 1) };
            if acc != CU_SUCCESS {
                // SAFETY: `[at, at + n)` was mapped above and has not yet been committed to `self.pieces`.
                unsafe {
                    cuMemUnmap(at, n);
                }
                // SAFETY: `h` was just unmapped above and is owned exclusively here.
                unsafe {
                    cuMemRelease(h);
                }
                clear_last_error();
                return Err(CudaError::Message(format!(
                    "no VRAM for {what} ({} MiB more)",
                    n >> 20
                )));
            }
            self.pieces.push((h, n));
            self.mapped += n;
        }
        Ok(())
    }

    /// Returns true if `unmap(bytes)` would unmap at least one tail piece.
    pub fn would_unmap(&self, bytes: usize) -> bool {
        self.pieces
            .last()
            .is_some_and(|&(_, n)| self.mapped >= n && self.mapped - n >= bytes)
    }

    /// Unmaps and releases tail pieces whose start lies at or past `bytes`.
    pub fn unmap(&mut self, bytes: usize) -> Result<()> {
        if self.pieces.is_empty() {
            return Ok(());
        }
        let _guard = OnCard::new(self.device, true)?;
        while let Some(&(h, n)) = self.pieces.last() {
            if self.mapped - n < bytes {
                break;
            }
            let new_mapped = self.mapped - n;
            // SAFETY: `[self.base + new_mapped, self.base + self.mapped)` is a currently mapped `n`-byte piece.
            let rc_unmap = unsafe { cuMemUnmap(self.base + new_mapped as u64, n) };
            cu_ck(rc_unmap, "unmapping VRAM")?;
            self.mapped = new_mapped;
            self.pieces.pop();
            // SAFETY: `h` was just unmapped above and popped from `self.pieces`.
            cu_ck(unsafe { cuMemRelease(h) }, "unmapping VRAM")?;
        }
        Ok(())
    }
}

impl Drop for MappedVmm {
    fn drop(&mut self) {
        if self.pieces.is_empty() && self.base == 0 {
            return;
        }
        let _guard = OnCard::new(self.device, true);
        while let Some((h, n)) = self.pieces.pop() {
            self.mapped = self.mapped.saturating_sub(n);
            // SAFETY: `[self.base + self.mapped, self.base + self.mapped + n)` is a live piece in `self`.
            unsafe {
                let _ = cuMemUnmap(self.base + self.mapped as u64, n);
            }
            // SAFETY: `h` was unmapped above and is owned exclusively by `self`.
            unsafe {
                let _ = cuMemRelease(h);
            }
        }
        if self.base != 0 {
            // SAFETY: all mapped pieces in `[self.base, self.base + self.reserved)` were unmapped above.
            unsafe {
                let _ = cuMemAddressFree(self.base, self.reserved);
            }
            self.base = 0;
            self.reserved = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn up_to_rounds_to_grain() {
        assert_eq!(up_to(0, 2 << 20), 0);
        assert_eq!(up_to(1, 2 << 20), 2 << 20);
        assert_eq!(up_to(2 << 20, 2 << 20), 2 << 20);
        assert_eq!(up_to((2 << 20) + 1, 2 << 20), 4 << 20);
    }

    #[test]
    fn empty_mapped_vmm_drop_is_safe() {
        let mut m = MappedVmm::new(0, 2 << 20);
        assert!(m.unmap(0).is_ok());
        drop(m);
    }

    #[test]
    fn double_reserve_returns_error() {
        let mut m = MappedVmm::new(0, 2 << 20);
        m.base = 0x1000_0000;
        m.reserved = 2 << 20;
        let err = m.reserve(2 << 20).unwrap_err();
        assert!(err.to_string().contains("already reserved"));
        // Clear synthetic fields so Drop does not call cuMemAddressFree on fake address.
        m.base = 0;
        m.reserved = 0;
    }

    #[test]
    fn would_unmap_matches_tail_piece_boundary() {
        let mut m = MappedVmm::new(0, 2 << 20);
        assert!(!m.would_unmap(0));
        m.pieces.push((1, 2 << 20));
        m.pieces.push((2, 2 << 20));
        m.mapped = 4 << 20;
        assert!(m.would_unmap(0));
        assert!(m.would_unmap(2 << 20));
        assert!(!m.would_unmap((2 << 20) + 1));
        assert!(!m.would_unmap(4 << 20));
        // Clear synthetic fields so Drop does not touch CUDA driver handles.
        m.pieces.clear();
        m.mapped = 0;
    }
}
