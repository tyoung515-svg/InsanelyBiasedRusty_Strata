//! Host memory locking, physical RAM telemetry, and Windows DXGI shared-memory budget query.
//! Exact port of `src/platform/memory.cpp` and `include/strata/platform/memory.hpp`.

#[derive(Debug, Clone, Default)]
pub struct LockResult {
    pub ok: bool,
    pub locked_bytes: u64,
    pub note: String,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ProcIo {
    pub valid: bool,
    pub read_bytes: u64,
    pub major_faults: u64,
}

pub fn file_cache_keeps(
    avail: u64,
    arena_bytes: u64,
    read_bytes: u64,
    margin: u64,
    hot_fraction: f64,
    floor_bytes: u64,
) -> bool {
    let room = if avail > arena_bytes.saturating_add(margin) {
        avail - arena_bytes - margin
    } else {
        0
    };
    let mut need = ((read_bytes as f64) * hot_fraction) as u64;
    if need < floor_bytes {
        need = floor_bytes;
    }
    if need > read_bytes {
        need = read_bytes;
    }
    room >= need
}

#[cfg(windows)]
mod imp {
    use super::LockResult;
    use std::ffi::{c_void, CStr};
    use std::mem::size_of;
    use std::ptr;
    use windows_sys::Win32::Foundation::{FreeLibrary, GetLastError, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
    use windows_sys::Win32::System::Memory::{
        GetProcessWorkingSetSizeEx, SetProcessWorkingSetSizeEx, VirtualLock, VirtualUnlock,
        QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const ONE_GIB: u64 = 1u64 << 30;
    const MARGIN_512_MIB: usize = 512usize << 20;

    pub unsafe fn lock_resident(p: *mut u8, bytes: u64) -> LockResult {
        let mut r = LockResult::default();
        if p.is_null() || bytes == 0 {
            r.note = "nothing to lock".to_string();
            return r;
        }
        let self_proc = GetCurrentProcess();
        let mut min_ws: usize = 0;
        let mut max_ws: usize = 0;
        let mut flags: u32 = 0;
        if GetProcessWorkingSetSizeEx(self_proc, &mut min_ws, &mut max_ws, &mut flags) == 0 {
            r.note = format!(
                "GetProcessWorkingSetSizeEx failed (error {})",
                GetLastError()
            );
            return r;
        }
        let new_min = min_ws
            .saturating_add(bytes as usize)
            .saturating_add(MARGIN_512_MIB);
        let new_max = max_ws.max(new_min.saturating_add(MARGIN_512_MIB));
        if SetProcessWorkingSetSizeEx(
            self_proc,
            new_min,
            new_max,
            QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
        ) == 0
        {
            r.note = format!(
                "SetProcessWorkingSetSizeEx({} MiB) failed (error {})",
                new_min >> 20,
                GetLastError()
            );
            return r;
        }
        let mut off = 0u64;
        while off < bytes {
            let n = (bytes - off).min(ONE_GIB);
            if VirtualLock(p.add(off as usize).cast(), n as usize) == 0 {
                r.note = format!(
                    "VirtualLock stopped at {} of {} MiB (error {})",
                    off >> 20,
                    bytes >> 20,
                    GetLastError()
                );
                r.ok = off > 0;
                return r;
            }
            off += n;
            r.locked_bytes = off;
        }
        r.ok = true;
        r.note = format!(
            "locked {} MiB via working-set minimum + VirtualLock",
            bytes >> 20
        );
        r
    }

    pub unsafe fn lock_resident_ranges(regions: &[(*mut u8, u64)]) -> LockResult {
        let mut r = LockResult::default();
        let total: u64 = regions.iter().map(|g| g.1).sum();
        if total == 0 {
            r.note = "nothing to lock".to_string();
            return r;
        }
        let self_proc = GetCurrentProcess();
        let mut min_ws: usize = 0;
        let mut max_ws: usize = 0;
        let mut flags: u32 = 0;
        if GetProcessWorkingSetSizeEx(self_proc, &mut min_ws, &mut max_ws, &mut flags) == 0 {
            r.note = format!(
                "GetProcessWorkingSetSizeEx failed (error {})",
                GetLastError()
            );
            return r;
        }
        let new_min = min_ws
            .saturating_add(total as usize)
            .saturating_add(MARGIN_512_MIB);
        let new_max = max_ws.max(new_min.saturating_add(MARGIN_512_MIB));
        if SetProcessWorkingSetSizeEx(
            self_proc,
            new_min,
            new_max,
            QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
        ) == 0
        {
            r.note = format!(
                "SetProcessWorkingSetSizeEx({} MiB) failed (error {})",
                new_min >> 20,
                GetLastError()
            );
            return r;
        }
        for &(base, len) in regions {
            let mut off = 0u64;
            while off < len {
                let n = (len - off).min(ONE_GIB);
                if VirtualLock(base.add(off as usize).cast(), n as usize) == 0 {
                    r.note = format!(
                        "VirtualLock stopped after {} of {} MiB (error {})",
                        r.locked_bytes >> 20,
                        total >> 20,
                        GetLastError()
                    );
                    r.ok = r.locked_bytes > 0;
                    return r;
                }
                off += n;
                r.locked_bytes += n;
            }
        }
        r.ok = true;
        r.note = format!(
            "locked {} MiB in {} regions via working-set minimum + VirtualLock",
            total >> 20,
            regions.len()
        );
        r
    }

    pub unsafe fn unlock_resident(p: *mut u8, bytes: u64) {
        if p.is_null() || bytes == 0 {
            return;
        }
        let mut off = 0u64;
        while off < bytes {
            let n = (bytes - off).min(ONE_GIB);
            let _ = VirtualUnlock(p.add(off as usize).cast(), n as usize);
            off += n;
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    // IID_IDXGIFactory1: 770aae78-f26f-4dba-a829-253c83d1b387
    const IID_IDXGI_FACTORY1: Guid = Guid {
        data1: 0x770aae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    // IID_IDXGIAdapter3: 645967A4-1392-4310-A798-8053CE3E93FD
    const IID_IDXGI_ADAPTER3: Guid = Guid {
        data1: 0x645967a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };

    const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002_u32 as i32;
    const DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL: u32 = 1;

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: [u8; 8],
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[repr(C)]
    struct ComObject {
        vtbl: *const *const c_void,
    }

    unsafe fn com_release(obj: *mut ComObject) {
        if obj.is_null() {
            return;
        }
        let release: unsafe extern "system" fn(*mut ComObject) -> u32 =
            std::mem::transmute(*(*obj).vtbl.add(2));
        let _ = release(obj);
    }

    unsafe fn com_query_interface(
        obj: *mut ComObject,
        riid: *const Guid,
        out: *mut *mut ComObject,
    ) -> i32 {
        let qi: unsafe extern "system" fn(*mut ComObject, *const Guid, *mut *mut ComObject) -> i32 =
            std::mem::transmute(*(*obj).vtbl.add(0));
        qi(obj, riid, out)
    }

    pub fn gpu_shared_memory_budget(luid: &[u8; 8]) -> Result<(u64, u64), String> {
        let dxgi: HMODULE = unsafe { LoadLibraryA(c"dxgi.dll".as_ptr().cast()) };
        if dxgi.is_null() {
            return Err("dxgi.dll not found".to_string());
        }
        let proc = unsafe {
            GetProcAddress(
                dxgi,
                CStr::from_bytes_with_nul(b"CreateDXGIFactory1\0")
                    .unwrap()
                    .as_ptr()
                    .cast(),
            )
        };
        let Some(create_fn) = proc else {
            unsafe {
                let _ = FreeLibrary(dxgi);
            }
            return Err("CreateDXGIFactory1 failed".to_string());
        };
        type CreateFactoryFn =
            unsafe extern "system" fn(*const Guid, *mut *mut ComObject) -> i32;
        let create: CreateFactoryFn = unsafe { std::mem::transmute(create_fn) };
        let mut factory: *mut ComObject = ptr::null_mut();
        let hr = unsafe { create(&IID_IDXGI_FACTORY1, &mut factory) };
        if hr < 0 || factory.is_null() {
            unsafe {
                let _ = FreeLibrary(dxgi);
            }
            return Err("CreateDXGIFactory1 failed".to_string());
        }

        let mut res: Result<(u64, u64), String> =
            Err("no DXGI adapter has the CUDA device's LUID".to_string());
        let enum_adapters1: unsafe extern "system" fn(
            *mut ComObject,
            u32,
            *mut *mut ComObject,
        ) -> i32 = unsafe { std::mem::transmute(*(*factory).vtbl.add(12)) };

        let mut i = 0u32;
        loop {
            let mut adapter: *mut ComObject = ptr::null_mut();
            let e_hr = unsafe { enum_adapters1(factory, i, &mut adapter) };
            if e_hr == DXGI_ERROR_NOT_FOUND || adapter.is_null() {
                break;
            }
            let get_desc1: unsafe extern "system" fn(
                *mut ComObject,
                *mut DxgiAdapterDesc1,
            ) -> i32 = unsafe { std::mem::transmute(*(*adapter).vtbl.add(10)) };
            let mut desc: DxgiAdapterDesc1 = unsafe { std::mem::zeroed() };
            if unsafe { get_desc1(adapter, &mut desc) } >= 0 && &desc.adapter_luid == luid {
                let mut adapter3: *mut ComObject = ptr::null_mut();
                let mut info = DxgiQueryVideoMemoryInfo::default();
                let qi_hr = unsafe {
                    com_query_interface(adapter, &IID_IDXGI_ADAPTER3, &mut adapter3)
                };
                if qi_hr >= 0 && !adapter3.is_null() {
                    let query_vmi: unsafe extern "system" fn(
                        *mut ComObject,
                        u32,
                        u32,
                        *mut DxgiQueryVideoMemoryInfo,
                    ) -> i32 = unsafe { std::mem::transmute(*(*adapter3).vtbl.add(14)) };
                    if unsafe {
                        query_vmi(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut info)
                    } >= 0
                    {
                        if info.budget > 0 {
                            res = Ok((info.budget, info.current_usage));
                        } else {
                            res = Err("the adapter reports no shared-memory budget".to_string());
                        }
                    } else {
                        res = Err("QueryVideoMemoryInfo failed".to_string());
                    }
                    unsafe {
                        com_release(adapter3);
                    }
                } else {
                    res = Err("QueryVideoMemoryInfo failed".to_string());
                }
                unsafe {
                    com_release(adapter);
                }
                break;
            }
            unsafe {
                com_release(adapter);
            }
            i += 1;
        }
        unsafe {
            com_release(factory);
            let _ = FreeLibrary(dxgi);
        }
        res
    }

    pub fn total_physical_memory() -> u64 {
        let mut ms: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        ms.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 {
            ms.ullTotalPhys
        } else {
            0
        }
    }

    pub fn ram_available() -> u64 {
        let mut ms: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        ms.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 {
            ms.ullAvailPhys
        } else {
            0
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::LockResult;

    pub unsafe fn lock_resident(_p: *mut u8, bytes: u64) -> LockResult {
        if bytes == 0 {
            return LockResult {
                ok: false,
                locked_bytes: 0,
                note: "nothing to lock".to_string(),
            };
        }
        LockResult {
            ok: false,
            locked_bytes: 0,
            note: "lock_resident unimplemented on this target".to_string(),
        }
    }

    pub unsafe fn lock_resident_ranges(_regions: &[(*mut u8, u64)]) -> LockResult {
        LockResult {
            ok: false,
            locked_bytes: 0,
            note: "lock_resident_ranges unimplemented on this target".to_string(),
        }
    }

    pub unsafe fn unlock_resident(_p: *mut u8, _bytes: u64) {}

    pub fn gpu_shared_memory_budget(_luid: &[u8; 8]) -> Result<(u64, u64), String> {
        Err("DXGI is Windows-only".to_string())
    }

    pub fn total_physical_memory() -> u64 {
        0
    }

    pub fn ram_available() -> u64 {
        0
    }
}

pub use imp::{
    gpu_shared_memory_budget, lock_resident, lock_resident_ranges, ram_available,
    total_physical_memory, unlock_resident,
};

pub fn read_ahead_enabled() -> bool {
    false
}

pub fn advise_willneed_ptr(_p: *const u8, _bytes: u64) {}
pub fn advise_willneed_fd(_fd: i32, _offset: u64, _bytes: u64) {}

pub fn proc_io_sample() -> ProcIo {
    ProcIo::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_queries_and_lock_unlock_work() {
        assert!(file_cache_keeps(
            64 << 30,
            16 << 30,
            20 << 30,
            4 << 30,
            1.0,
            0
        ));
        assert!(!file_cache_keeps(
            16 << 30,
            12 << 30,
            10 << 30,
            4 << 30,
            1.0,
            0
        ));

        #[cfg(windows)]
        {
            let total = total_physical_memory();
            let avail = ram_available();
            assert!(total > 0);
            assert!(avail > 0 && avail <= total);

            let mut buf = vec![0u8; 4096];
            let r = unsafe { lock_resident(buf.as_mut_ptr(), buf.len() as u64) };
            assert!(r.ok, "lock_resident failed: {}", r.note);
            assert_eq!(r.locked_bytes, 4096);
            unsafe { unlock_resident(buf.as_mut_ptr(), buf.len() as u64) };

            let mut b1 = vec![0u8; 4096];
            let mut b2 = vec![0u8; 4096];
            let rr = unsafe {
                lock_resident_ranges(&[
                    (b1.as_mut_ptr(), b1.len() as u64),
                    (b2.as_mut_ptr(), b2.len() as u64),
                ])
            };
            assert!(rr.ok, "lock_resident_ranges failed: {}", rr.note);
            assert_eq!(rr.locked_bytes, 8192);
            unsafe {
                unlock_resident(b1.as_mut_ptr(), b1.len() as u64);
                unlock_resident(b2.as_mut_ptr(), b2.len() as u64);
            }
        }

        // Bogus LUID should cleanly return Err without crashing.
        let bogus = [0xFFu8; 8];
        assert!(gpu_shared_memory_budget(&bogus).is_err());
    }
}
