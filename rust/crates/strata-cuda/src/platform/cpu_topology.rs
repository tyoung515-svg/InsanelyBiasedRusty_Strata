//! CPU topology detection, thread count recommendation, background priority, and power-throttling control.
//! Exact port of `src/poly/cpu_topology.hpp` and `no_power_throttling()` from `src/poly/main.cpp`.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuCoreDesc {
    pub efficiency_class: u8,
    pub logical_threads: i32,
    pub smt: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuTopologySummary {
    pub total_logical: i32,
    pub physical_cores: i32,
    pub p_cores: i32,
    pub p_threads: i32,
    pub e_cores: i32,
    pub e_threads: i32,
    pub is_hybrid: bool,
}

pub fn summarize_cpu_topology(cores: &[CpuCoreDesc]) -> CpuTopologySummary {
    let mut out = CpuTopologySummary::default();
    if cores.is_empty() {
        return out;
    }

    let mut min_eff = u8::MAX;
    let mut max_eff = 0u8;
    let mut valid_cores = 0i32;
    for c in cores {
        if c.logical_threads <= 0 {
            continue;
        }
        valid_cores += 1;
        min_eff = min_eff.min(c.efficiency_class);
        max_eff = max_eff.max(c.efficiency_class);
        out.total_logical += c.logical_threads;
        out.physical_cores += 1;
    }
    if valid_cores == 0 {
        return out;
    }

    out.is_hybrid = max_eff > min_eff;
    for c in cores {
        if c.logical_threads <= 0 {
            continue;
        }
        if !out.is_hybrid || c.efficiency_class == max_eff {
            out.p_cores += 1;
            out.p_threads += c.logical_threads;
        } else {
            out.e_cores += 1;
            out.e_threads += c.logical_threads;
        }
    }
    out
}

pub fn recommend_poly_threads(
    topo: &CpuTopologySummary,
    quota_set: bool,
    quota_cpus: i32,
) -> i32 {
    if quota_set && quota_cpus > 0 {
        return quota_cpus;
    }
    if topo.total_logical <= 0 {
        return 1;
    }

    let base_70 = ((topo.total_logical * 7 + 5) / 10).max(1);
    if !topo.is_hybrid {
        return base_70;
    }

    if topo.e_cores > topo.p_cores {
        let hybrid_cap = (topo.p_cores - 1 + topo.e_cores / 2).max(1);
        return base_70.min(hybrid_cap);
    }
    base_70.min(topo.p_cores.max(topo.p_threads))
}

pub fn recommend_linux_default_threads(
    usable_cpus: i32,
    quota_set: bool,
    single_node_cpus: i32,
    stay_near: bool,
) -> i32 {
    let n = usable_cpus.max(1);
    if !stay_near || single_node_cpus <= 0 || single_node_cpus >= n {
        return if quota_set {
            n
        } else {
            ((n * 7 + 5) / 10).max(1)
        };
    }
    if quota_set {
        n.min(single_node_cpus)
    } else {
        ((single_node_cpus * 7 + 5) / 10).max(1)
    }
}

pub fn parse_linux_cpulist(text: &str) -> Vec<i32> {
    const MAX_CPU_ID: i64 = 1_048_576;
    const MAX_RANGE_LEN: usize = 65_536;
    const MAX_TOTAL_CPUS: usize = 65_536;

    fn parse_nonneg(s: &str) -> Option<i32> {
        if s.is_empty() {
            return None;
        }
        let mut v: i64 = 0;
        for b in s.bytes() {
            if !b.is_ascii_digit() {
                return None;
            }
            v = v * 10 + (b - b'0') as i64;
            if v >= MAX_CPU_ID {
                return None;
            }
        }
        Some(v as i32)
    }

    let mut out = Vec::new();
    for raw_tok in text.split(',') {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((lhs, rhs)) = tok.split_once('-') {
            if let (Some(a), Some(b)) = (parse_nonneg(lhs), parse_nonneg(rhs)) {
                if a <= b && ((b - a) as usize) < MAX_RANGE_LEN {
                    for cpu in a..=b {
                        if out.len() >= MAX_TOTAL_CPUS {
                            break;
                        }
                        out.push(cpu);
                    }
                }
            }
        } else if let Some(cpu) = parse_nonneg(tok) {
            if out.len() < MAX_TOTAL_CPUS {
                out.push(cpu);
            }
        }
    }
    out
}

#[cfg(windows)]
mod win32 {
    use super::{summarize_cpu_topology, CpuCoreDesc, CpuTopologySummary};
    use std::mem::{offset_of, size_of};
    use std::ptr;
    use windows_sys::Win32::Foundation::{GetLastError, ERROR_INSUFFICIENT_BUFFER};
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore, GROUP_AFFINITY,
        PROCESSOR_RELATIONSHIP, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::{
        GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask,
        ProcessPowerThrottling, SetProcessInformation, SetThreadPriority,
        PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
        THREAD_PRIORITY_BELOW_NORMAL,
    };

    const LTP_PC_SMT: u8 = 1;

    pub fn parse_win32_processor_info_ex(
        buf: &[u8],
        single_group_affinity_mask: u64,
    ) -> CpuTopologySummary {
        if buf.len() < size_of::<u32>() * 2 {
            return CpuTopologySummary::default();
        }
        let proc_off = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
        let min_core_rec = proc_off + offset_of!(PROCESSOR_RELATIONSHIP, GroupMask);
        let mut cores = Vec::new();

        let mut off = 0usize;
        while off + size_of::<u32>() * 2 <= buf.len() {
            let relationship =
                i32::from_ne_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4]));
            let size = u32::from_ne_bytes(buf[off + 4..off + 8].try_into().unwrap_or([0; 4]))
                as usize;
            if size < size_of::<u32>() * 2 || off + size > buf.len() {
                break;
            }
            if relationship == RelationProcessorCore && size >= min_core_rec {
                let proc_ptr = unsafe {
                    buf.as_ptr()
                        .add(off + proc_off)
                        .cast::<PROCESSOR_RELATIONSHIP>()
                };
                let flags = unsafe { ptr::addr_of!((*proc_ptr).Flags).read_unaligned() };
                let efficiency_class =
                    unsafe { ptr::addr_of!((*proc_ptr).EfficiencyClass).read_unaligned() };
                let group_count =
                    unsafe { ptr::addr_of!((*proc_ptr).GroupCount).read_unaligned() } as usize;
                let needed = min_core_rec + group_count * size_of::<GROUP_AFFINITY>();
                if group_count > 0 && needed <= size {
                    let mut logical = 0i32;
                    for g in 0..group_count {
                        let ga = unsafe {
                            buf.as_ptr()
                                .add(off + min_core_rec + g * size_of::<GROUP_AFFINITY>())
                                .cast::<GROUP_AFFINITY>()
                                .read_unaligned()
                        };
                        let mut mask = ga.Mask as u64;
                        if group_count == 1
                            && ga.Group == 0
                            && single_group_affinity_mask != 0
                        {
                            mask &= single_group_affinity_mask;
                        }
                        logical += mask.count_ones() as i32;
                    }
                    if logical > 0 {
                        let smt = (flags & LTP_PC_SMT) != 0 || logical > 1;
                        cores.push(CpuCoreDesc {
                            efficiency_class,
                            logical_threads: logical,
                            smt,
                        });
                    }
                }
            }
            off += size;
        }
        summarize_cpu_topology(&cores)
    }

    pub fn detect_win32_cpu_topology() -> CpuTopologySummary {
        let mut needed: u32 = 0;
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                ptr::null_mut(),
                &mut needed,
            )
        };
        if ok == 0 && unsafe { GetLastError() } == ERROR_INSUFFICIENT_BUFFER && needed > 0 {
            let mut buf = vec![0u8; needed as usize];
            let ok2 = unsafe {
                GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    buf.as_mut_ptr().cast(),
                    &mut needed,
                )
            };
            if ok2 != 0 {
                let mut aff_mask: u64 = 0;
                if unsafe { GetActiveProcessorGroupCount() } == 1 {
                    let mut proc_mask: usize = 0;
                    let mut sys_mask: usize = 0;
                    if unsafe {
                        GetProcessAffinityMask(
                            GetCurrentProcess(),
                            &mut proc_mask,
                            &mut sys_mask,
                        )
                    } != 0
                        && proc_mask != 0
                    {
                        aff_mask = proc_mask as u64;
                    }
                }
                let topo =
                    parse_win32_processor_info_ex(&buf[..needed as usize], aff_mask);
                if topo.total_logical > 0 {
                    return topo;
                }
            }
        }
        let hw = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(1)
            .max(1);
        summarize_cpu_topology(&[CpuCoreDesc {
            efficiency_class: 0,
            logical_threads: hw,
            smt: false,
        }])
    }

    pub fn lower_background_thread_priority() {
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }

    pub fn no_power_throttling() {
        for mask in [
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        ] {
            let off = PROCESS_POWER_THROTTLING_STATE {
                Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask: mask,
                StateMask: 0,
            };
            let ok = unsafe {
                SetProcessInformation(
                    GetCurrentProcess(),
                    ProcessPowerThrottling,
                    (&off as *const PROCESS_POWER_THROTTLING_STATE).cast(),
                    size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
                )
            };
            if ok != 0 {
                return;
            }
        }
    }
}

#[cfg(not(windows))]
mod win32 {
    use super::{summarize_cpu_topology, CpuCoreDesc, CpuTopologySummary};

    pub fn parse_win32_processor_info_ex(
        _buf: &[u8],
        _single_group_affinity_mask: u64,
    ) -> CpuTopologySummary {
        CpuTopologySummary::default()
    }

    pub fn detect_win32_cpu_topology() -> CpuTopologySummary {
        let hw = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(1)
            .max(1);
        summarize_cpu_topology(&[CpuCoreDesc {
            efficiency_class: 0,
            logical_threads: hw,
            smt: false,
        }])
    }

    pub fn lower_background_thread_priority() {}
    pub fn no_power_throttling() {}
}

pub use win32::{
    detect_win32_cpu_topology, lower_background_thread_priority, no_power_throttling,
    parse_win32_processor_info_ex,
};

pub fn default_threads(stay_near: bool) -> i32 {
    #[cfg(windows)]
    {
        let _ = stay_near;
        let topo = detect_win32_cpu_topology();
        if topo.total_logical > 0 {
            return recommend_poly_threads(&topo, false, 0);
        }
    }
    let n = std::thread::available_parallelism()
        .map(|v| v.get() as i32)
        .unwrap_or(1)
        .max(1);
    recommend_linux_default_threads(n, false, 0, stay_near)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_homogeneous_and_hybrid() {
        let uniform = vec![
            CpuCoreDesc {
                efficiency_class: 0,
                logical_threads: 2,
                smt: true,
            };
            8
        ];
        let s = summarize_cpu_topology(&uniform);
        assert!(!s.is_hybrid);
        assert_eq!(s.physical_cores, 8);
        assert_eq!(s.total_logical, 16);
        assert_eq!(s.p_cores, 8);
        assert_eq!(s.e_cores, 0);
        // 16 * 7 + 5 = 117 / 10 = 11
        assert_eq!(recommend_poly_threads(&s, false, 0), 11);

        let mut hybrid = Vec::new();
        for _ in 0..8 {
            hybrid.push(CpuCoreDesc {
                efficiency_class: 1,
                logical_threads: 2,
                smt: true,
            });
        }
        for _ in 0..12 {
            hybrid.push(CpuCoreDesc {
                efficiency_class: 0,
                logical_threads: 1,
                smt: false,
            });
        }
        let hs = summarize_cpu_topology(&hybrid);
        assert!(hs.is_hybrid);
        assert_eq!(hs.p_cores, 8);
        assert_eq!(hs.p_threads, 16);
        assert_eq!(hs.e_cores, 12);
        assert_eq!(hs.e_threads, 12);
        assert_eq!(hs.total_logical, 28);
        // e_cores (12) > p_cores (8): cap = 8 - 1 + 12/2 = 13, base_70 = (28*7+5)/10 = 20 -> 13
        assert_eq!(recommend_poly_threads(&hs, false, 0), 13);
    }

    #[test]
    fn quota_overrides_recommendation() {
        let s = CpuTopologySummary {
            total_logical: 32,
            physical_cores: 16,
            p_cores: 16,
            p_threads: 32,
            ..Default::default()
        };
        assert_eq!(recommend_poly_threads(&s, true, 6), 6);
        assert_eq!(recommend_linux_default_threads(32, false, 16, true), 11);
        assert_eq!(recommend_linux_default_threads(32, true, 16, true), 16);
    }

    #[test]
    fn cpulist_parsing() {
        assert_eq!(parse_linux_cpulist("0-3,8, 10-12"), vec![0, 1, 2, 3, 8, 10, 11, 12]);
        assert!(parse_linux_cpulist("").is_empty());
        assert!(parse_linux_cpulist("bad,5-2").is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn win32_topology_detects_live_system() {
        let topo = detect_win32_cpu_topology();
        assert!(topo.total_logical >= 1);
        assert!(topo.physical_cores >= 1);
        assert!(recommend_poly_threads(&topo, false, 0) >= 1);
        no_power_throttling();
        lower_background_thread_priority();
    }

    #[cfg(windows)]
    #[test]
    fn parse_synthetic_win32_records_with_affinity() {
        use std::mem::{offset_of, size_of};
        use windows_sys::Win32::System::SystemInformation::{
            RelationProcessorCore, GROUP_AFFINITY, PROCESSOR_RELATIONSHIP,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };

        let proc_off = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous);
        let min_core_rec = proc_off + offset_of!(PROCESSOR_RELATIONSHIP, GroupMask);
        let rec_size = min_core_rec + size_of::<GROUP_AFFINITY>();

        let mut buf = vec![0u8; rec_size * 2];
        // Record 0: P-core (eff=1, SMT flags=1, mask=0b11 -> 2 logical threads)
        {
            let r = &mut buf[0..rec_size];
            r[0..4].copy_from_slice(&(RelationProcessorCore as i32).to_ne_bytes());
            r[4..8].copy_from_slice(&(rec_size as u32).to_ne_bytes());
            let proc_ptr = unsafe {
                r.as_mut_ptr()
                    .add(proc_off)
                    .cast::<PROCESSOR_RELATIONSHIP>()
            };
            unsafe {
                (*proc_ptr).Flags = 1;
                (*proc_ptr).EfficiencyClass = 1;
                (*proc_ptr).GroupCount = 1;
                let ga_ptr = r
                    .as_mut_ptr()
                    .add(min_core_rec)
                    .cast::<GROUP_AFFINITY>();
                (*ga_ptr).Mask = 0b0011;
                (*ga_ptr).Group = 0;
            }
        }
        // Record 1: E-core (eff=0, flags=0, mask=0b1100 -> masked by 0b0111 -> 1 logical thread)
        {
            let r = &mut buf[rec_size..rec_size * 2];
            r[0..4].copy_from_slice(&(RelationProcessorCore as i32).to_ne_bytes());
            r[4..8].copy_from_slice(&(rec_size as u32).to_ne_bytes());
            let proc_ptr = unsafe {
                r.as_mut_ptr()
                    .add(proc_off)
                    .cast::<PROCESSOR_RELATIONSHIP>()
            };
            unsafe {
                (*proc_ptr).Flags = 0;
                (*proc_ptr).EfficiencyClass = 0;
                (*proc_ptr).GroupCount = 1;
                let ga_ptr = r
                    .as_mut_ptr()
                    .add(min_core_rec)
                    .cast::<GROUP_AFFINITY>();
                (*ga_ptr).Mask = 0b1100;
                (*ga_ptr).Group = 0;
            }
        }

        let topo = parse_win32_processor_info_ex(&buf, 0b0111);
        assert!(topo.is_hybrid);
        assert_eq!(topo.physical_cores, 2);
        assert_eq!(topo.total_logical, 3);
        assert_eq!(topo.p_cores, 1);
        assert_eq!(topo.p_threads, 2);
        assert_eq!(topo.e_cores, 1);
        assert_eq!(topo.e_threads, 1);
    }
}
