//! Standalone WDDM host-callback & synchronization microbenchmark for M4.
//!
//! Run during a benchmark window with:
//!   cargo test -p strata-cuda --release --test wddm_callbacks_bench -- --ignored --nocapture
//!
//! Measures:
//! 1. Baseline per-layer sync (`cudaEventRecord` + `cudaEventSynchronize`, and `cudaStreamSynchronize`),
//!    both single-call and 48-layer step equivalent.
//! 2. `cudaLaunchHostFunc` latency (direct stream, single-node CUDA graph, and 48-node CUDA graph).
//! 3. `cuStreamWriteValue32` / `cuStreamWaitValue32` driver attribute support and WDDM behavior
//!    (device memory, mapped pinned host memory, and graph capture).
//! 4. Mapped host flag written by a tiny PTX kernel and spun on by a CPU thread
//!    (direct launch, single-node CUDA graph, and 48-node CUDA graph).

use std::ffi::{c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::atomic::{fence, AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use strata_cuda::runtime::{
    ck, device_synchronize, event_create_disable_timing, event_destroy, event_record,
    event_synchronize, free, malloc, set_device, set_device_flags, stream_create_nonblocking,
    stream_destroy, stream_synchronize, CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC,
};
use strata_cuda::vmm::{cu_ck, cu_device_get, cu_init, CuDevicePtr, CuResult, CU_SUCCESS};
use strata_cuda::{capture_and_instantiate_raw, CudaGraphExec};

const CUDA_DEVICE_MAP_HOST: u32 = 0x08;
const CUDA_HOST_ALLOC_PORTABLE: u32 = 0x01;
const CUDA_HOST_ALLOC_MAPPED: u32 = 0x02;

const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1: c_int = 92;
const CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1: c_int = 93;
const CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1: c_int = 94;
const CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES: c_int = 98;

const CU_STREAM_WAIT_VALUE_GEQ: c_uint = 0x0;
const CU_STREAM_WAIT_VALUE_EQ: c_uint = 0x1;
const CU_STREAM_WRITE_VALUE_DEFAULT: c_uint = 0x0;

type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CudaHostFn = unsafe extern "C" fn(user_data: *mut c_void);

extern "C" {
    fn cudaLaunchHostFunc(
        stream: *mut c_void,
        host_fn: CudaHostFn,
        user_data: *mut c_void,
    ) -> c_int;
    fn cudaHostAlloc(p_host: *mut *mut c_void, size: usize, flags: c_uint) -> c_int;
    fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    fn cudaHostGetDevicePointer(p_device: *mut *mut c_void, p_host: *mut c_void, flags: c_uint) -> c_int;

    fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: c_int) -> CuResult;
    fn cuModuleLoadData(module: *mut CuModule, image: *const c_void) -> CuResult;
    fn cuModuleUnload(hmod: CuModule) -> CuResult;
    fn cuModuleGetFunction(hfunc: *mut CuFunction, hmod: CuModule, name: *const i8) -> CuResult;
    fn cuLaunchKernel(
        f: CuFunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        h_stream: *mut c_void,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CuResult;
    fn cuStreamWriteValue32_v2(
        stream: *mut c_void,
        addr: CuDevicePtr,
        value: u32,
        flags: c_uint,
    ) -> CuResult;
    fn cuStreamWaitValue32_v2(
        stream: *mut c_void,
        addr: CuDevicePtr,
        value: u32,
        flags: c_uint,
    ) -> CuResult;
}

const PTX_SRC: &str = concat!(
    ".version 7.0\n",
    ".target sm_80\n",
    ".address_size 64\n",
    "\n",
    ".visible .entry noop_kernel() {\n",
    "    ret;\n",
    "}\n",
    "\n",
    ".visible .entry ring_and_wait_u32(\n",
    "    .param .u64 ring_ptr,\n",
    "    .param .u64 ack_ptr,\n",
    "    .param .u64 abort_ptr,\n",
    "    .param .u32 seq,\n",
    "    .param .u32 sleep_ns\n",
    ") {\n",
    "    .reg .u64 %rd<4>;\n",
    "    .reg .u32 %r<5>;\n",
    "    .reg .pred %p<3>;\n",
    "\n",
    "    ld.param.u64 %rd0, [ring_ptr];\n",
    "    ld.param.u64 %rd1, [ack_ptr];\n",
    "    ld.param.u64 %rd2, [abort_ptr];\n",
    "    ld.param.u32 %r0, [seq];\n",
    "    ld.param.u32 %r3, [sleep_ns];\n",
    "\n",
    "    membar.sys;\n",
    "    st.volatile.global.u32 [%rd0], %r0;\n",
    "    membar.sys;\n",
    "\n",
    "WAIT_LOOP:\n",
    "    ld.volatile.global.u32 %r1, [%rd1];\n",
    "    setp.eq.u32 %p0, %r1, %r0;\n",
    "    @%p0 bra DONE;\n",
    "    ld.volatile.global.u32 %r2, [%rd2];\n",
    "    setp.ne.u32 %p1, %r2, 0;\n",
    "    @%p1 bra DONE;\n",
    "    setp.gt.u32 %p2, %r3, 0;\n",
    "    @%p2 nanosleep.u32 %r3;\n",
    "    bra WAIT_LOOP;\n",
    "\n",
    "DONE:\n",
    "    membar.sys;\n",
    "    ret;\n",
    "}\n",
    "\0"
);

#[repr(C, align(64))]
struct MappedFlags {
    ring: AtomicU32,
    _pad0: [u32; 15],
    ack: AtomicU32,
    _pad1: [u32; 15],
    abort: AtomicU32,
    _pad2: [u32; 15],
}

struct HostCbState {
    count: AtomicU32,
}

unsafe extern "C" fn host_callback_inc(user_data: *mut c_void) {
    let st = &*(user_data as *const HostCbState);
    st.count.fetch_add(1, Ordering::AcqRel);
}

struct PtxModule {
    module: CuModule,
    noop_fn: CuFunction,
    ring_wait_fn: CuFunction,
}

impl PtxModule {
    fn load() -> Self {
        let mut module: CuModule = ptr::null_mut();
        cu_ck(
            unsafe { cuModuleLoadData(&mut module, PTX_SRC.as_ptr().cast()) },
            "cuModuleLoadData",
        )
        .expect("PTX JIT failed");
        let noop_name = CString::new("noop_kernel").unwrap();
        let rw_name = CString::new("ring_and_wait_u32").unwrap();
        let mut noop_fn: CuFunction = ptr::null_mut();
        let mut ring_wait_fn: CuFunction = ptr::null_mut();
        cu_ck(
            unsafe { cuModuleGetFunction(&mut noop_fn, module, noop_name.as_ptr()) },
            "cuModuleGetFunction(noop_kernel)",
        )
        .unwrap();
        cu_ck(
            unsafe { cuModuleGetFunction(&mut ring_wait_fn, module, rw_name.as_ptr()) },
            "cuModuleGetFunction(ring_and_wait_u32)",
        )
        .unwrap();
        Self {
            module,
            noop_fn,
            ring_wait_fn,
        }
    }

    unsafe fn launch_noop(&self, stream: *mut c_void) {
        cu_ck(
            cuLaunchKernel(
                self.noop_fn,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream,
                ptr::null_mut(),
                ptr::null_mut(),
            ),
            "cuLaunchKernel(noop)",
        )
        .unwrap();
    }

    unsafe fn launch_ring_wait(
        &self,
        stream: *mut c_void,
        ring_dev: u64,
        ack_dev: u64,
        abort_dev: u64,
        mut seq: u32,
        mut sleep_ns: u32,
    ) {
        let mut p0: u64 = ring_dev;
        let mut p1: u64 = ack_dev;
        let mut p2: u64 = abort_dev;
        let mut params: [*mut c_void; 5] = [
            (&mut p0 as *mut u64).cast(),
            (&mut p1 as *mut u64).cast(),
            (&mut p2 as *mut u64).cast(),
            (&mut seq as *mut u32).cast(),
            (&mut sleep_ns as *mut u32).cast(),
        ];
        cu_ck(
            cuLaunchKernel(
                self.ring_wait_fn,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "cuLaunchKernel(ring_and_wait_u32)",
        )
        .unwrap();
    }
}

impl Drop for PtxModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = cuModuleUnload(self.module);
            }
        }
    }
}

fn summarize_us(label: &str, mut samples_us: Vec<f64>) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    let pct = |p: f64| -> f64 {
        let idx = ((n as f64 - 1.0) * p).round() as usize;
        samples_us[idx.min(n - 1)]
    };
    let mean = samples_us.iter().sum::<f64>() / (n as f64);
    println!(
        "{label:52} | n={n:4} | min={:7.2} p50={:7.2} mean={:7.2} p90={:7.2} p99={:7.2} max={:7.2} us",
        samples_us[0],
        pct(0.50),
        mean,
        pct(0.90),
        pct(0.99),
        samples_us[n - 1]
    );
}

#[test]
#[ignore = "M4 WDDM benchmark window only"]
fn wddm_callbacks_and_memops_bench() {
    let use_blocking_sync = std::env::var("STRATA_WDDM_BLOCKING_SYNC")
        .map(|v| v != "0")
        .unwrap_or(true);
    let flags = if use_blocking_sync {
        CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC | CUDA_DEVICE_MAP_HOST
    } else {
        CUDA_DEVICE_MAP_HOST
    };
    // Best effort before context creation
    let _ = set_device_flags(flags);
    set_device(0).expect("set_device(0)");
    cu_init().expect("cu_init");
    let dev = cu_device_get(0).expect("cu_device_get(0)");

    println!("=== M4 WDDM Callback & Stream MemOp Microbenchmark ===");
    println!("blocking_sync={use_blocking_sync}");

    for (name, attr) in [
        (
            "CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1",
            CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1,
        ),
        (
            "CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1",
            CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1,
        ),
        (
            "CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1",
            CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1,
        ),
        (
            "CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES",
            CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES,
        ),
    ] {
        let mut val: c_int = -1;
        let rc = unsafe { cuDeviceGetAttribute(&mut val, attr, dev) };
        println!("attr {name}: rc={rc}, value={val}");
    }

    let stream = stream_create_nonblocking().expect("stream_create");
    let ev = event_create_disable_timing().expect("event_create");
    let ptx = PtxModule::load();

    // Warm up context & JIT
    unsafe {
        ptx.launch_noop(stream);
        stream_synchronize(stream).unwrap();
    }

    let warmup = 30usize;
    let iters = 300usize;
    let chain_iters = 50usize;
    let layers = 48usize;

    // 1. Baseline: today's per-layer sync
    {
        let mut v_ev = Vec::with_capacity(iters);
        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            unsafe {
                ptx.launch_noop(stream);
                event_record(ev, stream).unwrap();
                event_synchronize(ev).unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= warmup {
                v_ev.push(us);
            }
        }
        summarize_us("1a. single: noop + event_record + event_sync", v_ev);

        let mut v_st = Vec::with_capacity(iters);
        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            unsafe {
                ptx.launch_noop(stream);
                stream_synchronize(stream).unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= warmup {
                v_st.push(us);
            }
        }
        summarize_us("1b. single: noop + stream_sync", v_st);

        // Today's 48-layer decode step: 48x graph launch + event_sync (route) + event_sync (cpu join)
        let g_noop = unsafe {
            capture_and_instantiate_raw(stream, || {
                ptx.launch_noop(stream);
                Ok(())
            })
        }
        .unwrap();
        let mut v_48_ev = Vec::with_capacity(chain_iters);
        for i in 0..(10 + chain_iters) {
            let t0 = Instant::now();
            for _ in 0..layers {
                unsafe {
                    g_noop.launch_raw(stream).unwrap();
                    event_record(ev, stream).unwrap();
                    event_synchronize(ev).unwrap();
                }
            }
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= 10 {
                v_48_ev.push(us);
            }
        }
        summarize_us("1c. 48-layer: 48x (graph_launch + event_sync)", v_48_ev);

        let mut v_96_ev = Vec::with_capacity(chain_iters);
        for i in 0..(10 + chain_iters) {
            let t0 = Instant::now();
            for _ in 0..layers {
                unsafe {
                    g_noop.launch_raw(stream).unwrap();
                    event_record(ev, stream).unwrap();
                    event_synchronize(ev).unwrap();
                    g_noop.launch_raw(stream).unwrap();
                    event_record(ev, stream).unwrap();
                    event_synchronize(ev).unwrap();
                }
            }
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= 10 {
                v_96_ev.push(us);
            }
        }
        summarize_us("1d. 48-layer: 96x (graph_launch + event_sync)", v_96_ev);
        drop(g_noop);
    }

    // 2. cudaLaunchHostFunc latency
    {
        let cb_state = Box::new(HostCbState {
            count: AtomicU32::new(0),
        });
        let cb_ptr = (&*cb_state as *const HostCbState) as *mut c_void;

        // 2a. Direct stream cudaLaunchHostFunc
        let mut v_direct = Vec::with_capacity(iters);
        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            ck(
                unsafe { cudaLaunchHostFunc(stream, host_callback_inc, cb_ptr) },
                "cudaLaunchHostFunc",
            )
            .unwrap();
            unsafe { stream_synchronize(stream).unwrap() };
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= warmup {
                v_direct.push(us);
            }
        }
        summarize_us("2a. stream: cudaLaunchHostFunc + stream_sync", v_direct);

        // 2b. Single-node CUDA graph containing noop -> cudaLaunchHostFunc -> noop
        let g_cb1: CudaGraphExec = unsafe {
            capture_and_instantiate_raw(stream, || {
                ptx.launch_noop(stream);
                ck(
                    cudaLaunchHostFunc(stream, host_callback_inc, cb_ptr),
                    "cudaLaunchHostFunc(capture)",
                )?;
                ptx.launch_noop(stream);
                Ok(())
            })
        }
        .unwrap();
        let mut v_g1 = Vec::with_capacity(iters);
        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            unsafe {
                g_cb1.launch_raw(stream).unwrap();
                stream_synchronize(stream).unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= warmup {
                v_g1.push(us);
            }
        }
        summarize_us("2b. graph-1: (noop->HostFunc->noop) + sync", v_g1);
        drop(g_cb1);

        // 2c. 48-layer CUDA graph with 48x (noop -> cudaLaunchHostFunc)
        let g_cb48 = unsafe {
            capture_and_instantiate_raw(stream, || {
                for _ in 0..layers {
                    ptx.launch_noop(stream);
                    ck(
                        cudaLaunchHostFunc(stream, host_callback_inc, cb_ptr),
                        "cudaLaunchHostFunc(48)",
                    )?;
                }
                Ok(())
            })
        }
        .unwrap();
        let mut v_g48 = Vec::with_capacity(chain_iters);
        for i in 0..(10 + chain_iters) {
            let before = cb_state.count.load(Ordering::Acquire);
            let t0 = Instant::now();
            unsafe {
                g_cb48.launch_raw(stream).unwrap();
                stream_synchronize(stream).unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6;
            let after = cb_state.count.load(Ordering::Acquire);
            assert_eq!(after - before, layers as u32);
            if i >= 10 {
                v_g48.push(us);
            }
        }
        summarize_us("2c. graph-48: 48x(noop->HostFunc) + 1 sync", v_g48);
        drop(g_cb48);
    }

    // 3. Allocate mapped pinned flags for MemOps & PTX mapped-flag tests
    let mut host_ptr: *mut c_void = ptr::null_mut();
    ck(
        unsafe {
            cudaHostAlloc(
                &mut host_ptr,
                std::mem::size_of::<MappedFlags>(),
                CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED,
            )
        },
        "cudaHostAlloc(Mapped)",
    )
    .unwrap();
    let flags_host = unsafe { &*(host_ptr as *const MappedFlags) };
    flags_host.ring.store(0, Ordering::Relaxed);
    flags_host.ack.store(0, Ordering::Relaxed);
    flags_host.abort.store(0, Ordering::Relaxed);

    let mut dev_ptr_void: *mut c_void = ptr::null_mut();
    ck(
        unsafe { cudaHostGetDevicePointer(&mut dev_ptr_void, host_ptr, 0) },
        "cudaHostGetDevicePointer",
    )
    .unwrap();
    let ring_dev = dev_ptr_void as u64;
    let ack_dev = ring_dev + 64;
    let abort_dev = ring_dev + 128;
    println!(
        "mapped pinned flag: host={:p}, dev={:#x} (same_va={})",
        host_ptr,
        ring_dev,
        (host_ptr as u64) == ring_dev
    );

    // 3a. Probe cuStreamWriteValue32_v2 / cuStreamWaitValue32_v2 on device & mapped host memory
    {
        let dev_u32 = malloc(256).unwrap();
        let rc_w_dev = unsafe {
            cuStreamWriteValue32_v2(stream, dev_u32, 1, CU_STREAM_WRITE_VALUE_DEFAULT)
        };
        let rc_wait_dev = unsafe {
            cuStreamWaitValue32_v2(stream, dev_u32, 1, CU_STREAM_WAIT_VALUE_EQ)
        };
        let rc_sync_dev = unsafe { stream_synchronize(stream) };
        println!(
            "memops probe (device mem): write_rc={rc_w_dev}, wait_rc={rc_wait_dev}, sync={rc_sync_dev:?}"
        );

        let rc_w_host = unsafe {
            cuStreamWriteValue32_v2(stream, ring_dev, 77, CU_STREAM_WRITE_VALUE_DEFAULT)
        };
        let rc_sync_host = unsafe { stream_synchronize(stream) };
        let seen_host = flags_host.ring.load(Ordering::Acquire);
        let rc_wait_host = unsafe {
            cuStreamWaitValue32_v2(stream, ring_dev, 77, CU_STREAM_WAIT_VALUE_GEQ)
        };
        let rc_sync_wait = unsafe { stream_synchronize(stream) };
        println!(
            "memops probe (mapped host): write_rc={rc_w_host}, sync={rc_sync_host:?}, seen={seen_host}, wait_rc={rc_wait_host}, sync_wait={rc_sync_wait:?}"
        );

        if rc_w_dev == CU_SUCCESS && rc_wait_dev == CU_SUCCESS {
            let cap_res = unsafe {
                capture_and_instantiate_raw(stream, || {
                    cu_ck(
                        cuStreamWriteValue32_v2(stream, dev_u32, 2, CU_STREAM_WRITE_VALUE_DEFAULT),
                        "cuStreamWriteValue32(capture)",
                    )?;
                    cu_ck(
                        cuStreamWaitValue32_v2(stream, dev_u32, 2, CU_STREAM_WAIT_VALUE_GEQ),
                        "cuStreamWaitValue32(capture)",
                    )?;
                    Ok(())
                })
            };
            println!("memops probe (graph capture): ok={}", cap_res.is_ok());
        }
        unsafe { free(dev_u32).unwrap() };
        flags_host.ring.store(0, Ordering::Release);
        flags_host.ack.store(0, Ordering::Release);
    }

    // 3b. Test live CPU<->GPU round trip using cuStreamWriteValue32_v2 + cuStreamWaitValue32_v2
    // inside a 1-node and 48-node CUDA graph (if WDDM supports CPU ack waking cuStreamWaitValue32_v2).
    if unsafe { cuStreamWriteValue32_v2(stream, ring_dev, 0, CU_STREAM_WRITE_VALUE_DEFAULT) } == CU_SUCCESS
        && unsafe { stream_synchronize(stream) }.is_ok()
    {
        let g_memop1 = unsafe {
            capture_and_instantiate_raw(stream, || {
                cu_ck(
                    cuStreamWriteValue32_v2(stream, ring_dev, 1, CU_STREAM_WRITE_VALUE_DEFAULT),
                    "cuStreamWriteValue32(1)",
                )?;
                cu_ck(
                    cuStreamWaitValue32_v2(stream, ack_dev, 1, CU_STREAM_WAIT_VALUE_GEQ),
                    "cuStreamWaitValue32(1)",
                )?;
                Ok(())
            })
        };
        match g_memop1 {
            Ok(g1) => {
                flags_host.ring.store(0, Ordering::Release);
                flags_host.ack.store(0, Ordering::Release);
                fence(Ordering::SeqCst);
                unsafe { g1.launch_raw(stream).unwrap() };
                let dl = Instant::now() + Duration::from_secs(2);
                let mut ok = false;
                while Instant::now() < dl {
                    if flags_host.ring.load(Ordering::Acquire) >= 1 {
                        fence(Ordering::Release);
                        flags_host.ack.store(1, Ordering::Release);
                        ok = true;
                        break;
                    }
                    std::hint::spin_loop();
                }
                if ok {
                    unsafe { stream_synchronize(stream).unwrap() };
                    let mut v_m1 = Vec::with_capacity(iters);
                    for i in 0..(warmup + iters) {
                        flags_host.ring.store(0, Ordering::Release);
                        flags_host.ack.store(0, Ordering::Release);
                        fence(Ordering::SeqCst);
                        let t0 = Instant::now();
                        unsafe { g1.launch_raw(stream).unwrap() };
                        let dl2 = Instant::now() + Duration::from_secs(2);
                        while flags_host.ring.load(Ordering::Acquire) < 1 {
                            if Instant::now() >= dl2 {
                                panic!("3b memop1 timed out at iter {i}");
                            }
                            std::hint::spin_loop();
                        }
                        fence(Ordering::Release);
                        flags_host.ack.store(1, Ordering::Release);
                        unsafe { stream_synchronize(stream).unwrap() };
                        let us = t0.elapsed().as_secs_f64() * 1e6;
                        if i >= warmup {
                            v_m1.push(us);
                        }
                    }
                    summarize_us("3b1. memops graph-1 (Write32+CPU+Wait32)", v_m1);

                    let g48 = unsafe {
                        capture_and_instantiate_raw(stream, || {
                            for layer in 1..=(layers as u32) {
                                cu_ck(
                                    cuStreamWriteValue32_v2(
                                        stream,
                                        ring_dev,
                                        layer,
                                        CU_STREAM_WRITE_VALUE_DEFAULT,
                                    ),
                                    "cuStreamWriteValue32(48)",
                                )?;
                                cu_ck(
                                    cuStreamWaitValue32_v2(
                                        stream,
                                        ack_dev,
                                        layer,
                                        CU_STREAM_WAIT_VALUE_GEQ,
                                    ),
                                    "cuStreamWaitValue32(48)",
                                )?;
                            }
                            Ok(())
                        })
                    }
                    .unwrap();
                    let mut v_m48 = Vec::with_capacity(chain_iters);
                    let mut v_m48_span = Vec::with_capacity(chain_iters);
                    for i in 0..(10 + chain_iters) {
                        flags_host.ring.store(0, Ordering::Release);
                        flags_host.ack.store(0, Ordering::Release);
                        fence(Ordering::SeqCst);
                        let t_launch = Instant::now();
                        unsafe { g48.launch_raw(stream).unwrap() };
                        let mut t_first: Option<Instant> = None;
                        let dl48 = Instant::now() + Duration::from_secs(3);
                        let mut last = 0u32;
                        while last < layers as u32 {
                            let r = flags_host.ring.load(Ordering::Acquire);
                            if r > last {
                                if t_first.is_none() {
                                    t_first = Some(Instant::now());
                                }
                                last = r;
                                fence(Ordering::Release);
                                flags_host.ack.store(r, Ordering::Release);
                            } else if Instant::now() >= dl48 {
                                flags_host.ack.store(layers as u32, Ordering::Release);
                                panic!("3b48 timed out at {last}");
                            } else {
                                std::hint::spin_loop();
                            }
                        }
                        let span_us = t_first.unwrap().elapsed().as_secs_f64() * 1e6;
                        unsafe { stream_synchronize(stream).unwrap() };
                        let tot_us = t_launch.elapsed().as_secs_f64() * 1e6;
                        if i >= 10 {
                            v_m48_span.push(span_us);
                            v_m48.push(tot_us);
                        }
                    }
                    summarize_us("3b2. memops graph-48 CPU ring1..ack48 span", v_m48_span);
                    summarize_us("3b3. memops graph-48 total (+sync)", v_m48);
                } else {
                    println!("3b. memops graph-1 timed out waiting for ring=1 on CPU");
                    flags_host.ack.store(1, Ordering::Release);
                    let _ = unsafe { stream_synchronize(stream) };
                }
            }
            Err(e) => println!("3b. memops graph capture failed: {e}"),
        }
        flags_host.ring.store(0, Ordering::Release);
        flags_host.ack.store(0, Ordering::Release);
    }

    // 4. Mapped host flag written by PTX kernel and spun on by CPU thread
    for sleep_ns in [0u32, 500u32] {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let host_addr = host_ptr as usize;
        let responder = std::thread::spawn(move || {
            let f = unsafe { &*(host_addr as *const MappedFlags) };
            let mut last = 0u32;
            while !stop_bg.load(Ordering::Relaxed) {
                let r = f.ring.load(Ordering::Acquire);
                if r != 0 && r != last {
                    last = r;
                    fence(Ordering::Release);
                    f.ack.store(r, Ordering::Release);
                } else {
                    std::hint::spin_loop();
                }
            }
        });

        let mut v_direct = Vec::with_capacity(iters);
        for i in 0..(warmup + iters) {
            let seq = (i + 1) as u32;
            let t0 = Instant::now();
            unsafe {
                ptx.launch_ring_wait(stream, ring_dev, ack_dev, abort_dev, seq, sleep_ns);
                stream_synchronize(stream).unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= warmup {
                v_direct.push(us);
            }
        }
        summarize_us(
            &format!("4a. mapped-flag direct bg-thread (sleep={sleep_ns}ns)"),
            v_direct,
        );
        stop.store(true, Ordering::Release);
        let _ = responder.join();

        let g_rw1 = unsafe {
            capture_and_instantiate_raw(stream, || {
                ptx.launch_ring_wait(stream, ring_dev, ack_dev, abort_dev, 1, sleep_ns);
                Ok(())
            })
        }
        .unwrap();
        let mut v_g1 = Vec::with_capacity(iters);
        for i in 0..(warmup + iters) {
            flags_host.ring.store(0, Ordering::Release);
            flags_host.ack.store(0, Ordering::Release);
            fence(Ordering::SeqCst);
            let t0 = Instant::now();
            unsafe { g_rw1.launch_raw(stream).unwrap() };
            let dl = Instant::now() + Duration::from_secs(2);
            while flags_host.ring.load(Ordering::Acquire) != 1 {
                if Instant::now() >= dl {
                    flags_host.abort.store(1, Ordering::Release);
                    panic!("4b timed out at iter {i}");
                }
                std::hint::spin_loop();
            }
            fence(Ordering::Release);
            flags_host.ack.store(1, Ordering::Release);
            unsafe { stream_synchronize(stream).unwrap() };
            let us = t0.elapsed().as_secs_f64() * 1e6;
            if i >= warmup {
                v_g1.push(us);
            }
        }
        summarize_us(
            &format!("4b. mapped-flag graph-1 inline (sleep={sleep_ns}ns)"),
            v_g1,
        );
        drop(g_rw1);

        let g_rw48 = unsafe {
            capture_and_instantiate_raw(stream, || {
                for layer in 1..=(layers as u32) {
                    ptx.launch_ring_wait(stream, ring_dev, ack_dev, abort_dev, layer, sleep_ns);
                }
                Ok(())
            })
        }
        .unwrap();
        let mut v_g48 = Vec::with_capacity(chain_iters);
        let mut v_g48_span = Vec::with_capacity(chain_iters);
        for i in 0..(10 + chain_iters) {
            flags_host.ring.store(0, Ordering::Release);
            flags_host.ack.store(0, Ordering::Release);
            fence(Ordering::SeqCst);
            let t0 = Instant::now();
            unsafe { g_rw48.launch_raw(stream).unwrap() };
            let mut t_first: Option<Instant> = None;
            let dl = Instant::now() + Duration::from_secs(3);
            let mut last = 0u32;
            while last < layers as u32 {
                let r = flags_host.ring.load(Ordering::Acquire);
                if r != 0 && r != last {
                    if t_first.is_none() {
                        t_first = Some(Instant::now());
                    }
                    last = r;
                    fence(Ordering::Release);
                    flags_host.ack.store(r, Ordering::Release);
                } else if Instant::now() >= dl {
                    flags_host.abort.store(1, Ordering::Release);
                    panic!("4c timed out at iter {i}, ring={last}");
                } else {
                    std::hint::spin_loop();
                }
            }
            let span_us = t_first.unwrap().elapsed().as_secs_f64() * 1e6;
            unsafe { stream_synchronize(stream).unwrap() };
            let us = t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(flags_host.ack.load(Ordering::Acquire), layers as u32);
            if i >= 10 {
                v_g48_span.push(span_us);
                v_g48.push(us);
            }
        }
        summarize_us(
            &format!("4c. mapped-flag graph-48 ring1..ack48 (sleep={sleep_ns}ns)"),
            v_g48_span,
        );
        summarize_us(
            &format!("4d. mapped-flag graph-48 total (sleep={sleep_ns}ns)"),
            v_g48,
        );
        drop(g_rw48);

        flags_host.ring.store(0, Ordering::Release);
        flags_host.ack.store(0, Ordering::Release);
    }

    unsafe {
        let _ = cudaFreeHost(host_ptr);
        let _ = event_destroy(ev);
        let _ = stream_destroy(stream);
        let _ = device_synchronize();
    }
}
