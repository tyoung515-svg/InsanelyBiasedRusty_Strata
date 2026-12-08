//! Unbuffered asynchronous file reads (Windows IOCP + `FILE_FLAG_NO_BUFFERING`).
//! Exact port of `src/platform/direct_file.cpp` and `include/strata/platform/direct_file.hpp`.

use std::path::Path;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::time::Instant;

pub const ALIGNMENT: usize = 4096;
pub const WAKE_TAG: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Completion {
    pub tag: u64,
    pub bytes: u32,
    pub ok: bool,
}

pub fn now_us() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let base = START.get_or_init(Instant::now);
    base.elapsed().as_secs_f64() * 1_000_000.0
}

fn io_threads(default_threads: i32) -> usize {
    let n = std::env::var("STRATA_IO_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(default_threads);
    n.clamp(1, 64) as usize
}

/// Safe RAII wrapper for a page-aligned buffer allocated via [`DirectFile::alloc_aligned`].
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// Allocates `bytes` (rounded up to at least `ALIGNMENT` internally when `bytes == 0`)
    /// aligned to [`DirectFile::alignment()`].
    pub fn alloc(bytes: usize) -> std::io::Result<Self> {
        let alloc_bytes = bytes.max(ALIGNMENT);
        let p = DirectFile::alloc_aligned(alloc_bytes);
        let ptr = NonNull::new(p).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                format!("DirectFile::alloc_aligned({alloc_bytes}) failed"),
            )
        })?;
        Ok(Self { ptr, len: bytes })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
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
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe {
            DirectFile::free_aligned(self.ptr.as_ptr());
        }
    }
}

#[derive(Clone, Copy)]
struct Pending {
    offset: u64,
    buffer: *mut u8,
    length: u32,
    tag: u64,
}

unsafe impl Send for Pending {}

#[cfg(windows)]
mod imp {
    use super::{io_threads, Completion, Pending, ALIGNMENT, WAKE_TAG};
    use std::collections::VecDeque;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::JoinHandle;
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_HANDLE_EOF, ERROR_IO_PENDING, GENERIC_READ, HANDLE,
        INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, GetFileSizeEx, ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED,
        FILE_FLAG_RANDOM_ACCESS, FILE_SHARE_READ, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::{
        CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatusEx,
        PostQueuedCompletionStatus, OVERLAPPED, OVERLAPPED_ENTRY,
    };
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    use windows_sys::Win32::System::Threading::INFINITE;

    const STATUS_END_OF_FILE: u32 = 0xC000_0011;
    const IMMEDIATE_KEY: usize = 0;
    const WAKE_KEY: usize = 1;

    pub fn alloc_aligned(bytes: usize) -> *mut u8 {
        if bytes == 0 {
            return ptr::null_mut();
        }
        unsafe {
            VirtualAlloc(
                ptr::null(),
                bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast()
        }
    }

    pub unsafe fn free_aligned(p: *mut u8) {
        if !p.is_null() {
            let _ = VirtualFree(p.cast(), 0, MEM_RELEASE);
        }
    }

    #[repr(C)]
    struct Req {
        ov: OVERLAPPED,
        tag: u64,
    }

    #[derive(Clone, Copy)]
    struct SendHandle(HANDLE);
    unsafe impl Send for SendHandle {}
    unsafe impl Sync for SendHandle {}

    struct Handles {
        file: SendHandle,
        port: SendHandle,
        size: u64,
        pool: Vec<JoinHandle<()>>,
    }

    struct Shared {
        free_reqs: VecDeque<*mut Req>,
        all_reqs: Vec<*mut Req>,
        immediate: VecDeque<Completion>,
        queue: VecDeque<Pending>,
        inflight: usize,
        stop: bool,
    }

    unsafe impl Send for Shared {}

    impl Shared {
        fn take_req(&mut self) -> *mut Req {
            if let Some(r) = self.free_reqs.pop_front() {
                return r;
            }
            let r = Box::into_raw(Box::new(Req {
                ov: unsafe { std::mem::zeroed() },
                tag: 0,
            }));
            self.all_reqs.push(r);
            r
        }
    }

    pub struct DirectFileInner {
        handles: Mutex<Handles>,
        state: Arc<(Mutex<Shared>, Condvar)>,
    }

    impl DirectFileInner {
        pub fn new() -> Self {
            Self {
                handles: Mutex::new(Handles {
                    file: SendHandle(INVALID_HANDLE_VALUE),
                    port: SendHandle(ptr::null_mut()),
                    size: 0,
                    pool: Vec::new(),
                }),
                state: Arc::new((
                    Mutex::new(Shared {
                        free_reqs: VecDeque::new(),
                        all_reqs: Vec::new(),
                        immediate: VecDeque::new(),
                        queue: VecDeque::new(),
                        inflight: 0,
                        stop: false,
                    }),
                    Condvar::new(),
                )),
            }
        }

        fn issue_one(file: HANDLE, port: HANDLE, state: &(Mutex<Shared>, Condvar), p: Pending) {
            let r = {
                let mut g = state.0.lock().unwrap();
                g.take_req()
            };
            unsafe {
                ptr::write_bytes(&mut (*r).ov, 0, 1);
                (*r).ov.Anonymous.Anonymous.Offset = (p.offset & 0xFFFF_FFFF) as u32;
                (*r).ov.Anonymous.Anonymous.OffsetHigh = (p.offset >> 32) as u32;
                (*r).tag = p.tag;
                let ok = ReadFile(file, p.buffer, p.length, ptr::null_mut(), &mut (*r).ov);
                if ok == 0 {
                    let e = GetLastError();
                    if e != ERROR_IO_PENDING {
                        let mut g = state.0.lock().unwrap();
                        g.free_reqs.push_back(r);
                        g.inflight = g.inflight.saturating_sub(1);
                        g.immediate.push_back(Completion {
                            tag: p.tag,
                            bytes: 0,
                            ok: e == ERROR_HANDLE_EOF,
                        });
                        let _ = PostQueuedCompletionStatus(port, 0, IMMEDIATE_KEY, ptr::null());
                    }
                }
            }
        }

        fn worker_loop(file: SendHandle, port: SendHandle, state: Arc<(Mutex<Shared>, Condvar)>) {
            let mut g = state.0.lock().unwrap();
            loop {
                while !g.stop && g.queue.is_empty() {
                    g = state.1.wait(g).unwrap();
                }
                if g.stop && g.queue.is_empty() {
                    return;
                }
                let p = g.queue.pop_front().unwrap();
                drop(g);
                Self::issue_one(file.0, port.0, &state, p);
                g = state.0.lock().unwrap();
            }
        }

        pub fn open_inplace(&self, path: &Path) -> std::io::Result<()> {
            self.close();
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            wide.push(0);
            let file = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                    ptr::null_mut(),
                )
            };
            if file == INVALID_HANDLE_VALUE {
                let err = unsafe { GetLastError() };
                return Err(std::io::Error::from_raw_os_error(err as i32));
            }

            let mut sz: i64 = 0;
            if unsafe { GetFileSizeEx(file, &mut sz) } == 0 {
                let err = unsafe { GetLastError() };
                unsafe {
                    let _ = CloseHandle(file);
                }
                return Err(std::io::Error::from_raw_os_error(err as i32));
            }

            let port = unsafe { CreateIoCompletionPort(file, ptr::null_mut(), 0, 1) };
            if port.is_null() {
                let err = unsafe { GetLastError() };
                unsafe {
                    let _ = CloseHandle(file);
                }
                return Err(std::io::Error::from_raw_os_error(err as i32));
            }

            let n = io_threads(4);
            let mut pool = Vec::with_capacity(n);
            for _ in 0..n {
                let f = SendHandle(file);
                let p = SendHandle(port);
                let st = Arc::clone(&self.state);
                pool.push(std::thread::spawn(move || Self::worker_loop(f, p, st)));
            }

            let mut h = self.handles.lock().unwrap();
            h.file = SendHandle(file);
            h.port = SendHandle(port);
            h.size = sz.max(0) as u64;
            h.pool = pool;
            Ok(())
        }

        pub fn close(&self) {
            let (pool, port, file) = {
                let mut h = self.handles.lock().unwrap();
                let pool = std::mem::take(&mut h.pool);
                let port = std::mem::replace(&mut h.port, SendHandle(ptr::null_mut()));
                let file = std::mem::replace(&mut h.file, SendHandle(INVALID_HANDLE_VALUE));
                h.size = 0;
                (pool, port, file)
            };

            {
                let mut g = self.state.0.lock().unwrap();
                g.stop = true;
            }
            self.state.1.notify_all();
            for t in pool {
                let _ = t.join();
            }

            if file.0 != INVALID_HANDLE_VALUE && !port.0.is_null() {
                let has_inflight = self.state.0.lock().unwrap().inflight > 0;
                if has_inflight {
                    unsafe {
                        let _ = CancelIoEx(file.0, ptr::null());
                    }
                    let mut entries: [OVERLAPPED_ENTRY; 64] = unsafe { std::mem::zeroed() };
                    while self.state.0.lock().unwrap().inflight > 0 {
                        let mut got: u32 = 0;
                        let ok = unsafe {
                            GetQueuedCompletionStatusEx(
                                port.0,
                                entries.as_mut_ptr(),
                                64,
                                &mut got,
                                5000,
                                0,
                            )
                        };
                        if ok == 0 || got == 0 {
                            break;
                        }
                        let mut g = self.state.0.lock().unwrap();
                        for entry in &entries[..got as usize] {
                            if !entry.lpOverlapped.is_null() {
                                let r = entry.lpOverlapped as *mut Req;
                                g.free_reqs.push_back(r);
                                g.inflight = g.inflight.saturating_sub(1);
                            }
                        }
                    }
                }
            }

            unsafe {
                if !port.0.is_null() {
                    let _ = CloseHandle(port.0);
                }
                if file.0 != INVALID_HANDLE_VALUE {
                    let _ = CloseHandle(file.0);
                }
            }

            let mut g = self.state.0.lock().unwrap();
            g.stop = false;
            g.inflight = 0;
            g.immediate.clear();
            g.queue.clear();
        }

        pub fn is_open(&self) -> bool {
            self.handles.lock().unwrap().file.0 != INVALID_HANDLE_VALUE
        }

        pub fn size(&self) -> u64 {
            self.handles.lock().unwrap().size
        }

        pub fn submit(
            &self,
            offset: u64,
            buffer: *mut u8,
            length: u32,
            tag: u64,
        ) -> std::io::Result<()> {
            if !self.is_open() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    "DirectFile: not open",
                ));
            }
            let align = ALIGNMENT as u64;
            if offset % align != 0
                || (length as u64) % align != 0
                || (buffer as usize) % ALIGNMENT != 0
                || length == 0
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "DirectFile: unaligned request",
                ));
            }
            {
                let mut g = self.state.0.lock().unwrap();
                g.queue.push_back(Pending {
                    offset,
                    buffer,
                    length,
                    tag,
                });
                g.inflight += 1;
            }
            self.state.1.notify_one();
            Ok(())
        }

        pub fn wait(&self, out: &mut [Completion], timeout_ms: i32) -> usize {
            let max = out.len();
            if max == 0 {
                return 0;
            }
            let mut n = 0usize;
            {
                let mut g = self.state.0.lock().unwrap();
                while n < max {
                    if let Some(c) = g.immediate.pop_front() {
                        out[n] = c;
                        n += 1;
                    } else {
                        break;
                    }
                }
            }
            let port = {
                let h = self.handles.lock().unwrap();
                if h.file.0 == INVALID_HANDLE_VALUE {
                    return n;
                }
                h.port
            };
            if n == max || port.0.is_null() {
                return n;
            }
            let mut entries: [OVERLAPPED_ENTRY; 64] = unsafe { std::mem::zeroed() };
            let want = (max - n).min(64) as u32;
            let mut got: u32 = 0;
            let t = if timeout_ms < 0 {
                INFINITE
            } else {
                timeout_ms as u32
            };
            let ok = unsafe {
                GetQueuedCompletionStatusEx(
                    port.0,
                    entries.as_mut_ptr(),
                    want,
                    &mut got,
                    if n > 0 { 0 } else { t },
                    0,
                )
            };
            if ok == 0 {
                return n;
            }
            let mut g = self.state.0.lock().unwrap();
            for entry in &entries[..got as usize] {
                if entry.lpOverlapped.is_null() {
                    while n < max {
                        if let Some(c) = g.immediate.pop_front() {
                            out[n] = c;
                            n += 1;
                        } else {
                            break;
                        }
                    }
                    if entry.lpCompletionKey == WAKE_KEY {
                        let wake_c = Completion {
                            tag: WAKE_TAG,
                            bytes: 0,
                            ok: true,
                        };
                        if n < max {
                            out[n] = wake_c;
                            n += 1;
                        } else {
                            g.immediate.push_back(wake_c);
                        }
                    }
                    continue;
                }
                let r = entry.lpOverlapped as *mut Req;
                let status = unsafe { (*r).ov.Internal as u32 };
                let tag = unsafe { (*r).tag };
                g.inflight = g.inflight.saturating_sub(1);
                let c = Completion {
                    tag,
                    bytes: entry.dwNumberOfBytesTransferred,
                    ok: status == 0 || status == STATUS_END_OF_FILE,
                };
                if n < max {
                    out[n] = c;
                    n += 1;
                } else {
                    g.immediate.push_back(c);
                }
                g.free_reqs.push_back(r);
            }
            n
        }

        pub fn wake(&self) {
            let port = self.handles.lock().unwrap().port;
            if !port.0.is_null() {
                unsafe {
                    let _ = PostQueuedCompletionStatus(port.0, 0, WAKE_KEY, ptr::null());
                }
            }
        }
    }

    impl Drop for DirectFileInner {
        fn drop(&mut self) {
            self.close();
            let mut g = self.state.0.lock().unwrap();
            for r in g.all_reqs.drain(..) {
                unsafe {
                    drop(Box::from_raw(r));
                }
            }
            g.free_reqs.clear();
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{io_threads, Completion, Pending, ALIGNMENT, WAKE_TAG};
    use std::alloc::{alloc, dealloc, Layout};
    use std::collections::{HashMap, VecDeque};
    use std::fs::File;
    use std::path::Path;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread::JoinHandle;
    use std::time::Duration;

    fn alloc_sizes() -> &'static Mutex<HashMap<usize, usize>> {
        static SIZES: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();
        SIZES.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub fn alloc_aligned(bytes: usize) -> *mut u8 {
        if bytes == 0 {
            return std::ptr::null_mut();
        }
        let Ok(layout) = Layout::from_size_align(bytes, ALIGNMENT) else {
            return std::ptr::null_mut();
        };
        let ptr = unsafe { alloc(layout) };
        if !ptr.is_null() {
            alloc_sizes().lock().unwrap().insert(ptr as usize, bytes);
        }
        ptr
    }

    pub unsafe fn free_aligned(p: *mut u8) {
        if p.is_null() {
            return;
        }
        if let Some(bytes) = alloc_sizes().lock().unwrap().remove(&(p as usize)) {
            if let Ok(layout) = Layout::from_size_align(bytes, ALIGNMENT) {
                dealloc(p, layout);
            }
        }
    }

    struct Shared {
        file: Option<Arc<File>>,
        size: u64,
        queue: VecDeque<Pending>,
        done: VecDeque<Completion>,
        inflight: usize,
        stop: bool,
    }

    unsafe impl Send for Shared {}

    pub struct DirectFileInner {
        state: Arc<(Mutex<Shared>, Condvar, Condvar)>,
        pool: Mutex<Vec<JoinHandle<()>>>,
    }

    impl DirectFileInner {
        pub fn new() -> Self {
            Self {
                state: Arc::new((
                    Mutex::new(Shared {
                        file: None,
                        size: 0,
                        queue: VecDeque::new(),
                        done: VecDeque::new(),
                        inflight: 0,
                        stop: false,
                    }),
                    Condvar::new(),
                    Condvar::new(),
                )),
                pool: Mutex::new(Vec::new()),
            }
        }

        pub fn open_inplace(&self, path: &Path) -> std::io::Result<()> {
            self.close();
            let file = File::open(path)?;
            let size = file.metadata()?.len();
            {
                let mut g = self.state.0.lock().unwrap();
                g.file = Some(Arc::new(file));
                g.size = size;
            }
            let n = io_threads(16);
            let mut pool = self.pool.lock().unwrap();
            for _ in 0..n {
                let st = Arc::clone(&self.state);
                pool.push(std::thread::spawn(move || {
                    let mut g = st.0.lock().unwrap();
                    loop {
                        while !g.stop && g.queue.is_empty() {
                            g = st.1.wait(g).unwrap();
                        }
                        if g.stop && g.queue.is_empty() {
                            return;
                        }
                        let p = g.queue.pop_front().unwrap();
                        let file = g.file.clone();
                        drop(g);
                        let (bytes, ok) = match file {
                            Some(f) => {
                                #[cfg(unix)]
                                {
                                    use std::os::unix::fs::FileExt;
                                    let buf = unsafe {
                                        std::slice::from_raw_parts_mut(p.buffer, p.length as usize)
                                    };
                                    match f.read_at(buf, p.offset) {
                                        Ok(n) => (n as u32, true),
                                        Err(_) => (0, false),
                                    }
                                }
                                #[cfg(not(unix))]
                                {
                                    let _ = f;
                                    (0, false)
                                }
                            }
                            None => (0, false),
                        };
                        g = st.0.lock().unwrap();
                        g.inflight = g.inflight.saturating_sub(1);
                        g.done.push_back(Completion {
                            tag: p.tag,
                            bytes,
                            ok,
                        });
                        st.2.notify_all();
                    }
                }));
            }
            Ok(())
        }

        pub fn close(&self) {
            let pool = {
                let mut p = self.pool.lock().unwrap();
                std::mem::take(&mut *p)
            };
            {
                let mut g = self.state.0.lock().unwrap();
                g.stop = true;
            }
            self.state.1.notify_all();
            for h in pool {
                let _ = h.join();
            }
            let mut g = self.state.0.lock().unwrap();
            g.stop = false;
            g.inflight = 0;
            g.file = None;
            g.size = 0;
            g.queue.clear();
            g.done.clear();
        }

        pub fn is_open(&self) -> bool {
            self.state.0.lock().unwrap().file.is_some()
        }

        pub fn size(&self) -> u64 {
            self.state.0.lock().unwrap().size
        }

        pub fn submit(
            &self,
            offset: u64,
            buffer: *mut u8,
            length: u32,
            tag: u64,
        ) -> std::io::Result<()> {
            if !self.is_open() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotConnected,
                    "DirectFile: not open",
                ));
            }
            if offset % (ALIGNMENT as u64) != 0
                || (length as u64) % (ALIGNMENT as u64) != 0
                || (buffer as usize) % ALIGNMENT != 0
                || length == 0
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "DirectFile: unaligned request",
                ));
            }
            {
                let mut g = self.state.0.lock().unwrap();
                g.queue.push_back(Pending {
                    offset,
                    buffer,
                    length,
                    tag,
                });
                g.inflight += 1;
            }
            self.state.1.notify_one();
            Ok(())
        }

        pub fn wait(&self, out: &mut [Completion], timeout_ms: i32) -> usize {
            let mut g = self.state.0.lock().unwrap();
            if g.done.is_empty() && timeout_ms != 0 {
                if timeout_ms < 0 {
                    while g.done.is_empty() {
                        g = self.state.2.wait(g).unwrap();
                    }
                } else {
                    let (ng, _) = self
                        .state
                        .2
                        .wait_timeout_while(g, Duration::from_millis(timeout_ms as u64), |s| {
                            s.done.is_empty()
                        })
                        .unwrap();
                    g = ng;
                }
            }
            let mut n = 0usize;
            while n < out.len() {
                if let Some(c) = g.done.pop_front() {
                    out[n] = c;
                    n += 1;
                } else {
                    break;
                }
            }
            n
        }

        pub fn wake(&self) {
            let mut g = self.state.0.lock().unwrap();
            g.done.push_back(Completion {
                tag: WAKE_TAG,
                bytes: 0,
                ok: true,
            });
            self.state.2.notify_all();
        }
    }

    impl Drop for DirectFileInner {
        fn drop(&mut self) {
            self.close();
        }
    }
}

/// Unbuffered asynchronous random-access reader using Windows IOCP (`FILE_FLAG_NO_BUFFERING`).
pub struct DirectFile {
    inner: imp::DirectFileInner,
}

unsafe impl Send for DirectFile {}
unsafe impl Sync for DirectFile {}

impl DirectFile {
    pub fn new() -> Self {
        Self {
            inner: imp::DirectFileInner::new(),
        }
    }

    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let df = Self::new();
        df.open_path(path)?;
        Ok(df)
    }

    pub fn open_path(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        self.inner.open_inplace(path.as_ref())
    }

    pub const fn alignment() -> usize {
        ALIGNMENT
    }

    pub fn close(&self) {
        self.inner.close();
    }

    pub fn is_open(&self) -> bool {
        self.inner.is_open()
    }

    pub fn size(&self) -> u64 {
        self.inner.size()
    }

    /// Queues an aligned asynchronous read. Every queued request produces exactly one completion.
    ///
    /// Caller must ensure `buffer` points to at least `length` writable bytes aligned to `4096`
    /// and remains valid until the corresponding [`Completion`] is returned by [`Self::wait`].
    pub fn submit(
        &self,
        offset: u64,
        buffer: *mut u8,
        length: u32,
        tag: u64,
    ) -> std::io::Result<()> {
        self.inner.submit(offset, buffer, length, tag)
    }

    pub fn wait(&self, out: &mut [Completion], timeout_ms: i32) -> usize {
        self.inner.wait(out, timeout_ms)
    }

    pub fn wake(&self) {
        self.inner.wake();
    }

    pub fn alloc_aligned(bytes: usize) -> *mut u8 {
        imp::alloc_aligned(bytes)
    }

    /// # Safety
    /// `p` must have been allocated by [`Self::alloc_aligned`] (or be null).
    pub unsafe fn free_aligned(p: *mut u8) {
        imp::free_aligned(p);
    }
}

impl Default for DirectFile {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn direct_file_roundtrip_aligned_and_short_eof() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("strata_cuda_direct_file_test_{}.bin", std::process::id()));

        let mut expected = vec![0u8; 10_000];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&expected).unwrap();
            f.sync_all().unwrap();
        }

        let df = DirectFile::open(&path).unwrap();
        assert!(df.is_open());
        assert_eq!(df.size(), 10_000);

        let mut buf = AlignedBuf::alloc(4096).unwrap();
        assert_eq!((buf.as_ptr() as usize) % DirectFile::alignment(), 0);

        // Unaligned request must be rejected.
        let bad = df.submit(512, buf.as_mut_ptr(), 4096, 99);
        assert!(bad.is_err());

        // Read first full 4096-byte page.
        df.submit(0, buf.as_mut_ptr(), 4096, 1).unwrap();
        let mut comp = [Completion::default(); 4];
        let mut got = 0;
        while got == 0 {
            got = df.wait(&mut comp, 2000);
        }
        assert_eq!(got, 1);
        assert_eq!(comp[0].tag, 1);
        assert!(comp[0].ok);
        assert_eq!(comp[0].bytes, 4096);
        assert_eq!(buf.as_slice(), &expected[..4096]);

        // Read tail page [8192, 12288) -> short read of 1808 bytes at EOF.
        let mut tail_buf = AlignedBuf::alloc(4096).unwrap();
        df.submit(8192, tail_buf.as_mut_ptr(), 4096, 2).unwrap();
        let mut got2 = 0;
        while got2 == 0 {
            got2 = df.wait(&mut comp, 2000);
        }
        assert_eq!(got2, 1);
        assert_eq!(comp[0].tag, 2);
        assert!(comp[0].ok);
        assert_eq!(comp[0].bytes, 1808);
        assert_eq!(&tail_buf.as_slice()[..1808], &expected[8192..10_000]);

        // Test wake().
        df.wake();
        let got_wake = df.wait(&mut comp, 1000);
        assert_eq!(got_wake, 1);
        assert_eq!(comp[0].tag, WAKE_TAG);
        assert!(comp[0].ok);

        df.close();
        assert!(!df.is_open());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn direct_file_concurrent_queued_reads() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("strata_cuda_direct_file_multi_{}.bin", std::process::id()));
        const PAGES: usize = 32;
        let mut expected = vec![0u8; PAGES * 4096];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(251) ^ (i >> 8)) & 0xFF) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&expected).unwrap();
            f.sync_all().unwrap();
        }

        let df = DirectFile::open(&path).unwrap();

        let mut bufs: Vec<AlignedBuf> = (0..PAGES)
            .map(|_| AlignedBuf::alloc(4096).unwrap())
            .collect();
        for (idx, buf) in bufs.iter_mut().enumerate() {
            df.submit((idx as u64) * 4096, buf.as_mut_ptr(), 4096, idx as u64)
                .unwrap();
        }

        let mut seen = vec![false; PAGES];
        let mut done = 0usize;
        let mut comp = [Completion::default(); 16];
        while done < PAGES {
            let n = df.wait(&mut comp, 5000);
            assert!(n > 0, "timed out waiting for completions ({done}/{PAGES})");
            for c in &comp[..n] {
                assert!(c.ok);
                assert_eq!(c.bytes, 4096);
                let idx = c.tag as usize;
                assert!(!seen[idx]);
                seen[idx] = true;
                done += 1;
            }
        }
        for (idx, buf) in bufs.iter().enumerate() {
            assert_eq!(buf.as_slice(), &expected[idx * 4096..(idx + 1) * 4096]);
        }
        df.close();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn direct_file_close_cancels_and_drains_inflight_reads() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("strata_cuda_direct_file_cancel_{}.bin", std::process::id()));
        const PAGES: usize = 16;
        let data = vec![0x5Au8; PAGES * 4096];
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
            f.sync_all().unwrap();
        }

        let df = DirectFile::open(&path).unwrap();
        let mut bufs: Vec<AlignedBuf> = (0..PAGES)
            .map(|_| AlignedBuf::alloc(4096).unwrap())
            .collect();
        for (idx, buf) in bufs.iter_mut().enumerate() {
            df.submit((idx as u64) * 4096, buf.as_mut_ptr(), 4096, idx as u64)
                .unwrap();
        }
        // Immediately close without waiting for completions; must cancel/drain cleanly before returning.
        df.close();
        assert!(!df.is_open());
        drop(df);
        drop(bufs);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn direct_file_past_eof_does_not_emit_wake_tag() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("strata_cuda_direct_file_eof_{}.bin", std::process::id()));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&[1u8; 4096]).unwrap();
            f.sync_all().unwrap();
        }

        let df = DirectFile::open(&path).unwrap();
        let mut buf = AlignedBuf::alloc(4096).unwrap();
        // Offset strictly past EOF -> Windows ReadFile returns ERROR_HANDLE_EOF synchronously.
        df.submit(8192, buf.as_mut_ptr(), 4096, 42).unwrap();
        let mut comp = [Completion::default(); 4];
        let mut got = 0;
        while got == 0 {
            got = df.wait(&mut comp, 2000);
        }
        assert_eq!(got, 1);
        assert_eq!(comp[0].tag, 42);
        assert!(comp[0].ok);
        assert_eq!(comp[0].bytes, 0);

        df.close();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn direct_file_wait_single_slot_preserves_overflow_completions() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "strata_cuda_direct_file_overflow_{}.bin",
            std::process::id()
        ));
        let mut expected = vec![0u8; 8192];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = ((i * 37 + 5) & 0xFF) as u8;
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&expected).unwrap();
            f.sync_all().unwrap();
        }

        let df = DirectFile::open(&path).unwrap();
        let mut buf0 = AlignedBuf::alloc(4096).unwrap();
        let mut buf1 = AlignedBuf::alloc(4096).unwrap();
        df.submit(0, buf0.as_mut_ptr(), 4096, 10).unwrap();
        df.submit(4096, buf1.as_mut_ptr(), 4096, 11).unwrap();
        df.wake();

        let mut got_tags = Vec::new();
        let mut single = [Completion::default(); 1];
        while got_tags.len() < 3 {
            let n = df.wait(&mut single, 2000);
            assert!(n == 1, "expected 1 completion, got {n}");
            assert!(single[0].ok);
            got_tags.push(single[0].tag);
        }
        got_tags.sort_unstable();
        assert_eq!(got_tags, vec![10, 11, WAKE_TAG]);
        assert_eq!(buf0.as_slice(), &expected[..4096]);
        assert_eq!(buf1.as_slice(), &expected[4096..]);

        df.close();
        let _ = std::fs::remove_file(&path);
    }
}
