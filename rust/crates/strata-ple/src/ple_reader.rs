use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use strata_cuda::now_us;

use crate::{PleError, Result};

pub const ROW_BYTES: u32 = 90;
pub const PAGE: u32 = 4096;
pub const WAKE_TAG: u64 = strata_cuda::WAKE_TAG;

const LATENCY_RING: usize = 65536;
const WAYS: usize = 8;
const EMPTY: u32 = u32::MAX;

#[derive(Debug, Clone, Default)]
pub struct ReaderStats {
    pub requests: u64,
    pub cache_hits: u64,
    pub dedup_rows: u64,
    pub reads: u64,
    pub bytes: u64,
    pub wait_us: f64,
    pub submit_us: f64,
    pub read_us_sum: f64,
    pub late_injected: u64,
    pub keepalive_reads: u64,
    pub keepalive_us_max: f64,
    pub read_us: Vec<f32>,
}

impl ReaderStats {
    pub fn percentile(&self, q: f64) -> f64 {
        if self.read_us.is_empty() {
            return 0.0;
        }
        let mut v = self.read_us.clone();
        let last = v.len() - 1;
        let k = last.min((q * last as f64 + 0.5) as usize);
        let (_, nth, _) = v.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
        *nth as f64
    }
}

/// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
struct RowCache {
    sets: usize,
    rb: usize,
    keys: Vec<u32>,
    data: Vec<u8>,
    next: Vec<u8>,
    used: u64,
}

impl RowCache {
    fn new() -> Self {
        Self {
            sets: 0,
            rb: ROW_BYTES as usize,
            keys: Vec::new(),
            data: Vec::new(),
            next: Vec::new(),
            used: 0,
        }
    }

    fn init(&mut self, rows: u64, row_bytes: u32) {
        self.sets = (rows / WAYS as u64) as usize;
        self.rb = row_bytes as usize;
        self.keys.clear();
        self.keys.resize(self.sets * WAYS, EMPTY);
        self.data.clear();
        self.data.resize(self.sets * WAYS * self.rb, 0);
        self.next.clear();
        self.next.resize(self.sets, 0);
        self.used = 0;
    }

    #[inline]
    fn mix(r: u32) -> u64 {
        let x = (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
        x ^ (x >> 29)
    }

    fn find(&self, row: u32) -> Option<&[u8]> {
        if self.sets == 0 {
            return None;
        }
        let s = (Self::mix(row) % self.sets as u64) as usize;
        let base = s * WAYS;
        for w in 0..WAYS {
            if self.keys[base + w] == row {
                let off = (base + w) * self.rb;
                return Some(&self.data[off..off + self.rb]);
            }
        }
        None
    }

    fn insert(&mut self, row: u32, bytes: &[u8]) {
        if self.sets == 0 || self.find(row).is_some() {
            return;
        }
        let s = (Self::mix(row) % self.sets as u64) as usize;
        let w = self.next[s] as usize;
        self.next[s] = ((w + 1) % WAYS) as u8;
        let idx = s * WAYS + w;
        if self.keys[idx] == EMPTY {
            self.used += 1;
        }
        self.keys[idx] = row;
        let off = idx * self.rb;
        self.data[off..off + self.rb].copy_from_slice(&bytes[..self.rb]);
    }

    fn capacity(&self) -> u64 {
        (self.sets * WAYS) as u64
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct IoCompletion {
    pub tag: u64,
    pub bytes: u32,
    pub ok: bool,
}

/// Abstract direct-I/O file backend (implemented by `strata_cuda::platform::DirectFile` and test doubles).
pub trait DirectIo: Send + Sync {
    fn is_open(&self) -> bool;
    fn size(&self) -> u64;
    fn submit(
        &self,
        offset: u64,
        buffer: *mut u8,
        length: u32,
        tag: u64,
    ) -> std::result::Result<(), String>;
    fn wait(&self, out: &mut [IoCompletion], timeout_ms: i32) -> usize;
    fn wake(&self);
    fn close(&self);
}

struct StrataDirectFile {
    file: strata_cuda::platform::DirectFile,
}

impl DirectIo for StrataDirectFile {
    fn is_open(&self) -> bool {
        self.file.is_open()
    }

    fn size(&self) -> u64 {
        self.file.size()
    }

    fn submit(
        &self,
        offset: u64,
        buffer: *mut u8,
        length: u32,
        tag: u64,
    ) -> std::result::Result<(), String> {
        self.file
            .submit(offset, buffer, length, tag)
            .map_err(|e| e.to_string())
    }

    fn wait(&self, out: &mut [IoCompletion], timeout_ms: i32) -> usize {
        let mut raw = [strata_cuda::platform::Completion::default(); 64];
        let max = out.len().min(raw.len());
        let n = self.file.wait(&mut raw[..max], timeout_ms);
        for i in 0..n {
            out[i] = IoCompletion {
                tag: raw[i].tag,
                bytes: raw[i].bytes,
                ok: raw[i].ok,
            };
        }
        n
    }

    fn wake(&self) {
        self.file.wake();
    }

    fn close(&self) {
        self.file.close();
    }
}

struct AlignedSlab {
    ptr: *mut u8,
    bytes: usize,
    use_direct_alloc: bool,
}

// SAFETY: Slots inside the slab are partitioned across `free_slots` and `inflight` with exclusive ownership.
unsafe impl Send for AlignedSlab {}
unsafe impl Sync for AlignedSlab {}

impl AlignedSlab {
    fn alloc_direct(bytes: usize) -> Option<Self> {
        let ptr = strata_cuda::platform::DirectFile::alloc_aligned(bytes);
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                bytes,
                use_direct_alloc: true,
            })
        }
    }

    fn alloc_fallback(bytes: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(bytes.max(PAGE as usize), PAGE as usize)
            .expect("valid slab layout");
        // SAFETY: layout has non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "failed to allocate aligned slab");
        Self {
            ptr,
            bytes,
            use_direct_alloc: false,
        }
    }

    fn slot_ptr(&self, s: usize) -> *mut u8 {
        // SAFETY: caller ensures `s < max_inflight`.
        unsafe { self.ptr.add(s * 2 * PAGE as usize) }
    }

    unsafe fn slot_slice(&self, s: usize, len: usize) -> &[u8] {
        std::slice::from_raw_parts(self.slot_ptr(s), len)
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        if self.use_direct_alloc {
            unsafe { strata_cuda::platform::DirectFile::free_aligned(self.ptr) };
        } else {
            let layout =
                std::alloc::Layout::from_size_align(self.bytes.max(PAGE as usize), PAGE as usize)
                    .expect("valid slab layout");
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
        self.ptr = std::ptr::null_mut();
    }
}

#[derive(Clone, Copy)]
struct Use {
    row: u32,
    in_page: u32,
    dst: *mut u8,
}

// SAFETY: Caller guarantees `dst` stays valid and unaliased until `collect` returns.
unsafe impl Send for Use {}
unsafe impl Sync for Use {}

#[derive(Default)]
struct Job {
    offset: u64,
    length: u32,
    ticket: u32,
    uses: Vec<Use>,
    issued_us: f64,
    keepalive: bool,
}

#[derive(Default)]
struct TicketState {
    pending: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ticket {
    pub id: u32,
}

pub struct OwnedTicket {
    pub ticket: Ticket,
    buf: Vec<u8>,
}

struct Inner {
    table_offset: u64,
    n_rows: u64,
    row_bytes: u32,
    max_inflight: u32,
    slab: Option<AlignedSlab>,
    free_slots: Vec<u32>,
    inflight: Vec<Job>,
    delayed: Vec<IoCompletion>,
    queue: VecDeque<Job>,
    tickets: HashMap<u32, TicketState>,
    next_ticket: u32,
    cache: RowCache,
    stats: ReaderStats,
    ring_pos: usize,
    delay_us: f64,
    error: Option<String>,
    keep_us: f64,
    keep_window_us: f64,
    last_issue_us: f64,
    last_read_us: f64,
    rng: u64,
    threaded: bool,
    stop: bool,
}

impl Inner {
    fn new() -> Self {
        Self {
            table_offset: 0,
            n_rows: 0,
            row_bytes: ROW_BYTES,
            max_inflight: 0,
            slab: None,
            free_slots: Vec::new(),
            inflight: Vec::new(),
            delayed: Vec::new(),
            queue: VecDeque::new(),
            tickets: HashMap::new(),
            next_ticket: 1,
            cache: RowCache::new(),
            stats: ReaderStats::default(),
            ring_pos: 0,
            delay_us: 0.0,
            error: None,
            keep_us: 0.0,
            keep_window_us: 0.0,
            last_issue_us: 0.0,
            last_read_us: 0.0,
            rng: 0x9E37_79B9_7F4A_7C15u64,
            threaded: false,
            stop: false,
        }
    }

    fn busy(&self) -> bool {
        self.free_slots.len() < self.max_inflight as usize || !self.delayed.is_empty()
    }

    fn cancel_queued(&mut self) {
        for job in &self.queue {
            if let Some(ts) = self.tickets.get_mut(&job.ticket) {
                if ts.pending > 0 {
                    ts.pending -= 1;
                }
            }
        }
        self.queue.clear();
    }

    fn record_latency(&mut self, us: f64) {
        self.stats.read_us_sum += us;
        if self.stats.read_us.len() < LATENCY_RING {
            self.stats.read_us.push(us as f32);
        } else {
            let idx = self.ring_pos % LATENCY_RING;
            self.ring_pos += 1;
            self.stats.read_us[idx] = us as f32;
        }
    }

    fn pump(&mut self, file: &dyn DirectIo) -> bool {
        while !self.queue.is_empty() && !self.free_slots.is_empty() {
            let s = self.free_slots.pop().unwrap();
            let su = s as usize;
            self.inflight[su] = self.queue.pop_front().unwrap();
            let issued = now_us();
            self.inflight[su].issued_us = issued;
            let offset = self.inflight[su].offset;
            let length = self.inflight[su].length;
            let keepalive = self.inflight[su].keepalive;
            let buf = self.slab.as_ref().expect("slab allocated").slot_ptr(su);
            if let Err(err) = file.submit(offset, buf, length, s as u64) {
                if keepalive {
                    self.keep_us = 0.0;
                    self.inflight[su].keepalive = false;
                    self.free_slots.push(s);
                    continue;
                }
                let ticket = self.inflight[su].ticket;
                self.inflight[su].uses.clear();
                if let Some(ts) = self.tickets.get_mut(&ticket) {
                    if ts.pending > 0 {
                        ts.pending -= 1;
                    }
                }
                self.error = Some(err);
                self.free_slots.push(s);
                self.cancel_queued();
                return false;
            }
            self.last_read_us = issued;
            if !keepalive {
                self.stats.submit_us += now_us() - issued;
                self.stats.reads += 1;
            }
        }
        true
    }

    fn keepalive_due(&self, now: f64) -> f64 {
        if self.keep_us <= 0.0
            || self.error.is_some()
            || self.last_issue_us <= 0.0
            || now - self.last_issue_us > self.keep_window_us
        {
            return -1.0;
        }
        self.last_read_us + self.keep_us
    }

    fn queue_keepalive(&mut self) {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        let first = self.table_offset / PAGE as u64;
        let end = (self.table_offset + self.n_rows * self.row_bytes as u64) / PAGE as u64;
        let span = end.saturating_sub(first);
        let page_idx = first + if span > 0 { self.rng % span } else { 0 };
        self.queue.push_back(Job {
            offset: page_idx * PAGE as u64,
            length: PAGE,
            ticket: 0,
            uses: Vec::new(),
            issued_us: 0.0,
            keepalive: true,
        });
    }

    fn finish(&mut self, c: IoCompletion, file: &dyn DirectIo) -> bool {
        let su = c.tag as usize;
        if su >= self.inflight.len() {
            self.error = Some("PleReader: invalid table-read completion".into());
            self.cancel_queued();
            return false;
        }
        let s = su as u32;
        if self.inflight[su].keepalive {
            if c.ok {
                self.stats.keepalive_reads += 1;
                let elapsed = now_us() - self.inflight[su].issued_us;
                if elapsed > self.stats.keepalive_us_max {
                    self.stats.keepalive_us_max = elapsed;
                }
            } else {
                self.keep_us = 0.0;
            }
            self.inflight[su].keepalive = false;
            self.free_slots.push(s);
            return if self.error.is_none() {
                self.pump(file)
            } else {
                true
            };
        }
        if !c.ok {
            self.error = Some("PleReader: a table read failed".into());
            self.cancel_queued();
            let ticket = self.inflight[su].ticket;
            self.inflight[su].uses.clear();
            if let Some(ts) = self.tickets.get_mut(&ticket) {
                if ts.pending > 0 {
                    ts.pending -= 1;
                }
            }
            self.free_slots.push(s);
            return false;
        }
        let issued_us = self.inflight[su].issued_us;
        self.record_latency(now_us() - issued_us);
        self.stats.bytes += c.bytes as u64;
        let rb = self.row_bytes as usize;
        for u in &self.inflight[su].uses {
            if u.in_page as usize + rb > c.bytes as usize {
                self.error = Some("PleReader: short read inside the table".into());
                self.cancel_queued();
                let ticket = self.inflight[su].ticket;
                self.inflight[su].uses.clear();
                if let Some(ts) = self.tickets.get_mut(&ticket) {
                    if ts.pending > 0 {
                        ts.pending -= 1;
                    }
                }
                self.free_slots.push(s);
                return false;
            }
        }
        let slab = self.slab.as_ref().expect("slab allocated");
        // SAFETY: `c.bytes <= 2 * PAGE` and we verified every `in_page + rb <= c.bytes`.
        let buf = unsafe { slab.slot_slice(su, c.bytes as usize) };
        let uses = std::mem::take(&mut self.inflight[su].uses);
        for u in &uses {
            let off = u.in_page as usize;
            let row_slice = &buf[off..off + rb];
            unsafe { std::ptr::copy_nonoverlapping(row_slice.as_ptr(), u.dst, rb) };
            self.cache.insert(u.row, row_slice);
        }
        let ticket = self.inflight[su].ticket;
        if let Some(ts) = self.tickets.get_mut(&ticket) {
            if ts.pending > 0 {
                ts.pending -= 1;
            }
        }
        self.free_slots.push(s);
        if self.error.is_none() {
            self.pump(file)
        } else {
            true
        }
    }

    fn process(&mut self, got: &[IoCompletion], file: &dyn DirectIo) -> bool {
        let mut ok = true;
        for &c in got {
            if c.tag == WAKE_TAG {
                continue;
            }
            if c.tag as usize >= self.inflight.len() {
                self.error = Some("PleReader: invalid table-read completion".into());
                self.cancel_queued();
                ok = false;
                continue;
            }
            if self.delay_us > 0.0 && now_us() - self.inflight[c.tag as usize].issued_us < self.delay_us {
                self.delayed.push(c);
                self.stats.late_injected += 1;
                continue;
            }
            if !self.finish(c, file) {
                ok = false;
            }
        }
        ok
    }

    fn release_delayed(&mut self, file: &dyn DirectIo) -> bool {
        let now = now_us();
        let mut i = 0;
        while i < self.delayed.len() {
            let tag = self.delayed[i].tag as usize;
            if now - self.inflight[tag].issued_us >= self.delay_us {
                let c = self.delayed.remove(i);
                if !self.finish(c, file) {
                    return false;
                }
            } else {
                i += 1;
            }
        }
        true
    }

    fn drain(&mut self, file: &dyn DirectIo, mut timeout_ms: i32) -> bool {
        let mut got = [IoCompletion::default(); 64];
        if !self.delayed.is_empty() {
            if !self.release_delayed(file) {
                return false;
            }
            timeout_ms = 0;
        }
        let n = file.wait(&mut got, timeout_ms);
        self.process(&got[..n], file)
    }
}

struct Shared {
    file: Arc<dyn DirectIo>,
    mu: Mutex<Inner>,
    cv_work: Condvar,
    cv_done: Condvar,
}

fn worker_loop(shared: Arc<Shared>) {
    let mut inner = shared.mu.lock().unwrap();
    loop {
        while !(inner.stop || !inner.queue.is_empty() || inner.busy()) {
            let now = now_us();
            let due = inner.keepalive_due(now);
            if due < 0.0 {
                inner = shared.cv_work.wait(inner).unwrap();
            } else if now >= due {
                inner.queue_keepalive();
            } else {
                let wait_us = ((due - now) as u64).max(1000);
                let (guard, _) = shared
                    .cv_work
                    .wait_timeout(inner, Duration::from_micros(wait_us))
                    .unwrap();
                inner = guard;
            }
        }
        if inner.stop && !inner.busy() {
            break;
        }
        if inner.error.is_none() && !inner.pump(&*shared.file) && inner.error.is_none() {
            inner.error = Some("PleReader: submit failed".into());
        }
        if !inner.delayed.is_empty() && !inner.release_delayed(&*shared.file) && inner.error.is_none() {
            inner.error = Some("PleReader: read failed".into());
        }
        if inner.error.is_some() {
            shared.cv_done.notify_all();
            if !inner.busy() {
                let _inner = shared.cv_work.wait_while(inner, |st| !st.stop).unwrap();
                break;
            }
        }
        if !inner.busy() {
            shared.cv_done.notify_all();
            continue;
        }
        let timeout = if inner.delayed.is_empty() { -1 } else { 0 };
        drop(inner);
        let mut got = [IoCompletion::default(); 64];
        let n = shared.file.wait(&mut got, timeout);
        inner = shared.mu.lock().unwrap();
        if !inner.process(&got[..n], &*shared.file) && inner.error.is_none() {
            inner.error = Some("PleReader: read failed".into());
        }
        shared.cv_done.notify_all();
    }
}

pub struct PleReader {
    shared: Option<Arc<Shared>>,
    worker: Option<JoinHandle<()>>,
    row_bytes_cached: u32,
}

impl PleReader {
    pub fn open(
        path: impl AsRef<Path>,
        table_offset: u64,
        n_rows: u64,
        max_inflight: u32,
        cache_rows: u64,
        io_thread: bool,
        row_bytes: u32,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = strata_cuda::platform::DirectFile::open(path)
            .map_err(|e| PleError::Reader(e.to_string()))?;
        let io: Arc<dyn DirectIo> = Arc::new(StrataDirectFile { file });
        Self::open_with_io(
            io,
            &path.display().to_string(),
            table_offset,
            n_rows,
            max_inflight,
            cache_rows,
            io_thread,
            row_bytes,
            true,
        )
    }

    pub fn open_with_io(
        file: Arc<dyn DirectIo>,
        label: &str,
        table_offset: u64,
        n_rows: u64,
        max_inflight: u32,
        cache_rows: u64,
        io_thread: bool,
        row_bytes: u32,
        use_direct_alloc: bool,
    ) -> Result<Self> {
        if max_inflight == 0 || max_inflight > 1024 {
            return Err(PleError::Reader(
                "PleReader: max_inflight must be 1..1024".into(),
            ));
        }
        if row_bytes == 0 || row_bytes > PAGE {
            return Err(PleError::Reader(
                "PleReader: row_bytes must be 1..4096".into(),
            ));
        }
        let table_bytes = n_rows
            .checked_mul(row_bytes as u64)
            .and_then(|b| table_offset.checked_add(b))
            .ok_or_else(|| {
                PleError::Reader(format!(
                    "PleReader: table size overflow for {label}"
                ))
            })?;
        if table_bytes > file.size() {
            file.close();
            return Err(PleError::Reader(format!(
                "PleReader: the table extends past the end of {label}"
            )));
        }

        let slab_bytes = max_inflight as usize * 2 * PAGE as usize;
        let slab = if use_direct_alloc {
            AlignedSlab::alloc_direct(slab_bytes).ok_or_else(|| {
                file.close();
                PleError::Reader("PleReader: cannot allocate read buffers".into())
            })?
        } else {
            AlignedSlab::alloc_fallback(slab_bytes)
        };

        let mut inner = Inner::new();
        inner.table_offset = table_offset;
        inner.n_rows = n_rows;
        inner.row_bytes = row_bytes;
        inner.max_inflight = max_inflight;
        inner.slab = Some(slab);
        inner.inflight = (0..max_inflight).map(|_| Job::default()).collect();
        inner.free_slots = (0..max_inflight).rev().collect();
        inner.cache.init(cache_rows, row_bytes);
        inner.rng = 0x9E37_79B9_7F4A_7C15u64 ^ (now_us() as u64);
        if inner.rng == 0 {
            inner.rng = 1;
        }
        inner.threaded = io_thread;

        let shared = Arc::new(Shared {
            file,
            mu: Mutex::new(inner),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });

        let worker = if io_thread {
            let s = Arc::clone(&shared);
            Some(
                thread::Builder::new()
                    .name("ple-io".into())
                    .spawn(move || worker_loop(s))
                    .map_err(|e| {
                        shared.file.close();
                        PleError::Reader(format!("PleReader: cannot create I/O worker: {e}"))
                    })?,
            )
        } else {
            None
        };

        Ok(Self {
            shared: Some(shared),
            worker,
            row_bytes_cached: row_bytes,
        })
    }

    pub fn close(&mut self) {
        if let Some(worker) = self.worker.take() {
            if let Some(shared) = &self.shared {
                {
                    let mut inner = shared.mu.lock().unwrap();
                    inner.stop = true;
                    inner.queue.clear();
                }
                shared.cv_work.notify_all();
                shared.file.wake();
            }
            let _ = worker.join();
        }
        if let Some(shared) = self.shared.take() {
            let mut inner = shared.mu.lock().unwrap();
            if shared.file.is_open() {
                let mut completions = [IoCompletion::default(); 64];
                while inner.free_slots.len() < inner.max_inflight as usize {
                    let n = shared.file.wait(&mut completions, -1);
                    if n == 0 {
                        break;
                    }
                    for c in &completions[..n] {
                        if c.tag != WAKE_TAG {
                            inner.free_slots.push(c.tag as u32);
                        }
                    }
                }
            }
            shared.file.close();
            inner.slab = None;
            inner.queue.clear();
            inner.tickets.clear();
            inner.delayed.clear();
            inner.inflight.clear();
            inner.free_slots.clear();
            inner.cache.init(0, ROW_BYTES);
            inner.threaded = false;
            inner.stop = false;
            inner.keep_us = 0.0;
            inner.last_issue_us = 0.0;
            inner.last_read_us = 0.0;
        }
    }

    pub fn is_open(&self) -> bool {
        self.shared
            .as_ref()
            .map_or(false, |s| s.file.is_open())
    }

    pub fn row_bytes(&self) -> u32 {
        self.row_bytes_cached
    }

    /// Start fetching `rows.len()` rows; row `i`'s raw bytes land at `out_raw + i * row_bytes`.
    ///
    /// # Safety
    /// `out_raw` must point to a valid writable buffer of at least `rows.len() * row_bytes()` bytes
    /// and remain valid and unaliased for the read range until `collect` returns (or `close` is called).
    pub unsafe fn issue(&mut self, rows: &[u32], out_raw: *mut u8) -> Ticket {
        let shared = self.shared.as_ref().expect("PleReader not open");
        let mut inner = shared.mu.lock().unwrap();
        let id = inner.next_ticket;
        inner.next_ticket = inner.next_ticket.wrapping_add(1);
        if inner.next_ticket == 0 {
            inner.next_ticket = 1;
        }
        let now = now_us();
        let rearm = inner.keep_us > 0.0
            && (inner.last_issue_us <= 0.0 || now - inner.last_issue_us > inner.keep_window_us);
        inner.last_issue_us = now;

        let rb = inner.row_bytes as usize;
        let mut by_page: HashMap<u64, usize> = HashMap::new();
        let mut jobs: Vec<Job> = Vec::new();
        for (i, &r) in rows.iter().enumerate() {
            let dst = out_raw.add(i * rb);
            inner.stats.requests += 1;
            if (r as u64) >= inner.n_rows {
                std::ptr::write_bytes(dst, 0, rb);
                continue;
            }
            if let Some(hit) = inner.cache.find(r) {
                std::ptr::copy_nonoverlapping(hit.as_ptr(), dst, rb);
                inner.stats.cache_hits += 1;
                continue;
            }
            let at = inner.table_offset + (r as u64) * (rb as u64);
            let first = (at / PAGE as u64) * PAGE as u64;
            let end_page = ((at + rb as u64 - 1) / PAGE as u64) * PAGE as u64;
            let length = (end_page - first + PAGE as u64) as u32;
            if let Some(&idx) = by_page.get(&first) {
                let j = &mut jobs[idx];
                j.length = j.length.max(length);
                j.uses.push(Use {
                    row: r,
                    in_page: (at - first) as u32,
                    dst,
                });
                inner.stats.dedup_rows += 1;
                continue;
            }
            by_page.insert(first, jobs.len());
            jobs.push(Job {
                offset: first,
                length,
                ticket: id,
                uses: vec![Use {
                    row: r,
                    in_page: (at - first) as u32,
                    dst,
                }],
                issued_us: 0.0,
                keepalive: false,
            });
        }
        jobs.sort_by_key(|j| j.offset);
        let pending = jobs.len() as u32;
        inner.tickets.insert(id, TicketState { pending });
        let has_jobs = pending > 0;
        for j in jobs {
            inner.queue.push_back(j);
        }
        let threaded = inner.threaded;
        if threaded {
            drop(inner);
            if has_jobs {
                shared.cv_work.notify_one();
                shared.file.wake();
            } else if rearm {
                shared.cv_work.notify_one();
            }
        } else if !inner.pump(&*shared.file) && inner.error.is_none() {
            inner.error = Some("PleReader: submit failed".into());
        }
        Ticket { id }
    }

    pub fn collect(&mut self, t: Ticket) -> Result<()> {
        let shared = self
            .shared
            .as_ref()
            .ok_or_else(|| PleError::Reader("PleReader: not open".into()))?;
        let start = now_us();
        let mut inner = shared.mu.lock().unwrap();
        if inner.threaded {
            if !inner.tickets.contains_key(&t.id) {
                return Err(PleError::Reader("PleReader: unknown ticket".into()));
            }
            inner = shared
                .cv_done
                .wait_while(inner, |st| {
                    st.tickets.get(&t.id).map_or(false, |ts| ts.pending > 0)
                })
                .unwrap();
            if !inner.tickets.contains_key(&t.id) {
                return Err(PleError::Reader("PleReader: unknown ticket".into()));
            }
            if let Some(ref e) = inner.error {
                return Err(PleError::Reader(e.clone()));
            }
            inner.stats.wait_us += now_us() - start;
            inner.tickets.remove(&t.id);
            return Ok(());
        }

        if !inner.tickets.contains_key(&t.id) {
            return Err(PleError::Reader("PleReader: unknown ticket".into()));
        }
        while inner.tickets.get(&t.id).map_or(false, |ts| ts.pending > 0) {
            let drained = inner.drain(&*shared.file, -1);
            if !drained && inner.error.is_none() {
                inner.error = Some("PleReader: read failed".into());
            }
            if !inner.tickets.contains_key(&t.id) {
                return Err(PleError::Reader("PleReader: unknown ticket".into()));
            }
            if !shared.file.is_open() && inner.tickets.get(&t.id).map_or(false, |ts| ts.pending > 0)
            {
                break;
            }
        }
        if let Some(ref e) = inner.error {
            return Err(PleError::Reader(e.clone()));
        }
        inner.stats.wait_us += now_us() - start;
        inner.tickets.remove(&t.id);
        Ok(())
    }

    /// Safe convenience helper: fetch `rows` synchronously into `out`.
    pub fn read_into(&mut self, rows: &[u32], out: &mut [u8]) -> Result<()> {
        let need = rows
            .len()
            .checked_mul(self.row_bytes_cached as usize)
            .ok_or_else(|| PleError::Reader("PleReader: buffer size overflow".into()))?;
        if out.len() < need {
            return Err(PleError::Reader(format!(
                "PleReader: output slice too small ({} < {need})",
                out.len()
            )));
        }
        // SAFETY: `out` stays alive and exclusively borrowed until `collect` finishes.
        let t = unsafe { self.issue(rows, out.as_mut_ptr()) };
        self.collect(t)
    }

    /// Safe owned-buffer async issue/collect pair. Note: caller MUST pass the returned `OwnedTicket`
    /// to `collect_owned` before dropping if `io_thread` is enabled.
    pub fn issue_owned(&mut self, rows: &[u32]) -> OwnedTicket {
        let mut buf = vec![0u8; rows.len() * self.row_bytes_cached as usize];
        let ptr = buf.as_mut_ptr();
        let ticket = unsafe { self.issue(rows, ptr) };
        OwnedTicket { ticket, buf }
    }

    pub fn collect_owned(&mut self, ot: OwnedTicket) -> Result<Vec<u8>> {
        self.collect(ot.ticket)?;
        Ok(ot.buf)
    }

    pub fn set_keepalive(&mut self, period_ms: f64, window_s: f64) {
        if let Some(shared) = &self.shared {
            {
                let mut inner = shared.mu.lock().unwrap();
                inner.keep_us = if inner.threaded && period_ms > 0.0 {
                    period_ms * 1000.0
                } else {
                    0.0
                };
                inner.keep_window_us = if window_s > 0.0 {
                    window_s * 1e6
                } else {
                    0.0
                };
            }
            shared.cv_work.notify_all();
        }
    }

    pub fn set_injected_delay_us(&mut self, delay_us: f64) {
        if let Some(shared) = &self.shared {
            let mut inner = shared.mu.lock().unwrap();
            inner.delay_us = if delay_us < 0.0 { 0.0 } else { delay_us };
        }
    }

    pub fn snapshot(&self) -> ReaderStats {
        self.shared
            .as_ref()
            .map(|s| s.mu.lock().unwrap().stats.clone())
            .unwrap_or_default()
    }

    pub fn reset_stats(&mut self) {
        if let Some(shared) = &self.shared {
            let mut inner = shared.mu.lock().unwrap();
            inner.stats = ReaderStats::default();
            inner.ring_pos = 0;
        }
    }

    pub fn cache_capacity(&self) -> u64 {
        self.shared
            .as_ref()
            .map_or(0, |s| s.mu.lock().unwrap().cache.capacity())
    }

    pub fn cache_size(&self) -> u64 {
        self.shared
            .as_ref()
            .map_or(0, |s| s.mu.lock().unwrap().cache.used)
    }
}

impl Drop for PleReader {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::sync::atomic::{AtomicBool, Ordering};

    const HEADER: u64 = 192;

    fn expected_row(row: u32, rb: u32, out: &mut [u8]) {
        for b in 0..rb {
            out[b as usize] =
                ((row.wrapping_mul(2_654_435_761).wrapping_add(b.wrapping_mul(97))) >> 7) as u8;
        }
        out[..4].copy_from_slice(&row.to_le_bytes());
    }

    fn make_table(path: &Path, rows: u32, rb: u32) {
        let f = File::create(path).unwrap();
        let mut w = BufWriter::new(f);
        w.write_all(&[0xABu8; HEADER as usize]).unwrap();
        let mut r = vec![0u8; rb as usize];
        for i in 0..rows {
            expected_row(i, rb, &mut r);
            w.write_all(&r).unwrap();
        }
        w.flush().unwrap();
    }

    fn check_rows(rd: &mut PleReader, rows: &[u32], n_rows: u32, rb: u32, what: &str) {
        let mut out = vec![0xCCu8; rows.len() * rb as usize];
        rd.read_into(rows, &mut out)
            .unwrap_or_else(|e| panic!("{what}: collect failed: {e}"));
        let mut want = vec![0u8; rb as usize];
        for (i, &r) in rows.iter().enumerate() {
            if r >= n_rows {
                want.fill(0);
            } else {
                expected_row(r, rb, &mut want);
            }
            assert_eq!(
                &out[i * rb as usize..(i + 1) * rb as usize],
                want.as_slice(),
                "{what}: row {r} (index {i}) differs"
            );
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
    }

    #[test]
    fn row_cache_hit_and_eviction() {
        let mut cache = RowCache::new();
        cache.init(16, 4); // 2 sets x 8 ways
        assert_eq!(cache.capacity(), 16);
        assert_eq!(cache.used, 0);

        for r in 0..64u32 {
            let val = r.to_le_bytes();
            cache.insert(r, &val);
        }
        assert_eq!(cache.used, 16);

        // Verify hits return exact bytes.
        let mut hits = 0;
        for r in 0..64u32 {
            if let Some(got) = cache.find(r) {
                assert_eq!(got, &r.to_le_bytes());
                hits += 1;
            }
        }
        assert!(hits > 0 && hits <= 16);
    }

    #[test]
    fn stats_percentile_computes_order_statistics() {
        let mut s = ReaderStats::default();
        assert_eq!(s.percentile(0.5), 0.0);
        s.read_us = vec![50.0, 10.0, 40.0, 20.0, 30.0];
        assert_eq!(s.percentile(0.0), 10.0);
        assert_eq!(s.percentile(0.5), 30.0);
        assert_eq!(s.percentile(1.0), 50.0);
    }

    fn run_selftest(rb: u32) {
        let dir = std::env::temp_dir().join(format!("strata_ple_selftest_{rb}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("table_{rb}.bin"));
        let n_rows: u32 = 200_000;
        make_table(&path, n_rows, rb);

        let mut rng = Lcg(7);
        for &thr in &[false, true] {
            for &cache in &[0u64, 4096u64] {
                for &inflight in &[1u32, 8u32, 64u32] {
                    let mut rd = PleReader::open(&path, HEADER, n_rows as u64, inflight, cache, thr, rb)
                        .expect("open");

                    // 200 decode-shaped tickets of 16 random rows
                    for _ in 0..200 {
                        let rows: Vec<u32> = (0..16).map(|_| rng.next_u32() % n_rows).collect();
                        check_rows(&mut rd, &rows, n_rows, rb, "decode");
                    }

                    // Page-straddling rows
                    let mut straddle = Vec::new();
                    for r in 0..n_rows {
                        let a = HEADER + r as u64 * rb as u64;
                        if a / PAGE as u64 != (a + rb as u64 - 1) / PAGE as u64 {
                            straddle.push(r);
                            if straddle.len() >= 64 {
                                break;
                            }
                        }
                    }
                    check_rows(&mut rd, &straddle, n_rows, rb, "straddle");

                    // Dedup, page neighbors, boundaries, out-of-range zeroing
                    check_rows(
                        &mut rd,
                        &[5, 5, 6, 7, 5, 0, n_rows - 1, n_rows, u32::MAX, 44, 45],
                        n_rows,
                        rb,
                        "dedup/edges",
                    );

                    // Bulk prefill-shaped ticket (20,000 rows)
                    let bulk: Vec<u32> = (0..20_000).map(|_| rng.next_u32() % n_rows).collect();
                    check_rows(&mut rd, &bulk, n_rows, rb, "bulk");

                    // Two tickets in flight at once, collected in reverse order
                    let a: Vec<u32> = (0..16).map(|_| rng.next_u32() % n_rows).collect();
                    let b: Vec<u32> = (0..16).map(|_| rng.next_u32() % n_rows).collect();
                    let mut oa = vec![0u8; 16 * rb as usize];
                    let mut ob = vec![0u8; 16 * rb as usize];
                    let ta = unsafe { rd.issue(&a, oa.as_mut_ptr()) };
                    let tb = unsafe { rd.issue(&b, ob.as_mut_ptr()) };
                    rd.collect(tb).expect("collect tb");
                    rd.collect(ta).expect("collect ta");
                    let mut want = vec![0u8; rb as usize];
                    for i in 0..16 {
                        expected_row(a[i], rb, &mut want);
                        assert_eq!(&oa[i * rb as usize..(i + 1) * rb as usize], want.as_slice());
                        expected_row(b[i], rb, &mut want);
                        assert_eq!(&ob[i * rb as usize..(i + 1) * rb as usize], want.as_slice());
                    }

                    if cache > 0 {
                        assert!(rd.snapshot().cache_hits > 0, "the row cache never hit");
                    }
                    assert!(rd.cache_size() <= rd.cache_capacity());
                }
            }
        }

        // Fault injection: 3 ms delay
        for &thr in &[false, true] {
            let mut rd = PleReader::open(&path, HEADER, n_rows as u64, 16, 0, thr, rb).unwrap();
            rd.set_injected_delay_us(3000.0);
            let rows: Vec<u32> = (0..16).map(|_| rng.next_u32() % n_rows).collect();
            let t0 = now_us();
            check_rows(&mut rd, &rows, n_rows, rb, "delayed");
            assert!(now_us() - t0 >= 3000.0, "injected delay not observed");
            assert!(rd.snapshot().late_injected > 0);
        }

        // Keep-alive lifecycle (threaded)
        {
            let mut rd = PleReader::open(&path, HEADER, n_rows as u64, 16, 4096, true, rb).unwrap();
            rd.set_keepalive(20.0, 0.5);
            let rows: Vec<u32> = (0..16).map(|_| rng.next_u32() % n_rows).collect();
            check_rows(&mut rd, &rows, n_rows, rb, "keep-alive, first ticket");
            let reads0 = rd.snapshot().reads;
            thread::sleep(Duration::from_millis(300));
            let k1 = rd.snapshot().keepalive_reads;
            assert!(k1 >= 6 && k1 <= 25, "keep-alive k1={k1}");
            assert_eq!(rd.snapshot().reads, reads0);

            thread::sleep(Duration::from_millis(600));
            let k2 = rd.snapshot().keepalive_reads;
            thread::sleep(Duration::from_millis(300));
            let k3 = rd.snapshot().keepalive_reads;
            assert_eq!(k3, k2, "keep-alive continued after window");
            assert!(k2 <= k1 + 25);

            // Row cache serves all 16: no row read, but re-arms keep-alive
            check_rows(&mut rd, &rows, n_rows, rb, "keep-alive, cached ticket");
            assert_eq!(rd.snapshot().reads, reads0);
            thread::sleep(Duration::from_millis(200));
            assert!(rd.snapshot().keepalive_reads >= k3 + 4, "keep-alive did not re-arm");

            rd.set_keepalive(0.0, 0.5);
            let k4 = rd.snapshot().keepalive_reads;
            thread::sleep(Duration::from_millis(200));
            assert!(rd.snapshot().keepalive_reads <= k4 + 1);
            rd.reset_stats();
            let snap = rd.snapshot();
            assert_eq!(snap.keepalive_reads, 0);
            assert_eq!(snap.keepalive_us_max, 0.0);
        }

        // Caller-thread mode: no worker, so no keep-alive
        {
            let mut rd = PleReader::open(&path, HEADER, n_rows as u64, 16, 0, false, rb).unwrap();
            rd.set_keepalive(20.0, 1.0);
            let rows: Vec<u32> = (0..16).map(|_| rng.next_u32() % n_rows).collect();
            check_rows(&mut rd, &rows, n_rows, rb, "keep-alive, caller thread");
            thread::sleep(Duration::from_millis(150));
            assert_eq!(rd.snapshot().keepalive_reads, 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn selftest_90_and_110_bytes() {
        run_selftest(ROW_BYTES);
        run_selftest(110);
    }

    struct MockIo {
        file_size: u64,
        open: AtomicBool,
        fail_submit: AtomicBool,
        fail_completion: AtomicBool,
        short_bytes: Mutex<Option<u32>>,
        pending: Mutex<VecDeque<IoCompletion>>,
        cv: Condvar,
    }

    impl MockIo {
        fn new(file_size: u64) -> Self {
            Self {
                file_size,
                open: AtomicBool::new(true),
                fail_submit: AtomicBool::new(false),
                fail_completion: AtomicBool::new(false),
                short_bytes: Mutex::new(None),
                pending: Mutex::new(VecDeque::new()),
                cv: Condvar::new(),
            }
        }
    }

    impl DirectIo for MockIo {
        fn is_open(&self) -> bool {
            self.open.load(Ordering::SeqCst)
        }
        fn size(&self) -> u64 {
            self.file_size
        }
        fn submit(
            &self,
            _offset: u64,
            buffer: *mut u8,
            length: u32,
            tag: u64,
        ) -> std::result::Result<(), String> {
            if self.fail_submit.load(Ordering::SeqCst) {
                return Err("mock submit failed".into());
            }
            unsafe { std::ptr::write_bytes(buffer, 0x42, length as usize) };
            let ok = !self.fail_completion.load(Ordering::SeqCst);
            let bytes = self.short_bytes.lock().unwrap().unwrap_or(length);
            let mut q = self.pending.lock().unwrap();
            q.push_back(IoCompletion { tag, bytes, ok });
            self.cv.notify_all();
            Ok(())
        }
        fn wait(&self, out: &mut [IoCompletion], timeout_ms: i32) -> usize {
            let mut q = self.pending.lock().unwrap();
            if q.is_empty() && timeout_ms != 0 {
                if timeout_ms < 0 {
                    q = self.cv.wait_while(q, |v| v.is_empty()).unwrap();
                } else {
                    let (g, _) = self
                        .cv
                        .wait_timeout_while(q, Duration::from_millis(timeout_ms as u64), |v| {
                            v.is_empty()
                        })
                        .unwrap();
                    q = g;
                }
            }
            let mut n = 0;
            while n < out.len() {
                if let Some(c) = q.pop_front() {
                    out[n] = c;
                    n += 1;
                } else {
                    break;
                }
            }
            n
        }
        fn wake(&self) {
            let mut q = self.pending.lock().unwrap();
            q.push_back(IoCompletion {
                tag: WAKE_TAG,
                bytes: 0,
                ok: true,
            });
            self.cv.notify_all();
        }
        fn close(&self) {
            self.open.store(false, Ordering::SeqCst);
            self.wake();
        }
    }

    #[test]
    fn error_propagation_and_validation() {
        let io = Arc::new(MockIo::new(65536));
        // Invalid parameters
        assert!(PleReader::open_with_io(io.clone(), "m", 0, 10, 0, 0, false, 90, false).is_err());
        assert!(PleReader::open_with_io(io.clone(), "m", 0, 10, 1025, 0, false, 90, false).is_err());
        assert!(PleReader::open_with_io(io.clone(), "m", 0, 10, 4, 0, false, 0, false).is_err());
        assert!(PleReader::open_with_io(io.clone(), "m", 0, 10, 4, 0, false, 4097, false).is_err());

        // Table past EOF
        let io_eof = Arc::new(MockIo::new(100));
        assert!(PleReader::open_with_io(io_eof, "m", 0, 10, 4, 0, false, 90, false).is_err());

        // Submit failure propagates to collect
        let io_sub = Arc::new(MockIo::new(65536));
        io_sub.fail_submit.store(true, Ordering::SeqCst);
        let mut rd = PleReader::open_with_io(io_sub, "m", 0, 100, 4, 0, true, 90, false).unwrap();
        let mut out = vec![0u8; 90];
        let t = unsafe { rd.issue(&[1], out.as_mut_ptr()) };
        assert!(rd.collect(t).is_err());
        assert!(rd.collect(Ticket { id: 9999 }).is_err());

        // Completion failure propagates to collect
        let io_cmp = Arc::new(MockIo::new(65536));
        io_cmp.fail_completion.store(true, Ordering::SeqCst);
        let mut rd = PleReader::open_with_io(io_cmp, "m", 0, 100, 4, 0, false, 90, false).unwrap();
        assert!(rd.read_into(&[1], &mut out).is_err());

        // Short read propagates to collect
        let io_short = Arc::new(MockIo::new(65536));
        *io_short.short_bytes.lock().unwrap() = Some(10);
        let mut rd = PleReader::open_with_io(io_short, "m", 192, 100, 4, 0, true, 90, false).unwrap();
        let err = rd.read_into(&[0], &mut out).unwrap_err();
        assert!(err.to_string().contains("short read"));
    }
}
