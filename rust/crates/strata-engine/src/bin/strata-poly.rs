//! Rust `strata-poly` child binary — exact CLI & `--serve` protocol parity with `src/poly/main.cpp`.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use strata_cuda::{no_power_throttling, ram_available};
use strata_engine::core::{EngineOptions, PolyEngineImpl, Stats};
use strata_host::engine::HostImage;
use strata_host::{
    most_likely, CacheOptions, Conversations, DraftPolicy, Guesses, Mt19937_64, PolyEngine,
    Sampler, Sampling, SuffixDrafter,
};

const STRATA_VERSION: &str = "dev";
const K_BLOCK_WINDOW: usize = 4;
const K_COPY_MATCH: usize = 8;
const K_PIECE: i64 = 4;
const K_PROFILE_SAVE_MS: f64 = 10_000.0;

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn system_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    nanos ^ 0x9E37_79B9_7F4A_7C15
}

fn is_fatal_cuda_msg(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("illegal memory access")
        || lower.contains("illegal address")
        || lower.contains("misaligned address")
        || lower.contains("illegal instruction")
        || lower.contains("unspecified launch failure")
        || lower.contains("system not ready")
        || lower.contains("cuda_error_illegal_address")
        || lower.contains("cuda_error_launch_failure")
        || lower.contains("cuda_error_system_not_ready")
        || lower.contains("(code 700)")
        || lower.contains("(code 719)")
        || lower.contains("(code 802)")
        || lower.contains("engine poisoned")
}

fn is_fatal_cuda_error(err: &anyhow::Error) -> bool {
    for cause in err.chain() {
        if let Some(ce) = cause.downcast_ref::<strata_cuda::CudaError>() {
            if ce.is_sticky() {
                return true;
            }
        }
        if is_fatal_cuda_msg(&cause.to_string()) {
            return true;
        }
    }
    false
}

fn sampling_penalizes(s: &Sampling) -> bool {
    s.penalty_last_n != 0
        && (s.penalty_repeat != 1.0 || s.penalty_freq != 0.0 || s.penalty_present != 0.0)
}

fn parse_ids(s: &str) -> Option<Vec<i32>> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return None;
        }
        let v: i64 = std::str::from_utf8(&bytes[start..i]).ok()?.parse().ok()?;
        if v < 0 || v > i32::MAX as i64 {
            return None;
        }
        out.push(v as i32);
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        if i < bytes.len() {
            if bytes[i] == b',' {
                i += 1;
                while i < bytes.len() && bytes[i] == b' ' {
                    i += 1;
                }
                if i == bytes.len() {
                    break;
                }
            } else {
                return None;
            }
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn fnv1a(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

#[derive(Default)]
struct Pictures {
    rows: Vec<f32>,
    at: Vec<(i64, i32, i32, usize)>, // (at, n, nx, rows_offset)
}

impl Pictures {
    fn as_host_images(&self, n_embd: usize) -> Vec<HostImage<'_>> {
        self.at
            .iter()
            .map(|&(at, n, nx, off)| HostImage {
                at,
                n,
                nx,
                rows: &self.rows[off..off + (n as usize) * n_embd],
            })
            .collect()
    }
}

fn take_pictures(
    path: &str,
    pad: i32,
    n_embd: usize,
    ids: &mut [i32],
) -> std::result::Result<Pictures, String> {
    struct Record {
        n: i32,
        nx: i32,
        off: usize,
    }
    let mut file = File::open(path).map_err(|_| format!("cannot open {path}"))?;
    let mut records = Vec::new();
    let mut out = Pictures::default();
    let mut hdr_bytes = [0u8; 20];
    loop {
        match file.read(&mut hdr_bytes) {
            Ok(0) => break,
            Ok(n) if n < 20 => {
                return Err(format!(
                    "bad embeddings file (expected strata-vision records of width {n_embd})"
                ));
            }
            Ok(_) => {}
            Err(_) => {
                return Err(format!(
                    "bad embeddings file (expected strata-vision records of width {n_embd})"
                ));
            }
        }
        let hdr = [
            i32::from_le_bytes(hdr_bytes[0..4].try_into().unwrap()),
            i32::from_le_bytes(hdr_bytes[4..8].try_into().unwrap()),
            i32::from_le_bytes(hdr_bytes[8..12].try_into().unwrap()),
            i32::from_le_bytes(hdr_bytes[12..16].try_into().unwrap()),
            i32::from_le_bytes(hdr_bytes[16..20].try_into().unwrap()),
        ];
        if hdr[0] != 0x31455653
            || hdr[1] < 1
            || hdr[1] > (1 << 20)
            || hdr[2] < 1
            || hdr[3] < 1
            || (hdr[2] as i64) * (hdr[3] as i64) != (hdr[1] as i64)
            || (hdr[4] as usize) != n_embd
        {
            return Err(format!(
                "bad embeddings file (expected strata-vision records of width {n_embd})"
            ));
        }
        let off = out.rows.len();
        let count = (hdr[1] as usize) * n_embd;
        let mut raw = vec![0u8; count * 4];
        file.read_exact(&mut raw)
            .map_err(|_| "short embeddings file".to_string())?;
        out.rows.reserve(count);
        for chunk in raw.chunks_exact(4) {
            out.rows
                .push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        records.push(Record {
            n: hdr[1],
            nx: hdr[2],
            off,
        });
    }

    let mut i = 0usize;
    for (k, r) in records.iter().enumerate() {
        while i < ids.len() && ids[i] != pad {
            i += 1;
        }
        for j in 0..(r.n as usize) {
            if i + j >= ids.len() || ids[i + j] != pad {
                return Err(format!(
                    "picture {} has {} rows and the prompt fewer places for it",
                    k + 1,
                    r.n
                ));
            }
        }
        let mut grid_bytes = [0u8; 8];
        grid_bytes[0..4].copy_from_slice(&r.n.to_le_bytes());
        grid_bytes[4..8].copy_from_slice(&r.nx.to_le_bytes());
        let mut h = fnv1a(&grid_bytes, 1469598103934665603);
        let row_slice = &out.rows[r.off..r.off + (r.n as usize) * n_embd];
        for &f in row_slice {
            h = fnv1a(&f.to_le_bytes(), h);
        }
        for j in 0..(r.n as usize) {
            let mixed = h.wrapping_add((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 33;
            ids[i + j] = -1 - (mixed as i32);
        }
        out.at.push((i as i64, r.n, r.nx, r.off));
        i += r.n as usize;
    }

    if ids[i..].contains(&pad) {
        return Err("the prompt has more pictures than the embeddings file".to_string());
    }
    if ids.last().copied().is_some_and(|t| t < 0) {
        return Err("a prompt cannot end in a picture".to_string());
    }
    Ok(out)
}

struct Lines {
    stop: Arc<AtomicBool>,
    queue: Arc<(Mutex<VecDeque<String>>, Condvar)>,
}

impl Lines {
    fn spawn() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let queue = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let stop_bg = Arc::clone(&stop);
        let queue_bg = Arc::clone(&queue);
        std::thread::spawn(move || {
            let stdin = io::stdin();
            let mut lock = stdin.lock();
            let mut line = String::new();
            loop {
                line.clear();
                match lock.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        while line.ends_with('\n') || line.ends_with('\r') {
                            line.pop();
                        }
                        if line == "STOP" {
                            stop_bg.store(true, AtomicOrdering::Relaxed);
                        } else {
                            let (m, cv) = &*queue_bg;
                            let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
                            q.push_back(std::mem::take(&mut line));
                            cv.notify_one();
                        }
                    }
                }
            }
            let (m, cv) = &*queue_bg;
            let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
            q.push_back("QUIT".to_string());
            cv.notify_one();
        });
        Self { stop, queue }
    }

    fn pop(&self) -> String {
        let (m, cv) = &*self.queue;
        let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(s) = q.pop_front() {
                return s;
            }
            q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn try_pop(&self) -> Option<String> {
        let (m, _) = &*self.queue;
        let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
        q.pop_front()
    }

    fn take(&self, head: &str) -> Vec<String> {
        let (m, _) = &*self.queue;
        let mut q = m.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let mut kept = VecDeque::with_capacity(q.len());
        while let Some(s) = q.pop_front() {
            if s.starts_with(head) {
                out.push(s);
            } else {
                kept.push_back(s);
            }
        }
        *q = kept;
        out
    }
}

struct CacheFlags {
    checkpoints: usize,
    every: i64,
    park_mib: i64,
    park_slots: usize,
    park_min: i64,
    min_free_mib: i64,
}

impl Default for CacheFlags {
    fn default() -> Self {
        Self {
            checkpoints: 6,
            every: 2048,
            park_mib: 0,
            park_slots: 4,
            park_min: 1024,
            min_free_mib: 2560,
        }
    }
}

impl CacheFlags {
    fn to_cache_options(&self) -> CacheOptions {
        let floor = (self.min_free_mib.max(0) as u64) << 20;
        CacheOptions {
            checkpoints: self.checkpoints,
            every: self.every,
            park_mib: self.park_mib,
            park_slots: self.park_slots,
            park_min: self.park_min,
            admit: Some(Box::new(move |bytes| {
                let avail = ram_available();
                avail > 0 && avail.saturating_sub(bytes as u64) >= floor
            })),
        }
    }
}

struct GenResult {
    produced: i64,
    resume: i64,
    read: i64,
    gave_way: i64,
    guessed: i64,
    guessed_right: i64,
    prompt_ms: f64,
    decode_ms: f64,
    finish: &'static str,
}

struct Session {
    eos: Vec<i32>,
    flags: CacheFlags,
    kept: Conversations<PolyEngineImpl>,
    sampler: Sampler,
    rng: Mt19937_64,
    follow: Option<Vec<i32>>,
    picked_from: Vec<f32>,
    need_logits: bool,
    asked: i64,
    reused: i64,
    most: usize,
    look: bool,
    repeats: SuffixDrafter,
    policy: DraftPolicy,
    guesses: Guesses,
    piece_calls: i64,
}

#[derive(Clone, Copy, Default)]
struct Phase43Snap {
    records: u64,
    record_ms: f64,
    sites: [u64; 8],
    vmm_bumps: [u64; 6],
    vmm_gen: u64,
    p2_calls: u64,
    p2_zero_miss: u64,
    p2_call_hist: [u64; 10],
    p2_tok_rows: u64,
    p2_tok_hist: [u64; 10],
}

impl Phase43Snap {
    fn from_core(c: &strata_engine::core::EngineCore) -> Self {
        Self {
            records: c.graph_records_total,
            record_ms: c.graph_record_ms_total,
            sites: c.graph_records_by_site,
            vmm_bumps: c.vmm_gen_bumps_by_site,
            vmm_gen: c.vmm_gen,
            p2_calls: c.p2_partial_calls,
            p2_zero_miss: c.p2_partial_zero_miss,
            p2_call_hist: c.p2_partial_call_miss_hist,
            p2_tok_rows: c.p2_partial_tok_rows,
            p2_tok_hist: c.p2_partial_tok_miss_hist,
        }
    }
}

fn fmt_miss_hist(a: [u64; 10], b: [u64; 10]) -> String {
    let d: [u64; 10] = std::array::from_fn(|i| b[i].saturating_sub(a[i]));
    format!(
        "[0:{},1:{},2:{},3:{},4:{},5:{},6:{},7:{},8:{},9+:{}]",
        d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9]
    )
}

fn phase43_trace_enabled() -> bool {
    strata_engine::core::phase43_trace_enabled()
}

fn fmt_sites(a: [u64; 8], b: [u64; 8]) -> String {
    let d: [u64; 8] = std::array::from_fn(|i| b[i].saturating_sub(a[i]));
    format!(
        "[draft={},heads={},shared={},tail={},card_moe={},passes={},eval_tail={},rows_heads={}]",
        d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]
    )
}

fn fmt_bumps(a: [u64; 6], b: [u64; 6]) -> String {
    let d: [u64; 6] = std::array::from_fn(|i| b[i].saturating_sub(a[i]));
    format!(
        "[trim_kv={},narrow_stage={},use_scratch={},lend_prompt={},shrink_cache={},resize_cache={}]",
        d[0], d[1], d[2], d[3], d[4], d[5]
    )
}

impl Session {
    fn new(engine: PolyEngineImpl, eos: Vec<i32>, flags: CacheFlags, lookup: i32) -> Self {
        let most = if lookup > 0 || engine.drafts() {
            engine.max_window().min(DraftPolicy::MAX_T).max(1)
        } else {
            1
        };
        let look = lookup > 0 && most > 1;
        let repeats = SuffixDrafter::new((lookup as usize).max(3), 64, engine.max_context() + 4096);
        let policy = DraftPolicy::with_default_margin(most);
        let cache_opts = flags.to_cache_options();
        let kept = Conversations::new(engine, cache_opts);
        Self {
            eos,
            flags,
            kept,
            sampler: Sampler::new(),
            rng: Mt19937_64::new(system_seed()),
            follow: None,
            picked_from: Vec::new(),
            need_logits: false,
            asked: 0,
            reused: 0,
            most,
            look,
            repeats,
            policy,
            guesses: Guesses::default(),
            piece_calls: K_PIECE,
        }
    }

    fn is_eos(&self, t: i32) -> bool {
        self.eos.contains(&t)
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_with(
        sampler: &mut Sampler,
        rng: &mut Mt19937_64,
        follow: Option<&[i32]>,
        need_logits: bool,
        picked_from: &mut Vec<f32>,
        logits: &[f32],
        s: &Sampling,
        history: &[i32],
        produced: i64,
    ) -> i32 {
        if need_logits {
            picked_from.clear();
            picked_from.extend_from_slice(logits);
        }
        if let Some(fl) = follow {
            if (produced as usize) < fl.len() {
                return fl[produced as usize];
            }
        }
        sampler.pick(logits, s, history, rng)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        ids: &[i32],
        pictures: &Pictures,
        pad: i32,
        turn_at: i64,
        max_new: i64,
        s: &Sampling,
        stop: &AtomicBool,
        mut on_token: impl FnMut(i32, &[f32]),
        mut on_progress: impl FnMut(i64, i64, f64, bool),
        mut between: Option<&mut dyn FnMut(i64, &mut PolyEngineImpl) -> anyhow::Result<(bool, i64)>>,
    ) -> anyhow::Result<GenResult> {
        let mut r = GenResult {
            produced: 0,
            resume: 0,
            read: 0,
            gave_way: -1,
            guessed: 0,
            guessed_right: 0,
            prompt_ms: 0.0,
            decode_ms: 0.0,
            finish: "length",
        };
        let trace = self.kept.engine().core().phase43_trace;
        let pin_draft = self.kept.engine().core().freeze_experts;
        let snap_req0 = if trace {
            Phase43Snap::from_core(self.kept.engine().core())
        } else {
            Phase43Snap::default()
        };
        let mut mtp_rounds: u64 = 0;
        let mut mtp_hist_nd = [0u64; 5]; // 0, 1, 2, 3, 4+
        let mut mtp_stop_takes: u64 = 0;
        let mut mtp_stop_wants: u64 = 0;
        let mut mtp_stop_cap: u64 = 0;
        let mut mtp_step_ms: [Vec<f64>; 4] = Default::default();
        let mut mtp_stream_ms: [Vec<f64>; 4] = Default::default();
        let mut mtp_embed_ms: [Vec<f64>; 4] = Default::default();
        let mut mtp_h2d_ms: [Vec<f64>; 4] = Default::default();
        let mut mtp_kern_ms: [Vec<f64>; 4] = Default::default();
        let mut mtp_cached_cnt: u64 = 0;

        let n = ids.len() as i64;
        let t0 = Instant::now();
        let mut shown = t0;
        {
            let imgs = pictures.as_host_images(self.kept.engine().n_embd());
            self.kept.engine_mut().images(&imgs)?;
        }
        r.resume = self.kept.resume(ids)?;
        let freed = self.kept.engine_mut().trim_kv(n)?;
        if freed > 0 {
            let had = self.kept.engine().cached_experts();
            let _ = self.kept.engine_mut().mind_vram()?;
            eprintln!(
                "strata-poly: the attention caches gave back {:.2} GiB that this request and the one before do not reach; the expert cache {} -> {} experts",
                (freed as f64) / ((1u64 << 30) as f64),
                had,
                self.kept.engine().cached_experts()
            );
        }
        self.kept.turn_at(turn_at);
        self.asked += n;
        self.reused += r.resume;
        on_progress(r.resume, n, 0.0, true);
        if s.seed != 0 {
            self.rng.seed(s.seed);
        }

        let text = pictures.at.is_empty();
        let mut i = r.resume;
        while i < n {
            if stop.load(AtomicOrdering::Relaxed) {
                r.finish = "cancel";
                break;
            }
            let last = i == n - 1;
            let most = if between.is_some() {
                self.piece_calls * (self.kept.engine().max_rows() as i64)
            } else {
                i64::MAX
            };
            let room = (n - 1 - i)
                .min(if text {
                    self.kept.engine().max_read() as i64
                } else {
                    self.kept.engine().max_rows() as i64
                })
                .min(most);
            let m = if last {
                1
            } else if text {
                room
            } else {
                let w = self.kept.until_checkpoint(i, room);
                self.kept.engine().whole(i, w)
            };
            self.kept.before(i, last)?;
            let slice = &ids[i as usize..(i + m) as usize];
            if text && !last {
                let mut turn = |done: i32, of: i32| -> bool {
                    if stop.load(AtomicOrdering::Relaxed) {
                        return false;
                    }
                    if ms_since(shown) >= 500.0 {
                        let at = i + (m * (done as i64)) / (of.max(1) as i64);
                        on_progress(at, n, ms_since(t0), false);
                        shown = Instant::now();
                    }
                    true
                };
                let continued = {
                    let (eng, raw_marks) = self.kept.split_inside(i, m);
                    let mut marks: Vec<(i32, &mut [u8])> = raw_marks
                        .into_iter()
                        .filter_map(|(pos, buf)| buf.map(|b| (pos as i32, b)))
                        .collect();
                    eng.read(slice, &mut marks, Some(&mut turn))?
                };
                if !continued {
                    let _ = self.kept.rewind()?;
                    r.finish = "cancel";
                    break;
                }
            } else {
                self.kept.engine_mut().eval(slice, last)?;
            }
            self.kept.read(slice);
            i += m;
            r.read += m;
            if ms_since(shown) >= 500.0 || last {
                on_progress(i, n, ms_since(t0), false);
                shown = Instant::now();
            }
            if let Some(ref mut cb) = between {
                if i < n - 1 {
                    let (cont, next_piece_calls) = cb(i, self.kept.engine_mut())?;
                    self.piece_calls = next_piece_calls;
                    if !cont {
                        r.gave_way = i;
                        r.finish = "cancel";
                        break;
                    }
                }
            }
        }
        self.kept.prompt_was(n);
        r.prompt_ms = ms_since(t0);
        let snap_prompt_end = if trace {
            Phase43Snap::from_core(self.kept.engine().core())
        } else {
            Phase43Snap::default()
        };
        if r.finish == "cancel" {
            return Ok(r);
        }

        let t_dec = Instant::now();
        let mut history: Vec<i32> = self
            .kept
            .seq()
            .iter()
            .map(|&tok| if tok < 0 { pad } else { tok })
            .collect();
        if self.look {
            self.repeats.reset();
            self.repeats.append(&history);
        }

        let allow_card_picks = self.kept.engine().core().card_picks_enabled();
        let card_picks = allow_card_picks
            && s.temperature <= 0.0
            && !sampling_penalizes(s)
            && self.follow.is_none()
            && !self.need_logits;

        if max_new > 0 {
            let mut w = [0i32; DraftPolicy::MAX_T];
            let mut d = [0i32; DraftPolicy::MAX_T];
            let mut t = if !self.need_logits
                && self
                    .follow
                    .as_deref()
                    .is_some_and(|fl| (r.produced as usize) < fl.len())
            {
                self.follow.as_deref().unwrap()[r.produced as usize]
            } else {
                let first_logits = self.kept.engine().logits();
                Self::pick_with(
                    &mut self.sampler,
                    &mut self.rng,
                    self.follow.as_deref(),
                    self.need_logits,
                    &mut self.picked_from,
                    first_logits,
                    s,
                    &history,
                    r.produced,
                )
            };

            loop {
                on_token(t, &self.picked_from);
                r.produced += 1;
                history.push(t);
                if self.look {
                    self.repeats.append_one(t);
                }
                if self.is_eos(t) {
                    r.finish = "stop";
                    break;
                } else if stop.load(AtomicOrdering::Relaxed) {
                    r.finish = "cancel";
                    break;
                } else if r.produced >= max_new {
                    break;
                }

                let round_t = Instant::now();
                let room =
                    (self.kept.engine().pos() + self.most as i64) <= self.kept.engine().max_context() as i64;
                let offered = if self.look && room {
                    self.repeats.propose(self.most - 1, &mut w[1..])
                } else {
                    0
                };
                let match_len = self.repeats.last_match();
                let widest = if match_len >= K_COPY_MATCH {
                    self.most
                } else {
                    self.most.min(K_BLOCK_WINDOW)
                };
                let k = offered.min(widest - 1);
                let blocks = self.kept.engine().drafts()
                    && room
                    && !(k == widest - 1 && self.policy.lookup_rate(match_len) >= 0.9);
                let ask = self.guesses.begin(blocks, &self.policy);

                let mut pick_use = self.policy.choose(1, k, match_len);
                if ask {
                    let mut n_d = 0usize;
                    let par = self.kept.engine().draft_parallel();
                    let d_cap = self
                        .most
                        .min(K_BLOCK_WINDOW.max(self.kept.engine().draft_window()))
                        .saturating_sub(1);
                    let mut from = t;
                    let mut stopped_by_takes = false;
                    while n_d < d_cap && self.guesses.wants(n_d, par) {
                        let asked_at = Instant::now();
                        let (tok_d, p) = self.kept.engine_mut().draft(from, n_d)?;
                        let step_ms = ms_since(asked_at);
                        if trace {
                            let b = n_d.min(3);
                            mtp_step_ms[b].push(step_ms);
                            if let Some(sample) = self.kept.engine().last_draft_timing() {
                                if sample.cached {
                                    mtp_cached_cnt += 1;
                                } else {
                                    mtp_stream_ms[b].push(sample.stream_elapsed_ms as f64);
                                    mtp_embed_ms[b].push(sample.host_embed_ms as f64);
                                    mtp_h2d_ms[b].push(sample.h2d_ms as f64);
                                    mtp_kern_ms[b].push(sample.kernel_ms as f64);
                                }
                            }
                        }
                        d[n_d] = tok_d;
                        let wants_more = self.guesses.takes(
                            n_d,
                            p as f64,
                            if pin_draft { 0.5 } else { step_ms },
                            par,
                        );
                        if !wants_more {
                            stopped_by_takes = true;
                            break;
                        }
                        from = tok_d;
                        n_d += 1;
                    }
                    if trace {
                        mtp_rounds += 1;
                        mtp_hist_nd[n_d.min(4)] += 1;
                        if stopped_by_takes {
                            mtp_stop_takes += 1;
                        } else if n_d >= d_cap {
                            mtp_stop_cap += 1;
                        } else {
                            mtp_stop_wants += 1;
                        }
                    }
                    pick_use = self.policy.choose(1 + n_d, k, match_len);
                }

                if pick_use.t == 1 {
                    if card_picks {
                        self.kept.engine_mut().eval_picks()?;
                    }
                    self.kept.engine_mut().eval(&[t], true)?;
                    self.kept.read(&[t]);
                    t = if card_picks {
                        self.kept.engine().picked(0).unwrap_or(0)
                    } else if !self.need_logits
                        && self
                            .follow
                            .as_deref()
                            .is_some_and(|fl| (r.produced as usize) < fl.len())
                    {
                        self.follow.as_deref().unwrap()[r.produced as usize]
                    } else {
                        let logits = self.kept.engine().logits();
                        Self::pick_with(
                            &mut self.sampler,
                            &mut self.rng,
                            self.follow.as_deref(),
                            self.need_logits,
                            &mut self.picked_from,
                            logits,
                            s,
                            &history,
                            r.produced,
                        )
                    };
                    let rec = self.kept.engine_mut().took_record();
                    let seen_ms = self.guesses.end(
                        1,
                        1,
                        if pin_draft { 10.0 } else { ms_since(round_t) },
                        if pin_draft { false } else { rec },
                    );
                    self.policy.observe(false, 1, 0, 0, seen_ms);
                    continue;
                }

                w[0] = t;
                if !pick_use.lookup {
                    w[1..pick_use.t].copy_from_slice(&d[..pick_use.t - 1]);
                }
                if card_picks {
                    self.kept.engine_mut().eval_picks()?;
                }
                self.kept.engine_mut().window(&w[..pick_use.t])?;

                let mut right = 0usize;
                let mut more = true;
                t = if card_picks {
                    self.kept.engine().picked(0).unwrap_or(0)
                } else if !self.need_logits
                    && self
                        .follow
                        .as_deref()
                        .is_some_and(|fl| (r.produced as usize) < fl.len())
                {
                    self.follow.as_deref().unwrap()[r.produced as usize]
                } else {
                    let logits = self.kept.engine().logits_of(0);
                    Self::pick_with(
                        &mut self.sampler,
                        &mut self.rng,
                        self.follow.as_deref(),
                        self.need_logits,
                        &mut self.picked_from,
                        logits,
                        s,
                        &history,
                        r.produced,
                    )
                };
                while right < pick_use.t - 1 && t == w[right + 1] {
                    on_token(t, &self.picked_from);
                    r.produced += 1;
                    history.push(t);
                    if self.look {
                        self.repeats.append_one(t);
                    }
                    if self.is_eos(t) {
                        r.finish = "stop";
                        more = false;
                        break;
                    } else if stop.load(AtomicOrdering::Relaxed) {
                        r.finish = "cancel";
                        more = false;
                        break;
                    } else if r.produced >= max_new {
                        more = false;
                        break;
                    }
                    right += 1;
                    t = if card_picks {
                        self.kept.engine().picked(right).unwrap_or(0)
                    } else if !self.need_logits
                        && self
                            .follow
                            .as_deref()
                            .is_some_and(|fl| (r.produced as usize) < fl.len())
                    {
                        self.follow.as_deref().unwrap()[r.produced as usize]
                    } else {
                        let logits = self.kept.engine().logits_of(right);
                        Self::pick_with(
                            &mut self.sampler,
                            &mut self.rng,
                            self.follow.as_deref(),
                            self.need_logits,
                            &mut self.picked_from,
                            logits,
                            s,
                            &history,
                            r.produced,
                        )
                    };
                }
                self.kept.engine_mut().keep(right + 1)?;
                self.kept.read(&w[..right + 1]);
                r.guessed += (pick_use.t - 1) as i64;
                r.guessed_right += right as i64 + if more { 0 } else { 1 };
                let rec = self.kept.engine_mut().took_record();
                let seen_ms = self.guesses.end(
                    pick_use.t,
                    right + 1,
                    if pin_draft {
                        10.0 + 2.0 * ((pick_use.t - 1) as f64)
                    } else {
                        ms_since(round_t)
                    },
                    if pin_draft { false } else { rec },
                );
                self.policy
                    .observe(pick_use.lookup, pick_use.t, right, match_len, seen_ms);
                if !more {
                    break;
                }
            }
        }
        r.decode_ms = ms_since(t_dec);
        if trace {
            let snap_dec_end = Phase43Snap::from_core(self.kept.engine().core());
            let p_rec = snap_prompt_end.records.saturating_sub(snap_req0.records);
            let p_ms = snap_prompt_end.record_ms - snap_req0.record_ms;
            let d_rec = snap_dec_end.records.saturating_sub(snap_prompt_end.records);
            let d_ms = snap_dec_end.record_ms - snap_prompt_end.record_ms;
            let p_gen = snap_prompt_end.vmm_gen.saturating_sub(snap_req0.vmm_gen);
            let d_gen = snap_dec_end.vmm_gen.saturating_sub(snap_prompt_end.vmm_gen);
            eprintln!(
                "strata-poly: phase43_trace graphs prompt_records={} prompt_record_ms={:.2} decode_records={} decode_record_ms={:.2} prompt_vmm_gen_delta={} decode_vmm_gen_delta={} prompt_ms={:.2} decode_ms={:.2}",
                p_rec, p_ms, d_rec, d_ms, p_gen, d_gen, r.prompt_ms, r.decode_ms
            );
            eprintln!(
                "strata-poly: phase43_trace graph_sites prompt={} decode={}",
                fmt_sites(snap_req0.sites, snap_prompt_end.sites),
                fmt_sites(snap_prompt_end.sites, snap_dec_end.sites),
            );
            eprintln!(
                "strata-poly: phase43_trace vmm_bumps prompt={} decode={}",
                fmt_bumps(snap_req0.vmm_bumps, snap_prompt_end.vmm_bumps),
                fmt_bumps(snap_prompt_end.vmm_bumps, snap_dec_end.vmm_bumps),
            );
            let mut step_parts = Vec::new();
            for (idx, v) in mtp_step_ms.iter_mut().enumerate() {
                if v.is_empty() {
                    step_parts.push(format!("i{}=0/0.00/0.00", idx));
                } else {
                    v.sort_by(|a, b| a.total_cmp(b));
                    let mean = v.iter().sum::<f64>() / (v.len() as f64);
                    let med = v[v.len() / 2];
                    step_parts.push(format!(
                        "i{}={}/{:.3}/{:.3}(min={:.3},max={:.3})",
                        idx,
                        v.len(),
                        mean,
                        med,
                        v[0],
                        v[v.len() - 1]
                    ));
                }
            }
            let fmt_timing_buckets = |arr: &mut [Vec<f64>; 4]| -> String {
                let mut parts = Vec::with_capacity(4);
                for (idx, v) in arr.iter_mut().enumerate() {
                    if v.is_empty() {
                        parts.push(format!("i{}=0/0.00/0.00", idx));
                    } else {
                        v.sort_by(|a, b| a.total_cmp(b));
                        let mean = v.iter().sum::<f64>() / (v.len() as f64);
                        let med = v[v.len() / 2];
                        parts.push(format!(
                            "i{}={}/{:.3}/{:.3}(min={:.3},max={:.3})",
                            idx,
                            v.len(),
                            mean,
                            med,
                            v[0],
                            v[v.len() - 1]
                        ));
                    }
                }
                parts.join(",")
            };
            let stream_str = fmt_timing_buckets(&mut mtp_stream_ms);
            let embed_str = fmt_timing_buckets(&mut mtp_embed_ms);
            let h2d_str = fmt_timing_buckets(&mut mtp_h2d_ms);
            let kern_str = fmt_timing_buckets(&mut mtp_kern_ms);
            eprintln!(
                "strata-poly: phase43_trace mtp_draft rounds={} hist_nd=[0:{},1:{},2:{},3:{},4+:{}] stop=[takes={},wants={},cap={}] step_ms=[{}] draft_stream_elapsed_ms=[{}] draft_embed_ms=[{}] draft_h2d_ms=[{}] draft_kernel_ms=[{}] draft_cached={}",
                mtp_rounds,
                mtp_hist_nd[0],
                mtp_hist_nd[1],
                mtp_hist_nd[2],
                mtp_hist_nd[3],
                mtp_hist_nd[4],
                mtp_stop_takes,
                mtp_stop_wants,
                mtp_stop_cap,
                step_parts.join(","),
                stream_str,
                embed_str,
                h2d_str,
                kern_str,
                mtp_cached_cnt
            );
            let p2_calls = snap_dec_end.p2_calls.saturating_sub(snap_prompt_end.p2_calls);
            let p2_zero = snap_dec_end.p2_zero_miss.saturating_sub(snap_prompt_end.p2_zero_miss);
            let p2_zero_pct = if p2_calls > 0 { 100.0 * (p2_zero as f64) / (p2_calls as f64) } else { 0.0 };
            let p2_toks = snap_dec_end.p2_tok_rows.saturating_sub(snap_prompt_end.p2_tok_rows);
            let p2_tok_zero = snap_dec_end.p2_tok_hist[0].saturating_sub(snap_prompt_end.p2_tok_hist[0]);
            let p2_tok_zero_pct = if p2_toks > 0 { 100.0 * (p2_tok_zero as f64) / (p2_toks as f64) } else { 0.0 };
            eprintln!(
                "strata-poly: phase43_trace p2_partial calls={} zero_miss={} zero_miss_pct={:.2} call_hist={} tok_rows={} tok_zero_miss={} tok_zero_miss_pct={:.2} tok_hist={}",
                p2_calls,
                p2_zero,
                p2_zero_pct,
                fmt_miss_hist(snap_prompt_end.p2_call_hist, snap_dec_end.p2_call_hist),
                p2_toks,
                p2_tok_zero,
                p2_tok_zero_pct,
                fmt_miss_hist(snap_prompt_end.p2_tok_hist, snap_dec_end.p2_tok_hist),
            );
        }
        Ok(r)
    }
}

fn parse_bgen(line: &str) -> Option<(bool, usize, i64, &str)> {
    let img = if line.starts_with("BGENI ") {
        true
    } else if line.starts_with("BGEN ") {
        false
    } else {
        return None;
    };
    let rest = line[if img { 6 } else { 5 }..].trim_start_matches(' ');
    let sp1 = rest.find(' ')?;
    let b: usize = rest[..sp1].parse().ok()?;
    let rest2 = rest[sp1..].trim_start_matches(' ');
    let sp2 = rest2.find(' ')?;
    let mn: i64 = rest2[..sp2].parse().ok()?;
    if mn < 1 {
        return None;
    }
    let tail = &rest2[sp2..];
    if tail.trim_start_matches(' ').is_empty() {
        return None;
    }
    Some((img, b, mn, tail))
}

fn parse_gen(line: &str) -> Option<(i64, Sampling, i32, i64, String, Vec<i32>)> {
    let geni = line.starts_with("GENI ");
    let prefix_len = if geni {
        5
    } else if line.starts_with("GEN ") {
        4
    } else {
        return None;
    };
    let mut rest = line[prefix_len..].trim_start_matches(' ');
    let sp = rest.find(' ')?;
    let max_new: i64 = rest[..sp].parse().ok()?;
    if max_new < 1 {
        return None;
    }
    rest = &rest[sp..];

    let mut s = Sampling::default();
    let mut pad = -1i32;
    let mut turn_at = -1i64;
    loop {
        rest = rest.trim_start_matches(' ');
        if rest.is_empty() {
            return None;
        }
        let end = rest.find(' ').unwrap_or(rest.len());
        let tok = &rest[..end];
        let Some(eq) = tok.find('=') else {
            break;
        };
        let key = &tok[..eq];
        let v = &tok[eq + 1..];
        match key {
            "temperature" => s.temperature = v.parse().unwrap_or(s.temperature),
            "top_p" => s.top_p = v.parse().unwrap_or(s.top_p),
            "top_k" => s.top_k = v.parse().unwrap_or(s.top_k),
            "min_p" => s.min_p = v.parse().unwrap_or(s.min_p),
            "penalty_last_n" => s.penalty_last_n = v.parse().unwrap_or(s.penalty_last_n),
            "penalty_repeat" => s.penalty_repeat = v.parse().unwrap_or(s.penalty_repeat),
            "penalty_freq" => s.penalty_freq = v.parse().unwrap_or(s.penalty_freq),
            "penalty_present" => s.penalty_present = v.parse().unwrap_or(s.penalty_present),
            "seed" => s.seed = v.parse().unwrap_or(s.seed),
            "image_pad" => pad = v.parse().unwrap_or(pad),
            "turn_at" => turn_at = v.parse().unwrap_or(turn_at),
            _ => {}
        }
        rest = &rest[end..];
    }

    let mut pictures = String::new();
    if geni {
        let sp2 = rest.find(' ')?;
        if sp2 == 0 || pad < 0 {
            return None;
        }
        pictures = rest[..sp2].to_string();
        rest = &rest[sp2..];
    }
    let ids = parse_ids(rest)?;
    Some((max_new, s, pad, turn_at, pictures, ids))
}

struct Slot {
    active: bool,
    stop: bool,
    next: i32,
    produced: i64,
    max_new: i64,
    s: Sampling,
    rng: Mt19937_64,
    held: Vec<i32>,
    t0: Instant,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            active: false,
            stop: false,
            next: 0,
            produced: 0,
            max_new: 0,
            s: Sampling::default(),
            rng: Mt19937_64::new(system_seed()),
            held: Vec::new(),
            t0: Instant::now(),
        }
    }
}

fn serve(ss: &mut Session) -> i32 {
    let n_slots = ss.kept.engine().sequences().saturating_sub(1);
    let mut slots: Vec<Slot> = (0..n_slots).map(|_| Slot::default()).collect();
    {
        let eng = ss.kept.engine();
        println!(
            "INFO context={} expert_slots={} expert_cache_mib={} pool_workers={} conversation_cache_mib={} conversation_cache_slots={} conversation_cache_min_free_mib={} vram_free_mib={} vram_elastic=1 batch_slots={} engine={}",
            eng.max_context(),
            eng.cached_experts(),
            (eng.cached_gib() * 1024.0) as i64,
            eng.threads(),
            ss.flags.park_mib,
            ss.flags.park_slots,
            ss.flags.min_free_mib,
            eng.vram_free_mib(),
            slots.len(),
            STRATA_VERSION
        );
        println!("READY {} stop", eng.max_context());
        let _ = io::stdout().flush();
    }

    let lines = Lines::spawn();
    let eos_ids = ss.eos.clone();
    let mut pictures: Pictures;
    let mut saved = Instant::now() - std::time::Duration::from_millis(K_PROFILE_SAVE_MS as u64);
    let mut slot_sampler = Sampler::new();

    let step_slots = |eng: &mut PolyEngineImpl, eos: &[i32], slots: &mut [Slot], sampler: &mut Sampler| -> bool {
        let mut seqs = Vec::new();
        let mut feed = Vec::new();
        let mut which = Vec::new();
        for (b, sl) in slots.iter().enumerate() {
            if sl.active {
                seqs.push((b + 1) as i32);
                feed.push(sl.next);
                which.push(b);
            }
        }
        if seqs.is_empty() {
            return true;
        }
        if let Err(e) = eng.step(&seqs, &feed) {
            eprintln!("strata-poly: batch: {e}");
            println!("ERR {e}");
            let _ = io::stdout().flush();
            return false;
        }
        let max_ctx = eng.max_context() as i64;
        for (i, &b) in which.iter().enumerate() {
            let logits = eng.logits_of(i);
            let t = {
                let sl = &mut slots[b];
                sl.held.push(feed[i]);
                sampler.pick(logits, &sl.s, &sl.held, &mut sl.rng)
            };
            let is_eos = eos.contains(&t);
            let sl = &mut slots[b];
            sl.produced += 1;
            println!("BT {b} {t}");
            let fin = if is_eos {
                Some("stop")
            } else if sl.stop {
                Some("cancel")
            } else if sl.produced >= sl.max_new || (sl.held.len() as i64) + 2 > max_ctx {
                Some("length")
            } else {
                None
            };
            if let Some(f) = fin {
                println!("BDONE {b} {} {f} {:.1}", sl.produced, ms_since(sl.t0));
                sl.active = false;
            }
            sl.next = t;
        }
        let _ = io::stdout().flush();
        true
    };

    loop {
        let writing = slots.iter().any(|s| s.active);
        let mut line = if !writing {
            lines.pop()
        } else if let Some(l) = lines.try_pop() {
            l
        } else {
            if !step_slots(ss.kept.engine_mut(), &eos_ids, &mut slots, &mut slot_sampler) {
                return 1;
            }
            continue;
        };

        if line == "QUIT" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("BSTOP ") {
            if let Ok(b) = rest.trim().parse::<usize>() {
                if b < slots.len() {
                    slots[b].stop = true;
                }
            }
            continue;
        }
        if line.starts_with("BYIELD") {
            continue;
        }
        lines.stop.store(false, AtomicOrdering::Relaxed);

        let mut admit: Option<(usize, i64)> = None;
        if line.starts_with("BGEN ") || line.starts_with("BGENI ") {
            match parse_bgen(&line) {
                Some((img, b, mn, tail)) if b < slots.len() && !slots[b].active => {
                    admit = Some((b, mn));
                    line = format!("{}{tail}", if img { "GENI 1" } else { "GEN 1" });
                }
                _ => {
                    println!(
                        "ERR BGEN: no such free slot (--batch {}) or a bad max_new",
                        slots.len()
                    );
                    let _ = io::stdout().flush();
                    continue;
                }
            }
        }

        if line == "VRAM" || line.starts_with("VRAM ") {
            if slots.iter().any(|s| s.active) {
                println!("ERR VRAM: not while batch slots are writing");
                let _ = io::stdout().flush();
                continue;
            }
            let arg = line[4..].trim();
            let reserve = if arg.is_empty() {
                -1
            } else {
                match arg.parse::<i64>() {
                    Ok(v) if (0..=(1 << 24)).contains(&v) => v as i32,
                    _ => {
                        println!("ERR expected: VRAM [reserve_mib]");
                        let _ = io::stdout().flush();
                        continue;
                    }
                }
            };
            let t0 = Instant::now();
            let before = ss.kept.engine().cached_experts();
            match ss.kept.engine_mut().resize_cache(reserve) {
                Ok(()) => {
                    let eng = ss.kept.engine();
                    let free_mib = eng.vram_free_mib();
                    eprintln!(
                        "strata-poly: VRAM {} MiB kept free: the expert cache {} -> {} of {} experts ({:.2} of {:.2} GiB), {} MiB free now, in {:.0} ms",
                        eng.reserve_mib(),
                        before,
                        eng.cached_experts(),
                        eng.full_experts(),
                        eng.cached_gib(),
                        eng.full_gib(),
                        free_mib,
                        ms_since(t0)
                    );
                    println!(
                        "VRAM reserve_mib={} expert_slots={} expert_slots_full={} expert_cache_mib={} expert_cache_full_mib={} vram_free_mib={} prompt_chunk={}",
                        eng.reserve_mib(),
                        eng.cached_experts(),
                        eng.full_experts(),
                        (eng.cached_gib() * 1024.0) as i64,
                        (eng.full_gib() * 1024.0) as i64,
                        free_mib,
                        eng.max_rows()
                    );
                }
                Err(e) => {
                    println!("ERR VRAM: {e}");
                    let _ = io::stdout().flush();
                    if is_fatal_cuda_msg(&e.to_string()) {
                        eprintln!("strata-poly: fatal CUDA error ({e}); exiting for supervisor restart");
                        return 1;
                    }
                }
            }
            let _ = io::stdout().flush();
            continue;
        }

        if !line.starts_with("GEN ") && !line.starts_with("GENI ") {
            println!("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> image_pad=<id> <file> <id,id,...>");
            let _ = io::stdout().flush();
            continue;
        }
        let Some((max_new, s, pad, turn_at, file, mut ids)) = parse_gen(&line) else {
            println!("ERR bad request");
            let _ = io::stdout().flush();
            continue;
        };
        let n = ids.len() as i64;
        if n + max_new > ss.kept.engine().max_context() as i64 {
            println!(
                "ERR prompt ({n} tokens) + max_new ({max_new}) exceeds the context ({})",
                ss.kept.engine().max_context()
            );
            let _ = io::stdout().flush();
            continue;
        }
        let n_vocab = ss.kept.engine().n_vocab() as i32;
        if ids.iter().any(|&t| t >= n_vocab) {
            println!("ERR a token id is outside the vocabulary");
            let _ = io::stdout().flush();
            continue;
        }

        if file.is_empty() {
            pictures = Pictures::default();
        } else if !ss.kept.engine().sees() {
            println!("ERR this model does not read pictures");
            let _ = io::stdout().flush();
            continue;
        } else {
            match take_pictures(&file, pad, ss.kept.engine().n_embd(), &mut ids) {
                Ok(p) => pictures = p,
                Err(wrong) => {
                    println!("ERR {wrong}");
                    let _ = io::stdout().flush();
                    continue;
                }
            }
        }

        let before: Stats = ss.kept.engine().stats();
        let mut resume = 0i64;
        let mut first = -1i32;

        // Bind seq 0 and optionally adopt a slot's longer prefix before generating.
        let prep_res: anyhow::Result<()> = (|| {
            ss.kept.engine_mut().bind(0)?;
            let common = |a: &[i32], b: &[i32]| -> usize {
                a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
            };
            let mut best = slots.len();
            let mut most = common(ss.kept.seq(), &ids);
            for (b, sl) in slots.iter().enumerate() {
                let h = &sl.held;
                if !h.is_empty() && h.len() < ids.len() && common(h, &ids) == h.len() && h.len() > most {
                    best = b;
                    most = h.len();
                }
            }
            if best < slots.len() {
                ss.kept.engine_mut().bind(0)?;
                ss.kept.leave()?;
                ss.kept.engine_mut().copy_seq((best + 1) as i32, 0)?;
                ss.kept.adopt(slots[best].held.clone());
            }
            let had = ss.kept.engine().cached_experts();
            if ss.kept.engine_mut().mind_vram()? {
                eprintln!(
                    "strata-poly: the expert cache {} -> {} experts ({:.2} GiB) for the VRAM free now, {} MiB left",
                    had,
                    ss.kept.engine().cached_experts(),
                    ss.kept.engine().cached_gib(),
                    ss.kept.engine().vram_free_mib()
                );
            }
            Ok(())
        })();

        if let Err(e) = prep_res {
            println!("ERR {e}");
            let _ = io::stdout().flush();
            if is_fatal_cuda_error(&e) {
                eprintln!("strata-poly: fatal CUDA error ({e}); exiting for supervisor restart");
                return 1;
            }
            ss.kept.drop();
            let _ = ss.kept.engine_mut().reset();
            continue;
        }

        ss.piece_calls = if slots.iter().any(|sl| sl.active) {
            1
        } else {
            K_PIECE
        };
        let text = pictures.at.is_empty();
        let mut gives_to: Option<usize> = None;
        let mut failed = false;
        let mut piece_t0 = Instant::now();

        let gen_res = if slots.is_empty() {
            ss.generate(
                &ids,
                &pictures,
                pad,
                turn_at,
                max_new,
                &s,
                &lines.stop,
                |t, _| {
                    first = t;
                    println!("T {t}");
                    let _ = io::stdout().flush();
                },
                |at, total, ms, is_first| {
                    if is_first {
                        resume = at;
                        println!("RESUME {at}");
                    } else {
                        let rate = if ms > 0.0 {
                            1000.0 * ((at - resume) as f64) / ms
                        } else {
                            0.0
                        };
                        println!("PP {at} {total} {ms:.0} {rate:.1}");
                    }
                    let _ = io::stdout().flush();
                },
                None,
            )
        } else {
            let mut between_cb = |at: i64, eng: &mut PolyEngineImpl| -> anyhow::Result<(bool, i64)> {
                for l in lines.take("BSTOP ") {
                    if let Ok(b) = l[6..].trim().parse::<usize>() {
                        if b < slots.len() {
                            slots[b].stop = true;
                        }
                    }
                }
                let mut to: Option<usize> = None;
                for l in lines.take("BYIELD") {
                    to = if l.len() > 7 {
                        l[7..].trim().parse::<usize>().ok()
                    } else {
                        None
                    };
                }
                if let Some(t) = to {
                    if t < slots.len()
                        && !slots[t].active
                        && admit.map_or(true, |(ab, _)| t == ab)
                        && text
                        && (n - at) > (eng.max_rows() as i64)
                    {
                        gives_to = Some(t);
                        return Ok((false, K_PIECE));
                    }
                }
                let piece_ms = ms_since(piece_t0);
                let t0 = Instant::now();
                while slots.iter().any(|sl| sl.active) && ms_since(t0) < 0.5 * piece_ms {
                    if !step_slots(eng, &eos_ids, &mut slots, &mut slot_sampler) {
                        failed = true;
                        anyhow::bail!("a batch step failed");
                    }
                }
                let next_piece_calls = if slots.iter().any(|sl| sl.active) {
                    1
                } else {
                    K_PIECE
                };
                piece_t0 = Instant::now();
                Ok((true, next_piece_calls))
            };
            ss.generate(
                &ids,
                &pictures,
                pad,
                turn_at,
                max_new,
                &s,
                &lines.stop,
                |t, _| {
                    first = t;
                    println!("T {t}");
                    let _ = io::stdout().flush();
                },
                |at, total, ms, is_first| {
                    if is_first {
                        resume = at;
                        println!("RESUME {at}");
                    } else {
                        let rate = if ms > 0.0 {
                            1000.0 * ((at - resume) as f64) / ms
                        } else {
                            0.0
                        };
                        println!("PP {at} {total} {ms:.0} {rate:.1}");
                    }
                    let _ = io::stdout().flush();
                },
                Some(&mut between_cb),
            )
        };

        let r = match gen_res {
            Ok(res) => res,
            Err(e) => {
                if is_fatal_cuda_error(&e) {
                    println!("ERR {e}");
                    let _ = io::stdout().flush();
                    eprintln!("strata-poly: fatal CUDA error ({e}); exiting for supervisor restart");
                    return 1;
                }
                if failed {
                    return 1;
                }
                ss.kept.drop();
                let _ = ss.kept.engine_mut().reset();
                println!("ERR {e}");
                let _ = io::stdout().flush();
                continue;
            }
        };

        if r.gave_way >= 0 {
            if let Some(gt) = gives_to {
                if let Err(e) = ss.kept.engine_mut().copy_seq(0, (gt + 1) as i32) {
                    eprintln!("strata-poly: batch: {e}");
                    println!("ERR {e}");
                    let _ = io::stdout().flush();
                    return 1;
                }
                slots[gt] = Slot::default();
                slots[gt].held = ss.kept.seq().to_vec();
                println!("YIELDED {gt} {}", r.gave_way);
            }
        }

        let now = ss.kept.engine().stats();
        let hits = now.gpu_experts - before.gpu_experts;
        let misses =
            (now.cpu_experts - before.cpu_experts) + (now.staged_experts - before.staged_experts);
        println!(
            "DONE {} {} {:.1} {:.1} {} {} {} {} {} {} 0 0 0.0 {} 0",
            r.produced,
            n,
            r.prompt_ms,
            r.decode_ms,
            r.finish,
            r.guessed_right,
            r.guessed,
            r.resume,
            hits,
            hits + misses,
            r.read
        );
        let _ = io::stdout().flush();

        if let Some((b, admit_max)) = admit {
            let max_ctx = ss.kept.engine().max_context() as i64;
            let goes_on =
                r.finish == "length" && first >= 0 && admit_max > 1 && n + 2 <= max_ctx;
            slots[b] = Slot::default();
            if let Err(e) = ss.kept.engine_mut().copy_seq(0, (b + 1) as i32) {
                eprintln!("strata-poly: batch: {e}");
                println!("ERR {e}");
                let _ = io::stdout().flush();
                return 1;
            }
            slots[b].held = ss.kept.seq().to_vec();
            if goes_on {
                slots[b].active = true;
                slots[b].next = first;
                slots[b].produced = 1;
                slots[b].max_new = admit_max;
                slots[b].s = s;
                if s.seed != 0 {
                    slots[b].rng.seed(s.seed.wrapping_add(1));
                }
                slots[b].t0 = Instant::now();
            }
            println!("BADM {b} {}", i32::from(goes_on));
            let _ = io::stdout().flush();
        }

        if ms_since(saved) >= K_PROFILE_SAVE_MS {
            if let Err(e) = ss.kept.engine().save_profile() {
                eprintln!("strata-poly: {e}");
            }
            saved = Instant::now();
        }
    }

    let eng = ss.kept.engine();
    let pct = if ss.asked > 0 {
        100.0 * (ss.reused as f64) / (ss.asked as f64)
    } else {
        0.0
    };
    eprintln!(
        "strata-poly: {} of {} prompt tokens were not read again ({:.1}%); {} conversations parked in {} MiB, {} pushed out; {} MiB of VRAM free at the end",
        ss.reused,
        ss.asked,
        pct,
        ss.kept.parked(),
        ss.kept.parked_bytes() >> 20,
        ss.kept.evictions(),
        eng.vram_free_mib()
    );
    0
}

fn print_top(logits: &[f32], n: usize) {
    let n_vocab = logits.len();
    if n_vocab == 0 || n == 0 {
        return;
    }
    let mut order: Vec<usize> = (0..n_vocab).collect();
    let k = n.min(n_vocab);
    order.select_nth_unstable_by(k - 1, |&a, &b| {
        logits[b].partial_cmp(&logits[a]).unwrap_or(Ordering::Equal)
    });
    order[..k].sort_unstable_by(|&a, &b| {
        logits[b].partial_cmp(&logits[a]).unwrap_or(Ordering::Equal)
    });
    let top = logits[order[0]];
    let sum: f64 = logits.iter().map(|&v| ((v - top) as f64).exp()).sum();
    eprint!("top");
    for &idx in &order[..k] {
        let prob = ((logits[idx] - top) as f64).exp() / sum;
        eprint!(" {idx}:{prob:.6}");
    }
    eprintln!();
}

fn once(
    ss: &mut Session,
    ids: &[i32],
    pictures: &Pictures,
    pad: i32,
    max_new: i64,
    s: &Sampling,
    top_probs: usize,
) -> anyhow::Result<i32> {
    let stop = AtomicBool::new(false);
    let mut out = String::new();
    ss.need_logits = top_probs > 0;
    let r = ss.generate(
        ids,
        pictures,
        pad,
        -1,
        max_new,
        s,
        &stop,
        |t, picked_from| {
            if top_probs > 0 {
                print_top(picked_from, top_probs);
            }
            if !out.is_empty() {
                out.push(',');
            }
            out.push_str(&t.to_string());
        },
        |_, _, _, _| {},
        None,
    )?;
    println!("{out}");
    let st = ss.kept.engine().stats();
    let experts = (st.gpu_experts + st.cpu_experts + st.staged_experts).max(1) as f64;
    let tokens_f = st.tokens.max(1) as f64;
    eprintln!(
        "prompt {} tokens {:.1} tok/s, generated {} tokens {:.2} tok/s ({}); experts from VRAM {:.1}%, CPU experts {:.1} ms/token, router wait {:.1} ms/token, {} experts swapped into VRAM, {} left out, {} of {} guessed tokens right",
        r.read,
        if r.prompt_ms > 0.0 {
            1000.0 * (r.read as f64) / r.prompt_ms
        } else {
            0.0
        },
        r.produced,
        if r.decode_ms > 0.0 {
            1000.0 * ((r.produced - 1) as f64) / r.decode_ms
        } else {
            0.0
        },
        r.finish,
        100.0 * (st.gpu_experts as f64) / experts,
        st.cpu_ms / tokens_f,
        st.route_wait_ms / tokens_f,
        st.swapped_experts,
        st.tail_experts,
        r.guessed_right,
        r.guessed
    );
    Ok(0)
}

fn check_batch(
    engine: &mut PolyEngineImpl,
    ids: &[i32],
    k: usize,
    max_new: i64,
) -> anyhow::Result<i32> {
    let read_prompt = |eng: &mut PolyEngineImpl, p: &[i32]| -> anyhow::Result<i32> {
        eng.reset()?;
        let mr = eng.max_rows().max(1);
        let mut i = 0usize;
        while i < p.len() {
            let m = mr.min(p.len() - i);
            eng.eval(&p[i..i + m], i + m == p.len())?;
            i += m;
        }
        Ok(most_likely(eng.logits()))
    };

    let mut want = vec![Vec::new(); k];
    let mut got = vec![Vec::new(); k];
    let mut seqs = vec![0i32; k];
    let mut next = vec![0i32; k];

    for j in 0..k {
        engine.bind(0)?;
        let mut t = read_prompt(engine, &ids[j..])?;
        for _ in 0..max_new {
            want[j].push(t);
            engine.eval(&[t], true)?;
            t = most_likely(engine.logits());
        }
    }

    let t0 = Instant::now();
    for j in 0..k {
        seqs[j] = (j + 1) as i32;
        engine.bind((j + 1) as i32)?;
        next[j] = read_prompt(engine, &ids[j..])?;
    }
    engine.bind(0)?;
    let read_ms = ms_since(t0);

    let t1 = Instant::now();
    for _ in 0..max_new {
        for j in 0..k {
            got[j].push(next[j]);
        }
        engine.step(&seqs, &next)?;
        for j in 0..k {
            next[j] = most_likely(engine.logits_of(j));
        }
    }
    let step_ms = ms_since(t1);

    let mut rc = 0;
    for j in 0..k {
        let same = want[j]
            .iter()
            .zip(got[j].iter())
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "check-batch: sequence {}: the first {} of {} tokens as on its own",
            j + 1,
            same,
            max_new
        );
        if same < want[j].len() {
            rc = 1;
        }
    }
    eprintln!(
        "check-batch: {k} prompts read in {read_ms:.0} ms, {max_new} steps of {k} tokens in {step_ms:.0} ms ({:.1} tok/s together)",
        if step_ms > 0.0 {
            1000.0 * ((max_new * k as i64) as f64) / step_ms
        } else {
            0.0
        }
    );
    Ok(rc)
}

fn usage() {
    eprint!(
        "usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n\
  --max-context N        tokens the attention caches hold (default 8192)\n\
  --threads N            CPU threads for the experts that are not in VRAM (default: all usable)\n\
  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a\n\
                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,\n\
                         when the PC's free RAM is within 4 GiB of the model's files, and then\n\
                         kept whole; else half of it after the first request)\n\
  --layer-split S        the model's layers across the CUDA devices this process sees, in their\n\
                         order: S is auto (by each card's free VRAM) or the first layer of each\n\
                         later card, as 20 or 20,30 (default: the first card alone)\n\
  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n\
                         exit and by --serve after an answer, every 10 s at most\n\
  --no-gpu-experts       keep every routed expert on the CPU\n\
  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n\
                         (default: on the node whose memory holds most of the experts)\n\
  --window N             the most tokens that go through the model at once while an answer is\n\
                         written: the one that is known and guesses at the ones after it, which\n\
                         count when they turn out right (1 = no guesses; default 8, of which\n\
                         the block guesses 3, and 4 for GLM 5.3 Flash)\n\
  --lookup N             guess what followed an earlier repeat of the last N or more tokens\n\
                         (default 3, 0 = never)\n\
  --no-draft             do not run the block that guesses ahead\n\
  --draft-model FILE     a file of the same model to take that block from, when --model has none;\n\
                         for Gemma 4, its draft model (a gemma4-assistant file)\n\
  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n\
                         131072 for Qwen3.6, Ornith and Tiel, all of it for the others; 0 = all)\n\
  --draft-head-q4        pack a planar Q4_0 copy of the draft LM head for faster drafting (lossless)\n\
  --draft-vocab-file F   curated little-endian int32 draft vocabulary token ID list\n\
  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n\
                         as a CUDA graph and replayed)\n\
  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n\
                         the conversation grows, the expert cache having the rest until then)\n\
  --kv fmt               the K and V attention caches' format: fp16 (default), q8_0, q4_0, or\n\
                         iq4_nl (quantized 32-value blocks: ~1.9x to ~3.6x less KV VRAM); opt-in\n\
  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n\
                         into VRAM, in place of cached ones it uses less (default 64, 0 = the cache\n\
                         stays as it was loaded)\n\
  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n\
  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n\
                         0 = auto: 128 MiB narrow when VMM can widen for multi-batch reads, else\n\
                         2048 MiB)\n\
  --stage-read-mib N     VRAM the staging buffer temporarily widens to during multi-batch prompt\n\
                         reads, borrowing from the expert cache and returning it afterwards\n\
                         (default -1 = auto: 2048 MiB when --stage-mib is 0, else 0 = off)\n\
  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n\
                         0 = never)\n\
  --stage-rows N         from N tokens a call copies the experts outside the cache to the card\n\
                         (--stage-mib) and computes them there, the CPU taking its share meanwhile;\n\
                         under N the CPU computes all of them (default 32; 1 = also while an\n\
                         answer is written, which keeps the card and the bus busy instead of the CPU)\n\
  --stage-overlap 0|1    copy a single staging round under the cached experts' kernels (default 0)\n\
  --mmq-tab 0|1          a layer's cached experts in launches of up to 16 wherever their slots lie,\n\
                         when that is fewer launches than one per run of adjacent slots (default 0)\n\
  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n\
                         ones the fewest tokens chose (default: as the times say; 0 = none)\n\
  --prompt-cache N       checkpoints kept of a conversation, about 150 MB of RAM each (default 6;\n\
                         0 = a prompt is read from its start unless it goes on from the last token)\n\
  --prompt-cache-every N a checkpoint every N prompt tokens, besides the one at a prompt's end\n\
                         (default 2048, 0 = none)\n\
  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n\
                         without being read again (default 0 = off)\n\
  --conversation-cache-slots N        parked conversations at most (default 4)\n\
  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n\
  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n\
                         2560)\n\
  --batch N              N answers written together, each in a sequence of its own with its own\n\
                         state and attention rows (default 0 = one at a time; at most 8);\n\
                         --slots N is the same\n\
  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and\n\
                         then together, compared token by token\n\
  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n\
  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n\
  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them\n\
  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n\
  --dump-layers          print a checksum of every layer's stages to stderr\n\
  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n\
  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n\
                         --top-probs of the same answer under other settings\n\
  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n\
                         or later among its experts is left out: faster, and the answers move a\n\
                         little (default 0 = none is; setup gives Qwen3.6 6)\n\
  --loop-count N         for looped architectures (bailingmoe3_loop): override loop.count\n\
                         (0 = use file's; 1 = single-pass ablation)\n\
environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n\
environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n\
                         and the CPU still, so the same request gives the same greedy answer\n\
                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n"
    );
}

fn read_id_list_arg(arg: &str) -> std::result::Result<Vec<i32>, String> {
    let raw = if let Some(path) = arg.strip_prefix('@') {
        let mut s =
            std::fs::read_to_string(path).map_err(|_| format!("cannot read {path}"))?;
        while s.ends_with('\n') || s.ends_with('\r') || s.ends_with(' ') {
            s.pop();
        }
        s
    } else {
        arg.to_string()
    };
    parse_ids(&raw).ok_or_else(|| "takes token ids separated by commas".to_string())
}

fn main() {
    no_power_throttling();

    let args: Vec<String> = std::env::args().collect();
    let mut o = EngineOptions::default();
    let mut cache = CacheFlags::default();
    let mut s = Sampling::default();
    let mut want_serve = false;
    let mut max_new = 32i64;
    let mut top_probs = 0usize;
    let mut lookup = 3i32;
    let mut image_pad = -1i32;
    let mut check = 0i32;
    let mut images = String::new();
    let mut ids: Vec<i32> = Vec::new();
    let mut eos: Vec<i32> = Vec::new();
    let mut follow: Vec<i32> = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next_val = |idx: &mut usize| -> String {
            if *idx + 1 >= args.len() {
                eprintln!("strata-poly: {a} needs a value");
                std::process::exit(2);
            }
            *idx += 1;
            args[*idx].clone()
        };
        let set_opt = |opts: &mut EngineOptions, k: &str, v: &str| {
            if let Err(e) = opts.apply_option_kv(k, v) {
                eprintln!("strata-poly: {e}");
                std::process::exit(2);
            }
        };

        match a {
            "--version" => {
                println!("strata-poly engine=rust version={STRATA_VERSION}");
                std::process::exit(0);
            }
            "--serve" => want_serve = true,
            "--no-gpu-experts"
            | "--any-node"
            | "--no-graphs"
            | "--kv-whole"
            | "--no-draft"
            | "--draft-head-q4"
            | "--dump-layers" => {
                set_opt(&mut o, a, "1");
            }
            "--model"
            | "--max-context"
            | "--threads"
            | "--vram-reserve-mib"
            | "--expert-profile"
            | "--kv"
            | "--window"
            | "--draft-model"
            | "--expert-swaps"
            | "--tail-skip"
            | "--loop-count"
            | "--layer-split"
            | "--batch"
            | "--slots"
            | "--draft-vocab"
            | "--draft-vocab-file"
            | "--prompt-batch"
            | "--stage-mib"
            | "--stage-read-mib"
            | "--stage-ahead"
            | "--stage-rows"
            | "--stage-overlap"
            | "--mmq-tab"
            | "--cpu-share" => {
                let v = next_val(&mut i);
                set_opt(&mut o, a, &v);
            }
            "--lookup" => {
                let v = next_val(&mut i);
                lookup = v.parse().unwrap_or(0);
            }
            "--check-batch" => {
                let v = next_val(&mut i);
                check = v.parse().unwrap_or(0);
            }
            "--prompt-cache" => {
                let v = next_val(&mut i);
                cache.checkpoints = v.parse().unwrap_or(0);
            }
            "--prompt-cache-every" => {
                let v = next_val(&mut i);
                cache.every = v.parse().unwrap_or(0);
            }
            "--conversation-cache-mib" => {
                let v = next_val(&mut i);
                cache.park_mib = v.parse().unwrap_or(0);
            }
            "--conversation-cache-slots" => {
                let v = next_val(&mut i);
                cache.park_slots = v.parse().unwrap_or(0);
            }
            "--conversation-cache-min-tokens" => {
                let v = next_val(&mut i);
                cache.park_min = v.parse().unwrap_or(0);
            }
            "--conversation-cache-min-free-mib" => {
                let v = next_val(&mut i);
                cache.min_free_mib = v.parse().unwrap_or(0);
            }
            "--images" => images = next_val(&mut i),
            "--image-pad" => {
                let v = next_val(&mut i);
                image_pad = v.parse().unwrap_or(-1);
            }
            "--top-probs" => {
                let v = next_val(&mut i);
                top_probs = v.parse().unwrap_or(0);
            }
            "--max-new" => {
                let v = next_val(&mut i);
                max_new = v.parse().unwrap_or(0);
            }
            "--temperature" => {
                let v = next_val(&mut i);
                s.temperature = v.parse().unwrap_or(s.temperature);
            }
            "--top-k" => {
                let v = next_val(&mut i);
                s.top_k = v.parse().unwrap_or(s.top_k);
            }
            "--top-p" => {
                let v = next_val(&mut i);
                s.top_p = v.parse().unwrap_or(s.top_p);
            }
            "--min-p" => {
                let v = next_val(&mut i);
                s.min_p = v.parse().unwrap_or(s.min_p);
            }
            "--seed" => {
                let v = next_val(&mut i);
                s.seed = v.parse().unwrap_or(s.seed);
            }
            "--tokens" | "--eos-ids" | "--follow" => {
                let v = next_val(&mut i);
                match read_id_list_arg(&v) {
                    Ok(parsed) => match a {
                        "--tokens" => ids = parsed,
                        "--eos-ids" => eos = parsed,
                        _ => follow = parsed,
                    },
                    Err(msg) => {
                        if msg.starts_with("cannot read ") {
                            eprintln!("{msg}");
                        } else {
                            eprintln!("strata-poly: {a} {msg}");
                        }
                        std::process::exit(2);
                    }
                }
            }
            _ => {
                if a != "--help" && a != "-h" {
                    eprintln!("strata-poly: unknown option {a}");
                }
                usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if o.model.is_empty() || (!want_serve && ids.is_empty()) || max_new < 1 {
        usage();
        std::process::exit(2);
    }
    if o.batch < 0 || o.batch > 8 || check < 0 || check > o.batch || (check > 0 && ids.len() <= check as usize) {
        eprintln!("strata-poly: --batch takes 0 to 8, and --check-batch at most --batch prompts, each with tokens left of --tokens");
        std::process::exit(2);
    }
    if let Ok(v) = std::env::var("STRATA_ROUTE_TAIL_SKIP") {
        if let Ok(n) = v.trim().parse::<i32>() {
            o.tail_skip = n;
        }
    }
    let most_mib = 1i64 << 24;
    if cache.every < 0
        || cache.park_mib < 0
        || cache.park_mib > most_mib
        || cache.park_slots > 1024
        || cache.park_min < 0
        || cache.min_free_mib < 0
        || cache.min_free_mib > most_mib
    {
        eprintln!("strata-poly: a cache option is negative or too large");
        std::process::exit(2);
    }

    eprintln!("strata-poly: engine=rust");
    let run_result: anyhow::Result<i32> = (|| {
        let t0 = Instant::now();
        let tail_skip = o.tail_skip;
        let mut engine = PolyEngineImpl::open(o)?;
        eprintln!(
            "strata-poly: loaded in {:.1} s; {} of {} routed experts in VRAM ({:.1} GiB), {} CPU threads",
            ms_since(t0) / 1000.0,
            engine.cached_experts(),
            engine.total_experts(),
            engine.cached_gib(),
            engine.threads()
        );
        eprintln!(
            "strata-poly: startup engine=rust cached_experts={} total_experts={} vram_free_mib={}",
            engine.cached_experts(),
            engine.total_experts(),
            engine.vram_free_mib()
        );
        if tail_skip > 0 {
            eprintln!(
                "strata-poly: tail skip {}: an expert outside VRAM that every token of a window ranks at place {} or later among its experts is left out; STRATA_ROUTE_TAIL_SKIP=0 turns it off",
                tail_skip,
                tail_skip + 1
            );
        }
        let far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
        if engine.numa_node() >= 0 {
            eprintln!(
                "strata-poly: the CPU threads stay on NUMA node {}, which has {:.0}% of the experts' pages{}",
                engine.numa_node(),
                100.0 * engine.numa_share(),
                if far {
                    "; the rest is read from another node, more slowly"
                } else {
                    ""
                }
            );
        } else if far {
            eprintln!(
                "strata-poly: the experts' pages are on several NUMA nodes, {:.0}% on the fullest; the CPU reads the ones far from it more slowly",
                100.0 * engine.numa_share()
            );
        }

        if eos.is_empty() {
            for key in [
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.eot_token_id",
                "tokenizer.ggml.eom_token_id",
            ] {
                let id = engine.meta_u(key, -1);
                if id >= 0 && !eos.contains(&(id as i32)) {
                    eos.push(id as i32);
                }
            }
        }

        if !want_serve && check > 0 {
            if (ids.len() as i64) + max_new > engine.max_context() as i64 {
                anyhow::bail!("the prompt and --max-new together exceed --max-context");
            }
            let rc = check_batch(&mut engine, &ids, check as usize, max_new)?;
            engine.save_profile()?;
            return Ok(rc);
        }

        let mut ss = Session::new(engine, eos, cache, lookup);
        let rc = if want_serve {
            serve(&mut ss)
        } else if (ids.len() as i64) + max_new > ss.kept.engine().max_context() as i64 {
            anyhow::bail!("the prompt and --max-new together exceed --max-context");
        } else {
            let pictures = if !images.is_empty() {
                if !ss.kept.engine().sees() {
                    anyhow::bail!("this model does not read pictures");
                }
                if image_pad < 0 {
                    anyhow::bail!("--images needs --image-pad");
                }
                take_pictures(&images, image_pad, ss.kept.engine().n_embd(), &mut ids)
                    .map_err(|msg| anyhow::anyhow!("{msg}"))?
            } else {
                Pictures::default()
            };
            if !follow.is_empty() {
                ss.follow = Some(follow);
            }
            once(&mut ss, &ids, &pictures, image_pad, max_new, &s, top_probs)?
        };
        ss.kept.engine().save_profile()?;
        Ok(rc)
    })();

    match run_result {
        Ok(rc) => std::process::exit(rc),
        Err(e) => {
            eprintln!("strata-poly: {e}");
            if want_serve {
                println!("ERR {e}");
                let _ = io::stdout().flush();
            }
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_ids_and_parse_gen() {
        assert_eq!(parse_ids(" 1, 2 ,3 "), Some(vec![1, 2, 3]));
        assert_eq!(parse_ids(""), None);
        assert_eq!(parse_ids("1,foo"), None);

        let (mn, s, pad, turn_at, pic, ids) =
            parse_gen("GEN 64 temperature=0.7 top_k=40 turn_at=10 10,20,30").unwrap();
        assert_eq!(mn, 64);
        assert!((s.temperature - 0.7).abs() < 1e-6);
        assert_eq!(s.top_k, 40);
        assert_eq!(pad, -1);
        assert_eq!(turn_at, 10);
        assert!(pic.is_empty());
        assert_eq!(ids, vec![10, 20, 30]);

        let (mn2, _, pad2, _, pic2, ids2) =
            parse_gen("GENI 12 image_pad=99 img.bin 1,99,99,2").unwrap();
        assert_eq!(mn2, 12);
        assert_eq!(pad2, 99);
        assert_eq!(pic2, "img.bin");
        assert_eq!(ids2, vec![1, 99, 99, 2]);
        assert!(parse_gen("GENI 12 img.bin 1,2").is_none());

        let (img, b, mn, tail) = parse_bgen("BGEN   2   64   temperature=0.5 1,2,3").unwrap();
        assert!(!img);
        assert_eq!(b, 2);
        assert_eq!(mn, 64);
        let rewritten = format!("{}{tail}", if img { "GENI 1" } else { "GEN 1" });
        let (mn_b, sb, _, _, _, idsb) = parse_gen(&rewritten).unwrap();
        assert_eq!(mn_b, 1);
        assert!((sb.temperature - 0.5).abs() < 1e-6);
        assert_eq!(idsb, vec![1, 2, 3]);

        assert!(parse_bgen("BGEN 0 0 1,2,3").is_none());
        assert!(parse_bgen("BGEN 0 10   ").is_none());
    }

    #[test]
    fn test_take_pictures_sve1() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("strata_test_sve1_{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            // 'SVE1' = 0x31455653, n=2, nx=2, lines=1, n_embd=4
            f.write_all(&0x31455653i32.to_le_bytes()).unwrap();
            f.write_all(&2i32.to_le_bytes()).unwrap();
            f.write_all(&2i32.to_le_bytes()).unwrap();
            f.write_all(&1i32.to_le_bytes()).unwrap();
            f.write_all(&4i32.to_le_bytes()).unwrap();
            for val in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
                f.write_all(&val.to_le_bytes()).unwrap();
            }
        }
        let mut ids = vec![10, 99, 99, 20];
        let pics = take_pictures(path.to_str().unwrap(), 99, 4, &mut ids).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(pics.at.len(), 1);
        assert_eq!(pics.at[0].0, 1);
        assert_eq!(pics.at[0].1, 2);
        assert_eq!(pics.at[0].2, 2);
        assert!(ids[1] < 0 && ids[2] < 0 && ids[1] != ids[2]);
        assert_eq!(ids[0], 10);
        assert_eq!(ids[3], 20);
    }
}
