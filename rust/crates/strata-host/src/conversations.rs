//! Pure-Rust port of `src/poly/conversations.hpp` — multi-conversation KV & recurrent state cache
//! with LRU host parking, `Arc<Vec<u8>>` zero-copy shared checkpoints/rows, and memory admission.

use std::sync::Arc;
use std::time::Instant;

use crate::engine::{PolyEngine, Result};

/// Admission callback deciding whether the host can spare `bytes` for parking.
pub type AdmitFn = Box<dyn Fn(usize) -> bool + Send + Sync>;

/// Options controlling checkpoint spacing and LRU host parking.
pub struct CacheOptions {
    /// Checkpoints kept per conversation; 0: a prompt is reread unless it continues from the last token.
    pub checkpoints: usize,
    /// A checkpoint every so many prompt tokens (besides prompt end and `turn_at()`); 0: none.
    pub every: i64,
    /// Host memory budget in MiB for parked conversations; 0: none is parked.
    pub park_mib: i64,
    /// Maximum parked conversations.
    pub park_slots: usize,
    /// Conversations with fewer tokens before their last checkpoint are not parked.
    pub park_min: i64,
    /// Optional host-memory admission callback; `None` means always admit.
    pub admit: Option<AdmitFn>,
}

impl Default for CacheOptions {
    fn default() -> Self {
        Self {
            checkpoints: 6,
            every: 2048,
            park_mib: 0,
            park_slots: 4,
            park_min: 1024,
            admit: None,
        }
    }
}

type BlobPtr = Arc<Vec<u8>>;

#[derive(Clone)]
struct Checkpoint {
    pos: i64,
    state: BlobPtr,
}

#[derive(Clone)]
struct Rows {
    blob: BlobPtr,
    first: i64,
    count: i64,
    keep: i64,
}

#[derive(Default, Clone)]
struct Slot {
    seq: Vec<i32>,
    prompt: i64,
    marks: Vec<Checkpoint>,
    rows: Vec<Rows>,
    stamp: u64,
}

struct PendingCheckpoint {
    pos: i64,
    state: Option<Vec<u8>>,
}

#[derive(Default, Clone, Copy)]
struct Held {
    count: usize,
    bytes: usize,
}

/// Manages the active conversation in `E` and up to `park_slots` parked conversations in host memory.
pub struct Conversations<E: PolyEngine> {
    e: E,
    o: CacheOptions,
    slots: Vec<Slot>,
    cur: usize,
    clock: u64,
    evictions: usize,
    due: Vec<PendingCheckpoint>,
    after: Vec<i64>,
    turn: i64,
}

impl<E: PolyEngine> Conversations<E> {
    pub fn new(engine: E, o: CacheOptions) -> Self {
        let slot_count = o.park_slots + 1;
        Self {
            e: engine,
            o,
            slots: vec![Slot::default(); slot_count],
            cur: 0,
            clock: 0,
            evictions: 0,
            due: Vec::new(),
            after: Vec::new(),
            turn: -1,
        }
    }

    pub fn engine(&self) -> &E {
        &self.e
    }

    pub fn engine_mut(&mut self) -> &mut E {
        &mut self.e
    }

    pub fn into_engine(self) -> E {
        self.e
    }

    /// The tokens the engine has read for the active conversation.
    pub fn seq(&self) -> &[i32] {
        &self.slots[self.cur].seq
    }

    /// Leaves the engine at the furthest point of `ids` that can be resumed from, and returns that position.
    pub fn resume(&mut self, ids: &[i32]) -> Result<i64> {
        let n = ids.len() as i64;
        self.turn = -1;
        let mut best = self.cur;
        let mut at = 0i64;
        let mut same = 0i64;
        for i in 0..self.slots.len() {
            let c = Self::common(&self.slots[i].seq, ids);
            let r = self.reach(i, c, n);
            if r > at || (r == at && i == self.cur) {
                best = i;
                at = r;
                same = c;
            }
        }
        self.clock += 1;
        if at == 0 {
            if !self.slots[self.cur].seq.is_empty() && self.park(self.slots.len())? {
                self.cur = self.take(self.cur);
            }
            self.slots[self.cur] = Slot::default();
            self.e.reset()?;
        } else if best != self.cur || at < Self::len(&self.slots[self.cur]) {
            if best != self.cur {
                self.enter(best, at)?;
            }
            let prompt_len = self.slots[self.cur].prompt;
            if same >= prompt_len || !self.branch(at)? {
                Self::cut(&mut self.slots[self.cur], at);
            }
            if let Some(blob) = Self::state_at(&self.slots[self.cur], at) {
                self.e.load_state(&blob, at)?;
            }
        }
        self.slots[self.cur].stamp = self.clock;
        Ok(at)
    }

    /// Register one more checkpoint for the prompt `resume()` took up: where its last turn begins.
    pub fn turn_at(&mut self, at: i64) {
        self.turn = at;
    }

    /// Of `want` tokens from position `at`, how many to read before the next checkpoint is due.
    pub fn until_checkpoint(&self, at: i64, mut want: i64) -> i64 {
        if self.o.checkpoints < 1 {
            return want;
        }
        if self.o.every > 0 {
            want = want.min((at / self.o.every + 1) * self.o.every - at);
        }
        if self.turn > at {
            want.min(self.turn - at)
        } else {
            want
        }
    }

    /// Before the engine reads the token at `at`; `last` says it is the prompt's last.
    /// Takes a checkpoint if one is due.
    pub fn before(&mut self, at: i64, last: bool) -> Result<()> {
        if self.o.checkpoints < 1
            || at < 1
            || (!last && at != self.turn && (self.o.every < 1 || at % self.o.every != 0))
        {
            return Ok(());
        }
        if let Some(mut buf) = self.alloc_mark_buf(at) {
            self.e.save_state(&mut buf)?;
            self.commit_mark(at, Arc::new(buf));
        }
        Ok(())
    }

    fn prepare_inside(&mut self, at: i64, n: i64) {
        self.due.clear();
        self.after.clear();
        if self.o.checkpoints < 1 {
            return;
        }
        let mut due_pos = Vec::new();
        if self.o.every > 0 {
            let mut p = (at / self.o.every + 1) * self.o.every;
            while p < at + n {
                due_pos.push(p);
                p += self.o.every;
            }
        }
        if self.turn > at && self.turn < at + n && (self.o.every < 1 || self.turn % self.o.every != 0) {
            let idx = due_pos.partition_point(|&x| x <= self.turn);
            due_pos.insert(idx, self.turn);
        }
        if due_pos.is_empty() {
            return;
        }
        for m in &self.slots[self.cur].marks {
            self.after.push(m.pos);
        }
        for &p in &due_pos {
            self.after.push(p);
            while self.after.len() > self.o.checkpoints {
                let d = Self::drop_of(&self.after);
                self.after.remove(d);
            }
        }
        let state_bytes = self.e.state_bytes();
        for &p in &due_pos {
            let stays = self.after.contains(&p);
            self.due.push(PendingCheckpoint {
                pos: p,
                state: if stays { Some(vec![0u8; state_bytes]) } else { None },
            });
        }
    }

    /// For an engine that reads past checkpoints in one go, of `n` tokens from `at`:
    /// prepares checkpoints due after the read's first token and returns `(offset_from_at, Option<&mut [u8]>)`.
    /// The caller writes state bytes into each `Some(buf)` slice, then calls `read(tokens)` (or `rewind()`).
    pub fn inside(&mut self, at: i64, n: i64) -> Vec<(i64, Option<&mut [u8]>)> {
        self.prepare_inside(at, n);
        self.due
            .iter_mut()
            .map(|pc| (pc.pos - at, pc.state.as_deref_mut()))
            .collect()
    }

    /// Split-borrow variant of `inside()` returning `(&mut E, marks)` simultaneously so callers can
    /// invoke `engine.read(tokens, &mut marks, ...)` without conflicting borrows on `Conversations`,
    /// then commit via `conv.read(tokens)`.
    pub fn split_inside(&mut self, at: i64, n: i64) -> (&mut E, Vec<(i64, Option<&mut [u8]>)>) {
        self.prepare_inside(at, n);
        let marks = self
            .due
            .iter_mut()
            .map(|pc| (pc.pos - at, pc.state.as_deref_mut()))
            .collect();
        (&mut self.e, marks)
    }

    /// Records that the engine has read `tokens`. Any checkpoints prepared by `inside()` take their places.
    pub fn read(&mut self, tokens: &[i32]) {
        self.slots[self.cur].seq.extend_from_slice(tokens);
        if self.due.is_empty() {
            return;
        }
        let after = &self.after;
        let mut marks = Vec::new();
        for m in self.slots[self.cur].marks.drain(..) {
            if after.contains(&m.pos) {
                marks.push(m);
            }
        }
        for pc in self.due.drain(..) {
            if let Some(buf) = pc.state {
                if after.contains(&pc.pos) {
                    marks.push(Checkpoint {
                        pos: pc.pos,
                        state: Arc::new(buf),
                    });
                }
            }
        }
        self.slots[self.cur].marks = marks;
    }

    /// A read was aborted part way: roll back to the last checkpoint (or reset if none).
    pub fn rewind(&mut self) -> Result<i64> {
        self.due.clear();
        if self.slots[self.cur].marks.is_empty() {
            self.slots[self.cur] = Slot::default();
            self.e.reset()?;
            return Ok(0);
        }
        let last = self.slots[self.cur].marks.last().unwrap().clone();
        let at = last.pos;
        Self::cut(&mut self.slots[self.cur], at);
        self.e.load_state(&last.state, at)?;
        Ok(at)
    }

    /// Records that the first `n` tokens of the conversation are the prompt the client sent.
    pub fn prompt_was(&mut self, n: i64) {
        let len = Self::len(&self.slots[self.cur]);
        self.slots[self.cur].prompt = n.min(len);
    }

    /// After an engine error: discard the active conversation.
    pub fn drop(&mut self) {
        self.slots[self.cur] = Slot::default();
        self.due.clear();
    }

    /// Park or discard the active conversation so the engine can hold another sequence via `adopt()`.
    pub fn leave(&mut self) -> Result<()> {
        if !self.slots[self.cur].seq.is_empty() && self.park(self.slots.len())? {
            self.cur = self.take(self.cur);
        }
        self.slots[self.cur] = Slot::default();
        self.due.clear();
        Ok(())
    }

    /// Declare that the engine now holds `seq` with state at its end.
    pub fn adopt(&mut self, seq: Vec<i32>) {
        self.clock += 1;
        let prompt = seq.len() as i64;
        self.slots[self.cur] = Slot {
            seq,
            prompt,
            marks: Vec::new(),
            rows: Vec::new(),
            stamp: self.clock,
        };
    }

    /// Number of currently parked conversations.
    pub fn parked(&self) -> usize {
        self.held(self.slots.len()).count
    }

    /// Deduplicated host bytes held by parked conversations.
    pub fn parked_bytes(&self) -> usize {
        self.held(self.slots.len()).bytes
    }

    /// Total parked conversations evicted so far.
    pub fn evictions(&self) -> usize {
        self.evictions
    }

    /// Number of checkpoints currently stored for the active conversation.
    pub fn active_checkpoints(&self) -> usize {
        self.slots[self.cur].marks.len()
    }

    // ---- private helpers ----

    fn len(s: &Slot) -> i64 {
        s.seq.len() as i64
    }

    fn saved(s: &Slot) -> i64 {
        s.rows.last().map_or(0, |r| r.first + r.keep)
    }

    fn common(a: &[i32], b: &[i32]) -> i64 {
        let mut n = 0usize;
        while n < a.len() && n < b.len() && a[n] == b[n] {
            n += 1;
        }
        n as i64
    }

    fn reach(&self, i: usize, same: i64, n: i64) -> i64 {
        let s = &self.slots[i];
        if i == self.cur && same > 0 && same == Self::len(s) && n > same {
            return same;
        }
        let mut at = 0i64;
        let limit = same.min(n - 1);
        for m in &s.marks {
            if m.pos <= limit {
                at = m.pos;
            }
        }
        at
    }

    fn state_at(s: &Slot, at: i64) -> Option<BlobPtr> {
        s.marks.iter().find(|m| m.pos == at).map(|m| Arc::clone(&m.state))
    }

    fn alloc_mark_buf(&self, at: i64) -> Option<Vec<u8>> {
        let s = &self.slots[self.cur];
        if let Some(last) = s.marks.last() {
            if last.pos == at {
                return None;
            }
        }
        Some(vec![0u8; self.e.state_bytes()])
    }

    fn commit_mark(&mut self, at: i64, state: BlobPtr) {
        let s = &mut self.slots[self.cur];
        s.marks.push(Checkpoint { pos: at, state });
        while s.marks.len() > self.o.checkpoints {
            let pos: Vec<i64> = s.marks.iter().map(|m| m.pos).collect();
            let d = Self::drop_of(&pos);
            s.marks.remove(d);
        }
    }

    /// Of more checkpoints than are kept, drop the one whose neighbours are closest together.
    /// The last two always stay.
    fn drop_of(pos: &[i64]) -> usize {
        let mut drop = 0usize;
        let mut gap = i64::MAX;
        for k in 0..pos.len().saturating_sub(2) {
            let prev = if k > 0 { pos[k - 1] } else { 0 };
            let g = pos[k + 1] - prev;
            if g < gap {
                gap = g;
                drop = k;
            }
        }
        drop
    }

    fn cut(s: &mut Slot, at: i64) {
        if at >= Self::len(s) {
            return;
        }
        s.seq.truncate(at.max(0) as usize);
        s.prompt = s.prompt.min(at);
        while let Some(last) = s.marks.last() {
            if last.pos > at {
                s.marks.pop();
            } else {
                break;
            }
        }
        while let Some(last) = s.rows.last() {
            if last.first >= at {
                s.rows.pop();
            } else {
                break;
            }
        }
        if let Some(last) = s.rows.last_mut() {
            last.keep = last.keep.min(at - last.first);
        }
    }

    fn held(&self, with: usize) -> Held {
        let mut h = Held::default();
        let mut seen: Vec<(usize, usize)> = Vec::new(); // (ptr addr, len)
        for (i, s) in self.slots.iter().enumerate() {
            if s.seq.is_empty() || (i == self.cur && i != with) {
                continue;
            }
            h.count += 1;
            for m in &s.marks {
                seen.push((Arc::as_ptr(&m.state) as usize, m.state.len()));
            }
            for r in &s.rows {
                seen.push((Arc::as_ptr(&r.blob) as usize, r.blob.len()));
            }
        }
        seen.sort_unstable_by_key(|&(ptr, _)| ptr);
        seen.dedup_by_key(|&mut (ptr, _)| ptr);
        for (_, bytes) in seen {
            h.bytes += bytes;
        }
        h
    }

    fn fit(&mut self, extra: usize, keep: usize) -> bool {
        let budget = (self.o.park_mib.max(0) as usize) << 20;
        loop {
            let h = self.held(self.cur);
            let leaving = if keep < self.slots.len() && keep != self.cur && !self.slots[keep].seq.is_empty() {
                1
            } else {
                0
            };
            if h.bytes + extra <= budget && h.count.saturating_sub(leaving) <= self.o.park_slots {
                break;
            }
            let mut out = self.slots.len();
            for i in 0..self.slots.len() {
                if i != self.cur
                    && i != keep
                    && !self.slots[i].seq.is_empty()
                    && (out == self.slots.len() || self.slots[i].stamp < self.slots[out].stamp)
                {
                    out = i;
                }
            }
            if out == self.slots.len() {
                return false;
            }
            self.slots[out] = Slot::default();
            self.evictions += 1;
        }
        if extra == 0 {
            true
        } else if let Some(ref admit) = self.o.admit {
            admit(extra)
        } else {
            true
        }
    }

    fn park(&mut self, keep: usize) -> Result<bool> {
        if self.o.park_mib < 1 || self.o.park_slots < 1 {
            return Ok(false);
        }
        let end = match self.slots[self.cur].marks.last() {
            Some(m) if m.pos >= self.o.park_min => m.pos,
            _ => return Ok(false),
        };
        let t0 = Instant::now();
        let from = Self::saved(&self.slots[self.cur]);
        Self::cut(&mut self.slots[self.cur], end);
        let bytes = ((end - from).max(0) as usize) * self.e.row_bytes();
        let new_blob = if from < end {
            if !self.fit(bytes, keep) {
                self.say("skipped", end, t0, self.slots.len());
                return Ok(false);
            }
            let mut buf = vec![0u8; bytes];
            self.e.save_rows(from, end - from, &mut buf)?;
            Some(Arc::new(buf))
        } else {
            None
        };
        if let Some(b) = new_blob {
            self.slots[self.cur].rows.push(Rows {
                blob: b,
                first: from,
                count: end - from,
                keep: end - from,
            });
        }
        if !self.fit(0, keep) {
            return Ok(false);
        }
        self.say("parked", end, t0, self.cur);
        Ok(true)
    }

    fn take(&mut self, keep: usize) -> usize {
        let mut out = self.slots.len();
        for i in 0..self.slots.len() {
            if i == keep {
                continue;
            }
            if self.slots[i].seq.is_empty() {
                return i;
            }
            if out == self.slots.len() || self.slots[i].stamp < self.slots[out].stamp {
                out = i;
            }
        }
        self.slots[out] = Slot::default();
        self.evictions += 1;
        out
    }

    fn enter(&mut self, i: usize, need: i64) -> Result<()> {
        let t0 = Instant::now();
        let mut have = 0i64;
        {
            let in_slot = &self.slots[i];
            let cur_slot = &self.slots[self.cur];
            for (r_in, r_cur) in in_slot.rows.iter().zip(cur_slot.rows.iter()) {
                if !Arc::ptr_eq(&r_in.blob, &r_cur.blob) {
                    break;
                }
                have = r_in.first + r_in.keep.min(r_cur.keep);
                if r_in.keep != r_cur.keep {
                    break;
                }
            }
        }
        if self.slots[self.cur].seq.is_empty() || !self.park(i)? {
            self.slots[self.cur] = Slot::default();
        }
        let rows_to_load: Vec<Rows> = self.slots[i].rows.clone();
        for r in &rows_to_load {
            let a = r.first.max(have);
            let b = (r.first + r.keep).min(need);
            if a < b {
                self.e.load_rows(&r.blob, r.first, r.count, a, b - a)?;
            }
        }
        self.cur = i;
        self.say("restored", need, t0, self.slots.len());
        Ok(())
    }

    fn branch(&mut self, at: i64) -> Result<bool> {
        let from = self.cur;
        if !self.park(self.slots.len())? {
            return Ok(false);
        }
        let to = self.take(from);
        let a = &self.slots[from];
        let at_u = at.max(0) as usize;
        let mut b = Slot {
            seq: a.seq[..at_u].to_vec(),
            prompt: a.prompt.min(at),
            marks: a.marks.iter().filter(|m| m.pos <= at).cloned().collect(),
            rows: Vec::new(),
            stamp: 0,
        };
        for r in &a.rows {
            if r.first < at {
                b.rows.push(Rows {
                    blob: Arc::clone(&r.blob),
                    first: r.first,
                    count: r.count,
                    keep: r.keep.min(at - r.first),
                });
            }
        }
        self.slots[to] = b;
        self.cur = to;
        Ok(true)
    }

    fn say(&self, what: &str, tokens: i64, t0: Instant, with: usize) {
        let h = self.held(with);
        tracing::debug!(
            what,
            tokens,
            ms = t0.elapsed().as_secs_f64() * 1000.0,
            parked = h.count,
            bytes = h.bytes,
            evictions = self.evictions,
            "conversation cache"
        );
    }
}
