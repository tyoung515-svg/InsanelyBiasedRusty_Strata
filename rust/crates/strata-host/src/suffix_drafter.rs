//! Pure-Rust port of `src/spec/suffix_drafter.cpp` — O(1)-append trigram suffix lookup drafter.

#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    pos: [u32; SuffixDrafter::WAYS],
    n: u8,
}

/// Suffix-lookup drafter (no weights, no GPU).
pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    hist: Vec<i32>,
    table: Vec<Slot>,
    mask: usize,
    last_match: usize,
}

impl SuffixDrafter {
    pub const WAYS: usize = 4;

    pub fn new(min_match: usize, max_match: usize, capacity_tokens: usize) -> Self {
        let min_m = min_match.max(3);
        let max_m = max_match.max(min_m);
        let mut cap = 1usize;
        while cap < capacity_tokens.saturating_mul(2) {
            cap <<= 1;
        }
        Self {
            min_match: min_m,
            max_match: max_m,
            hist: Vec::with_capacity(capacity_tokens),
            table: vec![Slot::default(); cap],
            mask: cap - 1,
            last_match: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        self.table.fill(Slot::default());
        self.last_match = 0;
    }

    #[inline]
    fn key_at(&self, end: usize) -> u64 {
        let a = self.hist[end - 2] as u32 as u64;
        let b = self.hist[end - 1] as u32 as u64;
        let c = self.hist[end] as u32 as u64;
        mix(a.wrapping_mul(0x9E3779B97F4A7C15) ^ mix(b.wrapping_add(0x632BE59BD9B4E019)) ^ (c << 1)) | 1
    }

    fn find_slot_index(&mut self, key: u64, insert: bool) -> Option<usize> {
        let mut i = (key as usize) & self.mask;
        for _ in 0..=self.mask {
            let s = &mut self.table[i];
            if s.key == key {
                return Some(i);
            }
            if s.key == 0 {
                if !insert {
                    return None;
                }
                s.key = key;
                return Some(i);
            }
            i = (i + 1) & self.mask;
        }
        None
    }

    fn find_slot_const(&self, key: u64) -> Option<&Slot> {
        let mut i = (key as usize) & self.mask;
        for _ in 0..=self.mask {
            let s = &self.table[i];
            if s.key == key {
                return Some(s);
            }
            if s.key == 0 {
                return None;
            }
            i = (i + 1) & self.mask;
        }
        None
    }

    pub fn append(&mut self, tokens: &[i32]) {
        for &tok in tokens {
            self.hist.push(tok);
            let end = self.hist.len() - 1;
            if end < 2 {
                continue;
            }
            let key = self.key_at(end);
            if let Some(idx) = self.find_slot_index(key, true) {
                let s = &mut self.table[idx];
                for w in (1..Self::WAYS).rev() {
                    s.pos[w] = s.pos[w - 1];
                }
                s.pos[0] = end as u32;
                if (s.n as usize) < Self::WAYS {
                    s.n += 1;
                }
            }
        }
    }

    pub fn append_one(&mut self, token: i32) {
        self.append(&[token]);
    }

    /// Write up to `max_k` proposed next tokens into `out`; returns how many were written.
    pub fn propose(&mut self, max_k: usize, out: &mut [i32]) -> usize {
        self.last_match = 0;
        let n = self.hist.len();
        let max_k = max_k.min(out.len());
        if n < 4 || max_k == 0 {
            return 0;
        }
        let cur = n - 1;
        let key = self.key_at(cur);
        let slot = match self.find_slot_const(key) {
            Some(s) => *s,
            None => return 0,
        };
        let mut best_end = 0usize;
        let mut best_len = 0usize;
        for w in 0..(slot.n as usize) {
            let p = slot.pos[w] as usize;
            if p >= cur {
                continue;
            }
            let mut len = 0usize;
            while len < self.max_match && len <= p && self.hist[p - len] == self.hist[cur - len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_end = p;
            }
        }
        if best_len < self.min_match {
            return 0;
        }
        self.last_match = best_len;
        let mut k = 0usize;
        for q in (best_end + 1)..=cur {
            if k >= max_k {
                break;
            }
            out[k] = self.hist[q];
            k += 1;
        }
        k
    }

    /// As `propose()`, for the history temporarily followed by `extra`.
    pub fn propose_after(&mut self, extra: &[i32], max_k: usize, out: &mut [i32]) -> usize {
        if extra.is_empty() {
            return self.propose(max_k, out);
        }
        let n0 = self.hist.len();
        self.hist.extend_from_slice(extra);
        let k = self.propose(max_k, out);
        self.hist.truncate(n0);
        k
    }

    pub fn last_match(&self) -> usize {
        self.last_match
    }

    pub fn len(&self) -> usize {
        self.hist.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hist.is_empty()
    }

    pub fn history(&self) -> &[i32] {
        &self.hist
    }
}
