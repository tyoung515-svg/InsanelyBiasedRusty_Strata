//! Pure-Rust port of `src/poly/main.cpp::Sampler` and deterministic 64-bit Mersenne Twister (`Mt19937_64`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::constraint::TokenConstraint;

/// Standard 64-bit Mersenne Twister (MT19937-64), matching C++ `std::mt19937_64`.
#[derive(Debug, Clone)]
pub struct Mt19937_64 {
    mt: [u64; Self::NN],
    mti: usize,
}

impl Mt19937_64 {
    const NN: usize = 312;
    const MM: usize = 156;
    const MATRIX_A: u64 = 0xB502_6F5A_A966_19E9;
    const UM: u64 = 0xFFFF_FFFF_8000_0000;
    const LM: u64 = 0x0000_0000_7FFF_FFFF;

    pub fn new(seed: u64) -> Self {
        let mut rng = Self {
            mt: [0; Self::NN],
            mti: Self::NN,
        };
        rng.seed(seed);
        rng
    }

    pub fn seed(&mut self, seed: u64) {
        self.mt[0] = seed;
        for i in 1..Self::NN {
            let prev = self.mt[i - 1];
            self.mt[i] = 6364136223846793005u64
                .wrapping_mul(prev ^ (prev >> 62))
                .wrapping_add(i as u64);
        }
        self.mti = Self::NN;
    }

    pub fn next_u64(&mut self) -> u64 {
        const MAG01: [u64; 2] = [0, Mt19937_64::MATRIX_A];
        if self.mti >= Self::NN {
            for i in 0..(Self::NN - Self::MM) {
                let x = (self.mt[i] & Self::UM) | (self.mt[i + 1] & Self::LM);
                self.mt[i] = self.mt[i + Self::MM] ^ (x >> 1) ^ MAG01[(x & 1) as usize];
            }
            for i in (Self::NN - Self::MM)..(Self::NN - 1) {
                let x = (self.mt[i] & Self::UM) | (self.mt[i + 1] & Self::LM);
                self.mt[i] = self.mt[i + Self::MM - Self::NN] ^ (x >> 1) ^ MAG01[(x & 1) as usize];
            }
            let x = (self.mt[Self::NN - 1] & Self::UM) | (self.mt[0] & Self::LM);
            self.mt[Self::NN - 1] = self.mt[Self::MM - 1] ^ (x >> 1) ^ MAG01[(x & 1) as usize];
            self.mti = 0;
        }
        let mut x = self.mt[self.mti];
        self.mti += 1;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^= x >> 43;
        x
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Draw an index from non-negative weights `probs`.
    pub fn sample_discrete(&mut self, probs: &[f64]) -> usize {
        if probs.is_empty() {
            return 0;
        }
        let sum: f64 = probs.iter().copied().sum();
        if sum <= 0.0 || !sum.is_finite() {
            return 0;
        }
        let target = self.next_f64() * sum;
        let mut cum = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if target < cum {
                return i;
            }
        }
        probs.len() - 1
    }
}

/// Sampling configuration matching `src/poly/main.cpp::Sampling`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub penalty_last_n: i32,
    pub penalty_repeat: f32,
    pub penalty_freq: f32,
    pub penalty_present: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 20,
            penalty_last_n: 0,
            penalty_repeat: 1.0,
            penalty_freq: 0.0,
            penalty_present: 0.0,
            seed: 0,
        }
    }
}

impl From<&strata_protocol::SamplingParams> for Sampling {
    fn from(p: &strata_protocol::SamplingParams) -> Self {
        Self {
            temperature: p.temperature,
            top_p: p.top_p.unwrap_or(1.0),
            min_p: p.min_p.unwrap_or(0.0),
            top_k: p.top_k.unwrap_or(20),
            penalty_last_n: p.penalty_last_n,
            penalty_repeat: if p.penalty_repeat == 0.0 { 1.0 } else { p.penalty_repeat },
            penalty_freq: p.penalty_freq,
            penalty_present: p.penalty_present,
            seed: p.seed.unwrap_or(0),
        }
    }
}

/// Argmax returning the lowest token id on ties, matching `strata::poly::most_likely`.
pub fn most_likely(logits: &[f32]) -> i32 {
    if logits.is_empty() {
        return 0;
    }
    let mut best_id = 0usize;
    let mut best_val = logits[0];
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id as i32
}

#[derive(Debug, Clone, Copy)]
struct Cand {
    logit: f32,
    id: i32,
}

/// Wrapper for `BinaryHeap` so the *worst* candidate (lowest logit, or highest id on tie) sits on top.
#[derive(Debug, Clone, Copy)]
struct WorstFirst(Cand);

impl PartialEq for WorstFirst {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id && self.0.logit.to_bits() == other.0.logit.to_bits()
    }
}

impl Eq for WorstFirst {}

impl PartialOrd for WorstFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WorstFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        // Smaller logit is "greater" (closer to heap top = worst).
        // On equal logit, larger id is "greater" (closer to heap top = worst).
        match other.0.logit.total_cmp(&self.0.logit) {
            Ordering::Equal => self.0.id.cmp(&other.0.id),
            ord => ord,
        }
    }
}

/// Sampler chain: penalties -> optional TokenConstraint -> greedy / (top-k, top-p, min-p, temperature, draw).
#[derive(Default)]
pub struct Sampler {
    cand: Vec<Cand>,
    pen: Vec<f32>,
    p: Vec<f64>,
    seen: HashMap<i32, i32>,
}

impl Sampler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pick(&mut self, logits: &[f32], s: &Sampling, history: &[i32], rng: &mut Mt19937_64) -> i32 {
        self.pick_constrained(logits, s, history, rng, None)
    }

    pub fn pick_constrained<'a, 'c>(
        &mut self,
        logits: &[f32],
        s: &Sampling,
        history: &[i32],
        rng: &mut Mt19937_64,
        constraint: Option<&'a mut (dyn TokenConstraint + 'c)>,
    ) -> i32 {
        let n_vocab = logits.len();
        if n_vocab == 0 {
            return 0;
        }
        let needs_copy = Self::penalizes(s) || constraint.is_some();
        let active: &[f32] = if needs_copy {
            self.pen.clear();
            self.pen.extend_from_slice(logits);
            if Self::penalizes(s) {
                self.penalize(s, history);
            }
            if let Some(c) = constraint {
                c.mask_logits(&mut self.pen);
            }
            &self.pen
        } else {
            logits
        };

        if s.temperature <= 0.0 {
            return most_likely(active);
        }

        // Top-k min-heap breaking ties by lower token id.
        let k = if s.top_k > 0 {
            (s.top_k as usize).min(n_vocab)
        } else {
            n_vocab
        };
        let mut heap: BinaryHeap<WorstFirst> = BinaryHeap::with_capacity(k);
        for (i, &logit) in active.iter().enumerate() {
            if heap.len() == k {
                let worst = heap.peek().unwrap().0;
                if !(logit > worst.logit) {
                    continue;
                }
                heap.pop();
            }
            heap.push(WorstFirst(Cand { logit, id: i as i32 }));
        }
        self.cand.clear();
        self.cand.extend(heap.into_iter().map(|w| w.0));
        self.cand.sort_unstable_by(|a, b| match b.logit.total_cmp(&a.logit) {
            Ordering::Equal => a.id.cmp(&b.id),
            ord => ord,
        });

        if s.top_p < 1.0 {
            self.softmax();
            let mut cum = 0.0;
            let mut keep = self.cand.len();
            for (i, &prob) in self.p.iter().enumerate() {
                cum += prob;
                if cum >= s.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
            self.cand.truncate(keep);
        }
        if s.min_p > 0.0 {
            let floor = self.cand[0].logit + s.min_p.ln();
            let mut keep = 1usize;
            while keep < self.cand.len() && self.cand[keep].logit >= floor {
                keep += 1;
            }
            self.cand.truncate(keep);
        }
        for c in &mut self.cand {
            c.logit /= s.temperature;
        }
        self.softmax();
        let idx = rng.sample_discrete(&self.p);
        self.cand[idx].id
    }

    fn penalizes(s: &Sampling) -> bool {
        s.penalty_last_n != 0
            && (s.penalty_repeat != 1.0 || s.penalty_freq != 0.0 || s.penalty_present != 0.0)
    }

    fn penalize(&mut self, s: &Sampling, history: &[i32]) {
        let n = if s.penalty_last_n < 0 {
            history.len()
        } else {
            history.len().min(s.penalty_last_n as usize)
        };
        self.seen.clear();
        for &tok in &history[history.len() - n..] {
            *self.seen.entry(tok).or_insert(0) += 1;
        }
        let n_vocab = self.pen.len();
        for (&id, &count) in &self.seen {
            if id < 0 || (id as usize) >= n_vocab {
                continue;
            }
            let l = &mut self.pen[id as usize];
            *l = if *l <= 0.0 {
                *l * s.penalty_repeat
            } else {
                *l / s.penalty_repeat
            };
            *l -= (count as f32) * s.penalty_freq + s.penalty_present;
        }
    }

    fn softmax(&mut self) {
        self.p.resize(self.cand.len(), 0.0);
        if self.cand.is_empty() {
            return;
        }
        let mut mx = self.cand[0].logit;
        for c in &self.cand {
            if c.logit > mx {
                mx = c.logit;
            }
        }
        let mut sum = 0.0;
        for (i, c) in self.cand.iter().enumerate() {
            let v = if c.logit.is_finite() && mx.is_finite() {
                ((c.logit - mx) as f64).exp()
            } else {
                0.0
            };
            self.p[i] = v;
            sum += v;
        }
        if sum > 0.0 {
            for prob in &mut self.p {
                *prob /= sum;
            }
        }
    }
}
