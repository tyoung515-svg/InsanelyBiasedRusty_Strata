//! Pure-Rust port of `src/spec/draft_policy.cpp` — online expected-tokens/ms draft window selector.

const SHAPE: [f64; DraftPolicy::MAX_T + 1] = [0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6];
const COST_ALPHA: f64 = 0.1;
const TOK_ALPHA: f64 = 0.05;
const DECAY: f64 = 0.97;
const PRIOR_Q: [f64; DraftPolicy::BUCKETS] = [0.75, 0.88, 0.93, 0.96];
const CHAIN_PRIOR: [f64; DraftPolicy::BUCKETS] = [0.45, 0.65, 0.8, 0.9];
const PRIOR_N: f64 = 4.0;
const PROBES: f64 = 3.0;
const STALE_ROUNDS: f64 = 300.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    pub lookup: bool,
    pub t: usize,
}

impl Default for Pick {
    fn default() -> Self {
        Self { lookup: false, t: 1 }
    }
}

/// Online policy choosing between MTP/block drafts and suffix-lookup drafts.
#[derive(Debug, Clone)]
pub struct DraftPolicy {
    max_t: usize,
    margin: f64,
    cost: [f64; Self::MAX_T + 1],
    cost_n: [f64; Self::MAX_T + 1],
    mtp_tok: [f64; Self::MAX_T + 1],
    mtp_n: [f64; Self::MAX_T + 1],
    ok: [f64; Self::BUCKETS],
    bad: [f64; Self::BUCKETS],
    cok: [f64; Self::BUCKETS],
    cbad: [f64; Self::BUCKETS],
    rounds: f64,
    last: [f64; Self::MAX_T + 1],
}

impl DraftPolicy {
    pub const MAX_T: usize = 8;
    pub const BUCKETS: usize = 4;

    pub fn new(max_t: usize, margin: f64) -> Self {
        Self {
            max_t: max_t.clamp(1, Self::MAX_T),
            margin,
            cost: [0.0; Self::MAX_T + 1],
            cost_n: [0.0; Self::MAX_T + 1],
            mtp_tok: [0.0; Self::MAX_T + 1],
            mtp_n: [0.0; Self::MAX_T + 1],
            ok: [0.0; Self::BUCKETS],
            bad: [0.0; Self::BUCKETS],
            cok: [0.0; Self::BUCKETS],
            cbad: [0.0; Self::BUCKETS],
            rounds: 0.0,
            last: [0.0; Self::MAX_T + 1],
        }
    }

    pub fn with_default_margin(max_t: usize) -> Self {
        Self::new(max_t, 0.03)
    }

    fn bucket(match_len: usize) -> usize {
        if match_len < 6 {
            0
        } else if match_len < 12 {
            1
        } else if match_len < 24 {
            2
        } else {
            3
        }
    }

    pub fn lookup_rate(&self, match_len: usize) -> f64 {
        let b = Self::bucket(match_len);
        (self.ok[b] + PRIOR_N * PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + PRIOR_N)
    }

    pub fn cost_ms(&self, t: usize) -> f64 {
        let t = t.clamp(1, Self::MAX_T);
        if self.cost_n[t] > 0.0 {
            return self.cost[t];
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for u in 1..=Self::MAX_T {
            if self.cost_n[u] > 0.0 {
                let w = self.cost_n[u].min(20.0);
                num += w * self.cost[u] * SHAPE[t] / SHAPE[u];
                den += w;
            }
        }
        if den > 0.0 {
            num / den
        } else {
            SHAPE[t]
        }
    }

    fn stale(&self, t: usize) -> bool {
        self.cost_n[t] > 0.0 && self.rounds - self.last[t] > STALE_ROUNDS
    }

    fn mtp_tokens(&self, t: usize) -> f64 {
        if self.mtp_n[t] > 0.0 {
            self.mtp_tok[t]
        } else {
            1.0 + 0.7 * ((t.saturating_sub(1)) as f64)
        }
    }

    pub fn choose(&self, t_mtp: usize, lookup_k: usize, match_len: usize) -> Pick {
        let mut p = Pick {
            lookup: false,
            t: t_mtp.clamp(1, self.max_t),
        };
        if lookup_k == 0 {
            return p;
        }
        let base = self.mtp_tokens(p.t) / self.cost_ms(p.t);
        let q = self.lookup_rate(match_len);
        let mut e = 1.0;
        let mut qi = 1.0;
        let mut best = 0.0;
        let mut best_t = 0usize;
        let max_k = lookup_k.min(self.max_t - 1);
        for k in 1..=max_k {
            qi *= q;
            e += qi;
            let r = e / self.cost_ms(k + 1);
            if r > best {
                best = r;
                best_t = k + 1;
            }
        }
        let t_full = max_k + 1;
        if best_t > 0 && best > base * (1.0 + self.margin) {
            p.lookup = true;
            p.t = best_t;
            if best_t < t_full && q >= 0.85 && self.stale(t_full) {
                p.t = t_full;
            }
            return p;
        }
        if t_full > p.t && (self.cost_n[t_full] < PROBES || self.stale(t_full)) && q >= 0.85 {
            p.lookup = true;
            p.t = t_full;
        }
        p
    }

    pub fn observe(&mut self, lookup: bool, t: usize, accepted: usize, match_len: usize, round_ms: f64) {
        let t = t.clamp(1, Self::MAX_T);
        if round_ms > 0.0 {
            self.cost[t] = if self.cost_n[t] > 0.0 {
                (1.0 - COST_ALPHA) * self.cost[t] + COST_ALPHA * round_ms
            } else {
                round_ms
            };
            self.cost_n[t] += 1.0;
            self.last[t] = self.rounds;
        }
        self.rounds += 1.0;
        if lookup {
            let b = Self::bucket(match_len);
            self.ok[b] = DECAY * self.ok[b] + accepted as f64;
            self.bad[b] = DECAY * self.bad[b] + if accepted < t - 1 { 1.0 } else { 0.0 };
        } else {
            let got = accepted as f64 + 1.0;
            self.mtp_tok[t] = if self.mtp_n[t] > 0.0 {
                (1.0 - TOK_ALPHA) * self.mtp_tok[t] + TOK_ALPHA * got
            } else {
                got
            };
            self.mtp_n[t] += 1.0;
        }
    }

    pub fn chain_rate(&self, match_len: usize) -> f64 {
        let b = Self::bucket(match_len);
        (self.cok[b] + PRIOR_N * CHAIN_PRIOR[b]) / (self.cok[b] + self.cbad[b] + PRIOR_N)
    }

    pub fn chain(&self, t_mtp: usize, p_mtp: f64, k_avail: usize, match_len: usize) -> usize {
        let t_mtp = t_mtp.clamp(1, self.max_t);
        let kmax = k_avail.min(self.max_t - t_mtp);
        if kmax == 0 {
            return 0;
        }
        let e0 = self.mtp_tokens(t_mtp);
        let base = e0 / self.cost_ms(t_mtp);
        let c = self.chain_rate(match_len);
        let p_mtp = p_mtp.clamp(0.0, 1.0);
        let mut gain = 0.0;
        let mut ci = 1.0;
        let mut best = 0.0;
        let mut best_k = 0usize;
        for k in 1..=kmax {
            ci *= c;
            gain += ci;
            let r = (e0 + p_mtp * gain) / self.cost_ms(t_mtp + k);
            if r > best {
                best = r;
                best_k = k;
            }
        }
        let t_full = t_mtp + kmax;
        if best_k > 0 && best > base * (1.0 + self.margin) {
            if best_k < kmax && p_mtp * c >= 0.6 && self.stale(t_full) {
                return kmax;
            }
            return best_k;
        }
        if (self.cost_n[t_full] < PROBES || self.stale(t_full)) && p_mtp * c >= 0.6 {
            return kmax;
        }
        0
    }

    pub fn observe_chain(&mut self, t_mtp: usize, k: usize, accepted: usize, match_len: usize, round_ms: f64) {
        let t = (t_mtp + k).clamp(1, Self::MAX_T);
        if round_ms > 0.0 {
            self.cost[t] = if self.cost_n[t] > 0.0 {
                (1.0 - COST_ALPHA) * self.cost[t] + COST_ALPHA * round_ms
            } else {
                round_ms
            };
            self.cost_n[t] += 1.0;
            self.last[t] = self.rounds;
        }
        self.rounds += 1.0;
        let mtp_acc = accepted.min(t_mtp.saturating_sub(1));
        let got = mtp_acc as f64 + 1.0;
        self.mtp_tok[t_mtp] = if self.mtp_n[t_mtp] > 0.0 {
            (1.0 - TOK_ALPHA) * self.mtp_tok[t_mtp] + TOK_ALPHA * got
        } else {
            got
        };
        self.mtp_n[t_mtp] += 1.0;
        if accepted < t_mtp.saturating_sub(1) {
            return;
        }
        let b = Self::bucket(match_len);
        let ok = accepted - t_mtp.saturating_sub(1);
        self.cok[b] = DECAY * self.cok[b] + ok as f64;
        self.cbad[b] = DECAY * self.cbad[b] + if ok < k { 1.0 } else { 0.0 };
    }
}
