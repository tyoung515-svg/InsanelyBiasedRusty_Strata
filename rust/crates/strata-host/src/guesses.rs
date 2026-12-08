//! Pure-Rust port of `src/poly/guesses.hpp` — adaptive block-drafter gating and window sizing.

use crate::draft_policy::DraftPolicy;

/// Decides whether asking the draft block pays off overall compared to single-token decoding.
#[derive(Debug, Clone)]
pub struct Gate {
    pub tokens: [f64; 2],
    pub ms: [f64; 2],
    pub seen: [i32; 2],
    pub rounds: i64,
    pub pays: bool,
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            tokens: [0.0; 2],
            ms: [0.0; 2],
            seen: [0; 2],
            rounds: 0,
            pays: true,
        }
    }
}

impl Gate {
    pub fn ask(&mut self) -> bool {
        self.rounds += 1;
        if self.seen[1] < 24 {
            return true;
        }
        if self.seen[0] < 2 {
            return false;
        }
        let with = self.tokens[1] * self.ms[0];
        let without = self.tokens[0] * self.ms[1];
        self.pays = if self.pays {
            with >= 0.90 * without
        } else {
            with >= without
        };
        let period = if !self.pays {
            4
        } else if with > 1.05 * without {
            96
        } else {
            32
        };
        if self.rounds % period == 0 {
            !self.pays
        } else {
            self.pays
        }
    }

    pub fn saw(&mut self, asked: bool, n: usize, round_ms: f64) {
        let idx = usize::from(asked);
        self.seen[idx] += 1;
        if self.seen[idx] <= 8 && asked {
            return;
        }
        let keep = if asked == self.pays { 0.97 } else { 0.7 };
        self.tokens[idx] = self.tokens[idx] * keep + n as f64;
        self.ms[idx] = self.ms[idx] * keep + round_ms;
    }
}

/// Per-round decision controller for asking the draft block and accepting its guesses into a window.
#[derive(Debug, Clone)]
pub struct Guesses {
    pub gate: Gate,
    round: i64,
    ms: [f64; DraftPolicy::MAX_T + 1],
    at: [i64; DraftPolicy::MAX_T + 1],
    ask_ms: f64,
    prev_ask_ms: f64,
    asked_at: i64,
    prev_asked_at: i64,
    measured: bool,
    blocks: bool,
    asked: usize,
    round_ask_ms: f64,
    one: f64,
    more: f64,
    sure: f64,
    tokens: f64,
}

impl Default for Guesses {
    fn default() -> Self {
        Self {
            gate: Gate::default(),
            round: 0,
            ms: [0.0; DraftPolicy::MAX_T + 1],
            at: [0; DraftPolicy::MAX_T + 1],
            ask_ms: 0.0,
            prev_ask_ms: 0.0,
            asked_at: 0,
            prev_asked_at: 0,
            measured: false,
            blocks: false,
            asked: 0,
            round_ask_ms: 0.0,
            one: 1.0,
            more: Self::UNMEASURED,
            sure: 1.0,
            tokens: 1.0,
        }
    }
}

impl Guesses {
    pub const FRESH: i64 = 32;
    pub const UNMEASURED: f64 = 0.35;

    pub fn begin(&mut self, blocks: bool, policy: &DraftPolicy) -> bool {
        self.round += 1;
        self.blocks = blocks;
        self.asked = 0;
        self.round_ask_ms = 0.0;
        self.prev_ask_ms = self.ask_ms;
        self.prev_asked_at = self.asked_at;
        self.sure = 1.0;
        self.tokens = 1.0;
        self.one = if self.at[1] != 0 {
            self.ms[1]
        } else {
            policy.cost_ms(1)
        };
        blocks && self.gate.ask()
    }

    pub fn wants(&mut self, n: usize, parallel: bool) -> bool {
        let to = n + 2;
        self.more = if self.knows(to) {
            ((self.ms[to] - self.round_ms(to - 1)) / self.one).clamp(0.2, 0.8)
        } else {
            Self::UNMEASURED
        };
        let ask = if parallel && n > 0 {
            0.0
        } else if self.measured && self.fresh(self.asked_at) {
            self.ask_ms
        } else {
            0.0
        };
        self.sure * self.round_ms(to - 1) > self.tokens * (self.more * self.one + ask)
    }

    pub fn takes(&mut self, n: usize, p: f64, ms: f64, parallel: bool) -> bool {
        self.round_ask_ms += ms;
        if ms > 0.0 && (!parallel || n == 0) {
            self.ask_ms = if self.fresh(self.asked_at) {
                self.ask_ms + 0.1 * (ms.min(2.0 * self.ask_ms) - self.ask_ms)
            } else {
                ms
            };
            self.asked_at = self.round;
        } else if ms == 0.0 && self.asked_at != 0 {
            self.asked_at = self.round;
        }
        self.asked += 1;
        self.sure *= p;
        if self.sure * self.round_ms(n + 1) <= self.tokens * self.more * self.one {
            return false;
        }
        self.tokens += self.sure;
        true
    }

    pub fn end(&mut self, t: usize, wrote: usize, ms: f64, recorded: bool) -> f64 {
        if recorded {
            self.ask_ms = self.prev_ask_ms;
            self.asked_at = self.prev_asked_at;
            return 0.0;
        }
        let t = t.clamp(1, DraftPolicy::MAX_T);
        // ms_[t] tracks verify time without draft time so asking does not double-count in wants()
        let vms = (ms - self.round_ask_ms).max(0.0);
        let sample = if self.knows(t) {
            vms.min(2.0 * self.ms[t])
        } else {
            vms
        };
        self.ms[t] = if self.knows(t) {
            self.ms[t] + 0.1 * (sample - self.ms[t])
        } else {
            sample
        };
        self.at[t] = self.round;
        self.measured = true;
        let ask_cap = if self.asked > 0 && self.fresh(self.asked_at) {
            self.round_ask_ms.min(2.0 * self.ask_ms * self.asked as f64)
        } else {
            self.round_ask_ms
        };
        let seen_ms = sample + ask_cap;
        if self.blocks {
            self.gate.saw(self.asked > 0, wrote, seen_ms);
        }
        seen_ms
    }

    pub fn ask_ms(&self) -> f64 {
        self.ask_ms
    }

    pub fn asked_at(&self) -> i64 {
        self.asked_at
    }

    pub fn verify_ms(&self, t: usize) -> f64 {
        self.ms[t.min(DraftPolicy::MAX_T)]
    }

    fn fresh(&self, at: i64) -> bool {
        at != 0 && self.round - at <= Self::FRESH
    }

    fn knows(&self, t: usize) -> bool {
        t <= DraftPolicy::MAX_T && self.fresh(self.at[t])
    }

    fn round_ms(&self, t: usize) -> f64 {
        if t <= 1 {
            self.one
        } else if self.knows(t) {
            self.ms[t]
        } else {
            self.round_ms(t - 1) + Self::UNMEASURED * self.one
        }
    }
}
