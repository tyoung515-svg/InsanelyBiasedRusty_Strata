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
        if self.seen[1] < 16 {
            return true;
        }
        if self.seen[0] < 4 {
            return false;
        }
        let with = self.tokens[1] * self.ms[0];
        let without = self.tokens[0] * self.ms[1];
        self.pays = with >= without;
        let period = if !self.pays {
            8
        } else if with > 1.1 * without {
            96
        } else {
            24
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
    asked_at: i64,
    measured: bool,
    blocks: bool,
    asked: usize,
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
            asked_at: 0,
            measured: false,
            blocks: false,
            asked: 0,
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
        if !parallel || n == 0 {
            self.ask_ms = if self.fresh(self.asked_at) {
                self.ask_ms + 0.1 * (ms.min(2.0 * self.ask_ms) - self.ask_ms)
            } else {
                ms
            };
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

    pub fn end(&mut self, t: usize, wrote: usize, mut ms: f64, recorded: bool) -> f64 {
        if recorded {
            return 0.0;
        }
        let t = t.clamp(1, DraftPolicy::MAX_T);
        if self.knows(t) {
            ms = ms.min(2.0 * self.ms[t]);
        }
        self.ms[t] = if self.knows(t) {
            self.ms[t] + 0.1 * (ms - self.ms[t])
        } else {
            ms
        };
        self.at[t] = self.round;
        self.measured = true;
        if self.blocks {
            self.gate.saw(self.asked > 0, wrote, ms);
        }
        ms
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
