//! End-to-end generation session combining `Conversations`, `SuffixDrafter`, `DraftPolicy`,
//! `Guesses`, `Sampler`, and optional `TokenConstraint`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::constraint::TokenConstraint;
use crate::conversations::{CacheOptions, Conversations};
use crate::draft_policy::DraftPolicy;
use crate::engine::{PolyEngine, Result};
use crate::guesses::Guesses;
use crate::sampler::{Mt19937_64, Sampler, Sampling};
use crate::suffix_drafter::SuffixDrafter;

const BLOCK_WINDOW: usize = 4;
const COPY_MATCH: usize = 8;

/// Reason why `Session::generate` stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Length,
    Stop,
    Cancel,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Stop => "stop",
            Self::Cancel => "cancel",
        }
    }
}

/// Metrics and outcome of a single `Session::generate` call.
#[derive(Debug, Clone)]
pub struct GenerateResult {
    pub produced: i64,
    pub resume: i64,
    pub read: i64,
    pub guessed: i64,
    pub guessed_right: i64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: FinishReason,
}

/// Configuration for creating a `Session`.
pub struct SessionConfig {
    pub eos_ids: Vec<i32>,
    pub cache: CacheOptions,
    /// Minimum suffix match length for prompt-lookup drafting; 0 disables suffix lookup.
    pub lookup: usize,
    /// Initial RNG seed (overridden per request when `Sampling::seed != 0`).
    pub seed: u64,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            eos_ids: Vec::new(),
            cache: CacheOptions::default(),
            lookup: 3,
            seed: 0x5EED_57A7_A000_0001,
        }
    }
}

/// Stateful inference session wrapping a `PolyEngine` with conversation caching and speculative decoding.
pub struct Session<E: PolyEngine> {
    kept: Conversations<E>,
    eos: Vec<i32>,
    sampler: Sampler,
    rng: Mt19937_64,
    most: usize,
    look: bool,
    repeats: SuffixDrafter,
    policy: DraftPolicy,
    guesses: Guesses,
    pub asked: i64,
    pub reused: i64,
}

impl<E: PolyEngine> Session<E> {
    pub fn new(engine: E, cfg: SessionConfig) -> Self {
        let most = if cfg.lookup > 0 || engine.drafts() {
            engine.max_window().min(DraftPolicy::MAX_T).max(1)
        } else {
            1
        };
        let look = cfg.lookup > 0 && most > 1;
        let cap = engine.max_context().saturating_add(4096);
        let repeats = SuffixDrafter::new(cfg.lookup.max(3), 64, cap);
        let policy = DraftPolicy::with_default_margin(most);
        let kept = Conversations::new(engine, cfg.cache);
        Self {
            kept,
            eos: cfg.eos_ids,
            sampler: Sampler::new(),
            rng: Mt19937_64::new(cfg.seed),
            most,
            look,
            repeats,
            policy,
            guesses: Guesses::default(),
            asked: 0,
            reused: 0,
        }
    }

    pub fn conversations(&self) -> &Conversations<E> {
        &self.kept
    }

    pub fn conversations_mut(&mut self) -> &mut Conversations<E> {
        &mut self.kept
    }

    pub fn engine(&self) -> &E {
        self.kept.engine()
    }

    pub fn engine_mut(&mut self) -> &mut E {
        self.kept.engine_mut()
    }

    fn is_eos(&self, t: i32) -> bool {
        self.eos.contains(&t)
    }

    /// Resume or ingest `ids`, then generate up to `max_new` tokens using speculative window verification
    /// and optional logit constraints.
    pub fn generate<'c, F>(
        &mut self,
        ids: &[i32],
        turn_at: i64,
        max_new: i64,
        sampling: &Sampling,
        stop: &AtomicBool,
        mut constraint: Option<&mut (dyn TokenConstraint + 'c)>,
        mut on_token: F,
    ) -> Result<GenerateResult>
    where
        F: FnMut(i32),
    {
        let mut r = GenerateResult {
            produced: 0,
            resume: 0,
            read: 0,
            guessed: 0,
            guessed_right: 0,
            prompt_ms: 0.0,
            decode_ms: 0.0,
            finish: FinishReason::Length,
        };
        let n = ids.len() as i64;
        if n == 0 {
            return Ok(r);
        }

        let t0 = Instant::now();
        r.resume = self.kept.resume(ids)?;
        if self.kept.engine_mut().trim_kv(n)? > 0 {
            let _ = self.kept.engine_mut().mind_vram()?;
        }
        self.kept.turn_at(turn_at);
        self.asked += n;
        self.reused += r.resume;
        if sampling.seed != 0 {
            self.rng.seed(sampling.seed);
        }
        if let Some(c) = constraint.as_deref_mut() {
            c.reset();
        }

        // Prompt ingestion: chunk up to max_rows / next checkpoint; last token goes alone with want_logits=true.
        let mut i = r.resume;
        while i < n {
            if stop.load(Ordering::Relaxed) {
                r.finish = FinishReason::Cancel;
                break;
            }
            let last = i == n - 1;
            let max_rows = self.kept.engine().max_rows().max(1) as i64;
            let m = if last {
                1
            } else {
                let room = (n - 1 - i).min(max_rows);
                self.kept.until_checkpoint(i, room).max(1)
            };
            self.kept.before(i, last)?;
            let slice = &ids[i as usize..(i + m) as usize];
            self.kept.engine_mut().eval(slice, last)?;
            self.kept.read(slice);
            i += m;
            r.read += m;
        }
        self.kept.prompt_was(n);
        r.prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if r.finish == FinishReason::Cancel {
            return Ok(r);
        }

        let decode_t0 = Instant::now();
        let mut history: Vec<i32> = self.kept.seq().to_vec();
        if self.look {
            self.repeats.reset();
            self.repeats.append(&history);
        }

        if max_new > 0 {
            let mut w = [0i32; DraftPolicy::MAX_T];
            let mut d = [0i32; DraftPolicy::MAX_T];

            let mut t = {
                let logits = self.kept.engine().logits();
                self.sampler.pick_constrained(
                    logits,
                    sampling,
                    &history,
                    &mut self.rng,
                    constraint.as_deref_mut(),
                )
            };

            loop {
                // Show & accept `t`
                on_token(t);
                r.produced += 1;
                history.push(t);
                if self.look {
                    self.repeats.append_one(t);
                }
                if let Some(c) = constraint.as_deref_mut() {
                    c.accept_token(t);
                }
                if self.is_eos(t) {
                    r.finish = FinishReason::Stop;
                    break;
                }
                if stop.load(Ordering::Relaxed) {
                    r.finish = FinishReason::Cancel;
                    break;
                }
                if r.produced >= max_new {
                    break;
                }

                // Propose speculative guesses for what follows `t`
                let round_t0 = Instant::now();
                let room = (self.kept.engine().pos() as usize) + self.most <= self.kept.engine().max_context();
                let offered = if self.look && room {
                    self.repeats.propose(self.most - 1, &mut w[1..])
                } else {
                    0
                };
                let match_len = self.repeats.last_match();
                let widest = if match_len >= COPY_MATCH {
                    self.most
                } else {
                    self.most.min(BLOCK_WINDOW)
                };
                let k = offered.min(widest.saturating_sub(1));

                let blocks = self.kept.engine().drafts()
                    && room
                    && !(k == widest.saturating_sub(1) && self.policy.lookup_rate(match_len) >= 0.9);
                let ask = self.guesses.begin(blocks, &self.policy);

                let mut use_pick = self.policy.choose(1, k, match_len);
                if ask {
                    let mut n_d = 0usize;
                    let par = self.kept.engine().draft_parallel();
                    let d_cap = self
                        .most
                        .min(BLOCK_WINDOW.max(self.kept.engine().draft_window()))
                        .saturating_sub(1);
                    let mut from = t;
                    while n_d < d_cap && self.guesses.wants(n_d, par) {
                        let ask_t0 = Instant::now();
                        let (tok, p) = self.kept.engine_mut().draft(from, n_d)?;
                        d[n_d] = tok;
                        let ask_ms = ask_t0.elapsed().as_secs_f64() * 1000.0;
                        if !self.guesses.takes(n_d, p as f64, ask_ms, par) {
                            break;
                        }
                        from = tok;
                        n_d += 1;
                    }
                    use_pick = self.policy.choose(1 + n_d, k, match_len);
                }

                if use_pick.t <= 1 {
                    self.kept.engine_mut().eval(&[t], true)?;
                    self.kept.read(&[t]);
                    t = {
                        let logits = self.kept.engine().logits();
                        self.sampler.pick_constrained(
                            logits,
                            sampling,
                            &history,
                            &mut self.rng,
                            constraint.as_deref_mut(),
                        )
                    };
                    let rec = self.kept.engine_mut().took_record();
                    let ms = self
                        .guesses
                        .end(1, 1, round_t0.elapsed().as_secs_f64() * 1000.0, rec);
                    self.policy.observe(false, 1, 0, 0, ms);
                    continue;
                }

                w[0] = t;
                if !use_pick.lookup {
                    w[1..use_pick.t].copy_from_slice(&d[..use_pick.t - 1]);
                }
                self.kept.engine_mut().window(&w[..use_pick.t])?;

                // Verify guesses against sampled tokens
                let mut right = 0usize;
                let mut more = true;
                t = {
                    let logits = self.kept.engine().logits_of(0);
                    self.sampler.pick_constrained(
                        logits,
                        sampling,
                        &history,
                        &mut self.rng,
                        constraint.as_deref_mut(),
                    )
                };
                while right < use_pick.t - 1 && t == w[right + 1] {
                    // Accepted guess: show & advance constraint/history before sampling next slot
                    on_token(t);
                    r.produced += 1;
                    history.push(t);
                    if self.look {
                        self.repeats.append_one(t);
                    }
                    if let Some(c) = constraint.as_deref_mut() {
                        c.accept_token(t);
                    }
                    if self.is_eos(t) {
                        r.finish = FinishReason::Stop;
                        more = false;
                        break;
                    }
                    if stop.load(Ordering::Relaxed) {
                        r.finish = FinishReason::Cancel;
                        more = false;
                        break;
                    }
                    if r.produced >= max_new {
                        more = false;
                        break;
                    }
                    right += 1;
                    t = {
                        let logits = self.kept.engine().logits_of(right);
                        self.sampler.pick_constrained(
                            logits,
                            sampling,
                            &history,
                            &mut self.rng,
                            constraint.as_deref_mut(),
                        )
                    };
                }

                self.kept.engine_mut().keep(right + 1)?;
                self.kept.read(&w[..right + 1]);
                r.guessed += (use_pick.t - 1) as i64;
                r.guessed_right += right as i64 + if more { 0 } else { 1 };
                let rec = self.kept.engine_mut().took_record();
                let ms = self.guesses.end(
                    use_pick.t,
                    right + 1,
                    round_t0.elapsed().as_secs_f64() * 1000.0,
                    rec,
                );
                self.policy.observe(use_pick.lookup, use_pick.t, right, match_len, ms);
                if !more {
                    break;
                }
            }
        }

        r.decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
        Ok(r)
    }
}
