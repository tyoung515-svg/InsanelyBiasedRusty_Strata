//! `PolyEngine` trait mirroring `strata::poly::Engine` and a deterministic `MockEngine` for tests.

use thiserror::Error;

/// Errors returned by a `PolyEngine` implementation or host orchestration.
#[derive(Debug, Error)]
pub enum HostError {
    #[error("engine error: {0}")]
    Engine(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("context limit exceeded: pos={pos}, max_context={max_context}")]
    ContextExceeded { pos: i64, max_context: usize },
}

pub type Result<T> = std::result::Result<T, HostError>;

/// Host-side abstraction over `strata::poly::Engine`.
pub trait PolyEngine {
    fn reset(&mut self) -> Result<()>;
    fn n_vocab(&self) -> usize;
    fn n_embd(&self) -> usize;
    fn max_context(&self) -> usize;
    fn pos(&self) -> i64;
    fn max_rows(&self) -> usize;

    fn eval(&mut self, tokens: &[i32], want_logits: bool) -> Result<()>;
    fn logits(&self) -> &[f32];

    fn max_window(&self) -> usize;
    fn window(&mut self, tokens: &[i32]) -> Result<()>;
    fn logits_of(&self, i: usize) -> &[f32];
    fn keep(&mut self, n: usize) -> Result<()>;

    fn drafts(&self) -> bool;
    fn draft_window(&self) -> usize;
    fn draft_parallel(&self) -> bool;
    fn draft(&mut self, token: i32, i: usize) -> Result<(i32, f32)>;

    fn took_record(&mut self) -> bool;

    fn state_bytes(&self) -> usize;
    fn row_bytes(&self) -> usize;
    fn save_state(&mut self, dst: &mut [u8]) -> Result<()>;
    fn load_state(&mut self, src: &[u8], pos: i64) -> Result<()>;
    fn save_rows(&mut self, first: i64, n: i64, dst: &mut [u8]) -> Result<()>;
    fn load_rows(&mut self, src: &[u8], from: i64, count: i64, first: i64, n: i64) -> Result<()>;

    fn trim_kv(&mut self, end: i64) -> Result<usize>;
    fn mind_vram(&mut self) -> Result<bool>;
}

/// Deterministic in-memory mock engine for unit testing `Conversations`, `Session`, and constraints.
pub struct MockEngine {
    n_vocab: usize,
    n_embd: usize,
    max_context: usize,
    max_rows: usize,
    max_window: usize,
    state_bytes: usize,
    row_bytes: usize,
    drafts_enabled: bool,
    draft_window: usize,
    draft_parallel: bool,
    draft_prob: f32,

    seq: Vec<i32>,
    kv_rows: Vec<Vec<u8>>,
    recurrent_state: Vec<u8>,
    logits: Vec<f32>,
    window_logits: Vec<Vec<f32>>,
    window_tokens: Vec<i32>,
    recorded: bool,

    /// Optional scripted next-token callback: given `(seq_so_far)` returns desired next token id.
    next_token_fn: Option<Box<dyn Fn(&[i32]) -> i32 + Send + Sync>>,
    /// Optional scripted draft callback: given `(token, i, pos)` returns `(draft_token, prob)`.
    draft_fn: Option<Box<dyn Fn(i32, usize, i64) -> (i32, f32) + Send + Sync>>,

    // Call counters for test assertions
    pub reset_calls: usize,
    pub eval_calls: usize,
    pub window_calls: usize,
    pub keep_calls: usize,
    pub draft_calls: usize,
    pub save_state_calls: usize,
    pub load_state_calls: usize,
    pub save_rows_calls: usize,
    pub load_rows_calls: usize,
    pub trim_kv_calls: usize,
    pub mind_vram_calls: usize,
}

impl MockEngine {
    pub fn new(n_vocab: usize, max_context: usize) -> Self {
        let state_bytes = 32;
        let row_bytes = 16;
        Self {
            n_vocab,
            n_embd: 64,
            max_context,
            max_rows: 16,
            max_window: 8,
            state_bytes,
            row_bytes,
            drafts_enabled: false,
            draft_window: 4,
            draft_parallel: false,
            draft_prob: 0.9,
            seq: Vec::new(),
            kv_rows: Vec::new(),
            recurrent_state: vec![0u8; state_bytes],
            logits: vec![0.0; n_vocab],
            window_logits: Vec::new(),
            window_tokens: Vec::new(),
            recorded: false,
            next_token_fn: None,
            draft_fn: None,
            reset_calls: 0,
            eval_calls: 0,
            window_calls: 0,
            keep_calls: 0,
            draft_calls: 0,
            save_state_calls: 0,
            load_state_calls: 0,
            save_rows_calls: 0,
            load_rows_calls: 0,
            trim_kv_calls: 0,
            mind_vram_calls: 0,
        }
    }

    pub fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = max_rows.max(1);
        self
    }

    pub fn with_max_window(mut self, max_window: usize) -> Self {
        self.max_window = max_window.max(1);
        self
    }

    pub fn with_state_and_row_bytes(mut self, state_bytes: usize, row_bytes: usize) -> Self {
        self.state_bytes = state_bytes;
        self.row_bytes = row_bytes;
        self.recurrent_state = vec![0u8; state_bytes];
        self
    }

    pub fn with_drafts(mut self, enabled: bool, window: usize, parallel: bool, prob: f32) -> Self {
        self.drafts_enabled = enabled;
        self.draft_window = window.max(1);
        self.draft_parallel = parallel;
        self.draft_prob = prob;
        self
    }

    pub fn with_next_token_fn<F>(mut self, f: F) -> Self
    where
        F: Fn(&[i32]) -> i32 + Send + Sync + 'static,
    {
        self.next_token_fn = Some(Box::new(f));
        self
    }

    pub fn with_draft_fn<F>(mut self, f: F) -> Self
    where
        F: Fn(i32, usize, i64) -> (i32, f32) + Send + Sync + 'static,
    {
        self.draft_fn = Some(Box::new(f));
        self
    }

    pub fn seq(&self) -> &[i32] {
        &self.seq
    }

    pub fn kv_row(&self, pos: usize) -> Option<&[u8]> {
        self.kv_rows.get(pos).map(|v| v.as_slice())
    }

    fn make_row(&self, pos: usize, token: i32) -> Vec<u8> {
        let mut row = vec![0u8; self.row_bytes];
        let mut h = (pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (token as u32 as u64);
        for b in &mut row {
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(1);
            *b = (h >> 56) as u8;
        }
        row
    }

    fn update_recurrent_state(&mut self) {
        let mut h = 0x1469_5981_0393_4665u64;
        for &t in &self.seq {
            h ^= t as u32 as u64;
            h = h.wrapping_mul(0x1099_5116_2821_1u64 | 1);
        }
        for (idx, b) in self.recurrent_state.iter_mut().enumerate() {
            *b = ((h.rotate_left((idx * 7) as u32)) & 0xFF) as u8;
        }
    }

    fn compute_logits_for(&self, prefix: &[i32]) -> Vec<f32> {
        let mut out = vec![-1.0f32; self.n_vocab];
        if self.n_vocab == 0 {
            return out;
        }
        let target = if let Some(ref f) = self.next_token_fn {
            f(prefix)
        } else {
            let last = prefix.last().copied().unwrap_or(0);
            ((last as usize + 1) % self.n_vocab) as i32
        };
        if target >= 0 && (target as usize) < self.n_vocab {
            out[target as usize] = 10.0;
        }
        out
    }
}

impl PolyEngine for MockEngine {
    fn reset(&mut self) -> Result<()> {
        self.reset_calls += 1;
        self.seq.clear();
        self.kv_rows.clear();
        self.recurrent_state.fill(0);
        self.logits.fill(0.0);
        self.window_logits.clear();
        self.window_tokens.clear();
        Ok(())
    }

    fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    fn n_embd(&self) -> usize {
        self.n_embd
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn pos(&self) -> i64 {
        self.seq.len() as i64
    }

    fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn eval(&mut self, tokens: &[i32], want_logits: bool) -> Result<()> {
        self.eval_calls += 1;
        if self.seq.len() + tokens.len() > self.max_context {
            return Err(HostError::ContextExceeded {
                pos: (self.seq.len() + tokens.len()) as i64,
                max_context: self.max_context,
            });
        }
        for &tok in tokens {
            let p = self.seq.len();
            self.seq.push(tok);
            let row = self.make_row(p, tok);
            if p < self.kv_rows.len() {
                self.kv_rows[p] = row;
            } else {
                self.kv_rows.push(row);
            }
        }
        self.update_recurrent_state();
        if want_logits {
            self.logits = self.compute_logits_for(&self.seq);
        }
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        &self.logits
    }

    fn max_window(&self) -> usize {
        self.max_window
    }

    fn window(&mut self, tokens: &[i32]) -> Result<()> {
        self.window_calls += 1;
        if tokens.is_empty() || tokens.len() > self.max_window {
            return Err(HostError::InvalidArgument(format!(
                "window size {} out of bounds (max {})",
                tokens.len(),
                self.max_window
            )));
        }
        if self.seq.len() + tokens.len() > self.max_context {
            return Err(HostError::ContextExceeded {
                pos: (self.seq.len() + tokens.len()) as i64,
                max_context: self.max_context,
            });
        }
        self.window_tokens.clear();
        self.window_tokens.extend_from_slice(tokens);
        self.window_logits.clear();

        let mut prefix = self.seq.clone();
        for &tok in tokens {
            prefix.push(tok);
            self.window_logits.push(self.compute_logits_for(&prefix));
        }
        Ok(())
    }

    fn logits_of(&self, i: usize) -> &[f32] {
        &self.window_logits[i]
    }

    fn keep(&mut self, n: usize) -> Result<()> {
        self.keep_calls += 1;
        if n == 0 || n > self.window_tokens.len() {
            return Err(HostError::InvalidArgument(format!(
                "keep({n}) out of bounds for window len {}",
                self.window_tokens.len()
            )));
        }
        let kept: Vec<i32> = self.window_tokens[..n].to_vec();
        for tok in kept {
            let p = self.seq.len();
            self.seq.push(tok);
            let row = self.make_row(p, tok);
            if p < self.kv_rows.len() {
                self.kv_rows[p] = row;
            } else {
                self.kv_rows.push(row);
            }
        }
        self.update_recurrent_state();
        self.logits = self.window_logits[n - 1].clone();
        self.window_tokens.clear();
        Ok(())
    }

    fn drafts(&self) -> bool {
        self.drafts_enabled
    }

    fn draft_window(&self) -> usize {
        self.draft_window
    }

    fn draft_parallel(&self) -> bool {
        self.draft_parallel
    }

    fn draft(&mut self, token: i32, i: usize) -> Result<(i32, f32)> {
        self.draft_calls += 1;
        if let Some(ref f) = self.draft_fn {
            return Ok(f(token, i, self.pos()));
        }
        let next = if self.n_vocab > 0 {
            ((token as usize + 1) % self.n_vocab) as i32
        } else {
            0
        };
        Ok((next, self.draft_prob))
    }

    fn took_record(&mut self) -> bool {
        std::mem::replace(&mut self.recorded, false)
    }

    fn state_bytes(&self) -> usize {
        self.state_bytes
    }

    fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    fn save_state(&mut self, dst: &mut [u8]) -> Result<()> {
        self.save_state_calls += 1;
        if dst.len() < self.state_bytes {
            return Err(HostError::InvalidArgument("save_state buffer too small".into()));
        }
        dst[..self.state_bytes].copy_from_slice(&self.recurrent_state);
        Ok(())
    }

    fn load_state(&mut self, src: &[u8], pos: i64) -> Result<()> {
        self.load_state_calls += 1;
        if src.len() < self.state_bytes {
            return Err(HostError::InvalidArgument("load_state buffer too small".into()));
        }
        self.recurrent_state.copy_from_slice(&src[..self.state_bytes]);
        let p = pos.max(0) as usize;
        if self.seq.len() > p {
            self.seq.truncate(p);
        } else if self.seq.len() < p {
            self.seq.resize(p, 0);
        }
        Ok(())
    }

    fn save_rows(&mut self, first: i64, n: i64, dst: &mut [u8]) -> Result<()> {
        self.save_rows_calls += 1;
        let first = first.max(0) as usize;
        let n = n.max(0) as usize;
        let needed = n * self.row_bytes;
        if dst.len() < needed {
            return Err(HostError::InvalidArgument("save_rows buffer too small".into()));
        }
        for i in 0..n {
            let off = i * self.row_bytes;
            if let Some(row) = self.kv_rows.get(first + i) {
                dst[off..off + self.row_bytes].copy_from_slice(row);
            } else {
                dst[off..off + self.row_bytes].fill(0);
            }
        }
        Ok(())
    }

    fn load_rows(&mut self, src: &[u8], from: i64, count: i64, first: i64, n: i64) -> Result<()> {
        self.load_rows_calls += 1;
        if first < from || first + n > from + count {
            return Err(HostError::InvalidArgument("load_rows range out of bounds".into()));
        }
        let need_end = (first + n).max(0) as usize;
        if self.kv_rows.len() < need_end {
            self.kv_rows.resize_with(need_end, || vec![0u8; self.row_bytes]);
        }
        for i in 0..(n.max(0) as usize) {
            let src_idx = ((first - from) as usize + i) * self.row_bytes;
            let dst_row = first as usize + i;
            self.kv_rows[dst_row].copy_from_slice(&src[src_idx..src_idx + self.row_bytes]);
        }
        Ok(())
    }

    fn trim_kv(&mut self, _end: i64) -> Result<usize> {
        self.trim_kv_calls += 1;
        Ok(0)
    }

    fn mind_vram(&mut self) -> Result<bool> {
        self.mind_vram_calls += 1;
        Ok(false)
    }
}
