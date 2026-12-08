//! Token-level logit constraints (e.g. allowed token set, incremental JSON object grammar).

use std::collections::HashSet;

/// Constraint applied to logits immediately before sampling.
pub trait TokenConstraint {
    /// Mask disallowed tokens by setting their logit to `f32::NEG_INFINITY`.
    fn mask_logits(&mut self, logits: &mut [f32]);
    /// Advance internal state after `id` is sampled / accepted.
    fn accept_token(&mut self, id: i32);
    /// Reset internal state for a new generation.
    fn reset(&mut self);
}

/// Simple constraint that permits only a fixed set of token IDs.
#[derive(Debug, Clone)]
pub struct AllowedSetConstraint {
    allowed: HashSet<i32>,
}

impl AllowedSetConstraint {
    pub fn new<I: IntoIterator<Item = i32>>(ids: I) -> Self {
        Self {
            allowed: ids.into_iter().collect(),
        }
    }

    pub fn is_allowed(&self, id: i32) -> bool {
        self.allowed.contains(&id)
    }
}

impl TokenConstraint for AllowedSetConstraint {
    fn mask_logits(&mut self, logits: &mut [f32]) {
        for (idx, logit) in logits.iter_mut().enumerate() {
            if !self.allowed.contains(&(idx as i32)) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    fn accept_token(&mut self, _id: i32) {}

    fn reset(&mut self) {}
}

// ---- Incremental JSON Object Constraint ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonPhase {
    /// Expecting top-level `{` (after optional whitespace).
    Start,
    /// Inside `{ ... }`, expecting a key `"` or `}` (if empty).
    ObjectKeyOrEnd,
    /// Inside `{ ..., `, expecting a key `"` (no trailing comma).
    ObjectKey,
    /// After object key string, expecting `:`.
    ObjectColon,
    /// Expecting any JSON value (`"`, `{`, `[`, number, `true`, `false`, `null`).
    Value,
    /// Inside `[ ... ]`, expecting any JSON value or `]` (if empty).
    ArrayValueOrEnd,
    /// After a value inside an object or array, expecting `,` or `}`/`]`.
    AfterValue,
    /// Inside a JSON string (regular character or `"` or `\`).
    InString { is_key: bool },
    /// Inside a JSON string right after `\`.
    InStringEscape { is_key: bool },
    /// Inside `\uXXXX` hex escape (remaining hex digits: 1..=4).
    InStringUnicode { is_key: bool, rem: u8 },
    /// Inside a literal (`true`, `false`, `null`): target bytes & next index.
    InLiteral { target: &'static [u8], pos: u8 },
    /// Inside a JSON number.
    InNumber(NumState),
    /// Top-level JSON object is complete; only whitespace (or EOS) allowed.
    Complete,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    AfterMinus,
    Zero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct JsonParserState {
    phase: JsonPhase,
    stack: Vec<Container>,
}

impl JsonParserState {
    fn new() -> Self {
        Self {
            phase: JsonPhase::Start,
            stack: Vec::new(),
        }
    }

    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.phase = JsonPhase::Complete;
        } else {
            self.phase = JsonPhase::AfterValue;
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        match self.phase {
            JsonPhase::Start => {
                if Self::is_ws(b) {
                    true
                } else if b == b'{' {
                    self.stack.push(Container::Object);
                    self.phase = JsonPhase::ObjectKeyOrEnd;
                    true
                } else {
                    false
                }
            }
            JsonPhase::ObjectKeyOrEnd => {
                if Self::is_ws(b) {
                    true
                } else if b == b'"' {
                    self.phase = JsonPhase::InString { is_key: true };
                    true
                } else if b == b'}' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    false
                }
            }
            JsonPhase::ObjectKey => {
                if Self::is_ws(b) {
                    true
                } else if b == b'"' {
                    self.phase = JsonPhase::InString { is_key: true };
                    true
                } else {
                    false
                }
            }
            JsonPhase::ObjectColon => {
                if Self::is_ws(b) {
                    true
                } else if b == b':' {
                    self.phase = JsonPhase::Value;
                    true
                } else {
                    false
                }
            }
            JsonPhase::ArrayValueOrEnd => {
                if Self::is_ws(b) {
                    true
                } else if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    self.phase = JsonPhase::Value;
                    self.step_byte(b)
                }
            }
            JsonPhase::Value => {
                if Self::is_ws(b) {
                    true
                } else {
                    match b {
                        b'"' => {
                            self.phase = JsonPhase::InString { is_key: false };
                            true
                        }
                        b'{' => {
                            self.stack.push(Container::Object);
                            self.phase = JsonPhase::ObjectKeyOrEnd;
                            true
                        }
                        b'[' => {
                            self.stack.push(Container::Array);
                            self.phase = JsonPhase::ArrayValueOrEnd;
                            true
                        }
                        b't' => {
                            self.phase = JsonPhase::InLiteral {
                                target: b"true",
                                pos: 1,
                            };
                            true
                        }
                        b'f' => {
                            self.phase = JsonPhase::InLiteral {
                                target: b"false",
                                pos: 1,
                            };
                            true
                        }
                        b'n' => {
                            self.phase = JsonPhase::InLiteral {
                                target: b"null",
                                pos: 1,
                            };
                            true
                        }
                        b'-' => {
                            self.phase = JsonPhase::InNumber(NumState::AfterMinus);
                            true
                        }
                        b'0' => {
                            self.phase = JsonPhase::InNumber(NumState::Zero);
                            true
                        }
                        b'1'..=b'9' => {
                            self.phase = JsonPhase::InNumber(NumState::IntDigits);
                            true
                        }
                        _ => false,
                    }
                }
            }
            JsonPhase::AfterValue => {
                if Self::is_ws(b) {
                    true
                } else {
                    match self.stack.last().copied() {
                        Some(Container::Object) => match b {
                            b',' => {
                                self.phase = JsonPhase::ObjectKey;
                                true
                            }
                            b'}' => {
                                self.stack.pop();
                                self.finish_value();
                                true
                            }
                            _ => false,
                        },
                        Some(Container::Array) => match b {
                            b',' => {
                                self.phase = JsonPhase::Value;
                                true
                            }
                            b']' => {
                                self.stack.pop();
                                self.finish_value();
                                true
                            }
                            _ => false,
                        },
                        None => false,
                    }
                }
            }
            JsonPhase::InString { is_key } => {
                if b < 0x20 {
                    false
                } else if b == b'"' {
                    if is_key {
                        self.phase = JsonPhase::ObjectColon;
                    } else {
                        self.finish_value();
                    }
                    true
                } else if b == b'\\' {
                    self.phase = JsonPhase::InStringEscape { is_key };
                    true
                } else {
                    true
                }
            }
            JsonPhase::InStringEscape { is_key } => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.phase = JsonPhase::InString { is_key };
                    true
                }
                b'u' => {
                    self.phase = JsonPhase::InStringUnicode { is_key, rem: 4 };
                    true
                }
                _ => false,
            },
            JsonPhase::InStringUnicode { is_key, rem } => {
                if b.is_ascii_hexdigit() {
                    if rem <= 1 {
                        self.phase = JsonPhase::InString { is_key };
                    } else {
                        self.phase = JsonPhase::InStringUnicode {
                            is_key,
                            rem: rem - 1,
                        };
                    }
                    true
                } else {
                    false
                }
            }
            JsonPhase::InLiteral { target, pos } => {
                let idx = pos as usize;
                if idx < target.len() && b == target[idx] {
                    if idx + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.phase = JsonPhase::InLiteral {
                            target,
                            pos: pos + 1,
                        };
                    }
                    true
                } else {
                    false
                }
            }
            JsonPhase::InNumber(ns) => {
                match ns {
                    NumState::AfterMinus => match b {
                        b'0' => {
                            self.phase = JsonPhase::InNumber(NumState::Zero);
                            true
                        }
                        b'1'..=b'9' => {
                            self.phase = JsonPhase::InNumber(NumState::IntDigits);
                            true
                        }
                        _ => false,
                    },
                    NumState::Zero => match b {
                        b'.' => {
                            self.phase = JsonPhase::InNumber(NumState::AfterDot);
                            true
                        }
                        b'e' | b'E' => {
                            self.phase = JsonPhase::InNumber(NumState::AfterExp);
                            true
                        }
                        _ => {
                            // End of number: re-dispatch delimiter byte in AfterValue/Complete
                            self.finish_value();
                            self.step_byte(b)
                        }
                    },
                    NumState::IntDigits => match b {
                        b'0'..=b'9' => true,
                        b'.' => {
                            self.phase = JsonPhase::InNumber(NumState::AfterDot);
                            true
                        }
                        b'e' | b'E' => {
                            self.phase = JsonPhase::InNumber(NumState::AfterExp);
                            true
                        }
                        _ => {
                            self.finish_value();
                            self.step_byte(b)
                        }
                    },
                    NumState::AfterDot => match b {
                        b'0'..=b'9' => {
                            self.phase = JsonPhase::InNumber(NumState::FracDigits);
                            true
                        }
                        _ => false,
                    },
                    NumState::FracDigits => match b {
                        b'0'..=b'9' => true,
                        b'e' | b'E' => {
                            self.phase = JsonPhase::InNumber(NumState::AfterExp);
                            true
                        }
                        _ => {
                            self.finish_value();
                            self.step_byte(b)
                        }
                    },
                    NumState::AfterExp => match b {
                        b'+' | b'-' => {
                            self.phase = JsonPhase::InNumber(NumState::AfterExpSign);
                            true
                        }
                        b'0'..=b'9' => {
                            self.phase = JsonPhase::InNumber(NumState::ExpDigits);
                            true
                        }
                        _ => false,
                    },
                    NumState::AfterExpSign => match b {
                        b'0'..=b'9' => {
                            self.phase = JsonPhase::InNumber(NumState::ExpDigits);
                            true
                        }
                        _ => false,
                    },
                    NumState::ExpDigits => match b {
                        b'0'..=b'9' => true,
                        _ => {
                            self.finish_value();
                            self.step_byte(b)
                        }
                    },
                }
            }
            JsonPhase::Complete => Self::is_ws(b),
        }
    }

    fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }

    fn is_complete(&self) -> bool {
        self.phase == JsonPhase::Complete
    }
}

/// Pure-Rust incremental JSON object grammar constraint.
///
/// Masks every vocabulary token whose byte piece cannot validly extend the current JSON object
/// prefix to `f32::NEG_INFINITY`. EOS tokens are only permitted once the root `{ ... }` object
/// is syntactically complete.
#[derive(Debug, Clone)]
pub struct JsonObjectConstraint {
    vocab: Vec<String>,
    eos_tokens: HashSet<i32>,
    state: JsonParserState,
}

impl JsonObjectConstraint {
    pub fn new(vocab: Vec<String>, eos_tokens: impl IntoIterator<Item = i32>) -> Self {
        Self {
            vocab,
            eos_tokens: eos_tokens.into_iter().collect(),
            state: JsonParserState::new(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    fn token_valid(&self, id: i32) -> bool {
        if self.eos_tokens.contains(&id) {
            return self.state.is_complete();
        }
        let Some(piece) = self.vocab.get(id as usize) else {
            return false;
        };
        if piece.is_empty() {
            return false;
        }
        let mut probe = self.state.clone();
        probe.feed_bytes(piece.as_bytes())
    }
}

impl TokenConstraint for JsonObjectConstraint {
    fn mask_logits(&mut self, logits: &mut [f32]) {
        for (idx, logit) in logits.iter_mut().enumerate() {
            if !self.token_valid(idx as i32) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    fn accept_token(&mut self, id: i32) {
        if self.eos_tokens.contains(&id) {
            return;
        }
        if let Some(piece) = self.vocab.get(id as usize) {
            self.state.feed_bytes(piece.as_bytes());
        }
    }

    fn reset(&mut self) {
        self.state = JsonParserState::new();
    }
}
