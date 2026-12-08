//! Line protocol, SVE1 vision record codec, and cross-platform engine child supervisor.

pub mod process;
pub mod sve1;

pub use process::EngineProcess;
pub use sve1::{Sve1Record, SVE1_MAGIC};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("timeout: {0}")]
    Timeout(String),
    #[error("engine error: {0}")]
    EngineError(String),
    #[error("process error: {0}")]
    Process(String),
    #[error("invalid SVE1 record: {0}")]
    InvalidRecord(String),
}

pub type Result<T> = std::result::Result<T, ProtocolError>;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub penalty_last_n: i32,
    pub penalty_repeat: f32,
    pub penalty_freq: f32,
    pub penalty_present: f32,
    pub seed: Option<u64>,
    pub logit_bias: Vec<(i32, f32)>,
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            penalty_repeat: 1.0,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone)]
pub enum EngineCommand {
    Gen {
        max_new: i32,
        sampling: SamplingParams,
        turn_at: Option<i64>,
        ids: Vec<i32>,
    },
    GenI {
        max_new: i32,
        sampling: SamplingParams,
        turn_at: Option<i64>,
        image_pad: i32,
        img_keys: Vec<u64>,
        images_path: String,
        ids: Vec<i32>,
    },
    Stop,
    Quit,
    Cache {
        mib: i32,
    },
    BStop {
        slot: usize,
    },
    BYield {
        slot: Option<usize>,
    },
    Raw(String),
}

impl EngineCommand {
    pub fn format_line(&self) -> String {
        match self {
            Self::Stop => "STOP".to_string(),
            Self::Quit => "QUIT".to_string(),
            Self::Cache { mib } => format!("CACHE {mib}"),
            Self::BStop { slot } => format!("BSTOP {slot}"),
            Self::BYield { slot } => match slot {
                Some(s) => format!("BYIELD {s}"),
                None => "BYIELD".to_string(),
            },
            Self::Raw(s) => s.clone(),
            Self::Gen {
                max_new,
                sampling,
                turn_at,
                ids,
            } => {
                let mut out = format!("GEN {max_new}");
                append_sampling(&mut out, sampling);
                if let Some(t) = turn_at {
                    out.push_str(&format!(" turn_at={t}"));
                }
                out.push(' ');
                append_ids(&mut out, ids);
                out
            }
            Self::GenI {
                max_new,
                sampling,
                turn_at,
                image_pad,
                img_keys,
                images_path,
                ids,
            } => {
                let mut out = format!("GENI {max_new}");
                append_sampling(&mut out, sampling);
                if let Some(t) = turn_at {
                    out.push_str(&format!(" turn_at={t}"));
                }
                if !img_keys.is_empty() && img_keys.iter().all(|&k| k != 0) {
                    out.push_str(" img_keys=");
                    for (i, &k) in img_keys.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push_str(&format!("{k:016x}"));
                    }
                }
                out.push_str(&format!(" image_pad={image_pad} {images_path} "));
                append_ids(&mut out, ids);
                out
            }
        }
    }
}

fn append_sampling(out: &mut String, s: &SamplingParams) {
    if s.temperature > 0.0 {
        out.push_str(&format!(" temperature={}", s.temperature));
        if let Some(tp) = s.top_p {
            if tp > 0.0 && tp < 1.0 {
                out.push_str(&format!(" top_p={tp}"));
            }
        }
        if let Some(tk) = s.top_k {
            out.push_str(&format!(" top_k={tk}"));
        }
        if let Some(mp) = s.min_p {
            if mp > 0.0 {
                out.push_str(&format!(" min_p={mp}"));
            }
        }
        if let Some(seed) = s.seed {
            out.push_str(&format!(" seed={seed}"));
        }
    }
    let has_penalties = (s.penalty_repeat != 0.0 && s.penalty_repeat != 1.0)
        || s.penalty_freq != 0.0
        || s.penalty_present != 0.0;
    if has_penalties && s.penalty_last_n != 0 {
        let rep = if s.penalty_repeat == 0.0 {
            1.0
        } else {
            s.penalty_repeat
        };
        out.push_str(&format!(
            " penalty_last_n={} penalty_repeat={} penalty_freq={} penalty_present={}",
            s.penalty_last_n, rep, s.penalty_freq, s.penalty_present
        ));
    }
    if !s.logit_bias.is_empty() {
        out.push_str(" logit_bias=");
        for (i, &(tok, bias)) in s.logit_bias.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!("{tok}:{bias}"));
        }
    }
}

fn append_ids(out: &mut String, ids: &[i32]) {
    for (i, &id) in ids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&id.to_string());
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum EngineEvent {
    Ready {
        max_context: i64,
        supports_stop: bool,
    },
    Info(String),
    Token(i32),
    Resume(i64),
    Reused(i64),
    Pp {
        done: i64,
        total: i64,
        ms: Option<f64>,
        tok_s: Option<f64>,
    },
    Done {
        produced: i64,
        prompt_n: i64,
        prompt_ms: f64,
        decode_ms: f64,
        finish: String,
        draft_accepted: i64,
        draft_offered: i64,
        reused: i64,
    },
    Err(String),
    Ok(String),
    Cache(String),
    Other(String),
    Eof,
}

impl EngineEvent {
    pub fn parse_line(raw: &str) -> Self {
        let line = raw.trim_end_matches(&['\r', '\n'][..]);
        if line.is_empty() {
            return Self::Other(String::new());
        }
        let mut parts = line.split_whitespace();
        let Some(head) = parts.next() else {
            return Self::Other(String::new());
        };
        match head {
            "READY" => {
                let max_context = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let supports_stop = parts.any(|p| p == "stop");
                Self::Ready {
                    max_context,
                    supports_stop,
                }
            }
            "INFO" => Self::Info(line.to_string()),
            "T" => match parts.next().and_then(|s| s.parse::<i32>().ok()) {
                Some(tok) => Self::Token(tok),
                None => Self::Other(line.to_string()),
            },
            "RESUME" => Self::Resume(
                parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0),
            ),
            "REUSED" => Self::Reused(
                parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0),
            ),
            "PP" => {
                let done = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let total = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let ms = parts.next().and_then(|s| s.parse::<f64>().ok());
                let tok_s = parts.next().and_then(|s| s.parse::<f64>().ok());
                Self::Pp {
                    done,
                    total,
                    ms,
                    tok_s,
                }
            }
            "DONE" => {
                let produced = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let prompt_n = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let prompt_ms = parts
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let decode_ms = parts
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let finish = parts.next().unwrap_or("stop").to_string();
                let draft_accepted = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let draft_offered = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                let reused = parts
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                Self::Done {
                    produced,
                    prompt_n,
                    prompt_ms,
                    decode_ms,
                    finish,
                    draft_accepted,
                    draft_offered,
                    reused,
                }
            }
            "ERR" => Self::Err(line.strip_prefix("ERR ").unwrap_or("").to_string()),
            "OK" => Self::Ok(line.to_string()),
            "CACHE" => Self::Cache(line.to_string()),
            _ => Self::Other(line.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sve1_roundtrip() {
        let rec = Sve1Record::new(2, 2, 1, 3, vec![1.0, 2.0, 3.0, -4.5, 5.25, 6.0]).unwrap();
        let mut buf = Vec::new();
        rec.write_to(&mut buf).unwrap();
        assert_eq!(buf.len(), 20 + 6 * 4);
        let back = Sve1Record::read_from(&mut &buf[..]).unwrap();
        assert_eq!(rec, back);
    }

    #[test]
    fn format_gen_and_parse_done() {
        let cmd = EngineCommand::Gen {
            max_new: 32,
            sampling: SamplingParams::greedy(),
            turn_at: Some(12),
            ids: vec![1, 2, 3],
        };
        assert_eq!(cmd.format_line(), "GEN 32 turn_at=12 1,2,3");

        let ev = EngineEvent::parse_line("DONE 4 10 12.5 40.0 stop 2 3 8");
        assert_eq!(
            ev,
            EngineEvent::Done {
                produced: 4,
                prompt_n: 10,
                prompt_ms: 12.5,
                decode_ms: 40.0,
                finish: "stop".into(),
                draft_accepted: 2,
                draft_offered: 3,
                reused: 8,
            }
        );
    }
}
