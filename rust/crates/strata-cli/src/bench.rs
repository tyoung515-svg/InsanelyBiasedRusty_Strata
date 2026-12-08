use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures::StreamExt;
use serde::Serialize;
use serde_json::json;
use tokio::sync::Semaphore;

const TOPICS: &[&str] = &[
    "the history of lighthouses and how their lenses worked",
    "how a mechanical watch keeps time",
    "why bridges are built as arches and as suspension spans",
    "the water cycle and what a drought does to a river valley",
    "how bread rises, from yeast to crust",
    "the design of a medieval castle and why walls were stepped",
    "how a transistor switches, explained for a curious teenager",
    "the life of a honey bee colony through one year",
];

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub url: String,
    pub model: String,
    pub prompts: usize,
    pub concurrency: usize,
    pub max_tokens: u32,
    pub stream: bool,
    pub api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RequestMetric {
    pub index: usize,
    pub ttft_secs: Option<f64>,
    pub latency_secs: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub url: String,
    pub model: String,
    pub prompts: usize,
    pub concurrency: usize,
    pub max_tokens: u32,
    pub stream: bool,
    pub succeeded: usize,
    pub failed: usize,
    pub wall_secs: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub ttft_p50_ms: Option<f64>,
    pub ttft_p95_ms: Option<f64>,
    pub latency_p50_ms: Option<f64>,
    pub latency_p95_ms: Option<f64>,
    pub prompt_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub total_tok_s: f64,
}

pub fn prompt_for(index: usize) -> String {
    let topic = TOPICS[index % TOPICS.len()];
    format!(
        "[request {index}] Write a clear, well-organised explanation on {topic}. Use plain prose, no lists."
    )
}

pub fn percentile(values: &[f64], p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let k = (sorted.len() - 1) as f64 * p.clamp(0.0, 1.0);
    let lo = k.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    Some(sorted[lo] + (sorted[hi] - sorted[lo]) * (k - lo as f64))
}

#[derive(Debug, Default)]
pub struct SseDelta {
    pub has_content: bool,
    pub done: bool,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

/// Parse one SSE `data: ...` line from an OpenAI-compatible streaming response.
pub fn parse_sse_line(line: &str) -> Option<SseDelta> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload == "[DONE]" {
        return Some(SseDelta {
            done: true,
            ..Default::default()
        });
    }
    let val: serde_json::Value = serde_json::from_str(payload).ok()?;
    let mut delta = SseDelta::default();
    if let Some(choices) = val.get("choices").and_then(|c| c.as_array()) {
        for ch in choices {
            if let Some(d) = ch.get("delta") {
                let c = d.get("content").and_then(|s| s.as_str()).unwrap_or("");
                let r = d
                    .get("reasoning_content")
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                if !c.is_empty() || !r.is_empty() {
                    delta.has_content = true;
                }
            }
        }
    }
    if let Some(usage) = val.get("usage") {
        delta.prompt_tokens = usage.get("prompt_tokens").and_then(|v| v.as_u64());
        delta.completion_tokens = usage.get("completion_tokens").and_then(|v| v.as_u64());
    }
    Some(delta)
}

pub fn summarize_metrics(
    cfg: &BenchConfig,
    metrics: &[RequestMetric],
    wall_secs: f64,
) -> BenchReport {
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut total_prompt_tokens = 0u64;
    let mut total_completion_tokens = 0u64;
    let mut ttfts_ms = Vec::new();
    let mut lats_ms = Vec::new();
    let mut prompt_speeds = Vec::new();
    let mut decode_speeds = Vec::new();

    for m in metrics {
        if m.error.is_some() {
            failed += 1;
            continue;
        }
        succeeded += 1;
        total_prompt_tokens += m.prompt_tokens;
        total_completion_tokens += m.completion_tokens;
        lats_ms.push(m.latency_secs * 1000.0);
        if let Some(ttft) = m.ttft_secs {
            ttfts_ms.push(ttft * 1000.0);
            if ttft > 0.0 && m.prompt_tokens > 0 {
                prompt_speeds.push(m.prompt_tokens as f64 / ttft);
            }
            let decode_secs = (m.latency_secs - ttft).max(1e-6);
            if m.completion_tokens > 0 {
                decode_speeds.push(m.completion_tokens as f64 / decode_secs);
            }
        } else if m.completion_tokens > 0 && m.latency_secs > 0.0 {
            decode_speeds.push(m.completion_tokens as f64 / m.latency_secs);
        }
    }

    let total_tok_s = if wall_secs > 0.0 {
        total_completion_tokens as f64 / wall_secs
    } else {
        0.0
    };

    BenchReport {
        url: cfg.url.clone(),
        model: cfg.model.clone(),
        prompts: cfg.prompts,
        concurrency: cfg.concurrency,
        max_tokens: cfg.max_tokens,
        stream: cfg.stream,
        succeeded,
        failed,
        wall_secs,
        total_prompt_tokens,
        total_completion_tokens,
        ttft_p50_ms: percentile(&ttfts_ms, 0.50),
        ttft_p95_ms: percentile(&ttfts_ms, 0.95),
        latency_p50_ms: percentile(&lats_ms, 0.50),
        latency_p95_ms: percentile(&lats_ms, 0.95),
        prompt_tok_s: percentile(&prompt_speeds, 0.50),
        decode_tok_s: percentile(&decode_speeds, 0.50),
        total_tok_s,
    }
}

async fn send_one(client: &reqwest::Client, cfg: &BenchConfig, index: usize) -> RequestMetric {
    let endpoint = format!("{}/v1/chat/completions", cfg.url.trim_end_matches('/'));
    let mut body = json!({
        "model": cfg.model,
        "stream": cfg.stream,
        "max_tokens": cfg.max_tokens,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt_for(index)}]
    });
    if cfg.stream {
        body["stream_options"] = json!({"include_usage": true});
    }

    let mut req = client.post(&endpoint).json(&body);
    if let Some(key) = cfg.api_key.as_deref().filter(|s| !s.is_empty()) {
        req = req.bearer_auth(key);
    }

    let t0 = Instant::now();
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            return RequestMetric {
                index,
                ttft_secs: None,
                latency_secs: t0.elapsed().as_secs_f64(),
                prompt_tokens: 0,
                completion_tokens: 0,
                error: Some(e.to_string()),
            };
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return RequestMetric {
            index,
            ttft_secs: None,
            latency_secs: t0.elapsed().as_secs_f64(),
            prompt_tokens: 0,
            completion_tokens: 0,
            error: Some(format!("HTTP {status}: {}", text.chars().take(200).collect::<String>())),
        };
    }

    if !cfg.stream {
        let parsed: serde_json::Value = match resp.json().await {
            Ok(v) => v,
            Err(e) => {
                return RequestMetric {
                    index,
                    ttft_secs: None,
                    latency_secs: t0.elapsed().as_secs_f64(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    error: Some(format!("invalid JSON response: {e}")),
                };
            }
        };
        let elapsed = t0.elapsed().as_secs_f64();
        let prompt_tokens = parsed
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let completion_tokens = parsed
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        return RequestMetric {
            index,
            ttft_secs: None,
            latency_secs: elapsed,
            prompt_tokens,
            completion_tokens,
            error: None,
        };
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut ttft: Option<f64> = None;
    let mut streamed_tokens: u64 = 0;
    let mut usage_prompt: u64 = 0;
    let mut usage_completion: Option<u64> = None;

    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                return RequestMetric {
                    index,
                    ttft_secs: ttft,
                    latency_secs: t0.elapsed().as_secs_f64(),
                    prompt_tokens: usage_prompt,
                    completion_tokens: usage_completion.unwrap_or(streamed_tokens),
                    error: Some(e.to_string()),
                };
            }
        };
        buf.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].to_string();
            buf.drain(..=nl);
            if let Some(delta) = parse_sse_line(&line) {
                if delta.has_content {
                    if ttft.is_none() {
                        ttft = Some(t0.elapsed().as_secs_f64());
                    }
                    streamed_tokens += 1;
                }
                if let Some(pt) = delta.prompt_tokens {
                    usage_prompt = pt;
                }
                if let Some(ct) = delta.completion_tokens {
                    usage_completion = Some(ct);
                }
                if delta.done {
                    break;
                }
            }
        }
    }

    RequestMetric {
        index,
        ttft_secs: ttft,
        latency_secs: t0.elapsed().as_secs_f64(),
        prompt_tokens: usage_prompt,
        completion_tokens: usage_completion.unwrap_or(streamed_tokens),
        error: None,
    }
}

pub async fn run_bench_http(cfg: BenchConfig) -> Result<BenchReport> {
    if cfg.prompts == 0 {
        bail!("--prompts must be >= 1");
    }
    if cfg.concurrency == 0 {
        bail!("--concurrency must be >= 1");
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(900))
        .build()
        .context("failed to build HTTP client")?;
    let sem = Arc::new(Semaphore::new(cfg.concurrency));
    let cfg_arc = Arc::new(cfg.clone());

    let wall_start = Instant::now();
    let mut join_set = tokio::task::JoinSet::new();

    for idx in 0..cfg.prompts {
        let permit = sem.clone().acquire_owned().await?;
        let client = client.clone();
        let cfg_clone = cfg_arc.clone();
        join_set.spawn(async move {
            let _permit = permit;
            send_one(&client, &cfg_clone, idx).await
        });
    }

    let mut metrics = Vec::with_capacity(cfg.prompts);
    while let Some(res) = join_set.join_next().await {
        metrics.push(res?);
    }
    let wall_secs = wall_start.elapsed().as_secs_f64();
    Ok(summarize_metrics(&cfg, &metrics, wall_secs))
}

pub fn format_bench_report(r: &BenchReport) -> String {
    let fmt_opt = |v: Option<f64>, unit: &str| match v {
        Some(x) => format!("{x:.1} {unit}"),
        None => "-".to_string(),
    };
    format!(
        "=== bench-http ({}) ===\n\
         model: {} | prompts: {} (ok={}, err={}) | concurrency: {} | max_tokens: {} | stream: {}\n\
         wall: {:.2}s | prompt_toks: {} | completion_toks: {} | total throughput: {:.1} tok/s\n\
         TTFT p50/p95: {} / {}\n\
         latency p50/p95: {} / {}\n\
         prompt tok/s (p50): {} | decode tok/s (p50): {}\n",
        r.url,
        r.model,
        r.prompts,
        r.succeeded,
        r.failed,
        r.concurrency,
        r.max_tokens,
        r.stream,
        r.wall_secs,
        r.total_prompt_tokens,
        r.total_completion_tokens,
        r.total_tok_s,
        fmt_opt(r.ttft_p50_ms, "ms"),
        fmt_opt(r.ttft_p95_ms, "ms"),
        fmt_opt(r.latency_p50_ms, "ms"),
        fmt_opt(r.latency_p95_ms, "ms"),
        fmt_opt(r.prompt_tok_s, "tok/s"),
        fmt_opt(r.decode_tok_s, "tok/s"),
    )
}
