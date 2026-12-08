//! Axum HTTP / OpenAI / SSE server routes for `strata-server`.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use strata_protocol::{EngineCommand, EngineEvent, EngineProcess, SamplingParams};
use strata_tokenizer::{ChatMessage, ParsedDelta, ReasoningToolParser, ToolCall, ToolDef};
use tokio::sync::{mpsc, OwnedMutexGuard};
use tower_http::cors::{Any, CorsLayer};

use crate::state::{AppState, ENGINE_CONTEXT_RESERVE};

/// Build the complete Axum router with CORS and optional Bearer auth on `/v1/*`.
pub fn build_router(state: Arc<AppState>) -> Router {
    let v1_routes = Router::new()
        .route("/models", get(get_models))
        .route("/chat/completions", post(post_chat_completions))
        .route("/completions", post(post_completions))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            v1_auth_middleware,
        ));

    Router::new()
        .route("/health", get(get_health))
        .route("/props", get(get_props))
        .route("/metrics", get(get_metrics))
        .route("/tokenize", post(post_tokenize))
        .route("/detokenize", post(post_detokenize))
        .nest("/v1", v1_routes)
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .with_state(state)
}

async fn v1_auth_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if let Some(ref expected) = state.config.api_key {
        if !expected.is_empty() {
            let authorized = req
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "))
                .map(|tok| tok == expected)
                .unwrap_or(false);
            if !authorized {
                return api_error(
                    StatusCode::UNAUTHORIZED,
                    "Invalid API key",
                    "authentication_error",
                );
            }
        }
    }
    next.run(req).await
}

fn api_error(status: StatusCode, message: impl Into<String>, err_type: &str) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "code": status.as_u16(),
        }
    });
    (status, Json(body)).into_response()
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Health / Models / Props / Metrics / Tokenize / Detokenize
// ---------------------------------------------------------------------------

async fn get_health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "service": "strata",
        "loaded": true,
        "busy": state.is_busy(),
        "model": state.alias,
        "max_context": state.max_context,
    }))
}

async fn get_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": state.alias,
                "object": "model",
                "owned_by": "strata"
            }
        ]
    }))
}

async fn get_props(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "model_alias": state.alias,
        "default_generation_settings": {
            "n_ctx": state.max_context,
            "params": {
                "temperature": state.config.temp,
                "top_k": state.config.top_k,
                "top_p": state.config.top_p,
                "min_p": state.config.min_p,
            }
        },
        "total_slots": 1,
        "n_ctx": state.max_context,
    }))
}

async fn get_metrics(State(state): State<Arc<AppState>>) -> Response {
    let reqs = state.metrics.requests_total.load(Ordering::Relaxed);
    let failed = state.metrics.requests_failed.load(Ordering::Relaxed);
    let prompt_tok = state.metrics.prompt_tokens_total.load(Ordering::Relaxed);
    let comp_tok = state
        .metrics
        .completion_tokens_total
        .load(Ordering::Relaxed);
    let prompt_ms = state.metrics.prompt_us_total.load(Ordering::Relaxed) as f64 / 1000.0;
    let decode_ms = state.metrics.decode_us_total.load(Ordering::Relaxed) as f64 / 1000.0;
    let pstats = state.picture_cache.stats();
    let p_entries = state.picture_cache.len();
    let p_bytes = state.picture_cache.bytes();
    let busy = if state.is_busy() { 1 } else { 0 };

    let body = format!(
        "# HELP strata_requests_total Total inference requests handled.\n\
         # TYPE strata_requests_total counter\n\
         strata_requests_total {reqs}\n\
         # HELP strata_requests_failed_total Total failed inference requests.\n\
         # TYPE strata_requests_failed_total counter\n\
         strata_requests_failed_total {failed}\n\
         # HELP strata_prompt_tokens_total Total prompt tokens processed.\n\
         # TYPE strata_prompt_tokens_total counter\n\
         strata_prompt_tokens_total {prompt_tok}\n\
         # HELP strata_completion_tokens_total Total completion tokens generated.\n\
         # TYPE strata_completion_tokens_total counter\n\
         strata_completion_tokens_total {comp_tok}\n\
         # HELP strata_prompt_ms_total Total prompt evaluation time in milliseconds.\n\
         # TYPE strata_prompt_ms_total counter\n\
         strata_prompt_ms_total {prompt_ms:.3}\n\
         # HELP strata_decode_ms_total Total token decode time in milliseconds.\n\
         # TYPE strata_decode_ms_total counter\n\
         strata_decode_ms_total {decode_ms:.3}\n\
         # HELP strata_picture_cache_hits_total Picture cache hits.\n\
         # TYPE strata_picture_cache_hits_total counter\n\
         strata_picture_cache_hits_total {}\n\
         # HELP strata_picture_cache_misses_total Picture cache misses.\n\
         # TYPE strata_picture_cache_misses_total counter\n\
         strata_picture_cache_misses_total {}\n\
         # HELP strata_picture_cache_evictions_total Picture cache evictions.\n\
         # TYPE strata_picture_cache_evictions_total {}\n\
         # HELP strata_picture_cache_entries Current picture cache entries.\n\
         # TYPE strata_picture_cache_entries gauge\n\
         strata_picture_cache_entries {p_entries}\n\
         # HELP strata_picture_cache_bytes Current picture cache bytes.\n\
         # TYPE strata_picture_cache_bytes gauge\n\
         strata_picture_cache_bytes {p_bytes}\n\
         # HELP strata_engine_busy Whether the single engine slot is busy (0 or 1).\n\
         # TYPE strata_engine_busy gauge\n\
         strata_engine_busy {busy}\n",
        pstats.hits, pstats.misses, pstats.evictions
    );

    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    content: String,
    #[serde(default)]
    add_special: bool,
    #[serde(default = "default_true")]
    parse_special: bool,
}

fn default_true() -> bool {
    true
}

async fn post_tokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TokenizeRequest>,
) -> Json<Value> {
    let tokens = state
        .tokenizer
        .encode(&req.content, req.add_special, req.parse_special);
    Json(json!({ "tokens": tokens }))
}

#[derive(Debug, Deserialize)]
struct DetokenizeRequest {
    tokens: Vec<i32>,
    #[serde(default)]
    special: bool,
}

async fn post_detokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DetokenizeRequest>,
) -> Json<Value> {
    let content = state.tokenizer.decode(&req.tokens, req.special);
    Json(json!({ "content": content }))
}

// ---------------------------------------------------------------------------
// Request types for /v1/chat/completions & /v1/completions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    Many(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            Self::Many(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<ToolDef>>,
    #[serde(default)]
    max_tokens: Option<i32>,
    #[serde(default)]
    max_completion_tokens: Option<i32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repeat_last_n: Option<i32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PromptInput {
    Text(String),
    TextList(Vec<String>),
    TokenIds(Vec<i32>),
}

#[derive(Debug, Deserialize)]
struct CompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: PromptInput,
    #[serde(default)]
    max_tokens: Option<i32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repeat_last_n: Option<i32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Clone, Serialize)]
struct UsagePayload {
    prompt_tokens: i64,
    completion_tokens: i64,
    total_tokens: i64,
}

#[derive(Debug, Clone, Serialize)]
struct TimingsPayload {
    prompt_n: i64,
    prompt_ms: f64,
    prompt_per_second: f64,
    predicted_n: i64,
    predicted_ms: f64,
    predicted_per_second: f64,
    cache_n: i64,
    draft_accepted: i64,
    draft_offered: i64,
}

impl TimingsPayload {
    fn from_done(
        prompt_n: i64,
        produced: i64,
        prompt_ms: f64,
        decode_ms: f64,
        reused: i64,
        draft_accepted: i64,
        draft_offered: i64,
    ) -> Self {
        let prompt_per_second = if prompt_ms > 0.0 {
            (prompt_n as f64) * 1000.0 / prompt_ms
        } else {
            0.0
        };
        let predicted_per_second = if decode_ms > 0.0 {
            (produced as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        Self {
            prompt_n,
            prompt_ms,
            prompt_per_second,
            predicted_n: produced,
            predicted_ms: decode_ms,
            predicted_per_second,
            cache_n: reused,
            draft_accepted,
            draft_offered,
        }
    }
}

// ---------------------------------------------------------------------------
// UTF-8 boundary buffering & stop-string matching
// ---------------------------------------------------------------------------

/// Buffers raw token bytes so incomplete trailing UTF-8 sequences are held back
/// until the following token completes them.
#[derive(Default)]
struct Utf8Buffer {
    buf: Vec<u8>,
}

impl Utf8Buffer {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.buf[..valid_up_to]).unwrap_or_default(),
                        );
                    }
                    match e.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..valid_up_to + bad_len);
                        }
                        None => {
                            // Incomplete multi-byte sequence at the end: keep it for the next token.
                            self.buf.drain(..valid_up_to);
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

/// Incremental stop-string (antiprompt) matcher.
/// Holds back up to `max_stop_len - 1` trailing bytes so partial stop-string prefixes
/// are never leaked before we know whether they complete a stop sequence.
struct StopMatcher {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
}

impl StopMatcher {
    fn new(stops: Vec<String>) -> Self {
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
        }
    }

    /// Push newly decoded UTF-8 text. Returns `(safe_to_emit, stop_triggered)`.
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.pending.push_str(text);

        // Check earliest match among all stop strings.
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(idx) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(idx),
                    None => idx,
                });
            }
        }
        if let Some(idx) = earliest {
            let emitted = self.pending[..idx].to_string();
            self.pending.clear();
            return (emitted, true);
        }

        // Keep at most `max_len - 1` trailing bytes (aligned to a UTF-8 char boundary).
        let keep = self.max_len.saturating_sub(1);
        if self.pending.len() <= keep {
            return (String::new(), false);
        }
        let mut split_at = self.pending.len() - keep;
        while split_at > 0 && !self.pending.is_char_boundary(split_at) {
            split_at -= 1;
        }
        let emitted = self.pending[..split_at].to_string();
        self.pending.drain(..split_at);
        (emitted, false)
    }

    fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

// ---------------------------------------------------------------------------
// Busy guard & shared sampling/context helpers
// ---------------------------------------------------------------------------

struct BusyGuard {
    busy: Arc<std::sync::atomic::AtomicBool>,
}

impl BusyGuard {
    fn acquire(busy: Arc<std::sync::atomic::AtomicBool>) -> Self {
        busy.store(true, Ordering::Relaxed);
        Self { busy }
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.busy.store(false, Ordering::Relaxed);
    }
}

fn build_sampling(
    state: &AppState,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    repeat_last_n: Option<i32>,
    seed: Option<u64>,
    logit_bias: Option<HashMap<String, f32>>,
) -> SamplingParams {
    let mut parsed_bias = Vec::new();
    if let Some(map) = logit_bias {
        for (k, v) in map {
            if let Ok(tok_id) = k.parse::<i32>() {
                parsed_bias.push((tok_id, v));
            }
        }
    }
    SamplingParams {
        temperature: temperature.unwrap_or(state.config.temp),
        top_p: top_p.or(state.config.top_p),
        top_k: top_k.or(state.config.top_k),
        min_p: min_p.or(state.config.min_p),
        penalty_last_n: repeat_last_n.unwrap_or(64),
        penalty_repeat: repeat_penalty.unwrap_or(1.0),
        penalty_freq: frequency_penalty.unwrap_or(0.0),
        penalty_present: presence_penalty.unwrap_or(0.0),
        seed,
        logit_bias: parsed_bias,
    }
}

fn compute_max_new(
    max_context: i64,
    prompt_len: usize,
    requested: Option<i32>,
) -> std::result::Result<i32, String> {
    let available = max_context - ENGINE_CONTEXT_RESERVE;
    if available <= 0 || (prompt_len as i64) >= available {
        return Err(format!(
            "prompt ({prompt_len} tokens) exceeds available context ({available} tokens, max_context={max_context}, reserve={ENGINE_CONTEXT_RESERVE})"
        ));
    }
    let room = (available - prompt_len as i64) as i32;
    let max_new = match requested {
        Some(n) if n > 0 => n.min(room),
        _ => room,
    };
    Ok(max_new)
}

fn merge_template_kwargs(base: Option<&Value>, extra: Option<&Value>) -> Option<Value> {
    match (base, extra) {
        (None, None) => None,
        (Some(b), None) => Some(b.clone()),
        (None, Some(e)) => Some(e.clone()),
        (Some(Value::Object(bm)), Some(Value::Object(em))) => {
            let mut merged = bm.clone();
            for (k, v) in em {
                merged.insert(k.clone(), v.clone());
            }
            Some(Value::Object(merged))
        }
        (_, Some(e)) => Some(e.clone()),
    }
}

fn map_finish_reason(raw: &str, has_tool_calls: bool, stop_matched: bool) -> String {
    if has_tool_calls && (stop_matched || raw == "stop" || raw == "cancel") {
        return "tool_calls".to_string();
    }
    if stop_matched {
        return "stop".to_string();
    }
    match raw {
        "length" => "length".to_string(),
        "cancel" => "stop".to_string(),
        other if !other.is_empty() => other.to_string(),
        _ => "stop".to_string(),
    }
}

async fn drain_until_done(
    engine: &mut EngineProcess,
) -> Option<(i64, i64, f64, f64, String, i64, i64, i64)> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            return None;
        }
        match engine.next_event(Some(rem)).await {
            Ok(EngineEvent::Done {
                produced,
                prompt_n,
                prompt_ms,
                decode_ms,
                finish,
                draft_accepted,
                draft_offered,
                reused,
            }) => {
                return Some((
                    produced,
                    prompt_n,
                    prompt_ms,
                    decode_ms,
                    finish,
                    draft_accepted,
                    draft_offered,
                    reused,
                ));
            }
            Ok(EngineEvent::Err(_)) | Ok(EngineEvent::Eof) | Err(_) => return None,
            Ok(_) => {}
        }
    }
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions
// ---------------------------------------------------------------------------

async fn post_chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionsRequest>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let merged_kwargs = merge_template_kwargs(
        state.config.chat_template_kwargs.as_ref(),
        req.chat_template_kwargs.as_ref(),
    );

    let prompt = match state.chat_template.render(
        &req.messages,
        req.tools.as_deref(),
        true,
        merged_kwargs.as_ref(),
    ) {
        Ok(p) => p,
        Err(e) => {
            state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            return api_error(
                StatusCode::BAD_REQUEST,
                format!("chat template error: {e}"),
                "invalid_request_error",
            );
        }
    };

    let turn_at = state
        .chat_template
        .turn_at_prefix(&req.messages, req.tools.as_deref(), merged_kwargs.as_ref())
        .map(|prefix| state.tokenizer.encode(&prefix, true, true).len() as i64);

    let initial_thinking = {
        let trimmed = prompt.trim_end();
        trimmed.ends_with("<think>") || trimmed.ends_with("<|channel>thought")
    };
    let prompt_ids = state.tokenizer.encode(&prompt, true, true);
    let requested_max = req.max_completion_tokens.or(req.max_tokens);
    let max_new = match compute_max_new(state.max_context, prompt_ids.len(), requested_max) {
        Ok(n) => n,
        Err(msg) => {
            state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            return api_error(StatusCode::BAD_REQUEST, msg, "invalid_request_error");
        }
    };

    let sampling = build_sampling(
        &state,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.repeat_penalty,
        req.frequency_penalty,
        req.presence_penalty,
        req.repeat_last_n,
        req.seed,
        req.logit_bias,
    );
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| state.alias.clone());
    let req_id = state.next_request_id("chatcmpl");
    let created = unix_timestamp();

    let cmd = EngineCommand::Gen {
        max_new,
        sampling,
        turn_at,
        ids: prompt_ids,
    };

    if req.stream {
        return handle_chat_stream(state, cmd, stops, req_id, created, model_name, initial_thinking);
    }

    // Non-streaming path
    let mut engine = state.engine.lock().await;
    let _busy = BusyGuard::acquire(Arc::clone(&state.busy));

    if let Err(e) = engine.send_command(&cmd).await {
        state
            .metrics
            .requests_failed
            .fetch_add(1, Ordering::Relaxed);
        return api_error(
            StatusCode::BAD_GATEWAY,
            format!("engine write error: {e}"),
            "server_error",
        );
    }

    let mut utf8 = Utf8Buffer::default();
    let mut stop_matcher = StopMatcher::new(stops);
    let mut parser = ReasoningToolParser::new(state.dialect).with_initial_thinking(initial_thinking);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut stop_matched = false;
    let mut produced_local: i64 = 0;

    let mut done_stats: Option<(i64, i64, f64, f64, String, i64, i64, i64)> = None;

    loop {
        match engine.next_event(None).await {
            Ok(EngineEvent::Token(tok)) => {
                if state.tokenizer.is_eos(tok) {
                    if state.supports_stop {
                        let _ = engine.stop().await;
                    }
                    stop_matched = true;
                    done_stats = drain_until_done(&mut engine).await;
                    break;
                }
                produced_local += 1;
                let piece = state.tokenizer.token_to_piece(tok, true);
                let decoded = utf8.push(&piece);
                if !decoded.is_empty() {
                    let (emitted, hit_stop) = stop_matcher.push(&decoded);
                    if !emitted.is_empty() {
                        let d = parser.push(&emitted);
                        content.push_str(&d.content);
                        reasoning.push_str(&d.reasoning_content);
                        tool_calls.extend(d.tool_calls);
                    }
                    if hit_stop {
                        stop_matched = true;
                        if state.supports_stop {
                            let _ = engine.stop().await;
                        }
                        done_stats = drain_until_done(&mut engine).await;
                        break;
                    }
                }
            }
            Ok(EngineEvent::Done {
                produced,
                prompt_n,
                prompt_ms,
                decode_ms,
                finish,
                draft_accepted,
                draft_offered,
                reused,
            }) => {
                done_stats = Some((
                    produced,
                    prompt_n,
                    prompt_ms,
                    decode_ms,
                    finish,
                    draft_accepted,
                    draft_offered,
                    reused,
                ));
                break;
            }
            Ok(EngineEvent::Err(msg)) => {
                state
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, msg, "server_error");
            }
            Ok(EngineEvent::Eof) => {
                state
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    "engine closed stdout unexpectedly",
                    "server_error",
                );
            }
            Ok(_) => {}
            Err(e) => {
                state
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("engine read error: {e}"),
                    "server_error",
                );
            }
        }
    }

    // Flush remaining UTF-8, stop buffer, and parser state.
    let tail_utf8 = utf8.finish();
    if !tail_utf8.is_empty() {
        let (emitted, hit) = stop_matcher.push(&tail_utf8);
        if !emitted.is_empty() {
            let d = parser.push(&emitted);
            content.push_str(&d.content);
            reasoning.push_str(&d.reasoning_content);
            tool_calls.extend(d.tool_calls);
        }
        if hit {
            stop_matched = true;
        }
    }
    let tail_stop = stop_matcher.finish();
    if !tail_stop.is_empty() {
        let d = parser.push(&tail_stop);
        content.push_str(&d.content);
        reasoning.push_str(&d.reasoning_content);
        tool_calls.extend(d.tool_calls);
    }
    let final_delta = parser.finish();
    content.push_str(&final_delta.content);
    reasoning.push_str(&final_delta.reasoning_content);
    tool_calls.extend(final_delta.tool_calls);

    let (produced, prompt_n, prompt_ms, decode_ms, finish, draft_accepted, draft_offered, reused) =
        done_stats.unwrap_or((produced_local, 0, 0.0, 0.0, "stop".to_string(), 0, 0, 0));

    state
        .metrics
        .record_completion(prompt_n, produced, prompt_ms, decode_ms);

    let finish_reason = map_finish_reason(&finish, !tool_calls.is_empty(), stop_matched);
    let mut message = serde_json::Map::new();
    message.insert("role".to_string(), json!("assistant"));
    message.insert("content".to_string(), json!(content));
    if !reasoning.is_empty() {
        message.insert("reasoning_content".to_string(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        message.insert("tool_calls".to_string(), json!(tool_calls));
    }

    let usage = UsagePayload {
        prompt_tokens: prompt_n,
        completion_tokens: produced,
        total_tokens: prompt_n + produced,
    };
    let timings = TimingsPayload::from_done(
        prompt_n,
        produced,
        prompt_ms,
        decode_ms,
        reused,
        draft_accepted,
        draft_offered,
    );

    Json(json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason,
        }],
        "usage": usage,
        "timings": timings,
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// Streaming SSE for /v1/chat/completions
// ---------------------------------------------------------------------------

enum ChatStreamEvent {
    Delta(ParsedDelta),
    Final {
        finish_reason: String,
        usage: UsagePayload,
        timings: TimingsPayload,
    },
    Error(String),
}

fn handle_chat_stream(
    state: Arc<AppState>,
    cmd: EngineCommand,
    stops: Vec<String>,
    req_id: String,
    created: u64,
    model_name: String,
    initial_thinking: bool,
) -> Response {
    let (tx, mut rx) = mpsc::channel::<ChatStreamEvent>(64);
    let ping_secs = state.config.sse_ping_interval.max(1);

    let driver_state = Arc::clone(&state);
    tokio::spawn(async move {
        let engine_arc = Arc::clone(&driver_state.engine);
        let mut engine: OwnedMutexGuard<EngineProcess> = engine_arc.lock_owned().await;
        let _busy = BusyGuard::acquire(Arc::clone(&driver_state.busy));

        if tx.is_closed() {
            return;
        }

        if let Err(e) = engine.send_command(&cmd).await {
            driver_state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            let _ = tx.send(ChatStreamEvent::Error(e.to_string())).await;
            return;
        }

        let mut utf8 = Utf8Buffer::default();
        let mut stop_matcher = StopMatcher::new(stops);
        let mut parser =
            ReasoningToolParser::new(driver_state.dialect).with_initial_thinking(initial_thinking);
        let mut has_tool_calls = false;
        let mut stop_matched = false;
        let mut produced_local: i64 = 0;
        let mut done_stats: Option<(i64, i64, f64, f64, String, i64, i64, i64)> = None;

        loop {
            let ev = tokio::select! {
                biased;
                _ = tx.closed() => {
                    // Client disconnected: send STOP and drain engine cleanly.
                    if driver_state.supports_stop {
                        let _ = engine.stop().await;
                    }
                    drain_until_done(&mut engine).await;
                    return;
                }
                res = engine.next_event(None) => res,
            };

            match ev {
                Ok(EngineEvent::Token(tok)) => {
                    if driver_state.tokenizer.is_eos(tok) {
                        stop_matched = true;
                        if driver_state.supports_stop {
                            let _ = engine.stop().await;
                        }
                        done_stats = drain_until_done(&mut engine).await;
                        break;
                    }
                    produced_local += 1;
                    let piece = driver_state.tokenizer.token_to_piece(tok, true);
                    let decoded = utf8.push(&piece);
                    if !decoded.is_empty() {
                        let (emitted, hit_stop) = stop_matcher.push(&decoded);
                        if !emitted.is_empty() {
                            let d = parser.push(&emitted);
                            if !d.tool_calls.is_empty() {
                                has_tool_calls = true;
                            }
                            if !d.is_empty() && tx.send(ChatStreamEvent::Delta(d)).await.is_err() {
                                if driver_state.supports_stop {
                                    let _ = engine.stop().await;
                                }
                                drain_until_done(&mut engine).await;
                                return;
                            }
                        }
                        if hit_stop {
                            stop_matched = true;
                            if driver_state.supports_stop {
                                let _ = engine.stop().await;
                            }
                            done_stats = drain_until_done(&mut engine).await;
                            break;
                        }
                    }
                }
                Ok(EngineEvent::Done {
                    produced,
                    prompt_n,
                    prompt_ms,
                    decode_ms,
                    finish,
                    draft_accepted,
                    draft_offered,
                    reused,
                }) => {
                    done_stats = Some((
                        produced,
                        prompt_n,
                        prompt_ms,
                        decode_ms,
                        finish,
                        draft_accepted,
                        draft_offered,
                        reused,
                    ));
                    break;
                }
                Ok(EngineEvent::Err(msg)) => {
                    driver_state
                        .metrics
                        .requests_failed
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(ChatStreamEvent::Error(msg)).await;
                    return;
                }
                Ok(EngineEvent::Eof) => {
                    driver_state
                        .metrics
                        .requests_failed
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = tx
                        .send(ChatStreamEvent::Error("engine EOF".to_string()))
                        .await;
                    return;
                }
                Ok(_) => {}
                Err(e) => {
                    driver_state
                        .metrics
                        .requests_failed
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(ChatStreamEvent::Error(e.to_string())).await;
                    return;
                }
            }
        }

        // Flush remaining buffers.
        let tail_utf8 = utf8.finish();
        if !tail_utf8.is_empty() {
            let (emitted, hit) = stop_matcher.push(&tail_utf8);
            if !emitted.is_empty() {
                let d = parser.push(&emitted);
                if !d.tool_calls.is_empty() {
                    has_tool_calls = true;
                }
                if !d.is_empty() {
                    let _ = tx.send(ChatStreamEvent::Delta(d)).await;
                }
            }
            if hit {
                stop_matched = true;
            }
        }
        let tail_stop = stop_matcher.finish();
        if !tail_stop.is_empty() {
            let d = parser.push(&tail_stop);
            if !d.tool_calls.is_empty() {
                has_tool_calls = true;
            }
            if !d.is_empty() {
                let _ = tx.send(ChatStreamEvent::Delta(d)).await;
            }
        }
        let final_delta = parser.finish();
        if !final_delta.tool_calls.is_empty() {
            has_tool_calls = true;
        }
        if !final_delta.is_empty() {
            let _ = tx.send(ChatStreamEvent::Delta(final_delta)).await;
        }

        let (
            produced,
            prompt_n,
            prompt_ms,
            decode_ms,
            finish,
            draft_accepted,
            draft_offered,
            reused,
        ) = done_stats.unwrap_or((produced_local, 0, 0.0, 0.0, "stop".to_string(), 0, 0, 0));

        driver_state
            .metrics
            .record_completion(prompt_n, produced, prompt_ms, decode_ms);

        let finish_reason = map_finish_reason(&finish, has_tool_calls, stop_matched);
        let usage = UsagePayload {
            prompt_tokens: prompt_n,
            completion_tokens: produced,
            total_tokens: prompt_n + produced,
        };
        let timings = TimingsPayload::from_done(
            prompt_n,
            produced,
            prompt_ms,
            decode_ms,
            reused,
            draft_accepted,
            draft_offered,
        );

        let _ = tx
            .send(ChatStreamEvent::Final {
                finish_reason,
                usage,
                timings,
            })
            .await;
    });

    let sse_stream = async_stream::stream! {
        let mut ping = tokio::time::interval(Duration::from_secs(ping_secs));
        ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Consume the immediate first tick.
        ping.tick().await;

        let mut sent_role = false;

        loop {
            tokio::select! {
                _ = ping.tick() => {
                    yield Ok::<Event, Infallible>(Event::default().comment("ping"));
                }
                maybe_item = rx.recv() => {
                    match maybe_item {
                        Some(ChatStreamEvent::Delta(delta)) => {
                            let mut delta_obj = serde_json::Map::new();
                            if !sent_role {
                                delta_obj.insert("role".to_string(), json!("assistant"));
                                sent_role = true;
                            }
                            if !delta.content.is_empty() {
                                delta_obj.insert("content".to_string(), json!(delta.content));
                            }
                            if !delta.reasoning_content.is_empty() {
                                delta_obj.insert("reasoning_content".to_string(), json!(delta.reasoning_content));
                            }
                            if !delta.tool_calls.is_empty() {
                                let indexed: Vec<Value> = delta.tool_calls.iter().enumerate().map(|(idx, tc)| {
                                    json!({
                                        "index": idx,
                                        "id": tc.id,
                                        "type": tc.kind,
                                        "function": {
                                            "name": tc.function.name,
                                            "arguments": tc.function.arguments,
                                        }
                                    })
                                }).collect();
                                delta_obj.insert("tool_calls".to_string(), Value::Array(indexed));
                            }
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": Value::Object(delta_obj),
                                    "finish_reason": Value::Null,
                                }]
                            });
                            yield Ok(Event::default().data(chunk.to_string()));
                        }
                        Some(ChatStreamEvent::Final { finish_reason, usage, timings }) => {
                            let finish_chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason,
                                }]
                            });
                            yield Ok(Event::default().data(finish_chunk.to_string()));

                            // Always emit trailing usage chunk with empty choices array.
                            let usage_chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [],
                                "usage": usage,
                                "timings": timings,
                            });
                            yield Ok(Event::default().data(usage_chunk.to_string()));
                            yield Ok(Event::default().data("[DONE]"));
                            break;
                        }
                        Some(ChatStreamEvent::Error(msg)) => {
                            let err_chunk = json!({
                                "error": {
                                    "message": msg,
                                    "type": "server_error",
                                }
                            });
                            yield Ok(Event::default().data(err_chunk.to_string()));
                            yield Ok(Event::default().data("[DONE]"));
                            break;
                        }
                        None => {
                            break;
                        }
                    }
                }
            }
        }
    };

    Sse::new(sse_stream).into_response()
}

// ---------------------------------------------------------------------------
// POST /v1/completions (legacy text completions)
// ---------------------------------------------------------------------------

enum TextStreamEvent {
    Text(String),
    Final {
        finish_reason: String,
        usage: UsagePayload,
        timings: TimingsPayload,
    },
    Error(String),
}

async fn post_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionsRequest>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let prompt_ids = match req.prompt {
        PromptInput::Text(s) => state.tokenizer.encode(&s, true, true),
        PromptInput::TextList(v) => {
            let joined = v.join("");
            state.tokenizer.encode(&joined, true, true)
        }
        PromptInput::TokenIds(ids) => ids,
    };

    let max_new = match compute_max_new(state.max_context, prompt_ids.len(), req.max_tokens) {
        Ok(n) => n,
        Err(msg) => {
            state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            return api_error(StatusCode::BAD_REQUEST, msg, "invalid_request_error");
        }
    };

    let sampling = build_sampling(
        &state,
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.repeat_penalty,
        req.frequency_penalty,
        req.presence_penalty,
        req.repeat_last_n,
        req.seed,
        req.logit_bias,
    );
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| state.alias.clone());
    let req_id = state.next_request_id("cmpl");
    let created = unix_timestamp();

    let cmd = EngineCommand::Gen {
        max_new,
        sampling,
        turn_at: None,
        ids: prompt_ids,
    };

    if req.stream {
        return handle_text_stream(state, cmd, stops, req_id, created, model_name);
    }

    let mut engine = state.engine.lock().await;
    let _busy = BusyGuard::acquire(Arc::clone(&state.busy));

    if let Err(e) = engine.send_command(&cmd).await {
        state
            .metrics
            .requests_failed
            .fetch_add(1, Ordering::Relaxed);
        return api_error(
            StatusCode::BAD_GATEWAY,
            format!("engine write error: {e}"),
            "server_error",
        );
    }

    let mut utf8 = Utf8Buffer::default();
    let mut stop_matcher = StopMatcher::new(stops);
    let mut text = String::new();
    let mut stop_matched = false;
    let mut produced_local: i64 = 0;
    let mut done_stats: Option<(i64, i64, f64, f64, String, i64, i64, i64)> = None;

    loop {
        match engine.next_event(None).await {
            Ok(EngineEvent::Token(tok)) => {
                if state.tokenizer.is_eos(tok) {
                    stop_matched = true;
                    if state.supports_stop {
                        let _ = engine.stop().await;
                    }
                    drain_until_done(&mut engine).await;
                    break;
                }
                produced_local += 1;
                let piece = state.tokenizer.token_to_piece(tok, false);
                let decoded = utf8.push(&piece);
                if !decoded.is_empty() {
                    let (emitted, hit) = stop_matcher.push(&decoded);
                    text.push_str(&emitted);
                    if hit {
                        stop_matched = true;
                        if state.supports_stop {
                            let _ = engine.stop().await;
                        }
                        drain_until_done(&mut engine).await;
                        break;
                    }
                }
            }
            Ok(EngineEvent::Done {
                produced,
                prompt_n,
                prompt_ms,
                decode_ms,
                finish,
                draft_accepted,
                draft_offered,
                reused,
            }) => {
                done_stats = Some((
                    produced,
                    prompt_n,
                    prompt_ms,
                    decode_ms,
                    finish,
                    draft_accepted,
                    draft_offered,
                    reused,
                ));
                break;
            }
            Ok(EngineEvent::Err(msg)) => {
                state
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, msg, "server_error");
            }
            Ok(EngineEvent::Eof) => {
                state
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                return api_error(StatusCode::BAD_GATEWAY, "engine EOF", "server_error");
            }
            Ok(_) => {}
            Err(e) => {
                state
                    .metrics
                    .requests_failed
                    .fetch_add(1, Ordering::Relaxed);
                return api_error(
                    StatusCode::BAD_GATEWAY,
                    format!("engine read error: {e}"),
                    "server_error",
                );
            }
        }
    }

    let tail_utf8 = utf8.finish();
    if !tail_utf8.is_empty() {
        let (emitted, hit) = stop_matcher.push(&tail_utf8);
        text.push_str(&emitted);
        if hit {
            stop_matched = true;
        }
    }
    text.push_str(&stop_matcher.finish());

    let (produced, prompt_n, prompt_ms, decode_ms, finish, draft_accepted, draft_offered, reused) =
        done_stats.unwrap_or((produced_local, 0, 0.0, 0.0, "stop".to_string(), 0, 0, 0));

    state
        .metrics
        .record_completion(prompt_n, produced, prompt_ms, decode_ms);

    let finish_reason = map_finish_reason(&finish, false, stop_matched);
    let usage = UsagePayload {
        prompt_tokens: prompt_n,
        completion_tokens: produced,
        total_tokens: prompt_n + produced,
    };
    let timings = TimingsPayload::from_done(
        prompt_n,
        produced,
        prompt_ms,
        decode_ms,
        reused,
        draft_accepted,
        draft_offered,
    );

    Json(json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": finish_reason,
        }],
        "usage": usage,
        "timings": timings,
    }))
    .into_response()
}

fn handle_text_stream(
    state: Arc<AppState>,
    cmd: EngineCommand,
    stops: Vec<String>,
    req_id: String,
    created: u64,
    model_name: String,
) -> Response {
    let (tx, mut rx) = mpsc::channel::<TextStreamEvent>(64);
    let ping_secs = state.config.sse_ping_interval.max(1);

    let driver_state = Arc::clone(&state);
    tokio::spawn(async move {
        let engine_arc = Arc::clone(&driver_state.engine);
        let mut engine: OwnedMutexGuard<EngineProcess> = engine_arc.lock_owned().await;
        let _busy = BusyGuard::acquire(Arc::clone(&driver_state.busy));

        if tx.is_closed() {
            return;
        }
        if let Err(e) = engine.send_command(&cmd).await {
            driver_state
                .metrics
                .requests_failed
                .fetch_add(1, Ordering::Relaxed);
            let _ = tx.send(TextStreamEvent::Error(e.to_string())).await;
            return;
        }

        let mut utf8 = Utf8Buffer::default();
        let mut stop_matcher = StopMatcher::new(stops);
        let mut stop_matched = false;
        let mut produced_local: i64 = 0;
        let mut done_stats: Option<(i64, i64, f64, f64, String, i64, i64, i64)> = None;

        loop {
            let ev = tokio::select! {
                biased;
                _ = tx.closed() => {
                    if driver_state.supports_stop {
                        let _ = engine.stop().await;
                    }
                    drain_until_done(&mut engine).await;
                    return;
                }
                res = engine.next_event(None) => res,
            };

            match ev {
                Ok(EngineEvent::Token(tok)) => {
                    if driver_state.tokenizer.is_eos(tok) {
                        stop_matched = true;
                        if driver_state.supports_stop {
                            let _ = engine.stop().await;
                        }
                        done_stats = drain_until_done(&mut engine).await;
                        break;
                    }
                    produced_local += 1;
                    let piece = driver_state.tokenizer.token_to_piece(tok, true);
                    let decoded = utf8.push(&piece);
                    if !decoded.is_empty() {
                        let (emitted, hit) = stop_matcher.push(&decoded);
                        if !emitted.is_empty()
                            && tx.send(TextStreamEvent::Text(emitted)).await.is_err()
                        {
                            if driver_state.supports_stop {
                                let _ = engine.stop().await;
                            }
                            drain_until_done(&mut engine).await;
                            return;
                        }
                        if hit {
                            stop_matched = true;
                            if driver_state.supports_stop {
                                let _ = engine.stop().await;
                            }
                            drain_until_done(&mut engine).await;
                            break;
                        }
                    }
                }
                Ok(EngineEvent::Done {
                    produced,
                    prompt_n,
                    prompt_ms,
                    decode_ms,
                    finish,
                    draft_accepted,
                    draft_offered,
                    reused,
                }) => {
                    done_stats = Some((
                        produced,
                        prompt_n,
                        prompt_ms,
                        decode_ms,
                        finish,
                        draft_accepted,
                        draft_offered,
                        reused,
                    ));
                    break;
                }
                Ok(EngineEvent::Err(msg)) => {
                    driver_state
                        .metrics
                        .requests_failed
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(TextStreamEvent::Error(msg)).await;
                    return;
                }
                Ok(EngineEvent::Eof) => {
                    driver_state
                        .metrics
                        .requests_failed
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = tx
                        .send(TextStreamEvent::Error("engine EOF".to_string()))
                        .await;
                    return;
                }
                Ok(_) => {}
                Err(e) => {
                    driver_state
                        .metrics
                        .requests_failed
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = tx.send(TextStreamEvent::Error(e.to_string())).await;
                    return;
                }
            }
        }

        let tail_utf8 = utf8.finish();
        if !tail_utf8.is_empty() {
            let (emitted, hit) = stop_matcher.push(&tail_utf8);
            if !emitted.is_empty() {
                let _ = tx.send(TextStreamEvent::Text(emitted)).await;
            }
            if hit {
                stop_matched = true;
            }
        }
        let tail_stop = stop_matcher.finish();
        if !tail_stop.is_empty() {
            let _ = tx.send(TextStreamEvent::Text(tail_stop)).await;
        }

        let (
            produced,
            prompt_n,
            prompt_ms,
            decode_ms,
            finish,
            draft_accepted,
            draft_offered,
            reused,
        ) = done_stats.unwrap_or((produced_local, 0, 0.0, 0.0, "stop".to_string(), 0, 0, 0));

        driver_state
            .metrics
            .record_completion(prompt_n, produced, prompt_ms, decode_ms);

        let finish_reason = map_finish_reason(&finish, false, stop_matched);
        let usage = UsagePayload {
            prompt_tokens: prompt_n,
            completion_tokens: produced,
            total_tokens: prompt_n + produced,
        };
        let timings = TimingsPayload::from_done(
            prompt_n,
            produced,
            prompt_ms,
            decode_ms,
            reused,
            draft_accepted,
            draft_offered,
        );
        let _ = tx
            .send(TextStreamEvent::Final {
                finish_reason,
                usage,
                timings,
            })
            .await;
    });

    let sse_stream = async_stream::stream! {
        let mut ping = tokio::time::interval(Duration::from_secs(ping_secs));
        ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ping.tick().await;

        loop {
            tokio::select! {
                _ = ping.tick() => {
                    yield Ok::<Event, Infallible>(Event::default().comment("ping"));
                }
                maybe_item = rx.recv() => {
                    match maybe_item {
                        Some(TextStreamEvent::Text(t)) => {
                            let chunk = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "text": t,
                                    "finish_reason": Value::Null,
                                }]
                            });
                            yield Ok(Event::default().data(chunk.to_string()));
                        }
                        Some(TextStreamEvent::Final { finish_reason, usage, timings }) => {
                            let finish_chunk = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "text": "",
                                    "finish_reason": finish_reason,
                                }]
                            });
                            yield Ok(Event::default().data(finish_chunk.to_string()));

                            let usage_chunk = json!({
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [],
                                "usage": usage,
                                "timings": timings,
                            });
                            yield Ok(Event::default().data(usage_chunk.to_string()));
                            yield Ok(Event::default().data("[DONE]"));
                            break;
                        }
                        Some(TextStreamEvent::Error(msg)) => {
                            let err_chunk = json!({
                                "error": {
                                    "message": msg,
                                    "type": "server_error",
                                }
                            });
                            yield Ok(Event::default().data(err_chunk.to_string()));
                            yield Ok(Event::default().data("[DONE]"));
                            break;
                        }
                        None => break,
                    }
                }
            }
        }
    };

    Sse::new(sse_stream).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_buffer_handles_split_multibyte() {
        let mut b = Utf8Buffer::default();
        // U+1F600 (😀) = F0 9F 98 80
        assert_eq!(b.push(&[0xF0, 0x9F]), "");
        assert_eq!(b.push(&[0x98]), "");
        assert_eq!(b.push(&[0x80, b'!']), "😀!");
        assert_eq!(b.finish(), "");
    }

    #[test]
    fn stop_matcher_holds_partial_prefix_and_truncates_on_match() {
        let mut sm = StopMatcher::new(vec!["STOP".to_string()]);
        let (a, hit) = sm.push("Hello ST");
        assert!(!hit);
        assert_eq!(a, "Hello");
        let (b, hit) = sm.push("OP world");
        assert!(hit);
        assert_eq!(b, " ");
        assert_eq!(sm.finish(), "");
    }
}
