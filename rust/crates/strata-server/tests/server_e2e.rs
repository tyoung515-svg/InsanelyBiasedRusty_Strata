//! End-to-end async HTTP tests for `strata-server` against `frontend/tests/fake-engine.py`
//! and `third_party/llama.cpp/models/ggml-vocab-qwen35.gguf`.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Value};
use strata_server::cli::ServerConfig;
use strata_server::http::build_router;
use strata_server::state::AppState;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Minimal async HTTP/1.1 client over `TcpStream` (no proxy, handles Content-Length and chunked).
async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    auth_bearer: Option<&str>,
    body: Option<&str>,
) -> (u16, HashMap<String, String>, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let body_bytes = body.unwrap_or("").as_bytes();
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n"
    );
    if let Some(tok) = auth_bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).await.unwrap();
    }
    stream.flush().await.unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let raw_str = String::from_utf8_lossy(&raw).into_owned();
    let (head, rest) = raw_str
        .split_once("\r\n\r\n")
        .expect("valid HTTP response");

    let mut lines = head.lines();
    let status_line = lines.next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status");

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let decoded_body = if headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        decode_chunked(rest)
    } else {
        rest.to_string()
    };

    (status, headers, decoded_body)
}

fn decode_chunked(input: &str) -> String {
    let mut out = String::new();
    let mut s = input;
    loop {
        let Some((size_line, rest)) = s.split_once("\r\n") else {
            break;
        };
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        if size == 0 {
            break;
        }
        if rest.len() < size {
            out.push_str(rest);
            break;
        }
        out.push_str(&rest[..size]);
        s = rest[size..].strip_prefix("\r\n").unwrap_or(&rest[size..]);
    }
    out
}

fn find_vocab_fixture(root: &PathBuf) -> PathBuf {
    let rel = PathBuf::from("third_party")
        .join("llama.cpp")
        .join("models")
        .join("ggml-vocab-qwen35.gguf");
    let direct = root.join(&rel);
    if direct.is_file() {
        return direct;
    }
    if let Some(parent) = root.parent() {
        let sibling = parent.join(&rel);
        if sibling.is_file() {
            return sibling;
        }
    }
    // Fallback: synthesize a tiny valid GGUF vocab file so tests still run without submodules.
    let synth = std::env::temp_dir().join(format!(
        "strata_server_e2e_vocab_{}.gguf",
        std::process::id()
    ));
    if !synth.is_file() {
        let mut w = strata_gguf::GgufWriter::new("qwen2");
        let mut tokens: Vec<String> = (0..10000).map(|i| format!("t{i}")).collect();
        tokens[0] = "!".to_string();
        tokens[11] = ",".to_string();
        tokens[1879] = " world".to_string();
        tokens[9707] = "Hello".to_string();
        w.add_string_array("tokenizer.ggml.tokens", &tokens);
        w.add_u32("tokenizer.ggml.eos_token_id", 9999);
        w.write_to_file(&synth).expect("write synthetic vocab gguf");
    }
    synth
}

async fn spawn_test_server(
    api_key: Option<&str>,
    fake_tokens: &str,
) -> (SocketAddr, Arc<AppState>, tokio::task::JoinHandle<()>) {
    let root = repo_root();
    let fake_engine = root.join("frontend").join("tests").join("fake-engine.py");
    let vocab_model = find_vocab_fixture(&root);
    assert!(
        fake_engine.is_file(),
        "missing fake-engine.py at {}",
        fake_engine.display()
    );

    let mut cfg = ServerConfig::default();
    cfg.engine = fake_engine;
    cfg.model = vocab_model;
    cfg.alias = Some("fake".to_string());
    cfg.api_key = api_key.map(|s| s.to_string());
    cfg.engine_args = vec!["--max-context".to_string(), "4096".to_string(), "--serve".to_string()];

    let mut env = HashMap::new();
    env.insert("FAKE_TOKENS".to_string(), fake_tokens.to_string());
    env.insert("FAKE_CONTEXT".to_string(), "4096".to_string());

    let state = AppState::start(cfg, Some(&env))
        .await
        .expect("AppState::start");
    let router = build_router(Arc::clone(&state));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (addr, state, handle)
}

#[tokio::test]
async fn e2e_health_models_metrics_and_chat_streaming() {
    let (addr, state, handle) = spawn_test_server(None, "9707,11,1879,0").await;
    let expected_text = state.tokenizer.decode(&[9707, 11, 1879, 0], false);
    assert!(!expected_text.is_empty());

    // 1. GET /health
    let (status, _, body) = http_request(addr, "GET", "/health", None, None).await;
    assert_eq!(status, 200);
    let h: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(h["status"], "ok");
    assert_eq!(h["service"], "strata");
    assert_eq!(h["loaded"], true);
    assert_eq!(h["busy"], false);
    assert_eq!(h["model"], "fake");
    assert_eq!(h["max_context"], 4096);

    // 2. GET /v1/models
    let (status, _, body) = http_request(addr, "GET", "/v1/models", None, None).await;
    assert_eq!(status, 200);
    let m: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(m["object"], "list");
    assert_eq!(m["data"][0]["id"], "fake");
    assert_eq!(m["data"][0]["owned_by"], "strata");

    // 3. GET /props
    let (status, _, body) = http_request(addr, "GET", "/props", None, None).await;
    assert_eq!(status, 200);
    let props: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(props["model_alias"], "fake");
    assert_eq!(props["total_slots"], 1);
    assert_eq!(props["n_ctx"], 4096);

    // 4. POST /tokenize & /detokenize
    let (status, _, body) = http_request(
        addr,
        "POST",
        "/tokenize",
        None,
        Some(&json!({"content": "hi"}).to_string()),
    )
    .await;
    assert_eq!(status, 200);
    let tok_resp: Value = serde_json::from_str(&body).unwrap();
    assert!(tok_resp["tokens"].is_array());

    let (status, _, body) = http_request(
        addr,
        "POST",
        "/detokenize",
        None,
        Some(&json!({"tokens": [9707, 11, 1879, 0]}).to_string()),
    )
    .await;
    assert_eq!(status, 200);
    let detok_resp: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(detok_resp["content"], expected_text);

    // 5. POST /v1/chat/completions (non-streaming)
    let req_body = json!({
        "model": "fake",
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
        "temperature": 0
    })
    .to_string();
    let (status, _, body) =
        http_request(addr, "POST", "/v1/chat/completions", None, Some(&req_body)).await;
    assert_eq!(status, 200, "body={body}");
    let r: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(r["object"], "chat.completion");
    assert_eq!(r["choices"][0]["message"]["role"], "assistant");
    assert_eq!(r["choices"][0]["message"]["content"], expected_text);
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert_eq!(r["usage"]["completion_tokens"], 4);
    assert!(r["timings"]["predicted_n"].as_i64() == Some(4));

    // 6. POST /v1/chat/completions (streaming SSE)
    let stream_req = json!({
        "model": "fake",
        "stream": true,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32
    })
    .to_string();
    let (status, headers, sse_body) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        None,
        Some(&stream_req),
    )
    .await;
    assert_eq!(status, 200);
    assert!(
        headers
            .get("content-type")
            .map(|ct| ct.contains("text/event-stream"))
            .unwrap_or(false),
        "expected text/event-stream, got {:?}",
        headers.get("content-type")
    );

    let mut chunks: Vec<Value> = Vec::new();
    let mut saw_done = false;
    for raw_line in sse_body.lines() {
        let line = raw_line.trim();
        if line == "data: [DONE]" {
            saw_done = true;
        } else if let Some(payload) = line.strip_prefix("data: ") {
            if payload.starts_with('{') {
                chunks.push(serde_json::from_str(payload).expect("valid SSE JSON chunk"));
            }
        }
    }
    assert!(saw_done, "missing data: [DONE] in SSE:\n{sse_body}");
    assert!(!chunks.is_empty(), "expected SSE chunks");

    let mut joined = String::new();
    for c in &chunks {
        if let Some(arr) = c["choices"].as_array() {
            if let Some(first) = arr.first() {
                if let Some(s) = first["delta"]["content"].as_str() {
                    joined.push_str(s);
                }
            }
        }
    }
    assert_eq!(joined, expected_text);

    // Trailing usage chunk must have choices: [] and usage.completion_tokens == 4.
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 4);
    assert!(last["timings"].is_object());

    // 7. GET /metrics
    let (status, _, metrics_body) = http_request(addr, "GET", "/metrics", None, None).await;
    assert_eq!(status, 200);
    assert!(metrics_body.contains("strata_requests_total 2"));
    assert!(metrics_body.contains("strata_completion_tokens_total 8"));
    assert!(metrics_body.contains("strata_picture_cache_hits_total 0"));

    state.shutdown().await;
    handle.abort();
}

#[tokio::test]
async fn e2e_api_key_auth_on_v1_routes() {
    let (addr, state, handle) = spawn_test_server(Some("top-secret-key"), "9707").await;

    // /health does not require auth
    let (status, _, _) = http_request(addr, "GET", "/health", None, None).await;
    assert_eq!(status, 200);

    // /v1/models without key -> 401
    let (status, _, _) = http_request(addr, "GET", "/v1/models", None, None).await;
    assert_eq!(status, 401);

    // /v1/models with wrong key -> 401
    let (status, _, _) = http_request(addr, "GET", "/v1/models", Some("wrong"), None).await;
    assert_eq!(status, 401);

    // /v1/models with valid key -> 200
    let (status, _, _) =
        http_request(addr, "GET", "/v1/models", Some("top-secret-key"), None).await;
    assert_eq!(status, 200);

    state.shutdown().await;
    handle.abort();
}

#[tokio::test]
async fn e2e_completions_and_stop_string() {
    let (addr, state, handle) = spawn_test_server(None, "9707,11,1879,0").await;

    // Non-streaming /v1/completions with stop string "," -> should truncate to "Hello"
    let req_body = json!({
        "model": "fake",
        "prompt": "Say hello",
        "max_tokens": 32,
        "temperature": 0,
        "stop": [","]
    })
    .to_string();
    let (status, _, body) =
        http_request(addr, "POST", "/v1/completions", None, Some(&req_body)).await;
    assert_eq!(status, 200, "body={body}");
    let r: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(r["object"], "text_completion");
    assert_eq!(r["choices"][0]["text"], "Hello");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");

    // Streaming /v1/completions without stop
    let expected_text = state.tokenizer.decode(&[9707, 11, 1879, 0], false);
    let stream_req = json!({
        "model": "fake",
        "prompt": "Say hello",
        "max_tokens": 32,
        "stream": true
    })
    .to_string();
    let (status, _, sse_body) =
        http_request(addr, "POST", "/v1/completions", None, Some(&stream_req)).await;
    assert_eq!(status, 200);
    let mut joined = String::new();
    let mut saw_done = false;
    let mut last_chunk: Option<Value> = None;
    for raw_line in sse_body.lines() {
        let line = raw_line.trim();
        if line == "data: [DONE]" {
            saw_done = true;
        } else if let Some(payload) = line.strip_prefix("data: ") {
            if payload.starts_with('{') {
                let v: Value = serde_json::from_str(payload).unwrap();
                if let Some(t) = v["choices"][0]["text"].as_str() {
                    joined.push_str(t);
                }
                last_chunk = Some(v);
            }
        }
    }
    assert!(saw_done);
    assert_eq!(joined, expected_text);
    let last = last_chunk.unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 4);

    state.shutdown().await;
    handle.abort();
}
