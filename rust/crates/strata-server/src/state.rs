//! Shared server state, engine lifecycle, and Prometheus metrics.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use strata_gguf::GgufFile;
use strata_protocol::EngineProcess;
use strata_tokenizer::{ChatTemplateEngine, ParserDialect, Tokenizer};
use tokio::sync::Mutex;

use crate::cli::ServerConfig;
use crate::vision::{PictureCache, VisionWorker, VisionWorkerConfig};

/// Tokens reserved from the engine's context window for safety.
pub const ENGINE_CONTEXT_RESERVE: i64 = 8;

/// Default picture cache byte cap (1 GiB).
pub const DEFAULT_PICTURE_CACHE_BYTES: usize = 1 << 30;

#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_failed: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    /// Accumulated prompt processing time in microseconds.
    pub prompt_us_total: AtomicU64,
    /// Accumulated decode time in microseconds.
    pub decode_us_total: AtomicU64,
}

impl ServerMetrics {
    pub fn record_completion(&self, prompt_n: i64, produced: i64, prompt_ms: f64, decode_ms: f64) {
        if prompt_n > 0 {
            self.prompt_tokens_total
                .fetch_add(prompt_n as u64, Ordering::Relaxed);
        }
        if produced > 0 {
            self.completion_tokens_total
                .fetch_add(produced as u64, Ordering::Relaxed);
        }
        if prompt_ms > 0.0 {
            self.prompt_us_total
                .fetch_add((prompt_ms * 1000.0) as u64, Ordering::Relaxed);
        }
        if decode_ms > 0.0 {
            self.decode_us_total
                .fetch_add((decode_ms * 1000.0) as u64, Ordering::Relaxed);
        }
    }
}

pub struct AppState {
    pub config: ServerConfig,
    pub alias: String,
    pub max_context: i64,
    pub supports_stop: bool,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplateEngine,
    pub dialect: ParserDialect,
    pub engine: Arc<Mutex<EngineProcess>>,
    pub busy: Arc<AtomicBool>,
    pub picture_cache: PictureCache,
    pub vision_worker: Mutex<Option<VisionWorker>>,
    pub metrics: ServerMetrics,
    pub req_counter: AtomicU64,
}

impl AppState {
    /// Load GGUF metadata/tokenizer, spawn the engine child process, wait for `READY`,
    /// and construct shared `AppState`.
    pub async fn start(
        config: ServerConfig,
        extra_env: Option<&HashMap<String, String>>,
    ) -> Result<Arc<Self>> {
        let gguf = GgufFile::open(&config.model)
            .with_context(|| format!("opening model GGUF {}", config.model.display()))?;
        let tokenizer = Tokenizer::from_gguf(&gguf).context("loading tokenizer from GGUF")?;

        let template_src = if let Some(ref tpl_path) = config.chat_template_file {
            std::fs::read_to_string(tpl_path).with_context(|| {
                format!("reading --chat-template-file {}", tpl_path.display())
            })?
        } else {
            tokenizer.chat_template().unwrap_or("").to_string()
        };

        let chat_template =
            ChatTemplateEngine::new(template_src).context("initializing chat template engine")?;
        let dialect = chat_template.detect_dialect(gguf.architecture());

        let mut engine = EngineProcess::spawn(&config.engine, &config.engine_args, extra_env)
            .with_context(|| format!("spawning engine {}", config.engine.display()))?;
        let max_context = engine
            .wait_ready(Duration::from_secs(300))
            .await
            .context("waiting for engine READY")?;
        let supports_stop = engine.supports_stop;

        let alias = config.effective_alias();
        let picture_cache = PictureCache::new(config.picture_cache, DEFAULT_PICTURE_CACHE_BYTES);

        let vision_worker = match (
            config.mmproj_swap.as_ref(),
            config.mmproj.as_ref(),
            config.mmproj_swap_vocab.as_ref(),
        ) {
            (Some(worker_exe), Some(mmproj), Some(vocab_gguf)) => {
                Some(VisionWorker::new(VisionWorkerConfig {
                    worker_exe: worker_exe.clone(),
                    mmproj: mmproj.clone(),
                    vocab_gguf: vocab_gguf.clone(),
                    swap_mib: config.mmproj_swap_mib,
                    swap_idle: Duration::from_secs(config.mmproj_swap_idle),
                }))
            }
            _ => None,
        };

        Ok(Arc::new(Self {
            config,
            alias,
            max_context,
            supports_stop,
            tokenizer,
            chat_template,
            dialect,
            engine: Arc::new(Mutex::new(engine)),
            busy: Arc::new(AtomicBool::new(false)),
            picture_cache,
            vision_worker: Mutex::new(vision_worker),
            metrics: ServerMetrics::default(),
            req_counter: AtomicU64::new(1),
        }))
    }

    pub fn next_request_id(&self, prefix: &str) -> String {
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{n}")
    }

    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Relaxed)
    }

    pub async fn shutdown(&self) {
        let mut engine = self.engine.lock().await;
        if let Some(ref mut vw) = *self.vision_worker.lock().await {
            let _ = vw.stop_and_restore(&mut engine).await;
        }
        engine.quit().await;
    }
}
