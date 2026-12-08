//! Picture embedding LRU cache (port of `frontend/picture_cache.hpp`)
//! and `strata-vision-worker` sidecar client with `CACHE <MiB>` VRAM swap coordination.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use strata_protocol::{EngineCommand, EngineProcess, Sve1Record};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

#[derive(Debug, Clone, PartialEq)]
pub struct PictureRows {
    pub n_tok: i32,
    pub nx: i32,
    pub ny: i32,
    pub width: i32,
    pub embd: Vec<f32>,
}

impl PictureRows {
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<PictureRows>() + self.embd.len() * std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct CacheInner {
    max_entries: usize,
    max_bytes: usize,
    bytes: usize,
    stats: Stats,
    /// Least recently used at front, most recently used at back.
    order: VecDeque<String>,
    items: HashMap<String, Arc<PictureRows>>,
}

/// Thread-safe LRU cache of encoded picture rows keyed by SHA-256 hex digest.
///
/// Mirrors `strata_frontend::PictureCache` in `frontend/picture_cache.hpp`:
/// - Two limits: `max_entries` and `max_bytes`.
/// - Always keeps the newest entry even if alone over `max_bytes`.
/// - `max_entries == 0` disables caching (`put` returns `Arc` uncached).
pub struct PictureCache {
    inner: Mutex<CacheInner>,
}

impl PictureCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(CacheInner {
                max_entries,
                max_bytes,
                bytes: 0,
                stats: Stats::default(),
                order: VecDeque::new(),
                items: HashMap::new(),
            }),
        }
    }

    pub fn configure(&self, max_entries: usize, max_bytes: usize) {
        let mut g = self.inner.lock().unwrap();
        g.max_entries = max_entries;
        g.max_bytes = max_bytes;
        g.items.clear();
        g.order.clear();
        g.bytes = 0;
    }

    pub fn enabled(&self) -> bool {
        self.inner.lock().unwrap().max_entries > 0
    }

    pub fn max_entries(&self) -> usize {
        self.inner.lock().unwrap().max_entries
    }

    pub fn max_bytes(&self) -> usize {
        self.inner.lock().unwrap().max_bytes
    }

    pub fn find(&self, key: &str) -> Option<Arc<PictureRows>> {
        let mut g = self.inner.lock().unwrap();
        let rows = match g.items.get(key) {
            Some(r) => Arc::clone(r),
            None => {
                g.stats.misses += 1;
                return None;
            }
        };
        if let Some(pos) = g.order.iter().position(|k| k == key) {
            g.order.remove(pos);
        }
        g.order.push_back(key.to_string());
        g.stats.hits += 1;
        Some(rows)
    }

    pub fn put(&self, key: &str, rows: PictureRows) -> Arc<PictureRows> {
        let shared = Arc::new(rows);
        let mut g = self.inner.lock().unwrap();
        if g.max_entries == 0 || key.is_empty() {
            return shared;
        }
        Self::drop_locked(&mut g, key);
        g.bytes += shared.bytes();
        g.order.push_back(key.to_string());
        g.items.insert(key.to_string(), Arc::clone(&shared));
        Self::evict_locked(&mut g);
        shared
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> usize {
        self.inner.lock().unwrap().bytes
    }

    pub fn stats(&self) -> Stats {
        self.inner.lock().unwrap().stats
    }

    /// First 64 bits of the SHA-256 hex digest. Returns 0 if `< 16` chars or not valid hex.
    pub fn engine_key(sha256_hex: &str) -> u64 {
        if sha256_hex.len() < 16 {
            return 0;
        }
        let head = &sha256_hex[..16];
        if !head.bytes().all(|b| b.is_ascii_hexdigit()) {
            return 0;
        }
        u64::from_str_radix(head, 16).unwrap_or(0)
    }

    pub fn hex(v: u64) -> String {
        format!("{v:016x}")
    }

    /// `"<hex>,<hex>,..."` for the `GENI` line; empty if any key is 0.
    pub fn hex_list(keys: &[u64]) -> String {
        let mut out = String::new();
        for (i, &k) in keys.iter().enumerate() {
            if k == 0 {
                return String::new();
            }
            if i > 0 {
                out.push(',');
            }
            out.push_str(&Self::hex(k));
        }
        out
    }

    fn drop_locked(g: &mut CacheInner, key: &str) {
        if let Some(old) = g.items.remove(key) {
            g.bytes = g.bytes.saturating_sub(old.bytes());
            if let Some(pos) = g.order.iter().position(|k| k == key) {
                g.order.remove(pos);
            }
        }
    }

    fn evict_locked(g: &mut CacheInner) {
        while g.items.len() > 1 && (g.items.len() > g.max_entries || g.bytes > g.max_bytes) {
            if let Some(lru_key) = g.order.pop_front() {
                if let Some(old) = g.items.remove(&lru_key) {
                    g.bytes = g.bytes.saturating_sub(old.bytes());
                }
                g.stats.evictions += 1;
            } else {
                break;
            }
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}_{}_{n}.{ext}", std::process::id()))
}

/// Write a list of `PictureRows` as concatenated `SVE1` records to a temp file for `GENI`.
pub fn write_sve1_temp_file(pictures: &[Arc<PictureRows>]) -> Result<PathBuf> {
    let path = unique_temp_path("strata_sve1", "bin");
    let mut f = std::fs::File::create(&path)
        .with_context(|| format!("creating SVE1 temp file {}", path.display()))?;
    for pic in pictures {
        let rec = Sve1Record::new(pic.n_tok, pic.nx, pic.ny, pic.width, pic.embd.clone())
            .context("building SVE1 record")?;
        rec.write_to(&mut f).context("writing SVE1 record")?;
    }
    Ok(path)
}

#[derive(Debug, Clone)]
pub struct VisionWorkerConfig {
    pub worker_exe: PathBuf,
    pub mmproj: PathBuf,
    pub vocab_gguf: PathBuf,
    pub swap_mib: i32,
    pub swap_idle: Duration,
}

struct RunningWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    width: i32,
    last_used: Instant,
}

/// Sidecar client for `strata-vision-worker` (`READY <width>`, `ENC <img_file> <rows_file>` -> `OK <rows> <ms>`).
pub struct VisionWorker {
    cfg: VisionWorkerConfig,
    running: Option<RunningWorker>,
}

impl VisionWorker {
    pub fn new(cfg: VisionWorkerConfig) -> Self {
        Self { cfg, running: None }
    }

    pub fn is_running(&self) -> bool {
        self.running.is_some()
    }

    /// Ensure the worker is started, coordinating `CACHE <MiB>` with the engine first if needed.
    pub async fn ensure_started(&mut self, engine: &mut EngineProcess) -> Result<i32> {
        if let Some(ref w) = self.running {
            return Ok(w.width);
        }

        if self.cfg.swap_mib > 0 {
            engine
                .send_command(&EngineCommand::Cache {
                    mib: self.cfg.swap_mib,
                })
                .await
                .context("sending CACHE <MiB> to engine")?;
            // Wait for engine acknowledgment (`CACHE ...` or `OK ...`).
            let _ = engine.next_event(Some(Duration::from_secs(30))).await?;
        }

        let worker = self.spawn_worker().await?;
        let width = worker.width;
        self.running = Some(worker);
        Ok(width)
    }

    /// Stop the worker (sending `QUIT`) and restore the engine's expert cache (`CACHE 0`).
    pub async fn stop_and_restore(&mut self, engine: &mut EngineProcess) -> Result<()> {
        if let Some(mut w) = self.running.take() {
            let _ = w.stdin.write_all(b"QUIT\n").await;
            let _ = w.stdin.flush().await;
            let _ = tokio::time::timeout(Duration::from_secs(5), w.child.wait()).await;
            let _ = w.child.kill().await;

            if self.cfg.swap_mib > 0 {
                engine
                    .send_command(&EngineCommand::Cache { mib: 0 })
                    .await
                    .context("sending CACHE 0 to engine")?;
                let _ = engine.next_event(Some(Duration::from_secs(30))).await?;
            }
        }
        Ok(())
    }

    /// Reclaim VRAM if the worker has been idle longer than `swap_idle`.
    pub async fn maybe_evict_idle(&mut self, engine: &mut EngineProcess) -> Result<()> {
        let should_stop = self
            .running
            .as_ref()
            .map(|w| w.last_used.elapsed() >= self.cfg.swap_idle)
            .unwrap_or(false);
        if should_stop {
            self.stop_and_restore(engine).await?;
        }
        Ok(())
    }

    /// Encode raw image bytes (checking `cache` first), returning `(Arc<PictureRows>, engine_key)`.
    pub async fn encode_image(
        &mut self,
        img_bytes: &[u8],
        cache: &PictureCache,
        engine: &mut EngineProcess,
    ) -> Result<(Arc<PictureRows>, u64)> {
        let key = sha256_hex(img_bytes);
        let ekey = PictureCache::engine_key(&key);
        if let Some(hit) = cache.find(&key) {
            return Ok((hit, ekey));
        }

        let width = self.ensure_started(engine).await?;
        let img_path = unique_temp_path("strata_img", "bin");
        let rows_path = unique_temp_path("strata_rows", "f32");
        tokio::fs::write(&img_path, img_bytes)
            .await
            .context("writing temp image file")?;

        let encode_res = self.send_enc(&img_path, &rows_path, width).await;
        let _ = tokio::fs::remove_file(&img_path).await;
        let _ = tokio::fs::remove_file(&rows_path).await;

        let rows = encode_res?;
        let cached = cache.put(&key, rows);
        Ok((cached, ekey))
    }

    async fn spawn_worker(&self) -> Result<RunningWorker> {
        let mut cmd = Command::new(&self.cfg.worker_exe);
        cmd.arg("--mmproj")
            .arg(&self.cfg.mmproj)
            .arg("--model")
            .arg(&self.cfg.vocab_gguf)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "spawning vision worker {}",
                self.cfg.worker_exe.display()
            )
        })?;
        let stdin = child.stdin.take().context("vision worker stdin")?;
        let stdout = BufReader::new(child.stdout.take().context("vision worker stdout")?);
        let mut worker = RunningWorker {
            child,
            stdin,
            stdout,
            width: 0,
            last_used: Instant::now(),
        };

        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(120), worker.stdout.read_line(&mut line))
            .await
            .context("timeout waiting for vision worker READY")??;
        if n == 0 {
            bail!("vision worker exited before READY");
        }
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("READY ") {
            let width = rest
                .trim()
                .parse::<i32>()
                .with_context(|| format!("invalid vision worker width: {trimmed}"))?;
            worker.width = width;
            Ok(worker)
        } else {
            bail!("vision worker failed to start: {trimmed}");
        }
    }

    async fn send_enc(
        &mut self,
        img_path: &Path,
        rows_path: &Path,
        width: i32,
    ) -> Result<PictureRows> {
        let w = self.running.as_mut().context("vision worker not running")?;
        let cmd = format!("ENC {} {}\n", img_path.display(), rows_path.display());
        w.stdin.write_all(cmd.as_bytes()).await?;
        w.stdin.flush().await?;

        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(120), w.stdout.read_line(&mut line))
            .await
            .context("timeout waiting for vision worker ENC response")??;
        if n == 0 {
            bail!("vision worker exited during ENC");
        }
        w.last_used = Instant::now();
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("OK ") {
            let mut parts = rest.split_whitespace();
            let n_tok = parts
                .next()
                .and_then(|s| s.parse::<i32>().ok())
                .with_context(|| format!("bad OK line from vision worker: {trimmed}"))?;
            let raw = tokio::fs::read(rows_path)
                .await
                .context("reading vision worker rows file")?;
            let expected_floats = (n_tok as usize) * (width as usize);
            if raw.len() != expected_floats * 4 {
                bail!(
                    "vision worker rows size mismatch: got {} bytes, expected {}",
                    raw.len(),
                    expected_floats * 4
                );
            }
            let embd: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Ok(PictureRows {
                n_tok,
                nx: n_tok,
                ny: 1,
                width,
                embd,
            })
        } else if let Some(err) = trimmed.strip_prefix("ERR ") {
            bail!("vision worker error: {err}");
        } else {
            bail!("unexpected vision worker response: {trimmed}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_rows(n_tok: i32, width: i32, fill: f32) -> PictureRows {
        PictureRows {
            n_tok,
            nx: n_tok,
            ny: 1,
            width,
            embd: vec![fill; (n_tok * width) as usize],
        }
    }

    #[test]
    fn picture_cache_hits_misses_and_lru_eviction() {
        let cache = PictureCache::new(2, 1 << 20);
        assert!(cache.enabled());
        assert!(cache.find("a").is_none());
        assert_eq!(cache.stats(), Stats { hits: 0, misses: 1, evictions: 0 });

        let a = cache.put("a", mk_rows(2, 4, 1.0));
        let b = cache.put("b", mk_rows(2, 4, 2.0));
        assert_eq!(cache.len(), 2);

        // Touch "a" so "b" becomes LRU.
        let a_hit = cache.find("a").unwrap();
        assert!(Arc::ptr_eq(&a, &a_hit));
        assert_eq!(cache.stats().hits, 1);

        // Inserting "c" should evict "b", keeping "a" and "c".
        let _c = cache.put("c", mk_rows(2, 4, 3.0));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.find("b").is_none());
        assert!(cache.find("a").is_some());
        assert!(cache.find("c").is_some());
        // Caller still holds `b` safely.
        assert_eq!(b.embd[0], 2.0);
    }

    #[test]
    fn picture_cache_keeps_single_oversized_entry() {
        let big = mk_rows(10, 10, 7.0);
        let small_limit = big.bytes() / 2;
        let cache = PictureCache::new(4, small_limit);

        let _ = cache.put("first", mk_rows(1, 1, 1.0));
        let kept = cache.put("huge", big);
        // "first" was evicted, "huge" stays even though it exceeds max_bytes.
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.stats().evictions, 1);
        let found = cache.find("huge").unwrap();
        assert!(Arc::ptr_eq(&kept, &found));
    }

    #[test]
    fn picture_cache_disabled_when_zero() {
        let cache = PictureCache::new(0, 1 << 20);
        assert!(!cache.enabled());
        let r = cache.put("x", mk_rows(1, 2, 3.0));
        assert_eq!(r.embd, vec![3.0, 3.0]);
        assert_eq!(cache.len(), 0);
        assert!(cache.find("x").is_none());
    }

    #[test]
    fn engine_key_and_hex_list() {
        assert_eq!(PictureCache::engine_key("short"), 0);
        assert_eq!(PictureCache::engine_key("zzzzzzzzzzzzzzzz"), 0);
        let k1 = PictureCache::engine_key("0123456789abcdef9999");
        assert_eq!(k1, 0x0123_4567_89ab_cdef);
        let k2 = PictureCache::engine_key("fedcba9876543210");
        assert_eq!(k2, 0xfedc_ba98_7654_3210);

        assert_eq!(
            PictureCache::hex_list(&[k1, k2]),
            "0123456789abcdef,fedcba9876543210"
        );
        // Any 0 key produces empty string.
        assert_eq!(PictureCache::hex_list(&[k1, 0, k2]), "");
    }
}
