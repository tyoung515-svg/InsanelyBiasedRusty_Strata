//! Command-line parsing compatible with `unbiased-strata` (`frontend/main.cpp`),
//! `frontend/tests/e2e_win.py`, and existing llama-server launch scripts.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub engine: PathBuf,
    pub model: PathBuf,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub alias: Option<String>,
    pub jinja: bool,
    pub chat_template_file: Option<PathBuf>,
    pub chat_template_kwargs: Option<Value>,

    // Sampling defaults
    pub temp: f32,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub reasoning_format: Option<String>,
    pub sse_ping_interval: u64,

    // Vision options
    pub mmproj: Option<PathBuf>,
    pub mmproj_gpu: bool,
    pub mmproj_swap: Option<PathBuf>,
    pub mmproj_swap_vocab: Option<PathBuf>,
    pub mmproj_swap_mib: i32,
    pub mmproj_swap_idle: u64,
    pub picture_cache: usize,

    // Arguments forwarded to the child engine (always includes `--serve`).
    pub engine_args: Vec<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            engine: PathBuf::new(),
            model: PathBuf::new(),
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_key: None,
            alias: None,
            jinja: false,
            chat_template_file: None,
            chat_template_kwargs: None,
            temp: 0.8,
            top_k: Some(40),
            top_p: Some(0.95),
            min_p: Some(0.05),
            reasoning_format: None,
            sse_ping_interval: 30,
            mmproj: None,
            mmproj_gpu: false,
            mmproj_swap: None,
            mmproj_swap_vocab: None,
            mmproj_swap_mib: 1280,
            mmproj_swap_idle: 120,
            picture_cache: 64,
            engine_args: vec!["--serve".to_string()],
        }
    }
}

impl ServerConfig {
    /// Parse CLI arguments (excluding `argv[0]`).
    pub fn parse_args<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let argv: Vec<String> = args.into_iter().map(Into::into).collect();
        let self_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));
        Self::parse_args_with_self_dir(&argv, self_dir.as_deref())
    }

    /// Parse CLI arguments with an explicit directory for resolving bare `--engine` names.
    pub fn parse_args_with_self_dir(argv: &[String], self_dir: Option<&Path>) -> Result<Self> {
        let mut cfg = Self::default();
        cfg.engine_args.clear();

        let mut raw_engine: Option<String> = None;
        let mut raw_model: Option<String> = None;

        let mut i = 0;
        while i < argv.len() {
            let arg = &argv[i];
            if arg == "--" {
                cfg.engine_args.extend(argv[i + 1..].iter().cloned());
                break;
            }
            if arg == "-h" || arg == "--help" {
                bail!("{}", usage_text());
            }

            // Split `--flag=value` if present.
            let (flag, inline_val): (&str, Option<&str>) = match arg.split_once('=') {
                Some((k, v)) if k.starts_with('-') => (k, Some(v)),
                _ => (arg.as_str(), None),
            };

            let mut take_val = |flag_name: &str| -> Result<String> {
                if let Some(v) = inline_val {
                    Ok(v.to_string())
                } else if i + 1 < argv.len() {
                    i += 1;
                    Ok(argv[i].clone())
                } else {
                    bail!("missing value for {flag_name}");
                }
            };

            match flag {
                "--engine" => {
                    raw_engine = Some(take_val("--engine")?);
                }
                "-m" | "--model" => {
                    raw_model = Some(take_val(flag)?);
                }
                "--host" => {
                    cfg.host = take_val("--host")?;
                }
                "--port" => {
                    let v = take_val("--port")?;
                    cfg.port = v.parse::<u16>().with_context(|| format!("invalid --port: {v}"))?;
                }
                "--api-key" => {
                    let v = take_val("--api-key")?;
                    if !v.is_empty() {
                        cfg.api_key = Some(v);
                    }
                }
                "--alias" | "-a" => {
                    let v = take_val(flag)?;
                    if !v.is_empty() {
                        cfg.alias = Some(v);
                    }
                }
                "--jinja" => {
                    cfg.jinja = true;
                }
                "--chat-template-file" => {
                    cfg.chat_template_file = Some(PathBuf::from(take_val("--chat-template-file")?));
                }
                "--chat-template-kwargs" => {
                    let v = take_val("--chat-template-kwargs")?;
                    let parsed: Value = serde_json::from_str(&v)
                        .with_context(|| format!("invalid JSON for --chat-template-kwargs: {v}"))?;
                    cfg.chat_template_kwargs = Some(parsed);
                }
                "--temp" => {
                    let v = take_val("--temp")?;
                    cfg.temp = v.parse::<f32>().with_context(|| format!("invalid --temp: {v}"))?;
                }
                "--top-k" => {
                    let v = take_val("--top-k")?;
                    cfg.top_k = Some(
                        v.parse::<i32>()
                            .with_context(|| format!("invalid --top-k: {v}"))?,
                    );
                }
                "--top-p" => {
                    let v = take_val("--top-p")?;
                    cfg.top_p = Some(
                        v.parse::<f32>()
                            .with_context(|| format!("invalid --top-p: {v}"))?,
                    );
                }
                "--min-p" => {
                    let v = take_val("--min-p")?;
                    cfg.min_p = Some(
                        v.parse::<f32>()
                            .with_context(|| format!("invalid --min-p: {v}"))?,
                    );
                }
                "--reasoning-format" => {
                    cfg.reasoning_format = Some(take_val("--reasoning-format")?);
                }
                "--sse-ping-interval" => {
                    let v = take_val("--sse-ping-interval")?;
                    cfg.sse_ping_interval = v
                        .parse::<u64>()
                        .with_context(|| format!("invalid --sse-ping-interval: {v}"))?;
                }
                "--mmproj" => {
                    cfg.mmproj = Some(PathBuf::from(take_val("--mmproj")?));
                }
                "--mmproj-gpu" => {
                    cfg.mmproj_gpu = true;
                }
                "--mmproj-swap" => {
                    cfg.mmproj_swap = Some(PathBuf::from(take_val("--mmproj-swap")?));
                }
                "--mmproj-swap-vocab" => {
                    cfg.mmproj_swap_vocab = Some(PathBuf::from(take_val("--mmproj-swap-vocab")?));
                }
                "--mmproj-swap-mib" => {
                    let v = take_val("--mmproj-swap-mib")?;
                    cfg.mmproj_swap_mib = v
                        .parse::<i32>()
                        .with_context(|| format!("invalid --mmproj-swap-mib: {v}"))?;
                }
                "--mmproj-swap-idle" => {
                    let v = take_val("--mmproj-swap-idle")?;
                    cfg.mmproj_swap_idle = v
                        .parse::<u64>()
                        .with_context(|| format!("invalid --mmproj-swap-idle: {v}"))?;
                }
                "--picture-cache" => {
                    let v = take_val("--picture-cache")?;
                    cfg.picture_cache = v
                        .parse::<usize>()
                        .with_context(|| format!("invalid --picture-cache: {v}"))?;
                }
                other if other.starts_with('-') => {
                    // Gracefully tolerate unknown llama-server flags before `--`.
                    // If there's no `=`, consume a following non-flag value token as well.
                    if inline_val.is_none()
                        && i + 1 < argv.len()
                        && !argv[i + 1].starts_with('-')
                    {
                        i += 1;
                    }
                }
                _ => {
                    // Ignore stray positional tokens before `--`.
                }
            }
            i += 1;
        }

        let engine_str = raw_engine.context("--engine <path|name> is required")?;
        if engine_str.is_empty() {
            bail!("--engine cannot be empty");
        }
        cfg.engine = resolve_engine_path(&engine_str, self_dir);

        let model_str = raw_model.context("-m / --model <file> is required")?;
        if model_str.is_empty() {
            bail!("-m / --model cannot be empty");
        }
        cfg.model = PathBuf::from(model_str);

        if !cfg.engine_args.iter().any(|a| a == "--serve") {
            cfg.engine_args.push("--serve".to_string());
        }

        Ok(cfg)
    }

    /// Model alias used in `/health`, `/v1/models`, and response payloads.
    pub fn effective_alias(&self) -> String {
        if let Some(ref a) = self.alias {
            if !a.is_empty() {
                return a.clone();
            }
        }
        self.model
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "strata".to_string())
    }
}

/// Resolve an `--engine` argument:
/// - Bare names (no `/` or `\`) are looked up beside `self_dir`, adding `.exe` on Windows if needed.
/// - Paths without `.exe` on Windows fall back to `<path>.exe` if that exists.
pub fn resolve_engine_path(engine: &str, self_dir: Option<&Path>) -> PathBuf {
    let is_bare = !engine.contains('/') && !engine.contains('\\');
    if is_bare {
        if let Some(dir) = self_dir {
            let beside = dir.join(engine);
            #[cfg(windows)]
            {
                let with_exe = append_exe(&beside);
                if with_exe.is_file() {
                    return with_exe;
                }
                if beside.is_file() {
                    return beside;
                }
                // Even if neither exists yet (e.g., in unit tests), return the beside path.
                return beside;
            }
            #[cfg(not(windows))]
            {
                if beside.is_file() {
                    return beside;
                }
                return beside;
            }
        }
    }

    let p = PathBuf::from(engine);
    #[cfg(windows)]
    {
        if !p.is_file() {
            let with_exe = append_exe(&p);
            if with_exe.is_file() {
                return with_exe;
            }
        }
    }
    p
}

#[cfg(windows)]
fn append_exe(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if s.to_ascii_lowercase().ends_with(".exe") {
        p.to_path_buf()
    } else {
        PathBuf::from(format!("{s}.exe"))
    }
}

pub fn usage_text() -> &'static str {
    "usage: strata-server --engine <path|name> -m <model.gguf> [options] -- <engine options>\n\
     \n\
     Options:\n\
       --engine <path|name>          Engine binary (bare name resolved beside this binary)\n\
       -m, --model <file>            Vocab + chat template GGUF\n\
       --host <addr>                 Listen host (default: 127.0.0.1)\n\
       --port <port>                 Listen port (default: 8080)\n\
       --api-key <key>               Optional Bearer API key for /v1/*\n\
       --alias <name>                Model alias for /v1/models and /health\n\
       --jinja                       Enable Jinja chat templates\n\
       --chat-template-file <file>   Override chat template from file\n\
       --chat-template-kwargs <json> Extra JSON kwargs for chat template\n\
       --temp <f32>                  Default temperature (default: 0.8)\n\
       --top-k <i32>                 Default top-k (default: 40)\n\
       --top-p <f32>                 Default top-p (default: 0.95)\n\
       --min-p <f32>                 Default min-p (default: 0.05)\n\
       --reasoning-format <fmt>      Reasoning format\n\
       --sse-ping-interval <secs>    SSE ping interval in seconds (default: 30)\n\
       --mmproj <file>               Vision projector GGUF\n\
       --mmproj-gpu                  Encode images on GPU\n\
       --mmproj-swap <worker>        Vision swap worker binary\n\
       --mmproj-swap-vocab <file>    Vocab GGUF for vision worker\n\
       --mmproj-swap-mib <n>         VRAM MiB to lend to vision worker (default: 1280)\n\
       --mmproj-swap-idle <secs>     Idle seconds before reclaiming VRAM (default: 120)\n\
       --picture-cache <n>           LRU picture cache entries (default: 64)\n\
       -- <engine options>           Forwarded to engine (--serve appended if missing)\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(args: &[&str]) -> Vec<String> {
        args.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_core_flags_and_forwards_after_double_dash() {
        let args = s(&[
            "--engine",
            "strata-poly",
            "-m",
            "model.gguf",
            "--host",
            "0.0.0.0",
            "--port",
            "18935",
            "--alias",
            "fake",
            "--api-key",
            "secret",
            "--jinja",
            "--chat-template-file",
            "tpl.jinja",
            "--chat-template-kwargs",
            r#"{"enable_thinking":false}"#,
            "--temp",
            "0.6",
            "--top-k",
            "20",
            "--top-p",
            "0.9",
            "--min-p",
            "0.02",
            "--reasoning-format",
            "deepseek",
            "--sse-ping-interval",
            "15",
            "--picture-cache",
            "32",
            "--",
            "--max-context",
            "4096",
        ]);
        let dir = std::env::temp_dir();
        let cfg = ServerConfig::parse_args_with_self_dir(&args, Some(&dir)).unwrap();
        assert_eq!(cfg.host, "0.0.0.0");
        assert_eq!(cfg.port, 18935);
        assert_eq!(cfg.alias.as_deref(), Some("fake"));
        assert_eq!(cfg.effective_alias(), "fake");
        assert_eq!(cfg.api_key.as_deref(), Some("secret"));
        assert!(cfg.jinja);
        assert_eq!(cfg.chat_template_file, Some(PathBuf::from("tpl.jinja")));
        assert_eq!(
            cfg.chat_template_kwargs,
            Some(serde_json::json!({"enable_thinking": false}))
        );
        assert!((cfg.temp - 0.6).abs() < 1e-6);
        assert_eq!(cfg.top_k, Some(20));
        assert_eq!(cfg.top_p, Some(0.9));
        assert_eq!(cfg.min_p, Some(0.02));
        assert_eq!(cfg.reasoning_format.as_deref(), Some("deepseek"));
        assert_eq!(cfg.sse_ping_interval, 15);
        assert_eq!(cfg.picture_cache, 32);
        assert_eq!(cfg.engine_args, vec!["--max-context", "4096", "--serve"]);
    }

    #[test]
    fn does_not_duplicate_serve_flag() {
        let args = s(&[
            "--engine=strata-poly",
            "--model=m.gguf",
            "--",
            "--serve",
            "--max-context",
            "8192",
        ]);
        let cfg = ServerConfig::parse_args_with_self_dir(&args, None).unwrap();
        assert_eq!(cfg.engine_args, vec!["--serve", "--max-context", "8192"]);
    }

    #[test]
    fn tolerates_unknown_llama_server_flags() {
        let args = s(&[
            "--engine",
            "strata-poly",
            "-m",
            "qwen.gguf",
            "--no-webui",
            "--threads-http",
            "4",
            "--flash-attn",
            "--ctx-size=32768",
            "--batch-size",
            "2048",
            "--alias",
            "qwen35",
            "--",
            "--max-context",
            "32768",
        ]);
        let cfg = ServerConfig::parse_args_with_self_dir(&args, None).unwrap();
        assert_eq!(cfg.alias.as_deref(), Some("qwen35"));
        assert_eq!(cfg.model, PathBuf::from("qwen.gguf"));
        assert_eq!(cfg.engine_args, vec!["--max-context", "32768", "--serve"]);
    }

    #[test]
    fn resolves_bare_engine_beside_self_dir() {
        let dir = std::env::temp_dir().join(format!("strata_cli_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        #[cfg(windows)]
        let expected = dir.join("my-engine.exe");
        #[cfg(not(windows))]
        let expected = dir.join("my-engine");
        std::fs::write(&expected, b"").unwrap();

        let resolved = resolve_engine_path("my-engine", Some(&dir));
        assert_eq!(resolved, expected);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
