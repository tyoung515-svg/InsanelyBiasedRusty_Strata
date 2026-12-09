use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use strata_cli::bench::{format_bench_report, run_bench_http, BenchConfig};
use strata_cli::check::run_check;
use strata_cli::dflash::run_convert_dflash;
use strata_cli::inspect::run_inspect;
use strata_cli::profile::{run_profile_inspect, run_profile_merge};
use strata_cli::route_replay::run_route_replay;

#[derive(Parser)]
#[command(name = "strata-cli", version, about = "Native Rust CLI tools for UnbiasedStrata")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect GGUF model tensor breakdown, quantization bpw, fingerprint verdict, and VRAM fit.
    Inspect {
        /// Path to a .gguf file, shard 1 of a split GGUF, or directory of .gguf files.
        path: PathBuf,
        /// Optional path to gguf_fingerprints.json (auto-discovered if omitted).
        #[arg(long)]
        fingerprints: Option<PathBuf>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
        /// Available GPU VRAM in GiB for fit estimation.
        #[arg(long, default_value_t = 16.0)]
        vram_gb: f64,
    },

    /// Convert a HuggingFace DFlash safetensors checkpoint into a standalone GGUF drafter.
    ConvertDflash {
        /// Source directory containing config.json and model.safetensors.
        #[arg(long)]
        src: PathBuf,
        /// Destination .gguf file path.
        #[arg(long)]
        out: PathBuf,
    },

    /// Validate GGUF header, metadata, tensor bounds, and split-shard consistency.
    GgufCheck {
        /// Path to a .gguf file or shard 1 of a split GGUF.
        path: PathBuf,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Inspect a text expert-usage profile.
    ProfileInspect {
        /// Path to expert-usage profile file.
        file: PathBuf,
        /// Number of top (layer, expert) entries to display.
        #[arg(long, default_value_t = 15)]
        top: usize,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Merge multiple text expert-usage profiles with optional weights.
    ProfileMerge {
        /// Input profile files.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output merged profile path.
        #[arg(long)]
        out: PathBuf,
        /// Optional comma-separated weights matching inputs (e.g. 1,2,1).
        #[arg(long)]
        weights: Option<String>,
    },

    /// Async HTTP/SSE load benchmarker for OpenAI-compatible inference servers.
    BenchHttp {
        /// Base server URL (e.g. http://127.0.0.1:8080).
        #[arg(long)]
        url: String,
        /// Model alias to request.
        #[arg(long)]
        model: String,
        /// Total number of prompts to send.
        #[arg(long, default_value_t = 8)]
        prompts: usize,
        /// Maximum concurrent in-flight requests.
        #[arg(long, default_value_t = 2)]
        concurrency: usize,
        /// Maximum tokens to generate per prompt.
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        /// Use SSE streaming to measure TTFT and per-token decode speed.
        #[arg(long)]
        stream: bool,
        /// Optional Bearer API key (falls back to STRATA_KEY env var).
        #[arg(long)]
        api_key: Option<String>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },

    /// Replay a STRATA_POLY_ROUTE_TRACE binary trace against cache and prefetch policies (pure Rust, GPU-free).
    RouteReplay {
        /// Path to the binary route trace produced by STRATA_POLY_ROUTE_TRACE.
        path: PathBuf,
        /// Override total expert cache slot count (defaults to trace header total_slots).
        #[arg(long)]
        slots: Option<usize>,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect {
            path,
            fingerprints,
            json,
            vram_gb,
        } => run_inspect(&path, fingerprints.as_deref(), json, vram_gb),
        Commands::ConvertDflash { src, out } => run_convert_dflash(&src, &out),
        Commands::GgufCheck { path, json } => run_check(&path, json),
        Commands::ProfileInspect { file, top, json } => run_profile_inspect(&file, top, json),
        Commands::ProfileMerge {
            inputs,
            out,
            weights,
        } => run_profile_merge(&inputs, &out, weights.as_deref()),
        Commands::RouteReplay { path, slots, json } => run_route_replay(&path, slots, json),
        Commands::BenchHttp {
            url,
            model,
            prompts,
            concurrency,
            max_tokens,
            stream,
            api_key,
            json,
        } => {
            let api_key = api_key.or_else(|| std::env::var("STRATA_KEY").ok());
            let report = run_bench_http(BenchConfig {
                url,
                model,
                prompts,
                concurrency,
                max_tokens,
                stream,
                api_key,
            })
            .await?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", format_bench_report(&report));
            }
            Ok(())
        }
    }
}
