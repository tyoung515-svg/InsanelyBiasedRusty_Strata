//! `strata-server`: drop-in Rust replacement for `unbiased-strata`.

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Context, Result};
use tokio::net::TcpListener;
use tracing::{error, info};

use strata_server::cli::ServerConfig;
use strata_server::http::build_router;
use strata_server::state::AppState;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let config = match ServerConfig::parse_args(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("strata-server: {e}");
            std::process::exit(2);
        }
    };

    let bind_addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .with_context(|| format!("invalid listen address {}:{}", config.host, config.port))?;

    let state = AppState::start(config, None).await?;
    let router = build_router(Arc::clone(&state));

    let listener = TcpListener::bind(bind_addr)
        .await
        .with_context(|| format!("binding {bind_addr}"))?;
    info!(
        "strata-server listening on http://{} (model={}, max_context={})",
        listener.local_addr()?,
        state.alias,
        state.max_context
    );

    let shutdown_state = Arc::clone(&state);
    let server = axum::serve(listener, router).with_graceful_shutdown(async move {
        let _ = tokio::signal::ctrl_c().await;
        info!("shutdown signal received, stopping engine...");
        shutdown_state.shutdown().await;
    });

    if let Err(e) = server.await {
        error!("HTTP server error: {e}");
        state.shutdown().await;
        return Err(e.into());
    }

    Ok(())
}
