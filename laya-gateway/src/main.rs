#![forbid(unsafe_code)]

use laya_gateway::{GatewayConfig, GatewayState, build_app, serve_with_shutdown};
use std::process;
use tokio::net::TcpListener;

#[tokio::main]
async fn main() {
    let config = match GatewayConfig::from_env() {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    };

    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => l,
        Err(err) => {
            eprintln!("failed to bind {bind_addr}: {err}");
            process::exit(1);
        }
    };

    eprintln!(
        "laya-gateway listening on http://{bind_addr} -> workers={:?} microbatch_ms={} max_batch={} max_concurrent={}",
        config.workers, config.microbatch_ms, config.max_batch, config.max_concurrent
    );

    let state = GatewayState::new(config);
    let app = build_app(state);

    if let Err(err) = serve_with_shutdown(listener, app, shutdown_signal()).await {
        eprintln!("laya-gateway server error: {err}");
        process::exit(1);
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sigterm.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
