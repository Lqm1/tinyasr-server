use anyhow::{Context, Result};
use clap::Parser;
use tinyasr_server::{audio, config::Config, router};
use tokio::{net::TcpListener, signal};

#[tokio::main]
async fn main() -> Result<()> {
    let config = Config::parse();
    let address = config.bind_addr;
    audio::check_ffmpeg().await.context("checking FFmpeg")?;
    let app = router(config)?;
    let listener = TcpListener::bind(address).await?;
    eprintln!("TinyASR listening on {}", listener.local_addr()?);
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("install SIGTERM handler")
            .recv()
            .await;
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = signal::ctrl_c() => {},
        _ = terminate => {},
    }
}
