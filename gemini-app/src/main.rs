//! Remixatron V4 (`remixatron-server`) standalone headless HTTP entrypoint.
//!
//! Uses a synchronous `fn main()` so ONNX Runtime (`ort::init_from`) initializes
//! cleanly before the multi-threaded Tokio runtime is constructed, avoiding
//! multi-threaded environment mutation hazards.

use std::io::{self, Write};
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, ValueEnum};
use tokio_util::sync::CancellationToken;

use remixatron_server::api::{build_router, AppState};
use remixatron_server::beat_tracker::{init_ort_runtime, resolve_models_dir, BeatTrackerBackend};
use remixatron_server::cache::CacheStore;
use remixatron_server::downloader::{probe_external_tools, YtdlpCookies};
use remixatron_server::gemini::GeminiBackend;
use remixatron_server::jobs::{JobConfig, JobManager};
use remixatron_server::library::MusicLibrary;

/// Default model ID when using the local `agy` CLI backend.
const DEFAULT_AGY_MODEL: &str = "gemini-4-neon-medium";

/// Default model ID when using the `GEMINI_API_KEY` REST fallback.
const DEFAULT_API_MODEL: &str = "gemini-4-neon";

/// Default thinking level when using the `GEMINI_API_KEY` REST fallback.
const DEFAULT_API_THINKING: &str = "medium";

/// Section-mapping backend selection mode.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendChoice {
    /// Prefer local `agy` CLI; fall back to `GEMINI_API_KEY` env var if absent.
    Auto,
    /// Require local `agy` CLI (never calls direct Gemini REST API).
    Agy,
    /// Require direct Gemini REST API via `GEMINI_API_KEY` env var.
    Api,
}

/// Standalone headless Remixatron V4 server (BeatThis ONNX + Gemini + Web UI).
#[derive(Debug, Parser)]
#[command(name = "remixatron-server", version, about)]
struct Cli {
    /// Bind address (0.0.0.0 for LAN/Tailscale, or 127.0.0.1 for local only).
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// HTTP listening port.
    #[arg(long, default_value_t = 3030)]
    port: u16,

    /// Optional read-only local music folder to browse from the web UI.
    #[arg(long)]
    music_dir: Option<PathBuf>,

    /// Persistent cache and favorites directory.
    #[arg(long)]
    data_dir: Option<PathBuf>,

    /// Directory containing MelSpectrogram_Ultimate.onnx and BeatThis_small0.onnx.
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Explicit path to `libonnxruntime.{so,dylib}` or `onnxruntime.dll`.
    #[arg(long)]
    ort_lib: Option<PathBuf>,

    /// Gemini section mapper backend (`auto`, `agy`, or `api`).
    #[arg(long, value_enum, default_value_t = BackendChoice::Auto)]
    backend: BackendChoice,

    /// Optional Gemini model override (defaults: `gemini-4-neon-medium` for
    /// agy, `gemini-4-neon` with medium thinking for REST API).
    #[arg(long)]
    model: Option<String>,

    /// Opt-in browser name for `yt-dlp --cookies-from-browser` (disabled by default).
    #[arg(long, conflicts_with = "ytdlp_cookies_file")]
    ytdlp_cookies: Option<String>,

    /// Opt-in Netscape `cookies.txt` file path for `yt-dlp --cookies` (ideal
    /// for headless servers and cloud VMs without a local desktop browser).
    #[arg(long, conflicts_with = "ytdlp_cookies")]
    ytdlp_cookies_file: Option<PathBuf>,

    /// Maximum disk cache budget in GiB for non-favorited tracks.
    #[arg(long, default_value_t = 10)]
    max_cache_gb: u64,

    /// Maximum allowed decoded audio duration in seconds (default 20 minutes).
    #[arg(long, default_value_t = 1200)]
    max_duration_sec: u64,

    /// Optional dev override serving frontend assets from disk instead of embedded bytes.
    #[arg(long)]
    web_dir: Option<PathBuf>,
}

/// Resolves the persistent data directory from `--data-dir` or the OS local
/// app-data folder (`remixatron-v4`).
fn resolve_data_dir(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir);
    }
    let base = dirs::data_local_dir()
        .or_else(dirs::data_dir)
        .ok_or_else(|| anyhow!("Could not determine OS app data directory; pass --data-dir"))?;
    Ok(base.join("remixatron-v4"))
}

/// Selects the active Gemini section-mapping backend (`agy` CLI, direct REST
/// API via `GEMINI_API_KEY`, or degraded cache-only `None`) from CLI flags.
fn select_gemini_backend(
    choice: BackendChoice,
    model_override: Option<&str>,
    agy_path: Option<PathBuf>,
) -> Result<GeminiBackend> {
    let env_api_key = std::env::var("GEMINI_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty());

    match choice {
        BackendChoice::Agy => {
            let binary = agy_path.ok_or_else(|| {
                anyhow!(
                    "--backend agy selected, but `agy` CLI was not found in PATH or ~/.local/bin"
                )
            })?;
            Ok(GeminiBackend::Agy {
                binary,
                model: model_override.unwrap_or(DEFAULT_AGY_MODEL).to_string(),
            })
        }
        BackendChoice::Api => {
            let api_key = env_api_key.ok_or_else(|| {
                anyhow!("--backend api selected, but GEMINI_API_KEY environment variable is unset")
            })?;
            Ok(GeminiBackend::Rest {
                api_key,
                model: model_override.unwrap_or(DEFAULT_API_MODEL).to_string(),
                thinking_level: DEFAULT_API_THINKING.to_string(),
            })
        }
        BackendChoice::Auto => {
            if let Some(binary) = agy_path {
                Ok(GeminiBackend::Agy {
                    binary,
                    model: model_override.unwrap_or(DEFAULT_AGY_MODEL).to_string(),
                })
            } else if let Some(api_key) = env_api_key {
                Ok(GeminiBackend::Rest {
                    api_key,
                    model: model_override.unwrap_or(DEFAULT_API_MODEL).to_string(),
                    thinking_level: DEFAULT_API_THINKING.to_string(),
                })
            } else {
                Ok(GeminiBackend::None)
            }
        }
    }
}

/// Fault-tolerant `io::Write` wrapper that discards terminal write failures
/// (such as `EIO` / `os error 5` or `EPIPE` when an SSH session or PTY closes).
///
/// Without this wrapper, `tracing-subscriber` falls back to `eprintln!` when
/// its writer fails, which panics background audio decoding tasks if the
/// server's controlling terminal has disconnected.
struct LossyWriter<W>(W);

impl<W: Write> Write for LossyWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = self.0.write_all(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let _ = self.0.flush();
        Ok(())
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(|| LossyWriter(io::stderr()))
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("info,ort=warn,symphonia=warn")
            }),
        )
        .init();

    let cli = Cli::parse();

    // 1. Eagerly locate and initialize ONNX Runtime BEFORE spawning Tokio.
    let models_dir = resolve_models_dir(cli.models_dir.as_deref())?;
    let loaded_ort = init_ort_runtime(cli.ort_lib.as_deref(), &models_dir)?;
    let beat_tracker = BeatTrackerBackend::load_onnx(&models_dir, 2)?;

    // 2. Prepare disk cache and sweep any orphaned staging dirs from prior runs.
    let data_dir = resolve_data_dir(cli.data_dir)?;
    let cache = Arc::new(CacheStore::new(data_dir.clone(), cli.max_cache_gb)?);
    cache.sweep_incomplete_on_startup();

    // 3. Probe external tools (yt-dlp, ffmpeg, agy) and select Gemini backend.
    let tools = probe_external_tools();
    let gemini = select_gemini_backend(cli.backend, cli.model.as_deref(), tools.agy_path.clone())?;
    let ytdlp_cookies = resolve_ytdlp_cookies(cli.ytdlp_cookies, cli.ytdlp_cookies_file)?;

    // 4. Scan optional read-only --music-dir without following symlinks.
    let library = match cli.music_dir.as_deref() {
        Some(dir) => Arc::new(MusicLibrary::scan(dir)?),
        None => Arc::new(MusicLibrary::disabled()),
    };

    // 5. Print clear operational health banner.
    println!("=== Remixatron V4 (gemini-app) ===");
    println!(
        "ONNX Runtime : {}",
        loaded_ort
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "system dynamic library".to_string())
    );
    println!("ONNX Models  : {}", models_dir.display());
    println!("Data Cache   : {}", data_dir.display());
    println!(
        "Gemini Mode  : {} ({})",
        gemini.name(),
        gemini
            .model_name()
            .unwrap_or("unconfigured - cached tracks only")
    );
    println!(
        "External CLI : yt-dlp={} | ffmpeg={}",
        tools.ytdlp_version.as_deref().unwrap_or("missing"),
        tools.ffmpeg_version.as_deref().unwrap_or("missing")
    );
    if let Some(ref cookie_src) = ytdlp_cookies {
        println!("yt-dlp Auth  : {}", cookie_src.display_summary());
    }
    if library.is_enabled() {
        println!("Music Library: {} tracks indexed", library.list().len());
    }
    if cli.host == "0.0.0.0" || cli.host == "::" {
        println!(
            "Network Note : Listening on all interfaces ({}:{}). Intended for trusted LAN / Tailscale networks. Use --host 127.0.0.1 for local-only access.",
            cli.host, cli.port
        );
    }

    // 6. Boot multi-threaded Tokio runtime and serve Axum with graceful shutdown.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("Failed to create Tokio runtime")?;

    rt.block_on(async move {
        let root_cancel = CancellationToken::new();
        library.spawn_watcher(root_cancel.clone());
        cache.spawn_ephemeral_sweeper(root_cancel.clone());
        let cache_for_shutdown = Arc::clone(&cache);
        let backend_name = gemini.name().to_string();
        let model_name = gemini.model_name().map(str::to_string);
        let jobs = Arc::new(JobManager::new(
            Arc::clone(&cache),
            beat_tracker,
            gemini,
            JobConfig {
                max_duration_sec: cli.max_duration_sec,
                ytdlp_cookies,
            },
            root_cancel.clone(),
        ));

        let jobs_for_shutdown = Arc::clone(&jobs);
        let state = Arc::new(AppState {
            cache,
            jobs,
            library,
            tools,
            onnx_ready: true,
            backend_name,
            model_name,
            web_dir_override: cli.web_dir,
        });

        let app = build_router(state);
        let bind_ip: IpAddr = cli
            .host
            .parse()
            .with_context(|| format!("Invalid bind host IP {}", cli.host))?;
        let bind_addr = SocketAddr::new(bind_ip, cli.port);
        let listener = tokio::net::TcpListener::bind(bind_addr)
            .await
            .with_context(|| format!("Failed to bind {bind_addr}"))?;

        println!("Serving Remixatron V4 at http://{bind_addr}/");

        let shutdown_token = root_cancel.clone();
        let serve_res = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                wait_for_shutdown_signal().await;
                let _ = writeln!(io::stdout(), "\nShutting down Remixatron V4 cleanly...");
                shutdown_token.cancel();
            })
            .await
            .context("HTTP server terminated with error");

        // Ensure any in-flight yt-dlp/ffmpeg/agy child process groups are
        // killed and reaped before the runtime exits, and delete all ephemeral
        // downloaded URL audio files.
        root_cancel.cancel();
        jobs_for_shutdown
            .wait_for_shutdown(Duration::from_secs(5))
            .await;
        cache_for_shutdown.purge_all_ephemeral();

        serve_res
    })
}

/// Resolves and validates the optional `yt-dlp` cookie authentication source
/// from `--ytdlp-cookies` or `--ytdlp-cookies-file`.
fn resolve_ytdlp_cookies(
    browser: Option<String>,
    file_path: Option<PathBuf>,
) -> Result<Option<YtdlpCookies>> {
    if let Some(raw_browser) = browser {
        let trimmed = raw_browser.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("--ytdlp-cookies must not be empty"));
        }
        return Ok(Some(YtdlpCookies::Browser(trimmed.to_string())));
    }
    if let Some(path) = file_path {
        let meta = std::fs::metadata(&path).with_context(|| {
            format!(
                "--ytdlp-cookies-file path does not exist or is unreadable: {}",
                path.display()
            )
        })?;
        if !meta.is_file() {
            return Err(anyhow!(
                "--ytdlp-cookies-file must point to a regular file: {}",
                path.display()
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o077 != 0 {
                tracing::warn!(
                    path = %path.display(),
                    "Cookies file is accessible by group/others; recommend running `chmod 600` on it."
                );
            }
        }
        return Ok(Some(YtdlpCookies::File(path)));
    }
    Ok(None)
}

/// Waits for `Ctrl+C` (`SIGINT`) or Unix `SIGTERM` to initiate graceful
/// server shutdown and child process cleanup.
async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulated closed-PTY writer that always returns `EIO` (`os error 5`).
    struct FailingPtyWriter;

    impl Write for FailingPtyWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::from_raw_os_error(5))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from_raw_os_error(5))
        }
    }

    #[test]
    fn lossy_writer_swallows_closed_pty_eio_without_error() {
        let mut writer = LossyWriter(FailingPtyWriter);
        let written = writer.write(b"symphonia log line\n").unwrap();
        assert_eq!(written, b"symphonia log line\n".len());
        writer.flush().unwrap();
    }
}
