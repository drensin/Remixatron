//! Hardened async `yt-dlp` downloader, `ffmpeg` transcoding helpers, and
//! subprocess timeout/cancellation utilities with Unix process-group reaping.
//!
//! Accepts any `http://` or `https://` URL (including YouTube, SoundCloud,
//! Google Drive, Bandcamp, and direct links) while using `yt-dlp`'s built-in
//! `--no-playlist`, `--max-filesize`, and `--match-filter` flags to reject
//! playlists, livestreams, and oversized files cleanly.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;
use url::Url;

/// Maximum downloaded audio file size enforced via `yt-dlp --max-filesize`.
const MAX_DOWNLOAD_MB: u64 = 100;

/// Maximum remote cover thumbnail size downloaded for local caching (5 MiB).
const MAX_THUMBNAIL_BYTES: usize = 5 * 1024 * 1024;

/// Hard timeout for `yt-dlp --dump-json` metadata inspection.
const METADATA_TIMEOUT: Duration = Duration::from_secs(30);

/// Hard timeout for `yt-dlp` audio download.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);

/// Hard timeout for `ffmpeg` transcoding.
const FFMPEG_TIMEOUT: Duration = Duration::from_secs(90);

/// Status of optional external CLI tools checked at startup.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ToolVersions {
    /// Detected `yt-dlp` version string, if installed.
    pub ytdlp_version: Option<String>,
    /// Detected `ffmpeg` version string, if installed.
    pub ffmpeg_version: Option<String>,
    /// Resolved full path to `agy` CLI, if installed.
    #[serde(skip_serializing)]
    pub agy_path: Option<PathBuf>,
}

/// Optional cookie authentication source forwarded to `yt-dlp`.
///
/// Supports either reading directly from a local desktop browser profile
/// (`--cookies-from-browser`) or loading a Netscape-format `cookies.txt` file
/// (`--cookies`) on headless servers and cloud VMs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YtdlpCookies {
    /// Browser profile name passed to `yt-dlp --cookies-from-browser`.
    Browser(String),
    /// Path to a Netscape-format `cookies.txt` file passed to `yt-dlp --cookies`.
    File(PathBuf),
}

impl YtdlpCookies {
    /// Appends the appropriate `yt-dlp` cookie CLI arguments onto `cmd`.
    pub fn apply_to_command(&self, cmd: &mut Command) {
        match self {
            YtdlpCookies::Browser(browser) => {
                cmd.arg("--cookies-from-browser").arg(browser);
            }
            YtdlpCookies::File(path) => {
                cmd.arg("--cookies").arg(path);
            }
        }
    }

    /// Formats a safe, human-readable label for the startup health banner.
    pub fn display_summary(&self) -> String {
        match self {
            YtdlpCookies::Browser(browser) => format!("browser ({browser})"),
            YtdlpCookies::File(path) => format!("file ({})", path.display()),
        }
    }
}

/// Output captured from a bounded async subprocess execution.
#[derive(Debug)]
pub struct CommandCapture {
    /// True if exit code was 0.
    pub success: bool,
    /// Exit code if terminated normally.
    pub exit_code: Option<i32>,
    /// Captured stdout bytes decoded lossily as UTF-8.
    pub stdout: String,
    /// Captured stderr bytes decoded lossily as UTF-8.
    pub stderr: String,
}

/// Metadata and downloaded file paths returned by `download_audio_url`.
#[derive(Debug, Clone)]
pub struct DownloadedTrack {
    /// Path to the downloaded audio file inside `temp_dir`.
    pub audio_path: PathBuf,
    /// Cleaned human-readable track title.
    pub title: String,
    /// Channel / uploader / artist name.
    pub artist: String,
    /// Local path and extension of downloaded cover thumbnail, if available.
    pub art_path: Option<(PathBuf, &'static str)>,
}

/// Early metadata emitted via callback before audio download finishes.
#[derive(Debug, Clone)]
pub struct EarlyTrackMetadata {
    /// Cleaned track title.
    pub title: String,
    /// Channel / artist name.
    pub artist: String,
    /// Local path to downloaded thumbnail image inside the job temp dir.
    pub art_path: Option<(PathBuf, &'static str)>,
}

/// Maximum buffered stdout/stderr bytes captured per subprocess (16 MiB).
const MAX_SUBPROCESS_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum grace window waiting for stdout/stderr EOF after child exit.
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Returns candidate executable filenames for `name` on the current platform
/// (appending `.exe`, `.cmd`, and `.bat` on Windows when no extension is given).
fn binary_candidates(name: &str) -> Vec<String> {
    #[cfg(windows)]
    {
        if Path::new(name).extension().is_some() {
            vec![name.to_string()]
        } else {
            vec![
                format!("{name}.exe"),
                format!("{name}.cmd"),
                format!("{name}.bat"),
                name.to_string(),
            ]
        }
    }
    #[cfg(not(windows))]
    {
        vec![name.to_string()]
    }
}

/// Checks `dir` for the first matching executable candidate in `candidates`.
fn find_in_dir(dir: &Path, candidates: &[String]) -> Option<PathBuf> {
    for candidate_name in candidates {
        let candidate = dir.join(candidate_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Locates an external binary, preferring user-installed tools in
/// `~/.local/bin` first (so fresh user installs override stale OS packages like
/// distro `/usr/bin/yt-dlp`), then walking `PATH`, and finally falling back to
/// Homebrew and standard system directories on Unix.
pub fn find_binary(name: &str) -> Option<PathBuf> {
    let candidates = binary_candidates(name);

    let home_dir = std::env::var("HOME")
        .ok()
        .or_else(|| std::env::var("USERPROFILE").ok());
    if let Some(home) = home_dir {
        let user_local = PathBuf::from(&home).join(".local").join("bin");
        if let Some(found) = find_in_dir(&user_local, &candidates) {
            return Some(found);
        }
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if let Some(found) = find_in_dir(&dir, &candidates) {
                return Some(found);
            }
        }
    }

    #[cfg(unix)]
    for dir in ["/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/bin"] {
        if let Some(found) = find_in_dir(Path::new(dir), &candidates) {
            return Some(found);
        }
    }
    None
}

/// Returns an explicit `--js-runtimes` argument for modern `yt-dlp` when `deno`
/// is unavailable and `node` is installed, allowing YouTube EJS challenge
/// solving without failing on older `yt-dlp` builds that lack `--js-runtimes`.
fn ytdlp_js_runtime_arg(ytdlp_path: &Path) -> Option<String> {
    if find_binary("deno").is_some() {
        return None;
    }
    let node_path = find_binary("node")?;
    let help_out = std::process::Command::new(ytdlp_path)
        .arg("--help")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("GEMINI_API_KEY")
        .output()
        .ok()?;
    let help_text = String::from_utf8_lossy(&help_out.stdout);
    if help_text.contains("--js-runtimes") {
        Some(format!("node:{}", node_path.display()))
    } else {
        None
    }
}

/// Probes available versions of `yt-dlp`, `ffmpeg`, and `agy` at startup.
pub fn probe_external_tools() -> ToolVersions {
    ToolVersions {
        ytdlp_version: probe_version_sync("yt-dlp", "--version"),
        ffmpeg_version: probe_version_sync("ffmpeg", "-version"),
        agy_path: find_binary("agy"),
    }
}

/// Runs `binary` with `flag` synchronously and returns its first non-empty
/// stdout line (typically a version banner), or `None` if unavailable.
fn probe_version_sync(binary: &str, flag: &str) -> Option<String> {
    let path = find_binary(binary)?;
    let out = std::process::Command::new(path)
        .arg(flag)
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("GEMINI_API_KEY")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// RAII guard that kills a spawned child's Unix process group on drop unless
/// disarmed immediately after `child.wait()` reaps the process.
struct ProcessGroupGuard {
    pid: Option<u32>,
}

impl ProcessGroupGuard {
    /// Wraps an optional spawned child PID (which is also its Unix PGID).
    fn new(pid: Option<u32>) -> Self {
        Self { pid }
    }

    /// Immediately sends `SIGKILL` to the child's process group (idempotent).
    fn kill_now(&mut self) {
        if let Some(pid) = self.pid.take() {
            kill_child_process_group(Some(pid));
        }
    }

    /// Disarms the guard after `child.wait()` has reaped the process so `Drop`
    /// never signals a recycled PID.
    fn disarm(&mut self) {
        self.pid = None;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Reads an async pipe up to `max_bytes`, draining any trailing output so the
/// child process never blocks on SIGPIPE while preventing unbounded RAM growth.
async fn read_pipe_bounded<R>(mut reader: R, max_bytes: usize) -> Vec<u8>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match tokio::io::AsyncReadExt::read(&mut reader, &mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out.len() < max_bytes {
                    let take = n.min(max_bytes - out.len());
                    out.extend_from_slice(&chunk[..take]);
                }
            }
        }
    }
    out
}

/// Spawns `cmd` in its own Unix process group and waits with both a hard
/// timeout and `CancellationToken`, reaping the entire process group via
/// `killpg` if cancelled, timed out, or dropped so no grandchildren leak.
pub async fn run_command_bounded(
    mut cmd: Command,
    timeout_dur: Duration,
    cancel: &CancellationToken,
) -> Result<CommandCapture> {
    if cancel.is_cancelled() {
        return Err(anyhow!("JOB_CANCELLED: Operation was cancelled"));
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(unix)]
    // SAFETY: `pre_exec` runs between `fork` and `exec` in the child process;
    // `libc::setpgid` is POSIX async-signal-safe and performs no allocations or
    // locks, placing the child in its own process group so timeout/cancel/drop
    // can reliably reap any grandchildren spawned by yt-dlp, ffmpeg, or agy.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = cmd.spawn().context("Failed to spawn subprocess")?;
    let mut pg_guard = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Missing stdout pipe"))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("Missing stderr pipe"))?;

    let mut stdout_task = tokio::spawn(read_pipe_bounded(stdout_pipe, MAX_SUBPROCESS_OUTPUT_BYTES));
    let mut stderr_task = tokio::spawn(read_pipe_bounded(stderr_pipe, MAX_SUBPROCESS_OUTPUT_BYTES));

    let wait_res = tokio::select! {
        biased;
        _ = cancel.cancelled() => Err("cancelled"),
        status = child.wait() => Ok(status),
        _ = tokio::time::sleep(timeout_dur) => Err("timed_out"),
    };

    match wait_res {
        Ok(status_res) => {
            pg_guard.disarm();
            let status = status_res.context("Failed waiting for subprocess")?;
            // Bound pipe drain so an orphaned grandchild inheriting FDs can
            // never deadlock the single-concurrency job queue.
            let stdout_bytes =
                match tokio::time::timeout(PIPE_DRAIN_TIMEOUT, &mut stdout_task).await {
                    Ok(Ok(bytes)) => bytes,
                    _ => {
                        stdout_task.abort();
                        Vec::new()
                    }
                };
            let stderr_bytes =
                match tokio::time::timeout(PIPE_DRAIN_TIMEOUT, &mut stderr_task).await {
                    Ok(Ok(bytes)) => bytes,
                    _ => {
                        stderr_task.abort();
                        Vec::new()
                    }
                };
            Ok(CommandCapture {
                success: status.success(),
                exit_code: status.code(),
                stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
                stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            })
        }
        Err(reason) => {
            pg_guard.kill_now();
            let _ = child.kill().await;
            let _ = child.wait().await;
            stdout_task.abort();
            stderr_task.abort();
            if reason == "cancelled" {
                Err(anyhow!("JOB_CANCELLED: Operation was cancelled"))
            } else {
                Err(anyhow!(
                    "SUBPROCESS_TIMEOUT: Subprocess timed out after {}s",
                    timeout_dur.as_secs()
                ))
            }
        }
    }
}

/// Terminates the process group rooted at `pid` on Unix systems.
#[cfg(unix)]
fn kill_child_process_group(pid: Option<u32>) {
    if let Some(raw_pid) = pid {
        if let Ok(pgid) = i32::try_from(raw_pid) {
            if pgid > 1 {
                // SAFETY: `pgid` was validated to be strictly greater than 1
                // (never PID 0/1 or negative), and `libc::killpg` is safe to
                // invoke with `SIGKILL` to reap the dedicated child group.
                unsafe {
                    libc::killpg(pgid, libc::SIGKILL);
                }
            }
        }
    }
}

/// No-op process-group killer on non-Unix platforms (relying on `kill_on_drop`).
#[cfg(not(unix))]
fn kill_child_process_group(_pid: Option<u32>) {}

/// Validates that `raw_url` is an `http://` or `https://` URL.
pub fn validate_http_url(raw_url: &str) -> Result<String> {
    let trimmed = raw_url.trim();
    let parsed = Url::parse(trimmed).map_err(|_| anyhow!("UNSUPPORTED_URL: Invalid URL"))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(anyhow!(
            "UNSUPPORTED_URL: Only http:// and https:// URLs are supported"
        ));
    }
    Ok(trimmed.to_string())
}

/// Downloads audio and optional cover thumbnail from any `http://`/`https://`
/// URL using `yt-dlp` into `temp_dir`, awaiting `on_metadata` inline as soon as
/// early title/artist/thumbnail metadata is ready (preventing detached races).
pub async fn download_audio_url<F, Fut>(
    raw_url: &str,
    temp_dir: &Path,
    max_duration_sec: u64,
    cookies: Option<&YtdlpCookies>,
    cancel: &CancellationToken,
    mut on_metadata: F,
) -> Result<DownloadedTrack>
where
    F: FnMut(EarlyTrackMetadata) -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let url = validate_http_url(raw_url)?;
    let ytdlp_path = find_binary("yt-dlp").ok_or_else(|| {
        anyhow!(
            "YTDLP_MISSING: yt-dlp is not installed on the server. Install yt-dlp to import URLs."
        )
    })?;
    let ffmpeg_path = find_binary("ffmpeg");
    let js_runtime_arg = {
        let ytdlp_clone = ytdlp_path.clone();
        tokio::task::spawn_blocking(move || ytdlp_js_runtime_arg(&ytdlp_clone))
            .await
            .ok()
            .flatten()
    };

    // Allow sites like Google Drive where duration is unknown until decoded
    // locally (`<=?`), while rejecting livestreams and long videos up front.
    let match_filter = format!("!is_live & duration <=? {max_duration_sec}");

    // Step 1: Fetch metadata quickly via --dump-json.
    let mut meta_cmd = Command::new(&ytdlp_path);
    configure_ytdlp_env(&mut meta_cmd, &ytdlp_path);
    if let Some(ref js_rt) = js_runtime_arg {
        meta_cmd.arg("--js-runtimes").arg(js_rt);
    }
    meta_cmd
        .arg("--dump-json")
        .arg("--no-download")
        .arg("--no-playlist")
        .arg("--socket-timeout")
        .arg("15");
    if let Some(cookie_src) = cookies {
        cookie_src.apply_to_command(&mut meta_cmd);
    }
    meta_cmd.arg("--").arg(&url);

    let meta_out = run_command_bounded(meta_cmd, METADATA_TIMEOUT, cancel).await?;
    if !meta_out.success {
        return Err(classify_ytdlp_error(&meta_out.stderr));
    }

    // Parse first JSON line cleanly even if yt-dlp emits warnings on stderr.
    let first_json = meta_out
        .stdout
        .lines()
        .find(|line| line.trim_start().starts_with('{'))
        .ok_or_else(|| anyhow!("yt-dlp returned empty metadata JSON"))?;
    let meta_val: serde_json::Value =
        serde_json::from_str(first_json).context("Failed to parse yt-dlp metadata JSON")?;

    if meta_val["is_live"].as_bool() == Some(true) {
        return Err(anyhow!(
            "LIVESTREAM_UNSUPPORTED: Live streams cannot be remixed."
        ));
    }
    if let Some(dur) = meta_val["duration"].as_f64() {
        if dur > max_duration_sec as f64 {
            return Err(anyhow!(
                "AUDIO_TOO_LONG: Track is {:.0}s, exceeding the {}s limit.",
                dur,
                max_duration_sec
            ));
        }
    }

    let raw_title = meta_val["title"]
        .as_str()
        .unwrap_or("Unknown Track")
        .to_string();
    let artist = meta_val["artist"]
        .as_str()
        .or_else(|| meta_val["channel"].as_str())
        .or_else(|| meta_val["uploader"].as_str())
        .unwrap_or("Unknown Artist")
        .trim()
        .to_string();
    let title = clean_title(&raw_title, &artist);

    // Download thumbnail locally into temp_dir so Metadata Shielding and cache
    // work without relying on expiring third-party CDN links.
    let art_path = match meta_val["thumbnail"].as_str() {
        Some(thumb_url) => download_thumbnail_local(thumb_url, temp_dir, cancel).await,
        None => None,
    };

    if cancel.is_cancelled() {
        return Err(anyhow!("JOB_CANCELLED: Operation was cancelled"));
    }

    on_metadata(EarlyTrackMetadata {
        title: title.clone(),
        artist: artist.clone(),
        art_path: art_path.clone(),
    })
    .await;

    // Step 2: Download audio file into temp_dir.
    let output_template = temp_dir.join("downloaded.%(ext)s");
    let mut dl_cmd = Command::new(&ytdlp_path);
    configure_ytdlp_env(&mut dl_cmd, &ytdlp_path);
    if let Some(ref js_rt) = js_runtime_arg {
        dl_cmd.arg("--js-runtimes").arg(js_rt);
    }
    if let Some(ff) = &ffmpeg_path {
        dl_cmd.arg("--ffmpeg-location").arg(ff);
    }
    if let Some(cookie_src) = cookies {
        cookie_src.apply_to_command(&mut dl_cmd);
    }
    dl_cmd
        .arg("-f")
        .arg("bestaudio/best")
        .arg("--no-playlist")
        .arg("--max-filesize")
        .arg(format!("{MAX_DOWNLOAD_MB}M"))
        .arg("--match-filter")
        .arg(&match_filter)
        .arg("--socket-timeout")
        .arg("15")
        .arg("-o")
        .arg(&output_template);
    // Extract cleanly to m4a when ffmpeg is available; otherwise keep native
    // bestaudio container and let Symphonia decode it directly.
    if ffmpeg_path.is_some() {
        dl_cmd.arg("-x").arg("--audio-format").arg("m4a");
    }
    dl_cmd.arg("--").arg(&url);

    let dl_out = run_command_bounded(dl_cmd, DOWNLOAD_TIMEOUT, cancel).await?;
    if !dl_out.success {
        return Err(classify_ytdlp_error(&dl_out.stderr));
    }

    let audio_path = find_downloaded_audio_file(temp_dir).ok_or_else(|| {
        anyhow!("yt-dlp finished without producing an audio file (track may have been filtered).")
    })?;

    Ok(DownloadedTrack {
        audio_path,
        title,
        artist,
        art_path,
    })
}

/// Fast audio-only download via `yt-dlp` into `temp_dir` for URLs whose beat
/// and section maps are already stored in `analysis.json`.
///
/// Skips `--dump-json` and thumbnail downloads so replaying a URL Favorite
/// fetches fresh ephemeral audio as quickly as possible.
pub async fn download_audio_only(
    raw_url: &str,
    temp_dir: &Path,
    max_duration_sec: u64,
    cookies: Option<&YtdlpCookies>,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let url = validate_http_url(raw_url)?;
    let ytdlp_path = find_binary("yt-dlp").ok_or_else(|| {
        anyhow!(
            "YTDLP_MISSING: yt-dlp is not installed on the server. Install yt-dlp to import URLs."
        )
    })?;
    let ffmpeg_path = find_binary("ffmpeg");
    let js_runtime_arg = {
        let ytdlp_clone = ytdlp_path.clone();
        tokio::task::spawn_blocking(move || ytdlp_js_runtime_arg(&ytdlp_clone))
            .await
            .ok()
            .flatten()
    };

    let match_filter = format!("!is_live & duration <=? {max_duration_sec}");
    let output_template = temp_dir.join("downloaded.%(ext)s");
    let mut dl_cmd = Command::new(&ytdlp_path);
    configure_ytdlp_env(&mut dl_cmd, &ytdlp_path);
    if let Some(ref js_rt) = js_runtime_arg {
        dl_cmd.arg("--js-runtimes").arg(js_rt);
    }
    if let Some(ff) = &ffmpeg_path {
        dl_cmd.arg("--ffmpeg-location").arg(ff);
    }
    if let Some(cookie_src) = cookies {
        cookie_src.apply_to_command(&mut dl_cmd);
    }
    dl_cmd
        .arg("-f")
        .arg("bestaudio/best")
        .arg("--no-playlist")
        .arg("--max-filesize")
        .arg(format!("{MAX_DOWNLOAD_MB}M"))
        .arg("--match-filter")
        .arg(&match_filter)
        .arg("--socket-timeout")
        .arg("15")
        .arg("-o")
        .arg(&output_template);
    if ffmpeg_path.is_some() {
        dl_cmd.arg("-x").arg("--audio-format").arg("m4a");
    }
    dl_cmd.arg("--").arg(&url);

    let dl_out = run_command_bounded(dl_cmd, DOWNLOAD_TIMEOUT, cancel).await?;
    if !dl_out.success {
        return Err(classify_ytdlp_error(&dl_out.stderr));
    }

    find_downloaded_audio_file(temp_dir).ok_or_else(|| {
        anyhow!("yt-dlp finished without producing an audio file (track may have been filtered).")
    })
}

/// Locates the `downloaded.<ext>` audio file written by `yt-dlp`.
fn find_downloaded_audio_file(temp_dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(temp_dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with("downloaded.") && !name.ends_with(".part") && !name.ends_with(".ytdl") {
            return Some(p);
        }
    }
    None
}

/// Downloads a remote thumbnail image into `temp_dir/thumb.<ext>`, enforcing a
/// streaming 5 MiB cap, cancellation, and an image MIME allowlist.
async fn download_thumbnail_local(
    thumb_url: &str,
    temp_dir: &Path,
    cancel: &CancellationToken,
) -> Option<(PathBuf, &'static str)> {
    if cancel.is_cancelled() {
        return None;
    }
    let parsed = Url::parse(thumb_url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .ok()?;
    let mut resp = tokio::select! {
        biased;
        _ = cancel.cancelled() => return None,
        res = client.get(thumb_url).send() => res.ok()?,
    };
    if !resp.status().is_success() {
        return None;
    }
    if resp
        .content_length()
        .is_some_and(|len| len > MAX_THUMBNAIL_BYTES as u64)
    {
        return None;
    }
    let ext = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|ct| {
            let main = ct
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            match main.as_str() {
                "image/jpeg" | "image/jpg" => Some("jpg"),
                "image/png" => Some("png"),
                "image/webp" => Some("webp"),
                _ => None,
            }
        })?;

    let mut bytes = Vec::new();
    loop {
        let next = tokio::select! {
            biased;
            _ = cancel.cancelled() => return None,
            chunk = resp.chunk() => chunk.ok()?,
        };
        let Some(chunk) = next else {
            break;
        };
        if bytes.len().saturating_add(chunk.len()) > MAX_THUMBNAIL_BYTES {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.is_empty() {
        return None;
    }
    let out_path = temp_dir.join(format!("thumb.{ext}"));
    tokio::fs::write(&out_path, &bytes).await.ok()?;
    Some((out_path, ext))
}

/// Prepares a clean child environment for `yt-dlp`: prepends its parent folder
/// to `PATH` (so sibling tools like `node`/`ffmpeg` are discoverable) and
/// strips `PYTHONHOME`, `PYTHONPATH`, and `GEMINI_API_KEY`.
fn configure_ytdlp_env(cmd: &mut Command, ytdlp_path: &Path) {
    if let Some(dir) = ytdlp_path.parent() {
        if let Some(dir_str) = dir.to_str() {
            let new_path = match std::env::var("PATH") {
                Ok(cur) => format!("{dir_str}:{cur}"),
                Err(_) => dir_str.to_string(),
            };
            cmd.env("PATH", new_path);
        }
    }
    cmd.env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("GEMINI_API_KEY");
}

/// Maps `yt-dlp` stderr text into structured error codes (`YTDLP_AUTH_REQUIRED`
/// for YouTube sign-in / cookie challenges, `OUTDATED_YTDLP` for HTTP 403 /
/// extractor failures, or `DOWNLOAD_FAILED` otherwise).
pub fn classify_ytdlp_error(stderr: &str) -> anyhow::Error {
    let trimmed = stderr.trim();
    if trimmed.contains("Sign in to confirm")
        || trimmed.contains("Use --cookies-from-browser or --cookies")
    {
        anyhow!(
            "YTDLP_AUTH_REQUIRED: YouTube asked to verify sign-in for this server IP. \
             Start remixatron-server with --ytdlp-cookies-file /path/to/cookies.txt \
             (or --ytdlp-cookies chrome on a desktop), or upload the audio file directly."
        )
    } else if trimmed.contains("403")
        || trimmed.contains("HTTP Error")
        || trimmed.contains("Unable to extract")
    {
        anyhow!("OUTDATED_YTDLP: {trimmed}")
    } else {
        anyhow!("DOWNLOAD_FAILED: {trimmed}")
    }
}

/// Transcodes `input` to a 64 kbps mono 22,050 Hz MP3 for fast Gemini upload.
pub async fn transcode_listening_mp3(
    input: &Path,
    output: &Path,
    cancel: &CancellationToken,
) -> Result<()> {
    let ffmpeg = find_binary("ffmpeg").ok_or_else(|| {
        anyhow!(
            "FFMPEG_REQUIRED: ffmpeg is required to compress large or lossless audio for Gemini."
        )
    })?;
    let mut cmd = Command::new(ffmpeg);
    cmd.env_remove("GEMINI_API_KEY")
        .arg("-nostdin")
        .arg("-y")
        .arg("-i")
        .arg(input)
        .arg("-vn")
        .arg("-ac")
        .arg("1")
        .arg("-ar")
        .arg("22050")
        .arg("-b:a")
        .arg("64k")
        .arg("-f")
        .arg("mp3")
        .arg(output);
    let out = run_command_bounded(cmd, FFMPEG_TIMEOUT, cancel).await?;
    if !out.success {
        return Err(anyhow!(
            "FFMPEG_FAILED: Failed to prepare listening MP3: {}",
            out.stderr.trim()
        ));
    }
    let size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        return Err(anyhow!("FFMPEG_FAILED: ffmpeg produced an empty MP3 file"));
    }
    Ok(())
}

/// Transcodes `input` to a browser-universal 192 kbps AAC `.m4a` copy (for
/// Ogg/Opus/ALAC or >25 MB lossless uploads so iOS Safari plays smoothly).
pub async fn transcode_browser_m4a(
    input: &Path,
    output: &Path,
    cancel: &CancellationToken,
) -> Result<()> {
    let ffmpeg = find_binary("ffmpeg").ok_or_else(|| {
        anyhow!("FFMPEG_REQUIRED: ffmpeg is required to convert this audio format for playback.")
    })?;
    let mut cmd = Command::new(ffmpeg);
    cmd.env_remove("GEMINI_API_KEY")
        .arg("-nostdin")
        .arg("-y")
        .arg("-i")
        .arg(input)
        .arg("-vn")
        .arg("-c:a")
        .arg("aac")
        .arg("-b:a")
        .arg("192k")
        .arg("-movflags")
        .arg("+faststart")
        .arg(output);
    let out = run_command_bounded(cmd, FFMPEG_TIMEOUT, cancel).await?;
    if !out.success {
        return Err(anyhow!(
            "FFMPEG_FAILED: Failed to convert playback M4A: {}",
            out.stderr.trim()
        ));
    }
    let size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        return Err(anyhow!("FFMPEG_FAILED: ffmpeg produced an empty M4A file"));
    }
    Ok(())
}

/// Strips a redundant leading `"Artist - "` prefix from a video title safely
/// on UTF-8 character boundaries (fixing V3's byte-slice panic on Unicode).
pub fn clean_title(raw_title: &str, artist: &str) -> String {
    let raw = raw_title.trim();
    let art = artist.trim();
    if raw.is_empty() || art.is_empty() {
        return raw.to_string();
    }

    // Compare character-by-character case-insensitively and track the exact
    // byte offset in `raw` rather than using `art.len()`.
    let mut raw_chars = raw.char_indices();
    let mut matched_end_byte = 0;
    for art_ch in art.chars() {
        let Some((idx, raw_ch)) = raw_chars.next() else {
            return raw.to_string();
        };
        if !raw_ch.to_lowercase().eq(art_ch.to_lowercase()) {
            return raw.to_string();
        }
        matched_end_byte = idx + raw_ch.len_utf8();
    }

    let remainder = &raw[matched_end_byte..];
    // Match ASCII hyphen, Unicode en-dash (\u{2013}), Unicode em-dash
    // (\u{2014}), pipe, and colon separators common in YouTube video titles.
    let separators = [
        " - ",
        " \u{2013} ",
        " \u{2014} ",
        " | ",
        ": ",
        "-",
        "\u{2013}",
        "\u{2014}",
        "|",
        ":",
    ];
    let mut cleaned = remainder;
    let mut stripped_sep = false;
    for sep in separators {
        if let Some(rest) = cleaned.strip_prefix(sep) {
            cleaned = rest;
            stripped_sep = true;
            break;
        }
    }
    if !stripped_sep {
        return raw.to_string();
    }
    let cleaned = cleaned.trim();
    if cleaned.is_empty() || !cleaned.chars().any(char::is_alphanumeric) {
        return raw.to_string();
    }
    cleaned.to_string()
}
