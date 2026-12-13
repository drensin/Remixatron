//! Headless `agy` CLI section mapper with per-job directory confinement.
//!
//! Spawns `agy` inside a dedicated empty `TempDir` containing only a
//! read-only (`0o444`) copy of the listening audio file and `schema.json`,
//! passing `--add-dir <temp_dir>` and `--json-schema` so `agy` can read only
//! that single track and never touches user files or cached audio.

use std::fs;
use std::path::Path;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::beat_tracker::bars::BarEntry;
use crate::downloader::run_command_bounded;
use crate::gemini::{
    agy_sections_json_schema, build_backing_bed_prompt, strip_markdown_fences, RawGeminiSection,
};

/// Outer Rust timeout wrapping `agy`'s internal 180s `--print-timeout`.
const AGY_OUTER_TIMEOUT: Duration = Duration::from_secs(200);

#[derive(Debug, Deserialize)]
struct SectionsEnvelope {
    sections: Vec<RawGeminiSection>,
}

#[derive(Debug, Deserialize)]
struct AgyOutputEnvelope {
    #[serde(default)]
    status: String,
    #[serde(default)]
    response: String,
    #[serde(default)]
    structured_output: Option<SectionsEnvelope>,
}

/// Runs headless `agy` on `listen_path` using `model` and returns the parsed
/// raw section list plus the model string used. Retries once if `agy` returns
/// malformed JSON.
#[allow(clippy::too_many_arguments)]
pub async fn run_agy_section_mapper(
    agy_binary: &Path,
    model: &str,
    listen_path: &Path,
    listen_ext: &str,
    bars: &[BarEntry],
    duration_sec: f64,
    tmp_root: &Path,
    cancel: &CancellationToken,
) -> Result<(Vec<RawGeminiSection>, String)> {
    run_agy_once(
        agy_binary,
        model,
        listen_path,
        listen_ext,
        bars,
        duration_sec,
        tmp_root,
        cancel,
    )
    .await
}

/// Executes a single isolated headless `agy` CLI invocation inside a fresh
/// temporary directory containing only read-only copies of the audio and JSON
/// schema.
#[allow(clippy::too_many_arguments)]
async fn run_agy_once(
    agy_binary: &Path,
    model: &str,
    listen_path: &Path,
    listen_ext: &str,
    bars: &[BarEntry],
    duration_sec: f64,
    tmp_root: &Path,
    cancel: &CancellationToken,
) -> Result<(Vec<RawGeminiSection>, String)> {
    // Isolate agy inside a brand-new empty directory under `<data_dir>/tmp`
    // containing only a read-only copy of the listening audio and schema.
    let temp_dir =
        tempfile::tempdir_in(tmp_root).context("Failed to create agy isolation directory")?;
    let safe_ext = match listen_ext {
        "mp3" | "m4a" | "ogg" | "wav" | "flac" => listen_ext,
        _ => "mp3",
    };
    let isolated_audio = temp_dir.path().join(format!("listening.{safe_ext}"));
    let schema_path = temp_dir.path().join("schema.json");

    tokio::fs::copy(listen_path, &isolated_audio)
        .await
        .context("Failed to copy listening audio into agy temp dir")?;
    let schema_bytes = serde_json::to_vec_pretty(&agy_sections_json_schema())?;
    tokio::fs::write(&schema_path, schema_bytes).await?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&isolated_audio, fs::Permissions::from_mode(0o444));
        let _ = fs::set_permissions(&schema_path, fs::Permissions::from_mode(0o444));
    }

    let base_prompt = build_backing_bed_prompt(bars, duration_sec);
    let prompt = format!(
        "First, call read_file on {} to listen to the full audio track. \
Do not run shell commands or search files; only read that audio file and then output the JSON.\n\n{}",
        isolated_audio.display(),
        base_prompt
    );

    let mut cmd = Command::new(agy_binary);
    // Clean environment: preserve only the minimal user/path variables needed
    // for agy authentication, never leaking GEMINI_API_KEY into agy.
    cmd.env_clear();
    for var in [
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    ] {
        if let Ok(val) = std::env::var(var) {
            cmd.env(var, val);
        }
    }

    cmd.current_dir(temp_dir.path())
        .arg("--model")
        .arg(model)
        .arg("--output-format")
        .arg("json")
        .arg("--json-schema")
        .arg(&schema_path)
        .arg("--disable-slash-commands")
        .arg("--print-timeout")
        .arg("180s")
        .arg("--add-dir")
        .arg(temp_dir.path())
        .arg("-p")
        .arg(&prompt);

    let capture = run_command_bounded(cmd, AGY_OUTER_TIMEOUT, cancel).await?;
    if !capture.success {
        return Err(classify_agy_error(&capture.stderr, &capture.stdout));
    }

    parse_agy_stdout(&capture.stdout).map(|sections| (sections, model.to_string()))
}

/// Parses `agy --output-format json` stdout, verifying `status == "SUCCESS"`
/// and extracting `structured_output.sections` (or falling back to JSON in
/// `response`).
pub fn parse_agy_stdout(stdout: &str) -> Result<Vec<RawGeminiSection>> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err(anyhow!(
            "GEMINI_INVALID_OUTPUT: agy returned an empty stdout payload."
        ));
    }
    let envelope: AgyOutputEnvelope = match serde_json::from_str(trimmed) {
        Ok(env) => env,
        Err(first_err) => {
            // Fall back to slicing from the first `{` to last `}` in case agy
            // printed a leading warning or notice line on stdout.
            let slice = trimmed.find('{').and_then(|s| {
                trimmed
                    .rfind('}')
                    .filter(|&e| e > s)
                    .map(|e| &trimmed[s..=e])
            });
            match slice.and_then(|s| serde_json::from_str(s).ok()) {
                Some(env) => env,
                None => {
                    return Err(anyhow!(
                        "GEMINI_INVALID_OUTPUT: Failed to parse agy JSON: {first_err}"
                    ));
                }
            }
        }
    };

    if !envelope.status.eq_ignore_ascii_case("SUCCESS") {
        return Err(classify_agy_error(&envelope.status, &envelope.response));
    }

    if let Some(structured) = envelope.structured_output {
        if !structured.sections.is_empty() {
            return Ok(structured.sections);
        }
    }

    let cleaned = strip_markdown_fences(&envelope.response);
    let parsed: SectionsEnvelope = serde_json::from_str(cleaned).map_err(|e| {
        anyhow!("GEMINI_INVALID_OUTPUT: agy response did not contain valid sections JSON: {e}")
    })?;
    if parsed.sections.is_empty() {
        return Err(anyhow!(
            "GEMINI_INVALID_OUTPUT: agy returned an empty sections list."
        ));
    }
    Ok(parsed.sections)
}

/// Maps `agy` stderr/stdout diagnostics into user-facing error codes
/// (`AGY_AUTH_REQUIRED`, `QUOTA_EXHAUSTED`, `MODEL_UNAVAILABLE`, `AGY_FAILED`).
fn classify_agy_error(stderr: &str, stdout: &str) -> anyhow::Error {
    let combined = format!("{stderr}\n{stdout}");
    let lower = combined.to_ascii_lowercase();
    let snippet: String = combined.trim().chars().take(240).collect();
    if lower.contains("not logged in")
        || lower.contains("unauthenticated")
        || lower.contains("unauthorized")
        || lower.contains("authentication")
        || lower.contains("agy login")
    {
        anyhow!("AGY_AUTH_REQUIRED: Antigravity CLI requires login (`agy login`). {snippet}")
    } else if lower.contains("quota") || lower.contains("rate limit") || lower.contains("429") {
        anyhow!("QUOTA_EXHAUSTED: Antigravity quota or rate limit reached. {snippet}")
    } else if lower.contains("unknown model") || lower.contains("model not found") {
        anyhow!("MODEL_UNAVAILABLE: Configured agy model is unavailable. {snippet}")
    } else {
        anyhow!("AGY_FAILED: agy section analysis failed: {snippet}")
    }
}
