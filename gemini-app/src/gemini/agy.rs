//! Headless `agy` CLI structured-JSON runner with per-job directory isolation.
//!
//! Spawns `agy` inside a dedicated empty `TempDir` containing only a read-only
//! (`0o444`) `schema.json` (plus a read-only copy of the listening audio file
//! when running multimodal section mapping). Text-only runs (such as custom
//! GLSL shader generation) pass `--sandbox` and omit `--add-dir` so `agy` has
//! zero external workspace access.

use std::fs;
use std::path::Path;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::beat_tracker::bars::BarEntry;
use crate::downloader::run_command_bounded;
use crate::gemini::{
    agy_sections_json_schema, build_backing_bed_prompt, strip_markdown_fences, RawGeminiSection,
};

/// Outer Rust timeout wrapping `agy`'s internal 180s `--print-timeout` for
/// multimodal audio section mapping.
const AGY_SECTION_OUTER_TIMEOUT: Duration = Duration::from_secs(200);

/// Internal `agy` `--print-timeout` flag value for section mapping.
const AGY_SECTION_PRINT_TIMEOUT: &str = "180s";

/// Minimal environment allowlist preserved for `agy` authentication (never
/// leaking `GEMINI_API_KEY` or unrelated host secrets into `agy`).
const AGY_ENV_ALLOWLIST: &[&str] = &[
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
];

#[derive(Debug, Deserialize)]
struct SectionsEnvelope {
    sections: Vec<RawGeminiSection>,
}

/// Top-level JSON envelope emitted by `agy --output-format json`.
///
/// `structured_output` is kept as `Option<Value>` so `status != "SUCCESS"`
/// error payloads are classified before attempting target schema decoding.
#[derive(Debug, Deserialize)]
struct AgyOutputEnvelope {
    #[serde(default)]
    status: String,
    #[serde(default)]
    response: String,
    #[serde(default)]
    structured_output: Option<Value>,
}

/// Optional read-only audio attachment passed to `run_agy_structured`.
pub struct AgyAudioAttachment<'a> {
    /// Path to the compact listening audio file.
    pub path: &'a Path,
    /// Lowercase extension (`"mp3"`, `"m4a"`, `"ogg"`, `"wav"`, `"flac"`).
    pub ext: &'a str,
}

/// Executes a single isolated headless `agy` CLI call and deserializes its
/// structured JSON output into `T`.
///
/// When `audio` is `Some`, stages a `0o444` copy inside a fresh `TempDir` and
/// passes `--add-dir <temp_dir>` so `agy` can read only that single file. When
/// `audio` is `None`, passes `--sandbox` and omits `--add-dir` for strict
/// text-only confinement.
#[allow(clippy::too_many_arguments)]
pub async fn run_agy_structured<T: DeserializeOwned>(
    agy_binary: &Path,
    model: &str,
    prompt_body: &str,
    schema: &Value,
    audio: Option<AgyAudioAttachment<'_>>,
    print_timeout: &str,
    outer_timeout: Duration,
    tmp_root: &Path,
    cancel: &CancellationToken,
) -> Result<(T, String)> {
    let temp_dir =
        tempfile::tempdir_in(tmp_root).context("Failed to create agy isolation directory")?;
    let schema_path = temp_dir.path().join("schema.json");
    let schema_bytes = serde_json::to_vec_pretty(schema)?;
    tokio::fs::write(&schema_path, schema_bytes).await?;

    let mut isolated_audio_path = None;
    if let Some(att) = audio {
        let safe_ext = match att.ext {
            "mp3" | "m4a" | "ogg" | "wav" | "flac" => att.ext,
            _ => "mp3",
        };
        let dest = temp_dir.path().join(format!("listening.{safe_ext}"));
        tokio::fs::copy(att.path, &dest)
            .await
            .context("Failed to copy listening audio into agy temp dir")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(0o444));
        }
        isolated_audio_path = Some(dest);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&schema_path, fs::Permissions::from_mode(0o444));
    }

    let prompt = match &isolated_audio_path {
        Some(audio_file) => format!(
            "First, call read_file on {} to listen to the full audio track. \
Do not run shell commands or search files; only read that audio file and then output the JSON.\n\n{}",
            audio_file.display(),
            prompt_body
        ),
        None => format!(
            "Do not run shell commands, search files, or call any tools; output only the JSON.\n\n{prompt_body}"
        ),
    };

    let mut cmd = Command::new(agy_binary);
    cmd.env_clear();
    for var in AGY_ENV_ALLOWLIST {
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
        .arg(print_timeout);

    if isolated_audio_path.is_some() {
        cmd.arg("--add-dir").arg(temp_dir.path());
    } else {
        cmd.arg("--sandbox");
    }

    cmd.arg("-p").arg(&prompt);

    let capture = run_command_bounded(cmd, outer_timeout, cancel).await?;
    if !capture.success {
        return Err(classify_agy_error(&capture.stderr, &capture.stdout));
    }

    let parsed = parse_agy_structured_stdout::<T>(&capture.stdout)?;
    Ok((parsed, model.to_string()))
}

/// Runs headless `agy` on `listen_path` using `model` and returns the parsed
/// raw section list plus the model string used.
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
    let prompt = build_backing_bed_prompt(bars, duration_sec);
    let schema = agy_sections_json_schema();
    let (env, model_used): (SectionsEnvelope, String) = run_agy_structured(
        agy_binary,
        model,
        &prompt,
        &schema,
        Some(AgyAudioAttachment {
            path: listen_path,
            ext: listen_ext,
        }),
        AGY_SECTION_PRINT_TIMEOUT,
        AGY_SECTION_OUTER_TIMEOUT,
        tmp_root,
        cancel,
    )
    .await?;
    if env.sections.is_empty() {
        return Err(anyhow!(
            "GEMINI_INVALID_OUTPUT: agy returned an empty sections list."
        ));
    }
    Ok((env.sections, model_used))
}

/// Parses `agy --output-format json` stdout into a generic structured output
/// type `T`, checking `status == "SUCCESS"` before deserializing `T`.
pub fn parse_agy_structured_stdout<T: DeserializeOwned>(stdout: &str) -> Result<T> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err(anyhow!(
            "GEMINI_INVALID_OUTPUT: agy returned an empty stdout payload."
        ));
    }

    let envelope: AgyOutputEnvelope = match serde_json::from_str(trimmed) {
        Ok(env) => env,
        Err(first_err) => {
            // Check trailing lines starting with `{` first (handles leading
            // multi-line CLI warnings cleanly), then fall back to first `{`
            // through last `}`.
            let line_hit = trimmed
                .lines()
                .rev()
                .map(str::trim)
                .filter(|line| line.starts_with('{') && line.ends_with('}'))
                .find_map(|line| serde_json::from_str::<AgyOutputEnvelope>(line).ok());
            match line_hit {
                Some(env) => env,
                None => {
                    let slice = trimmed.find('{').and_then(|s| {
                        trimmed
                            .rfind('}')
                            .filter(|&e| e > s)
                            .map(|e| &trimmed[s..=e])
                    });
                    match slice.and_then(|s| serde_json::from_str::<AgyOutputEnvelope>(s).ok()) {
                        Some(env) => env,
                        None => {
                            return Err(anyhow!(
                                "GEMINI_INVALID_OUTPUT: Failed to parse agy JSON: {first_err}"
                            ));
                        }
                    }
                }
            }
        }
    };

    if !envelope.status.eq_ignore_ascii_case("SUCCESS") {
        return Err(classify_agy_error(&envelope.status, &envelope.response));
    }

    if let Some(structured) = envelope.structured_output {
        if let Ok(parsed) = serde_json::from_value::<T>(structured) {
            return Ok(parsed);
        }
    }

    let cleaned = strip_markdown_fences(&envelope.response);
    serde_json::from_str::<T>(cleaned).map_err(|e| {
        anyhow!("GEMINI_INVALID_OUTPUT: agy response did not contain valid JSON payload: {e}")
    })
}

/// Parses `agy --output-format json` stdout, verifying `status == "SUCCESS"`
/// and extracting `structured_output.sections` (or falling back to JSON in
/// `response`). Kept public for integration tests.
pub fn parse_agy_stdout(stdout: &str) -> Result<Vec<RawGeminiSection>> {
    let env: SectionsEnvelope = parse_agy_structured_stdout(stdout)?;
    if env.sections.is_empty() {
        return Err(anyhow!(
            "GEMINI_INVALID_OUTPUT: agy returned an empty sections list."
        ));
    }
    Ok(env.sections)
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
        anyhow!("AGY_FAILED: agy request failed: {snippet}")
    }
}
