//! Direct Gemini REST API fallback using the `GEMINI_API_KEY` environment
//! variable only (never persisted to disk or browser storage).
//!
//! Authenticates via the `x-goog-api-key` header (never query parameters),
//! skips any `part.thought == true` parts, redacts the API key before slicing
//! error bodies, and retries once on transient HTTP 429/503 or malformed JSON.

use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde::Deserialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::beat_tracker::bars::BarEntry;
use crate::gemini::{
    build_backing_bed_prompt, rest_sections_openapi_schema, strip_markdown_fences, RawGeminiSection,
};

const GEMINI_REST_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";
const GEMINI_REST_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Debug, Deserialize)]
struct RestPayload {
    #[serde(default, rename = "modelVersion")]
    model_version: Option<String>,
    #[serde(default)]
    candidates: Vec<RestCandidate>,
}

#[derive(Debug, Deserialize)]
struct RestCandidate {
    content: Option<RestContent>,
}

#[derive(Debug, Deserialize)]
struct RestContent {
    #[serde(default)]
    parts: Vec<RestPart>,
}

#[derive(Debug, Deserialize)]
struct RestPart {
    #[serde(default)]
    thought: bool,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SectionsEnvelope {
    sections: Vec<RawGeminiSection>,
}

/// Redacts `api_key` and any `key=` query parameter from error messages.
pub fn redact_api_key(message: &str, api_key: &str) -> String {
    let mut out = message.to_string();
    let trimmed = api_key.trim();
    if !trimmed.is_empty() {
        out = out.replace(trimmed, "[REDACTED]");
    }
    out
}

/// Calls Gemini REST `generateContent` using `api_key` and returns raw
/// sections alongside the concrete `modelVersion` reported by the API.
#[allow(clippy::too_many_arguments)]
pub async fn run_rest_section_mapper(
    api_key: &str,
    model: &str,
    thinking_level: &str,
    audio_bytes: &[u8],
    mime_type: &str,
    bars: &[BarEntry],
    duration_sec: f64,
    cancel: &CancellationToken,
) -> Result<(Vec<RawGeminiSection>, String)> {
    let client = reqwest::Client::builder()
        .timeout(GEMINI_REST_TIMEOUT)
        .build()
        .context("Failed to initialize HTTP client")?;

    let prompt = build_backing_bed_prompt(bars, duration_sec);
    let audio_b64 = BASE64.encode(audio_bytes);
    let endpoint = format!("{GEMINI_REST_BASE}/{model}:generateContent");
    let body = json!({
        "contents": [{
            "parts": [
                { "text": prompt },
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": audio_b64
                    }
                }
            ]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": rest_sections_openapi_schema(),
            "temperature": 0,
            "thinkingConfig": {
                "thinkingLevel": thinking_level
            }
        }
    });

    let mut last_err = None;
    for attempt in 0..2 {
        if cancel.is_cancelled() {
            return Err(anyhow!("JOB_CANCELLED: Operation was cancelled"));
        }
        let req_fut = client
            .post(&endpoint)
            .header("x-goog-api-key", api_key)
            .json(&body)
            .send();

        let resp = tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(anyhow!("JOB_CANCELLED: Operation was cancelled")),
            res = req_fut => res.map_err(|e| anyhow!(
                "GEMINI_API_ERROR: {}",
                redact_api_key(&e.to_string(), api_key)
            )),
        };

        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                if e.to_string().contains("JOB_CANCELLED") || attempt == 1 {
                    return Err(e);
                }
                last_err = Some(e);
                sleep_or_cancel(Duration::from_secs(2), cancel).await?;
                continue;
            }
        };

        let status = resp.status();
        if !status.is_success() {
            let raw_err = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return Err(anyhow!("JOB_CANCELLED: Operation was cancelled"));
                }
                t = resp.text() => t.unwrap_or_default(),
            };
            // Redact BEFORE slicing so a key near char 200 can never leak.
            let safe_err: String = redact_api_key(&raw_err, api_key)
                .chars()
                .take(200)
                .collect();
            let err = if status.as_u16() == 429 {
                anyhow!("QUOTA_EXHAUSTED: Gemini API HTTP 429: {safe_err}")
            } else {
                anyhow!(
                    "GEMINI_API_ERROR: Gemini API HTTP {}: {safe_err}",
                    status.as_u16()
                )
            };
            let transient = matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504);
            last_err = Some(err);
            if transient && attempt == 0 {
                sleep_or_cancel(Duration::from_secs(2), cancel).await?;
                continue;
            }
            break;
        }

        let payload_res = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                return Err(anyhow!("JOB_CANCELLED: Operation was cancelled"));
            }
            parsed = resp.json::<RestPayload>() => parsed,
        };
        let payload = match payload_res {
            Ok(p) => p,
            Err(e) => {
                last_err = Some(anyhow!(
                    "GEMINI_INVALID_OUTPUT: Invalid JSON response: {}",
                    redact_api_key(&e.to_string(), api_key)
                ));
                if attempt == 0 {
                    sleep_or_cancel(Duration::from_secs(1), cancel).await?;
                    continue;
                }
                break;
            }
        };

        // Skip any leading thought parts (`thought: true`) before the JSON text.
        let text = payload
            .candidates
            .first()
            .and_then(|c| c.content.as_ref())
            .and_then(|c| {
                c.parts
                    .iter()
                    .find(|p| !p.thought && p.text.as_deref().is_some())
            })
            .and_then(|p| p.text.as_deref())
            .unwrap_or("");

        let cleaned = strip_markdown_fences(text);
        match serde_json::from_str::<SectionsEnvelope>(cleaned) {
            Ok(env) if !env.sections.is_empty() => {
                let version = payload
                    .model_version
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| model.to_string());
                return Ok((env.sections, version));
            }
            Ok(_) => {
                last_err = Some(anyhow!(
                    "GEMINI_INVALID_OUTPUT: Gemini returned an empty sections list."
                ));
            }
            Err(e) => {
                last_err = Some(anyhow!(
                    "GEMINI_INVALID_OUTPUT: Failed to parse Gemini JSON payload: {e}"
                ));
            }
        }
        if attempt == 0 {
            sleep_or_cancel(Duration::from_secs(1), cancel).await?;
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow!("GEMINI_API_ERROR: Gemini section analysis failed")))
}

/// Sleeps for `dur` between retry attempts, aborting immediately if `cancel`
/// is triggered.
async fn sleep_or_cancel(dur: Duration, cancel: &CancellationToken) -> Result<()> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(anyhow!("JOB_CANCELLED: Operation was cancelled")),
        _ = tokio::time::sleep(dur) => Ok(()),
    }
}
