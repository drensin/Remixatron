//! Gemini multimodal section mapping orchestration (`agy` CLI and optional
//! `GEMINI_API_KEY` REST fallback).
//!
//! Owns the shared Backing-Bed prompt, dual schema definitions (standard
//! lowercase JSON Schema for `agy --json-schema` vs OpenAPI uppercase
//! `responseSchema` for Gemini REST), semantic section validation, and
//! canonical `startBar`/`endBar` -> `start`/`end` second resolution.

pub mod agy;
pub mod rest;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::audio::{is_gemini_native_ext, mime_for_audio_ext};
use crate::beat_tracker::bars::{bar_index_to_seconds, format_bar_table_for_prompt, BarEntry};
use crate::downloader::{find_binary, transcode_listening_mp3};

/// Raw size threshold above which audio is compressed to a 64 kbps mono MP3
/// before sending to Gemini (~12 MB raw stays safely below 14 MB / 20 MB b64).
const LISTEN_TRANSCODE_THRESHOLD_BYTES: u64 = 12 * 1024 * 1024;

/// Absolute raw byte ceiling accepted by Gemini inline base64 upload.
pub const MAX_GEMINI_INLINE_BYTES: u64 = 14 * 1024 * 1024;

/// Raw section object returned by Gemini before resolving bar indices to secs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawGeminiSection {
    /// Unique section identifier (e.g. `"sec_02_horn_intro"`).
    pub id: String,
    /// Human-readable label (e.g. `"Horn Riff Intro"`).
    pub label: String,
    /// Shared backing-bed section type (no occurrence numbers).
    pub section_type: String,
    /// Shared backing-bed harmonic group ID.
    pub harmonic_group: String,
    /// True for short 2- or 4-bar cyclic vamps/riffs/grooves.
    pub is_cyclic_vamp: bool,
    /// Inclusive integer start bar index (`0..bars.len()`).
    pub start_bar: i64,
    /// Exclusive integer end bar index (`start_bar + 1..=bars.len()`).
    pub end_bar: i64,
    /// Lyric or instrument cue landing on `startBar` Beat 1.
    pub start_cue: String,
    /// Section IDs that sound musically seamless after this section ends.
    pub jump_to: Vec<String>,
    /// True on protected intros/transitions/fade-outs where jumping out is unsafe.
    pub no_jump_out: bool,
    /// True on protected bare intros/fade-outs where jumping in is unsafe.
    pub no_jump_in: bool,
}

/// Validated section with resolved `start` and `end` timestamps in seconds,
/// persisted into `analysis.json` and consumed directly by `remix-engine.js`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedSection {
    pub id: String,
    pub label: String,
    pub section_type: String,
    pub harmonic_group: String,
    pub is_cyclic_vamp: bool,
    pub bar_anchored: bool,
    pub start_bar: usize,
    pub end_bar: usize,
    pub start: f64,
    pub end: f64,
    pub start_cue: String,
    pub jump_to: Vec<String>,
    pub no_jump_out: bool,
    pub no_jump_in: bool,
}

/// Output returned by `GeminiBackend::map_sections`.
#[derive(Debug, Clone)]
pub struct GeminiMapResult {
    /// Validated sections with resolved timestamps in seconds.
    pub sections: Vec<ResolvedSection>,
    /// Backend tag (`"agy"`, `"api"`, or `"mock"`).
    pub backend_name: String,
    /// Concrete model version or CLI model ID used.
    pub model_used: String,
}

/// Type alias for a test mock closure returning raw sections.
pub type MockGeminiFn =
    Arc<dyn Fn(&[BarEntry], f64) -> Result<Vec<RawGeminiSection>> + Send + Sync>;

/// Two-variant production Gemini backend (plus hidden test mock) avoiding
/// async-trait boxing overhead.
#[derive(Clone)]
pub enum GeminiBackend {
    /// Local headless `agy` CLI (piggybacks on Antigravity subscription).
    Agy { binary: PathBuf, model: String },
    /// Direct Gemini REST API via `GEMINI_API_KEY` environment variable only.
    Rest {
        api_key: String,
        model: String,
        thinking_level: String,
    },
    /// Degraded startup mode when neither `agy` nor `GEMINI_API_KEY` is present.
    None,
    /// Deterministic mock backend for hermetic integration tests.
    #[doc(hidden)]
    Mock(MockGeminiFn),
}

impl GeminiBackend {
    /// Short backend identifier for `/api/health` and `analysis.json`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Agy { .. } => "agy",
            Self::Rest { .. } => "api",
            Self::None => "none",
            Self::Mock(_) => "mock",
        }
    }

    /// Configured model name for `/api/health`.
    pub fn model_name(&self) -> Option<&str> {
        match self {
            Self::Agy { model, .. } | Self::Rest { model, .. } => Some(model.as_str()),
            Self::None => None,
            Self::Mock(_) => Some("mock-gemini"),
        }
    }

    /// Runs section mapping for `audio_path` using the precomputed canonical
    /// `bars` table, preparing a compact listening MP3 if necessary and
    /// resolving every returned section to exact timestamps in seconds.
    ///
    /// Retries once on `GEMINI_INVALID_OUTPUT` (covering both malformed JSON
    /// and semantically invalid bar ranges).
    #[allow(clippy::too_many_arguments)]
    pub async fn map_sections(
        &self,
        audio_path: &Path,
        audio_ext: &str,
        bars: &[BarEntry],
        duration_sec: f64,
        tmp_root: &Path,
        cancel: &CancellationToken,
    ) -> Result<GeminiMapResult> {
        if bars.is_empty() {
            return Err(anyhow!("Cannot map sections: BeatThis bar table is empty"));
        }

        if let Self::Mock(func) = self {
            let raw = func(bars, duration_sec)?;
            let sections = validate_and_resolve_sections(raw, bars, duration_sec)?;
            return Ok(GeminiMapResult {
                sections,
                backend_name: "mock".to_string(),
                model_used: "mock-gemini".to_string(),
            });
        }

        if matches!(self, Self::None) {
            return Err(anyhow!(
                "GEMINI_NOT_CONFIGURED: Neither `agy` CLI nor GEMINI_API_KEY is available."
            ));
        }

        // Prepare a compact listening audio file under `<data_dir>/tmp` when
        // the source is > 12 MB or uncompressed/non-compact (FLAC/WAV/AIFF).
        let prep_dir = tempfile::tempdir_in(tmp_root)?;
        let (listen_path, listen_ext) =
            prepare_listening_audio(audio_path, audio_ext, prep_dir.path(), cancel).await?;

        let listen_size = std::fs::metadata(&listen_path)
            .map(|m| m.len())
            .unwrap_or(0);
        if listen_size == 0 || listen_size > MAX_GEMINI_INLINE_BYTES {
            return Err(anyhow!(
                "AUDIO_TOO_LARGE: Prepared audio ({:.1} MB) exceeds Gemini's 14 MB limit.",
                listen_size as f64 / (1024.0 * 1024.0)
            ));
        }

        // Pre-read listening bytes once when using direct REST fallback.
        let rest_audio_bytes = match self {
            Self::Rest { .. } => Some(tokio::fs::read(&listen_path).await?),
            _ => None,
        };

        let mut last_err = None;
        for attempt in 0..2 {
            let attempt_res = match self {
                Self::Agy { binary, model } => {
                    match agy::run_agy_section_mapper(
                        binary,
                        model,
                        &listen_path,
                        listen_ext,
                        bars,
                        duration_sec,
                        tmp_root,
                        cancel,
                    )
                    .await
                    {
                        Ok((raw, model_used)) => {
                            validate_and_resolve_sections(raw, bars, duration_sec).map(|sections| {
                                GeminiMapResult {
                                    sections,
                                    backend_name: "agy".to_string(),
                                    model_used,
                                }
                            })
                        }
                        Err(err) => Err(err),
                    }
                }
                Self::Rest {
                    api_key,
                    model,
                    thinking_level,
                } => {
                    let mime = mime_for_audio_ext(listen_ext);
                    let bytes = rest_audio_bytes.as_deref().unwrap_or(&[]);
                    match rest::run_rest_section_mapper(
                        api_key,
                        model,
                        thinking_level,
                        bytes,
                        mime,
                        bars,
                        duration_sec,
                        cancel,
                    )
                    .await
                    {
                        Ok((raw, model_used)) => {
                            validate_and_resolve_sections(raw, bars, duration_sec).map(|sections| {
                                GeminiMapResult {
                                    sections,
                                    backend_name: "api".to_string(),
                                    model_used,
                                }
                            })
                        }
                        Err(err) => Err(err),
                    }
                }
                Self::None | Self::Mock(_) => unreachable!(),
            };

            match attempt_res {
                Ok(result) => return Ok(result),
                Err(err) => {
                    let retryable = err.to_string().contains("GEMINI_INVALID_OUTPUT");
                    last_err = Some(err);
                    if !retryable || attempt == 1 || cancel.is_cancelled() {
                        break;
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("GEMINI_FAILED: Section mapping failed.")))
    }
}

/// Decides whether `audio_path` can be passed straight to Gemini or should be
/// compressed into a temporary 64 kbps mono 22,050 Hz MP3 via `ffmpeg`.
async fn prepare_listening_audio<'a>(
    audio_path: &'a Path,
    audio_ext: &'a str,
    prep_dir: &Path,
    cancel: &CancellationToken,
) -> Result<(PathBuf, &'static str)> {
    let size = std::fs::metadata(audio_path).map(|m| m.len()).unwrap_or(0);
    let compact_ext = matches!(audio_ext, "mp3" | "m4a" | "ogg");
    let needs_compress = !compact_ext || size > LISTEN_TRANSCODE_THRESHOLD_BYTES;

    if !needs_compress {
        let canonical = match audio_ext {
            "mp3" => "mp3",
            "m4a" => "m4a",
            "ogg" => "ogg",
            _ => "mp3",
        };
        return Ok((audio_path.to_path_buf(), canonical));
    }

    if find_binary("ffmpeg").is_some() {
        let mp3_out = prep_dir.join("listening.mp3");
        transcode_listening_mp3(audio_path, &mp3_out, cancel).await?;
        return Ok((mp3_out, "mp3"));
    }

    // Without ffmpeg, allow direct passthrough when the file is already in a
    // Gemini-native format and safely under the 14 MB inline cap.
    if is_gemini_native_ext(audio_ext) && size <= MAX_GEMINI_INLINE_BYTES {
        let canonical = match audio_ext {
            "mp3" => "mp3",
            "m4a" => "m4a",
            "ogg" => "ogg",
            "wav" => "wav",
            "flac" => "flac",
            _ => "mp3",
        };
        return Ok((audio_path.to_path_buf(), canonical));
    }

    Err(anyhow!(
        "FFMPEG_REQUIRED: ffmpeg is required to compress this audio ({:.1} MB .{}) for Gemini.",
        size as f64 / (1024.0 * 1024.0),
        audio_ext
    ))
}

/// Builds the shared Backing-Bed prompt (zero untrusted track metadata
/// interpolated to prevent prompt injection).
pub fn build_backing_bed_prompt(bars: &[BarEntry], duration_sec: f64) -> String {
    let formatted_bars = format_bar_table_for_prompt(bars);
    let max_bar = bars.len();
    let last_bar = max_bar.saturating_sub(1);
    format!(
        "You are a musicologist mapping a {duration_sec:.1}-second song for an Infinite Jukebox remixer.\n\n\
Local beat tracking (BeatThis) ALREADY detected every downbeat bar below (B0..B{last_bar}; use endBar={max_bar} for the end of the song). Each entry is `B<index>=<seconds>s`. Tags like (92bpm) show local tempo; tags like (2b) mark irregular non-4-beat bars:\n\
{formatted_bars}\n\n\
INSTRUCTIONS (follow strictly):\n\
1. TIMESTAMP-LOCKED BAR ALIGNMENT (MOST IMPORTANT - ZERO BAR DRIFT):\n\
   - NEVER guess bar indices by adding \"+8\" or \"+10\" in your head across the whole song! That causes cumulative bar drift where later verses and choruses land 1-4 bars late.\n\
   - Instead, for EVERY section boundary, listen for the EXACT time in seconds where Beat 1 of the new section lands in the audio, then look up the exact `B<index>=<seconds>s` entry in the bar table above!\n\
   - Double-check repeating sections: if Verse 1 is 8 bars and Chorus 1 is 8 bars, verify the exact audio timestamp of Verse 2, Chorus 2, Verse 3, Chorus 3, etc. against the bar table so every repeat starts on its true Beat 1 downbeat (watch closely for 3-bar or 6-bar interludes and turnarounds).\n\
2. BACKING-BED & SECTION GROUPING RULE:\n\
   - Put a clear human name in `label` (e.g. \"Horn Riff Intro\", \"Verse 1\", \"Flute Solo\", \"Guitar Solo\", \"Chorus 1\", \"Bridge\").\n\
   - Put the shared bed ID in BOTH `sectionType` AND `harmonicGroup` (e.g. \"horn_riff_bed\", \"verse_bed\", \"chorus_bed\", \"bridge_bed\") - NEVER append occurrence numbers like \"_1\" or \"_2\".\n\
   - Pair instrumental sections with matching beds: if an intro riff, flute solo, guitar solo, or organ solo plays over the SAME underlying backing riff, groove, or chord progression, give them the EXACT SAME `sectionType` and `harmonicGroup` with `noJumpIn: false`.\n\
   - Keep distinct sung structural roles separate when their vocal hook or chorus energy differs: in 12-bar blues or single-progression songs where Verses and Choruses share a similar chord cycle, still give sung Verses `verse_bed` and sung Choruses `chorus_bed` so playback does not abruptly jump mid-lyric from a Verse into the middle of a Chorus hook (you can still connect them cleanly at section boundaries via `jumpTo`).\n\
3. PHRASE GRANULARITY & REPEATS:\n\
   - Segment cleanly at repeating phrase boundaries (typically 4, 8, or 12 bars each, with no gaps or overlaps: `next.startBar === prev.endBar`).\n\
   - Split consecutive repeating sections (e.g. Verse 1 -> Verse 2, or Chorus 3 -> Chorus 4) on each Beat 1 downbeat instead of merging multiple repeats into one long block.\n\
   - Do NOT split a single 16-bar chord progression into two 8-bar sections with the same bed ID unless both 8-bar halves truly repeat the exact same chord sequence.\n\
4. BEAT-1 DOWNBEAT RULE (CRITICAL):\n\
   - Always place `startBar` on the musical chord/drum DOWNBEAT (Beat 1) where the section lands - NEVER on vocal pickup words (anacrusis) sung on Beat 4 of the previous bar (for example, if a singer sings \"In the MORN-ing\" or \"Come on! STAY\", Beat 1 is on \"MORN-ing\" / \"STAY\", NOT on \"In the\" / \"Come on!\").\n\
   - In `startCue`, quote the exact lyric syllable or instrument hit that lands ON `startBar` (Beat 1) along with its timestamp (e.g. \"0:35.4 - 'Down in the valley...'\").\n\
5. CYCLIC VAMPS vs LINEAR PROGRESSIONS:\n\
   - Set `isCyclicVamp: true` for instrumental riffs, solos, drops, funk/rock grooves, or outro vamps whose backing bed repeats a short 2- or 4-bar chord cycle.\n\
   - Set `isCyclicVamp: false` for linear vocal/melodic progressions whose chords evolve across the full 8- or 12-bar section.\n\
6. TEMPO & REPRISE CONNECTIVITY:\n\
   - Never assign the same `sectionType`, `harmonicGroup`, or `jumpTo` link across sections whose tempos differ by more than 15%.\n\
   - In `jumpTo`, list all same-tempo section IDs that sound musically seamless to enter on Beat 1 after this section finishes (including earlier reprises so playback can loop back cleanly).\n\
7. PROTECTION FLAGS:\n\
   - Set `noJumpOut: true` and `noJumpIn: true` strictly on bare count-ins, unaccompanied solo pickups, free-time ambient intros, drumless stops, irregular-bar transitions, and final fade-outs - NEVER on full-band riff intros that share a backing bed with later sections."
    )
}

/// Standard lowercase JSON Schema enforced by `agy --json-schema`.
pub fn agy_sections_json_schema() -> Value {
    json!({
        "type": "object",
        "required": ["sections"],
        "additionalProperties": false,
        "properties": {
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "id", "label", "sectionType", "harmonicGroup", "isCyclicVamp",
                        "startBar", "endBar", "startCue", "jumpTo", "noJumpOut", "noJumpIn"
                    ],
                    "additionalProperties": false,
                    "properties": {
                        "id": { "type": "string" },
                        "label": { "type": "string" },
                        "sectionType": { "type": "string" },
                        "harmonicGroup": { "type": "string" },
                        "isCyclicVamp": { "type": "boolean" },
                        "startBar": { "type": "integer" },
                        "endBar": { "type": "integer" },
                        "startCue": { "type": "string" },
                        "jumpTo": { "type": "array", "items": { "type": "string" } },
                        "noJumpOut": { "type": "boolean" },
                        "noJumpIn": { "type": "boolean" }
                    }
                }
            }
        }
    })
}

/// Uppercase OpenAPI `responseSchema` expected by Gemini REST v1beta
/// `generateContent` (no `additionalProperties`, which v1beta rejects).
pub fn rest_sections_openapi_schema() -> Value {
    json!({
        "type": "OBJECT",
        "required": ["sections"],
        "properties": {
            "sections": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "required": [
                        "id", "label", "sectionType", "harmonicGroup", "isCyclicVamp",
                        "startBar", "endBar", "startCue", "jumpTo", "noJumpOut", "noJumpIn"
                    ],
                    "properties": {
                        "id": { "type": "STRING" },
                        "label": { "type": "STRING" },
                        "sectionType": { "type": "STRING" },
                        "harmonicGroup": { "type": "STRING" },
                        "isCyclicVamp": { "type": "BOOLEAN" },
                        "startBar": { "type": "INTEGER" },
                        "endBar": { "type": "INTEGER" },
                        "startCue": { "type": "STRING" },
                        "jumpTo": { "type": "ARRAY", "items": { "type": "STRING" } },
                        "noJumpOut": { "type": "BOOLEAN" },
                        "noJumpIn": { "type": "BOOLEAN" }
                    }
                }
            }
        }
    })
}

/// Strips optional markdown code fences (```json ... ```) from LLM text output.
pub fn strip_markdown_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest.find('\n').map(|idx| &rest[idx + 1..]).unwrap_or(rest);
        if let Some(body) = after_lang.strip_suffix("```") {
            return body.trim();
        }
        return after_lang.trim();
    }
    trimmed
}

/// Validates Gemini's raw section array semantically and resolves integer
/// `startBar`/`endBar` indices to exact timestamps in seconds via `bars`.
pub fn validate_and_resolve_sections(
    raw_sections: Vec<RawGeminiSection>,
    bars: &[BarEntry],
    duration_sec: f64,
) -> Result<Vec<ResolvedSection>> {
    let total_bars = bars.len();
    if total_bars == 0 {
        return Err(anyhow!("Bar table is empty"));
    }

    let mut resolved = Vec::with_capacity(raw_sections.len());
    let mut seen_ids = HashSet::new();
    for (idx, item) in raw_sections.into_iter().enumerate() {
        // Reject hallucinated out-of-range start_bar values instead of clamping
        // them onto the final bar as bogus phantom sections.
        if item.start_bar < 0
            || (item.start_bar as usize) >= total_bars
            || item.end_bar <= item.start_bar
        {
            continue;
        }
        let start_bar = item.start_bar as usize;
        let end_bar = (item.end_bar as usize).min(total_bars);
        if end_bar <= start_bar {
            continue;
        }
        let start = bar_index_to_seconds(start_bar, bars, duration_sec);
        let end = bar_index_to_seconds(end_bar, bars, duration_sec);
        if !start.is_finite() || !end.is_finite() || end <= start {
            continue;
        }
        let base_id = if item.id.trim().is_empty() {
            format!("section_{idx}")
        } else {
            item.id.trim().to_string()
        };
        let mut id = base_id.clone();
        let mut suffix = 2usize;
        while !seen_ids.insert(id.clone()) {
            id = format!("{base_id}_{suffix}");
            suffix += 1;
        }
        let label = if item.label.trim().is_empty() {
            format!("Section {}", idx + 1)
        } else {
            item.label.trim().to_string()
        };
        let section_type = if item.section_type.trim().is_empty() {
            id.clone()
        } else {
            item.section_type.trim().to_string()
        };
        let harmonic_group = if item.harmonic_group.trim().is_empty() {
            section_type.clone()
        } else {
            item.harmonic_group.trim().to_string()
        };
        resolved.push(ResolvedSection {
            id,
            label,
            section_type,
            harmonic_group,
            is_cyclic_vamp: item.is_cyclic_vamp,
            bar_anchored: true,
            start_bar,
            end_bar,
            start,
            end,
            start_cue: item.start_cue.trim().to_string(),
            jump_to: item.jump_to,
            no_jump_out: item.no_jump_out,
            no_jump_in: item.no_jump_in,
        });
    }

    if resolved.is_empty() {
        return Err(anyhow!(
            "GEMINI_INVALID_OUTPUT: Gemini returned zero valid bar-anchored sections."
        ));
    }

    // Sort ascending by start_bar and prune unknown jumpTo target IDs.
    resolved.sort_by_key(|s| (s.start_bar, s.end_bar));
    let valid_ids: HashSet<String> = resolved.iter().map(|s| s.id.clone()).collect();
    for sec in &mut resolved {
        sec.jump_to.retain(|target| valid_ids.contains(target));
    }

    Ok(resolved)
}
