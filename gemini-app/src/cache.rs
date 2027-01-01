//! Content-addressed disk cache, canonical URL index, and Favorites storage.
//!
//! Every analyzed track lives in `<data_dir>/cache/<64-hex-sha256>/` containing
//! its browser-playable `audio.<ext>`, optional `art.<ext>`, and `analysis.json`
//! (written atomically last as the commit marker). Both `favorites.json` and
//! `url_index.json` are guarded by in-process `tokio::sync::Mutex` locks and
//! persisted via `write -> sync_all -> rename` to prevent torn or lost writes.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use url::Url;
use uuid::Uuid;

use crate::beat_tracker::bars::BarEntry;
use crate::downloader::validate_http_url;
use crate::gemini::ResolvedSection;

/// Current on-disk `analysis.json` schema version.
///
/// Bumped to `4` after adding adaptive phantom double-beat suppression in
/// `post_processor.rs` and run-level missing-beat / downbeat healing in
/// `bars.rs` (alongside upgrading `POST /api/tracks/:track_id/reanalyze` to
/// re-run local BeatThis before Gemini) so previously cached tracks
/// automatically rebuild their beat and section maps on next load while
/// preserving uploaded audio and Favorites.
pub const ANALYSIS_SCHEMA_VERSION: u32 = 4;

/// Current on-disk `shader.json` schema version for custom per-song WebGL2
/// fragment shaders (`AI Visual` background mode).
///
/// Bumped to `2` when `shader.json` upgraded from a single shader to a set of
/// up to 3 contrasting visual presets per song.
pub const SHADER_SCHEMA_VERSION: u32 = 2;

/// Maximum number of Favorites stored in `favorites.json`.
const MAX_FAVORITES: usize = 2_000;

/// Maximum character length allowed for persisted title/artist/URL strings.
const MAX_META_LEN: usize = 300;

/// Lifetime of ephemeral downloaded URL audio in `<data_dir>/tmp/ephemeral/`.
///
/// Long enough for the browser to fetch and decode the buffer (including brief
/// mobile retries), while ensuring downloaded URL audio never persists on disk.
const EPHEMERAL_AUDIO_TTL: Duration = Duration::from_secs(120);

/// Background sweep cadence for expiring ephemeral URL audio files.
const EPHEMERAL_SWEEP_INTERVAL: Duration = Duration::from_secs(30);

/// Tracked in-memory entry for a single ephemeral URL audio download.
#[derive(Debug, Clone)]
struct EphemeralAudioEntry {
    path: PathBuf,
    created_at: Instant,
}

/// Complete cached analysis payload served by `GET /api/tracks/:id/analysis`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalysisDocument {
    /// On-disk schema version (`ANALYSIS_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Full 64-character lowercase hex SHA-256 of the source audio bytes.
    pub track_id: String,
    /// Human-readable track title.
    pub title: String,
    /// Human-readable artist name.
    pub artist: String,
    /// Decoded track duration in seconds.
    pub duration_sec: f64,
    /// True if `art.<ext>` exists in this cache directory.
    pub has_art: bool,
    /// Canonical audio file extension (`"m4a"`, `"mp3"`, `"flac"`, `"wav"`).
    pub audio_ext: String,
    /// True for URL-sourced tracks whose audio is fetched fresh per session
    /// and never persisted inside `<data_dir>/cache/<track_id>/`.
    #[serde(default)]
    pub ephemeral_audio: bool,
    /// Gemini backend that produced `sections` (`"agy"`, `"api"`, `"mock"`).
    pub backend: String,
    /// Exact model identifier used for section mapping.
    pub model_used: String,
    /// Sorted BeatThis beat timestamps in seconds (4-decimal rounded).
    pub beats: Vec<f64>,
    /// Cleaned 4/4 downbeat timestamps in seconds.
    pub downbeats: Vec<f64>,
    /// Canonical bar table sent to Gemini.
    pub bars: Vec<BarEntry>,
    /// Gemini sections with resolved `start` and `end` timestamps in seconds.
    pub sections: Vec<ResolvedSection>,
}

/// Single custom WebGL2 fragment shader preset stored inside `ShaderDocument`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderVariant {
    /// Short human-readable visual motif caption (e.g. "Molten Plasma Arcs").
    pub theme_title: String,
    /// Validated GLSL ES 3.00 `vec3 renderScene(vec2 uv) { ... }` shader body.
    pub glsl_body: String,
    /// Number of automatic WebGL compiler repair attempts already used for
    /// this preset (reset to 0 on fresh/forced generation; capped at 1).
    #[serde(default)]
    pub repair_attempts: u8,
}

/// Persisted per-song set of custom WebGL2 fragment shader presets stored in
/// `<data_dir>/cache/<track_id>/shader.json` and served by
/// `POST /api/tracks/:track_id/shader`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderDocument {
    /// On-disk shader schema version (`SHADER_SCHEMA_VERSION`).
    pub schema_version: u32,
    /// Canonical 64-character lowercase hex SHA-256 track ID.
    pub track_id: String,
    /// Between 1 and 3 contrasting custom WebGL2 visual presets for this track.
    pub variants: Vec<ShaderVariant>,
    /// Gemini backend that produced this shader set (`"agy"`, `"api"`, `"mock"`).
    pub backend: String,
    /// Concrete model identifier used to generate this shader set.
    pub model_used: String,
}

/// Stored Favorite entry keyed by canonical `track_id`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FavoriteEntry {
    /// Canonical 64-hex SHA-256 track ID.
    pub track_id: String,
    /// Display title.
    pub title: String,
    /// Display artist.
    pub artist: String,
    /// Original URL if imported from the web (used if cache is later purged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
}

/// Favorite returned by `GET /api/favorites` annotated with cache presence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FavoriteWithStatus {
    /// Canonical 64-hex SHA-256 track ID.
    pub track_id: String,
    /// Display title.
    pub title: String,
    /// Display artist.
    pub artist: String,
    /// Original URL if imported from the web.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    /// True if current-schema `analysis.json` and audio exist in disk cache.
    pub cached: bool,
    /// True if a local favorite's audio and prior analysis still exist on disk
    /// (for example after a schema version bump) so it can be re-analyzed with
    /// Gemini automatically without re-uploading the audio file.
    #[serde(default)]
    pub needs_reanalysis: bool,
}

/// Validates that `track_id` is strictly a 64-character lowercase hex SHA-256.
pub fn is_valid_track_id(track_id: &str) -> bool {
    track_id.len() == 64
        && track_id
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Truncates and trims untrusted metadata text to safe display length.
fn sanitize_meta_str(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return fallback.to_string();
    }
    trimmed.chars().take(MAX_META_LEN).collect()
}

/// Extracts an 11-character YouTube video ID if `url` points to YouTube.
fn extract_youtube_id(parsed: &Url) -> Option<String> {
    let host = parsed.host_str()?.to_ascii_lowercase();
    let is_yt = matches!(
        host.as_str(),
        "youtube.com" | "www.youtube.com" | "m.youtube.com" | "music.youtube.com"
    );
    if host == "youtu.be" {
        let seg = parsed.path_segments()?.next()?;
        if !seg.is_empty() && seg.len() <= 32 {
            return Some(seg.to_string());
        }
        return None;
    }
    if !is_yt {
        return None;
    }
    for (k, v) in parsed.query_pairs() {
        if k == "v" && !v.is_empty() && v.len() <= 32 {
            return Some(v.into_owned());
        }
    }
    let mut segs = parsed.path_segments()?;
    let first = segs.next()?;
    if matches!(first, "shorts" | "embed" | "v") {
        let id = segs.next()?;
        if !id.is_empty() && id.len() <= 32 {
            return Some(id.to_string());
        }
    }
    None
}

/// Canonicalizes an `http://` or `https://` URL for `url_index.json` lookups.
///
/// Normalizes YouTube links (`youtu.be`, `music.youtube.com`, `&si=`, `&t=`,
/// `&list=`) into `"yt:<video_id>"` and strips tracking query parameters on
/// SoundCloud track links so repeated imports reliably hit the disk cache.
pub fn canonicalize_url(raw_url: &str) -> String {
    let trimmed = raw_url.trim();
    let Ok(parsed) = Url::parse(trimmed) else {
        return trimmed.to_string();
    };
    if let Some(yt_id) = extract_youtube_id(&parsed) {
        return format!("yt:{yt_id}");
    }
    if let Some(host) = parsed.host_str() {
        let lower_host = host.to_ascii_lowercase();
        if matches!(
            lower_host.as_str(),
            "soundcloud.com" | "www.soundcloud.com" | "m.soundcloud.com"
        ) {
            let path = parsed.path().trim_end_matches('/').to_ascii_lowercase();
            return format!("https://soundcloud.com{path}");
        }
    }
    trimmed.to_string()
}

/// Minimal header deserialized by cache-presence checks so lookups avoid
/// parsing full beat/bar/section arrays.
#[derive(Debug, Deserialize)]
struct AnalysisHeader {
    schema_version: u32,
    audio_ext: String,
    #[serde(default)]
    ephemeral_audio: bool,
}

/// Atomically writes serialized JSON to `path` using a sibling temp file,
/// `sync_all()`, and `fs::rename`, cleaning up the temp file on any error.
fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("data"),
        Uuid::new_v4()
    );
    let tmp_path = path.with_file_name(tmp_name);
    let bytes = serde_json::to_vec_pretty(value)?;
    let write_res = (|| -> Result<()> {
        let mut file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create temp file {}", tmp_path.display()))?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| format!("Failed to commit {}", path.display()));
    }
    Ok(())
}

/// Manages `<data_dir>` cache directories, `url_index.json`, `favorites.json`,
/// and short-lived ephemeral audio files for URL-sourced tracks.
pub struct CacheStore {
    data_dir: PathBuf,
    max_cache_bytes: u64,
    url_index_lock: Mutex<()>,
    favorites_lock: Mutex<()>,
    ephemeral_audio: StdMutex<HashMap<String, EphemeralAudioEntry>>,
}

impl CacheStore {
    /// Creates a new `CacheStore` rooted at `data_dir` and ensures directory
    /// structure exists.
    pub fn new(data_dir: PathBuf, max_cache_gb: u64) -> Result<Self> {
        fs::create_dir_all(data_dir.join("cache"))?;
        fs::create_dir_all(data_dir.join("tmp"))?;
        Ok(Self {
            data_dir,
            max_cache_bytes: max_cache_gb.saturating_mul(1024 * 1024 * 1024),
            url_index_lock: Mutex::new(()),
            favorites_lock: Mutex::new(()),
            ephemeral_audio: StdMutex::new(HashMap::new()),
        })
    }

    /// Returns `<data_dir>/tmp` for staging uploads and job artifacts.
    pub fn tmp_dir(&self) -> PathBuf {
        self.data_dir.join("tmp")
    }

    /// Returns `<data_dir>/tmp/ephemeral` for short-lived URL audio downloads.
    fn ephemeral_dir(&self) -> PathBuf {
        self.data_dir.join("tmp").join("ephemeral")
    }

    /// Returns `<data_dir>/cache/<track_id>`.
    pub fn track_dir(&self, track_id: &str) -> PathBuf {
        self.data_dir.join("cache").join(track_id)
    }

    /// Returns `<data_dir>/favorites.json`.
    fn favorites_path(&self) -> PathBuf {
        self.data_dir.join("favorites.json")
    }

    /// Returns `<data_dir>/url_index.json`.
    fn url_index_path(&self) -> PathBuf {
        self.data_dir.join("url_index.json")
    }

    /// Removes orphaned staging and ephemeral audio files under `<data_dir>/tmp/`,
    /// incomplete cache directories missing `analysis.json`, and any legacy
    /// persisted `audio.*` files belonging to URL-sourced tracks so downloaded
    /// URL audio never remains on disk.
    pub fn sweep_incomplete_on_startup(&self) {
        if let Ok(entries) = fs::read_dir(self.tmp_dir()) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    let _ = fs::remove_dir_all(&p);
                } else {
                    let _ = fs::remove_file(&p);
                }
            }
        }
        let url_track_ids: HashSet<String> = self.read_url_index_unlocked().into_values().collect();
        let cache_root = self.data_dir.join("cache");
        if let Ok(entries) = fs::read_dir(&cache_root) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_dir() {
                    continue;
                }
                let analysis_path = p.join("analysis.json");
                if !analysis_path.is_file() {
                    let _ = fs::remove_dir_all(&p);
                    continue;
                }
                let dir_id = entry.file_name().to_string_lossy().into_owned();
                let is_ephemeral_hdr = fs::read(&analysis_path)
                    .ok()
                    .and_then(|b| serde_json::from_slice::<AnalysisHeader>(&b).ok())
                    .map(|h| h.ephemeral_audio)
                    .unwrap_or(false);
                if is_ephemeral_hdr || url_track_ids.contains(&dir_id) {
                    remove_cached_audio_files(&p);
                }
            }
        }
    }

    /// Checks whether a valid stored beat/section map (`analysis.json` with
    /// current schema version) exists for `track_id`, regardless of whether
    /// persistent local audio is stored on disk.
    pub fn has_analysis(&self, track_id: &str) -> bool {
        if !is_valid_track_id(track_id) {
            return false;
        }
        let path = self.track_dir(track_id).join("analysis.json");
        let Ok(bytes) = fs::read(&path) else {
            return false;
        };
        let Ok(hdr) = serde_json::from_slice::<AnalysisHeader>(&bytes) else {
            return false;
        };
        hdr.schema_version == ANALYSIS_SCHEMA_VERSION
    }

    /// Checks whether a complete persistent local cache entry (`analysis.json`
    /// + persistent local audio file) exists for `track_id`.
    ///
    /// Always returns `false` for URL-sourced (`ephemeral_audio: true`) tracks
    /// so URL imports and URL Favorites always fetch fresh audio.
    pub fn has_complete_track(&self, track_id: &str) -> bool {
        if !is_valid_track_id(track_id) {
            return false;
        }
        let path = self.track_dir(track_id).join("analysis.json");
        let Ok(bytes) = fs::read(&path) else {
            return false;
        };
        let Ok(hdr) = serde_json::from_slice::<AnalysisHeader>(&bytes) else {
            return false;
        };
        hdr.schema_version == ANALYSIS_SCHEMA_VERSION
            && !hdr.ephemeral_audio
            && self.audio_path_for(track_id, &hdr.audio_ext).is_file()
    }

    /// Checks whether a local track's cached audio file and a readable
    /// `analysis.json` exist on disk even if `schema_version` is older than
    /// `ANALYSIS_SCHEMA_VERSION`.
    ///
    /// Used so local favorites created under an earlier schema version can be
    /// upgraded automatically via Gemini re-analysis instead of failing.
    pub fn has_reanalyzable_local_track(&self, track_id: &str) -> bool {
        if !is_valid_track_id(track_id) {
            return false;
        }
        let path = self.track_dir(track_id).join("analysis.json");
        let Ok(bytes) = fs::read(&path) else {
            return false;
        };
        let Ok(hdr) = serde_json::from_slice::<AnalysisHeader>(&bytes) else {
            return false;
        };
        !hdr.ephemeral_audio && self.audio_path_for(track_id, &hdr.audio_ext).is_file()
    }

    /// Atomically replaces `analysis.json` for an already-cached track without
    /// modifying its stored audio or cover art files.
    pub async fn update_analysis(&self, doc: &AnalysisDocument) -> Result<()> {
        if !is_valid_track_id(&doc.track_id) {
            return Err(anyhow!("Invalid track_id in AnalysisDocument"));
        }
        let dir = self.track_dir(&doc.track_id);
        let doc_clone = doc.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            fs::create_dir_all(&dir)?;
            write_json_atomic(&dir.join("analysis.json"), &doc_clone)?;
            Ok(())
        })
        .await
        .context("Analysis update worker panicked")??;
        Ok(())
    }

    /// Loads a valid current-schema `shader.json` for `track_id`, returning
    /// `Ok(None)` if absent, unreadable, malformed, or from an older schema.
    pub fn load_shader(&self, track_id: &str) -> Result<Option<ShaderDocument>> {
        if !is_valid_track_id(track_id) {
            return Err(anyhow!("Invalid track_id"));
        }
        let path = self.track_dir(track_id).join("shader.json");
        let Ok(bytes) = fs::read(&path) else {
            return Ok(None);
        };
        let Ok(doc) = serde_json::from_slice::<ShaderDocument>(&bytes) else {
            return Ok(None);
        };
        if doc.schema_version != SHADER_SCHEMA_VERSION
            || doc.track_id != track_id
            || doc.variants.is_empty()
            || doc.variants.len() > 3
            || doc.variants.iter().any(|v| v.glsl_body.trim().is_empty())
        {
            return Ok(None);
        }
        Ok(Some(doc))
    }

    /// Atomically saves `shader.json` inside an existing cached track directory
    /// without calling `create_dir_all`, so concurrent LRU eviction returns a
    /// clean `TRACK_NOT_FOUND` error instead of creating an orphan directory.
    pub async fn save_shader(&self, doc: &ShaderDocument) -> Result<()> {
        if !is_valid_track_id(&doc.track_id) {
            return Err(anyhow!("Invalid track_id in ShaderDocument"));
        }
        let dir = self.track_dir(&doc.track_id);
        let doc_clone = doc.clone();
        tokio::task::spawn_blocking(move || -> Result<()> {
            if !dir.join("analysis.json").is_file() {
                return Err(anyhow!(
                    "TRACK_NOT_FOUND: Cached track analysis was not found."
                ));
            }
            let dest = dir.join("shader.json");
            let tmp_path = dir.join(format!(".shader.json.tmp.{}", Uuid::new_v4()));
            let bytes = serde_json::to_vec_pretty(&doc_clone)?;
            let write_res = (|| -> Result<()> {
                let mut file = File::create(&tmp_path)?;
                file.write_all(&bytes)?;
                file.sync_all()?;
                Ok(())
            })();
            if let Err(err) = write_res {
                let _ = fs::remove_file(&tmp_path);
                if err
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|io_e| io_e.kind() == std::io::ErrorKind::NotFound)
                {
                    return Err(anyhow!(
                        "TRACK_NOT_FOUND: Cached track was evicted before shader save."
                    ));
                }
                return Err(err).context("Failed to write temporary shader.json");
            }
            if let Err(err) = fs::rename(&tmp_path, &dest) {
                let _ = fs::remove_file(&tmp_path);
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Err(anyhow!(
                        "TRACK_NOT_FOUND: Cached track was evicted before shader commit."
                    ));
                }
                return Err(err).context("Failed to commit shader.json");
            }
            Ok(())
        })
        .await
        .context("Shader save worker panicked")??;
        Ok(())
    }

    /// Stores a freshly downloaded URL audio file in `<data_dir>/tmp/ephemeral`
    /// for short-lived session playback (never inside permanent `cache/`).
    pub fn store_ephemeral_audio(
        &self,
        track_id: &str,
        audio_source_path: &Path,
        ext: &str,
    ) -> Result<PathBuf> {
        if !is_valid_track_id(track_id) {
            return Err(anyhow!("Invalid track_id for ephemeral audio"));
        }
        let safe_ext = match ext {
            "mp3" | "m4a" | "flac" | "wav" | "ogg" => ext,
            _ => "m4a",
        };
        let eph_dir = self.ephemeral_dir();
        fs::create_dir_all(&eph_dir)?;
        let dest = eph_dir.join(format!(
            "{}-{}.{}",
            &track_id[..16],
            Uuid::new_v4(),
            safe_ext
        ));
        if fs::rename(audio_source_path, &dest).is_err() {
            fs::copy(audio_source_path, &dest).with_context(|| {
                format!(
                    "Failed to stage ephemeral audio {} -> {}",
                    audio_source_path.display(),
                    dest.display()
                )
            })?;
        }

        let mut old_paths = Vec::new();
        {
            let mut guard = self
                .ephemeral_audio
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            guard.retain(|_, entry| {
                let expired = now.duration_since(entry.created_at) >= EPHEMERAL_AUDIO_TTL;
                if expired {
                    old_paths.push(entry.path.clone());
                }
                !expired
            });
            if let Some(prev) = guard.insert(
                track_id.to_string(),
                EphemeralAudioEntry {
                    path: dest.clone(),
                    created_at: now,
                },
            ) {
                old_paths.push(prev.path);
            }
        }
        for stale in old_paths {
            let _ = fs::remove_file(stale);
        }
        Ok(dest)
    }

    /// Deletes any expired ephemeral URL audio files from `<data_dir>/tmp/ephemeral`.
    pub fn purge_expired_ephemeral(&self) {
        let mut stale = Vec::new();
        {
            let mut guard = self
                .ephemeral_audio
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            guard.retain(|_, entry| {
                let expired = now.duration_since(entry.created_at) >= EPHEMERAL_AUDIO_TTL;
                if expired {
                    stale.push(entry.path.clone());
                }
                !expired
            });
        }
        for path in stale {
            let _ = fs::remove_file(path);
        }
    }

    /// Deletes all ephemeral URL audio files immediately (called on shutdown).
    pub fn purge_all_ephemeral(&self) {
        let paths: Vec<PathBuf> = {
            let mut guard = self
                .ephemeral_audio
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.drain().map(|(_, e)| e.path).collect()
        };
        for path in paths {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_dir_all(self.ephemeral_dir());
    }

    /// Spawns a background sweeper that removes expired ephemeral URL audio
    /// files every 30 seconds until `cancel` fires.
    pub fn spawn_ephemeral_sweeper(self: &Arc<Self>, cancel: CancellationToken) {
        let store = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(EPHEMERAL_SWEEP_INTERVAL);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            ticker.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        let s = Arc::clone(&store);
                        let _ = tokio::task::spawn_blocking(move || {
                            s.purge_expired_ephemeral();
                        })
                        .await;
                    }
                }
            }
        });
    }

    /// Computes a stable ETag for an existing cached `analysis.json` based on
    /// its length and modification timestamp, returning `None` if missing.
    pub fn analysis_etag(&self, track_id: &str) -> Option<String> {
        if !is_valid_track_id(track_id) {
            return None;
        }
        let path = self.track_dir(track_id).join("analysis.json");
        let meta = fs::metadata(&path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Some(format!(
            "\"{}-{}-{}\"",
            &track_id[..16],
            meta.len(),
            mtime_ns
        ))
    }

    /// Loads `analysis.json` for `track_id`.
    pub fn load_analysis(&self, track_id: &str) -> Result<AnalysisDocument> {
        if !is_valid_track_id(track_id) {
            return Err(anyhow!("Invalid track_id"));
        }
        let path = self.track_dir(track_id).join("analysis.json");
        let bytes =
            fs::read(&path).with_context(|| format!("Cached analysis not found for {track_id}"))?;
        let doc: AnalysisDocument = serde_json::from_slice(&bytes)?;
        Ok(doc)
    }

    /// Resolves the playback audio file path for `track_id`, checking live
    /// ephemeral URL downloads first and then persistent local cache entries.
    pub fn audio_path(&self, track_id: &str) -> Result<PathBuf> {
        if !is_valid_track_id(track_id) {
            return Err(anyhow!("Invalid track_id"));
        }
        // Check active ephemeral session audio first (for URL-sourced tracks).
        self.purge_expired_ephemeral();
        let ephemeral_hit = {
            let guard = self
                .ephemeral_audio
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.get(track_id).map(|e| e.path.clone())
        };
        if let Some(eph_path) = ephemeral_hit {
            if eph_path.is_file() {
                return Ok(eph_path);
            }
        }

        let analysis_file = self.track_dir(track_id).join("analysis.json");
        let bytes = fs::read(&analysis_file)
            .with_context(|| format!("Cached analysis not found for {track_id}"))?;
        let hdr: AnalysisHeader = serde_json::from_slice(&bytes)?;
        if hdr.ephemeral_audio {
            return Err(anyhow!(
                "Session audio for URL track {track_id} expired; re-import from URL"
            ));
        }
        let path = self.audio_path_for(track_id, &hdr.audio_ext);
        if !path.is_file() {
            return Err(anyhow!("Cached audio file missing for {track_id}"));
        }
        Ok(path)
    }

    /// Builds the safe `<data_dir>/cache/<track_id>/audio.<ext>` path using a
    /// strict extension allowlist to prevent path traversal.
    fn audio_path_for(&self, track_id: &str, ext: &str) -> PathBuf {
        let safe_ext = match ext {
            "mp3" | "m4a" | "flac" | "wav" | "ogg" => ext,
            _ => "m4a",
        };
        self.track_dir(track_id).join(format!("audio.{safe_ext}"))
    }

    /// Resolves the cached cover art image path for `track_id`, if present.
    pub fn art_path(&self, track_id: &str) -> Option<PathBuf> {
        if !is_valid_track_id(track_id) {
            return None;
        }
        let dir = self.track_dir(track_id);
        for ext in ["jpg", "png", "webp"] {
            let p = dir.join(format!("art.{ext}"));
            if p.is_file() {
                return Some(p);
            }
        }
        None
    }

    /// Looks up a canonical URL in `url_index.json` and returns its `track_id`
    /// whenever a valid stored beat/section map (`analysis.json`) exists.
    pub async fn lookup_url(&self, raw_url: &str) -> Option<String> {
        let _guard = self.url_index_lock.lock().await;
        let canonical = canonicalize_url(raw_url);
        let map = self.read_url_index_unlocked();
        let track_id = map.get(&canonical)?.clone();
        if self.has_analysis(&track_id) {
            Some(track_id)
        } else {
            None
        }
    }

    /// Persists a `canonical_url -> track_id` mapping in `url_index.json`.
    pub async fn record_url_mapping(&self, raw_url: &str, track_id: &str) -> Result<()> {
        if !is_valid_track_id(track_id) {
            return Err(anyhow!("Invalid track_id"));
        }
        let _guard = self.url_index_lock.lock().await;
        let canonical = canonicalize_url(raw_url);
        let mut map = self.read_url_index_unlocked();
        map.insert(canonical, track_id.to_string());
        write_json_atomic(&self.url_index_path(), &map)
    }

    /// Reads `url_index.json` while the caller holds `url_index_lock` (or
    /// during single-threaded startup sweep), returning an empty map if absent.
    fn read_url_index_unlocked(&self) -> HashMap<String, String> {
        let path = self.url_index_path();
        let Ok(bytes) = fs::read(&path) else {
            return HashMap::new();
        };
        serde_json::from_slice(&bytes).unwrap_or_default()
    }

    /// Commits a freshly analyzed track into `<data_dir>/cache/<track_id>/`.
    ///
    /// For local tracks (`!doc.ephemeral_audio`), persists playback audio and
    /// cover art before writing `analysis.json` atomically last. For URL tracks
    /// (`doc.ephemeral_audio == true`), NEVER persists audio in `cache/` -
    /// writes only cover art and `analysis.json` permanently, and stages the
    /// downloaded audio inside `<data_dir>/tmp/ephemeral/` with a short TTL.
    pub async fn commit_track(
        &self,
        doc: &AnalysisDocument,
        audio_source_path: &Path,
        allow_hardlink: bool,
        art_source: Option<(&Path, &str)>,
        source_url: Option<&str>,
    ) -> Result<()> {
        if !is_valid_track_id(&doc.track_id) {
            return Err(anyhow!("Invalid track_id in AnalysisDocument"));
        }
        let dir = self.track_dir(&doc.track_id);
        let dest_audio = self.audio_path_for(&doc.track_id, &doc.audio_ext);
        let audio_src = audio_source_path.to_path_buf();
        let art_copy = art_source.map(|(p, e)| (p.to_path_buf(), e.to_string()));
        let doc_clone = doc.clone();
        let ephemeral = doc.ephemeral_audio;

        // Perform heavy file copy / hardlink / fsync on a blocking worker
        // thread so Tokio async workers stay responsive.
        tokio::task::spawn_blocking(move || -> Result<()> {
            fs::create_dir_all(&dir)?;

            if ephemeral {
                // Ensure no legacy persisted audio file remains for URL tracks.
                remove_cached_audio_files(&dir);
            } else if !dest_audio.is_file() {
                let tmp_audio = dir.join(format!(".audio.tmp.{}", Uuid::new_v4()));
                let linked = allow_hardlink && fs::hard_link(&audio_src, &tmp_audio).is_ok();
                if !linked {
                    if let Err(err) = fs::copy(&audio_src, &tmp_audio) {
                        let _ = fs::remove_file(&tmp_audio);
                        return Err(err).with_context(|| {
                            format!(
                                "Failed to copy playback audio {} -> {}",
                                audio_src.display(),
                                tmp_audio.display()
                            )
                        });
                    }
                }
                if let Err(err) = fs::rename(&tmp_audio, &dest_audio) {
                    let _ = fs::remove_file(&tmp_audio);
                    return Err(err.into());
                }
            }

            if let Some((art_src, art_ext)) = art_copy {
                let safe_ext = match art_ext.as_str() {
                    "jpg" | "png" | "webp" => art_ext.as_str(),
                    _ => "jpg",
                };
                let dest_art = dir.join(format!("art.{safe_ext}"));
                if !dest_art.is_file() && art_src.is_file() {
                    let tmp_art = dir.join(format!(".art.tmp.{}", Uuid::new_v4()));
                    if fs::copy(&art_src, &tmp_art).is_ok() {
                        if fs::rename(&tmp_art, &dest_art).is_err() {
                            let _ = fs::remove_file(&tmp_art);
                        }
                    } else {
                        let _ = fs::remove_file(&tmp_art);
                    }
                }
            }

            // Write analysis.json atomically last as the commit marker.
            write_json_atomic(&dir.join("analysis.json"), &doc_clone)?;
            Ok(())
        })
        .await
        .context("Cache commit worker panicked")??;

        if ephemeral {
            self.store_ephemeral_audio(&doc.track_id, audio_source_path, &doc.audio_ext)?;
        }

        if let Some(url) = source_url {
            let _ = self.record_url_mapping(url, &doc.track_id).await;
        }

        self.evict_lru_if_over_budget(&doc.track_id).await;
        Ok(())
    }

    /// Evicts oldest non-favorited cache directories when non-favorited disk
    /// usage exceeds `max_cache_bytes`.
    ///
    /// Holds `favorites_lock` across the eviction walk (strict lock order:
    /// `favorites_lock` -> `url_index_lock`) so a concurrent `upsert_favorite`
    /// can never race with directory deletion.
    async fn evict_lru_if_over_budget(&self, protect_track_id: &str) {
        if self.max_cache_bytes == 0 {
            return;
        }
        let _fav_guard = self.favorites_lock.lock().await;
        let fav_ids: HashSet<String> = self
            .read_favorites_unlocked()
            .into_iter()
            .map(|f| f.track_id)
            .collect();

        let cache_root = self.data_dir.join("cache");
        let max_bytes = self.max_cache_bytes;
        let protect_id = protect_track_id.to_string();

        let evicted_ids = tokio::task::spawn_blocking(move || -> HashSet<String> {
            let Ok(entries) = fs::read_dir(&cache_root) else {
                return HashSet::new();
            };

            let mut evictable: Vec<(String, PathBuf, u64, SystemTime)> = Vec::new();
            let mut non_fav_bytes: u64 = 0;
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let id = entry.file_name().to_string_lossy().into_owned();
                if fav_ids.contains(&id) {
                    continue;
                }
                let dir_size = dir_size_bytes(&path);
                non_fav_bytes = non_fav_bytes.saturating_add(dir_size);
                if id == protect_id {
                    continue;
                }
                let mtime = fs::metadata(path.join("analysis.json"))
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                evictable.push((id, path, dir_size, mtime));
            }

            if non_fav_bytes <= max_bytes {
                return HashSet::new();
            }

            // Sort oldest first and remove non-favorited entries until under budget.
            evictable.sort_by_key(|item| item.3);
            let mut evicted = HashSet::new();
            for (id, path, size, _) in evictable {
                if non_fav_bytes <= max_bytes {
                    break;
                }
                if fs::remove_dir_all(&path).is_ok() {
                    non_fav_bytes = non_fav_bytes.saturating_sub(size);
                    evicted.insert(id);
                }
            }
            evicted
        })
        .await
        .unwrap_or_default();

        if !evicted_ids.is_empty() {
            let _url_guard = self.url_index_lock.lock().await;
            let mut map = self.read_url_index_unlocked();
            let before = map.len();
            map.retain(|_, tid| !evicted_ids.contains(tid));
            if map.len() != before {
                let _ = write_json_atomic(&self.url_index_path(), &map);
            }
        }
    }

    /// Reads and sorts `favorites.json` while the caller holds `favorites_lock`,
    /// pruning any malformed entries and ordering by artist then title.
    fn read_favorites_unlocked(&self) -> Vec<FavoriteEntry> {
        let Ok(bytes) = fs::read(self.favorites_path()) else {
            return Vec::new();
        };
        let mut list: Vec<FavoriteEntry> = serde_json::from_slice(&bytes).unwrap_or_default();
        list.retain(|f| is_valid_track_id(&f.track_id));
        list.sort_by(|a, b| {
            let artist_cmp = a.artist.to_lowercase().cmp(&b.artist.to_lowercase());
            if artist_cmp == std::cmp::Ordering::Equal {
                a.title.to_lowercase().cmp(&b.title.to_lowercase())
            } else {
                artist_cmp
            }
        });
        list
    }

    /// Returns all saved Favorites annotated with live cache status.
    ///
    /// URL-backed favorites always report `cached: false` so clicking them
    /// downloads fresh ephemeral audio while reusing the stored beat/section
    /// map in `analysis.json`.
    pub async fn list_favorites(&self) -> Vec<FavoriteWithStatus> {
        let _guard = self.favorites_lock.lock().await;
        self.read_favorites_unlocked()
            .into_iter()
            .map(|fav| {
                let is_local = fav.source_url.is_none();
                let cached = is_local && self.has_complete_track(&fav.track_id);
                let needs_reanalysis =
                    is_local && !cached && self.has_reanalyzable_local_track(&fav.track_id);
                FavoriteWithStatus {
                    track_id: fav.track_id,
                    title: fav.title,
                    artist: fav.artist,
                    source_url: fav.source_url,
                    cached,
                    needs_reanalysis,
                }
            })
            .collect()
    }

    /// Adds or updates a Favorite keyed by `track_id`.
    pub async fn upsert_favorite(&self, mut entry: FavoriteEntry) -> Result<FavoriteEntry> {
        if !is_valid_track_id(&entry.track_id) {
            return Err(anyhow!("Invalid track_id"));
        }
        entry.title = sanitize_meta_str(&entry.title, "Unknown Track");
        entry.artist = sanitize_meta_str(&entry.artist, "Unknown Artist");
        entry.source_url = match entry.source_url {
            Some(raw) if !raw.trim().is_empty() => {
                let validated = validate_http_url(&raw)?;
                Some(validated.chars().take(MAX_META_LEN * 2).collect())
            }
            _ => None,
        };

        let _guard = self.favorites_lock.lock().await;
        let mut list = self.read_favorites_unlocked();
        let saved = if let Some(existing) = list.iter_mut().find(|f| f.track_id == entry.track_id) {
            existing.title = entry.title;
            existing.artist = entry.artist;
            if entry.source_url.is_some() {
                existing.source_url = entry.source_url;
            }
            existing.clone()
        } else {
            if list.len() >= MAX_FAVORITES {
                return Err(anyhow!("Favorites limit ({MAX_FAVORITES}) reached"));
            }
            list.push(entry.clone());
            entry
        };
        write_json_atomic(&self.favorites_path(), &list)?;
        Ok(saved)
    }

    /// Deletes a Favorite by `track_id` (no-op if absent).
    pub async fn delete_favorite(&self, track_id: &str) -> Result<()> {
        if !is_valid_track_id(track_id) {
            return Err(anyhow!("Invalid track_id"));
        }
        let _guard = self.favorites_lock.lock().await;
        let mut list = self.read_favorites_unlocked();
        let before = list.len();
        list.retain(|f| f.track_id != track_id);
        if list.len() != before {
            write_json_atomic(&self.favorites_path(), &list)?;
        }
        Ok(())
    }
}

/// Deletes any persisted `audio.*` files inside a cache directory while leaving
/// `analysis.json` and cover artwork intact.
fn remove_cached_audio_files(dir: &Path) {
    for ext in ["mp3", "m4a", "flac", "wav", "ogg"] {
        let p = dir.join(format!("audio.{ext}"));
        if p.is_file() {
            let _ = fs::remove_file(&p);
        }
    }
}

/// Computes total file byte size of a single cache directory.
fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}
