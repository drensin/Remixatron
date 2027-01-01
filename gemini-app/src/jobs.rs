//! Single-concurrency analysis job queue with deduplication, cancellation,
//! and plain JSON polling state.
//!
//! Coordinates URL downloads, uploaded files, and `--music-dir` tracks through
//! one `Semaphore(1)` analysis pipeline so concurrent requests from multiple
//! browsers queue cleanly without thrashing CPU or Gemini quota.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tokio::sync::{Mutex, Notify, Semaphore};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::audio::{
    decode_audio_for_analysis, fallback_title_artist_from_filename, probe_audio_tags, AudioError,
};
use crate::beat_tracker::bars::{build_downbeat_bar_table, condition_beat_grid};
use crate::beat_tracker::BeatTrackerBackend;
use crate::cache::{
    canonicalize_url, AnalysisDocument, CacheStore, ShaderDocument, ShaderVariant,
    ANALYSIS_SCHEMA_VERSION, SHADER_SCHEMA_VERSION,
};
use crate::downloader::{
    download_audio_only, download_audio_url, find_binary, transcode_browser_m4a, YtdlpCookies,
};
use crate::gemini::shader::sanitize_repair_error;
use crate::gemini::GeminiBackend;

/// Maximum number of queued + running jobs allowed concurrently.
const MAX_ACTIVE_JOBS: usize = 8;

/// Maximum number of concurrent/queued shader generation requests.
const MAX_ACTIVE_SHADER_REQUESTS: usize = 6;

/// Per-track cooldown between forced (`force: true`) shader regenerations.
const SHADER_FORCE_COOLDOWN: Duration = Duration::from_secs(5);

/// Retention duration for finished job records before memory eviction.
const TERMINAL_JOB_TTL: Duration = Duration::from_secs(15 * 60);

/// Error envelope embedded in `JobState` and HTTP error responses.
#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorBody {
    /// Machine-readable uppercase error code.
    pub code: String,
    /// Human-readable explanation.
    pub message: String,
}

/// Early track metadata surfaced during active download/analysis (Metadata
/// Shielding).
#[derive(Debug, Clone, Serialize)]
pub struct JobMetadata {
    pub title: String,
    pub artist: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub art_url: Option<String>,
}

/// Public polling snapshot returned by `GET /api/jobs/:job_id`.
#[derive(Debug, Clone, Serialize)]
pub struct JobState {
    pub job_id: String,
    /// `"queued" | "running" | "ready" | "error" | "cancelled"`.
    pub status: String,
    /// `"queued" | "downloading" | "decoding" | "beat_tracking" | "mapping_sections" | "ready"`.
    pub stage: String,
    pub message: String,
    pub progress: f32,
    pub metadata: Option<JobMetadata>,
    pub track_id: Option<String>,
    pub error: Option<ApiErrorBody>,
}

/// Submission outcome returned by `POST /api/tracks/{url,upload,library}`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum TrackSubmitResult {
    /// Track was already cached on disk and is ready for immediate playback.
    Ready { track_id: String },
    /// Track was enqueued (or attached to an identical in-flight job).
    Queued { job_id: String },
}

struct JobRecord {
    state: JobState,
    cancel: CancellationToken,
    canonical_url: Option<String>,
    track_id_alias: Option<String>,
    temp_art: Option<(PathBuf, &'static str)>,
    finished_at: Option<Instant>,
    /// Keeps job staging directory alive while art may still be served.
    _staging_guard: Option<Arc<tempfile::TempDir>>,
}

/// Parameters controlling job execution.
#[derive(Clone)]
pub struct JobConfig {
    pub max_duration_sec: u64,
    pub ytdlp_cookies: Option<YtdlpCookies>,
}

/// Shared coordinator managing track analysis jobs, queue limits, and dedup.
pub struct JobManager {
    cache: Arc<CacheStore>,
    beat_tracker: BeatTrackerBackend,
    gemini: GeminiBackend,
    config: JobConfig,
    root_cancel: CancellationToken,
    analysis_sem: Arc<Semaphore>,
    upload_sem: Arc<Semaphore>,
    shader_sem: Arc<Semaphore>,
    shader_in_flight: Arc<AtomicUsize>,
    shader_cooldowns: Arc<Mutex<HashMap<String, Instant>>>,
    jobs: Arc<Mutex<HashMap<String, JobRecord>>>,
    active_tasks: Arc<AtomicUsize>,
    shutdown_notify: Arc<Notify>,
}

/// RAII guard cancelling a child `CancellationToken` when an HTTP request
/// handler future is dropped (for example on browser `AbortController.abort()`
/// or client disconnect).
struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// RAII guard decrementing `shader_in_flight` when a shader request completes.
struct ShaderSlotGuard(Arc<AtomicUsize>);

impl Drop for ShaderSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII tracker decrementing `active_tasks` when a spawned job task exits so
/// graceful shutdown can wait until all child process groups are reaped.
struct ActiveTaskGuard {
    count: Arc<AtomicUsize>,
    notify: Arc<Notify>,
}

impl Drop for ActiveTaskGuard {
    fn drop(&mut self) {
        if self.count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify.notify_waiters();
        }
    }
}

impl JobManager {
    /// Creates a new `JobManager` wired to the server's cache and backends.
    pub fn new(
        cache: Arc<CacheStore>,
        beat_tracker: BeatTrackerBackend,
        gemini: GeminiBackend,
        config: JobConfig,
        root_cancel: CancellationToken,
    ) -> Self {
        Self {
            cache,
            beat_tracker,
            gemini,
            config,
            root_cancel,
            analysis_sem: Arc::new(Semaphore::new(1)),
            upload_sem: Arc::new(Semaphore::new(2)),
            shader_sem: Arc::new(Semaphore::new(1)),
            shader_in_flight: Arc::new(AtomicUsize::new(0)),
            shader_cooldowns: Arc::new(Mutex::new(HashMap::new())),
            jobs: Arc::new(Mutex::new(HashMap::new())),
            active_tasks: Arc::new(AtomicUsize::new(0)),
            shutdown_notify: Arc::new(Notify::new()),
        }
    }

    /// Increments the active background-task counter and returns an RAII guard
    /// that decrements and notifies shutdown waiters on drop.
    fn track_task(&self) -> ActiveTaskGuard {
        self.active_tasks.fetch_add(1, Ordering::AcqRel);
        ActiveTaskGuard {
            count: Arc::clone(&self.active_tasks),
            notify: Arc::clone(&self.shutdown_notify),
        }
    }

    /// Waits up to `timeout` for all active background jobs to finish reaping
    /// their subprocess groups during graceful server shutdown.
    pub async fn wait_for_shutdown(&self, timeout: Duration) {
        let _ = tokio::time::timeout(timeout, async {
            loop {
                let notified = self.shutdown_notify.notified();
                tokio::pin!(notified);
                // Register waiter eagerly BEFORE checking the atomic counter so
                // a concurrent drop can never cause a lost wakeup.
                notified.as_mut().enable();
                if self.active_tasks.load(Ordering::Acquire) == 0 {
                    break;
                }
                notified.await;
            }
        })
        .await;
    }

    /// Returns the semaphore bounding concurrent streaming multipart uploads.
    pub fn upload_semaphore(&self) -> Arc<Semaphore> {
        Arc::clone(&self.upload_sem)
    }

    /// Returns the current polling state for `job_id`, if present.
    pub async fn get_job(&self, job_id: &str) -> Option<JobState> {
        let mut guard = self.jobs.lock().await;
        prune_expired_jobs(&mut guard);
        guard.get(job_id).map(|r| r.state.clone())
    }

    /// Returns the cover-art file path for an active or just-completed job.
    pub async fn get_job_art(&self, job_id: &str) -> Option<(PathBuf, &'static str)> {
        let guard = self.jobs.lock().await;
        let rec = guard.get(job_id)?;
        if let Some(temp) = rec.temp_art.clone() {
            return Some(temp);
        }
        // Fall back to committed cache art if the job just transitioned to ready.
        let tid = rec.state.track_id.as_deref()?;
        let path = self.cache.art_path(tid)?;
        let ext = match path.extension().and_then(|s| s.to_str()) {
            Some("png") => "png",
            Some("webp") => "webp",
            _ => "jpg",
        };
        Some((path, ext))
    }

    /// Cancels a queued or running job via its `CancellationToken`.
    pub async fn cancel_job(&self, job_id: &str) -> bool {
        let mut guard = self.jobs.lock().await;
        if let Some(rec) = guard.get_mut(job_id) {
            if matches!(rec.state.status.as_str(), "queued" | "running") {
                rec.cancel.cancel();
                rec.state.status = "cancelled".to_string();
                rec.state.message = "Analysis cancelled.".to_string();
                rec.temp_art = None;
                rec._staging_guard = None;
                rec.finished_at = Some(Instant::now());
            }
            return true;
        }
        false
    }

    /// Submits an HTTP(S) URL for fresh `yt-dlp` download.
    ///
    /// Never serves persisted URL audio from disk: if a stored beat/section
    /// map already exists for this URL, downloads fresh ephemeral audio and
    /// reuses the stored map without re-running BeatThis or Gemini.
    pub async fn submit_url(
        self: &Arc<Self>,
        raw_url: String,
    ) -> Result<TrackSubmitResult, (axum::http::StatusCode, ApiErrorBody)> {
        let canonical = canonicalize_url(&raw_url);
        let cached_track_id = self.cache.lookup_url(&raw_url).await;

        // Only require Gemini when no stored beat/section map exists yet.
        if cached_track_id.is_none() && matches!(self.gemini, GeminiBackend::None) {
            return Err(gemini_not_configured_err());
        }

        let initial_msg = if cached_track_id.is_some() {
            "Queued to fetch fresh audio..."
        } else {
            "Queued for URL download..."
        };

        let (job_id, job_cancel) = {
            let mut guard = self.jobs.lock().await;
            prune_expired_jobs(&mut guard);
            if let Some(existing) = find_active_by_url(&guard, &canonical) {
                return Ok(TrackSubmitResult::Queued { job_id: existing });
            }
            if active_job_count(&guard) >= MAX_ACTIVE_JOBS {
                return Err(queue_full_err());
            }
            let job_id = Uuid::new_v4().to_string();
            let cancel = self.root_cancel.child_token();
            guard.insert(
                job_id.clone(),
                JobRecord {
                    state: initial_job_state(&job_id, initial_msg),
                    cancel: cancel.clone(),
                    canonical_url: Some(canonical),
                    track_id_alias: cached_track_id.clone(),
                    temp_art: None,
                    finished_at: None,
                    _staging_guard: None,
                },
            );
            (job_id, cancel)
        };

        let task_guard = self.track_task();
        let mgr = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            let _guard = task_guard;
            mgr.run_url_job(jid, raw_url, cached_track_id, job_cancel)
                .await;
        });

        Ok(TrackSubmitResult::Queued { job_id })
    }

    /// Submits a staged uploaded audio file (already hashed to `track_id`) for
    /// instant cache hit or queued analysis.
    #[allow(clippy::too_many_arguments)]
    pub async fn submit_local_file(
        self: &Arc<Self>,
        track_id: String,
        source_path: PathBuf,
        original_filename: String,
        fallback_title_artist: Option<(String, String)>,
        allow_hardlink: bool,
        staging_guard: Option<Arc<tempfile::TempDir>>,
    ) -> Result<TrackSubmitResult, (axum::http::StatusCode, ApiErrorBody)> {
        // Fast path: already analyzed and cached on disk.
        if self.cache.has_complete_track(&track_id) {
            return Ok(TrackSubmitResult::Ready { track_id });
        }

        if matches!(self.gemini, GeminiBackend::None) {
            return Err(gemini_not_configured_err());
        }

        // Acquire the job table lock to deduplicate concurrent submissions of
        // the exact same audio SHA-256 and enforce the active-job queue cap.
        let (job_id, job_cancel) = {
            let mut guard = self.jobs.lock().await;
            prune_expired_jobs(&mut guard);
            if self.cache.has_complete_track(&track_id) {
                return Ok(TrackSubmitResult::Ready { track_id });
            }
            if let Some(existing) = find_active_by_track(&guard, &track_id) {
                return Ok(TrackSubmitResult::Queued { job_id: existing });
            }
            if active_job_count(&guard) >= MAX_ACTIVE_JOBS {
                return Err(queue_full_err());
            }
            let job_id = Uuid::new_v4().to_string();
            let cancel = self.root_cancel.child_token();
            guard.insert(
                job_id.clone(),
                JobRecord {
                    state: initial_job_state(&job_id, "Queued for audio analysis..."),
                    cancel: cancel.clone(),
                    canonical_url: None,
                    track_id_alias: Some(track_id.clone()),
                    temp_art: None,
                    finished_at: None,
                    _staging_guard: staging_guard.clone(),
                },
            );
            (job_id, cancel)
        };

        let task_guard = self.track_task();
        let mgr = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            let _guard = task_guard;
            mgr.run_local_job(
                jid,
                track_id,
                source_path,
                original_filename,
                fallback_title_artist,
                allow_hardlink,
                staging_guard,
                job_cancel,
            )
            .await;
        });

        Ok(TrackSubmitResult::Queued { job_id })
    }

    /// Queues a full BeatThis + Gemini re-analysis for an already-analyzed
    /// track.
    ///
    /// Re-decodes audio, re-runs BeatThis ONNX and `condition_beat_grid` to
    /// produce a fresh beat/bar grid, then re-maps sections with Gemini. For
    /// URL-sourced tracks whose short-lived ephemeral audio has expired,
    /// accepts an optional validated `source_url` so the worker can temporarily
    /// re-fetch audio without storing it in `cache/`.
    pub async fn submit_reanalyze(
        self: &Arc<Self>,
        track_id: String,
        source_url: Option<String>,
    ) -> Result<TrackSubmitResult, (axum::http::StatusCode, ApiErrorBody)> {
        if matches!(self.gemini, GeminiBackend::None) {
            return Err(gemini_not_configured_err());
        }

        let existing_doc = self.cache.load_analysis(&track_id).map_err(|_| {
            (
                axum::http::StatusCode::NOT_FOUND,
                ApiErrorBody {
                    code: "TRACK_NOT_FOUND".to_string(),
                    message: "Cached track analysis was not found.".to_string(),
                },
            )
        })?;

        // Verify audio is reachable now (either local cache or active ephemeral
        // download) or can be re-fetched transiently from source_url.
        let has_audio_now = self.cache.audio_path(&track_id).is_ok();
        if !has_audio_now && source_url.is_none() {
            return Err((
                axum::http::StatusCode::CONFLICT,
                ApiErrorBody {
                    code: "AUDIO_UNAVAILABLE".to_string(),
                    message: "Session audio for this URL track has expired. Please reload the URL to re-analyze."
                        .to_string(),
                },
            ));
        }

        let (job_id, job_cancel) = {
            let mut guard = self.jobs.lock().await;
            prune_expired_jobs(&mut guard);
            if let Some(existing) = find_active_by_track(&guard, &track_id) {
                return Ok(TrackSubmitResult::Queued { job_id: existing });
            }
            if active_job_count(&guard) >= MAX_ACTIVE_JOBS {
                return Err(queue_full_err());
            }
            let job_id = Uuid::new_v4().to_string();
            let cancel = self.root_cancel.child_token();
            let mut state =
                initial_job_state(&job_id, "Queued to re-analyze beats and sections...");
            let art_url = existing_doc
                .has_art
                .then(|| format!("/api/tracks/{track_id}/art"));
            state.metadata = Some(JobMetadata {
                title: existing_doc.title.clone(),
                artist: existing_doc.artist.clone(),
                art_url,
            });
            guard.insert(
                job_id.clone(),
                JobRecord {
                    state,
                    cancel: cancel.clone(),
                    canonical_url: None,
                    track_id_alias: Some(track_id.clone()),
                    temp_art: None,
                    finished_at: None,
                    _staging_guard: None,
                },
            );
            (job_id, cancel)
        };

        let task_guard = self.track_task();
        let mgr = Arc::clone(self);
        let jid = job_id.clone();
        tokio::spawn(async move {
            let _guard = task_guard;
            mgr.run_reanalyze_job(jid, track_id, existing_doc, source_url, job_cancel)
                .await;
        });

        Ok(TrackSubmitResult::Queued { job_id })
    }

    /// Directly loads or generates (or repairs) a per-song set of custom WebGL2
    /// fragment shader presets for `track_id`, returning `ShaderDocument` inline.
    ///
    /// Fast cache hits return immediately without acquiring `shader_sem`.
    /// Background prefetches (`prefetch: true`) fail fast with `429 SHADER_BUSY`
    /// whenever song analysis or another shader request is active so silent
    /// pre-generation never starves interactive requests. Generation/repair runs
    /// inside a spawned cooperative worker tied to `track_task()` and
    /// `CancelOnDrop` so client disconnect cleanly reaps any `agy` subprocess.
    pub async fn generate_or_load_shader(
        self: &Arc<Self>,
        track_id: String,
        force: bool,
        prefetch: bool,
        repair_index: Option<usize>,
        repair_error: Option<String>,
    ) -> Result<ShaderDocument, (axum::http::StatusCode, ApiErrorBody)> {
        if force && (repair_error.is_some() || repair_index.is_some() || prefetch) {
            return Err((
                axum::http::StatusCode::BAD_REQUEST,
                ApiErrorBody {
                    code: "INVALID_SHADER_REQUEST".to_string(),
                    message: "Cannot combine `force: true` with `prefetch`, `repair_index`, or `repair_error`."
                        .to_string(),
                },
            ));
        }
        if prefetch && (repair_error.is_some() || repair_index.is_some()) {
            return Err((
                axum::http::StatusCode::BAD_REQUEST,
                ApiErrorBody {
                    code: "INVALID_SHADER_REQUEST".to_string(),
                    message: "Cannot combine `prefetch: true` with repair parameters.".to_string(),
                },
            ));
        }
        if repair_index.is_some() && repair_error.is_none() {
            return Err((
                axum::http::StatusCode::BAD_REQUEST,
                ApiErrorBody {
                    code: "INVALID_SHADER_REQUEST".to_string(),
                    message: "`repair_index` requires a non-empty `repair_error`.".to_string(),
                },
            ));
        }

        let sanitized_repair = match repair_error {
            Some(raw) => match sanitize_repair_error(&raw) {
                Ok(clean) => Some(clean),
                Err(err) => {
                    let full = err.to_string();
                    let (code, msg) = split_error_code(&full);
                    return Err((
                        axum::http::StatusCode::BAD_REQUEST,
                        ApiErrorBody {
                            code: code.to_string(),
                            message: msg,
                        },
                    ));
                }
            },
            None => None,
        };

        let analysis = self.cache.load_analysis(&track_id).map_err(|_| {
            (
                axum::http::StatusCode::NOT_FOUND,
                ApiErrorBody {
                    code: "TRACK_NOT_FOUND".to_string(),
                    message: "Cached track analysis was not found.".to_string(),
                },
            )
        })?;

        // Fast cache hit path (no semaphore wait).
        if !force && sanitized_repair.is_none() {
            if let Ok(Some(doc)) = self.cache.load_shader(&track_id) {
                return Ok(doc);
            }
        }

        if matches!(self.gemini, GeminiBackend::None) {
            return Err(gemini_not_configured_err());
        }

        // Fail fast for background prefetch when song analysis or another
        // shader generation is already in flight so interactive work stays
        // unblocked and quota stays focused on foreground requests.
        if prefetch
            && (self.shader_sem.available_permits() == 0
                || self.analysis_sem.available_permits() == 0
                || self.shader_in_flight.load(Ordering::SeqCst) > 0)
        {
            return Err((
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                ApiErrorBody {
                    code: "SHADER_BUSY".to_string(),
                    message: "Skipping background visual pre-generation while Gemini is busy."
                        .to_string(),
                },
            ));
        }

        let target_repair_idx = repair_index.unwrap_or(0);

        // Pre-validate repair preconditions before acquiring a queue slot.
        if sanitized_repair.is_some() {
            match self.cache.load_shader(&track_id) {
                Ok(Some(existing)) => {
                    let Some(target) = existing.variants.get(target_repair_idx) else {
                        return Err((
                            axum::http::StatusCode::BAD_REQUEST,
                            ApiErrorBody {
                                code: "INVALID_SHADER_REQUEST".to_string(),
                                message: "Requested `repair_index` is out of range for this track's cached presets."
                                    .to_string(),
                            },
                        ));
                    };
                    if target.repair_attempts >= 1 {
                        return Err((
                            axum::http::StatusCode::CONFLICT,
                            ApiErrorBody {
                                code: "SHADER_REPAIR_LIMIT".to_string(),
                                message: "Automatic shader repair was already attempted for this preset. Try another preset or roll a new set."
                                    .to_string(),
                            },
                        ));
                    }
                }
                _ => {
                    return Err((
                        axum::http::StatusCode::NOT_FOUND,
                        ApiErrorBody {
                            code: "SHADER_NOT_FOUND".to_string(),
                            message: "No cached shader exists for this track to repair."
                                .to_string(),
                        },
                    ));
                }
            }
        }

        // Enforce bounded concurrency queue cap on parked shader requests.
        let prev = self.shader_in_flight.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_ACTIVE_SHADER_REQUESTS {
            self.shader_in_flight.fetch_sub(1, Ordering::AcqRel);
            return Err((
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                ApiErrorBody {
                    code: "SHADER_QUEUE_FULL".to_string(),
                    message:
                        "Too many visual generation requests in progress. Please retry in a moment."
                            .to_string(),
                },
            ));
        }
        let slot_guard = ShaderSlotGuard(Arc::clone(&self.shader_in_flight));

        let req_cancel = self.root_cancel.child_token();
        let _cancel_on_drop = CancelOnDrop(req_cancel.clone());
        let task_guard = self.track_task();
        let mgr = Arc::clone(self);

        let handle = tokio::spawn(async move {
            let _slot = slot_guard;
            let _task = task_guard;

            let Ok(_permit) = acquire_permit_or_cancel(&mgr.shader_sem, &req_cancel).await else {
                return Err(shader_error_response(&anyhow!(
                    "JOB_CANCELLED: Shader generation was cancelled."
                )));
            };

            // Re-check cache / prefetch / repair / cooldown strictly under `shader_sem`.
            let existing = mgr.cache.load_shader(&track_id).ok().flatten();
            if !force && sanitized_repair.is_none() {
                if let Some(doc) = existing {
                    return Ok(doc);
                }
            }

            if prefetch && mgr.analysis_sem.available_permits() == 0 {
                return Err((
                    axum::http::StatusCode::TOO_MANY_REQUESTS,
                    ApiErrorBody {
                        code: "SHADER_BUSY".to_string(),
                        message: "Skipping background visual pre-generation while Gemini is busy."
                            .to_string(),
                    },
                ));
            }

            if let Some(ref repair_msg) = sanitized_repair {
                let Some(mut prev_doc) = existing else {
                    return Err((
                        axum::http::StatusCode::NOT_FOUND,
                        ApiErrorBody {
                            code: "SHADER_NOT_FOUND".to_string(),
                            message: "No cached shader exists for this track to repair."
                                .to_string(),
                        },
                    ));
                };
                let (orig_theme, failed_glsl, prev_attempts) = {
                    let Some(target) = prev_doc.variants.get(target_repair_idx) else {
                        return Err((
                            axum::http::StatusCode::BAD_REQUEST,
                            ApiErrorBody {
                                code: "INVALID_SHADER_REQUEST".to_string(),
                                message: "Requested `repair_index` is out of range for this track's cached presets."
                                    .to_string(),
                            },
                        ));
                    };
                    if target.repair_attempts >= 1 {
                        return Err((
                            axum::http::StatusCode::CONFLICT,
                            ApiErrorBody {
                                code: "SHADER_REPAIR_LIMIT".to_string(),
                                message: "Automatic shader repair was already attempted for this preset. Try another preset or roll a new set."
                                    .to_string(),
                            },
                        ));
                    }
                    (
                        target.theme_title.clone(),
                        target.glsl_body.clone(),
                        target.repair_attempts,
                    )
                };
                let tmp_root = mgr.cache.tmp_dir();
                let gen_res = mgr
                    .gemini
                    .repair_shader_variant(
                        &orig_theme,
                        &failed_glsl,
                        repair_msg.as_str(),
                        &tmp_root,
                        &req_cancel,
                    )
                    .await
                    .map_err(|e| shader_error_response(&e))?;

                if let Some(slot) = prev_doc.variants.get_mut(target_repair_idx) {
                    slot.glsl_body = gen_res.glsl_body;
                    slot.repair_attempts = prev_attempts.saturating_add(1);
                }
                mgr.cache
                    .save_shader(&prev_doc)
                    .await
                    .map_err(|e| shader_error_response(&e))?;
                return Ok(prev_doc);
            }

            if force {
                let now = Instant::now();
                let mut cds = mgr.shader_cooldowns.lock().await;
                cds.retain(|_, ts| now.saturating_duration_since(*ts) < SHADER_FORCE_COOLDOWN);
                if cds.contains_key(&track_id) {
                    return Err((
                        axum::http::StatusCode::TOO_MANY_REQUESTS,
                        ApiErrorBody {
                            code: "SHADER_COOLDOWN".to_string(),
                            message:
                                "Please wait a few seconds before rolling a new set for this track."
                                    .to_string(),
                        },
                    ));
                }
            }

            let previous_themes: Vec<String> = if force {
                existing
                    .as_ref()
                    .map(|d| d.variants.iter().map(|v| v.theme_title.clone()).collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let tmp_root = mgr.cache.tmp_dir();
            let gen_res = mgr
                .gemini
                .generate_shader_set(
                    &analysis,
                    &previous_themes,
                    !prefetch,
                    &tmp_root,
                    &req_cancel,
                )
                .await
                .map_err(|e| shader_error_response(&e))?;

            let doc = ShaderDocument {
                schema_version: SHADER_SCHEMA_VERSION,
                track_id: track_id.clone(),
                variants: gen_res
                    .variants
                    .into_iter()
                    .map(|v| ShaderVariant {
                        theme_title: v.theme_title,
                        glsl_body: v.glsl_body,
                        repair_attempts: 0,
                    })
                    .collect(),
                backend: gen_res.backend_name,
                model_used: gen_res.model_used,
            };
            mgr.cache
                .save_shader(&doc)
                .await
                .map_err(|e| shader_error_response(&e))?;

            if force {
                let now = Instant::now();
                let mut cds = mgr.shader_cooldowns.lock().await;
                cds.retain(|_, ts| now.saturating_duration_since(*ts) < SHADER_FORCE_COOLDOWN);
                cds.insert(track_id, now);
            }

            Ok(doc)
        });

        match handle.await {
            Ok(res) => res,
            Err(join_err) => Err((
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                ApiErrorBody {
                    code: "INTERNAL_ERROR".to_string(),
                    message: format!("Shader generation task panicked: {join_err}"),
                },
            )),
        }
    }

    /// Background worker for `POST /api/tracks/:track_id/reanalyze`.
    ///
    /// Re-decodes the track's audio, re-runs BeatThis ONNX and
    /// `condition_beat_grid` to build a fresh beat/bar grid, runs Gemini
    /// section mapping against the updated bar table, and atomically replaces
    /// `analysis.json` on completion.
    async fn run_reanalyze_job(
        self: Arc<Self>,
        job_id: String,
        track_id: String,
        existing_doc: AnalysisDocument,
        source_url: Option<String>,
        cancel: CancellationToken,
    ) {
        let Ok(_permit) = acquire_permit_or_cancel(&self.analysis_sem, &cancel).await else {
            self.mark_cancelled(&job_id).await;
            return;
        };

        if cancel.is_cancelled() {
            self.mark_cancelled(&job_id).await;
            return;
        }

        // Relax duration ceiling for already-cached tracks so a previously
        // accepted long track is never rejected on re-analysis if the server's
        // `--max-duration-sec` flag was lowered later.
        let max_dur_sec = self
            .config
            .max_duration_sec
            .max(existing_doc.duration_sec.ceil().max(0.0) as u64 + 5);

        // Prefer already-available local or ephemeral audio; only re-download
        // into a temporary staging dir when a URL track's ephemeral file has
        // expired after its 2-minute TTL. If the resolved audio lives inside
        // the ephemeral tmp dir, copy/hardlink it into a job-scoped staging
        // TempDir first so the background 120s TTL sweeper cannot unlink it
        // while BeatThis and Gemini are reading it; if the sweeper already
        // unlinked it in that narrow window, fall through cleanly to URL
        // re-download when `source_url` is available.
        let mut resolved_audio: Option<(PathBuf, String)> = None;
        if let Ok(path) = self.cache.audio_path(&track_id) {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_else(|| existing_doc.audio_ext.clone());
            if path.starts_with(self.cache.tmp_dir()) {
                let staging = match tempfile::tempdir_in(self.cache.tmp_dir()) {
                    Ok(d) => Arc::new(d),
                    Err(e) => {
                        self.mark_error(&job_id, "INTERNAL_ERROR", format!("Temp dir failed: {e}"))
                            .await;
                        return;
                    }
                };
                let staged_path = staging.path().join(format!("reanalyze.{ext}"));
                let staged_ok = match tokio::fs::hard_link(&path, &staged_path).await {
                    Ok(()) => true,
                    Err(_) => tokio::fs::copy(&path, &staged_path).await.is_ok(),
                };
                if staged_ok {
                    self.attach_staging(&job_id, Arc::clone(&staging)).await;
                    resolved_audio = Some((staged_path, ext));
                }
            } else {
                resolved_audio = Some((path, ext));
            }
        }

        let (listen_path, listen_ext) = match resolved_audio {
            Some(pair) => pair,
            None => {
                let Some(raw_url) = source_url else {
                    self.mark_error(
                        &job_id,
                        "AUDIO_UNAVAILABLE",
                        "Session audio for this URL track has expired. Please reload the URL to re-analyze."
                            .to_string(),
                    )
                    .await;
                    return;
                };

                let staging = match tempfile::tempdir_in(self.cache.tmp_dir()) {
                    Ok(d) => Arc::new(d),
                    Err(e) => {
                        self.mark_error(&job_id, "INTERNAL_ERROR", format!("Temp dir failed: {e}"))
                            .await;
                        return;
                    }
                };
                self.attach_staging(&job_id, Arc::clone(&staging)).await;
                self.update_progress(
                    &job_id,
                    "downloading",
                    "Fetching fresh audio for re-analysis...",
                    0.18,
                )
                .await;

                let dl_path = match download_audio_only(
                    &raw_url,
                    staging.path(),
                    max_dur_sec,
                    self.config.ytdlp_cookies.as_ref(),
                    &cancel,
                )
                .await
                {
                    Ok(p) => p,
                    Err(err) => {
                        self.fail_from_error(&job_id, err).await;
                        return;
                    }
                };
                let ext = dl_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_else(|| "m4a".to_string());
                (dl_path, ext)
            }
        };

        if cancel.is_cancelled() {
            self.mark_cancelled(&job_id).await;
            return;
        }

        // Step 1: Decode audio to 22,050 Hz mono PCM for fresh BeatThis
        // tracking.
        self.update_progress(&job_id, "decoding", "Decoding audio...", 0.30)
            .await;

        let decode_path = listen_path.clone();
        let decode_ext = listen_ext.clone();
        let max_dur = max_dur_sec as f64;
        let decoded = match tokio::task::spawn_blocking(move || {
            decode_audio_for_analysis(&decode_path, Some(decode_ext.as_str()), max_dur)
        })
        .await
        {
            Ok(Ok(d)) => d,
            Ok(Err(AudioError::TooShort { duration_sec })) => {
                self.mark_error(
                    &job_id,
                    "AUDIO_TOO_SHORT",
                    format!("Audio is too short ({duration_sec:.1}s; minimum is 10s)."),
                )
                .await;
                return;
            }
            Ok(Err(AudioError::TooLong {
                duration_sec,
                max_duration_sec,
            })) => {
                self.mark_error(
                    &job_id,
                    "AUDIO_TOO_LONG",
                    format!(
                        "Audio is too long ({duration_sec:.0}s; maximum is {max_duration_sec:.0}s)."
                    ),
                )
                .await;
                return;
            }
            Ok(Err(AudioError::Decode(err))) => {
                self.mark_error(&job_id, "UNSUPPORTED_AUDIO", err.to_string())
                    .await;
                return;
            }
            Err(err) => {
                self.mark_error(&job_id, "INTERNAL_ERROR", format!("Decode panicked: {err}"))
                    .await;
                return;
            }
        };

        if cancel.is_cancelled() {
            self.mark_cancelled(&job_id).await;
            return;
        }

        // Step 2: Re-run BeatThis ONNX and condition the beat/bar grid.
        self.update_progress(
            &job_id,
            "beat_tracking",
            "Re-tracking beats with BeatThis...",
            0.48,
        )
        .await;

        let tracker = self.beat_tracker.clone();
        let signal = decoded.signal_22k;
        let duration_sec = decoded.duration_sec;
        let bt_out =
            match tokio::task::spawn_blocking(move || tracker.track_beats(&signal, duration_sec))
                .await
            {
                Ok(Ok(res)) => res,
                Ok(Err(err)) => {
                    self.mark_error(&job_id, "BEAT_TRACKING_FAILED", err.to_string())
                        .await;
                    return;
                }
                Err(err) => {
                    self.mark_error(
                        &job_id,
                        "INTERNAL_ERROR",
                        format!("BeatThis panicked: {err}"),
                    )
                    .await;
                    return;
                }
            };

        if cancel.is_cancelled() {
            self.mark_cancelled(&job_id).await;
            return;
        }

        let (conditioned_beats, conditioned_raw_downbeats) =
            condition_beat_grid(&bt_out.beats, &bt_out.downbeats);
        let (cleaned_downbeats, bars) =
            build_downbeat_bar_table(&conditioned_beats, &conditioned_raw_downbeats, duration_sec);
        if bars.is_empty() {
            self.mark_error(
                &job_id,
                "BEAT_TRACKING_FAILED",
                "Could not build musical bar grid from audio.".to_string(),
            )
            .await;
            return;
        }

        // Step 3: Re-map song structure with Gemini against the refreshed bars.
        self.update_progress(
            &job_id,
            "mapping_sections",
            "Re-mapping song structure with Gemini...",
            0.72,
        )
        .await;

        let tmp_root = self.cache.tmp_dir();
        let gem_res = match self
            .gemini
            .map_sections(
                &listen_path,
                &listen_ext,
                &bars,
                duration_sec,
                &tmp_root,
                &cancel,
            )
            .await
        {
            Ok(r) => r,
            Err(err) => {
                self.fail_from_error(&job_id, err).await;
                return;
            }
        };

        if cancel.is_cancelled() {
            self.mark_cancelled(&job_id).await;
            return;
        }

        let updated_doc = AnalysisDocument {
            schema_version: ANALYSIS_SCHEMA_VERSION,
            duration_sec,
            backend: gem_res.backend_name,
            model_used: gem_res.model_used,
            beats: conditioned_beats,
            downbeats: cleaned_downbeats,
            bars,
            sections: gem_res.sections,
            ..existing_doc
        };

        if let Err(err) = self.cache.update_analysis(&updated_doc).await {
            self.mark_error(&job_id, "CACHE_WRITE_FAILED", err.to_string())
                .await;
            return;
        }

        self.mark_ready(&job_id, track_id).await;
    }

    /// Background worker for `POST /api/tracks/url`.
    ///
    /// When a saved beat/section map already exists for `raw_url`, downloads
    /// fresh ephemeral audio only and skips BeatThis/Gemini; otherwise runs
    /// full download + decode + BeatThis + Gemini analysis without persisting
    /// the downloaded audio inside `cache/`.
    async fn run_url_job(
        self: Arc<Self>,
        job_id: String,
        raw_url: String,
        initial_cached_id: Option<String>,
        cancel: CancellationToken,
    ) {
        let Ok(_permit) = acquire_permit_or_cancel(&self.analysis_sem, &cancel).await else {
            self.mark_cancelled(&job_id).await;
            return;
        };

        let staging = match tempfile::tempdir_in(self.cache.tmp_dir()) {
            Ok(d) => Arc::new(d),
            Err(e) => {
                self.mark_error(&job_id, "INTERNAL_ERROR", format!("Temp dir failed: {e}"))
                    .await;
                return;
            }
        };
        self.attach_staging(&job_id, Arc::clone(&staging)).await;

        // Re-check URL map after acquiring the queue permit so back-to-back
        // submissions reuse the just-created beat/section map.
        let cached_track_id = match initial_cached_id {
            Some(id) if self.cache.has_analysis(&id) => Some(id),
            _ => self.cache.lookup_url(&raw_url).await,
        };

        // Fast path: stored beat & section map exists -> download fresh audio
        // only into ephemeral session storage and reuse stored analysis.json.
        if let Some(existing_id) = cached_track_id {
            if let Ok(existing_doc) = self.cache.load_analysis(&existing_id) {
                {
                    let mut guard = self.jobs.lock().await;
                    if let Some(rec) = guard.get_mut(&job_id) {
                        if matches!(rec.state.status.as_str(), "queued" | "running") {
                            let art_url = existing_doc
                                .has_art
                                .then(|| format!("/api/tracks/{existing_id}/art"));
                            rec.state.metadata = Some(JobMetadata {
                                title: existing_doc.title.clone(),
                                artist: existing_doc.artist.clone(),
                                art_url,
                            });
                            rec.state.stage = "downloading".to_string();
                            rec.state.message =
                                "Downloading fresh audio (reusing saved song map)...".to_string();
                            rec.state.progress = 0.35;
                        }
                    }
                }

                let dl_path = match download_audio_only(
                    &raw_url,
                    staging.path(),
                    self.config.max_duration_sec,
                    self.config.ytdlp_cookies.as_ref(),
                    &cancel,
                )
                .await
                {
                    Ok(p) => p,
                    Err(err) => {
                        self.fail_from_error(&job_id, err).await;
                        return;
                    }
                };

                let ext = dl_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_else(|| "m4a".to_string());
                if let Err(err) = self
                    .cache
                    .store_ephemeral_audio(&existing_id, &dl_path, &ext)
                {
                    self.mark_error(&job_id, "CACHE_WRITE_FAILED", err.to_string())
                        .await;
                    return;
                }
                self.mark_ready(&job_id, existing_id).await;
                return;
            }
        }

        self.update_progress(&job_id, "downloading", "Fetching track info...", 0.10)
            .await;

        let jobs_ref = Arc::clone(&self.jobs);
        let jid_meta = job_id.clone();
        let dl_res = download_audio_url(
            &raw_url,
            staging.path(),
            self.config.max_duration_sec,
            self.config.ytdlp_cookies.as_ref(),
            &cancel,
            move |early| {
                let jobs_ref = Arc::clone(&jobs_ref);
                let jid = jid_meta.clone();
                async move {
                    let mut guard = jobs_ref.lock().await;
                    if let Some(rec) = guard.get_mut(&jid) {
                        if !matches!(rec.state.status.as_str(), "queued" | "running") {
                            return;
                        }
                        let art_url = early
                            .art_path
                            .as_ref()
                            .map(|_| format!("/api/jobs/{jid}/art"));
                        rec.temp_art = early.art_path;
                        rec.state.metadata = Some(JobMetadata {
                            title: early.title,
                            artist: early.artist,
                            art_url,
                        });
                        rec.state.stage = "downloading".to_string();
                        rec.state.message = "Downloading audio...".to_string();
                        rec.state.progress = 0.22;
                    }
                }
            },
        )
        .await;

        let downloaded = match dl_res {
            Ok(d) => d,
            Err(err) => {
                self.fail_from_error(&job_id, err).await;
                return;
            }
        };

        // Hash downloaded audio to check if this exact song already has a
        // stored beat & section map under another URL alias.
        let dl_path = downloaded.audio_path.clone();
        let hash_res = tokio::task::spawn_blocking(move || sha256_file(&dl_path)).await;
        let track_id = match hash_res {
            Ok(Ok(id)) => id,
            Ok(Err(e)) => {
                self.mark_error(&job_id, "INTERNAL_ERROR", format!("Hash failed: {e}"))
                    .await;
                return;
            }
            Err(e) => {
                self.mark_error(&job_id, "INTERNAL_ERROR", format!("Task join failed: {e}"))
                    .await;
                return;
            }
        };

        self.set_track_alias(&job_id, &track_id).await;
        if self.cache.has_analysis(&track_id) {
            let ext = downloaded
                .audio_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_else(|| "m4a".to_string());
            if let Err(err) =
                self.cache
                    .store_ephemeral_audio(&track_id, &downloaded.audio_path, &ext)
            {
                self.mark_error(&job_id, "CACHE_WRITE_FAILED", err.to_string())
                    .await;
                return;
            }
            let _ = self.cache.record_url_mapping(&raw_url, &track_id).await;
            self.mark_ready(&job_id, track_id).await;
            return;
        }

        self.analyze_and_commit(
            &job_id,
            track_id,
            &downloaded.audio_path,
            None,
            Some((downloaded.title, downloaded.artist)),
            downloaded.art_path,
            Some(&raw_url),
            false,
            staging.path(),
            &cancel,
        )
        .await;
    }

    /// Background worker for local uploads and `--music-dir` library tracks:
    /// extracts early ID3/Vorbis tags for fast UI metadata, then runs full
    /// decode + BeatThis + Gemini analysis.
    #[allow(clippy::too_many_arguments)]
    async fn run_local_job(
        self: Arc<Self>,
        job_id: String,
        track_id: String,
        source_path: PathBuf,
        original_filename: String,
        fallback_title_artist: Option<(String, String)>,
        allow_hardlink: bool,
        existing_staging: Option<Arc<tempfile::TempDir>>,
        cancel: CancellationToken,
    ) {
        let Ok(_permit) = acquire_permit_or_cancel(&self.analysis_sem, &cancel).await else {
            self.mark_cancelled(&job_id).await;
            return;
        };

        if self.cache.has_complete_track(&track_id) {
            self.mark_ready(&job_id, track_id).await;
            return;
        }

        // Reuse the upload's staging directory when present so staged upload
        // files stay alive until the analysis completes; create a fresh one
        // only for read-only library files that have no prior staging dir.
        let staging = match existing_staging {
            Some(dir) => dir,
            None => match tempfile::tempdir_in(self.cache.tmp_dir()) {
                Ok(d) => {
                    let arc = Arc::new(d);
                    self.attach_staging(&job_id, Arc::clone(&arc)).await;
                    arc
                }
                Err(e) => {
                    self.mark_error(&job_id, "INTERNAL_ERROR", format!("Temp dir failed: {e}"))
                        .await;
                    return;
                }
            },
        };

        let ext_hint = Path::new(&original_filename)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());

        // Fast early tag probe for instant Metadata Shielding.
        let probe_path = source_path.clone();
        let probe_ext = ext_hint.clone();
        let staging_art_dir = staging.path().to_path_buf();
        let (fallback_title, fallback_artist) = fallback_title_artist
            .unwrap_or_else(|| fallback_title_artist_from_filename(&original_filename));
        let mut resolved_title_artist = (fallback_title.clone(), fallback_artist.clone());
        if let Ok(tags) =
            tokio::task::spawn_blocking(move || probe_audio_tags(&probe_path, probe_ext.as_deref()))
                .await
        {
            let title = tags.title.unwrap_or(fallback_title);
            let artist = tags.artist.unwrap_or(fallback_artist);
            resolved_title_artist = (title.clone(), artist.clone());
            let mut temp_art = None;
            if let Some(art) = tags.art {
                let p = staging_art_dir.join(format!("early_art.{}", art.ext));
                if tokio::fs::write(&p, &art.bytes).await.is_ok() {
                    temp_art = Some((p, art.ext));
                }
            }
            let mut guard = self.jobs.lock().await;
            if let Some(rec) = guard.get_mut(&job_id) {
                if matches!(rec.state.status.as_str(), "queued" | "running") {
                    let art_url = temp_art.as_ref().map(|_| format!("/api/jobs/{job_id}/art"));
                    rec.temp_art = temp_art;
                    rec.state.metadata = Some(JobMetadata {
                        title,
                        artist,
                        art_url,
                    });
                }
            }
        }

        self.analyze_and_commit(
            &job_id,
            track_id,
            &source_path,
            ext_hint.as_deref(),
            Some(resolved_title_artist),
            None,
            None,
            allow_hardlink,
            staging.path(),
            &cancel,
        )
        .await;
    }

    /// Shared core analysis pipeline: decodes audio to 22,050 Hz mono PCM,
    /// transcodes browser-incompatible formats if needed, runs BeatThis ONNX,
    /// conditions the beat/bar grid (unifying 2x/0.5x tempo octave flips and
    /// healing missing-beat dropouts), maps sections with Gemini, and commits
    /// results to `CacheStore`.
    #[allow(clippy::too_many_arguments)]
    async fn analyze_and_commit(
        &self,
        job_id: &str,
        track_id: String,
        source_path: &Path,
        ext_hint: Option<&str>,
        override_title_artist: Option<(String, String)>,
        override_art: Option<(PathBuf, &'static str)>,
        source_url: Option<&str>,
        allow_hardlink: bool,
        staging_dir: &Path,
        cancel: &CancellationToken,
    ) {
        if cancel.is_cancelled() {
            self.mark_cancelled(job_id).await;
            return;
        }

        self.update_progress(job_id, "decoding", "Decoding audio...", 0.30)
            .await;

        let decode_path = source_path.to_path_buf();
        let decode_ext = ext_hint.map(str::to_string);
        let max_dur = self.config.max_duration_sec as f64;
        let decoded = match tokio::task::spawn_blocking(move || {
            decode_audio_for_analysis(&decode_path, decode_ext.as_deref(), max_dur)
        })
        .await
        {
            Ok(Ok(d)) => d,
            Ok(Err(AudioError::TooShort { duration_sec })) => {
                self.mark_error(
                    job_id,
                    "AUDIO_TOO_SHORT",
                    format!("Audio is too short ({duration_sec:.1}s; minimum is 10s)."),
                )
                .await;
                return;
            }
            Ok(Err(AudioError::TooLong {
                duration_sec,
                max_duration_sec,
            })) => {
                self.mark_error(
                    job_id,
                    "AUDIO_TOO_LONG",
                    format!(
                        "Audio is too long ({duration_sec:.0}s; maximum is {max_duration_sec:.0}s)."
                    ),
                )
                .await;
                return;
            }
            Ok(Err(AudioError::Decode(err))) => {
                self.mark_error(job_id, "UNSUPPORTED_AUDIO", err.to_string())
                    .await;
                return;
            }
            Err(err) => {
                self.mark_error(job_id, "INTERNAL_ERROR", format!("Decode panicked: {err}"))
                    .await;
                return;
            }
        };

        // Resolve final title/artist/art metadata.
        let (fallback_title, fallback_artist) = source_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(fallback_title_artist_from_filename)
            .unwrap_or_else(|| ("Unknown Track".to_string(), "Unknown Artist".to_string()));
        let (title, artist) = if let Some((t, a)) = override_title_artist {
            (t, a)
        } else {
            (
                decoded.tags.title.unwrap_or(fallback_title),
                decoded.tags.artist.unwrap_or(fallback_artist),
            )
        };

        let mut final_art = override_art;
        if final_art.is_none() {
            if let Some(art) = decoded.tags.art {
                let p = staging_dir.join(format!("extracted_art.{}", art.ext));
                if tokio::fs::write(&p, &art.bytes).await.is_ok() {
                    final_art = Some((p, art.ext));
                }
            }
        }

        // Convert browser-incompatible codecs (Ogg/Opus/ALAC/AIFF/unknown) or
        // >25 MB lossless files to 192 kbps AAC .m4a when ffmpeg is available.
        let mut playback_path = source_path.to_path_buf();
        let mut playback_ext = decoded.canonical_ext.to_string();
        let mut can_hardlink = allow_hardlink;
        let strictly_requires_transcode = matches!(decoded.canonical_ext, "aiff" | "bin");
        if decoded.needs_browser_transcode {
            if find_binary("ffmpeg").is_some() {
                let m4a_path = staging_dir.join("playback.m4a");
                match transcode_browser_m4a(source_path, &m4a_path, cancel).await {
                    Ok(()) => {
                        playback_path = m4a_path;
                        playback_ext = "m4a".to_string();
                        can_hardlink = false;
                    }
                    Err(err) if err.to_string().starts_with("JOB_CANCELLED:") => {
                        self.mark_cancelled(job_id).await;
                        return;
                    }
                    Err(err) if strictly_requires_transcode => {
                        self.fail_from_error(job_id, err).await;
                        return;
                    }
                    Err(_) => {}
                }
            } else if strictly_requires_transcode {
                self.mark_error(
                    job_id,
                    "FFMPEG_REQUIRED",
                    "ffmpeg is required to convert this audio format for browser playback."
                        .to_string(),
                )
                .await;
                return;
            }
        }

        if cancel.is_cancelled() {
            self.mark_cancelled(job_id).await;
            return;
        }

        // Step 2: Run native BeatThis ONNX inside spawn_blocking.
        self.update_progress(
            job_id,
            "beat_tracking",
            "Tracking beats with BeatThis...",
            0.50,
        )
        .await;

        let tracker = self.beat_tracker.clone();
        let signal = decoded.signal_22k;
        let duration_sec = decoded.duration_sec;
        let bt_out =
            match tokio::task::spawn_blocking(move || tracker.track_beats(&signal, duration_sec))
                .await
            {
                Ok(Ok(res)) => res,
                Ok(Err(err)) => {
                    self.mark_error(job_id, "BEAT_TRACKING_FAILED", err.to_string())
                        .await;
                    return;
                }
                Err(err) => {
                    self.mark_error(
                        job_id,
                        "INTERNAL_ERROR",
                        format!("BeatThis panicked: {err}"),
                    )
                    .await;
                    return;
                }
            };

        if cancel.is_cancelled() {
            self.mark_cancelled(job_id).await;
            return;
        }

        let (conditioned_beats, conditioned_raw_downbeats) =
            condition_beat_grid(&bt_out.beats, &bt_out.downbeats);
        let (cleaned_downbeats, bars) =
            build_downbeat_bar_table(&conditioned_beats, &conditioned_raw_downbeats, duration_sec);
        if bars.is_empty() {
            self.mark_error(
                job_id,
                "BEAT_TRACKING_FAILED",
                "Could not build musical bar grid from audio.".to_string(),
            )
            .await;
            return;
        }

        // Step 3: Map song structure with Gemini (agy CLI or GEMINI_API_KEY).
        self.update_progress(
            job_id,
            "mapping_sections",
            "Mapping song structure with Gemini...",
            0.72,
        )
        .await;

        let tmp_root = self.cache.tmp_dir();
        let gem_res = match self
            .gemini
            .map_sections(
                &playback_path,
                &playback_ext,
                &bars,
                duration_sec,
                &tmp_root,
                cancel,
            )
            .await
        {
            Ok(r) => r,
            Err(err) => {
                self.fail_from_error(job_id, err).await;
                return;
            }
        };

        if cancel.is_cancelled() {
            self.mark_cancelled(job_id).await;
            return;
        }

        let doc = AnalysisDocument {
            schema_version: ANALYSIS_SCHEMA_VERSION,
            track_id: track_id.clone(),
            title,
            artist,
            duration_sec,
            has_art: final_art.is_some(),
            audio_ext: playback_ext,
            ephemeral_audio: source_url.is_some(),
            backend: gem_res.backend_name,
            model_used: gem_res.model_used,
            beats: conditioned_beats,
            downbeats: cleaned_downbeats,
            bars,
            sections: gem_res.sections,
        };

        let art_ref = final_art.as_ref().map(|(p, ext)| (p.as_path(), *ext));
        if let Err(err) = self
            .cache
            .commit_track(&doc, &playback_path, can_hardlink, art_ref, source_url)
            .await
        {
            self.mark_error(job_id, "CACHE_WRITE_FAILED", err.to_string())
                .await;
            return;
        }

        self.mark_ready(job_id, track_id).await;
    }

    /// Keeps a job's temporary staging directory alive inside its `JobRecord`
    /// until the job completes or is cancelled.
    async fn attach_staging(&self, job_id: &str, staging: Arc<tempfile::TempDir>) {
        let mut guard = self.jobs.lock().await;
        if let Some(rec) = guard.get_mut(job_id) {
            if matches!(rec.state.status.as_str(), "queued" | "running") {
                rec._staging_guard = Some(staging);
            }
        }
    }

    /// Associates a resolved `track_id` with an in-flight job for deduplication.
    async fn set_track_alias(&self, job_id: &str, track_id: &str) {
        let mut guard = self.jobs.lock().await;
        if let Some(rec) = guard.get_mut(job_id) {
            rec.track_id_alias = Some(track_id.to_string());
        }
    }

    /// Updates an active job's stage, user-facing status message, and progress.
    async fn update_progress(&self, job_id: &str, stage: &str, message: &str, progress: f32) {
        let mut guard = self.jobs.lock().await;
        if let Some(rec) = guard.get_mut(job_id) {
            if rec.state.status == "cancelled" {
                return;
            }
            rec.state.status = "running".to_string();
            rec.state.stage = stage.to_string();
            rec.state.message = message.to_string();
            rec.state.progress = progress;
        }
    }

    /// Marks a job `ready` with its final `track_id` and releases temporary
    /// staging directories (no-op if the job was already cancelled).
    async fn mark_ready(&self, job_id: &str, track_id: String) {
        let mut guard = self.jobs.lock().await;
        if let Some(rec) = guard.get_mut(job_id) {
            if rec.state.status == "cancelled" {
                rec.temp_art = None;
                rec._staging_guard = None;
                return;
            }
            rec.state.status = "ready".to_string();
            rec.state.stage = "ready".to_string();
            rec.state.message = "Ready".to_string();
            rec.state.progress = 1.0;
            rec.state.track_id = Some(track_id);
            rec.temp_art = None;
            rec._staging_guard = None;
            rec.finished_at = Some(Instant::now());
        }
    }

    /// Marks a job `cancelled` and releases its temporary staging directory.
    async fn mark_cancelled(&self, job_id: &str) {
        let mut guard = self.jobs.lock().await;
        if let Some(rec) = guard.get_mut(job_id) {
            rec.state.status = "cancelled".to_string();
            rec.state.message = "Analysis cancelled.".to_string();
            rec.temp_art = None;
            rec._staging_guard = None;
            rec.finished_at = Some(Instant::now());
        }
    }

    /// Marks a job `error` with structured `code` and human-readable `message`.
    async fn mark_error(&self, job_id: &str, code: &str, message: String) {
        let mut guard = self.jobs.lock().await;
        if let Some(rec) = guard.get_mut(job_id) {
            if rec.state.status == "cancelled" {
                rec.temp_art = None;
                rec._staging_guard = None;
                return;
            }
            rec.state.status = "error".to_string();
            rec.state.message = message.clone();
            rec.state.error = Some(ApiErrorBody {
                code: code.to_string(),
                message,
            });
            rec.temp_art = None;
            rec._staging_guard = None;
            rec.finished_at = Some(Instant::now());
        }
    }

    /// Converts an `anyhow::Error` into either `mark_cancelled` or `mark_error`.
    async fn fail_from_error(&self, job_id: &str, err: anyhow::Error) {
        let full = err.to_string();
        if full.starts_with("JOB_CANCELLED:") {
            self.mark_cancelled(job_id).await;
            return;
        }
        let (code, msg) = split_error_code(&full);
        self.mark_error(job_id, code, msg).await;
    }
}

/// Splits an error string prefixed with `"ERROR_CODE: details"` into `(code, msg)`.
pub fn split_error_code(raw: &str) -> (&str, String) {
    if let Some((prefix, rest)) = raw.split_once(':') {
        let trimmed = prefix.trim();
        if !trimmed.is_empty()
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        {
            return (trimmed, rest.trim().to_string());
        }
    }
    ("ANALYSIS_FAILED", raw.trim().to_string())
}

/// Computes the 64-character lowercase hex SHA-256 digest of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Waits to acquire a concurrency permit from `sem`, aborting immediately if
/// `cancel` fires while waiting in the queue.
async fn acquire_permit_or_cancel<'a>(
    sem: &'a Semaphore,
    cancel: &CancellationToken,
) -> Result<tokio::sync::SemaphorePermit<'a>> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(anyhow!("JOB_CANCELLED")),
        permit = sem.acquire() => permit.map_err(|_| anyhow!("Queue semaphore closed")),
    }
}

/// Constructs the initial `queued` `JobState` returned before a worker starts.
fn initial_job_state(job_id: &str, message: &str) -> JobState {
    JobState {
        job_id: job_id.to_string(),
        status: "queued".to_string(),
        stage: "queued".to_string(),
        message: message.to_string(),
        progress: 0.05,
        metadata: None,
        track_id: None,
        error: None,
    }
}

/// Counts how many jobs are currently `queued` or `running`.
fn active_job_count(map: &HashMap<String, JobRecord>) -> usize {
    map.values()
        .filter(|r| matches!(r.state.status.as_str(), "queued" | "running"))
        .count()
}

/// Finds an existing active job matching `canonical_url` for deduplication.
fn find_active_by_url(map: &HashMap<String, JobRecord>, canonical_url: &str) -> Option<String> {
    map.iter()
        .find(|(_, r)| {
            matches!(r.state.status.as_str(), "queued" | "running")
                && r.canonical_url.as_deref() == Some(canonical_url)
        })
        .map(|(id, _)| id.clone())
}

/// Finds an existing active job matching `track_id` for deduplication.
fn find_active_by_track(map: &HashMap<String, JobRecord>, track_id: &str) -> Option<String> {
    map.iter()
        .find(|(_, r)| {
            matches!(r.state.status.as_str(), "queued" | "running")
                && r.track_id_alias.as_deref() == Some(track_id)
        })
        .map(|(id, _)| id.clone())
}

/// Removes completed/failed/cancelled job records older than `TERMINAL_JOB_TTL`.
fn prune_expired_jobs(map: &mut HashMap<String, JobRecord>) {
    let now = Instant::now();
    map.retain(|_, rec| match rec.finished_at {
        Some(t) => now.saturating_duration_since(t) < TERMINAL_JOB_TTL,
        None => true,
    });
}

/// Builds the HTTP 503 error returned when neither `agy` nor `GEMINI_API_KEY`
/// is configured for uncached tracks.
fn gemini_not_configured_err() -> (axum::http::StatusCode, ApiErrorBody) {
    (
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        ApiErrorBody {
            code: "GEMINI_NOT_CONFIGURED".to_string(),
            message: "Neither `agy` CLI nor GEMINI_API_KEY is configured; only cached tracks can be played."
                .to_string(),
        },
    )
}

/// Maps an `anyhow::Error` from shader generation/caching into an explicit
/// HTTP status code and `ApiErrorBody`.
fn shader_error_response(err: &anyhow::Error) -> (axum::http::StatusCode, ApiErrorBody) {
    let full = err.to_string();
    let (code, message) = split_error_code(&full);
    let status = match code {
        "TRACK_NOT_FOUND" | "SHADER_NOT_FOUND" => axum::http::StatusCode::NOT_FOUND,
        "QUOTA_EXHAUSTED" => axum::http::StatusCode::TOO_MANY_REQUESTS,
        "AGY_AUTH_REQUIRED" | "MODEL_UNAVAILABLE" | "GEMINI_NOT_CONFIGURED" | "JOB_CANCELLED" => {
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        }
        "SUBPROCESS_TIMEOUT" => axum::http::StatusCode::GATEWAY_TIMEOUT,
        "GEMINI_INVALID_OUTPUT" | "AGY_FAILED" | "GEMINI_API_ERROR" => {
            axum::http::StatusCode::BAD_GATEWAY
        }
        _ => axum::http::StatusCode::INTERNAL_SERVER_ERROR,
    };
    (
        status,
        ApiErrorBody {
            code: code.to_string(),
            message,
        },
    )
}

/// Builds the HTTP 429 error returned when the active job queue is full.
fn queue_full_err() -> (axum::http::StatusCode, ApiErrorBody) {
    (
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        ApiErrorBody {
            code: "QUEUE_FULL".to_string(),
            message: format!(
                "Analysis queue is full ({MAX_ACTIVE_JOBS} active jobs). Please wait a moment."
            ),
        },
    )
}
