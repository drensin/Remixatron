//! Axum 0.7 HTTP router, CSRF Origin authority guard, streaming multipart
//! uploads, cache/audio/art serving, and embedded static `web/` frontend.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::multipart::MultipartRejection;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Request, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, ETAG, HOST, IF_NONE_MATCH, ORIGIN};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, delete, get, post};
use axum::{Json, Router};
use include_dir::{include_dir, Dir};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tower::ServiceExt;
use tower_http::services::ServeFile;
use url::Url;

use crate::cache::{is_valid_track_id, CacheStore, FavoriteEntry};
use crate::downloader::{validate_http_url, ToolVersions};
use crate::jobs::{sha256_file, ApiErrorBody, JobManager, TrackSubmitResult};
use crate::library::{LibraryTrackInfo, MusicLibrary};

/// Embedded `web/` directory compiled straight into the headless server binary.
static EMBEDDED_WEB: Dir<'_> = include_dir!("$CARGO_MANIFEST_DIR/web");

/// Maximum raw audio upload size accepted on `POST /api/tracks/upload` (100 MiB).
const MAX_UPLOAD_BYTES: usize = 100 * 1024 * 1024;

/// Multipart body ceiling allowing 2 MiB of form framing overhead above the
/// 100 MiB raw audio limit so valid 100 MiB files are not prematurely rejected.
const MAX_UPLOAD_BODY_BYTES: usize = MAX_UPLOAD_BYTES + 2 * 1024 * 1024;

/// Maximum JSON request body size on standard API endpoints (1 MiB).
const MAX_JSON_BYTES: usize = 1024 * 1024;

/// Shared Axum application state injected into every route handler.
pub struct AppState {
    pub cache: Arc<CacheStore>,
    pub jobs: Arc<JobManager>,
    pub library: Arc<MusicLibrary>,
    pub tools: ToolVersions,
    pub onnx_ready: bool,
    pub backend_name: String,
    pub model_name: Option<String>,
    pub web_dir_override: Option<PathBuf>,
}

#[derive(Serialize)]
struct HealthResponse {
    onnx_ready: bool,
    backend: String,
    model: Option<String>,
    ytdlp_version: Option<String>,
    ffmpeg_version: Option<String>,
    library_enabled: bool,
}

#[derive(Deserialize)]
struct UrlSubmitRequest {
    url: String,
}

#[derive(Deserialize)]
struct LibrarySubmitRequest {
    id: String,
}

#[derive(Deserialize, Default)]
struct ReanalyzeTrackRequest {
    #[serde(default)]
    source_url: Option<String>,
}

#[derive(Deserialize, Default)]
struct GenerateShaderRequest {
    #[serde(default)]
    force: bool,
    #[serde(default)]
    prefetch: bool,
    #[serde(default)]
    repair_index: Option<usize>,
    #[serde(default)]
    repair_error: Option<String>,
}

#[derive(Serialize)]
struct LibraryListResponse {
    enabled: bool,
    tracks: Vec<LibraryTrackInfo>,
}

/// Constructs the complete Axum router with CSRF protection, per-route body
/// limits, JSON 404 fallback for `/api/*`, and embedded static asset serving.
pub fn build_router(state: Arc<AppState>) -> Router {
    let upload_route = Router::new()
        .route("/api/tracks/upload", post(handle_upload_track))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BODY_BYTES))
        .layer(middleware::from_fn(enforce_same_origin));

    let mutating_json_routes = Router::new()
        .route("/api/tracks/url", post(handle_submit_url))
        .route("/api/tracks/library", post(handle_submit_library))
        .route(
            "/api/tracks/:track_id/reanalyze",
            post(handle_reanalyze_track),
        )
        .route("/api/tracks/:track_id/shader", post(handle_generate_shader))
        .route("/api/favorites", post(handle_upsert_favorite))
        .route("/api/favorites/:track_id", delete(handle_delete_favorite))
        .route("/api/jobs/:job_id", delete(handle_cancel_job))
        .layer(DefaultBodyLimit::max(MAX_JSON_BYTES))
        .layer(middleware::from_fn(enforce_same_origin));

    let read_api_routes = Router::new()
        .route("/api/health", get(handle_health))
        .route("/api/jobs/:job_id", get(handle_get_job))
        .route("/api/jobs/:job_id/art", get(handle_get_job_art))
        .route("/api/tracks/:track_id/analysis", get(handle_get_analysis))
        .route("/api/tracks/:track_id/audio", get(handle_get_audio))
        .route("/api/tracks/:track_id/art", get(handle_get_art))
        .route("/api/library", get(handle_list_library))
        .route("/api/favorites", get(handle_list_favorites))
        .route("/api", any(handle_api_not_found))
        .route("/api/*rest", any(handle_api_not_found));

    Router::new()
        .merge(upload_route)
        .merge(mutating_json_routes)
        .merge(read_api_routes)
        .route("/", get(handle_static_index))
        .route("/*path", get(handle_static_path))
        .with_state(state)
}

/// Rejects cross-origin `POST`/`DELETE` requests where `Origin`'s authority
/// (`host[:port]`) does not match the request `Host` header, and enforces
/// `application/json` on non-multipart `POST` routes.
async fn enforce_same_origin(req: Request, next: Next) -> Response {
    let headers = req.headers();
    let origins: Vec<&HeaderValue> = headers.get_all(ORIGIN).iter().collect();
    if origins.len() > 1 {
        return err_response(
            StatusCode::FORBIDDEN,
            "FORBIDDEN_ORIGIN",
            "Multiple Origin headers are not permitted.",
        );
    }
    if let Some(origin_hdr) = origins.first() {
        let Ok(origin_val) = origin_hdr.to_str() else {
            return err_response(
                StatusCode::FORBIDDEN,
                "FORBIDDEN_ORIGIN",
                "Invalid Origin header encoding.",
            );
        };
        let host_val = headers
            .get(HOST)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !origin_matches_host(origin_val, host_val) {
            return err_response(
                StatusCode::FORBIDDEN,
                "FORBIDDEN_ORIGIN",
                "Cross-origin mutating requests are blocked.",
            );
        }
    }

    if req.method() == axum::http::Method::POST && req.uri().path() != "/api/tracks/upload" {
        let is_json = headers
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|ct| {
                ct.split(';')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            })
            .unwrap_or(false);
        if !is_json {
            return err_response(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "UNSUPPORTED_MEDIA_TYPE",
                "Expected Content-Type: application/json.",
            );
        }
    }

    next.run(req).await
}

/// Compares the full authority (`host[:port]`, normalizing default ports 80/443)
/// of an `http`/`https` `Origin` URL against the HTTP `Host` header.
fn origin_matches_host(origin: &str, host_header: &str) -> bool {
    let Ok(parsed) = Url::parse(origin.trim()) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return false;
    }
    let Some(origin_host) = parsed.host_str() else {
        return false;
    };
    let origin_auth = match parsed.port() {
        Some(port) => format!("{origin_host}:{port}"),
        None => origin_host.to_string(),
    };
    let host_clean = host_header.trim();
    if origin_auth.eq_ignore_ascii_case(host_clean) {
        return true;
    }
    // Also match when Host explicitly includes default port 80/443.
    let explicit_default = match parsed.scheme() {
        "http" => format!("{origin_host}:80"),
        "https" => format!("{origin_host}:443"),
        _ => return false,
    };
    parsed.port().is_none() && explicit_default.eq_ignore_ascii_case(host_clean)
}

/// Converts an Axum JSON extraction failure into our structured JSON error
/// envelope (`PAYLOAD_TOO_LARGE` for HTTP 413, `INVALID_JSON` otherwise).
fn json_rejection_response(rej: JsonRejection) -> Response {
    let status = rej.status();
    let code = if status == StatusCode::PAYLOAD_TOO_LARGE {
        "PAYLOAD_TOO_LARGE"
    } else {
        "INVALID_JSON"
    };
    err_response(status, code, rej.body_text())
}

/// Builds a JSON error response with HTTP `status`, machine `code`, and
/// plain-English `message`.
fn err_response(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(ApiErrorBody {
            code: code.to_string(),
            message: message.into(),
        }),
    )
        .into_response()
}

/// Translates a `JobManager` submission result into HTTP 200 (`Ready`),
/// HTTP 202 (`Queued`), or a structured JSON error response.
fn submit_response(res: Result<TrackSubmitResult, (StatusCode, ApiErrorBody)>) -> Response {
    match res {
        Ok(TrackSubmitResult::Ready { track_id }) => {
            (StatusCode::OK, Json(TrackSubmitResult::Ready { track_id })).into_response()
        }
        Ok(TrackSubmitResult::Queued { job_id }) => (
            StatusCode::ACCEPTED,
            Json(TrackSubmitResult::Queued { job_id }),
        )
            .into_response(),
        Err((status, body)) => (status, Json(body)).into_response(),
    }
}

/// `GET /api/health` - reports ONNX readiness, active Gemini backend/model,
/// detected CLI versions (`yt-dlp`, `ffmpeg`), and library status.
async fn handle_health(State(state): State<Arc<AppState>>) -> Response {
    let body = HealthResponse {
        onnx_ready: state.onnx_ready,
        backend: state.backend_name.clone(),
        model: state.model_name.clone(),
        ytdlp_version: state.tools.ytdlp_version.clone(),
        ffmpeg_version: state.tools.ffmpeg_version.clone(),
        library_enabled: state.library.is_enabled(),
    };
    (
        StatusCode::OK,
        [(CACHE_CONTROL, HeaderValue::from_static("no-store"))],
        Json(body),
    )
        .into_response()
}

/// `POST /api/tracks/url` - validates an HTTP(S) URL and queues a fresh
/// `yt-dlp` download (reusing any saved beat/section map when present).
async fn handle_submit_url(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<UrlSubmitRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(p) => p,
        Err(rej) => return json_rejection_response(rej),
    };
    let url = match validate_http_url(&req.url) {
        Ok(u) => u,
        Err(e) => {
            return err_response(StatusCode::BAD_REQUEST, "UNSUPPORTED_URL", e.to_string());
        }
    };
    submit_response(state.jobs.submit_url(url).await)
}

/// `POST /api/tracks/upload` - streams a multipart audio upload directly to
/// `<data_dir>/tmp` while computing its SHA-256 digest and enforcing the
/// 100 MiB size cap and 2-upload concurrency limit.
async fn handle_upload_track(
    State(state): State<Arc<AppState>>,
    multipart_res: Result<Multipart, MultipartRejection>,
) -> Response {
    let mut multipart = match multipart_res {
        Ok(m) => m,
        Err(rej) => {
            return err_response(rej.status(), "INVALID_MULTIPART", rej.body_text());
        }
    };
    // Limit simultaneous multipart uploads so large files cannot exhaust disk
    // or memory when multiple devices upload at once.
    let upload_sem = state.jobs.upload_semaphore();
    let Ok(_permit) = upload_sem.try_acquire_owned() else {
        return err_response(
            StatusCode::TOO_MANY_REQUESTS,
            "TOO_MANY_UPLOADS",
            "Too many simultaneous uploads in progress. Please retry in a moment.",
        );
    };

    // Stage into a temporary directory inside `<data_dir>/tmp` so the final
    // atomic move into `<data_dir>/cache` stays on the same filesystem.
    let staging = match tempfile::tempdir_in(state.cache.tmp_dir()) {
        Ok(d) => Arc::new(d),
        Err(e) => {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL_ERROR",
                format!("Failed to create upload staging directory: {e}"),
            );
        }
    };

    let mut uploaded_path: Option<PathBuf> = None;
    let mut original_filename = "upload.mp3".to_string();
    let mut track_id = String::new();

    loop {
        let mut field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
                    return err_response(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "UPLOAD_TOO_LARGE",
                        "Uploaded file exceeds the 100 MB limit.",
                    );
                }
                return err_response(
                    e.status(),
                    "INVALID_MULTIPART",
                    format!("Malformed upload form: {e}"),
                );
            }
        };
        if field.name() != Some("file") {
            continue;
        }
        if let Some(name) = field.file_name() {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                original_filename = trimmed.to_string();
            }
        }
        // Sanitize the extension to short ASCII alphanumerics so uploaded
        // filenames can never inject path separators into the staging path.
        let ext = Path::new(&original_filename)
            .extension()
            .and_then(|s| s.to_str())
            .filter(|e| e.len() <= 8 && e.bytes().all(|b| b.is_ascii_alphanumeric()))
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "bin".to_string());
        let dest = staging.path().join(format!("upload.{ext}"));
        let mut file = match tokio::fs::File::create(&dest).await {
            Ok(f) => f,
            Err(e) => {
                return err_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "INTERNAL_ERROR",
                    format!("Failed to stage upload: {e}"),
                );
            }
        };

        // Stream chunks straight to disk while computing SHA-256 incrementally.
        let mut hasher = Sha256::new();
        let mut total_bytes: usize = 0;
        loop {
            match field.chunk().await {
                Ok(Some(chunk)) => {
                    total_bytes = total_bytes.saturating_add(chunk.len());
                    if total_bytes > MAX_UPLOAD_BYTES {
                        return err_response(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            "UPLOAD_TOO_LARGE",
                            "Uploaded file exceeds the 100 MB limit.",
                        );
                    }
                    hasher.update(&chunk);
                    if let Err(e) = file.write_all(&chunk).await {
                        return err_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "INTERNAL_ERROR",
                            format!("Failed writing uploaded bytes: {e}"),
                        );
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
                        return err_response(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            "UPLOAD_TOO_LARGE",
                            "Uploaded file exceeds the 100 MB limit.",
                        );
                    }
                    return err_response(
                        StatusCode::BAD_REQUEST,
                        "UPLOAD_READ_FAILED",
                        format!("Upload stream interrupted: {e}"),
                    );
                }
            }
        }
        // Reject zero-byte uploads before hashing or queuing a background job.
        if total_bytes == 0 {
            return err_response(
                StatusCode::BAD_REQUEST,
                "EMPTY_UPLOAD",
                "Uploaded audio file is empty.",
            );
        }
        if let Err(e) = file.flush().await {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL_ERROR",
                format!("Failed flushing uploaded bytes: {e}"),
            );
        }
        drop(file);
        track_id = hex::encode(hasher.finalize());
        uploaded_path = Some(dest);
        break;
    }

    let Some(path) = uploaded_path else {
        return err_response(
            StatusCode::BAD_REQUEST,
            "MISSING_FILE",
            "Multipart form must include a `file` field.",
        );
    };

    submit_response(
        state
            .jobs
            .submit_local_file(
                track_id,
                path,
                original_filename,
                None,
                false,
                Some(staging),
            )
            .await,
    )
}

/// `POST /api/tracks/library` - resolves an opaque `--music-dir` library track
/// ID, hashes its audio bytes, and returns cached analysis or queues a job.
async fn handle_submit_library(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<LibrarySubmitRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(p) => p,
        Err(rej) => return json_rejection_response(rej),
    };
    let (canonical_path, info) = match state.library.resolve_track(req.id.trim()) {
        Ok(res) => res,
        Err(e) => {
            return err_response(StatusCode::NOT_FOUND, "LIBRARY_NOT_FOUND", e.to_string());
        }
    };

    let hash_path = canonical_path.clone();
    let track_id = match tokio::task::spawn_blocking(move || sha256_file(&hash_path)).await {
        Ok(Ok(id)) => id,
        Ok(Err(e)) => {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "LIBRARY_READ_FAILED",
                format!("Could not read library file: {e}"),
            );
        }
        Err(e) => {
            return err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "INTERNAL_ERROR",
                format!("Hash task failed: {e}"),
            );
        }
    };

    let file_name = canonical_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{} - {}.mp3", info.artist, info.title));

    submit_response(
        state
            .jobs
            .submit_local_file(
                track_id,
                canonical_path,
                file_name,
                Some((info.title, info.artist)),
                true,
                None,
            )
            .await,
    )
}

/// `POST /api/tracks/:track_id/reanalyze` - queues a Gemini-only section
/// re-analysis reusing the cached BeatThis beat/bar grid.
async fn handle_reanalyze_track(
    State(state): State<Arc<AppState>>,
    AxumPath(track_id): AxumPath<String>,
    payload: Result<Json<ReanalyzeTrackRequest>, JsonRejection>,
) -> Response {
    if !is_valid_track_id(&track_id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            "INVALID_TRACK_ID",
            "Track ID must be a 64-character lowercase hex SHA-256.",
        );
    }
    let Json(req) = match payload {
        Ok(p) => p,
        Err(rej) => return json_rejection_response(rej),
    };
    let validated_url = match req.source_url {
        Some(raw) if !raw.trim().is_empty() => match validate_http_url(&raw) {
            Ok(u) => Some(u),
            Err(e) => {
                return err_response(StatusCode::BAD_REQUEST, "UNSUPPORTED_URL", e.to_string());
            }
        },
        _ => None,
    };
    submit_response(state.jobs.submit_reanalyze(track_id, validated_url).await)
}

/// `POST /api/tracks/:track_id/shader` - returns a cached custom WebGL2 shader
/// immediately or generates/repairs one via Gemini and persists `shader.json`.
async fn handle_generate_shader(
    State(state): State<Arc<AppState>>,
    AxumPath(track_id): AxumPath<String>,
    payload: Result<Json<GenerateShaderRequest>, JsonRejection>,
) -> Response {
    if !is_valid_track_id(&track_id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            "INVALID_TRACK_ID",
            "Track ID must be a 64-character lowercase hex SHA-256.",
        );
    }
    let Json(req) = match payload {
        Ok(p) => p,
        Err(rej) => return json_rejection_response(rej),
    };
    match state
        .jobs
        .generate_or_load_shader(
            track_id,
            req.force,
            req.prefetch,
            req.repair_index,
            req.repair_error,
        )
        .await
    {
        Ok(doc) => (
            StatusCode::OK,
            [(CACHE_CONTROL, HeaderValue::from_static("no-store"))],
            Json(doc),
        )
            .into_response(),
        Err((status, body)) => (status, Json(body)).into_response(),
    }
}

/// `GET /api/jobs/:job_id` - returns live JSON progress, metadata, and final
/// `track_id` or error details for a queued/running analysis job.
async fn handle_get_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    match state.jobs.get_job(&job_id).await {
        Some(job) => (
            StatusCode::OK,
            [(CACHE_CONTROL, HeaderValue::from_static("no-store"))],
            Json(job),
        )
            .into_response(),
        None => err_response(
            StatusCode::NOT_FOUND,
            "JOB_NOT_FOUND",
            "Analysis job was not found or has expired.",
        ),
    }
}

/// `DELETE /api/jobs/:job_id` - cancels an active job and reaps its child
/// processes, returning `204 No Content`.
async fn handle_cancel_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let _ = state.jobs.cancel_job(&job_id).await;
    StatusCode::NO_CONTENT.into_response()
}

/// `GET /api/jobs/:job_id/art` - serves the early cover thumbnail extracted
/// during download or tag probing before analysis finishes.
async fn handle_get_job_art(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    let Some((path, ext)) = state.jobs.get_job_art(&job_id).await else {
        return err_response(StatusCode::NOT_FOUND, "ART_NOT_FOUND", "No thumbnail yet.");
    };
    serve_image_bytes(&path, ext, "no-store").await
}

/// `GET /api/tracks/:track_id/analysis` - serves cached `analysis.json` with
/// `ETag` / `If-None-Match` conditional revalidation.
async fn handle_get_analysis(
    State(state): State<Arc<AppState>>,
    AxumPath(track_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    if !is_valid_track_id(&track_id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            "INVALID_TRACK_ID",
            "Track ID must be a 64-character lowercase hex SHA-256.",
        );
    }
    // Check cache existence before honoring If-None-Match so evicted tracks
    // cleanly return 404 TRACK_NOT_FOUND instead of stale 304 responses.
    let Some(etag) = state.cache.analysis_etag(&track_id) else {
        return err_response(
            StatusCode::NOT_FOUND,
            "TRACK_NOT_FOUND",
            "Cached track analysis was not found.",
        );
    };
    if headers
        .get(IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(|v| v == etag)
        .unwrap_or(false)
    {
        return StatusCode::NOT_MODIFIED.into_response();
    }
    match state.cache.load_analysis(&track_id) {
        Ok(doc) => {
            let mut resp = Json(doc).into_response();
            resp.headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            if let Ok(hv) = HeaderValue::from_str(&etag) {
                resp.headers_mut().insert(ETAG, hv);
            }
            resp
        }
        Err(_) => err_response(
            StatusCode::NOT_FOUND,
            "TRACK_NOT_FOUND",
            "Cached track analysis was not found.",
        ),
    }
}

/// `GET /api/tracks/:track_id/audio` - streams playback audio (from live
/// ephemeral session storage for URL tracks or persistent cache for local
/// tracks) with HTTP byte-range support via `tower_http::services::ServeFile`.
async fn handle_get_audio(
    State(state): State<Arc<AppState>>,
    AxumPath(track_id): AxumPath<String>,
    req: Request,
) -> Response {
    if !is_valid_track_id(&track_id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            "INVALID_TRACK_ID",
            "Track ID must be a 64-character lowercase hex SHA-256.",
        );
    }
    let Ok(audio_path) = state.cache.audio_path(&track_id) else {
        return err_response(
            StatusCode::NOT_FOUND,
            "TRACK_NOT_FOUND",
            "Cached audio file was not found.",
        );
    };
    match ServeFile::new(audio_path).oneshot(req).await {
        Ok(mut resp) => {
            if resp.status().is_success() {
                resp.headers_mut().insert(
                    CACHE_CONTROL,
                    HeaderValue::from_static("public, max-age=31536000, immutable"),
                );
            }
            resp.into_response()
        }
        Err(e) => err_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "AUDIO_SERVE_FAILED",
            format!("Could not stream audio file: {e}"),
        ),
    }
}

/// `GET /api/tracks/:track_id/art` - serves cached track cover artwork with
/// long-lived immutable browser caching.
async fn handle_get_art(
    State(state): State<Arc<AppState>>,
    AxumPath(track_id): AxumPath<String>,
) -> Response {
    if !is_valid_track_id(&track_id) {
        return err_response(
            StatusCode::BAD_REQUEST,
            "INVALID_TRACK_ID",
            "Invalid track ID.",
        );
    }
    let Some(path) = state.cache.art_path(&track_id) else {
        return err_response(StatusCode::NOT_FOUND, "ART_NOT_FOUND", "No cover art.");
    };
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("jpg");
    serve_image_bytes(&path, ext, "public, max-age=31536000, immutable").await
}

/// Reads an image file from disk and builds an HTTP response with the proper
/// MIME type and `Cache-Control` header.
async fn serve_image_bytes(path: &Path, ext: &str, cache_ctrl: &'static str) -> Response {
    let Ok(bytes) = tokio::fs::read(path).await else {
        return err_response(StatusCode::NOT_FOUND, "ART_NOT_FOUND", "Cover art missing.");
    };
    let mime = match ext {
        "png" => "image/png",
        "webp" => "image/webp",
        _ => "image/jpeg",
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, mime)
        .header(CACHE_CONTROL, cache_ctrl)
        .body(Body::from(bytes))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// `GET /api/library` - checks `--music-dir` for filesystem changes and returns
/// the current sorted list of indexed local audio files.
async fn handle_list_library(State(state): State<Arc<AppState>>) -> Response {
    let enabled = state.library.is_enabled();
    let tracks = if enabled {
        let lib = Arc::clone(&state.library);
        tokio::task::spawn_blocking(move || {
            lib.refresh_if_changed();
            lib.list()
        })
        .await
        .unwrap_or_default()
    } else {
        Vec::new()
    };
    let body = LibraryListResponse { enabled, tracks };
    (
        StatusCode::OK,
        [(CACHE_CONTROL, HeaderValue::from_static("no-store"))],
        Json(body),
    )
        .into_response()
}

/// `GET /api/favorites` - returns all saved Favorites annotated with live
/// local cache availability.
async fn handle_list_favorites(State(state): State<Arc<AppState>>) -> Response {
    let list = state.cache.list_favorites().await;
    (
        StatusCode::OK,
        [(CACHE_CONTROL, HeaderValue::from_static("no-store"))],
        Json(list),
    )
        .into_response()
}

/// `POST /api/favorites` - creates or updates a Favorite entry keyed by
/// `track_id`.
async fn handle_upsert_favorite(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<FavoriteEntry>, JsonRejection>,
) -> Response {
    let Json(entry) = match payload {
        Ok(p) => p,
        Err(rej) => return json_rejection_response(rej),
    };
    match state.cache.upsert_favorite(entry).await {
        Ok(saved) => (StatusCode::OK, Json(saved)).into_response(),
        Err(e) => err_response(StatusCode::BAD_REQUEST, "INVALID_FAVORITE", e.to_string()),
    }
}

/// `DELETE /api/favorites/:track_id` - removes a saved Favorite by `track_id`.
async fn handle_delete_favorite(
    State(state): State<Arc<AppState>>,
    AxumPath(track_id): AxumPath<String>,
) -> Response {
    match state.cache.delete_favorite(&track_id).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => err_response(StatusCode::BAD_REQUEST, "INVALID_TRACK_ID", e.to_string()),
    }
}

/// Fallback handler returning a structured JSON 404 for unknown `/api/*` paths.
async fn handle_api_not_found() -> Response {
    err_response(StatusCode::NOT_FOUND, "NOT_FOUND", "Unknown API endpoint.")
}

/// `GET /` - serves the embedded (or `--web-dir`) `index.html` entrypoint.
async fn handle_static_index(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    serve_web_asset(&state, "index.html", &headers).await
}

/// `GET /*path` - serves embedded frontend static assets (JS, CSS, manifest,
/// icons, service worker) while blocking path-traversal segments (`..`).
async fn handle_static_path(
    State(state): State<Arc<AppState>>,
    AxumPath(path): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let clean = path.trim_start_matches('/');
    if clean.is_empty() {
        return serve_web_asset(&state, "index.html", &headers).await;
    }
    if clean.contains("..") {
        return StatusCode::BAD_REQUEST.into_response();
    }
    serve_web_asset(&state, clean, &headers).await
}

/// Serves a frontend asset from `--web-dir` (dev override) or from the
/// compiled-in `rust-embed` bundle with `no-cache` and build-hash `ETag`.
async fn serve_web_asset(state: &AppState, rel_path: &str, headers: &HeaderMap) -> Response {
    // Dev override: serve from disk when --web-dir is passed.
    if let Some(ref root) = state.web_dir_override {
        let candidate = root.join(rel_path);
        if let (Ok(canon_root), Ok(canon_file)) = (
            std::fs::canonicalize(root),
            std::fs::canonicalize(&candidate),
        ) {
            if canon_file.starts_with(&canon_root) && canon_file.is_file() {
                if let Ok(bytes) = tokio::fs::read(&canon_file).await {
                    let mime = mime_guess::from_path(&canon_file)
                        .first_or_octet_stream()
                        .to_string();
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header(CONTENT_TYPE, mime)
                        .header(CACHE_CONTROL, "no-cache")
                        .body(Body::from(bytes))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                }
            }
        }
        return StatusCode::NOT_FOUND.into_response();
    }

    // Confirm asset existence before checking If-None-Match so unknown paths
    // always return 404 rather than a false 304 Not Modified.
    let Some(file) = EMBEDDED_WEB.get_file(rel_path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let build_etag = env!("REMIXATRON_WEB_ETAG");
    if headers
        .get(IF_NONE_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(|v| v == build_etag)
        .unwrap_or(false)
    {
        return StatusCode::NOT_MODIFIED.into_response();
    }
    let mime = mime_guess::from_path(rel_path)
        .first_or_octet_stream()
        .to_string();
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, mime)
        .header(CACHE_CONTROL, "no-cache")
        .header(ETAG, build_etag)
        .body(Body::from(file.contents().to_vec()))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
