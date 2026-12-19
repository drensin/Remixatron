//! Hermetic Axum integration tests covering HTTP API contracts, CSRF Origin
//! guards, streaming uploads, disk cache dedup, Favorites CRUD, `--music-dir`
//! symlink containment, URL validation, and Gemini output parsing.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::header::{CONTENT_TYPE, ETAG, HOST, IF_NONE_MATCH, ORIGIN};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use remixatron_server::api::{build_router, AppState};
use remixatron_server::beat_tracker::{BeatTrackOutput, BeatTrackerBackend};
use remixatron_server::cache::{
    AnalysisDocument, CacheStore, FavoriteEntry, ANALYSIS_SCHEMA_VERSION,
};
use remixatron_server::downloader::{
    classify_ytdlp_error, clean_title, validate_http_url, ToolVersions, YtdlpCookies,
};
use remixatron_server::gemini::agy::parse_agy_stdout;
use remixatron_server::gemini::rest::redact_api_key;
use remixatron_server::gemini::{GeminiBackend, RawGeminiSection};
use remixatron_server::jobs::{JobConfig, JobManager};
use remixatron_server::library::MusicLibrary;

/// Builds a valid 16-bit PCM mono WAV byte vector (`duration_sec` seconds of
/// 440 Hz sine wave at `sample_rate` Hz) for hermetic Symphonia decode tests.
fn make_synthetic_wav_bytes_sr(duration_sec: u32, sample_rate: u32) -> Vec<u8> {
    let num_samples = sample_rate * duration_sec;
    let data_bytes = num_samples * 2;
    let riff_size = 36 + data_bytes;

    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // Byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // Block align
    out.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..num_samples {
        let t = i as f32 / sample_rate as f32;
        let sample = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.4;
        let pcm = (sample * i16::MAX as f32) as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    out
}

fn make_synthetic_wav_bytes(duration_sec: u32) -> Vec<u8> {
    make_synthetic_wav_bytes_sr(duration_sec, 22_050)
}

/// Constructs a fully wired hermetic Axum test router using mock BeatThis and
/// mock Gemini backends.
fn build_test_app(music_dir: Option<&Path>) -> (axum::Router, tempfile::TempDir) {
    let tmp = tempfile::tempdir().expect("create temp data dir");
    let cache = Arc::new(CacheStore::new(tmp.path().to_path_buf(), 1).expect("cache"));

    // Deterministic 120 BPM mock BeatThis (0.5s beats, 2.0s downbeats).
    let beat_tracker = BeatTrackerBackend::Mock(Arc::new(|_sig, dur| {
        let mut beats = Vec::new();
        let mut downbeats = Vec::new();
        let mut t = 0.0;
        let mut idx = 0usize;
        while t < dur - 0.1 {
            let rounded = (t * 10_000.0).round() / 10_000.0;
            beats.push(rounded);
            if idx.is_multiple_of(4) {
                downbeats.push(rounded);
            }
            t += 0.5;
            idx += 1;
        }
        Ok(BeatTrackOutput { beats, downbeats })
    }));

    // Deterministic mock Gemini producing two matching verse sections.
    let gemini = GeminiBackend::Mock(Arc::new(|bars, _dur| {
        let mid = (bars.len() / 2).max(1) as i64;
        let end = bars.len().max(2) as i64;
        Ok(vec![
            RawGeminiSection {
                id: "sec_01_verse_1".to_string(),
                label: "Verse 1".to_string(),
                section_type: "verse_bed".to_string(),
                harmonic_group: "verse_bed".to_string(),
                is_cyclic_vamp: false,
                start_bar: 0,
                end_bar: mid,
                start_cue: "Opening groove".to_string(),
                jump_to: vec!["sec_02_verse_2".to_string()],
                no_jump_out: false,
                no_jump_in: false,
            },
            RawGeminiSection {
                id: "sec_02_verse_2".to_string(),
                label: "Verse 2".to_string(),
                section_type: "verse_bed".to_string(),
                harmonic_group: "verse_bed".to_string(),
                is_cyclic_vamp: false,
                start_bar: mid,
                end_bar: end,
                start_cue: "Second groove".to_string(),
                jump_to: vec!["sec_01_verse_1".to_string()],
                no_jump_out: false,
                no_jump_in: false,
            },
        ])
    }));

    let library = match music_dir {
        Some(dir) => Arc::new(MusicLibrary::scan(dir).expect("scan music_dir")),
        None => Arc::new(MusicLibrary::disabled()),
    };

    let jobs = Arc::new(JobManager::new(
        Arc::clone(&cache),
        beat_tracker,
        gemini,
        JobConfig {
            max_duration_sec: 1200,
            ytdlp_cookies: None,
        },
        CancellationToken::new(),
    ));

    let state = Arc::new(AppState {
        cache,
        jobs,
        library,
        tools: ToolVersions {
            ytdlp_version: Some("2026.01.01".to_string()),
            ffmpeg_version: Some("ffmpeg 7.1".to_string()),
            agy_path: None,
        },
        onnx_ready: true,
        backend_name: "mock".to_string(),
        model_name: Some("mock-model".to_string()),
        web_dir_override: None,
    });

    (build_router(state), tmp)
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = to_bytes(resp.into_body(), 16 * 1024 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).expect("valid JSON response")
}

/// Builds a simple `multipart/form-data` payload with a single `file` part.
fn build_multipart_upload(boundary: &str, filename: &str, data: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(data);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

#[tokio::test]
async fn health_static_and_api_404_contracts() {
    let (app, _tmp) = build_test_app(None);

    // 1. /api/health returns readiness and tool versions.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json(resp).await;
    assert_eq!(body["onnx_ready"], true);
    assert_eq!(body["backend"], "mock");
    assert_eq!(body["library_enabled"], false);

    // 2. Embedded GET / serves index.html with an ETag and honors If-None-Match.
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let etag = resp
        .headers()
        .get(ETAG)
        .expect("embedded index must include ETag")
        .to_str()
        .unwrap()
        .to_string();
    let html = String::from_utf8(
        to_bytes(resp.into_body(), 16 * 1024 * 1024)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(html.contains("Remixatron"));
    assert!(html.contains("sync-overlay"));

    let resp_304 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/")
                .header(IF_NONE_MATCH, etag)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);

    // 3. Unknown /api/* route returns structured JSON 404 (not HTML).
    let resp_404 = app
        .oneshot(
            Request::builder()
                .uri("/api/does-not-exist")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_404.status(), StatusCode::NOT_FOUND);
    let err = read_json(resp_404).await;
    assert_eq!(err["code"], "NOT_FOUND");
}

#[tokio::test]
async fn upload_pipeline_cache_hit_and_favorites_crud() {
    let (app, _tmp) = build_test_app(None);
    let wav = make_synthetic_wav_bytes(12);
    let boundary = "remixatron-test-boundary";
    let payload = build_multipart_upload(boundary, "Test Artist - Test Groove.wav", &wav);

    // 1. First upload queues an analysis job.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/upload")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(
                    CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let queued = read_json(resp).await;
    assert_eq!(queued["status"], "queued");
    let job_id = queued["job_id"].as_str().unwrap().to_string();

    // 2. Poll GET /api/jobs/:job_id until ready.
    let mut track_id = None;
    for _ in 0..80 {
        let poll = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(poll.status(), StatusCode::OK);
        let state = read_json(poll).await;
        if state["status"] == "ready" {
            track_id = state["track_id"].as_str().map(str::to_string);
            break;
        }
        assert_ne!(state["status"], "error", "job failed: {state}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let track_id = track_id.expect("job must reach ready state");
    assert_eq!(track_id.len(), 64);

    // 3. Re-uploading identical bytes hits the disk cache immediately (200).
    let resp_cached = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/upload")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(
                    CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_cached.status(), StatusCode::OK);
    let ready_body = read_json(resp_cached).await;
    assert_eq!(ready_body["status"], "ready");
    assert_eq!(ready_body["track_id"], track_id);

    // 4. Fetch cached analysis.json and audio bytes.
    let analysis_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/tracks/{track_id}/analysis"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(analysis_resp.status(), StatusCode::OK);
    let analysis = read_json(analysis_resp).await;
    assert_eq!(analysis["schema_version"], ANALYSIS_SCHEMA_VERSION);
    assert_eq!(analysis["title"], "Test Groove");
    assert_eq!(analysis["artist"], "Test Artist");
    assert_eq!(analysis["sections"].as_array().unwrap().len(), 2);

    let audio_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/tracks/{track_id}/audio"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(audio_resp.status(), StatusCode::OK);
    let audio_bytes = to_bytes(audio_resp.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(audio_bytes.len(), wav.len());

    // 5. Favorites CRUD: upsert, list (cached: true), delete, confirm empty.
    let fav_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/favorites")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "track_id": track_id,
                        "title": "Test Groove",
                        "artist": "Test Artist"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(fav_resp.status(), StatusCode::OK);

    let list_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/favorites")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let favs = read_json(list_resp).await;
    assert_eq!(favs.as_array().unwrap().len(), 1);
    assert_eq!(favs[0]["cached"], true);

    let del_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/api/favorites/{track_id}"))
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_resp.status(), StatusCode::NO_CONTENT);

    let list_after = app
        .oneshot(
            Request::builder()
                .uri("/api/favorites")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(read_json(list_after).await.as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn csrf_origin_guard_and_input_validation() {
    let (app, _tmp) = build_test_app(None);

    // Cross-origin POST is blocked with 403 FORBIDDEN_ORIGIN.
    let cross = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/url")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "https://evil.example")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"url":"https://example.com/song.mp3"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cross.status(), StatusCode::FORBIDDEN);
    assert_eq!(read_json(cross).await["code"], "FORBIDDEN_ORIGIN");

    // Wrong Content-Type on JSON POST is rejected with 415.
    let bad_ct = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/url")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "text/plain")
                .body(Body::from(r#"{"url":"https://example.com/song.mp3"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Invalid track_id is rejected cleanly with 400 INVALID_TRACK_ID.
    let bad_id = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/tracks/not-a-valid-sha256/analysis")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_id.status(), StatusCode::BAD_REQUEST);
    assert_eq!(read_json(bad_id).await["code"], "INVALID_TRACK_ID");

    // Non-HTTP URL scheme is rejected with 400 UNSUPPORTED_URL.
    let bad_url = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/url")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"url":"file:///etc/passwd"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_url.status(), StatusCode::BAD_REQUEST);
    assert_eq!(read_json(bad_url).await["code"], "UNSUPPORTED_URL");
}

#[tokio::test]
async fn music_dir_skips_symlinks_and_serves_valid_tracks() {
    let music_tmp = tempfile::tempdir().unwrap();
    let outside_tmp = tempfile::tempdir().unwrap();

    let real_wav = music_tmp.path().join("Artist A - Safe Song.wav");
    fs::write(&real_wav, make_synthetic_wav_bytes(5)).unwrap();

    let outside_wav = outside_tmp.path().join("Secret - Outside.wav");
    fs::write(&outside_wav, make_synthetic_wav_bytes(5)).unwrap();

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside_wav, music_tmp.path().join("escaped.wav")).unwrap();
    }

    let (app, _tmp) = build_test_app(Some(music_tmp.path()));

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/library")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = read_json(resp).await;
    assert_eq!(body["enabled"], true);
    let tracks = body["tracks"].as_array().unwrap();
    assert_eq!(
        tracks.len(),
        1,
        "symlinked file outside root must be skipped"
    );
    assert_eq!(tracks[0]["title"], "Safe Song");
    assert_eq!(tracks[0]["artist"], "Artist A");

    let lib_id = tracks[0]["id"].as_str().unwrap().to_string();
    let submit = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/library")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "id": lib_id }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(submit.status(), StatusCode::ACCEPTED);

    // Adding a new file after server startup is immediately discovered on the
    // next GET /api/library without requiring a server restart.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let added_wav = music_tmp.path().join("Booker T - Green Onions.wav");
    fs::write(&added_wav, make_synthetic_wav_bytes(5)).unwrap();

    let resp2 = app
        .oneshot(
            Request::builder()
                .uri("/api/library")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let body2 = read_json(resp2).await;
    let tracks2 = body2["tracks"].as_array().unwrap();
    assert_eq!(tracks2.len(), 2);
    assert!(tracks2.iter().any(|t| t["title"] == "Green Onions"));
}

#[test]
fn url_validation_unicode_title_redaction_and_agy_parser() {
    // Arbitrary http/https URLs (including Google Drive) are accepted;
    // non-http schemes and flag-like inputs are rejected.
    assert!(validate_http_url("https://drive.google.com/file/d/abc123/view").is_ok());
    assert!(validate_http_url("https://youtu.be/dQw4w9WgXcQ").is_ok());
    assert!(validate_http_url("file:///etc/passwd").is_err());
    assert!(validate_http_url("--exec=evil").is_err());

    // UTF-8 safe title cleanup strips redundant artist prefixes without
    // panicking on multibyte Unicode case expansions or emojis.
    assert_eq!(
        clean_title("Peter Gabriel - Sledgehammer", "Peter Gabriel"),
        "Sledgehammer"
    );
    assert_eq!(
        clean_title("İstanbul - 東京ドリフト 🎵", "İstanbul"),
        "東京ドリフト 🎵"
    );
    // Multi-char Unicode case expansion must never panic on byte-slicing.
    let _ = clean_title("İstanbul - Song", "i\u{0307}stanbul");

    // API key redaction never leaks secrets.
    let redacted = redact_api_key(
        "Request failed with AIzaSecretKey12345!",
        "AIzaSecretKey12345",
    );
    assert!(!redacted.contains("AIzaSecretKey12345"));
    assert!(redacted.contains("[REDACTED]"));

    // agy stdout parser handles structured_output and rejects error statuses.
    let valid_agy = json!({
        "status": "SUCCESS",
        "response": "",
        "structured_output": {
            "sections": [{
                "id": "sec_01_intro",
                "label": "Intro",
                "sectionType": "intro_bed",
                "harmonicGroup": "intro_bed",
                "isCyclicVamp": false,
                "startBar": 0,
                "endBar": 8,
                "startCue": "Opening riff",
                "jumpTo": [],
                "noJumpOut": false,
                "noJumpIn": false
            }]
        }
    })
    .to_string();
    let parsed = parse_agy_stdout(&valid_agy).expect("valid agy output");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].id, "sec_01_intro");

    let err_agy = json!({
        "status": "ERROR",
        "response": "You are not logged in. Run agy login."
    })
    .to_string();
    let err_msg = parse_agy_stdout(&err_agy).unwrap_err().to_string();
    assert!(err_msg.contains("AGY_AUTH_REQUIRED"));

    // Leading non-JSON stdout warning line still parses cleanly.
    let noisy_agy = format!("Warning: cache warmed\n{valid_agy}");
    assert_eq!(parse_agy_stdout(&noisy_agy).unwrap().len(), 1);
}

#[tokio::test]
async fn resampling_json_error_envelope_and_evicted_404_contracts() {
    let (app, _tmp) = build_test_app(None);

    // 1. 44.1 kHz WAV exercises chunked Rubato resampling -> 22.05 kHz.
    let wav_44k = make_synthetic_wav_bytes_sr(12, 44_100);
    let boundary = "remixatron-44k-boundary";
    let payload = build_multipart_upload(boundary, "Resample Artist - 44k Track.wav", &wav_44k);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/upload")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(
                    CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let job_id = read_json(resp).await["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let mut ready_id = None;
    for _ in 0..80 {
        let poll = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let st = read_json(poll).await;
        if st["status"] == "ready" {
            ready_id = st["track_id"].as_str().map(str::to_string);
            break;
        }
        assert_ne!(st["status"], "error", "44.1k upload failed: {st}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(ready_id.is_some());

    // 2. Malformed JSON returns structured JSON error envelope (not plain text).
    let bad_json = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/url")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from("{broken json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
    assert_eq!(read_json(bad_json).await["code"], "INVALID_JSON");

    // 3. Missing track with matching If-None-Match returns 404 (never stale 304).
    let fake_id = "a".repeat(64);
    let missing = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/tracks/{fake_id}/analysis"))
                .header(IF_NONE_MATCH, format!("\"{}-v1\"", &fake_id[..16]))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);

    // 4. Non-HTTP favorite source_url scheme is rejected cleanly.
    let bad_fav = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/favorites")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "track_id": fake_id,
                        "title": "Bad",
                        "artist": "Actor",
                        "source_url": "javascript:alert(1)"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_fav.status(), StatusCode::BAD_REQUEST);

    // 5. DELETE /api/jobs/:id returns 204 No Content.
    let cancel_resp = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/api/jobs/{job_id}"))
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cancel_resp.status(), StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn url_sourced_tracks_never_persist_audio_and_reuse_analysis() {
    let tmp = tempfile::tempdir().unwrap();
    let cache = CacheStore::new(tmp.path().to_path_buf(), 1).unwrap();
    let track_id = "a".repeat(64);
    let url = "https://www.youtube.com/watch?v=0oox9bJaGJ8";

    let src_audio = tmp.path().join("tmp").join("downloaded.m4a");
    fs::write(&src_audio, b"fake m4a bytes").unwrap();

    let doc = AnalysisDocument {
        schema_version: ANALYSIS_SCHEMA_VERSION,
        track_id: track_id.clone(),
        title: "Green Onions".to_string(),
        artist: "Booker T. & The MG's".to_string(),
        duration_sec: 173.0,
        has_art: false,
        audio_ext: "m4a".to_string(),
        ephemeral_audio: true,
        backend: "mock".to_string(),
        model_used: "mock-gemini".to_string(),
        beats: vec![0.0, 0.5, 1.0, 1.5],
        downbeats: vec![0.0],
        bars: Vec::new(),
        sections: Vec::new(),
    };

    cache
        .commit_track(&doc, &src_audio, false, None, Some(url))
        .await
        .unwrap();

    // 1. Permanent cache directory has analysis.json but ZERO audio.* file.
    let permanent_dir = cache.track_dir(&track_id);
    assert!(permanent_dir.join("analysis.json").is_file());
    assert!(!permanent_dir.join("audio.m4a").exists());
    assert!(cache.has_analysis(&track_id));
    assert!(!cache.has_complete_track(&track_id));
    assert_eq!(
        cache.lookup_url(url).await.as_deref(),
        Some(track_id.as_str())
    );

    // 2. Active ephemeral session audio resolves inside tmp/ephemeral/.
    let live_audio = cache.audio_path(&track_id).unwrap();
    assert!(live_audio.starts_with(cache.tmp_dir()));
    assert!(live_audio.is_file());

    // 3. URL favorites always report cached=false so playback fetches fresh
    // audio while reusing the stored beat/section map.
    cache
        .upsert_favorite(FavoriteEntry {
            track_id: track_id.clone(),
            title: "Green Onions".to_string(),
            artist: "Booker T. & The MG's".to_string(),
            source_url: Some(url.to_string()),
        })
        .await
        .unwrap();
    let favs = cache.list_favorites().await;
    assert_eq!(favs.len(), 1);
    assert!(!favs[0].cached);

    // 4. Purging ephemeral audio removes the temp file while keeping the
    // stored beat/section map intact.
    cache.purge_all_ephemeral();
    assert!(!live_audio.exists());
    assert!(cache.audio_path(&track_id).is_err());
    assert!(cache.load_analysis(&track_id).is_ok());

    // 5. Startup sweep removes any legacy persisted audio.* for URL tracks.
    fs::write(permanent_dir.join("audio.m4a"), b"legacy cached audio").unwrap();
    cache.sweep_incomplete_on_startup();
    assert!(!permanent_dir.join("audio.m4a").exists());
    assert!(permanent_dir.join("analysis.json").is_file());
}

#[tokio::test]
async fn reanalyze_endpoint_upgrades_old_schema_and_handles_missing_audio() {
    let (app, tmp) = build_test_app(None);

    // 1. Upload and analyze a synthetic WAV so audio + analysis.json exist.
    let wav = make_synthetic_wav_bytes(16);
    let boundary = "----reanalyze-test-boundary";
    let payload = build_multipart_upload(boundary, "Reanalyze Artist - Groovy Track.wav", &wav);
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/tracks/upload")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(
                    CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(payload))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let job_id = read_json(resp).await["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut track_id = None;
    for _ in 0..80 {
        let poll = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let st = read_json(poll).await;
        if st["status"] == "ready" {
            track_id = st["track_id"].as_str().map(str::to_string);
            break;
        }
        assert_ne!(st["status"], "error", "upload failed: {st}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let track_id = track_id.expect("initial upload should finish");

    // 2. Favorite the track, then downgrade its on-disk analysis.json to an
    // older schema version and stale model_used to simulate a v2 cache.
    let fav_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/favorites")
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "track_id": track_id,
                        "title": "Groovy Track",
                        "artist": "Reanalyze Artist"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(fav_resp.status(), StatusCode::OK);

    let analysis_path = tmp
        .path()
        .join("cache")
        .join(&track_id)
        .join("analysis.json");
    let mut old_doc: AnalysisDocument =
        serde_json::from_slice(&fs::read(&analysis_path).unwrap()).unwrap();
    old_doc.schema_version = ANALYSIS_SCHEMA_VERSION - 1;
    old_doc.model_used = "gemini-4-neon-low".to_string();
    old_doc.sections.clear();
    fs::write(&analysis_path, serde_json::to_vec_pretty(&old_doc).unwrap()).unwrap();

    // GET /api/favorites should flag needs_reanalysis=true so clicking the
    // local favorite upgrades it automatically instead of failing.
    let favs_before = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/favorites")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let favs_json = read_json(favs_before).await;
    assert_eq!(favs_json[0]["cached"], false);
    assert_eq!(favs_json[0]["needs_reanalysis"], true);

    // 3. POST /api/tracks/:track_id/reanalyze re-runs Gemini against the saved
    // bars, upgrades schema_version, and restores populated sections.
    let reanalyze_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/tracks/{track_id}/reanalyze"))
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reanalyze_resp.status(), StatusCode::ACCEPTED);
    let re_job_id = read_json(reanalyze_resp).await["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut re_ready = false;
    for _ in 0..80 {
        let poll = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/jobs/{re_job_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let st = read_json(poll).await;
        if st["status"] == "ready" {
            re_ready = true;
            break;
        }
        assert_ne!(st["status"], "error", "reanalyze failed: {st}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(re_ready, "reanalyze job should finish");

    let refreshed_doc: AnalysisDocument =
        serde_json::from_slice(&fs::read(&analysis_path).unwrap()).unwrap();
    assert_eq!(refreshed_doc.schema_version, ANALYSIS_SCHEMA_VERSION);
    assert_eq!(refreshed_doc.model_used, "mock-gemini");
    assert_eq!(refreshed_doc.sections.len(), 2);

    // Favorite now reports cached=true and needs_reanalysis=false.
    let favs_after = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/favorites")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let favs_after_json = read_json(favs_after).await;
    assert_eq!(favs_after_json[0]["cached"], true);
    assert_eq!(favs_after_json[0]["needs_reanalysis"], false);

    // 4. Unknown track ID returns 404 TRACK_NOT_FOUND.
    let unknown_id = "f".repeat(64);
    let not_found = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/tracks/{unknown_id}/reanalyze"))
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(not_found.status(), StatusCode::NOT_FOUND);
    assert_eq!(read_json(not_found).await["code"], "TRACK_NOT_FOUND");

    // 5. Ephemeral URL track with expired audio and no source_url returns 409.
    let mut eph_doc = refreshed_doc;
    let eph_id = "e".repeat(64);
    eph_doc.track_id = eph_id.clone();
    eph_doc.ephemeral_audio = true;
    let eph_dir = tmp.path().join("cache").join(&eph_id);
    fs::create_dir_all(&eph_dir).unwrap();
    fs::write(
        eph_dir.join("analysis.json"),
        serde_json::to_vec_pretty(&eph_doc).unwrap(),
    )
    .unwrap();
    let conflict = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/tracks/{eph_id}/reanalyze"))
                .header(HOST, "127.0.0.1:3030")
                .header(ORIGIN, "http://127.0.0.1:3030")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(conflict.status(), StatusCode::CONFLICT);
    assert_eq!(read_json(conflict).await["code"], "AUDIO_UNAVAILABLE");
}

#[test]
fn ytdlp_cookies_and_signin_error_classification() {
    let browser = YtdlpCookies::Browser("chrome".to_string());
    assert_eq!(browser.display_summary(), "browser (chrome)");

    let file = YtdlpCookies::File(std::path::PathBuf::from("/tmp/cookies.txt"));
    assert_eq!(file.display_summary(), "file (/tmp/cookies.txt)");

    let auth_err = classify_ytdlp_error(
        "ERROR: [youtube] OPf0YbXqDm0: Sign in to confirm you're not a bot. \
         Use --cookies-from-browser or --cookies for the authentication.",
    )
    .to_string();
    assert!(auth_err.starts_with("YTDLP_AUTH_REQUIRED:"));
    assert!(auth_err.contains("--ytdlp-cookies-file"));

    let forbidden_err = classify_ytdlp_error("ERROR: HTTP Error 403: Forbidden").to_string();
    assert!(forbidden_err.starts_with("OUTDATED_YTDLP:"));

    let generic_err = classify_ytdlp_error("ERROR: Video unavailable").to_string();
    assert!(generic_err.starts_with("DOWNLOAD_FAILED:"));
}
