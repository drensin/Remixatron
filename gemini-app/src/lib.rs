//! Remixatron V4 (`gemini-app`) headless server library root.
//!
//! Exposes all server modules cleanly so external integration tests under
//! `tests/` can exercise the real Axum router, disk cache, and bar-table
//! parity with deterministic mock backends.

pub mod api;
pub mod audio;
pub mod beat_tracker;
pub mod cache;
pub mod downloader;
pub mod gemini;
pub mod jobs;
pub mod library;
