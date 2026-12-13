//! Safe read-only `--music-dir` library scanner with opaque path-hash IDs and
//! automatic directory watching.
//!
//! Scans the configured music directory without following symlinks (blocking
//! symlink escapes and directory cycles), capping recursion depth and entry
//! counts, re-verifying canonical root containment at file open time, and
//! refreshing automatically whenever files are added, renamed, or removed.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime};

use anyhow::{anyhow, Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use crate::audio::fallback_title_artist_from_filename;

/// Maximum recursive folder depth scanned inside `--music-dir`.
const MAX_SCAN_DEPTH: usize = 10;

/// Maximum audio entries indexed from `--music-dir`.
const MAX_LIBRARY_ENTRIES: usize = 20_000;

/// Background watcher polling interval for `--music-dir` changes.
const WATCH_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Audio file extensions indexed by the library scanner.
const ALLOWED_AUDIO_EXTS: &[&str] = &["mp3", "m4a", "aac", "flac", "wav", "ogg", "opus"];

/// Public track descriptor returned by `GET /api/library`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LibraryTrackInfo {
    /// Opaque SHA-256 ID derived from the track's normalized relative path.
    pub id: String,
    /// Display title parsed from filename.
    pub title: String,
    /// Display artist parsed from filename or parent folder.
    pub artist: String,
}

/// Internal library entry mapping an opaque ID to its verified path.
#[derive(Debug, Clone)]
struct LibraryEntry {
    info: LibraryTrackInfo,
    full_path: PathBuf,
}

/// Immutable snapshot of indexed tracks and scanned directory fingerprints
/// `(path, mtime, direct_entry_count)`.
#[derive(Debug, Default)]
struct LibraryIndex {
    tracks: Vec<LibraryTrackInfo>,
    by_id: HashMap<String, LibraryEntry>,
    dir_fingerprints: Vec<(PathBuf, Option<SystemTime>, usize)>,
}

/// Live-updating read-only index of audio files under `--music-dir`.
#[derive(Debug, Default)]
pub struct MusicLibrary {
    canonical_root: Option<PathBuf>,
    index: RwLock<LibraryIndex>,
}

impl MusicLibrary {
    /// Creates an empty disabled library (used when `--music-dir` is omitted).
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Recursively scans `root` without following symlinks and builds an opaque
    /// ID index in memory (instant startup: no content hashing or decoding).
    pub fn scan(root: &Path) -> Result<Self> {
        let canonical_root = fs::canonicalize(root)
            .with_context(|| format!("Failed to resolve --music-dir {}", root.display()))?;
        if !canonical_root.is_dir() {
            return Err(anyhow!(
                "--music-dir {} is not a directory",
                canonical_root.display()
            ));
        }

        let initial = scan_root_index(&canonical_root);
        Ok(Self {
            canonical_root: Some(canonical_root),
            index: RwLock::new(initial),
        })
    }

    /// True if `--music-dir` was configured.
    pub fn is_enabled(&self) -> bool {
        self.canonical_root.is_some()
    }

    /// Returns a cloned list of all indexed library tracks sorted by artist
    /// then title.
    pub fn list(&self) -> Vec<LibraryTrackInfo> {
        self.index
            .read()
            .map(|guard| guard.tracks.clone())
            .unwrap_or_default()
    }

    /// Re-scans `--music-dir` unconditionally and atomically swaps the in-memory
    /// snapshot, returning `true` if the visible track list changed.
    pub fn refresh(&self) -> bool {
        let Some(root) = self.canonical_root.as_ref() else {
            return false;
        };
        let next = scan_root_index(root);
        let Ok(mut guard) = self.index.write() else {
            return false;
        };
        let changed = guard.tracks != next.tracks;
        *guard = next;
        changed
    }

    /// Fast change check that inspects tracked directory modification times and
    /// entry counts, triggering a full rescan only when any watched directory
    /// changed or disappeared. Checking entry count alongside `mtime` guarantees
    /// immediate detection on Windows NTFS even inside the same 15.6 ms tick.
    pub fn refresh_if_changed(&self) -> bool {
        if self.canonical_root.is_none() {
            return false;
        }
        let needs_rescan = {
            let Ok(guard) = self.index.read() else {
                return false;
            };
            if guard.dir_fingerprints.is_empty() {
                true
            } else {
                guard
                    .dir_fingerprints
                    .iter()
                    .any(|(dir, prev_mtime, prev_count)| {
                        let cur_mtime = fs::symlink_metadata(dir)
                            .ok()
                            .and_then(|m| m.modified().ok());
                        if cur_mtime != *prev_mtime {
                            return true;
                        }
                        let cur_count = fs::read_dir(dir)
                            .ok()
                            .map(|rd| rd.count())
                            .unwrap_or(usize::MAX);
                        cur_count != *prev_count
                    })
            }
        };
        if !needs_rescan {
            return false;
        }
        self.refresh()
    }

    /// Spawns a lightweight background watcher task that detects additions,
    /// renames, and deletions under `--music-dir` every 2 seconds until
    /// `cancel` is triggered.
    pub fn spawn_watcher(self: &Arc<Self>, cancel: CancellationToken) {
        if !self.is_enabled() {
            return;
        }
        let lib = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(WATCH_POLL_INTERVAL);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            // Skip the immediate startup tick because `scan()` just ran.
            ticker.tick().await;

            loop {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        let lib_clone = Arc::clone(&lib);
                        let res = tokio::task::spawn_blocking(move || {
                            let changed = lib_clone.refresh_if_changed();
                            (changed, lib_clone.list().len())
                        })
                        .await;
                        if let Ok((true, count)) = res {
                            tracing::info!(
                                "Music library updated: {} tracks indexed",
                                count
                            );
                        }
                    }
                }
            }
        });
    }

    /// Resolves an opaque `library_id` to its canonical file path, re-checking
    /// that the path still exists and remains strictly inside `canonical_root`
    /// to prevent TOCTOU symlink swaps.
    pub fn resolve_track(&self, library_id: &str) -> Result<(PathBuf, LibraryTrackInfo)> {
        let root = self
            .canonical_root
            .as_ref()
            .ok_or_else(|| anyhow!("Local music library is not enabled"))?;

        let mut entry_opt = self
            .index
            .read()
            .ok()
            .and_then(|g| g.by_id.get(library_id).cloned());

        // If a newly dropped track was requested before the next poll tick,
        // perform one immediate refresh before returning NOT_FOUND.
        if entry_opt.is_none() {
            self.refresh();
            entry_opt = self
                .index
                .read()
                .ok()
                .and_then(|g| g.by_id.get(library_id).cloned());
        }

        let entry = entry_opt.ok_or_else(|| anyhow!("Library track not found"))?;
        let canonical = fs::canonicalize(&entry.full_path)
            .context("Library audio file is no longer accessible")?;
        if !canonical.starts_with(root) || !canonical.is_file() {
            return Err(anyhow!("Library path escaped --music-dir boundary"));
        }
        Ok((canonical, entry.info))
    }
}

/// Builds a fresh `LibraryIndex` by walking `canonical_root` without symlinks.
fn scan_root_index(canonical_root: &Path) -> LibraryIndex {
    let mut entries = Vec::new();
    let mut dir_fingerprints = Vec::new();
    walk_dir_no_symlinks(
        canonical_root,
        canonical_root,
        0,
        &mut entries,
        &mut dir_fingerprints,
    );

    entries.sort_by(|a, b| {
        let artist_cmp = a
            .info
            .artist
            .to_lowercase()
            .cmp(&b.info.artist.to_lowercase());
        if artist_cmp == std::cmp::Ordering::Equal {
            a.info
                .title
                .to_lowercase()
                .cmp(&b.info.title.to_lowercase())
        } else {
            artist_cmp
        }
    });

    let mut tracks = Vec::with_capacity(entries.len());
    let mut by_id = HashMap::with_capacity(entries.len());
    for entry in entries {
        tracks.push(entry.info.clone());
        by_id.insert(entry.info.id.clone(), entry);
    }

    LibraryIndex {
        tracks,
        by_id,
        dir_fingerprints,
    }
}

/// Walks `dir` recursively without following symlinks, collecting audio files
/// and recording each visited directory's modification timestamp and child count.
fn walk_dir_no_symlinks(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<LibraryEntry>,
    dir_fingerprints: &mut Vec<(PathBuf, Option<SystemTime>, usize)>,
) {
    if depth > MAX_SCAN_DEPTH || out.len() >= MAX_LIBRARY_ENTRIES {
        return;
    }
    let dir_mtime = fs::symlink_metadata(dir)
        .ok()
        .and_then(|m| m.modified().ok());

    let Ok(read_dir) = fs::read_dir(dir) else {
        dir_fingerprints.push((dir.to_path_buf(), dir_mtime, 0));
        return;
    };
    let dir_entries: Vec<_> = read_dir.flatten().collect();
    dir_fingerprints.push((dir.to_path_buf(), dir_mtime, dir_entries.len()));

    for entry in dir_entries {
        if out.len() >= MAX_LIBRARY_ENTRIES {
            break;
        }
        // Use symlink_metadata so we never follow symlinks into arbitrary paths
        // or directory loops.
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            walk_dir_no_symlinks(root, &path, depth + 1, out, dir_fingerprints);
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !ALLOWED_AUDIO_EXTS.contains(&ext.as_str()) {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let id = hex::encode(Sha256::digest(rel_str.as_bytes()));
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Unknown Track");
        let (title, mut artist) = fallback_title_artist_from_filename(file_name);
        if artist == "Unknown Artist" {
            if let Some(parent_name) = path
                .parent()
                .filter(|p| *p != root)
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
            {
                let trimmed = parent_name.trim();
                if !trimmed.is_empty() {
                    artist = trimmed.to_string();
                }
            }
        }
        out.push(LibraryEntry {
            info: LibraryTrackInfo { id, title, artist },
            full_path: path,
        });
    }
}
