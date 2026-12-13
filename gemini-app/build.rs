//! Build script ensuring Cargo recompiles whenever embedded `web/` assets
//! change and exposing a compact build ETag string for static asset caching.

use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

/// Recursively hashes file paths and contents under `dir` for a stable build
/// ETag, emitting `cargo:rerun-if-changed` for every file encountered.
fn hash_dir(dir: &Path, hasher: &mut DefaultHasher) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        println!("cargo:rerun-if-changed={}", path.display());
        if path.is_dir() {
            hash_dir(&path, hasher);
        } else if let Ok(bytes) = fs::read(&path) {
            path.to_string_lossy().hash(hasher);
            bytes.hash(hasher);
        }
    }
}

fn main() {
    let web_dir = Path::new("web");
    println!("cargo:rerun-if-changed=web");
    let mut hasher = DefaultHasher::new();
    if web_dir.exists() {
        hash_dir(web_dir, &mut hasher);
    }
    let etag = format!("\"v4-{:016x}\"", hasher.finish());
    println!("cargo:rustc-env=REMIXATRON_WEB_ETAG={etag}");
}
