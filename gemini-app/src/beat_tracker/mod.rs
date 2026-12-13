//! BeatThis ONNX runtime initialization, model discovery, and warm session
//! wrapper with an injectable mock variant for hermetic integration tests.

pub mod bars;
pub mod inference;
pub mod mel;
pub mod post_processor;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};

use self::inference::BeatProcessor;
use self::mel::MelProcessor;
use self::post_processor::postprocess_beats;

/// Filename of the Mel Spectrogram ONNX model.
pub const MEL_MODEL_FILENAME: &str = "MelSpectrogram_Ultimate.onnx";

/// Filename of the BeatThis ONNX model.
pub const BEAT_MODEL_FILENAME: &str = "BeatThis_small0.onnx";

/// Pair of warm ONNX sessions kept loaded across tracks.
pub struct OnnxModels {
    mel: MelProcessor,
    beat: BeatProcessor,
}

/// Output returned by `BeatTrackerBackend::track_beats`.
#[derive(Debug, Clone)]
pub struct BeatTrackOutput {
    /// Sorted detected beat timestamps in seconds (4-decimal rounded).
    pub beats: Vec<f64>,
    /// Sorted detected downbeat timestamps snapped to `beats`.
    pub downbeats: Vec<f64>,
}

/// Type alias for a test mock closure returning `(beats, downbeats)`.
pub type MockBeatFn = Arc<dyn Fn(&[f32], f64) -> Result<BeatTrackOutput> + Send + Sync>;

/// Beat tracking backend enum avoiding async-trait overhead while keeping
/// `cargo test` 100% hermetic without ONNX weights or `libonnxruntime`.
#[derive(Clone)]
pub enum BeatTrackerBackend {
    /// Production native ONNX Runtime backend.
    Onnx(Arc<Mutex<OnnxModels>>),
    /// Deterministic mock backend for external integration tests.
    #[doc(hidden)]
    Mock(MockBeatFn),
}

impl BeatTrackerBackend {
    /// Loads both Mel and BeatThis ONNX models eagerly into warm sessions.
    ///
    /// # Arguments
    /// * `models_dir` - Directory containing both `.onnx` weight files.
    /// * `intra_threads` - Max intra-op threads per ONNX session (e.g. `2`).
    pub fn load_onnx(models_dir: &Path, intra_threads: usize) -> Result<Self> {
        let mel_path = models_dir.join(MEL_MODEL_FILENAME);
        let beat_path = models_dir.join(BEAT_MODEL_FILENAME);
        if !mel_path.is_file() {
            return Err(anyhow!(
                "Missing {} in {}",
                MEL_MODEL_FILENAME,
                models_dir.display()
            ));
        }
        if !beat_path.is_file() {
            return Err(anyhow!(
                "Missing {} in {}",
                BEAT_MODEL_FILENAME,
                models_dir.display()
            ));
        }
        let mel = MelProcessor::new(&mel_path, intra_threads)?;
        let beat = BeatProcessor::new(&beat_path, intra_threads)?;
        Ok(Self::Onnx(Arc::new(Mutex::new(OnnxModels { mel, beat }))))
    }

    /// Runs BeatThis inference synchronously (intended to be called inside
    /// `tokio::task::spawn_blocking`) and validates at least 4 detected beats.
    pub fn track_beats(&self, signal_22k: &[f32], duration_sec: f64) -> Result<BeatTrackOutput> {
        let out = match self {
            Self::Onnx(models_arc) => {
                let mut guard = models_arc
                    .lock()
                    .map_err(|_| anyhow!("ONNX model mutex poisoned"))?;
                let mel = guard.mel.process(signal_22k)?;
                let (b_logits, d_logits) = guard.beat.process(&mel)?;
                let (beats, downbeats) = postprocess_beats(&b_logits, &d_logits);
                BeatTrackOutput { beats, downbeats }
            }
            Self::Mock(func) => func(signal_22k, duration_sec)?,
        };
        if out.beats.len() < 4 {
            return Err(anyhow!(
                "BeatThis detected too few beats ({}); audio may be silent or non-rhythmic.",
                out.beats.len()
            ));
        }
        Ok(out)
    }
}

/// Platform-specific shared library filename and subdirectory for ONNX Runtime.
fn ort_platform_names() -> (&'static str, &'static str) {
    if cfg!(target_os = "macos") {
        ("macos", "libonnxruntime.dylib")
    } else if cfg!(target_os = "windows") {
        ("win", "onnxruntime.dll")
    } else {
        ("linux", "libonnxruntime.so")
    }
}

/// Discovers the directory containing both BeatThis ONNX model files.
///
/// Search order: explicit `--models-dir`, `REMIXATRON_MODELS_DIR`, `<exe_dir>/models`,
/// `./models`, `../rust-app/src-tauri/models`, `../rust-app`.
pub fn resolve_models_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        if dir.join(MEL_MODEL_FILENAME).is_file() && dir.join(BEAT_MODEL_FILENAME).is_file() {
            return Ok(dir.to_path_buf());
        }
        return Err(anyhow!(
            "Specified --models-dir {} does not contain {} and {}",
            dir.display(),
            MEL_MODEL_FILENAME,
            BEAT_MODEL_FILENAME
        ));
    }

    let mut candidates = Vec::new();
    if let Ok(env_dir) = std::env::var("REMIXATRON_MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            candidates.push(PathBuf::from(env_dir));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("models"));
        }
    }
    candidates.push(PathBuf::from("models"));
    candidates.push(PathBuf::from("../rust-app/src-tauri/models"));
    candidates.push(PathBuf::from("../rust-app"));

    for dir in &candidates {
        if dir.join(MEL_MODEL_FILENAME).is_file() && dir.join(BEAT_MODEL_FILENAME).is_file() {
            return Ok(dir.clone());
        }
    }
    Err(anyhow!(
        "Could not locate {} and {}. Pass --models-dir <PATH> or set REMIXATRON_MODELS_DIR.",
        MEL_MODEL_FILENAME,
        BEAT_MODEL_FILENAME
    ))
}

/// Initializes the ONNX Runtime dynamic library eagerly before Tokio spawns
/// worker threads.
///
/// Search order:
/// 1. Explicit `--ort-lib <PATH>` (fails fast if missing or invalid).
/// 2. `ORT_DYLIB_PATH` environment variable.
/// 3. `<exe_dir>/libs/<os>/<lib>` and `<exe_dir>/<lib>`.
/// 4. `./libs/<os>/<lib>`.
/// 5. `../rust-app/src-tauri/libs/<os>/<lib>` and `../rust-app/<lib>`.
/// 6. `<models_dir>/<lib>`.
/// 7. `/usr/local/lib`, `/opt/homebrew/lib`, `/usr/lib`.
/// 8. System dynamic linker fallback (`ort::init()`).
///
/// # Returns
/// Path to the loaded ONNX Runtime shared library, or `None` if system default
/// dynamic loading succeeded.
pub fn init_ort_runtime(explicit_lib: Option<&Path>, models_dir: &Path) -> Result<Option<PathBuf>> {
    // Fail fast if the caller explicitly specified --ort-lib and it is missing
    // rather than silently falling back to another library on disk.
    if let Some(p) = explicit_lib {
        if !p.is_file() {
            return Err(anyhow!("Specified --ort-lib {} was not found", p.display()));
        }
        ort::init_from(p.to_string_lossy().as_ref())
            .commit()
            .with_context(|| format!("Failed to load ONNX Runtime at {}", p.display()))?;
        return Ok(Some(p.to_path_buf()));
    }

    let (os_sub, lib_name) = ort_platform_names();

    let mut candidates = Vec::new();
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        if !env_path.trim().is_empty() {
            candidates.push(PathBuf::from(env_path));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("libs").join(os_sub).join(lib_name));
            candidates.push(parent.join(lib_name));
        }
    }
    candidates.push(PathBuf::from("libs").join(os_sub).join(lib_name));
    candidates.push(
        PathBuf::from("../rust-app/src-tauri/libs")
            .join(os_sub)
            .join(lib_name),
    );
    candidates.push(PathBuf::from("../rust-app").join(lib_name));
    candidates.push(models_dir.join(lib_name));
    candidates.push(PathBuf::from("/usr/local/lib").join(lib_name));
    candidates.push(PathBuf::from("/opt/homebrew/lib").join(lib_name));
    candidates.push(PathBuf::from("/usr/lib").join(lib_name));

    for path in candidates {
        if path.is_file() {
            ort::init_from(path.to_string_lossy().as_ref())
                .commit()
                .with_context(|| format!("Failed to load ONNX Runtime at {}", path.display()))?;
            return Ok(Some(path));
        }
    }

    // Fallback to OS dynamic linker search path if installed system-wide.
    ort::init().commit().context(
        "Failed to initialize ONNX Runtime; pass --ort-lib <PATH> or set ORT_DYLIB_PATH",
    )?;
    Ok(None)
}
