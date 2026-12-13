//! BeatThis ONNX chunked inference wrapper.
//!
//! Runs `BeatThis_small0.onnx` in overlapping 1,500-frame (30-second) chunks
//! with 6-frame border stripping to produce per-frame beat and downbeat logits
//! at 50 FPS across arbitrary track lengths.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use ndarray::{s, Array3, Axis};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Value;

/// Frame width expected by `BeatThis_small0.onnx` (30 seconds at 50 FPS).
const CHUNK_SIZE: usize = 1_500;

/// Overlapping edge frames discarded on each side of every 1,500-frame window.
const BORDER_SIZE: usize = 6;

/// Warm ONNX Runtime session running `BeatThis_small0.onnx`.
pub struct BeatProcessor {
    session: Session,
}

impl BeatProcessor {
    /// Loads `BeatThis_small0.onnx` from `model_path` with bounded threads.
    ///
    /// # Arguments
    /// * `model_path` - Path to `BeatThis_small0.onnx`.
    /// * `intra_threads` - Maximum intra-operator worker threads for ORT.
    ///
    /// # Errors
    /// Returns an error if the model file is missing or incompatible with ORT.
    pub fn new<P: AsRef<Path>>(model_path: P, intra_threads: usize) -> Result<Self> {
        let path_ref = model_path.as_ref();
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(intra_threads.max(1))?
            .commit_from_file(path_ref)
            .with_context(|| {
                format!(
                    "Failed to load BeatThis ONNX model at {}",
                    path_ref.display()
                )
            })?;
        Ok(Self { session })
    }

    /// Runs chunked BeatThis inference over a `(1, time_frames, 128)` mel
    /// spectrogram and returns `(beat_logits, downbeat_logits)` of length
    /// `time_frames`.
    ///
    /// # Arguments
    /// * `mel` - 3D mel spectrogram from `MelProcessor::process`.
    ///
    /// # Errors
    /// Returns an error if the spectrogram is empty or ONNX outputs are malformed.
    pub fn process(&mut self, mel: &Array3<f32>) -> Result<(Vec<f32>, Vec<f32>)> {
        let shape = mel.shape();
        let full_time = shape[1];
        let n_mels = shape[2];
        if full_time == 0 || n_mels == 0 {
            return Err(anyhow!("Mel spectrogram is empty"));
        }

        let step_size = CHUNK_SIZE - 2 * BORDER_SIZE;
        let mut starts = Vec::new();
        let mut curr = -(BORDER_SIZE as i32);
        while curr < (full_time as i32 - BORDER_SIZE as i32) {
            starts.push(curr);
            curr += step_size as i32;
        }
        // Align the final chunk to the track end to avoid tiny tail windows.
        if full_time > step_size {
            if let Some(last) = starts.last_mut() {
                *last = full_time as i32 - (CHUNK_SIZE as i32 - BORDER_SIZE as i32);
            }
        }
        // Process in reverse order so earlier windows overwrite later overlaps
        // (matching BeatThis reference `keep_first` behavior).
        starts.reverse();

        let mut beat_logits = vec![-1000.0_f32; full_time];
        let mut downbeat_logits = vec![-1000.0_f32; full_time];
        let mel_view = mel.index_axis(Axis(0), 0);

        for start in starts {
            let s_start = start.max(0) as usize;
            let s_end = (start + CHUNK_SIZE as i32).min(full_time as i32) as usize;
            if s_end <= s_start {
                continue;
            }
            let slice = mel_view.slice(s![s_start..s_end, ..]);
            let pad_left = (-start).max(0) as usize;
            let current_len = slice.nrows();

            let mut chunk = Array3::<f32>::zeros((1, CHUNK_SIZE, n_mels));
            chunk
                .slice_mut(s![0, pad_left..pad_left + current_len, ..])
                .assign(&slice);

            let chunk_value = Value::from_array(chunk)?;
            let outputs = self
                .session
                .run(ort::inputs!["mel_spectrogram" => chunk_value])
                .context("BeatThis ONNX chunk inference failed")?;

            let (_, b_data) = outputs["beat_logits"]
                .try_extract_tensor::<f32>()
                .context("Missing beat_logits output tensor")?;
            let (_, d_data) = outputs["downbeat_logits"]
                .try_extract_tensor::<f32>()
                .context("Missing downbeat_logits output tensor")?;

            if b_data.len() < CHUNK_SIZE || d_data.len() < CHUNK_SIZE {
                return Err(anyhow!(
                    "Unexpected BeatThis logit length: beats={}, downbeats={}",
                    b_data.len(),
                    d_data.len()
                ));
            }

            let valid_len = CHUNK_SIZE - 2 * BORDER_SIZE;
            let b_valid = &b_data[BORDER_SIZE..CHUNK_SIZE - BORDER_SIZE];
            let d_valid = &d_data[BORDER_SIZE..CHUNK_SIZE - BORDER_SIZE];
            let write_start = (start + BORDER_SIZE as i32).max(0) as usize;

            for i in 0..valid_len {
                let dest_idx = write_start + i;
                if dest_idx < full_time {
                    beat_logits[dest_idx] = b_valid[i];
                    downbeat_logits[dest_idx] = d_valid[i];
                }
            }
        }

        Ok((beat_logits, downbeat_logits))
    }
}
