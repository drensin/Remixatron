//! Mel spectrogram ONNX wrapper for the BeatThis pipeline.
//!
//! Converts a 22,050 Hz mono PCM waveform into a `(1, Time, 128)` log-mel
//! spectrogram tensor at 50 frames per second using `MelSpectrogram_Ultimate.onnx`.

use std::path::Path;

use anyhow::{Context, Result};
use ndarray::{Array, Array2, Array3, Ix3};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Value;

/// Warm ONNX Runtime session running `MelSpectrogram_Ultimate.onnx`.
pub struct MelProcessor {
    session: Session,
}

impl MelProcessor {
    /// Loads the Mel Spectrogram ONNX model from `model_path` with bounded
    /// intra-op threads so inference never starves HTTP serving.
    ///
    /// # Arguments
    /// * `model_path` - Path to `MelSpectrogram_Ultimate.onnx`.
    /// * `intra_threads` - Maximum intra-operator worker threads for ORT.
    ///
    /// # Errors
    /// Returns an error if the ONNX file cannot be opened or validated.
    pub fn new<P: AsRef<Path>>(model_path: P, intra_threads: usize) -> Result<Self> {
        let path_ref = model_path.as_ref();
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(intra_threads.max(1))?
            .commit_from_file(path_ref)
            .with_context(|| format!("Failed to load Mel ONNX model at {}", path_ref.display()))?;
        Ok(Self { session })
    }

    /// Computes the `(1, frames, 128)` mel spectrogram for a 22,050 Hz mono
    /// PCM slice.
    ///
    /// # Arguments
    /// * `samples` - Mono f32 samples at 22,050 Hz.
    ///
    /// # Returns
    /// 3D array with shape `(1, time_frames, 128)`.
    pub fn process(&mut self, samples: &[f32]) -> Result<Array3<f32>> {
        let input_tensor = Array2::from_shape_vec((1, samples.len()), samples.to_vec())
            .context("Failed to construct audio_pcm input tensor")?;
        let input_value = Value::from_array(input_tensor)?;
        let outputs = self
            .session
            .run(ort::inputs!["audio_pcm" => input_value])
            .context("MelSpectrogram ONNX inference failed")?;

        let (shape, data) = outputs["mel_spectrogram"]
            .try_extract_tensor::<f32>()
            .context("Missing mel_spectrogram output tensor")?;
        let shape_usize: Vec<usize> = shape.iter().map(|&x| x as usize).collect();
        let array = Array::from_shape_vec(shape_usize, data.to_vec())?;
        let mel: Array3<f32> = array.into_dimensionality::<Ix3>()?;
        Ok(mel)
    }
}
