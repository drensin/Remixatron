//! Audio decoding, metadata/cover-art extraction, duration guarding, and
//! streaming 22,050 Hz mono resampling for BeatThis inference.
//!
//! Uses `symphonia` for pure-Rust decoding across MP3, M4A/AAC, FLAC, WAV,
//! and OGG/Opus, and streams 4,096-sample mono chunks directly into `rubato`
//! (`SincFixedIn`) so high-sample-rate lossless files never buffer gigabytes
//! of pre-resampled PCM in RAM.

use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, Context};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{
    CodecType, DecoderOptions, CODEC_TYPE_AAC, CODEC_TYPE_ALAC, CODEC_TYPE_FLAC, CODEC_TYPE_MP3,
    CODEC_TYPE_NULL, CODEC_TYPE_OPUS, CODEC_TYPE_PCM_F32BE, CODEC_TYPE_PCM_F32LE,
    CODEC_TYPE_PCM_F64BE, CODEC_TYPE_PCM_F64LE, CODEC_TYPE_PCM_S16BE, CODEC_TYPE_PCM_S16LE,
    CODEC_TYPE_PCM_S24BE, CODEC_TYPE_PCM_S24LE, CODEC_TYPE_PCM_S32BE, CODEC_TYPE_PCM_S32LE,
    CODEC_TYPE_PCM_U8, CODEC_TYPE_VORBIS,
};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::{Limit, MetadataOptions, MetadataRevision, StandardTagKey};
use symphonia::core::probe::Hint;

/// Target sample rate required by the BeatThis MelSpectrogram ONNX model.
pub const BEATTHIS_SAMPLE_RATE: u32 = 22_050;

/// Minimum allowed song duration in seconds (prevents 0-bar audio errors).
pub const MIN_AUDIO_DURATION_SEC: f64 = 10.0;

/// Minimum valid input audio sample rate in Hertz.
const MIN_SOURCE_SAMPLE_RATE: u32 = 8_000;

/// Maximum valid input audio sample rate in Hertz.
const MAX_SOURCE_SAMPLE_RATE: u32 = 384_000;

/// Fixed mono frame chunk size fed into `rubato::SincFixedIn`.
const RESAMPLE_CHUNK_SIZE: usize = 4_096;

/// Maximum embedded cover art size allowed during tag inspection (10 MiB).
const MAX_VISUAL_BYTES: usize = 10 * 1024 * 1024;

/// File size ceiling above which lossless files (WAV/FLAC) are transcoded to
/// 192 kbps AAC `.m4a` for fast mobile browser loading.
pub const MAX_DIRECT_LOSSLESS_BYTES: u64 = 25 * 1024 * 1024;

/// Extracted embedded cover art image bytes and canonical extension.
#[derive(Debug, Clone)]
pub struct EmbeddedArt {
    /// Canonical lowercase file extension (`"jpg"`, `"png"`, or `"webp"`).
    pub ext: &'static str,
    /// Raw image bytes extracted from the audio container tags.
    pub bytes: Vec<u8>,
}

/// Extracted track metadata tags and optional cover art from local audio.
#[derive(Debug, Clone, Default)]
pub struct AudioTags {
    /// Track title tag, if present and non-empty.
    pub title: Option<String>,
    /// Track artist tag, if present and non-empty.
    pub artist: Option<String>,
    /// Embedded album art image, if present and in an allowlisted MIME type.
    pub art: Option<EmbeddedArt>,
}

/// Decoded mono audio ready for BeatThis ONNX plus probed container metadata.
#[derive(Debug)]
pub struct DecodedAudio {
    /// Mono PCM signal resampled to `BEATTHIS_SAMPLE_RATE` (22,050 Hz).
    pub signal_22k: Vec<f32>,
    /// Exact decoded duration in seconds.
    pub duration_sec: f64,
    /// Canonical extension inferred from Symphonia's probed codec.
    pub canonical_ext: &'static str,
    /// True when iOS Safari cannot decode this codec natively in Web Audio
    /// (e.g. Ogg/Vorbis, Opus, ALAC) or when a lossless file exceeds 25 MB.
    pub needs_browser_transcode: bool,
    /// Extracted title, artist, and optional cover art.
    pub tags: AudioTags,
}

/// Typed audio validation errors so callers can map them to stable API codes.
#[derive(Debug)]
pub enum AudioError {
    /// Decoded track is shorter than `MIN_AUDIO_DURATION_SEC`.
    TooShort { duration_sec: f64 },
    /// Decoded track exceeds `max_duration_sec`.
    TooLong {
        duration_sec: f64,
        max_duration_sec: f64,
    },
    /// Unsupported, corrupt, or unreadable audio file.
    Decode(anyhow::Error),
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooShort { duration_sec } => write!(
                f,
                "Audio is too short ({duration_sec:.1}s; minimum is {MIN_AUDIO_DURATION_SEC:.0}s)."
            ),
            Self::TooLong {
                duration_sec,
                max_duration_sec,
            } => write!(
                f,
                "Audio exceeds maximum length ({duration_sec:.0}s > {max_duration_sec:.0}s)."
            ),
            Self::Decode(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Maps a cover-art MIME type to an allowlisted image extension.
fn allowlisted_image_ext(media_type: &str) -> Option<&'static str> {
    let lower = media_type.trim().to_ascii_lowercase();
    match lower.as_str() {
        "image/jpeg" | "image/jpg" => Some("jpg"),
        "image/png" => Some("png"),
        "image/webp" => Some("webp"),
        _ => None,
    }
}

/// Pulls title, artist, and embedded cover art from a Symphonia metadata
/// revision without overwriting fields already populated by an earlier source.
fn merge_metadata_revision(rev: &MetadataRevision, tags: &mut AudioTags) {
    let mut album_artist: Option<String> = None;
    for tag in rev.tags() {
        let value = tag.value.to_string();
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        match tag.std_key {
            Some(StandardTagKey::TrackTitle) if tags.title.is_none() => {
                tags.title = Some(trimmed.to_string());
            }
            Some(StandardTagKey::Artist) if tags.artist.is_none() => {
                tags.artist = Some(trimmed.to_string());
            }
            Some(StandardTagKey::AlbumArtist) if album_artist.is_none() => {
                album_artist = Some(trimmed.to_string());
            }
            _ => {}
        }
    }
    if tags.artist.is_none() {
        tags.artist = album_artist;
    }

    if tags.art.is_none() {
        for visual in rev.visuals() {
            if visual.data.is_empty() || visual.data.len() > MAX_VISUAL_BYTES {
                continue;
            }
            if let Some(ext) = allowlisted_image_ext(&visual.media_type) {
                tags.art = Some(EmbeddedArt {
                    ext,
                    bytes: visual.data.to_vec(),
                });
                break;
            }
        }
    }
}

/// Maps a Symphonia codec ID and source file size to `(canonical_ext,
/// needs_browser_transcode)`.
///
/// Big-endian PCM codecs (AIFF/AIFC) are unconditionally flagged for browser
/// transcoding to `.m4a` because Chromium/Firefox `decodeAudioData` do not
/// support AIFF containers.
fn classify_codec(codec: CodecType, file_bytes: u64) -> (&'static str, bool) {
    match codec {
        CODEC_TYPE_MP3 => ("mp3", false),
        CODEC_TYPE_AAC => ("m4a", false),
        CODEC_TYPE_FLAC => ("flac", file_bytes > MAX_DIRECT_LOSSLESS_BYTES),
        CODEC_TYPE_ALAC => ("m4a", true),
        CODEC_TYPE_VORBIS | CODEC_TYPE_OPUS => ("ogg", true),
        CODEC_TYPE_PCM_S16BE | CODEC_TYPE_PCM_S24BE | CODEC_TYPE_PCM_S32BE
        | CODEC_TYPE_PCM_F32BE | CODEC_TYPE_PCM_F64BE => ("aiff", true),
        CODEC_TYPE_PCM_U8 | CODEC_TYPE_PCM_S16LE | CODEC_TYPE_PCM_S24LE | CODEC_TYPE_PCM_S32LE
        | CODEC_TYPE_PCM_F32LE | CODEC_TYPE_PCM_F64LE => {
            ("wav", file_bytes > MAX_DIRECT_LOSSLESS_BYTES)
        }
        _ => ("bin", true),
    }
}

/// Probes embedded title, artist, and cover art quickly without decoding audio
/// frames (used for instant Metadata Shielding on local uploads and library
/// tracks).
///
/// # Arguments
/// * `path` - Path to the audio file on disk.
/// * `extension_hint` - Optional lowercase file extension hint (e.g. `"mp3"`).
///
/// # Returns
/// Extracted `AudioTags` (empty fields if the file lacks tags or probing fails).
pub fn probe_audio_tags(path: &Path, extension_hint: Option<&str>) -> AudioTags {
    let mut tags = AudioTags::default();
    let Ok(src) = File::open(path) else {
        return tags;
    };
    let mss = MediaSourceStream::new(Box::new(src), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = extension_hint {
        hint.with_extension(ext);
    } else if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let meta_opts = MetadataOptions {
        limit_visual_bytes: Limit::Maximum(MAX_VISUAL_BYTES),
        ..Default::default()
    };
    let Ok(mut probed) =
        symphonia::default::get_probe().format(&hint, mss, &FormatOptions::default(), &meta_opts)
    else {
        return tags;
    };
    if let Some(meta) = probed.metadata.get() {
        if let Some(rev) = meta.current() {
            merge_metadata_revision(rev, &mut tags);
        }
    }
    if let Some(rev) = probed.format.metadata().current() {
        merge_metadata_revision(rev, &mut tags);
    }
    tags
}

/// Decodes an audio file to mono 22,050 Hz PCM while enforcing duration bounds
/// and streaming chunks through `rubato::SincFixedIn`.
///
/// # Arguments
/// * `path` - Path to the audio file on disk.
/// * `extension_hint` - Optional extension hint when the temp file name lacks
///   its original extension.
/// * `max_duration_sec` - Hard upper duration limit in seconds.
///
/// # Returns
/// `DecodedAudio` containing the 22,050 Hz mono signal, duration, canonical
/// codec classification, and extracted metadata/cover art.
///
/// # Errors
/// Returns `AudioError::TooShort`, `AudioError::TooLong`, or `AudioError::Decode`.
pub fn decode_audio_for_analysis(
    path: &Path,
    extension_hint: Option<&str>,
    max_duration_sec: f64,
) -> std::result::Result<DecodedAudio, AudioError> {
    let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let src = File::open(path)
        .with_context(|| format!("Failed to open audio file {}", path.display()))
        .map_err(AudioError::Decode)?;
    let mss = MediaSourceStream::new(Box::new(src), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = extension_hint {
        hint.with_extension(ext);
    } else if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let meta_opts = MetadataOptions {
        limit_visual_bytes: Limit::Maximum(MAX_VISUAL_BYTES),
        ..Default::default()
    };
    let mut probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &meta_opts)
        .context("Unsupported or unreadable audio container")
        .map_err(AudioError::Decode)?;

    // Inspect both container-level (ID3v2) and format-level (MP4/FLAC/Vorbis)
    // metadata blocks before consuming packets.
    let mut tags = AudioTags::default();
    if let Some(meta) = probed.metadata.get() {
        if let Some(rev) = meta.current() {
            merge_metadata_revision(rev, &mut tags);
        }
    }
    if let Some(rev) = probed.format.metadata().current() {
        merge_metadata_revision(rev, &mut tags);
    }

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| AudioError::Decode(anyhow!("No supported audio tracks found")))?;

    let codec = track.codec_params.codec;
    let (canonical_ext, needs_browser_transcode) = classify_codec(codec, file_bytes);
    let track_id = track.id;

    // Fast-fail if container header already reports a duration far above limit.
    if let (Some(n_frames), Some(sr)) =
        (track.codec_params.n_frames, track.codec_params.sample_rate)
    {
        if sr >= MIN_SOURCE_SAMPLE_RATE {
            let header_dur = n_frames as f64 / sr as f64;
            if header_dur > max_duration_sec + 5.0 {
                return Err(AudioError::TooLong {
                    duration_sec: header_dur,
                    max_duration_sec,
                });
            }
        }
    }

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Failed to initialize audio codec decoder")
        .map_err(AudioError::Decode)?;

    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let mut source_sr: u32 = 0;
    let mut total_source_frames: u64 = 0;
    let mut resampler: Option<SincFixedIn<f32>> = None;
    let mut pending_mono: Vec<f32> = Vec::with_capacity(RESAMPLE_CHUNK_SIZE * 2);
    let mut signal_22k: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(_)) => break,
            Err(SymphoniaError::ResetRequired) => {
                return Err(AudioError::Decode(anyhow!(
                    "Unsupported mid-stream codec reset in audio file"
                )));
            }
            Err(err) => {
                return Err(AudioError::Decode(anyhow!(
                    "Error reading audio packet: {err}"
                )));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::IoError(_)) => break,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(err) => {
                return Err(AudioError::Decode(anyhow!("Audio decode error: {err}")));
            }
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count();
        if channels == 0 {
            continue;
        }
        if source_sr == 0 {
            source_sr = spec.rate;
            if !(MIN_SOURCE_SAMPLE_RATE..=MAX_SOURCE_SAMPLE_RATE).contains(&source_sr) {
                return Err(AudioError::Decode(anyhow!(
                    "Unsupported audio sample rate: {source_sr} Hz"
                )));
            }
            if source_sr != BEATTHIS_SAMPLE_RATE {
                let params = SincInterpolationParameters {
                    sinc_len: 256,
                    f_cutoff: 0.95,
                    interpolation: SincInterpolationType::Linear,
                    oversampling_factor: 256,
                    window: WindowFunction::BlackmanHarris2,
                };
                let ratio = f64::from(BEATTHIS_SAMPLE_RATE) / f64::from(source_sr);
                resampler = Some(
                    SincFixedIn::<f32>::new(ratio, 2.0, params, RESAMPLE_CHUNK_SIZE, 1)
                        .context("Failed to initialize audio resampler")
                        .map_err(AudioError::Decode)?,
                );
            }
        } else if spec.rate != source_sr {
            return Err(AudioError::Decode(anyhow!(
                "Mid-stream sample rate change ({source_sr} -> {} Hz) is unsupported",
                spec.rate
            )));
        }

        // Reuse a single SampleBuffer across packets whenever capacity suffices.
        let required_cap = decoded.capacity() as u64;
        let needs_new_buf = match &sample_buf {
            Some(buf) => buf.capacity() < decoded.capacity() * channels,
            None => true,
        };
        if needs_new_buf {
            sample_buf = Some(SampleBuffer::<f32>::new(required_cap, spec));
        }
        let buf = sample_buf
            .as_mut()
            .expect("SampleBuffer initialized immediately above");
        buf.copy_interleaved_ref(decoded);
        let interleaved = buf.samples();

        let frames_in_packet = interleaved.len() / channels;
        total_source_frames += frames_in_packet as u64;
        let running_dur = total_source_frames as f64 / f64::from(source_sr);
        if running_dur > max_duration_sec {
            return Err(AudioError::TooLong {
                duration_sec: running_dur,
                max_duration_sec,
            });
        }

        // Downmix to mono while sanitizing any non-finite samples.
        if channels == 1 {
            for &s in interleaved {
                let clean = if s.is_finite() { s } else { 0.0 };
                if resampler.is_some() {
                    pending_mono.push(clean);
                } else {
                    signal_22k.push(clean);
                }
            }
        } else {
            let inv_ch = 1.0 / (channels as f32);
            for frame in interleaved.chunks_exact(channels) {
                let mut sum = 0.0_f32;
                for &s in frame {
                    if s.is_finite() {
                        sum += s;
                    }
                }
                let mono = sum * inv_ch;
                if resampler.is_some() {
                    pending_mono.push(mono);
                } else {
                    signal_22k.push(mono);
                }
            }
        }

        // Drain full 4,096-sample chunks directly through Rubato so peak RAM
        // stays bounded on high-sample-rate lossless files.
        if let Some(ref mut rs) = resampler {
            while pending_mono.len() >= RESAMPLE_CHUNK_SIZE {
                let chunk: Vec<f32> = pending_mono.drain(..RESAMPLE_CHUNK_SIZE).collect();
                let out = rs
                    .process(&[chunk], None)
                    .context("Audio resampling failed")
                    .map_err(AudioError::Decode)?;
                if let Some(channel) = out.first() {
                    signal_22k.extend_from_slice(channel);
                }
            }
        }
    }

    // Flush the remaining partial tail through Rubato if resampling.
    if let Some(ref mut rs) = resampler {
        if !pending_mono.is_empty() {
            let out = rs
                .process_partial(Some(&[pending_mono]), None)
                .context("Audio tail resampling failed")
                .map_err(AudioError::Decode)?;
            if let Some(channel) = out.first() {
                signal_22k.extend_from_slice(channel);
            }
        }
    }

    if source_sr == 0 || total_source_frames == 0 || signal_22k.is_empty() {
        return Err(AudioError::Decode(anyhow!(
            "Audio file decoded to zero playable samples"
        )));
    }

    let duration_sec = total_source_frames as f64 / f64::from(source_sr);
    if duration_sec < MIN_AUDIO_DURATION_SEC {
        return Err(AudioError::TooShort { duration_sec });
    }

    Ok(DecodedAudio {
        signal_22k,
        duration_sec,
        canonical_ext,
        needs_browser_transcode,
        tags,
    })
}

/// Checks if a given extension is natively accepted by Gemini inline audio.
pub fn is_gemini_native_ext(ext: &str) -> bool {
    matches!(ext, "mp3" | "m4a" | "ogg" | "wav" | "flac")
}

/// Maps a canonical audio extension to its HTTP `Content-Type`.
pub fn mime_for_audio_ext(ext: &str) -> &'static str {
    match ext {
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "flac" => "audio/flac",
        "wav" => "audio/wav",
        "ogg" => "audio/ogg",
        _ => "application/octet-stream",
    }
}

/// Formats a filename stem into a clean fallback `(title, artist)` tuple when
/// container metadata tags are absent.
pub fn fallback_title_artist_from_filename(filename: &str) -> (String, String) {
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Unknown Track")
        .trim();
    if let Some((left, right)) = stem.split_once(" - ") {
        let artist = left.trim();
        let title = right.trim();
        if !artist.is_empty() && !title.is_empty() {
            return (title.to_string(), artist.to_string());
        }
    }
    let clean = if stem.is_empty() {
        "Unknown Track"
    } else {
        stem
    };
    (clean.to_string(), "Unknown Artist".to_string())
}
