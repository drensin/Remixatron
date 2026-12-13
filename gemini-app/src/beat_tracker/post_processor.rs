//! Peak-picking post-processor converting BeatThis frame logits into discrete
//! beat and downbeat timestamps rounded to 4 decimal places (`f64`).
//!
//! Matches `postprocessBeats` in `web/js/remix-engine.js` exactly so bar tables
//! and browser `Map` timestamp lookups stay 100% deterministic.

/// BeatThis output frame rate (50 frames per second).
pub const BEATTHIS_FPS: f64 = 50.0;

/// Rounds a timestamp in seconds to 4 decimal places matching JS `toFixed(4)`.
fn round4(val: f64) -> f64 {
    (val * 10_000.0).round() / 10_000.0
}

/// Merges consecutive peak frame indices within `width` using a running mean,
/// matching the BeatThis reference post-processor.
pub fn deduplicate_peaks(peaks: &[usize], width: usize) -> Vec<usize> {
    if peaks.is_empty() {
        return Vec::new();
    }
    let mut result = Vec::new();
    let mut p = peaks[0] as f64;
    let mut c = 1.0_f64;

    for &p2_idx in &peaks[1..] {
        let p2 = p2_idx as f64;
        if (p2 - p) <= width as f64 {
            c += 1.0;
            p += (p2 - p) / c;
        } else {
            result.push(p.round() as usize);
            p = p2;
            c = 1.0;
        }
    }
    result.push(p.round() as usize);
    result
}

/// Finds local maxima strictly above `0.0` across a 7-frame window (`+/- 3`),
/// deduplicating adjacent plateaus via `deduplicate_peaks`.
pub fn find_logit_peaks(logits: &[f32]) -> Vec<usize> {
    let len = logits.len();
    let mut peaks = Vec::new();

    for (i, &val) in logits.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let start = i.saturating_sub(3);
        let end = (i + 4).min(len);
        let is_max = logits[start..end]
            .iter()
            .all(|&other| !other.is_finite() || other <= val);
        if is_max {
            peaks.push(i);
        }
    }

    deduplicate_peaks(&peaks, 1)
}

/// Converts raw BeatThis beat and downbeat logits into sorted, aligned
/// `(beats, downbeats)` timestamp vectors in seconds.
///
/// Each downbeat is snapped to the nearest detected beat timestamp and
/// deduplicated with `f64::total_cmp` (panic-free even on pathological inputs).
pub fn postprocess_beats(beat_logits: &[f32], downbeat_logits: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let beat_peaks = find_logit_peaks(beat_logits);
    let downbeat_peaks = find_logit_peaks(downbeat_logits);

    let beats: Vec<f64> = beat_peaks
        .iter()
        .map(|&idx| round4(idx as f64 / BEATTHIS_FPS))
        .collect();
    let mut downbeats: Vec<f64> = downbeat_peaks
        .iter()
        .map(|&idx| round4(idx as f64 / BEATTHIS_FPS))
        .collect();

    if !beats.is_empty() {
        for dt in &mut downbeats {
            let mut best_diff = f64::INFINITY;
            let mut best_val = *dt;
            for &bt in &beats {
                let diff = (bt - *dt).abs();
                if diff < best_diff {
                    best_diff = diff;
                    best_val = bt;
                }
            }
            *dt = best_val;
        }
    }

    downbeats.sort_by(f64::total_cmp);
    downbeats.dedup();
    (beats, downbeats)
}
