//! Peak-picking post-processor converting BeatThis frame logits into discrete
//! beat and downbeat timestamps rounded to 4 decimal places (`f64`).
//!
//! Includes adaptive refractory non-maximum suppression (`suppress_phantom_beats`)
//! to remove marginal early-transient ripples and rapid drum-fill doublets
//! before downbeats are snapped onto the final beat list.

/// BeatThis output frame rate (50 frames per second).
pub const BEATTHIS_FPS: f64 = 50.0;

/// Absolute minimum separation between two surviving beats in 50-FPS frames
/// (`7` frames = `140 ms`, ~`428.6 BPM`).
///
/// Using exact integer frames avoids IEEE-754 boundary flips when subtracting
/// rounded timestamps and remains safe even on fast swung 280 - 300 BPM tracks.
pub const MIN_BEAT_FRAMES: usize = 7;

/// Upper bound for rhythmic beat intervals in 50-FPS frames (`75` frames =
/// `1.50 s`, `40 BPM`) used when estimating local tempo.
///
/// Intervals longer than this represent silences, intros, or fermatas and are
/// excluded so they cannot inflate the local refractory radius.
pub const MAX_RHYTHMIC_GAP_FRAMES: usize = 75;

/// Fraction of the local median beat interval below which a weaker adjacent
/// beat peak is suppressed as a phantom double-beat (`0.45`).
pub const PHANTOM_BEAT_RATIO: f64 = 0.45;

/// Maximum number of valid beat intervals gathered on each side of a peak when
/// estimating its local tempo (`8` intervals = 2 bars of 4/4).
const LOCAL_TEMPO_SIDE_WINDOW: usize = 8;

/// Rounds a timestamp in seconds to 4 decimal places matching JS `toFixed(4)`.
pub(crate) fn round4(val: f64) -> f64 {
    (val * 10_000.0).round() / 10_000.0
}

/// Computes the exact arithmetic median of a non-empty slice of frame deltas
/// (averaging the two middle elements when the length is even).
///
/// # Arguments
/// * `values` - Non-empty slice of integer frame intervals.
///
/// # Returns
/// Exact arithmetic median as `f64`.
fn median_usize_as_f64(values: &[usize]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] as f64 + sorted[mid] as f64)
    } else {
        sorted[mid] as f64
    }
}

/// Merges consecutive peak frame indices within `width` using a running mean,
/// matching the BeatThis reference post-processor.
///
/// # Arguments
/// * `peaks` - Sorted ascending slice of candidate peak frame indices.
/// * `width` - Maximum frame distance from the running mean to merge.
///
/// # Returns
/// Deduplicated peak frame indices in ascending order.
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
///
/// # Arguments
/// * `logits` - Per-frame BeatThis logit stream sampled at `BEATTHIS_FPS`.
///
/// # Returns
/// Sorted ascending frame indices of detected local maxima.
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

/// Suppresses phantom double-beat peaks and rapid drum-fill bursts using
/// logit-sorted greedy non-maximum suppression with an adaptive refractory
/// radius.
///
/// Because `find_logit_peaks` only checks a `+/- 3` frame (`+/- 60 ms`) window
/// and `deduplicate_peaks` only merges width-`1` plateaus, marginal early
/// transients (`logit ~ +0.06..+0.15`) sitting `80 - 180 ms` away from a true
/// beat (`logit ~ +3.5..+4.8`) can survive as extra beats and break bar
/// alignment. This pass computes an asymmetric local refractory radius for each
/// peak (taking the faster of the left and right local tempos so slow-to-fast
/// tempo transitions and intro entries never lose real beats), then accepts
/// peaks strongest-logit-first without ever averaging timestamps.
///
/// # Arguments
/// * `beat_peaks` - Candidate beat frame indices sorted in ascending order (as
///   returned by `find_logit_peaks`).
/// * `beat_logits` - Raw BeatThis beat logit stream corresponding to the frame
///   indices in `beat_peaks`.
///
/// # Returns
/// Filtered beat frame indices sorted in ascending order.
pub fn suppress_phantom_beats(beat_peaks: &[usize], beat_logits: &[f32]) -> Vec<usize> {
    let n = beat_peaks.len();
    if n < 2 {
        return beat_peaks.to_vec();
    }

    // Compute exact integer frame intervals between consecutive peaks.
    let mut dfs = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        dfs.push(beat_peaks[i + 1].saturating_sub(beat_peaks[i]));
    }

    // Establish a global rhythmic median as a fallback when a peak sits inside
    // an isolated intro or burst with no valid local neighbors.
    let valid_global: Vec<usize> = dfs
        .iter()
        .copied()
        .filter(|&d| (MIN_BEAT_FRAMES..=MAX_RHYTHMIC_GAP_FRAMES).contains(&d))
        .collect();
    let global_med = if valid_global.is_empty() {
        (MIN_BEAT_FRAMES * 2) as f64
    } else {
        median_usize_as_f64(&valid_global)
    };

    // Compute a per-peak refractory radius using up to 8 valid rhythmic
    // intervals on each side. Filtering out both ultra-short bursts (< 7
    // frames) and multi-second silences (> 75 frames) prevents self-poisoning,
    // and taking min(left_med, right_med) protects slow->fast tempo shifts.
    let mut radii = Vec::with_capacity(n);
    let mut left_buf = Vec::with_capacity(LOCAL_TEMPO_SIDE_WINDOW);
    let mut right_buf = Vec::with_capacity(LOCAL_TEMPO_SIDE_WINDOW);
    for i in 0..n {
        left_buf.clear();
        let mut k = i;
        while k > 0 && left_buf.len() < LOCAL_TEMPO_SIDE_WINDOW {
            k -= 1;
            let d = dfs[k];
            if (MIN_BEAT_FRAMES..=MAX_RHYTHMIC_GAP_FRAMES).contains(&d) {
                left_buf.push(d);
            }
        }

        right_buf.clear();
        let mut r = i;
        while r < n - 1 && right_buf.len() < LOCAL_TEMPO_SIDE_WINDOW {
            let d = dfs[r];
            if (MIN_BEAT_FRAMES..=MAX_RHYTHMIC_GAP_FRAMES).contains(&d) {
                right_buf.push(d);
            }
            r += 1;
        }

        let ref_frames = match (!left_buf.is_empty(), !right_buf.is_empty()) {
            (true, true) => median_usize_as_f64(&left_buf).min(median_usize_as_f64(&right_buf)),
            (true, false) => median_usize_as_f64(&left_buf),
            (false, true) => median_usize_as_f64(&right_buf),
            (false, false) => global_med,
        };
        let radius = ((PHANTOM_BEAT_RATIO * ref_frames).round() as usize).max(MIN_BEAT_FRAMES);
        radii.push(radius);
    }

    // Score every peak by its finite BeatThis logit (missing/non-finite entries
    // sort last) and process peaks strongest-first so suppression is completely
    // order-independent even on 3+ peak drum-fill bursts.
    let peak_logit = |frame_idx: usize| -> f32 {
        beat_logits
            .get(frame_idx)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(f32::NEG_INFINITY)
    };

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let la = peak_logit(beat_peaks[a]);
        let lb = peak_logit(beat_peaks[b]);
        lb.total_cmp(&la)
            .then_with(|| beat_peaks[a].cmp(&beat_peaks[b]))
    });

    // Greedy NMS in O(N) time: because beat_peaks is sorted ascending and
    // min(radii[idx], radii[j]) <= radii[idx], we only need to walk outward
    // while frame distance stays strictly less than radii[idx].
    let mut kept = vec![false; n];
    for idx in order {
        let frame = beat_peaks[idx];
        let r_idx = radii[idx];
        let mut suppressed = false;

        // Walk left within the candidate's own refractory radius.
        let mut j = idx;
        while j > 0 {
            j -= 1;
            let dist = frame.abs_diff(beat_peaks[j]);
            if dist >= r_idx {
                break;
            }
            if kept[j] && dist < r_idx.min(radii[j]) {
                suppressed = true;
                break;
            }
        }

        // Walk right within the candidate's own refractory radius.
        if !suppressed {
            let mut j = idx + 1;
            while j < n {
                let dist = frame.abs_diff(beat_peaks[j]);
                if dist >= r_idx {
                    break;
                }
                if kept[j] && dist < r_idx.min(radii[j]) {
                    suppressed = true;
                    break;
                }
                j += 1;
            }
        }

        if !suppressed {
            kept[idx] = true;
        }
    }

    beat_peaks
        .iter()
        .enumerate()
        .filter_map(|(i, &frame)| kept[i].then_some(frame))
        .collect()
}

/// Converts raw BeatThis beat and downbeat logits into sorted, aligned
/// `(beats, downbeats)` timestamp vectors in seconds.
///
/// Runs `suppress_phantom_beats` on the detected beat peaks before snapping
/// downbeats so any downbeat that landed near a suppressed phantom transient
/// automatically snaps onto the surviving true beat. Downbeats are sorted and
/// deduplicated with `f64::total_cmp` (panic-free even on pathological inputs).
///
/// # Arguments
/// * `beat_logits` - Per-frame BeatThis beat logits at `BEATTHIS_FPS`.
/// * `downbeat_logits` - Per-frame BeatThis downbeat logits at `BEATTHIS_FPS`.
///
/// # Returns
/// `(beats, downbeats)` timestamp vectors in seconds, rounded to 4 decimals.
pub fn postprocess_beats(beat_logits: &[f32], downbeat_logits: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let raw_beat_peaks = find_logit_peaks(beat_logits);
    let beat_peaks = suppress_phantom_beats(&raw_beat_peaks, beat_logits);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper building a synthetic logit array with specified `(frame, logit)`
    /// impulses against a `-10.0` background.
    fn make_logits(len: usize, spikes: &[(usize, f32)]) -> Vec<f32> {
        let mut out = vec![-10.0_f32; len];
        for &(idx, val) in spikes {
            out[idx] = val;
        }
        out
    }

    #[test]
    fn suppress_phantom_beats_removes_100ms_early_ripple_and_resnaps_downbeat() {
        // 120 BPM track (25 frames = 0.50 s per beat) with a weak 100 ms early
        // phantom peak (5 frames before Beat 8 at frame 200) that also carries
        // a downbeat peak near the phantom.
        let mut beat_spikes: Vec<(usize, f32)> = (0..16).map(|k| (25 * (k + 1), 4.5_f32)).collect();
        // Inject phantom at frame 195 (0.10 s before frame 200) with weak logit.
        beat_spikes.push((195, 0.09_f32));
        let beat_logits = make_logits(450, &beat_spikes);

        // Put downbeats every 4 beats, with the Bar 2 downbeat pulled near the
        // phantom at frame 196 (closer to 195 than 200 before suppression).
        let db_spikes = vec![(25, 4.0), (125, 4.0), (196, 2.0), (325, 4.0)];
        let db_logits = make_logits(450, &db_spikes);

        let (beats, downbeats) = postprocess_beats(&beat_logits, &db_logits);
        assert_eq!(beats.len(), 16, "phantom 100 ms peak must be dropped");
        assert!(
            beats.contains(&4.0),
            "true on-grid beat at 4.00 s (frame 200) must survive"
        );
        assert!(
            !beats.contains(&3.9),
            "phantom beat at 3.90 s (frame 195) must be suppressed"
        );
        assert!(
            downbeats.contains(&4.0),
            "downbeat near dropped phantom must re-snap onto surviving 4.00 s beat"
        );
    }

    #[test]
    fn suppress_phantom_beats_handles_three_peak_burst_order_independently() {
        // 120 BPM (25 frames) with a 3-peak burst [190, 195, 200] where the
        // strongest true beat sits at frame 200.
        let mut spikes: Vec<(usize, f32)> = (0..12).map(|k| (25 * (k + 1), 4.2_f32)).collect();
        spikes.push((190, 0.3_f32));
        spikes.push((195, 0.8_f32));
        let logits = make_logits(350, &spikes);

        let raw = find_logit_peaks(&logits);
        let cleaned = suppress_phantom_beats(&raw, &logits);
        assert_eq!(cleaned.len(), 12);
        assert!(cleaned.contains(&200));
        assert!(!cleaned.contains(&190));
        assert!(!cleaned.contains(&195));
    }

    #[test]
    fn suppress_phantom_beats_preserves_fast_swing_and_slow_to_fast_transitions() {
        // 8 slow 60 BPM beats (50 frames = 1.00 s) transitioning immediately
        // into 8 fast 230 BPM beats (13 frames = 0.26 s). Taking min(left, right)
        // must keep every fast beat intact.
        let mut frames = Vec::new();
        let mut f = 10_usize;
        for _ in 0..8 {
            frames.push(f);
            f += 50;
        }
        for _ in 0..8 {
            frames.push(f);
            f += 13;
        }
        let spikes: Vec<(usize, f32)> = frames.iter().map(|&idx| (idx, 4.0_f32)).collect();
        let logits = make_logits(f + 20, &spikes);

        let cleaned = suppress_phantom_beats(&frames, &logits);
        assert_eq!(
            cleaned, frames,
            "genuine slow-to-fast tempo transition must not lose any beats"
        );
    }

    #[test]
    fn suppress_phantom_beats_handles_silence_adjacent_beats_and_short_inputs() {
        // Sparse intro beats separated by 2.5 s (125 frames) followed by a
        // 120 BPM groove (25 frames). Silence gaps (> 75 frames) must not
        // inflate the refractory radius and delete Beat 1 of the groove.
        let frames = vec![50, 175, 300, 425, 450, 475, 500, 525, 550];
        let spikes: Vec<(usize, f32)> = frames.iter().map(|&idx| (idx, 3.5_f32)).collect();
        let logits = make_logits(600, &spikes);
        assert_eq!(suppress_phantom_beats(&frames, &logits), frames);

        // Edge cases: empty, single peak, and 2-peak equal-logit tie-break.
        assert!(suppress_phantom_beats(&[], &[]).is_empty());
        assert_eq!(suppress_phantom_beats(&[42], &[1.0; 50]), vec![42]);
        let tie_logits = make_logits(50, &[(10, 2.5), (14, 2.5)]);
        assert_eq!(suppress_phantom_beats(&[10, 14], &tie_logits), vec![10]);
    }

    #[test]
    fn suppress_phantom_beats_handles_consecutive_doublets_on_slow_track() {
        // 80 BPM (38 frames/beat) with two consecutive 10-frame early phantoms
        // (10 >= MIN_BEAT_FRAMES = 7). The 8-interval side window keeps the
        // local median at 38 frames so both phantoms are suppressed.
        let mut frames = Vec::new();
        let mut spikes = Vec::new();
        for k in 0..16 {
            let f = 40 + k * 38;
            if k == 6 || k == 7 {
                frames.push(f - 10);
                spikes.push((f - 10, 0.2_f32));
            }
            frames.push(f);
            spikes.push((f, 4.5_f32));
        }
        let logits = make_logits(700, &spikes);
        let cleaned = suppress_phantom_beats(&frames, &logits);
        assert_eq!(cleaned.len(), 16);
        assert!(!cleaned.contains(&(40 + 6 * 38 - 10)));
        assert!(!cleaned.contains(&(40 + 7 * 38 - 10)));
    }

    #[test]
    fn suppress_phantom_beats_handles_fast_to_slow_oob_nan_and_exact_radius_boundary() {
        // 1. Fast-to-slow tempo transition (230 BPM -> 60 BPM, 13 -> 50 frames)
        //    must keep every beat on both sides.
        let mut frames = Vec::new();
        let mut f = 10_usize;
        for _ in 0..8 {
            frames.push(f);
            f += 13;
        }
        for _ in 0..8 {
            frames.push(f);
            f += 50;
        }
        let spikes: Vec<(usize, f32)> = frames.iter().map(|&idx| (idx, 4.0_f32)).collect();
        let logits = make_logits(f + 20, &spikes);
        assert_eq!(suppress_phantom_beats(&frames, &logits), frames);

        // 2. Non-finite (NaN) or out-of-bounds peak logits sort below valid
        //    finite logits without panicking.
        let mut nan_logits = vec![-10.0_f32; 200];
        nan_logits[25] = 4.0;
        nan_logits[50] = 4.0;
        nan_logits[70] = f32::NAN;
        nan_logits[75] = 4.0;
        nan_logits[100] = 4.0;
        let cleaned_nan = suppress_phantom_beats(&[25, 50, 70, 75, 100, 250], &nan_logits);
        assert!(cleaned_nan.contains(&75));
        assert!(!cleaned_nan.contains(&70));
        assert!(cleaned_nan.contains(&250));

        // 3. Exact radius boundary: 120 BPM (25 frames) -> radius = round(0.45 * 25) = 11.
        //    Test boundary (dist == 11 -> keep) and inside-radius (dist == 10 -> suppress)
        //    in separate steady tracks so the two probes do not sit inside each other's window.
        let mut keep_spikes: Vec<(usize, f32)> = (0..16).map(|k| (25 * (k + 1), 4.5_f32)).collect();
        keep_spikes.push((200 - 11, 0.5_f32));
        let mut keep_frames: Vec<usize> = keep_spikes.iter().map(|&(idx, _)| idx).collect();
        keep_frames.sort_unstable();
        let keep_cleaned = suppress_phantom_beats(&keep_frames, &make_logits(450, &keep_spikes));
        assert!(keep_cleaned.contains(&(200 - 11)));

        let mut drop_spikes: Vec<(usize, f32)> = (0..16).map(|k| (25 * (k + 1), 4.5_f32)).collect();
        drop_spikes.push((200 - 10, 0.5_f32));
        let mut drop_frames: Vec<usize> = drop_spikes.iter().map(|&(idx, _)| idx).collect();
        drop_frames.sort_unstable();
        let drop_cleaned = suppress_phantom_beats(&drop_frames, &make_logits(450, &drop_spikes));
        assert!(!drop_cleaned.contains(&(200 - 10)));
    }
}
