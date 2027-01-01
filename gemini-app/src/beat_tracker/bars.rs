//! Viterbi 4/4 downbeat normalization, tempo octave-flip unification,
//! run-level missing-beat dropout healing, and canonical bar-table builder for
//! Gemini section mapping.
//!
//! Parity against validated reference fixtures is enforced by
//! `tests/bars_parity.rs` so `normalize_four_four_downbeats`,
//! `build_downbeat_bar_table`, and `format_bar_table_for_prompt` match browser
//! section snapping with zero floating-point drift.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::post_processor::round4;

/// Maximum beat-interval gap (seconds) before resetting 4/4 phase DP.
const DOWNBEAT_GAP_RESET_SEC: f64 = 2.5;

/// Maximum bar-gap duration (seconds) counted in dominant-meter statistics.
const MAX_METER_BAR_DURATION_SEC: f64 = 6.0;

/// Viterbi cost for switching active 4/4 downbeat phase mid-segment.
const FOUR_FOUR_PHASE_SWITCH_COST: f64 = 8.0;

/// Single canonical downbeat bar entry serialized into `analysis.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BarEntry {
    /// Zero-based bar index (`0..bars.len()`).
    pub bar_index: usize,
    /// Zero-based index into the sanitized `beats` array.
    pub beat_index: usize,
    /// Bar start time in seconds (rounded to 2 decimals matching JS).
    pub time: f64,
    /// Bar end time in seconds (rounded to 2 decimals matching JS).
    pub end_time: f64,
    /// Number of beats contained in this bar (typically 4).
    pub beat_count: usize,
    /// Rounded integer local tempo in BPM.
    pub bpm: u32,
}

/// Rounds a float to 2 decimal places matching JS `Number(x.toFixed(2))`.
fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

/// Sanitizes beat timestamps by keeping finite non-negative numbers, sorting
/// ascending, and deduplicating identical timestamps.
pub fn sanitize_beat_times(beat_times: &[f64]) -> Vec<f64> {
    let mut sorted: Vec<f64> = beat_times
        .iter()
        .copied()
        .filter(|t| t.is_finite() && *t >= 0.0)
        .collect();
    if sorted.is_empty() {
        return Vec::new();
    }
    sorted.sort_by(f64::total_cmp);
    let mut unique = Vec::with_capacity(sorted.len());
    unique.push(sorted[0]);
    for &t in &sorted[1..] {
        if t > *unique.last().expect("unique is non-empty") {
            unique.push(t);
        }
    }
    unique
}

/// Cleans spurious half-bar (Beat 3) downbeats from 4/4 tracks via Viterbi DP.
///
/// Non-4/4 tracks (3/4 waltzes, 2/4 marches, 5/4, 7/8), tracks with fewer than
/// 16 beats or 4 downbeats, and tracks with zero short-bar artifacts are
/// returned unchanged (snapped to nearest beat timestamps).
pub fn normalize_four_four_downbeats(beat_times: &[f64], downbeat_times: &[f64]) -> Vec<f64> {
    let safe_beats = sanitize_beat_times(beat_times);
    if safe_beats.is_empty() || downbeat_times.is_empty() {
        return Vec::new();
    }

    // Snap every finite non-negative raw downbeat to its closest beat index.
    let mut raw_db_idx_set: HashSet<usize> = HashSet::new();
    for &dt in downbeat_times {
        if !dt.is_finite() || dt < 0.0 {
            continue;
        }
        let mut best_idx = 0;
        let mut best_diff = f64::INFINITY;
        for (i, &bt) in safe_beats.iter().enumerate() {
            let diff = (bt - dt).abs();
            if diff < best_diff {
                best_diff = diff;
                best_idx = i;
            }
        }
        raw_db_idx_set.insert(best_idx);
    }
    let mut raw_db_indices: Vec<usize> = raw_db_idx_set.iter().copied().collect();
    raw_db_indices.sort_unstable();
    let raw_snapped: Vec<f64> = raw_db_indices.iter().map(|&idx| safe_beats[idx]).collect();

    if safe_beats.len() < 16 || raw_db_indices.len() < 4 {
        return raw_snapped;
    }

    // Partition beats into contiguous segments wherever a gap exceeds 2.5s.
    let n = safe_beats.len();
    let mut segment_id = vec![0_i32; n];
    let mut cur_seg = 0_i32;
    for i in 1..n {
        if safe_beats[i] - safe_beats[i - 1] > DOWNBEAT_GAP_RESET_SEC {
            cur_seg += 1;
        }
        segment_id[i] = cur_seg;
    }

    // Gather consecutive bar-length statistics within contiguous segments.
    let mut count1 = 0_usize;
    let mut count2 = 0_usize;
    let mut count3 = 0_usize;
    let mut count4 = 0_usize;
    let mut total_gaps = 0_usize;
    for k in 1..raw_db_indices.len() {
        let prev_idx = raw_db_indices[k - 1];
        let cur_idx = raw_db_indices[k];
        if segment_id[cur_idx] != segment_id[prev_idx] {
            continue;
        }
        let gap = cur_idx - prev_idx;
        let dur = safe_beats[cur_idx] - safe_beats[prev_idx];
        if gap == 0 || gap > 8 || dur > MAX_METER_BAR_DURATION_SEC {
            continue;
        }
        total_gaps += 1;
        match gap {
            1 => count1 += 1,
            2 => count2 += 1,
            3 => count3 += 1,
            4 => count4 += 1,
            _ => {}
        }
    }

    // Five-part meter guard: engage only when 4/4 clearly dominates and short
    // half-bar artifacts exist.
    let is_dominant_four_four = count4 >= 4
        && count4 >= count3 * 2
        && (count2 + count1) > 0
        && total_gaps > 0
        && ((count4 + count2) as f64 / total_gaps as f64) >= 0.70
        && (count4 as f64 / total_gaps as f64) >= 0.25;
    if !is_dominant_four_four {
        return raw_snapped;
    }

    // 4-state Viterbi DP tracking active downbeat phase `p = beatIdx % 4`.
    let mut backptr = vec![0_u8; n * 4];
    let mut prev_cost = [0.0_f64; 4];
    let mut next_cost = [0.0_f64; 4];

    for i in 0..n {
        let is_db = raw_db_idx_set.contains(&i);
        let modulus = i & 3;
        let same_segment = i > 0 && segment_id[i] == segment_id[i - 1];

        for p in 0..4 {
            let emit = if is_db {
                if modulus == p {
                    0.0
                } else if modulus == ((p + 2) & 3) {
                    1.0
                } else {
                    1.6
                }
            } else if modulus == p {
                0.65
            } else {
                0.0
            };

            if i == 0 {
                next_cost[p] = emit;
                backptr[p] = p as u8;
                continue;
            }

            let mut best_prev = 0_usize;
            let mut best_val = f64::INFINITY;
            for (prev_p, &pc) in prev_cost.iter().enumerate() {
                let trans = if !same_segment || prev_p == p {
                    0.0
                } else {
                    FOUR_FOUR_PHASE_SWITCH_COST
                };
                let cand = pc + trans + emit;
                if cand < best_val {
                    best_val = cand;
                    best_prev = prev_p;
                }
            }
            next_cost[p] = best_val;
            backptr[i * 4 + p] = best_prev as u8;
        }
        std::mem::swap(&mut prev_cost, &mut next_cost);
    }

    // Backtrack the lowest-cost 4/4 phase sequence.
    let mut best_phase = vec![0_u8; n];
    let mut end_phase = 0_usize;
    for p in 1..4 {
        if prev_cost[p] < prev_cost[end_phase] {
            end_phase = p;
        }
    }
    best_phase[n - 1] = end_phase as u8;
    for i in (1..n).rev() {
        best_phase[i - 1] = backptr[i * 4 + usize::from(best_phase[i])];
    }

    // Precompute bracketing raw downbeats within each contiguous segment.
    let mut prev_raw_in_seg = vec![-1_i32; n];
    let mut next_raw_in_seg = vec![-1_i32; n];
    let mut last_raw = -1_i32;
    for i in 0..n {
        if i > 0 && segment_id[i] != segment_id[i - 1] {
            last_raw = -1;
        }
        prev_raw_in_seg[i] = last_raw;
        if raw_db_idx_set.contains(&i) {
            last_raw = i as i32;
        }
    }
    let mut upcoming_raw = -1_i32;
    for i in (0..n).rev() {
        if i + 1 < n && segment_id[i] != segment_id[i + 1] {
            upcoming_raw = -1;
        }
        next_raw_in_seg[i] = upcoming_raw;
        if raw_db_idx_set.contains(&i) {
            upcoming_raw = i as i32;
        }
    }

    // Emit on-phase raw downbeats plus bracketed on-phase gap fills.
    let mut cleaned = Vec::new();
    for i in 0..n {
        if (i & 3) != usize::from(best_phase[i]) {
            continue;
        }
        if raw_db_idx_set.contains(&i) {
            cleaned.push(safe_beats[i]);
            continue;
        }
        let prev_raw = prev_raw_in_seg[i];
        let next_raw = next_raw_in_seg[i];
        if prev_raw != -1 && next_raw != -1 {
            let dist_prev = (i as i32) - prev_raw;
            let dist_next = next_raw - (i as i32);
            if dist_prev.min(dist_next) <= 4 {
                cleaned.push(safe_beats[i]);
            }
        }
    }

    if cleaned.is_empty() {
        raw_snapped
    } else {
        cleaned
    }
}

/// Builds the ordered canonical bar table and cleaned downbeat list from raw
/// BeatThis beats and downbeats.
///
/// # Returns
/// `(cleaned_downbeats, bars)`.
pub fn build_downbeat_bar_table(
    beat_times: &[f64],
    downbeat_times: &[f64],
    duration_sec: f64,
) -> (Vec<f64>, Vec<BarEntry>) {
    let safe_beats = sanitize_beat_times(beat_times);
    if safe_beats.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Clean spurious half-bar (Beat 3) downbeats and build an exact bit-level
    // lookup table so every cleaned downbeat maps back to its beat index.
    let cleaned_downbeats = normalize_four_four_downbeats(&safe_beats, downbeat_times);
    let mut beat_index_by_bits: HashMap<u64, usize> = HashMap::with_capacity(safe_beats.len());
    for (i, &bt) in safe_beats.iter().enumerate() {
        beat_index_by_bits.entry(bt.to_bits()).or_insert(i);
    }

    // Fall back to synthetic 4-beat bars when BeatThis emitted no downbeats
    // (for example on percussion-only or ambient tracks).
    let mut downbeat_idx_set: HashSet<usize> = HashSet::new();
    if !cleaned_downbeats.is_empty() {
        for &dt in &cleaned_downbeats {
            if let Some(&idx) = beat_index_by_bits.get(&dt.to_bits()) {
                downbeat_idx_set.insert(idx);
            }
        }
    } else {
        for i in (0..safe_beats.len()).step_by(4) {
            downbeat_idx_set.insert(i);
        }
    }

    let mut sorted_db_indices: Vec<usize> = downbeat_idx_set.into_iter().collect();
    sorted_db_indices.sort_unstable();

    // Convert consecutive downbeat anchors into BarEntry spans with beat count
    // and rounded bar-level BPM for both Gemini prompting and client snapping.
    let mut bars = Vec::with_capacity(sorted_db_indices.len());
    for k in 0..sorted_db_indices.len() {
        let beat_idx = sorted_db_indices[k];
        let next_beat_idx = if k + 1 < sorted_db_indices.len() {
            sorted_db_indices[k + 1]
        } else {
            safe_beats.len()
        };
        let start = safe_beats[beat_idx];
        let end = if k + 1 < sorted_db_indices.len() {
            safe_beats[next_beat_idx]
        } else {
            let safe_dur = if duration_sec.is_finite() && duration_sec > 0.0 {
                duration_sec
            } else {
                start + 0.5
            };
            safe_dur.max(start + 0.5)
        };
        let beat_count = next_beat_idx.saturating_sub(beat_idx).max(1);
        let avg_beat_dur = ((end - start) / beat_count as f64).max(0.15);
        let bpm = (60.0 / avg_beat_dur).round() as u32;
        bars.push(BarEntry {
            bar_index: k,
            beat_index: beat_idx,
            time: round2(start),
            end_time: round2(end),
            beat_count,
            bpm,
        });
    }

    (cleaned_downbeats, bars)
}

/// Formats a downbeat bar table as a compact text timeline for Gemini prompts,
/// annotating tempo shifts (> 12%), every 8th bar, and irregular bar lengths.
pub fn format_bar_table_for_prompt(bars: &[BarEntry]) -> String {
    if bars.is_empty() {
        return "(no bar table available)".to_string();
    }
    let mut lines = Vec::new();
    let mut last_annotated_bpm: i64 = 0;
    let mut current_line = Vec::with_capacity(8);

    for bar in bars {
        let bpm_i64 = i64::from(bar.bpm);
        let tempo_shifted = last_annotated_bpm == 0
            || ((bpm_i64 - last_annotated_bpm).abs() as f64 / last_annotated_bpm.max(1) as f64)
                > 0.12;
        let is_irregular = bar.beat_count != 4;
        let mut token = format!("B{}={:.2}s", bar.bar_index, bar.time);
        let mut tags = Vec::new();
        if tempo_shifted || bar.bar_index % 8 == 0 {
            tags.push(format!("{}bpm", bar.bpm));
            last_annotated_bpm = bpm_i64;
        }
        if is_irregular {
            tags.push(format!("{}b", bar.beat_count));
        }
        if !tags.is_empty() {
            token.push('(');
            token.push_str(&tags.join(","));
            token.push(')');
        }
        current_line.push(token);
        if current_line.len() >= 8 {
            lines.push(current_line.join(" "));
            current_line.clear();
        }
    }
    if !current_line.is_empty() {
        lines.push(current_line.join(" "));
    }
    lines.join("\n")
}

/// Resolves an integer bar index (`0..=bars.len()`) into an exact timestamp in
/// seconds.
pub fn bar_index_to_seconds(bar_index: usize, bars: &[BarEntry], duration_sec: f64) -> f64 {
    let clamped = bar_index.min(bars.len());
    if clamped >= bars.len() {
        let last_end = bars.last().map(|b| b.end_time).unwrap_or(0.0);
        let safe_dur = if duration_sec.is_finite() && duration_sec > 0.0 {
            duration_sec
        } else {
            0.0
        };
        return last_end.max(safe_dur);
    }
    bars[clamped].time
}

/// Detects and unifies mid-song 2x/0.5x BeatThis tempo octave flips.
///
/// On upbeat soul, pop, funk, and country songs around 85 - 105 BPM with
/// driving eighth-note percussion, BeatThis can track part of the track in
/// double-time (e.g. 184 BPM) and flip cleanly to half-time (92 BPM) after a
/// bridge or breakdown even though the actual song tempo never changed.
///
/// When both a steady double-time region (`>= 150 BPM`, `>= 15%` of track
/// duration) and a steady natural-tempo region (`65..=135 BPM`, `>= 15%` of
/// track duration) coexist with an octave beat-interval ratio in `[1.92, 2.08]`,
/// this helper thins the double-time runs 2:1 (preserving downbeat parity and
/// aligning fast-run downbeat phase to the slow region's dominant 4/4 phase)
/// so the entire track shares one consistent musical tempo grid before Gemini
/// maps sections.
///
/// Tracks without a clear 2:1 octave split are returned unchanged.
///
/// # Arguments
/// * `beat_times` - Raw BeatThis beat timestamps in seconds.
/// * `downbeat_times` - Raw BeatThis downbeat timestamps in seconds.
///
/// # Returns
/// `(unified_beats, unified_downbeats)` ready for `build_downbeat_bar_table`.
pub fn unify_tempo_octave_flips(
    beat_times: &[f64],
    downbeat_times: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let safe_beats = sanitize_beat_times(beat_times);
    let n = safe_beats.len();
    if n < 24 || downbeat_times.is_empty() {
        return (safe_beats, downbeat_times.to_vec());
    }

    // Estimate each beat's local smoothed beat interval over a centered 8-beat
    // window so isolated 20 ms BeatThis quantization steps do not split runs.
    let mut local_dt = vec![0.5_f64; n];
    for (i, slot) in local_dt.iter_mut().enumerate() {
        let lo = i.saturating_sub(4);
        let hi = (i + 4).min(n - 1);
        if hi > lo {
            *slot = (safe_beats[hi] - safe_beats[lo]) / (hi - lo) as f64;
        }
    }

    // Separate fast (> ~143 BPM) and slow (50..143 BPM) beat intervals and
    // measure how much total track duration each tempo regime occupies.
    let mut fast_ivs = Vec::new();
    let mut slow_ivs = Vec::new();
    let mut fast_dur = 0.0_f64;
    let mut slow_dur = 0.0_f64;
    for &dt in &local_dt {
        if dt > 0.15 && dt < 0.42 {
            fast_ivs.push(dt);
            fast_dur += dt;
        } else if (0.42..=1.20).contains(&dt) {
            slow_ivs.push(dt);
            slow_dur += dt;
        }
    }

    let total_dur = fast_dur + slow_dur;
    if fast_ivs.is_empty() || slow_ivs.is_empty() || total_dur <= 0.0 {
        return (safe_beats, downbeat_times.to_vec());
    }
    if fast_dur / total_dur < 0.15 || slow_dur / total_dur < 0.15 {
        return (safe_beats, downbeat_times.to_vec());
    }

    fast_ivs.sort_by(f64::total_cmp);
    slow_ivs.sort_by(f64::total_cmp);
    let fast_med = fast_ivs[fast_ivs.len() / 2];
    let slow_med = slow_ivs[slow_ivs.len() / 2];
    let ratio = slow_med / fast_med;
    let fast_bpm = 60.0 / fast_med;
    let slow_bpm = 60.0 / slow_med;

    // Require an unambiguous 2:1 octave split between double-time (>= 150 BPM)
    // and natural pulse (65..=135 BPM).
    if !(1.92..=2.08).contains(&ratio) || fast_bpm < 150.0 || !(65.0..=135.0).contains(&slow_bpm) {
        return (safe_beats, downbeat_times.to_vec());
    }

    // Snap raw downbeats to their closest sanitized beat index.
    let mut raw_db_set: HashSet<usize> = HashSet::new();
    for &dt in downbeat_times {
        if !dt.is_finite() || dt < 0.0 {
            continue;
        }
        let mut best_idx = 0_usize;
        let mut best_diff = f64::INFINITY;
        for (i, &bt) in safe_beats.iter().enumerate() {
            let diff = (bt - dt).abs();
            if diff < best_diff {
                best_diff = diff;
                best_idx = i;
            }
        }
        raw_db_set.insert(best_idx);
    }

    // Partition beats into contiguous fast vs slow runs using the geometric
    // mean of the two median beat intervals as the split threshold.
    let split_threshold = (fast_med * slow_med).sqrt();
    let is_fast: Vec<bool> = local_dt.iter().map(|&dt| dt < split_threshold).collect();

    // Pass 1: Build the unified beat list by keeping every 2nd beat inside each
    // fast run (>= 8 beats), choosing the beat parity that preserves the most
    // raw downbeats, while keeping slow runs verbatim.
    let mut kept_beats: Vec<f64> = Vec::with_capacity(n);
    // Track whether each kept beat came from a slow run (`None`) or a fast run
    // with its zero-based downbeat ordinal inside that run (`Some(db_ord)`).
    let mut kept_fast_db_ord: Vec<Option<usize>> = Vec::with_capacity(n);
    let mut kept_is_slow_db: Vec<bool> = Vec::with_capacity(n);

    let mut i = 0_usize;
    while i < n {
        let fast_run = is_fast[i];
        let mut j = i + 1;
        while j < n && is_fast[j] == fast_run {
            j += 1;
        }
        let run_len = j - i;
        if fast_run && run_len >= 8 {
            let mut even_hits = 0_usize;
            let mut odd_hits = 0_usize;
            for k in i..j {
                if raw_db_set.contains(&k) {
                    if (k - i).is_multiple_of(2) {
                        even_hits += 1;
                    } else {
                        odd_hits += 1;
                    }
                }
            }
            let parity = if even_hits >= odd_hits { 0 } else { 1 };
            let mut db_ord = 0_usize;
            for (offset, &beat_sec) in safe_beats[i..j].iter().enumerate() {
                if offset % 2 == parity {
                    let k = i + offset;
                    kept_beats.push(beat_sec);
                    kept_is_slow_db.push(false);
                    if raw_db_set.contains(&k) {
                        kept_fast_db_ord.push(Some(db_ord));
                        db_ord += 1;
                    } else {
                        kept_fast_db_ord.push(None);
                    }
                }
            }
        } else {
            for (offset, &beat_sec) in safe_beats[i..j].iter().enumerate() {
                let k = i + offset;
                kept_beats.push(beat_sec);
                kept_fast_db_ord.push(None);
                kept_is_slow_db.push(raw_db_set.contains(&k));
            }
        }
        i = j;
    }

    // Pass 2: Determine the slow region's dominant 4/4 downbeat phase
    // (`new_idx % 4`) so thinning fast-run downbeats 2:1 aligns seamlessly with
    // the slow region's Beat 1 phase even when a song has a pickup bar.
    let mut slow_phase_counts = [0_usize; 4];
    for (new_idx, &is_slow_db) in kept_is_slow_db.iter().enumerate() {
        if is_slow_db {
            slow_phase_counts[new_idx & 3] += 1;
        }
    }
    let dominant_slow_phase = (0..4).max_by_key(|&p| slow_phase_counts[p]).unwrap_or(0);

    let mut even_phase_matches = 0_usize;
    let mut odd_phase_matches = 0_usize;
    for (new_idx, ord_opt) in kept_fast_db_ord.iter().enumerate() {
        if let Some(ord) = ord_opt {
            if (new_idx & 3) == dominant_slow_phase {
                if ord.is_multiple_of(2) {
                    even_phase_matches += 1;
                } else {
                    odd_phase_matches += 1;
                }
            }
        }
    }
    let keep_fast_db_parity = if even_phase_matches >= odd_phase_matches {
        0
    } else {
        1
    };

    let mut kept_downbeats = Vec::new();
    for new_idx in 0..kept_beats.len() {
        if kept_is_slow_db[new_idx] {
            kept_downbeats.push(kept_beats[new_idx]);
        } else if let Some(ord) = kept_fast_db_ord[new_idx] {
            if ord % 2 == keep_fast_db_parity {
                kept_downbeats.push(kept_beats[new_idx]);
            }
        }
    }

    if kept_beats.is_empty() || kept_downbeats.is_empty() {
        return (safe_beats, downbeat_times.to_vec());
    }
    (kept_beats, kept_downbeats)
}

/// Minimum total sanitized beats required before attempting missing-beat
/// dropout healing.
const MIN_HEAL_BEATS: usize = 16;

/// Minimum number of valid rhythmic intervals (`[0.18, 1.50] s`) required to
/// estimate a reliable dominant pulse for missing-beat healing.
const MIN_VALID_HEAL_INTERVALS: usize = 12;

/// Minimum valid beat interval in seconds (`0.18 s` ~ `333 BPM`).
const VALID_INTERVAL_MIN_SEC: f64 = 0.18;

/// Maximum valid beat interval in seconds (`1.50 s` = `40 BPM`).
const VALID_INTERVAL_MAX_SEC: f64 = 1.50;

/// Hard upper duration ceiling (`2.20 s`) for a single `~2.0x` missing-beat
/// gap so ballads down to ~`55 BPM` can heal while multi-second pauses (such
/// as `2.40 s` free-time intro gaps) are never touched.
const MAX_DOUBLE_GAP_SEC: f64 = 2.20;

/// Maximum length (in consecutive `~2.0x` gaps, i.e., `16` = 8 bars) of an
/// interior half-time dropout run healed all-or-nothing.
const MAX_INTERIOR_RUN_GAPS: usize = 16;

/// Minimum length (in consecutive `~2.0x` gaps) required to heal a steady
/// trailing half-time outro run (blocks isolated ending pauses).
const MIN_TRAILING_RUN_GAPS: usize = 3;

/// Maximum length (in consecutive `~2.0x` gaps, i.e., 6 bars) of a healed
/// trailing half-time outro run.
const MAX_TRAILING_RUN_GAPS: usize = 12;

/// Maximum population coefficient of variation (`stddev / mean`) allowed on a
/// trailing half-time outro run so gradual ritardandos are never doubled.
const MAX_TRAILING_RUN_CV: f64 = 0.05;

/// Computes the exact arithmetic median of a non-empty `f64` slice (averaging
/// the two middle elements when the length is even).
///
/// # Arguments
/// * `values` - Non-empty slice of finite floating-point intervals.
///
/// # Returns
/// Exact arithmetic median.
fn median_f64(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Infers the track's dominant clean bar meter (`Some(4)` for 4/4, `Some(3)`
/// for 3/4, or `None` when ambiguous) from raw downbeat spans containing zero
/// double-length gaps.
///
/// Allows funky 4/4 tracks with Beat-3 half-bar artifacts (`count4 + count2 >=
/// 75%` and `count4 >= 35%`, matching `normalize_four_four_downbeats`) while
/// excluding true 2/4 marches.
///
/// # Arguments
/// * `safe_beats` - Sanitized ascending beat timestamps in seconds.
/// * `dts` - Inter-beat intervals (`safe_beats[i + 1] - safe_beats[i]`).
/// * `raw_db_indices` - Sorted beat indices of raw snapped downbeats.
/// * `dom_dt` - Dominant track beat interval in seconds.
///
/// # Returns
/// `Some(4)`, `Some(3)`, or `None` when fewer than 4 clean spans exist or no
/// meter dominates.
fn infer_clean_bar_meter(
    safe_beats: &[f64],
    dts: &[f64],
    raw_db_indices: &[usize],
    dom_dt: f64,
) -> Option<usize> {
    let is_double_gap =
        |d: f64| (1.75 * dom_dt..=2.25 * dom_dt).contains(&d) && d <= MAX_DOUBLE_GAP_SEC;
    let mut clean_spans = 0_usize;
    let mut clean_c2 = 0_usize;
    let mut clean_c3 = 0_usize;
    let mut clean_c4 = 0_usize;

    for pair in raw_db_indices.windows(2) {
        let (p_db, n_db) = (pair[0], pair[1]);
        if (p_db..n_db).any(|g| is_double_gap(dts[g])) {
            continue;
        }
        if safe_beats[n_db] - safe_beats[p_db] > MAX_METER_BAR_DURATION_SEC {
            continue;
        }
        clean_spans += 1;
        match n_db - p_db {
            2 => clean_c2 += 1,
            3 => clean_c3 += 1,
            4 => clean_c4 += 1,
            _ => {}
        }
    }

    if clean_spans < 4 {
        return None;
    }
    let total = clean_spans as f64;
    if (clean_c4 as f64 / total) >= 0.75
        || (clean_c4 >= clean_c3 * 2
            && ((clean_c4 + clean_c2) as f64 / total) >= 0.75
            && (clean_c4 as f64 / total) >= 0.35)
    {
        Some(4)
    } else if (clean_c3 as f64 / total) >= 0.75 {
        Some(3)
    } else {
        None
    }
}

/// Identifies beat-interval indices to bisect for isolated `~2.0x` missing
/// beats, short interior half-time runs (`<= 16` gaps), and tightly guarded
/// steady trailing half-time endings (`3..=12` gaps).
///
/// # Arguments
/// * `dts` - Inter-beat intervals in seconds (`safe_beats.len() - 1`).
/// * `raw_db_indices` - Sorted beat indices of raw snapped downbeats.
/// * `dom_dt` - Dominant track beat interval in seconds.
/// * `dom_meter` - Inferred clean bar length (`Some(4)`, `Some(3)`, or `None`).
///
/// # Returns
/// `(insert_at, healed_trailing_run)` where `insert_at` lists every interval
/// index that should receive a midpoint beat.
fn select_double_gap_runs(
    dts: &[f64],
    raw_db_indices: &[usize],
    dom_dt: f64,
    dom_meter: Option<usize>,
) -> (HashSet<usize>, bool) {
    let num_intervals = dts.len();
    let is_steady = |d: f64| (0.80 * dom_dt..=1.20 * dom_dt).contains(&d);
    let is_double_gap =
        |d: f64| (1.75 * dom_dt..=2.25 * dom_dt).contains(&d) && d <= MAX_DOUBLE_GAP_SEC;

    let mut insert_at: HashSet<usize> = HashSet::new();
    let mut healed_trailing_run = false;
    let mut i = 0_usize;

    while i < num_intervals {
        if !is_double_gap(dts[i]) {
            i += 1;
            continue;
        }
        let run_start = i;
        let mut run_end = i + 1;
        while run_end < num_intervals && is_double_gap(dts[run_end]) {
            run_end += 1;
        }
        let run_len = run_end - run_start;
        i = run_end;

        if run_len > MAX_INTERIOR_RUN_GAPS {
            continue;
        }

        // Gather up to 4 nearest steady intervals on each side of the run.
        let mut left_steady: Vec<f64> = dts[run_start.saturating_sub(8)..run_start]
            .iter()
            .copied()
            .filter(|&d| is_steady(d))
            .collect();
        if left_steady.len() > 4 {
            left_steady.drain(0..(left_steady.len() - 4));
        }

        let right_steady: Vec<f64> = dts[run_end..(run_end + 8).min(num_intervals)]
            .iter()
            .copied()
            .filter(|&d| is_steady(d))
            .take(4)
            .collect();

        // Leading gaps before the groove starts are never filled.
        if left_steady.is_empty() {
            continue;
        }

        if !right_steady.is_empty() {
            // Interior gap or short interior half-time run bracketed by steady
            // groove on both sides.
            let mut flanking = left_steady;
            flanking.extend_from_slice(&right_steady);
            let ref_dt = median_f64(&flanking);
            let in_local_band =
                (run_start..run_end).all(|k| (1.75 * ref_dt..=2.25 * ref_dt).contains(&dts[k]));
            if !in_local_band {
                continue;
            }

            if run_len == 1 {
                // Complete-bar guard: if the enclosing raw bar already has a
                // complete M-beat or 2M-beat count (for example, a held note
                // or fermata anywhere inside an already-complete bar), skip
                // insertion so we never turn an M-beat bar into an M+1 bar.
                if let Some(bar_m) = dom_meter {
                    let mut inside_complete_bar = false;
                    for pair in raw_db_indices.windows(2) {
                        let (p_db, n_db) = (pair[0], pair[1]);
                        if p_db <= run_start && run_start < n_db {
                            let span_len = n_db - p_db;
                            if span_len == bar_m || span_len == bar_m * 2 {
                                inside_complete_bar = true;
                            }
                            break;
                        }
                    }
                    if inside_complete_bar {
                        continue;
                    }
                }
            }

            for k in run_start..run_end {
                insert_at.insert(k);
            }
        } else if run_end == num_intervals
            && (MIN_TRAILING_RUN_GAPS..=MAX_TRAILING_RUN_GAPS).contains(&run_len)
            && run_start > 0
            && is_steady(dts[run_start - 1])
            && left_steady.len() >= 2
        {
            // Trailing half-time outro run: must reach the end of the track,
            // sit directly adjacent to the steady groove (no silence or
            // ritardando ramp before it), stay tightly locked to 2x ref_dt
            // with CV < 0.05, and not exhibit a slowing trend.
            let ref_dt = median_f64(&left_steady);
            let run_dts = &dts[run_start..run_end];
            let all_tight = run_dts
                .iter()
                .all(|&d| (1.80 * ref_dt..=2.20 * ref_dt).contains(&d));
            let mean = run_dts.iter().sum::<f64>() / run_dts.len() as f64;
            let var =
                run_dts.iter().map(|&d| (d - mean).powi(2)).sum::<f64>() / run_dts.len() as f64;
            let cv = if mean > 0.0 {
                var.sqrt() / mean
            } else {
                f64::INFINITY
            };
            let not_slowing = (run_dts[run_dts.len() - 1] - run_dts[0]) <= 0.15 * ref_dt;
            if all_tight && cv < MAX_TRAILING_RUN_CV && not_slowing {
                for k in run_start..run_end {
                    insert_at.insert(k);
                }
                healed_trailing_run = true;
            }
        }
    }

    (insert_at, healed_trailing_run)
}

/// Restores missed on-phase downbeats inside healed interior spans and steady
/// trailing half-time endings without ever bridging a silence or `3x+` break.
///
/// # Arguments
/// * `healed_beats` - Beat timestamps after midpoint insertion.
/// * `raw_db_indices` - Original raw downbeat beat indices before insertion.
/// * `old_to_new` - Mapping from pre-insertion beat index to post-insertion index.
/// * `insert_at` - Set of pre-insertion interval indices that received a beat.
/// * `dom_dt` - Dominant track beat interval in seconds.
/// * `dom_meter` - Inferred clean bar length (`Some(4)`, `Some(3)`, or `None`).
/// * `healed_trailing_run` - Whether a trailing half-time outro run was healed.
///
/// # Returns
/// Sorted downbeat timestamps aligned to `healed_beats`.
fn restore_missing_downbeats(
    healed_beats: &[f64],
    raw_db_indices: &[usize],
    old_to_new: &[usize],
    insert_at: &HashSet<usize>,
    dom_dt: f64,
    dom_meter: Option<usize>,
    healed_trailing_run: bool,
) -> Vec<f64> {
    let mapped_dbs: Vec<usize> = raw_db_indices.iter().map(|&idx| old_to_new[idx]).collect();
    let mut new_db_set: HashSet<usize> = mapped_dbs.iter().copied().collect();

    if let Some(bar_m) = dom_meter {
        let max_contiguous_dt = 1.50 * dom_dt;
        let is_contiguous_span = |lo: usize, hi: usize| -> bool {
            (lo..hi).all(|j| healed_beats[j + 1] - healed_beats[j] <= max_contiguous_dt)
        };

        // Fill missed on-phase Beat 1s inside healed spans whose new beat count
        // is a clean multiple of `bar_m` and contains no silence or 3x+ gap.
        for k in 0..mapped_dbs.len().saturating_sub(1) {
            let (p_old, n_old) = (raw_db_indices[k], raw_db_indices[k + 1]);
            if !(p_old..n_old).any(|g| insert_at.contains(&g)) {
                continue;
            }
            let (p_new, n_new) = (mapped_dbs[k], mapped_dbs[k + 1]);
            let span_len = n_new - p_new;
            if span_len >= 2 * bar_m
                && span_len.is_multiple_of(bar_m)
                && is_contiguous_span(p_new, n_new)
            {
                let mut pos = p_new + bar_m;
                while pos < n_new {
                    new_db_set.insert(pos);
                    pos += bar_m;
                }
            }
        }

        // Extend downbeats through a healed trailing half-time outro run using
        // the post-interior-fill downbeat list. Require `cur + 1 < len` so we
        // never stamp a trailing downbeat onto the very last beat (which would
        // create an empty 1-beat stub bar at the end of the track).
        if healed_trailing_run {
            let mut sorted_dbs: Vec<usize> = new_db_set.iter().copied().collect();
            sorted_dbs.sort_unstable();
            if sorted_dbs.len() >= 2 {
                let prev_db = sorted_dbs[sorted_dbs.len() - 2];
                let last_db = sorted_dbs[sorted_dbs.len() - 1];
                if last_db - prev_db == bar_m && is_contiguous_span(prev_db, last_db) {
                    let mut cur = last_db + bar_m;
                    while cur + 1 < healed_beats.len() && is_contiguous_span(cur - bar_m, cur) {
                        new_db_set.insert(cur);
                        cur += bar_m;
                    }
                }
            }
        }
    }

    let mut final_db_indices: Vec<usize> = new_db_set.into_iter().collect();
    final_db_indices.sort_unstable();
    final_db_indices
        .into_iter()
        .map(|idx| healed_beats[idx])
        .collect()
}

/// Heals isolated `~2.0x` dropped beats and short steady half-time dropout runs
/// (including tightly guarded steady half-time endings), and fills any missed
/// on-phase downbeats inside the healed spans.
///
/// Designed to run immediately after `unify_tempo_octave_flips` (so large
/// `>= 15%` 50/50 octave splits are thinned down to the natural pulse first)
/// and before `build_downbeat_bar_table` (leaving `build_downbeat_bar_table`
/// and `normalize_four_four_downbeats` untouched and parity-locked).
///
/// # Arguments
/// * `beat_times` - Beat timestamps in seconds (typically from
///   `unify_tempo_octave_flips`).
/// * `downbeat_times` - Downbeat timestamps in seconds aligned to `beat_times`.
///
/// # Returns
/// `(healed_beats, healed_downbeats)` ready for `build_downbeat_bar_table`.
pub fn heal_missing_octave_beats(
    beat_times: &[f64],
    downbeat_times: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let safe_beats = sanitize_beat_times(beat_times);
    if safe_beats.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Snap valid finite non-negative raw downbeats to their nearest sanitized
    // beat index so every no-op exit returns a clean, aligned pair.
    let mut raw_db_set: HashSet<usize> = HashSet::new();
    for &dt in downbeat_times {
        if !dt.is_finite() || dt < 0.0 {
            continue;
        }
        let mut best_idx = 0_usize;
        let mut best_diff = f64::INFINITY;
        for (i, &bt) in safe_beats.iter().enumerate() {
            let diff = (bt - dt).abs();
            if diff < best_diff {
                best_diff = diff;
                best_idx = i;
            }
        }
        raw_db_set.insert(best_idx);
    }
    let mut raw_db_indices: Vec<usize> = raw_db_set.into_iter().collect();
    raw_db_indices.sort_unstable();
    let snapped_downbeats: Vec<f64> = raw_db_indices.iter().map(|&idx| safe_beats[idx]).collect();

    if safe_beats.len() < MIN_HEAL_BEATS {
        return (safe_beats, snapped_downbeats);
    }

    let num_intervals = safe_beats.len() - 1;
    let dts: Vec<f64> = (0..num_intervals)
        .map(|i| safe_beats[i + 1] - safe_beats[i])
        .collect();

    // Estimate the dominant rhythmic pulse and verify octave-grid steadiness.
    let valid_ivs: Vec<f64> = dts
        .iter()
        .copied()
        .filter(|&d| (VALID_INTERVAL_MIN_SEC..=VALID_INTERVAL_MAX_SEC).contains(&d))
        .collect();
    if valid_ivs.len() < MIN_VALID_HEAL_INTERVALS {
        return (safe_beats, snapped_downbeats);
    }

    let dom_dt = median_f64(&valid_ivs);
    let count_1x = valid_ivs
        .iter()
        .filter(|&&d| (0.80 * dom_dt..=1.20 * dom_dt).contains(&d))
        .count();
    let count_2x = valid_ivs
        .iter()
        .filter(|&&d| (1.75 * dom_dt..=2.25 * dom_dt).contains(&d))
        .count();
    let valid_len_f = valid_ivs.len() as f64;
    let frac_1x = count_1x as f64 / valid_len_f;
    let frac_2x = count_2x as f64 / valid_len_f;
    if frac_1x < 0.50 || (frac_1x + frac_2x) < 0.80 {
        return (safe_beats, snapped_downbeats);
    }

    let dom_meter = infer_clean_bar_meter(&safe_beats, &dts, &raw_db_indices, dom_dt);
    let (insert_at, healed_trailing_run) =
        select_double_gap_runs(&dts, &raw_db_indices, dom_dt, dom_meter);

    if insert_at.is_empty() {
        return (safe_beats, snapped_downbeats);
    }

    // Single left-to-right pass inserting exact 4-decimal midpoints while
    // mapping every original beat index to its new position.
    let mut healed_beats = Vec::with_capacity(safe_beats.len() + insert_at.len());
    let mut old_to_new = vec![0_usize; safe_beats.len()];
    for idx in 0..safe_beats.len() {
        old_to_new[idx] = healed_beats.len();
        healed_beats.push(safe_beats[idx]);
        if insert_at.contains(&idx) {
            let mid = round4(0.5 * (safe_beats[idx] + safe_beats[idx + 1]));
            if mid > safe_beats[idx] && mid < safe_beats[idx + 1] {
                healed_beats.push(mid);
            }
        }
    }

    let healed_downbeats = restore_missing_downbeats(
        &healed_beats,
        &raw_db_indices,
        &old_to_new,
        &insert_at,
        dom_dt,
        dom_meter,
        healed_trailing_run,
    );

    (healed_beats, healed_downbeats)
}

/// Runs the complete beat-grid conditioning sequence prior to bar-table
/// construction: first unifies large `>= 15%` mid-song 2:1 tempo octave splits
/// (`unify_tempo_octave_flips`), then heals remaining isolated `~2.0x` missing
/// beats and short half-time dropout runs (`heal_missing_octave_beats`).
///
/// Exposed as a single cohesive entry point so callers such as `jobs.rs` do
/// not need to manage internal pass ordering while `build_downbeat_bar_table`
/// stays parity-locked with browser fixtures.
///
/// # Arguments
/// * `beat_times` - Post-processed BeatThis beat timestamps in seconds.
/// * `downbeat_times` - Post-processed BeatThis downbeat timestamps in seconds.
///
/// # Returns
/// `(conditioned_beats, conditioned_downbeats)` ready for
/// `build_downbeat_bar_table`.
pub fn condition_beat_grid(beat_times: &[f64], downbeat_times: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (unified_beats, unified_downbeats) = unify_tempo_octave_flips(beat_times, downbeat_times);
    heal_missing_octave_beats(&unified_beats, &unified_downbeats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unify_tempo_octave_flips_halves_double_time_first_half() {
        // First 40s at 184 BPM (~0.326s/beat, 128 beats = 32 fast bars), then
        // 40s at 92 BPM (~0.652s/beat, 64 beats = 16 true bars).
        let mut beats = Vec::new();
        let mut downbeats = Vec::new();
        let mut t = 0.4_f64;
        for i in 0..128 {
            beats.push((t * 10000.0).round() / 10000.0);
            if i % 4 == 0 {
                downbeats.push((t * 10000.0).round() / 10000.0);
            }
            t += 0.326;
        }
        for i in 0..64 {
            beats.push((t * 10000.0).round() / 10000.0);
            if i % 4 == 0 {
                downbeats.push((t * 10000.0).round() / 10000.0);
            }
            t += 0.652;
        }

        let (u_beats, u_dbs) = unify_tempo_octave_flips(&beats, &downbeats);
        assert_eq!(u_beats.len(), 64 + 64);
        let (_cleaned, bars) = build_downbeat_bar_table(&u_beats, &u_dbs, t);
        assert_eq!(bars.len(), 32);
        for bar in &bars {
            assert!(
                (88..=96).contains(&bar.bpm),
                "expected ~92 bpm, got {}",
                bar.bpm
            );
        }
    }

    #[test]
    fn unify_tempo_octave_flips_preserves_steady_tracks() {
        let beats: Vec<f64> = (0..80).map(|i| i as f64 * 0.5).collect();
        let downbeats: Vec<f64> = (0..80).step_by(4).map(|i| i as f64 * 0.5).collect();
        let (u_beats, u_dbs) = unify_tempo_octave_flips(&beats, &downbeats);
        assert_eq!(u_beats, beats);
        assert_eq!(u_dbs, downbeats);
    }

    #[test]
    fn heal_missing_octave_beats_repairs_isolated_dropouts_and_missed_beat_one() {
        // 16 bars of 4/4 at 166.7 BPM (0.36 s/beat), dropping Beat 3 of bar 5
        // AND dropping Beat 1 of bar 9 (so bar 8..9 becomes an 8-beat gap with
        // no raw Beat-3 half-bar artifacts).
        let full_beats: Vec<f64> = (0..64).map(|i| round4(0.5 + i as f64 * 0.36)).collect();
        let drop_indices = [22_usize, 36_usize];
        let beats: Vec<f64> = full_beats
            .iter()
            .enumerate()
            .filter(|(i, _)| !drop_indices.contains(i))
            .map(|(_, &t)| t)
            .collect();
        let downbeats: Vec<f64> = (0..64)
            .step_by(4)
            .filter(|i| !drop_indices.contains(i))
            .map(|i| full_beats[i])
            .collect();

        let (healed_beats, healed_dbs) = heal_missing_octave_beats(&beats, &downbeats);
        assert_eq!(healed_beats.len(), 64, "both dropped beats must be healed");
        assert_eq!(
            healed_dbs.len(),
            16,
            "missed Beat 1 at bar 9 must be explicitly restored"
        );
        assert!(healed_dbs.contains(&full_beats[36]));
    }

    #[test]
    fn heal_missing_octave_beats_repairs_short_interior_and_trailing_halftime_runs() {
        // 20 bars of 4/4 at 230 BPM (0.26 s/beat):
        // - Drop every other beat during bars 6..7 (4 gaps = 2 bars interior).
        // - Drop every other beat during the final 2 bars (bars 18..19, 4 gaps
        //   trailing).
        let full_beats: Vec<f64> = (0..80).map(|i| round4(0.4 + i as f64 * 0.26)).collect();
        let mut beats = Vec::new();
        let mut downbeats = Vec::new();
        for (i, &t) in full_beats.iter().enumerate() {
            let in_interior_drop = (24..32).contains(&i) && i % 2 == 1;
            let in_trailing_drop = (72..80).contains(&i) && i % 2 == 1;
            if in_interior_drop || in_trailing_drop {
                continue;
            }
            beats.push(t);
            // Emit raw downbeats on normal bars, skipping Bar 7 (28) and Bar 19
            // (76) to verify interior + trailing downbeat restoration.
            if i % 4 == 0 && i != 28 && i != 76 {
                downbeats.push(t);
            }
        }
        // Append the final downbeat-aligned endpoint so trailing gaps span 4
        // full 2x intervals cleanly to the end of the track.
        let end_t = round4(0.4 + 80.0 * 0.26);
        beats.push(end_t);

        let (healed_beats, healed_dbs) = heal_missing_octave_beats(&beats, &downbeats);
        assert_eq!(healed_beats.len(), 81);
        assert!(healed_dbs.contains(&full_beats[28]));
        assert!(healed_dbs.contains(&full_beats[76]));
    }

    #[test]
    fn heal_missing_octave_beats_rejects_ritardando_fermata_and_3x_gaps() {
        // 1. Gradual ritardando at end of song must NOT be doubled even though
        //    its final 3 intervals fall inside [1.80, 2.20] * dom_dt.
        let mut rit_beats = Vec::new();
        let mut t = 0.5_f64;
        for _ in 0..40 {
            rit_beats.push(round4(t));
            t += 0.50;
        }
        for step in [0.58, 0.68, 0.78, 0.90, 0.98, 1.05] {
            rit_beats.push(round4(t));
            t += step;
        }
        rit_beats.push(round4(t));
        let rit_dbs: Vec<f64> = rit_beats.iter().step_by(4).copied().collect();
        let (hb_rit, _) = heal_missing_octave_beats(&rit_beats, &rit_dbs);
        assert_eq!(
            hb_rit.len(),
            rit_beats.len(),
            "ritardando must not be healed"
        );

        // 2. Bar-end fermata (1.0 s breath right after Beat 4 of a complete
        //    4-beat bar) and a 3x (1.5 s) break must NOT be filled.
        let mut fermata_beats = Vec::new();
        let mut fermata_dbs = Vec::new();
        let mut ft = 0.5_f64;
        for i in 0..48 {
            fermata_beats.push(round4(ft));
            if i % 4 == 0 {
                fermata_dbs.push(round4(ft));
            }
            if i == 15 {
                // Breath right after Beat 4 of bar 3 (bar length is already 4).
                ft += 1.00;
            } else if i == 31 {
                // 3x gap (2 missing beats) - intentionally untouched.
                ft += 1.50;
            } else {
                ft += 0.50;
            }
        }
        let (hb_ferm, _) = heal_missing_octave_beats(&fermata_beats, &fermata_dbs);
        assert_eq!(
            hb_ferm.len(),
            fermata_beats.len(),
            "bar-end fermata and 3x gap must not be interpolated"
        );
    }

    #[test]
    fn heal_missing_octave_beats_handles_edge_inputs_without_panicking() {
        // Empty beats with non-empty downbeats, all-NaN beats, short inputs.
        assert_eq!(
            heal_missing_octave_beats(&[], &[1.0, 2.0]),
            (vec![], vec![])
        );
        assert_eq!(
            heal_missing_octave_beats(&[f64::NAN, -1.0, f64::INFINITY], &[1.0]),
            (vec![], vec![])
        );
        let short = vec![0.5, 1.0, 1.5, 2.0];
        let (hb, hd) = heal_missing_octave_beats(&short, &[0.5]);
        assert_eq!(hb, short);
        assert_eq!(hd, vec![0.5]);
    }

    #[test]
    fn condition_beat_grid_leaves_sledgehammer_and_stay_with_me_fixtures_safe() {
        #[derive(Deserialize)]
        struct Fix {
            duration_sec: f64,
            beats: Vec<f64>,
            downbeats: Vec<f64>,
        }
        let fixtures_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures");

        // Sledgehammer: free-time intro gaps (2.40s / 5.96s / 7.48s) must not
        // gain any synthetic beats.
        let sh: Fix = serde_json::from_str(
            &std::fs::read_to_string(fixtures_dir.join("sledgehammer_bars.json")).unwrap(),
        )
        .unwrap();
        let (sh_beats, _) = condition_beat_grid(&sh.beats, &sh.downbeats);
        assert_eq!(sh_beats.len(), sh.beats.len());

        // Stay With Me: 50/50 171<->88 BPM split must unify cleanly down to
        // natural ~88 BPM, heal the genuine interior dropped Beat 2 at 202.83s
        // (turning the 3-beat 202.16..204.84 bar into a proper 4-beat bar),
        // and leave the isolated trailing outro pause (270.86..272.20s) empty.
        let swm: Fix = serde_json::from_str(
            &std::fs::read_to_string(fixtures_dir.join("stay_with_me_bars.json")).unwrap(),
        )
        .unwrap();
        let (u_beats, u_dbs) = unify_tempo_octave_flips(&swm.beats, &swm.downbeats);
        let (c_beats, c_dbs) = condition_beat_grid(&swm.beats, &swm.downbeats);
        assert_eq!(
            c_beats.len(),
            u_beats.len() + 1,
            "only the genuine dropped Beat 2 at 202.83s should be healed"
        );
        assert!(
            c_beats.contains(&202.83),
            "dropped Beat 2 midpoint at 202.83s should be restored"
        );
        assert!(
            !c_beats.iter().any(|&t| (270.9..272.1).contains(&t)),
            "isolated trailing outro pause at 270.86..272.20s must not be filled"
        );
        let (_cleaned, bars) = build_downbeat_bar_table(&c_beats, &c_dbs, swm.duration_sec);
        assert!(!bars.is_empty());
        assert_eq!(c_dbs.len(), u_dbs.len());
    }

    #[test]
    fn heal_missing_octave_beats_supports_three_four_waltz_and_guards_midbar_complete_bar() {
        // 16 bars of 3/4 waltz (48 beats, 0.50 s/beat) dropping Beat 1 of Bar 8
        // (index 24) and Beat 2 of Bar 11 (index 34). Both beats AND Beat 1 of
        // Bar 8 must be restored using dom_meter = Some(3).
        let full: Vec<f64> = (0..48).map(|i| round4(0.4 + i as f64 * 0.50)).collect();
        let drops = [24_usize, 34_usize];
        let beats: Vec<f64> = full
            .iter()
            .enumerate()
            .filter(|(i, _)| !drops.contains(i))
            .map(|(_, &t)| t)
            .collect();
        let dbs: Vec<f64> = (0..48)
            .step_by(3)
            .filter(|i| !drops.contains(i))
            .map(|i| full[i])
            .collect();
        let (hb, hd) = heal_missing_octave_beats(&beats, &dbs);
        assert_eq!(hb.len(), 48);
        assert_eq!(hd.len(), 16);
        assert!(hd.contains(&full[24]));

        // Mid-bar fermata inside an already-complete 4-beat bar (gap between
        // Beat 2 and Beat 3, NOT the bar end) must NOT be filled into a 5-beat bar.
        let mut mid_beats = Vec::new();
        let mut mid_dbs = Vec::new();
        let mut t = 0.5_f64;
        for i in 0..48 {
            mid_beats.push(round4(t));
            if i % 4 == 0 {
                mid_dbs.push(round4(t));
            }
            t += if i == 17 { 1.00 } else { 0.50 };
        }
        let (hb_mid, _) = heal_missing_octave_beats(&mid_beats, &mid_dbs);
        assert_eq!(
            hb_mid.len(),
            mid_beats.len(),
            "mid-bar fermata inside an already-complete bar must not create a 5-beat bar"
        );
    }

    #[test]
    fn heal_missing_octave_beats_rejects_long_slow_section_leading_intro_rubato_and_slowing_outros()
    {
        // 1. Interior slow section longer than 16 gaps (18 gaps) stays untouched.
        let mut long_beats = Vec::new();
        let mut t = 0.5_f64;
        for i in 0..100 {
            long_beats.push(round4(t));
            t += if (40..58).contains(&i) { 1.00 } else { 0.50 };
        }
        let long_dbs: Vec<f64> = long_beats.iter().step_by(4).copied().collect();
        assert_eq!(
            heal_missing_octave_beats(&long_beats, &long_dbs).0.len(),
            long_beats.len()
        );

        // 2. Leading half-time intro (no steady beats to the left) stays untouched.
        let mut lead_beats = Vec::new();
        t = 0.5_f64;
        for i in 0..48 {
            lead_beats.push(round4(t));
            t += if i < 4 { 1.00 } else { 0.50 };
        }
        let lead_dbs: Vec<f64> = lead_beats.iter().step_by(4).copied().collect();
        assert_eq!(
            heal_missing_octave_beats(&lead_beats, &lead_dbs).0.len(),
            lead_beats.len()
        );

        // 3. Rubato track (intervals spread 0.40..0.90 s) fails steadiness gate.
        let mut rubato_beats = Vec::new();
        t = 0.5_f64;
        for i in 0..48 {
            rubato_beats.push(round4(t));
            t += 0.40 + ((i % 7) as f64) * 0.08;
        }
        let rubato_dbs: Vec<f64> = rubato_beats.iter().step_by(4).copied().collect();
        assert_eq!(
            heal_missing_octave_beats(&rubato_beats, &rubato_dbs)
                .0
                .len(),
            rubato_beats.len()
        );

        // 4. Directly adjacent trailing run that slows down monotonically
        //    (passing adjacency and tight 1.80..2.20 band, blocked by CV /
        //    not_slowing) must NOT be healed.
        let mut slow_outro = Vec::new();
        t = 0.5_f64;
        for _ in 0..40 {
            slow_outro.push(round4(t));
            t += 0.50;
        }
        for step in [0.91, 0.96, 1.02, 1.08] {
            slow_outro.push(round4(t));
            t += step;
        }
        slow_outro.push(round4(t));
        let slow_dbs: Vec<f64> = slow_outro.iter().step_by(4).copied().collect();
        assert_eq!(
            heal_missing_octave_beats(&slow_outro, &slow_dbs).0.len(),
            slow_outro.len(),
            "slowing trailing outro must be rejected by CV / slowing trend guards"
        );

        // 5. Trailing healed run must NOT place a downbeat on the very last beat
        //    (avoiding a 1-beat stub bar).
        let full: Vec<f64> = (0..81).map(|i| round4(0.4 + i as f64 * 0.26)).collect();
        let mut stub_beats = Vec::new();
        let mut stub_dbs = Vec::new();
        for (i, &bt) in full.iter().enumerate() {
            if (72..80).contains(&i) && i % 2 == 1 {
                continue;
            }
            stub_beats.push(bt);
            if i % 4 == 0 && i < 76 {
                stub_dbs.push(bt);
            }
        }
        let (hb_stub, hd_stub) = heal_missing_octave_beats(&stub_beats, &stub_dbs);
        assert_eq!(hb_stub.len(), 81);
        assert!(hd_stub.contains(&full[76]));
        assert!(
            !hd_stub.contains(&full[80]),
            "final beat must not receive a stub trailing downbeat"
        );
    }
}
