//! Viterbi 4/4 downbeat normalization, tempo octave-flip unification, and
//! canonical bar-table builder for Gemini section mapping.
//!
//! Parity against validated reference fixtures is enforced by
//! `tests/bars_parity.rs` so the `B0..B(N-1)` timeline sent to Gemini matches
//! browser section snapping with zero floating-point drift.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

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
}
