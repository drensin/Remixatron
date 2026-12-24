/**
 * @fileoverview Core section-to-downbeat alignment, acoustic boundary
 * refinement, phrase-locked jump graph construction, and next-beat scheduling
 * logic for Remixatron V4.
 *
 * This module has zero browser DOM dependencies so it can run identically in
 * the browser main thread, a Web Worker, or Node.js unit tests.
 */

/**
 * Consumer-friendly Remix Variety presets mapped to `buildPhrasePool` cutoffs:
 * - `infrequent` (0.15 <= 0.20): triggers `LONG_PHRASE_AMOUNTS`
 * - `balanced`   (0.35 in (0.20, 0.70)): triggers `BASE_PHRASE_AMOUNTS`
 * - `often`      (0.75 >= 0.70): triggers `SHORT_PHRASE_AMOUNTS`
 * @const {!Object<string, number>}
 */
export const REMIX_VARIETY_PRESETS = Object.freeze({
  infrequent: 0.15,
  balanced: 0.35,
  often: 0.75,
});

/** Default color palette assigned when sections do not specify colors. */
const SECTION_PALETTE = [
  '#38bdf8',
  '#34d399',
  '#f59e0b',
  '#a855f7',
  '#fb7185',
  '#22d3ee',
  '#facc15',
  '#818cf8',
];

/**
 * Finds the nearest timestamp in a sorted ascending array via linear scan.
 *
 * @param {!Array<number>} sortedTimes Sorted array of candidate times.
 * @param {number} target Target timestamp in seconds.
 * @return {number} Closest value from `sortedTimes`, or `target` if empty.
 */
function findNearestTime(sortedTimes, target) {
  if (sortedTimes.length === 0) {
    return target;
  }
  let bestTime = sortedTimes[0];
  let bestDiff = Math.abs(bestTime - target);
  for (let i = 1; i < sortedTimes.length; i++) {
    const diff = Math.abs(sortedTimes[i] - target);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestTime = sortedTimes[i];
    }
  }
  return bestTime;
}

/** Maximum allowed tempo ratio between source and destination jump beats. */
const MAX_JUMP_TEMPO_RATIO = 1.15;

/** Minimum fraction of song length before a played beat may be jumped to. */
export const MIN_RECENCY_THRESHOLD = 0.25;

/** Relaxed recency threshold used during sparsity-aware Soft Panic mode. */
export const PANIC_RECENCY_THRESHOLD = 0.05;

/** Base musical phrase ladder (in beats) ported from Remixatron Rust. */
const BASE_PHRASE_AMOUNTS = [16, 24, 32, 48, 64, 72, 96, 128];

/** Short phrase ladder used when user requests high jump frequency (>= 0.7). */
const SHORT_PHRASE_AMOUNTS = [8, 12, 16, 24];

/** Long phrase ladder used when user requests low jump frequency (<= 0.2). */
const LONG_PHRASE_AMOUNTS = [32, 48, 64, 72, 96];

/**
 * Detects the true loudness fade-out cutoff timestamp from mono PCM audio.
 *
 * Mirrors Remixatron Rust's RMS fade-out scanner: skips tracks under 60s or
 * with <= 32 beats, computes median beat RMS, sets the quiet threshold to
 * `max(0.4 * medianRms, 0.05)`, and walks backward to find the last loud beat.
 * Returns `beats[i].start` when truncated (so `beats[idx].start > horizon`
 * excludes the first faded beat `i + 1`) or `durationSec` if no fade is found.
 *
 * @param {!Array<{start: number, end: number}>} beats Enriched beat objects.
 * @param {?ArrayLike<number>} channelData Mono audio samples in [-1, 1].
 * @param {number} sampleRate Sample rate of `channelData` in Hertz.
 * @param {number} durationSec Total audio duration in seconds.
 * @return {number} Safe fade-out horizon timestamp in seconds.
 */
export function detectFadeOutTime(beats, channelData, sampleRate, durationSec) {
  const safeDur = Number.isFinite(durationSec) ? Math.max(0, durationSec) : 0;
  if (!Array.isArray(beats) || safeDur < 60.0 || beats.length <= 32) {
    return safeDur;
  }
  if (!channelData || !channelData.length ||
      !Number.isFinite(sampleRate) || sampleRate <= 0) {
    return Math.max(0, safeDur - 6.0);
  }

  const totalSamples = channelData.length;
  const rmsValues = new Float32Array(beats.length);
  for (let b = 0; b < beats.length; b++) {
    const startIdx = Math.max(0, Math.floor(beats[b].start * sampleRate));
    const endIdx = Math.min(
        totalSamples, Math.floor(beats[b].end * sampleRate));
    if (endIdx <= startIdx) {
      rmsValues[b] = 0;
      continue;
    }
    // Subsample every 4th sample for fast browser computation.
    let sumSq = 0;
    let count = 0;
    for (let i = startIdx; i < endIdx; i += 4) {
      const val = channelData[i];
      sumSq += val * val;
      count += 1;
    }
    rmsValues[b] = count > 0 ? Math.sqrt(sumSq / count) : 0;
  }

  const sortedRms = Array.from(rmsValues).sort((a, b) => a - b);
  const medianRms = sortedRms[Math.floor(sortedRms.length / 2)] || 0;
  const fadeThreshold = Math.max(0.4 * medianRms, 0.05);

  let lastLoudIdx = -1;
  for (let i = beats.length - 1; i >= 0; i--) {
    if (rmsValues[i] > fadeThreshold) {
      lastLoudIdx = i;
      break;
    }
  }

  // Guard against ultra-quiet mastering or deleting almost the whole track.
  if (lastLoudIdx === -1 || lastLoudIdx + 1 < 32) {
    return safeDur;
  }
  if (lastLoudIdx === beats.length - 1) {
    return safeDur;
  }
  return beats[lastLoudIdx].start;
}

/** Maximum beat-interval gap (seconds) before resetting 4/4 phase DP. */
const DOWNBEAT_GAP_RESET_SEC = 2.5;

/** Maximum bar-gap duration (seconds) counted in dominant-meter statistics. */
const MAX_METER_BAR_DURATION_SEC = 6.0;

/** Viterbi cost for switching active 4/4 downbeat phase mid-segment. */
const FOUR_FOUR_PHASE_SWITCH_COST = 8.0;

/**
 * Sanitizes beat timestamps by keeping finite non-negative numbers, sorting
 * ascending, and deduplicating identical timestamps so downbeat phase indices
 * and timestamp-to-index maps remain strictly 1:1.
 *
 * @param {!Array<number>} beatTimes Raw beat timestamps in seconds.
 * @return {!Array<number>} Clean strictly increasing beat timestamps.
 */
function sanitizeBeatTimes(beatTimes) {
  if (!Array.isArray(beatTimes) || beatTimes.length === 0) {
    return [];
  }
  const sorted = beatTimes
      .filter((t) => Number.isFinite(t) && t >= 0)
      .sort((a, b) => a - b);
  if (sorted.length <= 1) {
    return sorted;
  }
  const unique = [sorted[0]];
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i] > unique[unique.length - 1]) {
      unique.push(sorted[i]);
    }
  }
  return unique;
}

/**
 * Cleans spurious half-bar (Beat 3) downbeats from 4/4 tracks via Viterbi DP.
 *
 * On syncopated or funky 4/4 songs (e.g. heavy snare backbeats on Beat 3),
 * BeatThis frequently marks Beat 3 as an extra downbeat or briefly flips phase
 * to Beat 3 for 2-3 bars. This helper detects when a track is overwhelmingly
 * 4/4 with spurious 1- or 2-beat half-bars and tracks the active `beatIdx % 4`
 * phase across contiguous non-silence segments.
 *
 * Non-4/4 tracks (3/4 waltzes, 2/4 marches, 5/4, 7/8), tracks with fewer than
 * 16 beats or 4 downbeats, and tracks with zero short-bar artifacts are
 * returned unchanged (snapped to nearest beat timestamps).
 *
 * @param {!Array<number>} beatTimes Sorted beat timestamps in seconds.
 * @param {!Array<number>} downbeatTimes Raw downbeat timestamps in seconds.
 * @return {!Array<number>} Cleaned sorted downbeat timestamps (exact beat
 *     elements from `beatTimes`).
 */
export function normalizeFourFourDownbeats(beatTimes, downbeatTimes) {
  const safeBeats = sanitizeBeatTimes(beatTimes);
  if (safeBeats.length === 0 || !Array.isArray(downbeatTimes) ||
      downbeatTimes.length === 0) {
    return [];
  }

  // Snap every finite non-negative raw downbeat to its closest beat index and
  // deduplicate.
  const rawDbIdxSet = new Set();
  for (const dt of downbeatTimes) {
    if (!Number.isFinite(dt) || dt < 0) {
      continue;
    }
    let bestIdx = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < safeBeats.length; i++) {
      const diff = Math.abs(safeBeats[i] - dt);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestIdx = i;
      }
    }
    rawDbIdxSet.add(bestIdx);
  }
  const rawDbIndices = Array.from(rawDbIdxSet).sort((a, b) => a - b);
  const rawSnapped = rawDbIndices.map((idx) => safeBeats[idx]);

  if (safeBeats.length < 16 || rawDbIndices.length < 4) {
    return rawSnapped;
  }

  // Partition beats into contiguous segments wherever a silence/intro gap
  // exceeds 2.5 seconds so ambient intros cannot pollute meter statistics or
  // main-groove phase tracking.
  const n = safeBeats.length;
  const segmentId = new Int32Array(n);
  let curSeg = 0;
  for (let i = 1; i < n; i++) {
    if (safeBeats[i] - safeBeats[i - 1] > DOWNBEAT_GAP_RESET_SEC) {
      curSeg += 1;
    }
    segmentId[i] = curSeg;
  }

  // Gather consecutive bar-length statistics strictly within contiguous
  // non-silence segments.
  let count1 = 0;
  let count2 = 0;
  let count3 = 0;
  let count4 = 0;
  let totalGaps = 0;
  for (let k = 1; k < rawDbIndices.length; k++) {
    const prevIdx = rawDbIndices[k - 1];
    const curIdx = rawDbIndices[k];
    if (segmentId[curIdx] !== segmentId[prevIdx]) {
      continue;
    }
    const gap = curIdx - prevIdx;
    const dur = safeBeats[curIdx] - safeBeats[prevIdx];
    if (gap <= 0 || gap > 8 || dur > MAX_METER_BAR_DURATION_SEC) {
      continue;
    }
    totalGaps += 1;
    if (gap === 1) {
      count1 += 1;
    } else if (gap === 2) {
      count2 += 1;
    } else if (gap === 3) {
      count3 += 1;
    } else if (gap === 4) {
      count4 += 1;
    }
  }

  // Five-part meter guard: engage only when 4/4 clearly dominates and short
  // half-bar artifacts exist (protecting 3/4, 2/4 marches, 5/4, and clean 4/4).
  const isDominantFourFour = count4 >= 4 &&
      count4 >= count3 * 2 &&
      (count2 + count1) > 0 &&
      totalGaps > 0 &&
      (count4 + count2) / totalGaps >= 0.70 &&
      count4 / totalGaps >= 0.25;
  if (!isDominantFourFour) {
    return rawSnapped;
  }

  // Run a 4-state Viterbi DP tracking active downbeat phase `p = beatIdx % 4`.
  // Costs absorb temporary 3-4 bar Beat-3 flips while cleanly following real
  // mid-song 2/4 turnaround bars that persist for 5+ bars on the new phase.
  const backptr = new Int8Array(n * 4);
  let prevCost = new Float64Array(4);
  let nextCost = new Float64Array(4);

  for (let i = 0; i < n; i++) {
    const isDb = rawDbIdxSet.has(i);
    const mod = i & 3;
    const sameSegment = i > 0 && segmentId[i] === segmentId[i - 1];

    for (let p = 0; p < 4; p++) {
      let emit = 0.0;
      if (isDb) {
        if (mod === p) {
          emit = 0.0;
        } else if (mod === ((p + 2) & 3)) {
          emit = 1.0;
        } else {
          emit = 1.6;
        }
      } else if (mod === p) {
        emit = 0.65;
      }

      if (i === 0) {
        nextCost[p] = emit;
        backptr[p] = p;
        continue;
      }

      let bestPrev = 0;
      let bestVal = Infinity;
      for (let prevP = 0; prevP < 4; prevP++) {
        const trans = (!sameSegment || prevP === p) ?
            0.0 :
            FOUR_FOUR_PHASE_SWITCH_COST;
        const cand = prevCost[prevP] + trans + emit;
        if (cand < bestVal) {
          bestVal = cand;
          bestPrev = prevP;
        }
      }
      nextCost[p] = bestVal;
      backptr[i * 4 + p] = bestPrev;
    }

    const tmp = prevCost;
    prevCost = nextCost;
    nextCost = tmp;
  }

  // Backtrack the lowest-cost 4/4 phase sequence.
  const bestPhase = new Int8Array(n);
  let endPhase = 0;
  for (let p = 1; p < 4; p++) {
    if (prevCost[p] < prevCost[endPhase]) {
      endPhase = p;
    }
  }
  bestPhase[n - 1] = endPhase;
  for (let i = n - 1; i > 0; i--) {
    bestPhase[i - 1] = backptr[i * 4 + bestPhase[i]];
  }

  // Precompute nearest bracketing raw downbeats strictly within the same
  // contiguous segment so we never invent downbeats in leading intros,
  // trailing fade-outs, or across silence gaps.
  const prevRawInSeg = new Int32Array(n).fill(-1);
  const nextRawInSeg = new Int32Array(n).fill(-1);
  let lastRaw = -1;
  for (let i = 0; i < n; i++) {
    if (i > 0 && segmentId[i] !== segmentId[i - 1]) {
      lastRaw = -1;
    }
    prevRawInSeg[i] = lastRaw;
    if (rawDbIdxSet.has(i)) {
      lastRaw = i;
    }
  }
  let upcomingRaw = -1;
  for (let i = n - 1; i >= 0; i--) {
    if (i + 1 < n && segmentId[i] !== segmentId[i + 1]) {
      upcomingRaw = -1;
    }
    nextRawInSeg[i] = upcomingRaw;
    if (rawDbIdxSet.has(i)) {
      upcomingRaw = i;
    }
  }

  // Emit on-phase raw downbeats plus bracketed on-phase gap fills (<= 4 beats
  // from a raw downbeat in the same segment) to heal temporary Beat-3 flips.
  const cleaned = [];
  for (let i = 0; i < n; i++) {
    if ((i & 3) !== bestPhase[i]) {
      continue;
    }
    if (rawDbIdxSet.has(i)) {
      cleaned.push(safeBeats[i]);
      continue;
    }
    const prevRaw = prevRawInSeg[i];
    const nextRaw = nextRawInSeg[i];
    if (prevRaw !== -1 && nextRaw !== -1 &&
        Math.min(i - prevRaw, nextRaw - i) <= 4) {
      cleaned.push(safeBeats[i]);
    }
  }

  return cleaned.length > 0 ? cleaned : rawSnapped;
}

/**
 * Infers a canonical section group name (e.g. `chorus`, `verse`, `solo`) from
 * an explicit `sectionType` or by stripping trailing occurrence numbers.
 *
 * @param {string} id Section identifier (e.g. `chorus_2`).
 * @param {string} label Human-readable section label (e.g. `Chorus 2`).
 * @param {string=} explicitType Optional explicit `sectionType` from Gemini.
 * @return {string} Normalized lowercase group type.
 */
export function inferSectionType(id, label, explicitType = '') {
  const source = String(explicitType || id || label || 'section')
      .trim()
      .toLowerCase();
  // Always strip trailing separators and occurrence numbers even when an
  // explicit `sectionType` was provided (e.g. "verse_1" -> "verse",
  // "chorus 2" -> "chorus") so numbered labels never break twin matching.
  const stripped = source
      .replace(/[\s_-]+(?:part[\s_-]*)?\d+[a-z]?$/i, '')
      .replace(/\s+/g, '_')
      .replace(/[^a-z0-9_]/g, '');
  return stripped || source.replace(/\s+/g, '_');
}

/**
 * Normalizes raw section definitions into non-overlapping sorted spans.
 *
 * Handles unsorted input, out-of-bounds times, empty spans, overlaps, and
 * uncovered gaps so every beat in the track always resolves to a valid section.
 *
 * @param {!Array<!Object>} rawSections Unnormalized section specs from Gemini
 *     or preset JSON.
 * @param {number} durationSec Total audio duration in seconds.
 * @return {!Array<!Object>} Clean, contiguous, sorted section descriptors.
 */
export function normalizeSections(rawSections, durationSec) {
  const safeDuration = Math.max(0.0, Number(durationSec) || 0.0);
  if (!Array.isArray(rawSections) || rawSections.length === 0) {
    return [{
      id: 'song_body',
      label: 'Full Track',
      sectionType: 'song_body',
      harmonicGroup: 'song_body',
      isCyclicVamp: true,
      barAnchored: false,
      startCue: '',
      start: 0.0,
      end: safeDuration,
      color: SECTION_PALETTE[0],
      jumpTo: ['song_body'],
      noJumpOut: false,
      noJumpIn: false,
    }];
  }

  // Filter, clamp, and clone valid section objects before sorting.
  const cleaned = [];
  for (let i = 0; i < rawSections.length; i++) {
    const item = rawSections[i];
    if (!item || typeof item !== 'object') {
      continue;
    }
    const start = Math.max(0.0, Math.min(safeDuration, Number(item.start)));
    const end = Math.max(0.0, Math.min(safeDuration, Number(item.end)));
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) {
      continue;
    }
    const id = String(item.id || `section_${i}`).trim();
    const label = String(item.label || id).trim();
    const sectionType = inferSectionType(id, label, item.sectionType);
    const harmonicGroup = inferSectionType(
        id, label, item.harmonicGroup || sectionType);
    const color = typeof item.color === 'string' && item.color.trim() ?
        item.color.trim() :
        SECTION_PALETTE[i % SECTION_PALETTE.length];
    const jumpTo = Array.isArray(item.jumpTo) ?
        item.jumpTo.map((targetId) => String(targetId)) :
        [];
    const startCue = typeof item.startCue === 'string' ?
        item.startCue.trim() :
        '';
    cleaned.push({
      id,
      label,
      sectionType,
      harmonicGroup,
      isCyclicVamp: Boolean(item.isCyclicVamp),
      barAnchored: Boolean(item.barAnchored),
      startCue,
      start,
      end,
      color,
      jumpTo,
      noJumpOut: Boolean(item.noJumpOut),
      noJumpIn: Boolean(item.noJumpIn),
    });
  }

  if (cleaned.length === 0) {
    return normalizeSections([], safeDuration);
  }

  cleaned.sort((a, b) => a.start - b.start);

  // Resolve overlaps by trimming each section start to the previous end, and
  // fill uncovered gaps (> 0.05s) with neutral unlabeled spans.
  const contiguous = [];
  let cursor = 0.0;
  let gapCounter = 0;

  for (const sec of cleaned) {
    const adjustedStart = Math.max(cursor, sec.start);
    if (adjustedStart - cursor > 0.05) {
      contiguous.push({
        id: `unlabeled_${gapCounter++}`,
        label: 'Transition',
        sectionType: 'transition',
        start: cursor,
        end: adjustedStart,
        color: '#64748b',
        jumpTo: [],
        noJumpOut: true,
        noJumpIn: true,
      });
    }
    if (sec.end <= adjustedStart) {
      continue;
    }
    contiguous.push({...sec, start: adjustedStart});
    cursor = sec.end;
  }

  if (safeDuration - cursor > 0.05) {
    contiguous.push({
      id: `outro_tail_${gapCounter}`,
      label: 'Fade Out',
      sectionType: 'fade_out',
      start: cursor,
      end: safeDuration,
      color: '#475569',
      jumpTo: [],
      noJumpOut: true,
      noJumpIn: true,
    });
  }

  return contiguous;
}

/**
 * Tags every beat object with section membership, bar index, beat-in-bar, and
 * exact zero-based `beatInSection` offset from the start of its section.
 *
 * @param {!Array<number>} safeBeats Sorted valid beat timestamps.
 * @param {!Set<number>} downbeatSet Set of beat timestamps marked as downbeats.
 * @param {!Array<!Object>} snappedSections Monotonic snapped section spans.
 * @param {number} effectiveDuration Effective track end in seconds.
 * @param {number} medianInterval Median beat duration in seconds.
 * @return {!Array<!Object>} Fully tagged beat objects.
 */
function tagBeatsWithSections(
    safeBeats, downbeatSet, snappedSections,
    effectiveDuration, medianInterval) {
  for (const sec of snappedSections) {
    sec.beatStartIndex = -1;
    sec.beatEndIndex = -1;
  }

  const beats = [];
  let prevSectionIdx = -1;
  let barInSection = 0;
  let beatInBar = 0;
  let beatInSection = 0;

  for (let i = 0; i < safeBeats.length; i++) {
    const start = safeBeats[i];
    const nextStart = i + 1 < safeBeats.length ?
        safeBeats[i + 1] :
        Math.min(effectiveDuration, start + medianInterval);
    const end = Math.max(start + 0.02, nextStart);
    const isDownbeat = downbeatSet.has(start);

    // Find which snapped section owns this beat timestamp.
    let sectionIndex = snappedSections.length - 1;
    for (let s = 0; s < snappedSections.length; s++) {
      if (start < snappedSections[s].end - 0.01) {
        sectionIndex = s;
        break;
      }
    }

    if (sectionIndex !== prevSectionIdx) {
      barInSection = 0;
      beatInBar = 0;
      beatInSection = 0;
      prevSectionIdx = sectionIndex;
    } else {
      beatInSection += 1;
      if (isDownbeat) {
        barInSection += 1;
        beatInBar = 0;
      } else {
        beatInBar += 1;
      }
    }

    // Compute local BPM over a centered 2-bar (8-beat) window to eliminate
    // 50-FPS (20 ms) single-beat quantization jitter (e.g., 92.0 BPM flickering
    // between 90.9 and 93.8) while still tracking live human tempo shifts.
    const winLo = Math.max(0, i - 4);
    const winHi = Math.min(safeBeats.length - 1, i + 4);
    const spanBeats = winHi - winLo;
    let beatDurForBpm = Math.max(0.2, end - start);
    if (spanBeats >= 2) {
      const avgSpanBeat = (safeBeats[winHi] - safeBeats[winLo]) / spanBeats;
      if (avgSpanBeat > 0.2 && avgSpanBeat < 1.5) {
        beatDurForBpm = avgSpanBeat;
      }
    }
    const localBpm = Number((60.0 / beatDurForBpm).toFixed(1));
    const sec = snappedSections[sectionIndex];
    if (sec.beatStartIndex === -1) {
      sec.beatStartIndex = i;
    }
    sec.beatEndIndex = i;

    beats.push({
      index: i,
      start,
      end,
      duration: end - start,
      isDownbeat,
      sectionIndex,
      sectionId: sec.id,
      sectionType: sec.sectionType,
      sectionLabel: sec.label,
      color: sec.color,
      barInSection,
      beatInBar,
      beatInSection,
      localBpm,
      jumps: [],
    });
  }

  return beats;
}


/** FFT window size (~93 ms at 22.05 kHz, ~10.8 Hz bin resolution). */
const ACOUSTIC_FFT_SIZE = 2048;

/** Target effective sample rate after integer boxcar decimation. */
const ACOUSTIC_TARGET_SR = 22050;

/** Max RMS loudness ratio allowed between twin or section-end jump peers. */
const GUARD_MAX_RMS_RATIO = 2.5;

/** Max RMS loudness ratio allowed for internal cyclic-vamp phrase loops. */
const VAMP_LOOP_MAX_RMS_RATIO = 2.2;

/** Maximum bar shift (+/- bars) scanned when auto-healing Gemini twin drift. */
const GUARD_MAX_BAR_DRIFT = 4;

/** Minimum combined gain over 0-shift required to heal a twin bar shift. */
const GUARD_HEAL_MIN_COMB_GAIN = 0.12;

/** Minimum chroma gain over 0-shift required to auto-heal a twin bar shift. */
const GUARD_HEAL_MIN_CHROMA_GAIN = 0.15;

/** Minimum combined similarity required on a healed twin alignment. */
const GUARD_HEAL_MIN_COMB = 0.60;

/** Minimum chroma similarity required on a healed twin alignment. */
const GUARD_HEAL_MIN_CHROMA = 0.55;

/** Local alignment peak margin preserving rap verses over +/-2 bars. */
const GUARD_LOCAL_PEAK_MARGIN = 0.035;

/** Minimum similarity floor for guarded 4-bar internal vamp loops. */
const VAMP_LOOP_MIN_SIM = 0.45;

/** Precomputed Hann window for `ACOUSTIC_FFT_SIZE`-point FFT frames. */
const ACOUSTIC_HANN_WINDOW = (() => {
  const win = new Float32Array(ACOUSTIC_FFT_SIZE);
  const denom = ACOUSTIC_FFT_SIZE - 1;
  for (let i = 0; i < ACOUSTIC_FFT_SIZE; i++) {
    win[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / denom));
  }
  return win;
})();

/**
 * Computes an in-place unnormalized radix-2 Cooley-Tukey forward FFT.
 *
 * Uses standard unnormalized DFT scaling (`power = re^2 + im^2`) so
 * `Math.log1p(meanPower)` operates in the volume-invariant logarithmic regime.
 *
 * @param {!Float32Array} re Real part buffer (power-of-two length, mutated).
 * @param {!Float32Array} im Imaginary part buffer (same length, mutated).
 */
function fftRadix2InPlace(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tmpRe = re[i];
      re[i] = re[j];
      re[j] = tmpRe;
      const tmpIm = im[i];
      im[i] = im[j];
      im[j] = tmpIm;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const angle = (-2.0 * Math.PI) / len;
    const wRe = Math.cos(angle);
    const wIm = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let curRe = 1.0;
      let curIm = 0.0;
      for (let j = 0; j < half; j++) {
        const aIdx = i + j;
        const bIdx = aIdx + half;
        const uRe = re[aIdx];
        const uIm = im[aIdx];
        const vRe = re[bIdx] * curRe - im[bIdx] * curIm;
        const vIm = re[bIdx] * curIm + im[bIdx] * curRe;
        re[aIdx] = uRe + vRe;
        im[aIdx] = uIm + vIm;
        re[bIdx] = uRe - vRe;
        im[bIdx] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

/**
 * Extracts per-beat 12-bin chroma and 8-band log-timbre vectors from mono PCM.
 *
 * Uses integer boxcar-averaged decimation toward ~22.05 kHz so 44.1 kHz and
 * 48 kHz browser buffers avoid high-frequency aliasing while matching offline
 * 22.05 kHz frequency resolution (~10.8 Hz/bin). Each beat samples two
 * centered frames (25% and 65% into the beat) to reduce attack-transient noise.
 *
 * @param {?ArrayLike<number>} channelData Mono audio samples in [-1, 1].
 * @param {number} sampleRate Sample rate of `channelData` in Hertz.
 * @param {!Array<{start: number, end: number}>} beats Enriched beat objects.
 * @return {?{
 *   chroma: !Array<!Float32Array>,
 *   timbre: !Array<!Float32Array>,
 *   rms: !Float32Array,
 *   energy: !Float32Array,
 *   centroid: !Float32Array
 * }} Per-beat chroma, timbre, RMS, energy, and centroid, or null if invalid.
 */
export function computeBeatAcousticFeatures(channelData, sampleRate, beats) {
  if (!channelData || !channelData.length ||
      !Number.isFinite(sampleRate) || sampleRate <= 0 ||
      !Array.isArray(beats) || beats.length === 0) {
    return null;
  }

  const totalSamples = channelData.length;
  const stride = Math.max(1, Math.round(sampleRate / ACOUSTIC_TARGET_SR));
  const effSr = sampleRate / stride;
  const halfN = ACOUSTIC_FFT_SIZE >> 1;

  // Map positive FFT bins once to 12 MIDI pitch classes (65..2000 Hz) and
  // 8 log-spaced timbre bands (60..8000 Hz).
  const binChroma = new Int8Array(halfN).fill(-1);
  const binBand = new Int8Array(halfN).fill(-1);
  const logMin = Math.log(60.0);
  const logMax = Math.log(8000.0);
  const logSpan = logMax - logMin;
  for (let k = 1; k < halfN; k++) {
    const freq = (k * effSr) / ACOUSTIC_FFT_SIZE;
    if (freq >= 65.0 && freq <= 2000.0) {
      const midi = Math.round(69.0 + 12.0 * Math.log2(freq / 440.0));
      binChroma[k] = ((midi % 12) + 12) % 12;
    }
    if (freq >= 60.0 && freq <= 8000.0) {
      const rawBand = Math.floor((8.0 * (Math.log(freq) - logMin)) / logSpan);
      binBand[k] = Math.max(0, Math.min(7, rawBand));
    }
  }

  const re = new Float32Array(ACOUSTIC_FFT_SIZE);
  const im = new Float32Array(ACOUSTIC_FFT_SIZE);
  const chromaList = new Array(beats.length);
  const timbreList = new Array(beats.length);
  const rmsList = new Float32Array(beats.length);
  const centroidList = new Float32Array(beats.length);
  const energyList = new Float32Array(beats.length);
  let maxRms = 0.0;
  const frameSpanSamples = ACOUSTIC_FFT_SIZE * stride;
  const halfSpanSamples = Math.floor(frameSpanSamples / 2);

  for (let b = 0; b < beats.length; b++) {
    const startSec = Number.isFinite(beats[b].start) ? beats[b].start : 0;
    const endSec = Number.isFinite(beats[b].end) ?
        Math.max(startSec + 0.02, beats[b].end) :
        startSec + 0.5;
    const durSec = endSec - startSec;
    const chroma = new Float32Array(12);
    const bands = new Float32Array(8);
    const centers = [
      startSec + 0.25 * durSec,
      startSec + 0.65 * durSec,
    ];

    for (let fIdx = 0; fIdx < centers.length; fIdx++) {
      const centerSample = Math.floor(centers[fIdx] * sampleRate);
      const maxStart = Math.max(0, totalSamples - frameSpanSamples);
      const frameStart = Math.max(
          0, Math.min(maxStart, centerSample - halfSpanSamples));

      // Populate Hann-windowed frame using boxcar averaging over `stride`
      // samples and zero-padding any out-of-bounds or non-finite samples.
      for (let i = 0; i < ACOUSTIC_FFT_SIZE; i++) {
        const base = frameStart + i * stride;
        let sample = 0.0;
        if (stride === 1) {
          if (base >= 0 && base < totalSamples) {
            const raw = channelData[base];
            sample = Number.isFinite(raw) ? raw : 0.0;
          }
        } else {
          let acc = 0.0;
          let count = 0;
          for (let s = 0; s < stride; s++) {
            const pos = base + s;
            if (pos >= 0 && pos < totalSamples) {
              const raw = channelData[pos];
              if (Number.isFinite(raw)) {
                acc += raw;
                count += 1;
              }
            }
          }
          sample = count > 0 ? acc / count : 0.0;
        }
        re[i] = sample * ACOUSTIC_HANN_WINDOW[i];
        im[i] = 0.0;
      }

      fftRadix2InPlace(re, im);

      for (let k = 1; k < halfN; k++) {
        const rVal = re[k];
        const iVal = im[k];
        const power = rVal * rVal + iVal * iVal;
        const cBin = binChroma[k];
        if (cBin >= 0) {
          chroma[cBin] += Math.sqrt(power);
        }
        const bBin = binBand[k];
        if (bBin >= 0) {
          bands[bBin] += power;
        }
      }
    }

    // Mean-center and L2-normalize chroma to remove constant tonic bias.
    let cMean = 0.0;
    for (let i = 0; i < 12; i++) {
      cMean += chroma[i];
    }
    cMean /= 12.0;
    let cNormSq = 0.0;
    for (let i = 0; i < 12; i++) {
      chroma[i] -= cMean;
      cNormSq += chroma[i] * chroma[i];
    }
    const cNorm = Math.sqrt(cNormSq);
    if (cNorm > 1e-8) {
      for (let i = 0; i < 12; i++) {
        chroma[i] /= cNorm;
      }
    } else {
      chroma.fill(0.0);
    }

    // Compute normalized spectral centroid [0..1] from raw positive band
    // energies BEFORE log1p / mean-centering (after mean-centering, half the
    // entries are negative and cannot represent spectral brightness).
    let rawBandSum = 0.0;
    let weightedBandSum = 0.0;
    for (let i = 0; i < 8; i++) {
      const mag = Math.sqrt(Math.max(0.0, bands[i]));
      rawBandSum += mag;
      weightedBandSum += i * mag;
    }
    centroidList[b] = rawBandSum > 1e-8 ?
        Math.max(0.0, Math.min(1.0, (weightedBandSum / rawBandSum) / 7.0)) :
        0.5;

    // Compress band power with log1p, then mean-center and L2-normalize so
    // spectral tilt is invariant to loudness differences across sections.
    let bMean = 0.0;
    for (let i = 0; i < 8; i++) {
      bands[i] = Math.log1p(bands[i] / centers.length);
      bMean += bands[i];
    }
    bMean /= 8.0;
    let bNormSq = 0.0;
    for (let i = 0; i < 8; i++) {
      bands[i] -= bMean;
      bNormSq += bands[i] * bands[i];
    }
    const bNorm = Math.sqrt(bNormSq);
    if (bNorm > 1e-8) {
      for (let i = 0; i < 8; i++) {
        bands[i] /= bNorm;
      }
    } else {
      bands.fill(0.0);
    }

    // Compute per-beat RMS loudness across the full beat span so jump
    // guards can reject quiet-solo-to-full-band loudness jumps.
    const rmsStart = Math.max(0, Math.floor(startSec * sampleRate));
    const rmsEnd = Math.min(totalSamples, Math.floor(endSec * sampleRate));
    let rmsSumSq = 0.0;
    let rmsCount = 0;
    for (let sIdx = rmsStart; sIdx < rmsEnd; sIdx += stride) {
      const raw = channelData[sIdx];
      if (Number.isFinite(raw)) {
        rmsSumSq += raw * raw;
        rmsCount += 1;
      }
    }
    const beatRmsVal = rmsCount > 0 ? Math.sqrt(rmsSumSq / rmsCount) : 0.0;
    rmsList[b] = beatRmsVal;
    if (beatRmsVal > maxRms) {
      maxRms = beatRmsVal;
    }

    chromaList[b] = chroma;
    timbreList[b] = bands;
  }

  // Normalize per-beat RMS into [0, 1] mood energy for visualizers.
  for (let b = 0; b < beats.length; b++) {
    energyList[b] = maxRms > 1e-8 ?
        Math.max(0.0, Math.min(1.0, rmsList[b] / maxRms)) :
        0.5;
  }

  return {
    chroma: chromaList,
    timbre: timbreList,
    rms: rmsList,
    energy: energyList,
    centroid: centroidList,
  };
}

/**
 * Computes cosine similarity between two equal-length numeric vectors.
 *
 * @param {!ArrayLike<number>} a First feature vector.
 * @param {!ArrayLike<number>} b Second feature vector.
 * @return {number} Cosine similarity in [-1, 1], or 0 when either is zero.
 */
function cosineSimilarity(a, b) {
  let dot = 0.0;
  let normA = 0.0;
  let normB = 0.0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  return (normA > 0 && normB > 0) ? dot / Math.sqrt(normA * normB) : 0.0;
}

/**
 * Computes beat-synchronized chroma and timbre similarity across two beat
 * windows of equal length.
 *
 * Uses a 60% chroma / 40% timbre weighting so harmonic progression dominates
 * while still distinguishing orchestration and drum-density changes.
 *
 * @param {?{
 *   chroma: !Array<!Float32Array>,
 *   timbre: !Array<!Float32Array>
 * }} features Precomputed beat acoustic features.
 * @param {number} startA Starting beat index in span A.
 * @param {number} startB Starting beat index in span B.
 * @param {number} length Number of consecutive beats to compare.
 * @return {{
 *   chroma: number,
 *   timbre: number,
 *   combined: number,
 *   valid: boolean
 * }} Averaged cosine similarity scores and validity flag.
 */
export function computeSpanSimilarity(features, startA, startB, length) {
  if (!features || !Array.isArray(features.chroma) ||
      !Array.isArray(features.timbre) || length <= 0) {
    return {chroma: 0, timbre: 0, combined: 0, valid: false};
  }
  const nFeat = Math.min(features.chroma.length, features.timbre.length);
  if (startA < 0 || startB < 0 ||
      startA + length > nFeat || startB + length > nFeat) {
    return {chroma: 0, timbre: 0, combined: 0, valid: false};
  }

  let sumChroma = 0.0;
  let sumTimbre = 0.0;
  for (let k = 0; k < length; k++) {
    sumChroma += cosineSimilarity(
        features.chroma[startA + k], features.chroma[startB + k]);
    sumTimbre += cosineSimilarity(
        features.timbre[startA + k], features.timbre[startB + k]);
  }
  const chroma = sumChroma / length;
  const timbre = sumTimbre / length;
  const combined = 0.6 * chroma + 0.4 * timbre;
  return {
    chroma,
    timbre,
    combined,
    valid: Number.isFinite(combined),
  };
}

/**
 * Computes beat-synchronized chroma + timbre cosine similarity between two
 * section beat spans.
 *
 * @param {{beatStartIndex: number, beatEndIndex: number}} spanA First section.
 * @param {{beatStartIndex: number, beatEndIndex: number}} spanB Second section.
 * @param {?{
 *   chroma: !Array<!Float32Array>,
 *   timbre: !Array<!Float32Array>
 * }} features Precomputed beat acoustic features.
 * @return {{
 *   chroma: number,
 *   timbre: number,
 *   combined: number,
 *   lenRatio: number,
 *   valid: boolean
 * }} Pairwise similarity metrics and length ratio.
 */
export function computeSectionPairSimilarity(spanA, spanB, features) {
  if (!spanA || !spanB || !features) {
    return {chroma: 0, timbre: 0, combined: 0, lenRatio: 0, valid: false};
  }
  const startA = spanA.beatStartIndex;
  const endA = spanA.beatEndIndex;
  const startB = spanB.beatStartIndex;
  const endB = spanB.beatEndIndex;
  if (!Number.isInteger(startA) || !Number.isInteger(endA) ||
      !Number.isInteger(startB) || !Number.isInteger(endB) ||
      startA < 0 || startB < 0 || endA < startA || endB < startB) {
    return {chroma: 0, timbre: 0, combined: 0, lenRatio: 0, valid: false};
  }

  const lenA = endA - startA + 1;
  const lenB = endB - startB + 1;
  const compareLen = Math.min(lenA, lenB);
  const lenRatio = compareLen / Math.max(lenA, lenB);
  const sim = computeSpanSimilarity(features, startA, startB, compareLen);
  return {
    chroma: sim.chroma,
    timbre: sim.timbre,
    combined: sim.combined,
    lenRatio,
    valid: sim.valid,
  };
}

/**
 * Computes mean RMS loudness across a section's beats, or 0 when unavailable.
 *
 * @param {!Object} sec Snapped section descriptor.
 * @param {?Float32Array} rmsList Per-beat RMS array.
 * @return {number} Mean RMS energy for the section.
 */
function computeSectionMeanRms(sec, rmsList) {
  if (!rmsList || sec.beatStartIndex < 0 ||
      sec.beatEndIndex < sec.beatStartIndex) {
    return 0.0;
  }
  let sum = 0.0;
  let count = 0;
  const hi = Math.min(rmsList.length - 1, sec.beatEndIndex);
  for (let i = sec.beatStartIndex; i <= hi; i++) {
    sum += rmsList[i];
    count += 1;
  }
  return count > 0 ? sum / count : 0.0;
}

/** Maximum bar shift (+/- bars) scanned for acoustic section-boundary snap. */
const BOUNDARY_REFINE_MAX_SHIFT = 2;

/** Minimum combined similarity required to snap a drifted section boundary. */
const BOUNDARY_REFINE_MIN_COMB = 0.56;

/** Minimum chroma similarity required to snap a drifted section boundary. */
const BOUNDARY_REFINE_MIN_CHROMA = 0.54;

/** Minimum combined and chroma gain over 0-shift to snap a section boundary. */
const BOUNDARY_REFINE_MIN_GAIN = 0.14;

/**
 * Snaps small (+/- 1..2 bar) Gemini boundary drifts on repeating linear
 * sections using beat-synchronized chroma and timbre similarity against
 * earlier anchored twins.
 *
 * When a song has an unexpected odd-length interlude or turnaround (for
 * example a 3-bar guitar solo where an LLM expects 4 bars), every later Verse
 * and Chorus can land 1 bar late. Updating the snapped section boundaries
 * themselves BEFORE graph construction ensures Rule A twins, Rule C
 * section-end transitions, ring colors, and the active section label all align
 * with the true Beat 1 downbeat.
 *
 * Cyclic vamps (`isCyclicVamp === true`) are deliberately excluded from
 * shifting so short 2- or 4-bar loops never slide onto neighboring repeats.
 *
 * @param {!Array<!Object>} snappedSections Monotonic downbeat-snapped sections.
 * @param {!Array<!Object>} beats Tagged beat objects aligned to sections.
 * @param {!Array<number>} sortedDownbeats Sorted downbeat timestamps in secs.
 * @param {{
 *   chroma: !Array<!Float32Array>,
 *   timbre: !Array<!Float32Array>
 * }} acousticFeatures Precomputed per-beat chroma and timbre features.
 * @return {boolean} True if at least one section boundary was adjusted.
 */
function refineSectionBoundariesWithAudio(
    snappedSections, beats, sortedDownbeats, acousticFeatures) {
  const numSecs = snappedSections.length;
  const numDbs = sortedDownbeats.length;
  if (numSecs < 2 || numDbs < 8 || !acousticFeatures) {
    return false;
  }

  // Map each downbeat timestamp to its exact beat index in `beats`.
  const beatIdxByTime = new Map();
  for (let i = 0; i < beats.length; i++) {
    beatIdxByTime.set(beats[i].start, i);
  }
  const dbBeatIdx = new Int32Array(numDbs).fill(-1);
  for (let d = 0; d < numDbs; d++) {
    const idx = beatIdxByTime.get(sortedDownbeats[d]);
    dbBeatIdx[d] = idx !== undefined ? idx : -1;
  }

  // Locate each section's starting downbeat ordinal in `sortedDownbeats` and
  // its median BPM for tempo-compatibility checks.
  const origStartDb = new Int32Array(numSecs);
  const secMedianBpm = new Float64Array(numSecs);
  for (let s = 0; s < numSecs; s++) {
    const sec = snappedSections[s];
    let bestDb = 0;
    let bestDiff = Infinity;
    for (let d = 0; d < numDbs; d++) {
      const diff = Math.abs(sortedDownbeats[d] - sec.start);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestDb = d;
      }
    }
    origStartDb[s] = bestDb;

    if (sec.beatStartIndex >= 0 && sec.beatEndIndex >= sec.beatStartIndex) {
      const bpms = [];
      for (let b = sec.beatStartIndex; b <= sec.beatEndIndex; b++) {
        bpms.push(beats[b].localBpm);
      }
      bpms.sort((a, b) => a - b);
      secMedianBpm[s] = bpms[Math.floor(bpms.length / 2)] || 0;
    }
  }

  const getBedKey = (sec) => sec.harmonicGroup || sec.sectionType;
  const temposMatch = (i, j) => {
    const a = secMedianBpm[i];
    const b = secMedianBpm[j];
    if (a <= 0 || b <= 0) {
      return false;
    }
    return (Math.max(a, b) / Math.min(a, b)) <= MAX_JUMP_TEMPO_RATIO;
  };

  // Phase 1: Independently measure high-confidence +/- 1..2 bar shifts for
  // repeating linear sections against all earlier anchored twins.
  /** @type {!Array<?number>} */
  const measuredDelta = new Array(numSecs).fill(null);
  const refinedBeatStart = new Int32Array(numSecs);
  for (let s = 0; s < numSecs; s++) {
    refinedBeatStart[s] = snappedSections[s].beatStartIndex;
  }

  let anyShifted = false;
  for (let k = 1; k < numSecs; k++) {
    const sec = snappedSections[k];
    const lenK = sec.beatEndIndex - sec.beatStartIndex + 1;
    if (sec.noJumpIn || sec.noJumpOut || sec.isCyclicVamp ||
        sec.beatStartIndex < 0 || lenK < 16) {
      continue;
    }

    const bedK = getBedKey(sec);
    const anchors = [];
    for (let a = 0; a < k; a++) {
      const anc = snappedSections[a];
      const lenA = anc.beatEndIndex - anc.beatStartIndex + 1;
      if (anc.noJumpIn || anc.noJumpOut || anc.isCyclicVamp ||
          anc.beatStartIndex < 0 || lenA < 16) {
        continue;
      }
      if (getBedKey(anc) === bedK && temposMatch(a, k)) {
        anchors.push({index: a, beatStart: refinedBeatStart[a], len: lenA});
      }
    }
    if (anchors.length === 0) {
      continue;
    }

    const scoreShift = (barShift) => {
      const candDb = origStartDb[k] + barShift;
      if (candDb < 1 || candDb >= numDbs) {
        return null;
      }
      const candBeat = dbBeatIdx[candDb];
      if (candBeat < 0) {
        return null;
      }
      let sumComb = 0.0;
      let sumChroma = 0.0;
      let count = 0;
      for (const anc of anchors) {
        const cmpLen = Math.min(anc.len, lenK, beats.length - candBeat);
        if (cmpLen < 16) {
          continue;
        }
        const disjoint = candBeat + cmpLen <= anc.beatStart ||
            candBeat >= anc.beatStart + cmpLen;
        if (!disjoint) {
          continue;
        }
        const sim = computeSpanSimilarity(
            acousticFeatures, anc.beatStart, candBeat, cmpLen);
        if (sim.valid) {
          sumComb += sim.combined;
          sumChroma += sim.chroma;
          count += 1;
        }
      }
      if (count === 0) {
        return null;
      }
      return {
        shift: barShift,
        candBeat,
        combined: sumComb / count,
        chroma: sumChroma / count,
      };
    };

    const zeroScore = scoreShift(0);
    if (!zeroScore) {
      measuredDelta[k] = 0;
      continue;
    }

    let best = zeroScore;
    for (let d = -BOUNDARY_REFINE_MAX_SHIFT;
        d <= BOUNDARY_REFINE_MAX_SHIFT; d++) {
      if (d === 0) {
        continue;
      }
      const cand = scoreShift(d);
      if (cand && cand.combined > best.combined) {
        best = cand;
      }
    }

    const shouldSnap = best.shift !== 0 &&
        best.combined >= BOUNDARY_REFINE_MIN_COMB &&
        best.chroma >= BOUNDARY_REFINE_MIN_CHROMA &&
        (best.combined - zeroScore.combined) >= BOUNDARY_REFINE_MIN_GAIN &&
        (best.chroma - zeroScore.chroma) >= BOUNDARY_REFINE_MIN_GAIN;

    if (shouldSnap) {
      measuredDelta[k] = best.shift;
      refinedBeatStart[k] = best.candBeat;
      anyShifted = true;
    } else {
      measuredDelta[k] = 0;
    }
  }

  if (!anyShifted) {
    return false;
  }

  // Phase 2: Propagate unanimous shifts across un-anchored intermediate
  // sections bracketed on BOTH sides by the same tempo and shift (such as a
  // Bridge between two Choruses shifted by -1), and shift the single immediate
  // boundary right after a shifted twin when no later twins exist so that twin
  // preserves its exact phrase length without cascading downstream.
  const appliedShift = new Int32Array(numSecs);
  for (let k = 1; k < numSecs; k++) {
    if (measuredDelta[k] !== null) {
      appliedShift[k] = measuredDelta[k];
      continue;
    }
    let prevIdx = -1;
    for (let p = k - 1; p >= 0; p--) {
      if (measuredDelta[p] !== null) {
        prevIdx = p;
        break;
      }
    }
    let nextIdx = -1;
    for (let q = k + 1; q < numSecs; q++) {
      if (measuredDelta[q] !== null) {
        nextIdx = q;
        break;
      }
    }
    if (prevIdx !== -1 && nextIdx !== -1 &&
        measuredDelta[prevIdx] === measuredDelta[nextIdx] &&
        temposMatch(prevIdx, k) && temposMatch(k, nextIdx)) {
      appliedShift[k] = measuredDelta[prevIdx];
    } else if (prevIdx === k - 1 && nextIdx === -1 &&
        measuredDelta[prevIdx] !== 0 && temposMatch(prevIdx, k)) {
      appliedShift[k] = measuredDelta[prevIdx];
    }
  }

  // Apply monotonic downbeat shifts while guaranteeing every real section
  // retains at least one downbeat bar and pre-beat silence gaps sharing Bar 0
  // never steal Bar 0 from the song's opening section.
  const newStartDb = new Int32Array(numSecs);
  newStartDb[0] = origStartDb[0];
  let actuallyChanged = false;
  for (let k = 1; k < numSecs; k++) {
    const minDb = origStartDb[k] > origStartDb[k - 1] ?
        newStartDb[k - 1] + 1 :
        newStartDb[k - 1];
    const maxDb = Math.max(minDb, numDbs - (numSecs - k));
    const targetDb = Math.max(
        minDb, Math.min(maxDb, origStartDb[k] + appliedShift[k]));
    newStartDb[k] = targetDb;
    if (targetDb !== origStartDb[k]) {
      actuallyChanged = true;
    }
  }

  if (!actuallyChanged) {
    return false;
  }

  for (let k = 1; k < numSecs; k++) {
    if (newStartDb[k] !== origStartDb[k]) {
      const newStartSec = sortedDownbeats[newStartDb[k]];
      snappedSections[k].start = newStartSec;
      snappedSections[k - 1].end = newStartSec;
    }
  }
  return true;
}

/**
 * Aligns section boundaries to BeatThis downbeats and builds beat metadata.
 *
 * When BeatThis produces zero downbeats (e.g., ambient or drumless tracks),
 * every fourth beat is synthesized as a downbeat so meter lock still works.
 * Spurious half-bar (Beat 3) downbeats on 4/4 tracks are cleaned via
 * `normalizeFourFourDownbeats`. Whenever mono PCM audio is provided in
 * `optAudio`, lightweight per-beat chroma, timbre, and RMS features are
 * extracted in ~15 ms so `buildJumpGraph` can auto-heal small Gemini bar
 * drifts and veto chord or loudness mismatches.
 *
 * @param {!Array<number>} beatTimes Sorted beat timestamps in seconds.
 * @param {!Array<number>} downbeatTimes Sorted downbeat timestamps in seconds.
 * @param {!Array<!Object>} rawSections Gemini or preset section descriptors.
 * @param {number} durationSec Total audio duration in seconds.
 * @param {{
 *   channelData: (!ArrayLike<number>|undefined),
 *   sampleRate: (number|undefined),
 *   bars: (!Array<!Object>|undefined),
 *   skipDownbeatNormalization: (boolean|undefined)
 * }=} optAudio Optional mono audio buffer and precomputed server bar metadata.
 * @return {{
 *   beats: !Array<!Object>,
 *   sections: !Array<!Object>,
 *   medianBpm: number,
 *   acousticFeatures: ?{
 *     chroma: !Array<!Float32Array>,
 *     timbre: !Array<!Float32Array>,
 *     rms: !Float32Array,
 *     energy: !Float32Array,
 *     centroid: !Float32Array
 *   }
 * }} Beat objects, snapped sections, median BPM, and acoustic features.
 */
export function snapSectionsToDownbeats(
    beatTimes, downbeatTimes, rawSections, durationSec, optAudio = undefined) {
  const safeBeats = sanitizeBeatTimes(beatTimes);
  const effectiveDuration = Math.max(
      Number(durationSec) || 0,
      safeBeats.length > 0 ? safeBeats[safeBeats.length - 1] + 0.5 : 0);

  // Clean spurious half-bar downbeats on 4/4 tracks unless the server supplied
  // canonical normalized downbeats (`optAudio.skipDownbeatNormalization` or
  // precomputed `optAudio.bars`).
  const downbeatSet = new Set();
  const useServerDownbeats = Boolean(
      optAudio &&
      (optAudio.skipDownbeatNormalization ||
       (Array.isArray(optAudio.bars) && optAudio.bars.length > 0)) &&
      Array.isArray(downbeatTimes) &&
      downbeatTimes.length > 0);
  const cleanedDownbeats = useServerDownbeats ?
      sanitizeBeatTimes(downbeatTimes) :
      normalizeFourFourDownbeats(safeBeats, downbeatTimes);
  if (cleanedDownbeats.length > 0) {
    for (const dt of cleanedDownbeats) {
      downbeatSet.add(dt);
    }
  } else {
    for (let i = 0; i < safeBeats.length; i += 4) {
      downbeatSet.add(safeBeats[i]);
    }
  }
  const sortedDownbeats = Array.from(downbeatSet).sort((a, b) => a - b);

  // Normalize sections first, then snap interior boundaries to nearest
  // downbeats so transitions align with musical bar lines.
  const normalized = normalizeSections(rawSections, effectiveDuration);
  const snappedSections = normalized.map((sec, idx) => {
    const snappedStart = idx === 0 ?
        sec.start :
        findNearestTime(sortedDownbeats, sec.start);
    const snappedEnd = idx === normalized.length - 1 ?
        effectiveDuration :
        findNearestTime(sortedDownbeats, sec.end);
    return {
      ...sec,
      start: snappedStart,
      end: Math.max(snappedStart, snappedEnd),
      beatStartIndex: -1,
      beatEndIndex: -1,
    };
  });

  // Enforce strict monotonicity after downbeat snapping.
  for (let i = 1; i < snappedSections.length; i++) {
    snappedSections[i].start = snappedSections[i - 1].end;
    if (snappedSections[i].end < snappedSections[i].start) {
      snappedSections[i].end = snappedSections[i].start;
    }
  }

  // Compute median beat interval from single beats (for tail duration) and
  // true track BPM over 4-bar (16-beat) sliding windows to average out
  // BeatThis's 20 ms frame quantization.
  const intervals = [];
  for (let i = 1; i < safeBeats.length; i++) {
    const delta = safeBeats[i] - safeBeats[i - 1];
    if (delta > 0.25 && delta < 1.5) {
      intervals.push(delta);
    }
  }
  intervals.sort((a, b) => a - b);
  const medianInterval = intervals.length > 0 ?
      intervals[Math.floor(intervals.length / 2)] :
      0.5;

  const bpmWindow = safeBeats.length > 16 ?
      16 :
      (safeBeats.length > 8 ? 8 : (safeBeats.length > 4 ? 4 : 1));
  const smoothedIntervals = [];
  for (let i = 0; i + bpmWindow < safeBeats.length; i++) {
    const avg = (safeBeats[i + bpmWindow] - safeBeats[i]) / bpmWindow;
    if (avg > 0.25 && avg < 1.5) {
      smoothedIntervals.push(avg);
    }
  }
  smoothedIntervals.sort((a, b) => a - b);
  const smoothedMedianInterval = smoothedIntervals.length > 0 ?
      smoothedIntervals[Math.floor(smoothedIntervals.length / 2)] :
      medianInterval;
  const medianBpm = Number((60.0 / smoothedMedianInterval).toFixed(1));

  let beats = tagBeatsWithSections(
      safeBeats, downbeatSet, snappedSections,
      effectiveDuration, medianInterval);

  // Extract lightweight per-beat chroma, timbre, RMS, energy, and centroid
  // whenever audio samples are provided, snap any small (+/- 1..2 bar) Gemini
  // boundary drift on repeating linear sections, and attach mood fields to
  // each beat so the ambient visualizers react cleanly without recomputing DSP.
  let acousticFeatures = null;
  if (optAudio && optAudio.channelData && optAudio.sampleRate) {
    acousticFeatures = computeBeatAcousticFeatures(
        optAudio.channelData, optAudio.sampleRate, beats);
    if (acousticFeatures && refineSectionBoundariesWithAudio(
        snappedSections, beats, sortedDownbeats, acousticFeatures)) {
      beats = tagBeatsWithSections(
          safeBeats, downbeatSet, snappedSections,
          effectiveDuration, medianInterval);
    }
  }

  for (let i = 0; i < beats.length; i++) {
    beats[i].energy = acousticFeatures ? acousticFeatures.energy[i] : 0.5;
    beats[i].centroid = acousticFeatures ? acousticFeatures.centroid[i] : 0.5;
    beats[i].novelty =
        (i > 0 && beats[i].sectionIndex !== beats[i - 1].sectionIndex) ?
            1.0 :
            0.0;
  }

  return {beats, sections: snappedSections, medianBpm, acousticFeatures};
}

/**
 * Computes a normalized per-bin RMS waveform amplitude envelope for the inner
 * circular ring visualization.
 *
 * @param {?ArrayLike<number>} channelData Mono PCM audio samples in [-1, 1].
 * @param {number=} bins Number of radial bins around the circle (default 720).
 * @return {!Float32Array} Normalized RMS values in [0, 1] of length `bins`.
 */
export function computeWaveformEnvelope(channelData, bins = 720) {
  const safeBins = Math.max(1, Math.floor(Number(bins) || 720));
  const env = new Float32Array(safeBins);
  if (!channelData || !channelData.length) {
    return env;
  }

  const totalSamples = channelData.length;
  const samplesPerBin = totalSamples / safeBins;
  // Cap work per bin so even 20-minute tracks finish in < 2 ms.
  const stride = Math.max(1, Math.floor(samplesPerBin / 256));
  let maxVal = 0.0;

  for (let i = 0; i < safeBins; i++) {
    const start = Math.floor(i * samplesPerBin);
    const end = Math.min(totalSamples, Math.max(start + 1,
        Math.floor((i + 1) * samplesPerBin)));
    let sumSq = 0.0;
    let count = 0;
    for (let s = start; s < end; s += stride) {
      const v = channelData[s];
      if (Number.isFinite(v)) {
        sumSq += v * v;
        count += 1;
      }
    }
    const rms = count > 0 ? Math.sqrt(sumSq / count) : 0.0;
    env[i] = rms;
    if (rms > maxVal) {
      maxVal = rms;
    }
  }

  if (maxVal > 1e-8) {
    for (let i = 0; i < safeBins; i++) {
      env[i] = Math.min(1.0, env[i] / maxVal);
    }
  }
  return env;
}

/**
 * Adapts `remix-engine.js` beat and section objects into the V3-compatible
 * visualization payload consumed by `InfiniteJukeboxViz`.
 *
 * Assigns stable integer cluster IDs by unique `harmonicGroup || sectionType`
 * so musically equivalent sections (e.g., Horn Intro and Flute Solo sharing
 * `horn_riff_bed`) render in the exact same ring color.
 *
 * @param {!Array<!Object>} beats Enriched beats with `.jumps` and mood fields.
 * @param {!Array<!Object>} sections Snapped section descriptors.
 * @param {number} durationSec Full decoded audio duration in seconds.
 * @return {{
 *   duration: number,
 *   segments: !Array<{
 *     start_time: number,
 *     end_time: number,
 *     label: number,
 *     displayLabel: string
 *   }>,
 *   beats: !Array<{
 *     start: number,
 *     duration: number,
 *     segment: number,
 *     cluster: number,
 *     jump_candidates: !Array<number>,
 *     energy: number,
 *     centroid: number,
 *     novelty: number
 *   }>
 * }} Visualization payload with aligned duration, segments, and beats.
 */
export function buildVizPayload(beats, sections, durationSec) {
  const clusterByKey = new Map();
  let nextClusterId = 0;

  const vizSegments = (Array.isArray(sections) ? sections : []).map((sec) => {
    const rawKey = (sec.harmonicGroup || sec.sectionType || sec.id || 'body')
        .toString()
        .trim()
        .toLowerCase();
    let clusterId = clusterByKey.get(rawKey);
    if (clusterId === undefined) {
      clusterId = nextClusterId++;
      clusterByKey.set(rawKey, clusterId);
    }
    return {
      start_time: Number(sec.start) || 0,
      end_time: Number(sec.end) || 0,
      label: clusterId,
      displayLabel: String(sec.label || 'Section'),
    };
  });

  const vizBeats = (Array.isArray(beats) ? beats : []).map((beat) => {
    const segIdx = Number.isInteger(beat.sectionIndex) ? beat.sectionIndex : 0;
    const seg = vizSegments[segIdx];
    const cluster = seg ? seg.label : 0;
    return {
      start: Number(beat.start) || 0,
      duration: Math.max(0.02, Number(beat.duration) || 0.5),
      isDownbeat: Boolean(beat.isDownbeat),
      segment: segIdx,
      cluster,
      jump_candidates: Array.isArray(beat.jumps) ? beat.jumps.slice() : [],
      energy: Number.isFinite(beat.energy) ? beat.energy : 0.5,
      centroid: Number.isFinite(beat.centroid) ? beat.centroid : 0.5,
      novelty: Number.isFinite(beat.novelty) ? beat.novelty : 0.0,
    };
  });

  let safeDuration = Number(durationSec) || 0;
  if (safeDuration <= 0 && vizBeats.length > 0) {
    const last = vizBeats[vizBeats.length - 1];
    safeDuration = last.start + last.duration;
  }

  return {
    duration: safeDuration,
    segments: vizSegments,
    beats: vizBeats,
  };
}

/**
 * Builds the Gemini Hybrid jump graph with lightweight acoustic safety guards
 * and universal end-of-track trap-island prevention.
 *
 * Rules:
 *  - Rule A (Guarded Strict Twin Jumps): Links exact `beat k -> beat k + 1`
 *    across distinct sections sharing `sectionType`. When `acousticFeatures`
 *    are supplied, automatically heals 1-to-4-bar Gemini boundary drift, trims
 *    mismatched tails on unequal-length reprises, and vetoes clear loudness or
 *    chord-progression mismatches (preserving sparse rhythmic rap verses whose
 *    0-shift alignment is a clear local peak over neighboring bars).
 *  - Rule B (Guarded 4-Bar Cyclic Vamp Loops, Hybrid mode only): Inside
 *    sections flagged `isCyclicVamp: true` with at least 8 downbeat bars,
 *    connects compatible 4-bar phrase endings to other 4-bar phrase starts so
 *    extended instrumental jams and solos loop cleanly.
 *  - Rule C (Clean Section-End Transitions, Hybrid mode only): On the final
 *    beat of each section, links Beat 4 -> Beat 1 of tempo- and loudness-
 *    compatible `jumpTo` targets, uniting isolated islands into one endless
 *    remix graph.
 *  - Rule D (Fallback): For unlabeled BeatThis-only tracks with zero edges,
 *    links 4-bar phrase boundaries across compatible tempos.
 *  - Rule E (Trap-Island Prevention): Computes `loopGuardBeatIndex` via
 *    reverse reachability before the fade-out horizon so playback never gets
 *    trapped in a one-way outro or double-time tempo island.
 *
 * @param {!Array<!Object>} beats Enriched beat objects from
 *     `snapSectionsToDownbeats`.
 * @param {!Array<!Object>} sections Snapped section metadata array.
 * @param {number} durationSec Total audio duration in seconds.
 * @param {number=} optFadeHorizonSec Optional RMS-derived fade-out horizon in
 *     seconds (defaults to `durationSec` on short <60s clips, or
 *     `Math.max(0, durationSec - 6.0)` on full tracks).
 * @param {{
 *   strictBeatLock: (boolean|undefined),
 *   acousticFeatures: (?{
 *     chroma: !Array<!Float32Array>,
 *     timbre: !Array<!Float32Array>,
 *     rms: (!Float32Array|undefined)
 *   }|undefined)
 * }=} optOptions Optional graph flags. When `strictBeatLock` is true, only
 *     Rule A (guarded `k -> k + 1` twin jumps) runs; when false (default
 *     Gemini Hybrid mode), Rules A, B, and C all run.
 * @return {{
 *   edgeCount: number,
 *   loopGuardBeatIndex: number
 * }} Total directed jump edges created and the safe end-of-track loop guard
 *     beat index.
 */
export function buildJumpGraph(
    beats, sections, durationSec, optFadeHorizonSec = undefined,
    optOptions = {}) {
  if (beats.length < 2) {
    return {edgeCount: 0, loopGuardBeatIndex: Math.max(0, beats.length - 1)};
  }
  const strictBeatLock = Boolean(optOptions && optOptions.strictBeatLock);
  const acousticFeatures = (optOptions && optOptions.acousticFeatures) || null;
  const beatRms = (acousticFeatures && acousticFeatures.rms) || null;
  const fadeHorizonSec = Number.isFinite(optFadeHorizonSec) ?
      Math.max(0, Number(optFadeHorizonSec)) :
      (durationSec >= 60.0 ? Math.max(0, durationSec - 6.0) : durationSec);

  for (const beat of beats) {
    beat.jumps = [];
  }

  // Precompute section lookup, stable median BPM, and mean RMS loudness once.
  const sectionById = new Map();
  const sectionMedianBpm = new Map();
  const sectionMeanRms = new Map();
  for (const sec of sections) {
    sectionById.set(sec.id, sec);
    sectionMeanRms.set(sec.id, computeSectionMeanRms(sec, beatRms));
    if (sec.beatStartIndex < 0 || sec.beatEndIndex < sec.beatStartIndex) {
      sectionMedianBpm.set(sec.id, 0);
      continue;
    }
    const bpms = [];
    for (let b = sec.beatStartIndex; b <= sec.beatEndIndex; b++) {
      bpms.push(beats[b].localBpm);
    }
    bpms.sort((a, b) => a - b);
    sectionMedianBpm.set(sec.id, bpms[Math.floor(bpms.length / 2)] || 0);
  }

  /**
   * Returns true if two beat objects belong to tempo-compatible sections
   * (within 15% ratio).
   *
   * @param {!Object} a Source beat.
   * @param {!Object} b Destination beat.
   * @return {boolean} Whether tempo ratio is within `MAX_JUMP_TEMPO_RATIO`.
   */
  const temposCompatible = (a, b) => {
    const bpmA = sectionMedianBpm.get(a.sectionId) || a.localBpm || 1;
    const bpmB = sectionMedianBpm.get(b.sectionId) || b.localBpm || 1;
    const ratio = Math.max(bpmA, bpmB) / Math.max(1, Math.min(bpmA, bpmB));
    return ratio <= MAX_JUMP_TEMPO_RATIO;
  };

  /**
   * Returns true if two sections have compatible tempo (within 15% ratio).
   *
   * @param {!Object} secA First section.
   * @param {!Object} secB Second section.
   * @return {boolean} Whether section tempos are compatible.
   */
  const sectionTemposCompatible = (secA, secB) => {
    const bpmA = sectionMedianBpm.get(secA.id) || 0;
    const bpmB = sectionMedianBpm.get(secB.id) || 0;
    if (bpmA <= 0 || bpmB <= 0) {
      return false;
    }
    return (Math.max(bpmA, bpmB) / Math.min(bpmA, bpmB)) <=
        MAX_JUMP_TEMPO_RATIO;
  };

  /**
   * Checks whether two RMS loudness values stay within `maxRatio`.
   *
   * Always returns true when RMS data is unavailable (e.g. unit tests without
   * audio buffers).
   *
   * @param {number} rmsA First RMS energy.
   * @param {number} rmsB Second RMS energy.
   * @param {number} maxRatio Maximum allowed loudness ratio.
   * @return {boolean} True if loudness difference is safe.
   */
  const loudnessCompatible = (rmsA, rmsB, maxRatio) => {
    if (!beatRms || rmsA <= 0 || rmsB <= 0) {
      return true;
    }
    return (Math.max(rmsA, rmsB) / Math.min(rmsA, rmsB)) <= maxRatio;
  };

  // Resolve canonical backing-bed key for each section: prefer `harmonicGroup`
  // so sections sharing an underlying backing bed (e.g. Horn Riff Intro +
  // Flute Solo, or Guitar Solo + Organ Solo) pair even if display labels or
  // `sectionType` differ.
  const getBedKey = (sec) => sec.harmonicGroup || sec.sectionType;

  // Self-calibrate per-song unrelated-section baseline when acoustic features
  // are available so chord-mismatch vetoes adapt to each song's arrangement.
  const unrelatedScores = [];
  const twinChromaScores = [];
  if (acousticFeatures) {
    for (let i = 0; i < sections.length; i++) {
      for (let j = i + 1; j < sections.length; j++) {
        const a = sections[i];
        const b = sections[j];
        if (a.noJumpIn || b.noJumpIn ||
            a.beatStartIndex < 0 || b.beatStartIndex < 0 ||
            !sectionTemposCompatible(a, b)) {
          continue;
        }
        const sim = computeSectionPairSimilarity(a, b, acousticFeatures);
        if (!sim.valid) {
          continue;
        }
        if (getBedKey(a) !== getBedKey(b)) {
          unrelatedScores.push(sim.combined);
        } else {
          twinChromaScores.push(sim.chroma);
        }
      }
    }
  }
  unrelatedScores.sort((a, b) => a - b);
  const unrelatedMedian = unrelatedScores.length > 0 ?
      unrelatedScores[Math.floor(unrelatedScores.length / 2)] :
      0.30;
  const songHasHighHarmonyTwins = twinChromaScores.some((c) => c >= 0.55);

  let edgeCount = 0;

  /**
   * Adds one directed jump edge `srcIdx -> dstIdx` after enforcing distance,
   * fade-out horizon, section protection, tempo compatibility, and meter lock.
   *
   * @param {number} srcIdx Source beat index.
   * @param {number} dstIdx Destination beat index.
   * @return {boolean} True when a new edge was inserted.
   */
  const addEdge = (srcIdx, dstIdx) => {
    if (srcIdx < 0 || srcIdx >= beats.length ||
        dstIdx < 0 || dstIdx >= beats.length ||
        Math.abs(dstIdx - srcIdx) < 8) {
      return false;
    }
    const src = beats[srcIdx];
    const dst = beats[dstIdx];
    if (fadeHorizonSec < durationSec &&
        (src.start > fadeHorizonSec || dst.start > fadeHorizonSec)) {
      return false;
    }
    const sA = sections[src.sectionIndex];
    const sB = sections[dst.sectionIndex];
    if (!sA || !sB || sA.noJumpOut || sB.noJumpIn) {
      return false;
    }
    if (!temposCompatible(src, dst)) {
      return false;
    }
    const nextSeq = srcIdx + 1 < beats.length ? beats[srcIdx + 1] : null;
    if (nextSeq && nextSeq.isDownbeat !== dst.isDownbeat) {
      return false;
    }
    if (src.jumps.includes(dstIdx)) {
      return false;
    }
    src.jumps.push(dstIdx);
    edgeCount += 1;
    return true;
  };

  // Rule A (Guarded Strict Twin Jumps by Backing Bed): Link beat `k -> k + 1`
  // across distinct sections sharing the same backing bed (`harmonicGroup` or
  // `sectionType`), auto-healing 1-to-4-bar Gemini boundary drift, recovering
  // multiple matching sub-spans inside merged long sections, and vetoing
  // loudness or chord-progression mismatches.
  for (let i = 0; i < sections.length; i++) {
    for (let j = i + 1; j < sections.length; j++) {
      const sA = sections[i];
      const sB = sections[j];
      if (getBedKey(sA) !== getBedKey(sB) ||
          sA.noJumpIn || sB.noJumpIn || sA.noJumpOut || sB.noJumpOut ||
          sA.beatStartIndex < 0 || sB.beatStartIndex < 0 ||
          !sectionTemposCompatible(sA, sB)) {
        continue;
      }

      const lenA = sA.beatEndIndex - sA.beatStartIndex + 1;
      const lenB = sB.beatEndIndex - sB.beatStartIndex + 1;
      let startBeatA = sA.beatStartIndex;
      let startBeatB = sB.beatStartIndex;
      let alignLen = Math.min(lenA, lenB);
      const extraSubPairs = [];

      if (acousticFeatures && alignLen >= 4) {
        // 1. Loudness guard: prevent quiet solo sections jumping into loud band
        if (!loudnessCompatible(
            sectionMeanRms.get(sA.id),
            sectionMeanRms.get(sB.id),
            GUARD_MAX_RMS_RATIO)) {
          continue;
        }

        const zeroSim = computeSpanSimilarity(
            acousticFeatures, startBeatA, startBeatB, alignLen);
        const first4Len = Math.min(16, alignLen);
        const zeroFirst4 = computeSpanSimilarity(
            acousticFeatures, startBeatA, startBeatB, first4Len);

        let bestShift = {
          barShift: 0,
          bA: startBeatA,
          bB: startBeatB,
          len: alignLen,
          combined: zeroSim.combined,
          chroma: zeroSim.chroma,
        };

        // 2. Scan +/- 1..4 downbeat bar shifts on sB to heal Gemini drift,
        // keeping the shifted span strictly disjoint from [startBeatA,
        // startBeatA + alignLen - 1] so adjacent twins never self-overlap.
        for (let barShift = -GUARD_MAX_BAR_DRIFT;
            barShift <= GUARD_MAX_BAR_DRIFT; barShift++) {
          if (barShift === 0) {
            continue;
          }
          const candB = sB.beatStartIndex + barShift * 4;
          const disjointFromA = candB + alignLen <= startBeatA ||
              candB >= startBeatA + alignLen;
          if (candB < 0 || candB + alignLen > beats.length ||
              !disjointFromA || !beats[candB].isDownbeat) {
            continue;
          }
          const candSec = sections[beats[candB].sectionIndex];
          if (!candSec || candSec.noJumpIn || candSec.noJumpOut ||
              !sectionTemposCompatible(sA, candSec)) {
            continue;
          }
          const sc = computeSpanSimilarity(
              acousticFeatures, startBeatA, candB, alignLen);
          if (sc.valid && sc.combined > bestShift.combined) {
            bestShift = {
              barShift,
              bA: startBeatA,
              bB: candB,
              len: alignLen,
              combined: sc.combined,
              chroma: sc.chroma,
            };
          }
        }

        // 3. For unequal-length twins (e.g. 7-bar intro vs 4-bar groove, or a
        // merged 20-bar verse vs an 8-bar verse), scan all internal downbeat
        // offsets inside the longer section.
        const internalHits = [];
        if (lenA !== lenB && alignLen >= 16) {
          const aLonger = lenA > lenB;
          const longSec = aLonger ? sA : sB;
          for (let b = longSec.beatStartIndex;
              b <= longSec.beatEndIndex - alignLen + 1; b++) {
            if (!beats[b].isDownbeat) {
              continue;
            }
            const candA = aLonger ? b : sA.beatStartIndex;
            const candB = aLonger ? sB.beatStartIndex : b;
            const sc = computeSpanSimilarity(
                acousticFeatures, candA, candB, alignLen);
            if (!sc.valid) {
              continue;
            }
            internalHits.push({
              posInLong: b,
              bA: candA,
              bB: candB,
              combined: sc.combined,
              chroma: sc.chroma,
            });
            if (b !== longSec.beatStartIndex &&
                sc.combined > bestShift.combined) {
              bestShift = {
                barShift: Math.round((b - longSec.beatStartIndex) / 4),
                bA: candA,
                bB: candB,
                len: alignLen,
                combined: sc.combined,
                chroma: sc.chroma,
              };
            }
          }
        }

        // Apply healed shift only when it moves a boundary and decisively
        // outscores 0-shift.
        const movedBoundary =
            bestShift.bA !== startBeatA || bestShift.bB !== startBeatB;
        const shouldHeal =
            movedBoundary &&
            (bestShift.combined - zeroSim.combined) >=
                GUARD_HEAL_MIN_COMB_GAIN &&
            (bestShift.chroma - zeroSim.chroma) >= GUARD_HEAL_MIN_CHROMA_GAIN &&
            bestShift.combined >= GUARD_HEAL_MIN_COMB &&
            bestShift.chroma >= GUARD_HEAL_MIN_CHROMA;

        if (shouldHeal) {
          startBeatA = bestShift.bA;
          startBeatB = bestShift.bB;
          alignLen = bestShift.len;
        } else if (zeroSim.valid) {
          // 4. Chord-mismatch veto with +/-1..2-bar local-peak preservation:
          // sparse rhythmic rap verses genuinely peak at 0-shift and pass;
          // soloing lead instruments over the same backing bed (low timbre,
          // moderate chroma) also pass; mis-paired halves of a 16-bar synth/
          // band chord progression (high timbre, weak chroma, non-peak) are
          // vetoed cleanly.
          let maxNearbyComb = -Infinity;
          for (const dBar of [-2, -1, 1, 2]) {
            const cB = sB.beatStartIndex + dBar * 4;
            const disjointFromA = cB + alignLen <= startBeatA ||
                cB >= startBeatA + alignLen;
            if (cB >= 0 && cB + alignLen <= beats.length &&
                disjointFromA && beats[cB].isDownbeat) {
              const ns = computeSpanSimilarity(
                  acousticFeatures, startBeatA, cB, alignLen);
              if (ns.valid && ns.combined > maxNearbyComb) {
                maxNearbyComb = ns.combined;
              }
            }
          }
          const isLocalPeak = maxNearbyComb === -Infinity ||
              (zeroSim.combined >= maxNearbyComb + GUARD_LOCAL_PEAK_MARGIN);
          const effChroma = Math.max(zeroSim.chroma, zeroFirst4.chroma);
          const isSoloOverSameBed =
              zeroSim.timbre < 0.35 && zeroSim.chroma >= 0.32;
          if (songHasHighHarmonyTwins &&
              !isLocalPeak &&
              !isSoloOverSameBed &&
              effChroma < 0.48 &&
              zeroSim.chroma < 0.44 &&
              zeroSim.combined < unrelatedMedian + 0.05) {
            continue;
          }

          // 5. Prefix trim ONLY when the full-span match actually diverges
          // (`zeroSim.combined < 0.42`) while the opening 4 bars match
          // strongly (e.g. 8-bar horn riff vs 12-bar horn+solo). Healthy
          // unequal-length choruses (`>= 0.42`) keep their full aligned span.
          if (lenA !== lenB && alignLen >= 32 &&
              zeroSim.combined < 0.42 &&
              zeroFirst4.valid && zeroFirst4.chroma >= 0.58 &&
              zeroFirst4.combined >= zeroSim.combined + 0.14) {
            alignLen = first4Len;
          }
        }

        // 6. Multi-match recovery inside merged long sections (e.g. a 20-bar
        // merged Verse 1+2 vs an 8-bar Verse 3): keep every additional
        // non-overlapping strong downbeat match inside the longer section and
        // link those embedded repeats to each other as well.
        if (internalHits.length > 1 &&
            Math.max(lenA, lenB) >= alignLen * 1.5) {
          const aLonger = lenA > lenB;
          const primaryPos = aLonger ? startBeatA : startBeatB;
          const pickedPositions = [primaryPos];
          const minSubComb = Math.max(0.48, unrelatedMedian + 0.12);
          const sortedHits = internalHits
              .slice()
              .sort((u, v) => v.combined - u.combined);
          for (const hit of sortedHits) {
            if (hit.combined < minSubComb || hit.chroma < 0.48) {
              continue;
            }
            const overlapsPicked = pickedPositions.some(
                (p) => Math.abs(hit.posInLong - p) < alignLen);
            if (overlapsPicked) {
              continue;
            }
            pickedPositions.push(hit.posInLong);
            extraSubPairs.push({bA: hit.bA, bB: hit.bB, len: alignLen});
          }
          // Link multiple recovered repeats inside the merged section itself.
          for (let pIdx = 0; pIdx < pickedPositions.length; pIdx++) {
            for (let qIdx = pIdx + 1; qIdx < pickedPositions.length; qIdx++) {
              extraSubPairs.push({
                bA: pickedPositions[pIdx],
                bB: pickedPositions[qIdx],
                len: alignLen,
              });
            }
          }
        }
      }

      for (let k = 0; k + 1 < alignLen; k++) {
        addEdge(startBeatA + k, startBeatB + k + 1);
        addEdge(startBeatB + k, startBeatA + k + 1);
      }
      for (const extra of extraSubPairs) {
        for (let k = 0; k + 1 < extra.len; k++) {
          addEdge(extra.bA + k, extra.bB + k + 1);
          addEdge(extra.bB + k, extra.bA + k + 1);
        }
      }
    }
  }

  // Rules B & C run in Gemini Hybrid mode (`strictBeatLock === false`) and
  // are skipped when the user enables Strict Twins Only mode.
  if (!strictBeatLock) {
    // Rule B (Guarded 4-Bar Cyclic Vamp Loops): Loop compatible 4-bar phrases
    // within cyclic instrumental sections AND across distinct cyclic vamps that
    // share the same backing bed (`harmonicGroup`) and tempo.
    const vampPhrasesByBed = new Map();
    const minLoopSim = Math.max(VAMP_LOOP_MIN_SIM, unrelatedMedian);
    for (const sec of sections) {
      if (!sec.isCyclicVamp || sec.noJumpIn || sec.noJumpOut ||
          sec.beatStartIndex < 0) {
        continue;
      }
      const downbeats = [];
      for (let b = sec.beatStartIndex; b <= sec.beatEndIndex; b++) {
        if (beats[b].isDownbeat) {
          downbeats.push(b);
        }
      }
      if (downbeats.length < 4) {
        continue;
      }
      // Collect complete 4-bar phrases (start + exact phrase exit beat) so
      // non-multiple-of-4 vamps always exit on true 4-bar cycle boundaries.
      const phrases = [];
      for (let p = 0; p + 4 <= downbeats.length; p += 4) {
        const startBeat = downbeats[p];
        const hasNextPhraseDb = p + 4 < downbeats.length;
        const endBeat = hasNextPhraseDb ?
            downbeats[p + 4] - 1 :
            sec.beatEndIndex;
        const nextAfterEnd = endBeat + 1 < beats.length ?
            beats[endBeat + 1] :
            null;
        const cleanBarEnd = nextAfterEnd ?
            nextAfterEnd.isDownbeat :
            (beats[endBeat].beatInBar >= 2);
        if (endBeat - startBeat + 1 >= 12 && cleanBarEnd) {
          phrases.push({sec, startBeat, endBeat});
        }
      }
      if (phrases.length === 0) {
        continue;
      }
      const bedKey = getBedKey(sec);
      if (!vampPhrasesByBed.has(bedKey)) {
        vampPhrasesByBed.set(bedKey, []);
      }
      for (const phrase of phrases) {
        vampPhrasesByBed.get(bedKey).push(phrase);
      }
    }

    for (const bedPhrases of vampPhrasesByBed.values()) {
      if (bedPhrases.length < 2) {
        continue;
      }
      for (let a = 0; a < bedPhrases.length; a++) {
        const phraseA = bedPhrases[a];
        const srcExitBeat = phraseA.endBeat;
        const srcNextBarStart = srcExitBeat + 1;
        const lenPhraseA = phraseA.endBeat - phraseA.startBeat + 1;
        for (let b = 0; b < bedPhrases.length; b++) {
          if (a === b) {
            continue;
          }
          const phraseB = bedPhrases[b];
          if (!sectionTemposCompatible(phraseA.sec, phraseB.sec)) {
            continue;
          }
          const dstBarStart = phraseB.startBeat;
          if (Math.abs(dstBarStart - srcExitBeat) < 12) {
            continue;
          }
          if (acousticFeatures) {
            const rmsA = beatRms ? beatRms[srcExitBeat] : 0;
            const rmsB = beatRms ? beatRms[dstBarStart] : 0;
            if (!loudnessCompatible(rmsA, rmsB, VAMP_LOOP_MAX_RMS_RATIO)) {
              continue;
            }
            const lenPhraseB = phraseB.endBeat - phraseB.startBeat + 1;
            const phraseCmpLen = Math.min(lenPhraseA, lenPhraseB);
            const simPhrase = computeSpanSimilarity(
                acousticFeatures, phraseA.startBeat, dstBarStart,
                phraseCmpLen);
            const barCmpLen = Math.min(4, beats.length - dstBarStart);
            const simNext = srcNextBarStart + barCmpLen <= beats.length &&
                barCmpLen > 0 ?
                computeSpanSimilarity(
                    acousticFeatures, srcNextBarStart, dstBarStart, barCmpLen) :
                simPhrase;
            // Allow soloing lead instruments over the same backing bed across
            // distinct sections when harmony is reasonable even if timbre
            // differs; require `minLoopSim` for internal same-section loops.
            const isCrossVampSolo =
                phraseA.sec.id !== phraseB.sec.id &&
                simPhrase.valid && simPhrase.chroma >= 0.36;
            if (!isCrossVampSolo &&
                (!simPhrase.valid || simPhrase.combined < minLoopSim) &&
                (!simNext.valid || simNext.combined < minLoopSim)) {
              continue;
            }
          }
          addEdge(srcExitBeat, dstBarStart);
        }
      }
    }

    // Rule C (Clean Section-End Transitions): On the final beat of a section,
    // land on Beat 1 of any compatible `jumpTo` target (skipping the trivial
    // sequential next beat), connecting isolated islands into one endless loop.
    for (const sec of sections) {
      if (sec.noJumpOut || sec.beatEndIndex < 0 || !Array.isArray(sec.jumpTo)) {
        continue;
      }
      const exitBeat = sec.beatEndIndex;
      const nextSeq = exitBeat + 1 < beats.length ? beats[exitBeat + 1] : null;
      const isCleanBarEnd = nextSeq ?
          nextSeq.isDownbeat :
          (beats[exitBeat].beatInBar >= 2);
      if (!isCleanBarEnd) {
        continue;
      }
      for (const dstId of sec.jumpTo) {
        const dstSec = sectionById.get(dstId);
        if (!dstSec || dstSec.noJumpIn || dstSec.beatStartIndex < 0) {
          continue;
        }
        if (dstSec.beatStartIndex === exitBeat + 1) {
          continue;
        }
        if (!loudnessCompatible(
            sectionMeanRms.get(sec.id),
            sectionMeanRms.get(dstSec.id),
            GUARD_MAX_RMS_RATIO)) {
          continue;
        }
        addEdge(exitBeat, dstSec.beatStartIndex);
      }
    }
  }

  // Rule D: Meter-safe fallback for tracks without twin/vamp edges (e.g., a
  // dropped track analyzed only with BeatThis). Links Beat 4 (beat immediately
  // preceding a downbeat) to Beat 1 (downbeat) on matching 4-bar phrases.
  if (edgeCount === 0) {
    const downbeatOrdinal = new Map();
    let ord = 0;
    for (const b of beats) {
      if (b.isDownbeat) {
        downbeatOrdinal.set(b.index, ord++);
      }
    }

    const dstDownbeats = beats.filter((b) => {
      const sec = sections[b.sectionIndex];
      return b.isDownbeat && (!sec || !sec.noJumpIn);
    });

    for (let i = 0; i < beats.length - 1; i++) {
      const src = beats[i];
      const nextBeat = beats[i + 1];
      const srcSec = sections[src.sectionIndex];
      if (!nextBeat.isDownbeat || (srcSec && srcSec.noJumpOut)) {
        continue;
      }
      const nextOrd = downbeatOrdinal.get(nextBeat.index);
      if (nextOrd === undefined) {
        continue;
      }
      for (const dst of dstDownbeats) {
        const dstOrd = downbeatOrdinal.get(dst.index);
        if (dstOrd !== undefined &&
            Math.abs(nextOrd - dstOrd) >= 4 &&
            nextOrd % 4 === dstOrd % 4) {
          addEdge(i, dst.index);
        }
      }
    }
  }

  // Rule E (Universal Trap-Island Prevention via Reverse Graph Reachability):
  // Find the set of beats before the fade-out horizon that can still reach
  // back to the first half of the song (using forward sequential steps + jump
  // edges). Placing `loopGuardBeatIndex` on the last beat with an outgoing
  // escape edge inside this reachable set prevents playback from ever getting
  // trapped in a one-way outro, tempo-shift island, or key-changed coda.
  let maxPlayableIdx = beats.length - 1;
  while (maxPlayableIdx > 0 && beats[maxPlayableIdx].start > fadeHorizonSec) {
    maxPlayableIdx -= 1;
  }

  const returnCutoff = Math.max(
      Math.min(maxPlayableIdx, 8),
      Math.floor((maxPlayableIdx + 1) * 0.55));
  // Build reverse adjacency list (restricted to beats <= maxPlayableIdx).
  const revAdj = Array.from({length: beats.length}, () => []);
  for (let u = 0; u <= maxPlayableIdx; u++) {
    if (u + 1 <= maxPlayableIdx) {
      revAdj[u + 1].push(u);
    }
    for (const v of beats[u].jumps) {
      if (v >= 0 && v <= maxPlayableIdx) {
        revAdj[v].push(u);
      }
    }
  }

  // Seed BFS with beats in the main body [0..returnCutoff] that have an
  // incoming backward jump from later in the song (or all of [0..returnCutoff]
  // when checking escape from late sections).
  const canReturn = new Uint8Array(beats.length);
  const queue = [];
  for (let b = 0; b <= returnCutoff; b++) {
    canReturn[b] = 1;
    queue.push(b);
  }
  let head = 0;
  while (head < queue.length) {
    const curr = queue[head++];
    for (const prev of revAdj[curr]) {
      if (!canReturn[prev]) {
        canReturn[prev] = 1;
        queue.push(prev);
      }
    }
  }

  // Pick the last beat <= maxPlayableIdx that has an outgoing jump leading
  // strictly into a returnable beat earlier than itself.
  let loopGuardBeatIndex = -1;
  for (let i = maxPlayableIdx; i >= 0; i--) {
    if (!canReturn[i] || beats[i].jumps.length === 0) {
      continue;
    }
    const hasEscape = beats[i].jumps.some(
        (dst) => dst < i && Boolean(canReturn[dst]));
    if (hasEscape) {
      loopGuardBeatIndex = i;
      break;
    }
  }

  // Prune any jump edge that leads from a reachable beat into an unreachable
  // dead-end tail so random jumps cannot bypass `loopGuardBeatIndex`.
  if (loopGuardBeatIndex >= 0) {
    edgeCount = 0;
    for (let i = 0; i < beats.length; i++) {
      if (canReturn[i] && beats[i].jumps.length > 0) {
        beats[i].jumps = beats[i].jumps.filter(
            (dst) => dst <= loopGuardBeatIndex && Boolean(canReturn[dst]));
      }
      edgeCount += beats[i].jumps.length;
    }
  }

  if (loopGuardBeatIndex === -1) {
    for (let i = maxPlayableIdx; i >= 0; i--) {
      if (beats[i].jumps.length > 0) {
        loopGuardBeatIndex = i;
        break;
      }
    }
  }
  if (loopGuardBeatIndex === -1) {
    for (let i = beats.length - 1; i >= 0; i--) {
      if (beats[i].jumps.length > 0) {
        loopGuardBeatIndex = i;
        break;
      }
    }
  }

  // Ultimate guarantee: if a tiny track still has zero edges anywhere, add an
  // explicit wrap-around edge from the last beat back to the first downbeat.
  if (loopGuardBeatIndex === -1) {
    const lastIdx = beats.length - 1;
    const firstDownbeat = beats.find((b) => b.isDownbeat);
    const wrapTarget = firstDownbeat ? firstDownbeat.index : 0;
    beats[lastIdx].jumps.push(wrapTarget);
    edgeCount += 1;
    loopGuardBeatIndex = lastIdx;
  }

  return {edgeCount, loopGuardBeatIndex};
}

/**
 * Detects whether a track is in 3/4 time by taking the mode beats-per-bar
 * between consecutive downbeats (resilient to occasional missed downbeats).
 *
 * @param {!Array<!Object>} beats Enriched beat objects.
 * @return {boolean} True when the dominant bar length is 3 beats.
 */
function detectThreeFourMeter(beats) {
  const counts = new Map();
  let lastDbIdx = -1;
  for (let i = 0; i < beats.length; i++) {
    if (beats[i].isDownbeat) {
      if (lastDbIdx >= 0) {
        const barLen = i - lastDbIdx;
        if (barLen >= 2 && barLen <= 7) {
          counts.set(barLen, (counts.get(barLen) || 0) + 1);
        }
      }
      lastDbIdx = i;
    }
  }
  let modeLen = 4;
  let bestFreq = 0;
  for (const [len, freq] of counts.entries()) {
    if (freq > bestFreq) {
      bestFreq = freq;
      modeLen = len;
    }
  }
  return bestFreq >= 2 && modeLen === 3;
}

/**
 * Computes the list of musical phrase lengths (in beats) for a given tempo,
 * meter, and user jump-frequency setting.
 *
 * @param {number} medianBpm Track median tempo in BPM.
 * @param {boolean} isThreeFour True if dominant meter is 3/4.
 * @param {number} jumpChance User frequency control in [0, 1].
 * @return {!Array<number>} Non-empty array of valid phrase lengths in beats.
 */
function buildPhrasePool(medianBpm, isThreeFour, jumpChance) {
  const safeBpm = Number.isFinite(medianBpm) && medianBpm > 20 ?
      medianBpm :
      120.0;
  let maxSeqLen = Math.max(16, Math.round((safeBpm / 120.0) * 48.0));
  maxSeqLen -= maxSeqLen % 4;

  let basePool;
  if (jumpChance >= 0.70) {
    basePool = SHORT_PHRASE_AMOUNTS.slice();
  } else if (jumpChance <= 0.20) {
    const cap = Math.max(32, maxSeqLen);
    basePool = LONG_PHRASE_AMOUNTS.filter((x) => x <= cap);
  } else {
    basePool = BASE_PHRASE_AMOUNTS.filter((x) => x <= maxSeqLen);
  }

  if (basePool.length === 0) {
    basePool = [Math.max(12, maxSeqLen)];
  }
  if (isThreeFour) {
    basePool = basePool.map((x) => Math.max(6, Math.round(x * 0.75)));
  }
  return basePool;
}

/**
 * Rolls the next bar-aligned phrase length for a policy at `beatIdx`.
 *
 * Aligns `minSequenceLen` to a bar end (e.g., Beat 4 in 4/4 or Beat 3 in 3/4)
 * relative to `policy.currentSequence` so both fresh phrases (`currentSequence
 * === 0`) and mid-phrase slider adjustments finish cleanly on a bar boundary.
 *
 * @param {!Object} policy Mutable JukeboxPolicy state object.
 * @param {!Array<!Object>} beats Track beat array.
 * @param {number} beatIdx Beat index where the new/updated phrase applies.
 * @param {(function(): number)=} rng Optional random generator in [0, 1).
 * @return {number} Aligned `minSequenceLen` in beats (>= 1).
 */
export function rollNextPhraseLength(
    policy, beats, beatIdx, rng = Math.random) {
  const pool = buildPhrasePool(
      policy.medianBpm, policy.isThreeFour, policy.jumpChance);
  const chosen = pool[Math.floor(rng() * pool.length)];
  const beat = beats[beatIdx];
  const barLen = policy.isThreeFour ? 3 : 4;
  const rawBeatInBar = beat && Number.isFinite(beat.beatInBar) ?
      Math.max(0, Math.floor(beat.beatInBar)) :
      0;
  const beatInBar = rawBeatInBar % barLen;
  const curSeq = Math.max(0, Math.floor(policy.currentSequence || 0));
  const nextBarEndSeq = curSeq + (barLen - beatInBar);
  const extraBars = Math.floor(Math.max(0, chosen - nextBarEndSeq) / barLen);
  const aligned = Math.max(1, nextBarEndSeq + extraBars * barLen);
  policy.minSequenceLen = aligned;
  return aligned;
}

/**
 * Creates a fresh stateful Jukebox playback policy from a track's beat graph.
 *
 * Derives median tempo, 3/4 meter flag, sparsity-aware Soft Panic threshold,
 * bounded play history, and initial bar-aligned phrase countdown.
 *
 * @param {!Array<!Object>} beats Enriched beat array (may be empty).
 * @param {{
 *   jumpChance: (number|undefined),
 *   loopGuardBeatIndex: (number|undefined),
 *   medianBpm: (number|undefined),
 *   startBeatIndex: (number|undefined),
 *   rng: ((function(): number)|undefined)
 * }=} optConfig Optional policy overrides.
 * @return {!Object} Mutable JukeboxPolicy state object.
 */
export function createJukeboxPolicy(beats, optConfig = {}) {
  const safeBeats = Array.isArray(beats) ? beats : [];
  const songLength = safeBeats.length;

  // Derive medianBpm from explicit config or beat intervals (120 BPM fallback).
  let medianBpm = Number(optConfig.medianBpm);
  if (!Number.isFinite(medianBpm) || medianBpm <= 0) {
    const intervals = [];
    for (let i = 1; i < songLength; i++) {
      const dt = safeBeats[i].start - safeBeats[i - 1].start;
      if (dt > 0.2 && dt < 1.5) {
        intervals.push(dt);
      }
    }
    if (intervals.length > 0) {
      intervals.sort((a, b) => a - b);
      medianBpm = 60.0 / intervals[Math.floor(intervals.length / 2)];
    } else {
      medianBpm = 120.0;
    }
  }

  let totalEdges = 0;
  for (const b of safeBeats) {
    if (Array.isArray(b.jumps)) {
      totalEdges += b.jumps.length;
    }
  }
  const avgCandidates = songLength > 0 ? totalEdges / songLength : 1.0;
  const baseline = songLength * 0.10;
  const sparsityAdjusted = baseline * (2.5 / Math.max(0.25, avgCandidates));
  const maxCap = Math.max(8, Math.floor(songLength * 0.20));
  const maxBeatsBetweenJumps = Math.max(
      8, Math.min(maxCap, Math.floor(sparsityAdjusted)));

  const jumpChance = optConfig.jumpChance !== undefined ?
      Math.max(0, Math.min(1, Number(optConfig.jumpChance) || 0)) :
      0.35;
  const maxBeatIdx = Math.max(0, songLength - 1);
  const loopGuardBeatIndex = Number.isFinite(optConfig.loopGuardBeatIndex) &&
      optConfig.loopGuardBeatIndex >= 0 ?
      Math.min(maxBeatIdx, Math.floor(optConfig.loopGuardBeatIndex)) :
      maxBeatIdx;

  const policy = {
    songLength,
    medianBpm,
    isThreeFour: detectThreeFourMeter(safeBeats),
    jumpChance,
    loopGuardBeatIndex,
    maxBeatsBetweenJumps,
    playHistory: [],
    currentSequence: 0,
    minSequenceLen: 16,
    beatsSinceJump: 0,
  };

  const rawStart = Number.isFinite(optConfig.startBeatIndex) ?
      Math.floor(optConfig.startBeatIndex) :
      0;
  const startIdx = Math.max(0, Math.min(maxBeatIdx, rawStart));
  if (songLength > 0) {
    rollNextPhraseLength(policy, safeBeats, startIdx, optConfig.rng);
  }
  return policy;
}

/**
 * Records a completed beat index into the bounded FIFO play-history queue.
 *
 * @param {!Object} policy Mutable JukeboxPolicy state.
 * @param {number} beatIndex Completed beat index.
 */
export function recordPlayedBeat(policy, beatIndex) {
  if (!policy || policy.songLength <= 0) {
    return;
  }
  policy.playHistory.push(beatIndex);
  while (policy.playHistory.length > policy.songLength) {
    policy.playHistory.shift();
  }
}

/**
 * Selects the best jump candidate ranked stalest-first, then farthest-first,
 * subject to a minimum recency threshold fraction of `songLength`.
 *
 * @param {!Array<number>} candidates Candidate destination beat indices.
 * @param {number} currentBeatIndex Current beat index.
 * @param {!Array<number>} playHistory Bounded FIFO history of played beats.
 * @param {number} songLength Total beats in the song.
 * @param {number} thresholdFraction Minimum recency age fraction (e.g. 0.25).
 * @return {?number} Best candidate beat index, or null if none pass filter.
 */
export function selectRankedCandidate(
    candidates, currentBeatIndex, playHistory, songLength, thresholdFraction) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return null;
  }
  const minScore = thresholdFraction < 0 ?
      -1 :
      Math.floor(songLength * thresholdFraction);

  let bestId = null;
  let bestScore = -1;
  let bestDist = -1;

  for (const candId of candidates) {
    const pos = playHistory.lastIndexOf(candId);
    // Never-played beats receive the maximum possible recency score.
    const recencyScore = pos === -1 ?
        songLength :
        (playHistory.length - 1 - pos);
    if (recencyScore <= minScore) {
      continue;
    }
    const distance = Math.abs(currentBeatIndex - candId);
    if (recencyScore > bestScore ||
        (recencyScore === bestScore && distance > bestDist)) {
      bestScore = recencyScore;
      bestDist = distance;
      bestId = candId;
    }
  }
  return bestId;
}

/**
 * Picks a safe Smart Loop fallback beat skipping quiet/unconnected intros
 * while never wrapping onto `loopGuardBeatIndex` or into a dead-end tail.
 *
 * @param {!Array<!Object>} beats Track beat array.
 * @param {number} currentBeatIndex Current beat index triggering wrap.
 * @param {number} loopGuardBeatIndex Loop guard boundary beat index.
 * @return {number} Safe wrap-around destination beat index.
 */
function pickSmartLoopTarget(beats, currentBeatIndex, loopGuardBeatIndex) {
  const upperBound = Math.min(
      beats.length, currentBeatIndex, loopGuardBeatIndex);
  for (let i = 0; i < upperBound; i++) {
    if (Array.isArray(beats[i].jumps) && beats[i].jumps.length > 0) {
      return i;
    }
  }
  for (let i = 0; i < upperBound; i++) {
    if (beats[i].isDownbeat) {
      return i;
    }
  }
  return 0;
}

/**
 * Advances the stateful Jukebox policy by one completed beat and decides the
 * next beat to schedule.
 *
 * Implements Rust's increment-then-check phrase countdown, 25% recency filter,
 * stalest-first / farthest-first ranking, Soft Panic relaxation (5%), and
 * guarded Smart Loop wrap-around.
 *
 * @param {!Object} policy Mutable JukeboxPolicy state from
 *     `createJukeboxPolicy`.
 * @param {{
 *   beats: !Array<!Object>,
 *   currentBeatIndex: number,
 *   pendingForceJump: boolean,
 *   forceLoop: (boolean|undefined),
 *   rng: ((function(): number)|undefined)
 * }} params Active beat array and manual/end-of-buffer loop flags.
 * @return {{
 *   nextBeatIndex: number,
 *   didJump: boolean,
 *   consumedForceJump: boolean,
 *   reason: string
 * }} Next beat decision and diagnostic reason string.
 */
export function stepJukeboxPolicy(policy, params) {
  const {
    beats,
    currentBeatIndex,
    pendingForceJump,
    forceLoop = false,
    rng = Math.random,
  } = params;

  if (!Array.isArray(beats) || beats.length === 0) {
    return {
      nextBeatIndex: 0,
      didJump: false,
      consumedForceJump: false,
      reason: 'empty',
    };
  }

  // 1. Record this completed beat and advance phrase counter before checking.
  recordPlayedBeat(policy, currentBeatIndex);
  policy.currentSequence += 1;

  const current = beats[currentBeatIndex];
  const jumps = current && Array.isArray(current.jumps) ? current.jumps : [];
  const sequentialNext = currentBeatIndex + 1;
  const loopGuard = policy.loopGuardBeatIndex;
  const songLen = policy.songLength || beats.length;

  /**
   * Helper attempting strict 25% -> soft 5% -> unfiltered stalest ranking.
   *
   * @param {!Array<number>} pool Candidate beat indices.
   * @return {?number} Selected beat index or null.
   */
  const pickWithCascade = (pool) => {
    const strictPick = selectRankedCandidate(
        pool, currentBeatIndex, policy.playHistory,
        songLen, MIN_RECENCY_THRESHOLD);
    if (strictPick !== null) {
      return strictPick;
    }
    const softPick = selectRankedCandidate(
        pool, currentBeatIndex, policy.playHistory,
        songLen, PANIC_RECENCY_THRESHOLD);
    if (softPick !== null) {
      return softPick;
    }
    return selectRankedCandidate(
        pool, currentBeatIndex, policy.playHistory, songLen, -1);
  };

  // 2. End-of-track loop guard: always escape strictly backward before
  // `loopGuard` so playback never advances or ping-pongs inside a faded outro.
  const mustLoop = Boolean(forceLoop) ||
      currentBeatIndex >= loopGuard ||
      sequentialNext >= beats.length;
  if (mustLoop) {
    let target = null;
    let reason = 'loop_guard';
    const safeUpper = Math.min(currentBeatIndex, loopGuard);
    if (jumps.length > 0) {
      const backward = jumps.filter((idx) => idx >= 0 && idx < safeUpper);
      if (backward.length > 0) {
        target = pickWithCascade(backward);
      }
    }
    if (target === null) {
      target = pickSmartLoopTarget(beats, currentBeatIndex, loopGuard);
      reason = 'smart_loop';
    }
    policy.beatsSinceJump = 0;
    policy.currentSequence = 0;
    rollNextPhraseLength(policy, beats, target, rng);
    return {
      nextBeatIndex: target,
      didJump: true,
      consumedForceJump: pendingForceJump,
      reason,
    };
  }

  // 3. Manual "Jump Now": fires immediately on first eligible beat with edges.
  if (pendingForceJump && jumps.length > 0) {
    const target = pickWithCascade(jumps);
    if (target !== null) {
      policy.beatsSinceJump = 0;
      policy.currentSequence = 0;
      rollNextPhraseLength(policy, beats, target, rng);
      return {
        nextBeatIndex: target,
        didJump: true,
        consumedForceJump: true,
        reason: 'manual_jump',
      };
    }
  }

  // 4. Autonomous musical phrase countdown + Soft Panic mode (when active).
  const canAutoJump = policy.jumpChance > 0;
  const effectivePanicThreshold = Math.max(
      policy.maxBeatsBetweenJumps, policy.minSequenceLen);
  const inPanicMode = canAutoJump &&
      policy.beatsSinceJump >= effectivePanicThreshold;
  const phraseComplete = canAutoJump &&
      policy.currentSequence >= policy.minSequenceLen;

  if ((phraseComplete || inPanicMode) && jumps.length > 0) {
    const threshold = inPanicMode ?
        PANIC_RECENCY_THRESHOLD :
        MIN_RECENCY_THRESHOLD;
    const target = selectRankedCandidate(
        jumps, currentBeatIndex, policy.playHistory, songLen, threshold);
    if (target !== null) {
      policy.beatsSinceJump = 0;
      policy.currentSequence = 0;
      rollNextPhraseLength(policy, beats, target, rng);
      return {
        nextBeatIndex: target,
        didJump: true,
        consumedForceJump: false,
        reason: inPanicMode ? 'soft_panic' : 'phrase_jump',
      };
    }
  }

  // 5. Continue linearly; if a phrase ended without a fresh candidate, stay
  // armed (`currentSequence >= minSequenceLen`) while incrementing panic count.
  policy.beatsSinceJump += 1;
  return {
    nextBeatIndex: sequentialNext,
    didJump: false,
    consumedForceJump: false,
    reason: 'sequential',
  };
}
