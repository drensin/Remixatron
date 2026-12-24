/**
 * @fileoverview Unit test suite for Remixatron V4's browser remix engine,
 * acoustic mood feature extraction, Web Audio player, and ambient visualizer
 * geometry helpers.
 *
 * Run via: `node --test tests/web/remix-engine.test.mjs`
 */

import assert from 'node:assert/strict';
import test from 'node:test';

import {RemixAudioPlayer} from '../../web/js/audio-player.js';
import {
  DEFAULT_TRACK_SETTINGS,
  loadTrackSettings,
  sanitizeTrackSettings,
  saveTrackSettings,
} from '../../web/js/main.js';
import {MistEffect} from '../../web/js/mist.js';
import {
  adjustShaderErrorLines,
  assembleCustomFragmentShader,
  CUSTOM_HOST_PREFIX_LINES,
  MoodShader,
} from '../../web/js/mood-shader.js';
import {
  buildJumpGraph,
  buildVizPayload,
  computeBeatAcousticFeatures,
  computeSpanSimilarity,
  computeWaveformEnvelope,
  createJukeboxPolicy,
  detectFadeOutTime,
  inferSectionType,
  normalizeFourFourDownbeats,
  normalizeSections,
  REMIX_VARIETY_PRESETS,
  selectRankedCandidate,
  snapSectionsToDownbeats,
  stepJukeboxPolicy,
} from '../../web/js/remix-engine.js';
import {
  computeRingHitBeat,
  computeWaveformBarSegments,
  InfiniteJukeboxViz,
} from '../../web/js/viz.js';

/**
 * Generates synthetic mono sine audio for acoustic feature and guard tests.
 *
 * @param {number} durationSec Total duration in seconds.
 * @param {number} sampleRate Sample rate in Hertz.
 * @param {function(number): {freqs: !Array<number>, amp: number}} specFn
 *     Callback returning frequencies and amplitude at time `t`.
 * @return {!Float32Array} Generated PCM samples.
 */
function synthesizeAudio(durationSec, sampleRate, specFn) {
  const n = Math.floor(durationSec * sampleRate);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const {freqs, amp} = specFn(t);
    let val = 0;
    for (const f of freqs) {
      val += Math.sin(2 * Math.PI * f * t);
    }
    out[i] = freqs.length > 0 ? (val / freqs.length) * amp : 0;
  }
  return out;
}

/**
 * Creates a minimal fake Web AudioContext for deterministic Node tests.
 *
 * @return {!Object} Fake AudioContext with manual clock advancement.
 */
function createFakeAudioContext() {
  let currentTime = 0;
  const startedSources = [];
  const ctx = {
    state: 'running',
    sampleRate: 22050,
    destination: {connect() {}},
    get currentTime() {
      return currentTime;
    },
    advance(sec) {
      currentTime += sec;
    },
    async resume() {
      ctx.state = 'running';
    },
    createBuffer(channels, length, sr) {
      return {
        numberOfChannels: channels,
        length,
        sampleRate: sr,
        duration: length / sr,
        getChannelData() {
          return new Float32Array(length);
        },
      };
    },
    createGain() {
      return {
        gain: {
          value: 1,
          setValueAtTime() {},
          setValueCurveAtTime() {},
          cancelScheduledValues() {},
        },
        connect() {},
        disconnect() {},
      };
    },
    createBufferSource() {
      const src = {
        buffer: null,
        onended: null,
        startedAt: null,
        offset: null,
        stoppedAt: null,
        connect() {},
        disconnect() {},
        start(when = 0, offset = 0) {
          src.startedAt = when;
          src.offset = offset;
          startedSources.push(src);
        },
        stop(when = 0) {
          src.stoppedAt = when;
        },
      };
      return src;
    },
    startedSources,
  };
  return ctx;
}

test('normalizeSections handles unsorted, overlapping, and gapped spans',
    () => {
  const sections = normalizeSections([
    {id: 'b', label: 'Chorus 1', start: 20, end: 40},
    {id: 'a', label: 'Verse 1', start: 2, end: 22},
  ], 50);
  assert.equal(sections[0].start, 0);
  assert.equal(sections[0].sectionType, 'transition');
  assert.equal(sections[1].id, 'a');
  assert.equal(sections[2].start, 22);
  assert.equal(sections[sections.length - 1].end, 50);
});

test('inferSectionType strips trailing occurrence numbers consistently', () => {
  assert.equal(inferSectionType('Chorus 1'), 'chorus');
  assert.equal(inferSectionType('Verse 3'), 'verse');
  assert.equal(inferSectionType('Horn Riff Intro'), 'horn_riff_intro');
});

test('normalizeFourFourDownbeats removes Beat-3 half-bar artifacts', () => {
  const beats = [];
  const rawDownbeats = [];
  for (let i = 0; i < 64; i++) {
    const t = i * 0.5;
    beats.push(t);
    if (i % 4 === 0 || i === 18) {
      rawDownbeats.push(t);
    }
  }
  const cleaned = normalizeFourFourDownbeats(beats, rawDownbeats);
  assert.ok(!cleaned.includes(18 * 0.5));
  assert.equal(cleaned.length, 16);
});

test('REMIX_VARIETY_PRESETS hit exact buildPhrasePool cutoffs', () => {
  assert.equal(REMIX_VARIETY_PRESETS.infrequent, 0.15);
  assert.equal(REMIX_VARIETY_PRESETS.balanced, 0.35);
  assert.equal(REMIX_VARIETY_PRESETS.often, 0.75);
  assert.ok(REMIX_VARIETY_PRESETS.infrequent <= 0.20);
  assert.ok(REMIX_VARIETY_PRESETS.balanced > 0.20 &&
      REMIX_VARIETY_PRESETS.balanced < 0.70);
  assert.ok(REMIX_VARIETY_PRESETS.often >= 0.70);
});

test('computeBeatAcousticFeatures extracts positive energy & centroid', () => {
  const sr = 22050;
  // Beat 0: loud low bass (110 Hz); Beat 1: quiet bright treble (4000 Hz).
  const audio = synthesizeAudio(1.0, sr, (t) => {
    if (t < 0.5) {
      return {freqs: [110, 220], amp: 0.9};
    }
    return {freqs: [3500, 5000], amp: 0.3};
  });
  const beats = [
    {start: 0.0, end: 0.5},
    {start: 0.5, end: 1.0},
  ];
  const feat = computeBeatAcousticFeatures(audio, sr, beats);
  assert.ok(feat);
  assert.equal(feat.energy.length, 2);
  assert.equal(feat.centroid.length, 2);
  // Loud bass beat has peak energy 1.0 and low spectral centroid.
  assert.ok(feat.energy[0] > 0.95);
  assert.ok(feat.energy[1] > 0.2 && feat.energy[1] < 0.5);
  assert.ok(feat.centroid[0] >= 0 && feat.centroid[0] < 0.35);
  // Bright treble beat has much higher centroid than bass beat.
  assert.ok(feat.centroid[1] > 0.7 && feat.centroid[1] <= 1.0);
  assert.ok(feat.centroid[1] > feat.centroid[0] + 0.4);
});

test('snapSectionsToDownbeats sets mood fields and honors server bars',
    () => {
  const sr = 22050;
  const audio = synthesizeAudio(16.0, sr, (t) => ({
    freqs: t < 8.0 ? [220, 440] : [880, 1760],
    amp: t < 8.0 ? 0.5 : 0.9,
  }));
  const beatTimes = [];
  const dbTimes = [];
  for (let i = 0; i < 32; i++) {
    beatTimes.push(i * 0.5);
    if (i % 4 === 0) {
      dbTimes.push(i * 0.5);
    }
  }
  const rawSections = [
    {
      id: 'sec_1',
      label: 'Verse 1',
      sectionType: 'verse_bed',
      harmonicGroup: 'verse_bed',
      start: 0,
      end: 8,
    },
    {
      id: 'sec_2',
      label: 'Chorus 1',
      sectionType: 'chorus_bed',
      harmonicGroup: 'chorus_bed',
      start: 8,
      end: 16,
    },
  ];

  const snapped = snapSectionsToDownbeats(
      beatTimes, dbTimes, rawSections, 16.0, {
        channelData: audio,
        sampleRate: sr,
        skipDownbeatNormalization: true,
      });

  assert.equal(snapped.beats.length, 32);
  // Novelty is 1.0 strictly at section transition (beat 16) and 0 elsewhere.
  assert.equal(snapped.beats[0].novelty, 0.0);
  assert.equal(snapped.beats[15].novelty, 0.0);
  assert.equal(snapped.beats[16].novelty, 1.0);
  assert.equal(snapped.beats[17].novelty, 0.0);
  assert.ok(snapped.beats[16].energy > snapped.beats[0].energy);
  assert.ok(snapped.beats[16].centroid > snapped.beats[0].centroid);
});

test('computeWaveformEnvelope produces 720 normalized RMS bins', () => {
  const pcm = new Float32Array(7200);
  for (let i = 0; i < 3600; i++) {
    pcm[i] = 0.25;
  }
  for (let i = 3600; i < 7200; i++) {
    pcm[i] = 0.75;
  }
  const env = computeWaveformEnvelope(pcm, 720);
  assert.equal(env.length, 720);
  assert.ok(Math.abs(env[10] - 1 / 3) < 0.02);
  assert.ok(Math.abs(env[600] - 1.0) < 0.02);
});

test('buildVizPayload assigns same cluster ID to shared backing beds',
    () => {
  const sections = [
    {
      id: 'sec_1',
      label: 'Horn Riff Intro',
      sectionType: 'horn_riff_bed',
      harmonicGroup: 'horn_riff_bed',
      start: 0,
      end: 10,
    },
    {
      id: 'sec_2',
      label: 'Verse 1',
      sectionType: 'verse_bed',
      harmonicGroup: 'verse_bed',
      start: 10,
      end: 20,
    },
    {
      id: 'sec_3',
      label: 'Flute Solo',
      sectionType: 'horn_riff_bed',
      harmonicGroup: 'horn_riff_bed',
      start: 20,
      end: 30,
    },
  ];
  const beats = [
    {start: 0, duration: 0.5, sectionIndex: 0, jumps: [2], energy: 0.8,
      centroid: 0.4, novelty: 0},
    {start: 10, duration: 0.5, sectionIndex: 1, jumps: [], energy: 0.6,
      centroid: 0.5, novelty: 1},
    {start: 20, duration: 0.5, sectionIndex: 2, jumps: [0], energy: 0.85,
      centroid: 0.7, novelty: 1},
  ];
  const payload = buildVizPayload(beats, sections, 30);
  assert.equal(payload.duration, 30);
  assert.equal(payload.segments[0].label, 0);
  assert.equal(payload.segments[1].label, 1);
  // Horn Riff Intro and Flute Solo share harmonicGroup -> same ring color!
  assert.equal(payload.segments[2].label, 0);
  assert.equal(payload.beats[2].cluster, 0);
  assert.deepEqual(payload.beats[0].jump_candidates, [2]);
});

test('computeRingHitBeat maps clockwise angles and rejects center', () => {
  const beats = [
    {start: 0},
    {start: 25},
    {start: 50},
    {start: 75},
  ];
  const r = 200;
  // Center click (dist = 0) -> outside ring band -> -1.
  assert.equal(computeRingHitBeat(0, 0, r, 100, beats), -1);
  // Far outside (dist = 260) -> -1.
  assert.equal(computeRingHitBeat(0, -260, r, 100, beats), -1);
  // 12 o'clock (0, -200) -> 0s -> beat 0.
  assert.equal(computeRingHitBeat(0, -200, r, 100, beats), 0);
  // 3 o'clock (200, 0) -> 25s -> beat 1.
  assert.equal(computeRingHitBeat(200, 0, r, 100, beats), 1);
  // 6 o'clock (0, 200) -> 50s -> beat 2.
  assert.equal(computeRingHitBeat(0, 200, r, 100, beats), 2);
  // 9 o'clock (-200, 0) -> 75s -> beat 3.
  assert.equal(computeRingHitBeat(-200, 0, r, 100, beats), 3);
});

test('buildJumpGraph strictBeatLock vs loose mode and acoustic guards', () => {
  const beatTimes = [];
  const dbTimes = [];
  for (let i = 0; i < 64; i++) {
    beatTimes.push(i * 0.5);
    if (i % 4 === 0) {
      dbTimes.push(i * 0.5);
    }
  }
  const rawSections = [
    {
      id: 'v1',
      label: 'Verse 1',
      sectionType: 'verse_bed',
      harmonicGroup: 'verse_bed',
      isCyclicVamp: true,
      start: 0,
      end: 16,
      jumpTo: ['v2'],
    },
    {
      id: 'v2',
      label: 'Verse 2',
      sectionType: 'verse_bed',
      harmonicGroup: 'verse_bed',
      isCyclicVamp: true,
      start: 16,
      end: 32,
      jumpTo: ['v1'],
    },
  ];
  const snapped = snapSectionsToDownbeats(beatTimes, dbTimes, rawSections, 32);

  const loose = buildJumpGraph(snapped.beats, snapped.sections, 32, 32, {
    strictBeatLock: false,
  });
  const looseEdges = loose.edgeCount;

  const strict = buildJumpGraph(snapped.beats, snapped.sections, 32, 32, {
    strictBeatLock: true,
  });
  // Strict mode links k -> k+1 between twins only; loose adds cyclic vamp +
  // section-end transitions so loose has strictly more edges.
  assert.ok(strict.edgeCount > 0);
  assert.ok(looseEdges > strict.edgeCount);
  assert.ok(snapped.beats[0].jumps.includes(33));
});

test('computeSpanSimilarity separates matching vs dissimilar chords', () => {
  const sr = 22050;
  // 0..4s: C major (261.63, 329.63, 392.00)
  // 4..8s: C major repeat
  // 8..12s: F# major (369.99, 466.16, 554.37)
  const audio = synthesizeAudio(12.0, sr, (t) => {
    if (t < 8.0) {
      return {freqs: [261.63, 329.63, 392.0], amp: 0.7};
    }
    return {freqs: [369.99, 466.16, 554.37], amp: 0.7};
  });
  const beats = [];
  for (let i = 0; i < 24; i++) {
    beats.push({start: i * 0.5, end: (i + 1) * 0.5});
  }
  const feat = computeBeatAcousticFeatures(audio, sr, beats);
  const same = computeSpanSimilarity(feat, 0, 8, 8);
  const diff = computeSpanSimilarity(feat, 0, 16, 8);
  assert.ok(same.valid && diff.valid);
  assert.ok(same.chroma > 0.9);
  assert.ok(diff.chroma < 0.2);
});

test('detectFadeOutTime trims quiet ending tail on >= 60s tracks', () => {
  const sr = 1000;
  const dur = 70;
  const pcm = new Float32Array(sr * dur);
  for (let i = 0; i < sr * 60; i++) {
    pcm[i] = 0.5 * Math.sin(i * 0.1);
  }
  for (let i = sr * 60; i < sr * 70; i++) {
    pcm[i] = 0.005 * Math.sin(i * 0.1);
  }
  const beats = [];
  for (let i = 0; i < 140; i++) {
    beats.push({start: i * 0.5, end: (i + 1) * 0.5});
  }
  const horizon = detectFadeOutTime(beats, pcm, sr, dur);
  assert.ok(horizon <= 62.5 && horizon >= 58.0);
});

test('stepJukeboxPolicy and selectRankedCandidate enforce recency and guard',
    () => {
  const beats = [];
  for (let i = 0; i < 40; i++) {
    beats.push({
      index: i,
      start: i * 0.5,
      end: (i + 1) * 0.5,
      duration: 0.5,
      isDownbeat: i % 4 === 0,
      beatInBar: i % 4,
      sectionIndex: i < 20 ? 0 : 1,
      jumps: i < 20 ? [i + 20] : [i - 20],
    });
  }
  const ranked = selectRankedCandidate([10, 30], 5, [30], 40, 0.2);
  assert.equal(ranked, 10);

  const policy = createJukeboxPolicy(beats, {
    jumpChance: REMIX_VARIETY_PRESETS.often,
    loopGuardBeatIndex: 38,
    rng: () => 0.0,
  });
  let jumped = false;
  let cur = 0;
  for (let step = 0; step < 30; step++) {
    const dec = stepJukeboxPolicy(policy, {
      beats,
      currentBeatIndex: cur,
      pendingForceJump: false,
      rng: () => 0.0,
    });
    if (dec.didJump) {
      jumped = true;
      break;
    }
    cur = dec.nextBeatIndex;
  }
  assert.ok(jumped);

  const forced = stepJukeboxPolicy(policy, {
    beats,
    currentBeatIndex: 38,
    pendingForceJump: false,
    rng: () => 0,
  });
  assert.equal(forced.didJump, true);
  assert.equal(forced.reason, 'loop_guard');
});

test('RemixAudioPlayer tracks audible seqPos/seqLen and unlocks audio',
    async () => {
  const fakeCtx = createFakeAudioContext();
  const jumps = [];
  const player = new RemixAudioPlayer({
    createAudioContext: () => fakeCtx,
    useTimerWorker: false,
    onJump: (e) => jumps.push(e),
  });

  // Synchronous Safari unlock primes AudioContext with a 1-sample buffer.
  player.unlockAudio();
  assert.equal(player.getAudioContextState(), 'running');
  assert.equal(fakeCtx.startedSources.length, 1);

  const beats = [];
  for (let i = 0; i < 32; i++) {
    beats.push({
      index: i,
      start: i * 0.5,
      end: (i + 1) * 0.5,
      duration: 0.5,
      isDownbeat: i % 4 === 0,
      beatInBar: i % 4,
      sectionIndex: i < 16 ? 0 : 1,
      jumps: i < 16 ? [i + 16] : [i - 16],
    });
  }
  const buf = fakeCtx.createBuffer(1, 22050 * 16, 22050);
  player.loadTrack(buf, beats, 30);
  await player.play();

  const snap0 = player.getSnapshot();
  assert.equal(snap0.isPlaying, true);
  assert.equal(snap0.sectionIndex, 0);
  assert.equal(snap0.seqPos, 0);
  assert.ok(snap0.seqLen > 0);

  // Seek while playing updates audible beat, sectionIndex, and fires onJump.
  fakeCtx.advance(0.1);
  player.seekToBeat(20, {reason: 'click_seek'});
  fakeCtx.advance(0.05);
  const snapSeek = player.getSnapshot();
  assert.equal(snapSeek.beatIndex, 20);
  assert.equal(snapSeek.sectionIndex, 1);
  assert.equal(jumps.length, 1);
  assert.equal(jumps[0].toBeatIndex, 20);

  player.releaseAudio();
  assert.equal(player.getSnapshot().isPlaying, false);
});

test('RemixAudioPlayer handles hanging Safari resume() without deadlock',
    async () => {
  const fakeCtx = createFakeAudioContext();
  fakeCtx.state = 'interrupted';
  // Simulate iOS Safari returning a never-resolving resume() outside a gesture.
  fakeCtx.resume = () => new Promise(() => {});

  const player = new RemixAudioPlayer({
    createAudioContext: () => fakeCtx,
    useTimerWorker: false,
  });
  const beats = [
    {index: 0, start: 0, end: 0.5, duration: 0.5, isDownbeat: true,
      beatInBar: 0, sectionIndex: 0, jumps: [0]},
  ];
  const buf = fakeCtx.createBuffer(1, 22050 * 4, 22050);
  player.loadTrack(buf, beats, 0);

  // Must resolve via the 350 ms guard rather than hanging forever, and must
  // NOT falsely mark isPlaying === true while context is not 'running'.
  await player.play();
  assert.equal(player.getSnapshot().isPlaying, false);
  assert.equal(player.getAudioContextState(), 'interrupted');
});

test('computeRingHitBeat respects exact inner/outer touch band bounds', () => {
  const beats = [{start: 0}, {start: 50}];
  const r = 200;
  // Exact inner bound (radius - 36 = 164) and outer bound (radius + 24 = 224).
  assert.equal(computeRingHitBeat(0, -164, r, 100, beats), 0);
  assert.equal(computeRingHitBeat(0, -224, r, 100, beats), 0);
  assert.equal(computeRingHitBeat(0, -163, r, 100, beats), -1);
  assert.equal(computeRingHitBeat(0, -225, r, 100, beats), -1);
  assert.equal(computeRingHitBeat(0, -200, r, 100, []), -1);
});

test('snapSectionsToDownbeats acoustically snaps 1-bar drifted twins', () => {
  // Build a 24-bar (96-beat) synthetic track at 120 BPM (0.5 s/beat, 2 s/bar):
  //   B0-B4:  Chorus 1 (4 bars, distinct chord progression C -> G -> Am -> F)
  //   B4-B7:  Interlude (3 bars, true length = 3 bars!)
  //   B7-B11: Chorus 2 (4 bars, identical C -> G -> Am -> F chord progression)
  //   B11-B15: Bridge (4 bars, distinct E -> B -> C#m -> A)
  //   B15-B19: Chorus 3 (4 bars, identical C -> G -> Am -> F)
  //   B19-B24: Outro (5 bars)
  const sr = 22050;
  const totalBars = 24;
  const totalBeats = totalBars * 4;
  const durationSec = totalBeats * 0.5;
  const beatTimes = [];
  const downbeatTimes = [];
  for (let i = 0; i < totalBeats; i++) {
    beatTimes.push(i * 0.5);
    if (i % 4 === 0) {
      downbeatTimes.push(i * 0.5);
    }
  }

  // Synthesize distinct pitch-class chords per bar so chroma/timbre peaks
  // sharply at exact bar alignment.
  const barFreqs = [
    261.63, 392.00, 440.00, 349.23, // B0-B3: Chorus 1 (C, G, A, F)
    311.13, 293.66, 369.99,         // B4-B6: 3-bar Interlude (Eb, D, F#)
    261.63, 392.00, 440.00, 349.23, // B7-B10: Chorus 2 (C, G, A, F)
    329.63, 493.88, 277.18, 440.00, // B11-B14: Bridge (E, B, C#, A)
    261.63, 392.00, 440.00, 349.23, // B15-B18: Chorus 3 (C, G, A, F)
    233.08, 233.08, 233.08, 233.08, 233.08, // B19-B23: Outro (Bb)
  ];
  const pcm = new Float32Array(Math.floor(sr * durationSec));
  for (let bar = 0; bar < totalBars; bar++) {
    const f0 = barFreqs[bar];
    const startS = bar * 2 * sr;
    const endS = Math.min(pcm.length, (bar + 1) * 2 * sr);
    for (let s = startS; s < endS; s++) {
      const t = s / sr;
      pcm[s] = 0.5 * Math.sin(2 * Math.PI * f0 * t) +
          0.25 * Math.sin(2 * Math.PI * f0 * 1.5 * t);
    }
  }

  // Simulate Gemini expecting a 4-bar interlude (B4-B8), pushing Chorus 2,
  // Bridge, Chorus 3, and Outro all 1 bar late (+2.0 seconds).
  const driftedSections = [
    {id: 'c1', label: 'Chorus 1', sectionType: 'chorus_bed',
      harmonicGroup: 'chorus_bed', isCyclicVamp: false,
      start: 0, end: 8, jumpTo: ['c2'], noJumpOut: false, noJumpIn: false},
    {id: 'interlude', label: 'Interlude', sectionType: 'interlude_bed',
      harmonicGroup: 'interlude_bed', isCyclicVamp: true,
      start: 8, end: 16, jumpTo: ['c2'], noJumpOut: false, noJumpIn: false},
    {id: 'c2', label: 'Chorus 2', sectionType: 'chorus_bed',
      harmonicGroup: 'chorus_bed', isCyclicVamp: false,
      start: 16, end: 24, jumpTo: ['bridge'],
      noJumpOut: false, noJumpIn: false},
    {id: 'bridge', label: 'Bridge', sectionType: 'bridge_bed',
      harmonicGroup: 'bridge_bed', isCyclicVamp: false,
      start: 24, end: 32, jumpTo: ['c3'], noJumpOut: false, noJumpIn: false},
    {id: 'c3', label: 'Chorus 3', sectionType: 'chorus_bed',
      harmonicGroup: 'chorus_bed', isCyclicVamp: false,
      start: 32, end: 40, jumpTo: ['c1'], noJumpOut: false, noJumpIn: false},
    {id: 'outro', label: 'Outro', sectionType: 'outro_bed',
      harmonicGroup: 'outro_bed', isCyclicVamp: false,
      start: 40, end: 48, jumpTo: [], noJumpOut: true, noJumpIn: true},
  ];

  const out = snapSectionsToDownbeats(
      beatTimes, downbeatTimes, driftedSections, durationSec,
      {channelData: pcm, sampleRate: sr});
  const byId = new Map(out.sections.map((s) => [s.id, s]));

  // Interlude must shrink to its true 3 bars (8s -> 14s), and Chorus 2,
  // Bridge, Chorus 3, and Outro must all snap back by -1 bar (-2.0 s).
  assert.equal(byId.get('c1').start, 0);
  assert.equal(byId.get('c1').end, 8);
  assert.equal(byId.get('interlude').start, 8);
  assert.equal(byId.get('interlude').end, 14);
  assert.equal(byId.get('c2').start, 14);
  assert.equal(byId.get('c2').end, 22);
  assert.equal(byId.get('bridge').start, 22);
  assert.equal(byId.get('bridge').end, 30);
  assert.equal(byId.get('c3').start, 30);
  assert.equal(byId.get('c3').end, 38);
  assert.equal(byId.get('outro').start, 38);
});

/**
 * Creates a lightweight fake HTMLCanvasElement + 2D context for Node tests.
 *
 * @param {number=} width Logical CSS width.
 * @param {number=} height Logical CSS height.
 * @return {!Object} Fake canvas recording draw calls and state transitions.
 */
function createFakeCanvas(width = 800, height = 600) {
  let shadowBlurVal = 0;
  let globalAlphaVal = 1;
  const stats = {
    clearRects: 0,
    strokes: 0,
    arcs: 0,
    drawImages: 0,
    fillTexts: [],
    shadowBlurMax: 0,
    invalidAlphaWrites: 0,
    gradientsCreated: 0,
  };
  const ctx = {
    lineCap: 'butt',
    lineWidth: 1,
    strokeStyle: '#000',
    fillStyle: '#000',
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalCompositeOperation: 'source-over',
    get shadowBlur() {
      return shadowBlurVal;
    },
    set shadowBlur(v) {
      shadowBlurVal = v;
      if (v > stats.shadowBlurMax) {
        stats.shadowBlurMax = v;
      }
    },
    get globalAlpha() {
      return globalAlphaVal;
    },
    set globalAlpha(v) {
      if (typeof v === 'number' && v >= 0 && v <= 1) {
        globalAlphaVal = v;
      } else {
        stats.invalidAlphaWrites += 1;
      }
    },
    setTransform() {},
    save() {},
    restore() {},
    clearRect() {
      stats.clearRects += 1;
    },
    fillRect() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arc() {
      stats.arcs += 1;
    },
    arcTo() {},
    quadraticCurveTo() {},
    stroke() {
      stats.strokes += 1;
    },
    fill() {},
    drawImage() {
      stats.drawImages += 1;
    },
    measureText(text) {
      return {width: String(text).length * 7};
    },
    fillText(text) {
      stats.fillTexts.push(String(text));
    },
    createRadialGradient() {
      stats.gradientsCreated += 1;
      return {addColorStop() {}};
    },
  };
  return {
    width,
    height,
    style: {display: 'block', cursor: 'default'},
    parentElement: {
      getBoundingClientRect() {
        return {left: 0, top: 0, width, height};
      },
    },
    getBoundingClientRect() {
      return {left: 0, top: 0, width, height};
    },
    getContext(kind) {
      return kind === '2d' ? ctx : null;
    },
    ctx,
    stats,
  };
}

test('computeWaveformBarSegments handles boundaries, gaps, and empty input',
    () => {
      const segs = [
        {start_time: 1.0, end_time: 5.0},
        {start_time: 5.0, end_time: 10.0},
      ];
      // 10 bars over 10s => bar times 0, 1, 2, 3, 4, 5, 6, 7, 8, 9.
      // Bar 0 (0s) is in a leading gap; bar 5 (5.0s) belongs to segment 1.
      const {ranges, inSegMask} = computeWaveformBarSegments(10, 10, segs);
      assert.equal(inSegMask[0], 0);
      assert.deepEqual(ranges[0], {startBar: 1, endBar: 5});
      assert.deepEqual(ranges[1], {startBar: 5, endBar: 10});

      const empty = computeWaveformBarSegments(0, 10, segs);
      assert.equal(empty.inSegMask.length, 0);
      assert.deepEqual(empty.ranges, [
        {startBar: 0, endBar: 0},
        {startBar: 0, endBar: 0},
      ]);
    });

test('RemixAudioPlayer runs without createAnalyser and returns zero energy',
    async () => {
      const fakeCtx = createFakeAudioContext();
      assert.equal('createAnalyser' in fakeCtx, false);
      const player = new RemixAudioPlayer({
        createAudioContext: () => fakeCtx,
        useTimerWorker: false,
      });
      const beats = [
        {index: 0, start: 0.0, end: 0.5, duration: 0.5, isDownbeat: true,
          sectionIndex: 0, jumps: []},
        {index: 1, start: 0.5, end: 1.0, duration: 0.5, isDownbeat: false,
          sectionIndex: 0, jumps: []},
      ];
      player.loadTrack(fakeCtx.createBuffer(1, 22050 * 4, 22050), beats, 1);
      await player.play();
      const snap = player.getSnapshot();
      assert.equal(snap.isPlaying, true);
      assert.equal(snap.energy, 0);
      player.stop();
    });

test('InfiniteJukeboxViz keeps static base, zero blur, and clean transitions',
    () => {
      const jukeboxCanvas = createFakeCanvas(800, 600);
      const syncOverlay = createFakeCanvas(800, 600);
      const lavaCanvas = createFakeCanvas(800, 600);
      const viz = new InfiniteJukeboxViz(jukeboxCanvas, {
        syncOverlay,
        lavaCanvas,
        bgShaderCanvas: null,
        createCanvas: () => createFakeCanvas(128, 128),
      });

      const payload = {
        duration: 8.0,
        segments: [
          {start_time: 0.0, end_time: 4.0, label: 0, displayLabel: 'Verse 1'},
          {start_time: 4.0, end_time: 8.0, label: 1, displayLabel: 'Chorus 1'},
        ],
        beats: [
          {start: 0.0, duration: 0.5, segment: 0, cluster: 0, energy: 0.6,
            centroid: 0.5, novelty: 0, jump_candidates: [4]},
          {start: 0.5, duration: 0.5, segment: 0, cluster: 0, energy: 0.6,
            centroid: 0.5, novelty: 0, jump_candidates: []},
          {start: 4.0, duration: 0.5, segment: 1, cluster: 1, energy: 0.8,
            centroid: 0.7, novelty: 1, jump_candidates: [0]},
        ],
      };
      const waveform = new Float32Array(72).fill(0.5);

      const clearsBeforeLoad = jukeboxCanvas.stats.clearRects;
      viz.setData(payload, waveform);
      // Single base rebuild for combined setData(payload, waveform).
      assert.equal(jukeboxCanvas.stats.clearRects, clearsBeforeLoad + 1);
      assert.equal(jukeboxCanvas.stats.shadowBlurMax, 0);

      // Pre-play (activeSegmentIndex === -1, activeBeatIndex === -1) must
      // illuminate all segments and waveform bars on #sync-overlay.
      assert.equal(viz.needsOverlayRender(), true);
      viz.renderSyncOverlay(100, 0);
      assert.equal(viz.needsOverlayRender(), false);
      assert.ok(syncOverlay.stats.arcs >= 2);
      assert.equal(syncOverlay.stats.shadowBlurMax, 0);

      // Section switch via onBeat must NOT redraw #jukebox-canvas at all.
      const clearsAfterLoad = jukeboxCanvas.stats.clearRects;
      viz.onBeat(0, 0, 1, 16);
      viz.onBeat(2, 1, 2, 16);
      assert.equal(jukeboxCanvas.stats.clearRects, clearsAfterLoad);
      viz.renderSyncOverlay(200, 4.0);
      assert.equal(syncOverlay.stats.shadowBlurMax, 0);
      assert.ok(syncOverlay.stats.fillTexts.includes('Chorus 1'));

      // Live Loose <-> Strict toggle calls setData without optWaveform and
      // must preserve waveformEnvelope_ and mark overlay dirty.
      const strokesBeforeToggle = jukeboxCanvas.stats.strokes;
      viz.setData(payload);
      assert.ok(jukeboxCanvas.stats.strokes > strokesBeforeToggle);
      assert.equal(viz.needsOverlayRender(), true);

      // setPlaying transition marks overlay dirty once, then settles.
      viz.renderSyncOverlay(300, 4.1);
      assert.equal(viz.needsOverlayRender(), false);
      viz.setPlaying(true);
      assert.equal(viz.needsOverlayRender(), true);
      viz.renderSyncOverlay(320, 4.12);
      viz.setPlaying(false);
      assert.equal(viz.needsOverlayRender(), true);
      viz.renderSyncOverlay(340, 4.12);
      assert.equal(viz.needsOverlayRender(), false);

      // Switching from Lava Lamp to Mist clears #lava-lamp so no stale blobs
      // remain frozen on the shared canvas.
      viz.setPlaying(true);
      viz.setVizMode('lava');
      for (let i = 0; i < 4; i++) {
        viz.onBeat(0, 0, i, 16);
      }
      viz.renderBackground(1000);
      assert.ok(lavaCanvas.stats.drawImages >= 1);
      const lavaClearsBeforeSwitch = lavaCanvas.stats.clearRects;
      viz.setVizMode('mist');
      assert.ok(lavaCanvas.stats.clearRects > lavaClearsBeforeSwitch);

      viz.clear();
      assert.equal(viz.needsOverlayRender(), false);
    });

test('MistEffect caches sprites, clamps fade, resets alpha, skips idle clears',
    () => {
      const targetCanvas = createFakeCanvas(400, 300);
      let spritesCreated = 0;
      const mist = new MistEffect(targetCanvas.ctx, 400, 300, {
        createCanvas: () => {
          spritesCreated += 1;
          return createFakeCanvas(128, 128);
        },
      });

      // Empty render before anything was drawn must not clear the canvas.
      mist.render(1000);
      assert.equal(targetCanvas.stats.clearRects, 0);

      // Spawning two clouds with the same color reuses one cached sprite, and
      // rendering with nowMs < birthTime clamps fade cleanly to [0, 1].
      mist.spawn([0.0, 0.8, 1.0], 1050);
      mist.spawn([0.0, 0.8, 1.0], 1060);
      mist.render(1040);
      assert.equal(spritesCreated, 1);
      assert.equal(targetCanvas.stats.drawImages, 2);
      assert.equal(targetCanvas.stats.invalidAlphaWrites, 0);
      assert.equal(targetCanvas.ctx.globalAlpha, 1.0);
      assert.equal(targetCanvas.ctx.globalCompositeOperation, 'source-over');

      // Once clouds expire, one final clear runs and subsequent empty renders
      // do not touch clearRect.
      const clearsBeforeExpire = targetCanvas.stats.clearRects;
      mist.render(20000);
      assert.equal(targetCanvas.stats.clearRects, clearsBeforeExpire + 1);
      mist.render(21000);
      assert.equal(targetCanvas.stats.clearRects, clearsBeforeExpire + 1);
    });

test('per-song browser settings isolate tracks, prune defaults, and sanitize',
    () => {
      const store = new Map();
      const fakeStorage = {
        getItem: (k) => (store.has(k) ? store.get(k) : null),
        setItem: (k, v) => {
          store.set(k, String(v));
        },
        removeItem: (k) => {
          store.delete(k);
        },
      };

      const trackA = 'a'.repeat(64);
      const trackB = 'b'.repeat(64);

      // Uncustomized songs start cleanly at defaults.
      assert.deepEqual(
          loadTrackSettings(trackA, fakeStorage), DEFAULT_TRACK_SETTINGS);
      assert.deepEqual(
          loadTrackSettings(trackB, fakeStorage), DEFAULT_TRACK_SETTINGS);

      // Customizing track A never bleeds into track B.
      saveTrackSettings(
          trackA,
          {bgMode: 'lava', remixStyle: 'strict', remixVariety: 'often',
            shaderVariant: 2},
          fakeStorage);
      assert.deepEqual(loadTrackSettings(trackA, fakeStorage), {
        bgMode: 'lava',
        remixStyle: 'strict',
        remixVariety: 'often',
        shaderVariant: 2,
      });
      assert.deepEqual(
          loadTrackSettings(trackB, fakeStorage), DEFAULT_TRACK_SETTINGS);

      // Resetting track A back to defaults removes its stored entry cleanly.
      saveTrackSettings(trackA, DEFAULT_TRACK_SETTINGS, fakeStorage);
      assert.deepEqual(
          loadTrackSettings(trackA, fakeStorage), DEFAULT_TRACK_SETTINGS);
      const rawMap = JSON.parse(
          fakeStorage.getItem('remixatron.trackSettings.v1'));
      assert.equal(trackA in rawMap, false);

      // Invalid values sanitize safely back to defaults (including non-int
      // and out-of-range shaderVariant values).
      assert.deepEqual(
          sanitizeTrackSettings({
            bgMode: 'invalid',
            remixStyle: 'chaos',
            remixVariety: 'sometimes',
            shaderVariant: 5,
          }),
          DEFAULT_TRACK_SETTINGS);
      assert.equal(sanitizeTrackSettings({shaderVariant: true}).shaderVariant,
          0);
      assert.equal(sanitizeTrackSettings({shaderVariant: null}).shaderVariant,
          0);
      assert.equal(sanitizeTrackSettings({shaderVariant: -1}).shaderVariant, 0);

      // Custom AI Visual background mode and preset index persist cleanly.
      assert.deepEqual(
          sanitizeTrackSettings({
            bgMode: 'custom',
            remixStyle: 'strict',
            remixVariety: 'balanced',
            shaderVariant: 1,
          }),
          {
            bgMode: 'custom',
            remixStyle: 'strict',
            remixVariety: 'balanced',
            shaderVariant: 1,
          });
    });

/**
 * Creates a fake WebGL2 canvas + rendering context for testing `MoodShader`
 * custom shader compilation, uniform uploads, error preservation, and context
 * loss circuit-breaker behavior in Node.
 *
 * @param {{
 *   webgl2: (boolean|undefined),
 *   failNextCustomFragment: (boolean|undefined),
 *   customFragmentLog: (string|undefined),
 *   nullUniforms: (!Array<string>|undefined)
 * }=} optConfig Test harness configuration.
 * @return {!Object} Fake canvas, GL mock, listener trigger, and call counters.
 */
function createFakeWebGL2Canvas(optConfig = {}) {
  const listeners = new Map();
  const state = {
    contextLost: false,
    failNextCustomFragment: Boolean(optConfig.failNextCustomFragment),
    customFragmentLog: optConfig.customFragmentLog ||
        `ERROR: 0:${CUSTOM_HOST_PREFIX_LINES + 5}: 'foo' : undeclared`,
    nullUniforms: new Set(optConfig.nullUniforms || []),
    webgl2Requests: 0,
    usedPrograms: [],
    deletedPrograms: [],
    uploadedUniforms: new Map(),
    drawCalls: 0,
    nextProgramId: 1,
    nextShaderId: 1,
  };

  const gl = {
    VERTEX_SHADER: 0x8B31,
    FRAGMENT_SHADER: 0x8B30,
    COMPILE_STATUS: 0x8B81,
    LINK_STATUS: 0x8B82,
    ARRAY_BUFFER: 0x8892,
    STATIC_DRAW: 0x88E4,
    FLOAT: 0x1406,
    TRIANGLES: 0x0004,
    isContextLost: () => state.contextLost,
    createShader(type) {
      return {id: state.nextShaderId++, type, src: '', ok: true, log: ''};
    },
    shaderSource(shader, src) {
      shader.src = src;
    },
    compileShader(shader) {
      if (shader.type === gl.FRAGMENT_SHADER &&
          shader.src.includes('renderScene(uv)') &&
          state.failNextCustomFragment) {
        state.failNextCustomFragment = false;
        shader.ok = false;
        shader.log = state.customFragmentLog;
      }
    },
    getShaderParameter(shader, param) {
      return param === gl.COMPILE_STATUS ? shader.ok : true;
    },
    getShaderInfoLog(shader) {
      return shader.log;
    },
    deleteShader() {},
    createProgram() {
      return {id: state.nextProgramId++, shaders: [], linked: true};
    },
    attachShader(program, shader) {
      program.shaders.push(shader);
    },
    linkProgram() {},
    getProgramParameter(program, param) {
      return param === gl.LINK_STATUS ? program.linked : true;
    },
    getProgramInfoLog() {
      return '';
    },
    deleteProgram(program) {
      state.deletedPrograms.push(program);
    },
    getUniformLocation(program, name) {
      if (state.nullUniforms.has(name)) {
        return null;
      }
      return {programId: program.id, name};
    },
    createVertexArray() {
      return {vao: 1};
    },
    bindVertexArray() {},
    createBuffer() {
      return {vbo: 1};
    },
    bindBuffer() {},
    bufferData() {},
    enableVertexAttribArray() {},
    vertexAttribPointer() {},
    viewport() {},
    useProgram(program) {
      state.usedPrograms.push(program);
    },
    uniform1f(loc, v) {
      if (!loc) {
        throw new Error('uniform1f called with null location');
      }
      state.uploadedUniforms.set(loc.name, v);
    },
    uniform2f(loc, a, b) {
      if (!loc) {
        throw new Error('uniform2f called with null location');
      }
      state.uploadedUniforms.set(loc.name, [a, b]);
    },
    uniform3fv(loc, v) {
      if (!loc) {
        throw new Error('uniform3fv called with null location');
      }
      state.uploadedUniforms.set(loc.name, Array.from(v));
    },
    drawArrays() {
      state.drawCalls += 1;
    },
  };

  const fallback2d = createFakeCanvas(400, 300).ctx;
  const canvas = {
    width: 400,
    height: 300,
    style: {display: 'block'},
    addEventListener(type, fn) {
      if (!listeners.has(type)) {
        listeners.set(type, []);
      }
      listeners.get(type).push(fn);
    },
    dispatchEvent(type, evt = {}) {
      for (const fn of listeners.get(type) || []) {
        fn(evt);
      }
    },
    getContext(kind) {
      if (kind === 'webgl2') {
        state.webgl2Requests += 1;
        return optConfig.webgl2 === false ? null : gl;
      }
      if (kind === '2d') {
        return fallback2d;
      }
      return null;
    },
  };

  return {canvas, gl, state};
}

test('assembleCustomFragmentShader and adjustShaderErrorLines format cleanly',
    () => {
      const body = 'vec3 renderScene(vec2 uv) {\n  return u_sectionColor;\n}';
      const src = assembleCustomFragmentShader(body);
      assert.ok(src.startsWith('#version 300 es\n'));
      assert.ok(src.includes('uniform float u_beatPulse;'));
      assert.ok(src.includes('vec3 col = renderScene(uv);'));
      assert.ok(src.includes('isnan(col)'));
      assert.ok(src.includes('isinf(col)'));

      const rawLine = CUSTOM_HOST_PREFIX_LINES + 6;
      const adjusted = adjustShaderErrorLines(
          `ERROR: 0:${rawLine}: 'bad' : syntax error`);
      assert.equal(adjusted, 'ERROR: 0:5: \'bad\' : syntax error');
      assert.equal(adjustShaderErrorLines('ERROR: 0:2: tiny'),
          'ERROR: 0:1: tiny');
      assert.equal(adjustShaderErrorLines(''), 'Shader compilation failed.');
    });

test('MoodShader custom shader lifecycle, quiet repair errors, and TDR guard',
    () => {
      let contextLossCalls = 0;
      const fake = createFakeWebGL2Canvas({
        nullUniforms: ['u_brightness'],
      });
      const shader = new MoodShader(fake.canvas, {
        onCustomContextLoss: () => {
          contextLossCalls += 1;
        },
      });
      assert.equal(shader.initWebGL(), true);
      assert.equal(shader.hasWebGL2(), true);
      assert.equal(shader.hasCustomShader(), false);

      // Valid custom shader compiles, renders with null-uniform guard, and
      // uploads u_beatPulse.
      const ok1 = shader.setCustomShader(
          'vec3 renderScene(vec2 uv) { return u_sectionColor; }');
      assert.deepEqual(ok1, {ok: true, reason: null, error: null});
      assert.equal(shader.hasCustomShader(), true);

      shader.setMode('custom');
      shader.render(10.5, 0.7, 0.4, [0.1, 0.8, 0.9], 0.25, 0.85);
      assert.equal(fake.state.drawCalls, 1);
      assert.equal(fake.state.uploadedUniforms.get('u_beatPulse'), 0.85);
      assert.equal(fake.state.uploadedUniforms.get('u_time'), 0);
      assert.equal(fake.state.uploadedUniforms.has('u_brightness'), false);

      // Switching back to Fog uses built-in program without deleting custom.
      shader.setMode('fog');
      shader.render(11.0, 0.6, 0.5, [0.2, 0.5, 0.9], 0.1, 0.5);
      assert.equal(shader.hasCustomShader(), true);
      assert.notEqual(
          fake.state.usedPrograms[0].id, fake.state.usedPrograms[1].id);

      // Compile error preserves prior custom program and logs 0 console.error.
      const origConsoleError = console.error;
      const loggedErrors = [];
      console.error = (...args) => loggedErrors.push(args);
      try {
        fake.state.failNextCustomFragment = true;
        const bad = shader.setCustomShader(
            'vec3 renderScene(vec2 uv) { return foo; }');
        assert.equal(bad.ok, false);
        assert.equal(bad.reason, 'compile_error');
        assert.ok(bad.error.includes('ERROR: 0:4:'));
        assert.equal(loggedErrors.length, 0);
        assert.equal(shader.hasCustomShader(), true);
      } finally {
        console.error = origConsoleError;
      }

      // Context loss while rendering custom mode trips circuit breaker once.
      shader.setMode('custom');
      fake.state.contextLost = true;
      let prevented = false;
      fake.canvas.dispatchEvent('webglcontextlost', {
        preventDefault: () => {
          prevented = true;
        },
      });
      assert.equal(prevented, true);
      assert.equal(contextLossCalls, 1);
      assert.equal(shader.hasWebGL2(), false);
      assert.equal(shader.hasCustomShader(), false);

      // Context unavailable reports webgl_unavailable cleanly.
      const noGl = createFakeWebGL2Canvas({webgl2: false});
      const fallbackShader = new MoodShader(noGl.canvas);
      assert.equal(fallbackShader.initWebGL(), true);
      assert.equal(fallbackShader.hasWebGL2(), false);
      assert.deepEqual(
          fallbackShader.setCustomShader(
              'vec3 renderScene(vec2 uv) { return vec3(0.0); }'),
          {ok: false, reason: 'webgl_unavailable', error: null});
    });

test('InfiniteJukeboxViz custom mode preserves lazy WebGL2 init invariant',
    () => {
      const jukeboxCanvas = createFakeCanvas(800, 600);
      const syncOverlay = createFakeCanvas(800, 600);
      const lavaCanvas = createFakeCanvas(800, 600);
      const bgFake = createFakeWebGL2Canvas();

      const viz = new InfiniteJukeboxViz(jukeboxCanvas, {
        syncOverlay,
        lavaCanvas,
        bgShaderCanvas: bgFake.canvas,
        createCanvas: () => createFakeCanvas(128, 128),
      });

      // Checking hasCustomShader() or calling clear() in 'none' mode must NOT
      // allocate a WebGL2 context.
      assert.equal(viz.hasCustomShader(), false);
      viz.clear();
      assert.equal(bgFake.state.webgl2Requests, 0);

      // Entering 'custom' lazily allocates WebGL2 once and compiles cleanly.
      viz.setVizMode('custom');
      assert.equal(bgFake.state.webgl2Requests, 1);
      assert.equal(viz.hasWebGL2(), true);
      assert.equal(
          viz.setCustomShader(
              'vec3 renderScene(vec2 uv) { return u_sectionColor; }').ok,
          true);
      assert.equal(viz.hasCustomShader(), true);

      // Toggling Fog -> AI Visual keeps the compiled program alive.
      viz.setVizMode('fog');
      assert.equal(viz.hasCustomShader(), true);
      viz.setVizMode('custom');
      assert.equal(viz.hasCustomShader(), true);

      // clear() releases the custom shader for the next song.
      viz.clear();
      assert.equal(viz.hasCustomShader(), false);
    });

test('buildVizPayload propagates isDownbeat and viz breathes gently on bars',
    () => {
      const payload = buildVizPayload(
          [
            {start: 0.0, duration: 0.5, isDownbeat: false, sectionIndex: 0,
              jumps: []},
            {start: 0.5, duration: 0.5, isDownbeat: true, sectionIndex: 0,
              jumps: []},
            {start: 1.0, duration: 0.5, isDownbeat: false, sectionIndex: 0,
              jumps: []},
            {start: 1.5, duration: 0.5, isDownbeat: false, sectionIndex: 0,
              jumps: []},
            {start: 2.0, duration: 0.5, isDownbeat: false, sectionIndex: 0,
              jumps: []},
            {start: 2.5, duration: 0.5, isDownbeat: true, sectionIndex: 0,
              jumps: []},
          ],
          [{id: 'v1', label: 'Verse 1', sectionType: 'verse', start: 0,
            end: 3}],
          3.0);
      assert.equal(payload.beats[0].isDownbeat, false);
      assert.equal(payload.beats[1].isDownbeat, true);

      const jukeboxCanvas = createFakeCanvas(800, 600);
      const syncOverlay = createFakeCanvas(800, 600);
      const lavaCanvas = createFakeCanvas(800, 600);
      const bgFake = createFakeWebGL2Canvas();
      const viz = new InfiniteJukeboxViz(jukeboxCanvas, {
        syncOverlay,
        lavaCanvas,
        bgShaderCanvas: bgFake.canvas,
        createCanvas: () => createFakeCanvas(128, 128),
      });
      viz.setData(payload, new Float32Array(72).fill(0.5));
      viz.setVizMode('custom');
      viz.setCustomShader(
          'vec3 renderScene(vec2 uv) { return u_sectionColor * u_beatPulse; }');

      // Paused downbeat must NOT trigger breathing pulse.
      viz.onBeat(1, 0, 0, 16, 1000);
      viz.renderBackground(1200);
      assert.equal(bgFake.state.uploadedUniforms.get('u_beatPulse'), 0);

      // Paused pickup beat 0 followed by setPlaying(true) stays at 0 (never
      // pulses on non-downbeat beats).
      viz.onBeat(0, 0, 0, 16, 1500);
      viz.setPlaying(true);
      viz.onBeat(0, 0, 0, 16, 2000);
      viz.renderBackground(2100);
      assert.equal(bgFake.state.uploadedUniforms.get('u_beatPulse'), 0);

      // Playing downbeat beat 1 starts a smooth bar breath strictly <= 0.42.
      viz.onBeat(1, 0, 1, 16, 3000);
      const samples = [];
      for (let t = 3050; t <= 4950; t += 100) {
        viz.renderBackground(t);
        samples.push(bgFake.state.uploadedUniforms.get('u_beatPulse'));
      }
      const peak = Math.max(...samples);
      assert.ok(peak > 0.05 && peak <= 0.42);
      assert.ok(samples[samples.length - 1] < peak);

      // Non-downbeat beat 2 mid-bar must NOT reset or spike above 0.42.
      viz.onBeat(2, 0, 2, 16, 3500);
      viz.renderBackground(3550);
      const midVal = bgFake.state.uploadedUniforms.get('u_beatPulse');
      assert.ok(midVal >= 0 && midVal <= 0.42);

      // Non-allocating unavailability check stays false when WebGL2 works.
      assert.equal(viz.isWebGL2KnownUnavailable(), false);
    });
