/**
 * @fileoverview Sample-accurate Web Audio API playback engine with continuous
 * segment scheduling, two-tier background-tab lookahead, iOS Safari unlock,
 * and post-boundary equal-power crossfades on remix jumps.
 *
 * Normal sequential beats play from a single uninterrupted
 * `AudioBufferSourceNode` with zero splices. Whenever a jump or manual seek is
 * scheduled, a dedicated new source+gain pair fades in over up to 15 ms using
 * an equal-power curve while the outgoing voice fades out cleanly.
 */

import {
  createJukeboxPolicy,
  recordPlayedBeat,
  rollNextPhraseLength,
  stepJukeboxPolicy,
} from './remix-engine.js';

/** Lookahead scheduler tick interval in milliseconds (50 ms via Worker). */
const SCHEDULER_TICK_MS = 50;

/** Audio-clock lookahead horizon when the browser tab is visible. */
const LOOKAHEAD_FOREGROUND_SEC = 0.25;

/** Extended lookahead horizon when the browser tab is hidden/backgrounded. */
const LOOKAHEAD_BACKGROUND_SEC = 1.5;

/** Maximum equal-power crossfade duration in seconds (15 ms). */
const CROSSFADE_SEC = 0.015;

/**
 * Generates an equal-power fade-in or fade-out gain curve for Web Audio.
 *
 * @param {boolean} fadeIn True for 0->1 fade-in, false for 1->0 fade-out.
 * @param {number=} steps Number of samples in the curve (default 16).
 * @return {!Float32Array} Equal-power cosine/sine curve values in [0, 1].
 */
function buildEqualPowerCurve(fadeIn, steps = 16) {
  const curve = new Float32Array(steps);
  for (let i = 0; i < steps; i++) {
    const t = i / (steps - 1);
    curve[i] = fadeIn ?
        Math.sin(t * Math.PI * 0.5) :
        Math.cos(t * Math.PI * 0.5);
  }
  return curve;
}

/** Precomputed 16-point equal-power fade-in gain curve. */
const FADE_IN_CURVE = buildEqualPowerCurve(true);

/** Precomputed 16-point equal-power fade-out gain curve. */
const FADE_OUT_CURVE = buildEqualPowerCurve(false);

/**
 * Infinite Jukebox Web Audio player with seamless beat-boundary jumps.
 */
export class RemixAudioPlayer {
  /**
   * @param {{
   *   onJump: (function(!Object): void)=,
   *   onStateChange: (function(!Object): void)=,
   *   createAudioContext: (function(): !AudioContext)=,
   *   useTimerWorker: (boolean|undefined)
   * }=} callbacks Optional lifecycle callbacks and AudioContext factory.
   */
  constructor(callbacks = {}) {
    /** @private @const {function(!Object): void} */
    this.onJump_ = callbacks.onJump || (() => {});

    /** @private @const {function(!Object): void} */
    this.onStateChange_ = callbacks.onStateChange || (() => {});

    /** @private @const {function(): !AudioContext} */
    this.createAudioContext_ = callbacks.createAudioContext ||
        (() => {
          const Ctx = globalThis.AudioContext ||
              globalThis.webkitAudioContext;
          return new Ctx();
        });

    /** @private @const {boolean} */
    this.allowTimerWorker_ = callbacks.useTimerWorker !== false;

    /** @private {?AudioContext} */
    this.audioCtx_ = null;

    /** @private {?GainNode} */
    this.masterGain_ = null;

    /** @private {?AnalyserNode} */
    this.analyser_ = null;

    /** @private {?Uint8Array} */
    this.freqBins_ = null;

    /** @private {?AudioBuffer} */
    this.audioBuffer_ = null;

    /** @private {!Array<!Object>} */
    this.beats_ = [];

    /** @private {number} */
    this.loopGuardBeatIndex_ = 0;

    /** @private {boolean} */
    this.isPlaying_ = false;

    /** @private {number} */
    this.jumpChance_ = 0.35;

    /** @private {boolean} */
    this.pendingForceJump_ = false;

    /** @private {number} */
    this.jumpCount_ = 0;

    /** @private {number} */
    this.totalPlaySec_ = 0;

    /** @private {number} */
    this.playStartCtxTime_ = 0;

    /** @private {!Object} */
    this.policy_ = createJukeboxPolicy([], {jumpChance: 0.35});

    /** @private {number} */
    this.pausedBeatIndex_ = 0;

    /** @private {number} */
    this.pausedOffsetSec_ = 0;

    /**
     * Registry of all active and lookahead-scheduled voice objects so seeks,
     * pauses, and stops cancel every pending audio event without overlap.
     * @private @const {!Set<!Object>}
     */
    this.activeVoices_ = new Set();

    /**
     * Ordered timeline of scheduled continuous audio segments:
     * `{ctxStart, songStart, beatIndex, voice}`.
     * @private {!Array<!Object>}
     */
    this.segmentTimeline_ = [];

    /**
     * Ordered timeline of audible countdown checkpoints synchronized with
     * `audioCtx_.currentTime`: `{ctxTime, beatIndex, sectionIndex, seqPos,
     * seqLen}`. Keeps UI countdown accurate even under 1.5 s lookahead.
     * @private {!Array<!Object>}
     */
    this.seqTimeline_ = [];

    /** @private {number} */
    this.schedBeatIndex_ = 0;

    /** @private {number} */
    this.schedNextBoundaryCtxTime_ = 0;

    /** @private {?Object} */
    this.schedCurrentVoice_ = null;

    /** @private {?Object} */
    this.schedSegment_ = null;

    /**
     * Monotonic counter invalidating stale async `play()` resumes after a
     * `pause()`, `stop()`, or `loadTrack()` call.
     * @private {number}
     */
    this.playRequestId_ = 0;

    /** @private {?number} */
    this.schedulerTimer_ = null;

    /** @private {?Worker} */
    this.timerWorker_ = null;

    /** @private {?function(): void} */
    this.visibilityHandler_ = null;
    this.bindVisibilityListener_();
  }

  /**
   * Synchronously unlocks the singleton Web Audio context inside a user
   * gesture handler (required on iOS Safari before async fetch/decode work).
   *
   * Creates or resumes the `AudioContext`, plays a 1-sample silent buffer to
   * prime iOS hardware audio output, and sets `navigator.audioSession.type =
   * 'playback'` when supported so music plays even with the silent switch on.
   */
  unlockAudio() {
    try {
      if (typeof navigator !== 'undefined' &&
          navigator.audioSession &&
          typeof navigator.audioSession === 'object') {
        navigator.audioSession.type = 'playback';
      }
    } catch {
      // Ignore browsers where audioSession is read-only or unsupported.
    }

    try {
      const ctx = this.ensureContext_();
      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        ctx.resume().catch(() => {});
      }
      if (typeof ctx.createBuffer === 'function' &&
          typeof ctx.createBufferSource === 'function') {
        const silent = ctx.createBuffer(1, 1, ctx.sampleRate || 22050);
        const src = ctx.createBufferSource();
        src.buffer = silent;
        src.connect(ctx.destination);
        src.start(0);
      }
    } catch {
      // Non-fatal; play() will attempt resume again once audio is ready.
    }
  }

  /**
   * Returns the current Web Audio context state (`'running'`, `'suspended'`,
   * `'closed'`, or `'uninitialized'`).
   *
   * @return {string} Current AudioContext state string.
   */
  getAudioContextState() {
    return this.audioCtx_ ? String(this.audioCtx_.state || 'unknown') :
        'uninitialized';
  }

  /**
   * Returns the live `AudioContext.currentTime` in seconds, or 0 if inactive.
   *
   * @return {number} Audio clock time in seconds.
   */
  getCurrentAudioTime() {
    return this.audioCtx_ ? Number(this.audioCtx_.currentTime) || 0 : 0;
  }

  /**
   * Lazily constructs the shared AudioContext and master analyser chain.
   *
   * @private
   * @return {!AudioContext} Active Web Audio context.
   */
  ensureContext_() {
    if (!this.audioCtx_) {
      this.audioCtx_ = this.createAudioContext_();
      this.masterGain_ = this.audioCtx_.createGain();
      this.masterGain_.gain.value = 0.9;
      this.analyser_ = this.audioCtx_.createAnalyser();
      this.analyser_.fftSize = 256;
      this.freqBins_ = new Uint8Array(this.analyser_.frequencyBinCount);
      this.masterGain_.connect(this.analyser_);
      this.analyser_.connect(this.audioCtx_.destination);
    }
    return this.audioCtx_;
  }

  /**
   * Attaches a `visibilitychange` listener so backgrounding the tab triggers
   * an immediate 1.5 s lookahead fill before browser throttling starts.
   *
   * @private
   */
  bindVisibilityListener_() {
    if (typeof document === 'undefined' ||
        typeof document.addEventListener !== 'function') {
      return;
    }
    this.visibilityHandler_ = () => {
      if (document.hidden && this.isPlaying_) {
        this.schedulerTick_();
      }
    };
    document.addEventListener('visibilitychange', this.visibilityHandler_);
  }

  /**
   * Returns true when running in a backgrounded browser tab.
   *
   * @private
   * @return {boolean} Whether `document.hidden` is true.
   */
  isDocumentHidden_() {
    return typeof document !== 'undefined' && Boolean(document.hidden);
  }

  /**
   * Decodes raw audio bytes into an AudioBuffer for playback and analysis.
   *
   * @param {!ArrayBuffer} arrayBuffer Encoded MP3, M4A, WAV, or OGG bytes.
   * @return {!Promise<!AudioBuffer>} Decoded PCM AudioBuffer.
   */
  async decodeAudio(arrayBuffer) {
    const ctx = this.ensureContext_();
    // Clone the ArrayBuffer because decodeAudioData detaches its input.
    const copy = arrayBuffer.slice(0);
    return ctx.decodeAudioData(copy);
  }

  /**
   * Loads a decoded track and its enriched beat/jump map into the player.
   *
   * @param {!AudioBuffer} audioBuffer Decoded track audio.
   * @param {!Array<!Object>} beats Enriched beat objects with jump targets.
   * @param {number} loopGuardBeatIndex Beat index triggering end-of-track wrap.
   */
  loadTrack(audioBuffer, beats, loopGuardBeatIndex) {
    this.stop();
    this.audioBuffer_ = audioBuffer;
    this.beats_ = beats;
    this.loopGuardBeatIndex_ = loopGuardBeatIndex;
    this.pausedBeatIndex_ = 0;
    this.pausedOffsetSec_ = beats.length > 0 ? beats[0].start : 0;
    this.jumpCount_ = 0;
    this.totalPlaySec_ = 0;
    this.pendingForceJump_ = false;
    this.policy_ = createJukeboxPolicy(beats, {
      jumpChance: this.jumpChance_,
      loopGuardBeatIndex,
      startBeatIndex: 0,
    });
    this.emitState_();
  }

  /**
   * Stops playback and drops the decoded AudioBuffer reference so large PCM
   * buffers can be garbage-collected immediately when switching tracks.
   */
  releaseAudio() {
    this.stop();
    this.audioBuffer_ = null;
    this.beats_ = [];
    this.loopGuardBeatIndex_ = 0;
    this.pausedBeatIndex_ = 0;
    this.pausedOffsetSec_ = 0;
  }

  /**
   * Updates the remix beat/section metadata without discarding decoded audio.
   *
   * Preserves accumulated remix elapsed time and jump count across live
   * style toggles (`Loose` <-> `Strict`) by pausing and resuming cleanly.
   *
   * @param {!Array<!Object>} beats Updated beat objects with jump targets.
   * @param {number} loopGuardBeatIndex Updated loop guard index.
   */
  updateBeatMap(beats, loopGuardBeatIndex) {
    const wasPlaying = this.isPlaying_;
    const currentSongTime = this.getSnapshot().songTime;
    if (wasPlaying) {
      this.pause();
    } else {
      this.playRequestId_ += 1;
      this.clearScheduler_();
      this.stopAllVoices_();
    }
    this.beats_ = beats;
    this.loopGuardBeatIndex_ = loopGuardBeatIndex;
    const nearestIdx = this.findBeatIndexForTime_(currentSongTime);
    this.pausedBeatIndex_ = nearestIdx;
    this.pausedOffsetSec_ = beats.length > 0 ?
        Math.max(beats[nearestIdx].start, currentSongTime) :
        0;
    this.pendingForceJump_ = false;
    this.policy_ = createJukeboxPolicy(beats, {
      jumpChance: this.jumpChance_,
      loopGuardBeatIndex,
      startBeatIndex: nearestIdx,
    });
    if (wasPlaying && beats.length > 0) {
      this.play();
    } else {
      this.emitState_();
    }
  }

  /**
   * Sets the user jump-frequency control (clamped to [0, 1]).
   *
   * @param {number} chance 0 for linear playback; higher values select shorter
   *     musical phrases.
   */
  setJumpChance(chance) {
    const prevChance = this.jumpChance_;
    this.jumpChance_ = Math.max(0.0, Math.min(1.0, Number(chance) || 0));
    this.policy_.jumpChance = this.jumpChance_;
    if (this.jumpChance_ > 0 && this.beats_.length > 0) {
      if (prevChance <= 0) {
        this.policy_.currentSequence = 0;
        this.policy_.beatsSinceJump = 0;
      }
      const refIdx = this.isPlaying_ ?
          this.schedBeatIndex_ :
          this.pausedBeatIndex_;
      rollNextPhraseLength(this.policy_, this.beats_, refIdx);
      if (this.isPlaying_ && this.audioCtx_) {
        const now = this.audioCtx_.currentTime;
        const newLen = Math.max(1, Number(this.policy_.minSequenceLen) || 1);
        for (let i = 0; i < this.seqTimeline_.length; i++) {
          if (this.seqTimeline_[i].ctxTime >= now) {
            this.seqTimeline_[i].seqLen = newLen;
          }
        }
        // Also update the currently active audible checkpoint in place so
        // seqTimeline_ stays strictly monotonic in ctxTime.
        for (let i = this.seqTimeline_.length - 1; i >= 0; i--) {
          if (this.seqTimeline_[i].ctxTime <= now) {
            this.seqTimeline_[i].seqLen = newLen;
            break;
          }
        }
      }
    }
  }

  /**
   * Queues an immediate remix jump on the next eligible beat with edges.
   *
   * @return {boolean} True if playback is active and a jump was queued.
   */
  requestForceJump() {
    if (!this.isPlaying_ || this.beats_.length < 2) {
      return false;
    }
    this.pendingForceJump_ = true;
    this.emitState_();
    return true;
  }

  /**
   * Starts or resumes playback from the current paused beat and offset.
   *
   * @return {!Promise<void>}
   */
  async play() {
    if (!this.audioBuffer_ || this.beats_.length === 0 || this.isPlaying_) {
      return;
    }
    const reqId = ++this.playRequestId_;
    const ctx = this.ensureContext_();
    if (ctx.state !== 'running') {
      let timeoutId = null;
      try {
        // Race resume() against a short timeout: Safari/iOS can leave
        // ctx.resume() pending indefinitely when called outside a user gesture.
        await Promise.race([
          ctx.resume(),
          new Promise((resolve) => {
            timeoutId = setTimeout(resolve, 350);
          }),
        ]);
      } catch {
        // Autoplay restriction; caller checks getAudioContextState().
      } finally {
        if (timeoutId !== null) {
          clearTimeout(timeoutId);
        }
      }
    }
    if (reqId !== this.playRequestId_ ||
        this.isPlaying_ ||
        !this.audioBuffer_ ||
        this.beats_.length === 0) {
      return;
    }
    if (ctx.state !== 'running') {
      // Do not falsely enter playing state if browser blocked autoplay.
      this.emitState_();
      return;
    }

    this.stopAllVoices_();
    this.isPlaying_ = true;
    this.playStartCtxTime_ = ctx.currentTime;

    const startBeatIdx = Math.max(
        0, Math.min(this.beats_.length - 1, this.pausedBeatIndex_));
    const beat = this.beats_[startBeatIdx];
    const maxOffset = Math.max(0, this.audioBuffer_.duration - 0.02);
    const clampedOffset = Math.max(
        0,
        Math.min(maxOffset, this.pausedOffsetSec_ || beat.start));

    this.policy_.currentSequence = 0;
    this.policy_.beatsSinceJump = 0;
    rollNextPhraseLength(this.policy_, this.beats_, startBeatIdx);

    const startTime = ctx.currentTime + 0.02;
    const voice = this.spawnVoice_(startTime, clampedOffset, false, 0);
    const seg = {
      ctxStart: startTime,
      songStart: clampedOffset,
      beatIndex: startBeatIdx,
      voice,
    };
    this.schedCurrentVoice_ = voice;
    this.schedSegment_ = seg;
    this.schedBeatIndex_ = startBeatIdx;
    this.schedNextBoundaryCtxTime_ =
        seg.ctxStart + Math.max(0.02, beat.end - seg.songStart);
    this.segmentTimeline_ = [seg];
    this.seqTimeline_ = [];
    this.recordSeqCheckpoint_(
        startTime, startBeatIdx, 0, this.policy_.minSequenceLen);

    this.startScheduler_();
    this.schedulerTick_();
    this.emitState_();
  }

  /**
   * Pauses playback, capturing the exact beat index and song offset to resume.
   */
  pause() {
    this.playRequestId_ += 1;
    if (!this.isPlaying_) {
      return;
    }
    const snap = this.getSnapshot();
    this.pausedBeatIndex_ = snap.beatIndex;
    this.pausedOffsetSec_ = snap.songTime;
    if (this.audioCtx_) {
      this.totalPlaySec_ += Math.max(
          0, this.audioCtx_.currentTime - this.playStartCtxTime_);
    }
    this.isPlaying_ = false;
    this.clearScheduler_();
    this.stopAllVoices_();
    this.emitState_();
  }

  /**
   * Stops playback completely and resets playhead and session telemetry.
   */
  stop() {
    this.playRequestId_ += 1;
    this.isPlaying_ = false;
    this.clearScheduler_();
    this.stopAllVoices_();
    this.pausedBeatIndex_ = 0;
    this.pausedOffsetSec_ = this.beats_.length > 0 ? this.beats_[0].start : 0;
    this.totalPlaySec_ = 0;
    this.jumpCount_ = 0;
    this.pendingForceJump_ = false;
    this.policy_ = createJukeboxPolicy(this.beats_, {
      jumpChance: this.jumpChance_,
      loopGuardBeatIndex: this.loopGuardBeatIndex_,
      startBeatIndex: 0,
    });
    this.emitState_();
  }

  /**
   * Immediately jumps playback to a specific beat index (e.g., ring click).
   *
   * Cancels all future lookahead voices without clicking, then applies a smooth
   * post-boundary equal-power crossfade from the currently audible voice.
   *
   * @param {number} targetBeatIndex Destination beat index in `this.beats_`.
   * @param {{reason: (string|undefined)}=} optMeta Optional jump metadata.
   */
  seekToBeat(targetBeatIndex, optMeta = {}) {
    if (!this.audioBuffer_ || this.beats_.length === 0) {
      return;
    }
    const rawIdx = Number.isFinite(targetBeatIndex) ?
        Math.floor(targetBeatIndex) :
        0;
    const clampedIdx = Math.max(0, Math.min(this.beats_.length - 1, rawIdx));
    const targetBeat = this.beats_[clampedIdx];

    // Reset phrase counters so the listener hears a full fresh musical phrase
    // after clicking a new location on the ring.
    this.policy_.currentSequence = 0;
    this.policy_.beatsSinceJump = 0;
    rollNextPhraseLength(this.policy_, this.beats_, clampedIdx);

    if (!this.isPlaying_) {
      this.pausedBeatIndex_ = clampedIdx;
      this.pausedOffsetSec_ = targetBeat.start;
      this.emitState_();
      return;
    }

    const ctx = this.ensureContext_();
    const prevSnap = this.getSnapshot();
    const now = ctx.currentTime + 0.015;

    // Identify the one voice currently audible at the speakers so we can
    // smoothly fade it out, while hard-disposing any future lookahead voices.
    let audibleVoice = null;
    for (let i = this.segmentTimeline_.length - 1; i >= 0; i--) {
      const seg = this.segmentTimeline_[i];
      if (seg.ctxStart <= ctx.currentTime && !seg.voice.stopped) {
        audibleVoice = seg.voice;
        break;
      }
    }

    for (const voice of Array.from(this.activeVoices_)) {
      if (voice !== audibleVoice) {
        this.disposeVoice_(voice);
      }
    }

    // Clamp crossfade length to the available audio remaining at the target
    // beat so Web Audio never schedules a curve past the end of the buffer.
    const incomingRemaining = Math.max(
        0, this.audioBuffer_.duration - targetBeat.start);
    const fadeSec = Math.min(
        CROSSFADE_SEC, incomingRemaining, Math.max(0, targetBeat.duration));

    if (audibleVoice) {
      this.fadeOutVoice_(audibleVoice, now, fadeSec);
    }

    // Start the new voice at the exact seek point and reset the lookahead
    // timelines so future scheduler ticks continue cleanly from this beat.
    const incoming = this.spawnVoice_(
        now, targetBeat.start, fadeSec >= 0.002, fadeSec);
    const seg = {
      ctxStart: now,
      songStart: targetBeat.start,
      beatIndex: clampedIdx,
      voice: incoming,
    };
    this.schedCurrentVoice_ = incoming;
    this.schedSegment_ = seg;
    this.schedBeatIndex_ = clampedIdx;
    this.schedNextBoundaryCtxTime_ =
        seg.ctxStart + Math.max(0.02, targetBeat.end - seg.songStart);
    this.pendingForceJump_ = false;
    this.jumpCount_ += 1;
    this.segmentTimeline_ = [seg];
    this.seqTimeline_ = [];
    this.recordSeqCheckpoint_(
        now, clampedIdx, 0, this.policy_.minSequenceLen);

    this.onJump_({
      fromBeatIndex: prevSnap.beatIndex,
      toBeatIndex: clampedIdx,
      reason: optMeta.reason || 'click_seek',
      atCtxTime: now,
    });
    this.emitState_();
  }

  /**
   * Returns a live playback snapshot synchronized to `audioCtx_.currentTime`.
   *
   * @return {{
   *   isPlaying: boolean,
   *   beatIndex: number,
   *   sectionIndex: number,
   *   seqPos: number,
   *   seqLen: number,
   *   songTime: number,
   *   jumpCount: number,
   *   elapsedSec: number,
   *   energy: number,
   *   pendingForceJump: boolean
   * }} Current audible playback telemetry.
   */
  getSnapshot() {
    if (!this.isPlaying_ || !this.audioCtx_ || this.beats_.length === 0) {
      const pausedBeat = this.beats_[this.pausedBeatIndex_];
      const sectionIndex = pausedBeat &&
          Number.isInteger(pausedBeat.sectionIndex) ?
          pausedBeat.sectionIndex :
          -1;
      return {
        isPlaying: false,
        beatIndex: this.pausedBeatIndex_,
        sectionIndex,
        seqPos: 0,
        seqLen: Math.max(0, Number(this.policy_.minSequenceLen) || 0),
        songTime: this.pausedOffsetSec_,
        jumpCount: this.jumpCount_,
        elapsedSec: this.totalPlaySec_,
        energy: 0,
        pendingForceJump: this.pendingForceJump_,
      };
    }

    // Find the most recently started audio segment whose start time is already
    // in the past, then extrapolate exact audible song time from its anchor.
    const now = this.audioCtx_.currentTime;
    let activeSeg = this.segmentTimeline_[0];
    for (let i = this.segmentTimeline_.length - 1; i >= 0; i--) {
      if (this.segmentTimeline_[i].ctxStart <= now) {
        activeSeg = this.segmentTimeline_[i];
        break;
      }
    }

    const elapsedInSeg = activeSeg ? Math.max(0, now - activeSeg.ctxStart) : 0;
    const rawSongTime = activeSeg ? activeSeg.songStart + elapsedInSeg : 0;
    const duration = this.audioBuffer_ ? this.audioBuffer_.duration : 0;
    const songTime = Math.max(0, Math.min(duration, rawSongTime));
    const beatIndex = this.findBeatIndexForTime_(songTime);
    const curBeat = this.beats_[beatIndex];
    const sectionIndex = curBeat && Number.isInteger(curBeat.sectionIndex) ?
        curBeat.sectionIndex :
        -1;

    // Look up audible countdown state synchronized to `now`.
    let activeSeq = this.seqTimeline_[0] || null;
    for (let i = this.seqTimeline_.length - 1; i >= 0; i--) {
      if (this.seqTimeline_[i].ctxTime <= now) {
        activeSeq = this.seqTimeline_[i];
        break;
      }
    }
    const seqLen = activeSeq ?
        Math.max(1, activeSeq.seqLen) :
        Math.max(1, Number(this.policy_.minSequenceLen) || 1);
    const seqPos = activeSeq ?
        Math.max(0, Math.min(seqLen, activeSeq.seqPos)) :
        0;

    // Average the lowest 24 FFT bins (bass + low-mid punch) into a [0, 1]
    // live energy scalar for reactive visual effects.
    let energy = 0;
    if (this.analyser_ && this.freqBins_) {
      this.analyser_.getByteFrequencyData(this.freqBins_);
      let sum = 0;
      const sampleCount = Math.min(24, this.freqBins_.length);
      for (let i = 0; i < sampleCount; i++) {
        sum += this.freqBins_[i];
      }
      energy = sampleCount > 0 ? sum / (sampleCount * 255) : 0;
    }

    return {
      isPlaying: true,
      beatIndex,
      sectionIndex,
      seqPos,
      seqLen,
      songTime,
      jumpCount: this.jumpCount_,
      elapsedSec: this.totalPlaySec_ +
          Math.max(0, now - this.playStartCtxTime_),
      energy,
      pendingForceJump: this.pendingForceJump_,
    };
  }

  /**
   * Appends an audible countdown checkpoint and prunes old history entries.
   *
   * @private
   * @param {number} ctxTime AudioContext timestamp when beat becomes audible.
   * @param {number} beatIndex Beat index starting at `ctxTime`.
   * @param {number} seqPos Current phrase beat counter.
   * @param {number} seqLen Target phrase length in beats.
   */
  recordSeqCheckpoint_(ctxTime, beatIndex, seqPos, seqLen) {
    const beat = this.beats_[beatIndex];
    const sectionIndex = beat && Number.isInteger(beat.sectionIndex) ?
        beat.sectionIndex :
        -1;
    this.seqTimeline_.push({
      ctxTime,
      beatIndex,
      sectionIndex,
      seqPos: Math.max(0, seqPos),
      seqLen: Math.max(1, seqLen),
    });
    if (this.seqTimeline_.length > 64) {
      this.seqTimeline_.splice(0, this.seqTimeline_.length - 32);
    }
  }

  /**
   * Lookahead scheduling tick driven by `timer-worker.js` or `setInterval`.
   *
   * Uses a two-tier lookahead (`0.25 s` foreground, `1.5 s` hidden tab) plus
   * background-tab catch-up so beat boundaries stay tight even if throttled.
   *
   * @private
   */
  schedulerTick_() {
    if (!this.isPlaying_ || !this.audioCtx_ || !this.audioBuffer_) {
      return;
    }
    const now = this.audioCtx_.currentTime;

    // Catch-up guard: if background throttling stalled the timer past one or
    // more beat boundaries, fast-forward policy history to the audible beat.
    if (this.schedNextBoundaryCtxTime_ < now - 0.05) {
      const snap = this.getSnapshot();
      const caughtBeatIdx = snap.beatIndex;
      const duration = this.audioBuffer_.duration;

      if (caughtBeatIdx > this.schedBeatIndex_) {
        const skipped = caughtBeatIdx - this.schedBeatIndex_;
        for (let b = this.schedBeatIndex_; b < caughtBeatIdx; b++) {
          recordPlayedBeat(this.policy_, b);
        }
        this.policy_.currentSequence += skipped;
        this.policy_.beatsSinceJump += skipped;
      }

      // If audio drifted into the fade-out tail while stalled, wrap immediately
      // back into an earlier section rather than letting the track end.
      if (caughtBeatIdx >= this.loopGuardBeatIndex_ ||
          snap.songTime >= duration - 0.5) {
        const decision = stepJukeboxPolicy(this.policy_, {
          beats: this.beats_,
          currentBeatIndex: Math.min(caughtBeatIdx, this.beats_.length - 1),
          pendingForceJump: this.pendingForceJump_,
          forceLoop: true,
        });
        this.seekToBeat(decision.nextBeatIndex, {reason: decision.reason});
        return;
      }

      // Re-anchor the scheduler boundary to the end of the audible beat.
      const curBeat = this.beats_[caughtBeatIdx];
      this.schedBeatIndex_ = caughtBeatIdx;
      if (this.schedSegment_) {
        this.schedNextBoundaryCtxTime_ = this.schedSegment_.ctxStart +
            Math.max(0.02, curBeat.end - this.schedSegment_.songStart);
      } else {
        this.schedNextBoundaryCtxTime_ =
            now + Math.max(0.02, curBeat.end - snap.songTime);
      }
      this.recordSeqCheckpoint_(
          now,
          caughtBeatIdx,
          this.policy_.currentSequence,
          this.policy_.minSequenceLen);
    }

    // Use a tighter lookahead in the foreground (snappy user clicks) and a
    // wider horizon in hidden tabs so audio survives OS timer throttling.
    const lookaheadSec = this.isDocumentHidden_() ?
        LOOKAHEAD_BACKGROUND_SEC :
        LOOKAHEAD_FOREGROUND_SEC;
    const horizon = now + lookaheadSec;
    let safetyCounter = 0;

    // Walk forward beat-by-beat until every boundary inside the lookahead
    // horizon is decided and any jump crossfades are queued on the audio clock.
    while (this.schedNextBoundaryCtxTime_ <= horizon && safetyCounter < 24) {
      safetyCounter += 1;
      const boundaryTime = Math.max(
          now + 0.005, this.schedNextBoundaryCtxTime_);
      const currentIdx = this.schedBeatIndex_;
      const decision = stepJukeboxPolicy(this.policy_, {
        beats: this.beats_,
        currentBeatIndex: currentIdx,
        pendingForceJump: this.pendingForceJump_,
      });

      if (decision.consumedForceJump) {
        this.pendingForceJump_ = false;
      }

      const nextBeat = this.beats_[decision.nextBeatIndex];
      if (!nextBeat) {
        break;
      }

      if (decision.didJump) {
        // Schedule an equal-power crossfade from the outgoing voice into a new
        // voice starting at the destination beat's exact timestamp.
        const curBeat = this.beats_[currentIdx];
        const outgoingRemaining = Math.max(
            0, this.audioBuffer_.duration - curBeat.end);
        const incomingRemaining = Math.max(
            0, this.audioBuffer_.duration - nextBeat.start);
        const fadeSec = Math.min(
            CROSSFADE_SEC,
            outgoingRemaining,
            incomingRemaining,
            Math.max(0, nextBeat.duration));

        if (this.schedCurrentVoice_) {
          this.fadeOutVoice_(this.schedCurrentVoice_, boundaryTime, fadeSec);
        }

        const incomingVoice = this.spawnVoice_(
            boundaryTime, nextBeat.start, fadeSec >= 0.002, fadeSec);
        const newSeg = {
          ctxStart: boundaryTime,
          songStart: nextBeat.start,
          beatIndex: decision.nextBeatIndex,
          voice: incomingVoice,
        };
        this.schedCurrentVoice_ = incomingVoice;
        this.schedSegment_ = newSeg;
        this.schedBeatIndex_ = decision.nextBeatIndex;
        this.schedNextBoundaryCtxTime_ = newSeg.ctxStart +
            Math.max(0.02, nextBeat.end - newSeg.songStart);
        this.jumpCount_ += 1;

        // Keep only recent segment anchors so memory stays bounded over hours.
        this.segmentTimeline_.push(newSeg);
        if (this.segmentTimeline_.length > 16) {
          this.segmentTimeline_.splice(0, this.segmentTimeline_.length - 10);
        }

        this.recordSeqCheckpoint_(
            boundaryTime,
            decision.nextBeatIndex,
            0,
            this.policy_.minSequenceLen);

        this.onJump_({
          fromBeatIndex: currentIdx,
          toBeatIndex: decision.nextBeatIndex,
          reason: decision.reason,
          atCtxTime: boundaryTime,
        });
        this.emitState_();
      } else {
        // Sequential beat: let the existing AudioBufferSourceNode play
        // uninterrupted with zero splice and simply advance the next check.
        this.schedBeatIndex_ = decision.nextBeatIndex;
        if (this.schedSegment_) {
          this.schedNextBoundaryCtxTime_ = this.schedSegment_.ctxStart +
              Math.max(0.02, nextBeat.end - this.schedSegment_.songStart);
        } else {
          this.schedNextBoundaryCtxTime_ =
              boundaryTime + Math.max(0.02, nextBeat.duration);
        }
        this.recordSeqCheckpoint_(
            boundaryTime,
            decision.nextBeatIndex,
            this.policy_.currentSequence,
            this.policy_.minSequenceLen);
      }
    }
  }

  /**
   * Starts the lookahead scheduler via `timer-worker.js` with `setInterval`
   * fallback when Workers are unavailable.
   *
   * @private
   */
  startScheduler_() {
    this.clearScheduler_();
    if (this.allowTimerWorker_ && typeof Worker !== 'undefined') {
      try {
        const workerUrl = new URL('./timer-worker.js', import.meta.url);
        const worker = new Worker(workerUrl);
        worker.onmessage = () => this.schedulerTick_();
        worker.onerror = () => {
          this.clearScheduler_();
          if (this.isPlaying_) {
            this.schedulerTimer_ = setInterval(
                () => this.schedulerTick_(), SCHEDULER_TICK_MS);
          }
        };
        worker.postMessage({type: 'start', intervalMs: SCHEDULER_TICK_MS});
        this.timerWorker_ = worker;
        return;
      } catch {
        // Fall back cleanly to main-thread setInterval.
      }
    }
    this.schedulerTimer_ = setInterval(
        () => this.schedulerTick_(), SCHEDULER_TICK_MS);
  }

  /**
   * Creates and schedules a fresh AudioBufferSourceNode with its own GainNode.
   *
   * @private
   * @param {number} ctxStartTime AudioContext time to start playback.
   * @param {number} songOffsetSec Offset in seconds within `audioBuffer_`.
   * @param {boolean} applyFadeIn Whether to apply a post-boundary fade-in.
   * @param {number} fadeSec Crossfade duration in seconds.
   * @return {!Object} Tracked voice handle `{source, gain, stopped}`.
   */
  spawnVoice_(ctxStartTime, songOffsetSec, applyFadeIn, fadeSec) {
    const ctx = this.audioCtx_;
    const source = ctx.createBufferSource();
    const gain = ctx.createGain();
    source.buffer = this.audioBuffer_;
    source.connect(gain);
    gain.connect(this.masterGain_);

    const safeOffset = Math.max(
        0, Math.min(this.audioBuffer_.duration - 0.005, songOffsetSec));

    if (applyFadeIn && fadeSec >= 0.002) {
      gain.gain.setValueAtTime(0.0, ctxStartTime);
      gain.gain.setValueCurveAtTime(FADE_IN_CURVE, ctxStartTime, fadeSec);
    } else {
      gain.gain.setValueAtTime(1.0, ctxStartTime);
    }

    const voice = {source, gain, stopped: false};
    this.activeVoices_.add(voice);
    source.onended = () => {
      voice.stopped = true;
      this.activeVoices_.delete(voice);
      try {
        gain.disconnect();
      } catch {
        // Ignore disconnect errors on already-cleaned nodes.
      }
    };
    source.start(ctxStartTime, safeOffset);
    return voice;
  }

  /**
   * Schedules a clean equal-power fade-out and stop on an outgoing voice.
   *
   * @private
   * @param {!Object} voice Tracked outgoing voice handle.
   * @param {number} startTime AudioContext time where fade-out begins.
   * @param {number} fadeSec Fade duration in seconds.
   */
  fadeOutVoice_(voice, startTime, fadeSec) {
    if (voice.stopped) {
      return;
    }
    try {
      voice.gain.gain.cancelScheduledValues(startTime);
      if (fadeSec >= 0.002) {
        voice.gain.gain.setValueCurveAtTime(FADE_OUT_CURVE, startTime, fadeSec);
        voice.source.stop(startTime + fadeSec + 0.005);
      } else {
        voice.gain.gain.setValueAtTime(0.0, startTime);
        voice.source.stop(startTime + 0.002);
      }
    } catch {
      this.disposeVoice_(voice);
    }
  }

  /**
   * Immediately stops and disconnects a single tracked voice.
   *
   * @private
   * @param {!Object} voice Tracked voice handle.
   */
  disposeVoice_(voice) {
    if (voice.stopped) {
      this.activeVoices_.delete(voice);
      return;
    }
    voice.stopped = true;
    try {
      voice.source.onended = null;
      voice.source.stop();
    } catch {
      // Ignore InvalidStateError if source was already stopped.
    }
    try {
      voice.source.disconnect();
      voice.gain.disconnect();
    } catch {
      // Ignore disconnect errors.
    }
    this.activeVoices_.delete(voice);
  }

  /**
   * Cancels and disposes every active and lookahead-scheduled voice.
   *
   * @private
   */
  stopAllVoices_() {
    for (const voice of Array.from(this.activeVoices_)) {
      this.disposeVoice_(voice);
    }
    this.schedCurrentVoice_ = null;
    this.schedSegment_ = null;
    this.segmentTimeline_ = [];
    this.seqTimeline_ = [];
  }

  /**
   * Stops both the Worker timer and fallback `setInterval` timer.
   *
   * @private
   */
  clearScheduler_() {
    if (this.timerWorker_) {
      try {
        this.timerWorker_.postMessage({type: 'stop'});
        this.timerWorker_.terminate();
      } catch {
        // Ignore worker shutdown errors.
      }
      this.timerWorker_ = null;
    }
    if (this.schedulerTimer_ !== null) {
      clearInterval(this.schedulerTimer_);
      this.schedulerTimer_ = null;
    }
  }

  /**
   * Binary-searches `this.beats_` to find the beat active at `timeSec`.
   *
   * @private
   * @param {number} timeSec Playback position in seconds.
   * @return {number} Matching beat index clamped to `[0, beats.length - 1]`.
   */
  findBeatIndexForTime_(timeSec) {
    const beats = this.beats_;
    if (beats.length === 0) {
      return 0;
    }
    let lo = 0;
    let hi = beats.length - 1;
    let ans = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (beats[mid].start <= timeSec + 0.005) {
        ans = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return ans;
  }

  /**
   * Emits a state update notification to UI subscribers.
   *
   * @private
   */
  emitState_() {
    this.onStateChange_({
      isPlaying: this.isPlaying_,
      pendingForceJump: this.pendingForceJump_,
      jumpCount: this.jumpCount_,
    });
  }
}
