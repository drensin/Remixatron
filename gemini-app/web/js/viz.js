/**
 * @fileoverview Main-thread ambient visualizer coordinator for Remixatron V4.
 *
 * Ports V3's visual identity (neon glowing segment ring, 720-bin inner
 * waveform, glowing beat cursor, center branch countdown, quadratic jump arcs,
 * WebGL2 Fog shader, Mist clouds, and Lava Lamp blobs) without OffscreenCanvas
 * or `renderer.worker.js`:
 *  - `#jukebox-canvas` redraws ONLY when dirty (on track load, resize, or
 *    `activeSegmentIndex` change) at capped `dpr <= 2`.
 *  - `#sync-overlay` renders the 60 FPS cursor, countdown ring, candidate arcs,
 *    and 900 ms fading executed-jump flashes, and handles click-to-jump ring
 *    hit testing.
 *  - `#bg-shader` (Fog) and `#lava-lamp` (Mist / Lava) run at capped `dpr <= 1`
 *    and pause automatically when `document.hidden` or mode is `'none'`.
 */

import {MistEffect} from './mist.js';
import {MoodShader} from './mood-shader.js';

/** Neon segment color palette matching Remixatron V3. */
const SEGMENT_COLORS = [
  '#FF0055', '#00FF99', '#00CCFF', '#FFAA00', '#CC00FF',
  '#FF3300', '#AAFF00', '#0055FF', '#FF00AA', '#00FF55',
];

/** RGB float equivalents of `SEGMENT_COLORS` for Fog, Mist, and Lava modes. */
const MOOD_PALETTE = [
  [1.0, 0.0, 0.33],
  [0.0, 1.0, 0.6],
  [0.0, 0.8, 1.0],
  [1.0, 0.67, 0.0],
  [0.8, 0.0, 1.0],
  [1.0, 0.2, 0.0],
  [0.67, 1.0, 0.0],
  [0.0, 0.33, 1.0],
  [1.0, 0.0, 0.67],
  [0.0, 1.0, 0.33],
];

/** Duration of a fading executed-jump arc highlight in milliseconds. */
const JUMP_FLASH_MS = 900;

/** Maximum simultaneous Lava Lamp blobs. */
const MAX_BLOBS = 30;

/** Inner waveform geometry constants matching V3 `renderer.worker.js`. */
const WAVEFORM_WIDTH_RATIO = 1.5;
const WAVEFORM_GAP = 3;
const WAVEFORM_MIN_AMPLITUDE = 0.1;

/**
 * Pure hit-test helper mapping pointer coordinates relative to ring center
 * onto the nearest beat index when the click lands on the ring band.
 *
 * Hit band is `[max(8, radius - 36), radius + 24]` CSS pixels (generous touch
 * target on phones/tablets) with 12 o'clock = `0 s` proceeding clockwise.
 *
 * @param {number} dx Pointer X offset from ring center in CSS pixels.
 * @param {number} dy Pointer Y offset from ring center in CSS pixels.
 * @param {number} radius Ring radius in CSS pixels.
 * @param {number} duration Total track duration in seconds.
 * @param {!Array<{start: number}>} beats Visualization beat objects.
 * @return {number} Nearest beat index, or `-1` if outside the ring band.
 */
export function computeRingHitBeat(dx, dy, radius, duration, beats) {
  if (!Array.isArray(beats) || beats.length === 0 ||
      !Number.isFinite(radius) || radius <= 0 ||
      !Number.isFinite(duration) || duration <= 0) {
    return -1;
  }
  const dist = Math.hypot(dx, dy);
  const minR = Math.max(8, radius - 36);
  const maxR = radius + 24;
  if (dist < minR || dist > maxR) {
    return -1;
  }

  // Convert Cartesian (dx, dy) to clockwise angle starting at 12 o'clock.
  const twoPi = Math.PI * 2;
  const theta = ((Math.atan2(dy, dx) + Math.PI / 2) % twoPi + twoPi) % twoPi;
  const targetTime = (theta / twoPi) * duration;

  let bestIdx = 0;
  let bestDelta = Infinity;
  for (let i = 0; i < beats.length; i++) {
    const delta = Math.abs(beats[i].start - targetTime);
    if (delta < bestDelta) {
      bestDelta = delta;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Coordinates the ambient canvas layers and click-to-jump interaction.
 */
export class InfiniteJukeboxViz {
  /**
   * @param {!HTMLCanvasElement} jukeboxCanvas Static ring + waveform canvas.
   * @param {{
   *   syncOverlay: (?HTMLCanvasElement|undefined),
   *   lavaCanvas: (?HTMLCanvasElement|undefined),
   *   bgShaderCanvas: (?HTMLCanvasElement|undefined),
   *   onBeatClick: (function(number): void)=,
   *   canInteract: (function(): boolean)=
   * }=} optConfig Optional DOM canvas references and interaction callbacks.
   */
  constructor(jukeboxCanvas, optConfig = {}) {
    /** @private @const {!HTMLCanvasElement} */
    this.jukeboxCanvas_ = jukeboxCanvas;

    /** @private @const {?CanvasRenderingContext2D} */
    this.jukeboxCtx_ = jukeboxCanvas.getContext('2d');

    /** @private @const {?HTMLCanvasElement} */
    this.syncOverlay_ = optConfig.syncOverlay ||
        document.getElementById('sync-overlay');

    /** @private @const {?CanvasRenderingContext2D} */
    this.syncCtx_ = this.syncOverlay_ ?
        this.syncOverlay_.getContext('2d') :
        null;

    /** @private @const {?HTMLCanvasElement} */
    this.lavaCanvas_ = optConfig.lavaCanvas ||
        document.getElementById('lava-lamp');

    /** @private @const {?CanvasRenderingContext2D} */
    this.lavaCtx_ = this.lavaCanvas_ ?
        this.lavaCanvas_.getContext('2d') :
        null;

    /** @private @const {?HTMLCanvasElement} */
    this.bgShaderCanvas_ = optConfig.bgShaderCanvas ||
        document.getElementById('bg-shader');

    /** @private @const {function(number): void} */
    this.onBeatClick_ = optConfig.onBeatClick || (() => {});

    /** @private @const {function(): boolean} */
    this.canInteract_ = optConfig.canInteract || (() => true);

    /** @private {!Array<!Object>} */
    this.beats_ = [];

    /** @private {!Array<!Object>} */
    this.segments_ = [];

    /** @private {!Float32Array} */
    this.waveformEnvelope_ = new Float32Array(0);

    /** @private {number} */
    this.duration_ = 0;

    /** @private {number} */
    this.width_ = 0;

    /** @private {number} */
    this.height_ = 0;

    /** @private {number} */
    this.centerX_ = 0;

    /** @private {number} */
    this.centerY_ = 0;

    /** @private {number} */
    this.radius_ = 0;

    /** @private {number} */
    this.activeBeatIndex_ = -1;

    /** @private {number} */
    this.activeSegmentIndex_ = -1;

    /** @private {number} */
    this.currentSeqPos_ = 0;

    /** @private {number} */
    this.currentSeqLen_ = 0;

    /** @private {number} */
    this.lastBeatAtMs_ = 0;

    /** @private {number} */
    this.currentBeatStart_ = 0;

    /** @private {number} */
    this.currentBeatDuration_ = 0.5;

    /** @private {boolean} */
    this.isPlaying_ = false;

    /** @private {boolean} */
    this.jukeboxDirty_ = false;

    /** @private {'none'|'fog'|'mist'|'lava'} */
    this.vizMode_ = 'none';

    /** @private {number} */
    this.lavaBeatCounter_ = 0;

    /** @private {!Array<!Object>} */
    this.blobs_ = [];

    /** @private {!Array<!Object>} */
    this.jumpFlashes_ = [];

    /** @private {number} */
    this.smoothedEnergy_ = 0.5;

    /** @private {number} */
    this.smoothedCentroid_ = 0.5;

    /** @private {!Array<number>} */
    this.currentMoodColor_ = [0.0, 0.72, 1.0];

    /** @private {number} Decaying Fog transition pulse in [0, 1]. */
    this.fogNovelty_ = 0.0;

    /** @private {?MistEffect} */
    this.mist_ = this.lavaCtx_ ? new MistEffect(this.lavaCtx_, 1, 1) : null;

    /** @private {?MoodShader} */
    this.moodShader_ = null;
    if (this.bgShaderCanvas_) {
      const shader = new MoodShader(this.bgShaderCanvas_);
      if (shader.initWebGL()) {
        this.moodShader_ = shader;
      }
    }

    /** @private {number} */
    this.lastBgFrameMs_ = 0;

    /** @private {number} */
    this.lastFogFrameMs_ = 0;

    /** @private {?number} */
    this.bgRafId_ = null;

    this.resize();
    this.setVizMode('none');
    this.bindInteraction_();
    const onViewportResize = () => this.resize();
    window.addEventListener('resize', onViewportResize);
    window.addEventListener('orientationchange', onViewportResize);
    if (window.visualViewport) {
      window.visualViewport.addEventListener('resize', onViewportResize);
    }
    this.startBackgroundLoop_();
  }

  /**
   * Switches the active background effect (`'none'`, `'fog'`, `'mist'`,
   * `'lava'`).
   *
   * @param {'none'|'fog'|'mist'|'lava'} mode Selected background mode.
   */
  setVizMode(mode) {
    const valid = ['none', 'fog', 'mist', 'lava'];
    this.vizMode_ = valid.includes(mode) ? mode : 'none';

    if (this.lavaCanvas_) {
      const showLava = this.vizMode_ === 'lava' || this.vizMode_ === 'mist';
      this.lavaCanvas_.style.display = showLava ? 'block' : 'none';
      if (!showLava && this.lavaCtx_) {
        this.lavaCtx_.clearRect(0, 0, this.width_, this.height_);
      }
    }
    if (this.bgShaderCanvas_) {
      const showFog = this.vizMode_ === 'fog';
      this.bgShaderCanvas_.style.display = showFog ? 'block' : 'none';
      if (showFog && this.moodShader_) {
        const bgDpr = Math.min(window.devicePixelRatio || 1, 1);
        this.moodShader_.resize(this.width_, this.height_, bgDpr);
        this.renderFogFrame_(performance.now());
      }
    }
    if (this.vizMode_ !== 'mist' && this.mist_) {
      this.mist_.clear();
    }
    if (this.vizMode_ !== 'lava') {
      this.blobs_ = [];
    }
  }

  /**
   * Updates playing state so cursor interpolation pauses cleanly when audio
   * is paused.
   *
   * @param {boolean} isPlaying True while audio playback is active.
   */
  setPlaying(isPlaying) {
    this.isPlaying_ = Boolean(isPlaying);
  }

  /**
   * Loads adapted beat/segment geometry and triggers a static ring redraw.
   *
   * @param {{
   *   duration: number,
   *   beats: !Array<!Object>,
   *   segments: !Array<!Object>
   * }} payload Output from `buildVizPayload`.
   */
  setData(payload) {
    this.beats_ = Array.isArray(payload.beats) ? payload.beats : [];
    this.segments_ = Array.isArray(payload.segments) ? payload.segments : [];
    this.duration_ = Number(payload.duration) || 0;
    if (this.duration_ <= 0 && this.beats_.length > 0) {
      const last = this.beats_[this.beats_.length - 1];
      this.duration_ = last.start + last.duration;
    }
    this.jukeboxDirty_ = true;
    this.redrawJukeboxIfDirty_();
  }

  /**
   * Loads the 720-bin inner waveform envelope and marks the static ring dirty.
   *
   * @param {!ArrayLike<number>} envelope Normalized RMS values in [0, 1].
   */
  setWaveformEnvelope(envelope) {
    this.waveformEnvelope_ = new Float32Array(envelope || []);
    this.jukeboxDirty_ = true;
    this.redrawJukeboxIfDirty_();
  }

  /**
   * Clears all track geometry, particles, and canvases.
   */
  clear() {
    this.beats_ = [];
    this.segments_ = [];
    this.waveformEnvelope_ = new Float32Array(0);
    this.duration_ = 0;
    this.activeBeatIndex_ = -1;
    this.activeSegmentIndex_ = -1;
    this.currentSeqPos_ = 0;
    this.currentSeqLen_ = 0;
    this.blobs_ = [];
    this.jumpFlashes_ = [];
    this.jukeboxDirty_ = false;
    this.isPlaying_ = false;

    if (this.jukeboxCtx_) {
      this.jukeboxCtx_.clearRect(0, 0, this.width_, this.height_);
    }
    if (this.syncCtx_) {
      this.syncCtx_.clearRect(0, 0, this.width_, this.height_);
    }
    if (this.mist_) {
      this.mist_.clear();
    }
    if (this.lavaCtx_) {
      this.lavaCtx_.clearRect(0, 0, this.width_, this.height_);
    }
  }

  /**
   * Resizes all canvases with capped DPR (`<= 2` ring/overlay, `<= 1`
   * background effects) and fixes V3's missing initial `moodShader.resize()`.
   */
  resize() {
    const parent = this.jukeboxCanvas_.parentElement;
    const rect = parent ?
        parent.getBoundingClientRect() :
        {width: window.innerWidth, height: window.innerHeight};
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const fgDpr = Math.min(window.devicePixelRatio || 1, 2);
    const bgDpr = Math.min(window.devicePixelRatio || 1, 1);

    this.width_ = w;
    this.height_ = h;
    this.centerX_ = w / 2;
    this.centerY_ = h / 2;
    this.radius_ = Math.min(w, h) / 2.2;

    // Static jukebox ring canvas.
    this.jukeboxCanvas_.width = Math.floor(w * fgDpr);
    this.jukeboxCanvas_.height = Math.floor(h * fgDpr);
    if (this.jukeboxCtx_) {
      this.jukeboxCtx_.setTransform(fgDpr, 0, 0, fgDpr, 0, 0);
    }

    // 60 FPS sync overlay canvas.
    if (this.syncOverlay_ && this.syncCtx_) {
      this.syncOverlay_.width = Math.floor(w * fgDpr);
      this.syncOverlay_.height = Math.floor(h * fgDpr);
      this.syncCtx_.setTransform(fgDpr, 0, 0, fgDpr, 0, 0);
    }

    // Lava / Mist background canvas (capped at 1x DPR for low GPU/CPU load).
    if (this.lavaCanvas_ && this.lavaCtx_) {
      this.lavaCanvas_.width = Math.floor(w * bgDpr);
      this.lavaCanvas_.height = Math.floor(h * bgDpr);
      this.lavaCtx_.setTransform(bgDpr, 0, 0, bgDpr, 0, 0);
    }
    if (this.mist_) {
      this.mist_.resize(w, h);
    }

    // WebGL2 MoodShader (immediate resize fixes V3's 300x150 bug).
    if (this.moodShader_) {
      this.moodShader_.resize(w, h, bgDpr);
    }

    this.jukeboxDirty_ = true;
    this.redrawJukeboxIfDirty_();
  }

  /**
   * Fires strictly once per audible beat change to spawn ambient particles,
   * update countdown state, and mark `#jukebox-canvas` dirty on segment change.
   *
   * @param {number} beatIndex Newly active beat index.
   * @param {number} segmentIndex Newly active section index.
   * @param {number} seqPos Audible beat offset within current remix phrase.
   * @param {number} seqLen Audible target phrase length in beats.
   */
  onBeat(beatIndex, segmentIndex, seqPos, seqLen) {
    this.activeBeatIndex_ = beatIndex;
    this.currentSeqPos_ = Math.max(0, Number(seqPos) || 0);
    this.currentSeqLen_ = Math.max(0, Number(seqLen) || 0);
    this.lastBeatAtMs_ = performance.now();

    if (segmentIndex !== this.activeSegmentIndex_) {
      this.activeSegmentIndex_ = segmentIndex;
      this.fogNovelty_ = 1.0;
      this.jukeboxDirty_ = true;
      this.redrawJukeboxIfDirty_();
    }

    if (beatIndex < 0 || beatIndex >= this.beats_.length) {
      return;
    }

    const beat = this.beats_[beatIndex];
    this.currentBeatStart_ = beat.start;
    this.currentBeatDuration_ = Math.max(0.05, beat.duration || 0.5);

    if (this.isPlaying_ && this.vizMode_ === 'lava') {
      this.lavaBeatCounter_ += 1;
      if (this.lavaBeatCounter_ >= 4) {
        this.lavaBeatCounter_ = 0;
        const energy = beat.energy ?? 0.5;
        const cluster = beat.cluster ?? 0;
        const color = MOOD_PALETTE[cluster % MOOD_PALETTE.length];
        this.spawnBlob_(energy, color);
      }
    }

    if (this.isPlaying_ && this.vizMode_ === 'mist' && this.mist_) {
      const cluster = beat.cluster ?? 0;
      const color = MOOD_PALETTE[cluster % MOOD_PALETTE.length];
      this.mist_.spawn(color, this.lastBeatAtMs_);
    }
  }

  /**
   * Schedules a 900 ms luminous flash along an executed remix jump arc,
   * synchronized to the exact Web Audio `atCtxTime` jump boundary.
   *
   * @param {number} fromBeatIndex Source beat index.
   * @param {number} toBeatIndex Destination beat index.
   * @param {number=} atCtxTime Optional AudioContext time when jump fires.
   */
  triggerJumpArc(fromBeatIndex, toBeatIndex, atCtxTime = 0) {
    this.jumpFlashes_.push({
      fromBeatIndex,
      toBeatIndex,
      atCtxTime: Number(atCtxTime) || 0,
      startedMs: null,
    });
    if (this.jumpFlashes_.length > 12) {
      this.jumpFlashes_.shift();
    }
  }

  /**
   * Renders the 60 FPS sync-critical overlay: smooth cursor, candidate arcs,
   * fading executed jump arcs, and clamped center branch countdown ring.
   *
   * @param {number=} nowMs Current `performance.now()` timestamp.
   * @param {number=} audioCtxTime Current AudioContext time in seconds.
   */
  renderSyncOverlay(nowMs = performance.now(), audioCtxTime = 0) {
    if (!this.syncCtx_) {
      return;
    }
    const ctx = this.syncCtx_;
    ctx.clearRect(0, 0, this.width_, this.height_);

    if (this.beats_.length === 0 || this.duration_ <= 0) {
      return;
    }
    if (this.activeBeatIndex_ < 0 ||
        this.activeBeatIndex_ >= this.beats_.length) {
      return;
    }

    const beat = this.beats_[this.activeBeatIndex_];
    this.drawCandidateArcs_(ctx, beat);
    this.drawJumpFlashes_(ctx, nowMs, audioCtxTime);
    this.drawCursor_(ctx, beat, nowMs);

    if (this.currentSeqLen_ > 0) {
      this.drawCountdown_(ctx);
    }
    this.drawActiveSectionLabel_(ctx);
  }

  /**
   * Converts a song timestamp in seconds into a clockwise radian angle
   * starting at 12 o'clock (`-PI / 2`).
   *
   * @private
   * @param {number} timeSec Time in seconds.
   * @return {number} Angle in radians.
   */
  getAngle_(timeSec) {
    return (timeSec / this.duration_) * Math.PI * 2 - Math.PI / 2;
  }

  /**
   * Redraws `#jukebox-canvas` (faint ambient jump web + 720-bin inner waveform
   * + 3-pass neon segment arcs) only when marked dirty.
   *
   * @private
   */
  redrawJukeboxIfDirty_() {
    if (!this.jukeboxDirty_ || !this.jukeboxCtx_) {
      return;
    }
    this.jukeboxDirty_ = false;
    const ctx = this.jukeboxCtx_;
    ctx.clearRect(0, 0, this.width_, this.height_);

    if (this.beats_.length === 0 || this.duration_ <= 0) {
      return;
    }

    ctx.lineCap = 'butt';
    this.drawAllJumpArcs_(ctx);
    this.drawWaveformRing_(ctx);
    this.drawSegments_(ctx);
  }

  /**
   * Draws all detected remix jump connections faintly across the ring interior.
   *
   * Cached onto `#jukebox-canvas` so even dense graphs cost zero per-frame CPU
   * during 60 FPS playback. Symmetric jump pairs are deduplicated and opacity
   * adapts smoothly to total edge count so both sparse and dense tracks remain
   * atmospheric without washing out the active bold jump arcs drawn on top.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Static jukebox canvas 2D context.
   */
  drawAllJumpArcs_(ctx) {
    const numBeats = this.beats_.length;
    if (numBeats < 2) {
      return;
    }

    const innerR = Math.max(10, this.radius_ - 20);
    const seenPairs = new Set();
    const edges = [];

    // Walk every beat's jump list and keep each undirected pair once so
    // bidirectional edges are not double-drawn at double brightness.
    for (let srcIdx = 0; srcIdx < numBeats; srcIdx++) {
      const candidates = this.beats_[srcIdx].jump_candidates;
      if (!Array.isArray(candidates) || candidates.length === 0) {
        continue;
      }
      for (let c = 0; c < candidates.length; c++) {
        const dstIdx = candidates[c];
        if (dstIdx < 0 || dstIdx >= numBeats || dstIdx === srcIdx) {
          continue;
        }
        const lo = srcIdx < dstIdx ? srcIdx : dstIdx;
        const hi = srcIdx < dstIdx ? dstIdx : srcIdx;
        const pairKey = lo * numBeats + hi;
        if (seenPairs.has(pairKey)) {
          continue;
        }
        seenPairs.add(pairKey);
        edges.push({srcIdx, dstIdx});
      }
    }

    if (edges.length === 0) {
      return;
    }

    // Scale opacity smoothly with unique edge count: clear silk threads on
    // sparse tracks (~0.20) and delicate glowing ribbons on dense tracks.
    const alpha = Math.max(0.06, Math.min(0.20, 32 / edges.length));

    ctx.save();
    ctx.globalCompositeOperation = 'screen';
    ctx.lineWidth = 1.0;
    ctx.shadowBlur = 0;
    ctx.globalAlpha = alpha;

    // Draw each jump connection as a quadratic curve pulled toward the ring
    // center, tinted by the destination section's neon color.
    for (let i = 0; i < edges.length; i++) {
      const edge = edges[i];
      const srcBeat = this.beats_[edge.srcIdx];
      const dstBeat = this.beats_[edge.dstIdx];
      const srcAngle = this.getAngle_(srcBeat.start);
      const dstAngle = this.getAngle_(dstBeat.start);
      const sx = this.centerX_ + Math.cos(srcAngle) * innerR;
      const sy = this.centerY_ + Math.sin(srcAngle) * innerR;
      const tx = this.centerX_ + Math.cos(dstAngle) * innerR;
      const ty = this.centerY_ + Math.sin(dstAngle) * innerR;

      const dstSeg = this.segments_[dstBeat.segment];
      ctx.strokeStyle = dstSeg ?
          SEGMENT_COLORS[dstSeg.label % SEGMENT_COLORS.length] :
          '#FFFFFF';

      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(this.centerX_, this.centerY_, tx, ty);
      ctx.stroke();
    }

    ctx.restore();
  }

  /**
   * Draws V3's 3-pass neon glow segment arcs around the outer ring.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Canvas 2D context.
   */
  drawSegments_(ctx) {
    for (let i = 0; i < this.segments_.length; i++) {
      const seg = this.segments_[i];
      const startAngle = this.getAngle_(seg.start_time);
      const endAngle = this.getAngle_(seg.end_time);
      if (endAngle <= startAngle) {
        continue;
      }
      const color = SEGMENT_COLORS[seg.label % SEGMENT_COLORS.length];
      const isActive =
          this.activeSegmentIndex_ === -1 || this.activeSegmentIndex_ === i;

      // Pass 1: wide outer glow.
      ctx.lineWidth = 20;
      ctx.shadowBlur = 25;
      ctx.shadowColor = color;
      ctx.strokeStyle = color;
      ctx.globalAlpha = isActive ? 0.25 : 0.08;
      ctx.beginPath();
      ctx.arc(this.centerX_, this.centerY_, this.radius_, startAngle, endAngle);
      ctx.stroke();

      // Pass 2: medium inner bloom.
      ctx.lineWidth = 15;
      ctx.shadowBlur = 10;
      ctx.globalAlpha = isActive ? 0.5 : 0.15;
      ctx.beginPath();
      ctx.arc(this.centerX_, this.centerY_, this.radius_, startAngle, endAngle);
      ctx.stroke();

      // Pass 3: crisp neon core.
      ctx.lineWidth = 8;
      ctx.shadowBlur = 0;
      ctx.globalAlpha = isActive ? 1.0 : 0.4;
      ctx.beginPath();
      ctx.arc(this.centerX_, this.centerY_, this.radius_, startAngle, endAngle);
      ctx.stroke();
    }
    ctx.shadowBlur = 0;
    ctx.globalAlpha = 1.0;
  }

  /**
   * Draws the 720-bin inner RMS waveform ring inside the neon segment circle.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Canvas 2D context.
   */
  drawWaveformRing_(ctx) {
    const numBars = this.waveformEnvelope_.length;
    if (numBars === 0 || this.segments_.length === 0) {
      return;
    }

    // Position the inner waveform band just inside the outer neon ring,
    // leaving a crisp gap so bright bars never bleed into segment arcs.
    const segmentRingWidth = 15;
    const waveformRingWidth = segmentRingWidth * WAVEFORM_WIDTH_RATIO;
    const baselineRadius =
        this.radius_ - segmentRingWidth / 2 - WAVEFORM_GAP -
        waveformRingWidth / 2;
    if (baselineRadius <= 12) {
      return;
    }

    // Advance a monotonic segment cursor as we sweep clockwise from 12 o'clock
    // so each waveform bar inherits active/dim styling in O(1) amortized time.
    let segCursor = 0;
    ctx.lineWidth = 1.5;
    ctx.lineCap = 'round';

    for (let i = 0; i < numBars; i++) {
      const normalizedPos = i / numBars;
      const angle = normalizedPos * Math.PI * 2 - Math.PI / 2;
      const time = normalizedPos * this.duration_;

      while (segCursor + 1 < this.segments_.length &&
             time >= this.segments_[segCursor].end_time) {
        segCursor += 1;
      }
      const seg = this.segments_[segCursor];
      const inSeg = seg && time >= seg.start_time && time <= seg.end_time;
      const isActive = inSeg &&
          (this.activeSegmentIndex_ === -1 ||
           this.activeSegmentIndex_ === segCursor);

      // Clamp quiet passages to a small minimum height so silent intros still
      // draw a subtle unbroken circular hairline.
      const amp = Math.max(
          this.waveformEnvelope_[i] || 0, WAVEFORM_MIN_AMPLITUDE);
      const halfH = (waveformRingWidth / 2) * amp;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);

      ctx.beginPath();
      ctx.moveTo(
          this.centerX_ + cosA * (baselineRadius - halfH),
          this.centerY_ + sinA * (baselineRadius - halfH));
      ctx.lineTo(
          this.centerX_ + cosA * (baselineRadius + halfH),
          this.centerY_ + sinA * (baselineRadius + halfH));

      // Illuminate bars belonging to the active section in glowing white and
      // dim inactive sections so the listener can see where playback sits.
      if (isActive) {
        ctx.shadowBlur = 6;
        ctx.shadowColor = '#FFFFFF';
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = '#FFFFFF';
      } else {
        ctx.shadowBlur = 0;
        ctx.globalAlpha = 0.35;
        ctx.strokeStyle = '#AAAAAA';
      }
      ctx.stroke();
    }

    ctx.shadowBlur = 0;
    ctx.globalAlpha = 1.0;
    ctx.lineCap = 'butt';
  }

  /**
   * Draws the smoothly interpolated white glowing playback cursor.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   * @param {!Object} beat Active beat object.
   * @param {number} nowMs Current `performance.now()` timestamp.
   */
  drawCursor_(ctx, beat, nowMs) {
    let timeSec = beat.start;
    if (this.isPlaying_ && this.lastBeatAtMs_ > 0) {
      const elapsedSec = Math.max(0, (nowMs - this.lastBeatAtMs_) / 1000);
      const progress = Math.min(1, elapsedSec / this.currentBeatDuration_);
      timeSec = this.currentBeatStart_ + this.currentBeatDuration_ * progress;
    }

    const angle = this.getAngle_(timeSec);
    const x = this.centerX_ + Math.cos(angle) * this.radius_;
    const y = this.centerY_ + Math.sin(angle) * this.radius_;

    ctx.shadowBlur = 15;
    ctx.shadowColor = '#FFFFFF';
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fillStyle = '#FFFFFF';
    ctx.fill();
    ctx.shadowBlur = 0;
  }

  /**
   * Draws candidate jump arcs radiating from the currently active beat.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   * @param {!Object} beat Active beat object with `jump_candidates`.
   */
  drawCandidateArcs_(ctx, beat) {
    const candidates = beat.jump_candidates;
    if (!Array.isArray(candidates) || candidates.length === 0) {
      return;
    }

    const innerR = Math.max(10, this.radius_ - 20);
    const angle = this.getAngle_(beat.start);
    const sx = this.centerX_ + Math.cos(angle) * innerR;
    const sy = this.centerY_ + Math.sin(angle) * innerR;

    ctx.globalCompositeOperation = 'screen';

    for (const targetIdx of candidates) {
      if (targetIdx < 0 || targetIdx >= this.beats_.length) {
        continue;
      }
      const targetBeat = this.beats_[targetIdx];
      const targetAngle = this.getAngle_(targetBeat.start);
      const tx = this.centerX_ + Math.cos(targetAngle) * innerR;
      const ty = this.centerY_ + Math.sin(targetAngle) * innerR;

      const targetSeg = this.segments_[targetBeat.segment];
      const color = targetSeg ?
          SEGMENT_COLORS[targetSeg.label % SEGMENT_COLORS.length] :
          '#FFFFFF';

      // Pass 1: bold outer glow so active jump paths stand out clearly above
      // the faint static jump web.
      ctx.lineWidth = 5.0;
      ctx.shadowBlur = 14;
      ctx.shadowColor = color;
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.45;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(this.centerX_, this.centerY_, tx, ty);
      ctx.stroke();

      // Pass 2: crisp bright core.
      ctx.lineWidth = 2.2;
      ctx.shadowBlur = 0;
      ctx.globalAlpha = 0.92;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(this.centerX_, this.centerY_, tx, ty);
      ctx.stroke();
    }

    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1.0;
  }

  /**
   * Draws 900 ms fading quadratic flashes for executed remix jumps, starting
   * each flash at the exact Web Audio boundary `atCtxTime`.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   * @param {number} nowMs Current `performance.now()` timestamp.
   * @param {number} audioCtxTime Current Web Audio clock time in seconds.
   */
  drawJumpFlashes_(ctx, nowMs, audioCtxTime) {
    if (this.jumpFlashes_.length === 0) {
      return;
    }

    const innerR = Math.max(10, this.radius_ - 20);
    ctx.globalCompositeOperation = 'screen';
    let writeIdx = 0;

    for (let i = 0; i < this.jumpFlashes_.length; i++) {
      const flash = this.jumpFlashes_[i];
      // Wait until the scheduled audio jump actually becomes audible, and drop
      // stale jumps that already expired while the tab was hidden.
      if (flash.startedMs === null) {
        if (flash.atCtxTime > 0 && audioCtxTime > 0) {
          if (audioCtxTime < flash.atCtxTime) {
            this.jumpFlashes_[writeIdx++] = flash;
            continue;
          }
          if ((audioCtxTime - flash.atCtxTime) * 1000 >= JUMP_FLASH_MS) {
            continue;
          }
        }
        flash.startedMs = nowMs;
      }

      const age = nowMs - flash.startedMs;
      if (age >= JUMP_FLASH_MS) {
        continue;
      }
      this.jumpFlashes_[writeIdx++] = flash;

      const srcBeat = this.beats_[flash.fromBeatIndex];
      const dstBeat = this.beats_[flash.toBeatIndex];
      if (!srcBeat || !dstBeat) {
        continue;
      }

      const fade = Math.max(0, 1 - age / JUMP_FLASH_MS);
      const srcAngle = this.getAngle_(srcBeat.start);
      const dstAngle = this.getAngle_(dstBeat.start);
      const sx = this.centerX_ + Math.cos(srcAngle) * innerR;
      const sy = this.centerY_ + Math.sin(srcAngle) * innerR;
      const tx = this.centerX_ + Math.cos(dstAngle) * innerR;
      const ty = this.centerY_ + Math.sin(dstAngle) * innerR;

      ctx.lineWidth = 3 + 3 * fade;
      ctx.shadowBlur = 18 * fade;
      ctx.shadowColor = '#FFFFFF';
      ctx.strokeStyle = '#FFFFFF';
      ctx.globalAlpha = 0.85 * fade;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(this.centerX_, this.centerY_, tx, ty);
      ctx.stroke();
    }

    this.jumpFlashes_.length = writeIdx;
    ctx.shadowBlur = 0;
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1.0;
  }

  /**
   * Draws the clamped center countdown ring showing beats until next branch.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   */
  drawCountdown_(ctx) {
    const cx = this.centerX_;
    const cy = this.centerY_;
    const seqLen = Math.max(1, this.currentSeqLen_);
    const remaining = Math.max(0, seqLen - this.currentSeqPos_);
    const pct = Math.min(1, Math.max(0, this.currentSeqPos_ / seqLen));

    let color = '#00CCFF';
    if (remaining <= 4) {
      color = '#FFAA00';
    }
    if (remaining <= 1) {
      color = '#FF0055';
    }

    ctx.beginPath();
    ctx.arc(cx, cy, 40, 0, Math.PI * 2);
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
    ctx.stroke();

    const startAngle = -Math.PI / 2;
    const endAngle = startAngle + Math.PI * 2 * (1.0 - pct);
    ctx.beginPath();
    ctx.arc(cx, cy, 40, startAngle, endAngle, false);
    ctx.strokeStyle = color;
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    ctx.stroke();
    ctx.lineCap = 'butt';

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = color;
    ctx.font = 'bold 24px system-ui, -apple-system, sans-serif';
    ctx.fillText(String(remaining), cx, cy - 2);

    ctx.font = '8px system-ui, -apple-system, sans-serif';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.6)';
    ctx.fillText('BRANCH', cx, cy + 12);
  }

  /**
   * Draws the currently playing Gemini section label directly underneath the
   * center jump countdown ring inside a translucent dark pill for crisp
   * legibility over jump arcs.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   */
  drawActiveSectionLabel_(ctx) {
    if (this.activeSegmentIndex_ < 0 ||
        this.activeSegmentIndex_ >= this.segments_.length) {
      return;
    }
    const seg = this.segments_[this.activeSegmentIndex_];
    const rawLabel = (seg && seg.displayLabel ? seg.displayLabel : '').trim();
    if (!rawLabel) {
      return;
    }

    // Place pill right beneath the 40 px countdown ring while ensuring enough
    // clearance inside the inner waveform ring on smaller screens.
    const cx = this.centerX_;
    const labelY = this.centerY_ + 62;
    const maxTextWidth = Math.max(96, this.radius_ * 1.15);

    ctx.save();
    ctx.font = '600 13px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    // Truncate overly long labels with an ellipsis so text stays cleanly
    // inside the ring interior.
    let display = rawLabel;
    if (ctx.measureText(display).width > maxTextWidth) {
      while (display.length > 3 &&
             ctx.measureText(`${display}...`).width > maxTextWidth) {
        display = display.slice(0, -1).trimEnd();
      }
      display = `${display}...`;
    }

    const textWidth = ctx.measureText(display).width;
    const padX = 12;
    const pillH = 24;
    const pillW = textWidth + padX * 2;
    const pillX = cx - pillW / 2;
    const pillY = labelY - pillH / 2;
    const pillR = pillH / 2;
    const accent = SEGMENT_COLORS[seg.label % SEGMENT_COLORS.length];

    // Translucent dark backdrop keeps the label crisp even when bright jump
    // arcs cross the ring center.
    ctx.beginPath();
    ctx.moveTo(pillX + pillR, pillY);
    ctx.lineTo(pillX + pillW - pillR, pillY);
    ctx.arcTo(pillX + pillW, pillY, pillX + pillW, pillY + pillR, pillR);
    ctx.arcTo(
        pillX + pillW, pillY + pillH,
        pillX + pillW - pillR, pillY + pillH, pillR);
    ctx.lineTo(pillX + pillR, pillY + pillH);
    ctx.arcTo(pillX, pillY + pillH, pillX, pillY + pillR, pillR);
    ctx.arcTo(pillX, pillY, pillX + pillR, pillY, pillR);
    ctx.closePath();

    ctx.fillStyle = 'rgba(8, 10, 14, 0.72)';
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.55;
    ctx.strokeStyle = accent;
    ctx.stroke();

    ctx.globalAlpha = 1.0;
    ctx.fillStyle = '#F2F4F8';
    ctx.fillText(display, cx, labelY + 0.5);
    ctx.restore();
  }

  /**
   * Wires hover cursor and click-to-jump handling onto `#sync-overlay`.
   *
   * @private
   */
  bindInteraction_() {
    if (!this.syncOverlay_) {
      return;
    }
    const resolveHit = (event) => {
      if (!this.canInteract_() || this.beats_.length === 0) {
        return -1;
      }
      const rect = this.syncOverlay_.getBoundingClientRect();
      const dx = (event.clientX - rect.left) - this.centerX_;
      const dy = (event.clientY - rect.top) - this.centerY_;
      return computeRingHitBeat(
          dx, dy, this.radius_, this.duration_, this.beats_);
    };

    this.syncOverlay_.addEventListener('pointermove', (event) => {
      const hit = resolveHit(event);
      this.syncOverlay_.style.cursor = hit >= 0 ? 'pointer' : 'default';
    });

    this.syncOverlay_.addEventListener('click', (event) => {
      const hit = resolveHit(event);
      if (hit >= 0) {
        this.onBeatClick_(hit);
      }
    });
  }

  /**
   * Spawns a new rising Lava Lamp blob scaled by beat energy.
   *
   * @private
   * @param {number} energy Normalized beat energy in [0, 1].
   * @param {!Array<number>} color RGB float triple `[r, g, b]`.
   */
  spawnBlob_(energy, color) {
    if (this.blobs_.length >= MAX_BLOBS) {
      this.blobs_.shift();
    }
    const x = 0.2 + Math.random() * 0.6;
    const radius = 50 + Math.max(0, Math.min(1, energy)) * 100;
    this.blobs_.push({
      x,
      startX: x,
      y: 1.1,
      radius,
      color,
      phase: Math.random() * Math.PI * 2,
      breathPhase: Math.random() * Math.PI * 2,
      speed: 0.000075 + Math.random() * 0.00005,
    });
  }

  /**
   * Advances and renders active background effects (`Fog`, `Mist`, `Lava`),
   * automatically pausing whenever `document.hidden` or mode is `'none'`.
   *
   * @private
   */
  startBackgroundLoop_() {
    const tick = (now) => {
      if (!document.hidden && this.vizMode_ !== 'none') {
        if (this.vizMode_ === 'fog' && this.moodShader_) {
          if (now - this.lastFogFrameMs_ >= 33) {
            this.lastFogFrameMs_ = now;
            this.renderFogFrame_(now);
          }
        } else if (this.vizMode_ === 'mist' && this.mist_) {
          this.mist_.render(now);
        } else if (this.vizMode_ === 'lava' && this.lavaCtx_) {
          const dt = this.lastBgFrameMs_ > 0 ?
              Math.min(100, now - this.lastBgFrameMs_) :
              16;
          this.renderLavaFrame_(now, dt);
        }
      }
      this.lastBgFrameMs_ = now;
      this.bgRafId_ = requestAnimationFrame(tick);
    };
    this.bgRafId_ = requestAnimationFrame(tick);
  }

  /**
   * Interpolates per-beat mood features and renders one WebGL2 Fog frame.
   *
   * @private
   * @param {number} now Current `performance.now()` timestamp.
   */
  renderFogFrame_(now) {
    const smoothing = 0.85;
    const elapsedSec = Math.max(0, (now - this.lastBeatAtMs_) / 1000);
    const progress = Math.min(1, elapsedSec / this.currentBeatDuration_);

    let curEnergy = 0.5;
    let nextEnergy = 0.5;
    let curCentroid = 0.5;
    let nextCentroid = 0.5;
    let novelty = 0.0;
    let curColor = [0.0, 0.72, 1.0];
    let nextColor = [0.0, 0.72, 1.0];

    if (this.activeBeatIndex_ >= 0 &&
        this.activeBeatIndex_ < this.beats_.length) {
      const beat = this.beats_[this.activeBeatIndex_];
      curEnergy = beat.energy ?? 0.5;
      curCentroid = beat.centroid ?? 0.5;
      novelty = beat.novelty ?? 0.0;
      curColor = MOOD_PALETTE[(beat.cluster ?? 0) % MOOD_PALETTE.length];

      const nextBeat = this.beats_[this.activeBeatIndex_ + 1];
      if (nextBeat) {
        nextEnergy = nextBeat.energy ?? curEnergy;
        nextCentroid = nextBeat.centroid ?? curCentroid;
        nextColor = MOOD_PALETTE[(nextBeat.cluster ?? 0) % MOOD_PALETTE.length];
      } else {
        nextEnergy = curEnergy;
        nextCentroid = curCentroid;
        nextColor = curColor;
      }
    }

    const lerp = (a, b, t) => a + (b - a) * t;
    const targetE = lerp(curEnergy, nextEnergy, progress);
    const targetC = lerp(curCentroid, nextCentroid, progress);
    this.smoothedEnergy_ =
        this.smoothedEnergy_ * smoothing + targetE * (1 - smoothing);
    this.smoothedCentroid_ =
        this.smoothedCentroid_ * smoothing + targetC * (1 - smoothing);

    for (let i = 0; i < 3; i++) {
      const tc = lerp(curColor[i], nextColor[i], progress);
      this.currentMoodColor_[i] =
          this.currentMoodColor_[i] * smoothing + tc * (1 - smoothing);
    }

    // Smoothly decay the section-transition novelty pulse (~0.8s tail) so
    // section switches produce a visible atmospheric swell rather than a single
    // 33 ms blink.
    this.fogNovelty_ = Math.max(novelty, this.fogNovelty_ * 0.90);

    this.moodShader_.render(
        now / 1000,
        this.smoothedEnergy_,
        this.smoothedCentroid_,
        this.currentMoodColor_,
        this.fogNovelty_);
  }

  /**
   * Steps blob buoyancy/wobble physics and draws glowing Lava Lamp blobs.
   *
   * @private
   * @param {number} now Current `performance.now()` timestamp.
   * @param {number} dt Elapsed milliseconds since prior frame.
   */
  renderLavaFrame_(now, dt) {
    const ctx = this.lavaCtx_;
    const w = this.width_;
    const h = this.height_;
    ctx.clearRect(0, 0, w, h);

    let writeIdx = 0;
    for (let i = 0; i < this.blobs_.length; i++) {
      const blob = this.blobs_[i];
      blob.y -= blob.speed * dt;
      if (blob.y <= -0.2) {
        continue;
      }
      this.blobs_[writeIdx++] = blob;
      blob.x = blob.startX + Math.sin(blob.y * 8 + blob.phase) * 0.05;

      const px = blob.x * w;
      const py = blob.y * h;
      const breath = 1.0 + 0.1 * Math.sin(now * 0.003 + blob.breathPhase);
      const r = blob.radius * breath;
      if (py < -r || py > h + r) {
        continue;
      }

      const [cr, cg, cb] = blob.color;
      const grad = ctx.createRadialGradient(px, py, 0, px, py, r);
      grad.addColorStop(
          0, `rgba(${Math.floor(cr * 255)}, ${Math.floor(cg * 255)}, ` +
             `${Math.floor(cb * 255)}, 1)`);
      grad.addColorStop(
          0.5, `rgba(${Math.floor(cr * 230)}, ${Math.floor(cg * 230)}, ` +
               `${Math.floor(cb * 230)}, 0.8)`);
      grad.addColorStop(
          1, `rgba(${Math.floor(cr * 200)}, ${Math.floor(cg * 200)}, ` +
             `${Math.floor(cb * 200)}, 0)`);

      ctx.save();
      ctx.shadowBlur = 20;
      ctx.shadowColor =
          `rgba(${Math.floor(cr * 255)}, ${Math.floor(cg * 255)}, ` +
          `${Math.floor(cb * 255)}, 0.5)`;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.restore();
    }
    this.blobs_.length = writeIdx;
  }
}
