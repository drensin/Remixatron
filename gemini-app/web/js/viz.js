/**
 * @fileoverview Main-thread ambient visualizer coordinator for Remixatron V4.
 *
 * Renders the circular Infinite Jukebox ring across four stacked canvases with
 * zero per-frame `ctx.shadowBlur` calls and zero `#jukebox-canvas` redraws on
 * jump or section transitions:
 *  - `#jukebox-canvas` is a 100% static dimmed base layer (faint all-jump web,
 *    batched 720-bar dimmed inner waveform, and dimmed outer ring segments),
 *    redrawn ONLY on track load, waveform update, or viewport resize.
 *  - `#sync-overlay` renders the active section's bright waveform and outer
 *    ring arc, pass-batched candidate jump arcs, 900 ms jump flashes, a
 *    pre-rendered glowing cursor sprite, center branch countdown, and cached
 *    section label pill. Skips frames automatically while paused and clean.
 *  - `#bg-shader` (Fog) and `#lava-lamp` (Mist / Lava) run at 0.5x DPR and
 *    30 FPS, pausing automatically when `document.hidden` or mode is `'none'`.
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

/** Background canvas scale ratio (0.5x cuts GPU fragment fill-rate by 4x). */
const BG_DPR = 0.5;

/** Target frame interval in milliseconds for 30 FPS background effects. */
const BG_FRAME_INTERVAL_MS = 33;

/** Inner waveform geometry constants matching V3 `renderer.worker.js`. */
const WAVEFORM_WIDTH_RATIO = 1.5;
const WAVEFORM_GAP = 3;
const WAVEFORM_MIN_AMPLITUDE = 0.1;

/** Cursor sprite logical CSS dimensions and 2x oversampled backing size. */
const CURSOR_SPRITE_CSS_SIZE = 64;
const CURSOR_SPRITE_HALF_CSS = CURSOR_SPRITE_CSS_SIZE / 2;
const CURSOR_SPRITE_PHYS_SIZE = 128;

/** Backing size for pre-rendered Lava Lamp radial orb sprites. */
const LAVA_SPRITE_SIZE = 128;

/** Outer radius multiplier replacing Lava Lamp's removed `shadowBlur = 20`. */
const LAVA_HALO_SCALE = 1.18;

/** Blur-free concentric passes for dimmed base arcs on `#jukebox-canvas`. */
const DIMMED_SEGMENT_PASSES = [
  {lineWidth: 28, alpha: 0.05},
  {lineWidth: 16, alpha: 0.13},
  {lineWidth: 8, alpha: 0.38},
];

/** Blur-free tapered passes for active segment highlight on `#sync-overlay`. */
const ACTIVE_SEGMENT_PASSES = [
  {lineWidth: 36, alpha: 0.08},
  {lineWidth: 24, alpha: 0.18},
  {lineWidth: 15, alpha: 0.42},
  {lineWidth: 8, alpha: 1.0},
];

/** Blur-free layered `'screen'` passes for active candidate jump arcs. */
const CANDIDATE_ARC_PASSES = [
  {lineWidth: 9.0, alpha: 0.16},
  {lineWidth: 4.5, alpha: 0.34},
  {lineWidth: 2.0, alpha: 0.92},
];

/** Font used for the active section pill underneath the center countdown. */
const SECTION_PILL_FONT = '600 13px system-ui, -apple-system, sans-serif';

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
 * Maps radial waveform bar indices to each musical segment using a monotonic
 * time sweep matching the original `drawWaveformRing_` boundary ownership.
 *
 * @param {number} numBars Number of radial waveform bins around the ring.
 * @param {number} duration Total track duration in seconds.
 * @param {!Array<{start_time: number, end_time: number}>} segments Ordered
 *     track segment spans.
 * @return {{
 *   ranges: !Array<{startBar: number, endBar: number}>,
 *   inSegMask: !Uint8Array
 * }} Per-segment `[startBar, endBar)` index spans and per-bar in-segment mask.
 */
export function computeWaveformBarSegments(numBars, duration, segments) {
  const safeBars = Math.max(0, Math.floor(Number(numBars) || 0));
  const safeSegs = Array.isArray(segments) ? segments : [];
  const inSegMask = new Uint8Array(safeBars);
  const ranges = safeSegs.map(() => ({startBar: 0, endBar: 0}));
  if (safeBars === 0 || safeSegs.length === 0 ||
      !Number.isFinite(duration) || duration <= 0) {
    return {ranges, inSegMask};
  }

  let segCursor = 0;
  for (let i = 0; i < safeBars; i++) {
    const time = (i / safeBars) * duration;
    while (segCursor + 1 < safeSegs.length &&
           time >= safeSegs[segCursor].end_time) {
      segCursor += 1;
    }
    const seg = safeSegs[segCursor];
    if (seg && time >= seg.start_time && time <= seg.end_time) {
      inSegMask[i] = 1;
      const range = ranges[segCursor];
      if (range.endBar === 0) {
        range.startBar = i;
      }
      range.endBar = i + 1;
    }
  }
  return {ranges, inSegMask};
}

/**
 * Coordinates the ambient canvas layers and click-to-jump interaction.
 */
export class InfiniteJukeboxViz {
  /**
   * @param {!HTMLCanvasElement} jukeboxCanvas Static dimmed ring canvas.
   * @param {{
   *   syncOverlay: (?HTMLCanvasElement|undefined),
   *   lavaCanvas: (?HTMLCanvasElement|undefined),
   *   bgShaderCanvas: (?HTMLCanvasElement|undefined),
   *   createCanvas: ((function(): !HTMLCanvasElement)|undefined),
   *   onBeatClick: ((function(number): void)|undefined),
   *   canInteract: ((function(): boolean)|undefined),
   *   onCustomContextLoss: ((function(): void)|undefined)
   * }=} optConfig Optional DOM canvas references and interaction callbacks.
   */
  constructor(jukeboxCanvas, optConfig = {}) {
    const hasDoc = typeof document !== 'undefined';

    /** @private @const {!HTMLCanvasElement} */
    this.jukeboxCanvas_ = jukeboxCanvas;

    /** @private @const {?CanvasRenderingContext2D} */
    this.jukeboxCtx_ = jukeboxCanvas.getContext('2d');

    /** @private @const {?HTMLCanvasElement} */
    this.syncOverlay_ = 'syncOverlay' in optConfig ?
        (optConfig.syncOverlay || null) :
        (hasDoc ? document.getElementById('sync-overlay') : null);

    /** @private @const {?CanvasRenderingContext2D} */
    this.syncCtx_ = this.syncOverlay_ ?
        this.syncOverlay_.getContext('2d') :
        null;

    /** @private @const {?HTMLCanvasElement} */
    this.lavaCanvas_ = 'lavaCanvas' in optConfig ?
        (optConfig.lavaCanvas || null) :
        (hasDoc ? document.getElementById('lava-lamp') : null);

    /** @private @const {?CanvasRenderingContext2D} */
    this.lavaCtx_ = this.lavaCanvas_ ?
        this.lavaCanvas_.getContext('2d') :
        null;

    /** @private @const {?HTMLCanvasElement} */
    this.bgShaderCanvas_ = 'bgShaderCanvas' in optConfig ?
        (optConfig.bgShaderCanvas || null) :
        (hasDoc ? document.getElementById('bg-shader') : null);

    /** @private @const {function(): !HTMLCanvasElement} */
    this.createCanvas_ = optConfig.createCanvas ||
        (() => document.createElement('canvas'));

    /** @private @const {function(number): void} */
    this.onBeatClick_ = optConfig.onBeatClick || (() => {});

    /** @private @const {function(): boolean} */
    this.canInteract_ = optConfig.canInteract || (() => true);

    /** @private @const {function(): void} */
    this.onCustomContextLoss_ = optConfig.onCustomContextLoss || (() => {});

    /** @private {!Array<!Object>} */
    this.beats_ = [];

    /** @private {!Array<!Object>} */
    this.segments_ = [];

    /** @private {!Float32Array} */
    this.waveformEnvelope_ = new Float32Array(0);

    /** @private {!Float32Array} Precomputed `(x1, y1, x2, y2)` bar coords. */
    this.waveformBars_ = new Float32Array(0);

    /** @private {!Array<{startBar: number, endBar: number}>} */
    this.segmentBarRanges_ = [];

    /** @private {!Uint8Array} */
    this.waveformInSegMask_ = new Uint8Array(0);

    /** @private {number} */
    this.duration_ = 0;

    /** @private {number} */
    this.width_ = 0;

    /** @private {number} */
    this.height_ = 0;

    /** @private {number} */
    this.fgDpr_ = 1;

    /** @private {number} */
    this.centerX_ = 0;

    /** @private {number} */
    this.centerY_ = 0;

    /** @private {number} */
    this.radius_ = 0;

    /** @private {number} Cached `#sync-overlay` viewport left offset. */
    this.overlayLeft_ = 0;

    /** @private {number} Cached `#sync-overlay` viewport top offset. */
    this.overlayTop_ = 0;

    /** @private {string} Last cursor style written to `#sync-overlay`. */
    this.lastCursor_ = 'default';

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

    /** @private {number} Timestamp of most recent bar downbeat (Beat 1). */
    this.lastDownbeatAtMs_ = 0;

    /** @private {number} Active bar length in seconds for smooth breathing. */
    this.currentBarDuration_ = 2.0;

    /** @private {number} Smoothed bar-downbeat breath in [0.0, 0.42]. */
    this.smoothedBeatPulse_ = 0.0;

    /** @private {boolean} Whether loaded beats include explicit downbeats. */
    this.hasAnyDownbeats_ = false;

    /** @private {number} */
    this.currentBeatStart_ = 0;

    /** @private {number} */
    this.currentBeatDuration_ = 0.5;

    /** @private {boolean} */
    this.isPlaying_ = false;

    /** @private {boolean} Static `#jukebox-canvas` rebuild flag. */
    this.jukeboxDirty_ = false;

    /** @private {boolean} Paused `#sync-overlay` on-demand redraw flag. */
    this.overlayDirty_ = false;

    /**
     * Cached truncated active section pill layout rebuilt on section/size
     * change so `renderSyncOverlay()` never runs `measureText()` at 60 FPS.
     * @private {?{
     *   display: string,
     *   cx: number,
     *   labelY: number,
     *   pillX: number,
     *   pillY: number,
     *   pillW: number,
     *   pillH: number,
     *   pillR: number,
     *   accent: string
     * }}
     */
    this.cachedSectionPill_ = null;

    /** @private {'none'|'fog'|'mist'|'lava'|'custom'} */
    this.vizMode_ = 'none';

    /** @private {number} */
    this.lavaBeatCounter_ = 0;

    /** @private {!Array<!Object>} */
    this.blobs_ = [];

    /** @private {boolean} True while `#lava-lamp` holds drawn Lava pixels. */
    this.lavaHasDrawn_ = false;

    /** @private @const {!Map<string, !HTMLCanvasElement>} */
    this.lavaSprites_ = new Map();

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
    this.mist_ = this.lavaCtx_ ?
        new MistEffect(
            this.lavaCtx_, 1, 1, {createCanvas: this.createCanvas_}) :
        null;

    /** @private {?MoodShader} Lazily initialized on first `'fog'` enable. */
    this.moodShader_ = null;

    /** @private {boolean} True after a lazy `MoodShader` init was attempted. */
    this.moodShaderInitTried_ = false;

    /** @private {number} */
    this.lastFogFrameMs_ = 0;

    /** @private {number} */
    this.lastMistFrameMs_ = 0;

    /** @private {number} */
    this.lastLavaFrameMs_ = 0;

    /** @private @const {!HTMLCanvasElement} Pre-rendered 2x cursor glow. */
    this.cursorSprite_ = this.buildCursorSprite_();

    this.resize();
    this.setVizMode('none');
    this.bindInteraction_();

    if (typeof window !== 'undefined' &&
        typeof window.addEventListener === 'function') {
      const onViewportResize = () => this.resize();
      window.addEventListener('resize', onViewportResize);
      window.addEventListener('orientationchange', onViewportResize);
      if (window.visualViewport &&
          typeof window.visualViewport.addEventListener === 'function') {
        window.visualViewport.addEventListener('resize', onViewportResize);
      }
    }
  }

  /**
   * Switches the active background effect (`'none'`, `'fog'`, `'mist'`,
   * `'lava'`, `'custom'`).
   *
   * @param {'none'|'fog'|'mist'|'lava'|'custom'} mode Selected background mode.
   */
  setVizMode(mode) {
    const valid = ['none', 'fog', 'mist', 'lava', 'custom'];
    this.vizMode_ = valid.includes(mode) ? mode : 'none';
    this.lastMistFrameMs_ = 0;
    this.lastLavaFrameMs_ = 0;

    if (this.vizMode_ !== 'mist' && this.mist_) {
      this.mist_.clear();
    }
    if (this.vizMode_ !== 'lava') {
      this.blobs_ = [];
      if (this.lavaHasDrawn_ && this.lavaCtx_) {
        this.lavaCtx_.clearRect(0, 0, this.width_, this.height_);
      }
      this.lavaHasDrawn_ = false;
    }

    if (this.lavaCanvas_) {
      const showLava = this.vizMode_ === 'lava' || this.vizMode_ === 'mist';
      this.lavaCanvas_.style.display = showLava ? 'block' : 'none';
      if (!showLava && this.lavaCtx_) {
        this.lavaCtx_.clearRect(0, 0, this.width_, this.height_);
      }
    }

    if (this.bgShaderCanvas_) {
      const showShader = this.vizMode_ === 'fog' || this.vizMode_ === 'custom';
      this.bgShaderCanvas_.style.display = showShader ? 'block' : 'none';
      if (showShader) {
        const shader = this.ensureMoodShader_();
        if (shader) {
          shader.setMode(this.vizMode_ === 'custom' ? 'custom' : 'fog');
          shader.resize(this.width_, this.height_, BG_DPR);
          this.lastFogFrameMs_ = performance.now();
          this.renderFogFrame_(this.lastFogFrameMs_);
        }
      } else {
        this.lastFogFrameMs_ = 0;
      }
    }
  }

  /**
   * Returns true when WebGL2 is available and not currently lost (initializing
   * `MoodShader` lazily if needed so callers can pre-flight before AI calls).
   *
   * @return {boolean} Whether WebGL2 custom shaders can compile and draw.
   */
  hasWebGL2() {
    const shader = this.ensureMoodShader_();
    return Boolean(shader && shader.hasWebGL2());
  }

  /**
   * Returns true if `MoodShader` was already initialized earlier in this
   * session and WebGL2 was unavailable or lost (never allocates a context).
   *
   * @return {boolean} True when WebGL2 is already known unavailable.
   */
  isWebGL2KnownUnavailable() {
    return Boolean(
        this.moodShaderInitTried_ &&
        (!this.moodShader_ || !this.moodShader_.hasWebGL2()));
  }

  /**
   * Compiles and activates a custom per-song GLSL shader body on `#bg-shader`.
   *
   * @param {string} glslBody Validated `renderScene(vec2 uv)` body.
   * @return {{ok: boolean, reason: ?string, error: ?string}} Compile outcome.
   */
  setCustomShader(glslBody) {
    const shader = this.ensureMoodShader_();
    if (!shader) {
      return {ok: false, reason: 'webgl_unavailable', error: null};
    }
    const res = shader.setCustomShader(glslBody);
    if (res.ok && this.vizMode_ === 'custom') {
      shader.setMode('custom');
      this.lastFogFrameMs_ = performance.now();
      this.renderFogFrame_(this.lastFogFrameMs_);
    }
    return res;
  }

  /**
   * Clears any compiled custom per-song WebGL2 shader without allocating a
   * WebGL2 context if `MoodShader` has not been initialized yet.
   */
  clearCustomShader() {
    if (this.moodShader_) {
      this.moodShader_.clearCustomShader();
    }
  }

  /**
   * Returns true if a compiled custom WebGL2 shader is currently loaded
   * (never allocates a WebGL2 context lazily).
   *
   * @return {boolean} Whether a custom shader program is resident.
   */
  hasCustomShader() {
    return Boolean(this.moodShader_ && this.moodShader_.hasCustomShader());
  }

  /**
   * Updates playing state so cursor interpolation pauses cleanly and schedules
   * one paused overlay refresh when transitioning between play and pause.
   *
   * @param {boolean} isPlaying True while audio playback is active.
   */
  setPlaying(isPlaying) {
    const next = Boolean(isPlaying);
    if (next !== this.isPlaying_) {
      this.isPlaying_ = next;
      this.overlayDirty_ = true;
      if (next && this.lastDownbeatAtMs_ === 0 &&
          this.activeBeatIndex_ >= 0 &&
          this.activeBeatIndex_ < this.beats_.length) {
        const beat = this.beats_[this.activeBeatIndex_];
        const isDownbeat = Boolean(beat.isDownbeat) ||
            (!this.hasAnyDownbeats_ && this.activeBeatIndex_ % 4 === 0);
        if (isDownbeat) {
          this.lastDownbeatAtMs_ = performance.now();
        }
      }
    }
  }

  /**
   * Returns true when `#sync-overlay` needs a paint even while paused (for
   * example right after a resize, seek, style toggle, pause, or active flash).
   *
   * @return {boolean} Whether `renderSyncOverlay()` should run this frame.
   */
  needsOverlayRender() {
    return this.overlayDirty_ || this.jumpFlashes_.length > 0;
  }

  /**
   * Loads adapted beat/segment geometry (and optional waveform envelope) and
   * rebuilds the static `#jukebox-canvas` base layer once.
   *
   * Preserves the existing `waveformEnvelope_` when `optWaveform` is omitted so
   * live `Loose <-> Strict` toggles never wipe the inner waveform ring.
   *
   * @param {{
   *   duration: number,
   *   beats: !Array<!Object>,
   *   segments: !Array<!Object>
   * }} payload Output from `buildVizPayload`.
   * @param {!ArrayLike<number>=} optWaveform Optional 720-bin RMS envelope.
   */
  setData(payload, optWaveform = undefined) {
    this.beats_ = Array.isArray(payload.beats) ? payload.beats : [];
    this.segments_ = Array.isArray(payload.segments) ? payload.segments : [];
    this.hasAnyDownbeats_ = this.beats_.some((b) => Boolean(b.isDownbeat));
    this.duration_ = Number(payload.duration) || 0;
    if (this.duration_ <= 0 && this.beats_.length > 0) {
      const last = this.beats_[this.beats_.length - 1];
      this.duration_ = last.start + last.duration;
    }
    if (optWaveform !== undefined) {
      this.waveformEnvelope_ = new Float32Array(optWaveform || []);
    }
    if (this.activeSegmentIndex_ >= this.segments_.length) {
      this.activeSegmentIndex_ = -1;
    }
    if (this.activeBeatIndex_ >= this.beats_.length) {
      this.activeBeatIndex_ = -1;
    }

    this.rebuildWaveformCache_();
    this.rebuildSectionPillCache_();
    this.jukeboxDirty_ = true;
    this.overlayDirty_ = true;
    this.redrawJukeboxIfDirty_();
  }

  /**
   * Loads the 720-bin inner waveform envelope and rebuilds the static base.
   *
   * @param {!ArrayLike<number>} envelope Normalized RMS values in [0, 1].
   */
  setWaveformEnvelope(envelope) {
    this.waveformEnvelope_ = new Float32Array(envelope || []);
    this.rebuildWaveformCache_();
    this.jukeboxDirty_ = true;
    this.overlayDirty_ = true;
    this.redrawJukeboxIfDirty_();
  }

  /**
   * Clears all track geometry, caches, particles, and canvases.
   */
  clear() {
    this.beats_ = [];
    this.segments_ = [];
    this.waveformEnvelope_ = new Float32Array(0);
    this.waveformBars_ = new Float32Array(0);
    this.segmentBarRanges_ = [];
    this.waveformInSegMask_ = new Uint8Array(0);
    this.cachedSectionPill_ = null;
    this.duration_ = 0;
    this.activeBeatIndex_ = -1;
    this.activeSegmentIndex_ = -1;
    this.currentSeqPos_ = 0;
    this.currentSeqLen_ = 0;
    this.lastBeatAtMs_ = 0;
    this.lastDownbeatAtMs_ = 0;
    this.currentBarDuration_ = 2.0;
    this.smoothedBeatPulse_ = 0.0;
    this.hasAnyDownbeats_ = false;
    this.fogNovelty_ = 0.0;
    this.blobs_ = [];
    this.jumpFlashes_ = [];
    this.jukeboxDirty_ = false;
    this.overlayDirty_ = false;
    this.lavaHasDrawn_ = false;
    this.isPlaying_ = false;
    this.clearCustomShader();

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
   * Resizes all canvases with capped DPR (`<= 2` foreground, `0.5` background),
   * skipping redundant rebuilds when viewport geometry has not changed.
   */
  resize() {
    const parent = this.jukeboxCanvas_.parentElement;
    const fallbackW = typeof window !== 'undefined' ? window.innerWidth : 800;
    const fallbackH = typeof window !== 'undefined' ? window.innerHeight : 600;
    const rect = parent && typeof parent.getBoundingClientRect === 'function' ?
        parent.getBoundingClientRect() :
        {width: fallbackW, height: fallbackH};
    const w = Math.max(1, rect.width || fallbackW);
    const h = Math.max(1, rect.height || fallbackH);
    const rawDpr = (typeof window !== 'undefined' && window.devicePixelRatio) ||
        1;
    const fgDpr = Math.min(rawDpr, 2);

    // Refresh cached overlay offsets even if size matched (e.g. layout shift).
    if (this.syncOverlay_ &&
        typeof this.syncOverlay_.getBoundingClientRect === 'function') {
      const oRect = this.syncOverlay_.getBoundingClientRect();
      this.overlayLeft_ = oRect.left;
      this.overlayTop_ = oRect.top;
    }

    if (w === this.width_ && h === this.height_ && fgDpr === this.fgDpr_) {
      return;
    }

    this.width_ = w;
    this.height_ = h;
    this.fgDpr_ = fgDpr;
    this.centerX_ = w / 2;
    this.centerY_ = h / 2;
    this.radius_ = Math.min(w, h) / 2.2;

    const fgW = Math.max(1, Math.floor(w * fgDpr));
    const fgH = Math.max(1, Math.floor(h * fgDpr));
    const bgW = Math.max(1, Math.floor(w * BG_DPR));
    const bgH = Math.max(1, Math.floor(h * BG_DPR));

    // Static dimmed base jukebox ring canvas.
    this.jukeboxCanvas_.width = fgW;
    this.jukeboxCanvas_.height = fgH;
    if (this.jukeboxCtx_) {
      this.jukeboxCtx_.setTransform(fgDpr, 0, 0, fgDpr, 0, 0);
    }

    // 60 FPS sync overlay canvas.
    if (this.syncOverlay_ && this.syncCtx_) {
      this.syncOverlay_.width = fgW;
      this.syncOverlay_.height = fgH;
      this.syncCtx_.setTransform(fgDpr, 0, 0, fgDpr, 0, 0);
    }

    // Lava / Mist background canvas at 0.5x DPR (4x less GPU fill-rate).
    if (this.lavaCanvas_ && this.lavaCtx_) {
      this.lavaCanvas_.width = bgW;
      this.lavaCanvas_.height = bgH;
      this.lavaCtx_.setTransform(BG_DPR, 0, 0, BG_DPR, 0, 0);
    }
    if (this.mist_) {
      this.mist_.resize(w, h);
    }

    if (this.moodShader_) {
      this.moodShader_.resize(w, h, BG_DPR);
    }

    this.rebuildWaveformCache_();
    this.rebuildSectionPillCache_();
    this.jukeboxDirty_ = true;
    this.overlayDirty_ = true;
    this.redrawJukeboxIfDirty_();
  }

  /**
   * Fires strictly once per audible beat change to update countdown/section
   * state and spawn ambient particles without redrawing `#jukebox-canvas`.
   *
   * @param {number} beatIndex Newly active beat index.
   * @param {number} segmentIndex Newly active section index.
   * @param {number} seqPos Audible beat offset within current remix phrase.
   * @param {number} seqLen Audible target phrase length in beats.
   * @param {number=} optNowMs Optional timestamp override for deterministic
   *     tests (defaults to `performance.now()`).
   */
  onBeat(
      beatIndex, segmentIndex, seqPos, seqLen, optNowMs = performance.now()) {
    const nowMs = Number.isFinite(optNowMs) ? optNowMs : performance.now();
    this.activeBeatIndex_ = beatIndex;
    this.currentSeqPos_ = Math.max(0, Number(seqPos) || 0);
    this.currentSeqLen_ = Math.max(0, Number(seqLen) || 0);
    this.lastBeatAtMs_ = nowMs;
    this.overlayDirty_ = true;

    if (segmentIndex !== this.activeSegmentIndex_) {
      this.activeSegmentIndex_ = segmentIndex;
      this.fogNovelty_ = 1.0;
      this.rebuildSectionPillCache_();
    }

    if (beatIndex < 0 || beatIndex >= this.beats_.length) {
      return;
    }

    const beat = this.beats_[beatIndex];
    this.currentBeatStart_ = beat.start;
    this.currentBeatDuration_ = Math.max(0.05, beat.duration || 0.5);

    // Trigger gentle bar-level breathing strictly on downbeats (Beat 1) while
    // actively playing so high-BPM tracks never flash on every beat.
    const isDownbeat = Boolean(beat.isDownbeat) ||
        (!this.hasAnyDownbeats_ && beatIndex % 4 === 0);
    if (this.isPlaying_ && isDownbeat) {
      this.lastDownbeatAtMs_ = nowMs;
      let barDur = this.currentBeatDuration_ * 4;
      const scanLimit = Math.min(this.beats_.length, beatIndex + 9);
      for (let j = beatIndex + 1; j < scanLimit; j++) {
        const cand = this.beats_[j];
        const candDown = Boolean(cand.isDownbeat) ||
            (!this.hasAnyDownbeats_ && j % 4 === 0);
        if (candDown) {
          const rawDur = cand.start - beat.start;
          if (Number.isFinite(rawDur) && rawDur > 0) {
            barDur = rawDur;
          }
          break;
        }
      }
      this.currentBarDuration_ = Math.max(0.8, Math.min(4.0, barDur));
    }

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
    this.overlayDirty_ = true;
  }

  /**
   * Renders the 60 FPS sync-critical overlay: active section waveform and ring
   * highlight, pass-batched candidate arcs, jump flashes, cursor sprite, center
   * branch countdown, and cached section label pill.
   *
   * @param {number=} nowMs Current `performance.now()` timestamp.
   * @param {number=} audioCtxTime Current AudioContext time in seconds.
   */
  renderSyncOverlay(nowMs = performance.now(), audioCtxTime = 0) {
    this.overlayDirty_ = false;
    if (!this.syncCtx_) {
      return;
    }
    const ctx = this.syncCtx_;
    ctx.clearRect(0, 0, this.width_, this.height_);

    if (this.beats_.length === 0 || this.duration_ <= 0) {
      return;
    }

    // Paint active waveform before active outer ring segments (preserving exact
    // z-order) AND before the `activeBeatIndex_` guard so pre-play state
    // (`activeSegmentIndex_ === -1`, `activeBeatIndex_ === -1`) illuminates the
    // entire ring brightly.
    this.drawActiveWaveform_(ctx);
    this.drawActiveSegments_(ctx);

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
   * Advances and renders the active 30 FPS background effect (`Fog`, `Mist`, or
   * `Lava`), driven from the unified main-thread `requestAnimationFrame` loop.
   *
   * @param {number=} nowMs Current monotonic timestamp in milliseconds.
   */
  renderBackground(nowMs = performance.now()) {
    const isHidden = typeof document !== 'undefined' && document.hidden;
    if (isHidden || this.vizMode_ === 'none') {
      return;
    }

    if (this.vizMode_ === 'fog' || this.vizMode_ === 'custom') {
      const shader = this.ensureMoodShader_();
      if (shader && nowMs - this.lastFogFrameMs_ >= BG_FRAME_INTERVAL_MS) {
        this.lastFogFrameMs_ = nowMs;
        this.renderFogFrame_(nowMs);
      }
      return;
    }

    if (this.vizMode_ === 'mist' && this.mist_) {
      if (nowMs - this.lastMistFrameMs_ >= BG_FRAME_INTERVAL_MS) {
        this.lastMistFrameMs_ = nowMs;
        this.mist_.render(nowMs);
      }
      return;
    }

    if (this.vizMode_ === 'lava' && this.lavaCtx_) {
      if (nowMs - this.lastLavaFrameMs_ >= BG_FRAME_INTERVAL_MS) {
        const dt = this.lastLavaFrameMs_ > 0 ?
            Math.max(0, Math.min(100, nowMs - this.lastLavaFrameMs_)) :
            BG_FRAME_INTERVAL_MS;
        this.lastLavaFrameMs_ = nowMs;
        this.renderLavaFrame_(nowMs, dt);
      }
    }
  }

  /**
   * Lazily initializes `MoodShader` on first Fog activation so default `'none'`
   * mode never allocates a WebGL2 context or compiles shaders at startup.
   *
   * @private
   * @return {?MoodShader} Ready `MoodShader` instance, or null if unavailable.
   */
  ensureMoodShader_() {
    if (this.moodShader_ || this.moodShaderInitTried_ ||
        !this.bgShaderCanvas_) {
      return this.moodShader_;
    }
    this.moodShaderInitTried_ = true;
    const shader = new MoodShader(this.bgShaderCanvas_, {
      onCustomContextLoss: this.onCustomContextLoss_,
    });
    if (shader.initWebGL()) {
      shader.resize(this.width_, this.height_, BG_DPR);
      this.moodShader_ = shader;
    }
    return this.moodShader_;
  }

  /**
   * Pre-renders the glowing white playback cursor into a 128x128 (2x DPR)
   * offscreen sprite so `drawCursor_()` stamps one bitmap with zero blur cost.
   *
   * @private
   * @return {!HTMLCanvasElement} Cached cursor glow sprite canvas.
   */
  buildCursorSprite_() {
    const canvas = this.createCanvas_();
    canvas.width = CURSOR_SPRITE_PHYS_SIZE;
    canvas.height = CURSOR_SPRITE_PHYS_SIZE;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      const half = CURSOR_SPRITE_PHYS_SIZE / 2;
      const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
      grad.addColorStop(0.0, 'rgba(255, 255, 255, 1.0)');
      grad.addColorStop(0.25, 'rgba(255, 255, 255, 1.0)');
      grad.addColorStop(0.34, 'rgba(255, 255, 255, 0.52)');
      grad.addColorStop(0.56, 'rgba(255, 255, 255, 0.16)');
      grad.addColorStop(0.80, 'rgba(255, 255, 255, 0.04)');
      grad.addColorStop(1.0, 'rgba(255, 255, 255, 0.0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, CURSOR_SPRITE_PHYS_SIZE, CURSOR_SPRITE_PHYS_SIZE);
    }
    return canvas;
  }

  /**
   * Precomputes all 720 radial waveform bar endpoints `(x1, y1, x2, y2)` and
   * per-segment bar index ranges once on data load or resize.
   *
   * @private
   */
  rebuildWaveformCache_() {
    this.waveformBars_ = new Float32Array(0);
    this.segmentBarRanges_ = [];
    this.waveformInSegMask_ = new Uint8Array(0);

    const numBars = this.waveformEnvelope_.length;
    if (numBars === 0 || this.segments_.length === 0 || this.duration_ <= 0) {
      return;
    }

    const segmentRingWidth = 15;
    const waveformRingWidth = segmentRingWidth * WAVEFORM_WIDTH_RATIO;
    const baselineRadius =
        this.radius_ - segmentRingWidth / 2 - WAVEFORM_GAP -
        waveformRingWidth / 2;
    if (baselineRadius <= 12) {
      return;
    }

    const bars = new Float32Array(numBars * 4);
    for (let i = 0; i < numBars; i++) {
      const angle = (i / numBars) * Math.PI * 2 - Math.PI / 2;
      const amp = Math.max(
          this.waveformEnvelope_[i] || 0, WAVEFORM_MIN_AMPLITUDE);
      const halfH = (waveformRingWidth / 2) * amp;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      const base = i * 4;
      bars[base] = this.centerX_ + cosA * (baselineRadius - halfH);
      bars[base + 1] = this.centerY_ + sinA * (baselineRadius - halfH);
      bars[base + 2] = this.centerX_ + cosA * (baselineRadius + halfH);
      bars[base + 3] = this.centerY_ + sinA * (baselineRadius + halfH);
    }

    const {ranges, inSegMask} = computeWaveformBarSegments(
        numBars, this.duration_, this.segments_);
    this.waveformBars_ = bars;
    this.segmentBarRanges_ = ranges;
    this.waveformInSegMask_ = inSegMask;
  }

  /**
   * Precomputes the truncated active section label text and pill geometry once
   * per section change or resize so 60 FPS frames never call `measureText()`.
   *
   * @private
   */
  rebuildSectionPillCache_() {
    this.cachedSectionPill_ = null;
    if (!this.syncCtx_ ||
        this.activeSegmentIndex_ < 0 ||
        this.activeSegmentIndex_ >= this.segments_.length) {
      return;
    }
    const seg = this.segments_[this.activeSegmentIndex_];
    const rawLabel = (seg && seg.displayLabel ? seg.displayLabel : '').trim();
    if (!rawLabel) {
      return;
    }

    const ctx = this.syncCtx_;
    const cx = this.centerX_;
    const labelY = this.centerY_ + 62;
    const maxTextWidth = Math.max(96, this.radius_ * 1.15);

    ctx.font = SECTION_PILL_FONT;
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
    this.cachedSectionPill_ = {
      display,
      cx,
      labelY,
      pillX: cx - pillW / 2,
      pillY: labelY - pillH / 2,
      pillW,
      pillH,
      pillR: pillH / 2,
      accent: SEGMENT_COLORS[seg.label % SEGMENT_COLORS.length],
    };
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
   * Redraws the static dimmed base `#jukebox-canvas` only on track load,
   * waveform change, or viewport resize (never on section transitions).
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
    this.drawDimmedWaveform_(ctx);
    this.drawDimmedSegments_(ctx);
  }

  /**
   * Draws all detected remix jump connections faintly across the ring interior.
   *
   * Rendered once onto `#jukebox-canvas` per track load/resize using per-edge
   * `'screen'` blending so overlapping silk threads retain additive hub glow.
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

    const alpha = Math.max(0.06, Math.min(0.20, 32 / edges.length));

    ctx.save();
    ctx.globalCompositeOperation = 'screen';
    ctx.lineWidth = 1.0;
    ctx.globalAlpha = alpha;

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
   * Draws all 720 inner waveform bars in their dimmed state in one batched
   * path onto `#jukebox-canvas`.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Static jukebox canvas 2D context.
   */
  drawDimmedWaveform_(ctx) {
    const bars = this.waveformBars_;
    if (bars.length === 0) {
      return;
    }

    ctx.lineCap = 'round';
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#AAAAAA';
    ctx.globalAlpha = 0.35;
    ctx.beginPath();
    for (let base = 0; base < bars.length; base += 4) {
      ctx.moveTo(bars[base], bars[base + 1]);
      ctx.lineTo(bars[base + 2], bars[base + 3]);
    }
    ctx.stroke();
    ctx.globalAlpha = 1.0;
    ctx.lineCap = 'butt';
  }

  /**
   * Draws all outer ring segments in their dimmed state onto `#jukebox-canvas`
   * using 3 blur-free concentric neon passes.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Static jukebox canvas 2D context.
   */
  drawDimmedSegments_(ctx) {
    ctx.lineCap = 'butt';
    ctx.globalCompositeOperation = 'source-over';
    for (let i = 0; i < this.segments_.length; i++) {
      this.strokeSegmentArc_(ctx, this.segments_[i], DIMMED_SEGMENT_PASSES);
    }
    ctx.globalAlpha = 1.0;
  }

  /**
   * Draws the bright active section's waveform bars on `#sync-overlay` in two
   * batched blur-free paths (soft halo + crisp white core).
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   */
  drawActiveWaveform_(ctx) {
    const bars = this.waveformBars_;
    const numBars = bars.length >> 2;
    if (numBars === 0) {
      return;
    }

    let startBar = 0;
    let endBar = 0;
    if (this.activeSegmentIndex_ === -1) {
      startBar = 0;
      endBar = numBars;
    } else if (this.activeSegmentIndex_ >= 0 &&
               this.activeSegmentIndex_ < this.segmentBarRanges_.length) {
      const range = this.segmentBarRanges_[this.activeSegmentIndex_];
      startBar = range.startBar;
      endBar = range.endBar;
    } else {
      return;
    }
    if (endBar <= startBar) {
      return;
    }

    ctx.lineCap = 'round';
    ctx.strokeStyle = '#FFFFFF';

    // Build the active bar path once and stroke halo + crisp core without blur.
    ctx.beginPath();
    for (let i = startBar; i < endBar; i++) {
      if (this.waveformInSegMask_[i] !== 1) {
        continue;
      }
      const base = i * 4;
      ctx.moveTo(bars[base], bars[base + 1]);
      ctx.lineTo(bars[base + 2], bars[base + 3]);
    }
    ctx.lineWidth = 4.0;
    ctx.globalAlpha = 0.24;
    ctx.stroke();

    ctx.lineWidth = 1.5;
    ctx.globalAlpha = 1.0;
    ctx.stroke();
    ctx.lineCap = 'butt';
  }

  /**
   * Draws the active outer ring segment (or all segments pre-play when
   * `activeSegmentIndex_ === -1`) brightly on `#sync-overlay` using 4 tapered
   * blur-free passes.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   */
  drawActiveSegments_(ctx) {
    if (this.segments_.length === 0) {
      return;
    }
    ctx.lineCap = 'butt';
    ctx.globalCompositeOperation = 'source-over';
    if (this.activeSegmentIndex_ === -1) {
      for (let i = 0; i < this.segments_.length; i++) {
        this.strokeSegmentArc_(ctx, this.segments_[i], ACTIVE_SEGMENT_PASSES);
      }
    } else if (this.activeSegmentIndex_ >= 0 &&
               this.activeSegmentIndex_ < this.segments_.length) {
      this.strokeSegmentArc_(
          ctx, this.segments_[this.activeSegmentIndex_], ACTIVE_SEGMENT_PASSES);
    }
    ctx.globalAlpha = 1.0;
  }

  /**
   * Strokes a single circular segment arc using layered blur-free passes.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Target 2D canvas context.
   * @param {!Object} seg Segment object with `start_time`, `end_time`, `label`.
   * @param {!Array<{lineWidth: number, alpha: number}>} passes Layer specs.
   */
  strokeSegmentArc_(ctx, seg, passes) {
    const startAngle = this.getAngle_(seg.start_time);
    const endAngle = this.getAngle_(seg.end_time);
    if (endAngle <= startAngle) {
      return;
    }
    const color = SEGMENT_COLORS[seg.label % SEGMENT_COLORS.length];
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.arc(this.centerX_, this.centerY_, this.radius_, startAngle, endAngle);
    for (let p = 0; p < passes.length; p++) {
      ctx.lineWidth = passes[p].lineWidth;
      ctx.globalAlpha = passes[p].alpha;
      ctx.stroke();
    }
  }

  /**
   * Draws the smoothly interpolated white glowing playback cursor using the
   * pre-rendered 128x128 sprite (zero per-frame `shadowBlur`).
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

    ctx.drawImage(
        this.cursorSprite_,
        x - CURSOR_SPRITE_HALF_CSS,
        y - CURSOR_SPRITE_HALF_CSS,
        CURSOR_SPRITE_CSS_SIZE,
        CURSOR_SPRITE_CSS_SIZE);
  }

  /**
   * Draws candidate jump arcs radiating from the active beat using 3 blur-free
   * passes batched by pass so halos never wash out bright cores at `(sx, sy)`.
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

    const arcs = [];
    for (let i = 0; i < candidates.length; i++) {
      const targetIdx = candidates[i];
      if (targetIdx < 0 || targetIdx >= this.beats_.length) {
        continue;
      }
      const targetBeat = this.beats_[targetIdx];
      const targetAngle = this.getAngle_(targetBeat.start);
      const targetSeg = this.segments_[targetBeat.segment];
      arcs.push({
        tx: this.centerX_ + Math.cos(targetAngle) * innerR,
        ty: this.centerY_ + Math.sin(targetAngle) * innerR,
        color: targetSeg ?
            SEGMENT_COLORS[targetSeg.label % SEGMENT_COLORS.length] :
            '#FFFFFF',
      });
    }
    if (arcs.length === 0) {
      return;
    }

    ctx.globalCompositeOperation = 'screen';
    for (let p = 0; p < CANDIDATE_ARC_PASSES.length; p++) {
      ctx.lineWidth = CANDIDATE_ARC_PASSES[p].lineWidth;
      ctx.globalAlpha = CANDIDATE_ARC_PASSES[p].alpha;
      for (let i = 0; i < arcs.length; i++) {
        ctx.strokeStyle = arcs[i].color;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.quadraticCurveTo(this.centerX_, this.centerY_,
            arcs[i].tx, arcs[i].ty);
        ctx.stroke();
      }
    }

    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1.0;
  }

  /**
   * Draws 900 ms fading quadratic flashes for executed remix jumps using 2
   * blur-free `'screen'` white passes synced to each jump's `atCtxTime`.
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
    ctx.strokeStyle = '#FFFFFF';
    let writeIdx = 0;

    for (let i = 0; i < this.jumpFlashes_.length; i++) {
      const flash = this.jumpFlashes_[i];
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
        this.fogNovelty_ = 1.0;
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

      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo(this.centerX_, this.centerY_, tx, ty);

      // Pass 1: wide luminous halo.
      ctx.lineWidth = 8 + 8 * fade;
      ctx.globalAlpha = 0.28 * fade;
      ctx.stroke();

      // Pass 2: crisp white core.
      ctx.lineWidth = 2.5 + 2.5 * fade;
      ctx.globalAlpha = 0.90 * fade;
      ctx.stroke();
    }

    this.jumpFlashes_.length = writeIdx;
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
   * Draws the currently playing Gemini section label using cached pill geometry
   * rebuilt only on section change or resize (zero per-frame `measureText()`).
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Sync overlay 2D context.
   */
  drawActiveSectionLabel_(ctx) {
    const pill = this.cachedSectionPill_;
    if (!pill) {
      return;
    }

    const {
      display, cx, labelY, pillX, pillY, pillW, pillH, pillR, accent,
    } = pill;

    ctx.save();
    ctx.font = SECTION_PILL_FONT;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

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
   * Wires O(1) hover cursor checks (using cached bounds) and click-to-jump
   * handling onto `#sync-overlay`.
   *
   * @private
   */
  bindInteraction_() {
    if (!this.syncOverlay_ ||
        typeof this.syncOverlay_.addEventListener !== 'function') {
      return;
    }

    this.syncOverlay_.addEventListener('pointermove', (event) => {
      if (event.pointerType === 'touch') {
        return;
      }
      let nextCursor = 'default';
      if (this.canInteract_() && this.beats_.length > 0 && this.radius_ > 0) {
        const dx = (event.clientX - this.overlayLeft_) - this.centerX_;
        const dy = (event.clientY - this.overlayTop_) - this.centerY_;
        const dist = Math.hypot(dx, dy);
        const minR = Math.max(8, this.radius_ - 36);
        const maxR = this.radius_ + 24;
        if (dist >= minR && dist <= maxR) {
          nextCursor = 'pointer';
        }
      }
      if (nextCursor !== this.lastCursor_) {
        this.lastCursor_ = nextCursor;
        this.syncOverlay_.style.cursor = nextCursor;
      }
    });

    this.syncOverlay_.addEventListener('click', (event) => {
      if (!this.canInteract_() || this.beats_.length === 0) {
        return;
      }
      const rect = this.syncOverlay_.getBoundingClientRect();
      this.overlayLeft_ = rect.left;
      this.overlayTop_ = rect.top;
      const dx = (event.clientX - rect.left) - this.centerX_;
      const dy = (event.clientY - rect.top) - this.centerY_;
      const hit = computeRingHitBeat(
          dx, dy, this.radius_, this.duration_, this.beats_);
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
   * Lazily builds and caches a 128x128 radial orb sprite for Lava Lamp mode,
   * eliminating per-blob `createRadialGradient`, string allocations, and
   * `shadowBlur = 20`.
   *
   * @private
   * @param {!Array<number>} color Normalized RGB triple `[r, g, b]`.
   * @return {!HTMLCanvasElement} Cached orb sprite canvas.
   */
  getLavaSprite_(color) {
    const r = Math.floor(Math.max(0, Math.min(1, color[0])) * 255);
    const g = Math.floor(Math.max(0, Math.min(1, color[1])) * 255);
    const b = Math.floor(Math.max(0, Math.min(1, color[2])) * 255);
    const key = `${r},${g},${b}`;
    const existing = this.lavaSprites_.get(key);
    if (existing) {
      return existing;
    }

    const canvas = this.createCanvas_();
    canvas.width = LAVA_SPRITE_SIZE;
    canvas.height = LAVA_SPRITE_SIZE;
    const sctx = canvas.getContext('2d');
    if (sctx) {
      const half = LAVA_SPRITE_SIZE / 2;
      const grad = sctx.createRadialGradient(half, half, 0, half, half, half);
      grad.addColorStop(0.0, `rgba(${r}, ${g}, ${b}, 1.0)`);
      grad.addColorStop(0.42, `rgba(${Math.floor(r * 0.9)}, ` +
          `${Math.floor(g * 0.9)}, ${Math.floor(b * 0.9)}, 0.80)`);
      grad.addColorStop(0.74, `rgba(${Math.floor(r * 0.85)}, ` +
          `${Math.floor(g * 0.85)}, ${Math.floor(b * 0.85)}, 0.22)`);
      grad.addColorStop(1.0, `rgba(${Math.floor(r * 0.78)}, ` +
          `${Math.floor(g * 0.78)}, ${Math.floor(b * 0.78)}, 0.0)`);
      sctx.fillStyle = grad;
      sctx.fillRect(0, 0, LAVA_SPRITE_SIZE, LAVA_SPRITE_SIZE);
    }
    this.lavaSprites_.set(key, canvas);
    return canvas;
  }

  /**
   * Interpolates per-beat mood features and renders one WebGL2 Fog frame.
   *
   * @private
   * @param {number} now Current `performance.now()` timestamp.
   */
  renderFogFrame_(now) {
    if (!this.moodShader_) {
      return;
    }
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

    // Smoothly decay the section-transition / jump novelty pulse (~0.8s tail)
    // so section switches and remix jumps produce a visible swell/shockwave.
    this.fogNovelty_ = Math.max(novelty, this.fogNovelty_ * 0.90);

    // Gentle bar-downbeat breathing wave in [0.0, 0.42] smoothed by EMA so
    // custom AI shaders glide calmly with the bar groove and never strobe.
    const barProgress = (this.isPlaying_ && this.lastDownbeatAtMs_ > 0) ?
        Math.min(
            1,
            Math.max(0, (now - this.lastDownbeatAtMs_) / 1000) /
                this.currentBarDuration_) :
        1.0;
    const targetPulse = (this.isPlaying_ && barProgress < 1) ?
        Math.sin(Math.PI * Math.pow(barProgress, 0.7)) * 0.42 :
        0.0;
    this.smoothedBeatPulse_ =
        this.smoothedBeatPulse_ * 0.85 + targetPulse * 0.15;

    this.moodShader_.render(
        now / 1000,
        this.smoothedEnergy_,
        this.smoothedCentroid_,
        this.currentMoodColor_,
        this.fogNovelty_,
        this.smoothedBeatPulse_);
  }

  /**
   * Steps blob buoyancy/wobble physics and stamps pre-rendered Lava Lamp orb
   * sprites at 30 FPS, skipping idle clears when no blobs are alive.
   *
   * @private
   * @param {number} now Current `performance.now()` timestamp.
   * @param {number} dt Elapsed milliseconds since prior frame.
   */
  renderLavaFrame_(now, dt) {
    const ctx = this.lavaCtx_;
    const w = this.width_;
    const h = this.height_;

    if (this.blobs_.length === 0) {
      if (this.lavaHasDrawn_) {
        ctx.clearRect(0, 0, w, h);
        this.lavaHasDrawn_ = false;
      }
      return;
    }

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
      const haloR = blob.radius * breath * LAVA_HALO_SCALE;
      if (py < -haloR || py > h + haloR) {
        continue;
      }

      const sprite = this.getLavaSprite_(blob.color);
      ctx.drawImage(sprite, px - haloR, py - haloR, haloR * 2, haloR * 2);
    }
    this.blobs_.length = writeIdx;
    this.lavaHasDrawn_ = writeIdx > 0;
  }
}
