/**
 * @fileoverview Layered additive Mist particle background for Remixatron.
 *
 * Spawns soft radial-gradient color clouds on each beat that retain their
 * section color over a 12-second fade, building a luminous color history across
 * musical transitions. Pre-renders one 128x128 full-alpha sprite per palette
 * color so each frame stamps bitmaps with zero per-frame gradient or string
 * allocations.
 */

/** Maximum simultaneous mist clouds retained on screen. */
const MAX_MIST_CLOUDS = 80;

/** Lifespan of each mist cloud in milliseconds. */
const CLOUD_LIFESPAN_MS = 12000;

/** Peak center alpha for a freshly spawned cloud. */
const CLOUD_CENTER_ALPHA = 0.25;

/** Cloud radius bounds expressed as fractions of `min(width, height)`. */
const MIN_CLOUD_SIZE = 0.15;
const MAX_CLOUD_SIZE = 0.35;

/** Physical pixel size of each cached full-alpha radial cloud sprite. */
const MIST_SPRITE_SIZE = 128;

/**
 * Manages Mist particle spawning and additive 2D canvas rendering.
 */
export class MistEffect {
  /**
   * @param {!CanvasRenderingContext2D} ctx 2D context for background canvas.
   * @param {number} width Logical canvas width in CSS pixels.
   * @param {number} height Logical canvas height in CSS pixels.
   * @param {{createCanvas: (function(): !HTMLCanvasElement)=}=} optConfig
   *     Optional canvas factory for offscreen sprite creation and Node tests.
   */
  constructor(ctx, width, height, optConfig = {}) {
    /** @private @const {!CanvasRenderingContext2D} */
    this.ctx_ = ctx;

    /** @private {number} */
    this.width_ = width;

    /** @private {number} */
    this.height_ = height;

    /** @private @const {function(): !HTMLCanvasElement} */
    this.createCanvas_ = optConfig.createCanvas ||
        (() => document.createElement('canvas'));

    /**
     * Active mist clouds ordered oldest-first.
     * @private {!Array<{
     *   x: number,
     *   y: number,
     *   radius: number,
     *   color: !Array<number>,
     *   birthTime: number
     * }>}
     */
    this.clouds_ = [];

    /**
     * Cached full-alpha radial cloud sprites keyed by `"r,g,b"`. Retained
     * across `clear()` so switching tracks never rebuilds palette sprites.
     * @private @const {!Map<string, !HTMLCanvasElement>}
     */
    this.spriteCache_ = new Map();

    /**
     * True when `#lava-lamp` currently contains painted Mist pixels so empty
     * idle frames skip redundant `clearRect()` calls.
     * @private {boolean}
     */
    this.hasDrawn_ = false;
  }

  /**
   * Updates logical canvas dimensions after a viewport resize.
   *
   * @param {number} width New logical width in CSS pixels.
   * @param {number} height New logical height in CSS pixels.
   */
  resize(width, height) {
    this.width_ = width;
    this.height_ = height;
  }

  /**
   * Spawns a new mist cloud tinted with the current musical section color.
   *
   * @param {!Array<number>} color Normalized RGB array `[r, g, b]` in [0, 1].
   * @param {number=} nowMs Optional monotonic timestamp in milliseconds.
   */
  spawn(color, nowMs = performance.now()) {
    if (this.clouds_.length >= MAX_MIST_CLOUDS) {
      this.clouds_.shift();
    }
    const baseSize = Math.min(this.width_, this.height_);
    const radius = baseSize *
        (MIN_CLOUD_SIZE + Math.random() * (MAX_CLOUD_SIZE - MIN_CLOUD_SIZE));
    this.clouds_.push({
      x: Math.random() * this.width_,
      y: Math.random() * this.height_,
      radius: Math.max(24, radius),
      color,
      birthTime: nowMs,
    });
  }

  /**
   * Clears all active mist clouds and wipes the background canvas.
   */
  clear() {
    this.clouds_ = [];
    this.hasDrawn_ = false;
    this.ctx_.clearRect(0, 0, this.width_, this.height_);
  }

  /**
   * Renders all live mist clouds using additive `'lighter'` blending and
   * prunes expired particles, skipping idle clears when already empty.
   *
   * @param {number=} nowMs Current timestamp in milliseconds.
   */
  render(nowMs = performance.now()) {
    const ctx = this.ctx_;
    if (this.clouds_.length === 0) {
      if (this.hasDrawn_) {
        ctx.clearRect(0, 0, this.width_, this.height_);
        this.hasDrawn_ = false;
      }
      return;
    }

    ctx.clearRect(0, 0, this.width_, this.height_);
    ctx.globalCompositeOperation = 'lighter';
    let writeIdx = 0;

    for (let i = 0; i < this.clouds_.length; i++) {
      const cloud = this.clouds_[i];
      const age = nowMs - cloud.birthTime;
      if (age >= CLOUD_LIFESPAN_MS) {
        continue;
      }
      this.clouds_[writeIdx++] = cloud;
      // Clamp fade to [0, 1] so a slightly earlier rAF timestamp than
      // `birthTime` never produces `globalAlpha > 1` (which Canvas 2D ignores).
      const fade = Math.max(0, Math.min(1, 1.0 - age / CLOUD_LIFESPAN_MS));
      const sprite = this.getSprite_(cloud.color);
      ctx.globalAlpha = CLOUD_CENTER_ALPHA * fade * fade;
      const r = cloud.radius;
      ctx.drawImage(sprite, cloud.x - r, cloud.y - r, r * 2, r * 2);
    }

    this.clouds_.length = writeIdx;
    this.hasDrawn_ = writeIdx > 0;
    ctx.globalAlpha = 1.0;
    ctx.globalCompositeOperation = 'source-over';
  }

  /**
   * Lazily builds and caches a 128x128 full-alpha radial cloud sprite for a
   * palette color so low-alpha blending never suffers 8-bit banding.
   *
   * @private
   * @param {!Array<number>} color Normalized RGB triple `[r, g, b]`.
   * @return {!HTMLCanvasElement} Cached offscreen sprite canvas.
   */
  getSprite_(color) {
    const r = Math.round(Math.max(0, Math.min(1, color[0])) * 255);
    const g = Math.round(Math.max(0, Math.min(1, color[1])) * 255);
    const b = Math.round(Math.max(0, Math.min(1, color[2])) * 255);
    const key = `${r},${g},${b}`;
    const existing = this.spriteCache_.get(key);
    if (existing) {
      return existing;
    }

    const canvas = this.createCanvas_();
    canvas.width = MIST_SPRITE_SIZE;
    canvas.height = MIST_SPRITE_SIZE;
    const sctx = canvas.getContext('2d');
    if (sctx) {
      const half = MIST_SPRITE_SIZE / 2;
      const grad = sctx.createRadialGradient(half, half, 0, half, half, half);
      grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, 1)`);
      grad.addColorStop(0.3, `rgba(${r}, ${g}, ${b}, 0.6)`);
      grad.addColorStop(0.7, `rgba(${r}, ${g}, ${b}, 0.2)`);
      grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);
      sctx.fillStyle = grad;
      sctx.fillRect(0, 0, MIST_SPRITE_SIZE, MIST_SPRITE_SIZE);
    }
    this.spriteCache_.set(key, canvas);
    return canvas;
  }
}
