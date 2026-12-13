/**
 * @fileoverview Layered additive Mist particle background for Remixatron.
 *
 * Spawns soft radial-gradient color clouds on each beat that retain their
 * section color over a 12-second fade, building a luminous color history across
 * musical transitions.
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

/**
 * Manages Mist particle spawning and additive 2D canvas rendering.
 */
export class MistEffect {
  /**
   * @param {!CanvasRenderingContext2D} ctx 2D context for background canvas.
   * @param {number} width Logical canvas width in CSS pixels.
   * @param {number} height Logical canvas height in CSS pixels.
   */
  constructor(ctx, width, height) {
    /** @private @const {!CanvasRenderingContext2D} */
    this.ctx_ = ctx;

    /** @private {number} */
    this.width_ = width;

    /** @private {number} */
    this.height_ = height;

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
    this.ctx_.clearRect(0, 0, this.width_, this.height_);
  }

  /**
   * Renders all live mist clouds using additive `'lighter'` blending and
   * prunes expired particles.
   *
   * @param {number=} nowMs Current timestamp in milliseconds.
   */
  render(nowMs = performance.now()) {
    const ctx = this.ctx_;
    ctx.clearRect(0, 0, this.width_, this.height_);
    if (this.clouds_.length === 0) {
      return;
    }

    ctx.globalCompositeOperation = 'lighter';
    let writeIdx = 0;

    for (let i = 0; i < this.clouds_.length; i++) {
      const cloud = this.clouds_[i];
      const age = nowMs - cloud.birthTime;
      if (age >= CLOUD_LIFESPAN_MS) {
        continue;
      }
      this.clouds_[writeIdx++] = cloud;
      const fade = Math.max(0, 1.0 - age / CLOUD_LIFESPAN_MS);
      this.drawCloud_(ctx, cloud, fade * fade);
    }

    this.clouds_.length = writeIdx;
    ctx.globalCompositeOperation = 'source-over';
  }

  /**
   * Draws a single soft radial-gradient mist cloud.
   *
   * @private
   * @param {!CanvasRenderingContext2D} ctx Canvas 2D context.
   * @param {{
   *   x: number,
   *   y: number,
   *   radius: number,
   *   color: !Array<number>
   * }} cloud Cloud geometry and RGB color.
   * @param {number} easedFade Quadratic age attenuation in [0, 1].
   */
  drawCloud_(ctx, cloud, easedFade) {
    const {x, y, radius, color} = cloud;
    const r = Math.round(color[0] * 255);
    const g = Math.round(color[1] * 255);
    const b = Math.round(color[2] * 255);

    const centerAlpha = CLOUD_CENTER_ALPHA * easedFade;
    const midAlpha = centerAlpha * 0.6;
    const outerAlpha = centerAlpha * 0.2;

    const grad = ctx.createRadialGradient(x, y, 0, x, y, radius);
    grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${centerAlpha.toFixed(3)})`);
    grad.addColorStop(0.3, `rgba(${r}, ${g}, ${b}, ${midAlpha.toFixed(3)})`);
    grad.addColorStop(0.7, `rgba(${r}, ${g}, ${b}, ${outerAlpha.toFixed(3)})`);
    grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);

    ctx.fillStyle = grad;
    ctx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
  }
}
