/**
 * @fileoverview Atmospheric Fog background renderer for Remixatron V4.
 *
 * Uses a WebGL2 multi-octave Simplex-noise (fBM) fragment shader to render
 * slow-drifting, audio-reactive neon clouds behind the circular jukebox ring.
 * If WebGL2 context creation or shader compilation fails (for example on
 * software-rendered Linux browsers or restricted GPU blocklists), the class
 * transparently falls back to an animated Canvas 2D multi-layer fog renderer
 * so the Fog background mode always works reliably.
 */

/**
 * Vertex shader: passthrough for a clip-space fullscreen quad.
 * @const {string}
 */
const VERTEX_SHADER_SRC = `#version 300 es
layout(location = 0) in vec2 a_position;

void main() {
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;

/**
 * Fragment shader: multi-octave domain-warped Simplex-noise fog reactive to
 * musical energy, spectral brightness, section color, and transition novelty.
 * @const {string}
 */
const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;

uniform float u_time;
uniform vec2 u_resolution;
uniform float u_energy;
uniform float u_centroid;
uniform vec3 u_color;
uniform float u_novelty;

out vec4 fragColor;

vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 1.0) * x); }
vec4 taylorInvSqrt(vec4 r) {
  return 1.79284291400159 - 0.85373472095314 * r;
}

float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

  vec3 i = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);

  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);

  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;

  i = mod289(i);
  vec4 p = permute(permute(permute(
      i.z + vec4(0.0, i1.z, i2.z, 1.0))
      + i.y + vec4(0.0, i1.y, i2.y, 1.0))
      + i.x + vec4(0.0, i1.x, i2.x, 1.0));

  float n_ = 0.142857142857;
  vec3 ns = n_ * D.wyz - D.xzx;

  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);

  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);

  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);

  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);

  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));

  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);

  vec4 norm = taylorInvSqrt(vec4(
      dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x;
  p1 *= norm.y;
  p2 *= norm.z;
  p3 *= norm.w;

  vec4 m = max(
      0.6 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 42.0 * dot(
      m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

/** Three-octave fractal Brownian motion mapped into [0, 1]. */
float fbm(vec2 p, float t) {
  float value = 0.0;
  float amp = 0.55;
  value += amp * snoise(vec3(p, t));
  p = p * 2.03 + vec2(1.7, -1.2);
  amp *= 0.5;
  value += amp * snoise(vec3(p, t * 1.35 + 4.1));
  p = p * 2.01 + vec2(-2.3, 1.9);
  amp *= 0.5;
  value += amp * snoise(vec3(p, t * 1.75 + 9.2));
  return clamp(value * 0.5 + 0.5, 0.0, 1.0);
}

void main() {
  vec2 uv = gl_FragCoord.xy / max(u_resolution.xy, vec2(1.0));
  float aspect = u_resolution.x / max(u_resolution.y, 1.0);
  vec2 centered = (uv - 0.5) * vec2(aspect, 1.0);

  // Domain-warped drifting coordinates create rolling fog plumes rather than
  // static noise, with drift scale modulated gently by spectral centroid.
  float scale = 1.65 + u_centroid * 1.35;
  float t = u_time * 0.14;
  vec2 driftA = centered * scale + vec2(t * 0.45, -t * 0.25);
  float warpX = snoise(vec3(driftA * 0.75, t * 0.7));
  float warpY = snoise(vec3(driftA * 0.75 + vec2(5.2, 1.3), t * 0.7));

  float clouds = fbm(driftA + vec2(warpX, warpY) * 0.42, t);
  float wisps = fbm(
      centered * (scale * 1.6) + vec2(-t * 0.35, t * 0.3), t * 1.2);

  // Shape cloud density with smooth contrast so dark troughs and luminous
  // ridges stay clearly distinguishable across the whole viewport.
  float density = smoothstep(0.18, 0.88, clouds * 0.72 + wisps * 0.35);

  // Mix primary section color with a subtle rotated complementary tint so
  // overlapping fog banks have rich atmospheric depth.
  vec3 secondaryTint = mix(u_color, u_color.brg, 0.45);
  vec3 fogColor = mix(secondaryTint * 0.28, u_color, wisps);
  vec3 highlight = mix(u_color, vec3(1.0), 0.35) * pow(density, 2.2) * 0.45;

  // Keep fog visibly luminous even during calm passages, swelling brightly
  // with musical RMS energy and section-change novelty pulses.
  float energyGain = 0.42 + clamp(u_energy, 0.0, 1.0) * 0.46;
  float noveltyGlow = clamp(u_novelty, 0.0, 1.0) * 0.32;
  vec3 finalColor =
      (fogColor * (0.22 + density * 0.95) + highlight) * energyGain;
  finalColor += mix(u_color, vec3(1.0), 0.5) * noveltyGlow *
      (0.35 + density * 0.65);

  // Subtle center breathing room so the ring and jump web remain crisp while
  // edges and corners stay richly illuminated.
  float distFromCenter = length(uv - 0.5);
  float centerMask = 0.48 + 0.52 * smoothstep(0.05, 0.58, distFromCenter);
  finalColor *= centerMask;

  fragColor = vec4(clamp(finalColor, 0.0, 1.0), 1.0);
}
`;

/**
 * Drifting fog bank descriptors used by the Canvas 2D fallback renderer when
 * WebGL2 is unavailable.
 * @const {!Array<{
 *   bx: number,
 *   by: number,
 *   rx: number,
 *   ry: number,
 *   sx: number,
 *   sy: number,
 *   radius: number,
 *   phase: number
 * }>}
 */
const FALLBACK_FOG_BANKS = [
  {bx: 0.22, by: 0.28, rx: 0.16, ry: 0.12, sx: 0.21, sy: 0.17, radius: 0.52,
    phase: 0.0},
  {bx: 0.78, by: 0.30, rx: 0.14, ry: 0.15, sx: 0.18, sy: 0.23, radius: 0.56,
    phase: 1.4},
  {bx: 0.26, by: 0.74, rx: 0.15, ry: 0.13, sx: 0.16, sy: 0.19, radius: 0.54,
    phase: 2.8},
  {bx: 0.76, by: 0.72, rx: 0.17, ry: 0.14, sx: 0.22, sy: 0.15, radius: 0.50,
    phase: 4.1},
  {bx: 0.50, by: 0.50, rx: 0.20, ry: 0.16, sx: 0.13, sy: 0.21, radius: 0.46,
    phase: 5.3},
];

/**
 * Host GLSL ES 3.00 prefix prepended to every Gemini-generated `renderScene`
 * shader body. Declares all 7 audio-reactive uniforms and 5 shared helpers so
 * custom shaders focus strictly on artistic scene math.
 * @const {string}
 */
export const CUSTOM_HOST_PREFIX = `#version 300 es
precision highp float;

uniform vec2 u_resolution;
uniform float u_time;
uniform float u_beatPulse;
uniform float u_energy;
uniform float u_brightness;
uniform vec3 u_sectionColor;
uniform float u_jumpPulse;

out vec4 fragColor;

mat2 rot2d(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat2(c, -s, s, c);
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise2d(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 m = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * noise2d(p);
    p = m * p * 2.02;
    a *= 0.5;
  }
  return v;
}

vec3 hsv2rgb(vec3 c) {
  vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
  vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
  return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}
`;

/** Exact newline count of `CUSTOM_HOST_PREFIX` for WebGL line adjustment. */
export const CUSTOM_HOST_PREFIX_LINES =
    CUSTOM_HOST_PREFIX.split('\n').length - 1;

/**
 * Host GLSL ES 3.00 suffix appended after `renderScene(vec2 uv)`.
 *
 * Computes centered aspect-preserving `uv` (ring sits near `length(uv)=0.45`),
 * sanitizes NaN/Inf outputs before tone-mapping, and applies a dark center
 * vignette so the ring, cursor, countdown, and jump arcs stay crisp.
 * @const {string}
 */
export const CUSTOM_HOST_SUFFIX = `
void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) /
      max(min(u_resolution.x, u_resolution.y), 1.0);
  vec3 col = renderScene(uv);
  if (any(isnan(col)) || any(isinf(col))) {
    col = vec3(0.0);
  }
  col = max(col, vec3(0.0));
  float r = length(uv);
  float centerDip = mix(0.20, 1.0, smoothstep(0.30, 0.54, r));
  col *= centerDip;
  col = col / (1.0 + col * 0.65);
  fragColor = vec4(clamp(col, 0.0, 0.90), 1.0);
}
`;

/**
 * Wraps a Gemini-generated `renderScene(vec2 uv)` body in the complete GLSL
 * ES 3.00 host template.
 *
 * @param {string} glslBody Validated shader body string.
 * @return {string} Complete fragment shader source ready for WebGL2.
 */
export function assembleCustomFragmentShader(glslBody) {
  return `${CUSTOM_HOST_PREFIX}\n${String(glslBody || '')}\n` +
      `${CUSTOM_HOST_SUFFIX}`;
}

/**
 * Shifts WebGL2 compiler line numbers (`ERROR: 0:<line>:`) down by
 * `prefixLines` so compiler diagnostics reference exact lines in `glsl_body`.
 *
 * @param {?string|undefined} log Raw WebGL info log.
 * @param {number=} prefixLines Number of leading host lines (defaults to
 *     `CUSTOM_HOST_PREFIX_LINES + 1`).
 * @return {string} Line-adjusted diagnostic string.
 */
export function adjustShaderErrorLines(
    log, prefixLines = CUSTOM_HOST_PREFIX_LINES + 1) {
  const raw = String(log || '').trim();
  if (!raw) {
    return 'Shader compilation failed.';
  }
  return raw.replace(
      /(\bERROR:\s*\d+:|\bline\s+)(\d+)/gi,
      (_match, prefix, lineStr) => {
        const lineNum = Number(lineStr);
        if (!Number.isFinite(lineNum)) {
          return `${prefix}${lineStr}`;
        }
        const adjusted = Math.max(1, lineNum - prefixLines);
        return `${prefix}${adjusted}`;
      });
}

/**
 * Manages the Fog and Custom AI Visual background renderer (WebGL2 primary,
 * Canvas 2D Fog fallback).
 */
export class MoodShader {
  /**
   * @param {!HTMLCanvasElement} canvas Canvas element to render into.
   * @param {{
   *   onCustomContextLoss: ((function(): void)|undefined)
   * }=} optOptions Optional lifecycle callbacks.
   */
  constructor(canvas, optOptions = {}) {
    /** @private @const {!HTMLCanvasElement} */
    this.canvas_ = canvas;

    /** @private @const {function(): void} */
    this.onCustomContextLoss_ = optOptions.onCustomContextLoss || (() => {});

    /** @private {?WebGL2RenderingContext} */
    this.gl_ = null;

    /** @private {?CanvasRenderingContext2D} */
    this.ctx2d_ = null;

    /** @private {?WebGLProgram} Built-in Fog shader program. */
    this.program_ = null;

    /** @private {?WebGLProgram} Optional compiled per-song custom program. */
    this.customProgram_ = null;

    /** @private {!Object<string, ?WebGLUniformLocation>} */
    this.customUniforms_ = {};

    /** @private {'fog'|'custom'} Active WebGL2 rendering program mode. */
    this.activeMode_ = 'fog';

    /** @private {?number} Track-relative clock origin for custom shaders. */
    this.customTimeOriginSec_ = null;

    /** @private {?WebGLVertexArrayObject} */
    this.vao_ = null;

    /** @private {?WebGLBuffer} */
    this.vbo_ = null;

    /** @private {!Object<string, ?WebGLUniformLocation>} */
    this.uniforms_ = {};

    /** @private {number} Logical CSS width in pixels. */
    this.width_ = 1;

    /** @private {number} Logical CSS height in pixels. */
    this.height_ = 1;

    /** @private {number} Last backing-buffer scale ratio passed to resize(). */
    this.dpr_ = 1;

    /** @private {boolean} True while GPU WebGL2 context is temporarily lost. */
    this.contextLost_ = false;

    // Attach WebGL2 context lifecycle listeners once in the constructor so
    // restoring a lost GPU context never accumulates duplicate listeners.
    if (typeof this.canvas_.addEventListener === 'function') {
      this.canvas_.addEventListener('webglcontextlost', (event) => {
        if (event && typeof event.preventDefault === 'function') {
          event.preventDefault();
        }
        const hadCustom = Boolean(this.customProgram_);
        const wasCustomMode = this.activeMode_ === 'custom';
        this.contextLost_ = true;
        this.program_ = null;
        this.customProgram_ = null;
        this.customUniforms_ = {};
        this.customTimeOriginSec_ = null;
        this.vao_ = null;
        this.vbo_ = null;
        this.uniforms_ = {};
        // Circuit breaker: if GPU context loss occurred while a custom shader
        // was active, switch back to Fog so webglcontextrestored never
        // crash-loops a TDR-triggering shader.
        if (wasCustomMode && hadCustom) {
          this.activeMode_ = 'fog';
          this.onCustomContextLoss_();
        }
      });
      this.canvas_.addEventListener('webglcontextrestored', () => {
        this.contextLost_ = false;
        if (this.tryInitWebGL2_()) {
          this.resize(this.width_, this.height_, this.dpr_);
        }
      });
    }
  }

  /**
   * Switches between built-in `'fog'` and compiled `'custom'` shader programs.
   *
   * @param {'fog'|'custom'} mode Desired shader program mode.
   */
  setMode(mode) {
    this.activeMode_ = mode === 'custom' ? 'custom' : 'fog';
  }

  /**
   * Returns true when a live, non-lost WebGL2 context is ready for shaders.
   *
   * @return {boolean} Whether WebGL2 custom shaders can compile and draw.
   */
  hasWebGL2() {
    return Boolean(
        this.gl_ && !this.contextLost_ &&
        !(typeof this.gl_.isContextLost === 'function' &&
          this.gl_.isContextLost()));
  }

  /**
   * Returns true when a compiled custom per-song WebGL2 program is resident.
   *
   * @return {boolean} Whether a custom program is ready to render.
   */
  hasCustomShader() {
    return Boolean(this.hasWebGL2() && this.customProgram_);
  }

  /**
   * Compiles and links a Gemini-generated `renderScene(vec2 uv)` body inside
   * the shared WebGL2 context, preserving any previously compiled custom
   * program on compilation failure.
   *
   * @param {string} glslBody Validated GLSL body string.
   * @return {{ok: boolean, reason: ?string, error: ?string}} Compile outcome.
   */
  setCustomShader(glslBody) {
    if (!this.gl_) {
      return {ok: false, reason: 'webgl_unavailable', error: null};
    }
    const gl = this.gl_;
    const isLost = () => this.contextLost_ ||
        (typeof gl.isContextLost === 'function' && gl.isContextLost());
    if (isLost()) {
      return {ok: false, reason: 'context_lost', error: null};
    }

    const vert = this.compileShaderQuiet_(gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
    if (!vert.shader) {
      if (isLost()) {
        return {ok: false, reason: 'context_lost', error: null};
      }
      return {
        ok: false,
        reason: 'compile_error',
        error: adjustShaderErrorLines(vert.log, 0),
      };
    }

    const fragSrc = assembleCustomFragmentShader(glslBody);
    const frag = this.compileShaderQuiet_(gl.FRAGMENT_SHADER, fragSrc);
    if (!frag.shader) {
      gl.deleteShader(vert.shader);
      if (isLost()) {
        return {ok: false, reason: 'context_lost', error: null};
      }
      return {
        ok: false,
        reason: 'compile_error',
        error: adjustShaderErrorLines(frag.log),
      };
    }

    const program = gl.createProgram();
    if (!program) {
      gl.deleteShader(vert.shader);
      gl.deleteShader(frag.shader);
      return {
        ok: false,
        reason: isLost() ? 'context_lost' : 'compile_error',
        error: isLost() ? null : 'Could not allocate WebGL2 shader program.',
      };
    }

    gl.attachShader(program, vert.shader);
    gl.attachShader(program, frag.shader);
    gl.linkProgram(program);
    gl.deleteShader(vert.shader);
    gl.deleteShader(frag.shader);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const linkLog = gl.getProgramInfoLog(program);
      gl.deleteProgram(program);
      if (isLost()) {
        return {ok: false, reason: 'context_lost', error: null};
      }
      return {
        ok: false,
        reason: 'compile_error',
        error: adjustShaderErrorLines(linkLog || 'Shader link failed.', 0),
      };
    }

    if (this.customProgram_) {
      gl.deleteProgram(this.customProgram_);
    }
    this.customProgram_ = program;
    this.customUniforms_ = {
      u_resolution: gl.getUniformLocation(program, 'u_resolution'),
      u_time: gl.getUniformLocation(program, 'u_time'),
      u_beatPulse: gl.getUniformLocation(program, 'u_beatPulse'),
      u_energy: gl.getUniformLocation(program, 'u_energy'),
      u_brightness: gl.getUniformLocation(program, 'u_brightness'),
      u_sectionColor: gl.getUniformLocation(program, 'u_sectionColor'),
      u_jumpPulse: gl.getUniformLocation(program, 'u_jumpPulse'),
    };
    this.customTimeOriginSec_ = null;
    return {ok: true, reason: null, error: null};
  }

  /**
   * Releases any compiled per-song custom WebGL2 program cleanly.
   */
  clearCustomShader() {
    if (this.gl_ && this.customProgram_ && !this.contextLost_) {
      this.gl_.deleteProgram(this.customProgram_);
    }
    this.customProgram_ = null;
    this.customUniforms_ = {};
    this.customTimeOriginSec_ = null;
  }

  /**
   * Initializes WebGL2 shaders, falling back seamlessly to Canvas 2D if WebGL2
   * is unavailable or shader compilation fails.
   *
   * @return {boolean} True if either WebGL2 or Canvas 2D rendering is ready.
   */
  initWebGL() {
    if (this.tryInitWebGL2_()) {
      return true;
    }
    // Canvas 2D fallback guarantees Fog still renders on software/headless
    // browsers where WebGL2 is disabled or blocklisted.
    const ctx2d = this.canvas_.getContext('2d');
    if (ctx2d) {
      this.ctx2d_ = ctx2d;
      return true;
    }
    return false;
  }

  /**
   * Attempts WebGL2 context creation, shader compilation, and VAO setup.
   *
   * @private
   * @return {boolean} True if WebGL2 pipeline initialized cleanly.
   */
  tryInitWebGL2_() {
    // Request an opaque WebGL2 context with depth/stencil disabled because the
    // fog shader only draws a single fullscreen 2D quad.
    let gl = null;
    try {
      gl = this.canvas_.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
      });
    } catch {
      return false;
    }
    if (!gl) {
      return false;
    }

    // Compile both shader stages and bail cleanly into Canvas 2D fallback on
    // any driver or GLSL compilation error.
    this.gl_ = gl;
    const vert = this.compileShader_(gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
    const frag = this.compileShader_(gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
    if (!vert || !frag) {
      if (vert) {
        gl.deleteShader(vert);
      }
      if (frag) {
        gl.deleteShader(frag);
      }
      this.gl_ = null;
      return false;
    }

    // Link the shader program and immediately release intermediate shader objs.
    const program = gl.createProgram();
    gl.attachShader(program, vert);
    gl.attachShader(program, frag);
    gl.linkProgram(program);
    gl.deleteShader(vert);
    gl.deleteShader(frag);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.error(
          '[MoodShader] Link failed:', gl.getProgramInfoLog(program));
      gl.deleteProgram(program);
      this.gl_ = null;
      return false;
    }

    // Cache uniform locations once so render frames avoid string lookups.
    this.program_ = program;
    this.uniforms_ = {
      u_time: gl.getUniformLocation(program, 'u_time'),
      u_resolution: gl.getUniformLocation(program, 'u_resolution'),
      u_energy: gl.getUniformLocation(program, 'u_energy'),
      u_centroid: gl.getUniformLocation(program, 'u_centroid'),
      u_color: gl.getUniformLocation(program, 'u_color'),
      u_novelty: gl.getUniformLocation(program, 'u_novelty'),
    };
    this.createFullscreenQuad_();
    return true;
  }

  /**
   * Resizes the WebGL2 or Canvas 2D backing buffer and viewport.
   *
   * @param {number} width Logical CSS width in pixels.
   * @param {number} height Logical CSS height in pixels.
   * @param {number} dpr Device pixel ratio (clamped by caller).
   */
  resize(width, height, dpr) {
    this.width_ = Math.max(1, width);
    this.height_ = Math.max(1, height);
    this.dpr_ = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    const w = Math.max(1, Math.floor(this.width_ * this.dpr_));
    const h = Math.max(1, Math.floor(this.height_ * this.dpr_));
    this.canvas_.width = w;
    this.canvas_.height = h;
    if (this.gl_ && !this.contextLost_) {
      this.gl_.viewport(0, 0, w, h);
    } else if (this.ctx2d_) {
      this.ctx2d_.setTransform(this.dpr_, 0, 0, this.dpr_, 0, 0);
    }
  }

  /**
   * Renders one frame of either the active custom AI shader (when compiled and
   * selected) or the built-in atmospheric Fog renderer.
   *
   * @param {number} time Elapsed monotonic seconds.
   * @param {number} energy Normalized musical energy in [0, 1].
   * @param {number} centroid Normalized spectral centroid in [0, 1].
   * @param {!Array<number>} color Base RGB floats `[r, g, b]` in [0, 1].
   * @param {number} novelty Section-transition or jump pulse in [0, 1].
   * @param {number=} optBeatPulse Beat-synced decay pulse in [0, 1].
   */
  render(time, energy, centroid, color, novelty, optBeatPulse = 0) {
    if (this.contextLost_) {
      return;
    }
    if (this.activeMode_ === 'custom' && this.gl_ && this.customProgram_) {
      const gl = this.gl_;
      const u = this.customUniforms_;
      if (this.customTimeOriginSec_ === null) {
        this.customTimeOriginSec_ = time;
      }
      const relTime = Math.max(0, time - this.customTimeOriginSec_) % 86400;
      gl.useProgram(this.customProgram_);
      if (u.u_resolution !== null) {
        gl.uniform2f(u.u_resolution, this.canvas_.width, this.canvas_.height);
      }
      if (u.u_time !== null) {
        gl.uniform1f(u.u_time, relTime);
      }
      if (u.u_beatPulse !== null) {
        gl.uniform1f(u.u_beatPulse, optBeatPulse);
      }
      if (u.u_energy !== null) {
        gl.uniform1f(u.u_energy, energy);
      }
      if (u.u_brightness !== null) {
        gl.uniform1f(u.u_brightness, centroid);
      }
      if (u.u_sectionColor !== null) {
        gl.uniform3fv(u.u_sectionColor, color);
      }
      if (u.u_jumpPulse !== null) {
        gl.uniform1f(u.u_jumpPulse, novelty);
      }
      gl.bindVertexArray(this.vao_);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.bindVertexArray(null);
      return;
    }
    if (this.gl_ && this.program_) {
      const gl = this.gl_;
      gl.useProgram(this.program_);
      gl.uniform1f(this.uniforms_.u_time, time);
      gl.uniform2f(
          this.uniforms_.u_resolution,
          this.canvas_.width,
          this.canvas_.height);
      gl.uniform1f(this.uniforms_.u_energy, energy);
      gl.uniform1f(this.uniforms_.u_centroid, centroid);
      gl.uniform3fv(this.uniforms_.u_color, color);
      gl.uniform1f(this.uniforms_.u_novelty, novelty);

      gl.bindVertexArray(this.vao_);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.bindVertexArray(null);
      return;
    }

    if (this.ctx2d_) {
      this.renderFallback2d_(time, energy, centroid, color, novelty);
    }
  }

  /**
   * Renders drifting multi-layered radial fog clouds using Canvas 2D when
   * WebGL2 is unavailable.
   *
   * @private
   * @param {number} time Elapsed seconds.
   * @param {number} energy Normalized musical energy in [0, 1].
   * @param {number} centroid Normalized spectral centroid in [0, 1].
   * @param {!Array<number>} color Base RGB floats `[r, g, b]` in [0, 1].
   * @param {number} novelty Section-transition novelty flash in [0, 1].
   */
  renderFallback2d_(time, energy, centroid, color, novelty) {
    const ctx = this.ctx2d_;
    const w = this.width_;
    const h = this.height_;
    const minDim = Math.min(w, h);

    // Paint deep atmospheric dark base before layering additive fog clouds.
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = '#040508';
    ctx.fillRect(0, 0, w, h);

    const r = Math.round(Math.max(0, Math.min(1, color[0])) * 255);
    const g = Math.round(Math.max(0, Math.min(1, color[1])) * 255);
    const b = Math.round(Math.max(0, Math.min(1, color[2])) * 255);
    const baseAlpha = Math.min(
        0.55, 0.20 + energy * 0.22 + novelty * 0.16);
    const speedScale = 0.8 + centroid * 0.5;

    ctx.globalCompositeOperation = 'screen';
    for (let i = 0; i < FALLBACK_FOG_BANKS.length; i++) {
      const bank = FALLBACK_FOG_BANKS[i];
      const cx = (bank.bx +
          Math.sin(time * bank.sx * speedScale + bank.phase) * bank.rx) * w;
      const cy = (bank.by +
          Math.cos(time * bank.sy * speedScale + bank.phase) * bank.ry) * h;
      const rad = minDim * bank.radius * (0.92 + 0.14 * Math.sin(
          time * 0.4 + bank.phase));
      const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, rad);
      grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${baseAlpha.toFixed(3)})`);
      grad.addColorStop(
          0.5, `rgba(${r}, ${g}, ${b}, ${(baseAlpha * 0.45).toFixed(3)})`);
      grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`);

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  /**
   * Compiles a single GLSL shader stage without logging recoverable errors to
   * the browser console (used by `setCustomShader` for 1-shot AI repair).
   *
   * @private
   * @param {number} type `gl.VERTEX_SHADER` or `gl.FRAGMENT_SHADER`.
   * @param {string} source GLSL source code.
   * @return {{shader: ?WebGLShader, log: ?string}} Compiled shader or log.
   */
  compileShaderQuiet_(type, source) {
    const gl = this.gl_;
    const shader = gl.createShader(type);
    if (!shader) {
      return {shader: null, log: 'Could not allocate WebGL2 shader object.'};
    }
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      return {shader: null, log};
    }
    return {shader, log: null};
  }

  /**
   * Compiles a single GLSL shader stage.
   *
   * @private
   * @param {number} type `gl.VERTEX_SHADER` or `gl.FRAGMENT_SHADER`.
   * @param {string} source GLSL source code.
   * @return {?WebGLShader} Compiled shader or null on error.
   */
  compileShader_(type, source) {
    const res = this.compileShaderQuiet_(type, source);
    if (!res.shader) {
      console.error('[MoodShader] Compile failed:', res.log);
      return null;
    }
    return res.shader;
  }

  /**
   * Creates the two-triangle clip-space fullscreen quad VAO.
   *
   * @private
   */
  createFullscreenQuad_() {
    const gl = this.gl_;
    const vertices = new Float32Array([
      -1, -1,
      1, -1,
      1, 1,
      -1, -1,
      1, 1,
      -1, 1,
    ]);
    this.vao_ = gl.createVertexArray();
    gl.bindVertexArray(this.vao_);

    this.vbo_ = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo_);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }
}
