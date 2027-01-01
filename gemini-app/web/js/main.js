/**
 * @fileoverview Main browser controller for Remixatron V4.
 *
 * Connects the ambient two-state UI (Onboarding Card <-> Floating Stadium
 * Player) to the headless Rust server (`/api/*`), drives 600 ms JSON job
 * polling with cancellation and monotonic session guards, runs client-side
 * jump graph building + Web Audio playback, and synchronizes the 60 FPS
 * visualization loop.
 */

import {RemixAudioPlayer} from './audio-player.js';
import {
  buildJumpGraph,
  buildVizPayload,
  computeWaveformEnvelope,
  detectFadeOutTime,
  REMIX_VARIETY_PRESETS,
  snapSectionsToDownbeats,
} from './remix-engine.js';
import {InfiniteJukeboxViz} from './viz.js';

/** Polling cadence for active server analysis jobs in milliseconds. */
const JOB_POLL_INTERVAL_MS = 600;

/** Browser-local per-song gear settings key (never stored on the server). */
const PREF_TRACK_SETTINGS_MAP = 'remixatron.trackSettings.v1';

/** Legacy global localStorage keys cleared so settings never bleed tracks. */
const LEGACY_GLOBAL_PREF_KEYS = [
  'remixatron.bgMode',
  'remixatron.remixStyle',
  'remixatron.remixVariety',
];

/** Maximum number of per-song setting entries kept in localStorage (LRU). */
const MAX_SAVED_TRACK_SETTINGS = 500;

/** Allowed background mode values. */
const VALID_BG_MODES = new Set(['none', 'fog', 'mist', 'lava', 'custom']);

/** Default gear settings applied to every track until customized locally. */
export const DEFAULT_TRACK_SETTINGS = Object.freeze({
  bgMode: 'none',
  remixStyle: 'loose',
  remixVariety: 'balanced',
  shaderVariant: 0,
});

/** Debounce delay before silently pre-generating AI visuals on track load. */
const SHADER_PREFETCH_DELAY_MS = 3000;

/** Error codes that disable silent background prefetch for this tab session. */
const PREFETCH_DISABLE_CODES = new Set([
  'GEMINI_NOT_CONFIGURED',
  'AGY_AUTH_REQUIRED',
  'QUOTA_EXHAUSTED',
]);

/** Human-readable hints for Remix Style setting. */
const STYLE_HINTS = {
  loose: 'Blends matching parts and smooth transitions.',
  strict: 'Jumps only between identical musical parts.',
};

/**
 * Validates and normalizes a raw per-song settings object against allowed
 * values, falling back to `DEFAULT_TRACK_SETTINGS` for missing/invalid fields.
 *
 * @param {?Object|undefined} raw Unvalidated settings object.
 * @return {{
 *   bgMode: string,
 *   remixStyle: string,
 *   remixVariety: string,
 *   shaderVariant: number
 * }} Normalized settings bundle.
 */
export function sanitizeTrackSettings(raw) {
  const src = raw && typeof raw === 'object' ? raw : {};
  const bgMode = VALID_BG_MODES.has(src.bgMode) ?
      src.bgMode :
      DEFAULT_TRACK_SETTINGS.bgMode;
  const remixStyle = src.remixStyle === 'strict' ?
      'strict' :
      DEFAULT_TRACK_SETTINGS.remixStyle;
  const remixVariety = src.remixVariety in REMIX_VARIETY_PRESETS ?
      src.remixVariety :
      DEFAULT_TRACK_SETTINGS.remixVariety;
  const shaderVariant =
      Number.isInteger(src.shaderVariant) &&
      src.shaderVariant >= 0 &&
      src.shaderVariant <= 2 ?
      src.shaderVariant :
      DEFAULT_TRACK_SETTINGS.shaderVariant;
  return {bgMode, remixStyle, remixVariety, shaderVariant};
}

/**
 * Resolves the browser `localStorage` object when available.
 *
 * @param {?Storage=} optStorage Optional injected Storage for testing.
 * @return {?Storage} Storage instance or null when unavailable.
 */
function resolveStorage(optStorage) {
  if (optStorage) {
    return optStorage;
  }
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

/**
 * Removes legacy global preference keys so older browser sessions do not leave
 * stale global overrides behind.
 *
 * @param {?Storage=} optStorage Optional injected Storage for testing.
 */
function clearLegacyGlobalPrefs(optStorage) {
  const storage = resolveStorage(optStorage);
  if (!storage) {
    return;
  }
  for (const key of LEGACY_GLOBAL_PREF_KEYS) {
    try {
      storage.removeItem(key);
    } catch {
      // Ignore private-browsing or quota storage failures.
    }
  }
}

/**
 * Loads browser-local gear settings saved for `trackId`, returning clean
 * defaults whenever that specific song has not been customized on this device.
 *
 * @param {?string} trackId Canonical 64-hex SHA-256 track ID.
 * @param {?Storage=} optStorage Optional injected Storage for testing.
 * @return {{bgMode: string, remixStyle: string, remixVariety: string}}
 *     Track-scoped settings or defaults.
 */
export function loadTrackSettings(trackId, optStorage) {
  if (!trackId) {
    return {...DEFAULT_TRACK_SETTINGS};
  }
  const storage = resolveStorage(optStorage);
  if (!storage) {
    return {...DEFAULT_TRACK_SETTINGS};
  }
  try {
    const raw = storage.getItem(PREF_TRACK_SETTINGS_MAP);
    if (!raw) {
      return {...DEFAULT_TRACK_SETTINGS};
    }
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || !(trackId in parsed)) {
      return {...DEFAULT_TRACK_SETTINGS};
    }
    return sanitizeTrackSettings(parsed[trackId]);
  } catch {
    return {...DEFAULT_TRACK_SETTINGS};
  }
}

/**
 * Saves browser-local gear settings for a single `trackId`, pruning the entry
 * when all values match defaults and capping total stored entries via LRU.
 *
 * @param {string} trackId Canonical 64-hex SHA-256 track ID.
 * @param {!Object} settings Settings object `{bgMode, remixStyle,
 *     remixVariety}`.
 * @param {?Storage=} optStorage Optional injected Storage for testing.
 */
export function saveTrackSettings(trackId, settings, optStorage) {
  if (!trackId) {
    return;
  }
  const storage = resolveStorage(optStorage);
  if (!storage) {
    return;
  }
  const clean = sanitizeTrackSettings(settings);
  const isDefault =
      clean.bgMode === DEFAULT_TRACK_SETTINGS.bgMode &&
      clean.remixStyle === DEFAULT_TRACK_SETTINGS.remixStyle &&
      clean.remixVariety === DEFAULT_TRACK_SETTINGS.remixVariety &&
      clean.shaderVariant === DEFAULT_TRACK_SETTINGS.shaderVariant;

  try {
    let map = {};
    const existing = storage.getItem(PREF_TRACK_SETTINGS_MAP);
    if (existing) {
      const parsed = JSON.parse(existing);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        map = parsed;
      }
    }

    if (isDefault) {
      delete map[trackId];
    } else {
      map[trackId] = {
        ...clean,
        updatedAt: Date.now(),
      };
      // Evict oldest entries when the map exceeds MAX_SAVED_TRACK_SETTINGS so
      // localStorage remains compact over long-term use.
      const keys = Object.keys(map);
      if (keys.length > MAX_SAVED_TRACK_SETTINGS) {
        keys.sort((a, b) => {
          const ta = Number(map[a] && map[a].updatedAt) || 0;
          const tb = Number(map[b] && map[b].updatedAt) || 0;
          return ta - tb;
        });
        const excess = keys.length - MAX_SAVED_TRACK_SETTINGS;
        for (let i = 0; i < excess; i++) {
          delete map[keys[i]];
        }
      }
    }

    storage.setItem(PREF_TRACK_SETTINGS_MAP, JSON.stringify(map));
  } catch {
    // Ignore storage quota or private-browsing failures.
  }
}

/**
 * Validates that an artwork URL is strictly a same-origin `/api/` path before
 * assigning it to `<img src>`.
 *
 * @param {?string|undefined} url Candidate URL from server JSON.
 * @return {boolean} True when safe to assign.
 */
function isSafeApiArtUrl(url) {
  return typeof url === 'string' && url.startsWith('/api/');
}

/**
 * Formats a `title` and `artist` pair into a single display label.
 *
 * @param {string} title Track title.
 * @param {string} artist Track artist.
 * @return {string} Formatted label.
 */
function formatTrackDisplay(title, artist) {
  const cleanTitle = (title || 'Untitled Track').trim();
  const cleanArtist = (artist || '').trim();
  if (!cleanArtist || cleanArtist.toLowerCase() === 'unknown artist') {
    return cleanTitle;
  }
  return `${cleanArtist} - ${cleanTitle}`;
}

/**
 * Extracts a structured `{code, message}` error payload from a failed HTTP
 * response.
 *
 * @param {!Response} resp Fetch response object.
 * @return {!Promise<{code: string, message: string}>} Structured API error.
 */
async function readApiErrorPayload(resp) {
  try {
    const body = await resp.json();
    if (body && typeof body.message === 'string' && body.message.trim()) {
      return {
        code: typeof body.code === 'string' ? body.code : '',
        message: body.message.trim(),
      };
    }
  } catch {
    // Fall back to HTTP status text.
  }
  return {
    code: '',
    message: `Server request failed (HTTP ${resp.status}).`,
  };
}

/**
 * Extracts a human-readable error message from a failed HTTP response.
 *
 * @param {!Response} resp Fetch response object.
 * @return {!Promise<string>} User-facing error string.
 */
async function readApiError(resp) {
  const payload = await readApiErrorPayload(resp);
  return payload.message;
}

/**
 * Top-level Remixatron V4 web application controller.
 */
class RemixatronApp {
  /**
   * Captures DOM references, restores saved user preferences, wires the Web
   * Audio player and visualizer, and starts the background animation loop.
   */
  constructor() {
    this.dom_ = {
      onboardingCard: document.getElementById('onboarding-card'),
      urlInput: document.getElementById('url-input'),
      uploadDropzone: document.getElementById('upload-dropzone'),
      uploadLabel: document.getElementById('upload-label'),
      fileInput: document.getElementById('file-input'),
      favoritesContainer: document.getElementById('favorites-container'),
      favoritesToggle: document.getElementById('favorites-toggle'),
      favoritesDropdown: document.getElementById('favorites-dropdown'),
      favoritesSearch: document.getElementById('favorites-search'),
      favoritesList: document.getElementById('favorites-list'),
      libraryContainer: document.getElementById('library-container'),
      libraryToggle: document.getElementById('library-toggle'),
      libraryDropdown: document.getElementById('library-dropdown'),
      librarySearch: document.getElementById('library-search'),
      libraryList: document.getElementById('library-list'),
      analyzeBtn: document.getElementById('analyze-btn'),
      floatingPlayer: document.getElementById('floating-player'),
      progressBarFill: document.getElementById('progress-bar-fill'),
      albumArtImg: document.getElementById('album-art-img'),
      albumArtPlaceholder: document.getElementById('album-art-placeholder'),
      trackTitle: document.getElementById('track-title'),
      trackTitlePrimary: document.getElementById('track-title-primary'),
      trackTitleDup: document.getElementById('track-title-dup'),
      statusMsg: document.getElementById('status-msg'),
      pauseBtn: document.getElementById('pause-btn'),
      iconPause: document.getElementById('icon-pause'),
      iconPlay: document.getElementById('icon-play'),
      stopBtn: document.getElementById('stop-btn'),
      favoriteBtn: document.getElementById('favorite-btn'),
      iconHeartOutline: document.getElementById('icon-heart-outline'),
      iconHeartFilled: document.getElementById('icon-heart-filled'),
      fullscreenBtn: document.getElementById('fullscreen-btn'),
      iconFsEnter: document.getElementById('icon-fs-enter'),
      iconFsExit: document.getElementById('icon-fs-exit'),
      settingsBtn: document.getElementById('settings-btn'),
      settingsPopover: document.getElementById('settings-popover'),
      customVisualControls: document.getElementById('custom-visual-controls'),
      shaderVariantRow: document.getElementById('shader-variant-row'),
      regenShaderBtn: document.getElementById('regen-shader-btn'),
      regenShaderBtnLabel: document.getElementById('regen-shader-btn-label'),
      trackShaderHint: document.getElementById('track-shader-hint'),
      remixStyleHint: document.getElementById('remix-style-hint'),
      reanalyzeBtn: document.getElementById('reanalyze-btn'),
      reanalyzeBtnLabel: document.getElementById('reanalyze-btn-label'),
      trackModelHint: document.getElementById('track-model-hint'),
      undoToast: document.getElementById('undo-toast'),
      toastMessage: document.getElementById('toast-message'),
      toastUndoBtn: document.getElementById('toast-undo-btn'),
      errorSnackbar: document.getElementById('error-snackbar'),
      snackbarMessage: document.getElementById('snackbar-message'),
      snackbarCopy: document.getElementById('snackbar-copy'),
      snackbarDismiss: document.getElementById('snackbar-dismiss'),
      jukeboxCanvas: document.getElementById('jukebox-canvas'),
    };

    /** @private {number} Monotonic session counter discarding stale work. */
    this.activeSessionId_ = 0;

    /** @private {?AbortController} */
    this.abortController_ = null;

    /** @private {?string} Currently polling job ID (if any). */
    this.activeJobId_ = null;

    /** @private {?AbortController} Controller for background re-analysis. */
    this.reanalyzeController_ = null;

    /** @private {?string} Active background Gemini re-analysis job ID. */
    this.reanalyzeJobId_ = null;

    /** @private {?string} Track ID currently undergoing live re-analysis. */
    this.reanalyzeTrackId_ = null;

    /** @private {?string} Progress message during live re-analysis. */
    this.reanalyzeStatusText_ = null;

    /** @private {boolean} Whether the track just hot-swapped sections. */
    this.reanalyzeJustUpdated_ = false;

    /** @private {?Object} Cached `ShaderDocument` (`variants[]`) for track. */
    this.shaderDoc_ = null;

    /** @private {number} Selected preset index `0..2` for current track. */
    this.shaderVariant_ = DEFAULT_TRACK_SETTINGS.shaderVariant;

    /** @private {number} Variant index currently compiled in WebGL2, or -1. */
    this.compiledShaderVariant_ = -1;

    /** @private {?number} 3-second debounce timer for silent prefetch. */
    this.shaderPrefetchTimer_ = null;

    /** @private {boolean} Session-scoped prefetch kill switch. */
    this.shaderPrefetchDisabled_ = false;

    /**
     * Active shader HTTP request (batch fetch, forced New Set, or repair).
     * @private {?{
     *   kind: ('fetch'|'force'|'repair'),
     *   prefetch: boolean,
     *   controller: !AbortController,
     *   promise: !Promise<!Object>
     * }}
     */
    this.shaderRequest_ = null;

    /** @private {number} Monotonic token guarding async shader activation. */
    this.shaderActivationToken_ = 0;

    /** @private {?Object} Loaded track state for style toggle & favorites. */
    this.currentTrack_ = null;

    /** @private {!Array<!Object>} Cached Favorites from `/api/favorites`. */
    this.favorites_ = [];

    /** @private {!Array<!Object>} Cached Library items from `/api/library`. */
    this.libraryTracks_ = [];

    /** @private {?{entry: !Object, timerId: number}} Pending undo delete. */
    this.pendingFavoriteDelete_ = null;

    /** @private @const {!Set<string>} In-flight favorite deletion IDs. */
    this.deletingFavoriteIds_ = new Set();

    /** @private {number} Monotonic counter for `/api/favorites` refreshes. */
    this.favoritesReqId_ = 0;

    /** @private {?number} Delayed Safari autoplay check timer handle. */
    this.autoplayCheckTimer_ = null;

    /** @private {boolean} Whether the app is in active player view. */
    this.inPlayerView_ = false;

    /** @private {boolean} Whether Safari/mobile autoplay needs a manual tap. */
    this.awaitingTapToPlay_ = false;

    /** @private {number} Last audible beat index forwarded to `viz.onBeat`. */
    this.lastRenderedBeat_ = -1;

    /** @private {?string} Last status text written to `#status-msg`. */
    this.lastStatusText_ = null;

    /** @private {?boolean} Last play/pause boolean handled by UI chrome. */
    this.lastKnownPlaying_ = null;

    clearLegacyGlobalPrefs();

    /** @private {'none'|'fog'|'mist'|'lava'|'custom'} */
    this.bgMode_ = DEFAULT_TRACK_SETTINGS.bgMode;

    /** @private {'loose'|'strict'} */
    this.remixStyle_ = DEFAULT_TRACK_SETTINGS.remixStyle;

    /** @private {'infrequent'|'balanced'|'often'} */
    this.remixVariety_ = DEFAULT_TRACK_SETTINGS.remixVariety;

    /** @private @const {!RemixAudioPlayer} */
    this.player_ = new RemixAudioPlayer({
      onJump: (evt) => this.handleJumpEvent_(evt),
      onStateChange: (state) => this.handlePlayerState_(state),
    });
    this.player_.setJumpChance(REMIX_VARIETY_PRESETS[this.remixVariety_]);

    /** @private @const {!InfiniteJukeboxViz} */
    this.viz_ = new InfiniteJukeboxViz(this.dom_.jukeboxCanvas, {
      onBeatClick: (beatIdx) => this.handleRingBeatClick_(beatIdx),
      canInteract: () => this.inPlayerView_ && Boolean(this.currentTrack_),
      onCustomContextLoss: () => this.handleCustomShaderContextLoss_(),
    });
    this.viz_.setVizMode(this.bgMode_);

    this.applySettingsUi_();
    this.bindEvents_();
    this.startUiLoop_();
    this.loadInitialData_();
  }

  /**
   * Fetches initial Favorites and optional Music Library listings on startup.
   *
   * @private
   */
  async loadInitialData_() {
    await Promise.all([
      this.refreshFavorites_(),
      this.refreshLibrary_(),
    ]);
  }

  /**
   * Wires DOM, drag-and-drop, settings, and keyboard event handlers.
   *
   * @private
   */
  bindEvents_() {
    const d = this.dom_;

    d.analyzeBtn.addEventListener('click', () => this.handleUrlSubmit_());
    d.urlInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        this.handleUrlSubmit_();
      }
    });

    // Dropzone click and keyboard activation.
    d.uploadDropzone.addEventListener('click', () => d.fileInput.click());
    d.uploadDropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        d.fileInput.click();
      }
    });
    d.fileInput.addEventListener('change', () => {
      const file = d.fileInput.files && d.fileInput.files[0];
      if (file) {
        d.fileInput.value = '';
        this.handleFileUpload_(file);
      }
    });

    // Global drag-and-drop onto onboarding card or visualization stage.
    const onDragOver = (e) => {
      e.preventDefault();
      d.uploadDropzone.classList.add('drag-over');
    };
    const onDragLeave = (e) => {
      e.preventDefault();
      d.uploadDropzone.classList.remove('drag-over');
    };
    const onDrop = (e) => {
      e.preventDefault();
      d.uploadDropzone.classList.remove('drag-over');
      const file = e.dataTransfer && e.dataTransfer.files &&
          e.dataTransfer.files[0];
      if (file) {
        this.handleFileUpload_(file);
      }
    };
    document.body.addEventListener('dragover', onDragOver);
    document.body.addEventListener('dragleave', onDragLeave);
    document.body.addEventListener('drop', onDrop);

    // Favorites dropdown toggle & search.
    d.favoritesToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      this.closeDropdown_(d.libraryToggle, d.libraryDropdown);
      this.toggleDropdown_(d.favoritesToggle, d.favoritesDropdown);
      if (!d.favoritesDropdown.classList.contains('hidden')) {
        d.favoritesSearch.focus();
        this.measureTeleprompters_(d.favoritesList);
      }
    });
    d.favoritesSearch.addEventListener('input', () => {
      this.renderFavoritesList_(d.favoritesSearch.value);
    });

    // Library dropdown toggle & search (refresh live on open so newly added
    // files appear immediately without reloading the app).
    d.libraryToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      this.closeDropdown_(d.favoritesToggle, d.favoritesDropdown);
      this.toggleDropdown_(d.libraryToggle, d.libraryDropdown);
      if (!d.libraryDropdown.classList.contains('hidden')) {
        this.refreshLibrary_();
        d.librarySearch.focus();
        this.measureTeleprompters_(d.libraryList);
      }
    });
    d.librarySearch.addEventListener('input', () => {
      this.renderLibraryList_(d.librarySearch.value);
    });

    // Refresh the music library when returning to the app on the start card.
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && !this.inPlayerView_) {
        this.refreshLibrary_();
      }
    });

    // Player controls.
    d.pauseBtn.addEventListener('click', () => this.handlePauseToggle_());
    d.stopBtn.addEventListener('click', () => this.handleStop_());
    d.favoriteBtn.addEventListener('click', () => this.handleFavoriteToggle_());

    // Fullscreen toggle (hides tablet/unfolded browser tab bar on tap).
    if (d.fullscreenBtn) {
      if (!document.fullscreenEnabled) {
        d.fullscreenBtn.style.display = 'none';
      } else {
        d.fullscreenBtn.addEventListener(
            'click', () => this.handleFullscreenToggle_());
        document.addEventListener(
            'fullscreenchange', () => this.updateFullscreenIcon_());
        this.updateFullscreenIcon_();
      }
    }

    // Settings popover.
    d.settingsBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = d.settingsPopover.classList.contains('hidden');
      d.settingsPopover.classList.toggle('hidden', !willOpen);
      d.settingsBtn.setAttribute('aria-expanded', String(willOpen));
    });
    d.settingsPopover.addEventListener('click', (e) => {
      e.stopPropagation();
      const btn = e.target.closest('button');
      if (!btn || btn.disabled) {
        return;
      }
      if (btn.dataset.bgMode) {
        this.setBackgroundMode_(btn.dataset.bgMode);
      } else if (btn.dataset.shaderVariant !== undefined) {
        this.setShaderVariant_(Number.parseInt(btn.dataset.shaderVariant, 10));
      } else if (btn.dataset.remixStyle) {
        this.setRemixStyle_(btn.dataset.remixStyle);
      } else if (btn.dataset.remixVariety) {
        this.setRemixVariety_(btn.dataset.remixVariety);
      } else if (btn.id === 'regen-shader-btn') {
        this.handleRegenShaderClick_();
      } else if (btn.id === 'reanalyze-btn') {
        this.handleReanalyzeClick_();
      }
    });

    // Dismiss dropdowns and popovers on outside click.
    document.addEventListener('click', () => {
      this.closeDropdown_(d.favoritesToggle, d.favoritesDropdown);
      this.closeDropdown_(d.libraryToggle, d.libraryDropdown);
      d.settingsPopover.classList.add('hidden');
      d.settingsBtn.setAttribute('aria-expanded', 'false');
    });

    // Prevent clicks inside dropdown panels from closing them.
    d.favoritesDropdown.addEventListener('click', (e) => e.stopPropagation());
    d.libraryDropdown.addEventListener('click', (e) => e.stopPropagation());

    // Undo toast & error snackbar.
    d.toastUndoBtn.addEventListener('click', () => this.handleUndoDelete_());
    d.snackbarCopy.addEventListener('click', () => this.handleCopyError_());
    d.snackbarDismiss.addEventListener('click', () => {
      this.hideError_();
      if (!this.currentTrack_) {
        this.returnToOnboarding_();
      }
    });

    // Keyboard shortcuts (ignored while typing inside an input).
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.closeDropdown_(d.favoritesToggle, d.favoritesDropdown);
        this.closeDropdown_(d.libraryToggle, d.libraryDropdown);
        d.settingsPopover.classList.add('hidden');
        d.settingsBtn.setAttribute('aria-expanded', 'false');
        return;
      }
      const tag = e.target && e.target.tagName ?
          e.target.tagName.toLowerCase() :
          '';
      if (tag === 'input' || tag === 'textarea') {
        return;
      }
      if (e.repeat) {
        return;
      }
      if (e.code === 'Space' && this.currentTrack_) {
        e.preventDefault();
        this.handlePauseToggle_();
      } else if ((e.key === 'j' || e.key === 'J') && this.currentTrack_) {
        e.preventDefault();
        this.player_.requestForceJump();
      }
    });
  }

  /**
   * Starts a fresh session ID and AbortController, cancelling any stale work.
   *
   * @private
   * @return {{sessionId: number, signal: !AbortSignal}} Active session token.
   */
  beginSession_() {
    this.cancelBackgroundReanalyze_();
    this.resetShaderState_();
    this.activeSessionId_ += 1;
    if (this.abortController_) {
      this.abortController_.abort();
    }
    if (this.autoplayCheckTimer_ !== null) {
      clearTimeout(this.autoplayCheckTimer_);
      this.autoplayCheckTimer_ = null;
    }
    this.abortController_ = new AbortController();
    this.activeJobId_ = null;
    this.awaitingTapToPlay_ = false;
    this.dom_.pauseBtn.classList.remove('attention');
    this.hideError_();
    return {
      sessionId: this.activeSessionId_,
      signal: this.abortController_.signal,
    };
  }

  /**
   * Handles submitting a pasted URL via `POST /api/tracks/url`.
   *
   * @private
   */
  async handleUrlSubmit_() {
    const rawUrl = this.dom_.urlInput.value.trim();
    if (!rawUrl) {
      this.showError_('Please paste an audio or video link, or drop a file.');
      return;
    }
    // Synchronously unlock Web Audio inside the user gesture before await.
    this.player_.unlockAudio();
    const {sessionId, signal} = this.beginSession_();
    this.enterLoadingView_(rawUrl, 'Connecting to server...');

    try {
      const resp = await fetch('/api/tracks/url', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url: rawUrl}),
        signal,
      });
      if (sessionId !== this.activeSessionId_) {
        return;
      }
      if (!resp.ok) {
        throw new Error(await readApiError(resp));
      }
      const data = await resp.json();
      if (sessionId !== this.activeSessionId_) {
        return;
      }
      await this.handleSubmitResult_(data, sessionId, signal, rawUrl);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        return;
      }
      if (sessionId === this.activeSessionId_) {
        this.failLoading_(err.message || 'Could not load that URL.');
      }
    }
  }

  /**
   * Handles uploading a local audio file via `POST /api/tracks/upload`.
   *
   * @private
   * @param {!File} file Selected or dropped audio file.
   */
  async handleFileUpload_(file) {
    this.player_.unlockAudio();
    const {sessionId, signal} = this.beginSession_();
    this.enterLoadingView_(file.name, 'Uploading audio...');

    try {
      const form = new FormData();
      form.append('file', file, file.name);
      const resp = await fetch('/api/tracks/upload', {
        method: 'POST',
        body: form,
        signal,
      });
      if (sessionId !== this.activeSessionId_) {
        return;
      }
      if (!resp.ok) {
        throw new Error(await readApiError(resp));
      }
      const data = await resp.json();
      if (sessionId !== this.activeSessionId_) {
        return;
      }
      await this.handleSubmitResult_(data, sessionId, signal, null);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        return;
      }
      if (sessionId === this.activeSessionId_) {
        this.failLoading_(err.message || 'Audio upload failed.');
      }
    }
  }

  /**
   * Handles selecting a track from the optional server Music Library.
   *
   * @private
   * @param {!Object} track Library item `{id, title, artist}`.
   */
  async handleLibrarySelect_(track) {
    this.closeDropdown_(this.dom_.libraryToggle, this.dom_.libraryDropdown);
    this.player_.unlockAudio();
    const {sessionId, signal} = this.beginSession_();
    this.enterLoadingView_(
        formatTrackDisplay(track.title, track.artist),
        'Checking cache...');

    try {
      const resp = await fetch('/api/tracks/library', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id: track.id}),
        signal,
      });
      if (sessionId !== this.activeSessionId_) {
        return;
      }
      if (!resp.ok) {
        throw new Error(await readApiError(resp));
      }
      const data = await resp.json();
      if (sessionId !== this.activeSessionId_) {
        return;
      }
      await this.handleSubmitResult_(data, sessionId, signal, null);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        return;
      }
      if (sessionId === this.activeSessionId_) {
        this.failLoading_(err.message || 'Could not load library track.');
      }
    }
  }

  /**
   * Handles selecting a saved Favorite (instant cache load, or URL fallback).
   *
   * @private
   * @param {!Object} fav Favorite item from `GET /api/favorites`.
   */
  async handleFavoriteSelect_(fav) {
    this.closeDropdown_(this.dom_.favoritesToggle, this.dom_.favoritesDropdown);
    this.player_.unlockAudio();
    const {sessionId, signal} = this.beginSession_();
    const display = formatTrackDisplay(fav.title, fav.artist);

    // Fast path: local/library favorites whose audio and analysis are cached
    // on disk load directly without re-running the pipeline.
    if (fav.cached) {
      this.enterLoadingView_(display, 'Loading from cache...');
      try {
        await this.loadReadyTrack_(
            fav.track_id, sessionId, signal, fav.source_url || null);
      } catch (err) {
        if (err && err.name === 'AbortError') {
          return;
        }
        if (sessionId === this.activeSessionId_) {
          this.failLoading_(err.message || 'Could not load cached favorite.');
        }
      }
      return;
    }

    // Schema-upgrade path: local favorite audio is still cached on disk, but
    // its saved analysis.json is from an older schema version. Re-run Gemini
    // against the cached beat grid automatically so favorites stay seamless.
    if (fav.needs_reanalysis) {
      this.enterLoadingView_(display, 'Upgrading song map with Gemini...');
      try {
        const resp = await fetch(
            `/api/tracks/${encodeURIComponent(fav.track_id)}/reanalyze`, {
              method: 'POST',
              headers: {'Content-Type': 'application/json'},
              body: JSON.stringify({}),
              signal,
            });
        if (sessionId !== this.activeSessionId_) {
          return;
        }
        if (!resp.ok) {
          throw new Error(await readApiError(resp));
        }
        const data = await resp.json();
        if (sessionId !== this.activeSessionId_) {
          return;
        }
        await this.handleSubmitResult_(data, sessionId, signal, null);
      } catch (err) {
        if (err && err.name === 'AbortError') {
          return;
        }
        if (sessionId === this.activeSessionId_) {
          this.failLoading_(
              err.message || 'Could not upgrade cached favorite.');
        }
      }
      return;
    }

    // URL-based favorites intentionally never store copyrighted audio on disk.
    // Re-submit the URL so the server fetches fresh ephemeral audio while
    // reusing the saved BeatThis + Gemini section map.
    if (fav.source_url) {
      this.enterLoadingView_(display, 'Downloading fresh audio...');
      try {
        const resp = await fetch('/api/tracks/url', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({url: fav.source_url}),
          signal,
        });
        if (sessionId !== this.activeSessionId_) {
          return;
        }
        if (!resp.ok) {
          throw new Error(await readApiError(resp));
        }
        const data = await resp.json();
        if (sessionId !== this.activeSessionId_) {
          return;
        }
        await this.handleSubmitResult_(data, sessionId, signal, fav.source_url);
      } catch (err) {
        if (err && err.name === 'AbortError') {
          return;
        }
        if (sessionId === this.activeSessionId_) {
          this.failLoading_(err.message || 'Could not re-download favorite.');
        }
      }
      return;
    }

    this.failLoading_(
        'This local favorite is no longer in the cache. Please drop the ' +
        'audio file again to re-analyze it.');
  }

  /**
   * Dispatches a track submission response (`ready` vs `queued`).
   *
   * @private
   * @param {!Object} data JSON from `/api/tracks/{url,upload,library}`.
   * @param {number} sessionId Monotonic session ID.
   * @param {!AbortSignal} signal Cancellation signal.
   * @param {?string} sourceUrl Original URL if imported via link.
   */
  async handleSubmitResult_(data, sessionId, signal, sourceUrl) {
    if (sessionId !== this.activeSessionId_ || signal.aborted) {
      return;
    }
    if (data && data.status === 'ready' && data.track_id) {
      await this.loadReadyTrack_(data.track_id, sessionId, signal, sourceUrl);
      return;
    }
    if (data && data.status === 'queued' && data.job_id) {
      this.activeJobId_ = data.job_id;
      await this.pollJobUntilDone_(data.job_id, sessionId, signal, sourceUrl);
      return;
    }
    throw new Error('Unexpected response from server.');
  }

  /**
   * Polls `GET /api/jobs/:job_id` every 600 ms until ready, error, or cancel.
   *
   * @private
   * @param {string} jobId Active server job ID.
   * @param {number} sessionId Monotonic session ID.
   * @param {!AbortSignal} signal Abort signal.
   * @param {?string} sourceUrl Original URL if imported via link.
   */
  async pollJobUntilDone_(jobId, sessionId, signal, sourceUrl) {
    let appliedEarlyArt = false;

    while (sessionId === this.activeSessionId_ && !signal.aborted) {
      const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
        cache: 'no-store',
        signal,
      });
      if (sessionId !== this.activeSessionId_) {
        return;
      }
      if (!resp.ok) {
        throw new Error(await readApiError(resp));
      }
      const job = await resp.json();
      if (sessionId !== this.activeSessionId_ || signal.aborted) {
        return;
      }

      // Metadata Shielding: update title and cover art as soon as tags arrive.
      if (job.metadata) {
        this.setTrackTitle_(
            formatTrackDisplay(job.metadata.title, job.metadata.artist));
        if (!appliedEarlyArt && isSafeApiArtUrl(job.metadata.art_url)) {
          appliedEarlyArt = true;
          this.setAlbumArt_(job.metadata.art_url);
        }
      }

      if (typeof job.progress === 'number') {
        const pct = Math.max(0, Math.min(100, Math.round(job.progress * 100)));
        this.dom_.progressBarFill.style.width = `${pct}%`;
      }
      if (job.message) {
        this.setStatusText_(job.message);
      }

      if (job.status === 'ready' && job.track_id) {
        this.activeJobId_ = null;
        await this.loadReadyTrack_(job.track_id, sessionId, signal, sourceUrl);
        return;
      }
      if (job.status === 'error') {
        this.activeJobId_ = null;
        const msg = (job.error && job.error.message) ||
            job.message ||
            'Track analysis failed.';
        throw new Error(msg);
      }
      if (job.status === 'cancelled') {
        this.activeJobId_ = null;
        this.returnToOnboarding_();
        return;
      }

      await new Promise((resolve) => {
        const onAbort = () => {
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(() => {
          signal.removeEventListener('abort', onAbort);
          resolve();
        }, JOB_POLL_INTERVAL_MS);
        signal.addEventListener('abort', onAbort, {once: true});
      });
    }
  }

  /**
   * Downloads cached analysis + audio bytes, builds the remix jump graph,
   * updates the visualization, and starts playback with Safari autoplay guard.
   *
   * @private
   * @param {string} trackId Canonical 64-hex SHA-256 track ID.
   * @param {number} sessionId Monotonic session ID.
   * @param {!AbortSignal} signal Cancellation signal.
   * @param {?string} sourceUrl Original URL if imported from web.
   */
  async loadReadyTrack_(trackId, sessionId, signal, sourceUrl) {
    if (sessionId !== this.activeSessionId_ || signal.aborted) {
      return;
    }
    this.setStatusText_('Preparing audio playback...');
    this.dom_.progressBarFill.style.width = '92%';

    // Fetch the beat/section JSON and raw audio bytes in parallel to minimize
    // time-to-first-sound once a job finishes.
    const [analysisResp, audioResp] = await Promise.all([
      fetch(`/api/tracks/${encodeURIComponent(trackId)}/analysis`, {signal}),
      fetch(`/api/tracks/${encodeURIComponent(trackId)}/audio`, {signal}),
    ]);

    if (sessionId !== this.activeSessionId_) {
      return;
    }
    if (!analysisResp.ok) {
      throw new Error(await readApiError(analysisResp));
    }
    if (!audioResp.ok) {
      throw new Error(await readApiError(audioResp));
    }

    const [analysis, audioBytes] = await Promise.all([
      analysisResp.json(),
      audioResp.arrayBuffer(),
    ]);
    if (sessionId !== this.activeSessionId_) {
      return;
    }

    // Release any prior track buffer before decoding the new track so mobile
    // browsers do not spike peak PCM memory usage.
    this.player_.releaseAudio();
    const audioBuffer = await this.player_.decodeAudio(audioBytes);
    if (sessionId !== this.activeSessionId_) {
      return;
    }

    // Compute the 720-bar inner waveform, align Gemini section boundaries to
    // BeatThis downbeats and acoustic shifts, and detect any trailing fade-out.
    const channelData = audioBuffer.getChannelData(0);
    const durationSec = audioBuffer.duration;
    const waveform = computeWaveformEnvelope(channelData, 720);

    const snapped = snapSectionsToDownbeats(
        analysis.beats || [],
        analysis.downbeats || [],
        analysis.sections || [],
        durationSec,
        {
          channelData,
          sampleRate: audioBuffer.sampleRate,
          bars: analysis.bars || [],
          skipDownbeatNormalization: true,
        });

    const fadeHorizonSec = detectFadeOutTime(
        snapped.beats, channelData, audioBuffer.sampleRate, durationSec);

    // Clear any previously compiled custom shader and cached preset set so a
    // newly loaded track never inherits another song's GPU program.
    this.resetShaderState_();
    this.viz_.clearCustomShader();

    // Restore per-song local gear settings for this specific track (or clean
    // defaults if this song has never been customized on this browser).
    const resolvedTrackId = analysis.track_id || trackId;
    this.applyTrackSettings_(loadTrackSettings(resolvedTrackId));

    // Build the client-side jump graph using this track's Loose/Strict mode.
    const strictBeatLock = this.remixStyle_ === 'strict';
    const graph = buildJumpGraph(
        snapped.beats,
        snapped.sections,
        durationSec,
        fadeHorizonSec,
        {
          strictBeatLock,
          acousticFeatures: snapped.acousticFeatures,
        });

    // Save the analyzed track bundle so toggling Loose/Strict or hot-swapping
    // Gemini sections can rebuild jumps live without re-downloading audio.
    this.currentTrack_ = {
      trackId: resolvedTrackId,
      title: analysis.title || 'Untitled Track',
      artist: analysis.artist || 'Unknown Artist',
      sourceUrl: sourceUrl || null,
      modelUsed: analysis.model_used || '',
      hasArt: Boolean(analysis.has_art),
      durationSec,
      fadeHorizonSec,
      medianBpm: snapped.medianBpm,
      beats: snapped.beats,
      sections: snapped.sections,
      acousticFeatures: snapped.acousticFeatures,
      loopGuardBeatIndex: graph.loopGuardBeatIndex,
    };
    this.reanalyzeJustUpdated_ = false;
    this.applySettingsUi_();

    const displayTitle = formatTrackDisplay(
        this.currentTrack_.title, this.currentTrack_.artist);
    this.setTrackTitle_(displayTitle);
    if (this.currentTrack_.hasArt) {
      this.setAlbumArt_(
          `/api/tracks/${encodeURIComponent(this.currentTrack_.trackId)}/art`);
    } else {
      this.setAlbumArt_(null);
    }

    const vizPayload = buildVizPayload(
        snapped.beats, snapped.sections, durationSec);
    this.viz_.setData(vizPayload, waveform);
    this.lastRenderedBeat_ = -1;

    // If the user saved AI Visual for this song, activate it immediately
    // without waiting for the background prefetch debounce.
    if (this.bgMode_ === 'custom') {
      this.ensureCustomShaderForCurrentTrack_({force: false});
    }

    this.player_.loadTrack(
        audioBuffer, snapped.beats, graph.loopGuardBeatIndex);
    this.player_.setJumpChance(REMIX_VARIETY_PRESETS[this.remixVariety_]);
    this.dom_.floatingPlayer.classList.remove('loading');
    this.dom_.progressBarFill.style.width = '100%';
    this.updateFavoriteHeartUi_();

    // Attempt autoplay; verify Web Audio actually resumed (iOS Safari guard).
    await this.player_.play();
    if (sessionId !== this.activeSessionId_) {
      return;
    }

    const checkAutoplay = () => {
      if (sessionId !== this.activeSessionId_ || !this.currentTrack_) {
        return;
      }
      const snap = this.player_.getSnapshot();
      const ctxRunning = this.player_.getAudioContextState() === 'running';
      if (!snap.isPlaying || !ctxRunning) {
        if (snap.isPlaying) {
          this.player_.pause();
        }
        this.awaitingTapToPlay_ = true;
        this.setStatusText_('Ready - tap Play to start');
        this.dom_.pauseBtn.classList.add('attention');
        this.syncPlayPauseIcons_(false);
        this.viz_.onBeat(snap.beatIndex, snap.sectionIndex, 0, snap.seqLen);
        this.viz_.renderSyncOverlay(performance.now(), 0);
      }
    };
    checkAutoplay();
    this.autoplayCheckTimer_ = setTimeout(() => {
      this.autoplayCheckTimer_ = null;
      checkAutoplay();
    }, 500);
    if (this.bgMode_ !== 'custom') {
      this.scheduleShaderPrefetch_(this.currentTrack_.trackId, sessionId);
    }
    this.refreshFavorites_();
  }

  /**
   * Rebuilds the jump graph live when the user toggles `Loose` vs `Strict`
   * without interrupting audio playback.
   *
   * @private
   */
  rebuildCurrentJumpGraph_() {
    const track = this.currentTrack_;
    if (!track) {
      return;
    }
    const graph = buildJumpGraph(
        track.beats,
        track.sections,
        track.durationSec,
        track.fadeHorizonSec,
        {
          strictBeatLock: this.remixStyle_ === 'strict',
          acousticFeatures: track.acousticFeatures,
        });
    track.loopGuardBeatIndex = graph.loopGuardBeatIndex;
    this.player_.updateBeatMap(track.beats, graph.loopGuardBeatIndex);
    const vizPayload = buildVizPayload(
        track.beats, track.sections, track.durationSec);
    this.viz_.setData(vizPayload);
  }

  /**
   * Switches from Onboarding Card into the Floating Stadium Player loading UI.
   *
   * @private
   * @param {string} title Initial title or URL.
   * @param {string} status Initial status text.
   */
  enterLoadingView_(title, status) {
    this.resetShaderState_();
    this.inPlayerView_ = true;
    this.currentTrack_ = null;
    this.reanalyzeJustUpdated_ = false;
    this.player_.releaseAudio();
    this.viz_.clear();
    this.applyTrackSettings_(DEFAULT_TRACK_SETTINGS);
    this.lastRenderedBeat_ = -1;

    // Blur focused inputs (e.g. URL input after Enter) so Space/J work.
    if (document.activeElement &&
        typeof document.activeElement.blur === 'function') {
      document.activeElement.blur();
    }

    this.dom_.onboardingCard.classList.add('hidden');
    this.dom_.floatingPlayer.classList.add('visible', 'loading');
    this.dom_.progressBarFill.style.width = '8%';
    this.setAlbumArt_(null);
    this.setTrackTitle_(title);
    this.setStatusText_(status);
    this.updateFavoriteHeartUi_();
    this.syncPlayPauseIcons_(false);
  }

  /**
   * Handles a loading/analysis error by clearing loading state and surfacing
   * the persistent Error Snackbar.
   *
   * @private
   * @param {string} message Human-readable error message.
   */
  failLoading_(message) {
    this.dom_.floatingPlayer.classList.remove('loading');
    this.dom_.progressBarFill.style.width = '0%';
    this.setStatusText_('Analysis failed');
    this.showError_(message);
  }

  /**
   * Stops playback or cancels any active job and returns to Onboarding Card.
   *
   * @private
   */
  handleStop_() {
    const jobToCancel = this.activeJobId_;
    this.beginSession_();
    if (jobToCancel) {
      fetch(`/api/jobs/${encodeURIComponent(jobToCancel)}`, {
        method: 'DELETE',
      }).catch(() => {});
    }
    this.returnToOnboarding_();
  }

  /**
   * Resets player, visualization, and chrome back to the Onboarding Card.
   *
   * @private
   */
  returnToOnboarding_() {
    this.resetShaderState_();
    this.inPlayerView_ = false;
    this.currentTrack_ = null;
    this.reanalyzeJustUpdated_ = false;
    this.awaitingTapToPlay_ = false;
    this.lastRenderedBeat_ = -1;
    this.player_.releaseAudio();
    this.viz_.clear();
    this.applyTrackSettings_(DEFAULT_TRACK_SETTINGS);

    this.dom_.floatingPlayer.classList.remove('visible', 'loading');
    this.dom_.progressBarFill.style.width = '0%';
    this.dom_.pauseBtn.classList.remove('attention');
    this.dom_.settingsPopover.classList.add('hidden');
    this.dom_.settingsBtn.setAttribute('aria-expanded', 'false');
    this.dom_.onboardingCard.classList.remove('hidden');
    this.refreshFavorites_();
    this.refreshLibrary_();
  }

  /**
   * Toggles play/pause and clears the Safari tap-to-play attention prompt.
   *
   * @private
   */
  async handlePauseToggle_() {
    if (!this.currentTrack_) {
      return;
    }
    if (this.autoplayCheckTimer_ !== null) {
      clearTimeout(this.autoplayCheckTimer_);
      this.autoplayCheckTimer_ = null;
    }
    const snap = this.player_.getSnapshot();
    if (snap.isPlaying) {
      this.player_.pause();
    } else {
      this.player_.unlockAudio();
      this.awaitingTapToPlay_ = false;
      this.dom_.pauseBtn.classList.remove('attention');
      await this.player_.play();
    }
  }

  /**
   * Handles clicking a beat directly on the outer visualization ring.
   *
   * @private
   * @param {number} beatIdx Destination beat index from hit-test.
   */
  handleRingBeatClick_(beatIdx) {
    if (!this.currentTrack_) {
      return;
    }
    const snap = this.player_.getSnapshot();
    this.player_.seekToBeat(beatIdx, {reason: 'click_seek'});
    if (!snap.isPlaying) {
      const updated = this.player_.getSnapshot();
      this.viz_.onBeat(
          updated.beatIndex, updated.sectionIndex, 0, updated.seqLen);
      this.viz_.renderSyncOverlay(performance.now(), 0);
      this.updateLiveStatus_(updated);
    }
  }

  /**
   * Forwards scheduled audio jump events to the overlay arc flash animator.
   *
   * @private
   * @param {{fromBeatIndex: number, toBeatIndex: number, atCtxTime: number}}
   *     evt Jump notification from `RemixAudioPlayer`.
   */
  handleJumpEvent_(evt) {
    this.viz_.triggerJumpArc(
        evt.fromBeatIndex, evt.toBeatIndex, evt.atCtxTime);
  }

  /**
   * Syncs play/pause icon and visualizer play state when playback actually
   * transitions between playing and paused, skipping redundant pre-jump calls.
   *
   * @private
   * @param {{isPlaying: boolean}} state Player state summary.
   */
  handlePlayerState_(state) {
    const isPlaying = Boolean(state.isPlaying);
    if (isPlaying === this.lastKnownPlaying_) {
      return;
    }
    this.lastKnownPlaying_ = isPlaying;
    this.viz_.setPlaying(isPlaying);
    this.syncPlayPauseIcons_(isPlaying);
    if (isPlaying) {
      this.awaitingTapToPlay_ = false;
      this.dom_.pauseBtn.classList.remove('attention');
    }
    if (this.currentTrack_) {
      this.updateLiveStatus_(this.player_.getSnapshot());
    }
  }

  /**
   * Runs the single unified `requestAnimationFrame` loop driving both the
   * 60 FPS sync overlay (skipping idle paused frames) and 30 FPS backgrounds.
   *
   * @private
   */
  startUiLoop_() {
    const loop = (now) => {
      if (!document.hidden) {
        if (this.currentTrack_) {
          const snap = this.player_.getSnapshot();
          if (snap.beatIndex !== this.lastRenderedBeat_) {
            this.lastRenderedBeat_ = snap.beatIndex;
            this.viz_.onBeat(
                snap.beatIndex, snap.sectionIndex, snap.seqPos, snap.seqLen);
            this.updateLiveStatus_(snap);
          }
          if (snap.isPlaying || this.viz_.needsOverlayRender()) {
            this.viz_.renderSyncOverlay(
                now, this.player_.getCurrentAudioTime());
          }
        }
        this.viz_.renderBackground(now);
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  /**
   * Deduplicates writes to `#status-msg` so identical strings never invalidate
   * layout or repaint inside the frosted `.floating-player` bar.
   *
   * @private
   * @param {string} text Status message text.
   */
  setStatusText_(text) {
    if (text === this.lastStatusText_) {
      return;
    }
    this.lastStatusText_ = text;
    this.dom_.statusMsg.textContent = text;
  }

  /**
   * Updates the subtle status line inside the Floating Stadium Player.
   *
   * @private
   * @param {!Object} snap Current player snapshot.
   */
  updateLiveStatus_(snap) {
    if (!this.currentTrack_ || this.awaitingTapToPlay_) {
      return;
    }
    const beat = this.currentTrack_.beats[snap.beatIndex];
    const secLabel = beat ? beat.sectionLabel : 'Playing';
    const bpm = Math.round(
        (beat && beat.localBpm) || this.currentTrack_.medianBpm || 0);
    const statePrefix = snap.isPlaying ? '' : 'Paused - ';
    const suffixes = [];
    if (this.reanalyzeStatusText_) {
      suffixes.push('Re-analyzing...');
    }
    const shaderStatus = this.getActiveShaderStatusText_();
    if (shaderStatus) {
      suffixes.push(shaderStatus);
    }
    const statusSuffix = suffixes.length > 0 ?
        `  •  ${suffixes.join('  •  ')}` :
        '';
    const nextText = bpm > 0 ?
        `${statePrefix}${secLabel}  •  ${bpm} BPM${statusSuffix}` :
        `${statePrefix}${secLabel}${statusSuffix}`;
    this.setStatusText_(nextText);
  }

  /**
   * Applies a track-scoped settings bundle to active state, visualizer,
   * audio player, and Settings popover UI without writing to `localStorage`.
   *
   * @private
   * @param {!Object} settings Settings object `{bgMode, remixStyle,
   *     remixVariety}`.
   */
  applyTrackSettings_(settings) {
    const clean = sanitizeTrackSettings(settings);
    this.bgMode_ = clean.bgMode;
    this.remixStyle_ = clean.remixStyle;
    this.remixVariety_ = clean.remixVariety;
    this.shaderVariant_ = clean.shaderVariant;
    this.viz_.setVizMode(this.bgMode_);
    this.player_.setJumpChance(REMIX_VARIETY_PRESETS[this.remixVariety_]);
    this.applySettingsUi_();
  }

  /**
   * Persists the active gear settings locally under the current track's ID so
   * customizations apply only to this song on this browser.
   *
   * @private
   */
  persistCurrentTrackSettings_() {
    if (!this.currentTrack_) {
      return;
    }
    saveTrackSettings(this.currentTrack_.trackId, {
      bgMode: this.bgMode_,
      remixStyle: this.remixStyle_,
      remixVariety: this.remixVariety_,
      shaderVariant: this.shaderVariant_,
    });
  }

  /**
   * Updates the Background mode for the current track and saves it locally.
   *
   * @private
   * @param {string} mode `'none' | 'fog' | 'mist' | 'lava' | 'custom'`.
   */
  setBackgroundMode_(mode) {
    if (!VALID_BG_MODES.has(mode) || mode === this.bgMode_) {
      return;
    }
    if (mode !== 'custom') {
      // Leaving AI Visual cancels any active repair and invalidates pending
      // activation callbacks, while allowing an already-started batch fetch or
      // pending 3-second prefetch timer to finish quietly in the background.
      this.shaderActivationToken_ += 1;
      if (this.shaderRequest_ && this.shaderRequest_.kind === 'repair') {
        const req = this.shaderRequest_;
        this.shaderRequest_ = null;
        req.controller.abort();
      }
    }
    this.bgMode_ = mode;
    this.viz_.setVizMode(mode);
    this.persistCurrentTrackSettings_();
    this.applySettingsUi_();
    if (this.currentTrack_) {
      this.updateLiveStatus_(this.player_.getSnapshot());
    }
    if (mode === 'custom' && this.currentTrack_) {
      this.ensureCustomShaderForCurrentTrack_({force: false});
    }
  }

  /**
   * Returns the live player status suffix for custom AI visuals when the user
   * is actively viewing `AI Visual` mode, or `null` when idle or silent.
   *
   * @private
   * @return {?string} Status label or null.
   */
  getActiveShaderStatusText_() {
    if (this.bgMode_ !== 'custom' || !this.shaderRequest_) {
      return null;
    }
    if (this.shaderRequest_.kind === 'repair') {
      return 'Repairing visual...';
    }
    if (this.shaderRequest_.kind === 'force') {
      return 'Creating new set...';
    }
    return 'Creating visuals...';
  }

  /**
   * Returns the clamped preset index for the currently cached `shaderDoc_`.
   *
   * @private
   * @return {number} Valid index within `0..variants.length - 1`, or `0`.
   */
  getEffectiveShaderVariant_() {
    const variants = this.shaderDoc_ && this.shaderDoc_.variants;
    if (!Array.isArray(variants) || variants.length === 0) {
      return 0;
    }
    return Math.max(0, Math.min(this.shaderVariant_, variants.length - 1));
  }

  /**
   * Returns true if a track-scoped shader fetch no longer matches the active
   * session or loaded track (intentionally independent of `this.bgMode_` so
   * silent and demoted background fetches still cache cleanly).
   *
   * @private
   * @param {number} sessionId Session ID captured at request start.
   * @param {string} trackId Track ID captured at request start.
   * @param {!AbortSignal} signal Cancellation signal for the request.
   * @return {boolean} True when the response should be discarded.
   */
  isStaleTrackSession_(sessionId, trackId, signal) {
    return signal.aborted ||
        sessionId !== this.activeSessionId_ ||
        !this.currentTrack_ ||
        this.currentTrack_.trackId !== trackId;
  }

  /**
   * Clears any pending 3-second silent prefetch debounce timer.
   *
   * @private
   */
  clearShaderPrefetchTimer_() {
    if (this.shaderPrefetchTimer_ !== null) {
      clearTimeout(this.shaderPrefetchTimer_);
      this.shaderPrefetchTimer_ = null;
    }
  }

  /**
   * Aborts all in-flight shader requests (fetch, force, or repair) and clears
   * cached shader document state when switching tracks or stopping playback.
   *
   * @private
   */
  resetShaderState_() {
    this.shaderActivationToken_ += 1;
    this.clearShaderPrefetchTimer_();
    if (this.shaderRequest_) {
      const req = this.shaderRequest_;
      this.shaderRequest_ = null;
      req.controller.abort();
    }
    this.shaderDoc_ = null;
    this.compiledShaderVariant_ = -1;
    this.updateShaderUi_();
    if (this.currentTrack_) {
      this.updateLiveStatus_(this.player_.getSnapshot());
    }
  }

  /**
   * Schedules a silent background `POST /api/tracks/:track_id/shader` prefetch
   * 3 seconds after playback starts so switching to `AI Visual` is instant.
   *
   * @private
   * @param {string} trackId Canonical track ID.
   * @param {number} sessionId Monotonic session ID.
   */
  scheduleShaderPrefetch_(trackId, sessionId) {
    this.clearShaderPrefetchTimer_();
    if (this.shaderPrefetchDisabled_ ||
        this.viz_.isWebGL2KnownUnavailable() ||
        typeof WebGL2RenderingContext === 'undefined') {
      return;
    }
    this.shaderPrefetchTimer_ = setTimeout(() => {
      this.shaderPrefetchTimer_ = null;
      if (sessionId !== this.activeSessionId_ ||
          !this.currentTrack_ ||
          this.currentTrack_.trackId !== trackId ||
          this.bgMode_ === 'custom' ||
          this.shaderDoc_ ||
          this.shaderRequest_ ||
          this.reanalyzeController_) {
        return;
      }
      this.fetchShaderDoc_({force: false, prefetch: true});
    }, SHADER_PREFETCH_DELAY_MS);
  }

  /**
   * Fetches or generates the 3-preset `ShaderDocument` for the current track,
   * always resolving to a structured result object (never rejecting unhandled)
   * so silent prefetches and promoted interactive clicks share one request.
   *
   * @private
   * @param {{force: boolean, prefetch: boolean}} options Request flags.
   * @return {!Promise<{
   *   ok: boolean,
   *   doc: (?Object|undefined),
   *   aborted: (boolean|undefined),
   *   code: (string|undefined),
   *   message: (string|undefined)
   * }>} Structured fetch outcome.
   */
  fetchShaderDoc_({force, prefetch}) {
    this.clearShaderPrefetchTimer_();
    const track = this.currentTrack_;
    if (!track) {
      return Promise.resolve({ok: false, aborted: true});
    }

    const targetSessionId = this.activeSessionId_;
    const targetTrackId = track.trackId;
    const controller = new AbortController();
    const {signal} = controller;
    const kind = force ? 'force' : 'fetch';
    const endpoint = `/api/tracks/${encodeURIComponent(targetTrackId)}/shader`;

    const promise = (async () => {
      try {
        const resp = await fetch(endpoint, {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({force, prefetch}),
          signal,
        });
        if (this.isStaleTrackSession_(
            targetSessionId, targetTrackId, signal)) {
          return {ok: false, aborted: true};
        }
        if (!resp.ok) {
          const errPayload = await readApiErrorPayload(resp);
          if (prefetch && PREFETCH_DISABLE_CODES.has(errPayload.code)) {
            this.shaderPrefetchDisabled_ = true;
          }
          return {
            ok: false,
            aborted: false,
            code: errPayload.code,
            message: errPayload.message,
          };
        }
        const doc = await resp.json();
        if (this.isStaleTrackSession_(
            targetSessionId, targetTrackId, signal)) {
          return {ok: false, aborted: true};
        }
        if (!doc || !Array.isArray(doc.variants) || doc.variants.length === 0) {
          return {
            ok: false,
            aborted: false,
            code: 'GEMINI_INVALID_OUTPUT',
            message: 'Server returned an empty custom shader set.',
          };
        }

        // Replace cached set and invalidate compiled index immediately so a
        // demoted New Set never leaves the old shader pinned on return.
        this.shaderDoc_ = doc;
        this.compiledShaderVariant_ = -1;
        const nextVariant = force ?
            0 :
            Math.max(0, Math.min(this.shaderVariant_, doc.variants.length - 1));
        if (nextVariant !== this.shaderVariant_) {
          this.shaderVariant_ = nextVariant;
          this.persistCurrentTrackSettings_();
        }
        return {ok: true, doc};
      } catch (err) {
        if (err && err.name === 'AbortError') {
          return {ok: false, aborted: true};
        }
        return {
          ok: false,
          aborted: false,
          code: '',
          message: (err && err.message) ||
              'Could not create custom AI visuals for this track.',
        };
      } finally {
        if (this.shaderRequest_ &&
            this.shaderRequest_.controller === controller) {
          this.shaderRequest_ = null;
        }
        this.updateShaderUi_();
        if (this.currentTrack_) {
          this.updateLiveStatus_(this.player_.getSnapshot());
        }
      }
    })();

    this.shaderRequest_ = {kind, prefetch, controller, promise};
    this.updateShaderUi_();
    if (this.currentTrack_) {
      this.updateLiveStatus_(this.player_.getSnapshot());
    }
    return promise;
  }

  /**
   * Handles a WebGL2 context-loss circuit breaker event during custom AI
   * shader rendering by resetting the compiled index (preserving `shaderDoc_`
   * for instant local recompile after restore) and falling back to Fog.
   *
   * @private
   */
  handleCustomShaderContextLoss_() {
    this.shaderActivationToken_ += 1;
    if (this.shaderRequest_ && this.shaderRequest_.kind === 'repair') {
      const req = this.shaderRequest_;
      this.shaderRequest_ = null;
      req.controller.abort();
    }
    this.compiledShaderVariant_ = -1;
    if (this.bgMode_ === 'custom') {
      this.setBackgroundMode_('fog');
    } else {
      this.updateShaderUi_();
    }
    this.showError_(
        'Your browser reset WebGL graphics while rendering the AI visual; ' +
        'switched back to Fog.');
  }

  /**
   * Handles clicking the "New Set" button to force-generate 3 fresh custom
   * shaders for the currently playing track.
   *
   * @private
   */
  handleRegenShaderClick_() {
    if (!this.currentTrack_) {
      return;
    }
    if (this.shaderRequest_ && this.shaderRequest_.kind !== 'fetch') {
      return;
    }
    if (this.bgMode_ !== 'custom') {
      this.setBackgroundMode_('custom');
      return;
    }
    this.ensureCustomShaderForCurrentTrack_({force: true});
  }

  /**
   * Switches between cached preset options (`1`, `2`, `3`) instantaneously and
   * persists the user's pick per song in browser `localStorage`.
   *
   * @private
   * @param {number} idx Zero-based preset index (`0..2`).
   */
  setShaderVariant_(idx) {
    if (!Number.isInteger(idx) || idx < 0 || idx > 2) {
      return;
    }
    if (this.shaderRequest_ || this.bgMode_ !== 'custom' || !this.shaderDoc_) {
      return;
    }
    const variants = this.shaderDoc_.variants || [];
    if (idx >= variants.length) {
      return;
    }
    const token = ++this.shaderActivationToken_;
    if (this.compiledShaderVariant_ === idx && this.viz_.hasCustomShader()) {
      this.shaderVariant_ = idx;
      this.persistCurrentTrackSettings_();
      this.updateShaderUi_();
      return;
    }
    this.shaderVariant_ = idx;
    this.persistCurrentTrackSettings_();
    this.updateShaderUi_();
    this.activateShaderVariant_(idx, token, true);
  }

  /**
   * Ensures the current track has a loaded & compiled custom AI shader set,
   * joining any in-flight silent prefetch seamlessly or rolling a New Set when
   * `force` is true.
   *
   * @private
   * @param {{force: boolean}=} optOptions Generation options.
   */
  async ensureCustomShaderForCurrentTrack_(optOptions) {
    const force = Boolean(optOptions && optOptions.force);
    this.clearShaderPrefetchTimer_();
    const track = this.currentTrack_;
    if (!track) {
      return;
    }
    if (!force && this.shaderRequest_ &&
        this.shaderRequest_.kind === 'repair') {
      return;
    }
    // Check live WebGL2 support before spending a Gemini call on the server.
    if (!this.viz_.hasWebGL2()) {
      this.shaderPrefetchDisabled_ = true;
      this.setBackgroundMode_('fog');
      this.showError_(
          'Custom AI visuals require WebGL2, which is unavailable in this ' +
          'browser (common over Remote Desktop or with graphics ' +
          'acceleration turned off); using Fog instead.');
      return;
    }

    const token = ++this.shaderActivationToken_;

    // Already cached in memory for this track -> compile active preset now.
    if (!force && this.shaderDoc_ &&
        this.shaderDoc_.track_id === track.trackId) {
      await this.activateShaderVariant_(
          this.getEffectiveShaderVariant_(), token, false);
      return;
    }

    // Join an in-flight batch fetch (such as silent background prefetch).
    if (!force && this.shaderRequest_ &&
        (this.shaderRequest_.kind === 'fetch' ||
            this.shaderRequest_.kind === 'force')) {
      const req = this.shaderRequest_;
      this.updateShaderUi_();
      this.updateLiveStatus_(this.player_.getSnapshot());
      const res = await req.promise;
      if (token !== this.shaderActivationToken_ || this.bgMode_ !== 'custom') {
        return;
      }
      if (res.ok) {
        await this.activateShaderVariant_(
            this.getEffectiveShaderVariant_(), token, false);
        return;
      }
      // If a silent prefetch failed fast because Gemini was busy, fall through
      // to a normal interactive request instead of surfacing SHADER_BUSY.
      if (!(req.prefetch && res.code === 'SHADER_BUSY')) {
        if (!res.aborted) {
          this.showError_(
              res.message ||
              'Could not create custom AI visuals for this track.');
          if (!this.viz_.hasCustomShader()) {
            this.setBackgroundMode_('fog');
          }
        }
        return;
      }
    }

    if (force) {
      if (this.shaderRequest_) {
        if (this.shaderRequest_.kind === 'fetch') {
          const prior = this.shaderRequest_;
          this.shaderRequest_ = null;
          prior.controller.abort();
        } else {
          return;
        }
      }
      const res = await this.fetchShaderDoc_({force: true, prefetch: false});
      if (token !== this.shaderActivationToken_ || this.bgMode_ !== 'custom') {
        return;
      }
      if (!res.ok) {
        if (!res.aborted) {
          this.showError_(
              res.message ||
              'Could not create a new AI visual set for this track.');
          if (!this.viz_.hasCustomShader()) {
            this.setBackgroundMode_('fog');
          }
        }
        return;
      }
      await this.activateShaderVariant_(0, token, false);
      return;
    }

    const res = await this.fetchShaderDoc_({force: false, prefetch: false});
    if (token !== this.shaderActivationToken_ || this.bgMode_ !== 'custom') {
      return;
    }
    if (!res.ok) {
      if (!res.aborted) {
        this.showError_(
            res.message ||
            'Could not create custom AI visuals for this track.');
        if (!this.viz_.hasCustomShader()) {
          this.setBackgroundMode_('fog');
        }
      }
      return;
    }
    await this.activateShaderVariant_(
        this.getEffectiveShaderVariant_(), token, false);
  }

  /**
   * Compiles preset `idx` from `this.shaderDoc_` into WebGL2, attempting at
   * most one server-side repair on `compile_error`, rolling back on a failed
   * user preset switch, or trying sibling presets on initial/New Set load.
   *
   * @private
   * @param {number} idx Target variant index inside `this.shaderDoc_.variants`.
   * @param {number} token Monotonic activation token.
   * @param {boolean} isUserSwitch True when triggered by clicking pill `1/2/3`.
   * @param {!Set<number>=} optTried Indices already attempted in this chain.
   */
  async activateShaderVariant_(
      idx, token, isUserSwitch, optTried = new Set()) {
    const track = this.currentTrack_;
    const doc = this.shaderDoc_;
    if (!track || !doc || !Array.isArray(doc.variants) ||
        idx < 0 || idx >= doc.variants.length) {
      return;
    }
    if (token !== this.shaderActivationToken_ || this.bgMode_ !== 'custom') {
      return;
    }
    optTried.add(idx);

    if (this.compiledShaderVariant_ === idx && this.viz_.hasCustomShader()) {
      this.shaderVariant_ = idx;
      this.updateShaderUi_();
      return;
    }

    let res = this.viz_.setCustomShader(doc.variants[idx].glsl_body);
    if (res.ok) {
      this.compiledShaderVariant_ = idx;
      this.shaderVariant_ = idx;
      this.persistCurrentTrackSettings_();
      this.updateShaderUi_();
      return;
    }
    if (res.reason === 'context_lost' || res.reason === 'webgl_unavailable') {
      if (!this.viz_.hasCustomShader()) {
        this.setBackgroundMode_('fog');
      }
      return;
    }

    let finalError = res.error || 'Shader compilation failed.';
    if (res.reason === 'compile_error') {
      // Automatic 1-shot WebGL compiler repair for this specific variant.
      const targetSessionId = this.activeSessionId_;
      const targetTrackId = track.trackId;
      const controller = new AbortController();
      const {signal} = controller;
      const endpoint =
          `/api/tracks/${encodeURIComponent(targetTrackId)}/shader`;
      const repairError = String(finalError).slice(0, 1024);

      const repairPromise = (async () => {
        try {
          const resp = await fetch(endpoint, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
              repair_index: idx,
              repair_error: repairError,
            }),
            signal,
          });
          if (this.isStaleTrackSession_(
              targetSessionId, targetTrackId, signal)) {
            return {ok: false, aborted: true};
          }
          if (!resp.ok) {
            const errPayload = await readApiErrorPayload(resp);
            return {ok: false, aborted: false, message: errPayload.message};
          }
          const updatedDoc = await resp.json();
          if (this.isStaleTrackSession_(
              targetSessionId, targetTrackId, signal)) {
            return {ok: false, aborted: true};
          }
          this.shaderDoc_ = updatedDoc;
          return {ok: true, doc: updatedDoc};
        } catch (err) {
          if (err && err.name === 'AbortError') {
            return {ok: false, aborted: true};
          }
          return {
            ok: false,
            aborted: false,
            message: (err && err.message) || 'Shader repair failed.',
          };
        } finally {
          if (this.shaderRequest_ &&
              this.shaderRequest_.controller === controller) {
            this.shaderRequest_ = null;
          }
          this.updateShaderUi_();
          if (this.currentTrack_) {
            this.updateLiveStatus_(this.player_.getSnapshot());
          }
        }
      })();

      this.shaderRequest_ = {
        kind: 'repair',
        prefetch: false,
        controller,
        promise: repairPromise,
      };
      this.updateShaderUi_();
      this.updateLiveStatus_(this.player_.getSnapshot());

      const repairRes = await repairPromise;
      if (token !== this.shaderActivationToken_ || this.bgMode_ !== 'custom') {
        return;
      }
      if (repairRes.ok && repairRes.doc && repairRes.doc.variants &&
          repairRes.doc.variants[idx]) {
        res = this.viz_.setCustomShader(repairRes.doc.variants[idx].glsl_body);
        if (res.ok) {
          this.compiledShaderVariant_ = idx;
          this.shaderVariant_ = idx;
          this.persistCurrentTrackSettings_();
          this.updateShaderUi_();
          return;
        }
        if (res.reason === 'context_lost' ||
            res.reason === 'webgl_unavailable') {
          if (!this.viz_.hasCustomShader()) {
            this.setBackgroundMode_('fog');
          }
          return;
        }
        finalError = res.error ||
            'Could not compile the repaired custom AI visual.';
      } else if (!repairRes.aborted) {
        finalError = repairRes.message || finalError;
      } else {
        return;
      }
    }

    // Recovery when variant `idx` could not compile even after 1-shot repair.
    if (isUserSwitch && this.viz_.hasCustomShader() &&
        this.compiledShaderVariant_ >= 0) {
      this.shaderVariant_ = this.compiledShaderVariant_;
      this.persistCurrentTrackSettings_();
      this.updateShaderUi_();
      this.showError_(
          `Preset ${idx + 1} failed to compile (${finalError}); ` +
          `keeping preset ${this.compiledShaderVariant_ + 1}.`);
      return;
    }

    if (!isUserSwitch && this.compiledShaderVariant_ < 0 &&
        this.shaderDoc_ && Array.isArray(this.shaderDoc_.variants)) {
      const len = this.shaderDoc_.variants.length;
      for (let step = 1; step < len; step++) {
        const nextIdx = (idx + step) % len;
        if (!optTried.has(nextIdx)) {
          await this.activateShaderVariant_(nextIdx, token, false, optTried);
          return;
        }
      }
      // Every preset in this set failed to compile; clear any stale old-set
      // shader before returning to Fog so screen and UI never disagree.
      this.viz_.clearCustomShader();
      this.showError_(finalError);
      this.setBackgroundMode_('fog');
      return;
    }

    this.showError_(finalError);
    if (!this.viz_.hasCustomShader()) {
      const variants = (this.shaderDoc_ && this.shaderDoc_.variants) || [];
      if (variants.length <= 1) {
        this.setBackgroundMode_('fog');
      }
    }
  }

  /**
   * Updates the collapsible AI Visual controls (`1 / 2 / 3` preset pills,
   * active theme caption, and "New Set" button) inside the Background group.
   *
   * @private
   */
  updateShaderUi_() {
    const box = this.dom_.customVisualControls;
    const row = this.dom_.shaderVariantRow;
    const btn = this.dom_.regenShaderBtn;
    const label = this.dom_.regenShaderBtnLabel;
    const hint = this.dom_.trackShaderHint;
    if (!box || !btn || !label || !hint) {
      return;
    }

    const track = this.currentTrack_;
    const showControls = Boolean(track && this.bgMode_ === 'custom');
    box.classList.toggle('hidden', !showControls);

    const variants = (this.shaderDoc_ &&
        Array.isArray(this.shaderDoc_.variants)) ?
        this.shaderDoc_.variants :
        [];
    const effectiveIdx = this.getEffectiveShaderVariant_();
    const isBusy = Boolean(this.shaderRequest_ && this.bgMode_ === 'custom');

    if (row) {
      row.classList.toggle('hidden', variants.length <= 1);
      for (const pill of row.querySelectorAll('[data-shader-variant]')) {
        const idx = Number.parseInt(pill.dataset.shaderVariant, 10);
        const present = idx < variants.length;
        pill.classList.toggle('hidden', !present);
        pill.disabled = !track || isBusy || !present;
        const isAct = present && idx === effectiveIdx;
        pill.classList.toggle('active', isAct);
        pill.setAttribute('aria-checked', String(isAct));
      }
    }

    btn.disabled = !track || isBusy;
    btn.classList.toggle('busy', isBusy);

    if (isBusy) {
      const statusText = this.getActiveShaderStatusText_();
      label.textContent = statusText || 'Creating visuals...';
      if (this.shaderRequest_.kind === 'repair') {
        hint.textContent = 'Fixing a WebGL shader compile error with Gemini...';
      } else if (this.shaderRequest_.kind === 'force') {
        hint.textContent = 'Creating 3 new custom AI visuals...';
      } else {
        hint.textContent = 'Creating 3 custom AI visuals...';
      }
      return;
    }

    label.textContent = 'New Set';
    const activeVariant = variants[effectiveIdx];
    if (activeVariant && activeVariant.theme_title) {
      hint.textContent = `Theme: ${activeVariant.theme_title}`;
    } else {
      hint.textContent =
          'Generates 3 custom WebGL2 visuals tailored to this song.';
    }
  }

  /**
   * Updates the Remix Style (`loose` | `strict`) for the current track, saves
   * it locally, and rebuilds the jump graph live.
   *
   * @private
   * @param {string} style Selected remix style.
   */
  setRemixStyle_(style) {
    if (style !== 'loose' && style !== 'strict') {
      return;
    }
    this.remixStyle_ = style;
    this.persistCurrentTrackSettings_();
    this.applySettingsUi_();
    this.rebuildCurrentJumpGraph_();
  }

  /**
   * Updates the Remix Variety preset (`infrequent` | `balanced` | `often`) for
   * the current track and saves it locally.
   *
   * @private
   * @param {string} variety Selected variety key.
   */
  setRemixVariety_(variety) {
    if (!(variety in REMIX_VARIETY_PRESETS)) {
      return;
    }
    this.remixVariety_ = variety;
    this.player_.setJumpChance(REMIX_VARIETY_PRESETS[variety]);
    this.persistCurrentTrackSettings_();
    this.applySettingsUi_();
  }

  /**
   * Cancels any in-flight background Gemini re-analysis job when the user
   * stops playback or switches tracks.
   *
   * @private
   */
  cancelBackgroundReanalyze_() {
    const jobToCancel = this.reanalyzeJobId_;
    if (this.reanalyzeController_) {
      this.reanalyzeController_.abort();
      this.reanalyzeController_ = null;
    }
    this.reanalyzeJobId_ = null;
    this.reanalyzeTrackId_ = null;
    this.reanalyzeStatusText_ = null;
    if (jobToCancel) {
      fetch(`/api/jobs/${encodeURIComponent(jobToCancel)}`, {
        method: 'DELETE',
      }).catch(() => {});
    }
    this.updateReanalyzeUi_();
  }

  /**
   * Triggers a background Gemini-only section re-analysis for the currently
   * playing track, keeping audio playback running until the new section map is
   * ready to hot-swap seamlessly.
   *
   * @private
   */
  async handleReanalyzeClick_() {
    const track = this.currentTrack_;
    if (!track || this.reanalyzeController_) {
      return;
    }
    const targetSessionId = this.activeSessionId_;
    const targetTrackId = track.trackId;
    const controller = new AbortController();
    const {signal} = controller;

    this.reanalyzeController_ = controller;
    this.reanalyzeTrackId_ = targetTrackId;
    this.reanalyzeJustUpdated_ = false;
    this.reanalyzeStatusText_ = 'Starting Gemini re-analysis...';
    this.updateReanalyzeUi_();
    this.updateLiveStatus_(this.player_.getSnapshot());

    try {
      const resp = await fetch(
          `/api/tracks/${encodeURIComponent(targetTrackId)}/reanalyze`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
              source_url: track.sourceUrl || undefined,
            }),
            signal,
          });
      if (this.isStaleReanalyze_(targetSessionId, targetTrackId, signal)) {
        return;
      }
      if (!resp.ok) {
        throw new Error(await readApiError(resp));
      }
      const data = await resp.json();
      if (this.isStaleReanalyze_(targetSessionId, targetTrackId, signal)) {
        return;
      }
      if (!data || data.status !== 'queued' || !data.job_id) {
        throw new Error('Unexpected response from server.');
      }
      this.reanalyzeJobId_ = data.job_id;
      await this.pollBackgroundReanalyze_(
          data.job_id, targetSessionId, targetTrackId, signal);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        return;
      }
      if (!this.isStaleReanalyze_(targetSessionId, targetTrackId, signal)) {
        this.showError_(
            err.message || 'Could not re-analyze this track with Gemini.');
      }
    } finally {
      if (this.reanalyzeController_ === controller) {
        this.reanalyzeController_ = null;
        this.reanalyzeJobId_ = null;
        this.reanalyzeTrackId_ = null;
        this.reanalyzeStatusText_ = null;
        this.updateReanalyzeUi_();
        if (this.currentTrack_) {
          this.updateLiveStatus_(this.player_.getSnapshot());
        }
      }
    }
  }

  /**
   * Returns true if a background re-analysis callback no longer matches the
   * active playback session or loaded track.
   *
   * @private
   * @param {number} sessionId Session ID captured at start.
   * @param {string} trackId Track ID captured at start.
   * @param {!AbortSignal} signal Cancellation signal.
   * @return {boolean} True when work should be discarded.
   */
  isStaleReanalyze_(sessionId, trackId, signal) {
    return signal.aborted ||
        sessionId !== this.activeSessionId_ ||
        !this.currentTrack_ ||
        this.currentTrack_.trackId !== trackId;
  }

  /**
   * Polls a background Gemini re-analysis job until ready, then fetches and
   * hot-swaps the updated section map without stopping playback.
   *
   * @private
   * @param {string} jobId Active server re-analysis job ID.
   * @param {number} sessionId Session ID captured at start.
   * @param {string} trackId Track ID captured at start.
   * @param {!AbortSignal} signal Cancellation signal.
   */
  async pollBackgroundReanalyze_(jobId, sessionId, trackId, signal) {
    while (!this.isStaleReanalyze_(sessionId, trackId, signal)) {
      const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
        cache: 'no-store',
        signal,
      });
      if (this.isStaleReanalyze_(sessionId, trackId, signal)) {
        return;
      }
      if (!resp.ok) {
        throw new Error(await readApiError(resp));
      }
      const job = await resp.json();
      if (this.isStaleReanalyze_(sessionId, trackId, signal)) {
        return;
      }

      if (job.message) {
        this.reanalyzeStatusText_ = job.message;
        this.updateReanalyzeUi_();
      }

      if (job.status === 'ready') {
        const analysisResp = await fetch(
            `/api/tracks/${encodeURIComponent(trackId)}/analysis`, {
              cache: 'no-store',
              signal,
            });
        if (this.isStaleReanalyze_(sessionId, trackId, signal)) {
          return;
        }
        if (!analysisResp.ok) {
          throw new Error(await readApiError(analysisResp));
        }
        const updatedAnalysis = await analysisResp.json();
        if (this.isStaleReanalyze_(sessionId, trackId, signal)) {
          return;
        }
        this.applyUpdatedAnalysis_(updatedAnalysis);
        return;
      }
      if (job.status === 'error') {
        const msg = (job.error && job.error.message) ||
            job.message ||
            'Gemini re-analysis failed.';
        throw new Error(msg);
      }
      if (job.status === 'cancelled') {
        return;
      }

      await new Promise((resolve) => {
        const onAbort = () => {
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(() => {
          signal.removeEventListener('abort', onAbort);
          resolve();
        }, JOB_POLL_INTERVAL_MS);
        signal.addEventListener('abort', onAbort, {once: true});
      });
    }
  }

  /**
   * Hot-swaps a freshly re-analyzed BeatThis + Gemini track analysis into the
   * currently playing track without discarding decoded audio or stopping
   * playback.
   *
   * @private
   * @param {!Object} analysis Fresh `AnalysisDocument` JSON from the server.
   */
  applyUpdatedAnalysis_(analysis) {
    const track = this.currentTrack_;
    const audioBuffer = this.player_.getAudioBuffer();
    if (!track || !audioBuffer) {
      return;
    }

    const channelData = audioBuffer.getChannelData(0);
    const durationSec = audioBuffer.duration;
    const snapped = snapSectionsToDownbeats(
        analysis.beats || [],
        analysis.downbeats || [],
        analysis.sections || [],
        durationSec,
        {
          channelData,
          sampleRate: audioBuffer.sampleRate,
          bars: analysis.bars || [],
          skipDownbeatNormalization: true,
        });

    // Recompute the ending fade-out horizon against the freshly tracked beats
    // before rebuilding the jump graph so future Strict/Loose toggles also use
    // the updated horizon.
    const fadeHorizonSec = detectFadeOutTime(
        snapped.beats, channelData, audioBuffer.sampleRate, durationSec);

    const graph = buildJumpGraph(
        snapped.beats,
        snapped.sections,
        durationSec,
        fadeHorizonSec,
        {
          strictBeatLock: this.remixStyle_ === 'strict',
          acousticFeatures: snapped.acousticFeatures,
        });

    track.modelUsed = analysis.model_used || track.modelUsed;
    track.medianBpm = snapped.medianBpm;
    track.beats = snapped.beats;
    track.sections = snapped.sections;
    track.acousticFeatures = snapped.acousticFeatures;
    track.fadeHorizonSec = fadeHorizonSec;
    track.loopGuardBeatIndex = graph.loopGuardBeatIndex;
    this.reanalyzeJustUpdated_ = true;

    this.player_.updateBeatMap(snapped.beats, graph.loopGuardBeatIndex);
    const vizPayload = buildVizPayload(
        snapped.beats, snapped.sections, durationSec);
    this.viz_.setData(vizPayload);

    // Sync the active ring highlight, section pill, and status line right away
    // even when playback is currently paused.
    const snap = this.player_.getSnapshot();
    this.lastRenderedBeat_ = snap.beatIndex;
    this.viz_.onBeat(
        snap.beatIndex, snap.sectionIndex, snap.seqPos, snap.seqLen);
    this.viz_.renderSyncOverlay(
        performance.now(), this.player_.getCurrentAudioTime());
    this.updateLiveStatus_(snap);
  }

  /**
   * Updates the Re-analyze button state and model caption inside the Settings
   * popover.
   *
   * @private
   */
  updateReanalyzeUi_() {
    const btn = this.dom_.reanalyzeBtn;
    const label = this.dom_.reanalyzeBtnLabel;
    const hint = this.dom_.trackModelHint;
    if (!btn || !label || !hint) {
      return;
    }

    const track = this.currentTrack_;
    const isBusy = Boolean(this.reanalyzeController_);
    btn.disabled = !track || isBusy;
    btn.classList.toggle('busy', isBusy);

    if (isBusy) {
      label.textContent = 'Re-analyzing...';
      hint.textContent = this.reanalyzeStatusText_ ||
          'Re-analyzing beats and sections...';
      return;
    }

    label.textContent = 'Re-analyze track';
    if (!track) {
      hint.textContent =
          'Load a track to inspect or refresh its beat and section map.';
    } else if (this.reanalyzeJustUpdated_) {
      hint.textContent = track.modelUsed ?
          `Updated - mapped with ${track.modelUsed}` :
          'Beat and section map updated.';
    } else if (track.modelUsed) {
      hint.textContent = `Mapped with ${track.modelUsed}`;
    } else {
      hint.textContent =
          'Re-runs BeatThis beat tracking and Gemini mapping while audio plays.';
    }
  }

  /**
   * Synchronizes active pill states inside the Settings popover.
   *
   * @private
   */
  applySettingsUi_() {
    const pop = this.dom_.settingsPopover;
    for (const btn of pop.querySelectorAll('[data-bg-mode]')) {
      const isAct = btn.dataset.bgMode === this.bgMode_;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-checked', String(isAct));
    }
    for (const btn of pop.querySelectorAll('[data-remix-style]')) {
      const isAct = btn.dataset.remixStyle === this.remixStyle_;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-checked', String(isAct));
    }
    for (const btn of pop.querySelectorAll('[data-remix-variety]')) {
      const isAct = btn.dataset.remixVariety === this.remixVariety_;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-checked', String(isAct));
    }
    this.dom_.remixStyleHint.textContent =
        STYLE_HINTS[this.remixStyle_] || STYLE_HINTS.loose;
    this.updateShaderUi_();
    this.updateReanalyzeUi_();
  }

  /**
   * Fetches Favorites from `GET /api/favorites` and updates the dropdown.
   *
   * @private
   */
  async refreshFavorites_() {
    const reqId = ++this.favoritesReqId_;
    try {
      const resp = await fetch('/api/favorites', {cache: 'no-store'});
      if (!resp.ok || reqId !== this.favoritesReqId_) {
        return;
      }
      const list = await resp.json();
      if (reqId !== this.favoritesReqId_) {
        return;
      }
      if (Array.isArray(list)) {
        this.favorites_ = list;
        const visibleCount = list.filter(
            (f) => !this.deletingFavoriteIds_.has(f.track_id)).length;
        this.dom_.favoritesContainer.classList.toggle(
            'hidden', visibleCount === 0);
        this.renderFavoritesList_(this.dom_.favoritesSearch.value);
        this.updateFavoriteHeartUi_();
      }
    } catch {
      // Ignore transient refresh errors.
    }
  }

  /**
   * Fetches optional Music Library tracks from `GET /api/library`.
   *
   * @private
   */
  async refreshLibrary_() {
    try {
      const resp = await fetch('/api/library', {cache: 'no-store'});
      if (!resp.ok) {
        return;
      }
      const data = await resp.json();
      if (data && data.enabled && Array.isArray(data.tracks) &&
          data.tracks.length > 0) {
        this.libraryTracks_ = data.tracks;
        this.dom_.libraryContainer.classList.remove('hidden');
        this.renderLibraryList_(this.dom_.librarySearch.value);
      } else {
        this.libraryTracks_ = [];
        this.dom_.libraryContainer.classList.add('hidden');
      }
    } catch {
      // Library is optional.
    }
  }

  /**
   * Renders the filtered Favorites list using safe DOM APIs (zero innerHTML).
   *
   * @private
   * @param {string} filterQuery Search string.
   */
  renderFavoritesList_(filterQuery) {
    const listEl = this.dom_.favoritesList;
    listEl.textContent = '';
    const q = (filterQuery || '').trim().toLowerCase();
    const pendingId = this.pendingFavoriteDelete_ ?
        this.pendingFavoriteDelete_.entry.track_id :
        null;

    // Filter out any item currently awaiting undo-timeout or active DELETE
    // request so removals feel immediate while staying reversible for 5 s.
    const visible = this.favorites_.filter((fav) => {
      if (fav.track_id === pendingId ||
          this.deletingFavoriteIds_.has(fav.track_id)) {
        return false;
      }
      if (!q) {
        return true;
      }
      return formatTrackDisplay(fav.title, fav.artist)
          .toLowerCase()
          .includes(q);
    });

    if (visible.length === 0) {
      const empty = document.createElement('li');
      empty.className = 'picker-empty';
      empty.textContent = 'No matching favorites';
      listEl.appendChild(empty);
      return;
    }

    for (const fav of visible) {
      const li = document.createElement('li');
      li.addEventListener('click', () => this.handleFavoriteSelect_(fav));

      const wrap = document.createElement('div');
      wrap.className = 'picker-label-wrap';
      const span = document.createElement('span');
      span.className = 'picker-label';
      span.textContent = formatTrackDisplay(fav.title, fav.artist);
      wrap.appendChild(span);

      const delBtn = document.createElement('button');
      delBtn.className = 'fav-delete-btn';
      delBtn.type = 'button';
      delBtn.title = 'Remove from Favorites';
      delBtn.setAttribute('aria-label', 'Remove from Favorites');
      delBtn.appendChild(this.createCloseSvg_());
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        this.scheduleFavoriteDelete_(fav);
      });

      li.appendChild(wrap);
      li.appendChild(delBtn);
      listEl.appendChild(li);
    }

    requestAnimationFrame(() => this.measureTeleprompters_(listEl));
  }

  /**
   * Renders the filtered Music Library list using safe DOM APIs.
   *
   * @private
   * @param {string} filterQuery Search string.
   */
  renderLibraryList_(filterQuery) {
    const listEl = this.dom_.libraryList;
    listEl.textContent = '';
    const q = (filterQuery || '').trim().toLowerCase();
    const visible = this.libraryTracks_.filter((track) => {
      if (!q) {
        return true;
      }
      return formatTrackDisplay(track.title, track.artist)
          .toLowerCase()
          .includes(q);
    });

    if (visible.length === 0) {
      const empty = document.createElement('li');
      empty.className = 'picker-empty';
      empty.textContent = 'No matching library tracks';
      listEl.appendChild(empty);
      return;
    }

    // Cap rendered DOM rows to 200 for fast typing on huge music libraries.
    const slice = visible.slice(0, 200);
    for (const track of slice) {
      const li = document.createElement('li');
      li.addEventListener('click', () => this.handleLibrarySelect_(track));

      const wrap = document.createElement('div');
      wrap.className = 'picker-label-wrap';
      const span = document.createElement('span');
      span.className = 'picker-label';
      span.textContent = formatTrackDisplay(track.title, track.artist);
      wrap.appendChild(span);

      li.appendChild(wrap);
      listEl.appendChild(li);
    }

    requestAnimationFrame(() => this.measureTeleprompters_(listEl));
  }

  /**
   * Toggles Favorite status for the currently playing track.
   *
   * @private
   */
  async handleFavoriteToggle_() {
    const track = this.currentTrack_;
    if (!track) {
      return;
    }
    // Re-clicking the outline heart during the 5s Undo window restores it.
    if (this.pendingFavoriteDelete_ &&
        this.pendingFavoriteDelete_.entry.track_id === track.trackId) {
      this.handleUndoDelete_();
      return;
    }
    const existing = this.favorites_.find(
        (f) => f.track_id === track.trackId &&
            !this.deletingFavoriteIds_.has(f.track_id));
    if (existing) {
      this.scheduleFavoriteDelete_(existing);
      return;
    }

    try {
      const resp = await fetch('/api/favorites', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          track_id: track.trackId,
          title: track.title,
          artist: track.artist,
          source_url: track.sourceUrl || undefined,
        }),
      });
      if (resp.ok) {
        await this.refreshFavorites_();
      }
    } catch {
      this.showError_('Could not save favorite.');
    }
  }

  /**
   * Schedules a 5-second delayed favorite deletion with an Undo toast,
   * immediately flushing any prior pending deletion so rapid clicks never leak.
   *
   * @private
   * @param {!Object} fav Favorite entry to remove.
   */
  scheduleFavoriteDelete_(fav) {
    if (this.pendingFavoriteDelete_) {
      clearTimeout(this.pendingFavoriteDelete_.timerId);
      const prior = this.pendingFavoriteDelete_.entry;
      this.pendingFavoriteDelete_ = null;
      this.commitFavoriteDelete_(prior.track_id);
    }

    const timerId = setTimeout(() => {
      const pending = this.pendingFavoriteDelete_;
      this.pendingFavoriteDelete_ = null;
      this.dom_.undoToast.classList.add('hidden');
      if (pending) {
        this.commitFavoriteDelete_(pending.entry.track_id);
      }
    }, 5000);

    this.pendingFavoriteDelete_ = {entry: fav, timerId};
    this.dom_.toastMessage.textContent =
        `Removed "${fav.title}" from Favorites`;
    this.dom_.undoToast.classList.remove('hidden');
    this.renderFavoritesList_(this.dom_.favoritesSearch.value);
    this.updateFavoriteHeartUi_();
  }

  /**
   * Cancels the pending Favorite deletion when the user clicks Undo.
   *
   * @private
   */
  handleUndoDelete_() {
    if (!this.pendingFavoriteDelete_) {
      return;
    }
    clearTimeout(this.pendingFavoriteDelete_.timerId);
    this.pendingFavoriteDelete_ = null;
    this.dom_.undoToast.classList.add('hidden');
    this.renderFavoritesList_(this.dom_.favoritesSearch.value);
    this.updateFavoriteHeartUi_();
  }

  /**
   * Commits a Favorite removal to `DELETE /api/favorites/:track_id`.
   *
   * @private
   * @param {string} trackId Track ID to delete.
   */
  async commitFavoriteDelete_(trackId) {
    this.deletingFavoriteIds_.add(trackId);
    try {
      await fetch(`/api/favorites/${encodeURIComponent(trackId)}`, {
        method: 'DELETE',
      });
    } catch {
      // Refresh will restore server truth if the DELETE failed offline.
    } finally {
      this.deletingFavoriteIds_.delete(trackId);
      await this.refreshFavorites_();
    }
  }

  /**
   * Updates the heart icon in the Floating Player for the current track.
   *
   * @private
   */
  updateFavoriteHeartUi_() {
    const trackId = this.currentTrack_ ? this.currentTrack_.trackId : null;
    const pendingId = this.pendingFavoriteDelete_ ?
        this.pendingFavoriteDelete_.entry.track_id :
        null;
    const isFav = Boolean(
        trackId &&
        trackId !== pendingId &&
        !this.deletingFavoriteIds_.has(trackId) &&
        this.favorites_.some((f) => f.track_id === trackId));

    this.dom_.favoriteBtn.classList.toggle('active', isFav);
    this.dom_.iconHeartOutline.classList.toggle('hidden-icon', isFav);
    this.dom_.iconHeartFilled.classList.toggle('hidden-icon', !isFav);
    this.dom_.favoriteBtn.title =
        isFav ? 'Remove from Favorites' : 'Add to Favorites';
  }

  /**
   * Sets the track title and activates seamless marquee scrolling on overflow.
   *
   * @private
   * @param {string} text Display title text.
   */
  setTrackTitle_(text) {
    this.dom_.trackTitlePrimary.textContent = text;
    this.dom_.trackTitleDup.textContent = text;
    this.dom_.trackTitle.classList.remove('marquee-active');

    requestAnimationFrame(() => {
      const container = this.dom_.trackTitle.parentElement;
      if (!container) {
        return;
      }
      const textWidth = this.dom_.trackTitlePrimary.scrollWidth;
      if (textWidth > container.clientWidth + 12) {
        const durSec = Math.max(6, Math.min(24, textWidth / 42));
        this.dom_.trackTitle.style.setProperty(
            '--marquee-duration', `${durSec.toFixed(1)}s`);
        this.dom_.trackTitle.classList.add('marquee-active');
      }
    });
  }

  /**
   * Updates the album art thumbnail (falling back to the gradient badge).
   *
   * @private
   * @param {?string} url Safe `/api/...` artwork URL or null.
   */
  setAlbumArt_(url) {
    const img = this.dom_.albumArtImg;
    const ph = this.dom_.albumArtPlaceholder;
    if (isSafeApiArtUrl(url)) {
      img.onload = () => {
        img.classList.remove('hidden');
        ph.classList.add('hidden');
      };
      img.onerror = () => {
        img.classList.add('hidden');
        ph.classList.remove('hidden');
      };
      img.src = url;
    } else {
      img.onload = null;
      img.onerror = null;
      img.removeAttribute('src');
      img.classList.add('hidden');
      ph.classList.remove('hidden');
    }
  }

  /**
   * Updates the Play/Pause icon visibility.
   *
   * @private
   * @param {boolean} isPlaying True when audio is playing.
   */
  syncPlayPauseIcons_(isPlaying) {
    this.dom_.iconPause.classList.toggle('hidden-icon', !isPlaying);
    this.dom_.iconPlay.classList.toggle('hidden-icon', isPlaying);
  }

  /**
   * Measures overflowing dropdown row labels to enable hover teleprompter.
   *
   * @private
   * @param {!HTMLElement} listEl Target `<ul>` element.
   */
  measureTeleprompters_(listEl) {
    for (const label of listEl.querySelectorAll('.picker-label')) {
      const wrap = label.parentElement;
      if (!wrap) {
        continue;
      }
      const overflow = label.scrollWidth - wrap.clientWidth;
      if (overflow > 6) {
        label.classList.add('overflows');
        label.style.setProperty('--overflow-amount', `${-(overflow + 12)}px`);
        const dur = Math.max(3.5, Math.min(14, overflow / 35));
        label.style.setProperty('--scroll-duration', `${dur.toFixed(1)}s`);
      } else {
        label.classList.remove('overflows');
      }
    }
  }

  /**
   * Toggles a dropdown button and panel pair.
   *
   * @private
   * @param {!HTMLElement} btn Toggle button.
   * @param {!HTMLElement} panel Dropdown container.
   */
  toggleDropdown_(btn, panel) {
    const willOpen = panel.classList.contains('hidden');
    panel.classList.toggle('hidden', !willOpen);
    btn.classList.toggle('open', willOpen);
  }

  /**
   * Closes a dropdown button and panel pair.
   *
   * @private
   * @param {!HTMLElement} btn Toggle button.
   * @param {!HTMLElement} panel Dropdown container.
   */
  closeDropdown_(btn, panel) {
    panel.classList.add('hidden');
    btn.classList.remove('open');
  }

  /**
   * Displays the persistent Error Snackbar.
   *
   * @private
   * @param {string} message Human-readable error explanation.
   */
  showError_(message) {
    this.dom_.snackbarMessage.textContent = message;
    this.dom_.errorSnackbar.classList.remove('hidden');
  }

  /**
   * Hides the Error Snackbar.
   *
   * @private
   */
  hideError_() {
    this.dom_.errorSnackbar.classList.add('hidden');
  }

  /**
   * Copies the current Error Snackbar message to the clipboard.
   *
   * @private
   */
  handleCopyError_() {
    const msg = this.dom_.snackbarMessage.textContent || '';
    if (msg && navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(msg).catch(() => {});
    }
  }

  /**
   * Enters or exits browser fullscreen mode (useful on unfolded foldables and
   * tablets where Chrome shows a persistent tab strip in non-installed tabs).
   *
   * @private
   */
  async handleFullscreenToggle_() {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else if (document.documentElement.requestFullscreen) {
        await document.documentElement.requestFullscreen({
          navigationUI: 'hide',
        });
      }
    } catch {
      // Ignore user-gesture or platform fullscreen rejections cleanly.
    }
  }

  /**
   * Synchronizes the fullscreen toggle button icon with live fullscreen state.
   *
   * @private
   */
  updateFullscreenIcon_() {
    const isFs = Boolean(document.fullscreenElement);
    this.dom_.iconFsEnter.classList.toggle('hidden-icon', isFs);
    this.dom_.iconFsExit.classList.toggle('hidden-icon', !isFs);
    this.dom_.fullscreenBtn.title =
        isFs ? 'Exit Fullscreen' : 'Enter Fullscreen';
    this.viz_.resize();
  }

  /**
   * Builds a small inline SVG close icon using safe SVG DOM creation.
   *
   * @private
   * @return {!SVGSVGElement} Inline close SVG node.
   */
  createCloseSvg_() {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('class', 'icon-svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS(ns, 'path');
    path.setAttribute(
        'd',
        'M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 ' +
        '6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z');
    svg.appendChild(path);
    return svg;
  }
}

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    new RemixatronApp();
    // Register minimal Service Worker on secure origins (HTTPS / localhost) so
    // Android Chrome enables full launcher PWA installation.
    if ('serviceWorker' in navigator && window.isSecureContext) {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    }
  });
}
