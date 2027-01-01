# How Remixatron V4 Works

This document explains how Remixatron V4 works from end to end so you can open the source tree and understand every file, model, and piece of math. If you want installation and usage instructions instead, start with [GUIDE.md](GUIDE.md).

## The core design idea

To turn a three-minute song into a seamless infinite remix, a program has to answer two distinct questions:

1. **Where is every beat, down to the millisecond?** If a jump lands 40 milliseconds early or late, your ear hears a stumble immediately.
2. **Which parts of the song belong together musically?** A chorus can jump cleanly into another chorus, and a flute solo can jump into an intro horn riff if both ride the same backing groove. Jumping from the middle of a lyric into a quiet acoustic bridge sounds broken, even when the tempo matches.

Signal-processing math is great at question 1 and mediocre at question 2. Large multimodal models like Gemini are great at question 2 and mediocre at question 1.

Remixatron V4 splits the work right down that line. A compiled Rust server runs a local neural network (**BeatThis**) to lock onto every beat and bar line, then hands that exact bar table plus a compact listening copy of the song to **Gemini** to label the musical sections. Every connected browser then runs a fast local audio check, builds the jump graph, plays sample-accurate crossfades with Web Audio, and draws the circular visualizer.

![Remixatron V4 architecture pipeline](docs/images/architecture-pipeline.jpg)

Because heavy analysis runs once on the server and playback runs inside each browser, one small server on a home computer can serve laptops, phones, and TVs at the same time with almost no CPU load during playback.

## Map of the source tree

Every server module lives under `src/`, and every browser file lives under `web/` (compiled directly into the Rust binary via `rust-embed`).

### Server files (Rust)

| File | Responsibility |
| :--- | :--- |
| `build.rs` | Records a build timestamp (`REMIXATRON_BUILD_ID`) used as an HTTP `ETag` for embedded frontend assets. |
| `src/main.rs` | Parses CLI flags, loads ONNX Runtime before starting Tokio, wires the cache, library watcher, job manager, and HTTP server, and handles graceful shutdown. |
| `src/lib.rs` | Exposes server modules for unit and integration tests. |
| `src/api.rs` | Defines all Axum HTTP routes (`/api/*` and embedded static files), enforces same-origin CSRF checks on state-changing requests, streams uploads, and serves byte-range audio. |
| `src/jobs.rs` | Coordinates background analysis jobs, deduplicates concurrent submissions of the same track or URL, enforces queue caps, reports progress for polling, and runs cancellation cleanly. |
| `src/audio.rs` | Decodes audio with Symphonia, downmixes stereo to mono, resamples to 22,050 Hz with Rubato, reads ID3/MP4 tags and embedded cover art with Lofty, and picks browser-safe formats. |
| `src/downloader.rs` | Wraps `yt-dlp` and `ffmpeg` in process-group guards with hard timeouts, strips duplicate artist prefixes from video titles, downloads fresh ephemeral audio for URLs, and builds 64 kbps listening MP3s for Gemini. |
| `src/cache.rs` | Manages content-addressed disk storage (`<data_dir>/cache/<sha256>/`), atomic JSON writes, LRU cache eviction (pinning Favorites), `url_index.json`, and ephemeral URL audio cleanup. |
| `src/library.rs` | Scans `--music-dir` recursively without following symlinks and polls directory modification times so newly added songs show up automatically. |
| `src/beat_tracker/mod.rs` | Discovers ONNX model files and the ONNX Runtime shared library, initializes warm sessions, and wraps inference behind a mockable enum for tests. |
| `src/beat_tracker/mel.rs` | Runs `MelSpectrogram_Ultimate.onnx` to convert 22,050 Hz mono PCM into a 128-bin log-mel spectrogram at 50 frames per second. |
| `src/beat_tracker/inference.rs` | Runs `BeatThis_small0.onnx` in overlapping 30-second chunks to produce per-frame beat and downbeat logits. |
| `src/beat_tracker/post_processor.rs` | Picks discrete peaks from BeatThis logits, suppresses phantom double-beat ripples via adaptive logit-sorted NMS, and aligns every downbeat to its nearest surviving beat timestamp. |
| `src/beat_tracker/bars.rs` | Unifies mid-song 2x/0.5x tempo octave flips, heals isolated missing beats and short steady half-time dropout runs (with on-phase downbeat restoration), removes Beat-3 half-bar artifacts with a 4-state Viterbi DP, and formats the bar table for Gemini. |
| `src/gemini/mod.rs` | Owns the Backing-Bed prompt, both JSON schemas, listening audio preparation, retry handling, bar-index-to-second resolution, and per-song custom shader dispatch. |
| `src/gemini/shader.rs` | Builds custom WebGL2 GLSL ES 3.00 shader prompts from cached `analysis.json`, defines both shader JSON schemas, and enforces the tokenized static GLSL validator and GPU loop/array safety caps. |
| `src/gemini/agy.rs` | Generic structured-JSON runner for the local headless `agy` CLI (`gemini-4-neon-medium`), using `--file` for section mapping and `--sandbox` (no workspace directory) for text-only shader generation. |
| `src/gemini/rest.rs` | Generic structured-JSON runner for the Gemini REST v1beta fallback using `GEMINI_API_KEY` from the environment with `thinkingLevel: medium` (audio inline for section mapping, text-only for shaders). |

### Browser files (JavaScript, HTML, CSS)

| File | Responsibility |
| :--- | :--- |
| `web/index.html` | Two-state layout: centered Onboarding Card and Floating Stadium Player over the four-canvas visualization stage, plus PWA metadata. |
| `web/styles.css` | Self-contained Material Design 3 dark theme, safe-area phone padding, marquee scrolling, and popover layout. |
| `web/manifest.webmanifest` | Enables fullscreen home-screen PWA installation on Android Chrome. |
| `web/sw.js` | Minimal pass-through Service Worker required for PWA installation; never caches `/api/*` requests. |
| `web/js/main.js` | Top-level UI controller: handles uploads, URLs, Favorites, Library refreshes, 600 ms job polling, Safari autoplay guards, and the 60 FPS visual loop. |
| `web/js/remix-engine.js` | Pure, DOM-free music engine: acoustic FFT feature extraction, boundary snapping, fade-out detection, Rules A through E jump graph builder, and live playback policy. |
| `web/js/audio-player.js` | Web Audio playback engine: continuous segment scheduling, 15 ms equal-power crossfades, two-tier foreground/background lookahead, and live beat timeline snapshots. |
| `web/js/viz.js` | Four-layer canvas coordinator: dirty-only static ring + 720-bar waveform + faint all-jump web, 60 FPS cursor + active arcs + jump flashes + countdown + section pill, click hit-testing, and Lava Lamp physics. |
| `web/js/mood-shader.js` | WebGL2 three-octave Simplex-noise Fog shader (with automatic Canvas 2D fallback) plus the host template, line-adjusted compiler, and context-loss circuit breaker for per-song **AI Visual** shaders. |
| `web/js/mist.js` | Soft blooming radial cloud bursts spawned on every beat for Mist mode. |
| `web/js/timer-worker.js` | Dedicated Web Worker firing 50 ms scheduler ticks so background tabs do not throttle audio lookahead. |

## Audio ingestion, hashing, and ephemeral URL storage

Every song entering Remixatron is identified by a 64-character lowercase SHA-256 hash of its raw audio bytes. Content hashing gives two immediate benefits: uploading the same MP3 twice never duplicates work, and Favorites point to an immutable track ID instead of fragile file paths.

Uploads stream straight to a temporary directory inside `<data_dir>/tmp` while computing SHA-256 on the fly (`src/api.rs::handle_upload_track`). A 100 MB size cap and a 2-upload concurrency semaphore keep large files from exhausting disk or memory.

Web links follow a stricter copyright and storage rule. When a user pastes a URL, `src/jobs.rs::run_url_job` checks `url_index.json` for a canonicalized URL match first:

- **First time seeing a URL -** `yt-dlp` downloads the audio into a temporary folder, Remixatron hashes it, runs BeatThis and Gemini, saves `analysis.json` and cover art under `cache/<track_id>/`, and records `ephemeral_audio: true` in `analysis.json`.
- **Replaying a known URL or URL Favorite -** Remixatron sees that `analysis.json` is already on disk, calls `download_audio_only` to fetch fresh audio in a few seconds, skips BeatThis and Gemini, and serves the track right away.
- **Automatic cleanup -** URL audio is moved into `<data_dir>/tmp/ephemeral/<track_id>.<ext>` rather than `cache/`. A background sweeper removes ephemeral audio files older than 2 minutes every 30 seconds, and the entire `tmp/ephemeral/` folder is wiped on server startup and shutdown.

For analysis, `src/audio.rs::decode_audio_for_analysis` decodes the track with Symphonia, averages stereo channels down to mono, enforces `--max-duration-sec` (default 20 minutes), and resamples the waveform to exactly **22,050 Hz** using Rubato's `FftFixedIn` resampler. If an uploaded file uses a format browsers handle poorly (like AIFF or ALAC) or is an uncompressed WAV/FLAC larger than 25 MB, `ffmpeg` transcodes the playback copy to 192 kbps AAC `.m4a` so mobile browsers download and decode it quickly.

## Beat tracking with BeatThis

A song's beat grid is the ruler every later step depends on. Remixatron runs two ONNX models natively in Rust via the `ort` crate, keeping both sessions warm in memory inside a mutex so consecutive songs pay zero model-loading cost.

### Spectrogram and chunked neural inference

First, `src/beat_tracker/mel.rs` passes the 22,050 Hz mono PCM array into `MelSpectrogram_Ultimate.onnx`. The model returns a 3D tensor of shape `(1, T, 128)` - 128 log-mel frequency bands sampled at **50 frames per second** (one frame every 20 milliseconds). A 3-minute song produces 9,000 frames.

Next, `src/beat_tracker/inference.rs` feeds that spectrogram into `BeatThis_small0.onnx`. Because the transformer expects fixed **1,500-frame** (30-second) chunks, the runner slides overlapping windows across the track:

- **Border stripping -** Neural sequence models lose accuracy right at the start and end of a window where they cannot see neighboring beats. Remixatron discards **6 frames** (120 ms) on each side of every 1,500-frame window, advancing by `1,500 - 12 = 1,488` valid frames per step.
- **Tail alignment and reverse pass -** The final window is aligned flush with the end of the track to avoid tiny padded slivers. Windows are processed in reverse order so earlier chunks overwrite overlapping regions of later chunks, matching the BeatThis reference `keep_first` behavior.

The output is two flat arrays of length `T`: `beat_logits` and `downbeat_logits`. Positive values mean the network thinks a beat (or Bar Beat 1) occurred on that 20 ms frame.

### Peak picking and phantom double-beat suppression

`src/beat_tracker/post_processor.rs` turns continuous frame logits into discrete timestamps in seconds. A frame `i` is kept as a raw peak if its logit is strictly greater than `0.0` and at least as large as every neighbor in the 7-frame window `[i - 3, i + 3]` (`+/- 60 ms`), with adjacent plateaus merged via `deduplicate_peaks(..., 1)`.

On dense percussion or syncopated transients, a weak marginal ripple (`logit ~ +0.06..+0.15`) sitting 80 to 180 ms ahead of a real beat (`logit ~ +3.5..+4.8`) can still survive the 7-frame window. Before downbeats are snapped, `suppress_phantom_beats` computes an asymmetric local refractory radius for each peak in exact integer 50-FPS frames (`max(7, round(0.45 * min(left_med, right_med)))`, taking the faster side over up to 8 valid rhythmic intervals in `[7, 75]` frames so silences and slow-to-fast tempo changes never drop real beats), then runs logit-sorted greedy non-maximum suppression. Each surviving frame index is divided by `50.0` and rounded to 4 decimal places. Finally, every downbeat timestamp is snapped to its nearest surviving beat timestamp so downbeats are always a strict subset of beats and any downbeat pulled toward a dropped phantom snaps cleanly onto the true beat.

### Fixing mid-song tempo octave flips

Sometimes a song changes energy halfway through - for example, a sparse half-time verse followed by a driving full-band chorus. BeatThis occasionally tracks the first half in double-time (say 184 BPM, counting eighth notes) and the second half at the natural pulse (92 BPM, counting quarter notes).

If left untouched, those two halves have a 2:1 tempo ratio. Gemini's bar numbers would count twice as fast in the first half, and the 15% tempo guard would refuse to let Verse 1 jump to Verse 2.

`src/beat_tracker/bars.rs::unify_tempo_octave_flips` detects and repairs this automatically:

1. It smooths each beat's local interval over a centered 8-beat window so 20 ms frame quantization jitter does not split steady runs.
2. It checks whether a fast regime (`>= 150 BPM`) and a natural regime (`65..135 BPM`) each cover at least 15% of the track and have a median interval ratio between `1.92` and `2.08`. Songs without a clear 2:1 split pass through untouched.
3. For every contiguous fast run of at least 8 beats, it thins the beats 2:1 (keeping every second beat), choosing even or odd parity to preserve the most raw downbeats.
4. It measures the slow region's dominant 4/4 downbeat phase (`beat_index % 4`) and thins fast-run downbeats 2:1 using whichever parity matches that slow phase. The entire song now shares one steady BPM and one consistent bar grid.

### Healing isolated dropped beats and short half-time runs

`src/beat_tracker/bars.rs::condition_beat_grid` runs `heal_missing_octave_beats` right after `unify_tempo_octave_flips` to repair tracks where BeatThis drops individual beats (for example, a cappella passages dropping 1 beat per bar) or dips into a brief half-time run covering less than the 15% duration floor.

On tracks whose valid intervals (`0.18..1.50 s`) sit solidly on the octave grid (`>= 50%` within `+/- 20%` of the dominant pulse `dom_dt` and `>= 80%` on `1x` or `2x`), maximal contiguous runs of `~2.0x` gaps (`<= 2.20 s`) are healed all-or-nothing:

- **Interior runs (`1..=16` gaps, bracketed by steady beats on both sides) -** Inserts exact 4-decimal midpoints for every gap in the run. Isolated gaps sitting right on the end of an already-complete bar are skipped so bar-end fermatas do not become 5-beat bars, and `3x+` multi-beat pauses are never filled.
- **Trailing half-time endings (`3..=12` gaps reaching the track end) -** Heals only when immediately adjacent to the steady groove, tightly locked within `[1.80, 2.20] * ref_dt`, with coefficient of variation `< 0.05` and no slowing trend (blocking ritardandos and isolated ending pauses).
- **Explicit on-phase downbeat restoration -** Whenever the track has a clean `4/4` or `3/4` meter and a healed span between raw downbeats becomes a contiguous multiple of that bar length (with no intervening silence or `3x+` gap), any missed on-phase Beat 1 inside the span (or trailing healed run) is restored directly before bar-table construction.

### Cleaning spurious Beat-3 downbeats with Viterbi DP

On funky or heavily syncopated 4/4 tracks with loud snare backbeats, BeatThis sometimes marks Beat 3 as an extra downbeat or briefly flips its downbeat phase to Beat 3 for two or three bars. That splits 4-beat bars into fake 2-beat half-bars and breaks bar counting.

`src/beat_tracker/bars.rs::normalize_four_four_downbeats` (also mirrored in `web/js/remix-engine.js`) repairs this using a **4-state Viterbi dynamic program**. Before engaging, a 5-part meter guard checks that the song is in 4/4 time with short-bar artifacts:

- At least 4 full 4-beat bars exist, and 4-beat bars outnumber 3-beat bars by at least 2 to 1 (protecting 3/4 waltzes).
- At least one 1-beat or 2-beat half-bar artifact exists (so already-clean 4/4 tracks pass through untouched).
- Combined 4-beat and 2-beat gaps make up at least 70% of all bar gaps, and 4-beat gaps alone make up at least 25% (protecting true 2/4 marches and 5/4 songs).

When the guard passes, the song is split into contiguous non-silence segments whenever a gap between beats exceeds `2.5 s`. On each beat `i`, the Viterbi DP tracks four possible active 4/4 phases `p in {0, 1, 2, 3}` (meaning "Beat 1 currently lands wherever `i % 4 == p`"):

- **Emission cost on a raw downbeat -** `0.0` if `i % 4 == p` (exact match), `1.0` if `(i - p) % 4 == 2` (likely a Beat-3 backbeat artifact), or `1.6` if off by 1 or 3 beats.
- **Emission cost on a non-downbeat -** `0.65` if `i % 4 == p` (small penalty for a missed Beat 1), or `0.0` otherwise.
- **Transition cost between beats -** `0.0` to stay on the same phase or cross a > 2.5 s silence gap, and `8.0` to switch phase mid-segment.

Look at how those numbers behave with a concrete example. Suppose a drummer hits a loud snare on Beat 3 for 3 bars in a row. Staying on the true Beat-1 phase pays `3 x (1.0 + 0.65) = 4.95`, which is much cheaper than paying `8.0` to switch phase (and `8.0` to switch back). By contrast, if the song inserts a real 2/4 turnaround bar and stays on the new phase for 6+ bars, switching once (`8.0`) beats paying `6 x 1.65 = 9.9` forever. After backtracking the lowest-cost phase path, any missing on-phase Beat 1 bracketed within 4 beats of a raw downbeat in the same segment is healed back in.

Finally, `build_downbeat_bar_table` turns the cleaned downbeats into a compact bar timeline (8 space-separated bars per line) that looks like this:

```text
B0=0.42s(92bpm) B1=3.04s B2=5.65s B3=8.26s B4=10.87s B5=13.48s B6=16.09s B7=18.70s
```

Bars whose beat count is not 4 get tagged (for example `(2b)`), and local tempo changes get tagged every 8th bar or whenever BPM shifts by more than 12%.

## Semantic section mapping with Gemini

With exact bar lines already solved by BeatThis, Gemini only has to do what it is uniquely good at: listen to the music and tell us which bars belong to each musical section.

### Preparing the audio and prompt

Before calling Gemini, `src/gemini/mod.rs::prepare_listening_audio` checks the audio file format and size. Compact MP3, M4A, or OGG files under 12 MB go straight through. Larger files or uncompressed WAV/FLAC files are compressed by `ffmpeg` into a temporary **64 kbps mono 22,050 Hz MP3** (around 1.5 MB for a 3-minute song, staying well under Gemini's 14 MB inline ceiling).

The prompt (`build_backing_bed_prompt`) embeds the BeatThis bar table and gives Gemini strict musical rules, without ever interpolating untrusted song titles or artist names from downloaded files (preventing prompt injection):

- **Timestamp-locked bar alignment -** Gemini is instructed never to add "+8 bars" in its head across a song, because a single 3-bar interlude would shift every later chorus off by a bar. Instead, it listens for the exact second Beat 1 of a new section lands and looks up that timestamp in the bar table.
- **Backing-bed grouping (`sectionType` and `harmonicGroup`) -** Every section gets a human display label (like `"Horn Riff Intro"` or `"Flute Solo"`) plus a shared backing-bed ID without occurrence numbers (like `"horn_riff_bed"`). If an intro horn riff and a later flute solo ride the exact same backing groove, Gemini gives both the same `harmonicGroup` so Remixatron can jump freely between them. Sung verses and sung choruses still keep distinct bed IDs (`verse_bed` vs `chorus_bed`) so playback never jumps mid-lyric from a verse into the middle of a chorus hook.
- **Beat-1 downbeat rule -** Pickup words sung on Beat 4 of the previous bar (anacrusis, such as *"In the"* before *"MORN-ing"*) belong to the end of the previous bar; `startBar` must land on the musical chord and drum downbeat. Gemini also quotes the exact lyric or instrument hit in `startCue` to keep itself honest.
- **Cyclic vamps vs linear progressions -** Short repeating 2- or 4-bar instrumental grooves set `isCyclicVamp: true`, while evolving 8- or 12-bar vocal progressions set `isCyclicVamp: false`.
- **Transitions and safety flags -** `jumpTo` lists compatible section IDs that sound natural to enter on Beat 1 after the current section ends. `noJumpOut` and `noJumpIn` protect bare count-ins, free-time intros, drumless stops, and final fade-outs.

### Dual backends and validation

`src/gemini/agy.rs` runs the local `agy` CLI with `--model gemini-4-neon-medium` and a strict lowercase JSON Schema (`--json-schema`), passing the listening audio via `--file`. When running with the `GEMINI_API_KEY` fallback, `src/gemini/rest.rs` posts inline base64 audio to the Gemini `v1beta` `generateContent` endpoint using `gemini-4-neon`, `thinkingLevel: medium`, and an uppercase OpenAPI `responseSchema`.

Whichever backend runs, `validate_and_resolve_sections` verifies that bar indices are valid integers within `0..=bars.len()`, sorts sections, resolves `startBar` and `endBar` into exact seconds from the BeatThis bar table, and retries once automatically if the model returns malformed JSON or invalid ranges. The resulting `analysis.json` (schema version `4`) holds beats, downbeats, bars, and resolved sections. Users can also trigger a full BeatThis + Gemini refresh on any playing track via `POST /api/tracks/:track_id/reanalyze`, which re-tracks beats, re-maps sections, and hot-swaps the updated beat and section map live without interrupting audio playback.

## Browser-side acoustic analysis and boundary snapping

When a browser loads a ready track, `web/js/main.js` fetches `/analysis` and `/audio` in parallel, decodes the audio into PCM samples via `AudioContext.decodeAudioData`, and runs `snapSectionsToDownbeats` in `web/js/remix-engine.js`.

Even strong multimodal models occasionally place a repeating verse or chorus 1 bar early or late, or label two sections with the same bed when one is much quieter or plays different chords. Rather than re-running heavy server DSP, the browser computes lightweight acoustic fingerprints directly from the decoded mono waveform in roughly 15 milliseconds.

### Per-beat chroma, timbre, and mood features

`computeBeatAcousticFeatures` decimates the decoded audio using integer boxcar averaging toward **22,050 Hz** (so 44.1 kHz and 48 kHz tracks match the same ~10.8 Hz FFT bin resolution without aliasing). For each beat, it samples two interior 2,048-sample Hann-windowed windows centered at **25%** and **65%** into the beat. Skipping the first few milliseconds avoids sharp drum-hit transients that would otherwise blur pitch measurements.

An in-place radix-2 Cooley-Tukey FFT (`fftRadix2InPlace`) converts each window into power bins and extracts five features per beat:

- **12-bin Chroma (harmony) -** Accumulates spectral power from 65 Hz to 2,000 Hz into the 12 musical pitch classes (`C, C#, D, ..., B`) using `midi = round(69 + 12 * log2(freq / 440))`, then L2-normalizes the vector. Two beats playing a G major chord point in nearly the same 12D direction regardless of volume.
- **8-band Log-Timbre (instrumentation/texture) -** Splits 60 Hz to 8,000 Hz into 8 logarithmically spaced frequency bands, applies `log1p(meanPower)` per band, and L2-normalizes the vector. This separates a quiet acoustic guitar from a full brass section.
- **RMS loudness -** Root-mean-square amplitude across the beat, used to veto jarring quiet-to-loud jumps and detect ending fade-outs.
- **Normalized energy and spectral centroid -** Scaled to `[0, 1]` across the track so the Fog, Mist, and Lava Lamp visualizers pulse with the music without extra DSP work.

To compare two musical spans of length `L` beats starting at `beatA` and `beatB`, `computeSpanSimilarity` averages the per-beat cosine similarity across all `L` pairs and combines harmony and texture:

```text
combined = 0.60 * chromaCosine + 0.40 * timbreCosine
```

As a concrete example, two identical full-band choruses aligned on Beat 1 typically score around `0.70` to `0.85`. Shift the second chorus by 1 bar so chord changes no longer line up, and chroma drops steeply - pulling `combined` down toward `0.30` to `0.40`.

### Acoustic boundary refinement

Before building any jump edges, `refineSectionBoundariesWithAudio` scans every repeating linear section (`>= 16` beats, `isCyclicVamp === false`) against earlier anchored twins at bar shifts `-2, -1, 0, +1, +2`.

A section boundary only snaps to a shifted bar when the evidence is decisive:

- The shifted alignment must achieve `combined >= 0.56` and `chroma >= 0.54`.
- It must beat the 0-shift alignment by at least `+0.14` in both `combined` and `chroma`.

Cyclic vamps are deliberately excluded so short 2- or 4-bar loops never slide onto neighboring repeats. In Phase 2, if an un-anchored section (like a Bridge) sits between two sections that both shifted by the exact same amount (say `-1` bar) at the same tempo, it inherits that `-1` shift so no bar gets squeezed or stretched. Updating the snapped boundaries before graph construction means jump edges, outer ring colors, and the active section label pill all agree on the true Beat 1 downbeat.

### Fade-out detection

`detectFadeOutTime` prevents the remix from drifting into a quiet fade-out tail. On songs at least 60 seconds long with more than 32 beats, it computes the median beat RMS and sets a quiet floor at `max(0.4 * medianRms, 0.05)`. It then walks backward from the last beat to find the last loud beat, marking everything past that timestamp off-limits for jump targets.

## Building the jump graph

`buildJumpGraph` in `web/js/remix-engine.js` builds the directed list of safe jumps (`beat.jumps`) for every beat in the song. Every single candidate edge must first pass `addEdge`, which enforces five universal safety rails:

1. **Minimum distance -** Source and destination beats must be at least 8 beats apart so playback never stutters in tiny 1-bar loops.
2. **Fade-out horizon -** Neither beat may sit past the detected fade-out timestamp.
3. **Section protection -** The source section cannot have `noJumpOut`, and the destination section cannot have `noJumpIn`.
4. **Tempo compatibility -** Section median tempos must be within 15% (`maxBpm / minBpm <= 1.15`).
5. **Strict downbeat parity -** If the next sequential beat `src + 1` is a downbeat (Beat 1), the jump target must also be a downbeat; if `src + 1` is a non-downbeat, the target must be a non-downbeat.

Before creating edges, `buildJumpGraph` also self-calibrates on the current song by computing the median acoustic similarity between unrelated sections (`unrelatedMedian`) and checking whether the track has high-harmony twins (`chroma >= 0.55`). That lets acoustic thresholds adapt automatically to sparse hip-hop tracks, dense rock tracks, and jazz tracks alike.

### Guarded twin jumps (Rule A, Strict and Loose modes)

Rule A is the backbone of Remixatron. Take two sections sharing the same backing bed (`harmonicGroup`) - say Verse 1 (beats 40..71) and Verse 2 (beats 120..151). When both align cleanly, Rule A links beat `k` of Verse 1 to beat `k + 1` of Verse 2, and symmetrically links beat `k` of Verse 2 to beat `k + 1` of Verse 1.

Notice the `+ 1` offset. If playback finishes beat 52 (the 13th beat of Verse 1), jumping to beat 133 (the 14th beat of Verse 2) means the music continues right onto Beat 14 without repeating Beat 13 or skipping a beat.

Before accepting a twin pair, Rule A applies six acoustic guards:

- **Loudness guard -** Rejects pairs whose mean RMS loudness differs by more than `2.5x`, preventing a quiet breakdown chorus from slamming into a loud final chorus.
- **Drift auto-heal -** Scans `+/- 1..4` downbeat bar shifts (keeping spans strictly disjoint) and shifts alignment if a nearby downbeat beats 0-shift by at least `+0.12` combined and `+0.15` chroma (with floor `0.60` combined and `0.55` chroma).
- **Unequal-length alignment -** When two twin sections have different lengths (for example a 7-bar intro riff and a 4-bar groove), scans all internal downbeat offsets inside the longer section.
- **Chord-mismatch veto with local-peak protection -** Vetoes mis-paired halves of a 16-bar chord progression whose chroma is weak and whose 0-shift score is not a local peak over `+/- 1..2` bars. Sparse rap verses (which peak at 0-shift) and solos over the same backing bed (low timbre, moderate chroma `>= 0.32`) are explicitly preserved.
- **Diverging prefix trim -** If two unequal-length twins diverge over their full span (`combined < 0.42`) while their opening 4 bars match strongly (`chroma >= 0.58`, `+0.14` gain), trims the twin link to those opening 4 bars.
- **Multi-match recovery -** If Gemini merged two back-to-back verses into one 20-bar block while a later verse is 8 bars long, recovers every non-overlapping strong 8-bar sub-match inside the merged block and links them together.

When the user chooses **Strict** in the Settings popover, only Rule A runs.

### Guarded 4-bar cyclic vamp loops (Rule B, Loose mode)

In **Loose** mode, Rule B collects complete 4-bar phrases inside every section marked `isCyclicVamp: true`, grouped by `harmonicGroup`. From the final beat of one 4-bar phrase, it adds a jump to Beat 1 of any other compatible 4-bar phrase at least 12 beats away. Each pair must stay within a `2.2x` loudness ratio and clear the similarity floor (`max(0.45, unrelatedMedian)`, or `chroma >= 0.36` between two distinct solo sections over the same bed).

### Clean section-end transitions (Rule C, Loose mode)

Also in **Loose** mode, Rule C checks the final beat of each section (requiring a clean bar end) and links it to Beat 1 of every compatible section in Gemini's `jumpTo` list. It skips the trivial sequential next beat and enforces the `2.5x` loudness guard. This connects otherwise isolated sections, such as a Bridge leading back into Chorus 1, into one continuous musical graph.

### Meter-safe fallback (Rule D)

If Rules A, B, and C produce zero edges, Rule D adds a meter-safe fallback. It links Beat 4 (any beat right before a downbeat) to Beat 1 on matching 4-bar phrase positions (`barIndex % 4`) at least 4 bars apart.

### Trap-island prevention via reverse reachability (Rule E)

Imagine a song that plays normally at 92 BPM for two minutes, then shifts into a double-time 180 BPM rock outro for the final 45 seconds. The outro might have jumps inside itself, so it looks connected at first glance - yet because of the 15% tempo rule, no edge can ever jump back from 180 BPM to 92 BPM. Once playback wanders into that outro, the remix would be trapped there forever.

Rule E eliminates trap islands mathematically using a **reverse breadth-first search (BFS)**:

1. It finds `maxPlayableIdx`, the last beat before the fade-out horizon, and defines the main body as the first 55% of playable beats (`0..returnCutoff`).
2. It builds a reverse adjacency graph containing every backward sequential step (`u + 1 -> u`) and every reversed jump edge (`v -> u`) inside `0..maxPlayableIdx`.
3. Starting from every beat in `0..returnCutoff`, it runs BFS backward through that reverse graph to mark `canReturn[b] = 1` for every beat `b` that still has a path back to the first half of the song.
4. Walking backward from `maxPlayableIdx`, it sets `loopGuardBeatIndex` to the last beat that has an outgoing jump strictly backward (`dst < i`) into a `canReturn` beat.
5. Finally, it prunes every jump edge that would carry a reachable beat into an unreachable dead-end tail.

The result is a mathematical guarantee: playback can never wander into a dead-end outro, fade-out, or isolated tempo island, and when it reaches `loopGuardBeatIndex`, it always has a clean musical escape backward.

## Live playback policy and Web Audio scheduling

Once the graph is built, `stepJukeboxPolicy` (`web/js/remix-engine.js`) decides what happens at each beat boundary, and `RemixAudioPlayer` (`web/js/audio-player.js`) renders the audio on the Web Audio clock.

### Musical phrase countdown and recency ranking

Rather than flipping a coin on every beat (which sounds choppy and random), Remixatron plays full musical phrases before looking for a jump.

The **Remix Variety** setting maps to three phrase ladders (`buildPhrasePool`):

| Setting | Internal value | Phrase lengths (beats in 4/4) |
| :--- | :--- | :--- |
| **Infrequent** | `0.15` | `32, 48, 64, 72, 96` (capped by tempo) |
| **Balanced** | `0.35` | `16, 24, 32, 48, 64, 72, 96, 128` (capped by tempo) |
| **Often** | `0.75` | `8, 12, 16, 24` |

Faster songs get longer beat caps (`round((bpm / 120) * 48)`), 3/4 waltzes scale phrase lengths by `0.75`, and `rollNextPhraseLength` aligns every phrase countdown so it lands cleanly on the end of a bar (Beat 4 in 4/4, Beat 3 in 3/4).

When the phrase countdown reaches zero, `selectRankedCandidate` scores every jump target on the current beat against a bounded FIFO `playHistory` (holding the last `songLength` played beats):

- **Recency filter -** A target played within the most recent **25%** of the song length is skipped so the remix never ping-pongs back and forth between the same two choruses.
- **Ranking -** Among fresh candidates, the beat played longest ago (or never played at all) wins; ties break in favor of the farthest jump distance in the song.
- **Sparsity-aware Soft Panic -** If a track has sparse jump opportunities and playback goes too long without jumping (`maxBeatsBetweenJumps`, scaled between 10% and 20% of song length based on average edges per beat), the recency filter relaxes from 25% down to **5%** until a jump fires.
- **Loop guard priority -** Reaching `loopGuardBeatIndex` always forces a backward jump (cascading 25% -> 5% -> unfiltered -> Smart Loop fallback) so the song plays forever.

### Sample-accurate continuous playback and equal-power crossfades

A naive browser jukebox schedules one tiny audio snippet per beat, which produces clicks and timing drift between beats. `RemixAudioPlayer` does the opposite:

- **Zero splices on sequential beats -** When a song starts (or after a jump), the player starts one continuous `AudioBufferSourceNode` playing forward from that offset. As long as `stepJukeboxPolicy` picks the next sequential beat, the scheduler touches nothing - the audio streams straight out of the hardware audio buffer with zero gaps.
- **15 ms equal-power crossfades on jumps -** When a jump or manual ring click occurs at exact AudioContext timestamp `boundaryTime`, the outgoing voice applies a precomputed 16-point cosine fade-out curve while a brand-new `AudioBufferSourceNode` starts at the destination beat's exact timestamp with a 16-point sine fade-in curve (clamped to `15 ms`). Because `sin^2(t) + cos^2(t) = 1`, total perceived power stays constant across the splice with zero click and zero volume dip.
- **Background-tab survival -** Browsers throttle `setInterval` to 1 Hz in hidden tabs. `RemixAudioPlayer` drives its 50 ms scheduler ticks from a dedicated Web Worker (`web/js/timer-worker.js`) and uses a two-tier lookahead horizon: **0.25 seconds** when the tab is visible (keeping manual ring clicks responsive) and **1.5 seconds** when hidden (pre-filling immediately on `visibilitychange`). If an OS still pauses timers long enough to miss a beat, a catch-up guard fast-forwards policy history to the live audible beat.
- **Audible-clock UI sync -** Because audio events are scheduled ahead of time, `audio-player.js` maintains two small timestamped timelines (`segmentTimeline_` and `seqTimeline_`). When the 60 FPS UI loop calls `getSnapshot()`, it looks up which segment and countdown checkpoint are audible at `audioCtx.currentTime` right now, keeping the visual cursor, countdown ring, and 900 ms jump flash locked to the speakers.

## Ambient visualizer architecture

`web/js/viz.js` splits rendering across four stacked HTML5 `<canvas>` layers so high-DPI phones and laptops stay smooth at 60 FPS without draining battery:

1. **`#bg-shader` (z-index 0, 0.5x DPR) -** Driven by `MoodShader` (`web/js/mood-shader.js`) at 30 FPS when **Fog** or **AI Visual** mode is active. In **Fog** mode, its WebGL2 fragment shader evaluates 3-octave domain-warped Simplex noise (`fbm`) driven by smoothed beat energy, spectral centroid, current section color, and a decaying section-change/jump pulse (falling back transparently to a 5-bank Canvas 2D renderer if WebGL2 is unavailable). In **AI Visual** mode, it compiles and runs the track's bespoke Gemini-authored WebGL2 shader inside the same context, falling back smoothly to Fog while a brand-new shader is being generated.
2. **`#lava-lamp` (z-index 0, 1x DPR) -** Hosts **Mist** (`web/js/mist.js`, spawning a soft expanding cloud on each beat) and **Lava Lamp** (spawning glowing buoyant blobs every 4 beats with sine-wave horizontal wobble and breathing radii). Both `#bg-shader` and `#lava-lamp` pause whenever mode is `None` or `document.hidden` is true.
3. **`#jukebox-canvas` (z-index 1, up to 2x DPR, dirty-only) -** Redraws only when a song loads, the window resizes, or playback enters a new section. It caches three expensive passes onto one bitmap: the faint ambient jump web (deduplicated undirected arcs with opacity scaled smoothly as `clamp(32 / edges, 0.06, 0.20)`), the 720-bar inner RMS waveform ring (`computeWaveformEnvelope`), and the 3-pass neon glow outer segment arcs.
4. **`#sync-overlay` (z-index 2, up to 2x DPR, 60 FPS) -** Draws only the moving elements each frame: bold two-pass candidate jump arcs from the active beat, 900 ms fading white flashes synced to each jump's exact `atCtxTime`, the beat-interpolated glowing white cursor, the center branch countdown ring, and the active Gemini section label pill. It also handles pointer hover and click-to-jump hit testing (`computeRingHitBeat`), accepting taps within `[max(8, radius - 36), radius + 24]` CSS pixels so finger taps on phones feel effortless.

### Per-song custom AI WebGL2 shaders (`AI Visual`)

Shortly after a song begins playing (3-second debounce), the browser quietly sends a background `POST /api/tracks/:track_id/shader` (`{force: false, prefetch: true}`) so 3 contrasting visual presets are ready before the listener even opens Settings. If the listener selects **AI Visual** while prefetch is still running, the UI joins that same in-flight promise seamlessly while showing Fog immediately:

- **Three contrasting presets in one call -** The server reads the song's already-cached `analysis.json` (tempo, duration, sanitized title/artist, and up to 16 musical sections) and asks Gemini for 3 visually distinct ~30-to-50-line GLSL ES 3.00 `vec3 renderScene(vec2 uv)` bodies (organic/atmospheric, geometric/architectural, and kinetic light/particles) stored together in `<data_dir>/cache/<track_id>/shader.json` (schema version `2`). Both local tracks and URL tracks whose ephemeral audio expired work identically.
- **Sandboxed execution and partial-batch validation -** In `agy` mode, text-only shader generation runs with `--sandbox` and no `--add-dir` workspace directory. `src/gemini/shader.rs::validate_shader_set` validates each variant independently (blocking `#` preprocessor directives, `\` continuations, `while`/`do` loops, texture/sampler/atomic/qualifier tokens, host helper redefinitions, and GPU TDR loop/array excesses). If at least 1 variant survives static validation, the valid subset is saved right away without wasting a retry.
- **Gentle downbeat breathing, host template, and per-variant repair -** On the browser, `web/js/viz.js` drives `u_beatPulse` with a smoothed, low-amplitude (`0.0..0.42`) sinusoidal breath triggered only on bar downbeats (Beat 1) so high-BPM tracks never strobe. `web/js/mood-shader.js` wraps each `renderScene(uv)` with seven uniforms (`u_resolution`, `u_time`, `u_beatPulse`, `u_energy`, `u_brightness`, `u_sectionColor`, `u_jumpPulse`), five helpers (`rot2d`, `hash21`, `noise2d`, `fbm`, `hsv2rgb`), NaN/Inf sanitization, and a centered dark vignette (`centerDip`). Clicking preset pills `1`, `2`, or `3` swaps compiled programs locally in `< 10 ms`. If a variant fails WebGL2 compilation, the browser sends at most one `{repair_index, repair_error}` follow-up (server-capped at `repair_attempts < 1` per preset) and rolls back or falls back to sibling presets if still broken. If a GPU driver resets the WebGL context during custom rendering, a `webglcontextlost` circuit breaker clears the custom program and switches back to Fog.
- **Coordinated concurrency and priority -** `JobManager` serializes live generation behind `shader_sem` (`Semaphore(1)`), fails fast (`429 SHADER_BUSY`) on background `prefetch: true` calls whenever song analysis (`analysis_sem`) or another shader request is active, enforces a 6-request queue cap and a 5-second per-track cooldown on `{force: true}` **New Set** re-rolls, and cancels the child process cleanly if the browser aborts the request.

## Storage layout, security, and testing

All persistent server state lives in `--data-dir` (defaulting to the OS local application data folder, such as `~/.local/share/remixatron-v4` on Linux or `~/Library/Application Support/remixatron-v4` on macOS):

```text
<data_dir>/
  cache/
    <sha256>/
      analysis.json   # Beats, bars, Gemini sections
      shader.json     # Optional custom AI Visual shader
      audio.<ext>     # Local/library audio only
      art.<ext>       # Cover art or thumbnail
  tmp/
    ephemeral/        # URL audio (2m TTL, wiped exit)
  favorites.json      # Pinned user favorites
  url_index.json      # Canonical URL -> track_id map
```

A few defensive details worth knowing if you read or modify the server:

- **Safe JSON writes and cache eviction -** `favorites.json`, `url_index.json`, and `analysis.json` are written to temp files and atomically renamed under an async mutex so crashes never leave half-written JSON. When non-favorited cached tracks exceed `--max-cache-gb`, `evict_lru_if_over_budget` deletes the least recently accessed non-favorite directories first.
- **Local network safety -** Mutating `/api/*` routes enforce same-origin checks (`Origin` / `Sec-Fetch-Site`), `--music-dir` ignores symlinks and exposes opaque track IDs rather than raw filesystem paths, `yt-dlp` and `ffmpeg` run inside isolated process groups killed cleanly on timeout or cancellation, and the frontend builds every dynamic list with `textContent` and DOM APIs (zero `innerHTML`).

### Running the test suites

Both the Rust backend and the browser remix engine have fast, hermetic automated test suites that run offline without needing ONNX weights, `agy`, or network access:

```bash
# Rust unit tests, JS-vs-Rust bar table parity tests, and Axum API tests
cargo test

# Formatting, rustdoc, and Clippy lint checks
cargo fmt --check
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo clippy --all-targets -- -D warnings

# Browser remix engine, acoustic guard, policy, and audio player tests
node --test tests/web/remix-engine.test.mjs
```
