# Remixatron V4 User Guide

This guide walks through downloading Remixatron V4, starting the server on your computer, and using every part of the web player. If you want to read the code and learn how the beat tracker, Gemini mapping, and jump engine work under the hood, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

## What you need before you start

Remixatron V4 splits its work into two parts. A small server runs on one computer in your home, and any browser on your network connects to that server to play music.

- **A Google AI plan with Antigravity installed (target setup) -** Remixatron V4 is designed for users who subscribe to one of the Google AI plans and have the Antigravity CLI (`agy`) installed and signed in on the computer running the server. In this mode, Remixatron calls Gemini through your existing plan at no extra per-song cost.
- **Fallback option: a Gemini API key -** If you do not have Antigravity installed, you can create an API key in [Google AI Studio](https://aistudio.google.com/) and expose it in the `GEMINI_API_KEY` environment variable. Analyzing a new song costs only a few cents once, and the result is cached on disk so replays cost nothing.
- **Optional tools for web links and large files -** Installing `ffmpeg` lets Remixatron compress big lossless files (like WAV or FLAC) for Gemini and convert uncommon audio formats for browser playback. Installing `yt-dlp` enables pasting YouTube and other web links into the player.

## Downloading and installing

Pre-built native releases are published on the [GitHub Releases](https://github.com/drensin/Remixatron/releases) page for macOS, Windows, and Linux. Each release archive is self-contained and bundles the `remixatron-server` binary together with the `models/` folder and the `libs/` folder holding ONNX Runtime.

### macOS

1. Download the `.tar.gz` release archive for Apple Silicon (`aarch64`) or Intel (`x86_64`).
2. Double-click the archive in Finder (or run `tar -xzf remixatron-v4-macos-*.tar.gz` in Terminal) to extract the folder.
3. Keep the `remixatron-server` binary, the `models/` directory, and the `libs/` directory together in that same folder.
4. If macOS warns that the binary came from an unidentified developer, right-click `remixatron-server` and choose Open once, or allow it under System Settings -> Privacy & Security.

### Windows

1. Download the `.zip` release archive for Windows (`x86_64`).
2. Right-click the zip file and choose **Extract All** into a folder such as `C:\Remixatron`.
3. Keep `remixatron-server.exe`, `models\`, and `libs\` together in that folder.
4. If Windows Defender SmartScreen prompts on first launch, choose **More info** and then **Run anyway**.

### Linux

1. Download the `.tar.gz` release archive for Linux (`x86_64`).
2. Extract it with `tar -xzf remixatron-v4-linux-*.tar.gz`.
3. Keep `remixatron-server`, `models/`, and `libs/` in the same directory.

### Installing optional `ffmpeg` and `yt-dlp`

If you only drop MP3 or M4A files from your computer, you do not need any extra command-line tools. If you want to paste YouTube links or upload large WAV and FLAC files, install `ffmpeg` and `yt-dlp` using your system package manager:

- **macOS (Homebrew) -** `brew install ffmpeg yt-dlp`
- **Windows (winget) -** `winget install Gyan.FFmpeg yt-dlp.yt-dlp`
- **Ubuntu / Debian Linux -** `sudo apt install ffmpeg` and `pipx install yt-dlp` (avoid older distro `yt-dlp` packages, which break quickly when video sites change).

## Setting up Gemini

When `remixatron-server` starts, it checks for Gemini automatically in this order:

1. **Antigravity (`agy`) on your machine -** If `agy` is found in your `PATH` or `~/.local/bin`, Remixatron uses it automatically with `gemini-4-neon-medium`. Make sure you have signed in to Antigravity on that computer at least once.
2. **`GEMINI_API_KEY` environment variable -** If `agy` is not installed, Remixatron checks for `GEMINI_API_KEY` and calls the Gemini REST API directly with `gemini-4-neon` (medium thinking). Your API key stays strictly in server memory; it is never written to disk and never sent to any browser.

To run with an API key fallback on macOS or Linux:

```bash
export GEMINI_API_KEY="your-api-key-here"
./remixatron-server
```

On Windows PowerShell:

```powershell
$env:GEMINI_API_KEY = "your-api-key-here"
.\remixatron-server.exe
```

If neither `agy` nor `GEMINI_API_KEY` is found, the server still starts so you can play songs that are already cached on disk, and it prints a clear note when you try to analyze a brand-new song.

## Starting the server

Open a terminal inside the extracted Remixatron folder and run:

```bash
./remixatron-server
```

On Windows PowerShell, run `.\remixatron-server.exe`. You will see a short startup summary showing the active Gemini backend, the versions of `yt-dlp` and `ffmpeg` it found, and the listening URL:

```text
=== Remixatron V4 (gemini-app) ===
ONNX Runtime : ./libs/linux/libonnxruntime.so
ONNX Models  : ./models
Data Cache   : /home/you/.local/share/remixatron-v4
Gemini Mode  : agy (gemini-4-neon-medium)
Serving Remixatron V4 at http://0.0.0.0:3030/
```

Open `http://127.0.0.1:3030` in your browser to start playing right away. To expose a folder of MP3, M4A, FLAC, or WAV files in the web player's **Music Library** picker, pass `--music-dir`:

```bash
./remixatron-server --music-dir ~/Music
```

Remixatron watches that folder automatically. Whenever you drop a new audio file into your music folder, it appears in the Music Library dropdown without restarting the server.

### Command-line options

| Flag | Default | What it controls |
| :--- | :--- | :--- |
| `--host <ADDR>` | `0.0.0.0` | Network address to listen on. Use `127.0.0.1` to allow only the local machine. |
| `--port <PORT>` | `3030` | HTTP port for the web player and API. |
| `--music-dir <PATH>` | *(off)* | Read-only folder of local audio files shown in the Music Library picker. Symlinks are skipped for safety. |
| `--data-dir <PATH>` | OS app data (`remixatron-v4`) | Folder where cached beat/section maps, local audio cache, and `favorites.json` live. |
| `--models-dir <PATH>` | Auto-detected | Folder holding `MelSpectrogram_Ultimate.onnx` and `BeatThis_small0.onnx`. |
| `--ort-lib <PATH>` | Auto-detected | Explicit path to `libonnxruntime.so`, `libonnxruntime.dylib`, or `onnxruntime.dll`. |
| `--backend <MODE>` | `auto` | Choose `auto` (prefer `agy`, then `GEMINI_API_KEY`), `agy`, or `api`. |
| `--model <ID>` | `gemini-4-neon-medium` (`agy`) or `gemini-4-neon` (`api`) | Override the Gemini model ID (for example, `gemini-4-carbon` for lower-cost REST runs). |
| `--ytdlp-cookies <BROWSER>` | *(off)* | Use your signed-in browser (such as `chrome`, `firefox`, `safari`, or `edge`) when YouTube or another site asks you to sign in. |
| `--ytdlp-cookies-file <PATH>` | *(off)* | Advanced: point `yt-dlp` at a saved cookies text file instead of a local browser. Useful only on remote Linux servers or cloud VMs that do not have a desktop browser installed. Cannot be combined with `--ytdlp-cookies`. |
| `--max-cache-gb <GB>` | `10` | Maximum disk space (in GiB) kept for non-favorited cached tracks. Favorites are pinned and never evicted. |
| `--max-duration-sec <SEC>` | `1200` | Maximum allowed song length in seconds (default 20 minutes). |
| `--web-dir <PATH>` | *(embedded)* | Developer option to serve `web/` live from disk instead of the assets compiled into the binary. |

### Where the server looks for ONNX models and runtime

In a release archive, `models/` and `libs/` sit right next to `remixatron-server`, so everything works with zero flags. If you move files around or build from source, the server checks these locations in order:

- **Models (`MelSpectrogram_Ultimate.onnx` and `BeatThis_small0.onnx`) -** `--models-dir`, `REMIXATRON_MODELS_DIR`, `<binary_dir>/models`, `./models`, `../rust-app/src-tauri/models`, and `../rust-app`.
- **ONNX Runtime library -** `--ort-lib`, `ORT_DYLIB_PATH`, `<binary_dir>/libs/<os>/`, `<binary_dir>/`, `./libs/<os>/`, `../rust-app/src-tauri/libs/<os>/`, `../rust-app/`, `<models_dir>/`, standard system library paths, and the OS dynamic linker.

## Tour of the web interface

Remixatron uses a clean two-screen design. You start on the **Load a Track** card, and as soon as you pick a song, the card fades away and the circular jukebox ring fills the screen.

### Loading a track

![Load a Track onboarding card](docs/images/onboarding-card.png)

- **URL input box -** Paste any `http://` or `https://` audio or video link supported by `yt-dlp`, then press Enter or click **Start Remix**.
- **Drop an audio file or browse -** Click to choose an audio file (MP3, M4A, WAV, FLAC, OGG, Opus, or AAC up to 100 MB), or drag and drop a file anywhere onto the browser window at any time - even while another song is playing.
- **Favorites dropdown -** Appears once you have saved at least one favorite. Type in the search box to filter your list, click any song to play it, or click the `x` icon on a row to remove it. Removing a favorite shows a 5-second **Undo** bar at the bottom of the screen in case you clicked by mistake.
- **Music Library dropdown -** Appears when you start the server with `--music-dir`. Type to filter by title or artist, and click any track to start remixing.
- **Start Remix button -** Submits the URL typed into the top input box.

While a brand-new song is being analyzed, the floating player bar slides up at the bottom with a slim cyan progress line and plain status updates (downloading, tracking beats, mapping sections with Gemini, and preparing playback). Once finished, the track starts playing automatically.

### The circular ring visualizer

![Active Remixatron circular ring player](docs/images/player-ring.png)

Every part of the ring tells you what the remix engine is doing right now:

- **Outer colored ring -** Represents the whole song clockwise from 12 o'clock (start) all the way around to 12 o'clock (end). Each colored arc is a musical section mapped by Gemini. Sections that share the same backing groove (such as Verse 1 and Verse 2, or a Horn Intro and a Flute Solo over the same riff) share the same color. The currently playing section glows brightest.
- **Inner waveform ring -** Shows the loudness shape of the song in 720 radial bars right inside the colored ring. The active section lights up in bright white while the rest of the song stays softly dimmed.
- **Glowing white cursor -** Sweeps smoothly around the ring in real time on every beat.
- **Faint background web -** Displays every safe jump path Remixatron found across the entire song as delicate curved threads.
- **Bright glowing jump arcs -** Show the exact jump targets available from the beat playing right now. When a jump fires, a white flash pulses along that arc at the exact millisecond the audio crosses over.
- **Center branch countdown -** Counts down how many beats remain in the current musical phrase before Remixatron looks for its next jump. The ring shifts from blue to amber when four beats remain, and to magenta on the final beat.
- **Active section label -** Sits right underneath the countdown ring inside a dark pill so you can always see which part of the song is playing (for example, `Verse 2` or `Chorus 1`).
- **Click or tap to jump live -** Click or tap anywhere along the colored ring to jump straight to that beat on the fly with a smooth crossfade.

### The floating player bar

The pill-shaped bar at the bottom of the screen gives you playback and visual controls without cluttering the ring:

- **Album art and scrolling title -** Shows embedded cover art (or YouTube thumbnail) on the left. Long artist and song titles scroll smoothly like a ticker so nothing gets cut off.
- **Live section and tempo line -** Displays the current section name and live tempo right under the song title (for example, `Verse 2 • 93 BPM`).
- **Play / Pause button -** Pauses or resumes playback at the exact beat. On iPhone or iPad Safari, if the browser blocks automatic playback after a long analysis, this button highlights and prompts you to tap Play once.
- **Stop button -** Stops playback (or cancels an active analysis job) and returns to the **Load a Track** card.
- **Heart button -** Adds or removes the current track from your Favorites list.
- **Fullscreen button -** Expands the player to fill the entire screen, hiding browser tabs and address bars on laptops, tablets, and unfolded phones.
- **Settings gear -** Opens the Settings popover right above the player bar.

### Settings popover

![Settings popover with AI Visual background active](docs/images/settings-popover.png)

All three playback and visual settings take effect immediately without stopping the music and are saved **per song** in your browser's `localStorage` (never on the server, so each listener and device keeps its own per-song tweaks and settings from one song never carry over to the next):

- **Background -** Pick **None** (default - pure black, lowest battery use), **Fog** (slow-drifting audio-reactive color clouds), **Mist** (soft blooming bursts on each beat), **Lava Lamp** (glowing buoyant orbs spawned every four beats), or **AI Visual** (a set of 3 contrasting custom WebGL2 shaders written by Gemini specifically for the song's tempo, mood, and sections, breathing gently on bar downbeats so fast songs never strobe). Shortly after you start playing a song, Remixatron quietly pre-generates its 3 presets in the background so they are ready when you switch to **AI Visual**; if you click **AI Visual** before generation finishes, Fog plays smoothly behind the ring until the set arrives. When **AI Visual** is selected, numbered preset pills (**1**, **2**, **3**), the active visual's creative theme name, and a **New Set** button appear right underneath so you can flip looks instantly or roll 3 fresh options at any time. Your chosen preset is remembered per song in your browser.
- **Remix Style -** **Loose** (default) allows matching-section jumps, 4-bar groove loops inside instrumental vamps, and clean section-end transitions so the song weaves freely between parts. **Strict** restricts jumps to exact twin beats between matching musical sections (for example, Beat 13 of Verse 1 jumping only to Beat 14 of Verse 2).
- **Remix Variety -** Controls how long Remixatron stays in one stretch before jumping: **Infrequent** plays longer phrases, **Balanced** (default) mixes medium phrases, and **Often** jumps frequently for a livelier remix.
- **Song Map (`Re-analyze with Gemini`) -** Shows which Gemini model mapped the current track and lets you re-run Gemini section mapping on demand while the current remix keeps playing uninterrupted. Because BeatThis's beat grid is reused from cache, the server only re-runs Gemini and hot-swaps the updated section map and jump arcs as soon as it finishes.

### Keyboard shortcuts

- **`Space` -** Pause or resume playback.
- **`J` -** Queue an immediate remix jump on the next beat that has a valid jump target.
- **`Escape` -** Close any open dropdown or the Settings popover.

## Listening on a phone, tablet, or TV

Because the server listens on `0.0.0.0:3030` by default, any device on your home Wi-Fi can open `http://<your-computer-ip>:3030` in its browser.

- **Android fullscreen app over Tailscale -** If you use Tailscale, expose the local server over HTTPS with `tailscale serve --bg --https=8443 http://127.0.0.1:3030` and open `https://<your-machine>.<your-tailnet>.ts.net:8443` in Chrome on Android. Because Remixatron serves a web app manifest and service worker over HTTPS, Chrome offers **Add to Home screen / Install app**, letting you launch it fullscreen straight from your Android launcher.
- **Casting to a TV -** Open Remixatron in Google Chrome on a laptop or desktop, click the browser menu, and choose **Cast, save, and share -> Cast** to send both the audio and the full-screen ring visualizer to a Chromecast or Google TV.

## Caching, favorites, and web link audio

Remixatron fingerprints every song by a SHA-256 hash of its audio bytes. That keeps caching predictable and fast:

- **Local uploads and Music Library tracks -** Both the analyzed beat/section map (`analysis.json`), any generated **AI Visual** (`shader.json`), and the browser-ready audio file are cached on disk up to `--max-cache-gb` (default 10 GiB). When the cache fills up, the least recently played non-favorite tracks are removed automatically.
- **Favorites are pinned -** Any track you mark with the heart icon is protected from automatic cache cleanup.
- **Web links stay ephemeral -** When you paste a YouTube or other web URL, Remixatron saves the beat/section map and cover art, but it never stores the downloaded audio permanently. The temporary audio file lives only long enough for your browser to download it (deleted automatically after 2 minutes and on server shutdown). When you replay a URL Favorite later, Remixatron grabs fresh audio in a few seconds and reuses your saved beat and section map without calling Gemini again.

## Troubleshooting

- **"Neither `agy` nor `GEMINI_API_KEY` is configured" -** Make sure `agy` is installed and on your `PATH`, or export `GEMINI_API_KEY` before launching `remixatron-server`.
- **A YouTube link says "Sign in to confirm you're not a bot" -** Sometimes YouTube asks `yt-dlp` to prove a real signed-in person is requesting the video (this is rare on home Wi-Fi, and common on cloud servers).
  - **On your home computer (easiest):** Restart Remixatron with your browser name so `yt-dlp` can reuse the YouTube account you are already signed into:
    ```bash
    ./remixatron-server --ytdlp-cookies chrome
    ```
    You can also use `firefox`, `safari`, or `edge` (on Windows, Firefox is usually the most reliable). On macOS, your computer may ask once for permission to read your browser's saved login data.
  - **On a remote Linux server or cloud VM (no desktop browser):** You do not need any third-party browser extension. On your laptop or desktop where you are signed into YouTube, run `yt-dlp` once to save your YouTube login cookies into a text file:
    ```bash
    yt-dlp --cookies-from-browser chrome --cookies youtube-cookies.txt --skip-download "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    ```
    Copy `youtube-cookies.txt` to a private folder on your server, lock down its permissions (`chmod 600 ~/youtube-cookies.txt` - it holds login cookies from that browser, so keep it out of shared folders), and start the server with:
    ```bash
    ./remixatron-server --ytdlp-cookies-file ~/youtube-cookies.txt
    ```
    YouTube eventually expires saved cookies. When that happens, re-run the laptop command and replace the file on the server - Remixatron picks up the updated file automatically on the next download with no restart needed.
  - **Or skip YouTube links altogether:** You can always drag and drop MP3, M4A, WAV, or FLAC files straight into the player, or point `--music-dir` at a local music folder.
- **A YouTube URL fails in the web UI -** Video platforms change frequently. Upgrade `yt-dlp` to the newest release (`yt-dlp -U` or `pipx upgrade yt-dlp`). If you have multiple copies of `yt-dlp`, Remixatron prefers `~/.local/bin/yt-dlp` over older `/usr/bin/yt-dlp` packages.
- **Safari on iPhone or iPad says "Ready - tap Play to start" -** Mobile Safari only allows Web Audio playback right after a user tap. If analysis took longer than a few seconds, tap the highlighted Play button once to start the music.
- **A newly added song does not appear in Music Library -** Click the **Music Library** button again (opening the menu checks the folder immediately) and verify the file is a supported audio format (`.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`, `.opus`, `.aac`, `.aiff`, or `.mp4`) and not a symlink.
