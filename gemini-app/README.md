# Remixatron V4

Remixatron takes a song you love and turns it into an endless, beat-locked remix that never repeats the exact same way twice.

![Remixatron V4 circular ring player](docs/images/player-ring.png)

- **[User Guide (GUIDE.md)](GUIDE.md) -** Download a native build for macOS, Windows, or Linux, start the server, and learn every control in the web player.
- **[How It Works (HOW_IT_WORKS.md)](HOW_IT_WORKS.md) -** A complete walkthrough of the audio pipeline, BeatThis beat tracking, Gemini section mapping, acoustic math, playback scheduling, and source tree.

## Why Remixatron exists

Every music fan knows "short song syndrome". You find a three-minute track with a groove you could live inside for an hour, and then it fades out right when you hit your stride.

Paul Lamere solved that problem years ago with the original [Infinite Jukebox](https://musicmachinery.com/2012/11/12/the-infinite-jukebox/). Remixatron started as my personal tribute to that idea, first in Python, then as a web wrapper, and then as a desktop Rust app.

Earlier versions had to guess song structure using raw audio math alone. On clean pop songs that worked well, but on funky, syncopated, or live tracks, pure clustering math often confused a guitar solo with a verse or jumped right across the middle of a lyric.

Remixatron V4 solves that by pairing two tools that play to their strengths. A fast local neural network (BeatThis) finds every beat and downbeat to the millisecond, and Gemini listens to the song like a musician to map out the verses, choruses, solos, and shared backing riffs.

## What it does for you

- **Play any song forever -** Drop an audio file from your computer, pick a song from a local music folder, or paste a web link from sites supported by `yt-dlp`.
- **Listen from any device -** Remixatron runs as a single lightweight server with the entire web player built inside the binary. Open it on your laptop, your phone over your home network or Tailscale, or cast a browser tab straight to your TV.
- **Steer the remix live -** Tap or click anywhere around the glowing ring to jump to another part of the song on the beat, press `J` for an instant jump, or switch between **Loose** and **Strict** remix styles without stopping the music.
- **Keep your favorites close -** Save favorite tracks for quick replay. Beat and section maps are cached on disk after the first analysis, so returning to a song takes seconds instead of re-analyzing it from scratch.
- **Respect your storage and copyright -** Audio downloaded from web links is never saved permanently on disk. Remixatron keeps the beat and section map, discards the temporary audio right after playback, and fetches fresh audio the next time you play that link.
- **Ambient visuals that stay out of the way -** Watch the song unfold as a glowing circular ring with an inner waveform, a subtle web of every possible jump path, a live section label, and optional **Fog**, **Mist**, **Lava Lamp**, or Gemini-authored **AI Visual** backgrounds (three custom WebGL2 presets per song).

## Quick start

1. Download the pre-built release archive for macOS, Windows, or Linux from the [GitHub Releases](https://github.com/drensin/Remixatron/releases) page and unpack it. Each archive bundles `remixatron-server` alongside the required ONNX models and runtime library.
2. Make sure Antigravity (`agy`) is installed and signed in on the machine running the server, or set `GEMINI_API_KEY` as a fallback.
3. Run the server and open `http://127.0.0.1:3030` in your browser:

```bash
./remixatron-server
```

For full setup steps, command-line options, phone and TV setup, and a visual tour of every button in the player, read **[GUIDE.md](GUIDE.md)**.

## Building from source

If you prefer to compile the server yourself instead of using a pre-built release, you need Rust 1.87 or newer and the two BeatThis ONNX model files. From the `gemini-app` directory:

```bash
cargo build --release
./target/release/remixatron-server --port 3030
```

When run from inside this repository, the server automatically locates the ONNX models and runtime library in `../rust-app/src-tauri/`. See **[GUIDE.md](GUIDE.md)** for full model lookup rules and **[HOW_IT_WORKS.md](HOW_IT_WORKS.md)** for a map of the source tree and test suite.
