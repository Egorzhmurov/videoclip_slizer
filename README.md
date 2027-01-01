# YouTube → Shorts (`videoclip_slizer`)

A modular local web service written in **pure Python (OOP, built-in `http.server.ThreadingHTTPServer`)** with a dependency-free HTML/CSS/JS interface that turns any YouTube video into ready-to-publish vertical **9:16 (`1080×1920`) Shorts** with smart speaker face centering, burned-in subtitles, custom background music, hardware acceleration, and automatic export to `Downloads/Video`.

## Features

- **Configurable Clip Count:** Slice any YouTube video into `1–100` evenly spaced vertical clips (default: `15`), streamed live to the page as each clip finishes.
- **Smart Face-Centered 9:16 Cropping:** Uses OpenCV's neural **YuNet** face detector (`FaceDetectorYN`) with scene-cut detection and temporal smoothing to keep the active speaker centered in frame (with automatic fallback to Haar cascades / center crop if OpenCV is unavailable).
- **Automatic Burned-In Subtitles:** Extracts YouTube subtitles / auto-captions (preserving word-level VTT timestamps when available), chunks them into crisp 3–4 word Shorts phrases with safe left/right margins (`WrapStyle: 0`), and burns them into every clip via FFmpeg `libass`. Optionally falls back to local `faster-whisper` (CUDA or CPU) when a video has no YouTube captions.
- **Drag-and-Drop Background Music & Volume Control:** Drag & drop any audio track (`MP3`, `WAV`, `M4A`, `AAC`, `OGG`, `FLAC`) directly in the web UI and adjust its volume (`0%–100%`, default `12%`) across all sliced clips, or place a default `zemlya.mp3` in the project root. Each clip automatically starts the background track from a distinct randomized timestamp with seamless looping.
- **Portable GPU + CPU Hybrid Acceleration:** Automatically probes and uses available hardware on any machine — **NVIDIA (`CUDA` + `CUVID` + `NVENC`)**, **AMD (`AMF`)**, **Intel (`QuickSync`)**, or multi-threaded **CPU (`libx264`)** — running hybrid GPU + CPU parallel workers on 8+ thread CPUs with seamless CPU fallback.
- **Fast YouTube Downloading:** Caps source downloads at `1080p H.264` (`avc1`) with 8 concurrent fragment threads and 10 MB HTTP chunks to avoid 4K AV1 bottlenecks and throttling.
- **Auto-Export to `Downloads/Video`:** Automatically copies finished clips into `~/Downloads/Video/<video_title>/` as they complete.
- **Bilingual UI & API (`UA` / `EN`):** Instant language switching between Ukrainian and English in both the web interface and backend status/error responses.
- **Native HTML5 Video Streaming:** Built-in HTTP `Range` (`206 Partial Content`) support for smooth seeking in the browser plus one-click download buttons.

## Requirements

- **Python 3.10+**
- **FFmpeg & FFprobe** available on system `PATH` (compiled with `libass` for subtitle burn-in)
- Python packages listed in `requirements.txt` (`yt-dlp`, `opencv-python-headless`)

## Quick Start

1. Clone the repository and install dependencies:

   ```bash
   git clone https://github.com/Egorzhmurov/videoclip_slizer.git
   cd videoclip_slizer
   pip install -r requirements.txt
   ```

2. *(Optional)* Place a default background track named `zemlya.mp3` in the project root, or upload any track directly through the web UI.

3. *(Optional)* For offline speech-to-text subtitles on YouTube videos that have no captions at all:

   ```bash
   pip install faster-whisper
   ```

4. Start the local server:

   ```bash
   python main.py
   ```

5. Open `http://127.0.0.1:8000` in your browser.

## Portable Builds (Windows `.exe` & macOS)

Friends can run the app on **their own hardware/GPU** without installing Python or FFmpeg:

- **Build locally (Windows or macOS):**
  ```bash
  pip install -r requirements.txt pyinstaller
  python build_app.py
  ```
  Produces `dist/YouTubeShorts-Windows.zip` (containing `YouTubeShorts.exe`) or `dist/YouTubeShorts-macOS.zip` with FFmpeg, FFprobe, and the YuNet face-tracking model bundled. On launch, the app auto-detects the local GPU (NVIDIA NVENC / Apple VideoToolbox / AMD AMF / Intel QSV / CPU) and opens the browser automatically.
- **Automated GitHub Releases:** Pushing a `v*` tag (or triggering the **Build Portable Releases** workflow manually in GitHub Actions) automatically builds and publishes both `YouTubeShorts-Windows.zip` and `YouTubeShorts-macOS.zip`.
- **macOS quick launcher:** macOS users who clone/download the repo can also double-click `start_mac.command`.

## Configuration

All defaults live in `config.py` and can be overridden via environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `SHORTS_HOST` | `127.0.0.1` | Bind host for the HTTP server |
| `SHORTS_PORT` | `8000` | Bind port for the HTTP server |
| `SHORTS_HW_ACCEL` | `1` | Enable/disable automatic GPU encoder detection (`1`/`0`) |
| `SHORTS_GPU_WORKERS` | `4` | Max concurrent GPU FFmpeg jobs |
| `SHORTS_FACE_TRACKING` | `1` | Enable/disable OpenCV smart face centering (`1`/`0`) |
| `SHORTS_AUTO_EXPORT` | `1` | Enable/disable auto-copy to `~/Downloads/Video/` (`1`/`0`) |
| `SHORTS_WHISPER_MODEL` | `base` | Optional `faster-whisper` model size (`tiny`, `base`, `small`, etc.) |

## Project Structure

```text
├── main.py                  # Entry point (dependency wiring and server startup)
├── config.py                # Paths, slicing, audio, GPU, subtitle, and export settings
├── i18n.py                  # Backend & API localization (uk, en)
├── requirements.txt         # yt-dlp, opencv-python-headless
├── models/
│   └── face_detection_yunet_2023mar.onnx  # Bundled OpenCV YuNet neural face detector
├── services/
│   ├── __init__.py
│   ├── downloader.py        # VideoDownloader (yt-dlp 1080p H.264 + subtitle fetch)
│   ├── face_tracker.py      # FaceTracker (YuNet/Haar speaker tracking + scene cuts)
│   ├── subtitles.py         # SubtitleGenerator (VTT/SRT chunking, ASS styling, Whisper fallback)
│   ├── cutter.py            # ShortsCutter (FFmpeg/FFprobe, GPU auto-detect, burn-in, BGM mix)
│   └── processor.py         # ShortsProcessor (parallel orchestrator, status, auto-export)
├── web/
│   ├── __init__.py
│   ├── server.py            # ThreadingHTTPServer, JSON API, Range streaming, BGM upload
│   └── static/
│       └── index.html       # Single-file pure HTML/CSS/JS interface (UA / EN)
├── output/                  # Auto-created: generated vertical MP4 clips
├── temp_download/           # Auto-created: temporary source downloads & ASS files
├── uploads/                 # Auto-created: custom background tracks uploaded via UI
└── zemlya.mp3               # Optional default background track (project root)
```
