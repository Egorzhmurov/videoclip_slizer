"""Конфигурация локального веб-сервиса нарезки YouTube-видео в шортсы."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
import shutil

IS_FROZEN: bool = bool(getattr(sys, "frozen", False))
RESOURCE_DIR: Path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
BASE_DIR: Path = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
BUNDLED_BIN_DIR: Path = RESOURCE_DIR / "bin"
OUTPUT_DIR: Path = BASE_DIR / "output"
TEMP_DOWNLOAD_DIR: Path = BASE_DIR / "temp_download"
BGM_UPLOAD_DIR: Path = BASE_DIR / "uploads"
EXPORT_DOWNLOADS_DIR: Path = Path.home() / "Downloads" / "Video"
YUNET_MODEL_PATH: Path = RESOURCE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
WEB_STATIC_DIR: Path = RESOURCE_DIR / "web" / "static"
BGM_PATH: Path = BASE_DIR / "zemlya.mp3"
MAX_BGM_UPLOAD_BYTES: int = 50 * 1024 * 1024  # 50 MB
ALLOWED_AUDIO_EXTENSIONS: tuple[str, ...] = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")

HOST: str = "127.0.0.1"
PORT: int = int(os.environ.get("SHORTS_PORT", "8000"))

TARGET_CLIPS_COUNT: int = 15
MIN_CLIPS_COUNT: int = 1
MAX_CLIPS_COUNT: int = 100
MIN_CLIP_DURATION: float = 2.0
RANDOM_CLIP_MIN_DURATION: float = 15.0
RANDOM_CLIP_MAX_DURATION: float = 60.0
MAX_CLIP_DURATION: float = 60.0

OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
VIDEO_CODEC: str = "libx264"
VIDEO_PRESET: str = "fast"
VIDEO_CRF: int = 26
AUDIO_CODEC: str = "aac"
AUDIO_BITRATE: str = "96k"

MAX_DOWNLOAD_HEIGHT: int = 1080
DOWNLOAD_CONCURRENT_FRAGMENTS: int = 8
DOWNLOAD_HTTP_CHUNK_SIZE: int = 10 * 1024 * 1024  # 10 MB chunks bypass YouTube throttling

_CPU_COUNT: int = os.cpu_count() or 4
MAX_PARALLEL_WORKERS: int = min(8, max(2, _CPU_COUNT // 4))
FFMPEG_THREADS_PER_WORKER: int = max(2, _CPU_COUNT // max(1, MAX_PARALLEL_WORKERS))

ENABLE_HW_ACCEL: bool = os.environ.get("SHORTS_HW_ACCEL", "1").lower() not in {"0", "false", "no"}
ENABLE_HYBRID_GPU_CPU: bool = True
MAX_GPU_CONCURRENT_JOBS: int = int(os.environ.get("SHORTS_GPU_WORKERS", "4"))

BGM_VOLUME: float = 0.12
ORIGINAL_AUDIO_VOLUME: float = 1.0
RANDOM_BGM_START: bool = True

ENABLE_SUBTITLES_DEFAULT: bool = True
SUBTITLE_FONT: str = "Arial"
SUBTITLE_MAX_CHARS_PER_CUE: int = 26
SUBTITLE_MAX_WORDS_PER_CUE: int = 4
WHISPER_MODEL_SIZE: str = os.environ.get("SHORTS_WHISPER_MODEL", "base")

ENABLE_FACE_TRACKING: bool = os.environ.get("SHORTS_FACE_TRACKING", "1").lower() not in {"0", "false", "no"}
FACE_TRACKING_SAMPLE_FPS: float = 4.0
AUTO_EXPORT_TO_DOWNLOADS: bool = os.environ.get("SHORTS_AUTO_EXPORT", "1").lower() not in {"0", "false", "no"}


@dataclass(frozen=True)
class AppConfig:
    """Параметры приложения, путей, нарезки видео и наложения звука."""

    base_dir: Path = BASE_DIR
    resource_dir: Path = RESOURCE_DIR
    bundled_bin_dir: Path = BUNDLED_BIN_DIR
    output_dir: Path = OUTPUT_DIR
    temp_download_dir: Path = TEMP_DOWNLOAD_DIR
    bgm_upload_dir: Path = BGM_UPLOAD_DIR
    export_downloads_dir: Path = EXPORT_DOWNLOADS_DIR
    yunet_model_path: Path = YUNET_MODEL_PATH
    web_static_dir: Path = WEB_STATIC_DIR
    bgm_path: Path = BGM_PATH
    max_bgm_upload_bytes: int = MAX_BGM_UPLOAD_BYTES
    allowed_audio_extensions: tuple[str, ...] = ALLOWED_AUDIO_EXTENSIONS

    host: str = HOST
    port: int = PORT

    target_clips_count: int = TARGET_CLIPS_COUNT
    min_clips_count: int = MIN_CLIPS_COUNT
    max_clips_count: int = MAX_CLIPS_COUNT
    min_clip_duration: float = MIN_CLIP_DURATION
    random_clip_min_duration: float = RANDOM_CLIP_MIN_DURATION
    random_clip_max_duration: float = RANDOM_CLIP_MAX_DURATION
    max_clip_duration: float = MAX_CLIP_DURATION

    output_width: int = OUTPUT_WIDTH
    output_height: int = OUTPUT_HEIGHT
    video_codec: str = VIDEO_CODEC
    video_preset: str = VIDEO_PRESET
    video_crf: int = VIDEO_CRF
    audio_codec: str = AUDIO_CODEC
    audio_bitrate: str = AUDIO_BITRATE

    max_download_height: int = MAX_DOWNLOAD_HEIGHT
    download_concurrent_fragments: int = DOWNLOAD_CONCURRENT_FRAGMENTS
    download_http_chunk_size: int = DOWNLOAD_HTTP_CHUNK_SIZE
    max_parallel_workers: int = MAX_PARALLEL_WORKERS
    ffmpeg_threads_per_worker: int = FFMPEG_THREADS_PER_WORKER
    enable_hw_accel: bool = ENABLE_HW_ACCEL
    enable_hybrid_gpu_cpu: bool = ENABLE_HYBRID_GPU_CPU
    max_gpu_concurrent_jobs: int = MAX_GPU_CONCURRENT_JOBS

    bgm_volume: float = BGM_VOLUME
    original_audio_volume: float = ORIGINAL_AUDIO_VOLUME
    random_bgm_start: bool = RANDOM_BGM_START

    enable_subtitles_default: bool = ENABLE_SUBTITLES_DEFAULT
    subtitle_font: str = SUBTITLE_FONT
    subtitle_max_chars_per_cue: int = SUBTITLE_MAX_CHARS_PER_CUE
    subtitle_max_words_per_cue: int = SUBTITLE_MAX_WORDS_PER_CUE
    whisper_model_size: str = WHISPER_MODEL_SIZE

    enable_face_tracking: bool = ENABLE_FACE_TRACKING
    face_tracking_sample_fps: float = FACE_TRACKING_SAMPLE_FPS
    auto_export_to_downloads: bool = AUTO_EXPORT_TO_DOWNLOADS

    def configure_bundled_binaries(self) -> None:
        """Добавляет встроенную папку bin/ (ffmpeg/ffprobe) в начало PATH для портативной сборки."""
        if self.bundled_bin_dir.is_dir():
            bin_str = str(self.bundled_bin_dir)
            current_path = os.environ.get("PATH", "")
            if bin_str not in current_path.split(os.pathsep):
                os.environ["PATH"] = f"{bin_str}{os.pathsep}{current_path}" if current_path else bin_str

    def resolve_binary(self, name: str) -> str | None:
        """Возвращает путь к ffmpeg/ffprobe.

        В упакованной (frozen) сборке строго использует встроенные бинарники из бандла
        и не откатывается незаметно к системному PATH.
        """
        exe_name = f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name
        bundled_candidates = (
            self.bundled_bin_dir / exe_name,
            self.base_dir / "bin" / exe_name,
            self.base_dir / exe_name,
        )
        for candidate in bundled_candidates:
            if candidate.is_file():
                return str(candidate.resolve())

        if IS_FROZEN:
            return None

        env_override = os.environ.get(f"{name.upper()}_PATH", "").strip()
        if env_override:
            override_path = Path(env_override)
            if override_path.is_file():
                return str(override_path.resolve())

        vendor_candidates = (
            self.base_dir / "vendor" / "ffmpeg" / "bin" / exe_name,
            self.base_dir / "vendor" / "ffmpeg" / exe_name,
        )
        for candidate in vendor_candidates:
            if candidate.is_file():
                return str(candidate.resolve())

        found = shutil.which(name)
        return str(Path(found).resolve()) if found else None

    def ensure_directories(self) -> None:
        """Создаёт рабочие директории output, temp_download и uploads, если их нет."""
        self.configure_bundled_binaries()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_download_dir.mkdir(parents=True, exist_ok=True)
        self.bgm_upload_dir.mkdir(parents=True, exist_ok=True)

    @property
    def bgm_available(self) -> bool:
        """Проверяет наличие фонового аудиотрека."""
        return self.bgm_path.is_file()
