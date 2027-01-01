"""Конфигурация локального веб-сервиса нарезки YouTube-видео в шортсы."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR / "output"
TEMP_DOWNLOAD_DIR: Path = BASE_DIR / "temp_download"
WEB_STATIC_DIR: Path = BASE_DIR / "web" / "static"
BGM_PATH: Path = BASE_DIR / "zemlya.mp3"

HOST: str = os.environ.get("SHORTS_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("SHORTS_PORT", "8000"))

TARGET_CLIPS_COUNT: int = 15
MIN_CLIPS_COUNT: int = 1
MAX_CLIPS_COUNT: int = 100
MIN_CLIP_DURATION: float = 2.0
MAX_CLIP_DURATION: float = 45.0

OUTPUT_WIDTH: int = 1080
OUTPUT_HEIGHT: int = 1920
VIDEO_CODEC: str = "libx264"
VIDEO_PRESET: str = "veryfast"
VIDEO_CRF: int = 23
AUDIO_CODEC: str = "aac"
AUDIO_BITRATE: str = "128k"

BGM_VOLUME: float = 0.12
ORIGINAL_AUDIO_VOLUME: float = 1.0


@dataclass(frozen=True)
class AppConfig:
    """Параметры приложения, путей, нарезки видео и наложения звука."""

    base_dir: Path = BASE_DIR
    output_dir: Path = OUTPUT_DIR
    temp_download_dir: Path = TEMP_DOWNLOAD_DIR
    web_static_dir: Path = WEB_STATIC_DIR
    bgm_path: Path = BGM_PATH

    host: str = HOST
    port: int = PORT

    target_clips_count: int = TARGET_CLIPS_COUNT
    min_clips_count: int = MIN_CLIPS_COUNT
    max_clips_count: int = MAX_CLIPS_COUNT
    min_clip_duration: float = MIN_CLIP_DURATION
    max_clip_duration: float = MAX_CLIP_DURATION

    output_width: int = OUTPUT_WIDTH
    output_height: int = OUTPUT_HEIGHT
    video_codec: str = VIDEO_CODEC
    video_preset: str = VIDEO_PRESET
    video_crf: int = VIDEO_CRF
    audio_codec: str = AUDIO_CODEC
    audio_bitrate: str = AUDIO_BITRATE

    bgm_volume: float = BGM_VOLUME
    original_audio_volume: float = ORIGINAL_AUDIO_VOLUME

    def ensure_directories(self) -> None:
        """Создаёт рабочие директории output и temp_download, если их нет."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_download_dir.mkdir(parents=True, exist_ok=True)

    @property
    def bgm_available(self) -> bool:
        """Проверяет наличие фонового аудиотрека."""
        return self.bgm_path.is_file()
