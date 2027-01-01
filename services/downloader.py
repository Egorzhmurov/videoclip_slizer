"""Сервис загрузки видео с YouTube через yt-dlp."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

ProgressCallback = Callable[[float, str], None]

ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

_PERCENT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")


@dataclass(frozen=True)
class DownloadedVideo:
    """Метаданные скачанного исходного видеофайла."""

    file_path: Path
    title: str
    video_id: str
    duration: float | None = None


class VideoDownloader:
    """Скачивает видео с YouTube с помощью Python API yt-dlp (или системного yt-dlp)."""

    def __init__(self, temp_dir: Path) -> None:
        self._temp_dir = temp_dir

    @staticmethod
    def validate_url(url: str) -> str:
        """Проверяет, что передана корректная ссылка на YouTube."""
        cleaned = url.strip()
        if not cleaned:
            raise ValueError("Введите ссылку на видео YouTube.")

        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Ссылка должна начинаться с http:// или https://.")

        host = (parsed.hostname or "").lower()
        if host not in ALLOWED_YOUTUBE_HOSTS:
            raise ValueError("Поддерживаются только ссылки на YouTube (youtube.com или youtu.be).")

        return cleaned

    def download(
        self,
        url: str,
        job_id: str,
        on_progress: ProgressCallback | None = None,
    ) -> DownloadedVideo:
        """Скачивает видео в отдельную временную папку задания."""
        valid_url = self.validate_url(url)
        job_dir = self._temp_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            import yt_dlp  # type: ignore[import-not-found]
        except ImportError:
            return self._download_via_cli(valid_url, job_dir, on_progress)

        return self._download_via_module(yt_dlp, valid_url, job_dir, on_progress)

    def _download_via_module(
        self,
        yt_dlp_module: object,
        url: str,
        job_dir: Path,
        on_progress: ProgressCallback | None,
    ) -> DownloadedVideo:
        output_template = str(job_dir / "source.%(ext)s")
        ffmpeg_bin = shutil.which("ffmpeg")

        def progress_hook(data: dict) -> None:
            if not on_progress:
                return
            status = data.get("status")
            if status == "downloading":
                total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
                downloaded = data.get("downloaded_bytes") or 0
                percent = (downloaded / total * 100.0) if total else 0.0
                percent = max(0.0, min(100.0, percent))
                on_progress(percent, f"Скачивание видео: {percent:.0f}%")
            elif status == "finished":
                on_progress(100.0, "Объединение видео и аудио...")

        ydl_opts: dict = {
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": output_template,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "progress_hooks": [progress_hook],
        }
        if ffmpeg_bin:
            ydl_opts["ffmpeg_location"] = str(Path(ffmpeg_bin).parent)

        YoutubeDL = getattr(yt_dlp_module, "YoutubeDL")
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

        if not info:
            raise RuntimeError("Не удалось получить информацию о видео с YouTube.")

        file_path = self._find_downloaded_file(job_dir)
        return DownloadedVideo(
            file_path=file_path,
            title=str(info.get("title") or "YouTube Video"),
            video_id=str(info.get("id") or "video"),
            duration=float(info["duration"]) if info.get("duration") else None,
        )

    def _download_via_cli(
        self,
        url: str,
        job_dir: Path,
        on_progress: ProgressCallback | None,
    ) -> DownloadedVideo:
        yt_dlp_bin = shutil.which("yt-dlp")
        if not yt_dlp_bin:
            raise RuntimeError(
                "Не найден yt-dlp. Установите зависимости командой: pip install -r requirements.txt"
            )

        output_template = str(job_dir / "source.%(ext)s")
        info_path = job_dir / "source.info.json"
        cmd = [
            yt_dlp_bin,
            "--no-playlist",
            "--newline",
            "--write-info-json",
            "-f",
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "--merge-output-format",
            "mp4",
            "-o",
            output_template,
            url,
        ]

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        output_lines: list[str] = []
        assert process.stdout is not None
        for line in process.stdout:
            line = line.strip()
            if line:
                output_lines.append(line)
            if on_progress:
                match = _PERCENT_RE.search(line)
                if match:
                    percent = max(0.0, min(100.0, float(match.group(1))))
                    on_progress(percent, f"Скачивание видео: {percent:.0f}%")

        return_code = process.wait()
        if return_code != 0:
            tail = output_lines[-1] if output_lines else "Неизвестная ошибка yt-dlp"
            raise RuntimeError(f"Ошибка yt-dlp при скачивании видео: {tail}")

        if on_progress:
            on_progress(100.0, "Видео успешно скачано")

        title = "YouTube Video"
        video_id = "video"
        duration: float | None = None
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                title = str(info.get("title") or title)
                video_id = str(info.get("id") or video_id)
                if info.get("duration"):
                    duration = float(info["duration"])
            except (OSError, ValueError, TypeError):
                pass

        file_path = self._find_downloaded_file(job_dir)
        return DownloadedVideo(
            file_path=file_path,
            title=title,
            video_id=video_id,
            duration=duration,
        )

    @staticmethod
    def _find_downloaded_file(job_dir: Path) -> Path:
        video_extensions = {".mp4", ".mkv", ".webm", ".mov"}
        candidates = [
            path
            for path in job_dir.iterdir()
            if path.is_file() and path.suffix.lower() in video_extensions
        ]
        if not candidates:
            raise RuntimeError("Скачанный видеофайл не найден во временной папке.")
        # Выбираем самый крупный файл (основное объединённое видео)
        candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
        return candidates[0]
