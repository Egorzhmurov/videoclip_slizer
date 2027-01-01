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

from config import IS_FROZEN
from i18n import DEFAULT_LANGUAGE, LocalizedRuntimeError, LocalizedValueError

ProgressCallback = Callable[[float, str, dict[str, object]], None]

ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

_PERCENT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
_SUBPROCESS_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class DownloadedVideo:
    """Метаданные скачанного исходного видеофайла."""

    file_path: Path
    title: str
    video_id: str
    duration: float | None = None
    subtitle_path: Path | None = None
    language: str | None = None


class VideoDownloader:
    """Скачивает видео с YouTube с помощью Python API yt-dlp (или системного yt-dlp)."""

    def __init__(
        self,
        temp_dir: Path,
        max_height: int = 1080,
        concurrent_fragments: int = 8,
        http_chunk_size: int = 10 * 1024 * 1024,
        ffmpeg_path: str | None = None,
    ) -> None:
        self._temp_dir = temp_dir
        self._max_height = max_height
        self._concurrent_fragments = concurrent_fragments
        self._http_chunk_size = http_chunk_size
        self._ffmpeg_path = ffmpeg_path

    def _build_format_selector(self) -> str:
        h = self._max_height
        return (
            f"bestvideo[height<={h}][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={h}][ext=mp4]+bestaudio[ext=m4a]/"
            f"best[height<={h}][ext=mp4]/best[height<={h}]/best"
        )

    @staticmethod
    def validate_url(url: str, lang: str = DEFAULT_LANGUAGE) -> str:
        """Проверяет, что передана корректная ссылка на YouTube."""
        cleaned = url.strip()
        if not cleaned:
            raise LocalizedValueError("err_url_empty", lang=lang)

        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"}:
            raise LocalizedValueError("err_url_scheme", lang=lang)

        host = (parsed.hostname or "").lower()
        if host not in ALLOWED_YOUTUBE_HOSTS:
            raise LocalizedValueError("err_url_youtube_only", lang=lang)

        return cleaned

    def download(
        self,
        url: str,
        job_id: str,
        on_progress: ProgressCallback | None = None,
        lang: str = DEFAULT_LANGUAGE,
        download_subtitles: bool = True,
    ) -> DownloadedVideo:
        """Скачивает видео в отдельную временную папку задания."""
        valid_url = self.validate_url(url, lang=lang)
        job_dir = self._temp_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            import yt_dlp  # type: ignore[import-not-found]
        except ImportError:
            video = self._download_via_cli(valid_url, job_dir, on_progress, lang=lang)
            if download_subtitles:
                sub_path = self._download_subtitles_cli(valid_url, job_dir, video.language)
                return DownloadedVideo(
                    file_path=video.file_path,
                    title=video.title,
                    video_id=video.video_id,
                    duration=video.duration,
                    subtitle_path=sub_path,
                    language=video.language,
                )
            return video

        video = self._download_via_module(yt_dlp, valid_url, job_dir, on_progress, lang=lang)
        if download_subtitles:
            sub_path = self._download_subtitles_module(yt_dlp, valid_url, job_dir, video.language)
            return DownloadedVideo(
                file_path=video.file_path,
                title=video.title,
                video_id=video.video_id,
                duration=video.duration,
                subtitle_path=sub_path,
                language=video.language,
            )
        return video

    def _download_via_module(
        self,
        yt_dlp_module: object,
        url: str,
        job_dir: Path,
        on_progress: ProgressCallback | None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> DownloadedVideo:
        output_template = str(job_dir / "source.%(ext)s")
        ffmpeg_bin = self._ffmpeg_path if IS_FROZEN else (self._ffmpeg_path or shutil.which("ffmpeg"))

        def progress_hook(data: dict) -> None:
            if not on_progress:
                return
            status = data.get("status")
            if status == "downloading":
                total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
                downloaded = data.get("downloaded_bytes") or 0
                percent = (downloaded / total * 100.0) if total else 0.0
                percent = max(0.0, min(100.0, percent))
                on_progress(percent, "status_downloading", {"percent": f"{percent:.0f}"})
            elif status == "finished":
                on_progress(100.0, "status_merging", {})

        ydl_opts: dict = {
            "format": self._build_format_selector(),
            "merge_output_format": "mp4",
            "outtmpl": output_template,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "concurrent_fragment_downloads": self._concurrent_fragments,
            "http_chunk_size": self._http_chunk_size,
            "progress_hooks": [progress_hook],
        }
        if ffmpeg_bin:
            ydl_opts["ffmpeg_location"] = str(Path(ffmpeg_bin).parent)

        YoutubeDL = getattr(yt_dlp_module, "YoutubeDL")
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

        if not info:
            raise LocalizedRuntimeError("err_yt_dlp_info", lang=lang)

        file_path = self._find_downloaded_file(job_dir, lang=lang)
        return DownloadedVideo(
            file_path=file_path,
            title=str(info.get("title") or "YouTube Video"),
            video_id=str(info.get("id") or "video"),
            duration=float(info["duration"]) if info.get("duration") else None,
            language=str(info.get("language") or "") or None,
        )

    def _download_via_cli(
        self,
        url: str,
        job_dir: Path,
        on_progress: ProgressCallback | None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> DownloadedVideo:
        yt_dlp_bin = shutil.which("yt-dlp")
        if not yt_dlp_bin:
            raise LocalizedRuntimeError("err_yt_dlp_missing", lang=lang)

        output_template = str(job_dir / "source.%(ext)s")
        info_path = job_dir / "source.info.json"
        cmd = [
            yt_dlp_bin,
            "--no-playlist",
            "--newline",
            "--write-info-json",
            "-N",
            str(self._concurrent_fragments),
            "--http-chunk-size",
            str(self._http_chunk_size),
            "-f",
            self._build_format_selector(),
            "--merge-output-format",
            "mp4",
            "-o",
            output_template,
        ]
        if self._ffmpeg_path:
            cmd.extend(["--ffmpeg-location", str(Path(self._ffmpeg_path).parent)])
        cmd.append(url)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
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
                    on_progress(percent, "status_downloading", {"percent": f"{percent:.0f}"})

        return_code = process.wait()
        if return_code != 0:
            tail = output_lines[-1] if output_lines else "yt-dlp failed"
            raise LocalizedRuntimeError("err_yt_dlp_failed", lang=lang, detail=tail)

        if on_progress:
            on_progress(100.0, "status_downloaded", {})

        title = "YouTube Video"
        video_id = "video"
        duration: float | None = None
        language: str | None = None
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                title = str(info.get("title") or title)
                video_id = str(info.get("id") or video_id)
                if info.get("duration"):
                    duration = float(info["duration"])
                if info.get("language"):
                    language = str(info["language"])
            except (OSError, ValueError, TypeError):
                pass

        file_path = self._find_downloaded_file(job_dir, lang=lang)
        return DownloadedVideo(
            file_path=file_path,
            title=title,
            video_id=video_id,
            duration=duration,
            language=language,
        )

    def _preferred_sub_langs(self, video_lang: str | None) -> list[str]:
        langs: list[str] = []
        if video_lang:
            clean = video_lang.strip()
            if clean:
                langs.append(clean)
                base = clean.split("-")[0]
                if base and base != clean:
                    langs.append(base)
        for fallback in ("uk", "en", "ru"):
            if fallback not in langs:
                langs.append(fallback)
        return langs

    def _download_subtitles_module(
        self,
        yt_dlp_module: object,
        url: str,
        job_dir: Path,
        video_lang: str | None,
    ) -> Path | None:
        YoutubeDL = getattr(yt_dlp_module, "YoutubeDL")
        sub_langs = self._preferred_sub_langs(video_lang)
        # Пробуем по одному языку по приоритету, чтобы не словить HTTP 429 от YouTube
        for lang_code in sub_langs:
            opts: dict = {
                "skip_download": True,
                "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitlesformat": "vtt/srt/best",
                "subtitleslangs": [lang_code],
                "outtmpl": str(job_dir / "subs.%(ext)s"),
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "ignoreerrors": True,
            }
            try:
                with YoutubeDL(opts) as ydl:
                    ydl.download([url])
            except Exception:  # noqa: BLE001
                continue
            found = self._find_subtitle_file(job_dir)
            if found is not None:
                return found
        return None

    def _download_subtitles_cli(
        self,
        url: str,
        job_dir: Path,
        video_lang: str | None,
    ) -> Path | None:
        yt_dlp_bin = shutil.which("yt-dlp")
        if not yt_dlp_bin:
            return None
        for lang_code in self._preferred_sub_langs(video_lang):
            cmd = [
                yt_dlp_bin,
                "--no-playlist",
                "--skip-download",
                "--write-subs",
                "--write-auto-subs",
                "--sub-format",
                "vtt/srt/best",
                "--sub-langs",
                lang_code,
                "-o",
                str(job_dir / "subs.%(ext)s"),
                url,
            ]
            try:
                subprocess.run(
                    cmd,
                    capture_output=True,
                    timeout=30,
                    check=False,
                    creationflags=_SUBPROCESS_FLAGS,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            found = self._find_subtitle_file(job_dir)
            if found is not None:
                return found
        return None

    @staticmethod
    def _find_subtitle_file(job_dir: Path) -> Path | None:
        sub_exts = {".vtt", ".srt"}
        candidates = [
            path
            for path in job_dir.iterdir()
            if path.is_file() and path.suffix.lower() in sub_exts and path.stat().st_size > 20
        ]
        if not candidates:
            return None
        # Предпочитаем .vtt (обычно содержит пословные таймкоды)
        candidates.sort(key=lambda p: (0 if p.suffix.lower() == ".vtt" else 1, -p.stat().st_size))
        return candidates[0]

    @staticmethod
    def _find_downloaded_file(job_dir: Path, lang: str = DEFAULT_LANGUAGE) -> Path:
        video_extensions = {".mp4", ".mkv", ".webm", ".mov"}
        candidates = [
            path
            for path in job_dir.iterdir()
            if path.is_file() and path.suffix.lower() in video_extensions
        ]
        if not candidates:
            raise LocalizedRuntimeError("err_downloaded_not_found", lang=lang)
        candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
        return candidates[0]
