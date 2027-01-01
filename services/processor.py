"""Оркестратор фонового скачивания и нарезки видео в шортсы."""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config import AppConfig
from i18n import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    LocalizedRuntimeError,
    LocalizedValueError,
    normalize_lang,
    translate,
)
from services.cutter import ClipSegment, ShortsCutter
from services.downloader import VideoDownloader


@dataclass
class ClipItem:
    """Описание одного готового вертикального клипа."""

    index: int
    filename: str
    url: str
    download_url: str
    start_sec: float
    duration_sec: float
    size_bytes: int


@dataclass
class JobStatus:
    """Текущее состояние обработки видео."""

    job_id: str | None = None
    state: str = "idle"  # idle | downloading | cutting | completed | error
    message_key: str = "status_idle"
    message_params: dict[str, object] = field(default_factory=dict)
    source_url: str = ""
    video_title: str = ""
    bgm_enabled: bool = False
    bgm_volume_percent: int = 12
    download_progress: float = 0.0
    total_clips: int = 0
    completed_clips: int = 0
    clips: list[ClipItem] = field(default_factory=list)
    error_key: str | None = None
    error_params: dict[str, object] = field(default_factory=dict)
    error_raw: str | None = None

    def to_dict(self, lang: str = DEFAULT_LANGUAGE) -> dict:
        """Преобразует статус в словарь для JSON-ответа API на выбранном языке."""
        norm_lang = normalize_lang(lang)
        error_text: str | None = None
        if self.error_key:
            error_text = translate(self.error_key, lang=norm_lang, **self.error_params)
        elif self.error_raw:
            error_text = self.error_raw

        if self.state == "error" and error_text is not None:
            message_text = translate("status_error_prefix", lang=norm_lang, error=error_text)
        else:
            message_text = translate(self.message_key, lang=norm_lang, **self.message_params)

        return {
            "job_id": self.job_id,
            "state": self.state,
            "message": message_text,
            "source_url": self.source_url,
            "video_title": self.video_title,
            "bgm_enabled": self.bgm_enabled,
            "bgm_volume_percent": self.bgm_volume_percent,
            "download_progress": self.download_progress,
            "total_clips": self.total_clips,
            "completed_clips": self.completed_clips,
            "clips": [asdict(clip) for clip in self.clips],
            "error": error_text,
            "is_running": self.state in {"downloading", "cutting"},
            "lang": norm_lang,
            "supported_languages": list(SUPPORTED_LANGUAGES),
        }


class JobAlreadyRunningError(LocalizedRuntimeError):
    """Исключение при попытке запустить новую задачу во время выполнения текущей."""

    def __init__(self, lang: str = DEFAULT_LANGUAGE) -> None:
        super().__init__("err_job_running", lang=lang)


class ShortsProcessor:
    """Управляет жизненным циклом задачи нарезки в отдельном потоке."""

    def __init__(
        self,
        config: AppConfig,
        downloader: VideoDownloader,
        cutter: ShortsCutter,
    ) -> None:
        self._config = config
        self._downloader = downloader
        self._cutter = cutter
        self._lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._status = JobStatus(
            bgm_enabled=self._config.bgm_available,
            bgm_volume_percent=round(self._config.bgm_volume * 100),
        )

    def get_status(self, lang: str = DEFAULT_LANGUAGE) -> dict:
        """Возвращает потокобезопасный снимок текущего статуса на выбранном языке."""
        norm_lang = normalize_lang(lang)
        with self._lock:
            self._status.bgm_enabled = self._config.bgm_available
            return self._build_snapshot(norm_lang)

    def start_job(
        self,
        url: str,
        clips_count: int | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> dict:
        """Запускает фоновый пайплайн скачивания и нарезки для переданной ссылки."""
        norm_lang = normalize_lang(lang)
        valid_url = self._downloader.validate_url(url, lang=norm_lang)
        requested_clips = self._validate_clips_count(clips_count, lang=norm_lang)
        self._cutter.ensure_tools_available(lang=norm_lang)
        self._config.ensure_directories()

        with self._lock:
            if self._status.state in {"downloading", "cutting"}:
                raise JobAlreadyRunningError(lang=norm_lang)

            job_id = uuid.uuid4().hex[:12]
            self._status = JobStatus(
                job_id=job_id,
                state="downloading",
                message_key="status_preparing_download",
                source_url=valid_url,
                bgm_enabled=self._config.bgm_available,
                bgm_volume_percent=round(self._config.bgm_volume * 100),
                download_progress=0.0,
                total_clips=requested_clips,
                completed_clips=0,
                clips=[],
            )
            snapshot = self._build_snapshot(norm_lang)

        worker = threading.Thread(
            target=self._run_pipeline,
            args=(job_id, valid_url, requested_clips, norm_lang),
            name=f"shorts-worker-{job_id}",
            daemon=True,
        )
        self._worker_thread = worker
        worker.start()
        return snapshot

    def _build_snapshot(self, lang: str) -> dict:
        snapshot = self._status.to_dict(lang=lang)
        snapshot["default_clips_count"] = self._config.target_clips_count
        snapshot["min_clips_count"] = self._config.min_clips_count
        snapshot["max_clips_count"] = self._config.max_clips_count
        hw = self._cutter.detect_hardware()
        snapshot["hw_accel"] = hw.label
        return snapshot

    def _validate_clips_count(self, clips_count: int | None, lang: str = DEFAULT_LANGUAGE) -> int:
        if clips_count is None:
            return self._config.target_clips_count
        if isinstance(clips_count, bool) or not isinstance(clips_count, int):
            raise LocalizedValueError("err_clips_count_int", lang=lang)
        if clips_count < self._config.min_clips_count or clips_count > self._config.max_clips_count:
            raise LocalizedValueError(
                "err_clips_count_range",
                lang=lang,
                min_count=self._config.min_clips_count,
                max_count=self._config.max_clips_count,
            )
        return clips_count

    def resolve_clip_path(self, job_id: str, filename: str) -> Path | None:
        """Безопасно возвращает путь к готовому клипу внутри output/."""
        if not job_id or not filename:
            return None
        if "/" in job_id or "\\" in job_id or ".." in job_id:
            return None
        if "/" in filename or "\\" in filename or ".." in filename:
            return None

        base_resolved = self._config.output_dir.resolve()
        candidate = (base_resolved / job_id / filename).resolve()
        try:
            candidate.relative_to(base_resolved)
        except ValueError:
            return None

        if not candidate.is_file():
            return None
        return candidate

    def _run_pipeline(
        self,
        job_id: str,
        url: str,
        requested_clips: int,
        lang: str = DEFAULT_LANGUAGE,
    ) -> None:
        temp_job_dir = self._config.temp_download_dir / job_id
        output_job_dir = self._config.output_dir / job_id
        output_job_dir.mkdir(parents=True, exist_ok=True)

        try:
            def on_download_progress(
                percent: float,
                msg_key: str,
                msg_params: dict[str, object] | None = None,
            ) -> None:
                with self._lock:
                    if self._status.job_id != job_id:
                        return
                    self._status.download_progress = round(percent, 1)
                    self._status.message_key = msg_key
                    self._status.message_params = msg_params or {}

            downloaded = self._downloader.download(
                url=url,
                job_id=job_id,
                on_progress=on_download_progress,
                lang=lang,
            )

            video_info = self._cutter.probe_video(downloaded.file_path, lang=lang)
            segments = self._cutter.plan_segments(video_info.duration, clips_count=requested_clips)
            if not segments:
                raise LocalizedRuntimeError("err_segments_failed", lang=lang)

            bgm_path = self._config.bgm_path if self._config.bgm_available else None

            with self._lock:
                self._status.state = "cutting"
                self._status.video_title = downloaded.title
                self._status.download_progress = 100.0
                self._status.total_clips = len(segments)
                self._status.bgm_enabled = bgm_path is not None
                self._status.message_key = "status_cutting_init"
                self._status.message_params = {"total": len(segments)}

            total_segments = len(segments)
            hw = self._cutter.detect_hardware()
            use_hybrid = (
                hw.gpu_backend is not None
                and self._config.enable_hybrid_gpu_cpu
                and (os.cpu_count() or 4) >= 8
            )
            if use_hybrid:
                max_workers = max(
                    1,
                    min(
                        self._config.max_gpu_concurrent_jobs + self._config.max_parallel_workers,
                        total_segments,
                        10,
                    ),
                )
            elif hw.gpu_backend is not None:
                max_workers = max(1, min(self._config.max_gpu_concurrent_jobs, total_segments))
            else:
                max_workers = max(1, min(self._config.max_parallel_workers, total_segments))

            def process_segment(segment: ClipSegment) -> ClipItem:
                filename = f"short_{segment.index:02d}.mp4"
                clip_path = output_job_dir / filename
                # В гибридном режиме равномерно распределяем клипы между GPU и CPU
                prefer_gpu = hw.gpu_backend is not None and (
                    not use_hybrid or (segment.index % 2 == 1)
                )
                self._cutter.cut_clip(
                    source_path=downloaded.file_path,
                    segment=segment,
                    output_path=clip_path,
                    has_audio=video_info.has_audio,
                    bgm_path=bgm_path,
                    lang=lang,
                    video_info=video_info,
                    prefer_gpu=prefer_gpu,
                )
                return ClipItem(
                    index=segment.index,
                    filename=filename,
                    url=f"/clips/{job_id}/{filename}",
                    download_url=f"/clips/{job_id}/{filename}?download=1",
                    start_sec=segment.start_sec,
                    duration_sec=segment.duration_sec,
                    size_bytes=clip_path.stat().st_size,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(process_segment, seg) for seg in segments]
                for future in concurrent.futures.as_completed(futures):
                    clip_item = future.result()
                    with self._lock:
                        self._status.clips.append(clip_item)
                        self._status.clips.sort(key=lambda item: item.index)
                        self._status.completed_clips = len(self._status.clips)
                        self._status.message_key = "status_cutting_clip"
                        self._status.message_params = {
                            "current": self._status.completed_clips,
                            "total": total_segments,
                        }

            with self._lock:
                self._status.state = "completed"
                self._status.message_key = "status_completed"
                self._status.message_params = {"count": self._status.completed_clips}
        except (LocalizedValueError, LocalizedRuntimeError) as exc:
            with self._lock:
                self._status.state = "error"
                self._status.error_key = exc.key
                self._status.error_params = dict(exc.params)
                self._status.error_raw = None
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._status.state = "error"
                self._status.error_key = None
                self._status.error_params = {}
                self._status.error_raw = str(exc)
        finally:
            if temp_job_dir.exists():
                shutil.rmtree(temp_job_dir, ignore_errors=True)
