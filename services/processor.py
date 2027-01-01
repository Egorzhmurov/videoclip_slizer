"""Оркестратор фонового скачивания и нарезки видео в шортсы."""

from __future__ import annotations

import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config import AppConfig
from services.cutter import ShortsCutter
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
    message: str = "Вставьте ссылку на YouTube и нажмите «Нарезать»."
    source_url: str = ""
    video_title: str = ""
    bgm_enabled: bool = False
    bgm_volume_percent: int = 12
    download_progress: float = 0.0
    total_clips: int = 0
    completed_clips: int = 0
    clips: list[ClipItem] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict:
        """Преобразует статус в словарь для JSON-ответа API."""
        data = asdict(self)
        data["is_running"] = self.state in {"downloading", "cutting"}
        return data


class JobAlreadyRunningError(RuntimeError):
    """Исключение при попытке запустить новую задачу во время выполнения текущей."""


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

    def get_status(self) -> dict:
        """Возвращает потокобезопасный снимок текущего статуса."""
        with self._lock:
            self._status.bgm_enabled = self._config.bgm_available
            snapshot = self._status.to_dict()
            snapshot["default_clips_count"] = self._config.target_clips_count
            snapshot["min_clips_count"] = self._config.min_clips_count
            snapshot["max_clips_count"] = self._config.max_clips_count
            return snapshot

    def start_job(self, url: str, clips_count: int | None = None) -> dict:
        """Запускает фоновый пайплайн скачивания и нарезки для переданной ссылки."""
        valid_url = self._downloader.validate_url(url)
        requested_clips = self._validate_clips_count(clips_count)
        self._cutter.ensure_tools_available()
        self._config.ensure_directories()

        with self._lock:
            if self._status.state in {"downloading", "cutting"}:
                raise JobAlreadyRunningError("Обработка уже выполняется. Дождитесь завершения текущей задачи.")

            job_id = uuid.uuid4().hex[:12]
            self._status = JobStatus(
                job_id=job_id,
                state="downloading",
                message="Подготовка к скачиванию видео...",
                source_url=valid_url,
                bgm_enabled=self._config.bgm_available,
                bgm_volume_percent=round(self._config.bgm_volume * 100),
                download_progress=0.0,
                total_clips=requested_clips,
                completed_clips=0,
                clips=[],
                error=None,
            )
            snapshot = self._status.to_dict()
            snapshot["default_clips_count"] = self._config.target_clips_count
            snapshot["min_clips_count"] = self._config.min_clips_count
            snapshot["max_clips_count"] = self._config.max_clips_count

        worker = threading.Thread(
            target=self._run_pipeline,
            args=(job_id, valid_url, requested_clips),
            name=f"shorts-worker-{job_id}",
            daemon=True,
        )
        self._worker_thread = worker
        worker.start()
        return snapshot

    def _validate_clips_count(self, clips_count: int | None) -> int:
        if clips_count is None:
            return self._config.target_clips_count
        if isinstance(clips_count, bool) or not isinstance(clips_count, int):
            raise ValueError("Количество клипов должно быть целым числом.")
        if clips_count < self._config.min_clips_count or clips_count > self._config.max_clips_count:
            raise ValueError(
                f"Количество клипов должно быть от {self._config.min_clips_count} "
                f"до {self._config.max_clips_count}."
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

    def _run_pipeline(self, job_id: str, url: str, requested_clips: int) -> None:
        temp_job_dir = self._config.temp_download_dir / job_id
        output_job_dir = self._config.output_dir / job_id
        output_job_dir.mkdir(parents=True, exist_ok=True)

        try:
            def on_download_progress(percent: float, msg: str) -> None:
                with self._lock:
                    if self._status.job_id != job_id:
                        return
                    self._status.download_progress = round(percent, 1)
                    self._status.message = msg

            downloaded = self._downloader.download(
                url=url,
                job_id=job_id,
                on_progress=on_download_progress,
            )

            video_info = self._cutter.probe_video(downloaded.file_path)
            segments = self._cutter.plan_segments(video_info.duration, clips_count=requested_clips)
            if not segments:
                raise RuntimeError("Не удалось разбить видео на фрагменты.")

            bgm_path = self._config.bgm_path if self._config.bgm_available else None

            with self._lock:
                self._status.state = "cutting"
                self._status.video_title = downloaded.title
                self._status.download_progress = 100.0
                self._status.total_clips = len(segments)
                self._status.bgm_enabled = bgm_path is not None
                self._status.message = f"Нарезка: 0 из {len(segments)}..."

            for segment in segments:
                with self._lock:
                    self._status.message = (
                        f"Нарезка клипа {segment.index} из {len(segments)}..."
                    )

                filename = f"short_{segment.index:02d}.mp4"
                clip_path = output_job_dir / filename
                self._cutter.cut_clip(
                    source_path=downloaded.file_path,
                    segment=segment,
                    output_path=clip_path,
                    has_audio=video_info.has_audio,
                    bgm_path=bgm_path,
                )

                clip_item = ClipItem(
                    index=segment.index,
                    filename=filename,
                    url=f"/clips/{job_id}/{filename}",
                    download_url=f"/clips/{job_id}/{filename}?download=1",
                    start_sec=segment.start_sec,
                    duration_sec=segment.duration_sec,
                    size_bytes=clip_path.stat().st_size,
                )

                with self._lock:
                    self._status.clips.append(clip_item)
                    self._status.completed_clips = len(self._status.clips)

            with self._lock:
                self._status.state = "completed"
                self._status.message = (
                    f"Готово! Нарезано клипов: {self._status.completed_clips}."
                )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._status.state = "error"
                self._status.error = str(exc)
                self._status.message = f"Ошибка: {exc}"
        finally:
            if temp_job_dir.exists():
                shutil.rmtree(temp_job_dir, ignore_errors=True)
