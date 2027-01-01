"""Оркестратор фонового скачивания и нарезки видео в шортсы."""

from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import threading
import uuid
import zipfile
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
from services.face_tracker import CropPlan, FaceTracker
from services.subtitles import SubtitleCue, SubtitleGenerator

_INVALID_FOLDER_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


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
    bgm_start_sec: float = 0.0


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
    bgm_filename: str | None = None
    bgm_is_custom: bool = False
    bgm_volume_percent: int = 12
    subtitles_enabled: bool = True
    subtitles_source: str = "none"  # none | youtube | whisper
    face_tracking_enabled: bool = False
    export_dir: str | None = None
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
            "bgm_filename": self.bgm_filename,
            "bgm_is_custom": self.bgm_is_custom,
            "bgm_volume_percent": self.bgm_volume_percent,
            "subtitles_enabled": self.subtitles_enabled,
            "subtitles_source": self.subtitles_source,
            "face_tracking_enabled": self.face_tracking_enabled,
            "export_dir": self.export_dir,
            "download_progress": self.download_progress,
            "total_clips": self.total_clips,
            "completed_clips": self.completed_clips,
            "clips": [asdict(clip) for clip in self.clips],
            "download_all_url": (
                f"/api/download-all/{self.job_id}"
                if self.job_id and self.state == "completed" and self.clips
                else None
            ),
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
        subtitle_generator: SubtitleGenerator | None = None,
        face_tracker: FaceTracker | None = None,
    ) -> None:
        self._config = config
        self._downloader = downloader
        self._cutter = cutter
        self._subtitles = subtitle_generator or SubtitleGenerator(config=config)
        self._face_tracker = face_tracker or FaceTracker(config=config)
        self._lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._custom_bgm_path: Path | None = None
        self._custom_bgm_name: str | None = None
        self._status = JobStatus(
            bgm_enabled=self._config.bgm_available,
            bgm_filename=self._config.bgm_path.name if self._config.bgm_available else None,
            bgm_is_custom=False,
            bgm_volume_percent=round(self._config.bgm_volume * 100),
            subtitles_enabled=self._config.enable_subtitles_default,
            face_tracking_enabled=self._face_tracker.is_available(),
        )

    def _active_bgm(self) -> tuple[Path | None, str | None, bool]:
        """Возвращает (path, display_name, is_custom) активного фонового трека."""
        if self._custom_bgm_path is not None and self._custom_bgm_path.is_file():
            return self._custom_bgm_path, self._custom_bgm_name or self._custom_bgm_path.name, True
        if self._config.bgm_available:
            return self._config.bgm_path, self._config.bgm_path.name, False
        return None, None, False

    def set_custom_bgm(self, filename: str, raw_bytes: bytes, lang: str = DEFAULT_LANGUAGE) -> dict:
        """Сохраняет загруженный пользователем фоновый аудиотрек."""
        norm_lang = normalize_lang(lang)
        if not raw_bytes:
            raise LocalizedValueError("err_bgm_empty", lang=norm_lang)
        if len(raw_bytes) > self._config.max_bgm_upload_bytes:
            max_mb = self._config.max_bgm_upload_bytes // (1024 * 1024)
            raise LocalizedValueError("err_bgm_size", lang=norm_lang, max_mb=max_mb)

        safe_name = Path(filename or "track.mp3").name
        ext = Path(safe_name).suffix.lower()
        if ext not in self._config.allowed_audio_extensions:
            raise LocalizedValueError(
                "err_bgm_format",
                lang=norm_lang,
                formats=", ".join(self._config.allowed_audio_extensions),
            )

        self._config.ensure_directories()
        target_path = self._config.bgm_upload_dir / f"custom_bgm_{uuid.uuid4().hex[:8]}{ext}"
        target_path.write_bytes(raw_bytes)

        with self._lock:
            old_path = self._custom_bgm_path
            self._custom_bgm_path = target_path
            self._custom_bgm_name = safe_name
            self._sync_bgm_status_locked()
            snapshot = self._build_snapshot(norm_lang)

        if old_path is not None and old_path != target_path and old_path.exists():
            old_path.unlink(missing_ok=True)
        return snapshot

    def clear_custom_bgm(self, lang: str = DEFAULT_LANGUAGE) -> dict:
        """Удаляет загруженный пользователем трек и возвращает стандартный zemlya.mp3 (если есть)."""
        norm_lang = normalize_lang(lang)
        with self._lock:
            old_path = self._custom_bgm_path
            self._custom_bgm_path = None
            self._custom_bgm_name = None
            self._sync_bgm_status_locked()
            snapshot = self._build_snapshot(norm_lang)

        if old_path is not None and old_path.exists():
            old_path.unlink(missing_ok=True)
        return snapshot

    def _sync_bgm_status_locked(self) -> None:
        path, name, is_custom = self._active_bgm()
        self._status.bgm_enabled = path is not None
        self._status.bgm_filename = name
        self._status.bgm_is_custom = is_custom

    def get_status(self, lang: str = DEFAULT_LANGUAGE) -> dict:
        """Возвращает потокобезопасный снимок текущего статуса на выбранном языке."""
        norm_lang = normalize_lang(lang)
        with self._lock:
            self._sync_bgm_status_locked()
            return self._build_snapshot(norm_lang)

    def start_job(
        self,
        url: str,
        clips_count: int | None = None,
        lang: str = DEFAULT_LANGUAGE,
        subtitles: bool | None = None,
        bgm_volume_percent: int | None = None,
    ) -> dict:
        """Запускает фоновый пайплайн скачивания и нарезки для переданной ссылки."""
        norm_lang = normalize_lang(lang)
        valid_url = self._downloader.validate_url(url, lang=norm_lang)
        requested_clips = self._validate_clips_count(clips_count, lang=norm_lang)
        vol_percent = self._validate_bgm_volume(bgm_volume_percent, lang=norm_lang)
        enable_subtitles = self._config.enable_subtitles_default if subtitles is None else bool(subtitles)
        self._cutter.ensure_tools_available(lang=norm_lang)
        self._config.ensure_directories()

        with self._lock:
            if self._status.state in {"downloading", "cutting"}:
                raise JobAlreadyRunningError(lang=norm_lang)

            bgm_path, bgm_name, bgm_is_custom = self._active_bgm()
            job_id = uuid.uuid4().hex[:12]
            self._status = JobStatus(
                job_id=job_id,
                state="downloading",
                message_key="status_preparing_download",
                source_url=valid_url,
                bgm_enabled=bgm_path is not None and vol_percent > 0,
                bgm_filename=bgm_name,
                bgm_is_custom=bgm_is_custom,
                bgm_volume_percent=vol_percent,
                subtitles_enabled=enable_subtitles,
                subtitles_source="none",
                download_progress=0.0,
                total_clips=requested_clips,
                completed_clips=0,
                clips=[],
            )
            snapshot = self._build_snapshot(norm_lang)

        worker = threading.Thread(
            target=self._run_pipeline,
            args=(job_id, valid_url, requested_clips, norm_lang, enable_subtitles, bgm_path, vol_percent / 100.0),
            name=f"shorts-worker-{job_id}",
            daemon=True,
        )
        self._worker_thread = worker
        worker.start()
        return snapshot

    def _prepare_export_dir(self, video_title: str, job_id: str) -> Path | None:
        """Создаёт папку Downloads/Video/<название_ролика> для автоэкспорта готовых клипов."""
        if not self._config.auto_export_to_downloads:
            return None
        safe_title = _INVALID_FOLDER_CHARS_RE.sub(" ", video_title or "").strip(" .")
        safe_title = re.sub(r"\s+", " ", safe_title)[:60].strip(" .")
        folder_name = f"{safe_title}_{job_id[:4]}" if safe_title else f"shorts_{job_id}"
        target_dir = self._config.export_downloads_dir / folder_name
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            return target_dir
        except OSError:
            return None
    def _validate_bgm_volume(self, vol_percent: int | None, lang: str = DEFAULT_LANGUAGE) -> int:
        if vol_percent is None:
            return round(self._config.bgm_volume * 100)
        if isinstance(vol_percent, bool) or not isinstance(vol_percent, int):
            raise LocalizedValueError("err_bgm_volume_range", lang=lang)
        if vol_percent < 0 or vol_percent > 100:
            raise LocalizedValueError("err_bgm_volume_range", lang=lang)
        return vol_percent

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

    def build_job_zip(self, job_id: str) -> tuple[Path, str] | None:
        """Мгновенно собирает ZIP-архив (ZIP_STORED) со всеми готовыми клипами задания."""
        if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
            return None

        base_resolved = self._config.output_dir.resolve()
        job_dir = (base_resolved / job_id).resolve()
        try:
            job_dir.relative_to(base_resolved)
        except ValueError:
            return None

        if not job_dir.is_dir():
            return None

        mp4_files = sorted(p for p in job_dir.glob("short_*.mp4") if p.is_file())
        if not mp4_files:
            return None

        zip_path = job_dir / f"shorts_{job_id}.zip"
        # Пересобираем только если архива нет или появились более свежие клипы
        latest_mp4_mtime = max(p.stat().st_mtime for p in mp4_files)
        if not zip_path.is_file() or zip_path.stat().st_mtime < latest_mp4_mtime:
            tmp_zip = job_dir / f".tmp_shorts_{job_id}.zip"
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                for clip_file in mp4_files:
                    zf.write(clip_file, arcname=clip_file.name)
            os.replace(tmp_zip, zip_path)

        return zip_path, f"shorts_{job_id}.zip"

    def _run_pipeline(
        self,
        job_id: str,
        url: str,
        requested_clips: int,
        lang: str = DEFAULT_LANGUAGE,
        enable_subtitles: bool = True,
        selected_bgm_path: Path | None = None,
        bgm_volume: float | None = None,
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
                download_subtitles=enable_subtitles,
            )

            video_info = self._cutter.probe_video(downloaded.file_path, lang=lang)
            segments = self._cutter.plan_segments(video_info.duration, clips_count=requested_clips)
            if not segments:
                raise LocalizedRuntimeError("err_segments_failed", lang=lang)

            all_cues: list[SubtitleCue] = []
            subtitles_source = "none"
            if enable_subtitles:
                with self._lock:
                    self._status.message_key = "status_generating_subtitles"
                    self._status.message_params = {}
                if downloaded.subtitle_path is not None:
                    all_cues = self._subtitles.load_cues_from_file(downloaded.subtitle_path)
                    if all_cues:
                        subtitles_source = "youtube"
                if not all_cues and video_info.has_audio:
                    all_cues = self._subtitles.generate_cues_via_whisper(downloaded.file_path)
                    if all_cues:
                        subtitles_source = "whisper"

            bgm_path = selected_bgm_path if (selected_bgm_path is not None and selected_bgm_path.is_file()) else None
            effective_bgm_vol = self._config.bgm_volume if bgm_volume is None else bgm_volume
            export_job_dir = self._prepare_export_dir(downloaded.title, job_id)
            face_tracking_active = self._config.enable_face_tracking and self._face_tracker.is_available()

            with self._lock:
                self._status.state = "cutting"
                self._status.video_title = downloaded.title
                self._status.download_progress = 100.0
                self._status.total_clips = len(segments)
                self._status.bgm_enabled = bgm_path is not None and effective_bgm_vol > 0.0
                self._status.subtitles_source = subtitles_source
                self._status.face_tracking_enabled = face_tracking_active
                self._status.export_dir = str(export_job_dir) if export_job_dir is not None else None
                self._status.message_key = "status_cutting_init"
                self._status.message_params = {"total": len(segments)}

            total_segments = len(segments)
            bgm_offsets = [0.0] * total_segments
            if bgm_path is not None and effective_bgm_vol > 0.0 and self._config.random_bgm_start:
                bgm_dur = self._cutter.probe_audio_duration(bgm_path)
                bgm_offsets = self._cutter.plan_bgm_offsets(total_segments, bgm_dur)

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
                clip_ass_path: Path | None = None
                if all_cues:
                    clip_ass_path = self._subtitles.build_clip_ass(
                        all_cues=all_cues,
                        segment_start=segment.start_sec,
                        segment_duration=segment.duration_sec,
                        output_ass_path=temp_job_dir / f"short_{segment.index:02d}.ass",
                    )

                crop_plan: CropPlan | None = None
                if face_tracking_active:
                    crop_plan = self._face_tracker.compute_crop_plan(
                        source_path=downloaded.file_path,
                        start_sec=segment.start_sec,
                        duration_sec=segment.duration_sec,
                        src_width=video_info.width,
                        src_height=video_info.height,
                    )

                # В гибридном режиме равномерно распределяем клипы между GPU и CPU
                prefer_gpu = hw.gpu_backend is not None and (
                    not use_hybrid or (segment.index % 2 == 1)
                )
                bgm_offset = bgm_offsets[segment.index - 1] if segment.index - 1 < len(bgm_offsets) else 0.0
                self._cutter.cut_clip(
                    source_path=downloaded.file_path,
                    segment=segment,
                    output_path=clip_path,
                    has_audio=video_info.has_audio,
                    bgm_path=bgm_path,
                    lang=lang,
                    video_info=video_info,
                    prefer_gpu=prefer_gpu,
                    subtitle_path=clip_ass_path,
                    bgm_volume=effective_bgm_vol,
                    crop_plan=crop_plan,
                    bgm_start_sec=bgm_offset,
                )

                # Автоматически сохраняем готовый клип в Downloads/Video/<папка_ролика>/
                if export_job_dir is not None:
                    try:
                        shutil.copy2(clip_path, export_job_dir / filename)
                    except OSError:
                        pass
                return ClipItem(
                    index=segment.index,
                    filename=filename,
                    url=f"/clips/{job_id}/{filename}",
                    download_url=f"/clips/{job_id}/{filename}?download=1",
                    start_sec=segment.start_sec,
                    duration_sec=segment.duration_sec,
                    size_bytes=clip_path.stat().st_size,
                    bgm_start_sec=bgm_offset,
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
