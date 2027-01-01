"""Сервис анализа и нарезки видео в вертикальный формат 9:16 через ffmpeg/ffprobe."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from config import AppConfig
from i18n import DEFAULT_LANGUAGE, LocalizedRuntimeError


@dataclass(frozen=True)
class VideoInfo:
    """Параметры исходного видеофайла, полученные через ffprobe."""

    duration: float
    width: int
    height: int
    has_audio: bool


@dataclass(frozen=True)
class ClipSegment:
    """Временной отрезок для одного шортса."""

    index: int
    start_sec: float
    duration_sec: float


class ShortsCutter:
    """Нарезает видео на вертикальные клипы 9:16 и накладывает фоновый трек."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._ffmpeg = shutil.which("ffmpeg")
        self._ffprobe = shutil.which("ffprobe")

    def ensure_tools_available(self, lang: str = DEFAULT_LANGUAGE) -> None:
        """Проверяет доступность ffmpeg и ffprobe в системе."""
        self._ffmpeg = self._ffmpeg or shutil.which("ffmpeg")
        self._ffprobe = self._ffprobe or shutil.which("ffprobe")
        missing: list[str] = []
        if not self._ffmpeg:
            missing.append("ffmpeg")
        if not self._ffprobe:
            missing.append("ffprobe")
        if missing:
            raise LocalizedRuntimeError("err_tools_missing", lang=lang, missing=", ".join(missing))

    def probe_video(self, video_path: Path, lang: str = DEFAULT_LANGUAGE) -> VideoInfo:
        """Считывает длительность, разрешение и наличие аудиодорожки через ffprobe."""
        self.ensure_tools_available(lang=lang)
        assert self._ffprobe is not None

        cmd = [
            self._ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            raise LocalizedRuntimeError(
                "err_ffprobe_failed",
                lang=lang,
                detail=result.stderr.strip() or "ffprobe failed",
            )

        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise LocalizedRuntimeError("err_ffprobe_json", lang=lang) from exc

        streams = payload.get("streams", [])
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if not video_stream:
            raise LocalizedRuntimeError("err_no_video_stream", lang=lang)

        has_audio = any(s.get("codec_type") == "audio" for s in streams)

        raw_duration = payload.get("format", {}).get("duration") or video_stream.get("duration")
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError) as exc:
            raise LocalizedRuntimeError("err_no_duration", lang=lang) from exc

        if duration <= 0:
            raise LocalizedRuntimeError("err_duration_positive", lang=lang)

        return VideoInfo(
            duration=duration,
            width=int(video_stream.get("width") or 0),
            height=int(video_stream.get("height") or 0),
            has_audio=has_audio,
        )

    def plan_segments(self, duration: float, clips_count: int | None = None) -> list[ClipSegment]:
        """Рассчитывает непересекающиеся сегменты, равномерно покрывающие видео."""
        if duration <= 0:
            return []

        target_count = clips_count if clips_count is not None else self._config.target_clips_count
        target_count = max(self._config.min_clips_count, min(self._config.max_clips_count, target_count))
        min_dur = self._config.min_clip_duration
        max_dur = self._config.max_clip_duration

        if duration < min_dur:
            return [ClipSegment(index=1, start_sec=0.0, duration_sec=round(duration, 2))]

        clip_count = min(target_count, max(1, int(duration // min_dur)))
        slot_duration = duration / clip_count
        clip_duration = min(slot_duration, max_dur)

        segments: list[ClipSegment] = []
        for idx in range(clip_count):
            offset_in_slot = max(0.0, (slot_duration - clip_duration) / 2.0)
            start_sec = idx * slot_duration + offset_in_slot
            # Гарантируем, что клип не выйдет за пределы исходного ролика
            remaining = max(0.5, duration - start_sec)
            actual_duration = min(clip_duration, remaining)
            segments.append(
                ClipSegment(
                    index=idx + 1,
                    start_sec=round(start_sec, 3),
                    duration_sec=round(actual_duration, 3),
                )
            )
        return segments

    def cut_clip(
        self,
        source_path: Path,
        segment: ClipSegment,
        output_path: Path,
        has_audio: bool,
        bgm_path: Path | None = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> Path:
        """Нарезает один вертикальный клип (9:16) и при наличии подмешивает фоновый трек."""
        self.ensure_tools_available(lang=lang)
        assert self._ffmpeg is not None

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_output = output_path.with_name(f".tmp_{output_path.name}")

        use_bgm = bgm_path is not None and bgm_path.is_file()
        cmd = self._build_ffmpeg_command(
            source_path=source_path,
            segment=segment,
            output_path=temp_output,
            has_audio=has_audio,
            bgm_path=bgm_path if use_bgm else None,
        )

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            if temp_output.exists():
                temp_output.unlink(missing_ok=True)
            err_lines = [line for line in result.stderr.splitlines() if line.strip()]
            err_msg = err_lines[-1] if err_lines else "ffmpeg error"
            raise LocalizedRuntimeError(
                "err_ffmpeg_failed",
                lang=lang,
                index=segment.index,
                detail=err_msg,
            )

        os.replace(temp_output, output_path)
        return output_path

    def _build_ffmpeg_command(
        self,
        source_path: Path,
        segment: ClipSegment,
        output_path: Path,
        has_audio: bool,
        bgm_path: Path | None,
    ) -> list[str]:
        assert self._ffmpeg is not None
        width = self._config.output_width
        height = self._config.output_height
        video_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,format=yuv420p"
        )

        cmd: list[str] = [
            self._ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{segment.start_sec:.3f}",
            "-i",
            str(source_path),
        ]

        if bgm_path is not None:
            cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])

        if has_audio and bgm_path is not None:
            bgm_vol = self._config.bgm_volume
            orig_vol = self._config.original_audio_volume
            filter_complex = (
                f"[0:v]{video_filter}[vout];"
                f"[0:a]volume={orig_vol:.2f}[orig];"
                f"[1:a]volume={bgm_vol:.2f}[bgm];"
                f"[orig][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
            )
            cmd.extend(
                [
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[vout]",
                    "-map",
                    "[aout]",
                    "-t",
                    f"{segment.duration_sec:.3f}",
                ]
            )
        elif not has_audio and bgm_path is not None:
            bgm_vol = self._config.bgm_volume
            filter_complex = (
                f"[0:v]{video_filter}[vout];"
                f"[1:a]volume={bgm_vol:.2f}[aout]"
            )
            cmd.extend(
                [
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[vout]",
                    "-map",
                    "[aout]",
                    "-t",
                    f"{segment.duration_sec:.3f}",
                ]
            )
        elif has_audio:
            cmd.extend(
                [
                    "-vf",
                    video_filter,
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-t",
                    f"{segment.duration_sec:.3f}",
                ]
            )
        else:
            cmd.extend(
                [
                    "-vf",
                    video_filter,
                    "-map",
                    "0:v:0",
                    "-an",
                    "-t",
                    f"{segment.duration_sec:.3f}",
                ]
            )

        cmd.extend(
            [
                "-c:v",
                self._config.video_codec,
                "-preset",
                self._config.video_preset,
                "-crf",
                str(self._config.video_crf),
                "-movflags",
                "+faststart",
            ]
        )

        if has_audio or bgm_path is not None:
            cmd.extend(
                [
                    "-c:a",
                    self._config.audio_codec,
                    "-b:a",
                    self._config.audio_bitrate,
                ]
            )

        cmd.append(str(output_path))
        return cmd
