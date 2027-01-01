"""Сервис анализа и нарезки видео в формат 9:16 через ffmpeg/ffprobe с автодетектом GPU/CPU."""

from __future__ import annotations

import json
import os
import random
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from config import AppConfig
from i18n import DEFAULT_LANGUAGE, LocalizedRuntimeError
from services.face_tracker import CropPlan

_CUVID_DECODERS: dict[str, str] = {
    "h264": "h264_cuvid",
    "hevc": "hevc_cuvid",
    "vp9": "vp9_cuvid",
    "av1": "av1_cuvid",
}

_CUVID_SAFE_PIX_FMTS: set[str] = {
    "yuv420p",
    "yuvj420p",
    "nv12",
}
_SUBPROCESS_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class VideoInfo:
    """Параметры исходного видеофайла, полученные через ffprobe."""

    duration: float
    width: int
    height: int
    has_audio: bool
    video_codec: str = ""
    pix_fmt: str = ""


@dataclass(frozen=True)
class ClipSegment:
    """Временной отрезок для одного шортса."""

    index: int
    start_sec: float
    duration_sec: float


@dataclass(frozen=True)
class HardwareProfile:
    """Автоматически определённые возможности аппаратного ускорения на текущей системе."""

    gpu_backend: str | None = None  # "nvenc" | "videotoolbox" | "amf" | "qsv" | None
    gpu_encoder: str | None = None  # "h264_nvenc" | "h264_videotoolbox" | "h264_amf" | "h264_qsv" | None
    cuda_available: bool = False
    cuvid_decoders: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        if self.gpu_backend == "nvenc":
            extras = "CUDA + CUVID + NVENC" if self.cuda_available and self.cuvid_decoders else "NVENC"
            return f"NVIDIA ({extras})"
        if self.gpu_backend == "videotoolbox":
            return "Apple (VideoToolbox)"
        if self.gpu_backend == "amf":
            return "AMD (AMF)"
        if self.gpu_backend == "qsv":
            return "Intel (QuickSync)"
        return "CPU (libx264)"


class ShortsCutter:
    """Нарезает видео на вертикальные клипы 9:16 с автодетектом GPU (NVIDIA/AMD/Intel) и CPU-фолбэком."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._ffmpeg = config.resolve_binary("ffmpeg")
        self._ffprobe = config.resolve_binary("ffprobe")
        self._hw_lock = threading.Lock()
        self._hw_profile: HardwareProfile | None = None
        self._gpu_semaphore = threading.Semaphore(max(1, config.max_gpu_concurrent_jobs))

    def ensure_tools_available(self, lang: str = DEFAULT_LANGUAGE) -> None:
        """Проверяет доступность ffmpeg и ffprobe (в бандле для frozen-сборки)."""
        self._ffmpeg = self._ffmpeg or self._config.resolve_binary("ffmpeg")
        self._ffprobe = self._ffprobe or self._config.resolve_binary("ffprobe")
        missing: list[str] = []
        if not self._ffmpeg:
            missing.append("ffmpeg")
        if not self._ffprobe:
            missing.append("ffprobe")
        if missing:
            raise LocalizedRuntimeError("err_tools_missing", lang=lang, missing=", ".join(missing))

    def detect_hardware(self) -> HardwareProfile:
        """Автоматически определяет рабочее GPU-ускорение на текущей машине (кешируется)."""
        with self._hw_lock:
            if self._hw_profile is not None:
                return self._hw_profile

            if not self._config.enable_hw_accel:
                self._hw_profile = HardwareProfile()
                return self._hw_profile

            self._ffmpeg = self._ffmpeg or self._config.resolve_binary("ffmpeg")
            if not self._ffmpeg:
                self._hw_profile = HardwareProfile()
                return self._hw_profile

            # 1. Проверяем NVIDIA NVENC (с 256x256, т.к. у NVENC минимальная ширина 145px)
            if self._probe_encoder(["-c:v", "h264_nvenc", "-preset", "p1"]):
                decoders_text = self._run_ffmpeg_query(["-hide_banner", "-decoders"])
                hwaccels_text = self._run_ffmpeg_query(["-hide_banner", "-hwaccels"])
                cuda_ok = "cuda" in hwaccels_text.lower()
                cuvid = tuple(
                    dec for dec in _CUVID_DECODERS.values() if dec in decoders_text
                )
                self._hw_profile = HardwareProfile(
                    gpu_backend="nvenc",
                    gpu_encoder="h264_nvenc",
                    cuda_available=cuda_ok,
                    cuvid_decoders=cuvid,
                )
                return self._hw_profile

            # 2. Проверяем Apple VideoToolbox (macOS M1/M2/M3/M4 и Intel Mac)
            if self._probe_encoder(["-c:v", "h264_videotoolbox", "-q:v", "65"]):
                self._hw_profile = HardwareProfile(
                    gpu_backend="videotoolbox",
                    gpu_encoder="h264_videotoolbox",
                )
                return self._hw_profile

            # 3. Проверяем AMD AMF
            if self._probe_encoder(["-c:v", "h264_amf", "-quality", "speed"]):
                self._hw_profile = HardwareProfile(
                    gpu_backend="amf",
                    gpu_encoder="h264_amf",
                )
                return self._hw_profile

            # 3. Проверяем Intel QuickSync
            if self._probe_encoder(["-c:v", "h264_qsv", "-preset", "veryfast"]):
                self._hw_profile = HardwareProfile(
                    gpu_backend="qsv",
                    gpu_encoder="h264_qsv",
                )
                return self._hw_profile

            self._hw_profile = HardwareProfile()
            return self._hw_profile

    def _run_ffmpeg_query(self, args: list[str]) -> str:
        assert self._ffmpeg is not None
        try:
            res = subprocess.run(
                [self._ffmpeg, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
                creationflags=_SUBPROCESS_FLAGS,
            )
            return res.stdout or ""
        except (OSError, subprocess.SubprocessError):
            return ""

    def _probe_encoder(self, enc_args: list[str]) -> bool:
        assert self._ffmpeg is not None
        cmd = [
            self._ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            *enc_args,
            "-f",
            "null",
            "-",
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=8,
                check=False,
                creationflags=_SUBPROCESS_FLAGS,
            )
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def probe_video(self, video_path: Path, lang: str = DEFAULT_LANGUAGE) -> VideoInfo:
        """Считывает длительность, разрешение, кодек и наличие аудиодорожки через ffprobe."""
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
            creationflags=_SUBPROCESS_FLAGS,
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
            video_codec=str(video_stream.get("codec_name") or "").lower(),
            pix_fmt=str(video_stream.get("pix_fmt") or "").lower(),
        )

    def probe_audio_duration(self, audio_path: Path) -> float | None:
        """Возвращает длительность аудиофайла в секундах через ffprobe (или None при ошибке)."""
        self.ensure_tools_available()
        assert self._ffprobe is not None
        if not audio_path.is_file():
            return None
        cmd = [
            self._ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                check=False,
                creationflags=_SUBPROCESS_FLAGS,
            )
            if res.returncode != 0:
                return None
            dur = float(res.stdout.strip())
            return dur if dur > 0 else None
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    @staticmethod
    def plan_bgm_offsets(clip_count: int, audio_duration: float | None) -> list[float]:
        """Генерирует разные непересекающиеся случайные точки старта по всей длине трека."""
        if clip_count <= 0:
            return []
        if not audio_duration or audio_duration <= 2.0:
            return [0.0] * clip_count

        # Делим трек на clip_count зон и берём случайный сдвиг в каждой, затем перемешиваем —
        # так ни один клип не начнётся с одного и того же места трека.
        usable_dur = max(1.0, audio_duration - 1.0)
        zone = usable_dur / clip_count
        offsets: list[float] = []
        for idx in range(clip_count):
            low = idx * zone
            high = min(usable_dur, (idx + 1) * zone)
            # Первую зону слегка сдвигаем от 0:00, чтобы трек не начинался однообразно с нуля
            if idx == 0 and usable_dur > 10.0:
                low = min(high * 0.5, 3.0)
            offsets.append(round(random.uniform(low, max(low, high)), 2))
        random.shuffle(offsets)
        return offsets

    def plan_segments(self, duration: float, clips_count: int | None = None) -> list[ClipSegment]:
        """Рассчитывает непересекающиеся сегменты со случайной длительностью от 15 до 60 сек."""
        if duration <= 0:
            return []

        target_count = clips_count if clips_count is not None else self._config.target_clips_count
        target_count = max(self._config.min_clips_count, min(self._config.max_clips_count, target_count))
        min_dur = self._config.min_clip_duration
        rand_min = self._config.random_clip_min_duration
        rand_max = min(self._config.random_clip_max_duration, self._config.max_clip_duration)

        if duration < min_dur:
            return [ClipSegment(index=1, start_sec=0.0, duration_sec=round(duration, 2))]

        clip_count = min(target_count, max(1, int(duration // min_dur)))
        slot_duration = duration / clip_count

        segments: list[ClipSegment] = []
        for idx in range(clip_count):
            upper = min(slot_duration, rand_max)
            lower = min(upper, rand_min)
            if upper > lower + 0.5:
                clip_duration = round(random.uniform(lower, upper), 1)
            else:
                clip_duration = upper

            slack = max(0.0, slot_duration - clip_duration)
            offset_in_slot = random.uniform(0.0, slack) if slack > 0.5 else slack / 2.0
            start_sec = idx * slot_duration + offset_in_slot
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
        video_info: VideoInfo | None = None,
        prefer_gpu: bool = True,
        subtitle_path: Path | None = None,
        bgm_volume: float | None = None,
        crop_plan: CropPlan | None = None,
        bgm_start_sec: float = 0.0,
    ) -> Path:
        """Нарезает один вертикальный клип (9:16), используя GPU при наличии с безопасным фолбэком на CPU."""
        self.ensure_tools_available(lang=lang)
        assert self._ffmpeg is not None

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_output = output_path.with_name(f".tmp_{output_path.name}")
        effective_bgm_vol = self._config.bgm_volume if bgm_volume is None else max(0.0, min(1.0, bgm_volume))
        use_bgm = bgm_path is not None and bgm_path.is_file() and effective_bgm_vol > 0.0
        effective_bgm = bgm_path if use_bgm else None
        effective_sub = subtitle_path if (subtitle_path is not None and subtitle_path.is_file()) else None
        safe_bgm_start = max(0.0, bgm_start_sec)

        hw = self.detect_hardware() if prefer_gpu else HardwareProfile()
        if prefer_gpu and hw.gpu_backend is not None:
            gpu_cmd = self._build_gpu_command(
                source_path=source_path,
                segment=segment,
                output_path=temp_output,
                has_audio=has_audio,
                bgm_path=effective_bgm,
                hw=hw,
                video_info=video_info,
                subtitle_path=effective_sub,
                bgm_volume=effective_bgm_vol,
                crop_plan=crop_plan,
                bgm_start_sec=safe_bgm_start,
            )
            with self._gpu_semaphore:
                gpu_result = subprocess.run(
                    gpu_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    creationflags=_SUBPROCESS_FLAGS,
                )
            if gpu_result.returncode == 0 and temp_output.is_file() and temp_output.stat().st_size > 0:
                os.replace(temp_output, output_path)
                return output_path
            if temp_output.exists():
                temp_output.unlink(missing_ok=True)

        cpu_cmd = self._build_cpu_command(
            source_path=source_path,
            segment=segment,
            output_path=temp_output,
            has_audio=has_audio,
            bgm_path=effective_bgm,
            subtitle_path=effective_sub,
            bgm_volume=effective_bgm_vol,
            crop_plan=crop_plan,
            bgm_start_sec=safe_bgm_start,
        )
        result = subprocess.run(
            cpu_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=_SUBPROCESS_FLAGS,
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

    def _compute_cuvid_crop(self, width: int, height: int) -> str | None:
        """Рассчитывает параметры -crop top x bottom x left x right для центрального кропа 9:16."""
        if width < 256 or height < 256:
            return None
        target_ratio = self._config.output_width / self._config.output_height
        src_ratio = width / height
        if src_ratio > target_ratio:
            crop_w = int((height * target_ratio) // 2) * 2
            crop_w = max(2, min(width, crop_w))
            total_x = width - crop_w
            left = (total_x // 4) * 2
            right = total_x - left
            return f"0x0x{left}x{right}"
        crop_h = int((width / target_ratio) // 2) * 2
        crop_h = max(2, min(height, crop_h))
        total_y = height - crop_h
        top = (total_y // 4) * 2
        bottom = total_y - top
        return f"{top}x{bottom}x0x0"

    @staticmethod
    def _escape_filter_path(path: Path) -> str:
        """Экранирует путь для FFmpeg filtergraph (включая Windows-диски C\\:/...)."""
        posix = path.resolve().as_posix()
        return (
            posix.replace("\\", "\\\\")
            .replace(":", r"\:")
            .replace("'", r"\'")
            .replace("[", r"\[")
            .replace("]", r"\]")
            .replace(",", r"\,")
            .replace(";", r"\;")
        )

    def _build_software_video_filter(
        self,
        subtitle_path: Path | None,
        crop_plan: CropPlan | None = None,
    ) -> str:
        width = self._config.output_width
        height = self._config.output_height
        if crop_plan is not None:
            crop_filter = (
                f"crop=w={crop_plan.crop_w}:h={crop_plan.crop_h}:"
                f"x='{crop_plan.x_expr}':y='{crop_plan.y_expr}'"
            )
        else:
            crop_filter = "crop='min(iw,trunc(ih*9/16/2)*2)':'min(ih,trunc(iw*16/9/2)*2)'"

        parts = [
            crop_filter,
            f"scale={width}:{height}:flags=fast_bilinear",
            "setsar=1",
        ]
        if subtitle_path is not None:
            escaped = self._escape_filter_path(subtitle_path)
            parts.append(f"ass=filename='{escaped}'")
        parts.append("format=yuv420p")
        return ",".join(parts)

    def _build_gpu_command(
        self,
        source_path: Path,
        segment: ClipSegment,
        output_path: Path,
        has_audio: bool,
        bgm_path: Path | None,
        hw: HardwareProfile,
        video_info: VideoInfo | None,
        subtitle_path: Path | None = None,
        bgm_volume: float | None = None,
        crop_plan: CropPlan | None = None,
        bgm_start_sec: float = 0.0,
    ) -> list[str]:
        assert self._ffmpeg is not None
        width = self._config.output_width
        height = self._config.output_height

        # Полный zero-copy CUDA/CUVID используем, когда не нужны динамический face-crop и ASS-субтитры
        cuvid_decoder: str | None = None
        cuvid_crop: str | None = None
        if (
            subtitle_path is None
            and crop_plan is None
            and hw.gpu_backend == "nvenc"
            and hw.cuda_available
            and video_info is not None
            and (not video_info.pix_fmt or video_info.pix_fmt in _CUVID_SAFE_PIX_FMTS)
        ):
            candidate_dec = _CUVID_DECODERS.get(video_info.video_codec)
            if candidate_dec and candidate_dec in hw.cuvid_decoders:
                cuvid_crop = self._compute_cuvid_crop(video_info.width, video_info.height)
                if cuvid_crop is not None:
                    cuvid_decoder = candidate_dec

        cmd: list[str] = [
            self._ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
        ]

        if cuvid_decoder and cuvid_crop:
            cmd.extend(
                [
                    "-hwaccel",
                    "cuda",
                    "-hwaccel_output_format",
                    "cuda",
                    "-c:v",
                    cuvid_decoder,
                    "-crop",
                    cuvid_crop,
                    "-resize",
                    f"{width}x{height}",
                ]
            )
        elif hw.gpu_backend == "nvenc" and hw.cuda_available:
            cmd.extend(["-hwaccel", "cuda"])

        cmd.extend(["-ss", f"{segment.start_sec:.3f}", "-i", str(source_path)])

        if bgm_path is not None:
            cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])

        if cuvid_decoder and cuvid_crop:
            self._append_audio_mapping_zerocopy(cmd, segment, has_audio, bgm_path, bgm_volume, bgm_start_sec)
        else:
            video_filter = self._build_software_video_filter(subtitle_path, crop_plan=crop_plan)
            self._append_filter_and_mapping(cmd, video_filter, segment, has_audio, bgm_path, bgm_volume, bgm_start_sec)

        if hw.gpu_backend == "nvenc":
            cmd.extend(
                [
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p4",
                    "-tune",
                    "hq",
                    "-rc",
                    "vbr",
                    "-cq",
                    str(self._config.video_crf),
                    "-b:v",
                    "0",
                    "-spatial-aq",
                    "1",
                    "-temporal-aq",
                    "1",
                    "-bf",
                    "3",
                ]
            )
        elif hw.gpu_backend == "videotoolbox":
            cmd.extend(
                [
                    "-c:v",
                    "h264_videotoolbox",
                    "-q:v",
                    "58",
                    "-realtime",
                    "true",
                ]
            )
        elif hw.gpu_backend == "amf":
            cmd.extend(
                [
                    "-c:v",
                    "h264_amf",
                    "-quality",
                    "balanced",
                    "-rc",
                    "cqp",
                    "-qp_i",
                    str(self._config.video_crf),
                    "-qp_p",
                    str(self._config.video_crf),
                ]
            )
        elif hw.gpu_backend == "qsv":
            cmd.extend(
                [
                    "-c:v",
                    "h264_qsv",
                    "-preset",
                    "faster",
                    "-global_quality",
                    str(self._config.video_crf),
                ]
            )

        cmd.extend(["-movflags", "+faststart"])
        if has_audio or bgm_path is not None:
            cmd.extend(["-c:a", self._config.audio_codec, "-b:a", self._config.audio_bitrate])
        cmd.append(str(output_path))
        return cmd

    def _build_cpu_command(
        self,
        source_path: Path,
        segment: ClipSegment,
        output_path: Path,
        has_audio: bool,
        bgm_path: Path | None,
        subtitle_path: Path | None = None,
        bgm_volume: float | None = None,
        crop_plan: CropPlan | None = None,
        bgm_start_sec: float = 0.0,
    ) -> list[str]:
        assert self._ffmpeg is not None
        video_filter = self._build_software_video_filter(subtitle_path, crop_plan=crop_plan)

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

        self._append_filter_and_mapping(cmd, video_filter, segment, has_audio, bgm_path, bgm_volume, bgm_start_sec)

        cmd.extend(
            [
                "-threads",
                str(self._config.ffmpeg_threads_per_worker),
                "-c:v",
                self._config.video_codec,
                "-preset",
                self._config.video_preset,
                "-profile:v",
                "high",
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

    @staticmethod
    def _build_bgm_filter_chain(bgm_vol: float, bgm_start_sec: float, out_label: str) -> str:
        if bgm_start_sec > 0.05:
            return f"[1:a]atrim=start={bgm_start_sec:.3f},asetpts=PTS-STARTPTS,volume={bgm_vol:.2f}[{out_label}]"
        return f"[1:a]volume={bgm_vol:.2f}[{out_label}]"

    def _append_audio_mapping_zerocopy(
        self,
        cmd: list[str],
        segment: ClipSegment,
        has_audio: bool,
        bgm_path: Path | None,
        bgm_volume: float | None = None,
        bgm_start_sec: float = 0.0,
    ) -> None:
        bgm_vol = self._config.bgm_volume if bgm_volume is None else bgm_volume
        if has_audio and bgm_path is not None:
            orig_vol = self._config.original_audio_volume
            bgm_chain = self._build_bgm_filter_chain(bgm_vol, bgm_start_sec, "bgm")
            filter_complex = (
                f"[0:a]volume={orig_vol:.2f}[orig];"
                f"{bgm_chain};"
                "[orig][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
            )
            cmd.extend(["-filter_complex", filter_complex, "-map", "0:v:0", "-map", "[aout]"])
        elif not has_audio and bgm_path is not None:
            bgm_chain = self._build_bgm_filter_chain(bgm_vol, bgm_start_sec, "aout")
            cmd.extend(["-filter_complex", bgm_chain, "-map", "0:v:0", "-map", "[aout]"])
        elif has_audio:
            cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
        else:
            cmd.extend(["-map", "0:v:0", "-an"])
        cmd.extend(["-t", f"{segment.duration_sec:.3f}"])

    def _append_filter_and_mapping(
        self,
        cmd: list[str],
        video_filter: str,
        segment: ClipSegment,
        has_audio: bool,
        bgm_path: Path | None,
        bgm_volume: float | None = None,
        bgm_start_sec: float = 0.0,
    ) -> None:
        bgm_vol = self._config.bgm_volume if bgm_volume is None else bgm_volume
        if has_audio and bgm_path is not None:
            orig_vol = self._config.original_audio_volume
            bgm_chain = self._build_bgm_filter_chain(bgm_vol, bgm_start_sec, "bgm")
            filter_complex = (
                f"[0:v]{video_filter}[vout];"
                f"[0:a]volume={orig_vol:.2f}[orig];"
                f"{bgm_chain};"
                "[orig][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
            )
            cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]", "-map", "[aout]"])
        elif not has_audio and bgm_path is not None:
            bgm_chain = self._build_bgm_filter_chain(bgm_vol, bgm_start_sec, "aout")
            filter_complex = f"[0:v]{video_filter}[vout];{bgm_chain}"
            cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]", "-map", "[aout]"])
        elif has_audio:
            cmd.extend(["-vf", video_filter, "-map", "0:v:0", "-map", "0:a:0"])
        else:
            cmd.extend(["-vf", video_filter, "-map", "0:v:0", "-an"])
        cmd.extend(["-t", f"{segment.duration_sec:.3f}"])
