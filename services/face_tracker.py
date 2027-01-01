"""Умный трекинг лица спикера для динамического 9:16 кропа (OpenCV YuNet + Haar fallback)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from config import AppConfig


@dataclass(frozen=True)
class CropKeyframe:
    """Сегмент горизонтального смещения x(t) для FFmpeg crop."""

    start_sec: float
    end_sec: float
    x_start: int
    x_end: int
    is_cut: bool = False


class FaceTracker:
    """Анализирует кадры сегмента и строит плавную траекторию 9:16 кропа по лицу спикера."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._init_lock = threading.Lock()
        self._checked = False
        self._backend: str | None = None  # "yunet" | "haar" | None
        self._yunet_model: str = ""
        self._frontal_xml: str = ""
        self._profile_xml: str = ""

    def is_available(self) -> bool:
        """Проверяет наличие OpenCV и доступного детектора лиц (YuNet ONNX или Haar)."""
        with self._init_lock:
            if self._checked:
                return self._backend is not None
            self._checked = True
            try:
                import cv2  # type: ignore[import-not-found]
            except ImportError:
                self._backend = None
                return False

            # 1. Предпочитаем нейронный OpenCV YuNet (намного точнее на профилях, в очках и тёмных студиях)
            if hasattr(cv2, "FaceDetectorYN") and self._config.yunet_model_path.is_file():
                self._yunet_model = str(self._config.yunet_model_path)
                self._backend = "yunet"
                return True

            # 2. Фолбэк на встроенные Haar-каскады (OpenCV 4.x)
            haarcascades_dir = Path(getattr(getattr(cv2, "data", None), "haarcascades", ""))
            frontal = haarcascades_dir / "haarcascade_frontalface_default.xml"
            profile = haarcascades_dir / "haarcascade_profileface.xml"
            if frontal.is_file():
                self._frontal_xml = str(frontal)
                self._profile_xml = str(profile) if profile.is_file() else ""
                self._backend = "haar"
                return True

            self._backend = None
            return False

    def compute_crop_x_expression(
        self,
        source_path: Path,
        start_sec: float,
        duration_sec: float,
        src_width: int,
        src_height: int,
    ) -> str | None:
        """Возвращает FFmpeg-выражение x(t) для центрирования лица в 9:16 или None для стандартного кропа."""
        if not self._config.enable_face_tracking or not self.is_available():
            return None
        if src_width <= 0 or src_height <= 0 or duration_sec <= 0:
            return None

        target_ratio = self._config.output_width / self._config.output_height
        if (src_width / src_height) <= target_ratio + 0.04:
            return None

        crop_w = int((src_height * target_ratio) // 2) * 2
        crop_w = max(2, min(src_width, crop_w))
        max_x = src_width - crop_w
        if max_x <= 8:
            return None

        keyframes = self._track_segment(
            source_path=source_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            crop_w=crop_w,
            max_x=max_x,
        )
        if not keyframes:
            return None

        return self._build_ffmpeg_x_expr(keyframes, max_x=max_x)

    def _track_segment(
        self,
        source_path: Path,
        start_sec: float,
        duration_sec: float,
        crop_w: int,
        max_x: int,
    ) -> list[CropKeyframe]:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        yunet = None
        frontal = None
        profile = None
        if self._backend == "yunet":
            yunet = cv2.FaceDetectorYN.create(
                self._yunet_model,
                "",
                (320, 320),
                score_threshold=0.6,
                nms_threshold=0.3,
                top_k=10,
            )
        elif self._backend == "haar":
            frontal = cv2.CascadeClassifier(self._frontal_xml)
            profile = cv2.CascadeClassifier(self._profile_xml) if self._profile_xml else None

        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            return []

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 0 or fps > 240:
                fps = 25.0

            sample_fps = max(1.0, self._config.face_tracking_sample_fps)
            step_sec = 1.0 / sample_fps
            sample_times: list[float] = []
            t = 0.0
            while t < duration_sec:
                sample_times.append(t)
                t += step_sec
            if not sample_times:
                sample_times = [0.0]

            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
            current_frame_idx = int(round(start_sec * fps))

            samples: list[tuple[float, int | None, bool]] = []
            prev_small_gray = None
            prev_center_x: float | None = None
            analysis_width = 480

            for rel_t in sample_times:
                target_frame_idx = int(round((start_sec + rel_t) * fps))
                while current_frame_idx < target_frame_idx:
                    if not cap.grab():
                        break
                    current_frame_idx += 1

                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                current_frame_idx += 1

                h_orig, w_orig = frame.shape[:2]
                scale = min(1.0, analysis_width / float(w_orig))
                if scale < 1.0:
                    small = cv2.resize(
                        frame,
                        (max(16, int(w_orig * scale)), max(16, int(h_orig * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    small = frame

                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                # Детектируем склейку камеры (например, переключение ведущий ↔ гость)
                is_cut = False
                if prev_small_gray is not None and prev_small_gray.shape == gray.shape:
                    mad = float(np.mean(cv2.absdiff(gray, prev_small_gray)))
                    if mad > 26.0:
                        is_cut = True
                        prev_center_x = None
                prev_small_gray = gray

                if yunet is not None:
                    face_cx = self._detect_face_yunet(small, yunet, prev_cx=prev_center_x)
                else:
                    face_cx = self._detect_face_haar(gray, frontal, profile, prev_cx=prev_center_x)

                if face_cx is not None:
                    prev_center_x = face_cx
                    orig_cx = face_cx / scale
                    target_x = int(round(orig_cx - crop_w / 2.0))
                    target_x = max(0, min(max_x, target_x))
                    samples.append((rel_t, target_x, is_cut))
                else:
                    samples.append((rel_t, None, is_cut))
        finally:
            cap.release()

        if not samples:
            return []

        return self._samples_to_keyframes(samples, duration_sec=duration_sec, crop_w=crop_w, max_x=max_x)

    @staticmethod
    def _detect_face_yunet(frame_bgr: object, yunet: object, prev_cx: float | None) -> float | None:
        h, w = frame_bgr.shape[:2]  # type: ignore[attr-defined]
        yunet.setInputSize((w, h))  # type: ignore[attr-defined]
        _, faces = yunet.detect(frame_bgr)  # type: ignore[attr-defined]
        if faces is None or len(faces) == 0:
            return None

        candidates: list[tuple[float, float, float, float, float]] = []
        for row in faces:
            x, y, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            conf = float(row[14]) if len(row) > 14 else 1.0
            if fw < 16 or fh < 16:
                continue
            candidates.append((x, y, fw, fh, conf))

        if not candidates:
            return None

        def score_face(item: tuple[float, float, float, float, float]) -> float:
            x, y, fw, fh, conf = item
            area = fw * fh
            cx = x + fw / 2.0
            vertical_bonus = 1.15 if (y + fh / 2.0) < h * 0.72 else 0.75
            proximity_bonus = 1.0
            if prev_cx is not None:
                dist_norm = abs(cx - prev_cx) / max(1.0, float(w))
                proximity_bonus = max(0.72, 1.25 - dist_norm)
            return area * max(0.5, conf) * vertical_bonus * proximity_bonus

        best_x, _, best_w, _, _ = max(candidates, key=score_face)
        return best_x + best_w / 2.0

    @staticmethod
    def _detect_face_haar(
        gray: object,
        frontal: object,
        profile: object | None,
        prev_cx: float | None,
    ) -> float | None:
        import cv2  # type: ignore[import-not-found]

        h, w = gray.shape[:2]  # type: ignore[attr-defined]
        min_dim = max(24, int(min(h, w) * 0.085))
        candidates: list[tuple[int, int, int, int]] = []

        if frontal is not None:
            faces = frontal.detectMultiScale(  # type: ignore[attr-defined]
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(min_dim, min_dim),
            )
            if len(faces) > 0:
                candidates.extend((int(x), int(y), int(fw), int(fh)) for x, y, fw, fh in faces)

        if not candidates and profile is not None:
            prof = profile.detectMultiScale(  # type: ignore[attr-defined]
                gray,
                scaleFactor=1.12,
                minNeighbors=4,
                minSize=(min_dim, min_dim),
            )
            if len(prof) > 0:
                candidates.extend((int(x), int(y), int(fw), int(fh)) for x, y, fw, fh in prof)

            if not candidates:
                flipped = cv2.flip(gray, 1)
                prof_r = profile.detectMultiScale(  # type: ignore[attr-defined]
                    flipped,
                    scaleFactor=1.12,
                    minNeighbors=4,
                    minSize=(min_dim, min_dim),
                )
                if len(prof_r) > 0:
                    candidates.extend(
                        (int(w - (x + fw)), int(y), int(fw), int(fh))
                        for x, y, fw, fh in prof_r
                    )

        if not candidates:
            return None

        def score_face(box: tuple[int, int, int, int]) -> float:
            x, y, fw, fh = box
            area = float(fw * fh)
            cx = x + fw / 2.0
            vertical_bonus = 1.15 if (y + fh / 2.0) < h * 0.72 else 0.75
            proximity_bonus = 1.0
            if prev_cx is not None:
                dist_norm = abs(cx - prev_cx) / max(1.0, float(w))
                proximity_bonus = max(0.7, 1.25 - dist_norm)
            return area * vertical_bonus * proximity_bonus

        best_x, _, best_w, _ = max(candidates, key=score_face)
        return best_x + best_w / 2.0

    def _samples_to_keyframes(
        self,
        samples: list[tuple[float, int | None, bool]],
        duration_sec: float,
        crop_w: int,
        max_x: int,
    ) -> list[CropKeyframe]:
        center_x = max_x // 2

        shots: list[list[tuple[float, int | None]]] = []
        current_shot: list[tuple[float, int | None]] = []
        for rel_t, target_x, is_cut in samples:
            if is_cut and current_shot:
                shots.append(current_shot)
                current_shot = []
            current_shot.append((rel_t, target_x))
        if current_shot:
            shots.append(current_shot)

        resolved: list[tuple[float, int, bool]] = []
        last_global_x = center_x
        deadzone = max(14, int(crop_w * 0.045))

        for shot_idx, shot in enumerate(shots):
            detected_vals = [x for _, x in shot if x is not None]
            if not detected_vals:
                fallback_x = center_x if len(shot) >= 3 else last_global_x
                for i, (rel_t, _) in enumerate(shot):
                    resolved.append((rel_t, fallback_x, i == 0 and shot_idx > 0))
                last_global_x = fallback_x
                continue

            filled: list[int] = []
            last_known = detected_vals[0]
            for _, x in shot:
                if x is not None:
                    last_known = x
                filled.append(last_known)

            smoothed: list[int] = []
            for i in range(len(filled)):
                window = sorted(filled[max(0, i - 1) : min(len(filled), i + 2)])
                med = window[len(window) // 2]
                if not smoothed:
                    smoothed.append(med)
                else:
                    prev = smoothed[-1]
                    if abs(med - prev) <= deadzone:
                        smoothed.append(prev)
                    else:
                        ema = int(round(prev * 0.55 + med * 0.45))
                        smoothed.append(max(0, min(max_x, ema)))

            for i, ((rel_t, _), sx) in enumerate(zip(shot, smoothed)):
                resolved.append((rel_t, sx, i == 0 and shot_idx > 0))
            last_global_x = smoothed[-1]

        if not resolved:
            return []

        keyframes: list[CropKeyframe] = []
        n = len(resolved)
        for i, (rel_t, x_val, is_cut) in enumerate(resolved):
            next_t = resolved[i + 1][0] if i + 1 < n else duration_sec
            if next_t <= rel_t:
                next_t = rel_t + 0.05
            next_is_cut = resolved[i + 1][2] if i + 1 < n else True
            next_x = x_val if next_is_cut else resolved[i + 1][1]

            if (
                keyframes
                and not is_cut
                and abs(keyframes[-1].x_end - x_val) <= 10
                and abs(x_val - next_x) <= 10
                and keyframes[-1].x_start == keyframes[-1].x_end
            ):
                prev_kf = keyframes[-1]
                keyframes[-1] = CropKeyframe(
                    start_sec=prev_kf.start_sec,
                    end_sec=next_t,
                    x_start=prev_kf.x_start,
                    x_end=prev_kf.x_end,
                    is_cut=prev_kf.is_cut,
                )
            else:
                keyframes.append(
                    CropKeyframe(
                        start_sec=rel_t,
                        end_sec=next_t,
                        x_start=x_val,
                        x_end=next_x,
                        is_cut=is_cut,
                    )
                )

        while len(keyframes) > 45:
            best_idx = 0
            best_cost = float("inf")
            for i in range(len(keyframes) - 1):
                if keyframes[i + 1].is_cut:
                    continue
                cost = abs(keyframes[i].x_end - keyframes[i + 1].x_end) + (
                    keyframes[i].end_sec - keyframes[i].start_sec
                ) * 20.0
                if cost < best_cost:
                    best_cost = cost
                    best_idx = i
            a = keyframes[best_idx]
            b = keyframes[best_idx + 1]
            keyframes[best_idx : best_idx + 2] = [
                CropKeyframe(
                    start_sec=a.start_sec,
                    end_sec=b.end_sec,
                    x_start=a.x_start,
                    x_end=b.x_end,
                    is_cut=a.is_cut,
                )
            ]

        return keyframes

    @staticmethod
    def _build_ffmpeg_x_expr(keyframes: list[CropKeyframe], max_x: int) -> str:
        """Строит плоское (без глубокой рекурсии) FFmpeg-выражение для x(t)."""
        if len(keyframes) == 1 and keyframes[0].x_start == keyframes[0].x_end:
            return str(max(0, min(max_x, keyframes[0].x_start)))

        terms: list[str] = []
        last_idx = len(keyframes) - 1
        for idx, kf in enumerate(keyframes):
            x0 = max(0, min(max_x, kf.x_start))
            x1 = max(0, min(max_x, kf.x_end))
            dt = max(0.05, kf.end_sec - kf.start_sec)

            if x0 == x1:
                val_expr = str(x0)
            else:
                val_expr = f"({x0}+({x1 - x0})*(t-{kf.start_sec:.3f})/{dt:.3f})"

            if idx == 0 and last_idx == 0:
                cond = "1"
            elif idx == 0:
                cond = f"lt(t,{kf.end_sec:.3f})"
            elif idx == last_idx:
                cond = f"gte(t,{kf.start_sec:.3f})"
            else:
                cond = f"gte(t,{kf.start_sec:.3f})*lt(t,{kf.end_sec:.3f})"

            terms.append(f"{cond}*{val_expr}")

        return f"clip({'+'.join(terms)},0,{max_x})"
