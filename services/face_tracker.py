"""Умный трекинг спикера для 9:16 кропа: 5-точечные ориентиры (глаза/нос/рот), Active Speaker по рту и фильтр Калмана."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from config import AppConfig


@dataclass(frozen=True)
class CropKeyframe:
    """Сегмент смещения окна кропа (x(t), y(t)) для FFmpeg."""

    start_sec: float
    end_sec: float
    x_start: int
    x_end: int
    y_start: int
    y_end: int
    is_cut: bool = False


@dataclass(frozen=True)
class CropPlan:
    """Итоговый план динамического 9:16 кропа (размер окна и выражения x(t), y(t))."""

    crop_w: int
    crop_h: int
    x_expr: str
    y_expr: str


@dataclass
class _DetectedFace:
    """Распознанное лицо с точным якорем по глазам, носу и рту."""

    box_x: float
    box_y: float
    box_w: float
    box_h: float
    anchor_x: float
    anchor_y: float
    mouth_x: float
    mouth_y: float
    conf: float


class _Kalman1D:
    """Лёгкий 1D фильтр Калмана для плавного следования камеры без дрожания и запаздывания."""

    def __init__(self, initial_val: float, process_var: float = 65.0, measure_var: float = 35.0) -> None:
        self._x = initial_val
        self._p = 100.0
        self._q = process_var
        self._r = measure_var

    def update(self, measurement: float) -> float:
        # Predict
        self._p += self._q
        # Update
        k = self._p / (self._p + self._r)
        self._x += k * (measurement - self._x)
        self._p *= (1.0 - k)
        return self._x


class FaceTracker:
    """Анализирует видео через OpenCV Zoo YuNet (5 landmarks) и центрирует глаза, нос и рот в 9:16."""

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

            if hasattr(cv2, "FaceDetectorYN") and self._config.yunet_model_path.is_file():
                self._yunet_model = str(self._config.yunet_model_path)
                self._backend = "yunet"
                return True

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

    def compute_crop_plan(
        self,
        source_path: Path,
        start_sec: float,
        duration_sec: float,
        src_width: int,
        src_height: int,
    ) -> CropPlan | None:
        """Строит точный план 9:16 кропа (w, h, x(t), y(t)), удерживающий глаза/нос/рот в центре кадра."""
        if not self._config.enable_face_tracking or not self.is_available():
            return None
        if src_width <= 0 or src_height <= 0 or duration_sec <= 0:
            return None

        target_ratio = self._config.output_width / self._config.output_height
        if (src_width / src_height) <= target_ratio + 0.04:
            return None

        raw_samples = self._sample_face_anchors(
            source_path=source_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            src_width=src_width,
            src_height=src_height,
        )
        if not raw_samples:
            return None

        detected_ys = [ay for _, _, ay, _ in raw_samples if ay is not None]
        # Если лицо смещено вверх или вниз от центра (например, сидит в верхней трети кадра),
        # применяем мягкий зум (до 1.18x), чтобы точно отцентрировать глаза/нос/рот и по вертикали.
        zoom = 1.0
        if detected_ys:
            median_y_norm = sorted(detected_ys)[len(detected_ys) // 2] / float(src_height)
            if median_y_norm < 0.36 or median_y_norm > 0.60:
                zoom = 1.18

        crop_h = int((src_height / zoom) // 2) * 2
        crop_h = max(2, min(src_height, crop_h))
        crop_w = int((crop_h * target_ratio) // 2) * 2
        crop_w = max(2, min(src_width, crop_w))
        max_x = max(0, src_width - crop_w)
        max_y = max(0, src_height - crop_h)
        if max_x <= 4 and max_y <= 4:
            return None

        # Конвертируем координаты (глаза+нос+рот) в координаты левого верхнего угла окна кропа,
        # чтобы ориентиры лица оказались ровно по центру кадра (50% X, 46% Y — комфортный центр над субтитрами)
        target_samples: list[tuple[float, int | None, int | None, bool]] = []
        for rel_t, ax, ay, is_cut in raw_samples:
            if ax is not None and ay is not None:
                tx = int(round(ax - crop_w * 0.50))
                ty = int(round(ay - crop_h * 0.46))
                tx = max(0, min(max_x, tx))
                ty = max(0, min(max_y, ty))
                target_samples.append((rel_t, tx, ty, is_cut))
            else:
                target_samples.append((rel_t, None, None, is_cut))

        keyframes = self._samples_to_keyframes(
            samples=target_samples,
            duration_sec=duration_sec,
            crop_w=crop_w,
            max_x=max_x,
            max_y=max_y,
        )
        if not keyframes:
            return None

        x_expr = self._build_ffmpeg_axis_expr(keyframes, axis="x", max_val=max_x)
        y_expr = self._build_ffmpeg_axis_expr(keyframes, axis="y", max_val=max_y)
        return CropPlan(crop_w=crop_w, crop_h=crop_h, x_expr=x_expr, y_expr=y_expr)

    def _sample_face_anchors(
        self,
        source_path: Path,
        start_sec: float,
        duration_sec: float,
        src_width: int,
        src_height: int,
    ) -> list[tuple[float, float | None, float | None, bool]]:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        yunet = None
        frontal = None
        profile = None
        if self._backend == "yunet":
            yunet = cv2.FaceDetectorYN.create(
                self._yunet_model,
                "",
                (640, 360),
                score_threshold=0.45,
                nms_threshold=0.3,
                top_k=12,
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

            sample_fps = max(2.0, self._config.face_tracking_sample_fps)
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

            samples: list[tuple[float, float | None, float | None, bool]] = []
            prev_small_gray = None
            prev_anchor_x: float | None = None
            analysis_width = 640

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

                # Детектируем резкую склейку камеры (ведущий ↔ гость)
                is_cut = False
                if prev_small_gray is not None and prev_small_gray.shape == gray.shape:
                    mad = float(np.mean(cv2.absdiff(gray, prev_small_gray)))
                    if mad > 24.0:
                        is_cut = True
                        prev_anchor_x = None

                if yunet is not None:
                    faces = self._detect_faces_yunet(small, yunet)
                else:
                    faces = self._detect_faces_haar(gray, frontal, profile)

                chosen = self._select_active_speaker(
                    faces=faces,
                    gray=gray,
                    prev_gray=None if is_cut else prev_small_gray,
                    prev_anchor_x=prev_anchor_x,
                )
                prev_small_gray = gray

                if chosen is not None:
                    prev_anchor_x = chosen.anchor_x
                    orig_ax = max(0.0, min(float(src_width), chosen.anchor_x / scale))
                    orig_ay = max(0.0, min(float(src_height), chosen.anchor_y / scale))
                    samples.append((rel_t, orig_ax, orig_ay, is_cut))
                else:
                    samples.append((rel_t, None, None, is_cut))
        finally:
            cap.release()

        return samples

    @staticmethod
    def _detect_faces_yunet(frame_bgr: object, yunet: object) -> list[_DetectedFace]:
        h, w = frame_bgr.shape[:2]  # type: ignore[attr-defined]
        yunet.setInputSize((w, h))  # type: ignore[attr-defined]
        _, raw_faces = yunet.detect(frame_bgr)  # type: ignore[attr-defined]
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[_DetectedFace] = []
        for row in raw_faces:
            bx, by, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            conf = float(row[14]) if len(row) > 14 else 1.0
            if bw < 16 or bh < 16:
                continue

            # 5 точных ориентиров YuNet: правый глаз, левый глаз, кончик носа, правый и левый уголки рта
            if len(row) >= 14:
                rx, ry = float(row[4]), float(row[5])
                lx, ly = float(row[6]), float(row[7])
                nx, ny = float(row[8]), float(row[9])
                rmx, rmy = float(row[10]), float(row[11])
                lmx, lmy = float(row[12]), float(row[13])

                eyes_x = (rx + lx) * 0.5
                eyes_y = (ry + ly) * 0.5
                mouth_x = (rmx + lmx) * 0.5
                mouth_y = (rmy + lmy) * 0.5

                # Якорь строго в центре треугольника глаза + нос + рот
                anchor_x = 0.45 * nx + 0.30 * eyes_x + 0.25 * mouth_x
                anchor_y = 0.45 * ny + 0.30 * eyes_y + 0.25 * mouth_y

                # Защита от артефактных координат вне рамки лица
                if not (bx - bw * 0.25 <= anchor_x <= bx + bw * 1.25):
                    anchor_x = bx + bw * 0.5
                if not (by - bh * 0.25 <= anchor_y <= by + bh * 1.25):
                    anchor_y = by + bh * 0.48
            else:
                anchor_x = bx + bw * 0.5
                anchor_y = by + bh * 0.48
                mouth_x = bx + bw * 0.5
                mouth_y = by + bh * 0.72

            results.append(
                _DetectedFace(
                    box_x=bx,
                    box_y=by,
                    box_w=bw,
                    box_h=bh,
                    anchor_x=anchor_x,
                    anchor_y=anchor_y,
                    mouth_x=mouth_x,
                    mouth_y=mouth_y,
                    conf=conf,
                )
            )
        return results

    @staticmethod
    def _detect_faces_haar(
        gray: object,
        frontal: object,
        profile: object | None,
    ) -> list[_DetectedFace]:
        import cv2  # type: ignore[import-not-found]

        h, w = gray.shape[:2]  # type: ignore[attr-defined]
        min_dim = max(24, int(min(h, w) * 0.08))
        boxes: list[tuple[int, int, int, int]] = []

        if frontal is not None:
            faces = frontal.detectMultiScale(  # type: ignore[attr-defined]
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(min_dim, min_dim),
            )
            if len(faces) > 0:
                boxes.extend((int(x), int(y), int(fw), int(fh)) for x, y, fw, fh in faces)

        if not boxes and profile is not None:
            prof = profile.detectMultiScale(  # type: ignore[attr-defined]
                gray,
                scaleFactor=1.12,
                minNeighbors=4,
                minSize=(min_dim, min_dim),
            )
            if len(prof) > 0:
                boxes.extend((int(x), int(y), int(fw), int(fh)) for x, y, fw, fh in prof)

            if not boxes:
                flipped = cv2.flip(gray, 1)
                prof_r = profile.detectMultiScale(  # type: ignore[attr-defined]
                    flipped,
                    scaleFactor=1.12,
                    minNeighbors=4,
                    minSize=(min_dim, min_dim),
                )
                if len(prof_r) > 0:
                    boxes.extend(
                        (int(w - (x + fw)), int(y), int(fw), int(fh))
                        for x, y, fw, fh in prof_r
                    )

        return [
            _DetectedFace(
                box_x=float(x),
                box_y=float(y),
                box_w=float(fw),
                box_h=float(fh),
                anchor_x=x + fw * 0.5,
                anchor_y=y + fh * 0.48,
                mouth_x=x + fw * 0.5,
                mouth_y=y + fh * 0.72,
                conf=0.8,
            )
            for x, y, fw, fh in boxes
        ]

    @staticmethod
    def _select_active_speaker(
        faces: list[_DetectedFace],
        gray: object,
        prev_gray: object | None,
        prev_anchor_x: float | None,
    ) -> _DetectedFace | None:
        """Выбирает активного спикера по размеру лица (ближний план), движению рта и плавности."""
        if not faces:
            return None
        if len(faces) == 1:
            return faces[0]

        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        h, w = gray.shape[:2]  # type: ignore[attr-defined]

        def score(face: _DetectedFace) -> float:
            area = face.box_w * face.box_h
            # Крупный план спикера получает явный приоритет перед мелкими лицами зрителей в зале
            size_score = area ** 1.25

            # Оцениваем активность движения в области рта (Active Speaker Detection)
            mouth_boost = 1.0
            if prev_gray is not None and prev_gray.shape == gray.shape:  # type: ignore[attr-defined]
                rw = max(8, int(face.box_w * 0.30))
                rh = max(6, int(face.box_h * 0.20))
                x1 = max(0, int(face.mouth_x - rw))
                x2 = min(w, int(face.mouth_x + rw))
                y1 = max(0, int(face.mouth_y - rh))
                y2 = min(h, int(face.mouth_y + rh))
                if x2 > x1 + 4 and y2 > y1 + 4:
                    roi_cur = gray[y1:y2, x1:x2]  # type: ignore[index]
                    roi_prev = prev_gray[y1:y2, x1:x2]  # type: ignore[index]
                    lip_diff = float(np.mean(cv2.absdiff(roi_cur, roi_prev)))
                    # Нормализуем к разумному бусту (до 2.5x для активно говорящего рта)
                    mouth_boost = 1.0 + min(1.5, lip_diff / 14.0)

            vertical_bonus = 1.15 if face.anchor_y < h * 0.72 else 0.75
            continuity_bonus = 1.0
            if prev_anchor_x is not None:
                dist_norm = abs(face.anchor_x - prev_anchor_x) / max(1.0, float(w))
                continuity_bonus = max(0.75, 1.22 - dist_norm)

            return size_score * max(0.45, face.conf) * mouth_boost * vertical_bonus * continuity_bonus

        return max(faces, key=score)

    def _samples_to_keyframes(
        self,
        samples: list[tuple[float, int | None, int | None, bool]],
        duration_sec: float,
        crop_w: int,
        max_x: int,
        max_y: int,
    ) -> list[CropKeyframe]:
        center_x = max_x // 2
        center_y = max_y // 2

        shots: list[list[tuple[float, int | None, int | None]]] = []
        current_shot: list[tuple[float, int | None, int | None]] = []
        jump_cut_threshold = max(140, int(crop_w * 0.45))
        prev_known_x: int | None = None
        for rel_t, tx, ty, is_cut in samples:
            # Резкий скачок координат лица между соседними сэмплами (например, переключение ведущий ↔ гость
            # на тёмном фоне, где глобальный MAD мал) также считаем сменой ракурса для мгновенного наведения.
            if not is_cut and tx is not None and prev_known_x is not None:
                if abs(tx - prev_known_x) >= jump_cut_threshold:
                    is_cut = True
            if is_cut and current_shot:
                shots.append(current_shot)
                current_shot = []
                prev_known_x = None
            current_shot.append((rel_t, tx, ty))
            if tx is not None:
                prev_known_x = tx
        if current_shot:
            shots.append(current_shot)

        resolved: list[tuple[float, int, int, bool]] = []
        last_global_x = center_x
        last_global_y = center_y
        deadzone = max(12, int(crop_w * 0.035))

        for shot_idx, shot in enumerate(shots):
            detected = [(x, y) for _, x, y in shot if x is not None and y is not None]
            if not detected:
                fb_x = center_x if len(shot) >= 4 else last_global_x
                fb_y = center_y if len(shot) >= 4 else last_global_y
                for i, (rel_t, _, _) in enumerate(shot):
                    resolved.append((rel_t, fb_x, fb_y, i == 0 and shot_idx > 0))
                last_global_x, last_global_y = fb_x, fb_y
                continue

            # Заполняем пропуски внутри сцены ближайшим обнаруженным положением глаз/носа/рта
            filled_x: list[int] = []
            filled_y: list[int] = []
            last_x, last_y = detected[0]
            for _, x, y in shot:
                if x is not None and y is not None:
                    last_x, last_y = x, y
                filled_x.append(last_x)
                filled_y.append(last_y)

            # Медианный фильтр + 1D фильтр Калмана внутри сцены для кинематографической плавности
            kf_x = _Kalman1D(float(filled_x[0]))
            kf_y = _Kalman1D(float(filled_y[0]))
            smooth_x: list[int] = []
            smooth_y: list[int] = []
            for i in range(len(filled_x)):
                wx = sorted(filled_x[max(0, i - 1) : min(len(filled_x), i + 2)])
                wy = sorted(filled_y[max(0, i - 1) : min(len(filled_y), i + 2)])
                med_x = wx[len(wx) // 2]
                med_y = wy[len(wy) // 2]
                est_x = int(round(kf_x.update(float(med_x))))
                est_y = int(round(kf_y.update(float(med_y))))
                est_x = max(0, min(max_x, est_x))
                est_y = max(0, min(max_y, est_y))

                if smooth_x and abs(est_x - smooth_x[-1]) <= deadzone:
                    est_x = smooth_x[-1]
                if smooth_y and abs(est_y - smooth_y[-1]) <= deadzone:
                    est_y = smooth_y[-1]
                smooth_x.append(est_x)
                smooth_y.append(est_y)

            for i, ((rel_t, _, _), sx, sy) in enumerate(zip(shot, smooth_x, smooth_y)):
                resolved.append((rel_t, sx, sy, i == 0 and shot_idx > 0))
            last_global_x, last_global_y = smooth_x[-1], smooth_y[-1]

        if not resolved:
            return []

        keyframes: list[CropKeyframe] = []
        n = len(resolved)
        for i, (rel_t, xv, yv, is_cut) in enumerate(resolved):
            next_t = resolved[i + 1][0] if i + 1 < n else duration_sec
            if next_t <= rel_t:
                next_t = rel_t + 0.05
            next_is_cut = resolved[i + 1][3] if i + 1 < n else True
            next_x = xv if next_is_cut else resolved[i + 1][1]
            next_y = yv if next_is_cut else resolved[i + 1][2]

            if (
                keyframes
                and not is_cut
                and abs(keyframes[-1].x_end - xv) <= 8
                and abs(xv - next_x) <= 8
                and abs(keyframes[-1].y_end - yv) <= 8
                and abs(yv - next_y) <= 8
                and keyframes[-1].x_start == keyframes[-1].x_end
                and keyframes[-1].y_start == keyframes[-1].y_end
            ):
                prev_kf = keyframes[-1]
                keyframes[-1] = CropKeyframe(
                    start_sec=prev_kf.start_sec,
                    end_sec=next_t,
                    x_start=prev_kf.x_start,
                    x_end=prev_kf.x_end,
                    y_start=prev_kf.y_start,
                    y_end=prev_kf.y_end,
                    is_cut=prev_kf.is_cut,
                )
            else:
                keyframes.append(
                    CropKeyframe(
                        start_sec=rel_t,
                        end_sec=next_t,
                        x_start=xv,
                        x_end=next_x,
                        y_start=yv,
                        y_end=next_y,
                        is_cut=is_cut,
                    )
                )

        while len(keyframes) > 45:
            best_idx = 0
            best_cost = float("inf")
            for i in range(len(keyframes) - 1):
                if keyframes[i + 1].is_cut:
                    continue
                cost = (
                    abs(keyframes[i].x_end - keyframes[i + 1].x_end)
                    + abs(keyframes[i].y_end - keyframes[i + 1].y_end)
                    + (keyframes[i].end_sec - keyframes[i].start_sec) * 20.0
                )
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
                    y_start=a.y_start,
                    y_end=b.y_end,
                    is_cut=a.is_cut,
                )
            ]

        return keyframes

    @staticmethod
    def _build_ffmpeg_axis_expr(keyframes: list[CropKeyframe], axis: str, max_val: int) -> str:
        """Строит плоское FFmpeg-выражение для оси x(t) или y(t)."""
        if max_val <= 0:
            return "0"

        def get_pair(kf: CropKeyframe) -> tuple[int, int]:
            if axis == "y":
                return max(0, min(max_val, kf.y_start)), max(0, min(max_val, kf.y_end))
            return max(0, min(max_val, kf.x_start)), max(0, min(max_val, kf.x_end))

        first_pair = get_pair(keyframes[0])
        if all(get_pair(kf) == first_pair and first_pair[0] == first_pair[1] for kf in keyframes):
            return str(first_pair[0])

        terms: list[str] = []
        last_idx = len(keyframes) - 1
        for idx, kf in enumerate(keyframes):
            v0, v1 = get_pair(kf)
            dt = max(0.05, kf.end_sec - kf.start_sec)

            if v0 == v1:
                val_expr = str(v0)
            else:
                val_expr = f"({v0}+({v1 - v0})*(t-{kf.start_sec:.3f})/{dt:.3f})"

            if idx == 0 and last_idx == 0:
                cond = "1"
            elif idx == 0:
                cond = f"lt(t,{kf.end_sec:.3f})"
            elif idx == last_idx:
                cond = f"gte(t,{kf.start_sec:.3f})"
            else:
                cond = f"gte(t,{kf.start_sec:.3f})*lt(t,{kf.end_sec:.3f})"

            terms.append(f"{cond}*{val_expr}")

        return f"clip({'+'.join(terms)},0,{max_val})"
